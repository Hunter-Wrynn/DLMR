from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Trainer


@dataclass
class LatentColdStartLossConfig:
    sep_weight: float = 0.0
    prompt_weight: float = 1.0
    inference_weight: float = 1.0


class LatentColdStartTrainer(Trainer):
    """
    Stage 1: latent cold-start (self-supervised representation alignment).

    Trains ONLY:
      - model.weaver.prompt_query_latents
      - model.weaver.inference_query_latents
    """

    def __init__(
        self,
        *args,
        loss_cfg: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_cfg = LatentColdStartLossConfig(**(loss_cfg or {}))

    def _mean_pool(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.to(dtype=hidden.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (hidden * mask).sum(dim=1) / denom

    def _append_latents(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        latents: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = attention_mask.size(0)
        latents_num = latents.size(0)
        latents_batch = latents.unsqueeze(0).expand(batch_size, -1, -1)

        aug_embeds = torch.cat([inputs_embeds, latents_batch], dim=1)
        latents_mask = torch.ones((batch_size, latents_num), device=attention_mask.device, dtype=attention_mask.dtype)
        aug_attention = torch.cat([attention_mask, latents_mask], dim=1)

        extend_pos = self.model._extend_position_ids(position_ids, latents_num)
        if position_ids.dim() == 3:
            aug_position = torch.cat([position_ids.long(), extend_pos.long()], dim=2)
        else:
            aug_position = torch.cat([position_ids.long(), extend_pos.long()], dim=1)

        return aug_embeds, aug_attention, aug_position

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):  # type: ignore[override]
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

        # Build embeddings/positions once (reasoner space).
        inputs_embeds = model._build_inputs_embeds(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        position_ids = model._build_position_ids(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
        )

        # Teacher: frozen base (no latents).
        with torch.no_grad():
            teacher_outputs = model.reasoner(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            teacher_hidden = teacher_outputs.hidden_states[-1]
            teacher_pooled = self._mean_pool(teacher_hidden, attention_mask)

        # Student: append prompt latents / inference latents and align pooled latents with teacher pooled.
        prompt_latents = model.weaver.prompt_query_latents
        infer_latents = model.weaver.inference_query_latents

        prompt_embeds, prompt_attention, prompt_position = self._append_latents(
            inputs_embeds, attention_mask, position_ids, prompt_latents
        )
        prompt_outputs = model.reasoner(
            inputs_embeds=prompt_embeds,
            attention_mask=prompt_attention,
            position_ids=prompt_position,
            output_hidden_states=True,
            use_cache=False,
        )
        prompt_latents_hidden = prompt_outputs.hidden_states[-1][:, -prompt_latents.size(0) :, :]
        prompt_pooled = prompt_latents_hidden.mean(dim=1)

        infer_embeds, infer_attention, infer_position = self._append_latents(
            inputs_embeds, attention_mask, position_ids, infer_latents
        )
        infer_outputs = model.reasoner(
            inputs_embeds=infer_embeds,
            attention_mask=infer_attention,
            position_ids=infer_position,
            output_hidden_states=True,
            use_cache=False,
        )
        infer_latents_hidden = infer_outputs.hidden_states[-1][:, -infer_latents.size(0) :, :]
        infer_pooled = infer_latents_hidden.mean(dim=1)

        prompt_align = 1.0 - F.cosine_similarity(prompt_pooled, teacher_pooled, dim=-1)
        infer_align = 1.0 - F.cosine_similarity(infer_pooled, teacher_pooled, dim=-1)
        loss = (
            self.loss_cfg.prompt_weight * prompt_align.mean()
            + self.loss_cfg.inference_weight * infer_align.mean()
        )

        if self.loss_cfg.sep_weight and self.loss_cfg.sep_weight != 0.0:
            sep = torch.abs(F.cosine_similarity(prompt_pooled, infer_pooled, dim=-1)).mean()
            loss = loss + self.loss_cfg.sep_weight * sep

        if return_outputs:
            return loss, {"loss": loss}
        return loss

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):  # type: ignore[override]
        out_dir = Path(output_dir or self.args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        model = self.model
        tensors = {
            "weaver.prompt_query_latents": model.weaver.prompt_query_latents.detach().cpu(),
            "weaver.inference_query_latents": model.weaver.inference_query_latents.detach().cpu(),
        }
        save_file(tensors, str(out_dir / "latents.safetensors"))

        meta = {
            "prompt_latents_len": int(model.weaver.prompt_latents_num),
            "inference_latents_len": int(model.weaver.inference_latents_num),
            "hidden_size": int(model.config.hidden_size),
            "loss_cfg": {
                "sep_weight": self.loss_cfg.sep_weight,
                "prompt_weight": self.loss_cfg.prompt_weight,
                "inference_weight": self.loss_cfg.inference_weight,
            },
        }
        (out_dir / "latents.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

        # Also save training args for reproducibility.
        try:
            self.args.save(out_dir)
        except Exception:
            pass

