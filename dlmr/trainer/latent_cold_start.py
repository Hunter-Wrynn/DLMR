from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Trainer


@dataclass
class LatentColdStartLossConfig:
    # L_pos = (1 - cos(z_v, t_v)) + (1 - cos(z_r, t_r))
    # L_neg = relu(cos(z_v, t_r) - m) + relu(cos(z_r, t_v) - m)
    # L_sep = |cos(z_v, z_r)|
    neg_weight: float = 1.0
    sep_weight: float = 0.1
    margin: float = 0.2


@dataclass
class LatentColdStartAugmentConfig:
    budgets: Sequence[int] = (4, 8, 16)
    mode: str = "alternate"  # alternate | random
    visual_prob: float = 0.5  # used when mode=random


class LatentColdStartTrainer(Trainer):
    """
    Stage 1: Latent Memory Cold-Start (recommended version).

    - Freeze base model and LoRA (handled by runner).
    - Train ONLY injector latents:
        - model.injector.visual_query_latents   (visual branch)
        - model.injector.reasoning_query_latents (reasoning branch)

    Implementation details:
    - Teacher: run frozen reasoner w/o latents; pool image/text tokens -> t_v/t_r
    - Student: delimiter-based injections + budget subsampling; pool injected latents -> z_v/z_r
    - Loss: L_pos + neg_weight*L_neg + sep_weight*L_sep
    """

    def __init__(
        self,
        *args,
        loss_cfg: Optional[Dict[str, Any]] = None,
        augment_cfg: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.loss_cfg = LatentColdStartLossConfig(**(loss_cfg or {}))
        self.augment_cfg = LatentColdStartAugmentConfig(**(augment_cfg or {}))

    def _masked_mean(self, hidden: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask_f = mask.to(dtype=hidden.dtype).unsqueeze(-1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        pooled = (hidden * mask_f).sum(dim=1) / denom
        valid = mask_f.sum(dim=1).squeeze(-1) > 0
        return pooled, valid

    def _get_image_token_mask(
        self,
        model,
        input_ids: torch.Tensor,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not getattr(model, "is_vlm", False):
            return torch.zeros_like(attention_mask, dtype=torch.bool)
        if pixel_values is None or image_grid_thw is None:
            return torch.zeros_like(attention_mask, dtype=torch.bool)
        if isinstance(pixel_values, torch.Tensor) and pixel_values.numel() == 0:
            return torch.zeros_like(attention_mask, dtype=torch.bool)
        if isinstance(image_grid_thw, torch.Tensor) and image_grid_thw.numel() == 0:
            return torch.zeros_like(attention_mask, dtype=torch.bool)

        image_features = model.reasoner.model.get_image_features(pixel_values, image_grid_thw)
        if isinstance(image_features, (list, tuple)):
            image_features = torch.cat([x for x in image_features if x is not None], dim=0)
        image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
        image_mask, _ = model.reasoner.model.get_placeholder_mask(
            input_ids, inputs_embeds=inputs_embeds, image_features=image_features
        )
        if image_mask.dim() == 3:
            image_token_mask = image_mask.any(dim=-1)
        else:
            image_token_mask = image_mask.bool()
        image_token_mask = image_token_mask & attention_mask.bool()
        return image_token_mask

    def _choose_reasoning_branch(self, idx: int) -> str:
        if self.augment_cfg.mode == "alternate":
            return "visual" if (idx % 2 == 0) else "reasoning"
        if self.augment_cfg.mode == "random":
            return "visual" if random.random() < float(self.augment_cfg.visual_prob) else "reasoning"
        raise ValueError(f"Unsupported stage1 augment mode: {self.augment_cfg.mode!r}")

    def _choose_budget(self, latents_len: int) -> int:
        budgets = [int(x) for x in (self.augment_cfg.budgets or [])]
        budgets = [b for b in budgets if b > 0]
        if not budgets:
            return latents_len
        return min(int(random.choice(budgets)), latents_len)

    def _build_augmented_sequence(
        self,
        model,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_ids.size(0) != 1:
            raise ValueError("Stage1 currently expects per_device_train_batch_size=1 for stable delimiter injection.")

        delimiters = getattr(model, "delimiters", [",", ".", "\n"])
        max_num = int(getattr(model.config, "max_reasoning_aug_num", 5))
        augmentation_indices = model._select_augment_points_after_delimiter(
            input_ids=input_ids,
            labels=labels,
            delimiters=delimiters,
            tokenizer=model.tokenizer,
            max_num=max_num,
        )

        # Latents are stored in injector space; map to reasoner embedding space for teacher/student alignment.
        visual_bank = model.injector_to_reasoner(model.injector.visual_query_latents)
        reasoning_bank = model.injector_to_reasoner(model.injector.reasoning_query_latents)

        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        hidden_size = inputs_embeds.size(-1)

        current_start_idx = 0
        cur_embeds = torch.empty((1, 0, hidden_size), device=device, dtype=dtype)
        cur_attention = torch.empty((1, 0), device=device, dtype=attention_mask.dtype)
        cur_position = position_ids[..., :0]
        cur_visual_mask = torch.empty((1, 0), device=device, dtype=torch.bool)
        cur_reasoning_mask = torch.empty((1, 0), device=device, dtype=torch.bool)

        reasoning_inject_count = 0
        for aug_point_idx in augmentation_indices:
            seg_embeds = inputs_embeds[:, current_start_idx:aug_point_idx]
            seg_attn = attention_mask[:, current_start_idx:aug_point_idx]
            seg_pos = position_ids[..., current_start_idx:aug_point_idx]

            cur_embeds = torch.cat([cur_embeds, seg_embeds], dim=1)
            cur_attention = torch.cat([cur_attention, seg_attn], dim=1)
            cur_position = torch.cat([cur_position, seg_pos], dim=-1)

            zeros_seg = torch.zeros((1, seg_embeds.size(1)), device=device, dtype=torch.bool)
            cur_visual_mask = torch.cat([cur_visual_mask, zeros_seg], dim=1)
            cur_reasoning_mask = torch.cat([cur_reasoning_mask, zeros_seg], dim=1)

            is_prompt_end_aug = (labels[:, aug_point_idx] != -100).all() and (labels[:, aug_point_idx - 1] == -100).all().item()
            if is_prompt_end_aug:
                inject_type = "visual"
                latents = visual_bank
                k = latents.size(0)
            else:
                inject_type = self._choose_reasoning_branch(reasoning_inject_count)
                reasoning_inject_count += 1
                latents = visual_bank if inject_type == "visual" else reasoning_bank
                k = self._choose_budget(latents.size(0))
                latents = latents[:k]

            if latents.numel() == 0:
                current_start_idx = aug_point_idx
                continue

            lat_batch = latents.unsqueeze(0)
            cur_embeds = torch.cat([cur_embeds, lat_batch], dim=1)
            lat_mask = torch.ones((1, latents.size(0)), device=device, dtype=attention_mask.dtype)
            cur_attention = torch.cat([cur_attention, lat_mask], dim=1)
            lat_pos = model._extend_position_ids(cur_position, latents.size(0))
            cur_position = torch.cat([cur_position, lat_pos], dim=-1)

            ones = torch.ones((1, latents.size(0)), device=device, dtype=torch.bool)
            zeros = torch.zeros_like(ones)
            if inject_type == "visual":
                cur_visual_mask = torch.cat([cur_visual_mask, ones], dim=1)
                cur_reasoning_mask = torch.cat([cur_reasoning_mask, zeros], dim=1)
            else:
                cur_visual_mask = torch.cat([cur_visual_mask, zeros], dim=1)
                cur_reasoning_mask = torch.cat([cur_reasoning_mask, ones], dim=1)

            current_start_idx = aug_point_idx

        tail_embeds = inputs_embeds[:, current_start_idx:]
        tail_attn = attention_mask[:, current_start_idx:]
        tail_pos = position_ids[..., current_start_idx:]
        cur_embeds = torch.cat([cur_embeds, tail_embeds], dim=1)
        cur_attention = torch.cat([cur_attention, tail_attn], dim=1)
        cur_position = torch.cat([cur_position, tail_pos], dim=-1)
        zeros_tail = torch.zeros((1, tail_embeds.size(1)), device=device, dtype=torch.bool)
        cur_visual_mask = torch.cat([cur_visual_mask, zeros_tail], dim=1)
        cur_reasoning_mask = torch.cat([cur_reasoning_mask, zeros_tail], dim=1)

        return cur_embeds, cur_attention, cur_position, cur_visual_mask, cur_reasoning_mask

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):  # type: ignore[override]
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        labels = inputs.get("labels")
        if labels is None:
            raise ValueError("Stage1 requires labels from collator to locate prompt-end and delimiter injection points.")
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")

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

        with torch.no_grad():
            teacher_outputs = model.reasoner(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
                use_cache=False,
            )
            teacher_hidden = teacher_outputs.hidden_states[-1]
            image_token_mask = self._get_image_token_mask(
                model=model,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
            text_token_mask = attention_mask.bool() & (~image_token_mask)
            t_v, t_v_valid = self._masked_mean(teacher_hidden, image_token_mask)
            t_r, t_r_valid = self._masked_mean(teacher_hidden, text_token_mask)

        aug_embeds, aug_attention, aug_position, v_lat_mask, r_lat_mask = self._build_augmented_sequence(
            model=model,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            input_ids=input_ids,
            labels=labels,
        )
        student_outputs = model.reasoner(
            inputs_embeds=aug_embeds,
            attention_mask=aug_attention,
            position_ids=aug_position,
            output_hidden_states=True,
            use_cache=False,
        )
        student_hidden = student_outputs.hidden_states[-1]
        z_v, z_v_valid = self._masked_mean(student_hidden, v_lat_mask)
        z_r, z_r_valid = self._masked_mean(student_hidden, r_lat_mask)

        pos_terms = []
        if bool(t_v_valid.item()) and bool(z_v_valid.item()):
            pos_terms.append(1.0 - F.cosine_similarity(z_v, t_v, dim=-1))
        if bool(t_r_valid.item()) and bool(z_r_valid.item()):
            pos_terms.append(1.0 - F.cosine_similarity(z_r, t_r, dim=-1))
        if not pos_terms:
            logging.warning("Stage1: no valid L_pos pairs; falling back to text-text alignment only.")
            pos_terms.append(1.0 - F.cosine_similarity(z_r, t_r, dim=-1))
        l_pos = torch.stack(pos_terms, dim=0).mean()

        m = float(self.loss_cfg.margin)
        neg_terms = []
        if bool(t_r_valid.item()) and bool(z_v_valid.item()):
            neg_terms.append(F.relu(F.cosine_similarity(z_v, t_r, dim=-1) - m))
        if bool(t_v_valid.item()) and bool(z_r_valid.item()):
            neg_terms.append(F.relu(F.cosine_similarity(z_r, t_v, dim=-1) - m))
        l_neg = torch.stack(neg_terms, dim=0).mean() if neg_terms else torch.zeros_like(l_pos)

        l_sep = torch.zeros_like(l_pos)
        if bool(z_v_valid.item()) and bool(z_r_valid.item()):
            l_sep = torch.abs(F.cosine_similarity(z_v, z_r, dim=-1)).mean()

        loss = l_pos + (float(self.loss_cfg.neg_weight) * l_neg) + (float(self.loss_cfg.sep_weight) * l_sep)
        # DDP/ZeRO requires the same trainable parameters to participate on every rank.
        # Some batches may inject only one latent bank, so attach a zero-valued anchor
        # for both banks to prevent distributed gradient synchronization hangs.
        loss = loss + 0.0 * (
            model.injector.visual_query_latents.sum() + model.injector.reasoning_query_latents.sum()
        )
        if return_outputs:
            return loss, {"loss": loss}
        return loss

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):  # type: ignore[override]
        out_dir = Path(output_dir or self.args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        model = self.model
        tensors = {
            "injector.visual_query_latents": model.injector.visual_query_latents.detach().cpu(),
            "injector.reasoning_query_latents": model.injector.reasoning_query_latents.detach().cpu(),
        }
        save_file(tensors, str(out_dir / "latents.safetensors"))

        meta = {
            "visual_latents_len": int(model.injector.visual_latents_num),
            "reasoning_latents_len": int(model.injector.reasoning_latents_num),
            "hidden_size": int(model.config.hidden_size),
            "loss_cfg": {
                "neg_weight": self.loss_cfg.neg_weight,
                "sep_weight": self.loss_cfg.sep_weight,
                "margin": self.loss_cfg.margin,
            },
            "augment_cfg": {
                "budgets": list(self.augment_cfg.budgets),
                "mode": self.augment_cfg.mode,
                "visual_prob": self.augment_cfg.visual_prob,
            },
        }
        (out_dir / "latents.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

        try:
            self.args.save(out_dir)
        except Exception:
            pass
