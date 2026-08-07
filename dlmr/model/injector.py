from peft import PeftModel
import torch
import torch.nn as nn

from dlmr.model.adapter_utils import (
    is_adapter_trainable,
    restore_adapter_trainability,
    set_adapter_trainable,
)


class DLMRInjector(nn.Module):

    adapter_name = "injector"

    def __init__(
        self,
        model: PeftModel,
        visual_latents_len: int,
        reasoning_latents_len: int,
    ):
        super().__init__()

        self.model = model
        set_adapter_trainable(self.model, self.adapter_name, False)
        embed_weight = model.base_model.get_input_embeddings().weight
        latent_dtype = embed_weight.dtype
        latent_device = embed_weight.device

        # visual augmentation (prompt-end / visual-tagged injections)
        self.visual_query_latents = nn.Parameter(
            torch.randn(
                visual_latents_len,
                model.base_model.config.hidden_size,
                device=latent_device,
                dtype=latent_dtype,
            ),
            requires_grad=True
        )

        # reasoning augmentation (CoT mid-sequence / reasoning-tagged injections)
        self.reasoning_query_latents = nn.Parameter(
            torch.randn(
                reasoning_latents_len,
                model.base_model.config.hidden_size,
                device=latent_device,
                dtype=latent_dtype,
            ),
            requires_grad=True
        )

    @property
    def visual_latents_num(self) -> int:
        return self.visual_query_latents.size(0)

    @property
    def reasoning_latents_num(self) -> int:
        return self.reasoning_query_latents.size(0)

    @property
    def device(self):
        assert self.visual_query_latents.device == self.reasoning_query_latents.device
        return self.visual_query_latents.device

    def _activate_adapter(self) -> None:
        self.model.base_model.enable_adapter_layers()
        self.model.base_model.set_adapter(
            self.adapter_name,
            inference_mode=not is_adapter_trainable(self.model, self.adapter_name),
        )

    def _augment(
        self,
        latents: torch.Tensor,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        max_latents_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        batch_size = attention_mask.shape[0]
        if max_latents_len is not None:
            latents = latents[:max_latents_len]
        latents_num = latents.size(0)
        latents = latents.unsqueeze(0).repeat(batch_size, 1, 1)

        # inputs_embeds
        inputs_embeds = torch.cat([inputs_embeds, latents], dim=1)

        # attention_mask: (B, L_total)
        latents_mask = torch.ones(latents.shape[:-1], dtype=attention_mask.dtype, device=attention_mask.device)
        attention_mask = torch.cat([attention_mask, latents_mask], dim=1)

        # get position ids
        latents_relative_positions = torch.arange(latents_num, device=attention_mask.device)
        if position_ids.dim() == 3:
            last_position_ids = position_ids.max(dim=2)[0].max(dim=0)[0]
            latents_position_ids = last_position_ids.unsqueeze(1) + latents_relative_positions + 1
            latents_position_ids = latents_position_ids.unsqueeze(0).expand(3, -1, -1)
            position_ids = torch.cat([position_ids.long(), latents_position_ids.long()], dim=2)
        else:
            last_position_ids = position_ids.max(dim=1)[0]
            latents_position_ids = last_position_ids.unsqueeze(1) + latents_relative_positions + 1
            position_ids = torch.cat([position_ids.long(), latents_position_ids.long()], dim=1)

        # the processor only outputs the hidden states
        if position_ids.dim() == 3:
            assert inputs_embeds.shape[:2] == attention_mask.shape == position_ids.shape[1:]
        else:
            assert inputs_embeds.shape[:2] == attention_mask.shape == position_ids.shape

        self._activate_adapter()
        try:
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
            )
        finally:
            self.model.base_model.disable_adapter_layers()
            restore_adapter_trainability(self.model)
        hidden_states = outputs.hidden_states[-1]
        latents_hidden_states = hidden_states[:, -latents_num:, :]

        return latents_hidden_states, latents_mask, latents_position_ids

    def augment_visual(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._augment(
            latents=self.visual_query_latents,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids
        )

    def augment_visual_k(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._augment(
            latents=self.visual_query_latents,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_latents_len=k,
        )

    def augment_reasoning(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._augment(
            latents=self.reasoning_query_latents,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids
        )

    def augment_reasoning_k(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        k: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self._augment(
            latents=self.reasoning_query_latents,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            max_latents_len=k,
        )
