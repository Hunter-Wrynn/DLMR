from peft import PeftModel
import torch
import torch.nn as nn
from typing import Optional
import logging

from dlmr.model.adapter_utils import (
    is_adapter_trainable,
    restore_adapter_trainability,
    set_adapter_trainable,
)


class DLMRRouter(nn.Module):
    adapter_name = "router"

    def __init__(
        self,
        model: PeftModel,
        active: bool,
        num_actions: int = 2,
    ):
        super().__init__()

        self.active = active
        self.model = model
        set_adapter_trainable(self.model, self.adapter_name, False)
        dtype = model.base_model.get_input_embeddings().weight.dtype
        if num_actions <= 1:
            raise ValueError(f"num_actions must be >= 2, got {num_actions}")
        self.num_actions = int(num_actions)
        self.output_layer = nn.Linear(model.base_model.config.hidden_size, self.num_actions).to(dtype=dtype)

    def _activate_adapter(self) -> None:
        self.model.base_model.enable_adapter_layers()
        self.model.base_model.set_adapter(
            self.adapter_name,
            inference_mode=not is_adapter_trainable(self.model, self.adapter_name),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        position_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.FloatTensor:

        if self.active:
            model_kwargs = dict(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                output_hidden_states=True,
            )
            if pixel_values is not None and isinstance(pixel_values, torch.Tensor) and pixel_values.numel() > 0:
                spatial_merge_unit = getattr(getattr(self.model.base_model, "model", None), "visual", None)
                spatial_merge_unit = getattr(spatial_merge_unit, "spatial_merge_unit", 4)
                if pixel_values.dim() == 2 and pixel_values.size(0) < spatial_merge_unit:
                    logging.warning(
                        "Router received short pixel_values (shape=%s, spatial_merge_unit=%s); dropping vision inputs.",
                        tuple(pixel_values.shape),
                        spatial_merge_unit,
                    )
                else:
                    model_kwargs["pixel_values"] = pixel_values
            if image_grid_thw is not None:
                model_kwargs["image_grid_thw"] = image_grid_thw
            model_kwargs.update(kwargs)
            self._activate_adapter()
            try:
                outputs = self.model(**model_kwargs)
            finally:
                self.model.base_model.disable_adapter_layers()
                restore_adapter_trainability(self.model)
            hidden_states = outputs.hidden_states[-1]
            logits = self.output_layer(hidden_states)

        else:
            batch_size, seq_len = input_ids.shape
            logits = torch.zeros(batch_size, seq_len, self.num_actions, device=input_ids.device)
            logits[..., 0] = 1.0

        return logits
