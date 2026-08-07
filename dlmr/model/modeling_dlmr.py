import logging
import importlib.util
from typing import Union, Optional

import random
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from transformers import (
    GenerationConfig,
    DynamicCache
)
from transformers.modeling_utils import PreTrainedModel

from dlmr.model.configuration_dlmr import DLMRConfig
from dlmr.model.modeling_utils import (
    DLMROutputWithPast,
    DLMRLoRASwitchMixin,
    DLMRGenerationMixin,
)
from dlmr.model.router import DLMRRouter
from dlmr.model.injector import DLMRInjector
from dlmr.utils import (
    fix_model_parameters,
    load_state_dict_from_safetensor,
)

class DLMRModel(PreTrainedModel, DLMRLoRASwitchMixin, DLMRGenerationMixin):
    config_class = DLMRConfig
    supports_gradient_checkpointing = True

    def __init__(
        self, 
        config: DLMRConfig,
        base_processing_class,
        base_model: PreTrainedModel, 
        injector_model: Optional[PreTrainedModel] = None,
        router_model: Optional[PreTrainedModel] = None,
    ):   
        super().__init__(config)
        
        self.config = config
        
        if injector_model is None:
            injector_model = base_model
        if router_model is None:
            router_model = base_model

        fix_model_parameters(base_model)  
        fix_model_parameters(injector_model)
        fix_model_parameters(router_model)

        injector_model, router_model = self._insert_lora_adapters(
            injector_model, config.injector_lora_config, router_model, config.router_lora_config,
        )
        self.injector = DLMRInjector(
            injector_model, config.visual_latents_len, config.reasoning_latents_len, 
        )
        action_budgets = list(getattr(config, "router_action_budgets", None) or [])
        if not action_budgets:
            action_budgets = list(getattr(config, "reasoning_latents_budgets", None) or [])
        if not action_budgets:
            action_budgets = [4, 8, 16]
        self.router_action_budgets = [int(x) for x in action_budgets]
        self.router_num_actions = 2 * len(self.router_action_budgets)
        self.router = DLMRRouter(
            router_model, config.router_active, num_actions=self.router_num_actions
        )
        self.reasoner = base_model
        self.processing_class = base_processing_class
        if hasattr(base_processing_class, "tokenizer"):
            self.tokenizer = base_processing_class.tokenizer
            self.is_vlm = True
        else:
            self.tokenizer = base_processing_class
            self.is_vlm = False
        
        # projection layers for mapping embeddings between reasoner and injector
        # map reasoner input embeddings to injector input embeddings
        reasoner_hidden_size = self.config.hidden_size
        injector_hidden_size = injector_model.base_model.config.hidden_size
        self.reasoner_to_injector = nn.Linear(
            reasoner_hidden_size, injector_hidden_size
        )
        # Map injector hidden states to reasoner input embeddings
        self.injector_to_reasoner = nn.Linear(
            injector_hidden_size, reasoner_hidden_size
        )
        embed_dtype = base_model.get_input_embeddings().weight.dtype
        self.reasoner_to_injector = self.reasoner_to_injector.to(dtype=embed_dtype)
        self.injector_to_reasoner = self.injector_to_reasoner.to(dtype=embed_dtype)
        
        self.delimiters: list[str] = [",", ".", "\n"]  # delimiters for detecting augmentation points
        self.max_missing_image_warnings: int = 20
        self._missing_image_warning_count: int = 0

        # postprocess
        self._postprocess_models()

    def _maybe_warn_missing_images(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        stage: str,
    ) -> None:
        if not self.is_vlm:
            return
        if self._missing_image_warning_count >= self.max_missing_image_warnings:
            return
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return

        tokenizer = getattr(self.processing_class, "tokenizer", self.tokenizer)
        try:
            image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        except Exception:
            return
        if image_pad_id is None or image_pad_id < 0:
            return

        has_placeholder = (input_ids == image_pad_id).any(dim=1)
        if not bool(has_placeholder.any().item()):
            return

        missing_pixel = pixel_values is None or (isinstance(pixel_values, torch.Tensor) and pixel_values.numel() == 0)
        missing_grid = image_grid_thw is None or (isinstance(image_grid_thw, torch.Tensor) and image_grid_thw.numel() == 0)
        if not (missing_pixel or missing_grid):
            return

        bad_indices = torch.where(has_placeholder)[0].tolist()
        self._missing_image_warning_count += 1
        logging.warning(
            "VLM image placeholders present but image tensors missing (%s): indices=%s, pixel_values=%s, image_grid_thw=%s",
            stage,
            bad_indices,
            None if pixel_values is None else tuple(pixel_values.shape),
            None if image_grid_thw is None else tuple(image_grid_thw.shape),
        )

    def _postprocess_models(self):
        # Ensure tokenizer has a pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.tokenizer.padding_side = "left"
            logging.info(
                f"Tokenizer has no pad token. Using EOS token ({self.tokenizer.eos_token}) as pad token."
            )

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.reasoner, "gradient_checkpointing_enable"):
            self.reasoner.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        if hasattr(self.injector, "model") and hasattr(self.injector.model, "gradient_checkpointing_enable"):
            self.injector.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        if hasattr(self.router, "model") and hasattr(self.router.model, "gradient_checkpointing_enable"):
            self.router.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        if hasattr(self.reasoner, "gradient_checkpointing_disable"):
            self.reasoner.gradient_checkpointing_disable()
        if hasattr(self.injector, "model") and hasattr(self.injector.model, "gradient_checkpointing_disable"):
            self.injector.model.gradient_checkpointing_disable()
        if hasattr(self.router, "model") and hasattr(self.router.model, "gradient_checkpointing_disable"):
            self.router.model.gradient_checkpointing_disable()

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(getattr(self.reasoner, "is_gradient_checkpointing", False))
    

    @property
    def device(self):
        return self.reasoner.device

    def _build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._maybe_warn_missing_images(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            stage="build_inputs_embeds",
        )
        inputs_embeds = self.reasoner.get_input_embeddings()(input_ids)
        if self.is_vlm and pixel_values is not None and pixel_values.numel() > 0:
            spatial_merge_unit = getattr(getattr(self.reasoner.model, "visual", None), "spatial_merge_unit", 4)
            if pixel_values.dim() == 2 and pixel_values.size(0) < spatial_merge_unit:
                logging.warning(
                    "pixel_values too short for visual encoder (shape=%s, spatial_merge_unit=%s); skipping image features.",
                    tuple(pixel_values.shape),
                    spatial_merge_unit,
                )
                return inputs_embeds
            image_features = self.reasoner.model.get_image_features(pixel_values, image_grid_thw)
            if isinstance(image_features, (list, tuple)):
                image_features = torch.cat([x for x in image_features if x is not None], dim=0)
            image_features = image_features.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.reasoner.model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_features)
        return inputs_embeds

    def _build_position_ids(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.is_vlm and image_grid_thw is not None and image_grid_thw.numel() > 0:
            position_ids, _ = self.reasoner.model.get_rope_index(
                input_ids=input_ids, image_grid_thw=image_grid_thw, attention_mask=attention_mask
            )
            return position_ids
        return self._generate_position_ids(attention_mask)

    def _extend_position_ids(self, position_ids: torch.Tensor, extend_len: int) -> torch.Tensor:
        if position_ids.numel() == 0:
            if position_ids.dim() == 3:
                batch_size = position_ids.size(1)
                base = torch.full((batch_size,), -1, device=position_ids.device, dtype=position_ids.dtype)
                next_pos = base[:, None] + torch.arange(extend_len, device=position_ids.device) + 1
                return next_pos.unsqueeze(0).expand(3, -1, -1)
            batch_size = position_ids.size(0)
            base = torch.full((batch_size,), -1, device=position_ids.device, dtype=position_ids.dtype)
            return base[:, None] + torch.arange(extend_len, device=position_ids.device) + 1

        if position_ids.dim() == 3:
            last = position_ids.max(dim=2)[0].max(dim=0)[0]
            next_pos = last[:, None] + torch.arange(extend_len, device=position_ids.device) + 1
            return next_pos.unsqueeze(0).expand(3, -1, -1)

        last = position_ids.max(dim=1)[0]
        return last[:, None] + torch.arange(extend_len, device=position_ids.device) + 1
    
    def _forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,   
        **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # preprocess inputs
        assert input_ids.shape == attention_mask.shape == labels.shape
        
        tokenizer = self.tokenizer
        reasoner = self.reasoner
        injector = self.injector
        delimiters = self.delimiters
        max_augment_num = self.config.max_reasoning_aug_num  # Limit the number of inference augmentation points to avoid excessive augmentation
        device = self.device
        embeds_dtype = reasoner.get_input_embeddings().weight.dtype
        B, _ = input_ids.shape
        hidden_size = self.config.hidden_size

        # select augment idx
        augmentation_indices = self._select_augment_points_after_delimiter(
            input_ids, labels, delimiters, tokenizer, max_augment_num
        )
        
        pixel_values = kwargs.get("pixel_values")
        image_grid_thw = kwargs.get("image_grid_thw")

        # origin inputs embeds
        inputs_embeds = self._build_inputs_embeds(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw
        )
        base_position_ids = self._build_position_ids(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw
        )
                
        # Initialize the start index and empty tensors for accumulating processed segments
        current_start_idx = 0
        current_inputs_embeds = torch.empty((B, 0, hidden_size), device=device, dtype=embeds_dtype)
        current_attention_mask = torch.empty((B, 0), device=device, dtype=attention_mask.dtype)
        current_latents_mask = torch.empty((B, 0), device=device, dtype=torch.bool)
        current_visual_latents_mask = torch.empty((B, 0), device=device, dtype=torch.bool)
        current_reasoning_latents_mask = torch.empty((B, 0), device=device, dtype=torch.bool)
        current_position_ids = base_position_ids[..., :0]

        # Iterate over the selected augmentation points
        reasoning_inject_count = 0
        for aug_point_idx in augmentation_indices:
            # Slice the current segment of original embeddings and attention mask
            segment_inputs_embeds = inputs_embeds[:, current_start_idx:aug_point_idx]
            segment_attention_mask = attention_mask[:, current_start_idx:aug_point_idx]
            segment_latents_mask = torch.zeros((B, segment_inputs_embeds.size(1)), device=device, dtype=torch.bool)

            # Concatenate the current segment to the accumulated embeddings and masks
            current_inputs_embeds = torch.cat([current_inputs_embeds, segment_inputs_embeds], dim=1)
            current_attention_mask = torch.cat([current_attention_mask, segment_attention_mask], dim=1)
            segment_position_ids = base_position_ids[..., current_start_idx:aug_point_idx]
            current_position_ids = torch.cat([current_position_ids, segment_position_ids], dim=-1)
            current_latents_mask = torch.cat([current_latents_mask, segment_latents_mask], dim=1)
            current_visual_latents_mask = torch.cat([current_visual_latents_mask, segment_latents_mask], dim=1)
            current_reasoning_latents_mask = torch.cat([current_reasoning_latents_mask, segment_latents_mask], dim=1)

            # Map reasoner embeddings to injector embeddings for augmentation
            injector_inputs_embeds = self.reasoner_to_injector(current_inputs_embeds)

            # Determine whether this point is the end of the prompt (prompt augmentation)
            is_prompt_end_aug = (labels[:, aug_point_idx] != -100).all() and (labels[:, aug_point_idx-1] == -100).all().item()
            
            # Depending on type, use injector to augment with visual or reasoning latents
            if is_prompt_end_aug:
                inject_is_visual = True
                injector_hidden_states, attn_mask, pos_ids = injector.augment_visual(
                    injector_inputs_embeds, current_attention_mask, current_position_ids
                )
            else:
                # Stage2 SFT: mix visual/reasoning latents and subsample budgets {4,8,16}.
                source = getattr(self.config, "reasoning_latents_source", "reasoning")
                budgets = getattr(self.config, "reasoning_latents_budgets", []) or []
                visual_prob = float(getattr(self.config, "reasoning_latents_visual_prob", 0.5))

                if source not in {"reasoning", "visual", "alternate", "random"}:
                    raise ValueError(f"Unsupported reasoning_latents_source={source!r}")

                if source == "reasoning":
                    use_visual_latents = False
                elif source == "visual":
                    use_visual_latents = True
                elif source == "alternate":
                    use_visual_latents = (reasoning_inject_count % 2 == 0)
                else:  # random
                    use_visual_latents = (random.random() < visual_prob)

                reasoning_inject_count += 1
                inject_is_visual = bool(use_visual_latents)

                k = None
                if budgets:
                    k = min(int(random.choice(list(budgets))), injector.visual_latents_num if use_visual_latents else injector.reasoning_latents_num)
                if use_visual_latents:
                    if k is None:
                        injector_hidden_states, attn_mask, pos_ids = injector.augment_visual(
                            injector_inputs_embeds, current_attention_mask, current_position_ids
                        )
                    else:
                        injector_hidden_states, attn_mask, pos_ids = injector.augment_visual_k(
                            injector_inputs_embeds, current_attention_mask, current_position_ids, k
                        )
                else:
                    if k is None:
                        injector_hidden_states, attn_mask, pos_ids = injector.augment_reasoning(
                            injector_inputs_embeds, current_attention_mask, current_position_ids
                        )
                    else:
                        injector_hidden_states, attn_mask, pos_ids = injector.augment_reasoning_k(
                            injector_inputs_embeds, current_attention_mask, current_position_ids, k
                        )

            # Map injector hidden states back to reasoner embeddings
            latent_inputs_embeds = self.injector_to_reasoner(injector_hidden_states)

            # Update accumulated embeddings and masks with the newly augmented segment
            current_inputs_embeds = torch.cat([current_inputs_embeds, latent_inputs_embeds], dim=1)
            current_attention_mask = torch.cat([current_attention_mask, attn_mask], dim=1)
            latents_position_ids = self._extend_position_ids(current_position_ids, latent_inputs_embeds.size(1))
            current_position_ids = torch.cat([current_position_ids, latents_position_ids], dim=-1)
            current_start_idx = aug_point_idx
            
            # Update latent mask for the newly added latent embeddings
            latent_mask = torch.ones((B, latent_inputs_embeds.size(1)), device=device, dtype=torch.bool)
            current_latents_mask = torch.cat([current_latents_mask, latent_mask], dim=1)
            if inject_is_visual:
                current_visual_latents_mask = torch.cat([current_visual_latents_mask, latent_mask], dim=1)
                current_reasoning_latents_mask = torch.cat(
                    [current_reasoning_latents_mask, torch.zeros_like(latent_mask)], dim=1
                )
            else:
                current_visual_latents_mask = torch.cat(
                    [current_visual_latents_mask, torch.zeros_like(latent_mask)], dim=1
                )
                current_reasoning_latents_mask = torch.cat([current_reasoning_latents_mask, latent_mask], dim=1)
            
        # Process the remaining segment after the last augmentation point
        remaining_inputs_embeds = inputs_embeds[:, current_start_idx:]
        remaining_attention_mask = attention_mask[:, current_start_idx:]
        latent_mask = torch.zeros((B, remaining_attention_mask.size(1)), device=device, dtype=torch.bool)
        
        current_inputs_embeds = torch.cat([current_inputs_embeds, remaining_inputs_embeds], dim=1)
        current_attention_mask = torch.cat([current_attention_mask, remaining_attention_mask], dim=1)
        remaining_position_ids = base_position_ids[..., current_start_idx:]
        current_position_ids = torch.cat([current_position_ids, remaining_position_ids], dim=-1)
        current_latents_mask = torch.cat([current_latents_mask, latent_mask], dim=1)
        current_visual_latents_mask = torch.cat([current_visual_latents_mask, latent_mask], dim=1)
        current_reasoning_latents_mask = torch.cat([current_reasoning_latents_mask, latent_mask], dim=1)

        preserve_eps = float(getattr(self.config, "sft_preserve_epsilon", 0.0))
        need_hidden = bool(self.training and preserve_eps > 0.0)

        reasoner_outputs = reasoner(
            inputs_embeds=current_inputs_embeds,
            attention_mask=current_attention_mask,
            position_ids=current_position_ids,
            output_hidden_states=need_hidden,
        )
        logits = reasoner_outputs.logits

        preserve_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
        if need_hidden:
            # Teacher (no latents): pooled image/text representations.
            with torch.no_grad():
                teacher_outputs = reasoner(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    position_ids=base_position_ids,
                    output_hidden_states=True,
                    use_cache=False,
                )
                teacher_hidden = teacher_outputs.hidden_states[-1]

            image_mask = torch.zeros_like(attention_mask, dtype=torch.bool)
            if getattr(self, "is_vlm", False):
                try:
                    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
                except Exception:
                    image_pad_id = None
                if image_pad_id is not None and isinstance(image_pad_id, int) and image_pad_id >= 0:
                    image_mask = (input_ids == image_pad_id) & attention_mask.bool()
            text_mask = attention_mask.bool() & (~image_mask)

            def _masked_mean(h: torch.Tensor, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                m_f = m.to(dtype=h.dtype).unsqueeze(-1)
                denom = m_f.sum(dim=1).clamp(min=1.0)
                pooled = (h * m_f).sum(dim=1) / denom
                valid = m_f.sum(dim=1).squeeze(-1) > 0
                return pooled, valid

            t_v, t_v_valid = _masked_mean(teacher_hidden, image_mask)
            t_r, t_r_valid = _masked_mean(teacher_hidden, text_mask)

            student_hidden = reasoner_outputs.hidden_states[-1]
            z_v, z_v_valid = _masked_mean(student_hidden, current_visual_latents_mask)
            z_r, z_r_valid = _masked_mean(student_hidden, current_reasoning_latents_mask)

            margin = float(getattr(self.config, "sft_preserve_margin", 0.2))
            neg_terms = []
            if bool(t_r_valid.any().item()) and bool(z_v_valid.any().item()):
                valid = t_r_valid & z_v_valid
                sim = F.cosine_similarity(z_v[valid], t_r[valid], dim=-1)
                neg_terms.append(F.relu(sim - margin).mean())
            if bool(t_v_valid.any().item()) and bool(z_r_valid.any().item()):
                valid = t_v_valid & z_r_valid
                sim = F.cosine_similarity(z_r[valid], t_v[valid], dim=-1)
                neg_terms.append(F.relu(sim - margin).mean())
            l_neg = torch.stack(neg_terms).mean() if neg_terms else preserve_loss

            l_sep = preserve_loss
            if bool(z_v_valid.any().item()) and bool(z_r_valid.any().item()):
                valid = z_v_valid & z_r_valid
                sim = F.cosine_similarity(z_v[valid], z_r[valid], dim=-1)
                l_sep = torch.abs(sim).mean()

            preserve_loss = preserve_eps * (l_neg + l_sep)
        
        # Identify valid positions in logits (positions that should contribute to loss)
        shifted = torch.zeros_like(current_latents_mask)
        shifted[:, :-1] = current_latents_mask[:, 1:]
        valid_mask = ~shifted
        
        valid_logits = logits[valid_mask].view(logits.size(0), -1, logits.size(2))  
        # assert shifted.sum() == current_latents_mask.sum()
        # assert valid_logits.shape[:2] == input_ids.shape
        return valid_logits, preserve_loss

    def _sample_injector_policy_actions(
        self,
        input_ids: torch.LongTensor,
        sentence_augment_count: torch.LongTensor,
    ) -> torch.LongTensor:
        tokenizer = self.tokenizer
        delimiters = self.delimiters
        max_augment_num = self.config.max_reasoning_aug_num
        device = input_ids.device
        batch_size = input_ids.size(0)

        actions = torch.full((batch_size,), -100, dtype=torch.long, device=device)
        eligible = self._check_ends_with_delimiter(input_ids, tokenizer, delimiters).squeeze(1)
        eligible = eligible & (sentence_augment_count < max_augment_num)
        eligible_indices = eligible.nonzero(as_tuple=True)[0]
        if eligible_indices.numel() == 0:
            return actions

        budgets = list(getattr(self, "router_action_budgets", None) or [])
        if not budgets:
            budgets = list(getattr(self.config, "reasoning_latents_budgets", None) or [])
        if not budgets:
            budgets = [4, 8, 16]
        budgets = [int(x) for x in budgets]
        source = getattr(self.config, "reasoning_latents_source", "reasoning")
        visual_prob = float(getattr(self.config, "reasoning_latents_visual_prob", 0.5))
        if source not in {"reasoning", "visual", "alternate", "random"}:
            raise ValueError(f"Unsupported reasoning_latents_source={source!r}")

        for idx in eligible_indices.tolist():
            if source == "reasoning":
                is_visual = False
            elif source == "visual":
                is_visual = True
            elif source == "alternate":
                is_visual = (int(sentence_augment_count[idx].item()) % 2 == 0)
            else:
                is_visual = (random.random() < visual_prob)

            budget_idx = random.randrange(len(budgets))
            actions[idx] = budget_idx if is_visual else len(budgets) + budget_idx

        return actions

    def compute_completion_logps_with_actions(
        self,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        prompt_len: int,
        augmentation_mask: torch.LongTensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        assert input_ids.shape == attention_mask.shape
        assert input_ids.size(1) == prompt_len + augmentation_mask.size(1)

        reasoner = self.reasoner
        injector = self.injector
        device = self.device
        embeds_dtype = reasoner.get_input_embeddings().weight.dtype
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        augmentation_mask = augmentation_mask.to(device)
        if self.is_vlm and pixel_values is not None:
            pixel_values = pixel_values.to(device)
        if self.is_vlm and image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(device)

        inputs_embeds = self._build_inputs_embeds(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        base_position_ids = self._build_position_ids(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
        )
        budgets = list(getattr(self, "router_action_budgets", None) or [4, 8, 16])
        budgets = [int(x) for x in budgets]
        completion_len = augmentation_mask.size(1)
        per_sample_logps = []

        tokenizer = getattr(self.processing_class, "tokenizer", self.tokenizer)
        assist_ids = tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)

        for b in range(input_ids.size(0)):
            sample_ids = input_ids[b : b + 1]
            sample_attention = attention_mask[b : b + 1]
            sample_embeds = inputs_embeds[b : b + 1]
            if base_position_ids.dim() == 3:
                sample_pos = base_position_ids[:, b : b + 1, :]
            else:
                sample_pos = base_position_ids[b : b + 1]

            prompt_embeds = sample_embeds[:, :prompt_len]
            prompt_attention = sample_attention[:, :prompt_len]
            prompt_pos = sample_pos[..., :prompt_len]

            insert_idx = prompt_len
            if assist_ids:
                seq = sample_ids[0, :prompt_len].tolist()
                last = -1
                for j in range(len(seq) - len(assist_ids) + 1):
                    if seq[j : j + len(assist_ids)] == assist_ids:
                        last = j
                if last != -1:
                    insert_idx = last

            pre_embeds = prompt_embeds[:, :insert_idx]
            post_embeds = prompt_embeds[:, insert_idx:]
            pre_attention = prompt_attention[:, :insert_idx]
            post_attention = prompt_attention[:, insert_idx:]
            if prompt_pos.dim() == 3:
                pre_pos = prompt_pos[:, :, :insert_idx]
                post_pos = prompt_pos[:, :, insert_idx:]
            else:
                pre_pos = prompt_pos[:, :insert_idx]
                post_pos = prompt_pos[:, insert_idx:]

            injector_inputs = self.reasoner_to_injector(pre_embeds)
            injector_hidden, latent_attention, _ = injector.augment_visual(
                injector_inputs, pre_attention, pre_pos
            )
            latent_embeds = self.injector_to_reasoner(injector_hidden)
            latent_pos = self._extend_position_ids(pre_pos, latent_embeds.size(1))
            if post_pos.numel() > 0:
                post_pos = post_pos + latent_embeds.size(1)

            current_embeds = torch.cat([pre_embeds, latent_embeds, post_embeds], dim=1).to(dtype=embeds_dtype)
            current_attention = torch.cat([pre_attention, latent_attention, post_attention], dim=1)
            current_pos = torch.cat([pre_pos, latent_pos, post_pos], dim=-1)

            logit_indices = []
            for j in range(completion_len):
                action_id = int(augmentation_mask[b, j].item())
                if action_id != -100 and bool(sample_attention[0, prompt_len + j].item()):
                    budget_idx = action_id % len(budgets)
                    token_num = int(budgets[budget_idx])
                    is_visual = action_id < len(budgets)

                    injector_inputs = self.reasoner_to_injector(current_embeds)
                    if is_visual:
                        k = min(token_num, injector.visual_latents_num)
                        injector_hidden, latent_attention, _ = injector.augment_visual_k(
                            injector_inputs, current_attention, current_pos, k
                        )
                    else:
                        k = min(token_num, injector.reasoning_latents_num)
                        injector_hidden, latent_attention, _ = injector.augment_reasoning_k(
                            injector_inputs, current_attention, current_pos, k
                        )
                    latent_embeds = self.injector_to_reasoner(injector_hidden)
                    latent_pos = self._extend_position_ids(current_pos, latent_embeds.size(1))
                    current_embeds = torch.cat([current_embeds, latent_embeds], dim=1)
                    current_attention = torch.cat([current_attention, latent_attention], dim=1)
                    current_pos = torch.cat([current_pos, latent_pos], dim=-1)

                logit_indices.append(current_embeds.size(1) - 1)

                token_embeds = sample_embeds[:, prompt_len + j : prompt_len + j + 1]
                token_attention = sample_attention[:, prompt_len + j : prompt_len + j + 1]
                token_pos = self._extend_position_ids(current_pos, 1)
                current_embeds = torch.cat([current_embeds, token_embeds], dim=1)
                current_attention = torch.cat([current_attention, token_attention], dim=1)
                current_pos = torch.cat([current_pos, token_pos], dim=-1)

            outputs = reasoner(
                inputs_embeds=current_embeds,
                attention_mask=current_attention,
                position_ids=current_pos,
                output_hidden_states=False,
                use_cache=False,
            )
            logits = outputs.logits[:, logit_indices, :]
            target_ids = sample_ids[:, prompt_len : prompt_len + completion_len]
            logps = F.log_softmax(logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            per_sample_logps.append(logps)

        return torch.cat(per_sample_logps, dim=0)
    
    def _instructional_forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,   
        **kwargs
    ) -> tuple[torch.FloatTensor, torch.LongTensor]:
        """
        Forward pass for one multimodal SFT sample.

        This method is used for instruction-following tasks (SFT), where the input
        consists of a single instruction and the corresponding labels. It directly
        delegates to the single-turn forward method `_forward`.

        Args:
            input_ids (torch.Tensor): Tensor of shape (batch_size, seq_len) containing input token IDs.
            attention_mask (torch.Tensor): Tensor indicating padding positions.
            labels (torch.Tensor): Tensor containing the target labels for supervised fine-tuning.
            **kwargs: Additional keyword arguments passed to `_forward`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: 
                - logits: The output logits from the model for each input token.
                - labels: The same as input labels, used for loss computation.
        """
        logits, preserve_loss = self._forward(input_ids, attention_mask, labels, **kwargs)
        # Labels already contain the multimodal SFT supervision mask from the collator.
        return logits, labels, preserve_loss

    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        **kwargs
    ) -> DLMROutputWithPast:
        # Ensure labels are provided, required for training the reasoning processor
        assert labels is not None, "Reasoning Processor requires input labels for training"
        
        # Multimodal SFT uses collator-provided supervision masks directly.
        forward_func = self._instructional_forward
        
        batch_size = 1  # Currently process one sequence per batch
        iter_num = input_ids.size(0) // batch_size

        # Forward pass per batch
        logits, supervised_labels, preserve_losses = [], [], []
        for i in range(iter_num):
            batch_input_ids = input_ids[i * batch_size: (i + 1) * batch_size]
            batch_attention_mask = attention_mask[i * batch_size: (i + 1) * batch_size]
            batch_labels = labels[i * batch_size: (i + 1) * batch_size]

            # Call the multimodal SFT forward function.
            batch_logits, batch_supervised_labels, batch_preserve_loss = forward_func(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_mask,
                labels=batch_labels,
                **kwargs
            )
            logits.append(batch_logits)
            supervised_labels.append(batch_supervised_labels)
            preserve_losses.append(batch_preserve_loss)
        
        # Concatenate results from all batches
        all_logits = torch.concat(logits, dim=0)
        all_labels = torch.concat(supervised_labels, dim=0)

        # Compute causal language modeling loss (shifted by one)
        shift_logits = all_logits[..., :-1, :].contiguous()
        shift_labels = all_labels[..., 1:].contiguous()
        # assert shift_logits.shape[:-1] == shift_labels.shape
        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        if preserve_losses:
            preserve = torch.stack([x.to(loss.dtype) for x in preserve_losses]).mean()
            loss = loss + preserve
        if self.training:
            # Stage2 SFT samples can choose different latent banks per rank. Keep both
            # latent banks attached to autograd so DDP/ZeRO sees a consistent graph.
            loss = loss + 0.0 * (
                self.injector.visual_query_latents.sum() + self.injector.reasoning_query_latents.sum()
            )

        # Return model outputs
        outputs = DLMROutputWithPast(loss=loss, logits=all_logits)
        outputs.supervised_labels = all_labels  # Positions in input_ids that are supervised
        return outputs

    @torch.no_grad()
    def generate(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor,
        generation_config: GenerationConfig = None, 
        return_augmentation_mask: bool = False,
        use_injector_policy: bool = False,
        **kwargs
    ) -> Union[torch.LongTensor, tuple[torch.LongTensor, torch.LongTensor]]: 
        
        tokenizer = self.tokenizer
        reasoner = self.reasoner
        injector = self.injector
        max_augment_num = self.config.max_reasoning_aug_num
        invalid_token_id = -100
        self._maybe_warn_missing_images(
            input_ids=input_ids,
            pixel_values=kwargs.get("pixel_values"),
            image_grid_thw=kwargs.get("image_grid_thw"),
            stage="generate",
        )

        # preproecess inputs
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        pixel_values = kwargs.get("pixel_values")
        image_grid_thw = kwargs.get("image_grid_thw")
        if self.is_vlm and pixel_values is not None:
            pixel_values = pixel_values.to(self.device)
        if self.is_vlm and image_grid_thw is not None:
            image_grid_thw = image_grid_thw.to(self.device)
        if generation_config is None:
            raise ValueError("DLMRModel.generate requires a GenerationConfig (got None).")

        max_new_tokens = generation_config.max_new_tokens
        do_sample = bool(getattr(generation_config, "do_sample", False))
        temperature = getattr(generation_config, "temperature", None)
        if temperature is None:
            temperature = 1.0
        temperature = float(temperature)
        pad_token_id = tokenizer.pad_token_id
        eos_token_id = tokenizer.eos_token_id
        prompt_len = input_ids.size(1)

        inputs_embeds = self._build_inputs_embeds(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        B, _, hidden_size = inputs_embeds.shape
        device = inputs_embeds.device
        
        # --- generation loop ---
        current_inputs_embeds = inputs_embeds
        current_attention_mask = attention_mask
        current_position_ids = self._build_position_ids(
            input_ids=input_ids,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
        )
        current_input_ids = input_ids
        current_cache: DynamicCache = None

        # Generation Loop Initialization
        sentence_augment_count = torch.zeros(B, dtype=torch.int, device=device)
        
        # NOTE - Whether to call the router and insert latent memory before generating the token at this position
        # - augmentation_pos[b][i] == -100: no router action sampled at this step
        # - augmentation_pos[b][i] in [0..(2*len(budgets)-1)]: router action id (Visual/Reasoning × budgets)
        augmentation_pos = torch.full((B, max_new_tokens), fill_value=invalid_token_id, device=device) 

        for i in range(max_new_tokens):
            
            if current_position_ids.dim() == 3:
                assert current_inputs_embeds.shape[:2] == current_attention_mask.shape == current_position_ids.shape[1:]
            else:
                assert current_inputs_embeds.shape[:2] == current_attention_mask.shape == current_position_ids.shape

            # Prompt-end injection is always Visual and does not participate in routing.
            if i == 0:
                augmentation_pos[:, i] = invalid_token_id
                augment_decision = torch.full((B,), fill_value=invalid_token_id, dtype=torch.long, device=device)

                # Apply prompt augmentation at the true prompt-end (before the assistant marker).
                # If we append memory tokens after the assistant marker, the next-token prediction is made from the
                # last memory token, which can degenerate (e.g. immediate EOS). Inserting before the assistant marker
                # keeps the last token a real token while still exposing memory tokens to generation.
                insert_idx = current_input_ids.size(1)  # fallback: append to end
                try:
                    tokenizer = getattr(self.processing_class, "tokenizer", self.tokenizer)
                    assist_ids = tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
                    if assist_ids:
                        seq0 = current_input_ids[0].tolist()
                        last = -1
                        for j in range(len(seq0) - len(assist_ids) + 1):
                            if seq0[j : j + len(assist_ids)] == assist_ids:
                                last = j
                        if last != -1:
                            insert_idx = last
                except Exception:
                    pass

                pre_embeds = current_inputs_embeds[:, :insert_idx]
                post_embeds = current_inputs_embeds[:, insert_idx:]
                pre_attn = current_attention_mask[:, :insert_idx]
                post_attn = current_attention_mask[:, insert_idx:]
                if current_position_ids.dim() == 3:
                    pre_pos = current_position_ids[:, :, :insert_idx]
                    post_pos = current_position_ids[:, :, insert_idx:]
                else:
                    pre_pos = current_position_ids[:, :insert_idx]
                    post_pos = current_position_ids[:, insert_idx:]

                injector_inputs_embeds = self.reasoner_to_injector(pre_embeds)
                injector_hidden_states, attn_mask, _ = injector.augment_visual(
                    injector_inputs_embeds, pre_attn, pre_pos
                )
                latent_inputs_embeds = self.injector_to_reasoner(injector_hidden_states)
                lat_pos = self._extend_position_ids(pre_pos, latent_inputs_embeds.size(1))

                # Shift the post segment position ids to account for inserted memory tokens.
                if post_pos.numel() > 0:
                    if post_pos.dim() == 3:
                        post_pos = post_pos + latent_inputs_embeds.size(1)
                    else:
                        post_pos = post_pos + latent_inputs_embeds.size(1)

                current_inputs_embeds = torch.cat([pre_embeds, latent_inputs_embeds, post_embeds], dim=1)
                current_attention_mask = torch.cat([pre_attn, attn_mask, post_attn], dim=1)
                if current_position_ids.dim() == 3:
                    current_position_ids = torch.cat([pre_pos, lat_pos, post_pos], dim=2)
                else:
                    current_position_ids = torch.cat([pre_pos, lat_pos, post_pos], dim=1)
                current_cache = None
                augment_indices = torch.empty((0,), dtype=torch.long, device=device)
            else:
                if (sentence_augment_count >= max_augment_num).all():
                    augment_decision = torch.full((B,), fill_value=invalid_token_id, dtype=torch.long, device=device)
                elif use_injector_policy:
                    augment_decision = self._sample_injector_policy_actions(
                        current_input_ids,
                        sentence_augment_count=sentence_augment_count,
                    )
                else:
                    augment_decision = self._should_augment(
                        current_input_ids, 
                        sentence_augment_count=sentence_augment_count, 
                        do_sample=generation_config.do_sample,
                        temperature=generation_config.temperature,
                        is_prompt=False,
                        pixel_values=pixel_values,
                        image_grid_thw=image_grid_thw,
                    )
                augmentation_pos[:, i] = augment_decision
                augment_indices = torch.where(augment_decision != invalid_token_id)[0]

            # If there are sentences to augment, apply augmentation; others remain with left padding
            if len(augment_indices) > 0:
                # Increment the augmentation count for sentences that are being augmented
                sentence_augment_count[augment_indices] += 1

                if i != 0:
                    budgets = list(getattr(self, "router_action_budgets", None) or [4, 8, 16])

                    # Build augmented sequences per action id (vectorized by grouping).
                    augmented = {}
                    for action_id in torch.unique(augment_decision[augment_indices]).tolist():
                        action_id = int(action_id)
                        group_idx = augment_indices[augment_decision[augment_indices] == action_id]
                        if group_idx.numel() == 0:
                            continue

                        budget_idx = action_id % len(budgets)
                        token_num = int(budgets[budget_idx])
                        is_visual = action_id < len(budgets)

                        cand_embeds = current_inputs_embeds[group_idx]
                        cand_attention = current_attention_mask[group_idx]
                        if current_position_ids.dim() == 3:
                            cand_pos = current_position_ids[:, group_idx, :]
                        else:
                            cand_pos = current_position_ids[group_idx]

                        injector_inputs = self.reasoner_to_injector(cand_embeds)
                        if is_visual:
                            k = min(token_num, injector.visual_latents_num)
                            injector_hidden, attn_mask, _ = injector.augment_visual_k(injector_inputs, cand_attention, cand_pos, k)
                        else:
                            k = min(token_num, injector.reasoning_latents_num)
                            injector_hidden, attn_mask, _ = injector.augment_reasoning_k(injector_inputs, cand_attention, cand_pos, k)

                        latent_embeds = self.injector_to_reasoner(injector_hidden)
                        cand_embeds = torch.cat([cand_embeds, latent_embeds], dim=1)
                        cand_attention = torch.cat([cand_attention, attn_mask], dim=1)
                        cand_lat_pos = self._extend_position_ids(cand_pos, latent_embeds.size(1))
                        if cand_pos.dim() == 3:
                            cand_pos = torch.cat([cand_pos, cand_lat_pos], dim=2)
                        else:
                            cand_pos = torch.cat([cand_pos, cand_lat_pos], dim=1)

                        augmented[action_id] = (group_idx, cand_embeds, cand_attention, cand_pos)

                    # Determine the merged length after augmentation.
                    lengths = [current_inputs_embeds.size(1)]
                    for _, cand_embeds, _, _ in augmented.values():
                        lengths.append(cand_embeds.size(1))
                    new_len = max(lengths)

                    merged_inputs_embeds = torch.zeros((B, new_len, hidden_size), device=device, dtype=current_inputs_embeds.dtype)
                    merged_attention_mask = torch.zeros((B, new_len), device=device, dtype=current_attention_mask.dtype)
                    if current_position_ids.dim() == 3:
                        merged_position_ids = torch.zeros((3, B, new_len), device=device, dtype=current_position_ids.dtype)
                    else:
                        merged_position_ids = torch.zeros((B, new_len), device=device, dtype=current_position_ids.dtype)

                    def _place(indices, inp_emb, attn, pos):
                        pad_len = new_len - inp_emb.size(1)
                        if pad_len > 0:
                            if pos.dim() == 3:
                                inp_emb, attn, _ = self._left_pad(inp_emb, attn, None, pad_len)
                                pad_pos = torch.zeros((3, indices.numel(), pad_len), device=device, dtype=pos.dtype)
                                pos = torch.cat([pad_pos, pos], dim=2)
                            else:
                                inp_emb, attn, pos = self._left_pad(inp_emb, attn, pos, pad_len)
                        merged_inputs_embeds[indices] = inp_emb
                        merged_attention_mask[indices] = attn
                        if current_position_ids.dim() == 3:
                            merged_position_ids[:, indices, :] = pos
                        else:
                            merged_position_ids[indices] = pos

                    # Place augmented groups
                    used = torch.zeros((B,), dtype=torch.bool, device=device)
                    for action_id, (idxs, inp_emb, attn, pos) in augmented.items():
                        _place(idxs, inp_emb, attn, pos)
                        used[idxs] = True

                    # Place non-augmented sequences (left-pad to new_len)
                    non_idx = torch.where(~used)[0]
                    if non_idx.numel() > 0:
                        non_emb = current_inputs_embeds[non_idx]
                        non_attn = current_attention_mask[non_idx]
                        if current_position_ids.dim() == 3:
                            non_pos = current_position_ids[:, non_idx, :]
                        else:
                            non_pos = current_position_ids[non_idx]
                        _place(non_idx, non_emb, non_attn, non_pos)

                    current_inputs_embeds = merged_inputs_embeds
                    current_attention_mask = merged_attention_mask
                    current_position_ids = merged_position_ids
                    current_cache = None

            if current_cache is not None:
                assert current_inputs_embeds.size(1) == current_cache.get_seq_length() + 1
                reasoner_inputs_embeds = current_inputs_embeds[:, -1:]
                if current_position_ids.dim() == 3:
                    reasoner_position_ids = current_position_ids[:, :, -1:]
                else:
                    reasoner_position_ids = current_position_ids[:, -1:]
            else:
                reasoner_inputs_embeds = current_inputs_embeds
                reasoner_position_ids = current_position_ids

            outputs = reasoner(
                inputs_embeds=reasoner_inputs_embeds,
                attention_mask=current_attention_mask,
                position_ids=reasoner_position_ids,
                output_hidden_states=False,
                use_cache=True,
                past_key_values=current_cache
            )
            current_inputs_embeds, current_attention_mask, current_position_ids, current_input_ids = self._append_one_step(
                outputs, 
                current_inputs_embeds, 
                current_attention_mask, 
                current_position_ids, 
                current_input_ids, 
                do_sample=do_sample,
                temperature=temperature
            )
            current_cache = outputs.past_key_values

            # If all sequences in the batch have already generated an EOS token, stop early
            if (current_input_ids[:, -1] == eos_token_id).all():
                break  

            # This is needed to properly delete outputs.logits which may be very large for first iteration
            # Otherwise a reference to outputs is kept which keeps the logits alive in the next iteration
            del outputs

        # postprocess
        new_generated_len = current_input_ids.size(1) - prompt_len
        augmentation_pos = augmentation_pos[:, :new_generated_len]
        
        self._check_generate(
            current_input_ids[:, prompt_len:],
            augmentation_pos
        )
        
        if return_augmentation_mask:
            return (current_input_ids, augmentation_pos)
        else:
            return current_input_ids
    
    @classmethod
    def from_config(cls, config_dict: dict):
        # base LLM
        model_name = config_dict.get("model_name")
        if not model_name:
            raise ValueError("model.model_name must be a local model path or Hugging Face model ID.")
        attn_impl = config_dict.get("attn_implementation", "flash_attention_2")
        if attn_impl == "flash_attention_2" and importlib.util.find_spec("flash_attn") is None:
            logging.warning("flash_attn is not installed; falling back to attn_implementation='sdpa'.")
            attn_impl = "sdpa"
        torch_dtype = torch.bfloat16

        # max augment numbers
        max_visual_aug_num = config_dict.get("max_visual_aug_num", 1)
        max_reasoning_aug_num = config_dict.get("max_reasoning_aug_num", 5)
        random_reasoning_aug = config_dict.get("random_reasoning_aug", False)
        reasoning_latents_source = config_dict.get("reasoning_latents_source", "reasoning")
        reasoning_latents_budgets = config_dict.get("reasoning_latents_budgets", [])
        reasoning_latents_visual_prob = config_dict.get("reasoning_latents_visual_prob", 0.5)
        sft_preserve_epsilon = config_dict.get("sft_preserve_epsilon", 0.0)
        sft_preserve_margin = config_dict.get("sft_preserve_margin", 0.2)
        router_action_budgets = config_dict.get("router_action_budgets", None)

        # Injector configs
        injector_config = config_dict.get("injector", {})
        visual_latents_len = injector_config.get("visual_latents_len", 8)
        reasoning_latents_len = injector_config.get("reasoning_latents_len", 8)
        injector_lora_config_dict = injector_config.get("lora_config", None)
        injector_model_name = injector_config.get("model_name") or model_name

        # Router configs
        router_config = config_dict.get("router", {})
        router_active = router_config.get("active", False)
        router_lora_config_dict = router_config.get("lora_config", None)
        router_model_name = router_config.get("model_name") or model_name

        from transformers import AutoConfig, AutoModelForVision2Seq, AutoProcessor
        base_config = AutoConfig.from_pretrained(model_name)
        base_config_dict = base_config.to_dict()
        base_config_dict.pop("model_type", None)
        base_config_dict.pop("architectures", None)
        dlmr_config = DLMRConfig(
            **base_config_dict,
            max_visual_aug_num=max_visual_aug_num,
            max_reasoning_aug_num=max_reasoning_aug_num,
            # injector
            visual_latents_len=visual_latents_len,
            reasoning_latents_len=reasoning_latents_len,
            injector_lora_config=injector_lora_config_dict,
            # router
            router_active=router_active,
            router_lora_config=router_lora_config_dict,
            random_reasoning_aug=random_reasoning_aug,
            reasoning_latents_source=reasoning_latents_source,
            reasoning_latents_budgets=reasoning_latents_budgets,
            reasoning_latents_visual_prob=reasoning_latents_visual_prob,
            sft_preserve_epsilon=sft_preserve_epsilon,
            sft_preserve_margin=sft_preserve_margin,
            router_action_budgets=router_action_budgets,
        )
        
        is_vlm = hasattr(base_config, "vision_config") or getattr(base_config, "model_type", None) in {"qwen2_5_vl"}
        if not is_vlm:
            raise ValueError("DLMR requires a vision-language backbone.")
        base_model = AutoModelForVision2Seq.from_pretrained(
            model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
        )
        base_processing_class = AutoProcessor.from_pretrained(model_name)

        if injector_model_name != model_name:
            injector_model = AutoModelForVision2Seq.from_pretrained(
                injector_model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
            )
        else:
            injector_model = base_model
        
        if router_model_name != model_name:
            router_model = AutoModelForVision2Seq.from_pretrained(
                router_model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
            )
        else:
            router_model = base_model
        
        load_model_path = config_dict.get("load_model_path", None)
        if not load_model_path:
            model = cls(
                config=dlmr_config,
                base_model=base_model, 
                base_processing_class=base_processing_class,
                injector_model=injector_model,
                router_model=router_model
            )
        else:
            model = cls.from_pretrained(
                load_model_path, 
                config=dlmr_config,
                base_model=base_model,
                base_processing_class=base_processing_class,
                injector_model=injector_model,
                router_model=router_model,
                ignore_mismatched_sizes=True,
            )

        load_latents_path = config_dict.get("load_latents_path", None)
        if load_latents_path:
            state = load_state_dict_from_safetensor(load_latents_path)
            prompt_key = "injector.visual_query_latents"
            infer_key = "injector.reasoning_query_latents"
            if prompt_key in state:
                tensor = state[prompt_key].to(device=model.injector.visual_query_latents.device, dtype=model.injector.visual_query_latents.dtype)
                if tensor.shape != model.injector.visual_query_latents.shape:
                    raise ValueError(
                        f"Latent shape mismatch for {prompt_key}: expected {tuple(model.injector.visual_query_latents.shape)}, got {tuple(tensor.shape)}"
                    )
                model.injector.visual_query_latents.data.copy_(tensor)
            if infer_key in state:
                tensor = state[infer_key].to(device=model.injector.reasoning_query_latents.device, dtype=model.injector.reasoning_query_latents.dtype)
                if tensor.shape != model.injector.reasoning_query_latents.shape:
                    raise ValueError(
                        f"Latent shape mismatch for {infer_key}: expected {tuple(model.injector.reasoning_query_latents.shape)}, got {tuple(tensor.shape)}"
                    )
                model.injector.reasoning_query_latents.data.copy_(tensor)
        
        return model
