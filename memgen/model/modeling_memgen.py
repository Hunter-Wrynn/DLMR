import logging
from typing import Union, Optional

import random
import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    GenerationConfig,
    DynamicCache
)
from transformers.modeling_utils import PreTrainedModel

from memgen.model.configuration_memgen import MemGenConfig
from memgen.model.modeling_utils import (
    MemGenOutputWithPast,
    MemGenLoraSwitchMixin,
    MemGenGenerationMixin,
)
from memgen.model.trigger import MemGenTrigger
from memgen.model.weaver import MemGenWeaver
from memgen.utils import (
    CONVERSATION_TEMPLATE,
    fix_model_parameters,
    load_state_dict_from_safetensor,
)

class MemGenModel(PreTrainedModel, MemGenLoraSwitchMixin, MemGenGenerationMixin):
    config_class = MemGenConfig
    supports_gradient_checkpointing = True

    def __init__(
        self, 
        config: MemGenConfig, 
        base_processing_class,
        base_model: PreTrainedModel, 
        weaver_model: Optional[PreTrainedModel] = None,
        trigger_model: Optional[PreTrainedModel] = None,
    ):   
        super().__init__(config)
        
        self.config = config
        
        if weaver_model is None:
            weaver_model = base_model
        if trigger_model is None:
            trigger_model = base_model

        fix_model_parameters(base_model)  
        fix_model_parameters(weaver_model)
        fix_model_parameters(trigger_model)

        weaver_model, trigger_model = self._insert_lora_adapters(
            weaver_model, config.weaver_lora_config, trigger_model, config.trigger_lora_config,
        )
        self.weaver = MemGenWeaver(
            weaver_model, config.prompt_latents_len, config.inference_latents_len, 
        )
        action_budgets = list(getattr(config, "trigger_action_budgets", None) or [])
        if not action_budgets:
            action_budgets = list(getattr(config, "inference_latents_budgets", None) or [])
        if not action_budgets:
            action_budgets = [4, 8, 16]
        self.trigger_action_budgets = [int(x) for x in action_budgets]
        self.trigger_num_actions = 2 * len(self.trigger_action_budgets)
        self.trigger = MemGenTrigger(
            trigger_model, config.trigger_active, num_actions=self.trigger_num_actions
        )
        self.reasoner = base_model
        self.processing_class = base_processing_class
        if hasattr(base_processing_class, "tokenizer"):
            self.tokenizer = base_processing_class.tokenizer
            self.is_vlm = True
        else:
            self.tokenizer = base_processing_class
            self.is_vlm = False
        
        # projection layers for mapping embeddings between reasoner and weaver
        # map reasoner input embeddings to weaver input embeddings
        reasoner_hidden_size = self.config.hidden_size
        weaver_hidden_size = weaver_model.base_model.config.hidden_size
        self.reasoner_to_weaver = nn.Linear(
            reasoner_hidden_size, weaver_hidden_size
        )
        # Map weaver hidden states to reasoner input embeddings
        self.weaver_to_reasoner = nn.Linear(
            weaver_hidden_size, reasoner_hidden_size
        )
        embed_dtype = base_model.get_input_embeddings().weight.dtype
        self.reasoner_to_weaver = self.reasoner_to_weaver.to(dtype=embed_dtype)
        self.weaver_to_reasoner = self.weaver_to_reasoner.to(dtype=embed_dtype)
        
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

        if not self.is_vlm:
            # Normalize the tokenizer's chat template
            self.tokenizer.chat_template = CONVERSATION_TEMPLATE

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        if hasattr(self.reasoner, "gradient_checkpointing_enable"):
            self.reasoner.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        if hasattr(self.weaver, "model") and hasattr(self.weaver.model, "gradient_checkpointing_enable"):
            self.weaver.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)
        if hasattr(self.trigger, "model") and hasattr(self.trigger.model, "gradient_checkpointing_enable"):
            self.trigger.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def gradient_checkpointing_disable(self):
        if hasattr(self.reasoner, "gradient_checkpointing_disable"):
            self.reasoner.gradient_checkpointing_disable()
        if hasattr(self.weaver, "model") and hasattr(self.weaver.model, "gradient_checkpointing_disable"):
            self.weaver.model.gradient_checkpointing_disable()
        if hasattr(self.trigger, "model") and hasattr(self.trigger.model, "gradient_checkpointing_disable"):
            self.trigger.model.gradient_checkpointing_disable()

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
        weaver = self.weaver
        delimiters = self.delimiters
        max_augment_num = self.config.max_inference_aug_num  # Limit the number of inference augmentation points to avoid excessive augmentation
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
        inference_inject_count = 0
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

            # Map reasoner embeddings to weaver embeddings for augmentation
            weaver_inputs_embeds = self.reasoner_to_weaver(current_inputs_embeds)

            # Determine whether this point is the end of the prompt (prompt augmentation)
            is_prompt_end_aug = (labels[:, aug_point_idx] != -100).all() and (labels[:, aug_point_idx-1] == -100).all().item()
            
            # Depending on type, use weaver to augment prompt or inference
            if is_prompt_end_aug:
                inject_is_visual = True
                weaver_hidden_states, attn_mask, pos_ids = weaver.augment_prompt(
                    weaver_inputs_embeds, current_attention_mask, current_position_ids
                )
            else:
                # Stage2 SFT: mix prompt/inference latents and subsample budgets {4,8,16}.
                source = getattr(self.config, "inference_latents_source", "inference")
                budgets = getattr(self.config, "inference_latents_budgets", []) or []
                visual_prob = float(getattr(self.config, "inference_latents_visual_prob", 0.5))

                if source not in {"inference", "prompt", "alternate", "random"}:
                    raise ValueError(f"Unsupported inference_latents_source={source!r}")

                if source == "inference":
                    use_prompt_latents = False
                elif source == "prompt":
                    use_prompt_latents = True
                elif source == "alternate":
                    use_prompt_latents = (inference_inject_count % 2 == 0)
                else:  # random
                    use_prompt_latents = (random.random() < visual_prob)

                inference_inject_count += 1
                inject_is_visual = bool(use_prompt_latents)

                k = None
                if budgets:
                    k = min(int(random.choice(list(budgets))), weaver.prompt_latents_num if use_prompt_latents else weaver.inference_latents_num)
                if use_prompt_latents:
                    if k is None:
                        weaver_hidden_states, attn_mask, pos_ids = weaver.augment_prompt(
                            weaver_inputs_embeds, current_attention_mask, current_position_ids
                        )
                    else:
                        weaver_hidden_states, attn_mask, pos_ids = weaver.augment_prompt_k(
                            weaver_inputs_embeds, current_attention_mask, current_position_ids, k
                        )
                else:
                    if k is None:
                        weaver_hidden_states, attn_mask, pos_ids = weaver.augment_inference(
                            weaver_inputs_embeds, current_attention_mask, current_position_ids
                        )
                    else:
                        weaver_hidden_states, attn_mask, pos_ids = weaver.augment_inference_k(
                            weaver_inputs_embeds, current_attention_mask, current_position_ids, k
                        )

            # Map weaver hidden states back to reasoner embeddings
            latent_inputs_embeds = self.weaver_to_reasoner(weaver_hidden_states)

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
    
    def _instructional_forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,   
        **kwargs
    ) -> tuple[torch.FloatTensor, torch.LongTensor]:
        """
        Forward pass for single-turn instructional data (no multi-turn conversation required).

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
        # For Instruction SFT, labels remain the same as input
        return logits, labels, preserve_loss

    def _conversational_forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,   
        **kwargs
    ) -> tuple[torch.FloatTensor, torch.LongTensor]:
        """
        Forward pass for conversational (multi-turn) data.

        Multi-turn forward is constructed by sequentially calling the single-turn forward
        for each conversation turn. Latents inserted in turn i-1 are not visible to turn i.

        Args:
            input_ids (torch.Tensor): Input token IDs, shape (1, seq_len). Batch size must be 1.
            attention_mask (torch.Tensor): Attention mask for input tokens.
            labels (torch.Tensor): Target labels for supervised fine-tuning (-100 for ignore positions).
            **kwargs: Additional arguments passed to `_forward`.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - all_logits: Logits for the entire sequence, with zeros for unsupervised positions.
                - all_labels: Labels for the entire sequence, with -100 for unsupervised positions.
        """
        assert input_ids.shape[0] == 1, "Conversational SFT currently only supports batch_size = 1"
        seq_len = input_ids.shape[1]
        vocab_size = self.config.vocab_size
        device = input_ids.device

        # Identify single-turn segments within the conversation based on labels
        label_row = labels[0]
        should_supervise = label_row != -100
        if not should_supervise.any():
            raise ValueError("At least one completion segment is required")

        # Compute the start and end indices of valid supervised segments
        valid_mask = should_supervise.int()
        diff = torch.diff(torch.cat([torch.tensor([0], device=device), valid_mask]))
        valid_starts = (diff == 1).nonzero(as_tuple=True)[0].tolist()  # Transition 0 -> 1
        ends = (diff == -1).nonzero(as_tuple=True)[0].tolist()          # Transition 1 -> 0
        if len(ends) < len(valid_starts):
            ends.append(seq_len)
        assert len(valid_starts) == len(ends)
        
        # Build triplets (start of previous segment, start of supervised segment, end of supervised segment)
        triplets = []
        start = 0
        for s, e in zip(valid_starts, ends):
            triplets.append((start, s, e))
            start = e
        
        # If there are more segments than allowed, randomly select self.max_prompt_aug_num segments
        if len(triplets) <= self.config.max_prompt_aug_num:
            select_turns = [1] * len(triplets)
        else:
            triplets_num = len(triplets)
            selected_indices = set(random.sample(range(triplets_num), self.config.max_prompt_aug_num))
            select_turns = [1 if i in selected_indices else 0 for i in range(triplets_num)]

        # Initialize tensors to store logits and labels for the entire sequence
        all_logits = torch.zeros(1, seq_len, vocab_size, device=device)
        all_labels = torch.full((1, seq_len), -100, device=device)
        preserve_loss_total = torch.zeros((), device=device, dtype=torch.float32)

        # Loop over each conversation turn and perform single-turn forward if supervised
        for triplet, should_supervise in zip(triplets, select_turns):
            start, valid_start, end = triplet
            if should_supervise:
                cur_input_ids = input_ids[0, :end].unsqueeze(0)
                cur_attention = attention_mask[0, :end].unsqueeze(0)
                # cur_labels only used for _forward, does not represent the true supervision range
                cur_labels = labels[0, :end].clone().unsqueeze(0)
                cur_labels[0, :valid_start] = -100  # Mask tokens before supervision start

                # Single-turn forward for the current conversation segment
                logits, preserve_loss = self._forward(cur_input_ids, cur_attention, cur_labels, **kwargs)
                preserve_loss_total = preserve_loss_total + preserve_loss.to(preserve_loss_total.dtype)
                
                # Update overall logits and labels with the results of this segment
                all_logits[0, start:end, :] = logits[0, start:end, :]
                all_labels[0, start:end] = labels[0, start:end]

        # Return logits and labels:
        # - supervised positions retain computed logits and original labels
        # - unsupervised positions have logits = 0 and labels = -100
        return all_logits, all_labels, preserve_loss_total

    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        **kwargs
    ) -> MemGenOutputWithPast:  
        tokenizer = self.tokenizer

        # Ensure labels are provided, required for training the reasoning processor
        assert labels is not None, "Reasoning Processor requires input labels for training"
        
        # Determine whether the input is single-turn (instruction) or multi-turn (conversation)
        forward_func = self._instructional_forward
        if not self.is_vlm and self._is_conversation(input_ids, tokenizer):
            # For conversational data, mask assistant tokens in labels
            labels = self._postprocess_assistant_labels(input_ids, labels, tokenizer)
            forward_func = self._conversational_forward
        
        batch_size = 1  # Currently process one sequence per batch
        iter_num = input_ids.size(0) // batch_size

        # Forward pass per batch
        logits, supervised_labels, preserve_losses = [], [], []
        for i in range(iter_num):
            batch_input_ids = input_ids[i * batch_size: (i + 1) * batch_size]
            batch_attention_mask = attention_mask[i * batch_size: (i + 1) * batch_size]
            batch_labels = labels[i * batch_size: (i + 1) * batch_size]

            # Call the appropriate forward function (instruction or conversation)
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

        # Return model outputs
        outputs = MemGenOutputWithPast(loss=loss, logits=all_logits)
        outputs.supervised_labels = all_labels  # Positions in input_ids that are supervised
        return outputs

    @torch.no_grad()
    def generate(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor,
        generation_config: GenerationConfig = None, 
        return_augmentation_mask: bool = False,
        **kwargs
    ) -> Union[torch.LongTensor, tuple[torch.LongTensor, torch.LongTensor]]: 
        
        tokenizer = self.tokenizer
        reasoner = self.reasoner
        weaver = self.weaver
        max_augment_num = self.config.max_inference_aug_num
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
            raise ValueError("MemGenModel.generate requires a GenerationConfig (got None).")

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
        
        # NOTE - Whether to call the trigger and insert latent memory before generating the token at this position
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

                weaver_inputs_embeds = self.reasoner_to_weaver(pre_embeds)
                weaver_hidden_states, attn_mask, _ = weaver.augment_prompt(
                    weaver_inputs_embeds, pre_attn, pre_pos
                )
                latent_inputs_embeds = self.weaver_to_reasoner(weaver_hidden_states)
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
                    budgets = list(getattr(self, "trigger_action_budgets", None) or [4, 8, 16])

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

                        weaver_inputs = self.reasoner_to_weaver(cand_embeds)
                        if is_visual:
                            k = min(token_num, weaver.prompt_latents_num)
                            weaver_hidden, attn_mask, _ = weaver.augment_prompt_k(weaver_inputs, cand_attention, cand_pos, k)
                        else:
                            k = min(token_num, weaver.inference_latents_num)
                            weaver_hidden, attn_mask, _ = weaver.augment_inference_k(weaver_inputs, cand_attention, cand_pos, k)

                        latent_embeds = self.weaver_to_reasoner(weaver_hidden)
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
        attn_impl = config_dict.get("attn_implementation", "flash_attention_2")
        torch_dtype = torch.bfloat16

        # max augment numbers
        max_prompt_aug_num = config_dict.get("max_prompt_aug_num", 1)
        max_inference_aug_num = config_dict.get("max_inference_aug_num", 5)
        random_inference_aug = config_dict.get("random_inference_aug", False)
        inference_latents_source = config_dict.get("inference_latents_source", "inference")
        inference_latents_budgets = config_dict.get("inference_latents_budgets", [])
        inference_latents_visual_prob = config_dict.get("inference_latents_visual_prob", 0.5)
        sft_preserve_epsilon = config_dict.get("sft_preserve_epsilon", 0.0)
        sft_preserve_margin = config_dict.get("sft_preserve_margin", 0.2)
        trigger_action_budgets = config_dict.get("trigger_action_budgets", None)

        # Weaver configs
        weaver_config = config_dict.get("weaver", {})
        prompt_latents_len = weaver_config.get("prompt_latents_len", 8)
        inference_latents_len = weaver_config.get("inference_latents_len", 8)
        weaver_lora_config_dict = weaver_config.get("lora_config", None)
        weaver_model_name = weaver_config.get("model_name", None)

        # Trigger configs
        trigger_config = config_dict.get("trigger", {})
        trigger_active = trigger_config.get("active", False)
        trigger_lora_config_dict = trigger_config.get("lora_config", None)
        trigger_model_name = trigger_config.get("model_name", None)

        # 构造 MemGenConfig
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForVision2Seq, AutoProcessor, AutoTokenizer
        base_config = AutoConfig.from_pretrained(model_name)
        memgen_config = MemGenConfig.from_pretrained(
            model_name, 

            max_prompt_aug_num=max_prompt_aug_num,
            max_inference_aug_num=max_inference_aug_num,
            # weaver
            prompt_latents_len=prompt_latents_len,
            inference_latents_len=inference_latents_len,
            weaver_lora_config=weaver_lora_config_dict,
            # trigger
            trigger_active=trigger_active,
            trigger_lora_config=trigger_lora_config_dict,
            random_inference_aug=random_inference_aug
            ,
            inference_latents_source=inference_latents_source,
            inference_latents_budgets=inference_latents_budgets,
            inference_latents_visual_prob=inference_latents_visual_prob,
            sft_preserve_epsilon=sft_preserve_epsilon,
            sft_preserve_margin=sft_preserve_margin,
            trigger_action_budgets=trigger_action_budgets,
        )
        
        is_vlm = hasattr(base_config, "vision_config") or getattr(base_config, "model_type", None) in {"qwen2_5_vl"}
        if is_vlm:
            base_model = AutoModelForVision2Seq.from_pretrained(
                model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
            )
            base_processing_class = AutoProcessor.from_pretrained(model_name)
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
            )
            base_processing_class = AutoTokenizer.from_pretrained(model_name)

        if weaver_model_name != model_name:
            if is_vlm:
                weaver_model = AutoModelForVision2Seq.from_pretrained(
                    weaver_model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
                )
            else:
                weaver_model = AutoModelForCausalLM.from_pretrained(
                    weaver_model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
                )
        else:
            weaver_model = base_model
        
        if trigger_model_name != model_name:
            if is_vlm:
                trigger_model = AutoModelForVision2Seq.from_pretrained(
                    trigger_model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
                )
            else:
                trigger_model = AutoModelForCausalLM.from_pretrained(
                    trigger_model_name, torch_dtype=torch_dtype, attn_implementation=attn_impl
                )
        else:
            trigger_model = base_model
        
        load_model_path = config_dict.get("load_model_path", None)
        if not load_model_path:
            model = cls(
                config=memgen_config, 
                base_model=base_model, 
                base_processing_class=base_processing_class,
                weaver_model=weaver_model,
                trigger_model=trigger_model
            )
        else:
            model = cls.from_pretrained(
                load_model_path, 
                config=memgen_config,
                base_model=base_model,
                base_processing_class=base_processing_class,
                weaver_model=weaver_model,
                trigger_model=trigger_model,
                ignore_mismatched_sizes=True,
            )

        load_latents_path = config_dict.get("load_latents_path", None)
        if load_latents_path:
            state = load_state_dict_from_safetensor(load_latents_path)
            prompt_key = "weaver.prompt_query_latents"
            infer_key = "weaver.inference_query_latents"
            if prompt_key in state:
                tensor = state[prompt_key].to(device=model.weaver.prompt_query_latents.device, dtype=model.weaver.prompt_query_latents.dtype)
                if tensor.shape != model.weaver.prompt_query_latents.shape:
                    raise ValueError(
                        f"Latent shape mismatch for {prompt_key}: expected {tuple(model.weaver.prompt_query_latents.shape)}, got {tuple(tensor.shape)}"
                    )
                model.weaver.prompt_query_latents.data.copy_(tensor)
            if infer_key in state:
                tensor = state[infer_key].to(device=model.weaver.inference_query_latents.device, dtype=model.weaver.inference_query_latents.dtype)
                if tensor.shape != model.weaver.inference_query_latents.shape:
                    raise ValueError(
                        f"Latent shape mismatch for {infer_key}: expected {tuple(model.weaver.inference_query_latents.shape)}, got {tuple(tensor.shape)}"
                    )
                model.weaver.inference_query_latents.data.copy_(tensor)
        
        return model
