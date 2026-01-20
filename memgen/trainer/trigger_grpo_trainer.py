from trl import GRPOTrainer, GRPOConfig
from trl.data_utils import maybe_apply_chat_template 
from trl.models import unwrap_model_for_generation, create_reference_model   
from trl.trainer.utils import selective_log_softmax
from transformers import (
    PreTrainedModel, 
    PreTrainedTokenizerBase, 
    TrainerCallback
)
from peft import PeftConfig

from typing import Union, Callable, Optional, Any
from contextlib import nullcontext
from pathlib import Path
import logging
import json
from PIL import Image
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import Dataset
from accelerate.utils import gather_object

from interactions.base_interaction import InteractionDataProto
from interactions.tensor_utils import TensorHelper, TensorConfig

from memgen.trainer.utils import (
    nanstd, 
    nanmax, 
    nanmin, 
    generate_position_ids
)
from memgen.model.modeling_memgen import MemGenModel

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]

class TriggerGRPOTrainer(GRPOTrainer):
    def __init__(
        self,
        model: MemGenModel,
        processing_class: PreTrainedTokenizerBase,
        train_dataset: Dataset,
        eval_dataset: Dataset,
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        reward_processing_classes: Optional[Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]] = None,
        args: Optional[GRPOConfig] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None),
        peft_config: Optional[PeftConfig] = None,
        image_root: Optional[str] = None,
    ):        
        # NOTE - Gradient accumulation requires scaled loss. Normally, loss scaling in the parent class depends on whether the
        # model accepts loss-related kwargs. Since we compute our own loss, this check is irrelevant. We set
        # self.model_accepts_loss_kwargs to False to enable scaling.
        self.model_accepts_loss_kwargs = False

        super().__init__(
            model=model,
            args=args,
            reward_funcs=reward_funcs,
            reward_processing_classes=reward_processing_classes,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config
        )

        # GRPO requires stochastic rollouts to obtain within-prompt reward variance; otherwise
        # std_grouped_rewards becomes ~0 and advantages collapse to 0 (loss/grad_norm = 0).
        if hasattr(self, "generation_config") and self.generation_config is not None:
            self.generation_config.do_sample = True

        if not hasattr(self, "max_prompt_length"):
            self.max_prompt_length = getattr(self.args, "max_prompt_length", None)
        if not hasattr(self, "max_completion_length"):
            self.max_completion_length = getattr(self.args, "max_completion_length", None)
        if not hasattr(self, "temperature"):
            self.temperature = getattr(self.args, "temperature", None)
        if hasattr(self, "generation_config") and self.generation_config is not None and self.temperature is not None:
            self.generation_config.temperature = self.temperature
        if not hasattr(self, "num_generations"):
            self.num_generations = getattr(self.args, "num_generations", 1)
        if not hasattr(self, "num_iterations"):
            self.num_iterations = getattr(self.args, "num_iterations", 1)
        if not hasattr(self, "beta"):
            self.beta = getattr(self.args, "beta", 0.0)
        if not hasattr(self, "loss_type"):
            self.loss_type = getattr(self.args, "loss_type", "grpo")

        self.image_root = Path(image_root) if image_root else None
        self.blank_image_path: Optional[Path] = None
        if self.image_root is not None:
            default_blank = self.image_root / "WeMath/blank_image.png"
            if default_blank.exists():
                self.blank_image_path = default_blank
            else:
                matches = list(self.image_root.rglob("blank_image.png"))
                self.blank_image_path = matches[0] if matches else None
        self.max_blank_image_warnings: int = 20
        self._blank_image_warning_count: int = 0

        # If PEFT configuration is not provided, create a reference model based on the initial model.
        ref_model = create_reference_model(model.trigger)
        self.ref_model = self.accelerator.prepare_model(ref_model, evaluation_mode=True)
        pad_token_id = getattr(self.processing_class, "pad_token_id", None)
        if pad_token_id is None and hasattr(self.processing_class, "tokenizer"):
            pad_token_id = self.processing_class.tokenizer.pad_token_id
        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=pad_token_id,
            max_prompt_length=self.max_prompt_length,
            max_obs_length=None,
            max_start_length=None
        ))

    def _maybe_warn_blank_image(self, part: dict, resolved_path: Path, reason: str) -> None:
        if self._blank_image_warning_count >= self.max_blank_image_warnings:
            return
        self._blank_image_warning_count += 1
        logging.warning(
            "Using blank image fallback (%s): resolved_path=%s, part=%s",
            reason,
            str(resolved_path),
            json.dumps(part, ensure_ascii=False),
        )

    def _normalize_messages_and_load_images(
        self, messages: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[Image.Image]]:
        if self.image_root is None:
            raise ValueError("image_root must be provided for multimodal GRPO.")

        images: list[Image.Image] = []
        normalized: list[dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", [])
            if content is None:
                content = []
            if not isinstance(content, list):
                content = list(content)

            new_content: list[dict[str, Any]] = []
            for part in content:
                part = dict(part) if isinstance(part, dict) else part
                if not isinstance(part, dict):
                    continue
                part_type = part.get("type")

                if part_type == "image_url" or (part_type is None and part.get("image_url")):
                    url_info = part.get("image_url") or {}
                    rel_path = url_info.get("url")
                    if not rel_path:
                        if self.blank_image_path is None:
                            raise FileNotFoundError(
                                f"Missing image_url.url and no blank_image.png under {self.image_root}"
                            )
                        img_path = self.blank_image_path
                        self._maybe_warn_blank_image(part, img_path, reason="missing image_url.url")
                    else:
                        img_path = self.image_root / rel_path
                        if not img_path.exists():
                            if self.blank_image_path is None:
                                raise FileNotFoundError(f"Image not found: {img_path}")
                            self._maybe_warn_blank_image(part, self.blank_image_path, reason=f"missing file: {rel_path}")
                            img_path = self.blank_image_path
                    image = Image.open(img_path).convert("RGB")
                    images.append(image)
                    new_content.append({"type": "image", "image": str(img_path)})
                    continue

                if part_type == "image":
                    img_path = Path(part.get("image", ""))
                    if not img_path.is_absolute():
                        img_path = self.image_root / img_path
                    if not img_path.exists():
                        if self.blank_image_path is None:
                            raise FileNotFoundError(f"Image not found: {img_path}")
                        self._maybe_warn_blank_image(part, self.blank_image_path, reason=f"missing file: {str(img_path)}")
                        img_path = self.blank_image_path
                    image = Image.open(img_path).convert("RGB")
                    images.append(image)
                    new_content.append({"type": "image", "image": str(img_path)})
                    continue

                if part_type == "text" or (part_type is None and part.get("text") is not None):
                    text = part.get("text") or ""
                    new_content.append({"type": "text", "text": text})
                    continue

            normalized.append({"role": role, "content": new_content})

        return normalized, images

    @staticmethod
    def _extract_prompt_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        prompt_messages: list[dict[str, Any]] = []
        for message in messages or []:
            if message.get("role") == "assistant":
                break
            prompt_messages.append(message)
        return prompt_messages

    def _build_prompt_inputs(self, inputs: list[dict[str, Union[torch.Tensor, Any]]]) -> tuple[list[str], dict[str, torch.Tensor]]:
        prompts_text: list[str] = []
        images_batch: Optional[list[list[Image.Image]]] = None
        num_images: Optional[list[int]] = None

        is_vlm = hasattr(self.processing_class, "tokenizer")
        if is_vlm:
            images_batch = []
            for example in inputs:
                messages = example.get("messages")
                if messages is None:
                    raise ValueError("Multimodal GRPO expects `messages` in dataset examples.")
                prompt_messages = self._extract_prompt_messages(messages)
                normalized_messages, images = self._normalize_messages_and_load_images(prompt_messages)
                prompt_text = self.processing_class.apply_chat_template(
                    normalized_messages, tokenize=False, add_generation_prompt=True
                )
                prompts_text.append(prompt_text)
                images_batch.append(images)
        else:
            for example in inputs:
                template_out = maybe_apply_chat_template(example, self.processing_class)
                prompt_text = template_out.get("prompt") or template_out.get("text")
                if prompt_text is None:
                    raise KeyError(f"maybe_apply_chat_template returned keys {list(template_out.keys())}, missing prompt/text")
                prompts_text.append(prompt_text)

        processor_kwargs: dict[str, Any] = dict(
            text=prompts_text,
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        )
        if images_batch is not None:
            processor_kwargs["images"] = images_batch

        if hasattr(self.processing_class, "tokenizer"):
            self.processing_class.tokenizer.padding_side = "left"

        try:
            prompt_inputs = self.processing_class(**processor_kwargs, padding_side="left")
        except TypeError:
            prompt_inputs = self.processing_class(**processor_kwargs)

        if images_batch is not None:
            num_images = [len(images) for images in images_batch]
            prompt_inputs["num_images"] = num_images

        return prompts_text, prompt_inputs

    def _set_signature_columns_if_needed(self):
        # NOTE - If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs.
        # In LatentProcessorSFTTrainer, we preprocess data, so using the model's signature columns doesn't work.
        # Instead, we set them to the columns expected by the `training_step` method, hence the override.
        pass   

    def _get_per_token_logps(
        self, 
        model,
        input_ids: torch.LongTensor, 
        attention_mask: torch.LongTensor, 
        augmentation_mask: torch.LongTensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # `model` may be wrapped by DDP/DeepSpeed; access the underlying module for attributes like `.trigger`.
        base_model = getattr(model, "module", model)
        prompt_len = attention_mask.size(1) - augmentation_mask.size(1)
        
        assert input_ids.shape == attention_mask.shape

        def _get_rope_position_ids() -> Optional[torch.Tensor]:
            if image_grid_thw is None:
                return None
            if not isinstance(image_grid_thw, torch.Tensor) or image_grid_thw.numel() == 0:
                return None
            if hasattr(base_model, "trigger"):
                trigger_obj = base_model.trigger
            else:
                trigger_obj = base_model
            peft_model = getattr(trigger_obj, "model", None)
            peft_base_model = getattr(peft_model, "base_model", None)
            inner_model = getattr(peft_base_model, "model", None)
            get_rope_index = getattr(inner_model, "get_rope_index", None)
            if callable(get_rope_index):
                position_ids, _ = get_rope_index(
                    input_ids=input_ids,
                    image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask,
                )
                return position_ids
            return None

        position_ids = _get_rope_position_ids()
        if position_ids is None:
            position_ids = generate_position_ids(attention_mask)

        if hasattr(base_model, "trigger"):
            augmentation_logits = base_model.trigger(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        else:
            raise AttributeError(
                f"TriggerGRPOTrainer expects model to have `.trigger`, got {type(base_model)}"
            )

        clipped_logits = augmentation_logits[:, prompt_len - 1 : -1]
        assert clipped_logits.shape[:-1] == augmentation_mask.shape
        
        temp_mask = augmentation_mask.clone()
        invalid_mask = (temp_mask == -100)

        # selective_log_softmax expects valid indices; replace invalid positions with 0 (will be masked out later).
        temp_mask[invalid_mask] = 0
        logps = selective_log_softmax(clipped_logits, temp_mask)
        # Keep autograd graph even when everything is invalid (avoid producing a constant tensor with no grad_fn).
        logps = logps * (~invalid_mask).to(logps.dtype)

        return logps
    
    def _generate_and_score_completions(
        self, inputs: list[dict[str, Union[torch.Tensor, Any]]]
    ) -> dict[str, Union[torch.Tensor, Any]]:
        
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"
        tokenizer = self.processing_class.tokenizer if hasattr(self.processing_class, "tokenizer") else self.processing_class

        invalid_augmentation_id = -100

        # modified: pop those keys for generation
        batch_gen_keys = []
        if "tools_kwargs" in inputs[0]:  # tool-integrated     
            batch_gen_keys.append("tools_kwargs")
        if "interaction_kwargs" in inputs[0]:  # interaction args
            batch_gen_keys.append("interaction_kwargs")
        if "agent_name" in inputs[0]:  # agent name
            batch_gen_keys.append("agent_name")    
        if "env" in inputs[0]:  
            batch_gen_keys.append("env")
        
        # build generation batch
        gen_batch = InteractionDataProto()
        for key in batch_gen_keys:  
            gen_batch.no_tensor_batch[key] = [x[key] for x in inputs]

        prompts_text, prompt_inputs = self._build_prompt_inputs(inputs)
               
        prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
        pixel_values = prompt_inputs.get("pixel_values")
        if isinstance(pixel_values, torch.Tensor) and pixel_values.numel() == 0:
            pixel_values = None
        image_grid_thw = prompt_inputs.get("image_grid_thw")
        if isinstance(image_grid_thw, torch.Tensor) and image_grid_thw.numel() == 0:
            image_grid_thw = None
        num_images = prompt_inputs.get("num_images")

        # NOTE: For Qwen2.5-VL style processors, truncating `input_ids` can cut through the expanded image tokens
        # while leaving `pixel_values/image_grid_thw` intact, which triggers a hard mismatch error at runtime.
        # Rely on dataset filtering instead of truncation for multimodal GRPO.
        if self.max_prompt_length is not None and not hasattr(self.processing_class, "tokenizer"):
            prompt_ids = prompt_ids[:, -self.max_prompt_length :]
            prompt_mask = prompt_mask[:, -self.max_prompt_length :]

        gen_batch.batch["input_ids"] = prompt_ids.to(device) 
        gen_batch.batch["attention_mask"] = prompt_mask.to(device)
        if isinstance(pixel_values, torch.Tensor):
            gen_batch.batch["pixel_values"] = pixel_values.to(device)
        if isinstance(image_grid_thw, torch.Tensor):
            gen_batch.batch["image_grid_thw"] = image_grid_thw.to(device)

        # Generate completions using either vLLM or regular generation
        if self.use_vllm:
            # First, update the vLLM weights if needed
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            # Generate completions using vLLM: gather all prompts and use them in a single call in the main process
            if self.vllm_mode == "server":
                all_prompts_text = gather_object(prompts_text)
                if self.accelerator.is_main_process:
                    # Since 'prompts' contains 'num_generations' duplicates, we first take unique prompts, and generate
                    # num_generations outputs for each one. This is faster than generating outputs for each duplicate
                    # prompt individually.
                    ordered_set_of_prompts = all_prompts_text[:: self.num_generations]
                    with profiling_context(self, "vLLM.generate"):
                        completion_ids = self.vllm_client.generate(
                            prompts=ordered_set_of_prompts,
                            n=self.num_generations,
                            repetition_penalty=self.repetition_penalty,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            top_k=-1 if self.top_k is None else self.top_k,
                            min_p=0.0 if self.min_p is None else self.min_p,
                            max_tokens=self.max_completion_length,
                            guided_decoding_regex=self.guided_decoding_regex,
                        )
                else:
                    completion_ids = [None] * len(all_prompts_text)
                # Broadcast the completions from the main process to all processes, ensuring each process receives its
                # corresponding slice.
                completion_ids = broadcast_object_list(completion_ids, from_process=0)
                process_slice = slice(
                    self.accelerator.process_index * len(prompts),
                    (self.accelerator.process_index + 1) * len(prompts),
                )
                completion_ids = completion_ids[process_slice]

            # Generate completions using colocated vLLM instances: each device holds vLLM copy and work on their own batch of prompts
            elif self.vllm_mode == "colocate":
                if self.guided_decoding_regex:
                    guided_decoding = GuidedDecodingParams(backend="outlines", regex=self.guided_decoding_regex)
                else:
                    guided_decoding = None
                sampling_params = SamplingParams(
                    n=1,  # vLLM on each GPU generates only 1 in colocate mode
                    repetition_penalty=self.repetition_penalty,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=-1 if self.top_k is None else self.top_k,
                    min_p=0.0 if self.min_p is None else self.min_p,
                    max_tokens=self.max_completion_length,
                    guided_decoding=guided_decoding,
                )

                if self.vllm_tensor_parallel_size > 1:
                    # Gather prompts from all ranks in the TP group and flatten.
                    # Each rank starts with its own prompts; after gathering, all ranks see the full group set.
                    orig_size = len(prompts_text)
                    gathered_prompts = [None for _ in range(self.vllm_tensor_parallel_size)]
                    torch.distributed.all_gather_object(gathered_prompts, prompts_text, group=self.tp_group)
                    all_prompts_text = [p for sublist in gathered_prompts for p in sublist]
                else:
                    all_prompts_text = prompts_text

                with profiling_context(self, "vLLM.generate"):
                    all_outputs = self.llm.generate(all_prompts_text, sampling_params=sampling_params, use_tqdm=False)

                completion_ids = [output.token_ids for outputs in all_outputs for output in outputs.outputs]

                if self.vllm_tensor_parallel_size > 1:
                    # Slice completions for this rank within its TP group.
                    # Each rank generates all outputs — we keep only our share.
                    local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                    tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                    completion_ids = completion_ids[tp_slice]

            # Pad the completions, and concatenate them with the prompts
            completion_ids = [torch.tensor(ids, device=device) for ids in completion_ids]
            completion_ids = pad(completion_ids, padding_value=tokenizer.pad_token_id)
            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        else:
            # Regular generation path
            with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
            ) as unwrapped_model:
                with (
                    FSDP.summon_full_params(self.model_wrapped, recurse=False)
                    if self.is_fsdp_enabled
                    else nullcontext()
                ):
                    prompt_ids = gen_batch.batch["input_ids"]
                    prompt_mask = gen_batch.batch["attention_mask"]
                    gen_kwargs = {}
                    if "pixel_values" in gen_batch.batch:
                        gen_kwargs["pixel_values"] = gen_batch.batch["pixel_values"]
                    if "image_grid_thw" in gen_batch.batch:
                        gen_kwargs["image_grid_thw"] = gen_batch.batch["image_grid_thw"]
                    prompt_completion_ids, augmentation_mask = unwrapped_model.generate(
                        prompt_ids,
                        prompt_mask,
                        generation_config=self.generation_config,
                        return_augmentation_mask=True,
                        **gen_kwargs,
                    )
                    # Compute prompt length and extract completion ids
                    prompt_length = prompt_ids.size(1)
                    prompt_ids = prompt_completion_ids[:, :prompt_length]
                    completion_ids = prompt_completion_ids[:, prompt_length:]
                    assert completion_ids.shape == augmentation_mask.shape
            
            # Mask everything after the first EOS token
            is_eos = completion_ids == tokenizer.eos_token_id
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
            completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()  
            completion_ids = torch.where(
                completion_mask.bool(),                
                completion_ids,                          
                torch.full_like(completion_ids, tokenizer.eos_token_id)
            )
            
            augmentation_valid_mask = completion_mask * (augmentation_mask != invalid_augmentation_id)
            augmentation_mask = torch.where(
                augmentation_valid_mask.bool(),         
                augmentation_mask,                 
                torch.full_like(augmentation_mask, invalid_augmentation_id)  
            )
        
        # If a truncation-based output strategy is used, 
        # then for any sequence that has not generated an EOS token, its loss will be ignored during computation.
        if self.mask_truncated_completions:
            truncated_completions = ~is_eos.any(dim=1)
            completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()
        
        # Concatenate prompt_mask with completion_mask for logit computation
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P + C)
        
        with torch.no_grad():
            # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
            # old_per_token_logps == per_token_logps, so we can skip it's computation here, and use
            # per_token_logps.detach() instead.
            if self.num_iterations > 1 or self.args.steps_per_generation > self.args.gradient_accumulation_steps:
                old_per_token_logps = self._get_per_token_logps( 
                    self.model,
                    prompt_completion_ids,
                    attention_mask,
                    augmentation_mask,
                    pixel_values=gen_batch.batch.get("pixel_values"),
                    image_grid_thw=gen_batch.batch.get("image_grid_thw"),
                )
            else:
                old_per_token_logps = None
            
            # Compute the per-token log probabilities for the reference model
            if self.beta != 0.0:
                if self.ref_model is not None:
                    ref_per_token_logps = self._get_per_token_logps(
                        self.ref_model,
                        prompt_completion_ids,
                        attention_mask,
                        augmentation_mask,
                        pixel_values=gen_batch.batch.get("pixel_values"),
                        image_grid_thw=gen_batch.batch.get("image_grid_thw"),
                    )
                else:
                    with self.accelerator.unwrap_model(self.model).disable_adapter():
                        ref_per_token_logps = self._get_per_token_logps(
                            self.model,
                            prompt_completion_ids,
                            attention_mask,
                            augmentation_mask,
                            pixel_values=gen_batch.batch.get("pixel_values"),
                            image_grid_thw=gen_batch.batch.get("image_grid_thw"),
                        )
            else: 
                ref_per_token_logps = None
        
        # Decode the generated completions
        completions_text = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        completions = completions_text

        for i in range(len(inputs)):   
            inputs[i]["augmentation_mask"] = augmentation_mask[i]

        # Convert tensor to a list of lists of token IDs. This will be passed to the reward function, avoiding the need
        # to re-tokenize completions if the reward is computed from tokens.
        completion_ids_list = [
            [id.item() for id, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
        ]
        rewards_per_func = self._calculate_rewards(inputs, prompts_text, completions, completion_ids_list)

        # Apply weights to each reward function's output and sum
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        # Stage3 pipeline: reward = accuracy_reward + efficiency_reward.
        # efficiency_reward: prefer smaller token_num, only counted when correct.
        try:
            budgets = getattr(self.model, "trigger_action_budgets", None) or [4, 8, 16]
            budgets = [int(x) for x in budgets]
            max_budget = float(max(budgets)) if budgets else 16.0
            aug_valid = augmentation_mask != invalid_augmentation_id
            if aug_valid.any():
                action_ids = augmentation_mask.clamp(min=0)
                budget_idx = (action_ids % len(budgets)).to(torch.long)
                token_nums = torch.tensor(budgets, device=device, dtype=torch.float32)[budget_idx]
                mean_token_num = (token_nums * aug_valid.float()).sum(dim=1) / aug_valid.float().sum(dim=1).clamp(min=1.0)
            else:
                mean_token_num = torch.zeros((augmentation_mask.size(0),), device=device, dtype=torch.float32)
            efficiency = 1.0 - (mean_token_num / max_budget)
            # Assume the first reward func is accuracy-like with exact 1.0 for correct.
            accuracy = rewards_per_func[:, 0].to(torch.float32)
            is_correct = accuracy >= 0.999
            efficiency_reward = efficiency * is_correct.float()
            rewards = rewards + efficiency_reward.to(rewards.dtype)
        except Exception:
            efficiency_reward = None
            mean_token_num = None

        # Compute grouped-wise rewards
        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
        is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))

        # Normalize the rewards to compute the advantages
        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
        advantages = rewards - mean_grouped_rewards
        if self.scale_rewards:
            advantages = advantages / (std_grouped_rewards + 1e-4)

        all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
        if self.use_vllm and self.vllm_mode == "server":
            process_slice = slice(
                self.accelerator.process_index * len(prompts_text),
                (self.accelerator.process_index + 1) * len(prompts_text),
            )
            advantages = advantages[process_slice]

        # Log the metrics
        if mode == "train":
            self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        # Log completion lengths, mean, min, max
        completion_lengths = completion_mask.sum(1)
        agg_completion_lengths = self.accelerator.gather(completion_lengths)
        self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())

        # Log augmentation lengths, mean, min, max
        augmentation_lengths = (augmentation_mask != invalid_augmentation_id).sum(dim=1)
        agg_augmentation_lengths = self.accelerator.gather(augmentation_lengths)
        self._metrics[mode]["augmentations/mean_length"].append(agg_augmentation_lengths.float().mean().item())
        self._metrics[mode]["augmentations/min_length"].append(agg_augmentation_lengths.float().min().item())
        self._metrics[mode]["augmentations/max_length"].append(agg_augmentation_lengths.float().max().item())

        # Identify sequences that terminated with EOS and log their lengths
        agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
        term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
        clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
        if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
            term_completion_lengths = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
        self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
        self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())
        
        # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
        for i, reward_func_name in enumerate(self.reward_func_names):
            mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
            std_rewards = nanstd(rewards_per_func[:, i]).item()
            self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_rewards)
        self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
        self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())
        self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())
        if efficiency_reward is not None:
            agg_eff = self.accelerator.gather(efficiency_reward)
            self._metrics[mode]["rewards/efficiency_reward/mean"].append(agg_eff.float().mean().item())
        if mean_token_num is not None:
            agg_tok = self.accelerator.gather(mean_token_num)
            self._metrics[mode]["router/mean_token_num"].append(agg_tok.float().mean().item())

        # Log prompt and completion texts
        self._logs["prompt"].extend(gather_object(prompts_text))
        self._logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
        self._logs["advantages"].extend(all_process_advantages.tolist())

        output = {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "augmentation_mask": augmentation_mask,
            "advantages": advantages,
            "old_per_token_logps": old_per_token_logps,
            "ref_per_token_logps": ref_per_token_logps,
        }
        if "pixel_values" in gen_batch.batch:
            output["pixel_values"] = gen_batch.batch.get("pixel_values")
        if "image_grid_thw" in gen_batch.batch:
            output["image_grid_thw"] = gen_batch.batch.get("image_grid_thw")
        if num_images is not None and "pixel_values" in gen_batch.batch and "image_grid_thw" in gen_batch.batch:
            output["num_images"] = num_images
        return output

    def _compute_loss(self, model, inputs):
        # Compute the per-token log probabilities for the model
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        augmentation_mask = inputs["augmentation_mask"]
        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        per_token_logps = self._get_per_token_logps(
            model,
            input_ids,
            attention_mask,
            augmentation_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )
        
        # Compute the KL divergence between the model and the reference model
        if self.beta != 0.0:
            ref_per_token_logps = inputs["ref_per_token_logps"]
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1
            )

        # Compute the loss
        advantages = inputs["advantages"]
        # When using num_iterations == 1 and steps_per_generation <= gradient_accumulation_steps
        # old_per_token_logps == per_token_logps, so we can skip it's computation
        # (see _generate_and_score_completions) and use per_token_logps.detach() instead.
        old_per_token_logps = (
            per_token_logps.detach() if inputs["old_per_token_logps"] is None else inputs["old_per_token_logps"]
        )
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)

        # Two-sided clipping
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl
        
        augmentation_valid_mask = (augmentation_mask != -100)
        if self.loss_type == "grpo":
            loss = ((per_token_loss * augmentation_valid_mask).sum(-1) / augmentation_valid_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * augmentation_valid_mask).sum() / augmentation_valid_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * augmentation_valid_mask).sum() / (augmentation_valid_mask.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        # Log the metrics
        mode = "train" if self.model.training else "eval"

        if self.beta != 0.0:
            mean_kl = (per_token_kl * augmentation_valid_mask).sum() / augmentation_valid_mask.sum()
            self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())

        # Compute the clipped probability ratios
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped

        low_clip = (is_low_clipped * augmentation_valid_mask).sum() / augmentation_valid_mask.sum()
        high_clip = (is_high_clipped * augmentation_valid_mask).sum() / augmentation_valid_mask.sum()
        clip_ratio = (is_region_clipped * augmentation_valid_mask).sum() / augmentation_valid_mask.sum()

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss
