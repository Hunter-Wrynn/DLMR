import os
import random
from pathlib import Path
from io import BytesIO

from accelerate import Accelerator
from datasets import Dataset
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from trl import SFTTrainer, SFTConfig, GRPOConfig
from trl.models import unwrap_model_for_generation
from transformers import TrainingArguments

from data import (
    BaseBuilder,
)
from interactions.base_interaction import (
    InteractionConfig,   
    InteractionManager, 
    InteractionDataProto
)
from interactions.singleturn_interaction import SingleTurnInteractionManager
from interactions.multiturn_interaction import MultiTurnInteractionManager

from memgen.model.modeling_memgen import MemGenModel
from memgen.trainer.weaver_grpo_trainer import WeaverGRPOTrainer
from memgen.trainer.trigger_grpo_trainer import TriggerGRPOTrainer
from memgen.trainer.multimodal_sft import MultimodalSFTTrainer, QwenVLWeaverSFTCollator
from memgen.trainer.latent_cold_start import LatentColdStartTrainer
from memgen.utils import (
    StaticEvalRecorder,
    DynamicEvalRecorder,
    create_tensorboard,
    remove_trainer_checkpoints,
    log_trainable_params,
)

class MemGenRunner:

    def __init__(
        self,
        model: MemGenModel,
        data_builder: BaseBuilder,
        config: dict,
        working_dir: str,
    ):  
        # parse configs
        self.config = config
        self.working_dir = working_dir

        self._parse_configs(config.get("run"))  
        
        # parse model
        self.processing_class = getattr(model, "processing_class", model.tokenizer)
        self.tokenizer = self.processing_class.tokenizer if hasattr(self.processing_class, "tokenizer") else self.processing_class
        self.model = model

        # initialize envs and generation managers
        self.dataset_dict = data_builder.get_dataset_dict()
        self.env_cls = data_builder.get_env_cls()
        self.env = self.env_cls(config.get("dataset"))

        # partition datasets
        self.weaver_train_dataset, self.trigger_train_dataset = self._parse_train_dataset(self.dataset_dict["train"])
        self.weaver_valid_dataset, self.trigger_valid_dataset = self._parse_valid_dataset(self.dataset_dict["valid"])
        self.test_dataset = self.dataset_dict["test"]
        
        self.weaver_train_dataset = self._filter_dataset(self.weaver_train_dataset)
        self.trigger_train_dataset = self._filter_dataset(self.trigger_train_dataset)
        self.weaver_valid_dataset = self._filter_dataset(self.weaver_valid_dataset)
        self.trigger_valid_dataset = self._filter_dataset(self.trigger_valid_dataset)
        
        # initialize generation manager
        if self.env_cls.ENV_CARD == "STATIC":
            self.inter_cls = SingleTurnInteractionManager
        elif self.env_cls.ENV_CARD == "DYNAMIC":
            self.inter_cls = MultiTurnInteractionManager
        else: 
            raise ValueError("Unsupported environment type.")
        
        self.generation_manager: InteractionManager = self.inter_cls(
            self.tokenizer, self.model, self.interaction_config
        )
    
    def _parse_train_dataset(self, train_dataset: Dataset) -> tuple[Dataset, Dataset]:
        
        trigger_trainset_size = 0 if len(train_dataset) == 0 else max(len(train_dataset) // 2, 1)
        rand_indices = random.sample(range(len(train_dataset)), trigger_trainset_size)
        return train_dataset, train_dataset.select(rand_indices)
    
    def _parse_valid_dataset(self, valid_dataset: Dataset) -> tuple[Dataset, Dataset]:

        trigger_validset_size = 0 if len(valid_dataset) == 0 else max(len(valid_dataset) // 2, 1)
        rand_indices = random.sample(range(len(valid_dataset)), trigger_validset_size)
        return valid_dataset, valid_dataset.select(rand_indices)

    def _filter_dataset(self, dataset: Dataset) -> Dataset:
        tokenizer = self.processing_class.tokenizer if hasattr(self.processing_class, "tokenizer") else self.processing_class

        # Determine max length based on training mode
        max_len = 1024
        if self.train_stage1:
            max_len = self.stage1_max_length
        elif self.train_weaver and self.train_weaver_method == "sft":
            max_len = self.weaver_sft_training_args.max_length
        elif self.train_weaver and self.train_weaver_method == "grpo":
            max_len = self.weaver_grpo_training_args.max_prompt_length
        elif self.train_trigger and self.train_trigger_method == "grpo":
            max_len = self.trigger_grpo_training_args.max_prompt_length
        elif self.interaction_config is not None:
            max_len = self.interaction_config.max_start_length
        else:
            raise ValueError("Wrong training mode.")

        # Function to filter out samples exceeding max length
        def filter_func(sample):
            if "prompt" in sample and sample["prompt"] is not None:
                encoded = tokenizer(sample["prompt"], add_special_tokens=True)
                return len(encoded["input_ids"]) < max_len
            elif "messages" in sample and sample["messages"] is not None:
                conversation = tokenizer.apply_chat_template(sample["messages"][:2], tokenize=True)
                return len(conversation) < max_len
            return True 

        # Apply filtering
        dataset = dataset.filter(filter_func)

        return dataset

    # ===== stage 1: latent cold-start =====
    def _create_stage1_trainer(self):
        if getattr(self.model, "is_vlm", False):
            image_root = self.config.get("dataset", {}).get("sft", {}).get("image_root")
            if not image_root:
                raise ValueError("dataset.sft.image_root must be set for multimodal stage1 training.")
            collator = QwenVLWeaverSFTCollator(
                processor=self.processing_class,
                image_root=Path(image_root),
                max_length=self.stage1_max_length,
            )
        else:
            collator = None

        trainer = LatentColdStartTrainer(
            model=self.model,
            args=self.stage1_training_args,
            train_dataset=self.weaver_train_dataset,
            eval_dataset=self.weaver_valid_dataset,
            processing_class=self.processing_class,
            data_collator=collator,
            loss_cfg=self.stage1_loss_cfg,
        )
        return trainer

    def _open_latents_only(self):
        # Freeze everything first.
        self.model.fix_component("weaver")
        self.model.fix_component("trigger")
        for p in self.model.parameters():
            p.requires_grad = False
        # Open only the latent parameters.
        self.model.weaver.prompt_query_latents.requires_grad = True
        self.model.weaver.inference_query_latents.requires_grad = True

    def _train_stage1(self):
        self._open_latents_only()
        log_trainable_params(self.model)

        stage1_trainer = self._create_stage1_trainer()
        stage1_trainer.train()
        stage1_trainer.save_model()

        output_dir = stage1_trainer.args.output_dir
        remove_trainer_checkpoints(output_dir)
    
    # ===== train weaver =====
    def _create_weaver_trainer(self):

        # SFT Trainer
        if self.train_weaver_method == "sft":
            if getattr(self.model, "is_vlm", False):
                image_root = self.config.get("dataset", {}).get("sft", {}).get("image_root")
                if not image_root:
                    raise ValueError("dataset.sft.image_root must be set for multimodal training.")
                collator = QwenVLWeaverSFTCollator(
                    processor=self.processing_class,
                    image_root=Path(image_root),
                    max_length=self.weaver_sft_training_args.max_length
                )
                weaver_trainer = MultimodalSFTTrainer(
                    model=self.model,
                    args=self.weaver_sft_training_args,
                    train_dataset=self.weaver_train_dataset,
                    eval_dataset=self.weaver_valid_dataset,
                    processing_class=self.processing_class,
                    data_collator=collator,
                )
            else:
                weaver_trainer = SFTTrainer(
                    model=self.model,
                    args=self.weaver_sft_training_args,
                    train_dataset=self.weaver_train_dataset,
                    eval_dataset=self.weaver_valid_dataset,
                    processing_class=self.processing_class,
                )
        
        # GRPO Trainer
        elif self.train_weaver_method == 'grpo':
            weaver_trainer = WeaverGRPOTrainer(
                model=self.model,
                reward_funcs=[self.env_cls.compute_reward],
                args=self.weaver_grpo_training_args,
                train_dataset=self.weaver_train_dataset,
                eval_dataset=self.weaver_valid_dataset,
                processing_class=self.processing_class,
                # --- add env into trainer ---
                env_class=self.env_cls,
                env_main_config=self.config.get("dataset"),
                generation_manager=self.generation_manager
            )
        else:
            raise ValueError("Unsupported weaver training method.")

        return weaver_trainer

    def _train_weaver(self):

        # fix trigger parameters
        self.model.fix_component("trigger")
        self.model.open_component("weaver")
        log_trainable_params(self.model)

        # train weaver
        weaver_trainer = self._create_weaver_trainer()
        weaver_trainer.train()
        weaver_trainer.save_model()   # save the best model
        
        # remove checkpoints and save weaver
        output_dir = weaver_trainer.args.output_dir
        remove_trainer_checkpoints(output_dir)
    
    
    # ===== train trigger =====
    def _create_trigger_trainer(self):
        
        if self.train_trigger_method == "grpo":
            image_root = None
            if getattr(self.model, "is_vlm", False):
                dataset_cfg = self.config.get("dataset", {}) if isinstance(self.config, dict) else {}
                image_root = (
                    (dataset_cfg.get("grpo") or {}).get("image_root")
                    or (dataset_cfg.get("sft") or {}).get("image_root")
                )
                if not image_root:
                    raise ValueError(
                        "dataset.grpo.image_root (or dataset.sft.image_root) must be set for multimodal trigger training."
                    )
            trigger_trainer = TriggerGRPOTrainer(
                model=self.model, 
                processing_class=self.processing_class, 
                train_dataset=self.trigger_train_dataset, 
                eval_dataset=self.trigger_valid_dataset, 
                reward_funcs=[self.env_cls.compute_reward],
                args=self.trigger_grpo_training_args,
                image_root=image_root,
            )
        else:
            raise ValueError("Unsupported trigger training method.")

        return trigger_trainer
    
    def _train_trigger(self):

        # fix weaver parameters
        self.model.fix_component("weaver")
        self.model.open_component("trigger")
        log_trainable_params(self.model)

        # train trigger
        trigger_trainer = self._create_trigger_trainer()
        trigger_trainer.train()
        trigger_trainer.save_model()     # save the best model

        # remove checkpoints and save weaver
        output_dir = trigger_trainer.args.output_dir
        remove_trainer_checkpoints(output_dir)

    
    # ===== train weaver/trigger =====
    def train(self):
        # stage 1 (optional)
        if self.train_stage1:
            self._train_stage1()

        # train weaver
        if self.train_weaver:
            self._train_weaver()
            
        # train trigger
        if self.train_trigger:
            self._train_trigger()
    
    # ===== evaluate =====
    def evaluate(self):
        self.model = self.model.to(torch.bfloat16)
        self.model.fix_component("weaver")
        self.model.fix_component("trigger")

        evaluate_func_mapping = {
            "STATIC": self._static_evaluate,
            "DYNAMIC": self._dynamic_evaluate
        }
        evaluate_func = evaluate_func_mapping.get(self.env.ENV_CARD)
        if evaluate_func is None:
            raise ValueError("The env has unrecogonized ENV_CARD attribute")
        
        return evaluate_func()
    
    def _static_evaluate(self):
        
        accelerator = Accelerator()
        writer = create_tensorboard(save_dir=self.working_dir)
        
        batch_size = self.interaction_config.batch_size
        output_dir = self.interaction_config.output_dir

        # prepare dataset and dataloader
        test_dataloader = accelerator.prepare(DataLoader(
            dataset=self.test_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            collate_fn=lambda batch: batch  # use the identity function
        ))

        # prepare model
        model_wrapped = accelerator.prepare_model(model=self.model, evaluation_mode=True)
        model_wrapped.eval()
        
        # construct eval recorder
        test_funcs = [self.env_cls.compute_reward]
        save_file = os.path.join(output_dir, "answer.json")
        recorder = StaticEvalRecorder(compute_metrics=test_funcs, writer=writer, log_file=save_file)
        
        # batch generation
        for test_batch in tqdm(test_dataloader):
            with unwrap_model_for_generation(
                model_wrapped, accelerator
            ) as unwrapped_model:
                # construct InteractionDataProto object
                is_vlm = getattr(self.model, "is_vlm", False) and hasattr(self.processing_class, "apply_chat_template")
                eval_prompt_style = (self.config.get("run") or {}).get("eval_prompt_style", "default")
                if eval_prompt_style not in {"default", "openmm"}:
                    raise ValueError(f"Unsupported run.eval_prompt_style={eval_prompt_style!r}")
                if is_vlm and test_batch and test_batch[0].get("messages") is not None:
                    if hasattr(self.processing_class, "tokenizer"):
                        self.processing_class.tokenizer.padding_side = "left"
                    prompts_text = []
                    images_batch = []
                    for example in test_batch:
                        raw_messages = example.get("messages") or []
                        messages = []
                        if eval_prompt_style == "openmm":
                            messages.append(
                                {
                                    "role": "system",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": (
                                                "You are a helpful assistant. Solve the problem with proper reasoning, "
                                                "and make sure to put the FINAL ANSWER inside \\boxed{}."
                                            ),
                                        }
                                    ],
                                }
                            )
                        for msg in raw_messages:
                            role = msg.get("role")
                            content = msg.get("content") or []
                            if not isinstance(content, list):
                                content = list(content)
                            new_content = []
                            for part in content:
                                part_type = part.get("type")
                                if part_type == "image" and part.get("image") is not None:
                                    new_content.append({"type": "image", "image": part.get("image") or ""})
                                elif part_type == "image_url" and part.get("image_url") is not None:
                                    new_content.append({"type": "image", "image": ""})
                                elif part_type == "text" and part.get("text") is not None:
                                    new_content.append({"type": "text", "text": part.get("text") or ""})
                            messages.append({"role": role, "content": new_content})

                        prompts_text.append(
                            self.processing_class.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                        )
                        images = []
                        decoded = example.get("decoded_image")
                        if isinstance(decoded, dict) and decoded.get("bytes"):
                            images.append(Image.open(BytesIO(decoded["bytes"])).convert("RGB"))
                        images_batch.append(images)
                    prompt_inputs = self.processing_class(
                        text=prompts_text, images=images_batch, return_tensors="pt", padding=True
                    )
                    prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
                else:
                    prompts = [x["prompt"] for x in test_batch]
                    prompt_inputs = self.processing_class(
                        text=prompts, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=True
                    )
                    prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

                gen_batch = InteractionDataProto()
                gen_batch.batch["input_ids"] = prompt_ids.to(accelerator.device)
                gen_batch.batch["attention_mask"] = prompt_mask.to(accelerator.device)
                if is_vlm and "pixel_values" in prompt_inputs:
                    gen_batch.batch["pixel_values"] = prompt_inputs["pixel_values"].to(accelerator.device)
                if is_vlm and "image_grid_thw" in prompt_inputs:
                    gen_batch.batch["image_grid_thw"] = prompt_inputs["image_grid_thw"].to(accelerator.device)
                gen_batch.no_tensor_batch["initial_prompts"] = [x.get("prompt", "") for x in test_batch]

                # generation manager
                self.generation_manager.actor_rollout_wg = unwrapped_model
                gen_output = self.generation_manager.run_agent_loop(gen_batch)
            
                completion_ids = gen_output.batch["responses"]
                completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)

            recorder.record_batch(completions, test_batch)
        recorder.finalize()
        writer.close()


    def _dynamic_evaluate(self):
        
        def _set_batch_envs(batch: list) -> tuple[list[str], list[str], list]:  # batch set envs
            system_prompts, init_user_prompts, envs = [], [], []
            for task_config in batch:
                env = self.env_cls(self.config.get("dataset"))
                system_prompt, init_user_prompt = env.set_env(task_config)

                system_prompts.append(system_prompt)
                init_user_prompts.append(init_user_prompt)
                envs.append(env)
            
            return system_prompts, init_user_prompts, envs
        
        def _build_data_proto(
            system_prompts: list[str], init_user_prompts: list[str], envs: list
        ) -> InteractionDataProto:
            messages = []
            for system_prmopt, init_user_prompt in zip(system_prompts, init_user_prompts):
                system_message = {"role": "system", "content": system_prmopt}
                user_message = {"role": "user", "content": init_user_prompt}
                init_messages = [system_message, user_message]
                messages.append(init_messages)

            data_proto = InteractionDataProto()
            data_proto.no_tensor_batch["init_prompts"] = messages
            data_proto.no_tensor_batch["envs"] = envs

            return data_proto
        
        # ===== body =====
        output_dir = self.interaction_config.output_dir

        accelerator = Accelerator()
        writer = create_tensorboard(save_dir=self.working_dir) 
        save_file = os.path.join(output_dir, "conversations.txt")
        recorder = DynamicEvalRecorder(writer=writer, log_file=save_file)

        batch_size = self.interaction_config.batch_size
        
        # prepare dataset and dataloader
        test_dataloader = accelerator.prepare(DataLoader(
            dataset=self.test_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            collate_fn=lambda batch: batch  # use the identity function
        ))

        # prepare model
        model_wrapped = accelerator.prepare_model(model=self.model, evaluation_mode=True)
        model_wrapped.eval()
        
        # batch generate
        for step, test_batch in tqdm(enumerate(test_dataloader)):
            with unwrap_model_for_generation(
                model_wrapped, accelerator
            ) as unwrapped_model:
                system_prompts, init_user_prompts, envs = _set_batch_envs(test_batch) 
                input_data_proto = _build_data_proto(system_prompts, init_user_prompts, envs)
                
                self.generation_manager.actor_rollout_wg = unwrapped_model
                outputs: InteractionDataProto = self.generation_manager.run_agent_loop(input_data_proto)
                
                inter_histories = outputs.no_tensor_batch["inter_histories"]
                inter_context = self.processing_class.apply_chat_template(inter_histories, tokenize=False)

            # batch record
            rewards = []
            for env in input_data_proto.no_tensor_batch["envs"]:
                reward = env.feedback()
                rewards.append(reward)
            
            recorder.record_batch(inter_context, rewards)
        
        recorder.finalize()
        writer.close()
    
    def _parse_configs(self, configs):
        self.train_stage1 = configs.get("train_stage1", False)
        self.train_weaver = configs.get("train_weaver", True)
        self.train_trigger = configs.get("train_trigger", False)

        # --- parse stage1 training args ---
        stage1_cfg = configs.get("stage1", {}) or {}
        stage1_args = dict(stage1_cfg.get("train_args", {}) or {})
        self.stage1_loss_cfg = stage1_cfg.get("loss", {}) or {}
        # Allow a convenience max_length key while keeping TrainingArguments strict.
        stage1_max_length = stage1_cfg.get("max_length", stage1_args.pop("max_length", None))
        # Be tolerant to boolean overrides (e.g. eval_strategy=False).
        for key in ("eval_strategy", "save_strategy", "logging_strategy"):
            if stage1_args.get(key) is False:
                stage1_args[key] = "no"
        self.stage1_training_args = TrainingArguments(**stage1_args)
        self.stage1_training_args.output_dir = os.path.join(self.working_dir, "stage1")
        # Stage1 loss needs multimodal tensors even if not in model.forward signature.
        self.stage1_training_args.remove_unused_columns = False
        # Collator truncation length. If unset, fall back to weaver SFT max_length.
        self.stage1_max_length = stage1_max_length
        if self.stage1_max_length is None:
            # Sensible default (matches openmm.yaml).
            self.stage1_max_length = 2048

        # --- parse weaver training args ---
        self.train_weaver_method = configs.get("train_weaver_method", "sft")
        if self.train_weaver_method not in ["sft", "grpo"]:
            raise ValueError("Unsupported weaver training method.")
        
        # parse weaver sft training args
        weaver_config = configs.get("weaver", dict())
        weaver_sft_config = dict(weaver_config.get("sft", dict()) or {})
        for key in ("eval_strategy", "save_strategy", "logging_strategy"):
            if weaver_sft_config.get(key) is False:
                weaver_sft_config[key] = "no"
        self.weaver_sft_training_args = SFTConfig(**weaver_sft_config)
        self.weaver_sft_training_args.output_dir = os.path.join(self.working_dir, "weaver")

        # parse weaver grpo training args
        weaver_grpo_config = dict(weaver_config.get("grpo", dict()) or {})
        for key in ("eval_strategy", "save_strategy", "logging_strategy"):
            if weaver_grpo_config.get(key) is False:
                weaver_grpo_config[key] = "no"
        self.weaver_grpo_training_args = GRPOConfig(**weaver_grpo_config)
        self.weaver_grpo_training_args.output_dir = os.path.join(self.working_dir, "weaver")

        # --- parse trigger training args ---
        trigger_config = configs.get("trigger", dict()) 
        self.train_trigger_method = configs.get("train_trigger_method", "grpo")
        if self.train_trigger_method not in ["grpo"]:
            raise ValueError("Unsupported trigger training method.")
        
        trigger_grpo_config = dict(trigger_config.get("grpo", dict()) or {})
        for key in ("eval_strategy", "save_strategy", "logging_strategy"):
            if trigger_grpo_config.get(key) is False:
                trigger_grpo_config[key] = "no"
        self.trigger_grpo_training_args = GRPOConfig(**trigger_grpo_config)
        self.trigger_grpo_training_args.output_dir = os.path.join(self.working_dir, "trigger")

        # --- parse interaction args ---
        interaction_configs = configs.get("interaction", {})
        self.interaction_config = InteractionConfig(
            max_turns=interaction_configs.get("max_turns", 30),
            max_start_length=interaction_configs.get("max_start_length", 1024),
            max_prompt_length=interaction_configs.get("max_prompt_length", 4096),
            max_response_length=interaction_configs.get("max_response_length", 512),
            max_obs_length=interaction_configs.get("max_obs_length", 512),
            do_sample=interaction_configs.get("do_sample", False),
            temperature=interaction_configs.get("temperature", 1.0),
            batch_size=interaction_configs.get("batch_size", 32),
            output_dir=os.path.join(self.working_dir, "evaluate")
        )
