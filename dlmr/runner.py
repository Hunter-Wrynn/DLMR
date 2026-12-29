from io import BytesIO
import os
from pathlib import Path
import random

from accelerate import Accelerator
from datasets import Dataset
from PIL import Image
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from trl import SFTConfig, GRPOConfig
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

from dlmr.model import DLMRModel
from dlmr.trainer.multimodal_sft import MultimodalSFTTrainer, QwenVLInjectorSFTCollator
from dlmr.trainer.latent_cold_start import LatentColdStartTrainer
from dlmr.utils import (
    StaticEvalRecorder,
    create_tensorboard,
    remove_trainer_checkpoints,
    log_trainable_params,
)

class DLMRRunner:

    def __init__(
        self,
        model: DLMRModel,
        data_builder: BaseBuilder,
        config: dict,
        working_dir: str,
    ):  
        # parse configs
        self.config = config
        self.working_dir = working_dir

        self._parse_configs(config.get("run"))  
        
        # parse model
        self.processing_class = getattr(model, "processing_class", None)
        if self.processing_class is None:
            self.processing_class = getattr(model, "tokenizer", None)
        if self.processing_class is None:
            raise ValueError("DLMRModel must expose a processor or tokenizer.")
        self.tokenizer = self.processing_class.tokenizer if hasattr(self.processing_class, "tokenizer") else self.processing_class
        self.model = model

        # initialize envs and generation managers
        self.dataset_dict = data_builder.get_dataset_dict()
        self.env_cls = data_builder.get_env_cls()
        self.env = self.env_cls(config.get("dataset"))

        # partition datasets
        self.injector_train_dataset, self.router_train_dataset = self._parse_train_dataset(self.dataset_dict["train"])
        self.injector_valid_dataset, self.router_valid_dataset = self._parse_valid_dataset(self.dataset_dict["valid"])
        self.test_dataset = self.dataset_dict["test"]
        
        self.injector_train_dataset = self._filter_dataset(self.injector_train_dataset)
        self.router_train_dataset = self._filter_dataset(self.router_train_dataset)
        self.injector_valid_dataset = self._filter_dataset(self.injector_valid_dataset)
        self.router_valid_dataset = self._filter_dataset(self.router_valid_dataset)
        
        # initialize generation manager
        if self.env_cls.ENV_CARD != "STATIC":
            raise ValueError("DLMR only supports static multimodal evaluation/training environments.")
        self.inter_cls = SingleTurnInteractionManager
        
        self.generation_manager: InteractionManager = self.inter_cls(
            self.tokenizer, self.model, self.interaction_config
        )
    
    def _parse_train_dataset(self, train_dataset: Dataset) -> tuple[Dataset, Dataset]:
        
        router_trainset_size = 0 if len(train_dataset) == 0 else max(len(train_dataset) // 2, 1)
        rand_indices = random.sample(range(len(train_dataset)), router_trainset_size)
        return train_dataset, train_dataset.select(rand_indices)
    
    def _parse_valid_dataset(self, valid_dataset: Dataset) -> tuple[Dataset, Dataset]:

        router_validset_size = 0 if len(valid_dataset) == 0 else max(len(valid_dataset) // 2, 1)
        rand_indices = random.sample(range(len(valid_dataset)), router_validset_size)
        return valid_dataset, valid_dataset.select(rand_indices)

    def _filter_dataset(self, dataset: Dataset) -> Dataset:
        tokenizer = self.processing_class.tokenizer if hasattr(self.processing_class, "tokenizer") else self.processing_class

        # Determine max length based on training mode
        max_len = 1024
        if self.train_stage1:
            max_len = self.stage1_max_length
        elif self.train_injector and self.train_injector_method == "sft":
            max_len = self.injector_sft_training_args.max_length
        elif self.train_router and self.train_router_method == "grpo":
            max_len = self.router_grpo_training_args.max_prompt_length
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
                tokenized_messages = tokenizer.apply_chat_template(sample["messages"][:2], tokenize=True)
                return len(tokenized_messages) < max_len
            return True 

        # Apply filtering
        dataset = dataset.filter(filter_func)

        return dataset

    # ===== stage 1: latent cold-start =====
    def _create_stage1_trainer(self):
        if not getattr(self.model, "is_vlm", False):
            raise ValueError("DLMR Stage 1 expects a vision-language backbone.")
        image_root = self.config.get("dataset", {}).get("sft", {}).get("image_root")
        if not image_root:
            raise ValueError("dataset.sft.image_root must be set for multimodal stage1 training.")
        collator = QwenVLInjectorSFTCollator(
            processor=self.processing_class,
            image_root=Path(image_root),
            max_length=self.stage1_max_length,
        )

        trainer = LatentColdStartTrainer(
            model=self.model,
            args=self.stage1_training_args,
            train_dataset=self.injector_train_dataset,
            eval_dataset=self.injector_valid_dataset,
            processing_class=self.processing_class,
            data_collator=collator,
            loss_cfg=self.stage1_loss_cfg,
        )
        return trainer

    def _open_latents_only(self):
        # Freeze everything first.
        self.model.fix_component("injector")
        self.model.fix_component("router")
        for p in self.model.parameters():
            p.requires_grad = False
        # Open only the latent parameters.
        self.model.injector.visual_query_latents.requires_grad = True
        self.model.injector.reasoning_query_latents.requires_grad = True

    def _train_stage1(self):
        self._open_latents_only()
        log_trainable_params(self.model)

        stage1_trainer = self._create_stage1_trainer()
        stage1_trainer.train()
        stage1_trainer.save_model()

        output_dir = stage1_trainer.args.output_dir
        remove_trainer_checkpoints(output_dir)
    
    # ===== train injector =====
    def _create_injector_trainer(self):

        if not getattr(self.model, "is_vlm", False):
            raise ValueError("DLMR injector training expects a vision-language backbone.")

        dataset_cfg = self.config.get("dataset", {}) if isinstance(self.config, dict) else {}
        image_root = (
            (dataset_cfg.get("grpo") or {}).get("image_root")
            if self.train_injector_method == "grpo"
            else (dataset_cfg.get("sft") or {}).get("image_root")
        )
        if not image_root:
            raise ValueError("dataset.sft.image_root must be set for multimodal training.")
        if self.train_injector_method == "sft":
            collator = QwenVLInjectorSFTCollator(
                processor=self.processing_class,
                image_root=Path(image_root),
                max_length=self.injector_sft_training_args.max_length
            )
            injector_trainer = MultimodalSFTTrainer(
                model=self.model,
                args=self.injector_sft_training_args,
                train_dataset=self.injector_train_dataset,
                eval_dataset=self.injector_valid_dataset,
                processing_class=self.processing_class,
                data_collator=collator,
            )
        elif self.train_injector_method == "grpo":
            from dlmr.trainer.injector_grpo_trainer import InjectorGRPOTrainer

            injector_trainer = InjectorGRPOTrainer(
                model=self.model,
                processing_class=self.processing_class,
                train_dataset=self.injector_train_dataset,
                eval_dataset=self.injector_valid_dataset,
                reward_funcs=[self.env_cls.compute_reward],
                args=self.injector_grpo_training_args,
                image_root=image_root,
            )
        else:
            raise ValueError("Unsupported injector training method.")

        return injector_trainer

    def _train_injector(self):

        # fix router parameters
        self.model.fix_component("router")
        self.model.open_component("injector")
        log_trainable_params(self.model)

        # train injector
        injector_trainer = self._create_injector_trainer()
        injector_trainer.train()
        injector_trainer.save_model()   # save the best model
        
        # remove checkpoints and save injector
        output_dir = injector_trainer.args.output_dir
        remove_trainer_checkpoints(output_dir)
    
    
    # ===== train router =====
    def _create_router_trainer(self):
        
        if self.train_router_method == "grpo":
            from dlmr.trainer.router_grpo_trainer import RouterGRPOTrainer

            image_root = None
            if getattr(self.model, "is_vlm", False):
                dataset_cfg = self.config.get("dataset", {}) if isinstance(self.config, dict) else {}
                image_root = (
                    (dataset_cfg.get("grpo") or {}).get("image_root")
                    or (dataset_cfg.get("sft") or {}).get("image_root")
                )
                if not image_root:
                    raise ValueError(
                        "dataset.grpo.image_root (or dataset.sft.image_root) must be set for multimodal router training."
                    )
            router_trainer = RouterGRPOTrainer(
                model=self.model, 
                processing_class=self.processing_class, 
                train_dataset=self.router_train_dataset, 
                eval_dataset=self.router_valid_dataset, 
                reward_funcs=[self.env_cls.compute_reward],
                args=self.router_grpo_training_args,
                image_root=image_root,
            )
        else:
            raise ValueError("Unsupported router training method.")

        return router_trainer
    
    def _train_router(self):

        # fix injector parameters
        self.model.fix_component("injector")
        self.model.open_component("router")
        log_trainable_params(self.model)

        # train router
        router_trainer = self._create_router_trainer()
        router_trainer.train()
        router_trainer.save_model()     # save the best model

        # remove checkpoints and save injector
        output_dir = router_trainer.args.output_dir
        remove_trainer_checkpoints(output_dir)

    
    # ===== train injector/router =====
    def train(self):
        # stage 1 (optional)
        if self.train_stage1:
            self._train_stage1()

        # train injector
        if self.train_injector:
            self._train_injector()
            
        # train router
        if self.train_router:
            self._train_router()
    
    # ===== evaluate =====
    def evaluate(self):
        evaluation_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = self.model.to(evaluation_dtype)
        self.model.fix_component("injector")
        self.model.fix_component("router")

        if self.env.ENV_CARD != "STATIC":
            raise ValueError("DLMR only supports static multimodal evaluation.")
        return self._static_evaluate()
    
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
                            if isinstance(content, str):
                                content = [{"type": "text", "text": content}]
                            elif not isinstance(content, list):
                                content = []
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
                gen_output = self.generation_manager.run_generation_loop(gen_batch)
            
                completion_ids = gen_output.batch["responses"]
                completions = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)

            recorder.record_batch(completions, test_batch)
        recorder.finalize()
        writer.close()


    def _parse_configs(self, configs):
        self.train_stage1 = configs.get("train_stage1", False)
        self.train_injector = configs.get("train_injector", True)
        self.train_router = configs.get("train_router", False)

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
        # Collator truncation length. If unset, fall back to injector SFT max_length.
        self.stage1_max_length = stage1_max_length
        if self.stage1_max_length is None:
            # Sensible default (matches openmm.yaml).
            self.stage1_max_length = 2048

        # --- parse injector training args ---
        self.train_injector_method = configs.get("train_injector_method", "sft")
        if self.train_injector_method not in ["sft", "grpo"]:
            raise ValueError("Unsupported injector training method.")
        
        # parse injector sft training args
        injector_config = configs.get("injector", dict())
        injector_sft_config = dict(injector_config.get("sft", dict()) or {})
        for key in ("eval_strategy", "save_strategy", "logging_strategy"):
            if injector_sft_config.get(key) is False:
                injector_sft_config[key] = "no"
        self.injector_sft_training_args = SFTConfig(**injector_sft_config)
        self.injector_sft_training_args.output_dir = os.path.join(self.working_dir, "injector")

        injector_grpo_config = dict(injector_config.get("grpo", dict()) or {})
        for key in ("eval_strategy", "save_strategy", "logging_strategy"):
            if injector_grpo_config.get(key) is False:
                injector_grpo_config[key] = "no"
        injector_grpo_config.setdefault("beta", 0.0)
        injector_grpo_config.setdefault("save_safetensors", False)
        self.injector_grpo_training_args = GRPOConfig(**injector_grpo_config)
        self.injector_grpo_training_args.output_dir = os.path.join(self.working_dir, "injector")

        # --- parse router training args ---
        router_config = configs.get("router", dict()) 
        self.train_router_method = configs.get("train_router_method", "grpo")
        if self.train_router_method not in ["grpo"]:
            raise ValueError("Unsupported router training method.")
        
        router_grpo_config = dict(router_config.get("grpo", dict()) or {})
        for key in ("eval_strategy", "save_strategy", "logging_strategy"):
            if router_grpo_config.get(key) is False:
                router_grpo_config[key] = "no"
        efficiency_reward_weight = float(router_grpo_config.pop("efficiency_reward_weight", 1.0))
        router_grpo_config.setdefault("save_safetensors", False)
        self.router_grpo_training_args = GRPOConfig(**router_grpo_config)
        self.router_grpo_training_args.output_dir = os.path.join(self.working_dir, "router")
        self.router_grpo_training_args.efficiency_reward_weight = efficiency_reward_weight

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
