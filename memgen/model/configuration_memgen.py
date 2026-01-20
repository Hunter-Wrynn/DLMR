from transformers import PretrainedConfig
from typing import Optional, Sequence


class MemGenConfig(PretrainedConfig):
    model_type = "memgen"

    def __init__(
        self,
        # weaver configs
        weaver_lora_config: Optional[dict] = None,
        prompt_latents_len: int = 0,
        inference_latents_len: int = 0,
        # trigger configs
        trigger_active: bool = False,
        trigger_lora_config: Optional[dict] = None,
        max_prompt_aug_num: int = 1,
        max_inference_aug_num: int = 5,
        random_inference_aug: bool = False,
        # Stage2 SFT: inference-time latent mixing + budgets
        inference_latents_source: str = "inference",  # inference|prompt|alternate|random
        inference_latents_budgets: Optional[Sequence[int]] = None,  # e.g. [4, 8, 16]
        inference_latents_visual_prob: float = 0.5,  # used when source=random
        # Stage2 SFT: weak preserve constraint epsilon*(L_neg + L_sep)
        sft_preserve_epsilon: float = 0.0,
        sft_preserve_margin: float = 0.2,
        # Stage3 trigger/router action space
        trigger_action_budgets: Optional[Sequence[int]] = None,  # e.g. [4, 8, 16]
        **kwargs
    ):
        super().__init__(**kwargs)
        
        # weaver configs
        self.weaver_lora_config = weaver_lora_config
        self.prompt_latents_len = prompt_latents_len
        self.inference_latents_len = inference_latents_len

        # trigger configs
        self.trigger_active = trigger_active
        self.trigger_lora_config = trigger_lora_config
        self.max_prompt_aug_num = max_prompt_aug_num
        self.max_inference_aug_num = max_inference_aug_num
        self.random_inference_aug = random_inference_aug

        self.inference_latents_source = inference_latents_source
        self.inference_latents_budgets = list(inference_latents_budgets) if inference_latents_budgets is not None else []
        self.inference_latents_visual_prob = inference_latents_visual_prob

        self.sft_preserve_epsilon = float(sft_preserve_epsilon)
        self.sft_preserve_margin = float(sft_preserve_margin)

        self.trigger_action_budgets = (
            list(trigger_action_budgets) if trigger_action_budgets is not None else []
        )
