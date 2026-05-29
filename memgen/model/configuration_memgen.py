from transformers import PretrainedConfig
from typing import Optional, Sequence


class MemGenConfig(PretrainedConfig):
    model_type = "memgen"

    def __init__(
        self,
        # injector configs
        injector_lora_config: Optional[dict] = None,
        visual_latents_len: int = 0,
        reasoning_latents_len: int = 0,
        # router configs
        router_active: bool = False,
        router_lora_config: Optional[dict] = None,
        max_visual_aug_num: int = 1,
        max_reasoning_aug_num: int = 5,
        random_reasoning_aug: bool = False,
        # Stage2 SFT: reasoning-injection latent mixing + budgets
        reasoning_latents_source: str = "reasoning",  # reasoning|visual|alternate|random
        reasoning_latents_budgets: Optional[Sequence[int]] = None,  # e.g. [4, 8, 16]
        reasoning_latents_visual_prob: float = 0.5,  # used when source=random
        # Stage2 SFT: weak preserve constraint epsilon*(L_neg + L_sep)
        sft_preserve_epsilon: float = 0.0,
        sft_preserve_margin: float = 0.2,
        # Stage3 router action space
        router_action_budgets: Optional[Sequence[int]] = None,  # e.g. [4, 8, 16]
        **kwargs
    ):
        super().__init__(**kwargs)

        # injector configs
        self.injector_lora_config = injector_lora_config
        self.visual_latents_len = visual_latents_len
        self.reasoning_latents_len = reasoning_latents_len

        # router configs
        self.router_active = router_active
        self.router_lora_config = router_lora_config
        self.max_visual_aug_num = max_visual_aug_num
        self.max_reasoning_aug_num = max_reasoning_aug_num
        self.random_reasoning_aug = random_reasoning_aug

        self.reasoning_latents_source = reasoning_latents_source
        self.reasoning_latents_budgets = list(reasoning_latents_budgets) if reasoning_latents_budgets is not None else []
        self.reasoning_latents_visual_prob = reasoning_latents_visual_prob

        self.sft_preserve_epsilon = float(sft_preserve_epsilon)
        self.sft_preserve_margin = float(sft_preserve_margin)

        self.router_action_budgets = (
            list(router_action_budgets) if router_action_budgets is not None else []
        )
