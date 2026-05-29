from typing import Optional, Union

import torch
from peft import PeftConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase, TrainerCallback
from trl import GRPOConfig

from memgen.model.modeling_memgen import MemGenModel
from memgen.trainer.utils import nanmax, nanmin
from memgen.trainer.router_grpo_trainer import RewardFunc, RouterGRPOTrainer


class InjectorGRPOTrainer(RouterGRPOTrainer):
    """GRPO trainer for Stage2 injector/latent training.

    Rollouts use the Stage2 mixed memory policy rather than the learned router.
    The GRPO loss is applied to completion token log-probabilities, so gradients
    flow through injector LoRA/projections/latent banks while the backbone stays frozen.
    """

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
        if args is not None and float(getattr(args, "beta", 0.0)) != 0.0:
            raise ValueError("Stage2 Injector GRPO currently supports beta=0.0 only.")
        super().__init__(
            model=model,
            processing_class=processing_class,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            reward_funcs=reward_funcs,
            reward_processing_classes=reward_processing_classes,
            args=args,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
            image_root=image_root,
        )
        self.use_injector_policy_for_generation = True
        self.efficiency_reward_weight = 0.0

    def _get_per_token_logps(
        self,
        model,
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor,
        augmentation_mask: torch.LongTensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        base_model = getattr(model, "module", model)
        if not hasattr(base_model, "compute_completion_logps_with_actions"):
            raise AttributeError(
                "InjectorGRPOTrainer expects a MemGenModel with "
                "`compute_completion_logps_with_actions`."
            )
        prompt_len = attention_mask.size(1) - augmentation_mask.size(1)
        return base_model.compute_completion_logps_with_actions(
            input_ids=input_ids,
            attention_mask=attention_mask,
            prompt_len=prompt_len,
            augmentation_mask=augmentation_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        )

    def _compute_loss(self, model, inputs):
        """Stage2 optimizes the answer-token policy, not the router-action policy."""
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

        advantages = inputs["advantages"]
        old_per_token_logps = (
            per_token_logps.detach() if inputs["old_per_token_logps"] is None else inputs["old_per_token_logps"]
        )
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        if self.args.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.args.delta)

        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        token_mask = completion_mask.to(dtype=per_token_loss.dtype)
        if self.loss_type == "grpo":
            loss = ((per_token_loss * token_mask).sum(-1) / token_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * token_mask).sum() / token_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * token_mask).sum() / (token_mask.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        mode = "train" if self.model.training else "eval"
        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
        is_region_clipped = is_low_clipped | is_high_clipped
        bool_mask = token_mask.bool()

        low_clip = (is_low_clipped & bool_mask).sum() / token_mask.sum().clamp(min=1.0)
        high_clip = (is_high_clipped & bool_mask).sum() / token_mask.sum().clamp(min=1.0)
        clip_ratio = (is_region_clipped & bool_mask).sum() / token_mask.sum().clamp(min=1.0)

        gathered_low_clip = self.accelerator.gather(low_clip)
        self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
        gathered_high_clip = self.accelerator.gather(high_clip)
        self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
        self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
        gathered_clip_ratio = self.accelerator.gather(clip_ratio)
        self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())
        return loss
