from typing import Optional

from data.multimodal import MultimodalReasoningEnv
from data.utils.math_utils import compute_score


class OpenMMEnv(MultimodalReasoningEnv):
    @classmethod
    def compute_reward(
        cls,
        completions: list[str],
        solution: Optional[list[str]] = None,
        answer: Optional[list[str]] = None,
        **kwargs,
    ) -> list[float]:
        targets = answer if answer is not None else solution
        if targets is None:
            return [0.0 for _ in completions]

        scores: list[float] = []
        for completion, target in zip(completions, targets):
            target = "" if target is None else str(target).strip()
            boxed_target = target if "\\boxed" in target else f"\\boxed{{{target}}}"
            scores.append(compute_score(completion=completion, ground_truth=boxed_target))
        return scores
