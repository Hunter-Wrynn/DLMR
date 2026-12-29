from __future__ import annotations

from typing import Any, Iterable, Optional, Type

from datasets import Dataset, DatasetDict, load_dataset

from data.base_builder import BaseBuilder
from data.base_env import StaticEnv
from data.utils.math_utils import compute_score


class MultimodalReasoningEnv(StaticEnv):
    @classmethod
    def compute_reward(
        cls,
        completions: list[str],
        solution: Optional[list[str]] = None,
        answer: Optional[list[str]] = None,
        **kwargs,
    ) -> list[float]:
        targets = solution if solution is not None else answer
        if targets is None:
            return [0.0 for _ in completions]

        scores: list[float] = []
        for completion, target in zip(completions, targets):
            target = "" if target is None else str(target)
            boxed_target = target if "\\boxed" in target else f"\\boxed{{{target.strip()}}}"
            scores.append(compute_score(completion=completion, ground_truth=boxed_target))
        return scores


class MultimodalParquetBuilder(BaseBuilder):
    env_cls: Type[StaticEnv] = MultimodalReasoningEnv

    def get_env_cls(self):
        return self.env_cls

    def _build_sft_datasets(self) -> DatasetDict:
        return self._build_datasets()

    def _build_rl_datasets(self) -> DatasetDict:
        return self._build_datasets()

    def _build_datasets(self) -> DatasetDict:
        dataset = self._load_parquet()
        dataset = self._maybe_limit(dataset)
        dataset = dataset.map(self._preprocess, num_proc=self.config.get("num_workers", 1))
        dataset = dataset.select_columns([c for c in self._keep_keys() if c in dataset.column_names])

        if self.config.get("test_only", False):
            empty = dataset.select(range(0))
            return DatasetDict(train=empty, valid=empty, test=dataset)

        train_ratio = float(self.config.get("train_ratio", 0.9))
        valid_ratio = float(self.config.get("valid_ratio", 0.05))
        test_ratio = float(self.config.get("test_ratio", 0.05))
        total = train_ratio + valid_ratio + test_ratio
        if total <= 0:
            raise ValueError("At least one of train_ratio, valid_ratio, test_ratio must be positive.")

        train_ratio, valid_ratio, test_ratio = (
            train_ratio / total,
            valid_ratio / total,
            test_ratio / total,
        )
        if test_ratio > 0:
            split = dataset.train_test_split(test_size=test_ratio, shuffle=True)
            train_valid, test = split["train"], split["test"]
        else:
            train_valid, test = dataset, dataset.select(range(0))

        if valid_ratio > 0 and len(train_valid) > 1:
            valid_size = valid_ratio / max(train_ratio + valid_ratio, 1e-12)
            split = train_valid.train_test_split(test_size=valid_size, shuffle=True)
            train, valid = split["train"], split["test"]
        else:
            train, valid = train_valid, train_valid.select(range(0))

        return DatasetDict(train=train, valid=valid, test=test)

    def _load_parquet(self) -> Dataset:
        data_files = self.config.get("data_files")
        if not data_files:
            raise ValueError("dataset.<mode>.data_files must point to one or more parquet files.")
        loaded = load_dataset("parquet", data_files=data_files)
        if isinstance(loaded, DatasetDict):
            if "train" in loaded:
                return loaded["train"]
            first_split = next(iter(loaded.keys()))
            return loaded[first_split]
        return loaded

    def _maybe_limit(self, dataset: Dataset) -> Dataset:
        max_samples = self.config.get("max_samples")
        if max_samples is None:
            return dataset
        max_samples = min(int(max_samples), len(dataset))
        return dataset.select(range(max_samples))

    @classmethod
    def _preprocess(cls, example: dict[str, Any]) -> dict[str, Any]:
        messages = cls._extract_messages(example)
        solution = cls._extract_solution(example, messages)
        if not cls._has_assistant(messages) and solution:
            messages = list(messages)
            messages.append({"role": "assistant", "content": [{"type": "text", "text": solution}]})

        output: dict[str, Any] = {
            "messages": cls._normalize_messages(messages),
            "solution": solution,
        }
        if "answer" in example and example["answer"] is not None:
            output["answer"] = str(example["answer"])
        if "decoded_image" in example and example["decoded_image"] is not None:
            output["decoded_image"] = example["decoded_image"]
        return output

    @classmethod
    def _extract_messages(cls, example: dict[str, Any]) -> list[dict[str, Any]]:
        raw = example.get("messages")
        if raw:
            return list(raw)

        question = (
            example.get("question")
            or example.get("problem")
            or example.get("prompt")
            or example.get("query")
            or ""
        )
        content: list[dict[str, Any]] = []
        image_ref = (
            example.get("image")
            or example.get("image_path")
            or example.get("image_url")
            or example.get("path")
        )
        if image_ref:
            content.append({"type": "image_url", "image_url": {"url": str(image_ref)}})
        content.append({"type": "text", "text": str(question)})
        return [{"role": "user", "content": content}]

    @classmethod
    def _extract_solution(cls, example: dict[str, Any], messages: Iterable[dict[str, Any]]) -> str:
        for key in ("solution", "completion", "answer", "label", "target"):
            if example.get(key) is not None:
                return str(example[key])

        for message in reversed(list(messages)):
            if message.get("role") != "assistant":
                continue
            return cls._content_to_text(message.get("content"))
        return ""

    @classmethod
    def _normalize_messages(cls, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", [])
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            normalized.append({"role": role, "content": [cls._normalize_part(p) for p in content]})
        return normalized

    @staticmethod
    def _normalize_part(part: Any) -> dict[str, Any]:
        if not isinstance(part, dict):
            return {"type": "text", "text": str(part)}
        part_type = part.get("type")
        if part_type in {"text", "image", "image_url"}:
            return dict(part)
        if part.get("text") is not None:
            return {"type": "text", "text": str(part.get("text"))}
        if part.get("image") is not None:
            return {"type": "image", "image": str(part.get("image"))}
        if part.get("image_url") is not None:
            return {"type": "image_url", "image_url": part.get("image_url")}
        return {"type": "text", "text": ""}

    @classmethod
    def _has_assistant(cls, messages: list[dict[str, Any]]) -> bool:
        return any(m.get("role") == "assistant" for m in messages)

    @classmethod
    def _content_to_text(cls, content: Any) -> str:
        if isinstance(content, str):
            return content
        if not isinstance(content, list):
            return ""
        pieces = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                pieces.append(str(part.get("text", "")))
        return "\n".join(pieces).strip()

    @classmethod
    def _keep_keys(cls) -> list[str]:
        return ["messages", "solution", "answer", "decoded_image"]
