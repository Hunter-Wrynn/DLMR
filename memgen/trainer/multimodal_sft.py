from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image
import torch
from transformers.processing_utils import ProcessorMixin
from trl import SFTTrainer


@dataclass
class QwenVLWeaverSFTCollator:
    processor: ProcessorMixin
    image_root: Path
    max_length: int | None = None

    def _normalize_messages(self, messages: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
        images: List[Image.Image] = []
        normalized: List[Dict[str, Any]] = []

        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", [])
            if content is None:
                content = []
            if not isinstance(content, list):
                content = list(content)

            new_content = []
            for part in content:
                part_type = part.get("type")
                if part_type == "image_url" or "image_url" in part:
                    url_info = part.get("image_url") or {}
                    rel_path = url_info.get("url")
                    if rel_path:
                        img_path = self.image_root / rel_path
                        if not img_path.exists():
                            fallback = self.image_root / "WeMath/blank_image.png"
                            img_path = fallback if fallback.exists() else img_path
                        image = Image.open(img_path).convert("RGB")
                        images.append(image)
                        new_content.append({"type": "image", "image": str(img_path)})
                elif part_type == "image":
                    img_path = Path(part.get("image", ""))
                    if not img_path.is_absolute():
                        img_path = self.image_root / img_path
                    if not img_path.exists():
                        fallback = self.image_root / "WeMath/blank_image.png"
                        img_path = fallback if fallback.exists() else img_path
                    image = Image.open(img_path).convert("RGB")
                    images.append(image)
                    new_content.append({"type": "image", "image": str(img_path)})
                elif part_type == "text" or "text" in part:
                    text = part.get("text") or ""
                    new_content.append({"type": "text", "text": text})

            normalized.append({"role": role, "content": new_content})

        return normalized, images

    def _split_prompt_completion(self, messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        assistant_idx = None
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].get("role") == "assistant":
                assistant_idx = idx
                break
        if assistant_idx is None:
            raise ValueError("No assistant message found for SFT sample.")
        prompt_messages = messages[:assistant_idx]
        completion_messages = messages[assistant_idx:]
        return prompt_messages, completion_messages

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts: List[str] = []
        images_batch: List[List[Image.Image]] = []
        prompt_lens: List[int] = []

        tokenizer = self.processor.tokenizer
        vision_token_ids = {
            tokenizer.convert_tokens_to_ids("<|image_pad|>"),
            tokenizer.convert_tokens_to_ids("<|vision_start|>"),
            tokenizer.convert_tokens_to_ids("<|vision_end|>"),
        }

        for feature in features:
            messages = feature.get("messages", [])
            messages, images = self._normalize_messages(messages)
            prompt_messages, completion_messages = self._split_prompt_completion(messages)

            prompt_ids = tokenizer.apply_chat_template(
                prompt_messages, tokenize=True, add_generation_prompt=True
            )
            if isinstance(prompt_ids[0], list):
                prompt_ids = prompt_ids[0]

            full_text = self.processor.apply_chat_template(
                prompt_messages + completion_messages, tokenize=False, add_generation_prompt=False
            )
            texts.append(full_text)
            images_batch.append(images)
            prompt_lens.append(len(prompt_ids))

        processor_kwargs = {"return_tensors": "pt", "padding": True}
        if self.max_length is not None:
            processor_kwargs["truncation"] = True
            processor_kwargs["max_length"] = self.max_length

        batch = self.processor(text=texts, images=images_batch, **processor_kwargs)
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        labels = input_ids.clone()

        for i, prompt_len in enumerate(prompt_lens):
            if prompt_len > labels.size(1):
                prompt_len = labels.size(1)
            labels[i, :prompt_len] = -100

        labels = labels.masked_fill(attention_mask == 0, -100)
        for token_id in vision_token_ids:
            labels = labels.masked_fill(input_ids == token_id, -100)

        batch["labels"] = labels
        return batch


class MultimodalSFTTrainer(SFTTrainer):
    def _prepare_dataset(self, dataset, processing_class, args, packing, formatting_func, dataset_name):
        return dataset
