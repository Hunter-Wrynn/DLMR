from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image
import logging
import torch
from transformers.processing_utils import ProcessorMixin
from trl import SFTTrainer


@dataclass
class QwenVLInjectorSFTCollator:
    processor: ProcessorMixin
    image_root: Path
    max_length: int | None = None
    blank_image_path: Path | None = field(default=None, init=False)
    max_blank_image_warnings: int = 20
    _blank_image_warning_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self):
        default_blank = self.image_root / "WeMath/blank_image.png"
        if default_blank.exists():
            self.blank_image_path = default_blank
            return
        matches = list(self.image_root.rglob("blank_image.png"))
        self.blank_image_path = matches[0] if matches else None

    def _maybe_warn_blank_image(self, part: Dict[str, Any], resolved_path: Path, reason: str) -> None:
        if self._blank_image_warning_count >= self.max_blank_image_warnings:
            return
        self._blank_image_warning_count += 1
        logging.warning(
            "Using blank image fallback (%s): resolved_path=%s, part=%s",
            reason,
            str(resolved_path),
            json.dumps(part, ensure_ascii=False),
        )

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
                if part_type == "image_url" or (part_type is None and part.get("image_url")):
                    url_info = part.get("image_url") or {}
                    rel_path = url_info.get("url")
                    if not rel_path:
                        if self.blank_image_path is None:
                            raise FileNotFoundError(f"Missing image_url.url and no blank_image.png under {self.image_root}")
                        img_path = self.blank_image_path
                        self._maybe_warn_blank_image(part, img_path, reason="missing image_url.url")
                    else:
                        img_path = self.image_root / rel_path
                        if not img_path.exists():
                            if self.blank_image_path is None:
                                raise FileNotFoundError(f"Image not found: {img_path} (and no blank_image.png under {self.image_root})")
                            self._maybe_warn_blank_image(part, self.blank_image_path, reason=f"missing file: {rel_path}")
                            img_path = self.blank_image_path
                    image = Image.open(img_path).convert("RGB")
                    images.append(image)
                    new_content.append({"type": "image", "image": str(img_path)})
                elif part_type == "image":
                    img_path = Path(part.get("image", ""))
                    if not img_path.is_absolute():
                        img_path = self.image_root / img_path
                    if not img_path.exists():
                        if self.blank_image_path is None:
                            raise FileNotFoundError(f"Image not found: {img_path} (and no blank_image.png under {self.image_root})")
                        self._maybe_warn_blank_image(part, self.blank_image_path, reason=f"missing file: {str(img_path)}")
                        img_path = self.blank_image_path
                    image = Image.open(img_path).convert("RGB")
                    images.append(image)
                    new_content.append({"type": "image", "image": str(img_path)})
                elif part_type == "text" or (part_type is None and part.get("text") is not None):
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

            full_text = self.processor.apply_chat_template(
                prompt_messages + completion_messages, tokenize=False, add_generation_prompt=False
            )
            prompt_text = self.processor.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            prompt_inputs = self.processor(
                text=[prompt_text],
                images=[images],
                return_tensors="pt",
                padding=True,
            )
            prompt_ids = prompt_inputs["input_ids"][0].tolist()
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
