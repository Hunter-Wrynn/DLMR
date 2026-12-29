from typing import Any

from data.multimodal import MultimodalParquetBuilder
from data.openmm.env import OpenMMEnv


class OpenMMBuilder(MultimodalParquetBuilder):
    env_cls = OpenMMEnv

    SYSTEM_PROMPT = (
        "You are a helpful assistant. Solve the problem with proper reasoning, "
        "and make sure to put the FINAL ANSWER inside \\boxed{}."
    )

    @classmethod
    def _preprocess(cls, example: dict[str, Any]) -> dict[str, Any]:
        output = super()._preprocess(example)
        messages = list(output.get("messages") or [])

        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {
                "role": "system",
                "content": [{"type": "text", "text": cls.SYSTEM_PROMPT}],
            })

        answer = output.get("answer")
        if answer:
            answer_str = str(answer).strip()
            for i in range(len(messages) - 1, -1, -1):
                msg = messages[i]
                if msg.get("role") != "assistant":
                    continue
                content = list(msg.get("content") or [])
                last_text_idx = None
                for j in range(len(content) - 1, -1, -1):
                    part = content[j]
                    if isinstance(part, dict) and part.get("type") == "text":
                        last_text_idx = j
                        break
                if last_text_idx is None:
                    content.append({"type": "text", "text": f"\\boxed{{{answer_str}}}"})
                else:
                    text = (content[last_text_idx].get("text") or "").rstrip()
                    if "\\boxed" not in text:
                        joiner = "" if text.endswith((" ", "\n", "")) else " "
                        text = f"{text}{joiner} \\boxed{{{answer_str}}}".strip()
                        content[last_text_idx] = {"type": "text", "text": text}
                msg["content"] = content
                messages[i] = msg
                break

        output["messages"] = messages
        return output
