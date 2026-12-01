# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2-VL chat format for training, including the default system turn.

Mirrors the checkpoint's ``chat_template.json`` for one user turn with images::

    <|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n
    <|im_start|>user\\n<|vision_start|><|image_pad|>*256<|vision_end|>{question}<|im_end|>\\n
    <|im_start|>assistant\\n

The prompt is masked out of the labels; the completion is the answer, and the
dataset's ``add_eos`` appends ``<|im_end|>`` (the tokenizer's EOS), so the model
is trained to close its turn. Same contract as ``train.smolvlm2.prompt``.
"""

from torchtitan.components.tokenizer import MultiModalTokenizer

__all__ = ["DEFAULT_SYSTEM", "format_qwen2vl_prompt"]

DEFAULT_SYSTEM = "You are a helpful assistant."


def format_qwen2vl_prompt(
    texts: list[str | None],
    *,
    num_vision_tokens: list[int],
    tile_grid: int,
    tokenizer: MultiModalTokenizer,
    system: str = DEFAULT_SYSTEM,
) -> tuple[str, str]:
    """Build ``(prompt, completion)``.

    Args:
        texts: interleaved text with ``None`` at each image slot; the last
            non-``None`` entry is the answer (completion).
        num_vision_tokens: placeholders per image (256 at 448px).
        tile_grid: must be 1 -- Qwen2-VL is not tiled here.
        tokenizer: supplies the image / vision start / end strings.
    """
    if tile_grid != 1:
        raise ValueError("Qwen2-VL uses one 448px view per image (tile_grid=1).")
    num_images = sum(t is None for t in texts)
    if num_images != len(num_vision_tokens):
        raise ValueError(
            f"{num_images} image slots but {len(num_vision_tokens)} token counts"
        )
    completion_idx = max(
        (i for i, t in enumerate(texts) if t is not None), default=None
    )
    completion = "" if completion_idx is None else texts[completion_idx]

    parts, image_idx = [], 0
    for i, text in enumerate(texts):
        if i == completion_idx:
            continue
        if text is None:
            parts.append(
                # pyrefly: ignore [missing-attribute]
                f"{tokenizer.vision_start_token}"
                # pyrefly: ignore [missing-attribute]
                f"{tokenizer.image_token * num_vision_tokens[image_idx]}"
                # pyrefly: ignore [missing-attribute]
                f"{tokenizer.vision_end_token}"
            )
            image_idx += 1
        else:
            parts.append(text)

    prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{''.join(parts)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return prompt, completion
