# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2-VL-2B: ViT tower + merger + Qwen2 decoder with M-RoPE.

Subclasses ``SmolVLM2Model`` to reuse its index-free vision-token scatter
(``_scatter_vision_embeds``: cumsum + fixed-shape ``index_select`` +
``torch.where``, no ``masked_scatter``) and its decoder-only FLOP accounting.
Only ``forward`` changes: the tower is Qwen's, and ``positions`` is the
host-built ``(batch, seq, 3)`` M-RoPE tensor, handed to every decoder layer
where ``MRoPE._reshape_cache`` consumes it.
"""

from dataclasses import dataclass

import torch

from torchtitan.models.common.attention import AttentionMasksType

from ..smolvlm2.model import SmolVLM2Model
from .vision_encoder import Qwen2VLVisionEncoder

__all__ = ["Qwen2VLModel"]


class Qwen2VLModel(SmolVLM2Model):
    @dataclass(kw_only=True, slots=True)
    class Config(SmolVLM2Model.Config):
        vision_encoder: Qwen2VLVisionEncoder.Config

    def forward(  # pyrefly: ignore [bad-override]
        self,
        tokens: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        attention_masks: AttentionMasksType | None = None,
        positions: torch.Tensor | None = None,
        special_tokens: dict[str, int] | None = None,
        **ignored,
    ):
        """Args mirror the multimodal collator's batch dict (see ``dataset.py``).

        ``positions``: ``(batch, seq, 3)`` T/H/W ids for M-RoPE; a 2-D tensor or
        ``None`` (text-only) falls back to plain 1-D RoPE, which is what M-RoPE
        reduces to without images. ``grid_thw`` and video kwargs land in
        ``ignored``: the geometry is fixed (448px, 32x32 patches).
        """
        x = self.tok_embeddings(tokens) if self.tok_embeddings is not None else tokens

        if pixel_values is not None:
            if special_tokens is None:
                raise ValueError("special_tokens is required with pixel_values.")
            vision_embeds = self.vision_encoder(pixel_values.to(x.dtype))
            x = self._scatter_vision_embeds(
                x,
                vision_embeds=vision_embeds,
                image_mask=tokens == special_tokens["image_id"],
            )

        for layer in self.layers.values():
            x = layer(x, attention_masks, positions)

        x = self.norm(x) if self.norm is not None else x
        if self._skip_lm_head:
            return x
        return self.lm_head(x) if self.lm_head is not None else x
