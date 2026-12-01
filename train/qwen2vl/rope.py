# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2-VL multimodal RoPE (M-RoPE), contiguous-chunk layout.

Qwen2-VL rotates each attention head with three position streams -- temporal,
height, width -- taken from **contiguous** slices of the head dim: with
``mrope_section = (16, 24, 24)`` frequency columns 0-15 read the T position,
16-39 H and 40-63 W. ``CosSinRoPE``'s cache is ``cat([cos(theta), sin(theta)])``
with ``theta = cat([freqs, freqs])`` (rotate-half), so that 64-column pattern
repeats inside cos and inside sin, hence ``list(mrope_section) * 2``.

This is deliberately *not* ``torchtitan.models.qwen3_5.rope.MRoPE``, which
interleaves the streams with stride 3 (the Qwen3-VL layout) and would silently
scramble the pretrained channels. Kernel taken from
``train/porting_qwen/reference/qwen2vl_hard_parts.md`` section 1.

Everything except the cache lookup is plain ``CosSinRoPE``: real dtypes only
(neuronx-cc rejects complex), rotate-half application, and a 1-D/2-D
``positions`` (or ``None``) falls through to the parent unchanged -- which for a
text-only sequence is exactly what M-RoPE reduces to, since all three streams
are equal there.
"""

from dataclasses import dataclass, field

import torch

from torchtitan.models.common.rope import _maybe_check_max_pos, CosSinRoPE

__all__ = ["MRoPE"]


class MRoPE(CosSinRoPE):
    @dataclass(kw_only=True, slots=True)
    class Config(CosSinRoPE.Config):
        mrope_section: list[int] = field(default_factory=lambda: [16, 24, 24])

        def __post_init__(self):
            if sum(self.mrope_section) * 2 != self.dim:
                raise ValueError(
                    f"sum(mrope_section)*2 = {sum(self.mrope_section) * 2} must equal "
                    f"the rope dim (head_dim) {self.dim}."
                )

    def _reshape_cache(
        self,
        query: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # (batch, seq, 3) positions -> M-RoPE; 2-D / None -> plain CosSinRoPE.
        if positions is not None and positions.ndim == 3:
            return self._compute_mrope_cache(positions)
        return super()._reshape_cache(query, positions)

    def _compute_mrope_cache(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Build the ``(batch, seq, 1, head_dim * 2)`` cos|sin cache from T/H/W ids."""
        rope_cache = self.cache  # (max_pos, head_dim * 2) == cat[cos, sin]
        head_dim = rope_cache.shape[-1] // 2
        cos_cache, sin_cache = rope_cache[:, :head_dim], rope_cache[:, head_dim:]
        _maybe_check_max_pos(position_ids, max_valid_pos=rope_cache.shape[0] - 1)
        pos = position_ids.long()

        cos_by_dim = [cos_cache[pos[..., d]] for d in range(3)]  # each (b, s, head_dim)
        sin_by_dim = [sin_cache[pos[..., d]] for d in range(3)]

        sections = list(self.config.mrope_section) * 2  # rotate-half duplication
        cos_chunks, sin_chunks, start = [], [], 0
        for i, width in enumerate(sections):
            sl = slice(start, start + width)
            cos_chunks.append(cos_by_dim[i % 3][..., sl])  # span i reads stream i % 3
            sin_chunks.append(sin_by_dim[i % 3][..., sl])
            start += width
        mrope_cos = torch.cat(cos_chunks, dim=-1)
        mrope_sin = torch.cat(sin_chunks, dim=-1)
        return torch.cat([mrope_cos, mrope_sin], dim=-1).unsqueeze(2)
