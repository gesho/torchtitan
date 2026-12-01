# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Host-side 3-D M-RoPE positions (HF ``Qwen2VLModel.get_rope_index``).

Where the image tokens sit in the sequence decides every token's (t, h, w)
position. Reading that on-device needs a host sync and recompiles per batch on
Trainium, so positions are built on the dataloader workers and shipped in the
batch as ``positions`` of shape ``(batch, seq, 3)``.

In training the batch positions come from torchtitan's
``MultiModalCollator(build_mrope_positions=True)``, which already reproduces
``get_rope_index`` (see ``train.qwen2vl.dataset``). This single-sequence
reference (from ``train/porting_qwen/reference/qwen2vl_hard_parts.md`` section 2)
is kept as an independent cross-check for the parity script and for scoring.
"""

import torch

__all__ = ["build_mrope_positions"]


def build_mrope_positions(
    input_ids: torch.Tensor,
    *,
    image_token_id: int,
    grid_h: int,
    grid_w: int,
    spatial_merge_size: int,
) -> torch.Tensor:
    """Return ``(seq, 3)`` T/H/W position ids for one unpadded sequence.

    Handles text-only and single-image-size sequences (every image block has the
    same ``grid_h x grid_w`` patch grid, which is the fixed-geometry case).
    """
    ids = input_ids.tolist()
    seq = len(ids)
    out = torch.zeros(3, seq, dtype=torch.long)
    gh, gw = grid_h // spatial_merge_size, grid_w // spatial_merge_size
    merged = gh * gw
    cur, j = 0, 0
    while j < seq:
        if ids[j] == image_token_id:  # an image block of `merged` tokens
            out[0, j : j + merged] = cur  # temporal: constant = block start
            out[1, j : j + merged] = (
                torch.arange(gh).view(gh, 1).expand(gh, gw).reshape(-1) + cur
            )
            out[2, j : j + merged] = (
                torch.arange(gw).view(1, gw).expand(gh, gw).reshape(-1) + cur
            )
            cur += max(gh, gw)  # resume offset AFTER the block
            j += merged
        else:  # text token: advance all 3 streams
            out[:, j] = cur
            cur += 1
            j += 1
    return out.permute(1, 0).contiguous()  # (seq, 3)
