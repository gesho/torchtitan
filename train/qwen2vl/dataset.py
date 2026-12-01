# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2-VL VQA dataloader: SmolVLM2's pipeline at Qwen geometry, plus 3-D positions.

Everything except the collator is reused from ``train.smolvlm2.dataset``
(streaming local VQA shards, fixed-size image processing, prompt-formatter
supervision). Configured with Qwen geometry (patch 14, temporal patch 2,
2x2 merge, fixed 448px, no tiling, OpenAI-CLIP mean/std),
torchtitan's ``MultiModalCollator`` with ``patch_order="block"`` already emits
HF-``Qwen2VLImageProcessor`` patches and, with ``build_mrope_positions=True``,
HF-``get_rope_index`` positions.

The only new step is :class:`Qwen2VLCollator`:

* route ``mrope_positions`` ``(B, S, 3)`` into ``positions`` -- the decoder's
  ``MRoPE`` consumes it there (a text-only batch gets its 1-D positions
  broadcast to three equal streams, which is what M-RoPE reduces to);
* pad ``pixel_values`` to ``max_images_per_batch`` zero images so its shape is
  static even when a sample was dropped (the scatter only reads as many vision
  rows as there are image placeholders, so padded images are never used).
"""

from dataclasses import dataclass
from typing import Any

import torch

from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.hf_datasets.multimodal.mm_collator import MultiModalCollator

from ..smolvlm2.dataset import MMDataLoader, SmolVLM2VQADataset, vqa_val_rows

__all__ = ["Qwen2VLCollator", "Qwen2VLDataLoader", "vqa_val_rows"]


@dataclass
class Qwen2VLCollator(MultiModalCollator):
    def __call__(
        self, batch: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], torch.Tensor]:
        input_dict, labels = super().__call__(batch)

        mrope = input_dict.pop("mrope_positions", None)
        if mrope is None:
            pos = input_dict["positions"]
            mrope = pos.unsqueeze(-1).expand(*pos.shape, 3).contiguous()
        input_dict["positions"] = mrope

        pixels = input_dict.get("pixel_values")
        if pixels is not None and pixels.shape[0] < self.max_images_per_batch:
            pad = pixels.new_zeros(
                self.max_images_per_batch - pixels.shape[0], *pixels.shape[1:]
            )
            input_dict["pixel_values"] = torch.cat([pixels, pad], dim=0)
        return input_dict, labels


class Qwen2VLDataLoader(MMDataLoader):
    """``MMDataLoader`` with :class:`Qwen2VLCollator` in place of the stock collator."""

    @dataclass(kw_only=True, slots=True)
    class Config(MMDataLoader.Config):
        pass

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: MultiModalTokenizer,
        seq_len: int,
        local_batch_size: int,
        **kwargs,
    ):
        if config.image_split_grid != 1:
            raise ValueError("Qwen2-VL is not tiled: image_split_grid must be 1.")
        dataset = SmolVLM2VQADataset(
            dataset_name=config.dataset,
            dataset_path=config.dataset_path,
            tokenizer=tokenizer,
            batch_size=local_batch_size,
            seq_len=seq_len,
            patch_size=config.patch_size,
            spatial_merge_size=config.spatial_merge_size,
            image_mean=config.image_mean,
            image_std=config.image_std,
            fixed_image_size=config.fixed_image_size,
            image_split_grid=config.image_split_grid,
            prompt_formatter=config.prompt_formatter,
            packing_buffer_size=config.packing_buffer_size,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            infinite=config.infinite,
        )
        collate_fn = Qwen2VLCollator(
            batch_size=local_batch_size,
            seq_len=seq_len,
            max_images_per_batch=config.max_images_per_batch,
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            spatial_merge_size=config.spatial_merge_size,
            tokenizer=tokenizer,
            build_mrope_positions=config.build_mrope_positions,
            patch_order="block",
        )
        # Skip MMDataLoader.__init__ (it builds the stock collator); everything it
        # does besides that is reproduced above.
        ParallelAwareDataloader.__init__(
            self,
            dataset,
            dp_rank=dp_rank,
            dp_world_size=dp_world_size,
            num_workers=config.num_workers,
            persistent_workers=config.persistent_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            batch_size=local_batch_size,
            collate_fn=collate_fn,
        )
