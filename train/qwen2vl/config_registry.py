# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Trainer configs: LoRA fine-tune Qwen2-VL-2B-Instruct on VQA on Trainium.

LoRA is the default, not an opt-in: rank 128 on the decoder's attention
projections (``wq``/``wkv``/``wo``), with the vision tower and the (tied)
embedding explicitly frozen. A full fine-tune (AdamW state for 2.2B params)
risks exceeding HBM at the first optimizer step. ``lora_b`` starts at zero, so
step 1 of a LoRA run *is* the base model -- its loss is the reproducibility
check for the pretrained load.

Rank 128 because the PE array is 128 wide: any rank <= 128 costs the same wall
clock. ``alpha == rank`` (scale 1.0).

Env knobs (the lr lives in ``optimizer_kwargs``; ``--optimizer.lr`` is not a flag):
``QWEN2VL_LR`` (2e-4), ``QWEN2VL_LOCAL_BATCH_SIZE`` (4), ``QWEN2VL_SEQ_LEN`` (1024),
``QWEN2VL_LORA_RANK`` (128).
"""

import os

from ..checkpoint import NeuronCheckpointManager
from ..compile_support import register_neuron_rms_norm_decomposition

# aten._fused_rms_norm is illegal under the Neuron backend; register the
# decomposition into torch-neuronx's compile table before any compile.
register_neuron_rms_norm_decomposition()

from torchtitan.components.lora import _make_frozen_config, LoRAConverter
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optimizer import default_adamw, LRSchedulersContainer
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import ParallelismConfig, TrainingConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.trainer import Trainer

from ..metrics import NeuronMetricsProcessor
from ..validate import NeuronValidator
from . import (
    IMAGE_MEAN,
    IMAGE_SIZE,
    IMAGE_STD,
    MERGE_SIZE,
    model_registry,
    PATCH_SIZE,
    QWEN2VL_SPECIAL_TOKENS,
    TEMPORAL_PATCH_SIZE,
)
from .dataset import Qwen2VLDataLoader, vqa_val_rows
from .prompt import format_qwen2vl_prompt

# Built into the image at <workshop>/qwen2_vl, one level above the code root.
HF_ASSETS_PATH = "../qwen2_vl"

_DATASET = "cauldron-vqa"
_LOCAL_BATCH_SIZE = int(os.getenv("QWEN2VL_LOCAL_BATCH_SIZE") or "4")
# 256 vision tokens + ~30 of chat framing + question/answer. Multiple of 512 for
# the fused NKI SDPA kernel.
_SEQ_LEN = int(os.getenv("QWEN2VL_SEQ_LEN") or "1024")
_LORA_RANK = int(os.getenv("QWEN2VL_LORA_RANK") or "128")
_LORA_ALPHA = float(os.getenv("QWEN2VL_LORA_ALPHA") or str(_LORA_RANK))
LORA_TARGETS = ["wq", "wkv", "wo"]
_LR = float(os.getenv("QWEN2VL_LR") or "2e-4")


def lora_model_spec(flavor: str = "2B"):
    """``model_registry(flavor)`` with LoRA on, tower and embedding frozen.

    The explicit freezes keep the intent independent of how LoRAConverter
    treats non-Linear configs: one trainable parameter in the tower (e.g. a
    LayerNorm) would force dgrad through all 32 blocks, and the embedding is
    tied to ``lm_head``.
    """
    spec = model_registry(
        flavor,
        converters=[
            LoRAConverter.Config(
                rank=_LORA_RANK, alpha=_LORA_ALPHA, target_modules=LORA_TARGETS
            )
        ],
    )
    spec.model.vision_encoder = _make_frozen_config(spec.model.vision_encoder)
    spec.model.tok_embeddings = _make_frozen_config(spec.model.tok_embeddings)
    return spec


def _dataloader(
    dataset: str, *, local_batch_size: int, **kwargs
) -> Qwen2VLDataLoader.Config:
    """Qwen geometry: 448px, patch 14, temporal 2, 2x2 merge, no tiling, CLIP norm.

    ``pixel_values`` is ``(local_batch_size, 1024, 1176)`` every step (the
    collator pads missing images), and ``positions`` is ``(B, S, 3)``.
    """
    return Qwen2VLDataLoader.Config(
        dataset=dataset,
        max_images_per_batch=local_batch_size,
        patch_size=PATCH_SIZE,
        temporal_patch_size=TEMPORAL_PATCH_SIZE,
        spatial_merge_size=MERGE_SIZE,
        fixed_image_size=IMAGE_SIZE,
        image_split_grid=1,
        build_mrope_positions=True,
        prompt_formatter=format_qwen2vl_prompt,
        min_pixels=IMAGE_SIZE**2,
        max_pixels=IMAGE_SIZE**2,
        image_mean=IMAGE_MEAN,
        image_std=IMAGE_STD,
        **kwargs,
    )


def _trainer_config(*, spec, steps: int, load_only: bool) -> Trainer.Config:
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(spec)),
        ),
        hf_assets_path=HF_ASSETS_PATH,
        tokenizer=MultiModalTokenizer.Config(**QWEN2VL_SPECIAL_TOKENS),
        metrics=NeuronMetricsProcessor.Config(log_freq=10),
        model_spec=spec,
        dataloader=_dataloader(_DATASET, local_batch_size=_LOCAL_BATCH_SIZE),
        optimizer=default_adamw(lr=_LR),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=20),
        training=TrainingConfig(
            local_batch_size=_LOCAL_BATCH_SIZE,
            seq_len=_SEQ_LEN,
            steps=steps,
        ),
        parallelism=ParallelismConfig(
            data_parallel_shard_degree=-1,
            # Hand-assembled model -> plain-tensor params; the default spmd_types /
            # full_dtensor path requires DTensor params.
            spmd_backend="partial_dtensor",
        ),
        validator=NeuronValidator.Config(
            enable=False,  # --validator.enable; pass --validator.steps 20
            freq=50,
            steps=vqa_val_rows() // (_LOCAL_BATCH_SIZE * 4),
            dataloader=_dataloader(
                f"{_DATASET}-val",
                local_batch_size=_LOCAL_BATCH_SIZE,
                num_workers=2,
                prefetch_factor=2,
            ),
        ),
        checkpoint=NeuronCheckpointManager.Config(
            enable=True,
            interval=steps,
            initial_load_path=os.path.abspath(HF_ASSETS_PATH),
            initial_load_in_hf=True,
            initial_load_model_only=True,
            last_save_model_only=True,
            load_only=load_only,
        ),
        activation_checkpoint=None,
    )


def qwen2vl_2b_debug() -> Trainer.Config:
    """Milestone 4: the real 2B model + LoRA, 2 steps, no final save."""
    return _trainer_config(spec=lora_model_spec("2B"), steps=2, load_only=True)


def qwen2vl_2b_lora() -> Trainer.Config:
    """Milestone 5: LoRA fine-tune, saving a model-only DCP checkpoint at the end."""
    return _trainer_config(spec=lora_model_spec("2B"), steps=300, load_only=False)
