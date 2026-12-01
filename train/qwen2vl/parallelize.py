# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Parallelization for Qwen2-VL: AC, compile and FSDP2 (FSDP only).

Same shape as ``train/smolvlm2/parallelize.py`` with one change: the 675M-param
vision tower is sharded **per block** before the tower itself. Handed to
``apply_fsdp_to_vision_encoder`` as one unit, its single monolithic all-gather
dies in the Neuron runtime building DMA descriptors (an ``allgather`` execution
error at step 1).
"""

import torch.nn as nn

from torchtitan.config import (
    CompileConfig,
    ParallelismConfig,
    TORCH_DTYPE_MAP,
    TrainingConfig,
)
from torchtitan.distributed import ParallelDims
from torchtitan.distributed.activation_checkpoint import ActivationCheckpointingConfig
from torchtitan.distributed.compile import apply_compile
from torchtitan.distributed.fsdp import (
    apply_fsdp_to_decoder,
    apply_fsdp_to_vision_encoder,
)
from torchtitan.distributed.full_dtensor import resolve_fsdp_mesh


def parallelize_qwen2vl(
    model: nn.Module,
    *,
    parallel_dims: ParallelDims,
    training: TrainingConfig,
    parallelism: ParallelismConfig,
    compile_config: CompileConfig,
    ac_config: ActivationCheckpointingConfig,
    dump_folder: str,
):
    if parallelism.spmd_backend == "full_dtensor":
        raise NotImplementedError(
            "full_dtensor is not supported for Qwen2-VL; use partial_dtensor."
        )
    if parallel_dims.tp_enabled or parallel_dims.cp_enabled or parallel_dims.pp_enabled:
        raise NotImplementedError("Qwen2-VL on Neuron supports FSDP only (no TP/CP/PP).")

    if ac_config is not None:
        ac = ac_config.build(dump_folder=dump_folder)
        ac.apply(model)
        ac.apply(model.vision_encoder)

    if compile_config.enable and "model" in compile_config.components:
        # Compiles each decoder block (model.layers) and each tower block
        # (vision_encoder.layers) -- both stacks are named "layers" for this.
        apply_compile(model, compile_config=compile_config, parallel_dims=parallel_dims)
        apply_compile(
            model.vision_encoder,
            compile_config=compile_config,
            parallel_dims=parallel_dims,
        )

    if parallelism.spmd_backend in ("full_dtensor", "spmd_types"):
        dp_mesh, dp_mesh_dims = resolve_fsdp_mesh(parallel_dims)
    else:
        dp_mesh_names = (
            ["dp_replicate", "fsdp"] if parallel_dims.dp_replicate_enabled else ["fsdp"]
        )
        dp_mesh = parallel_dims.get_mesh(dp_mesh_names)
        dp_mesh_dims = None

    fsdp_kwargs = dict(
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        pp_enabled=parallel_dims.pp_enabled,
        dp_mesh_dims=dp_mesh_dims,
    )
    for block in model.vision_encoder.layers:
        apply_fsdp_to_vision_encoder(block, dp_mesh, **fsdp_kwargs)
    apply_fsdp_to_vision_encoder(model.vision_encoder, dp_mesh, **fsdp_kwargs)

    apply_fsdp_to_decoder(
        model,
        dp_mesh,
        param_dtype=TORCH_DTYPE_MAP[training.mixed_precision_param],
        reduce_dtype=TORCH_DTYPE_MAP[training.mixed_precision_reduce],
        pp_enabled=parallel_dims.pp_enabled,
        cpu_offload=training.enable_cpu_offload,
        reshard_after_forward_policy=parallelism.fsdp_reshard_after_forward,
        dp_mesh_dims=dp_mesh_dims,
        enable_symm_mem=parallelism.enable_fsdp_symm_mem,
    )
    return model
