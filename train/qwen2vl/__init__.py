# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2-VL-2B-Instruct on AWS Trainium under torchtitan 0.3.0.

Assembled, not transcribed:

* decoder   -- torchtitan ``Llama3TransformerBlock`` on the ``Decoder`` base
  (via ``SmolVLM2Model``), with a hand-built biased-QKV ``GQAttention.Config``,
  ``FeedForward`` SwiGLU, ``RMSNorm(eps=1e-6)``, tied embeddings, and
  contiguous-chunk ``MRoPE`` (``rope.py``);
* tower     -- a small full-attention SDPA ViT (``vision_encoder.py``) whose RoPE
  table / merger shape are adapted from ``torchtitan.models.qwen3_5``;
* scatter   -- ``SmolVLM2Model._scatter_vision_embeds`` (index-free), reused;
* Neuron    -- sdpa built directly, partial_dtensor FSDP, NeuronCheckpointManager,
  NeuronValidator, the RMSNorm decomposition (see ``config_registry.py``).

Fixed geometry, because Trainium compiles one graph per shape: 448x448 images ->
32x32 patches of 14px -> 2x2 merge -> 256 vision tokens per image.
"""

from torchtitan.distributed.pipeline_parallel import pipeline_llm
from torchtitan.models.common import Embedding, Linear, RMSNorm
from torchtitan.models.common.attention import (
    GQAttention,
    QKVLinear,
    ScaledDotProductAttention,
)
from torchtitan.models.common.feed_forward import FeedForward
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.models.llama3.model import Llama3TransformerBlock
from torchtitan.models.utils import validate_converter_order
from torchtitan.protocols.model import ModelConfigConverter
from torchtitan.protocols.model_spec import ModelSpec

from .model import Qwen2VLModel
from .parallelize import parallelize_qwen2vl
from .rope import MRoPE
from .state_dict_adapter import Qwen2VLStateDictAdapter
from .vision_encoder import (
    Qwen2VLPatchMerger,
    Qwen2VLVisionAttention,
    Qwen2VLVisionBlock,
    Qwen2VLVisionEncoder,
    Qwen2VLVisionMLP,
)

__all__ = [
    "IMAGE_SIZE",
    "MERGE_SIZE",
    "N_VISION_TOKENS",
    "PATCH_SIZE",
    "QWEN2VL_SPECIAL_TOKENS",
    "TEMPORAL_PATCH_SIZE",
    "Qwen2VLModel",
    "model_registry",
    "qwen2vl_configs",
]

QWEN2VL_SPECIAL_TOKENS = {
    "image_token": "<|image_pad|>",
    "video_token": "<|video_pad|>",
    "vision_start_token": "<|vision_start|>",
    "vision_end_token": "<|vision_end|>",
    "pad_token": "<|endoftext|>",
}

IMAGE_SIZE = 448
PATCH_SIZE = 14
MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 2
GRID_SIZE = IMAGE_SIZE // PATCH_SIZE  # 32
N_VISION_TOKENS = (GRID_SIZE // MERGE_SIZE) ** 2  # 256
PATCH_DIM = 3 * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE  # 1176

# OpenAI-CLIP normalization (preprocessor_config.json), not SmolVLM's 0.5/0.5.
IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)

# Text RoPE cache length before the trainer resizes it to training.seq_len.
# (The checkpoint's 32768 would cost ~1 GiB of fp32 cache across 28 layers.)
_DEFAULT_MAX_SEQ_LEN = 4096


def _linear(i: int, o: int, bias: bool) -> Linear.Config:
    # No param_init: every weight comes from the checkpoint, and Linear falls
    # back to reset_parameters() for the (unused) from-scratch path.
    return Linear.Config(in_features=i, out_features=o, bias=bias)


def _build_text_layers(
    *,
    n_layers: int,
    dim: int,
    n_heads: int,
    n_kv_heads: int,
    head_dim: int,
    hidden_dim: int,
    rope_theta: float,
    mrope_section: list[int],
    norm_eps: float,
    max_seq_len: int,
) -> list[Llama3TransformerBlock.Config]:
    """Qwen2 decoder layers on torchtitan's llama3 block.

    Hand-built rather than ``make_gqa_config``/``make_ffn_config``: those cannot
    set ``bias=True`` (Qwen2 has q/k/v bias) and require ``param_init``.
    ``head_dim`` is set explicitly -- GQAttention only applies the
    ``head_dim**-0.5`` scale when it is given.
    """

    def layer() -> Llama3TransformerBlock.Config:
        return Llama3TransformerBlock.Config(
            attention_norm=RMSNorm.Config(normalized_shape=dim, eps=norm_eps),
            ffn_norm=RMSNorm.Config(normalized_shape=dim, eps=norm_eps),
            attention=GQAttention.Config(
                dim=dim,
                n_heads=n_heads,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                qkv_linear=QKVLinear.Config(
                    head_dim=head_dim,
                    wq=_linear(dim, n_heads * head_dim, bias=True),
                    wkv=_linear(dim, n_kv_heads * head_dim, bias=True),  # -> wk, wv
                ),
                wo=_linear(n_heads * head_dim, dim, bias=False),
                # 0.3.0's get_attention_config rejects sdpa for LMs; sdpa is the
                # only backend that runs on Trainium, so build it directly.
                inner_attention=ScaledDotProductAttention.Config(),
                rope=MRoPE.Config(
                    dim=head_dim,
                    max_seq_len=max_seq_len,
                    theta=rope_theta,
                    scaling="none",
                    mrope_section=list(mrope_section),
                ),
            ),
            feed_forward=FeedForward.Config(
                w1=_linear(dim, hidden_dim, bias=False),
                w2=_linear(hidden_dim, dim, bias=False),
                w3=_linear(dim, hidden_dim, bias=False),
            ),
        )

    return [layer() for _ in range(n_layers)]


def _build_vision_encoder(
    *, n_layers: int, dim: int, n_heads: int, mlp_ratio: int, text_dim: int
) -> Qwen2VLVisionEncoder.Config:
    def norm(d: int) -> LayerNorm.Config:
        return LayerNorm.Config(normalized_shape=d, eps=1e-6)

    hidden = dim * mlp_ratio
    merged = dim * MERGE_SIZE**2
    return Qwen2VLVisionEncoder.Config(
        dim=dim,
        n_heads=n_heads,
        grid_size=GRID_SIZE,
        merge_size=MERGE_SIZE,
        rope_theta=10000.0,  # vision RoPE theta; config.json's 1e6 is the text one
        patch_embed=_linear(PATCH_DIM, dim, bias=False),  # was a bias-free Conv3d
        layers=[
            Qwen2VLVisionBlock.Config(
                norm1=norm(dim),
                attn=Qwen2VLVisionAttention.Config(
                    dim=dim,
                    n_heads=n_heads,
                    qkv=_linear(dim, 3 * dim, bias=True),
                    proj=_linear(dim, dim, bias=True),
                ),
                norm2=norm(dim),
                mlp=Qwen2VLVisionMLP.Config(
                    fc1=_linear(dim, hidden, bias=True),
                    fc2=_linear(hidden, dim, bias=True),
                ),
            )
            for _ in range(n_layers)
        ],
        merger=Qwen2VLPatchMerger.Config(
            merge_size=MERGE_SIZE,
            norm=norm(dim),
            fc1=_linear(merged, merged, bias=True),
            fc2=_linear(merged, text_dim, bias=True),
        ),
    )


def _2b() -> Qwen2VLModel.Config:
    dim = 1536
    vocab_size = 151936
    norm_eps = 1e-6
    return Qwen2VLModel.Config(
        dim=dim,
        vocab_size=vocab_size,
        tok_embeddings=Embedding.Config(num_embeddings=vocab_size, embedding_dim=dim),
        norm=RMSNorm.Config(normalized_shape=dim, eps=norm_eps),
        lm_head=_linear(dim, vocab_size, bias=False),
        enable_weight_tying=True,  # tie_word_embeddings: true
        layers=_build_text_layers(
            n_layers=28,
            dim=dim,
            n_heads=12,
            n_kv_heads=2,
            head_dim=128,
            hidden_dim=8960,
            rope_theta=1_000_000.0,
            mrope_section=[16, 24, 24],
            norm_eps=norm_eps,
            max_seq_len=_DEFAULT_MAX_SEQ_LEN,
        ),
        vision_encoder=_build_vision_encoder(
            n_layers=32, dim=1280, n_heads=16, mlp_ratio=4, text_dim=dim
        ),
    )


def _debugmodel() -> Qwen2VLModel.Config:
    """Two decoder and two tower layers, real geometry and widths otherwise."""
    config = _2b()
    config.layers = config.layers[:2]
    config.vision_encoder.layers = config.vision_encoder.layers[:2]
    return config


qwen2vl_configs = {"2B": _2b, "debugmodel": _debugmodel}


def model_registry(
    flavor: str,
    converters: list[ModelConfigConverter.Config] | None = None,
) -> ModelSpec:
    config = qwen2vl_configs[flavor]()
    if converters is not None:
        validate_converter_order(converters)
        for c in converters:
            c.build().convert(config)
    return ModelSpec(
        name="qwen2vl",
        flavor=flavor,
        model=config,
        parallelize_fn=parallelize_qwen2vl,
        pipelining_fn=pipeline_llm,
        post_optimizer_build_fn=None,
        state_dict_adapter=Qwen2VLStateDictAdapter,
    )
