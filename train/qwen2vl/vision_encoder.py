# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""Qwen2-VL vision tower (ViT-675M) and patch merger, static-shape for Trainium.

Architecture (HF ``Qwen2VisionTransformerPretrainedModel``): a bias-free Conv3d
patch embed, 32 pre-norm blocks of full bidirectional attention with 2-D vision
RoPE (no windows, no learned position embedding), a fused ``qkv`` projection,
a ``fc1 -> quick_gelu -> fc2`` MLP, LayerNorms (with bias) everywhere, and a
``LayerNorm -> 2x2 merge -> Linear -> GELU -> Linear`` merger into the text dim.

Deviations from HF, all for static shapes on Neuron:

* **Patches in, Linear patch embed.** The collator hands us
  ``(num_images, 1024, 1176)`` block-ordered patches flattened as
  ``(c, pt, ph, pw)``, which is ``Conv3d.weight.flatten(1)``'s order, so the
  Conv3d is a bias-free ``Linear(1176 -> 1280)``.
* **No ``cu_seqlens``.** Every image is a fixed 448x448 (32x32 patches), so the
  tower runs batched ``(num_images, 1024, dim)`` SDPA with ``is_causal=False``;
  per-image attention falls out of the batch dimension.
* **Precomputed vision RoPE.** With a fixed grid the 2-D rotary cos|sin table is
  a constant, built once into a non-persistent buffer in ``_init_self_buffers``.

Naming: the block stack is ``layers`` (torchtitan's AC/compile look that name up
literally); the adapter maps HF's ``visual.blocks.N``. Linears are named
``qkv``/``proj``/``fc1``/``fc2`` -- disjoint from the decoder LoRA targets
(``wq``/``wkv``/``wo``), because ``LoRAConverter`` matches the last FQN segment.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from torchtitan.models.common import Linear
from torchtitan.models.common.attention import ScaledDotProductAttention
from torchtitan.models.common.nn_modules import LayerNorm
from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.protocols.module import Module, ModuleList

__all__ = [
    "Qwen2VLPatchMerger",
    "Qwen2VLVisionAttention",
    "Qwen2VLVisionBlock",
    "Qwen2VLVisionEncoder",
    "Qwen2VLVisionMLP",
]


def _block_order_rope_cache(
    *, grid_h: int, grid_w: int, merge_size: int, head_dim: int, theta: float
) -> torch.Tensor:
    """2-D vision RoPE cos|sin table for one image, in block (merge-group) order.

    Adapted from ``torchtitan/models/qwen3_5/vision_encoder.py``
    (``VisionRotaryEmbedding`` + ``_compute_2d_rope_cache``), specialised to a
    single fixed grid. Row and column each get ``head_dim // 4`` frequencies,
    concatenated (not interleaved) -- HF's ``(pos.unsqueeze(-1) * inv_freq)
    .flatten(1)`` over ``[h, w]`` -- then duplicated for rotate-half.

    Returns:
        ``(grid_h * grid_w, head_dim * 2)`` float32, ``cat([cos, sin])``.
    """
    rot_dim = head_dim // 2  # HF VisionRotaryEmbedding(head_dim // 2)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float) / rot_dim)
    )  # (head_dim // 4,)

    mh, mw = grid_h // merge_size, grid_w // merge_size
    row_base = torch.arange(mh) * merge_size
    col_base = torch.arange(mw) * merge_size
    intra = torch.arange(merge_size)
    # Sequence order (block_row, block_col, intra_row, intra_col), matching
    # vision_to_patches(patch_order="block") and HF's processor.
    row_idx = (
        (row_base[:, None, None, None] + intra[None, None, :, None])
        .expand(mh, mw, merge_size, merge_size)
        .reshape(-1)
    )
    col_idx = (
        (col_base[None, :, None, None] + intra[None, None, None, :])
        .expand(mh, mw, merge_size, merge_size)
        .reshape(-1)
    )
    freqs = torch.cat(
        [torch.outer(row_idx.float(), inv_freq), torch.outer(col_idx.float(), inv_freq)],
        dim=-1,
    )  # (n_patches, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)  # (n_patches, head_dim)
    return torch.cat([emb.cos(), emb.sin()], dim=-1)


class Qwen2VLVisionAttention(Module):
    """Bidirectional MHA with a fused ``qkv`` laid out ``(seq, 3, heads, head_dim)``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        n_heads: int
        qkv: Linear.Config
        proj: Linear.Config
        inner_attention: ScaledDotProductAttention.Config = field(
            default_factory=ScaledDotProductAttention.Config
        )

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.dim % config.n_heads != 0:
            raise ValueError(f"dim {config.dim} not divisible by {config.n_heads} heads")
        self.n_heads = config.n_heads
        self.head_dim = config.dim // config.n_heads
        self.qkv = config.qkv.build()
        self.proj = config.proj.build()
        self.inner_attention = config.inner_attention.build()

    def forward(self, x: torch.Tensor, rope_cache: torch.Tensor) -> torch.Tensor:
        bs, seq, _ = x.shape
        q, k, v = self.qkv(x).view(bs, seq, 3, self.n_heads, self.head_dim).unbind(2)
        # Same rotate-half maths (in fp32) as HF apply_rotary_pos_emb_vision.
        q, k = CosSinRoPE.apply_rotary_emb(q, k, rope_cache)
        # A vision tower is bidirectional; SDPA defaults to causal.
        out = self.inner_attention(q, k, v, is_causal=False)
        return self.proj(out.reshape(bs, seq, -1))


class Qwen2VLVisionMLP(Module):
    """``fc1 -> quick_gelu -> fc2``, the activation applied functionally."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        fc1: Linear.Config
        fc2: Linear.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.fc1 = config.fc1.build()
        self.fc2 = config.fc2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(x)
        return self.fc2(h * torch.sigmoid(1.702 * h))  # quick_gelu


class Qwen2VLVisionBlock(Module):
    """Pre-norm block: ``x + attn(norm1(x)); x + mlp(norm2(x))``."""

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        norm1: LayerNorm.Config
        attn: Qwen2VLVisionAttention.Config
        norm2: LayerNorm.Config
        mlp: Qwen2VLVisionMLP.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm1 = config.norm1.build()
        self.attn = config.attn.build()
        self.norm2 = config.norm2.build()
        self.mlp = config.mlp.build()

    def forward(self, x: torch.Tensor, rope_cache: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), rope_cache)
        return x + self.mlp(self.norm2(x))


class Qwen2VLPatchMerger(Module):
    """LayerNorm, fold each contiguous 2x2 merge group, then Linear-GELU-Linear.

    Shape idea from ``qwen3_5.vision_encoder.PatchMerger``; Qwen2-VL uses exact
    (erf) GELU, applied functionally.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        merge_size: int
        norm: LayerNorm.Config
        fc1: Linear.Config
        fc2: Linear.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.merge_unit = config.merge_size**2
        self.norm = config.norm.build()
        self.fc1 = config.fc1.build()
        self.fc2 = config.fc2.build()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, seq, dim = x.shape
        x = self.norm(x).reshape(n, seq // self.merge_unit, dim * self.merge_unit)
        return self.fc2(F.gelu(self.fc1(x)))


class Qwen2VLVisionEncoder(Module):
    """``(num_images, n_patches, 1176)`` patches -> ``(num_images, n_tokens, text_dim)``.

    For 448px images: ``(N, 1024, 1176) -> (N, 256, 1536)``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        dim: int
        n_heads: int
        grid_size: int
        """Patches per image side (32 for 448px at patch 14)."""
        merge_size: int
        rope_theta: float = 10000.0
        patch_embed: Linear.Config
        layers: list
        """list[Qwen2VLVisionBlock.Config]."""
        merger: Qwen2VLPatchMerger.Config

    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.grid_size % config.merge_size != 0:
            raise ValueError("merge_size must divide grid_size")
        self.grid_size = config.grid_size
        self.merge_size = config.merge_size
        self.head_dim = config.dim // config.n_heads
        self.rope_theta = config.rope_theta
        self.n_patches = config.grid_size**2
        self.n_vision_tokens = self.n_patches // config.merge_size**2

        self.patch_embed = config.patch_embed.build()
        self.layers = ModuleList([layer.build() for layer in config.layers])
        self.merger = config.merger.build()
        # Geometry-derived constant -> non-persistent, never in the state dict.
        self.register_buffer("rope_cache", self._compute_rope_cache(), persistent=False)

    def _compute_rope_cache(self) -> torch.Tensor:
        return _block_order_rope_cache(
            grid_h=self.grid_size,
            grid_w=self.grid_size,
            merge_size=self.merge_size,
            head_dim=self.head_dim,
            theta=self.rope_theta,
        )

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        device = buffer_device if buffer_device is not None else self.rope_cache.device
        self.rope_cache = self._compute_rope_cache().to(device)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        n_images, n_patches, _ = patches.shape
        if n_patches != self.n_patches:
            raise ValueError(
                f"expected {self.n_patches} patches per image (fixed geometry), "
                f"got {n_patches}"
            )
        x = self.patch_embed(patches)
        # (n_patches, 2*head_dim) -> (1, n_patches, 1, 2*head_dim): broadcasts over
        # images and heads.
        rope_cache = self.rope_cache[None, :, None, :]
        for layer in self.layers:
            x = layer(x, rope_cache)
        return self.merger(x)
