# Copyright (c) 2026 Amazon.com and Affiliates.
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace <-> torchtitan state dict conversion for Qwen2-VL-2B.

The safetensors on disk use the *old* layout (``model.layers.N``,
``visual.blocks.N``, ``visual.merger``), not transformers-5's module paths.
729 tensors; ``lm_head.weight`` is absent because it is tied to the embedding.
The model has 730 keys (the tie shows up twice), so ``to_hf`` drops
``lm_head.weight`` and a load reports it as the one missing key.

Everything is a rename except the patch embed: HF's Conv3d kernel
``[1280, 3, 2, 14, 14]`` becomes a ``Linear`` ``[1280, 1176]`` via
``flatten(1)`` -- the ``(c, pt, ph, pw)`` order ``vision_to_patches`` emits.
Q/K need no permutation: ``CosSinRoPE``/``MRoPE`` use HF's rotate-half layout.
"""

import re
from typing import Any

from torchtitan.models.common.rope import CosSinRoPE
from torchtitan.protocols.state_dict_adapter import StateDictAdapter
from torchtitan.tools.logging import logger

from .model import Qwen2VLModel

LORA_ADAPTER_SUFFIXES = (".lora_a.weight", ".lora_b.weight")

_TEXT = "model.layers.{}."
_VIS = "visual.blocks.{}."

_LAYERED_FROM_HF_MAP = {
    # Text decoder (q/k/v biased, o_proj bias-free).
    **{
        f"{_TEXT}self_attn.{hf}_proj.{p}": f"layers.{{}}.attention.qkv_linear.w{hf}.{p}"
        for hf in ("q", "k", "v")
        for p in ("weight", "bias")
    },
    f"{_TEXT}self_attn.o_proj.weight": "layers.{}.attention.wo.weight",
    f"{_TEXT}mlp.gate_proj.weight": "layers.{}.feed_forward.w1.weight",
    f"{_TEXT}mlp.up_proj.weight": "layers.{}.feed_forward.w3.weight",
    f"{_TEXT}mlp.down_proj.weight": "layers.{}.feed_forward.w2.weight",
    f"{_TEXT}input_layernorm.weight": "layers.{}.attention_norm.weight",
    f"{_TEXT}post_attention_layernorm.weight": "layers.{}.ffn_norm.weight",
    # Vision tower: names below the index match; HF "blocks" -> our "layers".
    **{
        f"{_VIS}{name}.{p}": f"vision_encoder.layers.{{}}.{name}.{p}"
        for name in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2", "norm1", "norm2")
        for p in ("weight", "bias")
    },
}

_HF_PATCH_EMBED = "visual.patch_embed.proj.weight"
_TT_PATCH_EMBED = "vision_encoder.patch_embed.weight"

_FLAT_FROM_HF_MAP = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.norm.weight": "norm.weight",
    _HF_PATCH_EMBED: _TT_PATCH_EMBED,
    "visual.merger.ln_q.weight": "vision_encoder.merger.norm.weight",
    "visual.merger.ln_q.bias": "vision_encoder.merger.norm.bias",
    "visual.merger.mlp.0.weight": "vision_encoder.merger.fc1.weight",
    "visual.merger.mlp.0.bias": "vision_encoder.merger.fc1.bias",
    "visual.merger.mlp.2.weight": "vision_encoder.merger.fc2.weight",
    "visual.merger.mlp.2.bias": "vision_encoder.merger.fc2.bias",
}

# Only the two block stacks carry an index; restricting the alternation keeps
# ``visual.merger.mlp.0`` out of it. Substitute with a backreference so
# ``blocks`` stays ``blocks`` (a literal "layers.{}." would rewrite it).
_LAYER_INDEX = re.compile(r"(layers|blocks)\.(\d+)\.")

# Tied to tok_embeddings; not in the HF checkpoint.
_TIED_KEY = "lm_head.weight"


def _abstract(key: str) -> tuple[str, str | None]:
    if match := _LAYER_INDEX.search(key):
        return _LAYER_INDEX.sub(r"\1.{}.", key, count=1), match.group(2)
    return key, None


class Qwen2VLStateDictAdapter(StateDictAdapter):
    def __init__(self, model_config: Qwen2VLModel.Config, hf_assets_path: str | None):
        super().__init__(model_config, hf_assets_path)
        self.from_hf_map = {**_LAYERED_FROM_HF_MAP, **_FLAT_FROM_HF_MAP}
        self.to_hf_map = {v: k for k, v in self.from_hf_map.items()}

    def _patch_shape(self) -> tuple[int, int, int, int]:
        # pyrefly: ignore [missing-attribute]
        in_features = self.model_config.vision_encoder.patch_embed.in_features
        # 1176 = 3 channels x temporal 2 x 14 x 14.
        temporal, channels = 2, 3
        patch = int(round((in_features // (channels * temporal)) ** 0.5))
        return channels, temporal, patch, patch

    def from_hf(self, hf_state_dict: dict[str, Any]) -> dict[str, Any]:
        self._validate_hf_rope_config(CosSinRoPE.Config)
        state_dict = {}
        for key, value in hf_state_dict.items():
            abstract, idx = _abstract(key)
            new_key = self.from_hf_map[abstract]
            if idx is not None:
                new_key = new_key.format(idx)
            if key == _HF_PATCH_EMBED:
                value = value.flatten(1)
            state_dict[new_key] = value
        return state_dict

    def to_hf(self, state_dict: dict[str, Any]) -> dict[str, Any]:
        hf_state_dict = {}
        num_lora_skipped = 0
        for key, value in state_dict.items():
            if key == _TIED_KEY:
                continue
            # LoRA adapters have no HF counterpart. Dropping them is what the load
            # path needs (dcp_load asks to_hf which tensors to read); it also means
            # an HF *export* holds only the frozen base -- save model-only DCP
            # instead to keep a fine-tune.
            if key.endswith(LORA_ADAPTER_SUFFIXES):
                num_lora_skipped += 1
                continue
            abstract, idx = _abstract(key)
            new_key = self.to_hf_map[abstract]
            if idx is not None:
                new_key = new_key.format(idx)
            if key == _TT_PATCH_EMBED:
                value = value.view(value.shape[0], *self._patch_shape())
            hf_state_dict[new_key] = value
        if num_lora_skipped:
            logger.info(
                f"to_hf: dropped {num_lora_skipped} LoRA adapter tensors (no HF "
                "equivalent; the model-only DCP checkpoint keeps them)."
            )
        return hf_state_dict
