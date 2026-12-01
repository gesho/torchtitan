"""Milestones 2+3 (+ the milestone-4 batch contract): adapter key map and CPU parity vs HF.

Run from the code root:  PYTHONPATH=. python scratch/m23.py
The HF import lives here only -- the package never imports transformers' qwen2_vl.
"""

import torch  # first: avoids the torchtitan circular import

import glob
import itertools
import json
import sys
import time

from safetensors.torch import load_file

from torchtitan.components.tokenizer import MultiModalTokenizer

from train.qwen2vl import (
    MERGE_SIZE,
    model_registry,
    N_VISION_TOKENS,
    QWEN2VL_SPECIAL_TOKENS,
)
from train.qwen2vl.config_registry import _dataloader, HF_ASSETS_PATH
from train.qwen2vl.positions import build_mrope_positions
from train.qwen2vl.state_dict_adapter import Qwen2VLStateDictAdapter

torch.manual_seed(0)
W = HF_ASSETS_PATH
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


# ---------------------------------------------------------------- milestone 2
t0 = time.time()
spec = model_registry("2B")
with torch.device("meta"):
    model = spec.model.build()
model.to_empty(device="cpu")
model.init_weights(buffer_device=torch.device("cpu"))
model.eval()

hf_sd = {}
for f in sorted(glob.glob(f"{W}/model-*.safetensors")):
    hf_sd.update(load_file(f))
hf_sd = {k: v.float() for k, v in hf_sd.items()}
check("checkpoint has 729 tensors", len(hf_sd) == 729, len(hf_sd))

adapter = Qwen2VLStateDictAdapter(spec.model, W)
tt_sd = adapter.from_hf(hf_sd)
model_sd = model.state_dict()
check("model has 730 keys", len(model_sd) == 730, len(model_sd))
shape_bad = [k for k, v in tt_sd.items() if k in model_sd and model_sd[k].shape != v.shape]
check("from_hf shapes match model", not shape_bad, shape_bad[:5])

res = model.load_state_dict(tt_sd, strict=False)
check(
    "load: 0 unexpected, missing == [lm_head.weight]",
    not res.unexpected_keys and res.missing_keys == ["lm_head.weight"],
    f"missing={res.missing_keys[:5]} unexpected={res.unexpected_keys[:5]}",
)
check(
    "embedding tie holds",
    model.tok_embeddings.weight is model.lm_head.weight
    and torch.equal(model.lm_head.weight, hf_sd["model.embed_tokens.weight"]),
)
back = adapter.to_hf(model.state_dict())
check("to_hf yields exactly the 729 checkpoint keys", set(back) == set(hf_sd), len(back))
check(
    "to_hf round-trips values/shapes",
    all(back[k].shape == hf_sd[k].shape and torch.equal(back[k], hf_sd[k]) for k in hf_sd),
)
del tt_sd, back
print(f"milestone 2 done in {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- HF reference
from transformers import Qwen2VLForConditionalGeneration  # scratch-only import

hf = Qwen2VLForConditionalGeneration.from_pretrained(
    W, dtype=torch.float32, attn_implementation="sdpa"
).eval()

tok = MultiModalTokenizer(
    MultiModalTokenizer.Config(**QWEN2VL_SPECIAL_TOKENS), tokenizer_path=W
)
IMAGE_ID = tok.image_id
check("tokenizer ids match config.json", IMAGE_ID == 151655 and tok.eos_id == 151645,
      (IMAGE_ID, tok.eos_id))


def compare_logits(name, mine, ref, mask=None):
    if mask is not None:
        mine, ref = mine[mask], ref[mask]
    d = (mine - ref).abs().max().item()
    am = torch.equal(mine.argmax(-1), ref.argmax(-1))
    agree = (mine.argmax(-1) == ref.argmax(-1)).float().mean().item()
    check(f"{name}: argmax identical", am, f"max|d|={d:.2e} agree={agree:.4f}")
    return d


# ---------------------------------------------------------------- 3a: text only
text = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
    "What is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n"
)
ids = torch.tensor([tok.encode(text, add_bos=False, add_eos=False)])
with torch.no_grad():
    mine = model(ids)
    ref = hf(input_ids=ids).logits
compare_logits("text-only logits", mine, ref)
print("  text-only next token:", repr(tok.decode([int(mine[0, -1].argmax())])))

# ---------------------------------------------------------------- real batch from the dataloader
dl_cfg = _dataloader("cauldron-vqa-val", local_batch_size=1, num_workers=0)
dl_cfg.infinite = False
dl = dl_cfg.build(dp_world_size=1, dp_rank=0, tokenizer=tok, seq_len=1024, local_batch_size=1)
input_dict, labels = next(iter(dl))
tokens = input_dict["input"]
pixels = input_dict["pixel_values"]
positions = input_dict["positions"]
grid = input_dict["grid_thw"]
check("batch: pixel_values (1, 1024, 1176)", tuple(pixels.shape) == (1, 1024, 1176), tuple(pixels.shape))
check("batch: positions (1, 1024, 3)", tuple(positions.shape) == (1, 1024, 3), tuple(positions.shape))
check(f"batch: {N_VISION_TOKENS} image-pad tokens", int((tokens == IMAGE_ID).sum()) == N_VISION_TOKENS)
check("batch: grid_thw == [1, 32, 32]", grid.tolist() == [[1, 32, 32]], grid.tolist())

# Unpadded sample for the HF comparison.
L = int((tokens[0] != tok.pad_id).nonzero().max()) + 1
seq = tokens[:, :L]
print("  sample:", repr(tok.decode(seq[0].tolist()).replace("<|image_pad|>", "")[-200:]))

# Positions: collator vs reference kernel vs HF get_rope_index.
ref_pos = build_mrope_positions(
    seq[0], image_token_id=IMAGE_ID, grid_h=32, grid_w=32, spatial_merge_size=MERGE_SIZE
)
mm = (seq == IMAGE_ID).int()
hf_pos, _ = hf.model.get_rope_index(seq, mm, image_grid_thw=grid)
hf_pos = hf_pos.permute(1, 2, 0)[0]  # (3, B, S) -> (S, 3)
check("positions: collator == positions.py", torch.equal(positions[0, :L], ref_pos))
check("positions: collator == HF get_rope_index", torch.equal(positions[0, :L], hf_pos))

# Patches: collator vs HF Qwen2VLImageProcessor on the same already-resized,
# normalised 448x448 image (HF: no resize, no rescale, no normalise).
# Reconstruct the HWC image from the batch patches would be circular, so redo it.
from train.smolvlm2.dataset import process_image
from train.qwen2vl import IMAGE_MEAN, IMAGE_STD, IMAGE_SIZE
from torchtitan.hf_datasets.multimodal.utils.image import vision_to_patches
from transformers import Qwen2VLImageProcessor
from PIL import Image
import numpy as np

img = Image.fromarray((np.random.RandomState(0).rand(448, 448, 3) * 255).astype("uint8"))
proc = process_image(img, patch_size=14, merge_size=2, image_mean=IMAGE_MEAN,
                     image_std=IMAGE_STD, fixed_image_size=IMAGE_SIZE)  # (1, H, W, C)
my_patches, _ = vision_to_patches(proc, 14, 2, 2, patch_order="block")
hfp = Qwen2VLImageProcessor.from_pretrained(W)
hf_out = hfp(images=[proc[0].permute(2, 0, 1).numpy()], do_resize=False, do_rescale=False,
             do_normalize=False, return_tensors="pt", input_data_format="channels_first")
check("patches: vision_to_patches == HF Qwen2VLImageProcessor",
      torch.allclose(my_patches, hf_out["pixel_values"].float(), atol=1e-6)
      and hf_out["image_grid_thw"].tolist() == [[1, 32, 32]],
      f"max|d|={(my_patches - hf_out['pixel_values'].float()).abs().max():.1e}")

# ---------------------------------------------------------------- 3b: vision tower
with torch.no_grad():
    v_mine = model.vision_encoder(pixels)[0]  # (256, 1536)
    v_ref = hf.model.visual(pixels[0], grid_thw=grid).pooler_output  # (256, 1536)
cos = torch.nn.functional.cosine_similarity(v_mine.flatten(), v_ref.flatten(), dim=0).item()
vd = (v_mine - v_ref).abs().max().item()
check("vision tower matches HF", cos > 0.99999 and vd < 1e-2,
      f"cos={cos:.7f} max|d|={vd:.2e} (|ref|max={v_ref.abs().max():.1f})")

# ---------------------------------------------------------------- 3c: full VLM with image
special = input_dict["special_tokens"]
with torch.no_grad():
    mine_full = model(tokens, pixel_values=pixels, positions=positions, special_tokens=special)[:, :L]
    ref_full = hf(input_ids=seq, pixel_values=pixels[0], image_grid_thw=grid,
                  mm_token_type_ids=mm).logits
compare_logits("full VLM logits (all positions)", mine_full, ref_full)
ans = labels[:, :L] != -100
compare_logits("full VLM logits (answer region)", mine_full, ref_full, mask=ans)
print("  answer tokens gold:", repr(tok.decode(labels[0, :L][ans[0]].tolist())),
      "| pred:", repr(tok.decode(mine_full[0][ans[0]].argmax(-1).tolist())))

# Image actually matters: ablate it.
with torch.no_grad():
    blind = model(tokens, pixel_values=torch.zeros_like(pixels), positions=positions,
                  special_tokens=special)[:, :L]
print(f"  image ablation changes answer logits by max {(blind - mine_full)[ans].abs().max():.2f}")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
sys.exit(0 if ok else 1)
