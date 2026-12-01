"""Milestone 6: score base vs LoRA fine-tune on held-out VQA val rows (CPU).

One teacher-forced forward per row. Answer tokens = positions whose (already
shifted) label != -100 (answer + <|im_end|>). Reports mean answer CE and greedy
exact match (argmax == gold at every answer position).

    PYTHONPATH=. python scratch/m6_score.py <dump_folder>/checkpoint/step-<N> [n_rows]

The model is built with LoRA on, so before loading adapters (lora_b == 0) it *is*
the base model. The tower is frozen in both, so its output is cached per row.
"""

import torch

import os
import sys
import time

import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from safetensors.torch import load_file

from torchtitan.components.tokenizer import MultiModalTokenizer

from train.qwen2vl import QWEN2VL_SPECIAL_TOKENS
from train.qwen2vl.config_registry import _dataloader, HF_ASSETS_PATH, lora_model_spec
from train.qwen2vl.state_dict_adapter import Qwen2VLStateDictAdapter

ckpt = sys.argv[1]
n_rows = int(sys.argv[2]) if len(sys.argv) > 2 else 100
torch.set_num_threads(os.cpu_count())

spec = lora_model_spec("2B")
with torch.device("meta"):
    model = spec.model.build()
model.to_empty(device="cpu")
model.init_weights(buffer_device=torch.device("cpu"))
model.eval()
adapter = Qwen2VLStateDictAdapter(spec.model, HF_ASSETS_PATH)
hf_sd = {}
for f in ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"):
    hf_sd.update(load_file(f"{HF_ASSETS_PATH}/{f}"))
res = model.load_state_dict(
    adapter.from_hf({k: v.float() for k, v in hf_sd.items()}), strict=False
)
del hf_sd
lora_keys = [k for k in model.state_dict() if ".lora_" in k]
non_lora_missing = [k for k in res.missing_keys if ".lora_" not in k]
assert non_lora_missing == ["lm_head.weight"] and not res.unexpected_keys, res
assert all(
    torch.count_nonzero(v) == 0 for k, v in model.state_dict().items() if ".lora_b" in k
)
print(f"built base (+{len(lora_keys)} zero-effect LoRA tensors)")

tok = MultiModalTokenizer(
    MultiModalTokenizer.Config(**QWEN2VL_SPECIAL_TOKENS), tokenizer_path=HF_ASSETS_PATH
)
dl_cfg = _dataloader("cauldron-vqa-val", local_batch_size=1, num_workers=0)
dl_cfg.infinite = False
dl = dl_cfg.build(dp_world_size=1, dp_rank=0, tokenizer=tok, seq_len=1024, local_batch_size=1)


def decode_logits(tokens, vision_embeds, positions):
    x = model.tok_embeddings(tokens)
    x = model._scatter_vision_embeds(
        x, vision_embeds=vision_embeds, image_mask=tokens == tok.image_id
    )
    for layer in model.layers.values():
        x = layer(x, None, positions)
    return model.lm_head(model.norm(x))


def score(row):
    tokens, positions, vis, labels = row
    with torch.no_grad():
        logits = decode_logits(tokens, vis, positions)[0]
    m = labels[0] != -100
    ce = F.cross_entropy(logits[m], labels[0][m]).item()
    pred = logits[m].argmax(-1)
    return ce, bool(torch.equal(pred, labels[0][m])), tok.decode(pred.tolist())


rows, base = [], []
t0 = time.time()
for input_dict, labels in dl:
    if len(rows) >= n_rows:
        break
    tokens = input_dict["input"]
    L = int((tokens[0] != tok.pad_id).nonzero().max()) + 1  # drop padding: causal
    with torch.no_grad():
        vis = model.vision_encoder(input_dict["pixel_values"][:1])
    row = (tokens[:, :L], input_dict["positions"][:, :L], vis, labels[:, :L])
    rows.append(row)
    base.append(score(row))
    if len(rows) % 20 == 0:
        print(f"  base {len(rows)}/{n_rows}  {time.time() - t0:.0f}s", flush=True)

# DCP writes .metadata last; wait for it if training is still saving.
while not os.path.exists(os.path.join(ckpt, ".metadata")):
    print("waiting for", ckpt, flush=True)
    time.sleep(30)
sd = {k: v for k, v in model.state_dict().items() if ".lora_" in k}
dcp.load(sd, checkpoint_id=ckpt, no_dist=True)
model.load_state_dict(sd, strict=False)
nz = sum(int(torch.count_nonzero(v) > 0) for k, v in model.state_dict().items() if ".lora_b" in k)
print(f"loaded {len(sd)} LoRA tensors from {ckpt} ({nz} non-zero lora_b)")
tuned = [score(r) for r in rows]


def summary(name, res):
    ce = sum(r[0] for r in res) / len(res)
    em = sum(r[1] for r in res) / len(res)
    print(f"{name:>10}: mean answer loss {ce:.4f}   greedy exact match {em:.3f}  (n={len(res)})")
    return ce


print()
b = summary("base", base)
t = summary("fine-tune", tuned)
diffs = torch.tensor([y[0] - x[0] for x, y in zip(base, tuned)])
print(f"paired loss delta {diffs.mean():+.4f} (2se {2 * diffs.std() / len(diffs) ** 0.5:.4f})")
print("\nexamples (gold | base | fine-tune):")
for r, x, y in list(zip(rows, base, tuned))[:12]:
    gold = tok.decode(r[3][0][r[3][0] != -100].tolist())
    print(f"  {gold!r:24} | {x[2]!r:28} | {y[2]!r}")
