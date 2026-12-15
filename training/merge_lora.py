"""Merge a LoRA adapter (from train_sft --lora_r) into the base model and write
a plain HF directory that DreamPlanner / safe_load_model can load.

    python -m sketch_and_act.sft.merge_lora --base BASE_DIR --adapter LORA_DIR --out OUT_DIR

Weights are written as bf16 safetensors with the base checkpoint's exact key
names (checked); every non-weight file of the base (config, custom modeling
code, tokenizer) is copied, so trust_remote_code loading works unchanged.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from sketch_and_act.models.compat import safe_load_model
    from peft import PeftModel
    from safetensors.torch import save_file

    base = safe_load_model(a.base, torch_dtype=torch.bfloat16, device_map=a.device)
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
    sd = {k: v.detach().to("cpu", torch.bfloat16).contiguous() for k, v in model.state_dict().items()}

    want = set(json.load(open(os.path.join(a.base, "model.safetensors.index.json")))["weight_map"])
    got = set(sd)
    extra = got - want
    for k in extra:            # tied / non-persistent duplicates not in the original checkpoint
        sd.pop(k)
    missing = want - got
    if missing:
        raise SystemExit(f"merged state dict lacks {len(missing)} base keys, e.g. {sorted(missing)[:3]}")

    os.makedirs(a.out, exist_ok=True)
    keys = sorted(sd)
    n = 4
    per = math.ceil(len(keys) / n)
    index = {"metadata": {"total_size": sum(v.numel() * 2 for v in sd.values())}, "weight_map": {}}
    for i in range(n):
        fn = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
        part = {k: sd[k] for k in keys[i * per:(i + 1) * per]}
        save_file(part, os.path.join(a.out, fn), metadata={"format": "pt"})
        index["weight_map"].update({k: fn for k in part})
    json.dump(index, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    for f in os.listdir(a.base):
        src = os.path.join(a.base, f)
        if os.path.isfile(src) and not f.endswith(".safetensors") and f != "model.safetensors.index.json":
            shutil.copy(src, a.out)
    print(f"merged {a.adapter} -> {a.out}: {len(keys)} tensors"
          + (f" (dropped {len(extra)} non-checkpoint keys)" if extra else ""), flush=True)


if __name__ == "__main__":
    main()
