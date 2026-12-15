"""
Validate Sketch-and-Act LoRA adapters: checks all shards load cleanly
and reports size + parameter count for each adapter.

Usage:
    python scripts/validate_ckpts.py --ckpt_dir /path/to/checkpoints
"""
import argparse
import glob
import json
import os
import sys


REQUIRED = [
    ("alfworld",     "sketch/gen"),
    ("alfworld",     "sketch/search"),
    ("alfworld",     "sketch/fill"),
    ("alfworld",     "revise/tag"),
    ("alfworld",     "revise/span"),
    ("babyai",       "sketch/gen"),
    ("babyai",       "sketch/search"),
    ("babyai",       "sketch/fill"),
    ("babyai",       "revise/tag"),
    ("babyai",       "revise/span"),
    ("scienceworld", "sketch/gen"),
    ("scienceworld", "sketch/search"),
    ("scienceworld", "sketch/fill"),
    ("scienceworld", "revise/tag"),
    ("scienceworld", "revise/span"),
]


def validate(ckpt_dir: str):
    try:
        from safetensors import safe_open
    except ImportError:
        sys.exit("safetensors not installed — run: pip install safetensors")

    errors = []
    ok = 0
    for benchmark, adapter_path in REQUIRED:
        path = os.path.join(ckpt_dir, benchmark, adapter_path)
        tag = f"{benchmark}/{adapter_path}"

        if not os.path.isdir(path):
            errors.append(f"[MISSING]   {tag}  ({path})")
            continue

        cfg_path = os.path.join(path, "adapter_config.json")
        if not os.path.isfile(cfg_path):
            errors.append(f"[NO_CONFIG] {tag}")
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)

        shards = sorted(glob.glob(os.path.join(path, "*.safetensors")))
        if not shards:
            errors.append(f"[NO_WEIGHTS] {tag}")
            continue

        total_bytes = sum(os.path.getsize(s) for s in shards)
        param_count = 0
        try:
            for sf in shards:
                with safe_open(sf, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        param_count += f.get_tensor(key).numel()
        except Exception as e:
            errors.append(f"[LOAD_ERROR] {tag}: {e}")
            continue

        mb = total_bytes / 1024**2
        pm = param_count / 1e6
        r, alpha = cfg.get("r"), cfg.get("lora_alpha")
        print(f"[OK]  {tag:40s}  {mb:7.1f} MB  {pm:.1f}M params  r={r}  α={alpha}")
        ok += 1

    print()
    if errors:
        print(f"FAILED ({len(errors)}):")
        for e in errors:
            print(" ", e)
        sys.exit(1)
    print(f"All {ok}/{len(REQUIRED)} adapters OK.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt_dir", required=True, help="Root dir of downloaded checkpoints")
    args = ap.parse_args()
    validate(args.ckpt_dir)
