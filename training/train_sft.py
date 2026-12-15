"""Full-parameter (default) or LoRA (--lora_r > 0) SFT of DreamReasoner-8B for Plan-and-Patch (+ Idea A).

Follows the paper's Table A.11 / Sec 4.3 recipe:
  * full fine-tuning, AdamW, lr 1e-5, effective batch 16, 5% warmup, bf16
    compute (fp32 master weights), FSDP FULL_SHARD + activation
    checkpointing, max length 4096, seed 42;
  * masked-token objective with DreamReasoner's block-size curriculum and
    *separate* block distributions for generation and repair (blame
    examples use the repair distribution: they are full-canvas infills);
  * attention is block-causal on the absolute block grid (all-ones when the
    block covers the sequence), the same masks used at inference.

Noise for one example with supervised positions S and block size b: pick a
current block c among the grid blocks touching S; S-positions in earlier
blocks stay clean, in block c are masked with prob t ~ U(0,1) (>= 1 token),
in later blocks are fully masked.  Loss = sum_i w_i CE_i / |S| with w = 1/t
in block c and 1 elsewhere (masked-diffusion ELBO weighting).

Robust to the 12 h wall clock: sharded (DCP) model+optimizer checkpoints
every --save_every_min minutes and before --time_budget_min runs out, exact
resume (epoch / step / data order), HF export at every epoch end.

    torchrun --nproc_per_node 8 -m sketch_and_act.sft.train_sft --model M \
        --train tok_gen_train.jsonl --dev tok_gen_dev.jsonl --out OUT --epochs 3
"""
from __future__ import annotations

import argparse
import datetime
import functools
import glob
import json
import math
import os
import random
import shutil
import sys
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

TAG_FIX_ID = 5046          # ' fix' (edit.TAG_FIX) in the DreamReasoner tokenizer
TAG_FIX_WEIGHT = 1.0       # set from --tag_fix_weight
GEN_BLOCKS = ([4, 8, 16, 32, 64, 128, 256, 512, 1024], [24, 20, 16, 12, 8, 6, 5, 4, 3])
REP_BLOCKS = ([32, 64, 128, 256, 2048, 4096], [2, 3, 4, 6, 10, 24])
MASK_ID = 151669


def log0(*a):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"[{datetime.datetime.now():%H:%M:%S}]", *a, flush=True)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--dev", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--global_batch", type=int, default=16)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_every_min", type=float, default=30)
    ap.add_argument("--time_budget_min", type=float, default=None,
                    help="stop (after checkpointing) this many minutes after start; "
                         "default: derived from the Slurm job end time minus 15 min")
    ap.add_argument("--eval_every", type=int, default=0, help="steps; 0 = epoch ends only")
    ap.add_argument("--export_epochs", action="store_true", default=True)
    ap.add_argument("--no_export_epochs", dest="export_epochs", action="store_false",
                    help="export only the best-dev model (with --patience)")
    ap.add_argument("--patience", type=int, default=0,
                    help="early stopping: stop after N dev evaluations without improvement "
                         "(0 = off; --epochs is then the maximum)")
    ap.add_argument("--min_delta", type=float, default=0.0,
                    help="minimum dev-loss decrease that counts as an improvement")
    ap.add_argument("--sched", choices=["linear", "plateau"], default="linear",
                    help="linear: warmup + linear decay to 0 at --epochs; plateau: warmup + "
                         "constant lr, multiplied by --lr_decay whenever dev has not improved "
                         "for --patience evaluations, at most --max_decays times; training "
                         "stops at the next plateau after that (dev convergence)")
    ap.add_argument("--lr_decay", type=float, default=0.5)
    ap.add_argument("--max_decays", type=int, default=3)
    ap.add_argument("--warmup_epochs", type=float, default=None,
                    help="warmup length in epochs (overrides --warmup fraction of --epochs)")
    ap.add_argument("--evals_per_epoch", type=int, default=0,
                    help="dev evaluations per epoch (overrides --eval_every)")
    ap.add_argument("--tag_fix_weight", type=float, default=5.0,
                    help="loss weight of FIX positions in KEEP/FIX tag examples")
    ap.add_argument("--export_best_per_type", action="store_true",
                    help="also export lora_best_<type> whenever that type's dev loss improves")
    ap.add_argument("--dev_repeats", type=int, default=1,
                    help="noise draws per dev example (lowers dev-loss variance)")
    ap.add_argument("--debug_layers", type=int, default=0, help="truncate model (debug only)")
    ap.add_argument("--max_steps", type=int, default=0, help="stop after N optimizer steps (debug)")
    ap.add_argument("--keep_ckpts", type=int, default=2)
    ap.add_argument("--no_ckpt", action="store_true",
                    help="never write resumable model+optimizer checkpoints (~92 GB each); "
                         "for runs that fit in one job -- only hf_epoch* exports are written")
    ap.add_argument("--lora_r", type=int, default=0,
                    help=">0: LoRA instead of full fine-tuning (bf16 frozen base, DDP)")
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    return ap.parse_args()


# ---------------------------------------------------------------------------
# data / noise
# ---------------------------------------------------------------------------

def load_examples(paths, max_len):
    rows = []
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            if len(r["ids"]) <= max_len and r["sup"]:
                row = {"ids": r["ids"], "sup": r["sup"], "type": r["type"]}
                if "tgt" in r:                 # tag examples: per-position targets
                    row["tgt"] = r["tgt"]
                rows.append(row)
    return rows


def noise(ex, rng: random.Random):
    """-> (input ids, supervised masked positions, weights, block size)."""
    if ex["type"] == "tag":
        # KEEP/FIX tagging: plan tokens stay visible, a tag is predicted at
        # every plan position (bidirectional); FIX positions up-weighted
        w = [TAG_FIX_WEIGHT if t == TAG_FIX_ID else 1.0 for t in ex["tgt"]]
        return list(ex["ids"]), list(ex["sup"]), w, len(ex["ids"]), len(ex["sup"])
    if ex["type"] == "status":
        # diagnosis slots are always predicted jointly from the full canvas
        # (inference masks every [STATUS] slot at once): mask all, weight 1,
        # bidirectional attention
        ids = list(ex["ids"])
        for s in ex["sup"]:
            ids[s] = MASK_ID
        return ids, list(ex["sup"]), [1.0] * len(ex["sup"]), len(ids), len(ex["sup"])
    sizes, weights = GEN_BLOCKS if ex["type"] == "gen" else REP_BLOCKS
    b = rng.choices(sizes, weights)[0]
    S = ex["sup"]
    blocks = sorted({s // b for s in S})
    c = rng.choice(blocks)
    t = rng.uniform(1e-3, 1.0)
    ids = list(ex["ids"])
    pos, w = [], []
    cur = [s for s in S if s // b == c]
    hit = [s for s in cur if rng.random() < t] or [rng.choice(cur)]
    for s in hit:
        pos.append(s); w.append(1.0 / t)
    for s in S:
        if s // b > c:
            pos.append(s); w.append(1.0)
    for s in pos:
        ids[s] = MASK_ID
    return ids, pos, w, b, len(S)


def attn_mask(L, b, device):
    if b >= L:
        return torch.ones(1, L, L, dtype=torch.bool, device=device)
    g = torch.arange(L, device=device) // b
    return (g[None, :] <= g[:, None])[None]


def example_loss(model, ex, rng, device):
    ids, pos, w, b, n_sup = noise(ex, rng)
    x = torch.tensor([ids], device=device)
    if ex.get("tgt") is not None:
        tmap = dict(zip(ex["sup"], ex["tgt"]))
        tgt = torch.tensor([tmap[p] for p in pos], device=device)
    else:
        tgt = torch.tensor([ex["ids"][p] for p in pos], device=device)
    keep = torch.tensor(pos, device=device)
    out = model(input_ids=x, attention_mask=attn_mask(len(ids), b, device), logits_to_keep=keep)
    logits = out.logits[0].float()
    ce = F.cross_entropy(logits, tgt, reduction="none")
    return (ce * torch.tensor(w, device=device)).sum() / n_sup


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_model(args, rank, device):
    from transformers import AutoConfig, AutoModel
    from torch.distributed.fsdp import (FullyShardedDataParallel as FSDP, MixedPrecision,
                                        ShardingStrategy)
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        CheckpointImpl, apply_activation_checkpointing, checkpoint_wrapper)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from sketch_and_act.models.compat import safe_load_model, _patched_loading, _patch_model_config

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if args.debug_layers:
        cfg.num_hidden_layers = args.debug_layers
    cfg.use_cache = False
    if rank == 0:
        model = safe_load_model(args.model, torch_dtype=torch.float32, config=cfg)
    else:
        with _patched_loading(), torch.device("meta"):
            model = AutoModel.from_config(cfg, trust_remote_code=True, dtype=torch.float32)
        _patch_model_config(model)
    layer_cls = type(model.model.layers[0])
    policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls})
    model = FSDP(
        model, auto_wrap_policy=policy, sharding_strategy=ShardingStrategy.FULL_SHARD,
        mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32,
                                       buffer_dtype=torch.float32),
        device_id=device, sync_module_states=True, use_orig_params=True, limit_all_gathers=True,
        param_init_fn=(None if rank == 0 else
                       (lambda m: m.to_empty(device=device, recurse=False))))
    # non-persistent buffers (rotary inv_freq) are not in the checkpoint:
    # make every rank use rank 0's values
    for _, buf in model.named_buffers():
        dist.broadcast(buf.data, 0)
    apply_activation_checkpointing(
        model, checkpoint_wrapper_fn=functools.partial(
            checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
        check_fn=lambda m: isinstance(m, layer_cls))
    return model


def build_lora_model(args, rank, device):
    """Frozen bf16 base on every rank + trainable fp32 LoRA adapters, DDP.
    Activation checkpointing is applied by patching each decoder layer's
    forward (not by wrapping modules), so state-dict keys stay plain and the
    adapter saves / loads with stock peft."""
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.checkpoint import checkpoint
    from transformers import AutoConfig
    from peft import LoraConfig, get_peft_model
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    from sketch_and_act.models.compat import safe_load_model

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    if args.debug_layers:
        cfg.num_hidden_layers = args.debug_layers
    cfg.use_cache = False
    base = safe_load_model(args.model, torch_dtype=torch.bfloat16, config=cfg,
                           device_map=f"cuda:{device.index}")
    base.requires_grad_(False)
    for layer in base.model.layers:
        f = layer.forward

        def ck(*a, _f=f, **k):
            return checkpoint(_f, *a, use_reentrant=False, **k)
        layer.forward = ck
    lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                      target_modules=args.lora_targets.split(","), bias="none")
    model = get_peft_model(base, lcfg)     # adapters are created in fp32
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    log0(f"LoRA r={args.lora_r} alpha={args.lora_alpha}: trainable {n_tr / 1e6:.1f}M / {n_all / 1e9:.2f}B")
    return DDP(model, device_ids=[device.index], broadcast_buffers=False)


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------

def _lora_trainable_sd(model):
    m = model.module
    return {n: p.detach().cpu() for n, p in m.named_parameters() if p.requires_grad}


def save_ckpt_lora(model, opt, sched, args, state):
    path = os.path.join(args.out, f"ckpt_step{state['step']:06d}")
    if dist.get_rank() == 0:
        os.makedirs(path, exist_ok=True)
        torch.save({"model": _lora_trainable_sd(model), "optim": opt.state_dict(),
                    "sched": sched.state_dict(), **state}, os.path.join(path, "trainer.pt"))
        tmp = os.path.join(args.out, "latest.json.tmp")
        json.dump({**state, "ckpt": path}, open(tmp, "w"))
        os.replace(tmp, os.path.join(args.out, "latest.json"))
        old = sorted(glob.glob(os.path.join(args.out, "ckpt_step*")))[:-args.keep_ckpts]
        for o in old:
            shutil.rmtree(o, ignore_errors=True)
    dist.barrier()
    log0(f"saved {path}")


def load_ckpt_lora(model, opt, sched, path):
    tr = torch.load(os.path.join(path, "trainer.pt"), map_location="cpu", weights_only=False)
    params = dict(model.module.named_parameters())
    with torch.no_grad():
        for n, v in tr["model"].items():
            params[n].copy_(v)
    opt.load_state_dict(tr["optim"])
    sched.load_state_dict(tr["sched"])
    return tr


def export_lora(model, args, name):
    """Write a stock peft adapter dir (adapter_config.json + adapter_model.safetensors)."""
    dst = os.path.join(args.out, name)
    if dist.get_rank() == 0:
        model.module.save_pretrained(dst)
        for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                  "added_tokens.json", "vocab.json", "merges.txt"):
            src = os.path.join(args.model, f)
            if os.path.isfile(src):
                shutil.copy(src, dst)
    dist.barrier()
    log0(f"exported {dst}")

def save_ckpt(model, opt, sched, args, state):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict
    path = os.path.join(args.out, f"ckpt_step{state['step']:06d}")
    msd, osd = get_state_dict(model, opt)
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=path)
    if dist.get_rank() == 0:
        torch.save({"sched": sched.state_dict(), **state}, os.path.join(path, "trainer.pt"))
        tmp = os.path.join(args.out, "latest.json.tmp")
        json.dump({**state, "ckpt": path}, open(tmp, "w"))
        os.replace(tmp, os.path.join(args.out, "latest.json"))
        old = sorted(glob.glob(os.path.join(args.out, "ckpt_step*")))[:-args.keep_ckpts]
        for o in old:
            shutil.rmtree(o, ignore_errors=True)
    dist.barrier()
    log0(f"saved {path}")


def load_ckpt(model, opt, sched, path):
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    msd, osd = get_state_dict(model, opt)
    sd = {"model": msd, "optim": osd}
    dcp.load(sd, checkpoint_id=path)
    set_state_dict(model, opt, model_state_dict=sd["model"], optim_state_dict=sd["optim"])
    tr = torch.load(os.path.join(path, "trainer.pt"), weights_only=False)
    sched.load_state_dict(tr["sched"])
    return tr


def export_hf(model, args, name):
    """Gather full weights to rank 0 and write a loadable HF directory (bf16)."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from safetensors.torch import save_file
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    dst = os.path.join(args.out, name)
    if dist.get_rank() == 0:
        os.makedirs(dst, exist_ok=True)
        clean = {}
        for k in list(sd):
            v = sd.pop(k)   # convert one tensor at a time (host-memory lean)
            k = k.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")
            clean[k] = v.to(torch.bfloat16).contiguous()
            del v
        # 4 shards + index, like the original checkpoint
        keys = sorted(clean)
        n = 4
        per = math.ceil(len(keys) / n)
        index = {"metadata": {"total_size": sum(v.numel() * 2 for v in clean.values())},
                 "weight_map": {}}
        for i in range(n):
            fn = f"model-{i + 1:05d}-of-{n:05d}.safetensors"
            part = {k: clean[k] for k in keys[i * per:(i + 1) * per]}
            save_file(part, os.path.join(dst, fn), metadata={"format": "pt"})
            index["weight_map"].update({k: fn for k in part})
        json.dump(index, open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=1)
        for f in os.listdir(args.model):
            if not f.endswith(".safetensors") and f != "model.safetensors.index.json":
                src = os.path.join(args.model, f)
                if os.path.isfile(src):
                    shutil.copy(src, dst)
        if args.debug_layers:
            c = json.load(open(os.path.join(dst, "config.json")))
            c["num_hidden_layers"] = args.debug_layers
            json.dump(c, open(os.path.join(dst, "config.json"), "w"), indent=2)
    del sd
    dist.barrier()
    log0(f"exported {dst}")


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def dev_loss(model, dev, args, device):
    model.eval()
    rank, world = dist.get_rank(), dist.get_world_size()
    types = sorted({e["type"] for e in dev})
    acc = torch.zeros(2 * len(types), device=device, dtype=torch.float64)
    # Every rank must run the SAME number of FSDP forwards (each one issues
    # all-gathers); with len(dev) % world != 0 the short ranks would reach the
    # all_reduce below while the long ranks are still in a forward -> NCCL hang.
    # Pad with dummy forwards on dev[0] whose loss is discarded.
    n_all = len(dev) * max(1, args.dev_repeats)
    n_iter = -(-n_all // world)
    for j in range(n_iter):
        i = rank + j * world
        real = i < n_all
        ex = dev[i % len(dev)] if real else dev[0]
        rng = random.Random(args.seed * 7919 + (i if real else 0))   # fixed noise per example
        l = example_loss(model, ex, rng, device)
        if not real:
            continue
        k = types.index(ex["type"])
        acc[2 * k] += float(l); acc[2 * k + 1] += 1
    dist.all_reduce(acc)
    model.train()
    return {t: float(acc[2 * k] / max(1, acc[2 * k + 1])) for k, t in enumerate(types)}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def slurm_budget_min():
    jid = os.environ.get("SLURM_JOB_ID")
    if not jid:
        return None
    try:
        import subprocess
        end = subprocess.check_output(["squeue", "-h", "-j", jid, "-o", "%e"], text=True).strip()
        end_t = datetime.datetime.strptime(end, "%Y-%m-%dT%H:%M:%S")
        return (end_t - datetime.datetime.now()).total_seconds() / 60 - 15
    except Exception:
        return None


def main():
    args = parse()
    global TAG_FIX_WEIGHT
    TAG_FIX_WEIGHT = args.tag_fix_weight
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2), device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    t0 = time.time()
    budget = args.time_budget_min
    if budget is None:
        b = slurm_budget_min() if rank == 0 else None
        obj = [b]
        dist.broadcast_object_list(obj, 0)
        budget = obj[0]
    os.makedirs(args.out, exist_ok=True)
    if rank == 0:
        json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)
    log0(f"world={world} budget_min={budget}")

    train = load_examples(args.train, args.max_len)
    dev = load_examples(args.dev, args.max_len) if args.dev else []
    assert args.global_batch % world == 0
    accum = args.global_batch // world
    steps_per_epoch = len(train) // args.global_batch
    total = steps_per_epoch * args.epochs
    if args.evals_per_epoch:
        args.eval_every = max(1, steps_per_epoch // args.evals_per_epoch)
    log0(f"train={len(train)} dev={len(dev)} accum={accum} steps/epoch={steps_per_epoch} total={total}")

    torch.manual_seed(args.seed)
    lora = args.lora_r > 0
    if lora:
        model = build_lora_model(args, rank, device)
        params = [p for p in model.parameters() if p.requires_grad]
        save_ckpt_, load_ckpt_, export_ = save_ckpt_lora, load_ckpt_lora, export_lora
    else:
        model = build_model(args, rank, device)
        params = list(model.parameters())
        save_ckpt_, load_ckpt_, export_ = save_ckpt, load_ckpt, export_hf
    model.train()
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay,
                            betas=(0.9, 0.999), eps=1e-8)
    warm = max(1, int(round(args.warmup_epochs * steps_per_epoch if args.warmup_epochs is not None
                            else args.warmup * total)))
    lr_scale = [1.0]           # plateau decay factor (restored on resume)
    if args.sched == "plateau":
        lam = lambda s: (min(1.0, (s + 1) / warm) if s < warm else 1.0) * lr_scale[0]
    else:
        lam = lambda s: (min(1.0, (s + 1) / warm) if s < warm
                         else max(0.0, (total - s) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)

    step = 0
    es = {"best_dev": float("inf"), "best_step": 0, "n_bad": 0,    # early stopping
          "lr_scale": 1.0, "n_decay": 0, "best_by_type": {}}
    latest = os.path.join(args.out, "latest.json")
    if os.path.exists(os.path.join(args.out, "DONE")):
        log0("DONE exists: training already complete")
        dist.destroy_process_group()
        return
    if os.path.exists(latest):
        info = json.load(open(latest))
        tr = load_ckpt_(model, opt, sched, info["ckpt"])
        step = tr["step"]
        es = {k: tr.get(k, v) for k, v in es.items()}
        lr_scale[0] = es["lr_scale"]
        log0(f"resumed from {info['ckpt']} at step {step} (early stop state {es})")
    if step >= total:
        log0("training already complete")
        dist.destroy_process_group()
        return

    logf = open(os.path.join(args.out, "log.jsonl"), "a") if rank == 0 else None
    last_save = time.time()
    tl, tn, ttime = 0.0, 0, time.time()
    converged = False
    while step < total:
        epoch, s_in = divmod(step, steps_per_epoch)
        perm = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(perm)
        base = s_in * args.global_batch + rank * accum
        loss_sum = torch.zeros((), device=device)
        for a in range(accum):
            i = perm[base + a]
            rng = random.Random((args.seed, epoch, i, step).__hash__())
            ctx = model.no_sync() if a < accum - 1 else torch.enable_grad()
            with ctx:
                l = example_loss(model, train[i], rng, device) / accum
                l.backward()
            loss_sum += l.detach()
        gn = (torch.nn.utils.clip_grad_norm_(params, args.clip) if lora
              else model.clip_grad_norm_(args.clip))
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        step += 1
        dist.all_reduce(loss_sum)
        tl += float(loss_sum) / world; tn += 1
        if step % 10 == 0 or step == 1:
            rec = {"step": step, "epoch": step / steps_per_epoch, "loss": tl / tn,
                   "lr": sched.get_last_lr()[0], "gnorm": float(gn),
                   "s_per_step": (time.time() - ttime) / tn, "elapsed_min": (time.time() - t0) / 60}
            log0(json.dumps(rec))
            if logf:
                logf.write(json.dumps(rec) + "\n"); logf.flush()
            tl, tn, ttime = 0.0, 0, time.time()
        end_of_epoch = step % steps_per_epoch == 0
        # with --eval_every the epoch ends are not evaluated separately: two
        # evaluations a few steps apart would double-count toward --patience
        if dev and ((step % args.eval_every == 0) if args.eval_every else end_of_epoch):
            d = dev_loss(model, dev, args, device)
            score = sum(d.values()) / len(d)       # mean over example types
            better = score < es["best_dev"] - args.min_delta
            if better:
                es.update(best_dev=score, best_step=step, n_bad=0)
            else:
                es["n_bad"] += 1
            log0(f"dev step={step}: {d} score={score:.4f} best={es['best_dev']:.4f}"
                 f"@{es['best_step']} n_bad={es['n_bad']}/{args.patience}")
            if logf:
                logf.write(json.dumps({"step": step, "dev": d, "dev_score": score, **es}) + "\n")
                logf.flush()
            if args.export_best_per_type:
                for t, v in d.items():
                    if v < es["best_by_type"].get(t, [float("inf")])[0]:
                        es["best_by_type"][t] = [v, step]
                        export_(model, args, f"{'lora' if lora else 'hf'}_best_{t}")
                if rank == 0:
                    json.dump(es["best_by_type"], open(os.path.join(args.out, "best_by_type.json"), "w"))
            if better and args.patience:
                export_(model, args, f"{'lora' if lora else 'hf'}_best")
                if rank == 0:
                    json.dump({"step": step, "epoch": step / steps_per_epoch, "dev": d,
                               "dev_score": score}, open(os.path.join(args.out, "best.json"), "w"))
            if args.patience and es["n_bad"] >= args.patience:
                if args.sched == "plateau" and es["n_decay"] < args.max_decays:
                    es["n_decay"] += 1
                    es["lr_scale"] *= args.lr_decay
                    lr_scale[0] = es["lr_scale"]
                    es["n_bad"] = 0
                    log0(f"dev plateau: lr x{args.lr_decay} -> scale {es['lr_scale']:.4g} "
                         f"(decay {es['n_decay']}/{args.max_decays})")
                else:
                    converged = True
        state = {"step": step, "epoch": step // steps_per_epoch, "total": total, **es}
        out_of_time = budget is not None and (time.time() - t0) / 60 > budget
        debug_stop = args.max_steps and step >= args.max_steps
        # The final step needs no resumable (model+optimizer, ~92 GB) checkpoint,
        # only the HF export below: skipping it keeps the shared /work1 quota free.
        final = step >= total or converged
        if not final and not args.no_ckpt and (end_of_epoch or out_of_time or debug_stop or
                          (time.time() - last_save) / 60 > args.save_every_min):
            save_ckpt_(model, opt, sched, args, state)
            last_save = time.time()
        if end_of_epoch and args.export_epochs:
            export_(model, args, f"{'lora' if lora else 'hf'}_epoch{step // steps_per_epoch}")
        if out_of_time:
            log0(f"time budget reached at step {step}; exiting for resubmission")
            break
        if converged:
            log0(f"dev converged: no improvement in {args.patience} evaluations; "
                 f"best step {es['best_step']} (dev {es['best_dev']:.4f})")
            break
        if debug_stop:
            log0("max_steps reached (debug)")
            break
    if (step >= total or converged) and rank == 0:
        open(os.path.join(args.out, "DONE"), "w").write(json.dumps({"step": step, **es}))
        # training finished and hf_epoch* exported: optimizer checkpoints are dead weight
        for o in glob.glob(os.path.join(args.out, "ckpt_step*")):
            shutil.rmtree(o, ignore_errors=True)
            log0(f"removed {o}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
