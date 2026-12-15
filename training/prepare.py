"""Tokenise SFT data into {ids, sup, type} jsonl files.

    python -m sketch_and_act.sft.prepare --data DIR --tok MODEL --stage gen
    python -m sketch_and_act.sft.prepare --data DIR --tok MODEL --stage joint [--real real.jsonl]

stage gen   -> tok_gen_train.jsonl (train-gen), tok_gen_dev.jsonl
stage joint -> tok_joint_train.jsonl: gen (train-gen) + rep (synthetic + real
               failures on train-rep) + blame (one-to-one failures);
               tok_joint_dev.jsonl from valid_seen.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter

from ..models.compat import safe_load_tokenizer
from .formats import (blame_example, gen_example, hole_gen_example, hole_slot_example, rep_example,
                      span_example, status_example, tag_example)

MAX_LEN = 4096


def _load(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def _write(path, rows):
    rows = [r for r in rows if r and len(r["ids"]) <= MAX_LEN and r["sup"]]
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    c = Counter(r["type"] for r in rows)
    L = [len(r["ids"]) for r in rows]
    print(f"{os.path.basename(path)}: {len(rows)} examples {dict(c)}; "
          f"len mean={sum(L)/max(1,len(L)):.0f} max={max(L or [0])}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--stage", choices=["gen", "joint", "sketch", "revise"], required=True)
    ap.add_argument("--holes_copies", type=int, default=2,
                    help="stage revise: copies of every sketch-and-act-agent failure (fewer than the v4 ones)")
    ap.add_argument("--real", nargs="*", default=[], help="real-failure jsonl(s) (stage 2); globs ok")
    ap.add_argument("--blame_copies", type=int, default=1)
    ap.add_argument("--out_tag", default="", help="joint outputs: tok_joint{TAG}_{train,dev}.jsonl")
    ap.add_argument("--edit", action="store_true",
                    help="add KEEP/FIX tag + padded span examples from DIR/edit_{train_rep,dev}.jsonl")
    ap.add_argument("--no_blame", action="store_true")
    ap.add_argument("--cf", action="store_true",
                    help="add [STATUS] diagnosis examples from DIR/cf_{train_rep,dev}.*.jsonl")
    a = ap.parse_args()
    import glob
    a.real = [q for p in a.real for q in sorted(glob.glob(p))]
    tok = safe_load_tokenizer(a.tok)
    rng = random.Random(42)
    D = a.data
    if a.stage == "sketch":
        # plans with holes: holed generation + search steps + hole fills
        tr = [hole_gen_example(tok, r) for r in _load(f"{D}/holes_gen_train.jsonl")]
        tr += [hole_slot_example(tok, r) for r in _load(f"{D}/holes_slots_train.jsonl")]
        dv = [hole_gen_example(tok, r) for r in _load(f"{D}/holes_gen_dev.jsonl")]
        dv += [hole_slot_example(tok, r) for r in _load(f"{D}/holes_slots_dev.jsonl")]
        _write(f"{D}/tok_holes{a.out_tag}_train.jsonl", tr)
        _write(f"{D}/tok_holes{a.out_tag}_dev.jsonl", dv)
        return
    if a.stage == "revise":
        # KEEP/FIX tag + padded span only: the v4 edit failures (concrete plans)
        # + sketch-and-act-agent failures (filled plans, sft/collect_failures.py).
        # Evidence format from SA_TRAIN_HISTORY (full for v6).
        from .cf_labels import load_failures
        out = {"train": [], "dev": []}
        for split, dst in (("train_rep", "train"), ("dev", "dev")):
            labs = {r["cf_id"]: r for r in _load(f"{D}/edit_{split}.jsonl")}
            for rec in load_failures(D, split):
                lab = labs.get(rec["cf_id"])
                if lab is not None:
                    for alt in lab.get("alternatives") or [lab]:
                        alt = {**lab, **alt}
                        out[dst].append(tag_example(tok, rec, alt))
                        out[dst].append(span_example(tok, rec, alt, rng))
        n_v4 = {k: len(v) for k, v in out.items()}
        for split, dst in (("train_rep", "train"), ("train_gen", "train"), ("dev", "dev")):
            for lab in _load(f"{D}/revise_{split}.jsonl"):
                for _ in range(a.holes_copies if dst == "train" else 1):
                    for alt in lab.get("alternatives") or [lab]:
                        alt = {**lab, **alt}
                        out[dst].append(tag_example(tok, lab, alt))
                        out[dst].append(span_example(tok, lab, alt, rng))
        print(f"revise: v4 examples {n_v4}; sketch examples "
              f"{ {k: len(v) - n_v4[k] for k, v in out.items()} }", flush=True)
        _write(f"{D}/tok_revise{a.out_tag}_train.jsonl", out["train"])
        _write(f"{D}/tok_revise{a.out_tag}_dev.jsonl", out["dev"])
        return
    gen_tr = [gen_example(tok, r) for r in _load(f"{D}/refs_train_gen.jsonl")]
    gen_dev = [gen_example(tok, r) for r in _load(f"{D}/refs_dev.jsonl")]
    if a.stage == "gen":
        _write(f"{D}/tok_gen_train.jsonl", gen_tr)
        _write(f"{D}/tok_gen_dev.jsonl", gen_dev)
        return
    fails = _load(f"{D}/synth_train_rep.jsonl")
    for p in a.real:
        fails += [r for r in _load(p) if r.get("bad_plan") and r.get("labels")]
    rep = [rep_example(tok, ex, rng) for ex in fails]
    blame = [blame_example(tok, ex, rng) for ex in fails for _ in range(a.blame_copies)]
    dev_f = _load(f"{D}/synth_dev.jsonl")
    status_tr, status_dev = [], []
    if a.cf:
        from .cf_labels import load_failures
        for split, dst in (("train_rep", status_tr), ("dev", status_dev)):
            cf = {}
            for p in sorted(glob.glob(f"{D}/cf_{split}.[0-9]*.jsonl")):
                for l in open(p):
                    r = json.loads(l)
                    cf[r["cf_id"]] = r
            for rec in load_failures(D, split):
                if rec["cf_id"] in cf:
                    dst.append(status_example(tok, rec, cf[rec["cf_id"]]))
        print(f"status examples: train {len(status_tr)} dev {len(status_dev)}; "
              f"train subgoals labelled fix: {sum(e['n_fix'] for e in status_tr if e)}", flush=True)
    edit_tr, edit_dev = [], []
    if a.edit:
        from .cf_labels import load_failures
        for split, dst in (("train_rep", edit_tr), ("dev", edit_dev)):
            labs = {}
            p = f"{D}/edit_{split}.jsonl"
            if os.path.exists(p):
                for l in open(p):
                    r = json.loads(l)
                    labs[r["cf_id"]] = r
            for rec in load_failures(D, split):
                lab = labs.get(rec["cf_id"])
                if lab is not None:
                    for alt in lab.get("alternatives") or [lab]:
                        alt = {**lab, **alt}
                        dst.append(tag_example(tok, rec, alt))
                        dst.append(span_example(tok, rec, alt, rng))
        print(f"edit examples: train {len(edit_tr)} dev {len(edit_dev)}", flush=True)
    if a.no_blame:
        blame = []
    dev_blame = [] if a.no_blame else [blame_example(tok, ex, rng) for ex in dev_f]
    _write(f"{D}/tok_joint{a.out_tag}_train.jsonl", gen_tr + rep + blame + status_tr + edit_tr)
    _write(f"{D}/tok_joint{a.out_tag}_dev.jsonl", gen_dev + [rep_example(tok, ex, rng) for ex in dev_f]
           + dev_blame + status_dev + edit_dev)


if __name__ == "__main__":
    main()
