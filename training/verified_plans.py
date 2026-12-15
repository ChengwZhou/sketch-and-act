"""Verified successful plans for every training / dev failure (KEEP/FIX edit
labels, stage 1).

For each failed plan, repair candidate regions with the current planner (the
evaluation repair: multi-span relaxed infill, execution evidence, template
feedback) and replay the repaired plan in the training game.  Regions:
  * every single subgoal;
  * if no single subgoal works: every pair of subgoals, the suffix starting at
    the subgoal of the first hard failure, and the whole plan.
Every repaired plan is stored with its replay outcome.  Together with the
reference plan and the partially observable search plan of the same game
(both verified), these are the candidate targets from which edit_labels picks
the successful plan closest to the failed one.

    python -m sketch_and_act.sft.verified_plans --ckpt MERGED_HF --data DIR \
        --split train_rep --shard i --nshards n
writes DIR/vp_{split}.{shard}.jsonl (resumable).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

from ..failure_detector import subgoal_runs_spans
from ..plan_parser import parse_plan
from . import plans as P
from .build_data import replay
from .cf_labels import REASON_TMPL, load_failures
from .collect_real import plan_dict
from .formats import evidence_lines


def repair_region(planner, rec, text, sp, sgs, step=None, temperature=0.0):
    """Repair the subgoals ``sgs`` (or the single leaf ``step``) and replay."""
    ff = rec.get("first_fail") or {}
    if step is not None:
        ids = step
        s0, e0 = sp.get_step_span(step)
        spans = [(s0, e0)] if s0 != -1 else []
        region = [step]
    else:
        ids = ", ".join(st.step_id for sg in sp.subgoals if sg.sg_id in sgs for st in sg.steps)
        spans = subgoal_runs_spans(sp, sgs)
        region = list(sgs)
    out = {"region": region, "temperature": temperature, "success": False, "plan": None}
    if not spans:
        return out
    ctx = {"goal": rec["goal"], "step_id": ids, "reason": REASON_TMPL.format(ids=ids),
           "expected": ff.get("expected", ""), "observed": ff.get("observed", ""),
           "evidence": evidence_lines(rec["history"])}
    old_t = planner.gen_temperature
    planner.gen_temperature = temperature
    try:
        rep = planner.repair_plan_multi(text, spans, ctx)
        sp2 = parse_plan(rep)
        if sp2 is not None and sp2.num_steps() > 0:
            out["plan"] = rep
            _, won = replay(rec["gamefile"], plan_dict(sp2, rec["goal"]))
            out["success"] = bool(won)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        planner.gen_temperature = old_t
    return out


def collect_one(planner, rec) -> dict:
    text = P.render(rec["bad_plan"])
    sp = parse_plan(text)
    order = [sg.sg_id for sg in sp.subgoals]
    tried = [repair_region(planner, rec, text, sp, [g]) for g in order]
    if not any(t["success"] for t in tried):
        regions = [list(p) for p in itertools.combinations(order, 2)]
        fs = ((rec.get("first_fail") or {}).get("step_id") or "").split(".")[0]
        if fs in order:
            suffix = order[order.index(fs):]
            if len(suffix) > 1 and suffix not in regions:
                regions.append(suffix)
        if len(order) > 2 and order not in regions:
            regions.append(order)
        tried += [repair_region(planner, rec, text, sp, r) for r in regions]
    return {"cf_id": rec["cf_id"], "task_id": rec["task_id"], "source": rec.get("source"),
            "draft": text, "repairs": tried}


def collect_extra(planner, rec, samples: int, temperature: float) -> dict:
    """More diverse candidates (less bias towards subgoal-shaped edits): every
    single leaf step repaired alone (greedy), and every single subgoal repaired
    with sampling."""
    text = P.render(rec["bad_plan"])
    sp = parse_plan(text)
    tried = [repair_region(planner, rec, text, sp, [], step=st.step_id) for st in sp.all_steps()]
    for sg in sp.subgoals:
        tried += [repair_region(planner, rec, text, sp, [sg.sg_id], temperature=temperature)
                  for _ in range(samples)]
    return {"cf_id": rec["cf_id"], "task_id": rec["task_id"], "source": rec.get("source"),
            "draft": text, "repairs": tried}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train_rep")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--extra", action="store_true",
                    help="step-level + sampled subgoal candidates -> vpx_{split}.{shard}.jsonl")
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    a = ap.parse_args()
    os.environ.setdefault("SA_GEN_SHOTS", "0")
    from ..eval_alfworld import _default_config
    from ..models.dream_planner import DreamPlanner
    cfg = _default_config("dream", a.ckpt, "bfloat16", "cuda", gen_steps=256, block_size=4,
                          max_gen_length=1024)
    planner = DreamPlanner.from_config(cfg)
    planner.repair_mode = "relaxed"
    rows = load_failures(a.data, a.split)[a.shard::a.nshards]
    out_p = os.path.join(a.data, f"{'vpx' if a.extra else 'vp'}_{a.split}.{a.shard}.jsonl")
    done = set()
    if os.path.exists(out_p):
        done = {json.loads(l)["cf_id"] for l in open(out_p)}
    t0 = time.time()
    with open(out_p, "a") as f:
        for k, rec in enumerate(rows):
            if rec["cf_id"] in done:
                continue
            res = (collect_extra(planner, rec, a.samples, a.temperature) if a.extra
                   else collect_one(planner, rec))
            f.write(json.dumps(res) + "\n"); f.flush()
            if k % 20 == 0:
                print(f"[{a.split} shard {a.shard}] {k}/{len(rows)} {time.time() - t0:.0f}s "
                      f"{sum(t['success'] for t in res['repairs'])}/{len(res['repairs'])} verified",
                      flush=True)


if __name__ == "__main__":
    main()
