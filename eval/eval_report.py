"""Merge sharded eval_alfworld outputs and report the IDEAS.md Sec 4.4 metrics.

    python -m sketch_and_act.eval_report --refs refs_test.jsonl --root RUN_DIR \
        [--out report.json]

RUN_DIR/<setting>/seed<k>/shard*.json  (one eval_alfworld output per shard).

Per (setting, seed):
  * gen_sr     : initial plan succeeds (no repair needed)
  * final_sr   : success after (at most) one repair
  * repair_sr  : repaired successes / initial failures
  * localization of the selected region vs the minimal edit set K of the
    failed initial plan w.r.t. the verified reference plan (the same
    deterministic alignment as the training labels): step-level and
    subgoal-level precision / recall / F1, and root-cause hit (the first
    edited step in execution order is selected)
  * repair_sr by |K| (1, 2, 3+)
Settings are then summarised as mean +- std over seeds.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
from collections import defaultdict
from typing import Dict, List, Optional

from .plan_parser import parse_plan
from .sft.alfenv import task_id as _tid
from .sft.collect_real import label_real, plan_dict


def _prf(pred: set, gold: set):
    if not pred and not gold:
        return 1.0, 1.0, 1.0
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _sg(step_id: str) -> str:
    return step_id.split(".")[0]


def load_run(d: str) -> List[dict]:
    rows: Dict[str, dict] = {}
    for p in sorted(glob.glob(os.path.join(d, "shard*.json"))):
        for r in json.load(open(p))["results"]:
            rows[r["task_id"]] = r
    return sorted(rows.values(), key=lambda r: int(r["task_id"].split("_")[-1]))


def _rounds(r: dict) -> List[dict]:
    return (r.get("failure_info") or {}).get("rounds") or []


def diagnosed_plan(r: dict) -> str:
    """The plan the first repair round diagnosed.  Holes agent: the FILLED
    plan (placeholders bound by search) -- its raw initial plan still has
    [Ok]/[Lk] placeholders, which never match the reference.  Pipeline: the
    initial plan (= round 1's plan_before)."""
    rd = _rounds(r)
    if "holes" in r and rd:
        return rd[0].get("plan_before") or ""
    return r.get("initial_plan_text") or ""


def predicted_steps(r: dict) -> set:
    """Region selected in the FIRST repair round (the pipeline's top-level
    failure_info.step_id is overwritten by later rounds)."""
    rd = _rounds(r)
    sid = rd[0].get("step_id") if rd and "step_id" in rd[0] else (r.get("failure_info") or {}).get("step_id")
    return {s.strip() for s in (sid or "").split(",") if s.strip()}


def gold_K(r: dict, refs: Dict[str, dict], bind_invariant: bool = False) -> Optional[List[str]]:
    """Minimal edit set of the diagnosed plan w.r.t. the reference (training
    alignment).  ``bind_invariant``: both plans abstracted by hole_plan first,
    so hidden-fact bindings (which instance, found where) are not defects --
    any observed instance works; structure, actions and explicit arguments
    still are."""
    ref = refs.get(_tid(r.get("gamefile") or ""))
    sp = parse_plan(diagnosed_plan(r))
    if ref is None or sp is None or sp.num_steps() == 0:
        return None
    bad, good = plan_dict(sp, r.get("goal", "")), ref["plan"]
    if bind_invariant:
        from .sketch import sketch_plan as hole_plan
        bad, good = sketch_plan(bad)[0], sketch_plan(good)[0]
    K, _, _, _ = label_real(bad, good)
    return K


def succ_at(r: dict, R: int) -> bool:
    """success using at most R repair rounds"""
    rd = _rounds(r)
    if not r.get("repair_attempted"):
        return bool(r["success"])
    return any(x.get("success") for x in rd[:R])


def score_run(rows: List[dict], refs: Dict[str, dict]) -> dict:
    n = len(rows)
    init_ok = [r["success"] and not r.get("repair_attempted") for r in rows]
    fails = [r for r, ok in zip(rows, init_ok) if not ok]
    rep_ok = [r for r in fails if r["success"]]
    loc = defaultdict(list)
    by_k = defaultdict(lambda: [0, 0])
    n_labelled = 0
    for r in fails:
        K = gold_K(r, refs)
        if K is None:
            continue
        b = "1" if len(K) == 1 else "2" if len(K) == 2 else "3+" if K else "0"
        by_k[b][0] += 1
        by_k[b][1] += bool(r["success"])
        if not r.get("repair_attempted"):
            continue                       # no region was selected (e.g. holes without fix)
        pred = predicted_steps(r)
        for sfx, KK in (("", K), ("_b", gold_K(r, refs, bind_invariant=True))):
            if not KK:
                continue                   # executor-only failure: no plan defect
            if sfx == "":
                n_labelled += 1
            p, rc, f = _prf(pred, set(KK))
            loc["step_p" + sfx].append(p); loc["step_r" + sfx].append(rc); loc["step_f1" + sfx].append(f)
            p, rc, f = _prf({_sg(s) for s in pred}, {_sg(s) for s in KK})
            loc["sg_p" + sfx].append(p); loc["sg_r" + sfx].append(rc); loc["sg_f1" + sfx].append(f)
            loc["root_hit" + sfx].append(float(KK[0] in pred))
    out = {"n": n, "gen_sr": sum(init_ok) / n if n else 0.0,
           "final_sr": sum(r["success"] for r in rows) / n if n else 0.0,
           "n_fail": len(fails), "repair_sr": len(rep_ok) / len(fails) if fails else 0.0,
           "n_loc": n_labelled,
           "repair_sr_by_K": {k: v[1] / v[0] for k, v in sorted(by_k.items()) if v[0]},
           "n_by_K": {k: v[0] for k, v in sorted(by_k.items())}}
    out.update({k: sum(v) / len(v) for k, v in loc.items() if v})
    out["n_loc_b"] = len(loc.get("step_f1_b", []))
    max_r = max([len(_rounds(r)) for r in rows] + [0])
    out["sr_at_round"] = {str(R): sum(succ_at(r, R) for r in rows) / n for R in range(max_r + 1)} if n else {}
    out["missing_ref"] = sum(1 for r in rows if _tid(r.get("gamefile") or "") not in refs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    refs = {}
    for line in open(a.refs):
        r = json.loads(line)
        refs[_tid(r["gamefile"])] = r
    per = {}
    for d in sorted(glob.glob(os.path.join(a.root, "*", "seed*"))):
        rows = load_run(d)
        if rows:
            per[os.path.relpath(d, a.root)] = score_run(rows, refs)
    keys = ["gen_sr", "final_sr", "repair_sr", "step_p", "step_r", "step_f1",
            "sg_p", "sg_r", "sg_f1", "root_hit", "step_f1_b", "sg_f1_b", "root_hit_b"]
    agg = {}
    for setting in sorted({k.split("/")[0] for k in per}):
        runs = [v for k, v in per.items() if k.split("/")[0] == setting]
        agg[setting] = {"seeds": len(runs), "n": [r["n"] for r in runs]}
        for k in keys:
            vals = [r[k] for r in runs if k in r]
            if vals:
                agg[setting][k] = (st.mean(vals), st.stdev(vals) if len(vals) > 1 else 0.0)
    hdr = f"{'setting':<14}{'seeds':>6}" + "".join(f"{k:>14}" for k in keys)
    print(hdr)
    for s, v in agg.items():
        cells = "".join(f"{v[k][0]*100:8.1f}±{v[k][1]*100:4.1f}" if k in v else f"{'-':>14}"
                        for k in keys)
        print(f"{s:<14}{v['seeds']:>6}{cells}")
    for k, v in per.items():
        print(k, json.dumps({x: v[x] for x in ("n", "n_fail", "n_loc", "n_loc_b", "n_by_K",
                                               "repair_sr_by_K", "sr_at_round", "missing_ref")}))
    if a.out:
        json.dump({"per_run": per, "aggregate": agg}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
