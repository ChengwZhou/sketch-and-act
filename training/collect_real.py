"""Stage 2 (paper Sec 4.2): run the generation-only SFT planner on train-rep
tasks, execute its plans, and turn failures into repair / blame examples.

    SA_GEN_SHOTS=0 python -m sketch_and_act.sft.collect_real --ckpt HF_DIR \
        --data DIR --shard i --nshards n

Deviations from the paper (no human / no external LLM):
  * execution replays the plan's leaf actions with the same canonicalisation
    + admissible snapping as the executor (no Qwen executor in the loop);
  * the reference-assisted judge is replaced by a deterministic alignment
    of the failed plan to the verified reference plan:
      - same number of subgoals -> per-subgoal step alignment (multi-span);
      - otherwise the region runs from the first diverging subgoal to the
        end of the plan, and its target is the reference continuation
        re-grouped with the same navigation+manipulation rule.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import os
import random

from ..plan_parser import parse_plan
from . import plans as P
from .build_data import align_labels, is_hard_failure, replay


def plan_dict(sp, goal):
    return {"goal": goal, "think": sp.think,
            "subgoals": [{"intent": sg.intent,
                          "steps": [{"action": s.action, "args": s.args, "obs": s.expected_obs}
                                    for s in sg.steps]} for sg in sp.subgoals]}


def label_real(bad, ref):
    """-> (labels K, regions, region_targets or None, one_to_one)"""
    if len(bad["subgoals"]) == len(ref["subgoals"]):
        K, regions, one = align_labels(bad, ref)
        return K, regions, None, one
    a = [(s["action"], s["args"]) for _, _, s in P.flat(bad)]
    b = [(s["action"], s["args"]) for _, _, s in P.flat(ref)]
    d = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    fl = P.flat(bad)
    if d >= len(fl):
        d = len(fl) - 1
    s0 = fl[d][0]
    b0 = sum(len(sg["steps"]) for sg in bad["subgoals"][:s0])   # first flat idx of s0
    ref_steps = [s for _, _, s in P.flat(ref)][b0:]
    from ..envs import is_alfworld
    if not is_alfworld():                     # the env's own grouping rule
        tail = P.regroup([copy.deepcopy(st) for st in ref_steps])
    else:
      tail = []
      for st in ref_steps:
        if st["action"] == "goto" or not tail:
            tail.append({"intent": "", "steps": [copy.deepcopy(st)]})
        else:
            tail[-1]["steps"].append(copy.deepcopy(st))
      for sg in tail:
        sg["intent"] = P.intent_of(sg["steps"])
    tgt_plan = {"goal": bad["goal"], "think": bad.get("think", ""),
                "subgoals": bad["subgoals"][:s0] + tail}
    tgt = "\n".join(P.render_subgoal(tgt_plan, i) for i in range(s0, len(tgt_plan["subgoals"])))
    run = list(range(s0, len(bad["subgoals"])))
    sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    K = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            K += [P.step_id(fl[k][0], fl[k][1]) for k in range(i1, max(i2, i1 + 1)) if k < len(fl)]
    K = list(dict.fromkeys(K)) or [P.step_id(fl[d][0], fl[d][1])]
    return K, run, [[run, tgt]], False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train_rep")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max_gen_length", type=int, default=1024)
    a = ap.parse_args()
    os.environ.setdefault("SA_GEN_SHOTS", "0")
    from ..models.dream_planner import DreamPlanner
    from ..prompts.alfworld_prompts import ALFWORLD_ACTION_GRAMMAR
    planner = DreamPlanner(a.ckpt, gen_steps=a.max_gen_length // 4, max_gen_length=a.max_gen_length)
    refs = [json.loads(l) for l in open(os.path.join(a.data, f"refs_{a.split}.jsonl"))]
    refs = refs[a.shard::a.nshards]
    out_p = os.path.join(a.data, f"real_{a.split}.{a.shard}.jsonl")
    done = set()
    if os.path.exists(out_p):
        done = {json.loads(l)["task_id"] for l in open(out_p)}
    f = open(out_p, "a")
    for ref in refs:
        if ref["task_id"] in done:
            continue
        rec = {"task_id": ref["task_id"], "source": "real"}
        try:
            text = planner.generate_plan(ref["goal"], ref["initial_obs"], ALFWORLD_ACTION_GRAMMAR)
            sp = parse_plan(text)
            rec["plan_text"] = text
            if sp is None or sp.num_steps() == 0:
                rec["status"] = "parse_error"
            else:
                bad = plan_dict(sp, ref["goal"])
                hist, won = replay(ref["gamefile"], bad)
                rec["status"] = "success" if won else "failed"
                if not won:
                    K, regions, rt, one = label_real(bad, ref["plan"])
                    ff = next((h for h in hist if is_hard_failure(h["actual_obs"])),
                              hist[-1] if hist else None)
                    rec.update({"gamefile": ref["gamefile"], "goal": ref["goal"],
                                "initial_obs": ref["initial_obs"], "ref_plan": ref["plan"],
                                "bad_plan": bad, "history": hist, "labels": K,
                                "regions": regions, "region_targets": rt, "one_to_one": one,
                                "first_fail": {"step_id": ff["step_id"] if ff else "",
                                               "expected": ff["expected_obs"] if ff else "",
                                               "observed": ff["actual_obs"] if ff else "",
                                               "hard": bool(ff and is_hard_failure(ff["actual_obs"]))}})
        except Exception as e:
            rec["status"] = f"error: {type(e).__name__}: {e}"
        f.write(json.dumps(rec) + "\n"); f.flush()
        print(ref["task_id"], rec["status"], flush=True)


if __name__ == "__main__":
    main()
