"""Training records for plans with holes (stage 1).

    python -m sketch_and_act.sft.sketch_data --data DIR

gen    : refs_{train_gen,dev}: the verified reference plan with hindsight holes
         ([Ok] instance numbers, [Lk] where the object is found) as the
         generation target  -> holes_gen_{train,dev}.jsonl
search : along each partially observable search-expert episode
         (exec_search_*), before every receptacle visit of the k-th
         acquisition: plan with earlier holes bound, evidence so far, target =
         the receptacle visited next (first "goto [Lk]" argument)
fill   : once the object has been seen (right before it is taken / used):
         every occurrence of [Ok] and [Lk] masked, target = instance number and
         receptacle where it was found               -> holes_slots_{split}.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from ..sketch import bind_text, sketch_plan as hole_plan, sightings
from . import plans as P
from .alfenv import leaf_to_cmd


def episode_records(ref, ep):
    holed, _ = sketch_plan(ref["plan"])
    text0 = P.render(holed)
    traj = [(leaf_to_cmd(s["action"], s["args"]), s.get("raw_obs", "")) for sg in ep["plan"]["subgoals"]
            for s in sg["steps"]]
    out, binds, t = [], {}, 0
    log = ep["search_log"]
    if len([1 for _ in log]) * 2 != sum(1 for ph in _phs(text0)):
        return []                                 # acquisition count mismatch: skip
    for k, entry in enumerate(log, 1):
        if not entry.get("found"):
            return out
        text = bind_text(text0, binds)
        # a search step exists only if the plan has "goto [Lk]" (e.g. a lamp on
        # the receptacle just visited has none: it is filled from the evidence)
        has_goto = f"[ACTION] goto [/ACTION] [ARGS] [L{k}]" in text
        for v in entry["visits"]:
            j = next((i for i in range(t, len(traj)) if traj[i][0] == f"go to {v}"), None)
            if j is None:
                return out
            if has_goto:
                out.append({"type": "search", "k": k, "plan_text": text, "history": traj[:j],
                            "masked": [f"[L{k}]"], "only_first": f"[L{k}]", "fills": {f"[L{k}]": v}})
            t = j + 1
        inst, at = entry["found"], entry["at"]
        verb = entry.get("verb", "take")
        j = next((i for i in range(t, len(traj)) if traj[i][0].startswith(f"{verb} {inst}")), None)
        if j is None:
            return out
        typ = inst.rsplit(" ", 1)[0]
        if not any(inst in sightings(o, typ) for _, o in traj[:j]):
            return out                            # the object must be visible in the evidence
        out.append({"type": "fill", "k": k, "plan_text": text, "history": traj[:j],
                    "masked": [f"[O{k}]", f"[L{k}]"], "only_first": None,
                    "fills": {f"[O{k}]": inst.rsplit(" ", 1)[1], f"[L{k}]": at}})
        binds[f"[O{k}]"], binds[f"[L{k}]"] = inst.rsplit(" ", 1)[1], at
        t = j + 1
    return out


def _phs(text):
    from ..sketch import HOLE
    return {m.group(0) for m in HOLE.finditer(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    D = a.data
    for split, src in (("train", "train_gen"), ("dev", "dev")):
        rows = []
        for l in open(os.path.join(D, f"refs_{src}.jsonl")):
            r = json.loads(l)
            holed, binds = sketch_plan(r["plan"])
            rows.append({"task_id": r["task_id"], "goal": r["goal"], "initial_obs": r["initial_obs"],
                         "plan": holed, "n_holes": len(binds)})
        with open(os.path.join(D, f"holes_gen_{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"holes_gen_{split}: {len(rows)} plans, holes per plan {dict(Counter(r['n_holes'] for r in rows))}")
    for split, srcs in (("train", ("train_gen", "train_rep")), ("dev", ("dev",))):
        recs, n_ep, skipped = [], 0, 0
        for src in srcs:
            refs = {json.loads(l)["task_id"]: json.loads(l) for l in open(os.path.join(D, f"refs_{src}.jsonl"))}
            for l in open(os.path.join(D, f"exec_search_{src}.jsonl")):
                ep = json.loads(l)
                ref = refs.get(ep["task_id"])
                if ref is None:
                    continue
                n_ep += 1
                rr = episode_records(ref, ep)
                skipped += not rr
                for x in rr:
                    x.update(task_id=ep["task_id"], goal=ep["goal"], initial_obs=ep["initial_obs"])
                    recs.append(x)
        with open(os.path.join(D, f"holes_slots_{split}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"holes_slots_{split}: {n_ep} episodes ({skipped} skipped) -> {dict(Counter(r['type'] for r in recs))}")


if __name__ == "__main__":
    main()
