"""Training records for plans with holes in non-ALFWorld envs (holes_me).

    SA_ENV=E python -m sketch_and_act.sft.revise_data --data DIR

Same record format as sft/sketch_data (consumed by prepare --stage sketch):
gen    : refs_{train_gen,dev}: the hindsight-holed reference plan as the
         generation target                        -> holes_gen_{train,dev}.jsonl
search : along each verified reference episode (train_gen + train_rep / dev),
         before every navigation command of a collapsed run: the plan with
         earlier holes bound, the evidence so far, target = that command
         (first "explore [Lk]" argument)
fill   : right before the first use of a hidden entity: [Ok] masked
         (search step bound to its navigation), target = the entity; kept only if the
         entity is visible in the evidence           -> holes_slots_{split}.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from ..envs import spec
from ..holes_me import hole_scan, path_text
from . import plans as P


def episode_records(ref):
    S = spec()
    holed, binds, trace = hole_scan(ref["plan"], ref["goal"], ref["initial_obs"])
    text0 = P.render(holed)
    flat = [s for _, _, s in P.flat(ref["plan"])]
    traj = [(P.leaf_to_cmd(s["action"], s["args"]), s.get("raw_obs", "")) for s in flat]
    out, bound = [], {}
    for ev in trace:
        k = ev["k"]
        text = text0
        for ph, v in bound.items():
            text = text.replace(ph, v)
        if f"[L{k}]" in text:                     # search targets: the expert's navigation
            for fi in ev["run"]:
                out.append({"type": "search", "k": k, "plan_text": text, "history": traj[:fi],
                            "masked": [f"[L{k}]"], "only_first": f"[L{k}]", "fills": {f"[L{k}]": traj[fi][0]}})
            bound[f"[L{k}]"] = path_text([traj[fi][0] for fi in ev["run"]])
            text = text.replace(f"[L{k}]", bound[f"[L{k}]"])
        hist = traj[:ev["use"]]
        seen = " ".join([ref["initial_obs"]] + [o for _, o in hist])
        for kk in ev["ks"]:
            e = binds[f"[O{kk}]"]
            if S.grounded(e, seen):
                out.append({"type": "fill", "k": kk, "plan_text": text, "history": hist,
                            "masked": [f"[O{kk}]"], "only_first": None, "fills": {f"[O{kk}]": e}})
            bound[f"[O{kk}]"] = e
            text = text.replace(f"[O{kk}]", e)
    return holed, binds, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    D = a.data
    for split, src in (("train", "train_gen"), ("dev", "dev")):
        rows = []
        for l in open(os.path.join(D, f"refs_{src}.jsonl")):
            r = json.loads(l)
            holed, binds, _ = hole_scan(r["plan"], r["goal"], r["initial_obs"])
            rows.append({"task_id": r["task_id"], "goal": r["goal"], "initial_obs": r["initial_obs"],
                         "plan": holed, "n_holes": sum(1 for x in binds if x.startswith("[O"))})
        with open(os.path.join(D, f"holes_gen_{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"holes_gen_{split}: {len(rows)} plans, holes per plan "
              f"{dict(sorted(Counter(r['n_holes'] for r in rows).items()))}", flush=True)
    for split, srcs in (("train", ("train_gen", "train_rep")), ("dev", ("dev",))):
        recs, n_ep = [], 0
        for src in srcs:
            for l in open(os.path.join(D, f"refs_{src}.jsonl")):
                ref = json.loads(l)
                n_ep += 1
                _, _, rr = episode_records(ref)
                for x in rr:
                    x.update(task_id=ref["task_id"], goal=ref["goal"], initial_obs=ref["initial_obs"])
                    recs.append(x)
        with open(os.path.join(D, f"holes_slots_{split}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(f"holes_slots_{split}: {n_ep} episodes -> {dict(Counter(r['type'] for r in recs))}", flush=True)


if __name__ == "__main__":
    main()
