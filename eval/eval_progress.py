"""AgentBoard progress rate of finished ALFWorld runs, computed offline from
the saved execution histories (ALFWorld runs predate per-run progress logging).

    python -m sketch_and_act.eval_progress --run NAME=DIR ... [--out pr.json]

Labels are matched by game (task/trial directory of the gamefile).
AgentBoard (environment/alfworld/alfworld_env.py): each annotated subgoal is a
regex matched against every observation (the "You arrive at loc N. " prefix
stripped); progress = matched / (n_subgoals + 1), and 1.0 once the task is
done.  A task's history may hold several runs (repair rounds reset the env):
the progress rate of the FINAL run is reported (holes runs: the last
``env_steps`` records; pipeline runs only store the final run).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics as st

from .eval_report import load_run

AB = os.environ.get("AGENTBOARD_DIR", "/work1/gouravdatta/cxz760/agent_data/unified_envs/AgentBoard/agentboard")


def _proc(ob: str) -> str:
    return ob[ob.find(". ") + 2:] if ob.startswith("You arrive at loc ") else ob


def final_run(r: dict) -> list:
    h = r.get("execution_history") or []
    if "holes" in r:
        fi = r.get("failure_info") or {}
        rounds = fi.get("rounds") or []
        if rounds and rounds[-1].get("env_steps"):
            return h[-rounds[-1]["env_steps"]:]
    return h


def progress(r: dict, subgoals: list) -> float:
    if r.get("success"):
        return 1.0
    done = [0] * len(subgoals)
    for x in final_run(r):
        o = _proc(x.get("actual_obs", ""))
        for i, p in enumerate(subgoals):
            if re.search(p, o):
                done[i] = 1
    return sum(done) / (len(subgoals) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="NAME=DIR")
    ap.add_argument("--labels", default=os.path.join(AB, "data/alfworld/test.jsonl"))
    ap.add_argument("--out")
    a = ap.parse_args()
    labels = [json.loads(l) for l in open(a.labels) if l.strip()]
    by_desc = {x["additional_info"]["description"]: x for x in labels}
    res = {}
    for spec in a.run:
        name, path = spec.split("=", 1)
        rows = load_run(path)
        prs = []
        for r in rows:
            # labels are keyed by game (task/trial dir); the eval's game order differs
            desc = "/".join((r.get("gamefile") or "").split("/")[-3:-1])
            if desc not in by_desc:
                raise ValueError(f"{r['task_id']}: no AgentBoard label for game {desc!r}")
            prs.append(progress(r, by_desc[desc]["subgoals"]))
        res[name] = {"n": len(rows), "sr": st.mean(bool(r["success"]) for r in rows), "pr": st.mean(prs)}
        print(f"{name:<16} n={len(rows)} SR={100 * res[name]['sr']:.1f} PR={100 * res[name]['pr']:.1f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
