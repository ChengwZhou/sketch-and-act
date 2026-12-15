"""Training data for non-ALFWorld environments (SA_ENV=scienceworld | babyai).

    SA_ENV=E python -m sketch_and_act.sft.me_data refs  --out DIR --workers N [--splits ...]
    SA_ENV=E python -m sketch_and_act.sft.me_data synth --out DIR --workers N

Same record format as sft/build_data (ALFWorld), so prepare / collect_real /
verified_plans / edit_labels / train_sft work unchanged.  ``gamefile`` holds
the task id (build_data.replay dispatches on SA_ENV).

refs  : privileged expert (ScienceWorld gold path / BabyAI BFS) replayed and
        grouped into subgoals with the env's fixed rule; kept if it wins
        within the AgentBoard step limit.
synth : structured perturbations (argument substitution, dropped step,
        swapped steps, verb confusion) of train-rep / dev references that
        make the replay fail; labels from the step alignment to the reference.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import re
import traceback
from collections import Counter
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

from ..envs import name as env_name, spec
from . import plans as P
from .build_data import _leaks, align_labels, is_hard_failure

SEED = 42


def _worker_init():
    """Forked workers must not share the parent's simulator handle (a py4j
    gateway to ScienceWorld's JVM breaks across fork): start their own."""
    S = spec()
    if hasattr(S, "_SW"):
        S._SW = None


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------

def replay_task(tid: str, plan: Dict) -> Tuple[List[Dict], bool]:
    """Execute a plan's leaves verbatim (canonicalised + snapped)."""
    S = spec()
    env = S.make_env(S.task_from_id(tid))
    hist, won = [], False
    from ..holes_me import EXPLORE, path_cmds
    done = False
    for i, j, s in P.flat(plan):
        # a bound search step of a filled holes plan replays its navigation
        cmds = path_cmds(s["args"]) if s["action"] == EXPLORE else [S.leaf_to_cmd(s["action"], s["args"])]
        for c in cmds:
            if len(hist) >= S.MAX_STEPS or done:
                break
            cmd = S.ground(c, env.admissible_commands)
            o, _, done, _ = env.step(cmd)
            hist.append({"step_id": P.step_id(i, j), "action": cmd, "expected_obs": s["obs"], "actual_obs": o})
            won = env.won
        if done or len(hist) >= S.MAX_STEPS:
            break
    env.close()
    return hist, bool(won)


# ---------------------------------------------------------------------------
# refs
# ---------------------------------------------------------------------------

TASK_TIMEOUT_S = float(os.environ.get("SA_TASK_TIMEOUT", 180))
TASK_MEM_GB = float(os.environ.get("SA_TASK_MEM_GB", 6))


def build_ref(task: Dict) -> Dict:
    """_build_ref in a forked child with a wall-clock and RSS cap (a BabyAI
    search can blow up on large mazes)."""
    from .build_data import _run_isolated
    if not getattr(spec(), "ISOLATE_EXPERT", False):     # ScienceWorld: a py4j handle does not survive fork
        return _build_ref(task)
    ok, res = _run_isolated(_build_ref, task, TASK_TIMEOUT_S, TASK_MEM_GB)
    if ok:
        return res
    tid = spec().task_id(task)
    return {"task_id": tid, "gamefile": tid, "won": False, "expert_won": False, "error_final": res}


def _build_ref(task: Dict) -> Dict:
    S = spec()
    tid = S.task_id(task)
    try:
        r = S.expert(task)
        cmds, obs = r["cmds"], r["obs"]
        won = r["won"] and 0 < len(cmds) <= S.MAX_STEPS
        plan = P.make_plan(r["goal"], cmds, obs) if cmds else None
        ents = sorted({s["args"] for sg in (plan or {"subgoals": []})["subgoals"] for s in sg["steps"]
                       if s["args"]})
        return {"task_id": tid, "gamefile": tid, "task": {k: v for k, v in task.items() if k != "subgoals"},
                "goal": r["goal"], "initial_obs": r["initial_obs"], "plan": plan, "won": bool(won),
                "expert_won": r["won"], "n_steps": len(cmds), "entities": ents,
                **({"n_gold": r["n_gold"]} if "n_gold" in r else {}),
                **({"nodes": r["nodes"]} if "nodes" in r else {})}
    except Exception as e:  # noqa: BLE001
        return {"task_id": tid, "gamefile": tid, "won": False, "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-800:]}


def cmd_refs(a):
    S = spec()
    os.makedirs(a.out, exist_ok=True)
    for split in a.splits.split(","):
        tasks = S.list_tasks(split)
        part = os.path.join(a.out, f"refs_{split}.all.jsonl")
        done = {}
        if os.path.exists(part):
            for l in open(part):
                r = json.loads(l)
                if "error" not in r:
                    done[r["task_id"]] = r
        todo = [t for t in tasks if S.task_id(t) not in done]
        print(f"{split}: {len(tasks)} tasks, {len(done)} cached, {len(todo)} to build", flush=True)
        with open(part, "a") as fp, Pool(a.workers, initializer=_worker_init, maxtasksperchild=50) as pool:
            for i, r in enumerate(pool.imap_unordered(build_ref, todo, chunksize=1)):
                fp.write(json.dumps(r) + "\n"); fp.flush()
                done[r["task_id"]] = r
                if (i + 1) % 100 == 0:
                    print(f"  {split}: {i + 1}/{len(todo)}", flush=True)
        rows = [done[S.task_id(t)] for t in tasks if S.task_id(t) in done]
        ok = [r for r in rows if r.get("won")]
        with open(os.path.join(a.out, f"refs_{split}.jsonl"), "w") as f:
            for r in ok:
                f.write(json.dumps(r) + "\n")
        st = [r["n_steps"] for r in ok]
        too_long = sum(1 for r in rows if r.get("expert_won") and not r.get("won"))
        print(f"{split}: {len(ok)}/{len(rows)} verified (expert won but > {S.MAX_STEPS} steps: {too_long}; "
              f"errors {sum('error' in r for r in rows)}); leaf steps mean={sum(st)/max(1,len(st)):.1f} "
              f"max={max(st or [0])}", flush=True)
        by = Counter(_family(r) for r in ok)
        print(f"  per family: {dict(sorted(by.items()))}", flush=True)


def _family(r: Dict) -> str:
    t = r.get("task") or {}
    return str(t.get("env_name") or f"L{t.get('level')}")


# ---------------------------------------------------------------------------
# synthetic failures
# ---------------------------------------------------------------------------

def op_arg(p, rng, ref):
    """Replace an argument with another entity of the episode; with prob 0.7
    propagate to later mentions (consistent-but-wrong chain)."""
    cands = [(i, j, s) for i, j, s in P.flat(p) if s["args"]]
    pool = ref.get("entities") or []
    if not cands or len(pool) < 2:
        return False
    i, j, s = rng.choice(cands)
    parts = [x for x in re.split(r" (?:to|into|on) ", s["args"]) if x]
    old = rng.choice(parts)
    new = rng.choice([e for e in pool if e != old and e not in s["args"]] or [None])
    if not new:
        return False
    chain = rng.random() < 0.7
    started = False
    for ii, jj, st in P.flat(p):
        if (ii, jj) == (i, j):
            started = True
        if started and ((ii, jj) == (i, j) or chain) and old in st["args"]:
            st["args"] = st["args"].replace(old, new)
    return True


def op_drop(p, rng, ref):
    cands = [(i, j) for i, j, s in P.flat(p) if len(p["subgoals"][i]["steps"]) > 1]
    if not cands:
        return False
    i, j = rng.choice(cands)
    del p["subgoals"][i]["steps"][j]
    return True


def op_swap(p, rng, ref):
    cands = [(i, j) for i, sg in enumerate(p["subgoals"]) for j in range(len(sg["steps"]) - 1)]
    if not cands:
        return False
    i, j = rng.choice(cands)
    st = p["subgoals"][i]["steps"]
    st[j], st[j + 1] = st[j + 1], st[j]
    return True


def op_verb(p, rng, ref):
    sw = spec().VERB_SWAPS
    cands = [s for _, _, s in P.flat(p) if s["action"] in sw]
    if not cands:
        return False
    s = rng.choice(cands)
    s["action"] = sw[s["action"]]
    return True


OPS = [(op_arg, 4), (op_drop, 2), (op_swap, 1), (op_verb, 2)]


def make_synth(args) -> Optional[Dict]:
    ref, seed = args
    rng = random.Random(seed)
    for _ in range(8):
        try:
            p = copy.deepcopy(ref["plan"])
            k = rng.choices([1, 2, 3], weights=[5, 3, 2])[0]
            ops_done = []
            for _ in range(k * 4):
                if len(ops_done) >= k:
                    break
                op = rng.choices([o for o, _ in OPS], weights=[w for _, w in OPS])[0]
                before = copy.deepcopy(p)
                if op(p, rng, ref):
                    if P.commands(p) == P.commands(before):
                        p = before
                        continue
                    ops_done.append(op.__name__)
            if not ops_done:
                continue
            p = P.refresh_text_fields(p)
            p["think"] = ref["plan"]["think"]
            K, regions, one = align_labels(p, ref["plan"])
            if not K:
                continue
            hist, won = replay_task(ref["gamefile"], p)
            if won or not hist:
                continue
            if _leaks(p, ref["plan"], regions):
                continue
            ff = next((h for h in hist if is_hard_failure(h["actual_obs"])), hist[-1])
            return {"task_id": ref["task_id"], "gamefile": ref["gamefile"], "goal": ref["goal"],
                    "initial_obs": ref["initial_obs"], "ref_plan": ref["plan"], "bad_plan": p,
                    "history": hist, "labels": K, "regions": regions, "one_to_one": one,
                    "n_errors": len(ops_done), "ops": ops_done,
                    "first_fail": {"step_id": ff["step_id"], "expected": ff["expected_obs"],
                                   "observed": ff["actual_obs"], "hard": is_hard_failure(ff["actual_obs"])},
                    "source": "synthetic"}
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    return None


def cmd_synth(a):
    for split, per in (("train_rep", a.per_task), ("dev", 1)):
        refs = [json.loads(l) for l in open(os.path.join(a.out, f"refs_{split}.jsonl"))]
        jobs = [(r, SEED * 1000 + n * 17 + rep) for n, r in enumerate(refs) for rep in range(per)]
        with Pool(a.workers, initializer=_worker_init, maxtasksperchild=50) as pool:
            rows = [r for r in pool.imap(make_synth, jobs, chunksize=1) if r]
        with open(os.path.join(a.out, f"synth_{split}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{split}: {len(rows)}/{len(jobs)} synthetic failures; "
              f"ops={dict(Counter(o for r in rows for o in r['ops']))}; "
              f"|K|={dict(Counter(len(r['labels']) for r in rows))}; "
              f"hard_fail={sum(r['first_fail']['hard'] for r in rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refs", "synth"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train_gen,train_rep,dev,test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per_task", type=int, default=2)
    a = ap.parse_args()
    print(f"env={env_name()}", flush=True)
    {"refs": cmd_refs, "synth": cmd_synth}[a.cmd](a)


if __name__ == "__main__":
    main()
