"""Build SFT data for Plan-and-Patch + Idea A (multi-step blame).

    python -m plan_and_patch.sft.build_data refs  --out DIR --workers 16
    python -m plan_and_patch.sft.build_data synth --out DIR --workers 16

refs   : replay the PDDL expert on every train / valid_seen game, group the
         leaves into subgoals, keep games the replay wins.  Writes
         refs_train_gen.jsonl (2,665 tasks), refs_train_rep.jsonl (888),
         refs_dev.jsonl (valid_seen, 140) -- the paper's split sizes.
synth  : structured, possibly *multi-step* perturbations of train-rep (and
         dev) references, executed in the real environment for evidence.
         Labels (edited steps K, regions = their subgoals) come from a
         deterministic step alignment to the reference -- no human, no judge.

Training data only ever uses train / valid_seen games.  ``refs --splits test``
builds reference plans for valid_unseen; they are used for evaluation only
(the oracle-region upper bound and localization metrics), never for training.
"""
from __future__ import annotations

import argparse
import copy
import difflib
import json
import os
import random
import re
import sys
import traceback
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

from .alfenv import Game, leaf_to_cmd, list_games, norm_obs, private_tmp, task_id
from . import plans as P

N_GEN, N_REP = 2665, 888          # paper Table A.1
SEED = 42
FAILURE_STRINGS = ["nothing happens", "you can't", "you cannot",
                   "i don't understand", "that's not something you need to do"]

_ENT = re.compile(r"\b(?:a|an) ([a-z]+ \d+)")


def is_hard_failure(o: str) -> bool:
    from ..envs import is_alfworld, spec
    if not is_alfworld():
        return spec().is_hard_failure(o)
    o = o.lower()
    return any(s in o for s in FAILURE_STRINGS)


# ---------------------------------------------------------------------------
# refs
# ---------------------------------------------------------------------------

TASK_TIMEOUT_S = int(os.environ.get("PP_TASK_TIMEOUT", 300))
TASK_MEM_GB = float(os.environ.get("PP_TASK_MEM_GB", 7))


def _run_isolated(fn, arg, timeout_s: float, mem_gb: float):
    """Run fn(arg) in a forked child with an RSS cap (polled by the parent)
    and a hard wall-clock kill.  SIGALRM inside the worker is not enough: the PDDL
    planner gets stuck in C code (no Python bytecode runs, so the handler
    never fires) while its RSS grows past 25 GB and takes the node down.
    Returns (ok, result_or_error_string).  Pool workers are daemonic and may
    not use multiprocessing.Process, hence the bare fork."""
    import pickle, select, signal, time
    page = os.sysconf("SC_PAGE_SIZE")

    def rss_gb():
        try:
            with open(f"/proc/{pid}/statm") as f:
                return int(f.read().split()[1]) * page / 2**30
        except (OSError, ValueError, IndexError):
            return 0.0
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:                                   # child
        os.close(r)
        code = 0
        try:
            payload = pickle.dumps((True, fn(arg)))
        except BaseException as e:                 # noqa: BLE001
            payload = pickle.dumps((False, f"{type(e).__name__}: {e}"))
            code = 1
        try:
            with os.fdopen(w, "wb") as f:
                f.write(payload)
        finally:
            os._exit(code)
    os.close(w)
    buf, deadline = bytearray(), time.monotonic() + timeout_s
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                os.kill(pid, signal.SIGKILL)
                return False, f"TimeoutError: killed after {timeout_s}s"
            if rss_gb() > mem_gb:
                os.kill(pid, signal.SIGKILL)
                return False, f"MemoryError: RSS > {mem_gb} GB, killed"
            ready, _, _ = select.select([r], [], [], min(left, 1.0))
            if ready:
                chunk = os.read(r, 1 << 20)
                if not chunk:
                    break
                buf += chunk
    finally:
        os.close(r)
        os.waitpid(pid, 0)
    if not buf:
        return False, "ChildDied: no result (likely MemoryError/segfault in planner)"
    return pickle.loads(bytes(buf))


def _build_ref_tmp(gamefile: str) -> Optional[Dict]:
    with private_tmp():
        return _build_ref(gamefile)


def build_ref(gamefile: str) -> Optional[Dict]:
    ok, res = _run_isolated(_build_ref_tmp, gamefile, TASK_TIMEOUT_S, TASK_MEM_GB)
    if ok:
        return res
    return {"task_id": task_id(gamefile), "gamefile": gamefile, "won": False, "error": res}


def _build_ref(gamefile: str) -> Optional[Dict]:
    g = None
    try:
        # The PLANNER expert re-plans after *every* step (seconds each); we
        # only need the plan computed at reset, then replay it expert-free.
        g = Game(gamefile, expert=True)
        init, goal = g.reset()
        cmds = g.expert_plan
        g.close()
        g = Game(gamefile, expert=False)
        g.reset()
        obs, won = [], False
        for c in cmds:
            o, won = g.step(c)
            obs.append(o)
            if won:
                break
        cmds = cmds[:len(obs)]
        plan = P.make_plan(goal, cmds, obs)
        ents = sorted(set(_ENT.findall(" ".join(obs))))
        return {"task_id": task_id(gamefile), "gamefile": gamefile, "goal": goal,
                "initial_obs": init, "plan": plan, "won": bool(won),
                "n_steps": len(cmds), "receptacles": _ENT.findall(init),
                "objects": [e for e in ents if e not in _ENT.findall(init)]}
    except Exception as e:  # unsolvable / broken game
        return {"task_id": task_id(gamefile), "gamefile": gamefile, "won": False,
                "error": f"{type(e).__name__}: {e}"}
    finally:
        if g is not None:
            g.close()


def cmd_refs(a):
    os.makedirs(a.out, exist_ok=True)
    train = list_games("train")
    dev = list_games("valid_seen")
    rng = random.Random(SEED)
    order = train[:]
    rng.shuffle(order)
    splits = {"train_gen": order[:N_GEN], "train_rep": order[N_GEN:N_GEN + N_REP], "dev": dev}
    a.splits = a.splits.split(",")
    if "test" in a.splits:
        splits["test"] = list_games("valid_unseen")
    splits = {k: v for k, v in splits.items() if k in a.splits}
    print({k: len(v) for k, v in splits.items()}, flush=True)
    for name, games in splits.items():
        # incremental + resumable: every finished game is appended at once
        part = os.path.join(a.out, f"refs_{name}.all.jsonl")
        done = {}
        if os.path.exists(part):
            for l in open(part):
                r = json.loads(l)
                if "error" not in r:          # retry transient failures
                    done[r["gamefile"]] = r
        todo = [g for g in games if g not in done]
        print(f"{name}: {len(done)} cached, {len(todo)} to build", flush=True)
        with open(part, "a") as fp, Pool(a.workers, maxtasksperchild=10) as pool:
            for i, r in enumerate(pool.imap_unordered(build_ref, todo, chunksize=1)):
                fp.write(json.dumps(r) + "\n"); fp.flush()
                done[r["gamefile"]] = r
                if (i + 1) % 200 == 0:
                    print(f"  {name}: {i + 1}/{len(todo)}", flush=True)
        if True:
            rows = [done[g] for g in games]
            ok = [r for r in rows if r.get("won")]
            with open(os.path.join(a.out, f"refs_{name}.jsonl"), "w") as f:
                for r in ok:
                    f.write(json.dumps(r) + "\n")
            steps = [r["n_steps"] for r in ok]
            print(f"{name}: {len(ok)}/{len(rows)} verified; leaf steps mean="
                  f"{sum(steps)/max(1,len(steps)):.2f} max={max(steps or [0])}; "
                  f"errors={sum(1 for r in rows if 'error' in r)}", flush=True)


# ---------------------------------------------------------------------------
# perturbations (structured, possibly multi-step)
# ---------------------------------------------------------------------------

def _sub(text: str, old: str, new: str) -> str:
    return re.sub(rf"\b{re.escape(old)}\b", new, text)


def op_recep(p, rng, ref):
    """Change a receptacle; with prob 0.7 propagate within the subgoal
    (causal chain: goto R'; take X from R'; ...)."""
    cands = [(i, j) for i, j, s in P.flat(p) if s["action"] == "goto"]
    if not cands:
        return False
    i, j = rng.choice(cands)
    R = p["subgoals"][i]["steps"][j]["args"]
    pool = [r for r in ref["receptacles"] if r != R]
    if not pool:
        return False
    R2 = rng.choice(pool)
    chain = rng.random() < 0.7
    for jj, s in enumerate(p["subgoals"][i]["steps"]):
        if jj == j or (chain and jj > j and re.search(rf"\b{re.escape(R)}\b", s["args"])):
            s["args"] = _sub(s["args"], R, R2)
            s["obs"] = _sub(s["obs"], R, R2)
    return True


def op_object(p, rng, ref):
    """Change an object (other instance or another seen object); with prob
    0.7 propagate to every later mention (consistent-but-wrong chain)."""
    cands = [(i, j, s) for i, j, s in P.flat(p) if s["action"] == "take"]
    if not cands:
        return False
    i, j, s = rng.choice(cands)
    m = re.match(r"(.+?) from ", s["args"])
    if not m:
        return False
    O = m.group(1)
    name, _, num = O.rpartition(" ")
    pool = [o for o in ref.get("objects", []) if o != O]
    if rng.random() < 0.5 or not pool:
        O2 = f"{name} {int(num) + rng.choice([1, 2])}" if num.isdigit() else None
    else:
        O2 = rng.choice(pool)
    if not O2 or O2 == O:
        return False
    chain = rng.random() < 0.7
    started = False
    for ii, jj, st in P.flat(p):
        if (ii, jj) == (i, j):
            started = True
        if started and ((ii, jj) == (i, j) or chain):
            if re.search(rf"\b{re.escape(O)}\b", st["args"]):
                st["args"] = _sub(st["args"], O, O2)
                st["obs"] = _sub(st["obs"], O, O2)
    return True


def op_drop(p, rng, ref):
    """Drop a prerequisite step (open / heat / cool / clean / a goto)."""
    cands = [(i, j) for i, j, s in P.flat(p)
             if s["action"] in ("open", "heat", "cool", "clean", "goto", "use")
             and len(p["subgoals"][i]["steps"]) > 1]
    if not cands:
        return False
    i, j = rng.choice(cands)
    del p["subgoals"][i]["steps"][j]
    return True


def op_swap(p, rng, ref):
    """Swap two adjacent steps of a subgoal (ordering error)."""
    cands = [(i, j) for i, sg in enumerate(p["subgoals"]) for j in range(len(sg["steps"]) - 1)]
    if not cands:
        return False
    i, j = rng.choice(cands)
    st = p["subgoals"][i]["steps"]
    st[j], st[j + 1] = st[j + 1], st[j]
    return True


def op_verb(p, rng, ref):
    """Wrong processing verb (heat / cool / clean confusion)."""
    cands = [(i, j, s) for i, j, s in P.flat(p) if s["action"] in ("heat", "cool", "clean")]
    if not cands:
        return False
    i, j, s = rng.choice(cands)
    v2 = rng.choice([v for v in ("heat", "cool", "clean") if v != s["action"]])
    s["obs"] = _sub(s["obs"], s["action"], v2)
    s["action"] = v2
    return True


OPS = [(op_recep, 3), (op_object, 3), (op_drop, 2), (op_swap, 1), (op_verb, 1)]


def align_labels(bad: Dict, ref: Dict) -> Tuple[List[str], List[int], bool]:
    """Edited steps of ``bad`` w.r.t. ``ref`` (same subgoal count).
    Returns (step ids K, subgoal indices, one_to_one) where one_to_one means
    every subgoal kept its step count (pure substitutions)."""
    K, regions, one = [], [], True
    for i, (sb, sr) in enumerate(zip(bad["subgoals"], ref["subgoals"])):
        a = [(s["action"], s["args"]) for s in sb["steps"]]
        b = [(s["action"], s["args"]) for s in sr["steps"]]
        if a == b:
            continue
        regions.append(i)
        one = one and len(a) == len(b)
        sm = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            if i2 > i1:
                K += [P.step_id(i, k) for k in range(i1, i2)]
            else:  # pure insertion needed: blame the step now at the gap
                k = min(i1, len(a) - 1)
                K.append(P.step_id(i, k))
    seen = set()
    K = [k for k in K if not (k in seen or seen.add(k))]
    return K, regions, one


def snap(cmd: str, admissible: List[str]) -> str:
    """Executor._ground_action (snap_to_admissible=True)."""
    if not admissible or cmd in admissible:
        return cmd
    verb = cmd.split(" ")[0]
    if verb == "go":
        verb = "go to"
    same = [c for c in admissible if c.startswith(verb + " ")]
    best = difflib.get_close_matches(cmd, same, n=1, cutoff=0.85) if same else []
    return best[0] if best else cmd


def replay(gamefile: str, plan: Dict, prior=None) -> Tuple[List[Dict], bool]:
    """Execute a plan's leaves verbatim (canonicalised, snapped to admissible
    commands).  Non-ALFWorld envs: ``gamefile`` is the task id; ``prior`` = the
    failed attempt's executed commands (used by no-rollback envs)."""
    from ..envs import is_alfworld
    if not is_alfworld():
        from .me_data import replay_task
        return replay_task(gamefile, plan, prior)
    with private_tmp():
        return _replay(gamefile, plan)


def _replay(gamefile: str, plan: Dict) -> Tuple[List[Dict], bool]:
    g = Game(gamefile, expert=False)
    try:
        g.reset()
        hist, won = [], False
        for i, j, s in P.flat(plan):
            cmd = snap(leaf_to_cmd(s["action"], s["args"]), g.admissible)
            o, won = g.step(cmd)
            hist.append({"step_id": P.step_id(i, j), "action": cmd,
                         "expected_obs": s["obs"], "actual_obs": o})
            if won:
                break
        return hist, won
    finally:
        g.close()


def make_synth(args) -> Optional[Dict]:
    ref, seed = args
    rng = random.Random(seed)
    for attempt in range(8):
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
            # keep the reference THINK (outside every region)
            p["think"] = ref["plan"]["think"]
            K, regions, one = align_labels(p, ref["plan"])
            if not K:
                continue
            hist, won = replay(ref["gamefile"], p)
            if won:
                continue  # perturbation did not break the plan
            # leakage check: a region's reference text must not appear
            # verbatim in the visible (non-region) part of the bad plan
            if _leaks(p, ref["plan"], regions):
                continue
            ff = next((h for h in hist if is_hard_failure(h["actual_obs"])), hist[-1])
            return {"task_id": ref["task_id"], "gamefile": ref["gamefile"],
                    "goal": ref["goal"], "initial_obs": ref["initial_obs"],
                    "ref_plan": ref["plan"], "bad_plan": p, "history": hist,
                    "labels": K, "regions": regions, "one_to_one": one,
                    "n_errors": len(ops_done), "ops": ops_done,
                    "first_fail": {"step_id": ff["step_id"], "expected": ff["expected_obs"],
                                   "observed": ff["actual_obs"],
                                   "hard": is_hard_failure(ff["actual_obs"])},
                    "source": "synthetic"}
        except Exception:
            traceback.print_exc()
    return None


def cmd_synth(a):
    for name, per in (("train_rep", a.per_task), ("dev", 1)):
        refs = [json.loads(l) for l in open(os.path.join(a.out, f"refs_{name}.jsonl"))]
        jobs = [(r, SEED * 1000 + n * 17 + rep) for n, r in enumerate(refs) for rep in range(per)]
        with Pool(a.workers, maxtasksperchild=10) as pool:
            rows = [r for r in pool.map(make_synth, jobs, chunksize=1) if r]
        with open(os.path.join(a.out, f"synth_{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        from collections import Counter
        print(f"{name}: {len(rows)}/{len(jobs)} synthetic failures; "
              f"n_errors={dict(Counter(r['n_errors'] for r in rows))}; "
              f"|K|={dict(Counter(len(r['labels']) for r in rows))}; "
              f"regions={dict(Counter(len(r['regions']) for r in rows))}; "
              f"one_to_one={sum(r['one_to_one'] for r in rows)}; "
              f"hard_fail={sum(r['first_fail']['hard'] for r in rows)}", flush=True)


def _leaks(bad: Dict, ref: Dict, regions: List[int]) -> bool:
    vis = "\n".join(P.render_subgoal(bad, i) for i in range(len(bad["subgoals"]))
                    if i not in regions)
    return any(P.render_subgoal(ref, i) in vis for i in regions)


def migrate_synth(r: Dict) -> Optional[Dict]:
    """Re-render a synthetic failure in the current text format.  Commands
    (and hence the replayed history, labels and regions) are unchanged; only
    EXPECTED_OBS / intents are regenerated and the leakage check re-run."""
    q = copy.deepcopy(r)
    q["ref_plan"] = P.normalize_plan(r["ref_plan"])
    bad = P.refresh_text_fields(r["bad_plan"])
    bad["think"] = q["ref_plan"]["think"]
    q["bad_plan"] = bad
    exp = {P.step_id(i, j): s["obs"] for i, j, s in P.flat(bad)}
    for h in q["history"]:
        h["expected_obs"] = exp.get(h["step_id"], h["expected_obs"])
    q["first_fail"]["expected"] = exp.get(q["first_fail"]["step_id"], q["first_fail"]["expected"])
    if _leaks(bad, q["ref_plan"], q["regions"]):
        return None
    return q


def cmd_migrate(a):
    """--src OLD_DATA_DIR --out NEW_DATA_DIR: refs_* and synth_* only."""
    import glob
    os.makedirs(a.out, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(a.src, "refs_*.jsonl"))):
        n = 0
        with open(os.path.join(a.out, os.path.basename(p)), "w") as f:
            for l in open(p):
                r = json.loads(l)
                if r.get("plan"):
                    r["plan"] = P.normalize_plan(r["plan"])
                f.write(json.dumps(r) + "\n"); n += 1
        print(f"{os.path.basename(p)}: {n}", flush=True)
    for p in sorted(glob.glob(os.path.join(a.src, "synth_*.jsonl"))):
        rows = [json.loads(l) for l in open(p)]
        out = [q for q in map(migrate_synth, rows) if q]
        with open(os.path.join(a.out, os.path.basename(p)), "w") as f:
            for q in out:
                f.write(json.dumps(q) + "\n")
        print(f"{os.path.basename(p)}: {len(out)}/{len(rows)} kept (leakage check)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["refs", "synth", "migrate"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", help="migrate: legacy data dir")
    ap.add_argument("--splits", default="train_gen,train_rep,dev",
                    help="refs: comma list of train_gen,train_rep,dev,test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--per_task", type=int, default=1)
    a = ap.parse_args()
    {"refs": cmd_refs, "synth": cmd_synth, "migrate": cmd_migrate}[a.cmd](a)


if __name__ == "__main__":
    main()
