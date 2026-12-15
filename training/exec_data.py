"""Training data for a Dream executor (Dream-only end-to-end agent).

    python -m sketch_and_act.sft.exec_data priors --data DIR
    python -m sketch_and_act.sft.exec_data ground --data DIR --workers 8
    python -m sketch_and_act.sft.exec_data search --data DIR --workers 8 [--split train_gen]

priors : object-type x receptacle-type counts from the raw observations of the
         train-gen reference replays (where objects are found).  Data
         statistics only; no test game is read.
ground : type 1 -- execute the planner's OWN plans (real_train_rep.*) step by
         step in the training games; per step the plan command, the full
         admissible list, the grounded command (snap to the closest admissible
         command, as in data collection) and the observation.  Steps whose
         grounded command differs from the plan command (instance numbers such
         as apple 1 -> apple 4) are the executor's grounding examples.
search : type 3 -- a partially observable expert.  The expert command list is
         followed, but every "go to R; take O from R" (and the lamp before
         "use L") is replaced by a search: receptacles of the room in order of
         P(object type | receptacle type) from the priors, opening closed ones,
         until an instance is seen; later commands use the instance found.
         Only won episodes are kept, as plans in the v2 text format plus a
         search log (candidate order, visits, where found) for building
         online-patch targets.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import traceback
from collections import Counter, defaultdict
from multiprocessing import Pool
from typing import Dict, List, Optional, Tuple

from . import plans as P
from .alfenv import Game, cmd_to_leaf, leaf_to_cmd, private_tmp
from .build_data import is_hard_failure, snap

_OBJ = re.compile(r"\ban? ([a-z]+) (\d+)")


def _type(ent: str) -> str:
    return ent.rsplit(" ", 1)[0]


def seen_objects(obs: str) -> List[str]:
    """Object instances listed in an observation ('you see a X n, ...')."""
    i = obs.find("you see")
    return [f"{t} {n}" for t, n in _OBJ.findall(obs[i:])] if i >= 0 else []


def here_recep(obs: str) -> Optional[str]:
    m = re.search(r"(?:On|In) the ([a-z]+ \d+)", obs) or re.search(r"The ([a-z]+ \d+) is", obs) \
        or re.search(r"arrive at ([a-z]+ \d+)", obs)
    return m.group(1) if m else None


# ---------------------------------------------------------------------------
# priors
# ---------------------------------------------------------------------------

def cmd_priors(a):
    counts: Dict[str, Counter] = defaultdict(Counter)
    for line in open(os.path.join(a.data, "refs_train_gen.jsonl")):
        r = json.loads(line)
        for sg in r["plan"]["subgoals"]:
            for s in sg["steps"]:
                if s["action"] not in ("goto", "open"):
                    continue
                rt = _type(s["args"].strip())
                for o in seen_objects(s.get("raw_obs", "")):
                    counts[_type(o)][rt] += 1
    out = {o: dict(c) for o, c in counts.items()}
    json.dump(out, open(os.path.join(a.data, "exec_priors.json"), "w"), indent=1)
    print(f"priors: {len(out)} object types; e.g. apple -> "
          f"{sorted(out.get('apple', {}).items(), key=lambda x: -x[1])[:5]}")


def order_receptacles(obj_type: str, receps: List[str], priors: Dict[str, Dict[str, int]]) -> List[str]:
    p = priors.get(obj_type, {})
    tot = sum(p.values()) or 1
    # stable: ties keep the order of the initial observation
    return sorted(receps, key=lambda r: -p.get(_type(r), 0) / tot)


# ---------------------------------------------------------------------------
# ground (type 1)
# ---------------------------------------------------------------------------

def ground_one(rec: Dict) -> Optional[Dict]:
    from ..plan_parser import parse_plan
    from .collect_real import plan_dict
    sp = parse_plan(rec.get("plan_text") or "")
    if sp is None or sp.num_steps() == 0:
        return None
    with private_tmp():
        g = Game(rec["gamefile"], expert=False)
        try:
            init, goal = g.reset()
            steps, won = [], False
            for st in sp.all_steps():
                plan_cmd = leaf_to_cmd(st.action, st.args)
                adm = g.admissible
                cmd = snap(plan_cmd, adm)
                obs, won = g.step(cmd)
                ok = not is_hard_failure(obs)
                steps.append({"step_id": st.step_id, "plan_cmd": plan_cmd, "admissible": adm,
                              "chosen": cmd, "valid": cmd in adm, "obs": obs, "ok": ok})
                if won or not ok:
                    break
        finally:
            g.close()
    return {"task_id": rec["task_id"], "gamefile": rec["gamefile"], "goal": goal,
            "initial_obs": init, "plan": plan_dict(sp, goal), "won": bool(won), "steps": steps}


def cmd_ground(a):
    recs = [json.loads(l) for p in sorted(glob.glob(os.path.join(a.data, "real_train_rep.[0-9]*.jsonl")))
            for l in open(p)]
    recs = [r for r in recs if r.get("plan_text") and r.get("status") in ("success", "failed")]
    refs = {json.loads(l)["task_id"]: json.loads(l) for l in open(os.path.join(a.data, "refs_train_rep.jsonl"))}
    for r in recs:
        r["gamefile"] = refs[r["task_id"]]["gamefile"]
    if a.limit:
        recs = recs[:a.limit]
    with Pool(a.workers, maxtasksperchild=20) as pool:
        rows = [r for r in pool.map(_safe(ground_one), recs, chunksize=1) if r]
    out = os.path.join(a.data, "exec_ground_train_rep.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n = sum(len(r["steps"]) for r in rows)
    ok = sum(s["ok"] for r in rows for s in r["steps"])
    diff = sum(s["ok"] and s["chosen"] != s["plan_cmd"] for r in rows for s in r["steps"])
    print(f"ground: {len(rows)} episodes ({sum(r['won'] for r in rows)} won), {n} steps, "
          f"{ok} executed ok, {diff} ok steps where grounding changed the plan command")


# ---------------------------------------------------------------------------
# search (type 3)
# ---------------------------------------------------------------------------

class Searcher:
    def __init__(self, g: Game, init: str, priors):
        self.g, self.priors = g, priors
        self.receps = [f"{t} {n}" for t, n in _OBJ.findall(init)]
        self.known: Dict[str, str] = {}          # object instance -> receptacle seen in
        self.visited: List[str] = []
        self.cmds: List[str] = []
        self.obs: List[str] = []
        self.won = False
        self.at: Optional[str] = None
        self.log: List[Dict] = []

    def do(self, cmd: str) -> str:
        cmd = snap(cmd, self.g.admissible)
        o, won = self.g.step(cmd)
        self.cmds.append(cmd)
        self.obs.append(o)
        self.won = self.won or won
        if cmd.startswith("go to "):
            self.at = cmd[6:]
            if self.at not in self.visited:
                self.visited.append(self.at)
        r = self.at
        for ent in seen_objects(o):
            self.known[ent] = r
        return o

    def acquire(self, obj_type: str, exclude: set, verb: str) -> Optional[str]:
        """Find an instance of obj_type (not in exclude); 'take' it or 'use' it."""
        def hit():
            c = [e for e, r in self.known.items() if _type(e) == obj_type and e not in exclude]
            return sorted(c, key=lambda e: int(e.split()[-1]))[0] if c else None
        order = order_receptacles(obj_type, self.receps, self.priors)
        entry = {"type": obj_type, "verb": verb, "order": order, "visits": []}
        inst = hit()
        for r in ([] if inst else order):
            if r in self.visited and r != self.at:
                continue
            o = self.do(f"go to {r}")
            entry["visits"].append(r)
            if "is closed" in o:
                self.do(f"open {r}")
            inst = hit()
            if inst:
                break
        if not inst:
            self.log.append({**entry, "found": None})
            return None
        loc = self.known[inst]
        if self.at != loc:
            self.do(f"go to {loc}")
            entry["visits"].append(loc)
        self.do(f"take {inst} from {loc}" if verb == "take" else f"use {inst}")
        self.known.pop(inst, None) if verb == "take" else None
        self.log.append({**entry, "found": inst, "at": loc})
        return inst


def search_one(args) -> Optional[Dict]:
    ref, priors = args
    cmds = P.commands(ref["plan"])
    with private_tmp():
        g = Game(ref["gamefile"], expert=False)
        try:
            init, goal = g.reset()
            s = Searcher(g, init, priors)
            sub: Dict[str, str] = {}
            taken: set = set()
            i = 0
            while i < len(cmds) and not s.won:
                c = cmds[i]
                for k, v in sub.items():
                    c = re.sub(rf"\b{re.escape(k)}\b", v, c)
                nxt = cmds[i + 1] if i + 1 < len(cmds) else ""
                skip = 2
                if nxt.startswith("open ") and i + 2 < len(cmds):
                    # "go to R; open R; take O from R": the expert knew O was inside
                    nxt, skip = cmds[i + 2], 3
                m_take = re.match(r"take (.+?) from ", nxt)
                m_use = re.match(r"use (.+)$", nxt)
                if c.startswith("go to ") and (m_take or m_use):
                    want = (m_take or m_use).group(1)
                    inst = s.acquire(_type(want), taken, "take" if m_take else "use")
                    if inst is None:
                        return None
                    if m_take:
                        taken.add(inst)
                    if inst != want:
                        sub[want] = inst
                    i += skip
                    continue
                s.do(c)
                i += 1
        except Exception:
            traceback.print_exc()
            return None
        finally:
            g.close()
    if not s.won:
        return None
    plan = P.make_plan(goal, s.cmds, s.obs)
    return {"task_id": ref["task_id"], "gamefile": ref["gamefile"], "goal": goal, "initial_obs": init,
            "plan": plan, "n_steps": len(s.cmds), "n_expert_steps": len(cmds),
            "search_log": s.log, "won": True}


def _safe(fn):
    return _Safe(fn)


class _Safe:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, x):
        try:
            return self.fn(x)
        except Exception:
            traceback.print_exc()
            return None


def cmd_search(a):
    priors = json.load(open(os.path.join(a.data, "exec_priors.json")))
    refs = [json.loads(l) for l in open(os.path.join(a.data, f"refs_{a.split}.jsonl"))]
    if a.limit:
        refs = refs[:a.limit]
    with Pool(a.workers, maxtasksperchild=20) as pool:
        rows = pool.map(_safe(search_one), [(r, priors) for r in refs], chunksize=1)
    ok = [r for r in rows if r]
    out = os.path.join(a.data, f"exec_search_{a.split}.jsonl")
    with open(out, "w") as f:
        for r in ok:
            f.write(json.dumps(r) + "\n")
    ex = [r["n_steps"] - r["n_expert_steps"] for r in ok]
    visits = [len(e["visits"]) for r in ok for e in r["search_log"]]
    print(f"search[{a.split}]: {len(ok)}/{len(refs)} won; extra steps vs omniscient expert "
          f"mean={sum(ex) / max(1, len(ex)):.2f}; receptacles visited per search "
          f"mean={sum(visits) / max(1, len(visits)):.2f} max={max(visits or [0])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["priors", "ground", "search"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="train_gen")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    {"priors": cmd_priors, "ground": cmd_ground, "search": cmd_search}[a.cmd](a)


if __name__ == "__main__":
    main()
