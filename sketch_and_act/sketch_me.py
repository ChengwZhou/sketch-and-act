"""Plans with holes for non-ALFWorld environments (SA_ENV=scienceworld | babyai).

Hindsight rule (the env-independent form of holes.py): an argument entity is
a hole iff it is not observable at planning time, i.e. its name occurs in
neither the goal nor the initial observation.  For the k-th such entity
  [Ok]  the entity itself (all its later mentions);
  [Lk]  the navigation the privileged expert used to reach it: the run of
        navigation leaves (env NAV_HOLE) right before its first use is
        collapsed into one search step  "explore [Lk]".
At execution time an "explore [Lk]" step is a SEARCH: the planner infills
[Lk] with the next navigation command (given the execution evidence), the
agent executes it, and after every informative observation [Ok] is infilled
(FILL); the fill is accepted iff the value is grounded in the latest
observation.  Then [Lk] is bound to the navigation actually executed
("cmd; cmd; ...") so the filled plan stays executable (a bound explore step
replays its commands, e.g. after the env reset of a repair round).  Steps
without unbound holes are executed by the usual (Qwen) executor.

Repair (KEEP/FIX tag + span) of the filled plan as in sketch.SketchAgent.
"""
from __future__ import annotations

import copy
import logging
import os
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

from .envs import spec
from .sketch import HOLE, infill_holes, use_role, _progress
from .sft import plans as P

logger = logging.getLogger(__name__)

EXPLORE = "explore"
SEP = "; "


def path_text(cmds) -> str:
    return SEP.join(cmds)


def path_cmds(args: str) -> List[str]:
    return [c.strip() for c in args.split(SEP.strip()) if c.strip()]


# ---------------------------------------------------------------------------
# hindsight holes
# ---------------------------------------------------------------------------

def hole_plan_me(plan: Dict, goal: str, initial_obs: str) -> Tuple[Dict, Dict]:
    q, binds, _ = hole_scan(plan, goal, initial_obs)
    return q, binds


def hole_scan(plan: Dict, goal: str, initial_obs: str) -> Tuple[Dict, Dict, List[Dict]]:
    """(holed plan dict, binds): binds[[Ok]] = entity, binds[[Lk]] = list of
    (command, observation) of the collapsed navigation run (possibly empty:
    the entity was already in view, no search step)."""
    S = spec()
    known = S.known_text(goal, initial_obs).lower()
    p = copy.deepcopy(plan)
    flat = [(i, s) for i, sg in enumerate(p["subgoals"]) for s in sg["steps"]]
    holed: Dict[str, int] = {}
    binds: Dict[str, object] = {}
    out: List[Tuple[int, Dict]] = []          # (subgoal index, step) of the holed plan
    run: List[Tuple[int, Dict]] = []          # pending navigation leaves
    run_idx: List[int] = []
    trace: List[Dict] = []
    k = 0
    alias = getattr(S, "HOLE_ALIAS", False)
    prev_ents: set = set()                    # entities of earlier steps (holes or known)
    for fi, (i, s) in enumerate(flat):
        if s["action"] in S.NAV_HOLE:
            run.append((i, s))
            run_idx.append(fi)
            continue
        prior = " ".join(x.get("raw_obs", "") for _, x in flat[:fi])
        new = [e for e in S.entities(s["action"], s["args"])
               if S.ent_name(e) not in known and e not in holed
               and not (alias and _derived(e, set(holed) | prev_ents))   # renamed: "egg [O1] egg"
               and (not hasattr(S, "hole_ok") or S.hole_ok(e, prior))]   # BFCL: only values a result returned
        prev_ents.update(S.entities(s["action"], s["args"]))
        if new:
            for e in new:
                k += 1
                holed[e] = k
                binds[f"[O{k}]"] = e
            k0 = holed[new[0]]
            binds[f"[L{k0}]"] = [(P.leaf_to_cmd(x["action"], x["args"]), x.get("raw_obs", "")) for _, x in run]
            trace.append({"k": k0, "ks": [holed[e] for e in new], "run": list(run_idx), "use": fi})
            if run:
                out.append((run[0][0], {"action": EXPLORE, "args": f"[L{k0}]", "obs": "",
                                        "raw_obs": run[-1][1].get("raw_obs", ""),
                                        "nav": [P.leaf_to_cmd(x["action"], x["args"]) for _, x in run]}))
            run, run_idx = [], []
        else:
            out += run
            run, run_idx = [], []
        out.append((i, s))
    out += run
    for _, s in out:                            # later mentions -> placeholders
        if s["action"] == EXPLORE:
            continue
        for e, kk in sorted(holed.items(), key=lambda x: -len(x[0])):
            s["args"] = re.sub(rf"(?<![\w-]){re.escape(e)}(?![\w-])", f"[O{kk}]", s["args"])
    sgs: List[Dict] = []
    last = None
    for i, s in out:
        if i != last:
            sgs.append({"intent": "", "steps": []})
            last = i
        sgs[-1]["steps"].append(s)
    q = {"goal": p["goal"], "think": p.get("think", ""), "subgoals": sgs}
    think = q["think"]
    q = P.refresh_text_fields(q)
    q["think"] = think
    return q, binds, trace


def late_sketch_me(text: str, goal: str, initial_obs: str) -> Optional[str]:
    """PP_LATE analysis: abstract a complete (guessed) plan into a plan sketch
    with the hindsight rule the sketch targets are built with (hole_scan):
    entities named by neither the goal nor the initial observation become
    [Ok], the navigation run before their first use becomes "explore [Lk]".
    No observation is used.  None if the plan does not parse."""
    from .plan_parser import parse_plan
    from .sft.collect_real import plan_dict
    sp = parse_plan(text)
    if sp is None:
        return None
    q, _, _ = hole_scan(plan_dict(sp, goal), goal, initial_obs)
    return P.render(q)


def _derived(e: str, holed) -> bool:
    """e names an earlier hole's value as a whole phrase (a renamed object)."""
    return any(re.search(rf"(?<![\w-]){re.escape(h)}(?![\w-])", e) for h in holed)


def bind(text: str, binds: Dict[str, str]) -> str:
    for ph, v in binds.items():
        text = text.replace(ph, v)
    return text


def hole_entity(text: str, k: int) -> bool:
    return f"[O{k}]" in text


def resketch(text: str, before: str, evidence: str, goal: str, initial_obs: str) -> Tuple[str, Dict]:
    """Turn a repaired plan back into a plan sketch (envs with REPAIR_DEFER).

    A repair may only commit to what the agent has observed: every entity that
    occurs neither in the known text nor in the evidence of the runs so far
    becomes a fresh [Ok] behind an explore step, and an explore step whose
    navigation the agent never executed (not one of ``before``'s bound
    explore steps) becomes a fresh [Lk] tied to the entity of the next step.
    Execution then searches and binds them like any other plan variable."""
    from .plan_parser import parse_plan
    from .sft.collect_real import plan_dict
    S = spec()
    sp = parse_plan(text)
    if sp is None:
        return text, {}
    p = plan_dict(sp, goal)
    spb = parse_plan(before)
    norm_p = lambda a: SEP.join(path_cmds(a))                         # noqa: E731
    paths = {norm_p(x.args) for x in spb.all_steps() if x.action == EXPLORE} if spb is not None else set()
    known = f"{S.known_text(goal, initial_obs)} {evidence}"
    reach: Dict[str, str] = {}                    # entity -> navigation the agent executed to reach it
    if spb is not None:
        last = None
        for x in spb.all_steps():
            if x.action == EXPLORE:
                last = x.args.strip()
                continue
            for e in S.entities(x.action, x.args):
                reach.setdefault(e, last or "")
            last = None
    k = max([int(m.group(2)) for m in HOLE.finditer(text + before)] + [0])
    stats = {"nav_deferred": 0, "nav_restored": 0, "ent_deferred": 0, "ent_relinked": 0, "nav_reinserted": 0}
    ent_k: Dict[str, int] = {}
    handled: set = set()
    pend = None                                   # (k, step, original args) of a deferred explore step
    for sg in p["subgoals"]:
        steps = []
        for s in sg["steps"]:
            if s["action"] == EXPLORE:
                if pend:                          # two explores in a row: keep the first as it was
                    pend[1]["args"] = pend[2]; stats["nav_deferred"] -= 1; pend = None
                a = s["args"].strip()
                if a and not HOLE.search(a) and norm_p(a) not in paths:
                    k += 1
                    pend = (k, s, s["args"])
                    s["args"] = f"[L{k}]"
                    stats["nav_deferred"] += 1
                steps.append(s)
                continue
            ents = [e for e in S.entities(s["action"], s["args"])
                    if not HOLE.search(e) and e not in ent_k and e not in handled]
            for e in ents:
                handled.add(e)
                if pend:
                    ent_k[e] = pend[0]; pend = None; stats["ent_relinked"] += 1
                elif not S.grounded(e, known) and S.ent_name(e) not in known.lower():
                    k += 1
                    ent_k[e] = k
                    stats["ent_deferred"] += 1
                    if not (steps and steps[-1]["action"] == EXPLORE):
                        steps.append({"action": EXPLORE, "args": f"[L{k}]", "obs": S.expected_obs(EXPLORE, "")})
                elif reach.get(e) and not (steps and steps[-1]["action"] == EXPLORE) \
                        and not any(x["action"] == EXPLORE and norm_p(x["args"]) == norm_p(reach[e])
                                    for g in p["subgoals"] for x in g["steps"]):
                    # observed, but only after navigation the repair dropped: re-insert the agent's own route
                    steps.append({"action": EXPLORE, "args": reach[e], "obs": S.expected_obs(EXPLORE, "")})
                    stats["nav_reinserted"] += 1
            if pend:                              # no entity to tie the navigation to: keep it
                pend[1]["args"] = pend[2]; stats["nav_deferred"] -= 1; stats["nav_restored"] += 1; pend = None
            steps.append(s)
        sg["steps"] = steps
    if pend:
        pend[1]["args"] = pend[2]; stats["nav_deferred"] -= 1; stats["nav_restored"] += 1
    for e, kk in sorted(ent_k.items(), key=lambda x: -len(x[0])):
        pat = re.compile(rf"(?<![\w-]){re.escape(e)}(?![\w-])")
        for sg in p["subgoals"]:
            sg["intent"] = pat.sub(f"[O{kk}]", sg["intent"])
            for s in sg["steps"]:
                if s["action"] != EXPLORE:
                    s["args"] = pat.sub(f"[O{kk}]", s["args"])
                s["obs"] = pat.sub(f"[O{kk}]", s["obs"])
    if not any(stats.values()):
        return text, stats
    return P.render(p), stats


# ---------------------------------------------------------------------------
# agent
# ---------------------------------------------------------------------------

class SketchAgentME:
    """Generate a holed plan; search (explore) and fill during execution."""

    def __init__(self, planner, executor, max_steps: int = 30, repair_rounds: int = 0,
                 max_search: int = None):
        self.planner, self.ex, self.max_steps = planner, executor, max_steps
        self.repair_rounds = repair_rounds
        self.max_search = max_search or max_steps

    def run(self, env, goal: str, initial_obs: str, actions: str, task_id: str = "",
            start_text: str = None, prior: List[Dict] = None) -> Dict:
        """``start_text``: execute this plan (sketch) instead of generating one;
        ``prior``: execution history of earlier runs of the task (evidence only,
        the env is at its initial state) -- used to replay repaired plans."""
        from .plan_parser import parse_plan
        from .sft.build_data import is_hard_failure
        from .sketch import evidence_block
        S = spec()
        t0 = time.time()
        if start_text is None:
            use_role(self.planner, "gen")
            raw = self.planner.generate_plan(goal, initial_obs, actions)
        else:
            raw = start_text
        if hasattr(S, "fix_plan"):
            raw = S.fix_plan(raw)
        t_gen = time.time() - t0
        text = raw
        late = None
        if os.environ.get("PP_LATE") and start_text is None:   # gen adapter = guessing planner
            late = late_sketch_me(raw, goal, initial_obs)
            text = late or raw
        history: List[Dict] = [dict(h, hard_failure=is_hard_failure(h.get("actual_obs", ""))) for h in prior or []]
        stats = {"search_infills": 0, "fill_infills": 0, "fill_rejects": 0, "search_fallbacks": 0,
                 "holes": len({m.group(0) for m in HOLE.finditer(text)}), "infill_time": 0.0}
        if os.environ.get("PP_LATE"):
            stats.update(late_sketch=late, late_parsed=late is not None)
        loc_of = getattr(S, "location", None)       # search memory keyed by room (else by observation)
        loc0 = (loc_of("", initial_obs) if loc_of else None) or "start"
        pose_of = getattr(S, "pose_next", None)       # dead-reckoned pose keys the search memory
        pose0 = pose_of(None, "", "") if pose_of else None
        st = {"n": 0, "done": False, "won": False, "obs": initial_obs, "loc": loc0, "pose": pose0}
        visited = {loc0}
        heads: Dict[tuple, set] = {}                  # (room, x, y) -> headings seen there
        doors_done: set = set()
        run_start = [len(history)]                    # history index where the current run began
        binds: Dict[str, str] = {}

        def adm():
            return list(getattr(env, "admissible_commands", None) or [])

        def do(cmd, step_id, kind):
            cmd = self.ex._ground_action(cmd, adm())
            try:
                obs, reward, done, _ = env.step(cmd)
            except Exception as e:  # noqa: BLE001
                obs, reward, done = str(e), 0.0, False
            st["n"] += 1
            st["obs"] = obs
            if loc_of:
                l = loc_of(cmd, obs)
                if hasattr(S, "doors") and not is_hard_failure(obs):
                    for r in S.doors(obs):
                        graph.setdefault(l or st["loc"], set()).add(r)
                        graph.setdefault(r, set()).add(l or st["loc"])
                if l:
                    if l != st["loc"]:
                        st["room_start"] = len(history)      # observations of the current room start here
                    st["loc"] = l
                    visited.add(l)
            if pose_of:
                st["pose"] = pose_of(st["pose"], cmd, obs)
                heads.setdefault(st["pose"][:3], set()).add(st["pose"][3])
                if "go through" in cmd and not is_hard_failure(obs):
                    doors_done.add(cmd)
            st["done"] = st["done"] or bool(done)
            st["won"] = st["won"] or bool(getattr(env, "won", False))
            history.append({"step_id": step_id, "action": cmd, "actual_obs": obs, "kind": kind,
                            "hard_failure": is_hard_failure(obs)})
            return obs

        def ctx():
            # evidence in the training format (holes.evidence_block with the env's limits)
            return {"goal": goal, "initial_obs": initial_obs, "actions": actions,
                    "evidence": evidence_block(history)}

        def try_fill(k: int, path: Sequence[str] = ()) -> bool:
            """Infill [Ok]; accept iff grounded in the latest observation (or,
            before any action, the initial one).  On success [Lk] is bound to
            the navigation executed by this search."""
            nonlocal text
            t1 = time.time()
            use_role(self.planner, "fill")
            v = (infill_holes(self.planner, text, [f"[O{k}]"], ctx()).get(f"[O{k}]") or [""])[0]
            stats["fill_infills"] += 1
            stats["infill_time"] += time.time() - t1
            recent = st["obs"] if history else initial_obs
            if getattr(S, "FILL_FROM_ALL", False):    # BFCL: any earlier result of this run
                src = S.fill_source(initial_obs) if hasattr(S, "fill_source") else initial_obs
                recent = " ".join([src] + [h["actual_obs"] for h in history[run_start[0]:]])
            if v and hasattr(S, "expand") and S.grounded(v, recent):
                v = S.expand(v, recent)
            if not v or not S.grounded(v, recent) or (hasattr(S, "fill_ok") and
                                                      not S.fill_ok(v, text, k, goal, pose=st["pose"], obs=recent)):
                stats["fill_rejects"] += 1
                return False
            binds[f"[O{k}]"] = v
            if f"[L{k}]" in text:
                binds[f"[L{k}]"] = path_text(path)
            text = text.replace(f"[O{k}]", v).replace(f"[L{k}]", path_text(path))
            return True

        def search(k: int, sid: str, want: str = None) -> bool:
            """Search for variable k (bind it), or, with ``want``, until the
            concrete entity ``want`` is in view (locate on demand)."""
            tried: Dict[object, set] = {}
            path: List[str] = []
            st["last_path"] = path
            n0 = st["n"]
            seen = lambda: bool(want) and S.ent_name(want) in (st["obs"] or "").lower()   # noqa: E731
            if (seen() if want else try_fill(k, path)):
                return True
            cap = getattr(S, "LOCATE_MAX", self.max_search) if want else self.max_search
            while st["n"] < self.max_steps and not st["done"] and st["n"] - n0 < cap:
                t1 = time.time()
                use_role(self.planner, "search")
                cand = ""
                if k and f"[L{k}]" in text:
                    cand = (infill_holes(self.planner, text, [f"[L{k}]"], ctx(),
                                         only_first=f"[L{k}]").get(f"[L{k}]") or [""])[0]
                stats["search_infills"] += 1
                stats["infill_time"] += time.time() - t1
                a = adm()
                key = st["pose"] if pose_of else (st["loc"] if loc_of else st["obs"])
                cmd = S.ground(cand, a) if cand else ""
                nav = [c for c in a if S.cmd_to_leaf(c)[0] in S.NAV_HOLE]
                if hasattr(S, "search_extra"):
                    nav += [c for c in S.search_extra(a) if c not in nav]
                if not cmd or (a and cmd not in a) or cmd in tried.get(key, set()):
                    stats["search_fallbacks"] += 1
                    rest = [c for c in nav if c not in tried.get(key, set())]
                    tgt = getattr(S, "nav_target", None)
                    if tgt:                    # look in the room first, then unvisited rooms
                        rest.sort(key=lambda c: 0 if not tgt(c) else
                                  (2 if tgt(c) in visited else (0.5 if tgt(c) in goal.lower() else 1)))
                    if hasattr(S, "search_rank") and pose_of:
                        r0 = st["pose"][0]
                        scanned = any(len(hs) >= 4 for kk, hs in heads.items() if kk[0] == r0) or \
                            (st["pose"][:3] == pose0[:3] and len(heads.get(pose0[:3], set()) | {pose0[3]}) >= 4)
                        rest.sort(key=lambda c: S.search_rank(c, scanned, doors_done))
                    if not rest:
                        return False
                    cmd = rest[0]
                tried.setdefault(key, set()).add(cmd)
                prev = st["obs"]
                obs = do(cmd, sid, "search")
                if not is_hard_failure(obs):
                    path.append(history[-1]["action"])
                if obs != prev and not is_hard_failure(obs) and (seen() if want else try_fill(k, path)):
                    return True
            return False

        explored: Dict[str, bool] = {}
        located: set = set()
        graph: Dict[str, set] = {}                    # room adjacency seen so far (doors in observations)

        def route(dst: str) -> List[str]:
            """Shortest known room path from the current room to dst (excluding the start)."""
            src = st["loc"]
            prev, frontier = {src: None}, [src]
            while frontier:
                nxt = []
                for u in frontier:
                    for v in graph.get(u, ()):
                        if v not in prev:
                            prev[v] = u; nxt.append(v)
                frontier = nxt
            if dst not in prev or dst == src:
                return []
            path, u = [], dst
            while u != src:
                path.append(u); u = prev[u]
            return path[::-1]

        def execute():
            i = 0
            while not st["done"] and st["n"] < self.max_steps:
                sp = parse_plan(text)
                if sp is None:
                    break
                steps = sp.all_steps()
                if i >= len(steps):
                    break
                s = steps[i]
                m = HOLE.search(f"{s.action} {s.args}")
                if m:
                    k = int(m.group(2))
                    if f"[O{k}]" not in text:          # search step without its entity hole
                        want = next((e for x in steps[i + 1:] if x.action != EXPLORE
                                     for e in S.entities(x.action, x.args) if not HOLE.search(e)), None) \
                            if getattr(S, "LOCATE_ON_DEMAND", False) else None
                        if want:                       # the entity is known (e.g. named in the goal): find it
                            search(k, s.step_id, want=want)
                            explored[s.step_id] = True
                            _set_text(text.replace(f"[L{k}]", path_text(st.get("last_path") or [])))
                        else:
                            _set_text(text.replace(f"[L{k}]", ""))
                        continue
                    found = search(k, s.step_id) if s.action == EXPLORE else (try_fill(k) or search(k, s.step_id))
                    if s.action == EXPLORE:
                        explored[s.step_id] = True     # its navigation was just executed
                    if not found:
                        break                          # never found: give up
                    continue                           # re-parse, same index
                if s.action == EXPLORE:                # bound search step: replay its navigation
                    if not explored.get(s.step_id):
                        for c in path_cmds(s.args):
                            if st["done"] or st["n"] >= self.max_steps:
                                break
                            do(c, s.step_id, "plan")
                    explored.pop(s.step_id, None)
                    i += 1
                    continue
                conv = lambda: self.ex._convert_action(                          # noqa: E731
                    s, st["obs"], goal=goal, plan_text=text, action_grammar=self.ex.env_grammar,
                    history_dicts=[{"step_id": h["step_id"], "action": h["action"], "expected_obs": "",
                                    "actual_obs": h["actual_obs"], "success": not h["hard_failure"]}
                                   for h in history])
                raw_a = conv()
                if hasattr(S, "snap_cmd"):
                    raw_a = S.snap_cmd(raw_a, initial_obs)
                if hasattr(S, "focus_ok") and not S.focus_ok(raw_a, goal, [v for kk, v in binds.items()
                                                                          if kk.startswith("[O")]):
                    stats["focus_skips"] = stats.get("focus_skips", 0) + 1
                    i += 1
                    continue
                lod = getattr(S, "LOCATE_ON_DEMAND", False)
                if lod == "post":
                    obs = do(raw_a, s.step_id, "plan")
                    tgt = S.nav_target(raw_a) if hasattr(S, "nav_target") else None
                    if tgt and is_hard_failure(obs) and not st["done"]:
                        for hop in route(tgt)[:-1]:    # go via the known intermediate rooms, then retry
                            if st["done"] or st["n"] >= self.max_steps:
                                break
                            do(f"go to {hop}", s.step_id, "plan")
                        if route(tgt) == [tgt]:
                            do(raw_a, s.step_id, "plan")
                        i += 1
                        continue
                    # locate only an object that is not in this room (as far as seen here), once per run
                    here = " ".join(h["actual_obs"] for h in history[st.get("room_start", 0):]).lower()
                    miss = [e for e in S.entities(s.action, s.args)
                            if S.ent_name(e) not in here and e not in located]
                    if is_hard_failure(obs) and miss and not st["done"]:
                        located.add(miss[0])
                        if search(0, s.step_id, want=miss[0]):
                            do(conv(), s.step_id, "plan")
                    i += 1
                    continue
                if lod and adm() and raw_a not in adm():
                    # the step names an entity that is not in view (e.g. after a reset, or
                    # after a pickup turned the agent): locate it first, then convert again
                    miss = [e for e in S.entities(s.action, s.args)
                            if S.ent_name(e) not in (st["obs"] or "").lower()]
                    if miss and search(0, s.step_id, want=miss[0]):
                        raw_a = conv()
                do(raw_a, s.step_id, "plan")
                i += 1

        def _set_text(t):
            nonlocal text
            text = t

        t1 = time.time()
        n_prior = len(history)
        execute()
        init_cost = {"env_steps": len(history) - n_prior, "t_exec": round(time.time() - t1, 3),
                     "progress": _progress(env, st)}
        runs = [list(history[n_prior:])] if not n_prior else [list(history[:n_prior]), list(history[n_prior:])]
        rounds: List[Dict] = []
        t_rep = 0.0
        can_repair = self.repair_rounds > 0 and {"tag", "span"} <= set(getattr(self.planner, "_roles", ()))
        for r in range(self.repair_rounds if can_repair else 0):
            if st["won"] or HOLE.search(text):
                break
            sp = parse_plan(text)
            plan_recs = [h for h in runs[-1] if h["kind"] == "plan"] or runs[-1]
            if sp is None or not plan_recs:
                break
            from .revise import edit_repair, tag_probs
            from .failure_detector import fix_step_ids
            from .evidence import repair_evidence  # optional diagnostic
            ff = next((h for h in plan_recs if h["hard_failure"]), plan_recs[-1])
            step = sp.get_step(ff["step_id"])
            canon = sp.to_text()
            ectx = {"expected": step.expected_obs if step else "", "observed": ff["actual_obs"],
                    "evidence": repair_evidence(runs, initial_obs), "initial_obs": initial_obs}
            t1 = time.time()
            use_role(self.planner, "tag")
            ptok, p = tag_probs(self.planner, canon, ectx)
            t_tag = time.time() - t1
            use_role(self.planner, "span")
            res = edit_repair(self.planner, canon, ectx, threshold=float(os.environ.get("SA_REVISE_THRESHOLD", "0.5")),
                              ptok=ptok, p_fix=p)
            t_rep += time.time() - t1
            sp_canon = parse_plan(canon)
            rounds.append({"round": r + 1, "failed_step": ff["step_id"], "observed": ff["actual_obs"],
                           "expected": ectx["expected"],
                           "step_id": fix_step_ids(self.planner.tokenizer, ptok, canon, sp_canon, res["spans"])
                           if sp_canon is not None else "",
                           "token_spans": [list(x) for x in res["spans"]],
                           "plan_before": canon, "plan_after": res["text"], "valid": res["valid"],
                           "changed": res["changed"], "n_fix": res["n_fix"], "n_tokens": res["n_tokens"],
                           "time": round(time.time() - t1, 3), "t_detect": round(t_tag, 3),
                           "t_repair": round(time.time() - t1 - t_tag, 3), "t_exec": 0.0, "env_steps": 0,
                           "success": False})
            if not res["valid"] or not res["changed"]:
                break
            text = res["text"]
            if getattr(S, "REPAIR_DEFER", False) and os.environ.get("PP_RESKETCH", "1") == "1":
                text, rs = resketch(text, canon, " ".join(h["actual_obs"] for h in history), goal, initial_obs)
                rounds[-1].update(resketch=rs, plan_executed=text)
            try:
                (getattr(env, "reset_same", None) or env.reset)()
            except Exception as e:  # noqa: BLE001
                logger.warning("[holes_me] [%s] env reset for repair failed: %s", task_id, e)
            st.update(obs=initial_obs, done=False, n=0, loc=loc0, pose=pose0, room_start=len(history))
            located.clear()
            heads.clear(); doors_done.clear()
            visited.clear(); visited.add(loc0)   # per-run step budget (as the pipeline)
            n0 = len(history)
            run_start[0] = n0
            t1 = time.time()
            execute()
            runs.append(history[n0:])
            rounds[-1].update(success=bool(st["won"]), t_exec=round(time.time() - t1, 3),
                              env_steps=len(history) - n0, progress=_progress(env, st))
        stats["unfilled_holes"] = len({m.group(0) for m in HOLE.finditer(text)})
        return {"task_id": task_id, "goal": goal, "success": bool(st["won"]),
                "progress_rate": _progress(env, st), "steps_taken": len(history),
                "initial_plan_text": raw, "plan_text": text, "repair_attempted": bool(rounds),
                "repair_success": bool(rounds) and bool(st["won"]), "execution_history": history,
                "failure_info": {"rounds": rounds, "init_cost": init_cost,
                                 "step_id": rounds[0].get("step_id", "")} if rounds else None,
                "init_cost": init_cost,
                "latency_generate": round(t_gen, 3), "latency_execute": 0.0, "latency_repair": round(t_rep, 3),
                "latency_total": round(time.time() - t0, 3),
                "exit_reason": "success" if st["won"] else ("max_steps" if st["n"] >= self.max_steps else "plan_end"),
                "holes": stats, "binds": binds}
