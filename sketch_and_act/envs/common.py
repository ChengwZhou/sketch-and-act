"""Helpers shared by the non-ALFWorld env specs."""
from __future__ import annotations

import difflib
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple


def norm(s: str) -> str:
    return " ".join((s or "").split())


def split_verb(cmd: str, verbs: Sequence[str]) -> Tuple[str, str]:
    """'pick up red ball' -> ('pick up', 'red ball'); verbs longest first."""
    c = norm(cmd).lower()
    for v in verbs:
        if c == v or c.startswith(v + " "):
            return v, c[len(v):].strip()
    verb, _, rest = c.partition(" ")
    return verb, rest


def snap(cmd: str, admissible: Optional[List[str]], verbs: Sequence[str], cutoff: float = 0.85) -> str:
    """Snap a near-miss command to an admissible one with the same verb (never
    changes the verb, so an impossible action stays impossible)."""
    if not admissible or cmd in admissible:
        return cmd
    v, _ = split_verb(cmd, verbs)
    same = [c for c in admissible if split_verb(c, verbs)[0] == v]
    if not same:
        return cmd
    best = difflib.get_close_matches(cmd, same, n=1, cutoff=cutoff)
    return best[0] if best else cmd


def group_by_nav(cmds: List[str], obs: List[str], to_leaf: Callable, exp_obs: Callable,
                 is_nav: Callable[[str], bool], intent: Callable, max_len: int = 6) -> List[Dict]:
    """Fixed domain rule (paper Fig 3): a run of navigation steps followed by
    the manipulations it enables forms one subgoal; a subgoal is closed after
    ``max_len`` leaves so long manipulation runs stay addressable."""
    sgs: List[Dict] = []
    prev_nav = False
    for c, o in zip(cmds, obs):
        a, r = to_leaf(c)
        st = {"action": a, "args": r, "obs": exp_obs(a, r), "raw_obs": o}
        nav = is_nav(a)
        if not sgs or (nav and not prev_nav) or len(sgs[-1]["steps"]) >= max_len:
            sgs.append({"intent": "", "steps": [st]})
        else:
            sgs[-1]["steps"].append(st)
        prev_nav = nav
    for sg in sgs:
        sg["intent"] = intent(sg["steps"])
    return sgs


def cap(t: str) -> str:
    return t[:1].upper() + t[1:] if t else t


def think_of(goal: str, subgoals: List[Dict]) -> str:
    n = len(subgoals)
    return f"To {goal.rstrip('.')}, I will complete {n} subgoal{'s' if n != 1 else ''} in order."


def match_any(patterns: Sequence[str], text: str) -> List[int]:
    return [i for i, p in enumerate(patterns) if re.search(p, text)]
