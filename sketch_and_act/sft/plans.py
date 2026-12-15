"""Plan dict <-> StructuredPlan text, reference-plan construction, alignment.

A plan dict is ``{"goal", "think", "subgoals": [{"intent", "steps": [
{"action", "args", "obs"}]}]}``.  Rendering goes through
``plan_representation.StructuredPlan.to_text`` so training targets are byte-
identical to what the parser / executor see at inference.
"""
from __future__ import annotations

import copy
import re
from typing import Dict, List, Tuple

from ..plan_representation import LeafStep, StructuredPlan, Subgoal
from .alfenv import cmd_to_leaf as _alf_cmd_to_leaf, leaf_to_cmd as _alf_leaf_to_cmd


def _S():
    """Env spec of a non-ALFWorld environment (PP_ENV), else None."""
    from ..envs import is_alfworld, spec
    return None if is_alfworld() else spec()


def cmd_to_leaf(cmd: str):
    S = _S()
    return S.cmd_to_leaf(cmd) if S else _alf_cmd_to_leaf(cmd)


def leaf_to_cmd(action: str, args: str) -> str:
    S = _S()
    return S.leaf_to_cmd(action, args) if S else _alf_leaf_to_cmd(action, args)


def to_structured(p: Dict) -> StructuredPlan:
    sgs = []
    for i, sg in enumerate(p["subgoals"], 1):
        steps = [LeafStep(f"sg{i}.step{j}", s["action"], s["args"], s["obs"])
                 for j, s in enumerate(sg["steps"], 1)]
        sgs.append(Subgoal(f"sg{i}", sg["intent"], "SEQ", steps))
    return StructuredPlan(goal=p["goal"].rstrip("."), think=p.get("think", ""), subgoals=sgs)


def render(p: Dict) -> str:
    return to_structured(p).to_text()


def render_subgoal(p: Dict, i: int) -> str:
    """Text of subgoal i (0-based) exactly as it appears inside render(p)."""
    return to_structured(p).subgoals[i].to_text()


def flat(p: Dict) -> List[Tuple[int, int, Dict]]:
    """[(sg_idx, step_idx, step)] in execution order (0-based)."""
    return [(i, j, s) for i, sg in enumerate(p["subgoals"]) for j, s in enumerate(sg["steps"])]


def step_id(i: int, j: int) -> str:
    return f"sg{i + 1}.step{j + 1}"


# ---------------------------------------------------------------------------
# reference plans from expert commands (paper Sec 4.2 / Fig 3)
# ---------------------------------------------------------------------------

# Receptacles an object goes *in* (everything else: *on*).
_IN_RECEPS = {"drawer", "cabinet", "fridge", "microwave", "garbagecan", "safe", "box",
              "sinkbasin", "bathtubbasin", "laundryhamper", "toaster", "cart"}
_TAKE = re.compile(r"^(.+?) (?:from|off|out of) (.+)$")
_PLACE = re.compile(r"^(.+?) (?:to|in/on|into|in|on|onto|inside) (.+)$")
_WITH = re.compile(r"^(.+?) (?:with|in|using|at) (.+)$")
_STATE = {"heat": "hot", "cool": "cool", "clean": "clean"}


def _type(entity: str) -> str:
    """'soapbottle 3' -> 'soapbottle' (instance numbers dropped)."""
    name, _, num = entity.strip().rpartition(" ")
    return name if name and num.isdigit() else entity.strip()


def _prep(recep: str) -> str:
    return "in" if _type(recep) in _IN_RECEPS else "on"


def expected_obs(action: str, args: str) -> str:
    """Abstract post-condition of a leaf (paper Fig 3 / A.2: 'agent is at or
    facing toilet').  A deterministic function of (action, args): it never
    asks the planner to predict what it cannot see (e.g. receptacle contents),
    and its content words occur in the real success observation, so the
    executor's soft obs-match keeps working."""
    S = _S()
    if S:
        return S.expected_obs(action, args)
    a, r = action.strip().lower(), " ".join(args.split())
    if a == "goto":
        return f"agent is at or facing {r}"
    if a == "take":
        m = _TAKE.match(r)
        return f"agent is holding {m.group(1) if m else r}"
    if a in ("move", "put"):
        m = _PLACE.match(r)
        return f"{m.group(1)} is {_prep(m.group(2))} {m.group(2)}" if m else f"{r} is placed"
    if a == "open":
        return f"{r} is open"
    if a == "close":
        return f"{r} is closed"
    if a in _STATE:
        m = _WITH.match(r)
        return f"{m.group(1) if m else r} is {_STATE[a]}"
    if a in ("use", "toggle"):
        return f"{r} is on"
    if a == "slice":
        m = _WITH.match(r)
        return f"{m.group(1) if m else r} is sliced"
    if a == "examine":
        return f"agent is examining {r}"
    return f"agent did {a} {r}".strip()


def _intent_phrase(action: str, args: str) -> str:
    a, r = action.strip().lower(), " ".join(args.split())
    if a == "take":
        m = _TAKE.match(r)
        return f"pick up the {_type(m.group(1))} from the {_type(m.group(2))}" if m else f"pick up the {_type(r)}"
    if a in ("move", "put"):
        m = _PLACE.match(r)
        return (f"put the {_type(m.group(1))} {_prep(m.group(2))} the {_type(m.group(2))}"
                if m else f"put down the {_type(r)}")
    if a in ("open", "close", "examine"):
        return f"{a} the {_type(r)}"
    if a in _STATE:
        m = _WITH.match(r)
        return f"{a} the {_type(m.group(1))} with the {_type(m.group(2))}" if m else f"{a} the {_type(r)}"
    if a in ("use", "toggle"):
        return f"turn on the {_type(r)}"
    if a == "slice":
        m = _WITH.match(r)
        return f"slice the {_type(m.group(1) if m else r)}"
    return f"{a} the {_type(r)}".strip()


def intent_of(steps: List[Dict]) -> str:
    """Summarised subgoal intent (paper A.2: 'Place second soap bar in the
    cabinet'): what the subgoal achieves, with object/receptacle *types* only.
    It deliberately does not restate each leaf's ACTION/ARGS, which would let
    a masked step be copied back from its own intent."""
    S = _S()
    if S:
        return S.intent_of(steps)
    ph = [_intent_phrase(s["action"], s["args"]) for s in steps if s["action"] != "goto"]
    if not ph:
        gotos = [s["args"] for s in steps if s["action"] == "goto"]
        ph = [f"go to the {_type(gotos[0])}" if gotos else "continue"]
    t = " and ".join(ph)
    return t[:1].upper() + t[1:]


def think_of(goal: str, subgoals: List[Dict]) -> str:
    # Deliberately short: a THINK that listed every step would leak repair
    # targets into the visible context of repair examples (paper A.1.1 rejects
    # examples whose replacement appears verbatim outside the region).
    n = len(subgoals)
    return f"To {goal.rstrip('.')}, I will complete {n} subgoal{'s' if n != 1 else ''} in order."


def group(cmds: List[str], obs: List[str]) -> List[Dict]:
    """Fixed domain rule: a navigation step followed by its manipulations
    forms one subgoal (paper Fig 3, ALFWorld)."""
    S = _S()
    if S:
        return S.group(cmds, obs)
    sgs: List[Dict] = []
    for c, o in zip(cmds, obs):
        a, r = cmd_to_leaf(c)
        st = {"action": a, "args": r, "obs": expected_obs(a, r), "raw_obs": o}
        if a == "goto" or not sgs:
            sgs.append({"intent": "", "steps": [st]})
        else:
            sgs[-1]["steps"].append(st)
    for sg in sgs:
        sg["intent"] = intent_of(sg["steps"])
    return sgs


def regroup(steps: List[Dict]) -> List[Dict]:
    """Group leaf dicts into subgoals with the environment's fixed rule."""
    sgs = group([leaf_to_cmd(s["action"], s["args"]) for s in steps],
                [s.get("raw_obs", "") for s in steps])
    for sg, st in zip([x for sg in sgs for x in sg["steps"]], steps):
        sg.update({k: v for k, v in st.items() if k not in ("obs",)})
    return sgs


def make_plan(goal: str, cmds: List[str], obs: List[str]) -> Dict:
    sgs = group(cmds, obs)
    return {"goal": goal, "think": think_of(goal, sgs), "subgoals": sgs}


def commands(p: Dict) -> List[str]:
    return [leaf_to_cmd(s["action"], s["args"]) for _, _, s in flat(p)]


def refresh_text_fields(p: Dict) -> Dict:
    """Recompute EXPECTED_OBS / intents / think from the leaves (keeps them
    consistent with the steps after edits)."""
    q = copy.deepcopy(p)
    for sg in q["subgoals"]:
        for s in sg["steps"]:
            s["obs"] = expected_obs(s["action"], s["args"])
        sg["intent"] = intent_of(sg["steps"])
    q["think"] = think_of(q["goal"], q["subgoals"])
    return q


def normalize_plan(p: Dict) -> Dict:
    """Convert a legacy plan (EXPECTED_OBS = raw env observation, intent =
    concatenated commands) to the current format, keeping the raw observation
    in ``raw_obs``.  Idempotent."""
    q = copy.deepcopy(p)
    for sg in q["subgoals"]:
        for s in sg["steps"]:
            s.setdefault("raw_obs", s["obs"])
    return refresh_text_fields(q)
