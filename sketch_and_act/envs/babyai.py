"""BabyAI spec (AgentBoard protocol).

AgentBoard's text BabyAI: an egocentric description of the visible objects
and high-level actions (turn left/right, move forward, go to <obj>, pickup
<obj>, drop, toggle, go through <door>, toggle and go through <door>, go to
goal); each is compiled to primitive actions.  Test tasks: the 28 AgentBoard
levels x seeds 1234..1237 (112) with AgentBoard's progress-rate annotations.

Training tasks: the same levels with other seeds.  References come from a
privileged breadth-first search over AgentBoard's high-level action space
(full-state copies of the simulator; training splits only).
"""
from __future__ import annotations

import copy
import json
import os
import re
import sys
from collections import deque
from typing import Dict, List, Optional, Tuple

from .common import cap, group_by_nav, norm, split_verb, think_of  # noqa: F401

AB = os.environ.get("AGENTBOARD_DIR", "/work1/gouravdatta/cxz760/agent_data/unified_envs/AgentBoard/agentboard")
TEST_JSONL = os.path.join(AB, "data/babyai/test.jsonl")
LEVELS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 27, 28, 29, 31, 32]
TEST_SEED, PER_LEVEL_TEST = 1234, 4
MAX_STEPS = 30
SPLIT_SEEDS = {"train_gen": (0, int(os.environ.get("SA_BABY_N_GEN", 110))),
               "train_rep": (5000, int(os.environ.get("SA_BABY_N_REP", 36))),
               "dev": (9000, int(os.environ.get("SA_BABY_N_DEV", 5)))}
ISOLATE_EXPERT = True
BFS_NODES = int(os.environ.get("SA_BFS_NODES", 3000))
BFS_DEPTH = int(os.environ.get("SA_BFS_DEPTH", 25))

ACTION_GRAMMAR = """\
turn left
turn right
move forward
go to <color> <obj> <N>
pickup <color> <obj> <N>
drop
toggle
go through <color> open door <N>
toggle and go through <color> <closed|locked> door <N>
go to goal"""

ENV_GRAMMAR = ACTION_GRAMMAR

GEN_SYSTEM = (
    "Return one complete hierarchical plan for BabyAI in the supplied schema. "
    "Each leaf contains an action, arguments, and expected observation.\n\n"
    "Rules:\n"
    "1. Objects are named '<color> <type> <N>', numbered among visible objects of the same name, "
    "nearest first.\n"
    "2. You can only go to, pick up or go through objects that are currently visible.\n"
    "3. Locked doors open only while carrying a key of the same color.\n"
    "4. If a needed object is not visible, explore (turn, move, go through doors) first.\n"
    "5. Output only the plan between [PLAN_BEGIN] and [PLAN_END].\n\n"
    "Schema:\n"
    "[PLAN_BEGIN]\n"
    "[GOAL] <task goal> [/GOAL]\n"
    "[THINK] <brief reasoning> [/THINK]\n"
    "[SG_BEGIN op=SEQ] sgN\n"
    "  [SG_INTENT] <subgoal description> [/SG_INTENT]\n"
    "  [STEP_BEGIN] sgN.stepM\n"
    "    [ACTION] <action> [/ACTION] [ARGS] <args> [/ARGS]\n"
    "    [EXPECTED_OBS] <expected result> [/EXPECTED_OBS]\n"
    "  [STEP_END]\n"
    "[SG_END]\n"
    "[PLAN_END]"
)

VERBS = sorted(["turn left", "turn right", "move forward", "go to goal", "go to", "pickup", "drop",
                "toggle and go through", "toggle", "go through", "check available actions"],
               key=len, reverse=True)
FAILURE_PREFIXES = ("you cannot", "the action is not recognized", "no change in state",
                    "there is a barrier")
_NAV = {"turn left", "turn right", "move forward", "go through", "toggle and go through", "go to goal"}


def is_hard_failure(obs: str) -> bool:
    o = (obs or "").strip().lower()
    return o.startswith(FAILURE_PREFIXES)


def cmd_to_leaf(cmd: str) -> Tuple[str, str]:
    return split_verb(cmd, VERBS)


def canonicalize(cmd: str) -> str:
    a = norm(cmd).strip("`'\".").strip().lower()
    a = re.sub(r"^(action:\s*)", "", a)
    a = re.sub(r"^pick up\b", "pickup", a)
    a = re.sub(r"^goto\b", "go to", a)
    a = re.sub(r"^(forward|move)$", "move forward", a)
    return a


def leaf_to_cmd(action: str, args: str) -> str:
    return canonicalize(f"{action} {args}")


def ground(cmd: str, admissible: Optional[List[str]]) -> str:
    """Exact verb; a missing / wrong instance number snaps to instance 1 of
    the same visible name."""
    a = canonicalize(cmd)
    if not admissible or a in admissible:
        return a
    v, r = split_verb(a, VERBS)
    base = re.sub(r" \d+$", "", r)
    same = [c for c in admissible if split_verb(c, VERBS)[0] == v
            and re.sub(r" \d+$", "", split_verb(c, VERBS)[1]) == base]
    return sorted(same)[0] if same else a


def _name(r: str) -> str:
    return re.sub(r" \d+$", "", r)


def expected_obs(action: str, args: str) -> str:
    a, r = action.strip().lower(), norm(args)
    return {
        "turn left": "agent faces left",
        "turn right": "agent faces right",
        "move forward": "agent moved one step forward",
        "go to": f"{_name(r)} is right in front of agent",
        "pickup": f"agent is carrying a {_name(r)}",
        "drop": "agent is not carrying anything",
        "toggle": "door in front of agent is toggled",
        "go through": f"agent passed through the {_name(r)}",
        "toggle and go through": f"agent opened and passed through the {_name(r)}",
        "go to goal": "agent is at the goal",
        "explore": "agent sees what the next step needs",
    }.get(a, f"agent did {a} {r}".strip())


def _phrase(action: str, args: str) -> str:
    a, r = action.strip().lower(), _name(norm(args))
    return {"pickup": f"pick up the {r}", "go to": f"go to the {r}", "drop": "drop the carried object",
            "toggle": "toggle the door", "go through": f"go through the {r}",
            "toggle and go through": f"open and go through the {r}", "go to goal": "reach the goal"
            }.get(a, "explore")


def intent_of(steps: List[Dict]) -> str:
    ph = [_phrase(s["action"], s["args"]) for s in steps]
    out = []
    for p in ph:
        if not out or out[-1] != p:
            out.append(p)
    if len(out) > 1 and out[0] == "explore":
        out = out[1:]
        out[0] = "explore to " + out[0]
    return cap(" and ".join(out))


def group(cmds: List[str], obs: List[str]) -> List[Dict]:
    """Subgoal = the exploration / navigation run that ends with an object
    interaction (go to / pickup / drop / toggle) plus that interaction."""
    sgs: List[Dict] = []
    cur: List[Dict] = []
    for c, o in zip(cmds, obs):
        a, r = cmd_to_leaf(c)
        cur.append({"action": a, "args": r, "obs": expected_obs(a, r), "raw_obs": o})
        if a in ("go to", "pickup", "drop", "toggle", "go to goal", "toggle and go through") or len(cur) >= 6:
            sgs.append({"intent": "", "steps": cur})
            cur = []
    if cur:
        sgs.append({"intent": "", "steps": cur})
    for sg in sgs:
        sg["intent"] = intent_of(sg["steps"])
    return sgs


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------

def _ab_import():
    if AB not in sys.path:
        sys.path.insert(0, AB)
    import gymnasium  # noqa: F401
    import minigrid  # noqa: F401  (registers BabyAI levels)
    from environment.babyai_env import BabyAI, all_levels
    return BabyAI, all_levels


def task_id(task: Dict) -> str:
    return f"babyai_L{task['level']}_s{task['seed']}"


def list_tasks(split: str) -> List[Dict]:
    if split == "test":
        rows = [json.loads(l) for l in open(TEST_JSONL) if l.strip()]
        out, i = [], 0
        for lv in LEVELS:
            for s in range(TEST_SEED, TEST_SEED + PER_LEVEL_TEST):
                r = rows[i]
                ann = r["subgoals"] if "subgoals" in r and "subgoals_1" not in r else \
                    [r[k] for k in r if k.startswith("subgoals")]
                out.append({"level": lv, "seed": s, "subgoals": ann, "difficulty": r.get("difficulty"),
                            "id": r.get("id", i)})
                i += 1
        return out
    s0, n = SPLIT_SEEDS[split]
    return [{"level": lv, "seed": s0 + k} for lv in LEVELS for k in range(n)]


class BabyEnv:
    """Thin adapter over AgentBoard's BabyAI env."""

    def __init__(self, task: Dict, test: bool = False):
        BabyAI, all_levels = _ab_import()
        self.task, self.test = task, test
        sub = copy.deepcopy(task.get("subgoals")) if test else None
        self.env = BabyAI(game_name=all_levels[task["level"]], seed=task["seed"],
                          obs_to_reward=sub, difficulty=task.get("difficulty"))
        self._sub = sub
        self.reset()

    def reset(self):
        if self._sub is not None:                 # AgentBoard consumes the patterns it matches
            self.env.store_all_obs_to_reward = copy.deepcopy(self._sub)
        self.env.reset()
        self.initial_obs, self.goal = norm(self.env.init_obs), self.env.goal
        self.won, self.done, self.n = False, False, 0
        return self.initial_obs, self.goal

    reset_same = reset

    @property
    def admissible_commands(self) -> List[str]:
        return [a for a in self.env._get_action_space() if a != "check available actions"]

    @property
    def progress(self) -> float:
        return 1.0 if self.won else float(self.env.reward)

    def step(self, cmd: str):
        obs, reward, done, info = self.env.step(cmd)
        self.n += 1
        # test: AgentBoard's done (all annotated observations reached, or the
        # level solved); training: the level's own reward (> 0 iff solved)
        self.won = self.won or (bool(self.env.done) if self.test else self.env.reward > 0)
        self.done = self.won or bool(done)
        return norm(obs), self.progress, self.done, info

    def close(self):
        pass


def make_env(task: Dict, test: bool = False, gold: bool = False) -> BabyEnv:
    return BabyEnv(task, test=test)


def _key(e) -> Tuple:
    u = e.env.unwrapped
    objs = []
    for i, o in enumerate(u.grid.grid):
        if o is not None and o.type != "wall":
            objs.append((i, o.type, o.color, getattr(o, "is_open", None), getattr(o, "is_locked", None)))
    car = (u.carrying.type, u.carrying.color) if u.carrying is not None else None
    return (tuple(u.agent_pos), int(u.agent_dir), car, tuple(objs))


_PRIO = ["go to goal", "go to", "go through", "toggle and go through", "pickup", "drop", "toggle",
         "move forward", "turn left", "turn right"]


def _prio(cmd: str) -> int:
    """BFS expansion order: among equally short solutions prefer the action
    that names the goal's own interaction (e.g. 'go to X' over 'pickup X' for
    a GoTo mission, which a pickup also completes on arrival)."""
    v, _ = split_verb(cmd, VERBS)
    return _PRIO.index(v) if v in _PRIO else len(_PRIO)


def expert(task: Dict) -> Dict:
    """Shortest high-level action sequence by BFS (bounded); if the bound is
    hit, the BabyAI bot's primitive trajectory compressed into high-level
    actions."""
    r = expert_bfs(task)
    if not r["won"]:
        b = expert_bot(task)
        b["nodes"] = r["nodes"]
        if b["won"]:
            return b
    return r


def expert_bot(task: Dict) -> Dict:
    """BabyAI bot (privileged map-free planner with its own exploration) on a
    copy of the simulator; its primitive actions are then compressed greedily
    into AgentBoard's high-level actions (longest action whose primitive
    sequence is a prefix of the remaining bot actions; turn / move forward
    otherwise) and replayed."""
    from .baby_ai_bot import BabyAIBot
    env = make_env(task)
    init, goal = env.initial_obs, env.goal
    sim = copy.deepcopy(env.env)
    u = sim.env.unwrapped
    bot = BabyAIBot(u)
    prims, last = [], None
    for _ in range(400):
        a = bot.replan(last)
        if a is None or int(a) == 6:          # done
            break
        _, rew, term, trunc, _ = sim.env.step(a)
        prims.append(int(a))
        last = a
        if rew > 0 or term or trunc:
            break
    if not prims:
        return {"initial_obs": init, "goal": goal, "cmds": [], "obs": [], "won": False, "via": "bot"}
    e = env.env
    cmds, obs, i = [], [], 0
    basic = {0: "turn left", 1: "turn right", 2: "move forward"}
    while i < len(prims) and len(cmds) < 3 * MAX_STEPS:
        space = {k: v for k, v in e.action_space.items() if k != "check available actions" and v}
        best = max((k for k, v in space.items() if prims[i:i + len(v)] == list(v)),
                   key=lambda k: (len(space[k]), -_prio(k)), default=None)
        if best is None:
            best = basic.get(prims[i])
            if best is None or best not in space:
                break
        n = len(space[best])
        o, _, _, _ = e.step(best)
        cmds.append(best)
        obs.append(norm(o))
        i += n
        if e.reward > 0:
            break
    return {"initial_obs": init, "goal": goal, "cmds": cmds, "obs": obs, "won": bool(e.reward > 0),
            "via": "bot", "n_prims": len(prims)}


def expert_bfs(task: Dict) -> Dict:
    """Shortest high-level action sequence (BFS over AgentBoard's action
    space with full simulator copies; deduplicated on the full state)."""
    env = make_env(task)
    init, goal = env.initial_obs, env.goal
    start = env.env
    q = deque([(start, [], [])])
    seen = {_key(start)}
    nodes = 0
    while q and nodes < BFS_NODES:
        e, cmds, obs = q.popleft()
        if len(cmds) >= BFS_DEPTH:
            continue
        for a in sorted((x for x in e._get_action_space() if x != "check available actions"), key=_prio):
            c = copy.deepcopy(e)
            o, r, d, _ = c.step(a)
            nodes += 1
            if c.reward > 0:
                return {"initial_obs": init, "goal": goal, "cmds": cmds + [a], "obs": obs + [norm(o)],
                        "won": True, "nodes": nodes}
            if d:
                continue
            k = _key(c)
            if k in seen:
                continue
            seen.add(k)
            q.append((c, cmds + [a], obs + [norm(o)]))
    return {"initial_obs": init, "goal": goal, "cmds": [], "obs": [], "won": False, "nodes": nodes}


def task_from_id(tid: str) -> Dict:
    m = re.match(r"babyai_L(\d+)_s(\d+)$", tid)
    return {"level": int(m.group(1)), "seed": int(m.group(2))}


VERB_SWAPS = {"turn left": "turn right", "turn right": "turn left", "pickup": "go to", "go to": "pickup",
              "go through": "toggle and go through", "toggle and go through": "go through"}


# ---------------------------------------------------------------------------
# plans with holes (holes_me)
# ---------------------------------------------------------------------------

NAV_HOLE = {"turn left", "turn right", "move forward"}
EVIDENCE_CHARS, EVIDENCE_LINES = 400, 20


def entities(action: str, args: str) -> List[str]:
    return [norm(args)] if re.search(r" \d+$", norm(args)) else []


def ent_name(e: str) -> str:
    """'blue closed door 1' -> 'blue closed door' (the name as the
    observation shows it, without the view-relative number)."""
    return re.sub(r" \d+$", "", e.lower())


def grounded(value: str, obs: str) -> bool:
    return bool(value) and f"there is a {value.lower()} " in (obs or "").lower() + " "


def known_text(goal: str, initial_obs: str) -> str:
    """Only what is in view: a goal object that is not visible still has to be found."""
    return initial_obs
