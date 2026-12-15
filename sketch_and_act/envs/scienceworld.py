"""ScienceWorld spec (AgentBoard protocol).

Test tasks: AgentBoard data/scienceworld/test.jsonl (90 tasks over 16 task
types; AgentBoard's rewritten goals and subgoal patterns).  The progress rate
is the fraction of subgoal patterns matched by some observation, and a task
counts as successful when every subgoal is matched (AgentBoard's definition).
Simplifications are AgentBoard's (self-watering pots, open containers, open
doors, no electrical actions).

Training tasks: ScienceWorld's own *train* variations of the same 16 task
types (train_gen / train_rep split by variation), dev: its *dev* variations.
References come from the simulator's gold action sequence, replayed and kept
only if the native score reaches 100 (privileged; training splits only).
"""
from __future__ import annotations

import json
import os
import random
import re
from typing import Dict, List, Optional, Tuple

from .common import cap, group_by_nav, norm, snap, split_verb, think_of  # noqa: F401

AB = os.environ.get("AGENTBOARD_DIR", "/work1/gouravdatta/cxz760/agent_data/unified_envs/AgentBoard/agentboard")
TEST_JSONL = os.path.join(AB, "data/scienceworld/test.jsonl")
SIMPL = "selfWateringFlowerPots,openContainers,openDoors,noElectricalAction"
STEP_LIMIT = int(os.environ.get("SA_SW_STEP_LIMIT", 100))   # simulator cap per episode (runs reset)
MAX_STEPS = 30                                               # AgentBoard envStepLimit / max_num_steps
SEED = 42
DEV_PER_TYPE = 6

# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

ACTION_GRAMMAR = """\
go to <location>
open <obj>
close <obj>
pick up <obj>
put down <obj>
move <obj> to <container>
pour <obj> into <container>
focus on <obj>
activate <device>
deactivate <device>
use <device> on <obj>
look around
look at <obj>
look in <container>
read <obj>
mix <container>
connect <obj> to <obj>
disconnect <obj>
dunk <obj> into <container>
eat <obj>
wait
wait1"""

ENV_GRAMMAR = ACTION_GRAMMAR + "\ninventory"

GEN_SYSTEM = (
    "Return one complete hierarchical plan for ScienceWorld in the supplied schema. "
    "Each leaf contains an action, arguments, and expected observation.\n\n"
    "Rules:\n"
    "1. Use object and location names exactly as the environment shows them.\n"
    "2. You can only go to a location connected to your current one.\n"
    "3. 'focus on' marks the object the task is about; focus only on the correct object.\n"
    "4. If an object's location is unknown, search plausible locations first.\n"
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

VERBS = sorted(["go to", "open", "close", "pick up", "put down", "move", "pour", "focus on",
                "activate", "deactivate", "use", "look around", "look at", "look in", "read",
                "mix", "connect", "disconnect", "dunk", "eat", "flush", "wait", "wait1",
                "inventory", "teleport to"], key=len, reverse=True)

FAILURE_STRINGS = ["no known action matches", "it's not clear how to", "is not moveable",
                   "you can't", "you cannot", "can't be", "cannot be", "unknown action",
                   "there is no", "is not open", "is already", "not something you can",
                   "nothing happens", "that is not", "does not contain", "you are not",
                   "is not a container", "can not"]
_NAV = {"go to"}


def is_hard_failure(obs: str) -> bool:
    o = (obs or "").lower()
    return any(s in o for s in FAILURE_STRINGS)


def cmd_to_leaf(cmd: str) -> Tuple[str, str]:
    return split_verb(cmd, VERBS)


def leaf_to_cmd(action: str, args: str) -> str:
    return canonicalize(f"{action} {args}")


def canonicalize(cmd: str) -> str:
    a = norm(cmd).strip("`'\".").strip().lower()
    a = re.sub(r"^(action:\s*)", "", a)
    a = re.sub(r"^goto\b", "go to", a)
    a = re.sub(r"^pickup\b", "pick up", a)
    a = re.sub(r"^focus\b(?! on)", "focus on", a)
    m = re.match(r"^(move|put) (.+?) (?:in|into|on|onto|to|inside) (.+)$", a)
    if m and m.group(1) == "move":
        a = f"move {m.group(2)} to {m.group(3)}"
    m = re.match(r"^(pour|dunk) (.+?) (?:in|into|on|onto|to) (.+)$", a)
    if m:
        a = f"{m.group(1)} {m.group(2)} into {m.group(3)}"
    return a


def ground(cmd: str, admissible: Optional[List[str]]) -> str:
    return snap(canonicalize(cmd), admissible, VERBS)


def expected_obs(action: str, args: str) -> str:
    a, r = action.strip().lower(), norm(args)
    m2 = re.match(r"(.+?) (?:to|into|on) (.+)$", r)
    return {
        "go to": f"agent is in the {r}",
        "open": f"{r} is open",
        "close": f"{r} is closed",
        "pick up": f"{r} is in the inventory",
        "put down": f"{r} is on the floor",
        "move": f"{m2.group(1)} is in {m2.group(2)}" if m2 else f"{r} is moved",
        "pour": f"{m2.group(1)} is in {m2.group(2)}" if m2 else f"{r} is poured",
        "dunk": f"{m2.group(1)} is in {m2.group(2)}" if m2 else f"{r} is dunked",
        "focus on": f"agent is focused on {r}",
        "activate": f"{r} is on",
        "deactivate": f"{r} is off",
        "use": f"agent used {r}",
        "look around": "agent sees the room",
        "look at": f"agent sees {r}",
        "look in": f"agent sees inside {r}",
        "read": f"agent reads {r}",
        "mix": f"contents of {r} are mixed",
        "connect": f"{r} are connected",
        "disconnect": f"{r} is disconnected",
        "eat": f"{r} is eaten",
        "wait": "time passes",
        "wait1": "time passes",
        "explore": "agent finds what the next step needs",
    }.get(a, f"agent did {a} {r}".strip())


def _phrase(action: str, args: str) -> str:
    a, r = action.strip().lower(), norm(args)
    if a in ("wait", "wait1"):
        return "wait"
    if a == "explore":
        return "explore"
    if a == "go to":
        return f"go to the {r}"
    return f"{a} the {r}" if r else a


def intent_of(steps: List[Dict]) -> str:
    ph = [_phrase(s["action"], s["args"]) for s in steps if s["action"] not in _NAV]
    if not ph:
        ph = [_phrase(steps[-1]["action"], steps[-1]["args"])] if steps else ["continue"]
    out = []
    for p in ph:                        # collapse repeated waits / looks
        if not out or out[-1] != p:
            out.append(p)
    return cap(" and ".join(out))


def group(cmds: List[str], obs: List[str]) -> List[Dict]:
    return group_by_nav(cmds, obs, cmd_to_leaf, expected_obs, lambda a: a in _NAV, intent_of)


# ---------------------------------------------------------------------------
# tasks
# ---------------------------------------------------------------------------

def _test_rows() -> List[Dict]:
    return [json.loads(l) for l in open(TEST_JSONL) if l.strip()]


def test_types() -> List[str]:
    return sorted({r["additional_info"]["env_name"] for r in _test_rows()})


def task_id(task: Dict) -> str:
    return f"{task['env_name']}_{task['var']}"


_SW = None


def _sim():
    """One simulator (JVM) per process, re-loaded for every task."""
    global _SW
    if _SW is None:
        from scienceworld import ScienceWorldEnv
        _SW = ScienceWorldEnv("", envStepLimit=STEP_LIMIT)
    return _SW


def list_tasks(split: str) -> List[Dict]:
    if split == "test":
        return [{"env_name": r["additional_info"]["env_name"], "var": r["additional_info"]["var"],
                 "goal": r["goal"], "subgoals": r["subgoals"], "difficulty": r.get("difficulty"),
                 "id": r["id"]} for r in _test_rows()]
    # AgentBoard's test variations come from ScienceWorld's train/dev splits;
    # every other variation of the 16 task types (any ScienceWorld split) is
    # training data: per type DEV_PER_TYPE for dev, the rest 75/25 gen/rep.
    # a short-lived simulator: a handle left idle in the parent (while worker
    # processes build references) loses its JVM connection
    from scienceworld import ScienceWorldEnv
    sim = ScienceWorldEnv("", envStepLimit=STEP_LIMIT)
    test_ids = {task_id(t) for t in list_tasks("test")}
    out = []
    for t in test_types():
        sim.load(t, 0, simplificationStr=SIMPL)
        vs = sorted(set(sim.get_variations_train()) | set(sim.get_variations_dev())
                    | set(sim.get_variations_test()))
        vs = [int(v) for v in vs if f"{t}_{v}" not in test_ids]
        random.Random(f"{SEED}-{t}").shuffle(vs)
        dev, rest = vs[:DEV_PER_TYPE], vs[DEV_PER_TYPE:]
        n_gen = (3 * len(rest) + 3) // 4
        pick = {"dev": dev, "train_gen": rest[:n_gen], "train_rep": rest[n_gen:]}[split]
        out += [{"env_name": t, "var": v} for v in sorted(pick)]
    try:
        sim.close()
    except Exception:  # noqa: BLE001
        pass
    return out


class SWEnv:
    """reset() -> (initial_obs, goal); step(cmd) -> (obs, reward, done, info)."""

    def __init__(self, task: Dict, test: bool = False, gold: bool = False):
        self.task, self.test, self.gold = task, test, gold
        self.sim = _sim()
        self.subgoals = list(task.get("subgoals") or []) if test else []
        self.reset()

    def reset(self):
        self.sim.load(self.task["env_name"], int(self.task["var"]), simplificationStr=SIMPL,
                      generateGoldPath=self.gold)
        obs, info = self.sim.reset()
        self.initial_obs = norm(obs) + " " + norm(self.sim.inventory())
        self.goal = self.task.get("goal") or norm(self.sim.get_task_description())
        self.matched = [0] * len(self.subgoals)
        self.score, self.done, self.won, self.n = 0, False, False, 0
        self._adm = None
        return self.initial_obs, self.goal

    reset_same = reset

    @property
    def gold_actions(self) -> List[str]:
        return list(self.sim.get_gold_action_sequence())

    @property
    def admissible_commands(self) -> List[str]:
        if self._adm is None:
            try:
                self._adm = [norm(c) for c in self.sim.get_valid_action_object_combinations()]
            except Exception:  # noqa: BLE001
                self._adm = []
            for c in ("look around", "inventory", "wait", "wait1"):   # always valid
                if self._adm and c not in self._adm:
                    self._adm.append(c)
        return self._adm

    @property
    def progress(self) -> float:
        if self.test:
            return 1.0 if self.won else (sum(self.matched) / len(self.matched) if self.matched else 0.0)
        return max(0.0, self.score / 100.0)

    def step(self, cmd: str):
        obs, _, done, info = self.sim.step(cmd)
        if obs.startswith("Ambiguous request"):       # pick the first reading
            obs, _, done, info = self.sim.step("0")
        obs = norm(obs)
        self.n += 1
        self._adm = None
        self.score = info.get("score", self.score)
        if self.test:
            for i, p in enumerate(self.subgoals):
                if re.search(p, obs):
                    self.matched[i] = 1
            self.won = self.won or (bool(self.matched) and all(self.matched))
        else:
            self.won = self.won or self.score >= 100
        self.done = self.won or bool(done)
        return obs, self.progress, self.done, info

    def close(self):
        pass


def make_env(task: Dict, test: bool = False, gold: bool = False) -> SWEnv:
    return SWEnv(task, test=test, gold=gold)


def expert(task: Dict) -> Dict:
    """Gold action sequence, replayed; actions that fail (e.g. opening a door
    the simplification already opened) are dropped and the cleaned sequence
    is replayed again.  Returns {initial_obs, goal, cmds, obs, won}."""
    env = make_env(task, gold=True)
    gold = env.gold_actions
    init, goal = env.initial_obs, env.goal
    cmds, obs = [], []
    for c in gold:
        o, _, done, _ = env.step(c)
        if not is_hard_failure(o):
            cmds.append(c)
            obs.append(o)
        if env.won or done:
            break
    won = env.won
    if len(cmds) < len(gold):                       # verify the cleaned sequence
        env.reset()
        obs = []
        for c in cmds:
            o, _, done, _ = env.step(c)
            obs.append(o)
            if env.won or done:
                break
        cmds, won = cmds[:len(obs)], env.won
    return {"initial_obs": init, "goal": goal, "cmds": cmds, "obs": obs, "won": bool(won),
            "n_gold": len(gold)}


def task_from_id(tid: str) -> Dict:
    name, _, var = tid.rpartition("_")
    return {"env_name": name, "var": int(var)}


VERB_SWAPS = {"activate": "deactivate", "deactivate": "activate", "pick up": "focus on",
              "focus on": "pick up", "move": "pour", "pour": "move", "look at": "look in",
              "look in": "look at", "open": "close"}


# ---------------------------------------------------------------------------
# plans with holes (holes_me)
# ---------------------------------------------------------------------------

NAV_HOLE = {"go to", "look around"}     # navigation collapsed into a search ("explore") step
EVIDENCE_CHARS, EVIDENCE_LINES = 700, 16


def entities(action: str, args: str) -> List[str]:
    if action in NAV_HOLE or not args:
        return []
    parts = re.split(r" (?:to|into|on|in) ", norm(args))
    return [p for p in (x.strip() for x in parts) if p and p not in ("inventory", "agent")]


def ent_name(e: str) -> str:
    return e.lower()


def grounded(value: str, obs: str) -> bool:
    return bool(value) and value.lower() in (obs or "").lower()


def known_text(goal: str, initial_obs: str) -> str:
    """What the planner can see: objects named by the goal or the first observation."""
    return f"{goal} {initial_obs}"
