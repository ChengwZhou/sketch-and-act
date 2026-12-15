"""Single-game ALFWorld TextWorld env used only for *training-data* construction.

The PDDL planner expert (``policy_commands``) is privileged and is used only
on train / dev games to build reference plans and repair targets -- exactly as
the Plan-and-Patch paper builds its references from expert demonstrations.
It is never available at test time.
"""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import tempfile
from typing import List, Optional, Tuple

ALFWORLD_DATA = os.environ.get(
    "ALFWORLD_DATA", "/work1/gouravdatta/cxz760/agent_data/alfworld_full")


def list_games(split: str) -> List[str]:
    """Sorted game.tw-pddl paths of a json_2.1.1 split (train / valid_seen / valid_unseen)."""
    root = os.path.join(ALFWORLD_DATA, "json_2.1.1", split)
    out = []
    for dp, _, fs in os.walk(root):
        if "game.tw-pddl" in fs and "traj_data.json" in fs:
            out.append(os.path.join(dp, "game.tw-pddl"))
    return sorted(out)


def task_id(gamefile: str) -> str:
    if "/" not in gamefile:          # other envs: the gamefile is the task id
        return gamefile
    return "/".join(gamefile.split("/")[-3:-1])


class Game:
    """Thin wrapper: reset() -> (initial_obs, goal); step(cmd) -> (obs, won)."""

    def __init__(self, gamefile: str, expert: bool = True):
        import textworld
        from alfworld.agents.environment.alfred_tw_env import (
            AlfredDemangler, AlfredInfos, AlfredExpert, AlfredExpertType)
        infos = textworld.EnvInfos(won=True, admissible_commands=True,
                                   extras=["gamefile"], policy_commands=expert)
        wrappers = [AlfredDemangler(shuffle=False), AlfredInfos]
        if expert:
            wrappers.append(AlfredExpert(expert_type=AlfredExpertType.PLANNER))
        self.env = textworld.start(gamefile, request_infos=infos, wrappers=wrappers)
        self.gamefile = gamefile
        self.state = None

    def reset(self) -> Tuple[str, str]:
        self.state = self.env.reset()
        text = self.state["feedback"]
        # same parsing as eval_alfworld.py
        ob_text = "\n".join(text.split("\n\n")[1:])
        lines = ob_text.strip().split("\n")
        initial_obs = lines[0].strip()
        goal = ""
        for ln in lines:
            if "your task is to:" in ln.lower():
                goal = ln.split(":", 1)[-1].strip()
        return initial_obs, goal

    @property
    def admissible(self) -> List[str]:
        return list(self.state["admissible_commands"] or [])

    @property
    def expert_plan(self) -> List[str]:
        return list(self.state.get("extra.expert_plan") or self.state.get("policy_commands") or [])

    def step(self, cmd: str) -> Tuple[str, bool]:
        self.state, _, done = self.env.step(cmd)
        return norm_obs(self.state["feedback"]), bool(self.state["won"])

    def close(self):
        try:
            self.env.close()
        except Exception:
            pass


def norm_obs(o: str) -> str:
    return " ".join((o or "").split())


# ---------------------------------------------------------------------------
# env command <-> plan leaf (ACTION, ARGS)
# ---------------------------------------------------------------------------

def cmd_to_leaf(cmd: str) -> Tuple[str, str]:
    c = cmd.strip()
    if c.startswith("go to "):
        return "goto", c[6:]
    verb, _, rest = c.partition(" ")
    return verb, rest


def leaf_to_cmd(action: str, args: str) -> str:
    """Same canonicalisation as Executor.canonicalize_action."""
    a = f"{action} {args}".strip().lower()
    a = re.sub(r"\s+", " ", a)
    a = re.sub(r"^goto\b", "go to", a)
    m = re.match(r"^put (.+?) (?:in/on|into|in|on|onto|inside) (.+)$", a)
    if m:
        a = f"put {m.group(1)} in/on {m.group(2)}"
    m = re.match(r"^(clean|heat|cool) (.+?) (?:with|in|using|at) (.+)$", a)
    if m:
        a = f"{m.group(1)} {m.group(2)} with {m.group(3)}"
    m = re.match(r"^take (.+?) (?:from|off|out of) (.+)$", a)
    if m:
        a = f"take {m.group(1)} from {m.group(2)}"
    return a


@contextlib.contextmanager
def private_tmp():
    """fast_downward copies libdownward.so into a fresh temp dir for every
    PDDL planning call and never removes it, which fills a node's /tmp after
    a few thousand games.  Give each game its own temp dir and delete it."""
    d = tempfile.mkdtemp(prefix="ppsft_", dir=os.environ.get("PP_TMP") or None)
    old_env, old_mod = os.environ.get("TMPDIR"), tempfile.tempdir
    os.environ["TMPDIR"] = d
    tempfile.tempdir = d
    try:
        yield d
    finally:
        tempfile.tempdir = old_mod
        if old_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = old_env
        shutil.rmtree(d, ignore_errors=True)
