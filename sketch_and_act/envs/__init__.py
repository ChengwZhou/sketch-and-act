"""Environment specs for running Plan-and-Patch beyond ALFWorld.

The process-wide environment is chosen by ``SA_ENV`` (default ``alfworld``).
ALFWorld keeps its original code paths; every other environment provides a
spec module with the same interface:

  GEN_SYSTEM, ACTION_GRAMMAR, ENV_GRAMMAR        prompt pieces
  is_hard_failure(obs), cmd_to_leaf(cmd), leaf_to_cmd(action, args)
  expected_obs(action, args), intent_of(steps), group(cmds, obs)
  canonicalize(cmd), ground(cmd, admissible)
  list_tasks(split) -> [task], task_id(task), make_env(task, test=False)
  expert(task) -> (initial_obs, goal, [cmd])           (training splits only)
  sketch_plan(plan) -> (holed plan, binds)                (plans with holes)

An env object has reset() -> (initial_obs, goal), step(cmd) -> (obs, reward,
done, info), admissible_commands, won, progress (AgentBoard progress rate on
test tasks), reset_same(), close().
"""
from __future__ import annotations

import importlib
import os

ENVS = ("alfworld", "scienceworld", "babyai")


def name() -> str:
    e = os.environ.get("SA_ENV", "alfworld").lower()
    if e not in ENVS:
        raise ValueError(f"SA_ENV={e!r}: expected one of {ENVS}")
    return e


def is_alfworld() -> bool:
    return name() == "alfworld"


def spec(env: str = None):
    env = env or name()
    if env == "alfworld":
        raise ValueError("ALFWorld uses the original code paths, not an env spec")
    return importlib.import_module(f".{env}", __name__)
