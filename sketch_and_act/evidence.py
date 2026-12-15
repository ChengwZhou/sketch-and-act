"""Execution evidence utilities for the Revise phase."""
from __future__ import annotations

import os
from typing import List


def evidence_text(world, history: List[dict], limit: int = 20) -> str:
    """Most recent executed (action -> observation) pairs, observation truncated."""
    lines = []
    for h in history[-limit:]:
        obs = " ".join(h.get("actual_obs", "").split())[:160]
        lines.append(f"> {h.get('action', '')} -> {obs}")
    return "\n".join(lines)


def full_evidence(runs: List[List[dict]], initial_obs: str = "") -> str:
    """SA_REPAIR_HISTORY=full evidence: initial obs then every step of every run."""
    lines = []
    if initial_obs:
        lines.append(f"> (start) -> {' '.join(initial_obs.split())}")
    for k, run in enumerate(runs):
        if len(runs) > 1:
            lines.append(f"[run {k + 1}{' (after repair)' if k else ''}]")
        for h in run:
            lines.append(f"> {h.get('action', '')} -> {' '.join(h.get('actual_obs', '').split())}")
    return "\n".join(lines)


def repair_evidence(runs: List[List[dict]], initial_obs: str = "") -> str:
    """Evidence string given to the Revise model.

    SA_REPAIR_HISTORY=recent (default): last run's last 20 steps, obs truncated.
    SA_REPAIR_HISTORY=full: initial obs + all steps of all runs verbatim."""
    if os.environ.get("SA_REPAIR_HISTORY", "recent") != "full":
        return evidence_text(None, runs[-1] if runs else [])
    return full_evidence(runs, initial_obs)
