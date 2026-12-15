"""Process-wide compute counters, used to report the cost of failure detection.

The pipeline snapshots STATS around FailureDetector.detect(); the difference
is the detector's cost.  Counted:
  dlm_forwards / dlm_tokens : diffusion-planner sequences scored and their
                              total length (blame scoring)
  dlm_batches               : forward calls (several sequences per call when
                              blame scoring is batched)
  llm_calls / llm_in_tokens / llm_out_tokens : autoregressive LLM (Qwen3)
                              generate() calls and their prompt / new tokens
"""
from __future__ import annotations

from typing import Dict

STATS: Dict[str, int] = {"dlm_forwards": 0, "dlm_tokens": 0, "dlm_batches": 0,
                         "llm_calls": 0, "llm_in_tokens": 0, "llm_out_tokens": 0}


def snapshot() -> Dict[str, int]:
    return dict(STATS)


def delta(since: Dict[str, int]) -> Dict[str, int]:
    return {k: STATS[k] - since.get(k, 0) for k in STATS}


def sub(a: Dict[str, int], b: Dict[str, int]) -> Dict[str, int]:
    return {k: a.get(k, 0) - b.get(k, 0) for k in STATS}
