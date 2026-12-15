"""
Qwen3-8B inference wrapper for Plan-and-Patch.

Implements the two Qwen3-8B roles described in the paper (A.4.2, A.4.3):

1. Executor (A.4.2)
   Each execution call receives the goal, current observation, complete plan,
   execution history, and action grammar, and generates one environment action.
   Temperature 0.6, top-p 0.95 (Table A.11).

2. History-based failure detector (A.4.3)
   Receives goal, current plan, execution history, environment feedback.
   Selects the smallest set of step identifiers inconsistent with feedback.
   No reference plan.
"""
from __future__ import annotations

import logging
import re
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
# Paper prompts (A.4.3)                                              #
# ------------------------------------------------------------------ #

# Executor system prompt (A.4.2) — not shown verbatim in paper;
# constructed from the description: receives goal, obs, plan, history, grammar
# and generates one environment action following the plan in leaf-step order.
_EXECUTOR_SYSTEM = """\
You are an {env} agent executing a structured plan step by step.
Given the goal, current observation, complete plan, execution history, and action grammar, \
generate the single next environment action.
Strictly follow the planned actions and arguments in leaf-step order.
Output only the action string on a single line. No explanation."""

import os as _os
_EXECUTOR_SYSTEM = _EXECUTOR_SYSTEM.replace("{env}", {"alfworld": "ALFWorld", "scienceworld": "ScienceWorld",
                                                       "babyai": "BabyAI"}[_os.environ.get("SA_ENV", "alfworld").lower()])

# History-based failure detector — exact paper prompt (A.4.3, page 30)
_DETECT_SYSTEM = (
    "Given a goal, structured plan, and execution trace, select the smallest set of "
    "exact step identifiers inconsistent with the observed feedback. "
    "Do not repair; abstain if the trace identifies no defective step."
)


class QwenAgent:
    """Qwen3-8B agent implementing the executor and history-based failure detector
    from the Plan-and-Patch paper (A.4.2, A.4.3).

    Args:
        model_path:      Path to the Qwen3-8B model directory.
        device:          Ignored when device_map='auto'; kept for API consistency.
        dtype:           Torch dtype string.
        max_new_tokens:  Token budget for generated responses.
        thinking:        If False (default), suppress Qwen3 chain-of-thought tokens.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        max_new_tokens: int = 128,
        thinking: bool = False,
    ) -> None:
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)

        logger.info("Loading Qwen3 tokenizer from %s", model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        logger.info("Loading Qwen3 model (%s) from %s", dtype, model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.thinking = thinking
        logger.info("Qwen3 loaded")

    # ------------------------------------------------------------------ #
    # Internal                                                            #
    # ------------------------------------------------------------------ #

    def _apply_template(self, messages: List[dict]) -> str:
        """Apply Qwen3 chat template, suppressing thinking if requested."""
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def _generate(
        self,
        messages: List[dict],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
    ) -> str:
        """Run inference and return decoded new tokens only.

        Args:
            temperature: If None or 0.0, use greedy decoding.
                         Paper uses temperature=0.6 for the executor (Table A.11).
            top_p:       Nucleus sampling cutoff (paper: 0.95 for executor).
        """
        text = self._apply_template(messages)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        n_tokens = max_new_tokens or self.max_new_tokens
        do_sample = (temperature is not None and temperature > 0.0)

        with torch.no_grad():
            if do_sample:
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=n_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                )
            else:
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=n_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )

        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        from .. import cost
        cost.STATS["llm_calls"] += 1
        cost.STATS["llm_in_tokens"] += int(inputs["input_ids"].shape[1])
        cost.STATS["llm_out_tokens"] += int(new_ids.shape[0])
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        # Strip Qwen3 <think>...</think> blocks if present
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        return raw

    # ------------------------------------------------------------------ #
    # Executor (paper A.4.2)                                             #
    # ------------------------------------------------------------------ #

    def generate_action(
        self,
        goal: str,
        plan_text: str,
        execution_history: List[dict],
        current_obs: str,
        action_grammar: str,
        current_step_id: str = "",
        current_step_action: str = "",
        current_step_args: str = "",
    ) -> str:
        """Generate one environment action with full context (paper A.4.2).

        Each call receives: goal, current observation, complete plan,
        execution history, and action grammar.  Temperature=0.6, top-p=0.95
        (Table A.11).

        Args:
            goal:                 Task goal string.
            plan_text:            Complete serialised plan (all subgoals/steps).
            execution_history:    List of dicts with keys step_id, action,
                                  expected_obs, actual_obs.
            current_obs:          Latest environment observation.
            action_grammar:       Available action format description.
            current_step_id:      Step identifier being executed (e.g. "sg1.step2").
            current_step_action:  Action keyword from the plan (e.g. "take").
            current_step_args:    Arguments from the plan (e.g. "vase 1 from dresser 1").

        Returns:
            ALFWorld action string (single line).
        """
        history_lines = []
        for entry in execution_history:
            history_lines.append(
                f"  [{entry.get('step_id', '?')}] "
                f"action={entry.get('action', '')!r}  "
                f"obs={entry.get('actual_obs', '')!r}"
            )
        history_text = "\n".join(history_lines) or "(no actions yet)"

        step_hint = ""
        if current_step_id:
            step_hint = f"Current step to execute: {current_step_id}"
            if current_step_action:
                step_hint += f" (action={current_step_action!r}"
                if current_step_args:
                    step_hint += f", args={current_step_args!r}"
                step_hint += ")"
            step_hint += "\n"

        messages = [
            {"role": "system", "content": _EXECUTOR_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Goal: {goal}\n"
                    f"Current observation: {current_obs}\n\n"
                    f"Complete plan:\n{plan_text}\n\n"
                    f"Execution history:\n{history_text}\n\n"
                    f"Available actions:\n{action_grammar}\n\n"
                    f"{step_hint}"
                    "Next action:"
                ),
            },
        ]
        result = self._generate(
            messages,
            max_new_tokens=32,
            temperature=0.6,   # paper Table A.11
            top_p=0.95,        # paper Table A.11
        )
        for line in result.splitlines():
            line = line.strip()
            if line:
                return line

        # Fallback: simple concat of action keyword + args
        logger.warning("[qwen] generate_action returned empty; using rule-based fallback")
        return f"{current_step_action} {current_step_args}".strip()

    # ------------------------------------------------------------------ #
    # History-based failure detector (paper A.4.3, page 30)             #
    # ------------------------------------------------------------------ #

    def detect_failure(
        self,
        goal: str,
        plan_text: str,
        execution_history: List[dict],
        failure_feedback: str,
    ) -> dict:
        """Detect failure and identify step IDs that need repair.

        Implements the history-based failure detector prompt from A.4.3:

            System: Given a goal, structured plan, and execution trace, select
            the smallest set of exact step identifiers inconsistent with the
            observed feedback.  Do not repair; abstain if the trace identifies
            no defective step.

            User: Goal: <goal>; Current plan: <plan>
            Execution history: <history>; Failure feedback: <feedback>
            Return exactly: REPLAN_NEEDED: ...; STEP_IDS: ...; REASON: ...

        Compatible with FailureDetector._llm_detect() (planner.detect_failure API).

        Returns:
            dict with keys: replan_needed (bool), step_ids (list[str]), reason (str)
        """
        history_lines = []
        for entry in execution_history:
            history_lines.append(
                f"[{entry.get('step_id', '?')}] "
                f"action={entry.get('action', '')!r}, "
                f"expected={entry.get('expected_obs', '')!r}, "
                f"observed={entry.get('actual_obs', '')!r}"
            )
        history_text = "; ".join(history_lines) if history_lines else "(no steps executed)"

        # Exact paper format (A.4.3, page 30)
        user_content = (
            f"Goal: {goal}; Current plan: {plan_text}\n"
            f"Execution history: {history_text}; "
            f"Failure feedback: {failure_feedback}\n"
            "Return exactly: "
            "REPLAN_NEEDED: <yes or no>; "
            "STEP_IDS: <comma-separated step identifiers; empty if no>; "
            "REASON: <brief explanation grounded only in the execution trace>."
        )

        messages = [
            {"role": "system", "content": _DETECT_SYSTEM},
            {"role": "user", "content": user_content},
        ]
        raw = self._generate(messages, max_new_tokens=128)
        logger.debug("[qwen] detect_failure raw: %s", raw)
        return _parse_detection(raw)


# ------------------------------------------------------------------ #
# Shared parser                                                       #
# ------------------------------------------------------------------ #

def _parse_detection(raw: str) -> dict:
    result: dict = {"replan_needed": False, "step_ids": [], "reason": ""}
    m = re.search(r"REPLAN_NEEDED:\s*(yes|no)", raw, re.IGNORECASE)
    if m:
        result["replan_needed"] = m.group(1).lower() == "yes"
    m = re.search(r"STEP_IDS:\s*([^\n;]+)", raw, re.IGNORECASE)
    if m:
        ids_raw = m.group(1).strip()
        result["step_ids"] = [s.strip() for s in ids_raw.split(",") if s.strip()]
    m = re.search(r"REASON:\s*(.+)", raw, re.IGNORECASE | re.DOTALL)
    if m:
        result["reason"] = m.group(1).strip()
    return result
