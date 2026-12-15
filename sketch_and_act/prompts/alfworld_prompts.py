"""
ALFWorld prompts for Plan-and-Patch.

Exact templates from paper Section A.4.3.

Generation
----------
System: Return one complete hierarchical plan for ALFWorld in the supplied
        schema.  Each leaf contains an action, arguments, and expected
        observation.
User:   Goal: <task goal>
        Initial observation: <observation>
        Available actions: <action grammar>
        Return only the structured plan.

Repair  (dLLM: prefix embedded in prompt; MASK tokens replace the editable
         region; suffix + closing instruction appended after MASK tokens)
---------
(no separate system message)
User:   The plan below failed for the same goal.
        Selected region: <identifier>; Reason: <failure-detector explanation>
        Expected: <plan prediction>; Observed: <environment observation>
        Plan: <prefix> <editable region> <suffix>
        Return only corrected content for the editable region; preserve all
        other text.

History-based failure detector
-------------------------------
System: Given a goal, structured plan, and execution trace, select the
        smallest set of exact step identifiers inconsistent with the observed
        feedback.  Do not repair; abstain if the trace identifies no defective
        step.
User:   Goal: <task goal>; Current plan: <structured plan with step identifiers>
        Execution history: <ordered actions, expected observations, and observed
        outcomes>; Failure feedback: <latest environment observation>
        Return exactly:  REPLAN_NEEDED: <yes or no>; STEP_IDS: <comma-separated
        step identifiers; empty if no>; REASON: <brief explanation grounded only
        in the execution trace>.
"""
from __future__ import annotations
from typing import List, Dict, Tuple

# ---------------------------------------------------------------------------
# Action grammar (ALFWorld, referenced in generation user prompt)
# ---------------------------------------------------------------------------

ALFWORLD_ACTION_GRAMMAR = """\
goto <location N>
take <obj N> from <recep N>
put <obj N> in/on <recep N>
open <container N>
close <container N>
clean <obj N> with <recep N>
heat <obj N> with <recep N>
cool <obj N> with <recep N>
examine <obj N>"""

# Exact command syntax accepted by the ALFWorld/TextWorld engine.  The plan
# grammar above uses the abbreviated ``goto`` keyword (paper Fig. 3); the
# executor must emit these literal forms or the env answers "Nothing happens."
ALFWORLD_ENV_GRAMMAR = """\
go to <recep N>
take <obj N> from <recep N>
put <obj N> in/on <recep N>
open <recep N>
close <recep N>
clean <obj N> with <recep N>
heat <obj N> with <recep N>
cool <obj N> with <recep N>
use <lamp N>
examine <obj N or recep N>
inventory
look"""

# ---------------------------------------------------------------------------
# A.4.3  Generation
# ---------------------------------------------------------------------------

GENERATION_SYSTEM_PROMPT = (
    "Return one complete hierarchical plan for ALFWorld in the supplied schema. "
    "Each leaf contains an action, arguments, and expected observation.\n\n"
    "Rules:\n"
    "1. Every object and location must include its number (e.g. 'vase 1', 'safe 1').\n"
    "2. For 'take': ARGS = '<obj N> from <recep N>'.\n"
    "3. For 'put': ARGS = '<obj N> in <recep N>' or '<obj N> on <recep N>'.\n"
    "4. Open containers (safe, drawer, cabinet, fridge) before interacting with them.\n"
    "5. If the object location is unknown, search plausible locations first.\n"
    "6. Output only the plan between [PLAN_BEGIN] and [PLAN_END].\n\n"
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


# Other environments (SA_ENV=scienceworld | babyai): the same templates with
# that environment's schema rules and action grammar.  Resolved at import, so
# every module importing these names (and the default arguments below) sees
# the selected environment; ALFWorld is unchanged.
def _select_env() -> None:
    global GENERATION_SYSTEM_PROMPT, ALFWORLD_ACTION_GRAMMAR, ALFWORLD_ENV_GRAMMAR
    from ..envs import is_alfworld, spec
    if is_alfworld():
        return
    S = spec()
    GENERATION_SYSTEM_PROMPT = S.GEN_SYSTEM
    ALFWORLD_ACTION_GRAMMAR = S.ACTION_GRAMMAR
    ALFWORLD_ENV_GRAMMAR = S.ENV_GRAMMAR


_select_env()


def _make_user(goal: str, obs: str, actions: str) -> str:
    return (
        f"Goal: {goal}\n"
        f"Initial observation: {obs}\n"
        f"Available actions: {actions}\n"
        "Return only the structured plan."
    )


# ---------------------------------------------------------------------------
# 5-shot examples  (goal → structured plan)
# Cover: pick-and-place, pick-and-place-with-safe, heat-and-place,
#        clean-and-place, examine-under-lamp
# All use flat sequential subgoals at the same level (not nested).
# ---------------------------------------------------------------------------

_SHOT_OBS = (
    "You are in the middle of a room. Looking quickly around you, you see "
    "{objects}."
)

_FEW_SHOT_EXAMPLES: List[Tuple[str, str]] = [
    # ── 1. pick and place (simple) ───────────────────────────────────────
    (
        _make_user(
            goal="put a book on shelf 1",
            obs=_SHOT_OBS.format(
                objects="a bed 1, a desk 1, a drawer 2, a drawer 1, "
                        "a shelf 2, a shelf 1, and a sidetable 1"
            ),
            actions=ALFWORLD_ACTION_GRAMMAR,
        ),
        """\
[PLAN_BEGIN]
[GOAL] put a book on shelf 1 [/GOAL]
[THINK] I need to find a book and put it on shelf 1. Books are often on desks. [/THINK]
[SG_BEGIN op=SEQ] sg1
  [SG_INTENT] Find book on desk 1 [/SG_INTENT]
  [STEP_BEGIN] sg1.step1
    [ACTION] goto [/ACTION] [ARGS] desk 1 [/ARGS]
    [EXPECTED_OBS] On the desk 1, you see a book 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg1.step2
    [ACTION] take [/ACTION] [ARGS] book 1 from desk 1 [/ARGS]
    [EXPECTED_OBS] You pick up the book 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[SG_BEGIN op=SEQ] sg2
  [SG_INTENT] Put book on shelf 1 [/SG_INTENT]
  [STEP_BEGIN] sg2.step1
    [ACTION] goto [/ACTION] [ARGS] shelf 1 [/ARGS]
    [EXPECTED_OBS] You arrive at shelf 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg2.step2
    [ACTION] put [/ACTION] [ARGS] book 1 on shelf 1 [/ARGS]
    [EXPECTED_OBS] You put the book 1 on the shelf 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[PLAN_END]""",
    ),
    # ── 2. put vase in safe (open container) ─────────────────────────────
    (
        _make_user(
            goal="put a vase in safe 1",
            obs=_SHOT_OBS.format(
                objects="a cabinet 2, a cabinet 1, a drawer 1, a dresser 1, "
                        "a safe 1, a shelf 3, a shelf 2, a shelf 1, and a sidetable 1"
            ),
            actions=ALFWORLD_ACTION_GRAMMAR,
        ),
        """\
[PLAN_BEGIN]
[GOAL] put a vase in safe 1 [/GOAL]
[THINK] I need to find a vase then put it in safe 1. The safe must be opened first. I will search shelves for the vase. [/THINK]
[SG_BEGIN op=SEQ] sg1
  [SG_INTENT] Search for vase on shelf 1 [/SG_INTENT]
  [STEP_BEGIN] sg1.step1
    [ACTION] goto [/ACTION] [ARGS] shelf 1 [/ARGS]
    [EXPECTED_OBS] On the shelf 1, you see a vase 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg1.step2
    [ACTION] take [/ACTION] [ARGS] vase 1 from shelf 1 [/ARGS]
    [EXPECTED_OBS] You pick up the vase 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[SG_BEGIN op=SEQ] sg2
  [SG_INTENT] Open safe 1 and put vase inside [/SG_INTENT]
  [STEP_BEGIN] sg2.step1
    [ACTION] goto [/ACTION] [ARGS] safe 1 [/ARGS]
    [EXPECTED_OBS] You arrive at safe 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg2.step2
    [ACTION] open [/ACTION] [ARGS] safe 1 [/ARGS]
    [EXPECTED_OBS] You open the safe 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg2.step3
    [ACTION] put [/ACTION] [ARGS] vase 1 in safe 1 [/ARGS]
    [EXPECTED_OBS] You put the vase 1 in the safe 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[PLAN_END]""",
    ),
    # ── 3. heat and place ────────────────────────────────────────────────
    (
        _make_user(
            goal="heat a mug and put it in cabinet 1",
            obs=_SHOT_OBS.format(
                objects="a cabinet 2, a cabinet 1, a coffeemachine 1, "
                        "a countertop 1, a drawer 1, a fridge 1, and a microwave 1"
            ),
            actions=ALFWORLD_ACTION_GRAMMAR,
        ),
        """\
[PLAN_BEGIN]
[GOAL] heat a mug and put it in cabinet 1 [/GOAL]
[THINK] I need to find a mug, heat it in the microwave, then put it in cabinet 1 (which must be opened). [/THINK]
[SG_BEGIN op=SEQ] sg1
  [SG_INTENT] Find mug on countertop 1 [/SG_INTENT]
  [STEP_BEGIN] sg1.step1
    [ACTION] goto [/ACTION] [ARGS] countertop 1 [/ARGS]
    [EXPECTED_OBS] On the countertop 1, you see a mug 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg1.step2
    [ACTION] take [/ACTION] [ARGS] mug 1 from countertop 1 [/ARGS]
    [EXPECTED_OBS] You pick up the mug 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[SG_BEGIN op=SEQ] sg2
  [SG_INTENT] Heat mug in microwave 1 [/SG_INTENT]
  [STEP_BEGIN] sg2.step1
    [ACTION] goto [/ACTION] [ARGS] microwave 1 [/ARGS]
    [EXPECTED_OBS] You arrive at microwave 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg2.step2
    [ACTION] heat [/ACTION] [ARGS] mug 1 with microwave 1 [/ARGS]
    [EXPECTED_OBS] You heat the mug 1 with the microwave 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[SG_BEGIN op=SEQ] sg3
  [SG_INTENT] Put heated mug in cabinet 1 [/SG_INTENT]
  [STEP_BEGIN] sg3.step1
    [ACTION] goto [/ACTION] [ARGS] cabinet 1 [/ARGS]
    [EXPECTED_OBS] You arrive at cabinet 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg3.step2
    [ACTION] open [/ACTION] [ARGS] cabinet 1 [/ARGS]
    [EXPECTED_OBS] You open the cabinet 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg3.step3
    [ACTION] put [/ACTION] [ARGS] mug 1 in cabinet 1 [/ARGS]
    [EXPECTED_OBS] You put the mug 1 in the cabinet 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[PLAN_END]""",
    ),
    # ── 4. clean and place ───────────────────────────────────────────────
    (
        _make_user(
            goal="put a clean plate on shelf 1",
            obs=_SHOT_OBS.format(
                objects="a cabinet 1, a countertop 1, a drawer 1, "
                        "a fridge 1, a shelf 2, a shelf 1, and a sinkbasin 1"
            ),
            actions=ALFWORLD_ACTION_GRAMMAR,
        ),
        """\
[PLAN_BEGIN]
[GOAL] put a clean plate on shelf 1 [/GOAL]
[THINK] I need to find a plate, clean it in the sinkbasin, then place it on shelf 1. [/THINK]
[SG_BEGIN op=SEQ] sg1
  [SG_INTENT] Find plate on countertop 1 [/SG_INTENT]
  [STEP_BEGIN] sg1.step1
    [ACTION] goto [/ACTION] [ARGS] countertop 1 [/ARGS]
    [EXPECTED_OBS] On the countertop 1, you see a plate 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg1.step2
    [ACTION] take [/ACTION] [ARGS] plate 1 from countertop 1 [/ARGS]
    [EXPECTED_OBS] You pick up the plate 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[SG_BEGIN op=SEQ] sg2
  [SG_INTENT] Clean plate in sinkbasin 1 [/SG_INTENT]
  [STEP_BEGIN] sg2.step1
    [ACTION] goto [/ACTION] [ARGS] sinkbasin 1 [/ARGS]
    [EXPECTED_OBS] You arrive at sinkbasin 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg2.step2
    [ACTION] clean [/ACTION] [ARGS] plate 1 with sinkbasin 1 [/ARGS]
    [EXPECTED_OBS] You clean the plate 1 with the sinkbasin 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[SG_BEGIN op=SEQ] sg3
  [SG_INTENT] Put clean plate on shelf 1 [/SG_INTENT]
  [STEP_BEGIN] sg3.step1
    [ACTION] goto [/ACTION] [ARGS] shelf 1 [/ARGS]
    [EXPECTED_OBS] You arrive at shelf 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg3.step2
    [ACTION] put [/ACTION] [ARGS] plate 1 on shelf 1 [/ARGS]
    [EXPECTED_OBS] You put the plate 1 on the shelf 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[PLAN_END]""",
    ),
    # ── 5. examine under desklamp ────────────────────────────────────────
    (
        _make_user(
            goal="look at pen under the desklamp",
            obs=_SHOT_OBS.format(
                objects="a bed 1, a desk 2, a desk 1, a desklamp 1, "
                        "a drawer 2, a drawer 1, a shelf 1, and a sidetable 1"
            ),
            actions=ALFWORLD_ACTION_GRAMMAR,
        ),
        """\
[PLAN_BEGIN]
[GOAL] look at pen under the desklamp [/GOAL]
[THINK] I need to find a pen then examine it under the desklamp. I will check the desk first. [/THINK]
[SG_BEGIN op=SEQ] sg1
  [SG_INTENT] Find pen on desk 1 [/SG_INTENT]
  [STEP_BEGIN] sg1.step1
    [ACTION] goto [/ACTION] [ARGS] desk 1 [/ARGS]
    [EXPECTED_OBS] On the desk 1, you see a pen 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg1.step2
    [ACTION] take [/ACTION] [ARGS] pen 1 from desk 1 [/ARGS]
    [EXPECTED_OBS] You pick up the pen 1. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[SG_BEGIN op=SEQ] sg2
  [SG_INTENT] Examine pen under desklamp 1 [/SG_INTENT]
  [STEP_BEGIN] sg2.step1
    [ACTION] goto [/ACTION] [ARGS] desklamp 1 [/ARGS]
    [EXPECTED_OBS] You arrive at desklamp 1. [/EXPECTED_OBS]
  [STEP_END]
  [STEP_BEGIN] sg2.step2
    [ACTION] examine [/ACTION] [ARGS] pen 1 [/ARGS]
    [EXPECTED_OBS] You examine the pen 1 under the desklamp. [/EXPECTED_OBS]
  [STEP_END]
[SG_END]
[PLAN_END]""",
    ),
]


def gen_shots() -> int:
    """Few-shot examples in the generation prompt.  5 for the untrained
    planner; SFT checkpoints are trained and run zero-shot (SA_GEN_SHOTS=0),
    which is the paper's A.4.3 template."""
    import os
    return int(os.environ.get("SA_GEN_SHOTS", "5"))


def build_generation_prompt(
    goal: str,
    initial_obs: str,
    available_actions: str = ALFWORLD_ACTION_GRAMMAR,
    n_shots: int = None,
) -> List[Dict[str, str]]:
    """OpenAI-format messages for plan generation (paper A.4.3)."""
    n_shots = gen_shots() if n_shots is None else n_shots
    messages: List[Dict[str, str]] = [
        {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
    ]
    for user_text, plan_text in _FEW_SHOT_EXAMPLES[:n_shots]:
        messages.append({"role": "user", "content": user_text})
        messages.append({"role": "assistant", "content": plan_text})
    user = _make_user(goal=goal, obs=initial_obs, actions=available_actions)
    messages.append({"role": "user", "content": user})
    return messages


# ---------------------------------------------------------------------------
# A.4.3  Repair
#
# For dLLM repair the plan is embedded INLINE in the prompt so the model
# can condition on prefix and suffix simultaneously.  The caller is
# responsible for replacing <editable region> with MASK tokens:
#
#   token_ids = tokenize(build_repair_prompt_prefix(...))
#               + [MASK] * K0
#               + tokenize(build_repair_prompt_suffix(...))
#
# This matches the paper's repair canvas layout:
#   Plan: <prefix> <editable region> <suffix>
# ---------------------------------------------------------------------------

def build_repair_prompt_prefix(
    step_id: str,
    reason: str,
    expected: str,
    observed: str,
    plan_prefix: str,
    evidence: str = "",
) -> str:
    """Text that precedes the MASK span (editable region).

    Tokenise this, then append MASK tokens, then tokenise the suffix from
    build_repair_prompt_suffix().
    """
    ev = f"Execution evidence:\n{evidence}\n" if evidence else ""
    return (
        f"The plan below failed for the same goal.\n"
        f"Selected region: {step_id}; Reason: {reason}\n"
        f"Expected: {expected}; Observed: {observed}\n"
        f"{ev}"
        f"Plan: {plan_prefix}"
    )


def build_repair_prompt_suffix(plan_suffix: str) -> str:
    """Text that follows the MASK span (editable region)."""
    return (
        f"{plan_suffix}\n"
        "Return only corrected content for the editable region; "
        "preserve all other text."
    )


# ---------------------------------------------------------------------------
# A.4.3  History-based failure detector
# ---------------------------------------------------------------------------

FAILURE_DETECTOR_SYSTEM_PROMPT = (
    "Given a goal, structured plan, and execution trace, select the smallest "
    "set of exact step identifiers inconsistent with the observed feedback. "
    "Do not repair; abstain if the trace identifies no defective step."
)


def build_failure_detector_prompt(
    goal: str,
    plan_text: str,
    execution_history: List[dict],
    failure_feedback: str,
) -> List[Dict[str, str]]:
    """OpenAI-format messages for the history-based failure detector (A.4.3)."""
    history_parts = []
    for entry in execution_history:
        step_id  = entry.get("step_id", "")
        action   = entry.get("action", "")
        expected = entry.get("expected_obs", "")
        actual   = entry.get("actual_obs", "")
        history_parts.append(
            f"[{step_id}] action={action!r} expected={expected!r} observed={actual!r}"
        )
    history_str = "; ".join(history_parts) if history_parts else "(none)"

    user = (
        f"Goal: {goal}; Current plan: {plan_text}\n"
        f"Execution history: {history_str}; Failure feedback: {failure_feedback}\n"
        "Return exactly: "
        "REPLAN_NEEDED: <yes or no>; "
        "STEP_IDS: <comma-separated step identifiers; empty if no>; "
        "REASON: <brief explanation grounded only in the execution trace>."
    )
    return [
        {"role": "system", "content": FAILURE_DETECTOR_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
