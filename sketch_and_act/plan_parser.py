"""
Plan parser for Plan-and-Patch.

Parses structured plan text into StructuredPlan objects. Handles:
- Full plans with [PLAN_BEGIN]...[PLAN_END]
- Nested subgoals and leaf steps
- Malformed plans (returns None gracefully)

Also provides plan_to_text() for serializing StructuredPlan → string.
"""
from __future__ import annotations
import re
import logging
from typing import Optional

from .plan_representation import StructuredPlan, Subgoal, LeafStep

logger = logging.getLogger(__name__)


def _extract_tag(text: str, tag: str) -> Optional[str]:
    """Extract content between [TAG] and [/TAG], returning None if not found."""
    pattern = rf'\[{re.escape(tag)}\](.*?)\[/{re.escape(tag)}\]'
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def _parse_step(step_block: str, step_id: str) -> Optional[LeafStep]:
    """Parse a single STEP_BEGIN...STEP_END block into a LeafStep."""
    try:
        action = _extract_tag(step_block, "ACTION") or ""
        args = _extract_tag(step_block, "ARGS") or ""
        expected_obs = _extract_tag(step_block, "EXPECTED_OBS") or ""
        return LeafStep(
            step_id=step_id.strip(),
            action=action.strip(),
            args=args.strip(),
            expected_obs=expected_obs.strip(),
        )
    except Exception as e:
        logger.warning(f"Failed to parse step block for {step_id!r}: {e}")
        return None


def _parse_subgoal(sg_block: str, sg_id: str, op: str) -> Optional[Subgoal]:
    """Parse a SG_BEGIN...SG_END block into a Subgoal with its LeafSteps."""
    try:
        intent = _extract_tag(sg_block, "SG_INTENT") or ""

        # Find all STEP_BEGIN blocks and their step_ids.
        # Tolerates:
        #   [STEP_BEGIN] / [STEP BEGIN]  (underscore or space)
        #   [STEP_END]   / [/STEP_END]  / [STEP END]
        step_pattern = re.compile(
            r'\[STEP[_ ]BEGIN\]\s*(\S+)(.*?)\[/?STEP[_ ]END\]',
            re.DOTALL
        )
        steps = []
        for m in step_pattern.finditer(sg_block):
            step_id = m.group(1).strip()
            step_body = m.group(2)
            step = _parse_step(step_body, step_id)
            if step is not None:
                steps.append(step)

        return Subgoal(
            sg_id=sg_id.strip(),
            intent=intent,
            op=op.strip(),
            steps=steps,
        )
    except Exception as e:
        logger.warning(f"Failed to parse subgoal {sg_id!r}: {e}")
        return None


def parse_plan(plan_text: str) -> Optional[StructuredPlan]:
    """Parse a structured plan string into a StructuredPlan object.

    Handles the format:
        [PLAN_BEGIN]
        [GOAL] ... [/GOAL]
        [THINK] ... [/THINK]   (optional)
        [SG_BEGIN op=SEQ] sg1
          ...
        [SG_END]
        ...
        [PLAN_END]

    Returns None if the plan cannot be parsed.
    """
    if not plan_text:
        return None

    try:
        # Extract plan body between [PLAN_BEGIN] and [PLAN_END].
        # Also handle truncated end tags: [PLAN_END (missing ]) or end-of-string.
        plan_match = re.search(
            r'\[PLAN_BEGIN\](.*?)(?:\[PLAN_END\]?)',
            plan_text,
            re.DOTALL
        )
        if plan_match and plan_match.group(1).strip():
            plan_body = plan_match.group(1)
        else:
            # Try to grab everything after [PLAN_BEGIN]
            after_begin = re.search(r'\[PLAN_BEGIN\](.*)', plan_text, re.DOTALL)
            plan_body = after_begin.group(1) if after_begin else plan_text

        goal = _extract_tag(plan_body, "GOAL") or ""
        think = _extract_tag(plan_body, "THINK") or ""

        # Find all SG_BEGIN positions (handles nested/flat, missing [SG_END]).
        # Strategy: split plan_body at every [SG_BEGIN ...] header; each
        # subgoal body runs until the next [SG_BEGIN or [PLAN_END or EOS.
        # This flattens accidentally-nested subgoals into sequential ones.
        # Tolerates [SG_BEGIN] and [SG BEGIN] (space vs underscore).
        sg_header_pattern = re.compile(
            r'\[SG[_ ]BEGIN(?:\s+op=(\w+))?\]\s*(\S+)',
        )
        headers = [
            (m.start(), m.end(), m.group(1) or "SEQ", m.group(2).strip())
            for m in sg_header_pattern.finditer(plan_body)
        ]

        # Determine end-of-plan boundary
        plan_end_pos = len(plan_body)
        plan_end_match = re.search(r'\[PLAN_END', plan_body)
        if plan_end_match:
            plan_end_pos = plan_end_match.start()

        subgoals = []
        for i, (hdr_start, hdr_end, op, sg_id) in enumerate(headers):
            # Body ends at the next [SG_BEGIN header or [PLAN_END / EOS
            if i + 1 < len(headers):
                body_end = headers[i + 1][0]
            else:
                body_end = plan_end_pos
            sg_body = plan_body[hdr_end:body_end]
            sg = _parse_subgoal(sg_body, sg_id, op)
            if sg is not None and sg.steps:
                subgoals.append(sg)

        if not goal and not subgoals:
            logger.warning("Plan has no goal and no subgoals — may be malformed")

        return StructuredPlan(
            goal=goal,
            think=think,
            subgoals=subgoals,
            raw_text=plan_text,
        )

    except Exception as e:
        logger.warning(f"Failed to parse plan: {e}")
        return None


def plan_to_text(plan: StructuredPlan) -> str:
    """Serialize a StructuredPlan to the structured plan text format.

    This is the canonical serializer; uses the plan's to_text() method.
    The resulting text can be re-parsed with parse_plan().
    """
    return plan.to_text()


def extract_plan_from_response(response: str) -> str:
    """Extract the plan block from a raw model response.

    Handles:
    - Markdown code fences (```plan ... ```)
    - Extra text before/after [PLAN_BEGIN]...[PLAN_END]
    - Truncated [PLAN_END without closing ]
    - Degenerate trailing tokens (] ] ] ...) after the plan body
    """
    # Strip markdown code fences first
    response = re.sub(r'```[a-zA-Z]*\n?', '', response)
    response = re.sub(r'\n?```', '', response)

    # Truncate runaway ']' sequences: more than 3 consecutive ` ]` patterns
    response = re.sub(r'(\s*\]\s*){4,}', ' ]', response)

    # Try exact match first (with closing ])
    plan_match = re.search(
        r'(\[PLAN_BEGIN\].*?\[PLAN_END\])',
        response,
        re.DOTALL,
    )
    if plan_match:
        return plan_match.group(1).strip()

    # Truncated: model generated [PLAN_END without ]
    trunc_match = re.search(
        r'(\[PLAN_BEGIN\].*?\[PLAN_END)',
        response,
        re.DOTALL,
    )
    if trunc_match:
        return trunc_match.group(1).strip() + "]"

    # No [PLAN_END] at all — grab everything after [PLAN_BEGIN]
    begin_match = re.search(r'(\[PLAN_BEGIN\].*)', response, re.DOTALL)
    if begin_match:
        return begin_match.group(1).strip()

    return response.strip()
