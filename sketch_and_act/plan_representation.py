"""
Plan data structures for Plan-and-Patch.

Implements the hierarchical plan representation used in the paper:
- StructuredPlan: top-level container with goal, think, and subgoals
- Subgoal: a named subgoal with sequential (op=SEQ) or parallel steps
- LeafStep: a single executable action with args and expected observation
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class LeafStep:
    """A single executable leaf step in the plan.

    Attributes:
        step_id:     Unique identifier, e.g. "sg1.step1"
        action:      Action keyword, e.g. "goto", "take", "put"
        args:        Arguments to the action, e.g. "countertop 1"
        expected_obs: Expected observation after executing the action
    """
    step_id: str
    action: str
    args: str
    expected_obs: str

    def to_text(self) -> str:
        """Serialize step to structured plan text."""
        lines = [
            f"  [STEP_BEGIN] {self.step_id}",
            f"    [ACTION] {self.action} [/ACTION] [ARGS] {self.args} [/ARGS]",
            f"    [EXPECTED_OBS] {self.expected_obs} [/EXPECTED_OBS]",
            "  [STEP_END]",
        ]
        return "\n".join(lines)

    def to_alfworld_action(self) -> str:
        """Convert plan action+args to ALFWorld action string.

        Handles canonical mapping from plan action keywords to ALFWorld strings.
        """
        action = self.action.strip().lower()
        args = self.args.strip()
        mapping = {
            "goto": f"go to {args}",
            "go to": f"go to {args}",
            "take": f"take {args}",
            "put": f"put {args}",
            "open": f"open {args}",
            "close": f"close {args}",
            "clean": f"clean {args}",
            "heat": f"heat {args}",
            "cool": f"cool {args}",
            "examine": f"examine {args}",
        }
        return mapping.get(action, f"{action} {args}")


@dataclass
class Subgoal:
    """A subgoal containing a sequence of leaf steps.

    Attributes:
        sg_id:    Identifier, e.g. "sg1"
        intent:   Natural language description of the subgoal
        op:       Operation type, default "SEQ" (sequential)
        steps:    List of leaf steps under this subgoal
    """
    sg_id: str
    intent: str
    op: str = "SEQ"
    steps: List[LeafStep] = field(default_factory=list)

    def to_text(self) -> str:
        """Serialize subgoal to structured plan text."""
        lines = [f"[SG_BEGIN op={self.op}] {self.sg_id}"]
        if self.intent:
            lines.append(f"  [SG_INTENT] {self.intent} [/SG_INTENT]")
        for step in self.steps:
            lines.append(step.to_text())
        lines.append("[SG_END]")
        return "\n".join(lines)

    def get_step(self, step_id: str) -> Optional[LeafStep]:
        """Retrieve a step by its step_id."""
        for step in self.steps:
            if step.step_id == step_id:
                return step
        return None

    def all_steps(self) -> List[LeafStep]:
        """Return all leaf steps in this subgoal."""
        return list(self.steps)


@dataclass
class StructuredPlan:
    """Top-level structured plan container.

    Attributes:
        goal:     Natural language task goal
        think:    Optional chain-of-thought reasoning
        subgoals: Ordered list of Subgoal objects
        raw_text: Original plan text (preserved for repair)
    """
    goal: str
    think: str = ""
    subgoals: List[Subgoal] = field(default_factory=list)
    raw_text: str = ""

    def to_text(self) -> str:
        """Serialize plan to structured plan text."""
        lines = ["[PLAN_BEGIN]"]
        lines.append(f"[GOAL] {self.goal} [/GOAL]")
        if self.think:
            lines.append(f"[THINK] {self.think} [/THINK]")
        for sg in self.subgoals:
            lines.append(sg.to_text())
        lines.append("[PLAN_END]")
        return "\n".join(lines)

    def all_steps(self) -> List[LeafStep]:
        """Return all leaf steps across all subgoals in order."""
        steps = []
        for sg in self.subgoals:
            steps.extend(sg.all_steps())
        return steps

    def get_step(self, step_id: str) -> Optional[LeafStep]:
        """Retrieve a step by step_id from any subgoal."""
        for sg in self.subgoals:
            step = sg.get_step(step_id)
            if step is not None:
                return step
        return None

    def get_step_span(self, step_id: str) -> Tuple[int, int]:
        """Return (start, end) character positions of a step block in raw_text.

        Used for selecting the repair region. Returns (-1, -1) if not found.
        """
        text = self.raw_text if self.raw_text else self.to_text()
        # Match the full STEP_BEGIN...STEP_END block for this step_id
        import re
        # Escape the step_id for regex
        escaped_id = re.escape(step_id)
        pattern = rf'\[STEP_BEGIN\]\s+{escaped_id}.*?\[STEP_END\]'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.start(), match.end()
        return -1, -1

    def get_subgoal_span(self, sg_id: str) -> Tuple[int, int]:
        """Return (start, end) character positions of a subgoal block in raw_text."""
        text = self.raw_text if self.raw_text else self.to_text()
        import re
        escaped_id = re.escape(sg_id)
        pattern = rf'\[SG_BEGIN[^\]]*\]\s+{escaped_id}.*?\[SG_END\]'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            return match.start(), match.end()
        return -1, -1

    def get_prefix_suffix(self, step_id: str) -> Tuple[str, str, str]:
        """Split raw_text into (prefix, region, suffix) around a step.

        Returns the text before the step, the step text itself, and the text after.
        Raises ValueError if step_id not found.
        """
        start, end = self.get_step_span(step_id)
        if start == -1:
            raise ValueError(f"Step {step_id!r} not found in plan text")
        text = self.raw_text if self.raw_text else self.to_text()
        return text[:start], text[start:end], text[end:]

    def num_steps(self) -> int:
        """Total number of leaf steps in the plan."""
        return sum(len(sg.steps) for sg in self.subgoals)
