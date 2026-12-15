"""
Plan-and-Patch: Diffusion Language Models for Agentic Planning.

Implementation of the Plan-and-Patch framework from the paper:
"Plan-and-Patch: Diffusion Language Models for Agentic Planning"

Key components:
- Structured plan representation
- dLLM-based plan generation (DreamReasoner, LLaDA)
- Plan repair via infilling
- ALFWorld evaluation
"""
from .plan_representation import StructuredPlan, Subgoal, LeafStep
from .plan_parser import parse_plan, plan_to_text
from .pipeline import PlanAndPatchPipeline

__all__ = [
    "StructuredPlan", "Subgoal", "LeafStep",
    "parse_plan", "plan_to_text",
    "PlanAndPatchPipeline",
]
