"""
Model backends for Plan-and-Patch.

Provides planners backed by diffusion language models:
- BasePlanner: abstract interface (no torch dependency)
- DreamPlanner: DreamReasoner-8B (requires torch + transformers)
- LLaDAPlanner: LLaDA-8B-Instruct (requires torch + transformers)
- DDPPlannerWrapper: multi-GPU wrapper (requires torch)

Imports of DreamPlanner and LLaDAPlanner are deferred to avoid hard
failures in environments without GPU/torch installed.  Import them
directly when needed:
    from sketch_and_act.models.dream_planner import DreamPlanner
    from sketch_and_act.models.llada_planner import LLaDAPlanner
"""
from .base_planner import BasePlanner

__all__ = ["BasePlanner"]

# Lazy imports — only available when torch + transformers are installed
try:
    from .dream_planner import DreamPlanner
    from .llada_planner import LLaDAPlanner
    __all__ += ["DreamPlanner", "LLaDAPlanner"]
except ImportError:
    pass
