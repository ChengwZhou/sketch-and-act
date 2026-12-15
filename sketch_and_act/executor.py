"""
ALFWorld Plan Executor for Plan-and-Patch.

Executes a StructuredPlan against an ALFWorld environment:
- Iterates leaf steps in order across all subgoals
- Converts plan action+args to ALFWorld action strings
- Records execution history (step_id, action, expected_obs, actual_obs)
- Returns an ExecutionResult with full trace and failure info

Paper constraints (Section 4):
- Max 60 leaf steps per episode
- Max 1000 episode tokens budget (tracked but not enforced here —
  the planner controls token budget)
"""
from __future__ import annotations
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from .plan_representation import StructuredPlan, LeafStep

logger = logging.getLogger(__name__)

# ALFWorld success signal substrings
_SUCCESS_STRINGS = ["task accomplished", "congratulations", "you won"]
# ALFWorld failure / nothing happens substrings
_FAILURE_STRINGS = [
    "nothing happens",
    "you can't",
    "you cannot",
    "i don't understand",
    "that's not something you need to do",
]


@dataclass
class StepRecord:
    """Record of one executed leaf step."""
    step_id: str
    plan_action: str       # action keyword from plan (e.g. "goto")
    plan_args: str         # args from plan (e.g. "countertop 1")
    alfworld_action: str   # actual string sent to env (e.g. "go to countertop 1")
    expected_obs: str      # expected observation from plan
    actual_obs: str        # observation returned by env
    reward: float          # reward returned by env.step()
    done: bool             # done flag from env.step()
    obs_match: bool        # True if actual_obs matches expected_obs heuristically
    token: int = 0         # reserved for token budget tracking
    kind: str = "plan"     # "plan" | "recover" (explore mode)


@dataclass
class ExecutionResult:
    """Result of executing a plan against an ALFWorld environment.

    Attributes:
        success:          True if the task was completed (done=True, reward>=1).
        progress_rate:    Final progress/reward score.
        steps_taken:      Number of leaf steps executed.
        history:          Ordered list of StepRecord objects.
        failure_step_id:  Step ID of the first failing step (or None).
        failure_obs:      Actual observation at the point of failure (or None).
        exit_reason:      "success", "max_steps", "parse_error", or "env_error".
        latency:          Wall-clock time in seconds for execution.
    """
    success: bool
    progress_rate: float
    steps_taken: int
    history: List[StepRecord] = field(default_factory=list)
    failure_step_id: Optional[str] = None
    failure_obs: Optional[str] = None
    exit_reason: str = "max_steps"
    latency: float = 0.0
    world_summary: str = ""   # explore mode: what the agent has observed


class ALFWorldExecutor:
    """Executes a StructuredPlan against an ALFWorld environment.

    Args:
        max_steps:          Maximum number of leaf steps to execute (paper: 60).
        strict_match:       If True, check obs_match strictly (exact substring);
                            if False, use soft heuristic matching.
        action_translator:  Optional object with a ``translate_action(action,
                            args, observation)`` method (e.g. QwenAgent).
                            When provided, the LLM converts each plan step to
                            an ALFWorld command instead of the rule-based mapping.
    """

    def __init__(
        self,
        max_steps: int = 60,
        strict_match: bool = False,
        action_translator: Optional[Any] = None,
        snap_to_admissible: bool = True,
        explore: bool = False,
    ) -> None:
        self.max_steps = max_steps
        self.strict_match = strict_match
        self.action_translator = action_translator
        self.snap_to_admissible = snap_to_admissible
        # explore=True: closed-loop recovery (see explorer.py). max_steps then
        # bounds env actions per attempt (plan steps + recovery actions).
        self.explore = explore
        from .prompts.alfworld_prompts import ALFWORLD_ENV_GRAMMAR
        self.env_grammar = ALFWORLD_ENV_GRAMMAR

    # ------------------------------------------------------------------ #
    # Main execution entry point                                          #
    # ------------------------------------------------------------------ #

    def execute(
        self,
        plan: StructuredPlan,
        env: Any,
        reset: bool = False,
        initial_obs: str = "",
        goal: str = "",
        plan_text: str = "",
        action_grammar: str = "",
    ) -> ExecutionResult:
        """Execute a StructuredPlan step-by-step against ALFWorld.

        Args:
            plan:          The StructuredPlan to execute.
            env:           An ALFWorld environment object with a .step() method.
            reset:         If True, call env.reset() before executing.
            initial_obs:   Initial observation (used when reset=True to re-init).
            goal:          Task goal string — forwarded to LLM action translator.
            plan_text:     Full serialised plan text — forwarded to LLM translator.
            action_grammar: Available action grammar — forwarded to LLM translator.

        Returns:
            ExecutionResult with full trace and outcome.
        """
        if reset:
            try:
                ob, info = env.reset()
                logger.debug(f"[executor] Environment reset. Obs: {ob}")
            except Exception as e:
                logger.warning(f"[executor] env.reset() failed: {e}")

        if not action_grammar:
            from .prompts.alfworld_prompts import ALFWORLD_ACTION_GRAMMAR
            action_grammar = ALFWORLD_ACTION_GRAMMAR

        steps = plan.all_steps()
        if not steps:
            logger.warning("[executor] Plan has no leaf steps")
            return ExecutionResult(
                success=False,
                progress_rate=0.0,
                steps_taken=0,
                exit_reason="parse_error",
            )

        history: List[StepRecord] = []
        history_dicts: List[dict] = []  # dict view forwarded to LLM action translator
        failure_step_id: Optional[str] = None
        failure_obs: Optional[str] = None
        t_start = time.time()
        # Mutable episode state shared with the env-step helper below.
        st = {"reward": 0.0, "done": False, "obs": initial_obs,
              "exit": "max_steps", "n_env": 0}

        def admissible() -> List[str]:
            return list(getattr(env, "admissible_commands", None) or [])

        world = explorer = None
        if self.explore:
            from .explorer import World, Explorer
            world = World(initial_obs, admissible())

        def do(action: str, step: LeafStep, kind: str = "plan") -> StepRecord:
            """One env.step(), recorded in history and the world model."""
            try:
                observation, reward, done, _info = env.step(action)
            except Exception as e:
                logger.warning(f"[executor] env.step() raised: {e}")
                observation, reward, done = str(e), 0.0, False
                st["exit"] = "env_error"
            st.update(reward=reward, done=done, obs=observation)
            st["n_env"] += 1
            if world is not None:
                world.update(action, observation)
            if kind == "plan":
                expected = step.expected_obs
                obs_match = self._check_obs_match(expected, observation)
            else:  # recovery actions have no plan expectation
                expected = ""
                obs_match = not self._is_hard_failure(observation)
            history_dicts.append({
                "step_id": step.step_id, "action": action,
                "expected_obs": expected, "actual_obs": observation,
                "success": obs_match,
            })
            rec = StepRecord(
                step_id=step.step_id, plan_action=step.action, plan_args=step.args,
                alfworld_action=action, expected_obs=expected,
                actual_obs=observation, reward=float(reward), done=bool(done),
                obs_match=obs_match, kind=kind,
            )
            history.append(rec)
            logger.info(
                f"[executor]   {'' if kind == 'plan' else '(recover) '}"
                f"{action!r} -> {observation[:120]!r}"
            )
            return rec

        def finished() -> bool:
            return bool(st["done"]) and self._is_success(st["obs"], float(st["reward"]))

        if self.explore:
            cur_step = {"s": steps[0]}
            explorer = Explorer(
                world,
                do=lambda a: do(a, cur_step["s"], kind="recover").actual_obs,
                budget_left=lambda: self.max_steps - st["n_env"],
                admissible=admissible,
                finished=finished,
            )

        for i, step in enumerate(steps):
            budget_used = st["n_env"] if self.explore else i
            if budget_used >= self.max_steps:
                logger.info(f"[executor] Reached max_steps={self.max_steps}")
                break

            raw_action = self._convert_action(
                step,
                st["obs"],
                goal=goal,
                plan_text=plan_text,
                action_grammar=self.env_grammar,
                history_dicts=history_dicts,
            )
            alfworld_action = self._ground_action(raw_action, admissible())
            if explorer is not None:
                cur_step["s"] = step
                norm = explorer.normalize(alfworld_action)
                if norm is None:
                    logger.info(f"[executor] Step [{step.step_id}]: skip no-op {alfworld_action!r}")
                    continue
                alfworld_action = norm
            if alfworld_action != raw_action:
                logger.info(f"[executor]   grounded {raw_action!r} -> {alfworld_action!r}")
            logger.info(f"[executor] Step {i+1}/{len(steps)} [{step.step_id}]: {alfworld_action!r}")

            record = do(alfworld_action, step)
            rec_idx = len(history) - 1
            if finished():
                st["exit"] = "success"
                break

            failed = self._is_hard_failure(record.actual_obs)
            if failed and explorer is not None:
                if explorer.recover(alfworld_action):
                    # intent achieved via recovery: don't flag this step
                    record.obs_match = True
                    failed = False
                    history_dicts[rec_idx]["success"] = True
                if finished():
                    st["exit"] = "success"
                    break

            # Detect first failure step for later repair
            if failure_step_id is None and not record.obs_match and failed:
                failure_step_id = step.step_id
                failure_obs = record.actual_obs

        latency = time.time() - t_start
        success = st["exit"] == "success" or finished()

        return ExecutionResult(
            success=success,
            progress_rate=float(st["reward"]),
            steps_taken=len(history),
            history=history,
            failure_step_id=failure_step_id,
            failure_obs=failure_obs,
            exit_reason="success" if success else st["exit"],
            latency=latency,
            world_summary=world.summary() if world is not None else "",
        )

    # ------------------------------------------------------------------ #
    # Action grounding                                                    #
    # ------------------------------------------------------------------ #

    @staticmethod
    def canonicalize_action(action: str) -> str:
        """Rewrite plan-style shorthand into ALFWorld's literal syntax."""
        a = action.strip().strip("`'\".").strip()
        a = re.sub(r"^(action:\s*)", "", a, flags=re.I)
        a = re.sub(r"\s+", " ", a).lower()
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

    @staticmethod
    def _match_place_grammar(a: str, admissible: Optional[List[str]]) -> str:
        """ALFWorld has two spellings of the placing command: older game data
        (AgentBoard's) accepts only 'put X in/on Y', newer data (the expert
        trajectories the SFT references come from) uses 'move X to Y'.  Rewrite
        to whichever the current game accepts; without admissible commands,
        default to 'put' (the evaluation environment's grammar)."""
        m = re.match(r"^move (.+?) to (.+)$", a)
        if m:
            if admissible and any(c.startswith("move ") for c in admissible):
                return a
            return f"put {m.group(1)} in/on {m.group(2)}"
        m = re.match(r"^put (.+?) in/on (.+)$", a)
        if m and admissible and any(c.startswith("move ") for c in admissible) \
                and not any(c.startswith("put ") for c in admissible):
            return f"move {m.group(1)} to {m.group(2)}"
        return a

    def _ground_action(self, action: str, admissible: Optional[List[str]]) -> str:
        """Canonicalise, then snap to an admissible command with the same verb
        when the canonical form is a near miss (e.g. missing object number).
        Never changes the verb, so a genuinely impossible action stays invalid."""
        from .envs import is_alfworld, spec
        if not is_alfworld():
            S = spec()
            return S.ground(action, admissible) if self.snap_to_admissible else S.canonicalize(action)
        a = self.canonicalize_action(action)
        a = self._match_place_grammar(a, admissible)
        if not self.snap_to_admissible or not admissible or a in admissible:
            return a
        import difflib
        verb = a.split(" ")[0]
        if verb == "go":
            verb = "go to"
        same_verb = [c for c in admissible if c.startswith(verb + " ")]
        if not same_verb:
            return a
        best = difflib.get_close_matches(a, same_verb, n=1, cutoff=0.85)
        return best[0] if best else a

    # ------------------------------------------------------------------ #
    # Action conversion                                                   #
    # ------------------------------------------------------------------ #

    def _convert_action(
        self,
        step: LeafStep,
        current_obs: str = "",
        goal: str = "",
        plan_text: str = "",
        action_grammar: str = "",
        history_dicts: Optional[List[dict]] = None,
    ) -> str:
        """Convert a LeafStep to an ALFWorld action string.

        When an action_translator (e.g. QwenAgent) is set, it uses
        ``generate_action()`` (paper A.4.2 full-context executor) if available,
        falling back to the legacy ``translate_action()`` interface, then to
        the rule-based mapping.
        """
        if self.action_translator is not None:
            # Paper A.4.2: generate_action() receives goal, plan, history,
            # current obs, and action grammar → generates one action.
            gen_fn = getattr(self.action_translator, "generate_action", None)
            if gen_fn is not None:
                try:
                    return gen_fn(
                        goal=goal,
                        plan_text=plan_text,
                        execution_history=history_dicts or [],
                        current_obs=current_obs,
                        action_grammar=action_grammar,
                        current_step_id=step.step_id,
                        current_step_action=step.action,
                        current_step_args=step.args,
                    )
                except Exception as e:
                    logger.warning(
                        "[executor] generate_action failed (%s); trying translate_action", e
                    )
            # Legacy fallback
            translate_fn = getattr(self.action_translator, "translate_action", None)
            if translate_fn is not None:
                try:
                    return translate_fn(step.action, step.args, current_obs)
                except Exception as e:
                    logger.warning(
                        "[executor] translate_action failed (%s); falling back to rule-based", e
                    )
        from .envs import is_alfworld, spec
        if not is_alfworld():
            return spec().leaf_to_cmd(step.action, step.args)
        return step.to_alfworld_action()

    # ------------------------------------------------------------------ #
    # Observation matching                                                #
    # ------------------------------------------------------------------ #

    def _check_obs_match(self, expected: str, actual: str) -> bool:
        """Heuristically check if the actual obs matches the expected obs.

        Uses soft matching: checks if key nouns from expected appear in actual.
        """
        if not expected:
            return True  # No expectation → assume OK

        expected_lower = expected.lower().strip()
        actual_lower = actual.lower().strip()

        # Exact substring match
        if expected_lower in actual_lower:
            return True

        if self.strict_match:
            return False

        # Soft: check word overlap (> 50% of expected content words in actual)
        # Remove common stop words for better signal
        _STOP = {"a", "an", "the", "is", "are", "at", "or", "in", "on", "you",
                 # predicate words of the abstract EXPECTED_OBS (sft/plans.expected_obs)
                 "agent", "facing", "holding", "examining"}
        expected_words = {
            w for w in re.findall(r'\w+', expected_lower)
            if w not in _STOP and len(w) > 2
        }
        if not expected_words:
            return True
        matched = sum(1 for w in expected_words if w in actual_lower)
        return matched / len(expected_words) >= 0.5

    def _is_success(self, observation: str, reward: float) -> bool:
        """Check if the environment signals task success."""
        if reward >= 1.0:
            return True
        obs_lower = observation.lower()
        return any(s in obs_lower for s in _SUCCESS_STRINGS)

    def _is_hard_failure(self, observation: str) -> bool:
        """Check if the observation signals an irrecoverable action failure."""
        from .envs import is_alfworld, spec
        if not is_alfworld():
            return spec().is_hard_failure(observation)
        obs_lower = observation.lower()
        return any(s in obs_lower for s in _FAILURE_STRINGS)

    # ------------------------------------------------------------------ #
    # Progress rate computation                                           #
    # ------------------------------------------------------------------ #

    @staticmethod
    def compute_progress_rate(result: ExecutionResult, total_steps: int) -> float:
        """Compute the fraction of steps that completed successfully.

        This is an approximation; ALFWorld's official progress rate is
        returned by env.step() as the reward signal.
        """
        if total_steps == 0:
            return 0.0
        successful_steps = sum(1 for r in result.history if r.obs_match)
        return successful_steps / total_steps
