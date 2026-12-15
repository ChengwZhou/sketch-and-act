"""
Plan-and-Patch pipeline.

Implements the complete Plan-and-Patch loop from the paper:
1. Generate a structured plan using a dLLM
2. Execute the plan step-by-step in ALFWorld
3. On failure, detect the failing step and select a repair region
4. The dLLM infills the repair region (prefix/suffix preserved)
5. Reset the environment to its initial state and re-execute the repaired plan

Paper evaluation protocol (Section 4):
- 134 ALFWorld test tasks
- Max 60 leaf steps per execution attempt
- Each failed plan gets exactly 1 repair attempt
- Re-execution starts from the initial env state (env.reset())
"""
from __future__ import annotations
import logging
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .plan_parser import parse_plan, extract_plan_from_response
from .executor import ALFWorldExecutor, ExecutionResult
from .failure_detector import FailureDetector, FailureInfo

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Result of running Plan-and-Patch on a single task.

    Attributes:
        task_id:           Identifier for the task (e.g. "alfworld_42").
        goal:              Natural language task goal.
        success:           True if the task was completed.
        progress_rate:     Final ALFWorld reward/progress score.
        steps_taken:       Number of leaf steps executed in the final run.
        plan_text:         The plan used in the final (possibly repaired) run.
        initial_plan_text: The plan from the initial generation attempt.
        repair_attempted:  True if a repair was triggered.
        repair_success:    True if the repaired plan succeeded.
        execution_history: Full step-by-step trace from the final run.
        failure_info:      FailureInfo from the detector (if repair attempted).
        latency_generate:  Time (s) spent generating the initial plan.
        latency_execute:   Time (s) spent in plan execution (excluding repair).
        latency_repair:    Time (s) spent in repair (0 if no repair).
        latency_total:     Total wall-clock time for the full episode.
        exit_reason:       "success", "max_steps", "parse_error", or "env_error".
    """
    task_id: str
    goal: str
    success: bool
    progress_rate: float
    steps_taken: int
    plan_text: str
    initial_plan_text: str = ""
    repair_attempted: bool = False
    repair_success: bool = False
    execution_history: List[dict] = field(default_factory=list)
    failure_info: Optional[dict] = None
    latency_generate: float = 0.0
    latency_execute: float = 0.0
    latency_repair: float = 0.0
    latency_total: float = 0.0
    exit_reason: str = "max_steps"

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dict."""
        return {
            "task_id": self.task_id,
            "goal": self.goal,
            "success": self.success,
            "progress_rate": self.progress_rate,
            "steps_taken": self.steps_taken,
            "plan_text": self.plan_text,
            "initial_plan_text": self.initial_plan_text,
            "repair_attempted": self.repair_attempted,
            "repair_success": self.repair_success,
            "execution_history": self.execution_history,
            "failure_info": self.failure_info,
            "latency_generate": round(self.latency_generate, 3),
            "latency_execute": round(self.latency_execute, 3),
            "latency_repair": round(self.latency_repair, 3),
            "latency_total": round(self.latency_total, 3),
            "exit_reason": self.exit_reason,
        }


class PlanAndPatchPipeline:
    """Main Plan-and-Patch pipeline.

    Args:
        planner:              A BasePlanner instance (DreamPlanner or LLaDAPlanner).
        executor:             An ALFWorldExecutor instance.
        failure_detector:     A FailureDetector instance.
        max_repair_attempts:  Max repair cycles per episode (paper: 1).
        available_actions:    Action grammar string passed to the planner.
    """

    def __init__(
        self,
        planner: Any,
        executor: ALFWorldExecutor,
        failure_detector: FailureDetector,
        max_repair_attempts: int = 1,
        available_actions: str = "",
        online_runner: Optional[Any] = None,
    ) -> None:
        self.online_runner = online_runner   # Idea B (OnlinePatchRunner) or None
        self.planner = planner
        self.executor = executor
        self.failure_detector = failure_detector
        self.max_repair_attempts = max_repair_attempts

        if not available_actions:
            from .prompts.alfworld_prompts import ALFWORLD_ACTION_GRAMMAR
            self.available_actions = ALFWORLD_ACTION_GRAMMAR
        else:
            self.available_actions = available_actions

    # ------------------------------------------------------------------ #
    # Main entry point                                                    #
    # ------------------------------------------------------------------ #

    def run(
        self,
        goal: str,
        initial_obs: str,
        env: Any,
        task_id: str = "unknown",
        available_actions: str = "",
    ) -> PipelineResult:
        """Execute Plan-and-Patch for one episode.

        Args:
            goal:              Natural language task goal.
            initial_obs:       Initial environment observation.
            env:               ALFWorld environment object.
            task_id:           Identifier for this task instance.
            available_actions: Action grammar (overrides constructor value if set).

        Returns:
            PipelineResult with all metrics and trace data.
        """
        actions_str = available_actions or self.available_actions
        t_episode_start = time.time()

        # ----------------------------------------------------------------
        # Step 1: Generate plan
        # ----------------------------------------------------------------
        logger.info(f"[pipeline] [{task_id}] Generating plan for goal: {goal!r}")
        t0 = time.time()
        try:
            raw_plan = self.planner.generate_plan(goal, initial_obs, actions_str)
        except Exception as e:
            logger.error(f"[pipeline] [{task_id}] Plan generation failed: {e}")
            return PipelineResult(
                task_id=task_id,
                goal=goal,
                success=False,
                progress_rate=0.0,
                steps_taken=0,
                plan_text="",
                exit_reason="parse_error",
                latency_total=time.time() - t_episode_start,
            )
        latency_generate = time.time() - t0

        initial_plan_text = raw_plan
        plan = parse_plan(raw_plan)
        if plan is None or plan.num_steps() == 0:
            logger.warning(
                f"[pipeline] [{task_id}] Failed to parse plan or plan has no steps"
            )
            return PipelineResult(
                task_id=task_id,
                goal=goal,
                success=False,
                progress_rate=0.0,
                steps_taken=0,
                plan_text=raw_plan,
                initial_plan_text=raw_plan,
                latency_generate=latency_generate,
                exit_reason="parse_error",
                latency_total=time.time() - t_episode_start,
            )
        logger.info(
            f"[pipeline] [{task_id}] Plan generated: "
            f"{plan.num_steps()} steps across {len(plan.subgoals)} subgoal(s)"
        )

        # Idea A needs the prompt context to build its scoring canvas
        if hasattr(self.failure_detector, "blame_context"):
            self.failure_detector.blame_context = {
                "initial_obs": initial_obs, "actions": actions_str,
                "gamefile": getattr(env, "current_gamefile", None)}
        prior_cost = self._precompute_prior(goal, initial_obs, actions_str, plan)

        # ----------------------------------------------------------------
        # Idea B: online patching replaces execute -> detect -> reset -> repair
        # ----------------------------------------------------------------
        if self.online_runner is not None:
            res = self.online_runner.run(plan, env, goal, initial_obs, actions_str)
            patches = getattr(res, "patches", [])
            out = self._make_result(
                task_id=task_id, goal=goal, exec_result=res,
                plan_text=getattr(res, "final_plan_text", raw_plan),
                initial_plan_text=initial_plan_text,
                latency_generate=latency_generate,
                latency_execute=res.latency - sum(p.latency for p in patches),
                latency_repair=sum(p.latency for p in patches),
                latency_total=time.time() - t_episode_start,
                repair_attempted=bool(patches),
                repair_success=bool(patches) and res.success,
            )
            out.failure_info = {"patches": [p.__dict__ for p in patches]}
            return out

        # ----------------------------------------------------------------
        # Step 2: Execute plan
        # ----------------------------------------------------------------
        logger.info(f"[pipeline] [{task_id}] Executing initial plan")
        exec_result = self.executor.execute(
            plan, env, reset=False, initial_obs=initial_obs,
            goal=goal, plan_text=raw_plan, action_grammar=actions_str,
        )
        latency_execute = exec_result.latency
        all_runs = [[{"action": r.alfworld_action, "actual_obs": r.actual_obs}
                     for r in exec_result.history]]
        init_cost = {"env_steps": len(exec_result.history), "t_exec": round(exec_result.latency, 3),
                     "progress": float(getattr(exec_result, "progress_rate", 0.0) or 0.0)}

        if exec_result.success:
            logger.info(f"[pipeline] [{task_id}] Initial plan SUCCEEDED")
            return self._make_result(
                task_id=task_id,
                goal=goal,
                exec_result=exec_result,
                plan_text=raw_plan,
                initial_plan_text=initial_plan_text,
                latency_generate=latency_generate,
                latency_execute=latency_execute,
                latency_total=time.time() - t_episode_start,
            )

        logger.info(
            f"[pipeline] [{task_id}] Initial plan FAILED "
            f"(progress={exec_result.progress_rate:.3f}, "
            f"steps={exec_result.steps_taken})"
        )

        # ----------------------------------------------------------------
        # Step 3+4: Repair loop (max_repair_attempts times, paper: 1)
        # ----------------------------------------------------------------
        current_plan = plan
        current_plan_text = raw_plan
        repair_attempted = False
        repair_success = False
        failure_info_dict: Optional[dict] = None
        latency_repair = 0.0
        rounds: List[dict] = []      # one record per repair round (multi-round eval)

        for attempt in range(self.max_repair_attempts):
            logger.info(
                f"[pipeline] [{task_id}] Repair attempt {attempt + 1}/{self.max_repair_attempts}"
            )

            # Detect failure and select repair region (timed; auxiliary
            # logged-only work inside detect() is reported separately)
            from . import cost as _cost
            if hasattr(self.failure_detector, "last_aux"):
                self.failure_detector.last_aux = None
            self.failure_detector.all_runs = all_runs     # full-history evidence (SA_REPAIR_HISTORY=full)
            _t0, _c0 = time.time(), _cost.snapshot()
            failure_info = self.failure_detector.detect(
                result=exec_result,
                plan=current_plan,
                goal=goal,
            )
            _dt, _dc = time.time() - _t0, _cost.delta(_c0)
            _aux = getattr(self.failure_detector, "last_aux", None) or {}
            detect_cost = {"latency": round(_dt - _aux.get("time", 0.0), 3),
                           **_cost.sub(_dc, _aux)}
            if failure_info is None:
                logger.info(f"[pipeline] [{task_id}] Failure detector returned no repairable failure")
                break

            failure_info_dict = {
                "step_id": failure_info.step_id,
                "reason": failure_info.reason,
                "expected": failure_info.expected,
                "observed": failure_info.observed,
                "detect_cost": detect_cost,
                "aux_cost": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in _aux.items()},
                "extra": getattr(failure_info, "extra", None),
                # off the detection path: prior scored right after the plan
                # under diagnosis was generated / repaired
                "prior_cost": prior_cost,
            }
            repair_attempted = True

            # Build repair context
            repair_context = {
                "goal": goal,
                "step_id": failure_info.step_id,
                "reason": failure_info.reason,
                "expected": failure_info.expected,
                "observed": failure_info.observed,
                "original_region": failure_info.region,
            }
            # Explore mode: tell the repairer what the agent actually saw, so
            # the patch can target real object locations instead of guessing.
            if getattr(exec_result, "world_summary", ""):
                repair_context["observed"] = (
                    f"{failure_info.observed} (Observed so far: {exec_result.world_summary})"
                )

            logger.info(
                f"[pipeline] [{task_id}] Repairing region [{failure_info.step_id}]: "
                f"{failure_info.reason!r}"
            )

            import os as _os
            if _os.environ.get("SA_REPAIR_EVIDENCE", "0") == "1":
                from .evidence import repair_evidence
                repair_context["evidence"] = repair_evidence(all_runs, initial_obs)
            # SA_REPAIR_FEEDBACK=template: the repair feedback is the training
            # format for every region selector (reason template over the
            # selected ids; Expected/Observed of the first hard failure, else
            # the last executed step), so selectors differ only in the region
            # (paper Table A.9 holds repair feedback fixed).  The detector's
            # own explanation stays in failure_info["reason"].
            if _os.environ.get("SA_REPAIR_FEEDBACK", "detector") == "template":
                from .sft.build_data import is_hard_failure
                hist = exec_result.history
                ff = next((r for r in hist if is_hard_failure(r.actual_obs)),
                          hist[-1] if hist else None)
                repair_context.update(
                    reason=f"Execution feedback contradicts the plan at {failure_info.step_id}",
                    expected=ff.expected_obs if ff else "",
                    observed=ff.actual_obs if ff else "")
            failure_info_dict["repair_feedback"] = {
                k: repair_context.get(k, "") for k in ("reason", "expected", "observed")}
            failure_info_dict["repair_evidence"] = bool(repair_context.get("evidence"))

            # Call dLLM to infill the repair region
            t_repair_start = time.time()
            try:
                if (failure_info.extra or {}).get("edit") and self.failure_detector.edit_cache:
                    from .revise import edit_repair
                    c = self.failure_detector.edit_cache
                    res = edit_repair(self.planner, c["text"], c["ctx"], threshold=c["thr"],
                                      ptok=c["ptok"], p_fix=c["p"])
                    repaired_plan_text = res["text"]
                    failure_info_dict["edit"] = {k: res[k] for k in
                                                 ("valid", "changed", "factor", "n_fix", "n_tokens")}
                elif failure_info.spans and hasattr(self.planner, "repair_plan_multi"):
                    repaired_plan_text = self.planner.repair_plan_multi(
                        failure_info.plan_text, failure_info.spans, repair_context)
                else:
                    repaired_plan_text = self.planner.repair_plan(
                        prefix=failure_info.prefix,
                        suffix=failure_info.suffix,
                        repair_context=repair_context,
                    )
            except Exception as e:
                logger.error(f"[pipeline] [{task_id}] Repair failed: {e}")
                latency_repair += time.time() - t_repair_start
                break
            _t_rep = time.time() - t_repair_start
            latency_repair += _t_rep
            # per-round cost (budgeted evaluation): detection, repair, re-execution
            _rc = {"t_detect": detect_cost["latency"], "t_repair": round(_t_rep, 3),
                   "detect_cost": detect_cost}

            # Parse repaired plan
            repaired_plan = parse_plan(repaired_plan_text)
            if repaired_plan is None or repaired_plan.num_steps() == 0:
                logger.warning(f"[pipeline] [{task_id}] Repaired plan is invalid")
                rounds.append({"round": attempt + 1, "step_id": failure_info.step_id,
                               "plan_before": current_plan_text, "plan_after": repaired_plan_text,
                               "parse_ok": False, "success": False, **_rc, "t_exec": 0.0, "env_steps": 0})
                break

            logger.info(
                f"[pipeline] [{task_id}] Repaired plan: "
                f"{repaired_plan.num_steps()} steps"
            )

            # Step 5: Reset env to the SAME task and re-execute repaired plan.
            # Use reset_same() if available (avoids advancing to the next game).
            logger.info(f"[pipeline] [{task_id}] Re-executing repaired plan from initial state")
            reset_fn = getattr(env, "reset_same", None) or getattr(env, "reset", None)
            try:
                reset_fn()
            except Exception as e:
                logger.warning(f"[pipeline] [{task_id}] env reset for repair failed: {e}")
            exec_result = self.executor.execute(
                repaired_plan, env, reset=False, initial_obs=initial_obs,
                goal=goal, plan_text=repaired_plan_text, action_grammar=actions_str,
            )
            latency_execute += exec_result.latency
            all_runs.append([{"action": r.alfworld_action, "actual_obs": r.actual_obs}
                             for r in exec_result.history])
            current_plan = repaired_plan
            prior_cost = self._precompute_prior(goal, initial_obs, actions_str, repaired_plan)
            rounds.append({"round": attempt + 1, "step_id": failure_info.step_id,
                           "plan_before": current_plan_text, "plan_after": repaired_plan_text,
                           "parse_ok": True, "success": bool(exec_result.success),
                           "progress": getattr(exec_result, "progress_rate", None),
                           **_rc, "t_exec": round(exec_result.latency, 3),
                           "env_steps": len(exec_result.history)})
            current_plan_text = repaired_plan_text

            if exec_result.success:
                repair_success = True
                logger.info(f"[pipeline] [{task_id}] Repaired plan SUCCEEDED")
                break
            else:
                logger.info(
                    f"[pipeline] [{task_id}] Repaired plan also FAILED "
                    f"(progress={exec_result.progress_rate:.3f})"
                )

        if failure_info_dict is not None:
            failure_info_dict["rounds"] = rounds
            failure_info_dict["init_cost"] = init_cost
        return self._make_result(
            task_id=task_id,
            goal=goal,
            exec_result=exec_result,
            plan_text=current_plan_text,
            initial_plan_text=initial_plan_text,
            latency_generate=latency_generate,
            latency_execute=latency_execute,
            latency_repair=latency_repair,
            latency_total=time.time() - t_episode_start,
            repair_attempted=repair_attempted,
            repair_success=repair_success,
            failure_info=failure_info_dict,
        )

    # ------------------------------------------------------------------ #
    # Helper                                                              #
    # ------------------------------------------------------------------ #

    def _precompute_prior(self, goal, initial_obs, actions_str, plan) -> Optional[dict]:
        """Idea A speed-up: score the blame prior canvas (independent of the
        execution history) as soon as a plan exists, so detection only scores
        the post canvas.  Returns its cost, or None when not applicable."""
        import os as _os
        if (getattr(self.failure_detector, "blame_planner", None) is None
                or _os.environ.get("SA_BLAME_PRIOR_EARLY", "1") != "1"
                or _os.environ.get("SA_BLAME_IMPL", "batched") == "serial"):
            return None
        from . import cost as _cost
        # from .online_patch import precompute_blame_prior
        t0, c0 = time.time(), _cost.snapshot()
        try:
            precompute_blame_prior(self.failure_detector.blame_planner, goal, initial_obs,
                                   actions_str, plan)
        except Exception as e:
            logger.warning(f"[pipeline] blame prior precompute failed: {e}")
            return None
        return {"latency": round(time.time() - t0, 3), **_cost.delta(c0)}

    @staticmethod
    def _make_result(
        task_id: str,
        goal: str,
        exec_result: ExecutionResult,
        plan_text: str,
        initial_plan_text: str = "",
        latency_generate: float = 0.0,
        latency_execute: float = 0.0,
        latency_repair: float = 0.0,
        latency_total: float = 0.0,
        repair_attempted: bool = False,
        repair_success: bool = False,
        failure_info: Optional[dict] = None,
    ) -> PipelineResult:
        """Assemble a PipelineResult from execution outputs."""
        history = [
            {
                "step_id": r.step_id,
                "action": r.alfworld_action,
                "expected_obs": r.expected_obs,
                "actual_obs": r.actual_obs,
                "obs_match": r.obs_match,
                "reward": r.reward,
                "done": r.done,
                "kind": getattr(r, "kind", "plan"),
            }
            for r in exec_result.history
        ]
        return PipelineResult(
            task_id=task_id,
            goal=goal,
            success=exec_result.success,
            progress_rate=exec_result.progress_rate,
            steps_taken=exec_result.steps_taken,
            plan_text=plan_text,
            initial_plan_text=initial_plan_text or plan_text,
            repair_attempted=repair_attempted,
            repair_success=repair_success,
            execution_history=history,
            failure_info=failure_info,
            latency_generate=latency_generate,
            latency_execute=latency_execute,
            latency_repair=latency_repair,
            latency_total=latency_total,
            exit_reason=exec_result.exit_reason,
        )
