"""
Failure detection and repair region selection for Plan-and-Patch.

Two detection modes:
1. Rule-based (default): Compare expected_obs vs actual_obs in the execution
   trace using substring matching. Fast, deterministic, no LLM call needed.
2. LLM-based (optional): Feed the full execution trace to the planner LLM
   using the paper's history-based failure detector prompt.

Also provides select_repair_region() which extracts the prefix/suffix
around a failing step for masked infilling.
"""
from __future__ import annotations
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

from .executor import ExecutionResult, StepRecord
from .plan_representation import StructuredPlan

logger = logging.getLogger(__name__)


@dataclass
class FailureInfo:
    """Describes a detected failure and the region selected for repair.

    Attributes:
        step_id:     Identifier of the failing step (e.g. "sg1.step2").
        reason:      Human-readable explanation of why the step failed.
        expected:    Expected observation from the plan.
        observed:    Actual observation returned by the environment.
        prefix:      Plan text before the repair region.
        region:      Plan text of the repair region (the failing step block).
        suffix:      Plan text after the repair region.
    """
    step_id: str
    reason: str
    expected: str
    observed: str
    prefix: str
    region: str
    suffix: str
    # multi-span repair (Idea A, multi-step blame): char spans of the full
    # plan text to re-mask jointly; empty -> single (prefix, region, suffix)
    spans: list = None
    plan_text: str = ""
    # detector-specific diagnostics stored with the result (scores, K, ...)
    extra: dict = None


def subgoal_runs_spans(plan: StructuredPlan, sg_ids) -> list:
    """Char spans covering runs of consecutive subgoals (same grouping as
    sft.formats.rep_example: adjacent subgoals form one span)."""
    order = [sg.sg_id for sg in plan.subgoals]
    idx = sorted({order.index(g) for g in sg_ids if g in order})
    runs = []
    for i in idx:
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    spans = []
    for r in runs:
        s0, _ = plan.get_subgoal_span(order[r[0]])
        _, e1 = plan.get_subgoal_span(order[r[-1]])
        if s0 != -1 and e1 != -1:
            spans.append((s0, e1))
    return spans


class PlanTextOffsets:
    """Character offset (in the decoded plan text) of each plan token index."""

    def __init__(self, tok, ptok, text):
        self.off = [0]
        acc = ""
        for t in ptok:
            acc += tok.decode([t])
            self.off.append(len(acc))

    def char(self, i: int) -> int:
        return self.off[min(max(i, 0), len(self.off) - 1)]


def fix_step_ids(tok, ptok, text: str, plan, runs) -> str:
    """Leaf steps (comma-separated ids) that the FIX token runs fall in; a run
    only in headers / intents maps to the first step after it."""
    steps = []
    spans_chr = {st.step_id: plan.get_step_span(st.step_id) for st in plan.all_steps()}
    tdtext = PlanTextOffsets(tok, ptok, text)
    for a, b in runs:
        c0, c1 = tdtext.char(a), tdtext.char(b)
        for sid, (s0, e0) in spans_chr.items():
            if s0 != -1 and s0 < c1 and c0 < e0 and sid not in steps:
                steps.append(sid)
    if not steps:
        for a, _ in runs:
            c0 = tdtext.char(a)
            nxt = [(s0, sid) for sid, (s0, _e) in spans_chr.items() if s0 != -1 and s0 >= c0]
            if nxt:
                steps.append(min(nxt)[1])
    return ", ".join(steps) or (plan.all_steps()[0].step_id if plan.all_steps() else "")


class FailureDetector:
    """Detects plan failures and selects repair regions.

    Args:
        use_llm:     If True and a planner is provided, use LLM-based detection
                     as the primary strategy (falls back to rule-based on error).
        planner:     A BasePlanner instance supporting detect_failure().
                     Required only when use_llm=True.
        context_steps: Number of steps before/after the failing step to include
                     in the repair region (default 0 = just the failing step).
    """

    def __init__(
        self,
        use_llm: bool = False,
        planner: Optional[Any] = None,
        context_steps: int = 0,
        blame_planner: Optional[Any] = None,
        oracle_refs: Optional[dict] = None,
        status_planner: Optional[Any] = None,
        edit_planner: Optional[Any] = None,
    ) -> None:
        self.use_llm = use_llm
        self.planner = planner
        self.context_steps = context_steps
        # Idea A: dLLM masked-likelihood blame replaces the LLM/rule detector
        self.blame_planner = blame_planner
        self.blame_context: dict = {}   # set by the pipeline: initial_obs, actions, gamefile
        # Upper bound: {task_id: reference plan dict}; the repair region is the
        # set of subgoals holding the minimal edit set K w.r.t. the reference
        self.oracle_refs = oracle_refs
        # direction 2: one-forward [STATUS] diagnosis with the planner itself
        self.status_planner = status_planner
        # KEEP/FIX token editing: one-forward tagging; the pipeline then runs
        # the padded span repair from self.edit_cache
        self.edit_planner = edit_planner
        self.edit_cache: Optional[dict] = None
        # cost of auxiliary work inside detect() that is NOT part of the
        # detector being measured (the logged-only Qwen comparison in blame
        # mode): {"time": s, **cost counters}; reset by the pipeline
        self.last_aux: Optional[dict] = None

    # ------------------------------------------------------------------ #
    # Main entry point                                                    #
    # ------------------------------------------------------------------ #

    def detect(
        self,
        result: ExecutionResult,
        plan: StructuredPlan,
        goal: str = "",
    ) -> Optional[FailureInfo]:
        """Detect failure and select repair region from an ExecutionResult.

        Args:
            result:  The ExecutionResult from ALFWorldExecutor.execute().
            plan:    The StructuredPlan that was executed.
            goal:    Task goal (required for LLM-based detection).

        Returns:
            FailureInfo if a repairable failure is detected, else None.
        """
        if result.success:
            logger.debug("[detector] Execution succeeded — no failure detected")
            return None

        if self.oracle_refs is not None:
            try:
                return self._oracle_detect(result, plan, goal)
            except Exception as e:
                logger.warning(f"[detector] oracle detection failed ({e}), falling back")
                return self._rule_based_detect(result, plan)

        if self.edit_planner is not None:
            try:
                return self._edit_detect(result, plan, goal)
            except Exception as e:
                logger.warning(f"[detector] edit tagging failed ({e}), falling back")
                return self._rule_based_detect(result, plan)

        if self.status_planner is not None:
            try:
                return self._status_detect(result, plan, goal)
            except Exception as e:
                logger.warning(f"[detector] status detection failed ({e}), falling back")
                return self._rule_based_detect(result, plan)

        if self.blame_planner is not None:
            try:
                return self._blame_detect(result, plan, goal)
            except Exception as e:
                logger.warning(f"[detector] blame detection failed ({e}), falling back")

        if self.use_llm and self.planner is not None:
            try:
                return self._llm_detect(result, plan, goal)
            except Exception as e:
                logger.warning(f"[detector] LLM detection failed ({e}), falling back to rule-based")

        return self._rule_based_detect(result, plan)

    # ------------------------------------------------------------------ #
    # Rule-based detection                                                #
    # ------------------------------------------------------------------ #

    def _rule_based_detect(
        self,
        result: ExecutionResult,
        plan: StructuredPlan,
    ) -> Optional[FailureInfo]:
        """Rule-based failure detection via expected/actual obs comparison.

        Strategy:
        1. Use result.failure_step_id if the executor already identified it.
        2. Otherwise, scan history for the first step where obs_match=False.
        3. If still not found (e.g. all steps matched but task not done),
           use the last step as the failure point.
        """
        failure_step_id = result.failure_step_id
        failure_obs = result.failure_obs or ""

        if not failure_step_id and result.history:
            # Scan history for first mismatch
            for record in result.history:
                if not record.obs_match:
                    failure_step_id = record.step_id
                    failure_obs = record.actual_obs
                    break

        if not failure_step_id and result.history:
            # All steps matched obs but task not done — last step is suspect
            last = result.history[-1]
            failure_step_id = last.step_id
            failure_obs = last.actual_obs

        if not failure_step_id:
            logger.warning("[detector] Could not identify a failing step")
            return None

        # Retrieve expected obs for the failing step
        step = plan.get_step(failure_step_id)
        expected = step.expected_obs if step else ""

        reason = self._build_reason(failure_step_id, expected, failure_obs)

        # Select repair region
        try:
            prefix, region, suffix = self._select_repair_region(
                plan, failure_step_id
            )
        except ValueError as e:
            logger.warning(f"[detector] Could not select repair region: {e}")
            return None

        logger.info(
            f"[detector] Rule-based: step={failure_step_id!r}, "
            f"reason={reason!r}"
        )
        return FailureInfo(
            step_id=failure_step_id,
            reason=reason,
            expected=expected,
            observed=failure_obs,
            prefix=prefix,
            region=region,
            suffix=suffix,
        )

    # ------------------------------------------------------------------ #
    # LLM-based detection                                                 #
    # ------------------------------------------------------------------ #

    def _llm_detect(
        self,
        result: ExecutionResult,
        plan: StructuredPlan,
        goal: str,
    ) -> Optional[FailureInfo]:
        """LLM-based failure detection using the paper's prompt format.

        Calls planner.detect_failure() and parses the response.
        Falls back to rule-based if the LLM abstains.
        """
        plan_text = plan.raw_text or plan.to_text()
        execution_history = [
            {
                "step_id": r.step_id,
                "action": r.alfworld_action,
                "expected_obs": r.expected_obs,
                "actual_obs": r.actual_obs,
                "success": r.obs_match,
            }
            for r in result.history
        ]
        failure_feedback = result.failure_obs or (
            result.history[-1].actual_obs if result.history else "unknown failure"
        )

        detection = self.planner.detect_failure(
            goal=goal,
            plan_text=plan_text,
            execution_history=execution_history,
            failure_feedback=failure_feedback,
        )

        if not detection.get("replan_needed", False):
            logger.info("[detector] LLM abstained — falling back to rule-based")
            return self._rule_based_detect(result, plan)

        step_ids = detection.get("step_ids", [])
        if not step_ids:
            logger.info("[detector] LLM returned no step IDs — falling back")
            return self._rule_based_detect(result, plan)

        # Use the first identified failing step
        failure_step_id = step_ids[0]
        reason = detection.get("reason", "LLM-detected failure")

        # Find matching record in history for expected/observed
        step = plan.get_step(failure_step_id)
        expected = step.expected_obs if step else ""
        failure_obs = failure_feedback

        for record in result.history:
            if record.step_id == failure_step_id:
                failure_obs = record.actual_obs
                break

        try:
            prefix, region, suffix = self._select_repair_region(plan, failure_step_id)
        except ValueError as e:
            logger.warning(f"[detector] Could not select repair region: {e}")
            return None

        logger.info(
            f"[detector] LLM-based: step={failure_step_id!r}, "
            f"reason={reason!r}"
        )
        return FailureInfo(
            step_id=failure_step_id,
            reason=reason,
            expected=expected,
            observed=failure_obs,
            prefix=prefix,
            region=region,
            suffix=suffix,
        )

    def _blame_detect(self, result, plan, goal) -> Optional[FailureInfo]:
        """Idea A: blame the step whose ACTION/ARGS the execution evidence
        makes least likely under the dLLM (no judge, no reference plan)."""
        import os
        if os.environ.get("SA_BLAME_MULTI", "0") == "1":
            return self._blame_detect_multi(result, plan, goal)
        # from .online_patch import blame_scores
        import math
        history = [{"step_id": r.step_id, "action": r.alfworld_action,
                    "actual_obs": r.actual_obs, "kind": getattr(r, "kind", "plan")}
                   for r in result.history]
        scores = blame_scores(
            self.blame_planner, goal,
            self.blame_context.get("initial_obs", ""),
            self.blame_context.get("actions", ""),
            plan, history,
        )
        ranked = sorted(((v, k) for k, v in scores.items() if not math.isnan(v)), reverse=True)
        if not ranked:
            return self._rule_based_detect(result, plan)
        step_id = ranked[0][1]
        logger.info("[detector] blame scores: %s",
                    ", ".join(f"{k}={v:+.3f}" for v, k in ranked))
        qwen_choice = None
        if self.use_llm and self.planner is not None:  # logged only, for agreement analysis
            import time as _time
            from . import cost as _cost
            _t0, _c0 = _time.time(), _cost.snapshot()
            try:
                det = self.planner.detect_failure(
                    goal=goal, plan_text=plan.raw_text or plan.to_text(),
                    execution_history=[{"step_id": r.step_id, "action": r.alfworld_action,
                                        "expected_obs": r.expected_obs, "actual_obs": r.actual_obs,
                                        "success": r.obs_match} for r in result.history],
                    failure_feedback=result.failure_obs or "")
                qwen_choice = (det.get("step_ids") or [None])[0]
            except Exception as e:
                logger.info(f"[detector] qwen comparison failed: {e}")
            self.last_aux = {"time": _time.time() - _t0, **_cost.delta(_c0)}
        logger.info("[detector] blame choice=%s | qwen choice=%s | first hard failure=%s",
                    step_id, qwen_choice, result.failure_step_id)
        step = plan.get_step(step_id)
        expected = step.expected_obs if step else ""
        observed = next((r.actual_obs for r in result.history if r.step_id == step_id),
                        result.failure_obs or (result.history[-1].actual_obs if result.history else ""))
        try:
            prefix, region, suffix = self._select_repair_region(plan, step_id)
        except ValueError as e:
            logger.warning(f"[detector] Could not select repair region: {e}")
            return None
        return FailureInfo(
            step_id=step_id,
            reason=f"Execution evidence lowers the likelihood of step {step_id} most "
                   f"(blame={ranked[0][0]:+.3f})",
            expected=expected, observed=observed,
            prefix=prefix, region=region, suffix=suffix,
            extra={"scores": {k: v for v, k in ranked}, "qwen_choice": qwen_choice,
                   "first_hard_failure": result.failure_step_id},
        )

    def _edit_detect(self, result, plan, goal) -> Optional[FailureInfo]:
        """KEEP/FIX tagging of every plan token (one forward); FIX runs are the
        spans the pipeline re-writes with padded infill (edit.edit_repair).
        The context is built exactly as for the training examples: first hard
        failure's Expected/Observed and the execution-evidence block."""
        import os
        from .revise import budget_flags, fix_runs, merge_runs, MERGE_GAP, tag_probs
        # from .online_patch import evidence_text
        from .sft.build_data import is_hard_failure
        hist = result.history
        ff = next((r for r in hist if is_hard_failure(r.actual_obs)), hist[-1] if hist else None)
        init_obs = self.blame_context.get("initial_obs", "")
        if os.environ.get("SA_REPAIR_HISTORY", "recent") == "full":
            # every executed step of every run so far (set by the pipeline)
            from .evidence import repair_evidence
            runs = getattr(self, "all_runs", None) or [[{"action": r.alfworld_action, "actual_obs": r.actual_obs}
                                                       for r in hist]]
            evidence = repair_evidence(runs, init_obs)
        else:
            evidence = evidence_text(None, [{"action": r.alfworld_action, "actual_obs": r.actual_obs}
                                            for r in hist])
        ctx = {"expected": ff.expected_obs if ff else "", "observed": ff.actual_obs if ff else "",
               "evidence": evidence, "initial_obs": init_obs}
        text = plan.to_text()          # canonical rendering, as the training drafts
        ptok, p = tag_probs(self.edit_planner, text, ctx)
        thr = float(os.environ.get("SA_REVISE_THRESHOLD", "0.5"))
        flags = budget_flags(p, thr)
        runs = merge_runs(fix_runs(flags), MERGE_GAP)
        self.edit_cache = {"text": text, "ptok": ptok, "p": p, "ctx": ctx, "thr": thr}
        # map FIX tokens to the leaf steps they fall in (for localization metrics)
        tok = self.edit_planner.tokenizer
        ids = fix_step_ids(tok, ptok, text, plan, runs)
        logger.info("[detector] edit: %d/%d tokens FIX (max p=%.3f) in %d spans -> steps %s",
                    sum(flags), len(p), max(p) if p else 0.0, len(runs), ids)
        return FailureInfo(
            step_id=ids, reason="Execution feedback contradicts the plan at the masked spans",
            expected=ctx["expected"], observed=ctx["observed"],
            prefix="", region="", suffix="", spans=None, plan_text=text,
            extra={"edit": True, "n_fix": sum(flags), "n_tokens": len(p),
                   "p_fix_max": max(p) if p else 0.0, "token_spans": runs, "threshold": thr,
                   "fix_text": [tok.decode(ptok[a:b]) for a, b in runs],
                   "first_hard_failure": result.failure_step_id})

    def _status_detect(self, result, plan, goal) -> Optional[FailureInfo]:
        """Direction 2: p(fix) for every subgoal from one forward of the
        planner over the diagnosis canvas; region = subgoals with p > 0.5
        (argmax when none), i.e. those predicted repairable on their own."""
        import os
        # from .online_patch import status_probs
        history = [{"step_id": r.step_id, "action": r.alfworld_action,
                    "actual_obs": r.actual_obs, "kind": getattr(r, "kind", "plan")}
                   for r in result.history]
        p = status_probs(self.status_planner, goal, self.blame_context.get("initial_obs", ""),
                         self.blame_context.get("actions", ""), plan, history)
        thr = float(os.environ.get("SA_STATUS_THRESHOLD", "0.5"))
        sgs = [g for g, v in p.items() if v > thr] or [max(p, key=p.get)]
        spans = subgoal_runs_spans(plan, sgs)
        if not spans:
            return None
        ids = ", ".join(st.step_id for sg in plan.subgoals if sg.sg_id in sgs for st in sg.steps)
        logger.info("[detector] status p(fix)=%s -> %s | first hard failure=%s",
                    {k: round(v, 3) for k, v in p.items()}, sgs, result.failure_step_id)
        text = plan.raw_text or plan.to_text()
        fid = result.failure_step_id or (result.history[-1].step_id if result.history else "")
        frec = next((r for r in result.history if r.step_id == fid), None)
        return FailureInfo(
            step_id=ids,
            reason=f"Execution feedback contradicts the plan at {ids}",
            expected=frec.expected_obs if frec else "",
            observed=(frec.actual_obs if frec else (result.failure_obs or "")),
            prefix=text[:spans[0][0]], region=text[spans[0][0]:spans[-1][1]],
            suffix=text[spans[-1][1]:], spans=spans, plan_text=text,
            extra={"p_fix": p, "selected_sgs": sgs, "first_hard_failure": result.failure_step_id})

    def _oracle_detect(self, result, plan, goal) -> Optional[FailureInfo]:
        """Reference-assisted upper bound: K = steps whose (action, args)
        differ from the verified reference plan (deterministic alignment, the
        same labelling as the training data); region = their subgoals."""
        from .sft.alfenv import task_id as _tid
        from .sft.collect_real import label_real, plan_dict
        gf = self.blame_context.get("gamefile") or ""
        ref = self.oracle_refs.get(_tid(gf)) if gf else None
        if ref is None:
            logger.warning(f"[detector] oracle: no reference for {gf!r}")
            return self._rule_based_detect(result, plan)
        K, regions, _, _ = label_real(plan_dict(plan, goal), ref["plan"])
        if not K:
            logger.info("[detector] oracle: plan matches the reference; rule-based fallback")
            return self._rule_based_detect(result, plan)
        sgs = [plan.subgoals[i].sg_id for i in regions if i < len(plan.subgoals)]
        spans = subgoal_runs_spans(plan, sgs)
        if not spans:
            return None
        logger.info("[detector] oracle K=%s regions=%s | first hard failure=%s",
                    K, sgs, result.failure_step_id)
        text = plan.raw_text or plan.to_text()
        fid = result.failure_step_id or (result.history[-1].step_id if result.history else K[0])
        frec = next((r for r in result.history if r.step_id == fid), None)
        ids = ", ".join(K)
        return FailureInfo(
            step_id=ids,
            reason=f"Execution feedback contradicts the plan at {ids}",
            expected=frec.expected_obs if frec else "",
            observed=(frec.actual_obs if frec else (result.failure_obs or "")),
            prefix=text[:spans[0][0]], region=text[spans[0][0]:spans[-1][1]],
            suffix=text[spans[-1][1]:], spans=spans, plan_text=text,
            extra={"K": K, "regions": sgs, "first_hard_failure": result.failure_step_id})

    def _blame_detect_multi(self, result, plan, goal) -> Optional[FailureInfo]:
        """Idea A, multi-step: greedy joint-mask blame -> set S of steps ->
        their subgoals are re-masked jointly (multi-span repair)."""
        import os
        # from .online_patch import blame_select
        history = [{"step_id": r.step_id, "action": r.alfworld_action,
                    "actual_obs": r.actual_obs, "kind": getattr(r, "kind", "plan")}
                   for r in result.history]
        S, first, rounds = blame_select(
            self.blame_planner, goal, self.blame_context.get("initial_obs", ""),
            self.blame_context.get("actions", ""), plan, history,
            tau_rel=float(os.environ.get("SA_BLAME_TAU_REL", "0.5")),
            tau_abs=float(os.environ.get("SA_BLAME_TAU_ABS", "0.05")),
            max_k=int(os.environ.get("SA_BLAME_MAX_K", "4")))
        if not S:
            return self._rule_based_detect(result, plan)
        logger.info("[detector] multi-blame S=%s | first-round: %s | rounds=%d | first hard failure=%s",
                    S, ", ".join(f"{k}={v:+.3f}" for k, v in sorted(first.items(), key=lambda x: -x[1])),
                    len(rounds), result.failure_step_id)
        sgs = []
        for sid in S:
            g = self._step_to_sg_id(sid)
            if g and g not in sgs:
                sgs.append(g)
        spans = subgoal_runs_spans(plan, sgs)
        if not spans:
            return None
        text = plan.raw_text or plan.to_text()
        # first hard failure supplies Expected/Observed (as in training)
        fid = result.failure_step_id or (result.history[-1].step_id if result.history else S[0])
        frec = next((r for r in result.history if r.step_id == fid), None)
        ids = ", ".join(S)
        return FailureInfo(
            step_id=ids,
            reason=f"Execution feedback contradicts the plan at {ids}",
            expected=frec.expected_obs if frec else "",
            observed=(frec.actual_obs if frec else (result.failure_obs or "")),
            prefix=text[:spans[0][0]], region=text[spans[0][0]:spans[-1][1]],
            suffix=text[spans[-1][1]:], spans=spans, plan_text=text,
            extra={"S": S, "rounds": rounds, "first_hard_failure": result.failure_step_id})

    # ------------------------------------------------------------------ #
    # Repair region selection                                             #
    # ------------------------------------------------------------------ #

    def _select_repair_region(
        self,
        plan: StructuredPlan,
        step_id: str,
    ) -> Tuple[str, str, str]:
        """Split the plan into (prefix, region, suffix) around a failing step.

        Region granularity (from finest to coarsest):
        - context_steps == 0  → try to expand to the full containing subgoal
          first; fall back to the single failing step if the subgoal span
          cannot be located.
        - context_steps > 0   → include that many extra steps before/after the
          failing step (original behaviour, kept for compatibility).

        Expanding to the full subgoal is important when the failure is caused
        by a wrong object location guess: replacing only the failing step leaves
        the suffix steps (e.g. ``take X from dresser 1``) unchanged, which
        forces the model to generate a repair that still assumes the object is
        at the same wrong location.  Replacing the entire subgoal gives the
        model freedom to try different exploration steps.
        """
        if self.context_steps > 0:
            # Legacy path: fixed context window around the failing step
            all_steps = plan.all_steps()
            step_ids = [s.step_id for s in all_steps]
            try:
                idx = step_ids.index(step_id)
            except ValueError:
                return plan.get_prefix_suffix(step_id)

            lo = max(0, idx - self.context_steps)
            hi = min(len(step_ids) - 1, idx + self.context_steps)
            plan_text = plan.raw_text or plan.to_text()
            start_pos, _ = plan.get_step_span(step_ids[lo])
            _, end_pos   = plan.get_step_span(step_ids[hi])
            if start_pos == -1 or end_pos == -1:
                return plan.get_prefix_suffix(step_id)
            return plan_text[:start_pos], plan_text[start_pos:end_pos], plan_text[end_pos:]

        # Default path: try subgoal-level expansion first
        sg_id = self._step_to_sg_id(step_id)
        if sg_id:
            try:
                start, end = plan.get_subgoal_span(sg_id)
                if start != -1:
                    plan_text = plan.raw_text or plan.to_text()
                    logger.info(
                        "[detector] repair region: full subgoal %s "
                        "(chars %d–%d)", sg_id, start, end,
                    )
                    return plan_text[:start], plan_text[start:end], plan_text[end:]
            except Exception:
                pass

        # Fall back to single-step region
        logger.info(
            "[detector] repair region: single step %s (subgoal span not found)",
            step_id,
        )
        return plan.get_prefix_suffix(step_id)

    @staticmethod
    def _step_to_sg_id(step_id: str) -> str:
        """Extract the subgoal ID from a step ID, e.g. 'sg1.step2' → 'sg1'."""
        if "." in step_id:
            return step_id.split(".")[0]
        return ""

    # ------------------------------------------------------------------ #
    # Helpers                                                             #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _build_reason(step_id: str, expected: str, observed: str) -> str:
        """Construct a human-readable failure reason string."""
        if not observed:
            return f"Step {step_id} did not produce the expected result"
        # Check for nothing happens
        if "nothing happens" in observed.lower():
            return (
                f"Step {step_id}: action had no effect — "
                f"expected {expected!r} but environment responded {observed!r}"
            )
        # Check for can't do it
        if any(s in observed.lower() for s in ["you can't", "you cannot"]):
            return (
                f"Step {step_id}: action is not executable in the current state — "
                f"env: {observed!r}"
            )
        return (
            f"Step {step_id}: observation mismatch — "
            f"expected {expected!r}, got {observed!r}"
        )
