"""
Abstract base class for Plan-and-Patch planners.

All planners (DreamReasoner, LLaDA, etc.) implement this interface.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Optional


class BasePlanner(ABC):
    """Abstract base planner interface.

    Concrete subclasses wrap a specific diffusion LM and implement
    generate_plan() and repair_plan().
    """

    # ------------------------------------------------------------------ #
    # Lifecycle                                                            #
    # ------------------------------------------------------------------ #

    def setup(self) -> None:
        """Optional hook called after __init__. Load model here if deferred."""

    # ------------------------------------------------------------------ #
    # Core interface                                                       #
    # ------------------------------------------------------------------ #

    @abstractmethod
    def generate_plan(
        self,
        goal: str,
        initial_obs: str,
        available_actions: str,
    ) -> str:
        """Generate a structured plan from scratch.

        Args:
            goal:              Natural-language task goal.
            initial_obs:       Initial environment observation text.
            available_actions: Grammar / description of available actions.

        Returns:
            Raw plan text including [PLAN_BEGIN]...[PLAN_END] markers.
        """

    @abstractmethod
    def repair_plan(
        self,
        prefix: str,
        suffix: str,
        repair_context: dict,
        gen_length: Optional[int] = None,
    ) -> str:
        """Repair a failed plan by infilling a masked region.

        The repair region is defined by the gap between prefix and suffix.
        The model fills [MASK] tokens between them using full-canvas infilling.

        Args:
            prefix:         Plan text before the region to repair.
            suffix:         Plan text after the region to repair.
            repair_context: Dict with keys:
                            - step_id   (str): failing step identifier
                            - reason    (str): failure detector explanation
                            - expected  (str): expected observation
                            - observed  (str): actual environment response
                            - goal      (str): task goal
            gen_length:     Number of tokens to generate for the infilled region.
                            Defaults to 2 × |original region tokens|.

        Returns:
            Repaired plan text: prefix + <infilled content> + suffix
        """

    # ------------------------------------------------------------------ #
    # Optional: LLM-based failure detection                               #
    # ------------------------------------------------------------------ #

    def detect_failure(
        self,
        goal: str,
        plan_text: str,
        execution_history: List[dict],
        failure_feedback: str,
    ) -> dict:
        """Optional: Use the planner LLM for failure detection.

        Returns a dict with keys: replan_needed (bool), step_ids (list[str]),
        reason (str). Default implementation returns a sentinel indicating
        the caller should fall back to rule-based detection.
        """
        return {"replan_needed": False, "step_ids": [], "reason": "not_implemented"}


    # ------------------------------------------------------------------ #
    # Shared diffusion repair (full-canvas RelaxedConfidence infilling)   #
    # ------------------------------------------------------------------ #

    repair_canvas_factors = (1.0, 1.5, 2.0)

    def _diffusion_repair(
        self,
        prefix: str,
        suffix: str,
        repair_context: dict,
        gen_length: Optional[int] = None,
    ) -> str:
        """Paper A.4.3 repair with three training-free stand-ins for the
        trained ``[delete]`` token:

        * pad/EOS tokens act as deletion: the replacement ends before the
          first one (paper: "ends before the first [delete] token");
        * the replacement is trimmed to its last complete [STEP_END]/[SG_END];
        * several canvas sizes (``repair_canvas_factors`` x |R|, the largest
          being the paper's K0 = 2|R|) are decoded and the parseable candidate
          with the highest mean log-confidence wins, preferring candidates
          that differ from the failed region.
        """
        import math
        import torch
        from .compat import relaxed_infill
        from ..plan_parser import parse_plan
        from ..prompts.alfworld_prompts import (
            build_repair_prompt_prefix, build_repair_prompt_suffix,
        )

        original_region = repair_context.get("original_region", "") or ""
        pre_txt = build_repair_prompt_prefix(
            step_id=repair_context.get("step_id", ""),
            reason=repair_context.get("reason", ""),
            expected=repair_context.get("expected", ""),
            observed=repair_context.get("observed", ""),
            plan_prefix=prefix,
            evidence=repair_context.get("evidence", ""),
        )
        suf_txt = build_repair_prompt_suffix(plan_suffix=suffix)
        tok = self.tokenizer
        pre_ids = tok(pre_txt, return_tensors="pt", add_special_tokens=True).input_ids.to(self.device)
        suf_ids = tok(suf_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        region_len = len(tok(original_region, add_special_tokens=False).input_ids) or 32

        if gen_length is not None:
            lengths = [gen_length]
        else:
            lengths = sorted({max(8, int(round(f * region_len))) for f in self.repair_canvas_factors})
        delete_ids = set(self._stop_token_ids()) if hasattr(self, "_stop_token_ids") else set()

        closer = "[SG_END]" if original_region.lstrip().startswith("[SG_BEGIN") else "[STEP_END]"
        candidates = []
        for k0 in lengths:
            masks = torch.full((1, k0), self.mask_id, dtype=torch.long, device=self.device)
            ids = torch.cat([pre_ids, masks, suf_ids], dim=1)
            ms, me = pre_ids.shape[1], pre_ids.shape[1] + k0
            out, conf = relaxed_infill(
                self.model, ids, mask_start=ms, mask_end=me, mask_id=self.mask_id,
                threshold=self.repair_threshold, eta_min=self.repair_eta_min,
                kappa=self.repair_kappa, radius=self.repair_radius,
                max_steps=max(self.repair_steps, k0), temperature=self.gen_temperature,
            )
            fill = out[0, ms:me].tolist()
            cut = next((i for i, t in enumerate(fill) if t in delete_ids), len(fill))
            text = tok.decode(fill[:cut], skip_special_tokens=True)
            if closer in text:
                text = text[: text.rfind(closer) + len(closer)]
            text = "\n" + text.strip("\n") + "\n"
            score = float(torch.log(conf[:cut].clamp_min(1e-6)).mean()) if cut else -math.inf
            plan_text = (prefix.rstrip() + text + suffix.lstrip()).strip()
            plan = parse_plan(plan_text)
            valid = plan is not None and plan.num_steps() > 0
            changed = text.strip() != original_region.strip()
            candidates.append((valid, changed, score, k0, plan_text))
        import logging
        log = logging.getLogger(__name__)
        for v, c, sc, k0, _ in candidates:
            log.info("[repair] canvas=%d valid=%s changed=%s score=%.3f", k0, v, c, sc)
        candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return candidates[0][4]

    def repair_plan_multi(self, plan_text: str, spans, repair_context: dict) -> str:
        """Multi-span repair (paper A.4.1: each selected span has its own
        padded canvas segment and its replacement ends before the first
        [delete] token).  All spans are infilled jointly in one canvas.  The
        token layout matches sft.formats.rep_example."""
        import math
        import torch
        from .compat import relaxed_infill_multi
        from ..plan_parser import parse_plan
        from ..prompts.alfworld_prompts import (
            build_repair_prompt_prefix, build_repair_prompt_suffix,
        )
        tok = self.tokenizer
        segs, prev = [], 0
        for s0, e0 in spans:
            segs.append(plan_text[prev:s0]); prev = e0
        tail = plan_text[prev:]
        regions = [plan_text[s0:e0] for s0, e0 in spans]
        pre_txt = build_repair_prompt_prefix(
            step_id=repair_context.get("step_id", ""), reason=repair_context.get("reason", ""),
            expected=repair_context.get("expected", ""), observed=repair_context.get("observed", ""),
            plan_prefix=segs[0], evidence=repair_context.get("evidence", ""))
        delete_ids = set(self._stop_token_ids()) if hasattr(self, "_stop_token_ids") else set()
        rlen = [max(8, len(tok(r, add_special_tokens=False).input_ids)) for r in regions]
        candidates = []
        for f in self.repair_canvas_factors:
            ids = tok(pre_txt, add_special_tokens=True).input_ids
            mspans = []
            for k, n in enumerate(rlen):
                L = max(8, int(round(f * n)))
                mspans.append((len(ids), len(ids) + L))
                ids += [self.mask_id] * L
                if k + 1 < len(segs):
                    ids += tok(segs[k + 1], add_special_tokens=False).input_ids
            ids += tok(build_repair_prompt_suffix(tail), add_special_tokens=False).input_ids
            x = torch.tensor([ids], device=self.device)
            out, confs = relaxed_infill_multi(
                self.model, x, mspans, mask_id=self.mask_id, threshold=self.repair_threshold,
                eta_min=self.repair_eta_min, kappa=self.repair_kappa, radius=self.repair_radius,
                temperature=self.gen_temperature)
            texts, scores = [], []
            for (a, b), conf in zip(mspans, confs):
                fill = out[0, a:b].tolist()
                cut = next((i for i, t in enumerate(fill) if t in delete_ids), len(fill))
                t = tok.decode(fill[:cut], skip_special_tokens=True)
                if "[SG_END]" in t:
                    t = t[: t.rfind("[SG_END]") + len("[SG_END]")]
                texts.append(t.strip("\n"))
                scores.append(float(torch.log(conf[:cut].clamp_min(1e-6)).mean()) if cut else -math.inf)
            new = segs[0]
            for k, t in enumerate(texts):
                new += t + (segs[k + 1] if k + 1 < len(segs) else tail)
            plan = parse_plan(new)
            valid = plan is not None and plan.num_steps() > 0
            changed = any(t.strip() != r.strip() for t, r in zip(texts, regions))
            candidates.append((valid, changed, sum(scores) / len(scores), f, new))
        import logging
        log = logging.getLogger(__name__)
        for v, c, sc, f, _ in candidates:
            log.info("[repair-multi] spans=%d factor=%.1f valid=%s changed=%s score=%.3f",
                     len(spans), f, v, c, sc)
        candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
        return candidates[0][4]

    def _legacy_repair(self, prefix, suffix, repair_context, gen_length=None) -> str:
        """Original repair path (kept for A/B): one-shot top-k unmask over a
        fixed 2|R| canvas, no RelaxedConfidence, no deletion handling."""
        import torch
        from .compat import safe_generate
        from ..prompts.alfworld_prompts import (
            build_repair_prompt_prefix, build_repair_prompt_suffix,
        )
        pre_txt = build_repair_prompt_prefix(
            step_id=repair_context.get("step_id", ""),
            reason=repair_context.get("reason", ""),
            expected=repair_context.get("expected", ""),
            observed=repair_context.get("observed", ""),
            plan_prefix=prefix,
        )
        suf_txt = build_repair_prompt_suffix(plan_suffix=suffix)
        tok = self.tokenizer
        pre_ids = tok(pre_txt, return_tensors="pt", add_special_tokens=True).input_ids.to(self.device)
        suf_ids = tok(suf_txt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        region = repair_context.get("original_region", "")
        if gen_length is not None:
            k0 = gen_length
        elif region:
            k0 = max(self.canvas_multiplier * len(tok(region, add_special_tokens=False).input_ids), 8)
        else:
            k0 = max(self.canvas_multiplier * 32, 8)
        masks = torch.full((1, k0), self.mask_id, dtype=torch.long, device=self.device)
        ids = torch.cat([pre_ids, masks, suf_ids], dim=1)
        ms, me = pre_ids.shape[1], pre_ids.shape[1] + k0
        out = safe_generate(self.model, ids, steps=self.repair_steps, mask_start=ms, mask_end=me,
                            block_size=self.repair_block_size, temperature=self.gen_temperature,
                            mask_id=self.mask_id)
        text = tok.decode(out[0][ms:me], skip_special_tokens=True)
        return (prefix + text + suffix).strip()

    # ------------------------------------------------------------------ #
    # Utilities                                                           #
    # ------------------------------------------------------------------ #

    def build_messages(self, system: str, user: str) -> List[dict]:
        """Build OpenAI-format messages list."""
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
