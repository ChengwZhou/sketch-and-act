"""Token-level SFT examples.  Every example is ``{"ids", "sup", "type"}``:
the *clean* sequence, the positions that are noised + supervised, and the
objective.  Prompts/canvases are produced by the same code paths that the
planner uses at inference, so train and test inputs match token for token.

gen   : zero-shot generation chat prompt -> full plan            (paper)
rep   : multi-span repair canvas; each region gets its own padded
        segment, replacement then [delete] (= EOS) padding         (paper A.4.1)
blame : Idea A post-canvas (evidence block + hindsight observations);
        the edited steps K (plus 0-2 random correct neighbours) have their
        ACTION/ARGS/EXPECTED_OBS slots, and the SG_INTENT of their subgoals,
        supervised with the reference content.  This directly lowers p_post(wrong content), i.e. sharpens
        blame = log p_prior - log p_post, jointly for multi-step K.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

from ..models.compat import safe_apply_chat_template
from ..plan_representation import LeafStep
from ..prompts.alfworld_prompts import (
    ALFWORLD_ACTION_GRAMMAR, build_generation_prompt, build_repair_prompt_prefix,
    build_repair_prompt_suffix)
from . import plans as P

MASK_ID = 151669
DELETE_ID = 151643          # <|endoftext|>: the planner's stop/[delete] token
REPAIR_FACTORS = (1.0, 1.5, 2.0)   # BasePlanner.repair_canvas_factors
REASON_TMPL = "Execution feedback contradicts the plan at {ids}"


def evidence_lines(history: List[Dict], limit: int = 20) -> str:
    """Format recent execution history."""
    out = []
    for h in history[-limit:]:
        obs = " ".join(h.get("actual_obs", "").split())[:160]
        out.append(f"> {h.get('action', '')} -> {obs}")
    return "\n".join(out)


class _Stub:
    """Minimal planner stub for canvas building (tokenisation only)."""

    def __init__(self, tok):
        self.tokenizer = tok
        self.mask_id = MASK_ID
        self.device = "cpu"


# ---------------------------------------------------------------------------
# gen
# ---------------------------------------------------------------------------

def gen_example(tok, ref: Dict) -> Dict:
    msgs = build_generation_prompt(ref["goal"], ref["initial_obs"], ALFWORLD_ACTION_GRAMMAR, n_shots=0)
    prompt = safe_apply_chat_template(tok, msgs, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=True).input_ids
    r_ids = tok(P.render(ref["plan"]) + "<|im_end|>", add_special_tokens=False).input_ids
    r_ids += [DELETE_ID] * (4 + (-len(r_ids)) % 4)   # learn to stop
    return {"ids": p_ids + r_ids, "sup": list(range(len(p_ids), len(p_ids) + len(r_ids))),
            "type": "gen", "task_id": ref["task_id"]}


# ---------------------------------------------------------------------------
# rep (multi-span)
# ---------------------------------------------------------------------------

def _runs(idx: List[int]) -> List[List[int]]:
    runs: List[List[int]] = []
    for i in sorted(idx):
        if runs and i == runs[-1][-1] + 1:
            runs[-1].append(i)
        else:
            runs.append([i])
    return runs


def rep_example(tok, ex: Dict, rng: random.Random) -> Dict:
    bad, ref = ex["bad_plan"], ex["ref_plan"]
    sgb = [P.render_subgoal(bad, i) for i in range(len(bad["subgoals"]))]
    sgr = [P.render_subgoal(ref, i) for i in range(len(ref["subgoals"]))]
    full = P.render(bad)
    # split the rendered bad plan into visible segments / regions
    spans_txt: List[Tuple[str, str]] = []   # (bad region text, ref region text)
    cuts: List[Tuple[int, int]] = []
    pos = 0
    if ex.get("region_targets"):            # real failures: explicit targets
        runs_t = [(run, tgt) for run, tgt in ex["region_targets"]]
    else:                                   # 1:1 subgoal correspondence
        runs_t = [(run, "\n".join(sgr[i] for i in run)) for run in _runs(ex["regions"])]
    for run, r_txt in runs_t:
        b_txt = "\n".join(sgb[i] for i in run)
        s = full.index(b_txt, pos)
        cuts.append((s, s + len(b_txt)))
        spans_txt.append((b_txt, r_txt))
        pos = s + len(b_txt)
    segs = []
    prev = 0
    for s, e in cuts:
        segs.append(full[prev:s])
        prev = e
    tail = full[prev:]
    ff = ex["first_fail"]
    pre = build_repair_prompt_prefix(
        step_id=", ".join(ex["labels"]), reason=REASON_TMPL.format(ids=", ".join(ex["labels"])),
        expected=ff["expected"], observed=ff["observed"], plan_prefix=segs[0],
        evidence=evidence_lines(ex["history"]))
    ids = tok(pre, add_special_tokens=True).input_ids
    sup: List[int] = []
    for k, (b_txt, r_txt) in enumerate(spans_txt):
        r_ids = tok(r_txt, add_special_tokens=False).input_ids
        n_bad = len(tok(b_txt, add_special_tokens=False).input_ids)
        L = max(int(round(rng.choice(REPAIR_FACTORS) * n_bad)), len(r_ids) + 1)
        fill = r_ids + [DELETE_ID] * (L - len(r_ids))
        sup += list(range(len(ids), len(ids) + L))
        ids += fill
        nxt = segs[k + 1] if k + 1 < len(segs) else None
        if nxt is not None:
            ids += tok(nxt, add_special_tokens=False).input_ids
    ids += tok(build_repair_prompt_suffix(tail), add_special_tokens=False).input_ids
    return {"ids": ids, "sup": sup, "type": "rep", "task_id": ex["task_id"],
            "n_spans": len(spans_txt)}


# ---------------------------------------------------------------------------
# plans with holes (holed generation, search step, hole fill)
# ---------------------------------------------------------------------------

def hole_gen_example(tok, rec: Dict) -> Dict:
    """Generation target = the hindsight-holed reference plan."""
    return gen_example(tok, {"goal": rec["goal"], "initial_obs": rec["initial_obs"],
                             "plan": rec["plan"], "task_id": rec["task_id"]})


def hole_slot_example(tok, rec: Dict) -> Dict:
    """search / fill: masked placeholder occurrences, padded targets."""
    from ..sketch import evidence_block, hole_canvas
    ctx = {"goal": rec["goal"], "initial_obs": rec["initial_obs"], "actions": ALFWORLD_ACTION_GRAMMAR,
           "evidence": evidence_block([{"action": c, "actual_obs": o} for c, o in rec["history"]])}
    ids, slots = hole_canvas(tok, rec["plan_text"], rec["masked"], ctx, MASK_ID,
                             fills=rec["fills"], only_first=rec.get("only_first"))
    return {"ids": ids, "sup": [p for s, e, _ in slots for p in range(s, e)], "type": rec["type"],
            "task_id": rec["task_id"]}


# ---------------------------------------------------------------------------
# KEEP/FIX token editing (tag + padded span repair)
# ---------------------------------------------------------------------------

def _edit_ctx(ex: Dict) -> Dict:
    """SA_TRAIN_HISTORY=full: the evidence block in the inference format of
    SA_REPAIR_HISTORY=full (initial observation + every step of every run,
    verbatim); default: the most recent 20 steps, truncated."""
    import os
    ff = ex.get("first_fail") or {}
    if os.environ.get("SA_TRAIN_HISTORY", "recent") == "full":
        # full evidence: initial observation + all steps across runs
        all_steps = []
        for run in (ex.get("runs") or [ex["history"]]):
            all_steps.extend(run)
        ev = evidence_lines(all_steps) + ("\n" + ex.get("initial_obs", "") if ex.get("initial_obs") else "")
    else:
        ev = evidence_lines(ex["history"])
    return {"expected": ff.get("expected", ""), "observed": ff.get("observed", ""),
            "evidence": ev, "initial_obs": ex.get("initial_obs", "")}


def tag_example(tok, ex: Dict, lab: Dict) -> Dict:
    """Plan tokens visible; target ' fix' on every token of a FIX span, else ' ok'."""
    from ..revise import TAG_FIX, TAG_OK, plan_ids, tag_canvas
    ptok = plan_ids(tok, lab["draft"])
    ids, pos = tag_canvas(tok, ptok, _edit_ctx(ex))
    flags = [False] * len(ptok)
    for a, b, _ in lab["spans"]:
        for i in range(a, b):
            flags[i] = True
    t_ok = tok(TAG_OK, add_special_tokens=False).input_ids[0]
    t_fix = tok(TAG_FIX, add_special_tokens=False).input_ids[0]
    return {"ids": ids, "sup": pos, "tgt": [t_fix if f else t_ok for f in flags], "type": "tag",
            "task_id": ex["task_id"], "n_fix": sum(flags)}


def span_example(tok, ex: Dict, lab: Dict, rng: random.Random) -> Dict:
    """Every FIX span re-written as its replacement + [delete] padding; slot
    length as at inference (len * factor + slack, never shorter than the
    replacement + 1)."""
    from ..revise import EDIT_FACTORS, MERGE_GAPS, merge_spans, plan_ids, repair_canvas, span_length
    ptok = plan_ids(tok, lab["draft"])
    fills, spans = [], []
    # merge gap sampled per example, so the repairer copes with any gap chosen
    # at inference (calibrated on dev)
    merged = merge_spans([tuple(s) for s in lab["spans"]], ptok, rng.choice(MERGE_GAPS))
    for a, b, r in merged:
        L = max(span_length(b - a, rng.choice(EDIT_FACTORS)), len(r) + 1)
        fills.append(list(r) + [DELETE_ID] * (L - len(r)))
        spans.append((a, b))
    ids, slots = repair_canvas(tok, ptok, spans, [len(f) for f in fills], _edit_ctx(ex), MASK_ID, fills)
    sup = [p for s, e in slots for p in range(s, e)]
    return {"ids": ids, "sup": sup, "type": "span", "task_id": ex["task_id"]}


