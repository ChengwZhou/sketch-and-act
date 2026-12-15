"""Token-level KEEP/FIX editing of a failed plan (LLaDA2.2-style Levenshtein
editing collapsed to two labels).

Every token of the failed plan is tagged KEEP or FIX in ONE forward pass over
a diagnosis canvas (execution evidence in context, plan tokens visible).  Runs
of FIX tokens become spans; each span is re-masked with padding
(len * factor + slack) and infilled jointly; a span's replacement ends at its
first [delete] token.  So substitution, deletion (replacement shorter / empty)
and insertion (replacement longer) are one operation, and the padding gives
inserted content room without a separate INSERT step.

Labels come from aligning the failed plan with a verified successful plan
(sft/edit_labels): replaced / deleted draft tokens are FIX; a pure insertion
flags the draft token right after the gap (the one before it at the end), and
that token's span re-writes the inserted content plus the token itself.

The canvas builders here are shared by training (sft/formats) and inference
(pipeline via FailureDetector 'edit'), so both see identical token layouts.
"""
from __future__ import annotations

import difflib
import os
import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .prompts.alfworld_prompts import build_repair_prompt_prefix, build_repair_prompt_suffix

TAG_REASON = "Diagnose the plan: mark every plan token as ok or fix"
REPAIR_REASON = "Execution feedback contradicts the plan at the masked spans"
TAG_OK, TAG_FIX = " ok", " fix"
# one slot length per span (len * 1.5 + slack): for short spans the slack
# dominates, so several factors gave near-identical canvases at 3x the cost,
# plus a confidence-based choice among them; train and test use the same rule
EDIT_FACTORS = (1.5,)
# room for inserted content per span; set from the data (edit_labels writes
# edit_cfg.json: p95 of the net inserted length, >= 48) and passed via env
EDIT_SLACK = int(os.environ.get("SA_REVISE_SLACK", "48"))
DELETE_ID = 151643        # <|endoftext|>: the planner's [delete] / stop token
# bound on RelaxedConfidence rounds per repair (each commits >= 1 token); masks
# left after the budget are filled by one final argmax forward
EDIT_MAX_STEPS = int(os.environ.get("SA_REVISE_MAX_STEPS", "128"))
# FIX runs separated by <= MERGE_GAP kept tokens are repaired as one span (the
# kept tokens are re-written): fewer spans -> fewer padding slots.  Training
# samples the gap from MERGE_GAPS (augmentation); inference uses
# SA_MERGE_GAP, calibrated on dev together with the threshold.
MERGE_GAPS = (0, 2, 16)
MERGE_GAP = int(os.environ.get("SA_MERGE_GAP", "2"))
# at most this fraction of plan tokens is FIX at inference (keep the highest
# p(fix)); set from the data (p99 of the train label FIX fraction, edit_cfg.json)
FIX_BUDGET = float(os.environ.get("SA_FIX_BUDGET", "0.25"))

Span = Tuple[int, int, List[int]]     # draft tokens [a, b) -> replacement token ids


# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------

def levenshtein_opcodes(d: Sequence[int], t: Sequence[int]) -> Tuple[List[Tuple], int]:
    """Exact minimum edit (unit-cost substitute / delete / insert) between token
    sequences, as difflib-style opcodes over maximal non-equal runs, plus the
    edit distance.  O(len(d) * len(t)) dynamic programme (numpy rows)."""
    import numpy as np
    n, m = len(d), len(t)
    t_arr = np.asarray(t, dtype=np.int64)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[0] = np.arange(m + 1)
    for i in range(1, n + 1):
        sub = D[i - 1, :-1] + (t_arr != d[i - 1])
        row = np.empty(m + 1, dtype=np.int32)
        row[0] = i
        row[1:] = np.minimum(sub, D[i - 1, 1:] + 1)
        # insertions: row[j] = min_{k<=j} row[k] + (j - k)  (prefix-min scan)
        idx = np.arange(m + 1, dtype=np.int32)
        D[i] = np.minimum.accumulate(row - idx) + idx
    # backtrace -> per-position ops, then group into runs
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i - 1] == t[j - 1] and D[i, j] == D[i - 1, j - 1]:
            ops.append(("equal", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + 1:
            ops.append(("replace", i - 1, j - 1)); i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            ops.append(("delete", i - 1, j)); i -= 1
        else:
            ops.append(("insert", i, j - 1)); j -= 1
    ops.reverse()
    runs, cur = [], None          # (equal?, i1, i2, j1, j2)
    for op, i0, j0 in ops:
        eq = op == "equal"
        di = 0 if op == "insert" else 1
        dj = 0 if op == "delete" else 1
        if cur is not None and cur[0] == eq:
            cur = (eq, cur[1], cur[2] + di, cur[3], cur[4] + dj)
        else:
            if cur is not None:
                runs.append(cur)
            cur = (eq, i0, i0 + di, j0, j0 + dj)
    if cur is not None:
        runs.append(cur)
    return [("equal" if e else "edit", a, b, c, e2) for e, a, b, c, e2 in runs], int(D[n, m])


def align_spans(draft: Sequence[int], target: Sequence[int]) -> Tuple[List[Span], int]:
    """Minimal edit of draft into target as FIX spans (non-empty draft ranges)
    and the exact edit distance.  apply_spans(draft, spans) == target."""
    d, t = list(draft), list(target)
    edits: List[Span] = []
    opcodes, cost = levenshtein_opcodes(d, t)
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            continue
        edits.append((i1, i2, t[j1:j2]))
    # zero-width insertions absorb a neighbouring draft token
    out: List[Span] = []
    k = 0
    while k < len(edits):
        a, b, r = edits[k]
        if a == b:
            if out and out[-1][1] == a:                           # right after a span: extend it
                pa, pb, pr = out[-1]
                out[-1] = (pa, pb, pr + r)
                k += 1
                continue
            if k + 1 < len(edits) and edits[k + 1][0] == a:       # merge into next edit
                na, nb, nr = edits[k + 1]
                edits[k + 1] = (a, nb, r + nr)
                k += 1
                continue
            if a < len(d):
                a, b, r = a, a + 1, r + [d[a]]
            elif a > 0:
                a, b, r = a - 1, a, [d[a - 1]] + r
            else:
                k += 1
                continue
        if out and out[-1][1] >= a:                                   # adjacent / overlap
            pa, pb, pr = out[-1]
            out[-1] = (pa, max(pb, b), pr + r)
        else:
            out.append((a, b, r))
        k += 1
    return out, cost


def apply_spans(draft: Sequence[int], spans: Sequence[Span]) -> List[int]:
    res, prev = [], 0
    for a, b, r in spans:
        res += list(draft[prev:a]) + list(r)
        prev = b
    return res + list(draft[prev:])


def merge_runs(runs: Sequence[Tuple[int, int]], gap: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for a, b in runs:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def merge_spans(spans: Sequence[Span], draft: Sequence[int], gap: int) -> List[Span]:
    """Label spans merged like merge_runs; the kept draft tokens in between
    become part of the replacement (copied)."""
    out: List[Span] = []
    for a, b, r in spans:
        if out and a - out[-1][1] <= gap:
            pa, pb, pr = out[-1]
            out[-1] = (pa, b, list(pr) + list(draft[pb:a]) + list(r))
        else:
            out.append((a, b, list(r)))
    return out


def budget_flags(p_fix: Sequence[float], threshold: float, budget: float = None) -> List[bool]:
    """p > threshold, at most ``budget`` of the tokens (highest p kept); the
    argmax token when none clears the threshold."""
    budget = FIX_BUDGET if budget is None else budget
    flags = [p > threshold for p in p_fix]
    cap = max(1, int(budget * len(p_fix)))
    if sum(flags) > cap:
        keep = set(sorted(range(len(p_fix)), key=lambda i: -p_fix[i])[:cap])
        flags = [f and i in keep for i, f in enumerate(flags)]
    if not any(flags) and p_fix:
        flags[max(range(len(p_fix)), key=p_fix.__getitem__)] = True
    return flags


def fix_runs(flags: Sequence[bool]) -> List[Tuple[int, int]]:
    runs, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        elif not f and start is not None:
            runs.append((start, i)); start = None
    return runs


# ---------------------------------------------------------------------------
# canvases (token layouts shared by training and inference)
# ---------------------------------------------------------------------------

def _prefix_ids(tok, reason: str, ctx: Dict) -> List[int]:
    if ctx.get("prefix_text") is not None:
        # other domains (e.g. code): caller-provided context, same layout
        mode = "Diagnose: mark every token as ok or fix" if reason == TAG_REASON else \
            "Repair: rewrite the masked spans"
        return tok(f"{ctx['prefix_text']}\nMode: {mode}\n{ctx.get('body_header', '')}",
                   add_special_tokens=True).input_ids
    pre = build_repair_prompt_prefix(step_id="", reason=reason, expected=ctx.get("expected", ""),
                                     observed=ctx.get("observed", ""), plan_prefix="",
                                     evidence=ctx.get("evidence", ""))
    if ctx.get("initial_obs"):
        # the room's receptacles: lets a repair name places not yet visited
        head, rest = pre.split("\n", 1)
        pre = f"{head}\nInitial observation: {ctx['initial_obs']}\n{rest}"
    return tok(pre, add_special_tokens=True).input_ids


def _suffix_ids(tok, ctx: Optional[Dict] = None) -> List[int]:
    if ctx and ctx.get("suffix_text") is not None:
        return tok(ctx["suffix_text"], add_special_tokens=False).input_ids
    return tok(build_repair_prompt_suffix(""), add_special_tokens=False).input_ids


def plan_ids(tok, plan_text: str) -> List[int]:
    return tok(plan_text, add_special_tokens=False).input_ids


def tag_canvas(tok, plan_tok: List[int], ctx: Dict) -> Tuple[List[int], List[int]]:
    """(ids, positions of the plan tokens).  Plan tokens are visible; the model
    predicts ' ok' / ' fix' at each plan position."""
    pre = _prefix_ids(tok, TAG_REASON, ctx)
    ids = pre + list(plan_tok) + _suffix_ids(tok, ctx)
    return ids, list(range(len(pre), len(pre) + len(plan_tok)))


def span_length(n: int, factor: float, slack: int = EDIT_SLACK) -> int:
    return max(8, int(round(factor * n)) + slack)


def repair_canvas(tok, plan_tok: List[int], spans: Sequence[Tuple[int, int]], lengths: Sequence[int],
                  ctx: Dict, mask_id: int, fills: Optional[Sequence[List[int]]] = None):
    """Plan tokens with every span [a, b) replaced by lengths[k] slots: masks
    (inference) or the padded replacement ``fills[k]`` (training).
    Returns (ids, [(start, end) of each span's slots])."""
    ids = _prefix_ids(tok, REPAIR_REASON, ctx)
    slots, prev = [], 0
    for k, ((a, b), L) in enumerate(zip(spans, lengths)):
        ids += list(plan_tok[prev:a])
        s = len(ids)
        ids += list(fills[k]) if fills is not None else [mask_id] * L
        slots.append((s, len(ids)))
        prev = b
    ids += list(plan_tok[prev:]) + _suffix_ids(tok, ctx)
    return ids, slots


# ---------------------------------------------------------------------------
# inference
# ---------------------------------------------------------------------------

@torch.no_grad()
def tag_probs(planner, plan_text: str, ctx: Dict) -> Tuple[List[int], List[float]]:
    """(plan token ids, p(fix) per plan token) from one forward."""
    from .models.compat import dlm_logits_at
    from . import cost
    tok = planner.tokenizer
    ptok = plan_ids(tok, plan_text)
    ids, pos = tag_canvas(tok, ptok, ctx)
    x = torch.tensor([ids], device=planner.device)
    t_ok = tok(TAG_OK, add_special_tokens=False).input_ids[0]
    t_fix = tok(TAG_FIX, add_special_tokens=False).input_ids[0]
    cost.STATS["dlm_forwards"] += 1
    cost.STATS["dlm_batches"] += 1
    cost.STATS["dlm_tokens"] += len(ids)
    logits = dlm_logits_at(planner.model, x, torch.tensor(pos, device=x.device))[0].float()
    p = torch.softmax(torch.stack([logits[:, t_ok], logits[:, t_fix]], -1), -1)[:, 1]
    return ptok, p.tolist()


@torch.no_grad()
def edit_repair(planner, plan_text: str, ctx: Dict, threshold: float = 0.5,
                ptok: Optional[List[int]] = None, p_fix: Optional[List[float]] = None,
                merge_gap: Optional[int] = None, runs: Optional[List[Tuple[int, int]]] = None,
                validate=None) -> Dict:
    """``runs``: repair these token spans instead of the tagged ones (e.g. a
    region chosen by another detector).  ``validate(text) -> bool``: output
    validity (default: the plan parses)."""
    """KEEP/FIX tagging + padded span infill.  Returns {text, spans, p_fix_max, ...}."""
    from .models.compat import dlm_logits, relaxed_infill_multi
    from .plan_parser import parse_plan
    tok = planner.tokenizer
    if ptok is None or p_fix is None:
        ptok, p_fix = tag_probs(planner, plan_text, ctx)
    if runs is None:
        flags = budget_flags(p_fix, threshold)
        runs = merge_runs(fix_runs(flags), MERGE_GAP if merge_gap is None else merge_gap)
    else:
        flags = [False] * len(ptok)
        for a, b in runs:
            for i in range(a, b):
                flags[i] = True
    if validate is None:
        validate = lambda t: (lambda sp: sp is not None and sp.num_steps() > 0)(parse_plan(t))  # noqa: E731
    best = None
    for f in EDIT_FACTORS:
        lengths = [span_length(b - a, f) for a, b in runs]
        ids, slots = repair_canvas(tok, ptok, runs, lengths, ctx, planner.mask_id)
        x = torch.tensor([ids], device=planner.device)
        out, confs = relaxed_infill_multi(
            planner.model, x, slots, mask_id=planner.mask_id, threshold=planner.repair_threshold,
            eta_min=planner.repair_eta_min, kappa=planner.repair_kappa, radius=planner.repair_radius,
            temperature=planner.gen_temperature, max_steps=EDIT_MAX_STEPS)
        left = out[0] == planner.mask_id
        if left.any():
            fill = dlm_logits(planner.model, out)[0].argmax(-1)
            out[0, left] = fill[left]
        new, prev, scores = [], 0, []
        for (a, b), (s, e), conf in zip(runs, slots, confs):
            fill = out[0, s:e].tolist()
            cut = next((i for i, t in enumerate(fill) if t == DELETE_ID), len(fill))
            new += ptok[prev:a] + fill[:cut]
            prev = b
            scores.append(float(torch.log(conf[:cut].clamp_min(1e-6)).mean()) if cut else 0.0)
        new += ptok[prev:]
        text = tok.decode(new, skip_special_tokens=True)
        valid = bool(validate(text))
        cand = (valid, new != ptok, sum(scores) / max(1, len(scores)), f, text)
        if best is None or cand[:3] > best[:3]:
            best = cand
    return {"text": best[4], "valid": best[0], "changed": best[1], "factor": best[3],
            "spans": runs, "n_fix": sum(flags), "n_tokens": len(ptok),
            "p_fix_max": max(p_fix) if p_fix else 0.0}
