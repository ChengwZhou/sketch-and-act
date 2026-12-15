"""Plans with holes: defer what cannot be known at planning time, infill it
once it is observed.

Hindsight rule: a plan argument is a hole iff its value depends on a fact that
first appears in a later observation.  In ALFWorld that is, for the k-th
object the plan acquires (take / use):
  [Ok]  its instance number (objects are never listed in the initial
        observation),
  [Lk]  the receptacle it is found at (R in "take O from R" and the
        "goto R" / "open R" leading there).
Everything else (receptacles named by the goal, appliances, target
receptacles) stays explicit.

The planner generates a holed plan; at execution time
  * a step "goto [Lk]" is a SEARCH step: the planner infills [Lk] with the next
    receptacle to inspect (given the execution evidence), the agent goes there
    and opens it if closed, until an object of the hole's type is observed;
  * then all occurrences of [Ok] and [Lk] are FILLED jointly by infill
    (conditioned on the whole plan and the evidence) and execution continues;
  * steps without unbound holes are executed by the usual executor.
Canvas builders are shared by training (sft/formats) and inference.
"""
from __future__ import annotations

import copy
import logging
import os
import re
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .sft import plans as P

logger = logging.getLogger(__name__)

HOLE = re.compile(r"\[(O|L)(\d+)\]")
SLOT = 8                   # slots per masked placeholder occurrence (value + [delete] padding)
EVIDENCE_CHARS = 400       # per observation (object lists must survive truncation)
EVIDENCE_LINES = 30
DELETE_ID = 151643
_OBJ = re.compile(r"\ban? ([a-z]+) (\d+)")


# ---------------------------------------------------------------------------
# hindsight holes
# ---------------------------------------------------------------------------

def sketch_plan(plan: Dict) -> Tuple[Dict, Dict[str, str]]:
    """Replace hidden-fact arguments of a (verified) plan by placeholders.
    Returns (holed plan dict, {placeholder: hidden value})."""
    p = copy.deepcopy(plan)
    steps = [s for sg in p["subgoals"] for s in sg["steps"]]
    binds: Dict[str, str] = {}
    k = 0
    for idx, s in enumerate(steps):
        a = s["action"]
        if a == "take":
            m = re.match(r"(.+?) from (.+)$", s["args"])
            if not m:
                continue
            obj, loc = m.group(1), m.group(2)
        elif a == "use":
            obj = s["args"]
            prev = [t for t in steps[:idx] if t["action"] == "goto"]
            loc = prev[-1]["args"] if prev else None
        else:
            continue
        name, _, num = obj.rpartition(" ")
        if not name or not num.isdigit():
            continue
        k += 1
        O, L = f"[O{k}]", f"[L{k}]"
        binds[O], binds[L] = num, loc
        s["args"] = f"{name} {O} from {L}" if a == "take" else f"{name} {O}"
        j = idx - 1
        while j >= 0 and steps[j]["action"] in ("goto", "open") and steps[j]["args"] == loc:
            steps[j]["args"] = L
            j -= 1
        for t in steps[idx + 1:]:
            t["args"] = re.sub(rf"\b{re.escape(obj)}\b", f"{name} {O}", t["args"])
    think = p.get("think", "")
    q = P.refresh_text_fields(p)
    q["think"] = think
    return q, binds


def bind_text(text: str, binds: Dict[str, str]) -> str:
    for ph, v in binds.items():
        text = text.replace(ph, v)
    return text


def hole_type(text: str, k: int) -> Optional[str]:
    m = re.search(rf"([a-z]+) \[O{k}\]", text)
    return m.group(1) if m else None


def sightings(obs: str, typ: str) -> List[str]:
    i = obs.find("you see")
    return [f"{t} {n}" for t, n in _OBJ.findall(obs[i:]) if t == typ] if i >= 0 else []


# ---------------------------------------------------------------------------
# canvases
# ---------------------------------------------------------------------------

def _limits() -> Tuple[int, int, int, str]:
    """(SLOT, EVIDENCE_LINES, EVIDENCE_CHARS, search-step prefix) of the env."""
    from .envs import is_alfworld, spec
    if is_alfworld():
        return SLOT, EVIDENCE_LINES, EVIDENCE_CHARS, "[ACTION] goto [/ACTION] [ARGS] "
    S = spec()
    return 12, S.EVIDENCE_LINES, S.EVIDENCE_CHARS, "[ACTION] explore [/ACTION] [ARGS] "


def evidence_block(history: Sequence[Dict]) -> str:
    _, n_lines, n_chars, _ = _limits()
    out = []
    for h in list(history)[-n_lines:]:
        obs = " ".join(h.get("actual_obs", "").split())[:n_chars]
        out.append(f"> {h.get('action', '')} -> {obs}")
    return "\n".join(out)


def prefix_ids(tok, goal: str, initial_obs: str, actions: str, evidence: str) -> List[int]:
    from .models.compat import safe_apply_chat_template
    from .prompts.alfworld_prompts import GENERATION_SYSTEM_PROMPT, _make_user
    user = _make_user(goal=goal, obs=initial_obs, actions=actions)
    if evidence:
        user += f"\n\nExecution evidence so far:\n{evidence}"
    msgs = [{"role": "system", "content": GENERATION_SYSTEM_PROMPT}, {"role": "user", "content": user}]
    return tok(safe_apply_chat_template(tok, msgs, enable_thinking=False), add_special_tokens=True).input_ids


def hole_canvas(tok, plan_text: str, masked: Sequence[str], ctx: Dict, mask_id: int,
                fills: Optional[Dict[str, str]] = None, only_first: Optional[str] = None):
    """Prompt (goal, initial observation, evidence) + plan; every occurrence of
    a placeholder in ``masked`` becomes SLOT slots (masks, or its value +
    [delete] padding when ``fills`` is given).  ``only_first``: mask only the
    first occurrence of that placeholder that is a goto argument (search
    step); its other occurrences (intent, take, ...) stay visible.
    Returns (ids, [(start, end, placeholder)])."""
    ids = prefix_ids(tok, ctx["goal"], ctx["initial_obs"], ctx["actions"], ctx.get("evidence", ""))
    slot, _, _, search_prefix = _limits()
    slots = []
    pos, done_first = 0, set()
    for m in HOLE.finditer(plan_text):
        ph = m.group(0)
        take = ph in masked
        if only_first == ph:
            is_goto_arg = plan_text[:m.start()].endswith(search_prefix)
            take = take and is_goto_arg and ph not in done_first
        if not take:
            continue
        ids += tok(plan_text[pos:m.start()], add_special_tokens=False).input_ids
        s = len(ids)
        if fills is not None:
            v = tok(fills[ph], add_special_tokens=False).input_ids[:slot - 1]
            ids += v + [DELETE_ID] * (slot - len(v))
        else:
            ids += [mask_id] * slot
        slots.append((s, len(ids), ph))
        pos = m.end()
        done_first.add(ph)
    ids += tok(plan_text[pos:], add_special_tokens=False).input_ids
    return ids, slots


@torch.no_grad()
def infill_holes(planner, plan_text: str, masked: Sequence[str], ctx: Dict,
                 only_first: Optional[str] = None) -> Dict[str, List[str]]:
    """{placeholder: [value per masked occurrence]} by joint infill."""
    from .models.compat import dlm_logits, relaxed_infill_multi
    from . import cost
    tok = planner.tokenizer
    ids, slots = hole_canvas(tok, plan_text, masked, ctx, planner.mask_id, only_first=only_first)
    if not slots:
        return {}
    x = torch.tensor([ids], device=planner.device)
    cost.STATS["dlm_batches"] += 1
    out, _ = relaxed_infill_multi(
        planner.model, x, [(s, e) for s, e, _ in slots], mask_id=planner.mask_id,
        threshold=planner.repair_threshold, eta_min=planner.repair_eta_min,
        kappa=planner.repair_kappa, radius=planner.repair_radius, temperature=0.0,
        max_steps=4 * _limits()[0] * len(slots))
    left = out[0] == planner.mask_id
    if left.any():
        out[0, left] = dlm_logits(planner.model, out)[0].argmax(-1)[left]
    vals: Dict[str, List[str]] = {}
    for s, e, ph in slots:
        fill = out[0, s:e].tolist()
        cut = fill.index(DELETE_ID) if DELETE_ID in fill else len(fill)
        vals.setdefault(ph, []).append(tok.decode(fill[:cut], skip_special_tokens=True).strip())
    return vals


# ---------------------------------------------------------------------------
# per-role adapters
# ---------------------------------------------------------------------------

def load_role_adapters(planner, adapters: Dict[str, str]) -> None:
    """Wrap the planner's base model with one LoRA adapter per role
    ({role: adapter_dir}); use_role() switches between them.  Each role uses
    the adapter that was best on its own dev objective."""
    from peft import PeftModel
    roles = list(adapters)
    model = PeftModel.from_pretrained(planner.model, adapters[roles[0]], adapter_name=roles[0])
    for r in roles[1:]:
        model.load_adapter(adapters[r], adapter_name=r)
    model.eval()
    planner.model = model
    planner._roles = set(roles)


def use_role(planner, role: str) -> None:
    if role in getattr(planner, "_roles", ()):
        planner.model.set_adapter(role)


# ---------------------------------------------------------------------------
# agent
# ---------------------------------------------------------------------------

def _progress(env, st) -> float:
    """AgentBoard progress rate of the current run (envs that report one), else 0/1."""
    p = getattr(env, "progress", None)
    return 1.0 if st["won"] else (float(p) if isinstance(p, (int, float)) else 0.0)


class SketchAgent:
    """Generate a holed plan, search for and fill its holes during execution."""

    def __init__(self, planner, executor, max_steps: int = 60, repair_rounds: int = 0):
        """``repair_rounds`` > 0 (and ``tag`` / ``span`` adapters loaded): KEEP/FIX
        repair of the filled plan when a run ends without success.  The step
        budget ``max_steps`` is shared by all runs."""
        self.planner, self.ex, self.max_steps = planner, executor, max_steps
        self.repair_rounds = repair_rounds

    def run(self, env, goal: str, initial_obs: str, actions: str, task_id: str = "") -> Dict:
        from .plan_parser import parse_plan
        from .sft.build_data import is_hard_failure
        t0 = time.time()
        use_role(self.planner, "gen")
        raw = self.planner.generate_plan(goal, initial_obs, actions)
        t_gen = time.time() - t0
        text = raw
        holes = sorted({int(m.group(2)) for m in HOLE.finditer(text)})
        history: List[Dict] = []
        stats = {"search_infills": 0, "fill_infills": 0, "fill_fallbacks": 0, "search_fallbacks": 0,
                 "holes": len(holes), "infill_time": 0.0}
        st = {"n": 0, "done": False, "won": False, "obs": initial_obs, "at": None}
        visited, opened = [], set()
        bound: set = set()                  # instances already bound to earlier holes
        seen_at: Dict[str, str] = {}        # instance -> receptacle it was last seen at
        receps = [f"{t} {n}" for t, n in _OBJ.findall(initial_obs)]

        def adm():
            return list(getattr(env, "admissible_commands", None) or [])

        def do(cmd, step_id, kind):
            cmd = self.ex._ground_action(cmd, adm())
            try:
                obs, reward, done, _ = env.step(cmd)
            except Exception as e:  # noqa: BLE001
                obs, reward, done = str(e), 0.0, False
            st["n"] += 1
            st["obs"] = obs
            st["done"] = st["done"] or bool(done)
            st["won"] = st["won"] or (bool(done) and self.ex._is_success(obs, float(reward)))
            history.append({"step_id": step_id, "action": cmd, "actual_obs": obs, "kind": kind,
                            "hard_failure": is_hard_failure(obs)})
            if cmd.startswith("go to "):
                visited.append(cmd[6:])
                st["at"] = cmd[6:]
            if cmd.startswith("open "):
                opened.add(cmd[5:])
            if st["at"]:
                for t, n in _OBJ.findall(obs[obs.find("you see"):] if "you see" in obs else ""):
                    seen_at[f"{t} {n}"] = st["at"]
            return obs

        def available(typ):
            """instances of typ seen so far and not bound to an earlier hole,
            most recently seen last"""
            out = []
            for h in history:
                for e in sightings(h["actual_obs"], typ):
                    if e not in bound and e in seen_at:
                        if e in out:
                            out.remove(e)
                        out.append(e)
            return out

        def ctx():
            return {"goal": goal, "initial_obs": initial_obs, "actions": actions,
                    "evidence": evidence_block(history)}

        def fill(k: int):
            nonlocal text
            t1 = time.time()
            use_role(self.planner, "fill")
            vals = infill_holes(self.planner, text, [f"[O{k}]", f"[L{k}]"], ctx())
            stats["fill_infills"] += 1
            stats["infill_time"] += time.time() - t1
            typ = hole_type(text, k)
            o = (vals.get(f"[O{k}]") or [""])[0]
            loc = (vals.get(f"[L{k}]") or [""])[0]
            avail = available(typ) if typ else []
            # verified binding: an observed instance not used by an earlier
            # hole, at the receptacle it was seen at
            if not o.isdigit() or f"{typ} {o}" not in avail:
                stats["fill_fallbacks"] += 1
                if not avail:
                    return
                o = avail[-1].split()[-1]
            inst = f"{typ} {o}"
            if loc != seen_at.get(inst):
                stats["loc_corrections"] = stats.get("loc_corrections", 0) + 1
                loc = seen_at.get(inst, loc)
            bound.add(inst)
            text = text.replace(f"[O{k}]", o).replace(f"[L{k}]", loc)

        def search(k: int, sid: str):
            typ = hole_type(text, k)
            while st["n"] < self.max_steps and not st["done"]:
                if typ and available(typ):
                    return fill(k)
                t1 = time.time()
                use_role(self.planner, "search")
                cand = (infill_holes(self.planner, text, [f"[L{k}]"], ctx(),
                                     only_first=f"[L{k}]").get(f"[L{k}]") or [""])[0]
                stats["search_infills"] += 1
                stats["infill_time"] += time.time() - t1
                if cand not in receps or cand in visited:
                    stats["search_fallbacks"] += 1
                    rest = [r for r in receps if r not in visited]
                    if not rest:
                        return
                    cand = rest[0]
                obs = do(f"go to {cand}", sid, "search")
                if "is closed" in obs and st["n"] < self.max_steps:
                    do(f"open {cand}", sid, "search")

        def execute():
          i = 0
          while not st["done"] and st["n"] < self.max_steps:
            sp = parse_plan(text)
            if sp is None:
                break
            steps = sp.all_steps()
            if i >= len(steps):
                break
            s = steps[i]
            m = HOLE.search(f"{s.action} {s.args}")
            if m:
                k = int(m.group(2))
                if s.action == "goto" and f"[L{k}]" in s.args:
                    search(k, s.step_id)          # holes filled once the object is seen
                    if f"[O{k}]" in text:         # object never found: give up
                        break
                    continue                      # re-parse: the goto is now explicit
                # a hole outside a goto (e.g. a lamp on the receptacle just
                # visited): fill from the evidence, searching first if the
                # object type has not been seen yet
                typ = hole_type(text, k)
                if typ and available(typ):
                    fill(k)
                else:
                    search(k, s.step_id)
                if f"[O{k}]" in text:             # object never found: give up
                    break
                continue                          # re-parse, same step
            if (s.action == "open" and s.args in opened) or (s.action == "goto" and s.args == st["at"]):
                i += 1                            # already open / already there
                continue
            raw_a = self.ex._convert_action(s, st["obs"], goal=goal, plan_text=text,
                                            action_grammar=self.ex.env_grammar,
                                            history_dicts=[{"step_id": h["step_id"], "action": h["action"],
                                                            "expected_obs": "", "actual_obs": h["actual_obs"],
                                                            "success": not h["hard_failure"]}
                                                           for h in history])
            do(raw_a, s.step_id, "plan")
            i += 1

        t1 = time.time()
        execute()
        init_cost = {"env_steps": len(history), "t_exec": round(time.time() - t1, 3),
                     "progress": _progress(env, st)}
        runs = [list(history)]
        rounds: List[Dict] = []
        t_rep = 0.0
        can_repair = self.repair_rounds > 0 and {"tag", "span"} <= set(getattr(self.planner, "_roles", ()))
        for r in range(self.repair_rounds if can_repair else 0):
            if st["won"] or st["n"] >= self.max_steps or HOLE.search(text):
                break                       # done / out of budget / object never found
            sp = parse_plan(text)
            plan_recs = [h for h in runs[-1] if h["kind"] == "plan"] or runs[-1]
            if sp is None or not plan_recs:
                break
            from .revise import edit_repair, tag_probs
            from .evidence import repair_evidence
            ff = next((h for h in plan_recs if h["hard_failure"]), plan_recs[-1])
            step = sp.get_step(ff["step_id"])
            canon = sp.to_text()
            ectx = {"expected": step.expected_obs if step else "", "observed": ff["actual_obs"],
                    "evidence": repair_evidence(runs, initial_obs), "initial_obs": initial_obs}
            from .failure_detector import fix_step_ids
            t1 = time.time()
            use_role(self.planner, "tag")
            ptok, p = tag_probs(self.planner, canon, ectx)
            t_tag = time.time() - t1
            use_role(self.planner, "span")
            res = edit_repair(self.planner, canon, ectx, threshold=float(os.environ.get("SA_REVISE_THRESHOLD", "0.5")),
                              ptok=ptok, p_fix=p)
            t_rep += time.time() - t1
            sp_canon = parse_plan(canon)
            rounds.append({"round": r + 1, "failed_step": ff["step_id"], "observed": ff["actual_obs"],
                           "expected": ectx["expected"],
                           "step_id": fix_step_ids(self.planner.tokenizer, ptok, canon, sp_canon, res["spans"])
                           if sp_canon is not None else "",
                           "token_spans": [list(x) for x in res["spans"]],
                           "plan_before": canon, "plan_after": res["text"], "valid": res["valid"],
                           "changed": res["changed"], "n_fix": res["n_fix"], "n_tokens": res["n_tokens"],
                           "time": round(time.time() - t1, 3), "t_detect": round(t_tag, 3),
                           "t_repair": round(time.time() - t1 - t_tag, 3), "t_exec": 0.0, "env_steps": 0,
                           "success": False})
            if not res["valid"] or not res["changed"]:
                break
            text = res["text"]
            reset_fn = getattr(env, "reset_same", None) or getattr(env, "reset", None)
            try:
                reset_fn()
            except Exception as e:  # noqa: BLE001
                logger.warning("[holes] [%s] env reset for repair failed: %s", task_id, e)
            st.update(obs=initial_obs, at=None, done=False)
            visited.clear()
            opened.clear()
            bound.clear()
            n0 = len(history)
            t1 = time.time()
            execute()
            runs.append(history[n0:])
            rounds[-1].update(success=bool(st["won"]), t_exec=round(time.time() - t1, 3),
                              env_steps=len(history) - n0, progress=_progress(env, st))
        stats["unfilled_holes"] = len({m.group(0) for m in HOLE.finditer(text)})
        return {"task_id": task_id, "goal": goal, "success": bool(st["won"]),
                "progress_rate": _progress(env, st), "steps_taken": st["n"],
                "initial_plan_text": raw, "plan_text": text, "repair_attempted": bool(rounds),
                "repair_success": bool(rounds) and bool(st["won"]), "execution_history": history,
                "failure_info": {"rounds": rounds, "init_cost": init_cost,
                                 "step_id": rounds[0].get("step_id", "")} if rounds else None,
                "init_cost": init_cost,
                "latency_generate": round(t_gen, 3), "latency_execute": 0.0, "latency_repair": round(t_rep, 3),
                "latency_total": round(time.time() - t0, 3),
                "exit_reason": "success" if st["won"] else ("max_steps" if st["n"] >= self.max_steps else "plan_end"),
                "holes": stats}
