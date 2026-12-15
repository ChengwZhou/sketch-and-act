"""
Closed-loop recovery for the ALFWorld executor.

The plan is open-loop: it guesses where objects are (usually ``cabinet 1``).
When a leaf action fails, ``Explorer`` uses the environment's own feedback
(observations + admissible commands) to recover:

  take X from R      -> search receptacles until an X is takeable, take it
  put/heat/cool/clean X ... R
                     -> acquire X if not held, go to R, open R if closed, retry
  go to R (missing)  -> snap to an existing receptacle of the same type
  open R             -> go to R first, then open
  use L              -> find the receptacle holding L, go there, retry

Every env action spent here counts against the executor's step budget.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Set, Tuple

# State adjectives the planner glues onto object names ("hot mug 1").
_ADJ = r"(?:clean|cleaned|hot|heated|warm|cold|cool|cooled|chilled|dirty|sliced|washed)"
_ADJ_RE = re.compile(rf"\b{_ADJ}\s+(?=[a-z]+(?:\s[a-z]+)?\s\d+\b)")

# Receptacles that hold things on top (one action to inspect) are searched
# before containers that must also be opened (two actions).
_CONTAINERS = {"cabinet", "drawer", "fridge", "microwave", "safe", "box"}

_OBJ_LIST_RE = re.compile(r"\b(?:a|an) ([a-z]+(?: [a-z]+)*? \d+)")


def rtype(name: str) -> str:
    """'cabinet 12' -> 'cabinet'."""
    return re.sub(r"\s*\d+\s*$", "", name.strip())


_VERB_FOR_RECEP = {"fridge": "cool", "microwave": "heat", "sinkbasin": "clean"}
_VERBS = {"go", "take", "put", "open", "close", "clean", "heat", "cool",
          "use", "examine", "inventory", "look"}


def strip_adjectives(action: str) -> str:
    """Drop state adjectives from object names, never from the verb
    ('cool tomato 1 with fridge 1' keeps its 'cool')."""
    a = action.strip()
    head = "go to" if a.startswith("go to ") else a.split(" ", 1)[0]
    if head in ("clean", "heat", "cool", "go to", "take", "put", "open",
                "close", "use", "examine"):
        return head + _ADJ_RE.sub("", a[len(head):])
    return _ADJ_RE.sub("", a)


def restore_verb(action: str) -> str:
    """'tomato 1 with fridge 1' (verb dropped upstream) -> 'cool tomato 1 with fridge 1'."""
    a = action.strip()
    if a.split(" ", 1)[0] in _VERBS:
        return action  # verb already present
    m = re.match(r"^([a-z]+(?: [a-z]+)* \d+) with ([a-z]+) (\d+)$", a)
    if m and m.group(2) in _VERB_FOR_RECEP:
        return f"{_VERB_FOR_RECEP[m.group(2)]} {m.group(1)} with {m.group(2)} {m.group(3)}"
    return action


def parse_objects(text: str) -> List[str]:
    """Objects listed after 'you see' in an observation."""
    i = text.lower().find("you see")
    if i < 0:
        return []
    seg = text[i:].lower()
    if seg.startswith("you see nothing"):
        return []
    return _OBJ_LIST_RE.findall(seg)


def split_action(a: str) -> Tuple[str, str, str]:
    """-> (verb, obj, recep). Missing parts are ''."""
    a = a.strip()
    m = re.match(r"^go to (.+)$", a)
    if m:
        return "go to", "", m.group(1)
    m = re.match(r"^take (.+?) from (.+)$", a)
    if m:
        return "take", m.group(1), m.group(2)
    m = re.match(r"^put (.+?) in/on (.+)$", a)
    if m:
        return "put", m.group(1), m.group(2)
    m = re.match(r"^(clean|heat|cool) (.+?) with (.+)$", a)
    if m:
        return m.group(1), m.group(2), m.group(3)
    m = re.match(r"^(open|close) (.+)$", a)
    if m:
        return m.group(1), "", m.group(2)
    m = re.match(r"^(use|examine) (.+)$", a)
    if m:
        return m.group(1), m.group(2), ""
    return a.split(" ")[0] if a else "", "", ""


def is_nothing(obs: str) -> bool:
    return obs.strip().lower().startswith("nothing happens")


class World:
    """Agent-side belief state built from observations."""

    def __init__(self, initial_obs: str, admissible: Optional[List[str]]) -> None:
        self.receps: List[str] = []
        for r in parse_objects(initial_obs):
            if r not in self.receps:
                self.receps.append(r)
        for c in admissible or []:
            if c.startswith("go to ") and c[6:] not in self.receps:
                self.receps.append(c[6:])
        self.loc: Optional[str] = None
        self.holding: Optional[str] = None
        self.closed: Set[str] = set()
        self.opened: Set[str] = set()
        self.visited: Set[str] = set()
        self.seen: Dict[str, str] = {}  # object -> receptacle

    # -- belief update --------------------------------------------------
    def update(self, action: str, obs: str) -> None:
        if is_nothing(obs):
            return
        verb, obj, rec = split_action(action)
        low = obs.lower()
        if verb == "go to":
            self.loc = rec
            self.visited.add(rec)
            if f"the {rec} is closed" in low:
                self.closed.add(rec)
            elif f"the {rec} is open" in low:
                self.opened.add(rec)
            for o in parse_objects(obs):
                self.seen[o] = rec
        elif verb == "open":
            self.closed.discard(rec)
            self.opened.add(rec)
            for o in parse_objects(obs):
                self.seen[o] = rec
        elif verb == "close":
            self.opened.discard(rec)
            self.closed.add(rec)
        elif verb == "take":
            self.holding = obj
            self.seen.pop(obj, None)
        elif verb == "put":
            self.holding = None
            self.seen[obj] = rec

    # -- helpers ----------------------------------------------------------
    def snap_recep(self, rec: str) -> Optional[str]:
        """Existing receptacle for ``rec``: itself, else first of same type."""
        if rec in self.receps or not self.receps:
            return rec
        same = [r for r in self.receps if rtype(r) == rtype(rec)]
        unvisited = [r for r in same if r not in self.visited]
        return (unvisited or same or [None])[0]

    def held_of_type(self, t: str) -> Optional[str]:
        if self.holding and rtype(self.holding) == t:
            return self.holding
        return None

    def search_order(self, hint: Optional[str], avoid: Optional[str]) -> List[str]:
        def done(r: str) -> bool:
            # fully inspected: visited and (not a container or already opened)
            return r in self.visited and (r not in self.closed or r in self.opened)

        cands = [r for r in self.receps if not done(r) and r != avoid]
        cands.sort(key=lambda r: (rtype(r) in _CONTAINERS, self.receps.index(r)))
        if hint and hint in cands:
            cands.remove(hint)
            cands.insert(0, hint)
        if avoid and avoid in self.receps and not done(avoid):
            cands.append(avoid)
        return cands

    def summary(self, limit: int = 15) -> str:
        items = [f"{o} at {r}" for o, r in list(self.seen.items())[:limit]]
        s = "; ".join(items) if items else "none"
        return f"holding: {self.holding or 'nothing'}; seen objects: {s}"


class Explorer:
    """Runs recovery sub-routines through a ``do(action) -> obs`` callback.

    ``do`` performs one env step (and updates the world). ``budget_left``
    returns remaining env actions; ``admissible`` returns current commands.
    """

    def __init__(
        self,
        world: World,
        do: Callable[[str], str],
        budget_left: Callable[[], int],
        admissible: Callable[[], List[str]],
        finished: Callable[[], bool],
    ) -> None:
        self.w = world
        self.do = do
        self.budget_left = budget_left
        self.admissible = admissible
        self.finished = finished

    # -- pre-step normalisation -------------------------------------------
    def normalize(self, action: str) -> Optional[str]:
        """Clean up an action before sending it. None => skip (no-op)."""
        a = restore_verb(strip_adjectives(action))
        verb, obj, rec = split_action(a)
        if verb == "go to":
            r = self.w.snap_recep(rec)
            if r is None or r == self.w.loc:
                return None
            return f"go to {r}"
        if verb == "take" and obj and self.w.held_of_type(rtype(obj)):
            return None  # already holding one
        if verb in ("put", "clean", "heat", "cool") and obj:
            held = self.w.held_of_type(rtype(obj))
            if held:
                a = a.replace(obj, held, 1)
        if verb == "take" and obj:
            # pick the instance that is actually takeable here, if any
            here = self._takeable(rtype(obj))
            if here and f"take {obj} from {rec}" not in self.admissible():
                return here[0]
        return a

    # -- recovery -------------------------------------------------------
    def recover(self, action: str) -> bool:
        """Try to make ``action``'s intent succeed. Returns True on success."""
        verb, obj, rec = split_action(action)
        t = rtype(obj) if obj else ""
        if verb == "take" and t:
            return self.acquire(t, hint=self.w.snap_recep(rec) if rec else None)
        if verb in ("put", "clean", "heat", "cool") and t and rec:
            if not self.w.held_of_type(t):
                if not self.acquire(t, hint=None, avoid=self.w.snap_recep(rec)):
                    return False
            target = self.w.snap_recep(rec)
            if target is None or not self.goto(target):
                return False
            if verb == "put" and target in self.w.closed and target not in self.w.opened:
                self.step(f"open {target}")
            held = self.w.held_of_type(t) or obj
            if verb == "put":
                return self.try_action(f"put {held} in/on {target}")
            return self.try_action(f"{verb} {held} with {target}")
        if verb == "open" and rec:
            target = self.w.snap_recep(rec)
            if target is None or not self.goto(target):
                return False
            return self.try_action(f"open {target}")
        if verb == "go to" and rec:
            target = self.w.snap_recep(rec)
            return bool(target) and self.goto(target)
        if verb == "use" and t:
            if not self.locate(t):
                return False
            lamp = next((c for c in self.admissible() if c.startswith(f"use {t} ")), None)
            return self.try_action(lamp or f"use {obj}")
        return False

    # -- primitives -----------------------------------------------------
    def step(self, action: str) -> Optional[str]:
        if self.budget_left() <= 0 or self.finished():
            return None
        return self.do(action)

    def try_action(self, action: str) -> bool:
        obs = self.step(action)
        return obs is not None and not is_nothing(obs)

    def goto(self, rec: str) -> bool:
        if self.w.loc == rec:
            return True
        return self.try_action(f"go to {rec}")

    def _takeable(self, t: str) -> List[str]:
        loc = self.w.loc
        if not loc:
            return []
        adm = self.admissible()
        if adm:
            return [c for c in adm
                    if c.startswith("take ") and c.endswith(f" from {loc}")
                    and rtype(split_action(c)[1]) == t]
        return [f"take {o} from {loc}" for o, r in self.w.seen.items()
                if r == loc and rtype(o) == t]

    def _visible_here(self, t: str) -> bool:
        return any(r == self.w.loc and rtype(o) == t for o, r in self.w.seen.items())

    def _inspect(self, rec: str) -> bool:
        """Go to rec and open it if closed. False if out of budget/unreachable."""
        if not self.goto(rec):
            return False
        if rec in self.w.closed and rec not in self.w.opened:
            self.step(f"open {rec}")
        return True

    def acquire(self, t: str, hint: Optional[str] = None, avoid: Optional[str] = None) -> bool:
        """Find an object of type ``t`` and take it."""
        if self.w.held_of_type(t):
            return True
        if self.w.holding and not self.drop():
            return False
        # 1) already seen somewhere
        known = [r for o, r in self.w.seen.items() if rtype(o) == t and r != avoid]
        order = known + [r for r in self.w.search_order(hint, avoid) if r not in known]
        for r in order:
            if self.budget_left() <= 1 or self.finished():
                return False
            if not self._inspect(r):
                continue
            for cmd in self._takeable(t):
                if self.try_action(cmd):
                    return True
        return False

    def drop(self) -> bool:
        """Put down whatever is held (hands must be empty to take)."""
        held = self.w.holding
        if not held:
            return True
        here = [c for c in self.admissible() if c.startswith(f"put {held} in/on ")]
        if here:
            return self.try_action(here[0])
        surfaces = [r for r in self.w.receps if rtype(r) not in _CONTAINERS]
        for r in surfaces[:3]:
            if self.budget_left() <= 2 or not self.goto(r):
                continue
            if self.try_action(f"put {held} in/on {r}"):
                return True
        return False

    def locate(self, t: str) -> bool:
        """Go to the receptacle where an object of type ``t`` is (e.g. desklamp)."""
        if any(c.startswith(f"use {t} ") for c in self.admissible()):
            return True
        known = [r for o, r in self.w.seen.items() if rtype(o) == t]
        order = known + [r for r in self.w.search_order(None, None) if r not in known]
        for r in order:
            if self.budget_left() <= 1 or self.finished():
                return False
            if not self._inspect(r):
                continue
            if self._visible_here(t) or any(
                c.startswith(f"use {t} ") for c in self.admissible()
            ):
                return True
        return False
