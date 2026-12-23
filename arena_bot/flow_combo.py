"""Snake v19.6: the round's score state for the planner.

The game's one-time combo: the round's first three extras (extra10 / extra50) eaten, all of one kind, double the score
on the third (``2 (s + v)``). The x50 combo fires in every round when the planner leaves every extra10 on the board
(an obstacle, it expires after 8.0 s) until the third extra50 is eaten: about +43 % per completed round (plan.md).

:class:`RoundScore196` keeps, for ONE round:

* ``combo``: ``"open"`` (fewer than three extras eaten, all extra50), ``"done"`` (it fired: a HUD step
  ``s -> 2 (s + v)``, or three extra50 eaten), ``"dead"`` (an extra10 among the first three: every extra is a normal
  target from then on), ``"late"`` (the round was joined after its start: no skipping);
* the triples eaten and spawned (T10_SURVIVE_V196: after the 10th, food is no longer a target).

Evidence, from three independent sources, merged per pickup (cell and time):

* the board: an item episode (a cell seen holding an item, any kind; the kind is the majority of its frames) that
  vanished before EARLY_S of its 8.0 s life while the frames were continuous, and whose cell was under the snake's
  body in the frames after it vanished. An item only leaves the board by being eaten (the head enters the cell, so the
  body covers it for at least two ticks), by expiring at 8.0 s, or by the level end.
* the item tracker's pickups (flow_items.ItemTracker.taken), for extra50 and triples only (an extra10 that expires
  beside the head is a false pickup there; the planner keeps extra10 next to the snake while it is skipped);
* the HUD score steps: +10, +50, the combo and x3 (with a food allowance between two readings). A +10 step counts only
  with an extra10 episode that vanished early in the window before it (an OCR digit slip is no pickup); a +50 step
  relabels an extra10 pickup of the window as an extra50 (a kind misread never kills the combo).

Robustness: lower HUD readings are ignored (held LOW_HOLD_S they become the reference); a gap between good frames
longer than FRAME_GAP_S, or a level change, closes every episode unjudged (the level end wipes the board); frozen and
blind frames are not fed in (the next good frame judges what vanished meanwhile). The x50 count is the largest of the
board / tracker count and the HUD count, so a missed pickup in one source cannot keep the combo open: the fired step
or the third extra50 in either source closes it. Pure Python, no controller state.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List, Optional, Tuple

Cell = Tuple[int, int]

LIFE_S = 8.0
EARLY_S = 7.4               # vanished younger than this = eaten (live expiries: p50 7.96 s, p95 8.06 s)
GONE_CONFIRM_S = 0.45       # an item missing this long on good frames is gone (a shorter gap is a flicker)
FRAME_GAP_S = 2.5           # good frames further apart than this (banner, lost board): what vanished is not judged
MIN_FRAMES = 2              # an episode needs this many frames to count
TRIPLE_SPAWN_S = 1.0        # a triple episode counts as a spawn once seen this long (T10 by spawns)
TRIPLE_CAP = 10
SPAWN_T10_MIN_EATEN = 8     # T10 by spawns (10 spawned, none left) needs at least this many eaten (sanity)
PICK_MERGE_S = 2.0          # board and tracker pickups of one cell within this are the same pickup
HUD_WINDOW_S = 4.0          # a HUD step matches pickups up to this long before its reading (HUD lag + 1 Hz reads)
HUD_FOOD_PER_S = 0.6        # foods (and +1 items) per second allowed between two readings
LOW_HOLD_S = 3.0
SCORE_KINDS = ("extra10", "extra50")
NOT_ITEMS = frozenset({"unknown", "barrier"})
# v19.8: the HUD x3 / +50 step is often read before the board
# (GONE_CONFIRM_S) or the tracker confirms the same pickup, so the HUD-only pick (cell None) and the later board /
# tracker pick were counted twice: a false T10 after the 9th triple (28 of 65 live rounds) and a false combo "done"
# after 2 extra50 (10 rounds). On: a board / tracker pick folds into a pending HUD-only pick of the same kind, and
# t10() rule 2 counts the HUD x3 steps, not the picks.
SCORE_DEDUP_V198 = True


# v19.10 RESTART_GATE: the final is
# about 3^10 x (s0 + ~53), s0 = the HUD score when the first triple is eaten. At the first HUD x3 step the round's
# projection is s0 (the x2 combo fired), 2 s0 (still open: a x2 to come) or s0 (dead); below RESTART_THR_V1910 the
# round is abandoned (a deliberate crash; the death -> "Incepe din nou" restart starts the next game). A combo that dies
# before the first triple abandons at once when the threshold is at least RESTART_DEAD_MIN_THR (no x2 left: the round
# cannot reach 40M). RESTART_THR_V1910 is the one number to change: 300 (board unknown, default), 500 (the board shows
# the best single game), 150 (the board sums the day).
# v19.13: the threshold is in *effective points* E (final ~ 3^10 x E): the projection already applies the x2, so an
# open combo is compared as 2 s0 and a fired or dead one as s0. 50M needs E ~ 847 (s0 ~ 424 with the x2 still to come).
# 500 (the best-single-game value: keeps the rounds whose final projects to >= ~ 30M) is supported and tested, but the
# default stays 300 (at 500 the best round of a live session, s0 462 with the combo done, 1.16M, would have been
# abandoned). settings.json "snake_restart_threshold" overrides it.
RESTART_THR_V1910 = 300
RESTART_DEAD_MIN_THR = 300
T1_BOARD_WAIT_S = 3.0       # a board / tracker triple pickup with no HUD x3 step this long after it: s0 = HUD // 3


def restart_projection(s0, combo):
    """The T1 projection: 2 s0 while the x2 combo is still open, else s0; None when the round was joined late."""
    if s0 is None or combo == "late":
        return None
    return 2 * s0 if combo == "open" else s0


class _Episode:
    __slots__ = ("cell", "t0", "t_last", "votes", "n", "miss_t", "body_hit", "counted_spawn")

    def __init__(self, cell, kind, now):
        self.cell = cell
        self.t0 = now
        self.t_last = now
        self.votes = Counter({kind: 1})
        self.n = 1
        self.miss_t = None          # first good frame without the item
        self.body_hit = False       # the cell was under the body while the item was missing
        self.counted_spawn = False

    @property
    def kind(self):
        return self.votes.most_common(1)[0][0]


class RoundScore196:
    """The combo / triple state of one round (see the module doc)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.live: Dict[Cell, _Episode] = {}
        self.picks: List[dict] = []         # {t, kind, cell, src:set, hud:bool}
        self.hud_events: List[tuple] = []   # (t, label)
        self.hud = None                     # last accepted HUD score
        self.hud_t = None
        self.low = None
        self.fired = False                  # the HUD showed the combo step
        self.hud_x50 = 0
        self.hud_triples = 0
        self.triples_spawned = 0
        self.vanished: List[tuple] = []     # (t, kind, cell, early) episodes judged
        self.last_t = None
        self.level = None
        self.max_level = None
        self.late = False
        self.started = False
        self.skipped_x10 = set()            # extra10 episodes left while the combo was open (diagnostics)
        self.forced_x10 = 0                 # plans that had to eat an extra10 (diagnostics, set by the controller)
        self.log: List[tuple] = []
        self._seen_taken = set()
        self.t1 = None                      # v19.10: (t, s0, combo) at the first HUD x3 step
        self.dead_t = None                  # v19.10: when the combo was first seen dead before any triple
        self.t1_missed = False              # v19.10: the first HUD x3 step came after a triple already eaten

    # ------------------------------------------------------------------ inputs
    def update(self, now: float, items: Dict[Cell, str], snake: Iterable[Cell], level: Optional[int] = None,
               hud_score=None, taken: Iterable = ()) -> None:
        """One good (recognised, moving or still) frame: ``items`` cell -> kind seen on it, ``snake`` head first,
        the HUD ``level`` and ``hud_score`` hints (None when blank), ``taken`` the item tracker's (t, kind, cell)."""
        snake = tuple(tuple(c) for c in (snake or ()))
        if isinstance(level, bool) or not isinstance(level, int) or level <= 0:
            level = None
        if not self.started:
            self.started = True
            if (level is not None and level > 1) or len(snake) > 3:
                self.late = True                    # joined after the round started: earlier pickups unknown
                self.log.append((now, "joined late"))
        elif level == 1 and self.max_level is not None and self.max_level > 1:
            self.log.append((now, "level 1 again: new round"))
            self.reset()
            self.started = True
        elif (level == 1 and (self.t1 is not None or self.dead_t is not None) and len(snake) <= 4
              and isinstance(hud_score, int) and not isinstance(hud_score, bool) and 0 <= hud_score < 10
              and self.hud is not None and self.hud >= 30):
            # v19.10: a new game at level 1 after a restart-gate decision (the same object kept by mistake): a short
            # snake and the HUD back near 0 -> forget the old round (its verdict must not end the new game)
            self.log.append((now, "level 1, short snake, HUD near 0 after a T1 decision: new round"))
            self.reset()
            self.started = True
        gap = self.last_t is not None and now - self.last_t > FRAME_GAP_S
        lchange = level is not None and self.level is not None and level != self.level
        if gap or lchange:
            self._close_all(now, "level change" if lchange else "frame gap")
        self.last_t = now
        if level is not None:
            self.level = level
            self.max_level = level if self.max_level is None else max(self.max_level, level)
        self._board(now, {tuple(c): k for c, k in (items or {}).items() if k not in NOT_ITEMS}, snake)
        self._taken(now, taken, snake)
        self._hud(now, hud_score)
        if (self.dead_t is None and self.t1 is None and not self.t1_missed and self.triples_eaten == 0
                and self.combo == "dead"):
            self.dead_t = now
        if self.t1 is None and not self.t1_missed and self.hud_triples == 0 and self.hud is not None:
            seen = [p for p in self.picks if p["kind"] == "triple" and p["src"] & {"board", "tracker"}]
            if len(seen) == 1 and now - seen[0]["t"] >= T1_BOARD_WAIT_S:
                # v19.10: the board / tracker saw the first triple eaten and the HUD showed no x3 step (a score
                # below 3, or an unread step): the HUD now holds 3 s0 (+ food), so s0 = HUD // 3
                self.t1 = (now, self.hud // 3, self.combo)
                self.log.append((now, f"T1 from the board: s0 ~ {self.hud // 3}, combo {self.t1[2]}"))
            elif len(seen) > 1:
                self.t1_missed = True

    def _board(self, now, items, snake):
        body = set(snake)
        for c, k in items.items():
            ep = self.live.get(c)
            if ep is None:
                ep = self.live[c] = _Episode(c, k, now)
            else:
                ep.votes[k] += 1
                ep.n += 1
                ep.t_last = now
                ep.miss_t = None
                ep.body_hit = False
            if (not ep.counted_spawn and ep.kind == "triple" and ep.n >= MIN_FRAMES
                    and ep.t_last - ep.t0 >= TRIPLE_SPAWN_S):
                ep.counted_spawn = True
                self.triples_spawned += 1
        for c, ep in list(self.live.items()):
            if c in items:
                continue
            if ep.miss_t is None:
                ep.miss_t = now
            if c in body:
                ep.body_hit = True
            if now - ep.miss_t >= GONE_CONFIRM_S:
                del self.live[c]
                self._judge(ep)

    def _judge(self, ep):
        kind = ep.kind
        if ep.n < MIN_FRAMES:
            return
        age = ep.t_last - ep.t0
        early = age < EARLY_S
        if kind == "triple" and not ep.counted_spawn:
            ep.counted_spawn = True
            self.triples_spawned += 1               # seen shorter than TRIPLE_SPAWN_S (taken at once)
        self.vanished.append((ep.t_last, kind, ep.cell, early))
        del self.vanished[:-40]
        if early and ep.body_hit:
            self._add_pick(ep.t_last, kind, ep.cell, "board")
        elif kind == "extra10" and self.combo == "open":
            self.skipped_x10.add((ep.cell, round(ep.t0, 1)))

    def _close_all(self, now, why):
        for c, ep in list(self.live.items()):
            if ep.kind == "triple" and ep.n >= MIN_FRAMES and not ep.counted_spawn:
                ep.counted_spawn = True
                self.triples_spawned += 1
        if self.live:
            self.log.append((now, f"{why}: {len(self.live)} items closed unjudged"))
        self.live = {}

    def _taken(self, now, taken, snake):
        for ev in taken or ():
            try:
                t, kind, cell = float(ev[0]), ev[1], tuple(ev[2])
            except (TypeError, ValueError, IndexError):
                continue
            key = (round(t, 3), kind, cell)
            if key in self._seen_taken:
                continue
            self._seen_taken.add(key)
            if kind not in ("extra50", "triple"):
                continue                            # extra10: board or HUD evidence only (see the module doc)
            self._add_pick(t, kind, cell, "tracker")

    def _add_pick(self, t, kind, cell, src):
        if kind not in SCORE_KINDS and kind != "triple":
            return
        for p in self.picks:
            if (SCORE_DEDUP_V198 and p["cell"] is None and p["src"] == {"hud"} and src != "hud"
                    and cell is not None
                    and (p["kind"] == kind or (kind in SCORE_KINDS and p["kind"] in SCORE_KINDS))
                    and -0.5 <= p["t"] - t <= HUD_WINDOW_S):
                p["cell"] = cell                    # the same pickup, read on the HUD first (SCORE_DEDUP_V198)
                p["src"].add(src)
                return
            if p["cell"] == cell and cell is not None and abs(p["t"] - t) <= PICK_MERGE_S:
                p["src"].add(src)
                if src == "board" and p["kind"] != kind and not p["hud"]:
                    p["kind"] = kind                # the board's majority kind over the tracker's
                return
        self.picks.append({"t": t, "kind": kind, "cell": cell, "src": {src}, "hud": False})
        self.picks.sort(key=lambda p: p["t"])

    # ------------------------------------------------------------------ HUD
    def _hud(self, now, hud):
        if isinstance(hud, bool) or not isinstance(hud, (int, float)) or hud < 0:
            return
        hud = int(hud)
        if self.hud is None:
            self.hud, self.hud_t = hud, now
            return
        if hud > self.hud:
            self._step(self.hud, hud, now)
            self.hud, self.hud_t, self.low = hud, now, None
        elif hud < self.hud:
            if self.low is None or self.low[1] != hud:
                self.low = (now, hud)
            elif now - self.low[0] >= LOW_HOLD_S:
                self.log.append((now, f"HUD reference lowered {self.hud} -> {hud}"))
                self.hud, self.hud_t, self.low = hud, now, None
        else:
            self.low = None

    def _step(self, a, b, now):
        dt = max(0.0, now - (self.hud_t if self.hud_t is not None else now))
        F = min(40, 2 + int(HUD_FOOD_PER_S * dt))
        d = b - a
        if d <= F and d < 10:
            return                                  # food (and +1 items)
        cands = []
        if 50 <= d <= 50 + F:
            cands.append("extra50")
        if F < 10 and 10 <= d <= 10 + F:
            cands.append("extra10")
        if not self.fired:
            for v in (10, 50):
                lo = 2 * (a + v)
                if lo <= b <= lo + 3 * F:
                    cands.append(f"combo{v}")
        if a >= 3 and 3 * a <= b <= 3 * (a + F) + F:
            cands.append("triple")
        if len(cands) != 1:
            self.log.append((now, f"HUD {a} -> {b}: " + ("unreadable step" if not cands else "ambiguous "
                                                          + "/".join(cands))))
            return
        what = cands[0]
        self.hud_events.append((now, what))
        self.log.append((now, f"HUD {a} -> {b}: {what}"))
        if what.startswith("combo"):
            self.fired = True
            kind = "extra50" if what == "combo50" else "extra10"
            self._hud_pick(now, kind)
        elif what == "triple":
            self.hud_triples += 1
            if self.t1 is None and not self.t1_missed:
                if self.hud_triples == 1 and self.triples_seen_eaten <= 1:
                    self.t1 = (now, a, self.combo)      # v19.10: s0 = the score before the x3
                    self.log.append((now, f"T1: s0 {a}, combo {self.t1[2]}"))
                else:
                    self.t1_missed = True               # an earlier triple's step was not read: no T1 decision
            self._hud_pick(now, "triple")
        elif what == "extra50":
            self.hud_x50 += 1
            self._hud_pick(now, "extra50")
        else:
            self._hud_pick(now, "extra10")

    def _hud_pick(self, now, kind):
        win = [p for p in self.picks if now - HUD_WINDOW_S <= p["t"] <= now + 0.5 and not p["hud"]]
        same = [p for p in win if p["kind"] == kind]
        if same:
            same[0]["hud"] = True
            return
        if kind in SCORE_KINDS:
            other = [p for p in win if p["kind"] in SCORE_KINDS]
            if other:
                p = other[0]
                self.log.append((now, f"HUD relabels {p['kind']} at {p['cell']} as {kind}"))
                p["kind"] = kind
                p["hud"] = True
                return
        if kind == "extra10":
            # a +10 step alone is an OCR slip unless an extra10 left the board early in the window before it
            ok = [v for v in self.vanished if v[1] == "extra10" and v[3] and now - HUD_WINDOW_S <= v[0] <= now]
            if not ok:
                self.log.append((now, "HUD +10 without an extra10 leaving the board: ignored"))
                return
            cell = ok[-1][2]
        else:
            cell = None
        self.picks.append({"t": now, "kind": kind, "cell": cell, "src": {"hud"}, "hud": True})
        self.picks.sort(key=lambda p: p["t"])

    # ------------------------------------------------------------------ queries
    def extras(self) -> List[str]:
        return [p["kind"] for p in self.picks if p["kind"] in SCORE_KINDS]

    @property
    def x50_eaten(self) -> int:
        return max(sum(1 for k in self.extras() if k == "extra50"), self.hud_x50)

    @property
    def x10_eaten(self) -> int:
        return sum(1 for k in self.extras() if k == "extra10")

    @property
    def combo(self) -> str:
        if self.late:
            return "late"
        if self.fired:
            return "done"
        first = self.extras()[:3]
        if "extra10" in first:
            if len(first) == 3 and len(set(first)) == 1:
                return "done"
            return "dead"
        if self.x50_eaten >= 3:
            return "done"
        return "open"

    def skip_extra10(self) -> bool:
        """The planner leaves every extra10 on the board (an obstacle)."""
        return self.combo == "open"

    @property
    def triples_eaten(self) -> int:
        return max(sum(1 for p in self.picks if p["kind"] == "triple"), self.hud_triples)

    @property
    def triples_seen_eaten(self) -> int:
        """Triples eaten by the board or the tracker (a HUD-only x3 step is not counted: an OCR slip)."""
        return sum(1 for p in self.picks if p["kind"] == "triple" and p["src"] & {"board", "tracker"})

    def triple_on_board(self) -> bool:
        return any(ep.kind == "triple" for ep in self.live.values())

    def t10(self) -> bool:
        """The round's 10 triples are spent. A false T10 stops the meals that draw the 10th triple (x3 lost), so
        each rule needs the board or tracker: 10 eaten there; or 10 eaten counting the HUD and 9 there; or 10
        spawned, none left on the board and at least SPAWN_T10_MIN_EATEN eaten there (expired / wiped ones)."""
        seen = self.triples_seen_eaten
        if seen >= TRIPLE_CAP:
            return True
        hud_or_picks = self.hud_triples if SCORE_DEDUP_V198 else self.triples_eaten
        if hud_or_picks >= TRIPLE_CAP and seen >= TRIPLE_CAP - 1:
            return True
        if self.late:
            return False
        return (self.triples_spawned >= TRIPLE_CAP and not self.triple_on_board()
                and seen >= SPAWN_T10_MIN_EATEN)

    def restart_verdict(self, thr: float = None):
        """v19.10: ("abandon" | "keep" | None (undecided), projection or None, why). Pure: the controller acts once."""
        thr = RESTART_THR_V1910 if thr is None else thr
        if self.late:
            return "keep", None, "joined late"
        if self.t1 is not None:
            proj = restart_projection(self.t1[1], self.t1[2])
            if proj is None:
                return "keep", None, "no projection"
            why = f"T1 s0 {self.t1[1]}, combo {self.t1[2]}: projection {proj} vs {thr}"
            return ("abandon" if proj < thr else "keep"), proj, why
        if self.t1_missed:
            return "keep", None, "first triple step not read"
        if self.dead_t is not None and thr >= RESTART_DEAD_MIN_THR:
            return "abandon", None, f"combo dead before the first triple (threshold {thr})"
        return None, None, ""

    def summary(self) -> dict:
        return {"combo": self.combo, "x50": self.x50_eaten, "x10": self.x10_eaten, "fired": self.fired,
                "extras": self.extras()[:4], "triples_eaten": self.triples_eaten,
                "triples_seen_eaten": self.triples_seen_eaten,
                "triples_spawned": self.triples_spawned, "t10": self.t10(), "skipped_x10": len(self.skipped_x10),
                "forced_x10": self.forced_x10, "t1": self.t1, "dead_t": self.dead_t, "t1_missed": self.t1_missed}


__all__ = ["RoundScore196", "LIFE_S", "EARLY_S", "SCORE_DEDUP_V198"]
