"""IQOS Flow (Snake) decision core v17: committed, execution-robust routes.

Stdlib only. One class, :class:`FlowCore`, replaces the decision layer of ``flow_planner.FlowPlanner`` and the
target choice of ``flow_items``. The controller hands it the forecast state (the cell where a key sent now acts)
once per frame; the core returns a committed route (cells, directions and the turn schedule) and the key to send.

Model
-----
* Time-aware body.  Body segment ``k`` (0 = head) of the snake at the decision point occupies its cell at step
  ``t`` while ``k + t < L(t) + 1``, where ``L`` starts at ``len(body) + pending``, grows by one at every food or
  growing item the route enters (the tail stays put on that tick) and is halved by the scissors.  The ``+ 1`` is
  the game rule that entering the cell the tail is leaving on the same tick kills.  The path search carries
  ``L`` in each label, so it routes through cells the tail will have vacated by the time the head arrives and
  never treats a cell as free too early.  Every candidate route is then replayed with the exact step model
  (:func:`step`), which also catches the route crossing its own trail.
* Landing uncertainty.  A key that turns at cell ``c`` may act on time, one cell late (one more straight cell,
  then the turn) or, more rarely, one cell early.  A route is accepted only if, for each of its next ``K`` keys,
  the late outcome is alive and tail-safe (a time-aware path from the head to the tail exists and the reachable
  area is at least the body length).  Early outcomes are checked too; failing them lowers the route's robustness
  level from 2 to 1 but does not reject it.  Two turns on consecutive cells are sent as a chained pair; the
  late outcome of each key of the pair is checked like any other key.
* Cost.  ``moves + lam * turns + margin terms``: cells next to walls, bars and the body (at the time the head
  passes), turns whose late or early outcome hits something, turns not followed by three free straight cells
  (a three-tick no-input horizon for stalls), turns on consecutive cells, and a final turn straight into the
  target.  The arrival heading at the target must leave at least one free straight cell after the pickup.
* Targets.  Triple, then +50 / +10 (unless worth less than 0.1 % of the score), then the lightning (levels 1-2)
  and the scissors (length 7+), then food.  The helmet is neutral (passable, never a target, walls stay solid),
  the snowflake and unknown sprites are obstacles.  An item target must be reached before it expires.  Food on
  the way to an item is banked first when that costs at most two moves and the item stays reachable in time.
* Commitment.  The route is kept and re-validated every frame.  It is replanned only on an event: the target
  was eaten or disappeared, a higher-tier item appeared, the head is not on the route's next cell with the
  route's heading, the remaining route fails the robustness check, or the controller reports a stall.  When a
  replan happens for any other reason than an invalid route, the current route is kept unless the new one is at
  least two moves shorter or strictly more robust.
* Fallback.  No target robustly reachable: the robust move with the most room (short snake) or the one that
  follows the tail along the longest path (snake filling more than ``coil_fill`` of the free cells).
"""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field
from typing import Optional

__all__ = ["FlowCore", "CoreParams", "CoreDecision", "Route", "World", "step", "tail_check", "DIRS"]

DIRS = "urdl"
DX = (0, 1, 0, -1)
DY = (-1, 0, 1, 0)
OPP = (2, 3, 0, 1)
INF = float("inf")

# item kinds
GROWS_NOT = frozenset({"shrink", "freeze"})
OBSTACLE_KINDS = frozenset({"freeze", "unknown", "barrier"})
TIER1 = ("triple", "extra50", "extra10")

# v18 switches (module level so a controller-built core follows them; see CoreParams)
GRACE_HOLD = True
GRACE_BARS = True       # the hold also at bars and obstacle sprites (live evidence: mostly walls and the body)
EARLY_FATAL_BAN = True
POINTS = {"extra50": 50.0, "extra10": 10.0}
# v18f switches. The E group ships OFF: in
# the scored sim (70 seeds) it raised L2+ deaths/min 0.048 -> 0.078 with no triple gain
GRACE_EXIT_V18F = False      # E2: the grace hold also at the pickup exit (_paths_to, _end_ok): body/wall ahead allowed
REBUILD_CELL_V18F = False    # E3: once per new head cell, rebuild for the kept target; switch when 2+ moves shorter
ITEM_DEADLINE_V18F = False   # E4: a kept item route that no longer arrives in time is replanned
RANK_MOVES_V18F = False      # E5: moves first, cost only as a tie-break within +2 moves
DETOUR_CAP_V18F = False      # E6: a moves-first search when the built route is a long detour (bans, cost terms)
LATE_PROB_V18F = False       # E8: the late-trap penalty scales with the measured late probability
SCORE_POLICY_V18F = True    # F1-F3: no score floor, scissors (any length) as targets, priority order (v18.1: helmet neutral)
TRIPLE_V18F = True          # F4: triple routes (on-time routes, shortest in time, no stage-2 drop, 1 s grace near)
COMBO_V18F = True           # F5: keep the first three score items the same kind (the one-time x2 combo)
MEAL_TIMING_V18F = True     # F6: with an untaken item about to expire, eat the next food just after it expires
L5_SURVIVAL_V18F = True     # F7: level 5: food routes robust 2+ (items unchanged: L5 triples are as common as L4)
# v18.1 follow-up 6 (routing.md M4): "target eaten" is declared from the forecast body (pending key assumed landed).
# When that key lands late the target is still on the board but the route has moved on (food still there 1 s after
# 34 % of v18 target_eaten replans). The eaten target is remembered for MISSED_MEAL_S; if it shows up again outside
# the forecast body with the same kind (the forecast no longer covers it: the key landed past it), the core replans
# at once (event "target_missed") instead of keeping the route to the next target.
MISSED_MEAL_V18B = True
MISSED_MEAL_S = 1.5
ITEM_ROBUST_V18F = True     # F2/F3 (score.md 5.2): non-triple items on robust-2 routes, or robust 1 within +2 of food


@dataclass
class CoreParams:
    lam: float = 0.6            # per turn
    mu_adj: float = 0.2         # per blocked neighbour of a cell entered (at most 2 counted)
    mu_late: float = 3.0        # a turn whose late outcome hits something
    mu_early: float = 0.8       # a turn whose early outcome hits something
    mu_run: float = 0.35        # per missing free straight cell (of 3) after a turn
    mu_double: float = 1.0      # a turn on the cell right after a turn
    mu_final: float = 0.3       # the move into the target is a turn
    exit_one: float = 0.7       # only one free straight cell after the pickup
    keys_k: int = 3             # keys checked against landing outcomes
    horizon: int = 16           # moves of the route the key check looks at
    keep_moves: int = 2         # a new route must be this many moves shorter to replace the current one
    max_runs: int = 3           # path searches per decision (lazy bans of non-robust turns); v17 final: 3 (was 4)
                                # with the relax search only below it: at most 3 searches (~3 ms each) per build
    coil_fill: float = 0.35     # tail following only above this body / free-cell fraction
    item_margin_s: float = 0.4  # arrive this long before an item's expected expiry
    rerun_budget_ms: float = 12.0  # safety net only: no further search reruns once a decision has used this long
    bank_max_searches: int = 2     # the "food first" two-leg search only if at most this many searches ran (bounds
                                   # the worst case deterministically: 3 searches, bans + relax + two-leg)
    score_floor: float = 0.001  # +10 / +50 worth less than this fraction of the score are not targets
    shrink_min_len: int = 7
    speed_max_level: int = 2
    bank_extra: int = 2         # food on the way to an item: at most this many extra moves
    target_grace_s: float = 0.3  # a target missing for less than this (sprite flicker) keeps the route
    stage1_ticks: int = 4       # progress monitor: no progress for (distance + this) ticks -> on-time-only routes
    stage2_ticks: int = 8       # ... (distance + this) ticks -> an item target is dropped for switch_s
    switch_s: float = 3.0
    # v18: the server holds a move whose straight cell is fatal (wall, bar or body) until a turn key arrives (up to
    # ~0.3 s past the tick), so a late key at such a turn still turns in the right cell: no late outcome there
    grace_hold: bool = field(default_factory=lambda: GRACE_HOLD)
    grace_bars: bool = field(default_factory=lambda: GRACE_BARS)
    # v18: a turn whose early landing is fatal is banned and searched around once; the route is kept only when no
    # other route reaches the target (both live v17 self deaths came from a "robust 1" route landing early)
    early_fatal_ban: bool = field(default_factory=lambda: EARLY_FATAL_BAN)
    # ---- v18f
    grace_exit: bool = field(default_factory=lambda: GRACE_EXIT_V18F)
    rebuild_cell: bool = field(default_factory=lambda: REBUILD_CELL_V18F)
    rebuild_max_ms: float = 5.0     # E3: no per-cell rebuild once the decision has used this long
    item_deadline: bool = field(default_factory=lambda: ITEM_DEADLINE_V18F)
    item_margin_far_s: float = 1.0  # E4: margin for an item more than far_moves away (routing.md section 8)
    far_moves: int = 8
    rank_moves: bool = field(default_factory=lambda: RANK_MOVES_V18F)
    rank_band: int = 2              # E5: cost decides only among routes within this many moves of the shortest
    robust_extra: int = 8           # E5/E6: a more robust route may cost at most this many more moves
    detour_cap: bool = field(default_factory=lambda: DETOUR_CAP_V18F)
    moves_scale: float = 0.02       # E6: penalty scale of the moves-first search
    late_prob: bool = field(default_factory=lambda: LATE_PROB_V18F)
    p_late_single: float = 0.12 / 2  # E8: measured late probability of a single key (timing implementer: final)
    p_late_chain: float = 0.12      # ... of the second key of a chained pair
    late_trap_cost: float = 25.0    # moves a late trap costs; 25 x 0.12 = the v17 mu_late 3.0 for chained pairs
    score_policy: bool = field(default_factory=lambda: SCORE_POLICY_V18F)
    triple_policy: bool = field(default_factory=lambda: TRIPLE_V18F)
    triple_extra: int = 2           # F4: a more robust triple route may cost at most this many more moves
    target_grace_near_s: float = 1.0  # F4: grace for an item target within near_cells of the head
    near_cells: int = 3
    combo: bool = field(default_factory=lambda: COMBO_V18F)
    combo_frac: float = 0.7         # F5: skip an other-kind score item worth less than this x the score
    meal_timing: bool = field(default_factory=lambda: MEAL_TIMING_V18F)
    meal_wait_s: float = 2.5        # F6: wait for an untaken item's expiry only when it is this close
    l5_survival: bool = field(default_factory=lambda: L5_SURVIVAL_V18F)
    l5_food_level: int = 2          # F7: food routes in level 5 need this robustness (until the monitor relaxes)
    item_robust: bool = field(default_factory=lambda: ITEM_ROBUST_V18F)

    def __post_init__(self):
        if self.score_policy:       # F1, F2
            if self.score_floor == 0.001:
                self.score_floor = 0.0
            if self.shrink_min_len == 7:
                self.shrink_min_len = 1


# ----------------------------------------------------------------------------------------------- grid

class Grid:
    __slots__ = ("w", "h", "n", "nb")

    def __init__(self, w: int, h: int):
        self.w, self.h, self.n = w, h, w * h
        nb = []
        for i in range(w * h):
            x, y = i % w, i // w
            row = []
            for d in range(4):
                nx, ny = x + DX[d], y + DY[d]
                row.append(ny * w + nx if 0 <= nx < w and 0 <= ny < h else -1)
            nb.append(tuple(row))
        self.nb = tuple(nb)


_GRIDS: dict = {}


def grid_of(w: int, h: int) -> Grid:
    g = _GRIDS.get((w, h))
    if g is None:
        g = _GRIDS[(w, h)] = Grid(w, h)
    return g


class World:
    """Static facts of one decision: grid, solid cells, growth / shrink cells, targets."""

    __slots__ = ("g", "blocked", "grow", "shrink")

    def __init__(self, g: Grid, blocked, grow=(), shrink=()):
        self.g = g
        self.blocked = blocked if isinstance(blocked, bytearray) else _mask(g, blocked)
        self.grow = frozenset(grow)
        self.shrink = frozenset(shrink)

    def free_static(self, c: int) -> bool:
        return c >= 0 and not self.blocked[c]


def _mask(g: Grid, cells) -> bytearray:
    m = bytearray(g.n)
    for c in cells:
        if 0 <= c < g.n:
            m[c] = 1
    return m


# ------------------------------------------------------------------------------------ exact step model

def step(w: World, body: tuple, pend: int, d: int):
    """One tick: ``(body, pending, ate)`` or None on death.  The cell the tail leaves this tick is solid."""
    h = w.g.nb[body[0]][d]
    if h < 0 or w.blocked[h]:
        return None
    if h == body[-1] or h in body[:-1]:
        # a body cell is fatal; the tail cell too (it is leaving this tick), unless growth keeps it... still fatal
        return None
    ate = h in w.grow
    p = pend + (1 if ate else 0)
    if p > 0:
        nbody = (h,) + body
        p -= 1
    else:
        nbody = (h,) + body[:-1]
    if h in w.shrink:
        nbody = nbody[:max(1, len(nbody) // 2)]
        p = 0
    return nbody, p, ate


def tail_check(w: World, body: tuple, pend: int):
    """Time-aware flood from the head: ``(tail_safe, area, steps_to_tail)``.

    Segment ``k`` is passable from step ``len - k + pend + 1`` on.  Tail-safe = some body cell is entered after it
    has been vacated (the snake can follow its own trail) and the reachable area is at least the body length."""
    g = w.g
    nb, blocked = g.nb, w.blocked
    n = len(body)
    ct = {c: n - k + pend + 1 for k, c in enumerate(body)}
    head = body[0]
    neck = body[1] if n > 1 else -1
    seen = {head: 0}
    frontier = [head]
    t = 0
    tail_d = -1
    while frontier:
        t += 1
        nxt = []
        for c in frontier:
            for m in nb[c]:
                if m < 0 or blocked[m] or m in seen:
                    continue
                if t == 1 and m == neck:
                    continue
                v = ct.get(m)
                if v is not None:
                    if t < v:
                        continue
                    if tail_d < 0:
                        tail_d = t
                seen[m] = t
                nxt.append(m)
        frontier = nxt
    area = len(seen)
    if n <= 2:
        return area >= 3, area, max(tail_d, 0)
    return tail_d >= 0 and area >= n, area, tail_d


# ------------------------------------------------------------------------------------------- routes

@dataclass
class Route:
    target: int                 # cell index
    kind: str                   # "food" or an item kind
    tier: int
    cells: list                 # cells[0] = the decision cell, cells[i+1] = after dirs[i]
    dirs: list
    cost: float
    level: int                  # 2 robust to late and early landings, 1 late only, 0 none
    moves: int
    turns: int
    second: Optional[int] = None  # banked food before the target (a two-leg route), cell index

    def index_of(self, cell: int, heading: int) -> int:
        """Position of ``cell`` on the route if the snake there has the route's heading, else -1."""
        for i, c in enumerate(self.cells):
            if c == cell:
                hd = self.dirs[i - 1] if i > 0 else self._h0
                return i if hd == heading else -1
        return -1

    _h0: int = -1


@dataclass
class CoreDecision:
    direction: Optional[str]    # 'u' 'r' 'd' 'l' or None (no move at all)
    chain: Optional[str]        # second key to send together with ``direction`` (turn on the next cell)
    path: list                  # [(x, y), ...] cells after the decision cell
    keys: list                  # [((x, y) turn cell, dir, chained_with_next), ...] remaining key schedule
    mode: str                   # "route", "fallback-room", "fallback-tail", "fallback-nonrobust", "space", "none"
    reason: str
    target: Optional[tuple] = None
    kind: Optional[str] = None
    level: int = 0
    replan: Optional[str] = None  # event that caused a new route this call (None = route kept)
    ms: float = 0.0
    stage: int = 0              # progress monitor stage (0 normal, 1 on-time routes allowed, 2 item dropped)


def _turns(h0: int, dirs) -> int:
    t, prev = 0, h0
    for d in dirs:
        if d != prev:
            t += 1
        prev = d
    return t


# ---------------------------------------------------------------------------------------------- core

class FlowCore:
    """Committed execution-robust route planner.  ``decide(...)`` once per frame on the forecast state."""

    def __init__(self, params: Optional[CoreParams] = None):
        self.p = params or CoreParams()
        self.reset()

    def reset(self):
        self.route: Optional[Route] = None
        self.last: Optional[CoreDecision] = None
        self._items_known: set = set()
        self._missing_since: Optional[float] = None
        self._eaten = None                  # v18.1 (MISSED_MEAL_V18B): (cell, kind, t) of the last target_eaten
        self._t0 = time.perf_counter()
        self._seen_t: dict = {}
        self._dropped: dict = {}
        self._h_now = 0
        self._stage = 0
        self._cache_key = None
        self.stats = {"calls": 0, "replans": {}, "kept": 0, "fallback": 0, "searches": 0}
        self.last_mode = "none"
        self.last_detail = ""
        self.last_ms = 0.0
        # v18f
        self._dist: dict = {}           # time-aware distance map of this decision (from _progress)
        self._e3_key = None             # (head cell, heading) of the last per-cell rebuild
        self.combo_kinds: list = []     # kinds of the score items taken this round (first three matter)
        self._score_seen: dict = {}     # score item cell index -> kind, last call
        self._level = None
        self._items_now: dict = {}      # cell index -> (kind, remaining) of this call

    # ------------------------------------------------------------------ public entry
    def decide(self, width: int, height: int, snake, heading: str, *, obstacles=(), food=(), items=None,
               pending: int = 0, score=None, level=None, tick_s: float = 0.19, now: float = 0.0,
               stall: bool = False) -> CoreDecision:
        """``snake`` head first [(x, y)], ``heading`` 'u'/'r'/'d'/'l' at the decision cell, ``items`` {(x, y):
        (kind, remaining_s)}.  ``obstacles`` must already exclude the tail ghost (the controller's job)."""
        t0 = time.perf_counter()
        self._t0 = t0
        self.stats["calls"] += 1
        items = items or {}
        g = grid_of(width, height)
        key = (width, height, tuple(snake), heading, frozenset(obstacles), frozenset(food),
               tuple(sorted((c, k) for c, (k, _r) in items.items())), pending, stall, int(now / max(tick_s, 1e-3)))
        if key == self._cache_key and self.last is not None:
            return self.last
        try:
            dec = self._decide(g, snake, DIRS.index(heading), obstacles, food, items, pending, score, level,
                               tick_s, now, stall)
        except Exception as exc:        # never let a core bug stop the loop; the caller falls back
            dec = CoreDecision(None, None, [], [], "none", f"core error: {exc!r}"[:160])
        dec.ms = (time.perf_counter() - t0) * 1000.0
        dec.stage = self._stage
        self._cache_key = key
        self.last = dec
        self.last_mode, self.last_detail, self.last_ms = dec.mode, dec.reason, dec.ms
        return dec

    # ------------------------------------------------------------------ world construction
    def _classify(self, g, snake_set, obstacles, food, items, score, level, length):
        """(blocked cells, grow cells, shrink cells, targets [(tier, rank, cell, kind, remaining_s)])."""
        p = self.p
        w = g.w
        idx = lambda c: c[1] * w + c[0]
        blocked = set()
        item_cells = {idx(c) for c in items}
        for c in obstacles:
            i = idx(c)
            if i not in item_cells:
                blocked.add(i)
        grow, shrink, targets = set(), set(), []
        for c in food:
            i = idx(c)
            if i not in snake_set and i not in blocked:
                grow.add(i)
                targets.append((3, 0, i, "food", INF))
        for c, (kind, rem) in items.items():
            i = idx(c)
            if i in snake_set:
                continue
            avoid = kind in OBSTACLE_KINDS or (kind == "speed" and level is not None and level > p.speed_max_level)
            if avoid:
                blocked.add(i)
                continue
            blocked.discard(i)
            if kind == "shrink":
                shrink.add(i)
            elif kind not in GROWS_NOT:
                grow.add(i)
            rem = INF if rem is None else rem
            if p.score_policy:
                # F3: triple > combo-completing score item > other score items > helmet / scissors / lightning
                if kind == "triple":
                    targets.append((1, 0, i, kind, rem))
                elif kind in POINTS:
                    st = self._combo_state(kind, score)
                    if st == "skip":
                        # F5: eating it would end the combo; it is worth little: leave it (and do not run over it)
                        grow.discard(i)
                        blocked.add(i)
                        continue
                    if p.score_floor and isinstance(score, (int, float)) and POINTS[kind] < p.score_floor * score:
                        continue
                    targets.append((1, 1 if st == "complete" else (2 if kind == "extra50" else 3), i, kind, rem))
                elif kind == "speed" or (kind == "shrink" and length >= p.shrink_min_len):
                    targets.append((2, 0, i, kind, rem))
                # v18.1: the helmet ("shield") is neutral again (user order for v15-v17: run over, never targeted).
                # Live v18 targeted it 1.2x/min; its border blackout killed 18 of 22 rounds (v18-live/deaths.md).
                continue
            if kind == "triple":
                targets.append((1, 0, i, kind, rem))
            elif kind in POINTS:
                if not (isinstance(score, (int, float)) and POINTS[kind] < p.score_floor * score):
                    targets.append((1, TIER1.index(kind), i, kind, rem))
            elif kind == "speed":
                targets.append((2, 0, i, kind, rem))
            elif kind == "shrink" and length >= p.shrink_min_len:
                targets.append((2, 0, i, kind, rem))
            # shield ("helmet") and anything else harmless: neutral
        targets.sort()
        return blocked, grow, shrink, targets

    # ------------------------------------------------------------------ v18f score policy helpers
    def _combo_state(self, kind, score):
        """F5: "complete" (taking it fires the x2 combo), "skip" (it would end a live combo and is worth less than
        combo_frac x the score), or None."""
        p = self.p
        if not p.combo:
            return None
        ck = self.combo_kinds[:3]
        if len(ck) >= 3 or len(set(ck)) > 1 or not ck:
            return None
        if kind == ck[0]:
            return "complete" if len(ck) == 2 else None
        if isinstance(score, (int, float)) and POINTS[kind] < p.combo_frac * score:
            return "skip"
        return None

    def _combo_update(self, g, body, items):
        """Score items that left the board under the snake's front were taken (first three kinds kept)."""
        W = g.w
        now_cells = {}
        for c, (k, _r) in items.items():
            if k in POINTS:
                now_cells[c[1] * W + c[0]] = k
        front = set(body[:8])
        for c, k in self._score_seen.items():
            if now_cells.get(c) != k and c in front:
                self.combo_kinds.append(k)
                self.stats["score_items"] = self.stats.get("score_items", 0) + 1
        self._score_seen = now_cells

    def _item_margin(self, moves):
        p = self.p
        if p.item_deadline and moves > p.far_moves:
            return max(p.item_margin_s, p.item_margin_far_s)
        return p.item_margin_s

    def _min_level(self, kind, cell, relax):
        """Lowest route robustness accepted for a target."""
        p = self.p
        base = 0 if cell in relax else 1
        if kind == "triple" and p.triple_policy:
            return 0
        if p.l5_survival and self._level is not None and self._level >= 5 and cell not in relax and kind == "food":
            # F7 (corrected by the newest live data: L5 triples are as common as in L4): only the food routes get
            # stricter in L5; items keep clearing the slot
            return max(base, p.l5_food_level)
        return base

    def _route_ok(self, r, kind, rank, cell, relax):
        """Per-route acceptance beyond the level floor: non-triple items need robust 2, or robust 1 within +2 moves
        of the nearest food (score.md 5.2); a combo-completing score item is exempt."""
        p = self.p
        if not (p.item_robust and p.score_policy) or kind in ("food", "triple") or r.level >= 2 or cell in relax:
            return True
        if kind in POINTS and rank == 1:
            return True
        dfood = min((self._dist.get(f, 99) for f in self._food_now), default=99)
        return r.moves <= dfood + 2

    # ------------------------------------------------------------------ path search
    def _search(self, w: World, body: tuple, pend: int, h0: int, banned: set, goal_cells: frozenset,
                scale: float = 1.0):
        """Dijkstra over (cell, heading) with the time-aware body model carried in each label.  ``scale``
        multiplies every penalty (v18f moves-first search: a small scale, so moves decide and costs break ties)."""
        self.stats["searches"] += 1
        p = self.p
        g = w.g
        nb, blocked, grow, shrink = g.nb, w.blocked, w.grow, w.shrink
        n = len(body)
        kidx = {c: k for k, c in enumerate(body)}
        S = g.n * 4
        best = [INF] * S
        tarr = [0] * S
        Lf = [0] * S
        par = [-1] * S
        turned = bytearray(S)
        head = body[0]
        neck = body[1] if n > 1 else -1
        s0 = head * 4 + h0
        best[s0] = 0.0
        Lf[s0] = n + pend
        heap = [(0.0, s0)]
        lam, mu_adj, mu_late, mu_early = p.lam * scale, p.mu_adj * scale, p.mu_late * scale, p.mu_early * scale
        mu_run, mu_double, mu_final = p.mu_run * scale, p.mu_double * scale, p.mu_final * scale
        if p.late_prob:     # E8: expected cost of a late trap = probability x trap cost
            late1, late2 = p.late_trap_cost * p.p_late_single * scale, p.late_trap_cost * p.p_late_chain * scale
        else:
            late1 = late2 = mu_late
        grace = p.grace_hold
        grace_bars = p.grace_bars

        def free(c, t, L):
            if c < 0 or blocked[c]:
                return False
            k = kidx.get(c)
            return k is None or k + t >= L + 1

        while heap:
            cost, s = heapq.heappop(heap)
            if cost > best[s]:
                continue
            c, h = divmod(s, 4)
            t = tarr[s]
            L = Lf[s]
            if t > 0 and c in goal_cells:
                continue                # a route ends at its target
            t1 = t + 1
            for d in range(4):
                if d == OPP[h]:
                    continue
                m = nb[c][d]
                if not free(m, t1, L) or (t == 0 and m == neck):
                    continue
                if (c * 4 + h) * 4 + d in banned:
                    continue
                wgt = 1.0
                cnt = 0
                for m2 in nb[m]:
                    if m2 != c and not free(m2, t1 + 1, L):
                        cnt += 1
                if cnt:
                    wgt += mu_adj * (2 if cnt > 1 else 1)
                if d != h:
                    wgt += lam
                    l1 = nb[c][h]
                    mu_late = late2 if turned[s] else late1
                    if not free(l1, t1, L):
                        if not grace or (not grace_bars and l1 >= 0 and blocked[l1]):
                            wgt += mu_late
                    elif not free(nb[l1][d] if l1 >= 0 else -1, t1 + 1, L):
                        wgt += mu_late
                    if turned[s]:
                        wgt += mu_double
                    else:
                        pc = neck if t == 0 else nb[c][OPP[h]]
                        e = nb[pc][d] if pc >= 0 else -1
                        if pc >= 0 and (not free(e, t, L) or not free(nb[e][d] if e >= 0 else -1, t1, L)):
                            wgt += mu_early
                    x, r = m, 0
                    for k in (1, 2, 3):
                        x = nb[x][d]
                        if free(x, t1 + k, L):
                            r += 1
                        else:
                            break
                    wgt += mu_run * (3 - r)
                    if m in goal_cells:
                        wgt += mu_final
                ns = m * 4 + d
                nc = cost + wgt
                if nc < best[ns]:
                    best[ns] = nc
                    tarr[ns] = t1
                    nL = L + 1 if m in grow else L
                    if m in shrink:
                        nL = max(1, min(n + t1, nL) // 2)
                    Lf[ns] = nL
                    par[ns] = s
                    turned[ns] = 1 if d != h else 0
                    heapq.heappush(heap, (nc, ns))
        return best, tarr, Lf, par, s0, kidx

    def _paths_to(self, w, sr, target):
        """Candidate routes to ``target`` (one per arrival heading), cheapest first: (cost, dirs, cells, t)."""
        best, tarr, Lf, par, s0, kidx = sr
        nb = w.g.nb
        out = []
        for h in range(4):
            s = target * 4 + h
            if best[s] == INF:
                continue
            t, L = tarr[s], Lf[s]

            def free(c, tt):
                if c < 0 or w.blocked[c]:
                    return False
                k = kidx.get(c)
                return k is None or k + tt >= L + 1

            a1 = nb[target][h]
            wall_exit = False
            if not free(a1, t + 1):
                if self._grace_exit(w, a1):
                    # v18f E2: the server holds the fatal straight move until the turn out arrives; _end_ok checks
                    # that a turn out is tail-safe
                    wall_exit = True
                    cost = best[s]
                elif a1 >= 0 and not w.blocked[a1]:
                    continue            # the body straight ahead after the pickup: only an exact turn gets out
                else:
                    wall_exit = True        # a wall or bar: the turn out is a wall turn
                    cost = best[s] + self.p.mu_late
            else:
                a2 = nb[a1][h]
                cost = best[s] + (0.0 if free(a2, t + 2) else self.p.exit_one)
            dirs, cells = [], []
            x = s
            while x != s0 and x >= 0:
                dirs.append(x % 4)
                cells.append(x // 4)
                x = par[x]
            if x != s0:
                continue
            dirs.reverse()
            cells.reverse()
            out.append((cost, dirs, cells, t, wall_exit))
        out.sort(key=lambda r: r[0])
        return out

    # ------------------------------------------------------------------ checks
    def _replay(self, w, body, pend, dirs):
        states = [(body, pend)]
        b, pp = body, pend
        for d in dirs:
            r = step(w, b, pp, d)
            if r is None:
                return None
            b, pp, _ = r
            states.append((b, pp))
        return states

    def _robust(self, w, body, pend, h0, dirs, states):
        """(level, failing transition) for the next K keys of ``dirs``; ``states`` from :meth:`_replay`.

        Levels: 3 every checked key survives a late and an early landing; 2 late only; 1 some key is a wall turn
        (the cell straight ahead is a wall or bar, so the controller aims that key early; its early outcome must
        be safe); 0 a late landing runs into the body or into a pocket (the failing transition is returned)."""
        p = self.p
        level = 3
        nk = 0
        self.last_early_bad = None
        self._early_dead = False
        lim = min(len(dirs), p.horizon)
        for i in range(lim):
            prev = dirs[i - 1] if i else h0
            d = dirs[i]
            if d == prev:
                continue
            nk += 1
            if nk > p.keys_k:
                break
            b, pp = states[i]
            chained = i + 1 < len(dirs) and dirs[i + 1] != d
            prev_turn = i >= 1 and dirs[i - 1] != (dirs[i - 2] if i >= 2 else h0)
            early_ok = None
            if not prev_turn:
                early_ok = self._early_ok(w, body, pend, states, i, d)
            # late: one more straight cell, then the turn (and the queued second key of a chained pair)
            r = step(w, b, pp, prev)
            if r is None:
                ahead = w.g.nb[b[0]][prev]
                if p.grace_hold and (p.grace_bars or ahead < 0 or not w.blocked[ahead]):
                    # v18: the game holds the fatal straight move until the key arrives: late = on time
                    if early_ok is False:
                        if p.early_fatal_ban and self._early_dead:
                            self.last_early_bad = (b[0] * 4 + prev) * 4 + d
                            level = min(level, 1)
                        else:
                            level = min(level, 2)
                    continue
                ahead = w.g.nb[b[0]][prev]
                if (ahead < 0 or w.blocked[ahead]) and early_ok:
                    level = min(level, 1)       # wall turn: aimed early by the controller
                    continue
                return 0, (b[0] * 4 + prev) * 4 + d
            r = step(w, r[0], r[1], d)
            if r is not None and chained:
                r = step(w, r[0], r[1], dirs[i + 1])
            if r is None or not tail_check(w, r[0], r[1])[0]:
                return 0, (b[0] * 4 + prev) * 4 + d
            if early_ok is False:
                if p.early_fatal_ban and self._early_dead:
                    self.last_early_bad = (b[0] * 4 + prev) * 4 + d
                    level = min(level, 1)
                else:
                    level = min(level, 2)
        return level, None

    def _early_ok(self, w, body, pend, states, i, d):
        """The key for the turn before move ``i`` acting one cell early is alive and tail-safe."""
        self._early_dead = False
        if i >= 1:
            eb, ep = states[i - 1]
        elif len(body) > 1:
            eb, ep = body[1:], pend + 1     # one tick before the decision cell (tail approximated)
        else:
            return True
        r = step(w, eb, ep, d)
        if r is not None:
            r = step(w, r[0], r[1], d)
        self._early_dead = r is None
        return r is not None and tail_check(w, r[0], r[1])[0]

    def _exit_ok(self, w, fb, fp, hd):
        """After a pickup with a wall or bar straight ahead: some turn out of the target cell is tail-safe."""
        for d in range(4):
            if d == hd or d == OPP[hd]:
                continue
            r = step(w, fb, fp, d)
            if r is not None and tail_check(w, r[0], r[1])[0]:
                return True
        return False

    # ------------------------------------------------------------------ route building
    def _grace_exit(self, w, a1):
        """v18f E2: a blocked straight cell after the pickup is held by the server (wall, body, bar if grace_bars)."""
        p = self.p
        return p.grace_exit and p.grace_hold and (p.grace_bars or a1 < 0 or not w.blocked[a1])

    def _end_ok(self, w, states, dirs):
        """(tail-safe after the last move, level cap from the exit: 3 straight cell free, 1 wall exit, 0 none)."""
        fb, fp = states[-1]
        if not tail_check(w, fb, fp)[0]:
            return False, 0
        hd = dirs[-1]
        a1 = w.g.nb[fb[0]][hd]
        if step(w, fb, fp, hd) is not None:
            return True, 3
        if self._grace_exit(w, a1):
            # v18f E2: any fatal straight cell (wall, bar or body) with a tail-safe turn out: the turn is held
            return (True, 2) if self._exit_ok(w, fb, fp, hd) else (True, 0)
        if (a1 < 0 or w.blocked[a1]) and self._exit_ok(w, fb, fp, hd):
            return True, 1
        return True, 0

    def _build(self, w, body, pend, h0, targets, tick_s, food_cells, banned, relax=frozenset(), rebuild=False):
        """Best route over the targets in priority order.  Returns (route or None, notes).

        A target in ``relax`` (the progress monitor found it blocked too long) also accepts routes that are safe
        only when every key lands on time.  v18f (``rank_moves``): the acceptable candidates of a target are ranked
        moves first (a more robust route may cost ``robust_extra`` more moves, cost only breaks ties within
        ``rank_band``); with ``detour_cap`` a moves-first search adds the short routes when the cost search found
        only a long detour or nothing."""
        p = self.p
        goal = frozenset(t[2] for t in targets)
        notes = []
        runs = 0
        early_fb = {}
        sr = self._search(w, body, pend, h0, banned, goal)
        runs += 1
        srm = None
        queue = list(targets)
        while queue:
            tier, rank, cell, kind, rem = queue[0]
            min_level = self._min_level(kind, cell, relax) if p.score_policy or p.triple_policy else (
                0 if cell in relax else 1)
            accepted = None
            retry = False
            acc = []
            cands = self._paths_to(w, sr, cell)
            if not cands:
                notes.append(f"{kind}@{cell}: unreachable")
            for cost, dirs, cells, t, _wall_exit in cands[:3]:
                if t * tick_s > rem - self._item_margin(t):
                    notes.append(f"{kind}: too far ({t} moves)")
                    if p.rank_moves:
                        continue
                    break
                states = self._replay(w, body, pend, dirs)
                if states is None:
                    notes.append(f"{kind}: replay dies")
                    continue
                ok, cap = self._end_ok(w, states, dirs)
                if not ok:
                    notes.append(f"{kind}: tail not reachable after pickup")
                    continue
                lvl, bad = self._robust(w, body, pend, h0, dirs, states)
                lvl = min(lvl, cap)
                if (lvl == 0 and bad is not None and runs < p.max_runs and bad not in banned
                        and self._used_ms() < p.rerun_budget_ms):
                    banned.add(bad)
                    retry = True
                    notes.append(f"{kind}: late landing unsafe, banned a turn")
                    break
                if lvl < min_level:
                    notes.append(f"{kind}: not robust")
                    continue
                r = Route(cell, kind, tier, [body[0]] + cells, dirs, cost, lvl, len(dirs), _turns(h0, dirs))
                r._h0 = h0
                if (p.score_policy or p.triple_policy) and not self._route_ok(r, kind, rank, cell, relax):
                    notes.append(f"{kind}: not robust enough for an item")
                    continue
                bad_e = self.last_early_bad if lvl == 1 else None
                if (p.early_fatal_ban and bad_e is not None and runs < p.max_runs
                        and bad_e not in banned and self._used_ms() < p.rerun_budget_ms):
                    # v18: search around the turn whose early landing is fatal (within the search cap); the first
                    # such route stays the fallback
                    early_fb.setdefault(cell, r)
                    banned.add(bad_e)
                    retry = True
                    notes.append(f"{kind}: early landing fatal, banned a turn")
                    self.stats["early_bans"] = self.stats.get("early_bans", 0) + 1
                    break
                if p.rank_moves:
                    acc.append(r)
                    continue
                if accepted is None or (r.level > accepted.level and r.cost <= accepted.cost + 2.0):
                    accepted = r
                if accepted.level == 3:
                    break
            if retry:
                sr = self._search(w, body, pend, h0, banned, goal)
                runs += 1
                continue
            if p.rank_moves:
                accepted = self._pick(acc, kind)
                if p.detour_cap:
                    d_short = self._dist.get(cell)
                    long_route = accepted is None or (d_short is not None and accepted.moves > d_short + p.rank_band)
                    lim_ms = p.rerun_budget_ms if not rebuild else p.rebuild_max_ms + 3.0
                    if (long_route and d_short is not None and runs <= p.max_runs and self._used_ms() < lim_ms):
                        if srm is None:
                            srm = self._search(w, body, pend, h0, banned, goal, scale=p.moves_scale)
                            runs += 1
                            self.stats["moves_searches"] = self.stats.get("moves_searches", 0) + 1
                        acc2 = self._cands_eval(w, body, pend, h0, srm, cell, kind, tier, rank, rem, tick_s,
                                                min_level, relax)
                        if acc2:
                            acc_all = acc + acc2
                            pick = self._pick(acc_all, kind)
                            if pick is not accepted and (accepted is None or pick.moves < accepted.moves):
                                self.stats["detour_cut"] = self.stats.get("detour_cut", 0) + 1
                            accepted = pick
            if accepted is None and cell in relax and banned and runs < p.max_runs:
                # the bans came from on-time-safe turns: search once more without them for this target
                sr0 = self._search(w, body, pend, h0, set(), goal)
                runs += 1
                for cost, dirs, cells, t, _we in self._paths_to(w, sr0, cell)[:2]:
                    states = self._replay(w, body, pend, dirs)
                    if states is None or t * tick_s > rem - self._item_margin(t):
                        continue
                    ok, cap = self._end_ok(w, states, dirs)
                    if ok:
                        lvl, _bad = self._robust(w, body, pend, h0, dirs, states)
                        accepted = Route(cell, kind, tier, [body[0]] + cells, dirs, cost, min(lvl, cap), len(dirs),
                                         _turns(h0, dirs))
                        accepted._h0 = h0
                        break
            fb = early_fb.get(cell)
            if fb is not None and (accepted is None or accepted.level < fb.level):
                accepted = fb
            elif fb is not None and accepted is not None and accepted.level >= 2:
                self.stats["early_avoided"] = self.stats.get("early_avoided", 0) + 1
            if accepted is not None:
                if tier < 3 and food_cells and runs <= p.bank_max_searches:
                    accepted = self._bank(w, body, pend, h0, accepted, rem, tick_s, food_cells, sr, banned) or accepted
                return accepted, notes
            queue.pop(0)
        return None, notes

    def _cands_eval(self, w, body, pend, h0, sr, cell, kind, tier, rank, rem, tick_s, min_level, relax):
        """Acceptable routes to ``cell`` from search result ``sr`` (no bans, no reruns)."""
        out = []
        for cost, dirs, cells, t, _we in self._paths_to(w, sr, cell)[:3]:
            if t * tick_s > rem - self._item_margin(t):
                continue
            states = self._replay(w, body, pend, dirs)
            if states is None:
                continue
            ok, cap = self._end_ok(w, states, dirs)
            if not ok:
                continue
            lvl, _bad = self._robust(w, body, pend, h0, dirs, states)
            lvl = min(lvl, cap)
            if lvl < min_level:
                continue
            # the moves-first search's costs are scaled down: re-cost the route on the normal scale (tie-break)
            r = Route(cell, kind, tier, [body[0]] + cells, dirs, self._path_cost(w, body, pend, h0, dirs, cell), lvl,
                      len(dirs), _turns(h0, dirs))
            r._h0 = h0
            if not self._route_ok(r, kind, rank, cell, relax):
                continue
            out.append(r)
        return out

    def _path_cost(self, w, body, pend, h0, dirs, target):
        """The search's cost of ``dirs`` (same weights as :meth:`_search` at scale 1, plus the exit term)."""
        p = self.p
        nb, blocked, grow, shrink = w.g.nb, w.blocked, w.grow, w.shrink
        n = len(body)
        kidx = {c: k for k, c in enumerate(body)}
        neck = body[1] if n > 1 else -1

        def free(c, t, L):
            if c < 0 or blocked[c]:
                return False
            k = kidx.get(c)
            return k is None or k + t >= L + 1
        if p.late_prob:
            late1, late2 = p.late_trap_cost * p.p_late_single, p.late_trap_cost * p.p_late_chain
        else:
            late1 = late2 = p.mu_late
        cost, c, h, L, t, turned = 0.0, body[0], h0, n + pend, 0, False
        for d in dirs:
            m = nb[c][d]
            t1 = t + 1
            wgt = 1.0
            cnt = sum(1 for m2 in nb[m] if m2 != c and not free(m2, t1 + 1, L))
            if cnt:
                wgt += p.mu_adj * (2 if cnt > 1 else 1)
            if d != h:
                wgt += p.lam
                l1 = nb[c][h]
                mu_late = late2 if turned else late1
                if not free(l1, t1, L):
                    if not p.grace_hold or (not p.grace_bars and l1 >= 0 and blocked[l1]):
                        wgt += mu_late
                elif not free(nb[l1][d] if l1 >= 0 else -1, t1 + 1, L):
                    wgt += mu_late
                if turned:
                    wgt += p.mu_double
                else:
                    pc = neck if t == 0 else nb[c][OPP[h]]
                    e = nb[pc][d] if pc >= 0 else -1
                    if pc >= 0 and (not free(e, t, L) or not free(nb[e][d] if e >= 0 else -1, t1, L)):
                        wgt += p.mu_early
                x, r = m, 0
                for k in (1, 2, 3):
                    x = nb[x][d]
                    if free(x, t1 + k, L):
                        r += 1
                    else:
                        break
                wgt += p.mu_run * (3 - r)
                if m == target:
                    wgt += p.mu_final
            cost += wgt
            turned = d != h
            if m in grow:
                L += 1
            if m in shrink:
                L = max(1, min(n + t1, L) // 2)
            c, h, t = m, d, t1
        a1 = nb[c][h]
        if not free(a1, t + 1, L):
            if not self._grace_exit(w, a1):
                cost += p.mu_late
        elif not free(nb[a1][h], t + 2, L):
            cost += p.exit_one
        return cost

    def _pick(self, acc, kind):
        """v18f E5/E6/F4: the most robust level whose shortest route costs at most ``robust_extra`` (triples:
        ``triple_extra``) more moves than the shortest acceptable route; within it, the cheapest route among those
        within ``rank_band`` moves of its shortest."""
        if not acc:
            return None
        p = self.p
        extra = p.triple_extra if (kind == "triple" and p.triple_policy) else p.robust_extra
        m_any = min(r.moves for r in acc)
        for lv in (3, 2, 1, 0):
            S = [r for r in acc if r.level >= lv]
            if not S:
                continue
            mL = min(r.moves for r in S)
            if mL <= m_any + extra:
                band = [r for r in S if r.moves <= mL + p.rank_band]
                return min(band, key=lambda r: (r.cost, r.moves))
        return min(acc, key=lambda r: (r.moves, r.cost))

    def _bank(self, w, body, pend, h0, item_route, rem, tick_s, food_cells, sr, banned):
        """Two-leg route: food first, then the item, when that costs at most ``bank_extra`` moves."""
        p = self.p
        best = None
        for f in food_cells:
            for cost1, dirs1, cells1, t1, _we1 in self._paths_to(w, sr, f)[:1]:
                states = self._replay(w, body, pend, dirs1)
                if states is None:
                    continue
                b1, p1 = states[-1]
                w2 = World(w.g, w.blocked, w.grow - {f}, w.shrink)
                sr2 = self._search(w2, b1, p1, dirs1[-1], set(), frozenset([item_route.target]))
                c2 = self._paths_to(w2, sr2, item_route.target)
                if not c2:
                    continue
                cost2, dirs2, cells2, t2, _we2 = c2[0]
                dirs = dirs1 + dirs2
                if len(dirs) > item_route.moves + p.bank_extra or len(dirs) * tick_s > rem - p.item_margin_s:
                    continue
                full = self._replay(w, body, pend, dirs)
                if full is None:
                    continue
                ok, cap = self._end_ok(w, full, dirs)
                if not ok:
                    continue
                lvl, _bad = self._robust(w, body, pend, h0, dirs, full)
                lvl = min(lvl, cap)
                if lvl < item_route.level:
                    continue
                r = Route(item_route.target, item_route.kind, item_route.tier, [body[0]] + cells1 + cells2, dirs,
                          cost1 + cost2, lvl, len(dirs), _turns(h0, dirs), second=f)
                r._h0 = h0
                if best is None or r.cost < best.cost:
                    best = r
        return best

    def _validate(self, w, body, pend, h0, route: Route, start: int, min_level: int = 1):
        """The remaining route from position ``start``, or None when it is no longer safe."""
        dirs = route.dirs[start:]
        if not dirs:
            return None
        states = self._replay(w, body, pend, dirs)
        if states is None:
            return None
        ok, cap = self._end_ok(w, states, dirs)
        if not ok:
            return None
        lvl, _bad = self._robust(w, body, pend, h0, dirs, states)
        lvl = min(lvl, cap)
        if lvl < min_level:
            return None
        r = Route(route.target, route.kind, route.tier, route.cells[start:], dirs, route.cost, lvl, len(dirs),
                  _turns(h0, dirs), route.second if route.second in route.cells[start + 1:] else None)
        r._h0 = h0
        return r

    # ------------------------------------------------------------------ fallback
    def _fallback(self, w, body, pend, h0, targets_cells, free_cells):
        p = self.p
        g = w.g
        n = len(body)
        coil = n > p.coil_fill * max(1, free_cells)
        cands = []
        for d in range(4):
            if d == OPP[h0]:
                continue
            r = step(w, body, pend, d)
            if r is None:
                continue
            b1, p1, _ = r
            ok, area, tail_d = tail_check(w, b1, p1)
            robust = True
            if d != h0:
                r2 = step(w, body, pend, h0)
                r2 = step(w, r2[0], r2[1], d) if r2 is not None else None
                robust = r2 is not None and tail_check(w, r2[0], r2[1])[0]
            # straight cells free ahead after this move (no-input horizon)
            x, run = b1[0], 0
            for _k in range(4):
                x = g.nb[x][d]
                if x < 0 or w.blocked[x] or x in b1[:-1 - _k]:
                    break
                run += 1
            # a next move whose late variant survives (two-key horizon)
            nxt = False
            if ok:
                for d2 in range(4):
                    if d2 == OPP[d]:
                        continue
                    a = step(w, b1, p1, d2)
                    if a is None:
                        continue
                    if d2 != d:
                        a = step(w, b1, p1, d)
                        a = step(w, a[0], a[1], d2) if a is not None else None
                        if a is None:
                            continue
                    if tail_check(w, a[0], a[1])[0]:
                        nxt = True
                        break
            tdist = min((abs(b1[0] % g.w - c % g.w) + abs(b1[0] // g.w - c // g.w) for c in targets_cells),
                        default=0)
            cands.append(dict(d=d, ok=ok, robust=robust and nxt, area=area, tail_d=tail_d, run=min(run, 3),
                              straight=d == h0, tdist=tdist, body=b1))
        if not cands:
            return None, "space", "no legal move"
        rob = [c for c in cands if c["ok"] and c["robust"]]
        if rob:
            if coil:
                rob.sort(key=lambda c: (-c["tail_d"], -c["area"], not c["straight"]))
                return rob[0], "fallback-tail", "follow the tail (longest path)"
            rob.sort(key=lambda c: (-c["area"], -c["run"], c["tdist"], not c["straight"]))
            return rob[0], "fallback-room", "robust move with the most room"
        safe = [c for c in cands if c["ok"]]
        if safe:
            safe.sort(key=lambda c: (not c["robust"], -c["run"], -c["area"], not c["straight"]))
            return safe[0], "fallback-nonrobust", "no robust move; tail reachable"
        cands.sort(key=lambda c: (-c["area"], -c["run"]))
        return cands[0], "space", "nothing keeps the tail reachable; max area"

    # ------------------------------------------------------------------ decision
    def _decide(self, g, snake, h0, obstacles, food, items, pending, score, level, tick_s, now, stall):
        W = g.w
        body = tuple(c[1] * W + c[0] for c in snake)
        bset = set(body)
        self._level = level
        if self.p.combo:
            if isinstance(score, (int, float)):
                # a new game (the score fell back) starts a new combo; a score item gives at least 10
                last = getattr(self, "_last_score", None)
                if (last is not None and score < last * 0.5) or (score < 10 and self.combo_kinds):
                    self.combo_kinds = []
                self._last_score = score
            self._combo_update(g, body, items)
        blocked, grow, shrink, targets = self._classify(g, bset, obstacles, food, items, score, level, len(body))
        w = World(g, blocked, grow, shrink)
        target_cells = {t[2]: t for t in targets}
        food_cells = [t[2] for t in targets if t[3] == "food"]
        self._food_now = food_cells
        route = self.route
        event = None
        kept = None
        self._h_now = h0
        relax, dropped, stages = self._progress(w, targets, body, pending, now, tick_s)
        if dropped:
            targets = [t for t in targets if t[2] not in dropped]
            target_cells = {t[2]: t for t in targets}
            food_cells = [t[2] for t in targets if t[3] == "food"]
        self._stage = max(stages.values(), default=0)
        min_keep = 0 if route is not None and route.target in relax else 1
        # ---------------- events
        if stall:
            event = "stall"
        elif route is None:
            event = "no_route"
        else:
            tgt = target_cells.get(route.target)
            if route.target in bset:
                event = "target_eaten"
                if MISSED_MEAL_V18B:
                    self._eaten = (route.target, route.kind, now)
            elif tgt is None or tgt[3] != route.kind:
                if self._missing_since is None:
                    self._missing_since = now
                grace = self.p.target_grace_s
                if self.p.triple_policy and route.tier < 3:
                    # F4: an item target next to the head survives a recognition gap of up to 1 s
                    hx, hy, tx, ty = body[0] % W, body[0] // W, route.target % W, route.target // W
                    if abs(hx - tx) + abs(hy - ty) <= self.p.near_cells:
                        grace = max(grace, self.p.target_grace_near_s)
                if now - self._missing_since > grace:
                    event = "target_gone"
            else:
                self._missing_since = None
            em = getattr(self, "_eaten", None) if MISSED_MEAL_V18B else None
            if event is None and em is not None:
                tm = target_cells.get(em[0])
                if now - em[2] > MISSED_MEAL_S:
                    self._eaten = None
                elif tm is not None and tm[3] == em[1] and em[0] not in bset and em[0] != route.target:
                    self._eaten = None
                    event = "target_missed"
                    self.stats["missed_meals"] = self.stats.get("missed_meals", 0) + 1
            if event is None:
                new_items = {t[2] for t in targets if t[0] < 3} - self._items_known
                if any(target_cells[c][0] < route.tier for c in new_items):
                    event = "new_item"
            if event is None:
                i = route.index_of(body[0], h0)
                if i < 0 or i >= len(route.dirs):
                    event = "off_route"
                else:
                    kept = self._validate(w, body, pending, h0, route, i, min_keep)
                    if kept is None:
                        event = "unsafe"
        self._items_known = {t[2] for t in targets if t[0] < 3}
        if event is None and kept is not None and self.p.item_deadline and kept.tier < 3:
            tgt = target_cells.get(route.target)
            if tgt is not None and kept.moves * tick_s > tgt[4] - self._item_margin(kept.moves):
                event = "item_late"     # E4: the kept route no longer arrives before the item expires
                kept = None
        if event is None and kept is not None:
            sw = self._rebuild_cell(w, body, pending, h0, route, kept, target_cells, tick_s, relax)
            if sw is not None:
                self.route = sw
                self.stats["replans"]["shorter"] = self.stats["replans"].get("shorter", 0) + 1
                return self._emit(g, sw, "route", f"{sw.kind} at {self._xy(g, sw.target)} in {sw.moves} moves, "
                                  f"{sw.turns} turns, robust {sw.level} (shorter)", "shorter")
            self.stats["kept"] += 1
            self.route = route
            mw = self._meal_wait(g, w, body, pending, h0, kept, items, target_cells, tick_s)
            if mw is not None:
                return mw
            return self._emit(g, kept, "route", f"route kept to {kept.kind}", None)
        # ---------------- replan
        self._missing_since = None
        had_route = route is not None
        # the current route (if still valid) competes on the same target
        if kept is None and route is not None and event in ("new_item", "stall"):
            i = route.index_of(body[0], h0)
            if 0 <= i < len(route.dirs) and route.target in target_cells:
                kept = self._validate(w, body, pending, h0, route, i, min_keep)
        new, notes = self._build(w, body, pending, h0, targets, tick_s, food_cells, set(), relax)
        if kept is not None and (new is None or (new.target == kept.target and kept.moves < new.moves + self.p.keep_moves
                                                 and kept.level >= new.level)):
            self.route = kept
            self.stats["kept"] += 1
            return self._emit(g, kept, "route", f"route kept to {kept.kind} after {event}", None)
        if new is not None:
            self.route = new
            self.stats["replans"][event] = self.stats["replans"].get(event, 0) + 1
            mw = self._meal_wait(g, w, body, pending, h0, new, items, target_cells, tick_s)
            if mw is not None:
                return mw
            if new.target in relax:
                self.stats["relaxed"] = self.stats.get("relaxed", 0) + 1
            return self._emit(g, new, "route", f"{new.kind} at {self._xy(g, new.target)} in {new.moves} moves, "
                              f"{new.turns} turns, robust {new.level}" + (" (food banked)" if new.second else ""),
                              event)
        self.route = None
        self.stats["fallback"] += 1
        if had_route:
            self.stats["replans"][event] = self.stats["replans"].get(event, 0) + 1
        else:
            event = None
        free_cells = g.n - len(blocked)
        c, mode, why = self._fallback(w, body, pending, h0, [t[2] for t in targets], free_cells)
        if c is None:
            return CoreDecision(None, None, [], [], "none", why, replan=event)
        note = "; ".join(notes[:3])
        return CoreDecision(DIRS[c["d"]], None, [self._xy(g, c["body"][0])], [], mode,
                            why + (f" ({note})" if note else ""), level=1 if c["robust"] else 0, replan=event)

    def _meal_wait(self, g, w, body, pend, h0, r, items, target_cells, tick_s):
        """F6: an item that will not be taken (snowflake, lightning at L3+, a combo-skipped score item, an L5-skipped
        item) blocks spawns until it expires; a meal before then spawns nothing.  When it expires within
        ``meal_wait_s`` and the food route would arrive first, take a robust, tail-safe move that keeps the food
        reachable just after the expiry instead (the route is rebuilt next tick).  None = follow the route."""
        p = self.p
        if not p.meal_timing or r.kind != "food":
            return None
        W = g.w
        rem = None
        for c, (k, rm) in items.items():
            i = c[1] * W + c[0]
            if i in target_cells or rm is None or i in body:
                continue
            rem = rm if rem is None else min(rem, rm)
        if rem is None or rem <= 0 or rem > p.meal_wait_s:
            return None
        need = int(rem / max(tick_s, 1e-3)) + 1          # moves until the item is gone
        if r.moves >= need:
            return None
        food = r.target
        best = None
        # only straight on (no key): a waiting turn followed by the rebuilt route's keys is a key sequence the
        # route check never saw (sim: wall deaths from a waiting turn plus a chained key); two free cells ahead
        for d in (h0,):
            st = step(w, body, pend, d)
            if st is None or st[0][0] == food:
                continue
            b1, p1, _ = st
            if not tail_check(w, b1, p1)[0]:
                continue
            st2 = step(w, b1, p1, d)
            if st2 is None or step(w, st2[0], st2[1], d) is None or r.dirs[0] == d:
                continue    # the route goes straight anyway: nothing to wait for
            df = self._dist_map(w, b1, p1).get(food)
            if df is None:
                continue
            # arrive no earlier than the expiry, and as soon as possible after it; straight preferred
            key = (max(0, need - 1 - df), df, d != h0)
            if best is None or key < best[0]:
                best = (key, d, b1)
        if best is None:
            return None
        self.route = None
        self.stats["meal_waits"] = self.stats.get("meal_waits", 0) + 1
        return CoreDecision(DIRS[best[1]], None, [self._xy(g, best[2][0])], [], "route",
                            f"meal after the item expires ({rem:.1f} s)", self._xy(g, food), "food", r.level, None)

    def _rebuild_cell(self, w, body, pending, h0, route, kept, target_cells, tick_s, relax):
        """E3: once per new head cell, a fresh build for the kept route's target (one cost search, plus the
        moves-first search when needed); the new route replaces the kept one when it is at least ``keep_moves``
        moves shorter and robust 1 or better.  Skipped when it cannot win (the kept route is within ``keep_moves``
        of the time-aware distance), for banked two-leg routes, and when the decision is already slow."""
        p = self.p
        key = (body[0], h0)
        if not p.rebuild_cell or key == self._e3_key:
            return None
        self._e3_key = key
        tgt = target_cells.get(route.target)
        d = self._dist.get(route.target)
        if (tgt is None or d is None or kept.second is not None or kept.moves < d + p.keep_moves
                or self._used_ms() > p.rebuild_max_ms):
            return None
        saved = p.max_runs
        p.max_runs = 1
        try:
            new, _notes = self._build(w, body, pending, h0, [tgt], tick_s, [], set(), relax, rebuild=True)
        finally:
            p.max_runs = saved
        self.stats["rebuilds"] = self.stats.get("rebuilds", 0) + 1
        if new is not None and new.target == route.target and new.level >= 1 and new.moves <= kept.moves - p.keep_moves:
            # the same ranking as a fresh build: a less robust route wins only beyond robust_extra moves
            if not p.rank_moves or self._pick([kept, new], route.kind) is new:
                return new
        return None

    def _progress(self, w, targets, body, pending, now, tick_s):
        """Anti-loop monitor.  Per target: the distance (the committed route's remaining moves when there is one,
        else the time-aware shortest distance) and when it last shrank.  No progress for (distance + stage1_ticks)
        ticks: the target accepts routes that are safe only with on-time keys.  For (distance + stage2_ticks)
        ticks: an item target is dropped for ``switch_s`` (a deliberate switch; the only food is never dropped).
        Returns (relaxed targets, dropped targets, {target: stage})."""
        p = self.p
        cur = {t[2] for t in targets}
        for c in list(self._seen_t):
            if c not in cur:
                del self._seen_t[c]
        for c in [c for c, until in self._dropped.items() if until <= now or c not in cur]:
            del self._dropped[c]
        if not targets:
            self._dist = {}
            return frozenset(), frozenset(), {}
        dist = self._dist = self._dist_map(w, body, pending)
        relax, drop, stages = set(), set(), {}
        for t in targets:
            c = t[2]
            d = dist.get(c, 99)
            if self.route is not None and self.route.target == c:
                i = self.route.index_of(body[0], self._h_now)
                if i >= 0:
                    d = len(self.route.dirs) - i
            rec = self._seen_t.get(c)
            if rec is None or d < rec[2]:
                rec = self._seen_t[c] = (now, d, d)
            t_ref, d_ref, _best = rec
            ticks = (now - t_ref) / max(tick_s, 1e-3)
            stage = 0
            if ticks > d_ref + p.stage1_ticks:
                stage = 1
                relax.add(c)
            if ticks > d_ref + p.stage2_ticks:
                stage = 2
                if t[3] != "food" and c not in self._dropped and not (t[3] == "triple" and p.triple_policy):
                    self._dropped[c] = now + p.switch_s
                    self.stats["switches"] = self.stats.get("switches", 0) + 1
            if c in self._dropped:
                drop.add(c)
            stages[c] = stage
        return frozenset(relax), frozenset(drop), stages

    def _dist_map(self, w, body, pend):
        """Time-aware shortest distance from the head to every reachable cell."""
        nb, blocked = w.g.nb, w.blocked
        n = len(body)
        ct = {c: n - k + pend + 1 for k, c in enumerate(body)}
        neck = body[1] if n > 1 else -1
        seen = {body[0]: 0}
        frontier, t = [body[0]], 0
        while frontier:
            t += 1
            nxt = []
            for c in frontier:
                for m in nb[c]:
                    if m < 0 or blocked[m] or m in seen or (t == 1 and m == neck):
                        continue
                    v = ct.get(m)
                    if v is not None and t < v:
                        continue
                    seen[m] = t
                    nxt.append(m)
            frontier = nxt
        return seen

    def _used_ms(self) -> float:
        return (time.perf_counter() - self._t0) * 1000.0

    @staticmethod
    def _xy(g, c):
        return (c % g.w, c // g.w)

    def _emit(self, g, r: Route, mode, why, event) -> CoreDecision:
        h0 = r._h0
        keys = []
        prev = h0
        for i, d in enumerate(r.dirs):
            if d != prev:
                chained = i + 1 < len(r.dirs) and r.dirs[i + 1] != d
                keys.append((self._xy(g, r.cells[i]), DIRS[d], chained))
            prev = d
        d0 = r.dirs[0]
        chain = DIRS[r.dirs[1]] if d0 != h0 and len(r.dirs) > 1 and r.dirs[1] != d0 else None
        return CoreDecision(DIRS[d0], chain, [self._xy(g, c) for c in r.cells[1:]], keys, mode, why,
                            self._xy(g, r.target), r.kind, r.level, event)


# ----------------------------------------------------------------------------------- controller adapter

_DIR_NAMES = {"u": "UP", "r": "RIGHT", "d": "DOWN", "l": "LEFT"}


def choose_plan(core: FlowCore, state, items=None, *, pending=0, score=None, level=None, tick_s=0.19, now=0.0,
                stall=False):
    """Adapter for ``arena_bot.controller``: a ``GameState`` (forecast) in, a ``model.Plan`` out.

    ``items`` maps (x, y) to a kind or to (kind, remaining_s).  The decision is kept in ``core.last`` (chain key,
    key schedule, replan event) for the controller."""
    from .model import Direction, Plan
    its = {}
    for c, v in (items or {}).items():
        its[c] = v if isinstance(v, tuple) else (v, None)
    hd = {Direction.UP: "u", Direction.RIGHT: "r", Direction.DOWN: "d", Direction.LEFT: "l"}[state.direction]
    dec = core.decide(state.width, state.height, list(state.snake), hd, obstacles=state.obstacles, food=state.food,
                      items=its, pending=pending, score=score, level=level, tick_s=tick_s, now=now, stall=stall)
    if dec.direction is None:
        return Plan(None, (), dec.reason)
    return Plan(Direction[_DIR_NAMES[dec.direction]], tuple(dec.path), dec.reason)
