"""IQOS Flow (Snake) bonus items: recognition features, values, effects and the target choice.

Items (game tutorial legend; effect names as the game sends them):

=================  ============================  ======================================================
kind               looks like                    effect
=================  ============================  ======================================================
``extra10``        purple hexagon, white "10"    +10 points
``extra50``        orange hexagon, white "50"    +50 points
``triple``         red hexagon, white "3x"       multiplies the current score by 3 at once
``shield``         teal helmet, black visor      walls do not kill: the snake wraps to the other side
``shrink``         teal scissors, grey blades    length halved
``speed``          orange lightning bolt         +50 % speed  (game: ``speedBoost``)
``freeze``         orange-red snowflake          the snake stops (game: ``slowDown``; ~5 s measured)
``barrier``        dark grey tile                static obstacle
=================  ============================  ======================================================

Measured on recorded rounds: one bonus item on the board at a time, spawned when food is eaten; an item
nobody takes disappears after ~5.5 s; the freeze lasted ~5 s; +10/+50 add exactly 10/50 to the HUD score; the
triple multiplies the HUD score by 3 at once (29 of 29 live pickups); the helmet lasted 3.3-8.4 s (board border
colour while it is active). Recognition uses colour and shape statistics only (no game artwork is
needed at run time).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .model import Cell, Direction, GameState

ITEM_LIFETIME_S = 5.5         # measured: two untaken helmets vanished after 5.48 / 5.47 s
# v14: live v12 (973 expiries, flow-v12-live.md): an untaken item stays 8.0 s (median 7.99 s, the same for every
# kind). The 5.5 s value dropped 2 of the 3 missed triples while they were still on the board.
LIFETIME_V14 = True
ITEM_LIFETIME_V14_S = 8.0


def item_lifetime() -> float:
    return ITEM_LIFETIME_V14_S if LIFETIME_V14 else ITEM_LIFETIME_S
EFFECT_S = {"freeze": 5.0, "speed": 5.0, "triple": 5.0, "shield": 3.3}   # freeze, shield (shortest) measured
SHIELD_FROM_BORDER = True     # v5: wrap while the board border shows the helmet (kill switch: fixed window)
SHIELD_SAFE_S = 3.0           # wrap only this long after taking the helmet (shortest live helmet: 3.3 s)
SPEED_FACTOR = 1.5

# Points per item (food = 1). v3 valued ``triple`` at 3 (as if it tripled the next food); it really
# triples the score, so with ``TRIPLE_FROM_SCORE`` its value is 2 x the current score (``triple_value``).
VALUE = {"extra50": 50.0, "extra10": 10.0, "triple": 3.0, "shield": 0.5, "shrink": 0.5}
TRIPLE_FROM_SCORE = True      # kill switch: False = the v3 value 3
TRIPLE_MUST_TAKE = True       # v5: a triple reachable within its lifetime is always the target
TRIPLE_BANK_FOOD = True       # v5: ... unless the food lies on the way and the triple stays reachable in time
BANK_DETOUR = 2               # extra moves a food on the way may cost
TRIPLE_MARGIN_S = 0.6         # arrive at least this long before the triple's expected expiry
TAKEN_ON_PATH = True          # v5: an item whose cell is now under the snake's front was eaten (gap at pickup)
TAKEN_PATH_CELLS = 6
ITEM_GAP_KEEP = True          # v5: items that vanished for a moment stay targets (FLICKER_S)
FLICKER_S = 1.0               # an item seen again at the same cell within this time keeps its first sighting


def triple_value(score) -> float:
    """Points a triple adds now: 2 x the score (at least the v3 value)."""
    if not TRIPLE_FROM_SCORE or not isinstance(score, (int, float)) or score <= 0:
        return VALUE["triple"]
    return max(VALUE["triple"], 2.0 * float(score))
HARMLESS = frozenset(VALUE)                     # never treated as obstacles
AVOID = frozenset({"speed", "freeze", "barrier", "unknown"})

# v13 item policy. Live v9-v11: helmet, scissors and lightning were skipped where a plain "shortest safe path, in
# time" rule takes them (helmet 35 of 63, scissors 24 of 57, lightning 32 of 34): VALUE put helmet and scissors at
# half a food, but each gives +1 point like food (HUD, 240/251 pickups) plus its effect, and lightning was an
# obstacle. Now: helmet, scissors and lightning are taken when the detour (moves to the item + item to food - moves
# to food) fits a budget per kind, or is ON_THE_WAY or less; the snowflake stays an obstacle. Points items and the
# triple keep the points-per-move rule (taken 95-97 %).
ITEMS_V13 = True              # kill switch for the whole v13 policy
TAKE_SPEED = True             # lightning is a target, not an obstacle (needs ITEMS_V13)
DETOUR_BUDGET = True          # detour budget for helmet, scissors, lightning (else points per move with VALUE_V13)
VALUE_V13 = {"shield": 1.3, "shrink": 1.0, "speed": 1.7}
ITEM_DETOUR = {"speed": 10, "shield": 8, "shrink": 8}
ON_THE_WAY = 2
# Lightning only where the game is slow enough: at level 3 and above (164-169 ms, 110-115 ms with the lightning) it
# cost 1.7 s of survival and 7 points per round in the simulator (100 seeds); at levels 1-2 (190 / 180 ms) it is taken.
SPEED_MIN_TICK_MS = 175.0


# v14 item policy. Live v12 (flow-v12-live.md): items were still skipped where a shortest safe path reached them in
# time. Budgets now match the 5.5 s lifetime: helmet 14 moves, scissors 10 plus (length - 10) once the snake is 10 or
# longer, lightning 12 (levels 1-2 only, as in v13); +10 and +50 are taken whenever the detour fits 20 / 40 moves even
# when the points-per-move rule prefers the food. The snowflake stays an obstacle.
ITEMS_V14 = True
ITEM_DETOUR_V14 = {"speed": 12, "shield": 14, "shrink": 10}
POINTS_DETOUR_V14 = {"extra10": 20, "extra50": 40}
SHRINK_FROM_V14 = 10
# v14 triple must-take: a triple reachable in time is the target; food is banked first only when it lies strictly on
# a shortest path to the triple (no extra move), and the arrival margin is TRIPLE_MARGIN_V14_S.
TRIPLE_V14 = True
TRIPLE_MARGIN_V14_S = 0.4
# v14 target tiers (chosen order): 1) score items -- triple, then +50, then +10; 2) power-ups that expire --
# helmet, scissors, lightning (levels 1-2 only); 3) food. A tier-1 or tier-2 item reachable before it expires is the
# target, with no value gating; only the path checks remain (tail route after the pickup, room after the path, the
# timing deferrals). A lower tier-1 item goes first only when it is at most half as far and the higher one stays
# reachable in time after it. Food is eaten on the way when it costs at most TIER_BANK_DETOUR extra moves and the
# item stays reachable in time (the triple: no extra move). The snowflake stays an obstacle.
ITEM_TIERS = True
TARGET_KEEP = True            # v14: a visible item that is already the target keeps it until it cannot be reached
TIERS = {"triple": 1, "extra50": 1, "extra10": 1, "shield": 2, "shrink": 2, "speed": 2}
TIER1_ORDER = ("triple", "extra50", "extra10")
TIER_MARGIN_S = 0.4
TIER_BANK_DETOUR = 2
SPEED_BUDGET_TIER = True      # the lightning keeps a detour budget inside the tiers (timing care)

# v15 (order revised after live v14): tier 2 is the lightning and the scissors only; the helmet is neutral (run
# over, never targeted; live wrap moves: 6 in 22 helmet windows in v14) and the snowflake stays an obstacle. The
# lightning (live v12-v14: the game runs x1.43 for 5-6 s after the pickup; the controller switches its tick at once,
# sends no chained keys and widens the late-landing guard meanwhile) is a target at every level only with
# SPEED_ALL_LEVELS_V15, else at levels 1-2. The scissors are
# taken from length SHRINK_MIN_LEN_V15 on. Score pieces worth less than SCORE_FLOOR_FRAC of the HUD score are not
# targets (neutral, not obstacles); the triple is always a target. With these switches the tiers decide alone:
# no value-based fallback picks a helmet or a skipped score piece.
TIERS_V15 = True
TIERS15 = {"triple": 1, "extra50": 1, "extra10": 1, "shrink": 2, "speed": 2}
SHRINK_MIN_LEN_V15 = 7
# Off: in the simulator (40 seeds, level 3, live tick and latency model, lightning x1.43) taking the lightning at
# levels 3+ cut the survival from 25.7 s to 21.5 s even with the fast-tick mode; the lightning stays a level 1-2
# target (as in v13/v14). Live during the lightning at levels 1-2: 19 % of turns missed against 6 % otherwise.
SPEED_ALL_LEVELS_V15 = False
SCORE_FLOOR_V15 = True
SCORE_FLOOR_FRAC = 0.001
# v18f (score.md section 5, mirrored from flow_core for the pre-core path): no score floor, the helmet is a tier-2
# target and the scissors are taken at any length. A triple is marked taken only when the head enters its cell (a
# triple that vanishes next to the head stays a planning item for FLICKER_S; the 154909 x3 miss).
SCORE_POLICY_V18F = True
TRIPLE_TAKEN_V18F = True
# v18.2 (user 2026-12-11): the helmet is a tier-2 target again (mirrors flow_core.HELMET_TARGET_V18C; the v18 border
# blackout was a perception bug fixed in v18.1).
HELMET_TARGET_V18C = True
# v18.7: every kind, not only the triple, that vanishes while
# the drawn head is not on it yet (the drawn head lags the server by ~1.25 ticks, more after a display freeze) is held
# for FLICKER_S and marked taken when the head enters its cell then; it is logged expired only after that. A speed
# eaten that way fires the controller's expect_speed (live 164116 at 76.45: logged expired, tick 171 against ~126).
# An item that vanishes within LATE_TAKEN_EXPIRY_S of its lifetime is a natural expiry and is not held.
LATE_TAKEN_V18I = True
LATE_TAKEN_EXPIRY_S = 0.5
# v18.3 integration: at the 30 ms Snake loop (pacing.FAST_FLOW_LOOP_V18D) a one-frame item misread is about twice as
# likely to land beside the head. An item that vanishes while the head is only next to it (not yet in its cell) is a
# pickup once the head enters the cell, or once it stayed missing PICK_CONFIRM_FRAMES frames and PICK_CONFIRM_S;
# seen again before that it was a misread (its first sighting is kept). A false pickup started a helmet wall wrap or a
# lightning tick in the timing. An item under the snake's front cells is still taken at once (it was eaten); the
# pickup keeps the time of the first missing frame (effects, ``taken``).
PICK_CONFIRM_V18D = True
PICK_CONFIRM_FRAMES = 2
PICK_CONFIRM_S = 0.05
# v18.2 integration: the lightning follows the core's policy (flow_core.SPEED_ANY_LEVEL_V18C, read at call time). With
# it on, speed_target / harmless_kinds no longer make the lightning an obstacle below SPEED_MIN_TICK_MS (L3+, or
# while boosted): the controller's plan state, forecast and fatal-cell view then see the cell as free, as the core
# does when it routes into it (v18.2b: the "turn now" key fired one cell early into a bar). Off: the v18.1 tick rule.
SPEED_FOLLOW_CORE_V18C = True
SPEED_V15 = True              # measured lightning: x1.43 for 5.5 s (v14: x1.5 for 5.0 s)
SPEED_FACTOR_V15 = 1.43
SPEED_EFFECT_V15_S = 5.5
# v19.1: the drawn tick returns to the level's tick a median 4.96 s
# after the pickup is confirmed (196 live lightnings, Dec 2026 recordings; IQR about 4.8-5.2 s), not 5.5 s. With the
# revert at 5.5 s every key in the last ~0.5 s was timed with the boosted tick and landed a cell early: 6 of the 8 early
# landings of the first two v19 rounds, and the L4 death at 322.2 s (turn at (14,7) into the bar (14,6), 4.89 s after
# the pickup). A key acts about 0.16 s after it is sent, so the revert is one lead before the median end: a key sent
# from then on is timed for the level's tick (early landings: sent 4.89-5.37 s after; hits up to 4.75 s).
SPEED_END_V191 = True
SPEED_EFFECT_V191_S = 4.75
# v19.6: 4.75 s reverts too early: turns 4.75-5.2 s after the pickup landed
# late 24 % (6/25), 5.2-6.2 s 11.8 %, none early (0/76). The fixed fallback is 5.05 s; the timing ends the boost sooner
# when a drawn cell interval shows the slow tick (flow_timing.SPEED_DETECT_V196). Applies with SPEED_END_V191 on.
SPEED_END_V196 = True
SPEED_EFFECT_V196_S = 5.05


def speed_effect():
    """(tick factor, seconds) the controller applies when the lightning is picked up."""
    if SPEED_V15:
        if SPEED_END_V191:
            return SPEED_FACTOR_V15, (SPEED_EFFECT_V196_S if SPEED_END_V196 else SPEED_EFFECT_V191_S)
        return SPEED_FACTOR_V15, SPEED_EFFECT_V15_S
    return SPEED_FACTOR, EFFECT_S["speed"]


def below_score_floor(kind: str, score) -> bool:
    """v15: a +10 / +50 worth less than SCORE_FLOOR_FRAC of the current score is not worth a move."""
    if SCORE_POLICY_V18F:
        return False
    if not (SCORE_FLOOR_V15 and kind in ("extra10", "extra50")) or not isinstance(score, (int, float)):
        return False
    return VALUE[kind] < SCORE_FLOOR_FRAC * float(score)


def tier_of(kind: str, length: int, score=None):
    if not TIERS_V15:
        return TIERS.get(kind)
    if SCORE_POLICY_V18F:
        if kind == "shield" and HELMET_TARGET_V18C:
            return TIERS["shield"]      # v18.2: tier 2 again
        return TIERS15.get(kind)        # v18.1: the helmet is neutral (not in TIERS15), as in v15-v17
    if kind == "shrink" and length < SHRINK_MIN_LEN_V15:
        return None
    if below_score_floor(kind, score):
        return None
    return TIERS15.get(kind)


def tier_target(state: GameState, items: dict, tracker, now: float, tick_s: float, dist, score=None):
    """The v14 tier choice: ``(cell, kind, value, moves)``, ``"bank"`` (eat the food on the way first) or None."""
    cands = []
    for cell, kind in items.items():
        tier = tier_of(kind, len(state.snake), score)
        if tier is None or (kind == "speed" and not speed_target(tick_s)):
            continue
        d = dist(cell)
        if d is None:
            continue
        left = tracker.remaining(cell, now) if tracker is not None else item_lifetime()
        margin = TRIPLE_MARGIN_V14_S if kind == "triple" else TIER_MARGIN_S
        if TARGET_KEEP and tracker is not None and getattr(tracker, "target", None) == cell:
            margin = 0.0            # the current target, still visible: keep it while it can be reached at all
        if d * tick_s > left - margin:
            continue
        if kind == "speed" and SPEED_BUDGET_TIER and state.food:
            # timing care: the lightning (x1.47 speed for 5 s) only within its detour budget
            df = min((x for x in (dist(f) for f in state.food) if x is not None), default=None)
            sd = static_dist(state, cell)
            back = min((sd[f] for f in state.food if f in sd), default=None)
            if df is not None and (back is None or d + back - df > detour_budget("speed", len(state.snake))):
                continue
        rank = TIER1_ORDER.index(kind) if tier == 1 else 0
        cands.append((tier, rank, d, cell, kind, left, margin))
    if not cands:
        return None
    cands.sort(key=lambda c: (c[0], c[1], c[2]))
    best = cands[0]
    for c in cands[1:]:
        if c[0] != best[0] or c[0] != 1:
            break
        # a lower score item first when it is much closer and the higher one stays reachable in time after it
        via = c[2] + abs(c[3][0] - best[3][0]) + abs(c[3][1] - best[3][1])
        if 2 * c[2] <= best[2] and (via + 1) * tick_s <= best[5] - best[6]:
            best = c
            break
    tier, _rank, d, cell, kind, left, margin = best
    if TRIPLE_BANK_FOOD:
        extra = 0 if kind == "triple" else TIER_BANK_DETOUR
        for f in state.food:
            df = dist(f)
            if df is None or df == 0:
                continue
            via = df + abs(f[0] - cell[0]) + abs(f[1] - cell[1])
            if via <= d + extra and (via + 1) * tick_s <= left - margin:
                return "bank"
    value = item_value(kind, len(state.snake), score, tick_s)
    return (cell, kind, value if value is not None else 1.0, d)


def core_speed_any_level() -> bool:
    """flow_core.SPEED_ANY_LEVEL_V18C (the core takes the lightning at every level), read now (tests and --mod flip it)."""
    try:
        from . import flow_core as _fc
    except Exception:           # pragma: no cover - flow_core is part of the package
        return False
    return bool(getattr(_fc, "SPEED_ANY_LEVEL_V18C", False))


def speed_target(tick_s=None) -> bool:
    """Lightning is a target (and not an obstacle) at this tick."""
    if ITEMS_V14 and ITEM_TIERS and TIERS_V15 and SPEED_ALL_LEVELS_V15:
        return bool(ITEMS_V13 and TAKE_SPEED)
    if SPEED_FOLLOW_CORE_V18C and core_speed_any_level():
        return bool(ITEMS_V13 and TAKE_SPEED)
    return bool(ITEMS_V13 and TAKE_SPEED and (tick_s is None or tick_s * 1000.0 >= SPEED_MIN_TICK_MS))


def harmless_kinds(tick_s=None) -> frozenset:
    """Item kinds the planner may run over (the rest stay obstacles)."""
    if speed_target(tick_s):
        return HARMLESS | {"speed"}
    return HARMLESS


def item_value(kind: str, length: int, score=None, tick_s=None) -> Optional[float]:
    """Points an item is worth now (food = 1), or None for kinds that are never targets."""
    if kind == "triple":
        return triple_value(score)
    if ITEMS_V13 and kind in VALUE_V13:
        if kind == "speed" and not speed_target(tick_s):
            return None
        if kind == "shrink":
            return min(3.0, VALUE_V13["shrink"] + 0.1 * max(0, length - 10))
        return VALUE_V13[kind]
    return VALUE.get(kind)


def detour_budget(kind: str, length: int) -> int:
    if ITEMS_V14:
        b = ITEM_DETOUR_V14.get(kind, POINTS_DETOUR_V14.get(kind, 0))
        if kind == "shrink" and length >= SHRINK_FROM_V14:
            b += length - SHRINK_FROM_V14
        return max(b, ON_THE_WAY)
    b = ITEM_DETOUR.get(kind, 0)
    if kind == "shrink" and length >= 12:
        b += length - 12
    return max(b, ON_THE_WAY)


def static_dist(state: GameState, src) -> dict:
    """Moves from ``src`` to every cell, obstacles block, the body does not (it moves on meanwhile)."""
    from collections import deque
    dist = {src: 0}
    q = deque([src])
    while q:
        c = q.popleft()
        for d in Direction:
            n = state.neighbor(c, d)
            if n is None or n in dist or n in state.obstacles:
                continue
            dist[n] = dist[c] + 1
            q.append(n)
    return dist


def classify_patch(rgb: np.ndarray, background) -> tuple[str, dict]:
    """Classify one cell-sized RGB patch (uint8, HxWx3) around an item.

    Returns ``(kind, features)``. Thresholds come from the game's own sprites blended on the board
    background and from the recorded live frames.
    """
    p = rgb.reshape(-1, 3).astype(np.int16)
    bg = np.asarray(background, dtype=np.int16)
    fg = np.abs(p - bg).max(1) > 18
    n = max(1, len(p))
    if fg.sum() < 0.04 * n:
        return "unknown", {"fg": float(fg.mean())}
    r, g, b = p[:, 0], p[:, 1], p[:, 2]
    mx, mn = p.max(1), p.min(1)
    cyan = fg & (b - r > 25) & (g - r > 25)
    dark = fg & (mx < 60)
    grey = fg & (mx - mn < 28) & (mx > bg.max() + 25)
    white = fg & (mn > 185)
    purple = fg & (b > r) & (r > g + 15) & (b - g > 45)
    orange = fg & (r > 170) & (g > 105) & (g < 175) & (b < 125) & (r - b > 80)
    red = fg & (r > 150) & (g < 105) & (r - g > 85)
    f = {k: float(v.sum()) / n for k, v in (("fg", fg), ("cyan", cyan), ("dark", dark), ("grey", grey),
                                            ("white", white), ("purple", purple), ("orange", orange),
                                            ("red", red))}
    h, w = rgb.shape[:2]
    ys, xs = np.nonzero(fg.reshape(h, w) & ~cyan.reshape(h, w)) if (fg & ~cyan).any() else (np.array([0]), np.array([0]))
    f["aspect"] = float((xs.max() - xs.min() + 1) / max(1, ys.max() - ys.min() + 1))
    if f["cyan"] >= 0.10 and f["dark"] >= 0.03:
        return "shield", f
    if f["cyan"] >= 0.06 and f["grey"] >= 0.03:
        return "shrink", f
    if f["purple"] >= 0.12:
        return "extra10", f
    # orange/red family: saturated pixels with red well above blue
    sat = fg & (mx - mn > 70) & (r > b + 60)
    f["sat"] = float(sat.sum()) / n
    if f["sat"] >= 0.12:
        q = p[sat]
        f["g_r"] = float((q[:, 1] / np.maximum(1, q[:, 0])).mean())
        f["b_r"] = float((q[:, 2] / np.maximum(1, q[:, 0])).mean())
        hexagon = f["white"] >= 0.02 or f["sat"] >= 0.5      # filled hexagon with white digits
        if hexagon:
            return ("extra50" if f["g_r"] >= 0.6 else "triple"), f
        if f["g_r"] >= 0.68:
            return "extra50", f
        # lightning: pure orange-red and narrower than tall; snowflake: square, a little blue
        return ("speed" if f["b_r"] < 0.12 or f["aspect"] < 0.9 else "freeze"), f
    if f["fg"] >= 0.7 and (mx[fg] < bg.max() - 20).mean() > 0.6 and (mx - mn)[fg].mean() < 25:
        return "barrier", f
    return "unknown", f


@dataclass
class ItemTracker:
    """Per-round item bookkeeping: first sighting (remaining lifetime), pickups and active effects."""

    first_seen: dict = field(default_factory=dict)      # cell -> (kind, t)
    effects: dict = field(default_factory=dict)         # kind -> until (monotonic)
    shield_since: Optional[float] = None
    taken: list = field(default_factory=list)           # (t, kind, cell)
    gone: dict = field(default_factory=dict)            # cell -> (kind, t_first, t_gone): recently vanished
    seen: list = field(default_factory=list)            # (t, kind, cell)
    new_events: list = field(default_factory=list)
    target: Optional[tuple] = None                      # v14: the item cell the controller is heading for
    pending_pick: dict = field(default_factory=dict)    # v18.3: cell -> (kind, t_first, t_missing, frames missing)
    pick_cancels: int = 0                               # v18.3: pending pickups seen again (misreads)
    late_cells: set = field(default_factory=set)        # v18.7: vanished cells held for a late pickup confirm
    late_pick_t: dict = field(default_factory=dict)     # v18.7: kind -> vanish time of a late-confirmed pickup

    def _take(self, kind, cell, t0, t, picked, extra=None) -> None:
        picked.append(kind)
        self.taken.append((t, kind, cell))
        if kind in EFFECT_S:
            self.effects[kind] = t + EFFECT_S[kind]
        if kind == "shield":
            self.shield_since = t
        ev = {"ev": "item_taken", "kind": kind, "cell": list(cell), "visible_s": round(t - t0, 2)}
        if extra:
            ev.update(extra)
        self.new_events.append(ev)

    def _pending_update(self, state: GameState, items: dict, now: float, picked: list) -> None:
        """v18.3 (PICK_CONFIRM_V18D): confirm or cancel the pickups that vanished beside the head."""
        front = set(state.snake[:TAKEN_PATH_CELLS] if TAKEN_ON_PATH else state.snake[:1])
        for cell, (kind, t0, tm, n) in list(self.pending_pick.items()):
            if cell in items:
                del self.pending_pick[cell]
                self.pick_cancels += 1
                if items[cell] == kind:
                    self.first_seen[cell] = (kind, t0)      # a misread: the item keeps its first sighting
                self.new_events.append({"ev": "item_pick_cancel", "kind": kind, "cell": list(cell),
                                        "missing_s": round(now - tm, 3)})
                continue
            n += 1
            if cell in front or (n >= PICK_CONFIRM_FRAMES and now - tm >= PICK_CONFIRM_S):
                del self.pending_pick[cell]
                self._take(kind, cell, t0, tm, picked, {"confirm_s": round(now - tm, 3)})
            else:
                self.pending_pick[cell] = (kind, t0, tm, n)

    def update(self, state: GameState, items: dict, now: float) -> list:
        """``items``: cell -> kind seen this frame. Returns the kinds picked up by the head this frame."""
        picked = []
        head = state.snake[0] if state.snake else None
        if self.pending_pick:
            self._pending_update(state, items, now, picked)
        for cell, kind in items.items():
            old = self.first_seen.get(cell)
            if old is None:
                back = self.gone.pop(cell, None)
                self.late_cells.discard(cell)
                if back is not None and back[0] == kind and now - back[2] <= FLICKER_S:
                    self.first_seen[cell] = (kind, back[1])     # flicker: keep the original lifetime
                    continue
            if old is None or old[0] != kind:
                self.first_seen[cell] = (kind, now)
                self.seen.append((now, kind, cell))
                self.new_events.append({"ev": "item_kind", "kind": kind, "cell": list(cell)})
        for cell in list(self.first_seen):
            if cell in items:
                continue
            kind, t0 = self.first_seen.pop(cell)
            front = state.snake[:TAKEN_PATH_CELLS] if TAKEN_ON_PATH else ()
            if TRIPLE_TAKEN_V18F and kind == "triple" and cell not in front:
                # not taken yet: the head is next to it at most (recognition gap); confirmed when the head enters
                self.gone[cell] = (kind, t0, now)
                continue
            if head is not None and (abs(head[0] - cell[0]) + abs(head[1] - cell[1]) <= 1 or cell in front):
                if PICK_CONFIRM_V18D and cell not in front:
                    self.pending_pick[cell] = (kind, t0, now, 1)    # beside the head only: confirmed next frames
                    continue
                self._take(kind, cell, t0, now, picked)
            else:
                self.gone[cell] = (kind, t0, now)
                if LATE_TAKEN_V18I and now - t0 < item_lifetime() - LATE_TAKEN_EXPIRY_S:
                    self.late_cells.add(cell)       # v18.7: taken if the head enters the cell within FLICKER_S
                    continue
                self.new_events.append({"ev": "item_expired", "kind": kind, "cell": list(cell),
                                        "visible_s": round(now - t0, 2)})
        if TRIPLE_TAKEN_V18F or LATE_TAKEN_V18I:
            front = set(state.snake[:TAKEN_PATH_CELLS] if TAKEN_ON_PATH else state.snake[:1])
            for cell, (kind, t0, tg) in list(self.gone.items()):
                if cell not in front or cell in items or now - tg > FLICKER_S:
                    continue
                if TRIPLE_TAKEN_V18F and kind == "triple":
                    del self.gone[cell]
                    self.late_cells.discard(cell)
                    picked.append(kind)
                    self.taken.append((now, kind, cell))
                    self.effects[kind] = now + EFFECT_S[kind]
                    self.new_events.append({"ev": "item_taken", "kind": kind, "cell": list(cell),
                                            "visible_s": round(now - t0, 2), "late_confirm": True})
                elif LATE_TAKEN_V18I and cell in self.late_cells:
                    # v18.7: the pickup happened on the server at the vanish frame: effects run from then
                    del self.gone[cell]
                    self.late_cells.discard(cell)
                    self.late_pick_t[kind] = tg
                    self._take(kind, cell, t0, tg, picked, {"late_confirm": True, "confirm_s": round(now - tg, 3)})
        for cell in [c for c, g in self.gone.items() if now - g[2] > FLICKER_S]:
            if (TRIPLE_TAKEN_V18F and self.gone[cell][0] == "triple") or cell in self.late_cells:
                kind, t0, tg = self.gone[cell]
                self.new_events.append({"ev": "item_expired", "kind": kind, "cell": list(cell),
                                        "visible_s": round(tg - t0, 2)})
            self.late_cells.discard(cell)
            del self.gone[cell]
        for k, until in list(self.effects.items()):
            if now >= until:
                del self.effects[k]
        return picked

    def active(self, kind: str, now: float) -> bool:
        return self.effects.get(kind, -1.0) > now

    border: Optional["ShieldBorder"] = None          # v5: helmet state read from the board border

    def shield_wrap(self, now: float) -> bool:
        b = self.border
        if SHIELD_FROM_BORDER and b is not None and b.seen:
            # the border needs a helmet seen in this round (guards against other border changes)
            recent = ((self.shield_since is not None and now - self.shield_since < 12.0)
                      or any(k == "shield" and now - t < 12.0 for t, k, _c in self.seen[-8:]))
            return recent and b.wrap_ok()
        return self.shield_since is not None and now - self.shield_since < SHIELD_SAFE_S

    def remaining(self, cell: Cell, now: float) -> float:
        k = self.first_seen.get(cell)
        if k is None and cell in self.gone:
            return item_lifetime() - (now - self.gone[cell][1])
        return item_lifetime() - (now - k[1]) if k else item_lifetime()


def planning_items(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float) -> dict:
    """This frame's items plus those that vanished less than FLICKER_S ago and are not under the snake."""
    gone = getattr(tracker, "gone", None)
    if not ITEM_GAP_KEEP or not gone:
        return items
    out = dict(items)
    body = set(state.snake)
    for cell, (kind, t0, tg) in gone.items():
        if cell in out or cell in body or now - tg > FLICKER_S:
            continue
        if item_lifetime() - (now - t0) > 0.3:
            out[cell] = kind
    return out


def planning_state(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float,
                   wrap_ok: bool = True, tick_s=None) -> GameState:
    """The state the planner sees: harmless items are not obstacles, walls wrap while the helmet is safe."""
    harmless = {c for c, k in items.items() if k in harmless_kinds(tick_s)}
    obstacles = frozenset(c for c in state.obstacles if c not in harmless)
    wrap = state.wrap or bool(wrap_ok and tracker is not None and tracker.shield_wrap(now))
    if obstacles == state.obstacles and wrap == state.wrap:
        return state
    return replace(state, obstacles=obstacles, wrap=wrap)


def choose_target(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float,
                  tick_s: float, dist, score=None) -> Optional[tuple]:
    """Best target by points per move: food (1 point) or a harmless item reachable before it expires.

    ``dist(cell)`` is the planner's BFS distance (moves) or None. Returns ``(cell, kind, value, moves)``
    or None to keep the plain food target.
    """
    if ITEMS_V14 and ITEM_TIERS:
        pick = tier_target(state, items, tracker, now, tick_s, dist, score)
        if pick is not None:
            return pick if pick != "bank" else None
        if TIERS_V15:
            return None
    if TRIPLE_MUST_TAKE:
        must = triple_target(state, items, tracker, now, tick_s, dist, score)
        if must is not None:
            return must if must != "bank" else None
    best = None
    for f in state.food:
        d = dist(f)
        if d is not None:
            v = 3.0 if (not TRIPLE_FROM_SCORE and tracker is not None and tracker.active("triple", now)) else 1.0
            cand = (v / (d + 1.0), f, "food", v, d)
            best = cand if best is None or cand[0] > best[0] else best
    fill = len(state.snake) / float(state.width * state.height)
    budget = ITEMS_V13 and DETOUR_BUDGET
    for cell, kind in items.items():
        if ITEMS_V13:
            v = item_value(kind, len(state.snake), score, tick_s)
            if v is None or (budget and kind in ITEM_DETOUR):
                continue                # budget kinds are decided below
        elif kind not in VALUE:
            continue
        else:
            v = VALUE[kind]
            if kind == "triple":
                v = triple_value(score)
        if kind == "shrink" and fill > 0.3:
            v = 4.0                     # cramped: halving the length is worth a detour
        d = dist(cell)
        if d is None:
            continue
        left = tracker.remaining(cell, now) if tracker is not None else item_lifetime()
        if d * tick_s > left - 0.4:
            continue                    # gone before we get there
        cand = (v / (d + 1.0), cell, kind, v, d)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is not None and best[2] != "food":
        return best[1:]
    if budget:
        pick = _budget_target(state, items, tracker, now, tick_s, dist, score)
        if pick is not None:
            return pick
    return None


def _budget_target(state, items, tracker, now, tick_s, dist, score):
    """Helmet, scissors or lightning whose detour fits its budget: ``(cell, kind, value, moves)`` or None."""
    df = min((d for d in (dist(f) for f in state.food) if d is not None), default=None)
    n = len(state.snake)
    best = None
    kinds = (set(ITEM_DETOUR_V14) | set(POINTS_DETOUR_V14)) if ITEMS_V14 else set(ITEM_DETOUR)
    for cell, kind in items.items():
        if kind not in kinds or item_value(kind, n, score, tick_s) is None:
            continue
        d = dist(cell)
        if d is None:
            continue
        left = tracker.remaining(cell, now) if tracker is not None else item_lifetime()
        if d * tick_s > left - 0.4:
            continue
        if df is None or not state.food:
            detour = 0
        else:
            sd = static_dist(state, cell)
            back = min((sd[f] for f in state.food if f in sd), default=None)
            if back is None:
                continue
            detour = d + back - df
        if detour > detour_budget(kind, n):
            continue
        cand = (detour, d, cell, kind)
        if best is None or cand < best:
            best = cand
    if best is None:
        return None
    _detour, d, cell, kind = best
    return (cell, kind, item_value(kind, n, score, tick_s), d)


def triple_target(state: GameState, items: dict, tracker: Optional[ItemTracker], now: float, tick_s: float,
                  dist, score=None):
    """The nearest triple reachable before it expires: ``(cell, "triple", value, moves)``; ``"bank"`` when the
    food lies on the way (at most BANK_DETOUR extra moves) and the triple stays reachable after eating it;
    None when no triple is reachable in time."""
    margin = TRIPLE_MARGIN_V14_S if TRIPLE_V14 else TRIPLE_MARGIN_S
    best = None
    for cell, kind in items.items():
        if kind != "triple":
            continue
        d = dist(cell)
        if d is None:
            continue
        left = tracker.remaining(cell, now) if tracker is not None else item_lifetime()
        if d * tick_s > left - margin:
            continue
        if best is None or d < best[1]:
            best = (cell, d, left)
    if best is None:
        return None
    cell, d, left = best
    if TRIPLE_BANK_FOOD:
        extra = 0 if TRIPLE_V14 else BANK_DETOUR
        for f in state.food:
            df = dist(f)
            if df is None or df == 0:
                continue
            via = df + abs(f[0] - cell[0]) + abs(f[1] - cell[1])
            if via <= d + extra and (via + 1) * tick_s <= left - margin:
                return "bank"
    return (cell, "triple", triple_value(score), d)


def plan_with_items(fp, state: GameState, items: dict, tracker, now: float, tick_s: float, score=None):
    """The controller's item rule without the controller (offline grading): the best target by points per
    move, planned as the only target when the planner finds a tail-safe path to it, else the plain plan."""
    from collections import deque
    items = planning_items(state, items, tracker, now)
    st = planning_state(state, items, tracker, now, tick_s=tick_s)
    blocked = set(st.obstacles) | set(st.snake[:-1])
    dist = {st.snake[0]: 0}
    q = deque([st.snake[0]])
    while q:
        c = q.popleft()
        for d in Direction:
            n = st.neighbor(c, d)
            if n is None or n in dist or n in blocked:
                continue
            dist[n] = dist[c] + 1
            q.append(n)
    tgt = choose_target(st, items, tracker, now, tick_s, dist.get, score=score)
    if tgt is not None:
        choose_item = getattr(fp, "choose_item", None)
        if choose_item is not None:
            must = (tgt[1] == "triple" and TRIPLE_V14 and TRIPLE_MUST_TAKE) or (
                ITEMS_V14 and ITEM_TIERS and TIERS.get(tgt[1]) == 1)
            plan = choose_item(st, tgt[0], must=True) if must else choose_item(st, tgt[0])
            if plan.direction is not None and getattr(fp, "last_mode", None) in ("food", "ham", "ham_shortcut"):
                return plan
    return fp.choose(st)


# --------------------------------------------------------------------------- helmet from the board border

BORDER_STRIDE = 4             # live frames are sampled like the recorder's shots (every 4th pixel)
BORDER_PX = 2                 # outer ring of the sampled frame
BORDER_NORMAL_G = 125         # normal border: green-grey, mean ~(121, 149, 134), saturation ~45
BORDER_NORMAL_SAT = 25
BORDER_ENDING_G = (84.0, 96.0)    # helmet border phases (16 live helmets): grey G~103 sat~6 at the start,
BORDER_ENDING_SAT = 18.0          # dark G~78 sat~13, then G~89 sat~26 (alternating, then steady) for the
                                  # last 1.0-4.9 s


def border_colour(frame, stride: int = BORDER_STRIDE):
    """Mean colour and saturation of the outer ring of the captured board frame, or None."""
    try:
        a = np.asarray(frame)[::stride, ::stride, :3].astype(np.int16)
        if a.ndim != 3 or a.shape[0] < 3 * BORDER_PX or a.shape[1] < 3 * BORDER_PX:
            return None
        k = BORDER_PX
        ring = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3),
                               a[:, -k:].reshape(-1, 3)])
        mean = ring.mean(0)
        sat = float((ring.max(1) - ring.min(1)).mean())
        return (float(mean[0]), float(mean[1]), float(mean[2])), sat
    except Exception:
        return None


def border_phase(colour) -> Optional[str]:
    """"normal", "active" (helmet on), "ending" (helmet about to end) or None if unknown."""
    if colour is None:
        return None
    (_r, g, _b), sat = colour
    if g >= BORDER_NORMAL_G and sat >= BORDER_NORMAL_SAT:
        return "normal"
    if BORDER_ENDING_G[0] <= g <= BORDER_ENDING_G[1] and sat >= BORDER_ENDING_SAT:
        return "ending"
    return "active"


def border_active(colour) -> Optional[bool]:
    ph = border_phase(colour)
    return None if ph is None else ph != "normal"


@dataclass
class ShieldBorder:
    """Helmet state from the border colour: a real start, the ending phase and the end.

    The ending phase shows either as the G~89 shade or as the border blinking back to normal; the helmet is
    over once the border stays normal for ``END_HOLD_S``."""

    END_HOLD_S = 0.7
    active: bool = False
    since: Optional[float] = None
    ending: bool = False
    ending_since: Optional[float] = None
    normal_since: Optional[float] = None
    seen: bool = False                 # a border reading worked at least once
    runs: list = field(default_factory=list)   # (start, ending_since, end) of finished runs

    def update(self, frame, now: float, stride: int = BORDER_STRIDE) -> Optional[str]:
        ph = border_phase(border_colour(frame, stride))
        if ph is None:
            return None
        self.seen = True
        if ph != "normal":
            self.normal_since = None
            if not self.active:
                self.active, self.since, self.ending, self.ending_since = True, now, False, None
            if ph == "ending":
                self._end_phase(now)
        elif self.active:
            if self.normal_since is None:
                self.normal_since = now
                self._end_phase(now)            # a blink back to normal
            elif now - self.normal_since >= self.END_HOLD_S:
                self.runs.append((self.since, self.ending_since, self.normal_since))
                self.active, self.since, self.ending, self.ending_since = False, None, False, None
                self.normal_since = None
        return ph

    def _end_phase(self, now: float) -> None:
        if not self.ending:
            self.ending, self.ending_since = True, now

    def wrap_ok(self) -> bool:
        """Walls wrap: the helmet is on and its ending phase has not started (it starts >= 1 s before the end)."""
        return self.active and not self.ending
