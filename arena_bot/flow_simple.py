"""Snake v19: the simple planner.

One rule set, nothing else:

* Targets on the screen: every powerup (helmet = ``shield``, scissors = ``shrink``, ``extra10``, ``extra50``,
  ``triple``, lightning = ``speed``), then the food. The lightning is a normal powerup in every level (v19.4,
  L5_LIGHTNING_V194; before: an obstacle cell in level 5). ``freeze`` and ``unknown`` sprites are obstacles.
* Route: the shortest route that collects them all, powerups first (the shortest order through them), then the
  food. Every leg is a time-aware BFS: a body cell is free once the tail has left it (tail solid: one tick of
  margin) by the time the head gets there; growth from eating is simulated.
* Equal-length tie-breaks, in order: turns spaced at least 2 cells apart (a turn on the cell right after another
  turn would need a second key while the first is unconfirmed, so it is not a legal move here at all); fewer turns;
  not eating the food before a powerup; last, turns where a landing one cell late is not fatal (LATE_TOLERANT_TIE).
  A longer path is never chosen for a tie-break.
* Tail safety, the only reason to deviate: the snake is simulated along the whole plan; the plan is safe when,
  after the last pickup, the head can still reach a cell the tail frees, or a free region at least as large as
  the snake. Otherwise the next-shortest safe plan (fewer targets, or another first move). If no plan is safe:
  the move that keeps the tail reachable with the most room.

Pure functions on tuples: no controller, timing or vision state. Directions are 'u' 'r' 'd' 'l'.
"""
from __future__ import annotations

import collections
import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

Cell = Tuple[int, int]

DIRS = {"u": (0, -1), "r": (1, 0), "d": (0, 1), "l": (-1, 0)}
OPP = {"u": "d", "d": "u", "l": "r", "r": "l"}
ORDER = ("u", "r", "d", "l")

POWERUP_KINDS = frozenset({"shield", "shrink", "extra10", "extra50", "triple", "speed"})
OBSTACLE_KINDS = frozenset({"freeze", "unknown", "barrier"})
NO_GROWTH = frozenset({"shrink", "freeze"})
LIGHTNING_OBSTACLE_LEVEL = 5    # user rule (2026-12-13): avoid the lightning only in level 5 (superseded, see below)
# v19.4, user rule 2026-12-14: take the lightning in level 5 too. An uncollected lightning keeps reappearing as THE
# powerup and blocks other spawns (triples included); taking it lets them spawn. Off = the 2026-12-13 rule.
L5_LIGHTNING_V194 = True
MIN_TURN_GAP = 2                # moves between two turns (1 = back-to-back, needs two keys in flight)
LIFE_MARGIN_S = 0.3             # a powerup reached later than its remaining life minus this is skipped
MAX_POWERUPS = 3                # order search limit (the game shows at most 1-2 at once)
TAIL_SOLID = 1                  # one tick of margin behind the tail (as planner.TAIL_SOLID / the forecasts)
# Last tie-break (after the user's three, never at the cost of a move or a turn): prefer turns where a landing one
# cell late is not fatal (straight on from the turn cell is free). Live v18.7: 1 in 20 timed turns lands a cell late.
LATE_TOLERANT_TIE = True
# v19.1 (live 20261213T205733 at 111.0 / 136.5 / 223.4 / 563.2, the death): the old "free region >= length" branch of
# the end check flooded the board with no move rules, so it passed 2-wide dead-end corridors and 3-row pockets the
# snake cannot leave without a back-to-back turn. The end check is now: the head reaches its own tail cell (time-aware,
# body simulated with growth, the route's own move rules); the region branch only counts cells reachable under the
# same move rules (no reversal, turns MIN_TURN_GAP apart) and needs a body cell opening into it in time.
STRICT_END_V191 = True
END_REGION_V191 = False         # True: also accept a move-rule region of never-body cells >= the length with an opening
# v19.1 (available, off in the controller: Controller.V19_FAST_GAP): while the tick is shorter than this (lightning in
# levels 2-5) a turn needs FAST_TURN_GAP moves since the last one: the next key waits for the visual acknowledgement of the last (median 164-177 ms live), and a turn 2 cells
# later at a 105-125 ms tick could not be sent in time (live: 9 of 18 such planned turns moved; 52 of 55 kept at
# 130-165 ms ticks).
FAST_TICK_S = 0.130
FAST_TURN_GAP = 3
# v19.1 (live 205733: 111.94/112.17, 137.16/137.39, 224.07/224.37, 565.34/565.67): a turn on the cell right after
# another is executable when going straight there is fatal: the next key goes out on the acknowledgement frame of the
# last, and the server's grace hold at a fatal cell takes it (5 of 5 such live pairs landed on their cell). v19 never
# planned them, so it read 2-wide dead-end corridors (a bar beside a wall) and 3-row pockets as traps it could only
# blunder out of. A free (straight-is-open) turn still needs MIN_TURN_GAP moves.
FORCED_TURN_V191 = False   # v19.1 sim 50 seeds: off 40/50 completed, on 35/50 (a grace-held pair restarts the server tick; the next key is mistimed)
# v19.1: with FORCED_TURN_V191 off, plan once more with forced turns when no safe route exists without them (corridor
# targets, a way out of a pocket). The 50-seed sim: forced turns everywhere 35/50 completed, never 40/50.
FORCED_LAST_RESORT_V191 = True
# v19.1: while the helmet may be on, the wall wraps: straight into it is not fatal, there is no grace hold, so a
# back-to-back turn at a wall is not forced (sim seeds 101/107: such a key landed late and the head wrapped). Set per
# plan call (``plan(soft_walls=...)``).
SOFT_WALLS = False
# v19.2: no meal in the last END_MEAL_W_S of the level clock in levels 1-4.
# A meal on an empty item slot spawns the next card; a card spawned that late is wiped by the level end and still counts
# against the round's caps (a wiped triple = the round's 10th x3 lost). Live v19.1: 7 of 16 completed rounds lost one
# triple that way (mean +2.8 M per completed round if kept). A powerup on the board is still taken (eating it spawns
# nothing); only a route whose food arrival falls inside the window is dropped. With nothing else to do the snake
# keeps the no-target behaviour (straight on while the tail path holds): no circling, no waiting at the food. A food
# reached after the clock ends is a normal target (the level ends before the meal).
# v19.2 (deaths.md class C): among equally short routes, the fewest turns whose landing one cell late or early is
# fatal comes before the fewest turns (v19.1: the last tie-break). Never a longer route.
LATE_FIRST_V192 = False
# v19.2: a triple that only a plan with a forced turn pair reaches is taken with that plan (the last-resort replan of
# FORCED_LAST_RESORT_V191 also runs when the best plan leaves a visible triple out).
TRIPLE_PAIR_V192 = True
LEVEL_END_MEAL_V192 = True
END_MEAL_W_S = 3.5
END_MEAL_AFTER_S = -0.5         # an arrival estimated this far past the clock end may still be inside it (HUD +-1 s)
END_MEAL_LEVELS = (1, 2, 3, 4)
END_MEAL_TICK_S = 0.17          # tick used when the caller gives none
# v19.6s self-trap fix. Live 20261215T173553 (L4, length 35) and
# 20261215T134239 (L3): a route re-entered the tail's wake at the exact tail time; one frame later the snake read one
# cell longer than it was (a tail drawn a tick late, or the food next to the tail read as a body ring), the length
# estimate held the +1 for 3 s, the planned cell became one tick too early, and "most room" turned into a pocket while
# straight on (the true model) was the way out. Three parts:
# * ROUTE_MARGIN: a route leg may enter a cell the body leaves only ROUTE_MARGIN ticks after the exact tail time, so a
#   one-cell length error does not void a route half-way (the route is longer by a move only when it cut the tail's
#   wake to the tick).
# * SAFE_MARGIN: the end check (before every meal and every route) is the tail path with the tail held SAFE_MARGIN
#   ticks longer.
# * survival fallback: with no safe plan, every move is ranked by the tail slack it keeps (the tail path holds with
#   the tail held 0..SLACK_MAX ticks longer: more slack = more room to stall, the snake stretches out instead of
#   chasing its tail to the tick), then, when no move keeps the tail path, by the survival walk (a time-aware longest
#   walk: a body cell is free once the tail has passed it) under the seen length and under the length one shorter (a
#   phantom +1). A move that is safe with the length one shorter beats a move that is doomed at any length.
SELFTRAP_V196 = True
# ROUTE_MARGIN 0 in the shipped v19.6: sim 100 seeds, completion 84/100 with 1 vs 87/100
# with SELFTRAP off; with 0 (seeds 100-149) 45/50 and the same deaths as off. The end check, the survival fallback and the
# forced-pair rank (the live phantom-length traps) stay on. Set 1 to plan every route leg with the extra tick.
ROUTE_MARGIN = 0
SAFE_MARGIN = 1
SLACK_MAX = 2
SURVIVE_NODES = 600             # survival-walk node budget per move and model (600 nodes: about 0.7 ms)
# v19.6: the level-end guard window is 8.0 s (the item take time
# p90 is 4.0 s: the 3.5 s window still let ~0.09 triples per round be drawn too late to take; model: K = 10 in 91 ->
# 100 % of rounds). Only a meal on an EMPTY item slot draws a card: a food whose arrival falls inside the window is
# dropped only when no item is still on the board then (an item the route has not eaten before it, with life left at
# the arrival: a skipped extra10, a snowflake, a powerup left out). Off: v19.5 (3.5 s, every late meal dropped).
END_MEAL_V196 = True
END_MEAL_W_V196_S = 8.0
# v19.6 T10 survive needs a body that can follow its tail: a 1-2 cell snake always "reaches" its tail (the head is on or
# next to it), so the tail check passes every straight move and the snake ran into a dead end (sim seed 109 L5: length
# 1 from the level start, straight along the bottom row into the corner sealed by the bar (20,12); no legal move at
# (20,13)). Below this length the survive mode is off: the snake eats food (worthless after T10 but harmless) and grows.
T10_MIN_LEN_V196 = 8
END_MEAL_SLOT_MARGIN_S = 0.3    # an item whose life ends within this of the meal may be gone by then
# v19.12 END_MEAL_TIGHT_V1912. The
# 8 s guard idled at 184 of 211 live level ends (v19.8/v19.10, 2026-12-17), 6.7 s each on average: about 3 foods
# skipped per level end, a mean 3.5 % of the completed final (2.3 % at the L1 end, where K is ~0.7). What it protects:
# a card the meal draws (P 0.74) must be eaten before the level end wipes it (a wiped triple caps K at 9). The card can
# spawn on any free cell, so the time it needs is the walk from the meal cell to the farthest cell of the board plus
# the bot's excess over the shortest walk: a food is dropped only when its arrival is inside
# min(end_meal_w(), farthest BFS distance x tick + END_MEAL_TIGHT_MARGIN_S). Live take times (2,970 pickups, spawn ->
# eaten): p95 4.24 s, p99 5.28 s; with that window (Manhattan to the farthest corner, +1.5 s) 0.7 % were slower, and the
# window is a median 5.5 s instead of 8.0 s. The controller also drops the level clock once the round's 10 triples are
# spent (RoundScore196.t10()): no triple can be wiped then, and a wiped extra is worth nothing after T10.
END_MEAL_TIGHT_V1912 = True
# v19.13 (guard check): the tight *window* alone. Off -> the 8 s v19.11 guard before T10, while the T10
# part of END_MEAL_TIGHT_V1912 (no guard at all once the round's 10 triples are eaten) stays.
END_MEAL_TIGHT_WINDOW_V1913 = True
END_MEAL_TIGHT_MARGIN_S = 1.5
END_MEAL_TIGHT_MIN_TICK_S = 0.15    # the reach is timed at least at L5's normal tick (a lightning boost may end first)
# Turn pairs: a turn on the cell right after another turn (a 1-wide U-turn
# or a 1-cell step) is a legal route move. The controller sends its key chained (Controller.PAIR_CHAIN_TP): tapped
# 50 ms after the first key, while that key is still in flight; the game client queues it and sends it the moment the
# server confirms the first turn, so the server applies it on the very next tick (v18 live: 1048 of 1054 chained pairs
# turned on consecutive cells). The visual-acknowledgement pipeline could not do this (modelled 74-93 % at normal
# ticks, 14-47 % boosted), which is why v19 required turns 2 apart and drove 2-wide U-turns (live v19.x: 14.7 % of
# targets reached 2+ moves later, 0.44 excess moves per pickup).
# Rules: one pair at a time (after the pair's second turn the next turn needs MIN_TURN_GAP moves again); a pair whose
# copy one cell late (the first key landing a tick late, the second following it) runs into a wall, bar or body is not
# legal unless straight on from the first turn cell is fatal (the server holds the move there, so the first key cannot
# land late); among routes of equal length the fewest pairs win (then the fewest turns, as before). The planning state
# itself never starts a pair: its last turn's key went out unchained (``plan(pair_start=False)``).
# v19.7: NEVER on with Controller.PAIR_CHAIN_TP off (then only 74-93 % of pairs land at normal speed, 14-47 % boosted).
FREE_PAIR_TP = True
PAIR_DOM_TP = True              # leg(): (cell, heading, 2) dominates the same cell and heading with g 1 or 0
# v19.7: the tail searches (tail_path / chase / the move-rule room flood: the end check, SELFTRAP_V196's tail slack and
# survival ranking) keep the v19.6 spaced-turn rules. Pairs only shorten target routes; the safety of a route's end
# state is judged as in v19.6 (with pairs the 134551 self-trap ranking gave straight on, the v19.5 death move, slack 2).
PAIR_TAIL_TP = False
# v19.9 A1 (section 1.2e, 051354: the 10th triple expired while "food alone in 46"
# won): every non-empty powerup order is also a candidate WITHOUT the food after it, not only in the level-end window,
# and among orders of equal length the one with more powerups ranks first (powerups first). An item whose "item then
# food" route fails the tail check stays a target instead of rotting while the snake goes for the food.
ITEM_ALONE_V199 = True
# v19.9 A2: in T10 survive, scissors (a shorter snake) and the helmet (wrap) stay targets when a tail-safe route takes
# them (food and score items stay obstacles: survive draws no cards). SURVIVE_LIGHTNING_V199 adds the lightning (the
# lightning at every level).
SURVIVE_TAKE_V199 = True
SURVIVE_LIGHTNING_V199 = True     # ablation 100-149: 48/50 on and off, same scores -> on (user: lightning at every level)
SURVIVE_KINDS_V199 = frozenset({"triple", "shrink", "shield"})
# v19.9 B5 (060844: T10 tail-follow along the top row into the (20,0) corner during a display stutter): in survive
# with no target, a move keeps >= SURVIVE_CLEAR_V199 free cells straight ahead (no wall / bar / body within that) and
# its head off the board's outer SURVIVE_RING_V199 rings, before "straight on" and the tail slack (never before the
# tail path itself): the snake turns away from a wall two cells early instead of on the last cell.
SURVIVE_MARGIN_V199 = True
SURVIVE_CLEAR_V199 = 2
SURVIVE_RING_V199 = 2
# v19.9 B6 (040556: shield eaten on the route, soft walls on, _pair_ok refused every wall pair, "no route: most room"
# took a 7-cell pocket): under soft walls a pair's late copy is stepped THROUGH the wrap and checked like any other
# cell, instead of the pair being refused.
WRAP_PAIR_V199 = True
# v19.9 B4 (class F: 025547 u (19,1) + l (19,0) at the top wall, 062838 u (17,12) + l (17,11) under its own body): a
# U-turn pair (180 degrees in two cells) is legal only when its copy with K2 LOST (straight on along the first turn
# from the pair's middle cell) has PAIR_UTURN_CLEAR_V199 free cells: a K2 dropped in a server hold then still leaves
# time for the controller's K2 re-send (Controller.PAIR_RESEND_V199).
PAIR_UTURN_V199 = True
PAIR_UTURN_CLEAR_V199 = 2
# v19.9 B4 (sim seeds 118, 135; the PAIR_CONFIRM K2 goes out when K1 shows, so it can land one cell late): a pair is
# legal only if its copy with K2 one tick late (d1 at c1, straight on past c2, then d2) stays free, unless straight on
# past c2 is fatal (the server holds the move there for the key)
PAIR_K2LATE_V199 = True
# v19.9 B7 (sim seeds 102, 108, 144: T10 survive deaths): in the survive fallback a turn whose copy landing one cell
# late (straight on once more, then the turn) is fatal ranks below the moves whose late copy is safe, as long as one
# of those keeps a tail path; straight on being fatal is a server hold (the key cannot land late)
SURVIVE_LATE_V199 = True
# v19.9 (planner time): _route's memo also answers an order that is itself a stored prefix (ITEM_ALONE_V199's powerups-
# only orders are the prefixes of their 'then food' orders): the same plans, without searching the last leg again
# (worst-case test plan 87 -> see the report)
ROUTE_MEMO_FULL_V199 = True
# v19.10. The PLAY_ON-only sim deaths were
# keys landing a cell late or early while boosted (turns beside a bar, wall or the body; turn pairs under boost) and
# long snakes (40-68) left without a safe route after a pickup.
# BOOST_STRICT_V1910: while the lightning is on (plan(boost=True)) and on the legs after a lightning pickup in the
# order, a leg first searches with no landing-intolerant turn (one cell late or early fatal) and no turn pair; the
# normal leg only when that strict leg has no path.
BOOST_STRICT_V1910 = False
# BOOST_FB_LATE_V1910: the fallback ranks the late-safe moves first (v19.9 B7) while boosted, not only in survive.
BOOST_FB_LATE_V1910 = False
# LONG_MARGIN_V1910: in a careful plan (CAREFUL_V1910), a route's end check (is_safe) keeps this many more ticks of
# tail slack once the snake is at least LONG_LEN_V1910 long (0 = off).
LONG_MARGIN_V1910 = 1
# LATE_TIE_FIX_V1910 (careful plans only): the route tie-break's late check (LATE_TOLERANT_TIE) counts a turn whose
# late copy is fatal (straight on free, the turn from there fatal) instead of a turn before a blocked cell (the hold).
LATE_TIE_FIX_V1910 = False
# STRICT_RETRY_V1910: a plan whose strict legs give no safe route is made again with the normal legs.
STRICT_RETRY_V1910 = True
# CAREFUL_MARGIN_V1910: a careful plan's fallback uses the survive ranking (v19.9 B5 clear ahead / off the edge).
CAREFUL_MARGIN_V1910 = False
# CAREFUL_STRICT_V1910 / CAREFUL_LATE_V1910: a careful plan uses the strict legs / the late-safe fallback ranking.
CAREFUL_STRICT_V1910 = False       # sim seeds 101/105 (E3): plans flip between strict and normal paths -> deaths
CAREFUL_LATE_V1910 = False        # sim seed 136 no-freeze (E6, E7 cap30): lost with it, kept by D1
# CAREFUL_NOPAIR_V1910: a careful plan has no free turn pair (FREE_PAIR_TP off for it; the forced-pair last resort
# stays).
CAREFUL_NOPAIR_V1910 = False
LONG_LEN_V1910 = 25
# CAREFUL_V1910 (plan(careful=True): Controller.CAREFUL_T10_V1910, after the round's 10th triple with PLAY_ON, where a
# point is worth 1/59049 and only finishing counts): the strict legs everywhere (as boosted) and the survive
# fallback ranking (v19.9 B5/B7 margin: late-safe, clear ahead, off the edge); targets are unchanged.
# v19.13 PLAY-ON (plan(playon=True): after the round's 10th triple, collecting as before T10; Script mode
# DirectFlowController.T10_PLAY_ON, vision Controller.PLAY_ON_V199 with PLAYON_SAFE_V1913). A post-T10 point is worth
# 1/59049 of a pre-triple one, so these plans only have to look like normal play and keep the round alive:
# PO_STRICT_V1913: every leg first searches with no turn whose landing one cell LATE is fatal (no server hold there)
#   and no turn pair; "both" also refuses one cell EARLY (the vision key timing); "" off. With no strict route the
#   plan is made again with the normal legs (STRICT_RETRY_V1910). Script mode presses a key after the tick it acts
#   after: it lands on time or late, never early.
PO_STRICT_V1913 = "late"
# PO_SLACK_V1913: the route's end check keeps this many ticks of tail slack after the last pickup (normal: SAFE_MARGIN)
PO_SLACK_V1913 = 2
# PO_FB_LATE_V1913: the fallback ranks the moves whose one-cell-late copy is safe first (v19.9 B7)
PO_FB_LATE_V1913 = True
# PO_APPROACH_V1913: with a target on the board but no safe route to it, the fallback moves toward the target among
#   the moves that keep the tail path (with SAFE_MARGIN slack), instead of the most tail slack (the tail loops)
PO_APPROACH_V1913 = True
_PLAYON = False                     # set by plan(playon=...)
_STRICT_KIND = "both"               # "late" while a play-on plan uses PO_STRICT_V1913 = "late" (or plan(late_safe))
LATE_SAFE_V1913 = True              # plan(late_safe=True) is honoured (off: ignored)
# v19.13 (Script mode, before the round's first triple; DirectFlowController.FREEZE_TAKE_V1913): plan(take_freeze=True)
# makes the snowflake a target instead of an obstacle when its 5 s freeze costs less clock than leaving it blocks the
# item slot (items spawn only on an empty board). Only as the last target of an order, and only when the snake can go
# straight on once after the pickup and still reach its tail (it resumes straight: no key is pressed while frozen).
_TAKE_FREEZE = False                # set by plan(take_freeze=...)
# v19.13 FOOD_FIRST_V1913 (the caller passes plan(food_first=True)
# before the round's first triple): with an item on the board, the order "food, then the item" is also planned and
# kept only when the walk through the food reaches the item in at most FOOD_FIRST_EXTRA more moves than the walk
# straight to it. Such an order is shorter than "item, then food", so it wins. The meal draws no card (the item is
# up): +1 point now. Live: 15 % of pre-T1 cards have the food on a shortest path, the bot ate it first in 33 % of them.
FOOD_FIRST_V1913 = True
FOOD_FIRST_EXTRA = 0
_FOOD_FIRST = False                 # set by plan(food_first=...)
_BOOST = False                      # set by plan(boost=...) for the duration of one plan call
_CAREFUL = False                    # set by plan(careful=...)
_STRICT_LEGS = False                # the strict legs are on for this plan pass (plan: off again when no safe route)


def _survive_kinds() -> frozenset:
    """v19.9 A2: the item kinds that stay targets in T10 survive (v19.6: the triple only)."""
    if not SURVIVE_TAKE_V199:
        return frozenset({"triple"})
    return SURVIVE_KINDS_V199 | ({"speed"} if SURVIVE_LIGHTNING_V199 else frozenset())


def end_meal_w() -> float:
    """The level-end guard window in force (v19.6: 8.0 s; v19.5: END_MEAL_W_S)."""
    return END_MEAL_W_V196_S if END_MEAL_V196 else END_MEAL_W_S


def _wall(board: "Board", c: Cell, d: str) -> bool:
    """The move from ``c`` along ``d`` leaves the board (a wall, not a bar)."""
    dx, dy = DIRS[d]
    x, y = c[0] + dx, c[1] + dy
    return not (0 <= x < board.w and 0 <= y < board.h)


class turn_gap:
    """Context manager: the moves needed between two turns for the planning below (restored on exit)."""

    def __init__(self, n: Optional[int]):
        self.n = n
        self.old = None

    def __enter__(self):
        global MIN_TURN_GAP
        self.old = MIN_TURN_GAP
        if self.n is not None:
            MIN_TURN_GAP = int(self.n)
        return self

    def __exit__(self, *exc):
        global MIN_TURN_GAP
        MIN_TURN_GAP = self.old
        return False


def gap_for_tick(tick_s: Optional[float]) -> int:
    """v19.1: the turn spacing the controller can execute at this tick (one key in flight, visual acknowledgement)."""
    if tick_s is not None and 0 < tick_s < FAST_TICK_S:
        return FAST_TURN_GAP
    return 2


@dataclass
class SimplePlan:
    direction: Optional[str]            # first move from the start cell, None = no legal move
    path: List[Cell] = field(default_factory=list)      # cells after the start cell (whole plan)
    targets: Tuple[Cell, ...] = ()      # pickup cells in order
    kinds: Tuple[str, ...] = ()
    mode: str = "none"                  # "route", "tail", "room", "none"
    reason: str = ""
    turns: int = 0
    safe: bool = False
    ms: float = 0.0
    rank: tuple = ()                    # v19.6s: the fallback's ranking key of the chosen move (forced-pair replan)
    forced_skip: bool = False           # v19.6: a skipped kind (extra10) eaten because no other plan was safe


class Board:
    __slots__ = ("w", "h", "wrap", "blocked")

    def __init__(self, w: int, h: int, blocked: Iterable[Cell] = (), wrap: bool = False):
        self.w, self.h, self.wrap = int(w), int(h), bool(wrap)
        self.blocked = frozenset(blocked)

    def step(self, c: Cell, d: str) -> Optional[Cell]:
        dx, dy = DIRS[d]
        x, y = c[0] + dx, c[1] + dy
        if self.wrap:
            x, y = x % self.w, y % self.h
        elif not (0 <= x < self.w and 0 <= y < self.h):
            return None
        if (x, y) in self.blocked:
            return None
        return (x, y)


def _free_step(body: Tuple[Cell, ...], grow: int) -> Dict[Cell, int]:
    """cell -> first step the head may enter it (body index i frees after len - i tail moves; the tail waits
    ``grow`` steps first; TAIL_SOLID adds one tick of margin)."""
    n = len(body)
    out = {}
    for i, c in enumerate(body):
        s = n - i + grow + TAIL_SOLID
        if out.get(c, -1) < s:
            out[c] = s
    return out


def _gap_after(gap: int, prev: Optional[str], d: str) -> int:
    """Moves since the last turn after the move ``d``. FREE_PAIR_TP: 0 marks the cell after a pair's second turn (one
    move since that turn, and no second pair: the next turn needs MIN_TURN_GAP moves)."""
    if prev is None or d != prev:
        if FREE_PAIR_TP and gap <= 1 and prev is not None and MIN_TURN_GAP > 1:
            return 0
        return 1
    return min(max(gap, 1) + 1, MIN_TURN_GAP)


def _pair_ok(board: Board, free: Dict[Cell, int], c1: Cell, h0: Optional[str], d1: str, d2: str, s: int,
             hit=None, trail_hit=None) -> bool:
    """FREE_PAIR_TP: the pair 'd1 at c1, d2 on the next cell' (c1 entered heading h0 after s - 2 moves) is legal: its
    copy one cell late (straight on from c1, then d1, then d2: the first key landing a tick late, the chained second
    key one tick after it) stays free, or straight on from c1 is fatal (the server holds the move there, so the first
    key cannot land late; not a wall while the helmet may be on: SOFT_WALLS). ``hit``: the search state at c1, whose
    own trail (``trail_hit(cell, hit)``) also blocks."""
    if h0 is None:
        return True
    if PAIR_UTURN_V199 and d2 == OPP[h0]:
        ust = (lambda c, d: _wrap_step(board, c, d)) if SOFT_WALLS else board.step    # the helmet wraps
        x = ust(c1, d1)
        for k in range(PAIR_UTURN_CLEAR_V199):
            x = ust(x, d1) if x is not None else None
            if x is None or free.get(x, 0) > s + k or (hit is not None and trail_hit(x, hit)):
                return False        # v19.9 B4: K2 lost -> a fatal cell within PAIR_UTURN_CLEAR_V199 of the pair
    if PAIR_K2LATE_V199:
        kst = (lambda c, d: _wrap_step(board, c, d)) if SOFT_WALLS else board.step
        c2 = kst(c1, d1)
        p2 = kst(c2, d1) if c2 is not None else None
        if p2 is not None and free.get(p2, 0) <= s and not (hit is not None and trail_hit(p2, hit)):
            q2 = kst(p2, d2)
            if q2 is None or free.get(q2, 0) > s + 1 or (hit is not None and trail_hit(q2, hit)):
                return False        # v19.9 B4: K2 one tick late turns into a wall, bar or body cell
    wp = WRAP_PAIR_V199 and SOFT_WALLS
    stp = (lambda c, d: _wrap_step(board, c, d)) if wp else board.step
    l0 = board.step(c1, h0)
    if l0 is None:
        if not (SOFT_WALLS and _wall(board, c1, h0)):
            return True
        if not wp:
            return False
        l0 = _wrap_step(board, c1, h0)  # v19.9 B6: the late copy goes through the wrap
        if l0 is None:
            return False                # a bar on the far side: no hold there either (the helmet wraps)
    if free.get(l0, 0) > s - 1 or (hit is not None and trail_hit(l0, hit)):
        return not wp or board.step(c1, h0) is not None     # straight on is fatal: the first key cannot land late
    l1 = stp(l0, d1)
    if l1 is None or free.get(l1, 0) > s or (hit is not None and trail_hit(l1, hit)):
        return False
    l2 = stp(l1, d2)
    if l2 is not None and l2 == board.step(c1, d1):
        return True                 # a U-turn's copy re-enters the pair's own middle cell (unvisited in the copy)
    return not (l2 is None or free.get(l2, 0) > s + 1 or (hit is not None and trail_hit(l2, hit)))


def _wrap_step(board: "Board", c: Cell, d: str) -> Optional[Cell]:
    """v19.9 B6: one step that wraps at the board edge (the helmet), None on a blocked cell."""
    dx, dy = DIRS[d]
    x, y = (c[0] + dx) % board.w, (c[1] + dy) % board.h
    if (x, y) in board.blocked:
        return None
    return (x, y)


def leg(board: Board, body: Tuple[Cell, ...], grow: int, heading: Optional[str], gap: int, goal: Cell,
        avoid: FrozenSet[Cell] = frozenset(), first: Optional[str] = None, max_steps: Optional[int] = None,
        prev_cell: Optional[Cell] = None, pairs: bool = True, strict: bool = False):
    """Shortest legal path from the head to ``goal`` (time-aware body, no reversal, no turn closer than
    MIN_TURN_GAP moves after the previous one). Ties: fewer turns, then fewer ``avoid`` cells on the way, then
    fewer turns where a landing one cell late or early is fatal (LATE_TOLERANT_TIE). ``prev_cell``: the cell
    before the head (the neck), for the early check of a turn at the head.
    ``first`` forces the first move. ``goal`` may be a set of cells (v19.1: the tail chase). Returns (moves, cells,
    turns) or None. v19.7 ``pairs``: False keeps the v19.6 move rules (no free turn pair) whatever FREE_PAIR_TP is:
    the tail searches (tail_path, chase: the end check, the tail slack, the fallback) are not made more permissive by
    turn pairs (PAIR_TAIL_TP)."""
    free_pair = FREE_PAIR_TP and pairs
    tie_fix = LATE_TIE_FIX_V1910 and _CAREFUL      # v19.10: careful plans only (pre-T10 play unchanged)
    head = body[0]
    goals = goal if isinstance(goal, (set, frozenset)) else None
    if goals is None and head == goal:
        return [], [], 0
    free = _free_step(body, grow)
    limit = max_steps or board.w * board.h * 2
    trail = len(body) + grow + TAIL_SOLID
    start = (head, heading, gap)
    seen = {start}
    parent = {}
    frontier = {start: (0, 0, 0)}
    W = board.w
    masks = {start: 1 << (head[1] * W + head[0])}     # v19.1: the cells of each state's path (bit y*w+x), so the
    s = 0                                              # own-trail check is one AND while the path is shorter than it

    def trail_hit(c, st_):
        if s < trail:
            return (masks[st_] >> (c[1] * W + c[0])) & 1
        return _on_trail(c, st_, start, parent, s, trail)

    raw = {start: (0, 0, 0, 0)}                        # (pairs, turns, avoid hits, landing-intolerant turns)
    fp = free_pair and MIN_TURN_GAP > 1
    simple_key = free_pair and not LATE_FIRST_V192
    dom = PAIR_DOM_TP and free_pair and MIN_TURN_GAP == 2 and goals is None     # (cell, heading, 2) dominates g 1 and 0
    start_prev = None                                  # free_pair: (cell, heading) before the head, from the body
    if free_pair and gap == 1 and len(body) >= 2:
        h0 = None
        if len(body) >= 3:
            dx, dy = body[1][0] - body[2][0], body[1][1] - body[2][1]
            h0 = next((k for k, v in DIRS.items() if v == (dx, dy)), None)
        start_prev = (body[1], h0)
    while frontier and s < limit:
        s += 1
        nxt = {}
        for st in frontier:
            pr, tu, av, wl = raw[st]
            c, hd, g = st
            for d in ORDER:
                if hd is not None and d == OPP[hd]:
                    continue
                if s == 1 and first is not None and d != first:
                    continue
                turn = hd is not None and d != hd
                pair = False
                if turn and g < MIN_TURN_GAP:
                    if free_pair and g == 1:
                        pair = True             # a turn pair: checked below (_pair_ok), once the move itself is legal
                    else:
                        if not FORCED_TURN_V191:
                            continue
                        sc = board.step(c, hd)          # v19.1: a back-to-back turn only where straight on is fatal
                        if sc is None:
                            if SOFT_WALLS and _wall(board, c, hd):
                                continue
                        elif not (free.get(sc, 0) > s or (s >= 4 and trail_hit(sc, st))):
                            continue
                        pair = free_pair
                nc = board.step(c, d)
                if nc is None or free.get(nc, 0) > s:
                    continue
                if turn:                                    # _gap_after, inline
                    g2 = 0 if (fp and g <= 1) else 1
                elif hd is None:
                    g2 = 1
                else:
                    g2 = g + 1 if g >= 1 else 2
                    if g2 > MIN_TURN_GAP:
                        g2 = MIN_TURN_GAP
                ns = (nc, d, g2)
                if ns in seen:
                    continue
                if dom and ns[2] < 2 and ((nc, d, 2) in seen or (ns[2] == 0 and (nc, d, 1) in seen)):
                    continue                # free_pair: an earlier visit with more turn freedom (as ``seen``)
                if s >= 4 and trail_hit(nc, st):
                    continue                                # the head's own new body (it stays for len steps)
                if pair and g == 1:
                    # free_pair: the pair's copy one cell late must stay free (or straight on is fatal: the hold)
                    pst = parent.get(st) if st != start else start_prev
                    if pst is None or not _pair_ok(board, free, pst[0], pst[1], hd, d, s,
                                                   hit=pst if (s >= 4 and st != start) else None, trail_hit=trail_hit):
                        continue
                if strict and pair:
                    continue                    # v19.10 BOOST_STRICT: no turn pair while boosted
                wt = 0
                if turn and (LATE_TOLERANT_TIE or strict):
                    sc = board.step(c, hd)                  # one cell late: straight on, then the turn
                    hold = sc is None or free.get(sc, 0) > s
                    lt = False
                    if strict or tie_fix:
                        # v19.10: one cell late is fatal when straight on is free (no server hold) and the turn
                        # from there is fatal (a wall ahead holds unless the helmet may be on)
                        if not hold and not (s >= 4 and trail_hit(sc, st)):
                            lc = board.step(sc, d)
                            lt = lc is None or free.get(lc, 0) > s + 1 or (s >= 3 and trail_hit(lc, st))
                        elif sc is None and SOFT_WALLS and _wall(board, c, hd):
                            lt = True
                    et = False
                    pc = parent.get(st, (None,))[0] if st != start else prev_cell
                    if pc is not None:                      # one cell early: the turn from the cell before
                        ec = board.step(pc, d)
                        ec2 = board.step(ec, d) if ec is not None else None
                        et = ec is None or free.get(ec, 0) > s - 1 or ec2 is None or free.get(ec2, 0) > s
                    wt = (1 if (lt if tie_fix else hold) else 0) + (1 if et else 0)
                    if strict and (lt or (et and _STRICT_KIND != "late")):
                        continue                # v19.10 BOOST_STRICT: a turn that must land on its tick (v19.13
                                                # PO_STRICT "late": only a fatal late copy counts)
                cnt = (pr + 1 if pair else pr, tu + 1 if turn else tu, av + 1 if (nc in avoid and nc != goal) else av,
                       wl + wt)
                if goals is not None:
                    cost = (0, 0, 0)            # the chase: the step count alone
                elif simple_key:
                    cost = cnt                  # free_pair: equal length: the fewest turn pairs, then as before
                else:
                    cost = (cnt[3], cnt[1], cnt[2]) if LATE_FIRST_V192 else cnt[1:]     # v19.2: tolerant turns first
                    if free_pair:
                        cost = (cnt[0],) + cost
                old = nxt.get(ns)
                if old is None or cost < old:
                    nxt[ns] = cost
                    raw[ns] = cnt
                    parent[ns] = st
                    masks[ns] = masks[st] | (1 << (nc[1] * W + nc[0]))
        if dom:
            # same step: a state with fewer moves since its turn is dropped when the one with more freedom (same cell
            # and heading) is not worse in the tie-breaks
            for ns in [x for x in nxt if x[2] < 2]:
                for g2 in (2, 1):
                    if g2 > ns[2]:
                        o = nxt.get((ns[0], ns[1], g2))
                        if o is not None and o <= nxt[ns]:
                            del nxt[ns]
                            break
        if not nxt:
            return None
        best = None
        for ns, cost in nxt.items():
            if (ns[0] in goals if goals is not None else ns[0] == goal) and (best is None or cost < nxt[best]):
                best = ns
        if best is not None:
            moves, cells = [], []
            cur = best
            while cur != start:
                moves.append(cur[1])
                cells.append(cur[0])
                cur = parent[cur]
            moves.reverse()
            cells.reverse()
            return moves, cells, raw[best][1]
        seen.update(nxt)
        frontier = nxt
    return None


def _on_trail(nc, st, start, parent, s, trail):
    """``nc`` is a cell the head itself entered on this path fewer than ``trail`` steps before step ``s``."""
    cur, k = st, s - 1
    while k >= 0 and s - k < trail:
        if cur[0] == nc:
            return True
        if cur == start:
            return False
        cur = parent[cur]
        k -= 1
    return False


def simulate(board: Board, body: Tuple[Cell, ...], grow: int, moves: List[str], edibles: Dict[Cell, str]):
    """Exact walk with growth. Returns (body, grow, eaten [(step, cell, kind)]) or None on a collision."""
    body = tuple(body)
    eaten = []
    left = dict(edibles)
    for k, d in enumerate(moves):
        h = board.step(body[0], d)
        if h is None:
            return None
        kind = left.pop(h, None)
        if kind is not None:
            eaten.append((k + 1, h, kind))
            if kind not in NO_GROWTH:
                grow += 1
        if grow > 0:
            keep, grow = body, grow - 1
        else:
            keep = body[:-1]
        if h in keep or (TAIL_SOLID and h == body[-1]):
            return None
        body = (h,) + keep
    return body, grow, eaten


def room(board: Board, body: Tuple[Cell, ...], grow: int, heading: Optional[str] = None, gap: int = MIN_TURN_GAP):
    """Time-aware flood fill from the head. Returns (tail_ok, region, tail_steps, hug):
    ``tail_ok``: a cell the tail frees is reached directly, or a body cell next to the reached region frees within
    as many steps as the region has cells (the snake can wander there until the opening);
    ``region``: reachable cells; ``tail_steps``: steps to the first directly reached freed cell (None if none).
    v19.1 (STRICT_END_V191): the flood follows the route's move rules (no reversal, turns MIN_TURN_GAP apart), so a
    dead-end corridor or pocket the snake cannot turn in is not counted as room."""
    if STRICT_END_V191 and heading is not None:
        return _room_moves(board, body, grow, heading, gap)
    free = _free_step(body, grow)
    head = body[0]
    if heading is not None and gap < MIN_TURN_GAP:
        # right after a turn the next move must be straight (a second turn needs a second key in flight)
        sc = board.step(head, heading)
        if sc is None or free.get(sc, 0) > 1:
            return False, 0, None
    seen = {head}
    frontier = [head]
    s = 0
    tail_steps = None
    opening = None
    while frontier:
        s += 1
        nxt = []
        for c in frontier:
            for d in ORDER:
                nc = board.step(c, d)
                if nc is None or nc in seen:
                    continue
                fs = free.get(nc, 0)
                if fs > s:
                    if opening is None or fs < opening:
                        opening = fs
                    continue
                if fs and tail_steps is None:
                    tail_steps = s
                seen.add(nc)
                nxt.append(nc)
        frontier = nxt
    region = len(seen) - 1
    tail_ok = tail_steps is not None or (opening is not None and opening <= region)
    return tail_ok, region, tail_steps


def _room_moves(board: Board, body, grow, heading, gap):
    """``room`` over (cell, heading, moves since the last turn) states: only cells the snake can really drive to, and
    only cells that were never body (a freed body cell is the tail opening, not room: the v19 flood counted the whole
    board behind an opening the snake could not wait for)."""
    free = _free_step(body, grow)
    head = body[0]
    start = (head, heading, min(gap, MIN_TURN_GAP))
    seen = {start}
    cells = {head}
    frontier = [start]
    s = 0
    tail_steps = None
    opening = None
    while frontier:
        s += 1
        nxt = []
        for c, hd, g in frontier:
            for d in ORDER:
                if d == OPP[hd]:
                    continue
                if d != hd and g < MIN_TURN_GAP and not (FREE_PAIR_TP and PAIR_TAIL_TP and g == 1):   # a turn pair
                    sc = board.step(c, hd)          # v19.1: back-to-back only where straight on is fatal
                    if not FORCED_TURN_V191 or not ((sc is None and not (SOFT_WALLS and _wall(board, c, hd)))
                                                    or (sc is not None and free.get(sc, 0) > s)):
                        continue
                nc = board.step(c, d)
                if nc is None:
                    continue
                fs = free.get(nc, 0)
                if fs > s:
                    if opening is None or fs < opening:
                        opening = fs
                    continue
                if fs:
                    # a body cell already freed: the tail is followed from here; what lies beyond is not room yet
                    if tail_steps is None:
                        tail_steps = s
                    continue
                ns = (nc, d, _gap_after(g, hd, d))
                if ns in seen:
                    continue
                seen.add(ns)
                cells.add(nc)
                nxt.append(ns)
        frontier = nxt
    region = len(cells) - 1
    tail_ok = tail_steps is not None or (opening is not None and opening <= region)
    return tail_ok, region, tail_steps


def _region_ok(body, grow, region, tail_steps, opening_ok) -> bool:
    return tail_steps is not None or (region >= len(body) + grow and opening_ok)


def is_safe(board: Board, body: Tuple[Cell, ...], grow: int, heading: Optional[str] = None,
            gap: int = MIN_TURN_GAP) -> bool:
    """After the last pickup: the head can reach its own tail cell (time-aware, with the same move rules as a route:
    no reversal, turns MIN_TURN_GAP apart), or the free region is at least as large as the snake (and the tail opens
    next to it within as many steps as the region has cells)."""
    if tail_path(board, body, grow, heading, gap) is not None:
        return True
    if STRICT_END_V191 and len(body) >= 3 and not END_REGION_V191:
        return False                # v19.1: the head must reach its own tail cell (user standard)
    tail, n, ts = room(board, body, grow, heading, gap)     # v19.1: a move-rule flood (STRICT_END_V191)
    return n >= len(body) + grow and tail


def tail_path(board: Board, body, grow, heading, gap):
    if len(body) < 2:
        return None
    return leg(board, body, grow, heading, gap, body[-1], prev_cell=body[1], pairs=PAIR_TAIL_TP)


def start_gap(body: Tuple[Cell, ...], heading: Optional[str], board: Optional[Board] = None) -> int:
    """Moves since the last turn, from the body geometry (head, neck, the cell before)."""
    if len(body) < 3 or heading is None:
        return MIN_TURN_GAP

    def dir_of(a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        if board is not None and board.wrap:
            if abs(dx) > 1:
                dx = -1 if dx > 0 else 1
            if abs(dy) > 1:
                dy = -1 if dy > 0 else 1
        for k, v in DIRS.items():
            if v == (dx, dy):
                return k
        return None
    d1 = dir_of(body[1], body[0])
    d2 = dir_of(body[2], body[1])
    if d1 is None or d2 is None:
        return MIN_TURN_GAP
    if d1 != heading:
        return MIN_TURN_GAP         # heading already differs (a committed turn): the caller decides
    k = 1                           # v19.1: moves since the last turn, up to MIN_TURN_GAP (3 at fast ticks)
    while k < MIN_TURN_GAP and k + 1 < len(body) and dir_of(body[k + 1], body[k]) == d1:
        k += 1
    if k + 1 >= len(body) and k < MIN_TURN_GAP:
        return MIN_TURN_GAP         # the whole body is straight: no turn on record
    return k


def _route(board, body, grow, heading, gap, order, edibles, food_set, tick_s, life, first=None, memo=None):
    """Chain the legs of ``order``. Returns (moves, cells, turns, final body, grow, avoid hits) or None.
    v19.1 ``memo``: the state after each order prefix, shared by the orders of one plan call (the same legs are not
    searched again: planner time p99 15.6 -> see the report)."""
    moves_all, cells_all, turns_all, hits = [], [], 0, 0
    b, g, hd, gp = body, grow, heading, gap
    left = dict(edibles)
    steps = 0
    k0 = 0
    if memo is not None:
        top = len(order) if ROUTE_MEMO_FULL_V199 else len(order) - 1
        for k in range(top, 0, -1):
            hit = memo.get((first, order[:k]))
            if hit is not None:
                if hit is False:
                    return None
                moves_all, cells_all, turns_all, b, g, hd, gp, left, steps, hits = hit
                moves_all, cells_all, left = list(moves_all), list(cells_all), dict(left)
                k0 = k
                break
    for k, tgt in enumerate(order):
        if k < k0:
            continue
        if tgt not in left:
            continue                # eaten on an earlier leg
        avoid = frozenset(c for c in food_set if c in left and c != tgt)
        r = None
        if _STRICT_LEGS and (_BOOST or any(edibles.get(c) == "speed" for c in order[:k])):
            r = leg(board, b, g + (ROUTE_MARGIN if SELFTRAP_V196 else 0), hd, gp, tgt, avoid=avoid,
                    first=first if k == 0 else None, prev_cell=b[1] if len(b) > 1 else None, strict=True)
        if r is None:
            r = leg(board, b, g + (ROUTE_MARGIN if SELFTRAP_V196 else 0), hd, gp, tgt, avoid=avoid,
                    first=first if k == 0 else None, prev_cell=b[1] if len(b) > 1 else None)
        bad = r is None or not r[0]
        if not bad:
            mv, cl, tu = r
            bad = bool(tick_s and life.get(tgt) is not None and (steps + len(mv)) * tick_s > life[tgt] - LIFE_MARGIN_S)
        sim = None if bad else simulate(board, b, g, mv, left)
        if sim is None:
            if memo is not None:
                memo[(first, order[:k + 1])] = False
            return None
        b, g, eaten = sim
        for _, c, kind in eaten:
            left.pop(c, None)
            if kind == "food" and c != tgt:
                hits += 1
        if tgt in left:
            return None             # not eaten (should not happen)
        for d in mv:
            gp = _gap_after(gp, hd, d)
            hd = d
        moves_all += mv
        cells_all += cl
        turns_all += tu
        steps += len(mv)
        if memo is not None and k < len(order) - 1:
            memo[(first, order[:k + 1])] = (tuple(moves_all), tuple(cells_all), turns_all, b, g, hd, gp, dict(left),
                                            steps, hits)
    return moves_all, cells_all, turns_all, b, g, hits, hd, gp


def plan(width: int, height: int, snake, heading: Optional[str], *, gap: Optional[int] = None,
         obstacles=(), food=(), items: Optional[Dict[Cell, str]] = None, level: Optional[int] = None,
         grow: int = 0, wrap: bool = False, tick_s: Optional[float] = None,
         life: Optional[Dict[Cell, float]] = None, min_gap: Optional[int] = None,
         soft_walls: bool = False, clock_left: Optional[float] = None, skip_kinds=(),
         survive: bool = False, pair_start: bool = False, boost: bool = False,
         careful: bool = False, take_freeze: bool = False, playon: bool = False,
         po_strict: Optional[str] = None, food_first: bool = False, late_safe: bool = False) -> SimplePlan:
    """The v19 decision from the planning state (the cell where a key sent now acts). v19.1 ``min_gap``: the moves
    between two turns (None: the module's MIN_TURN_GAP, as set by ``turn_gap``); ``soft_walls``: the helmet may be on
    (walls wrap: a turn at a wall is not a forced turn).

    v19.6 ``skip_kinds`` (Controller.COMBO50_V196: ``{"extra10"}`` while the x50 combo is open): items of these kinds
    are obstacles (left to expire; they still occupy the item slot). ``survive`` (Controller.T10_SURVIVE_V196, after
    the round's 10th triple): only a triple is a target; food and the other items are obstacles (the snake keeps its
    length and follows its tail). Either way, when that plan is not safe (no tail-safe route or tail path) the plan
    without them is taken if it is safe: eating an extra10 (or food) when it is the only safe option.

    FREE_PAIR_TP ``pair_start``: the head's last turn may be the first of a pair (its key is still to be chained);
    False (the controller): a planning state right after a turn starts no pair."""
    global _BOOST, _CAREFUL, _STRICT_LEGS, _TAKE_FREEZE, _PLAYON, _STRICT_KIND, _FOOD_FIRST
    old_boost, old_careful, old_strict, old_tf = _BOOST, _CAREFUL, _STRICT_LEGS, _TAKE_FREEZE
    old_po, old_kind, old_ff = _PLAYON, _STRICT_KIND, _FOOD_FIRST
    _FOOD_FIRST = bool(food_first and FOOD_FIRST_V1913)
    _TAKE_FREEZE = bool(take_freeze)
    _PLAYON = bool(playon)
    kind = PO_STRICT_V1913 if po_strict is None else po_strict      # v19.13: the caller's (vision: "both")
    po_on = bool(playon and kind)
    # v19.13 ``late_safe`` (DirectFlowController.STALL_LATE_V1913): this decision's key may act one cell late (a
    # catch-up tick right after a server stall): the strict legs refuse a turn whose late copy is fatal, and the
    # fallback ranks late-safe moves first; nothing else of play-on
    ls = bool(late_safe and LATE_SAFE_V1913)
    _BOOST = bool((boost and (BOOST_STRICT_V1910 or BOOST_FB_LATE_V1910)) or careful or po_on or ls)
    _CAREFUL = bool(careful)
    _STRICT_LEGS = bool(BOOST_STRICT_V1910 or (careful and CAREFUL_STRICT_V1910) or po_on or ls)
    _STRICT_KIND = "late" if ((po_on and kind == "late") or ls) and not careful and not BOOST_STRICT_V1910 else "both"
    kw = dict(gap=gap, obstacles=obstacles, food=food, items=items, level=level, grow=grow, wrap=wrap, tick_s=tick_s,
              life=life, min_gap=min_gap, soft_walls=soft_walls, clock_left=clock_left, skip_kinds=skip_kinds,
              survive=survive, pair_start=pair_start)
    nopair = bool(careful and CAREFUL_NOPAIR_V1910 and FREE_PAIR_TP)
    if nopair:
        _set_free_pair(False)       # v19.10: careful plans route with turns MIN_TURN_GAP apart (no free pair)
    try:
        p = _plan_boost(width, height, snake, heading, **kw)
        if _STRICT_LEGS and STRICT_RETRY_V1910 and not (p.mode == "route" and p.safe):
            # v19.10: the strict legs left no safe route (their longer paths end where the tail is out of reach):
            # the plan with the normal legs when it has one (a target dropped for strictness sends the snake into
            # the tail chase, the riskier state: sim seed 105 E3)
            _STRICT_LEGS = False
            p2 = _plan_boost(width, height, snake, heading, **kw)
            if p2.mode == "route" and p2.safe:
                p2.ms = p2.ms + p.ms
                p = p2
        return p
    finally:
        _BOOST, _CAREFUL, _STRICT_LEGS, _TAKE_FREEZE = old_boost, old_careful, old_strict, old_tf
        _PLAYON, _STRICT_KIND, _FOOD_FIRST = old_po, old_kind, old_ff
        if nopair:
            _set_free_pair(True)


def _plan_boost(width, height, snake, heading, *, gap, obstacles, food, items, level, grow, wrap, tick_s, life,
                min_gap, soft_walls, clock_left, skip_kinds, survive, pair_start) -> SimplePlan:
    skip_kinds = frozenset(skip_kinds or ())
    if survive and len(snake) + grow < T10_MIN_LEN_V196:
        survive = False
    p = _plan_wrapped(width, height, snake, heading, gap=gap, obstacles=obstacles, food=food, items=items, level=level,
                      grow=grow, wrap=wrap, tick_s=tick_s, life=life, min_gap=min_gap, soft_walls=soft_walls,
                      clock_left=clock_left, skip_kinds=skip_kinds, survive=survive, pair_start=pair_start)
    has_skip = bool(skip_kinds and any(k in skip_kinds for k in (items or {}).values()))
    if (has_skip or survive) and not (p.safe and p.direction is not None):
        p2 = _plan_wrapped(width, height, snake, heading, gap=gap, obstacles=obstacles, food=food, items=items,
                           level=level, grow=grow, wrap=wrap, tick_s=tick_s, life=life, min_gap=min_gap,
                           soft_walls=soft_walls, clock_left=clock_left, pair_start=pair_start)
        if p2.direction is not None and (p2.safe or p.direction is None):
            ms = p.ms + p2.ms
            p2.reason = p2.reason + (" (v19.6: no safe plan without eating; T10 survive off for this move)" if survive
                                     else " (v19.6: no safe plan leaving the extra10; combo skip off for this move)")
            p2.forced_skip = has_skip and any(k in skip_kinds for k in p2.kinds)
            p = p2
            p.ms = ms
    return p


def _plan_wrapped(width, height, snake, heading, *, gap, obstacles, food, items, level, grow, wrap, tick_s, life,
                  min_gap, soft_walls, clock_left, skip_kinds=frozenset(), survive=False, pair_start=False) -> SimplePlan:
    global SOFT_WALLS, FORCED_TURN_V191
    old_soft, old_forced = SOFT_WALLS, FORCED_TURN_V191
    SOFT_WALLS = bool(soft_walls)
    kw = dict(gap=gap, obstacles=obstacles, food=food, items=items, level=level, grow=grow, wrap=wrap, tick_s=tick_s,
              life=life, clock_left=clock_left, skip_kinds=skip_kinds, survive=survive, pair_start=pair_start)
    try:
        with turn_gap(min_gap):
            p = _plan(width, height, snake, heading, **kw)
            if FREE_PAIR_TP and p.mode != "route" and (food or items) and MIN_TURN_GAP > 1:
                # turnpair: a pair-shortened route can end where the tail is out of reach while the spaced-turn route
                # to the same target was safe (live states: 57 of 30,585 at target adoption): no route with pairs ->
                # the v19.6 decision exactly (spaced turns, then the forced-pair last resort with its rank rule, and
                # the SELFTRAP_V196 survival fallback inside _plan)
                _set_free_pair(False)
                try:
                    p0 = _plan(width, height, snake, heading, **kw)
                    p0.ms = p0.ms + p.ms
                    return _last_resort(p0, width, height, snake, heading, kw, food, items, old_forced)
                finally:
                    _set_free_pair(True)
            return _last_resort(p, width, height, snake, heading, kw, food, items, old_forced)
    finally:
        SOFT_WALLS, FORCED_TURN_V191 = old_soft, old_forced


def _last_resort(p, width, height, snake, heading, kw, food, items, old_forced):
    """v19.1/v19.2 last resort (forced turn pairs) with the v19.6 SELFTRAP rank rule, split out of _plan_wrapped
    unchanged (turnpair)."""
    global FORCED_TURN_V191
    if (FORCED_LAST_RESORT_V191 and not old_forced and p.mode != "route"
            and (food or items or p.mode != "tail") and not p.reason.startswith(("level end", "T10"))):
        # v19.1: no safe route with turns at least 2 apart (a target in a 2-wide corridor, or boxed in):
        # plan again with back-to-back turns where straight on is fatal (the server holds the move there)
        FORCED_TURN_V191 = True
        p2 = _plan(width, height, snake, heading, **kw)
        if p2.mode == "route" or (p.mode != "tail" and not (SELFTRAP_V196 and p.rank and p2.rank
                                                             and p2.rank <= p.rank)):
            p2.reason = p2.reason + " (turn pair)"
            p = p2
    elif (TRIPLE_PAIR_V192 and FORCED_LAST_RESORT_V191 and not old_forced and p.mode == "route"
          and any(k == "triple" and tuple(c) not in p.targets for c, k in (items or {}).items())):
        # v19.2: a triple on the board that no plan with spaced turns reaches (a cell beside a bar: live
        # 20261213T231841 at 231.1, (17,1) above the bar (17..20,2), expired untaken): plan once more with
        # the forced turn pairs, and take that plan only when it collects the triple
        FORCED_TURN_V191 = True
        p2 = _plan(width, height, snake, heading, **kw)
        if p2.mode == "route" and "triple" in p2.kinds:
            p2.reason = p2.reason + " (turn pair)"
            p = p2
    return p


def _set_free_pair(on: bool) -> None:
    global FREE_PAIR_TP
    FREE_PAIR_TP = on


def farthest_cells(board: "Board", src: Cell) -> int:
    """v19.12: the BFS distance from ``src`` to the farthest cell reachable on ``board`` (walls and blocked cells,
    no wrap, the body ignored: it moves). 0 when nothing else is reachable."""
    nb = Board(board.w, board.h, board.blocked, False)
    seen = {src: 0}
    q = collections.deque([src])
    far = 0
    while q:
        c = q.popleft()
        dc = seen[c]
        for d in ORDER:
            n = nb.step(c, d)
            if n is None or n in seen:
                continue
            seen[n] = dc + 1
            far = dc + 1
            q.append(n)
    return far


def end_meal_window(board: "Board", cell: Cell, tick_s: Optional[float], memo: Optional[dict] = None) -> float:
    """v19.12 (END_MEAL_TIGHT_V1912): the level-end guard window for a meal on ``cell``: the walk to the farthest
    cell (where its card may spawn) plus END_MEAL_TIGHT_MARGIN_S, never longer than end_meal_w()."""
    w = end_meal_w()
    if not (END_MEAL_TIGHT_V1912 and END_MEAL_TIGHT_WINDOW_V1913) or board is None:
        return w
    cell = tuple(cell)
    far = memo.get(cell) if memo is not None else None
    if far is None:
        far = farthest_cells(board, cell)
        if memo is not None:
            memo[cell] = far
    tk = max(tick_s or END_MEAL_TICK_S, END_MEAL_TIGHT_MIN_TICK_S)
    return min(w, far * tk + END_MEAL_TIGHT_MARGIN_S)


def _late_meal(od, mv, edibles, clock_left, tick_s, slot=None, life=None, cells=(), board=None, memo=None) -> bool:
    """v19.2 (LEVEL_END_MEAL_V192): the plan's food arrives inside the level's last END_MEAL_W_S (v19.6: end_meal_w()).
    v19.6 (END_MEAL_V196): not when an item is still on the board at the meal (``slot``: cell -> kind of every item;
    one the route eats before the food, or whose ``life`` ends by then, does not count): that meal draws no card.
    v19.12 (END_MEAL_TIGHT_V1912, ``board`` given): the window is end_meal_window() of the food cell."""
    if clock_left is None or not od or edibles.get(od[-1]) != "food":
        return False
    tk = tick_s or END_MEAL_TICK_S
    arr = clock_left - len(mv) * tk
    if not (END_MEAL_AFTER_S < arr <= end_meal_w()):
        return False
    if (END_MEAL_TIGHT_V1912 and END_MEAL_TIGHT_WINDOW_V1913 and board is not None
            and arr > end_meal_window(board, od[-1], tick_s, memo)):
        return False                # v19.12: a card drawn now is still reached before the level ends
    if END_MEAL_V196 and slot:
        t_meal = len(mv) * tk
        gone = set(od[:-1]) | set(cells[:-1])
        for c in slot:
            if c in gone:
                continue
            rem = (life or {}).get(c)
            if rem is None or rem - t_meal > END_MEAL_SLOT_MARGIN_S:
                return False            # an item is still up at the meal: no card is drawn
    return True


def _plan(width, height, snake, heading, *, gap, obstacles, food, items, level, grow, wrap, tick_s, life,
          clock_left=None, skip_kinds=frozenset(), survive=False, pair_start=False):
    t0 = time.perf_counter()
    body = tuple(tuple(c) for c in snake)
    items = dict(items or {})
    life = {tuple(c): v for c, v in (life or {}).items()}
    blocked = set(tuple(c) for c in obstacles)
    powerups = {}
    slot = {}                       # v19.6: every item on the board (a meal while one is up draws no card)
    for c, k in items.items():
        c = tuple(c)
        if k not in ("unknown", "barrier"):
            slot[c] = k
        if k == "freeze" and _TAKE_FREEZE and not survive:
            powerups[c] = k             # v19.13: the snowflake is a target this move (see _TAKE_FREEZE)
        elif k in OBSTACLE_KINDS or (k == "speed" and level == LIGHTNING_OBSTACLE_LEVEL and not L5_LIGHTNING_V194):
            blocked.add(c)
        elif k in skip_kinds or (survive and k not in _survive_kinds()):
            blocked.add(c)          # v19.6: left on the board (combo skip / T10 survive; v19.9 A2: survive_kinds)
        elif k in POWERUP_KINDS:
            powerups[c] = k
    body_set = set(body)
    blocked -= body_set
    foods = [tuple(f) for f in food if tuple(f) not in blocked and tuple(f) not in body_set]
    if survive:
        blocked |= set(foods)       # v19.6 T10: food is no longer a target (nor eaten on the way)
        foods = []
    powerups = {c: k for c, k in powerups.items() if c not in body_set and c not in blocked}
    board = Board(width, height, blocked, wrap)
    if gap is None:
        gap = start_gap(body, heading, board)
    if FREE_PAIR_TP and gap == 1 and not pair_start and MIN_TURN_GAP > 1:
        gap = 0                     # the last turn's key went out unchained: no pair from here
    edibles = dict(powerups)
    for f in foods:
        edibles[f] = "food"
    food_set = frozenset(foods)

    pcells = sorted(powerups)[:MAX_POWERUPS] if len(powerups) > MAX_POWERUPS else sorted(powerups)
    endg = (LEVEL_END_MEAL_V192 and clock_left is not None and level in END_MEAL_LEVELS
            and clock_left - END_MEAL_AFTER_S > 0)
    if not endg:
        clock_left = None
    orders = []
    for n in range(len(pcells), -1, -1):
        for sub in itertools.permutations(pcells, n):
            if foods:
                for f in foods:
                    orders.append(sub + (f,))
                if (endg or ITEM_ALONE_V199) and sub:
                    orders.append(sub)      # v19.2: the powerups alone, when the meal after them is too late
                                            # (v19.9 A1: always, so an item is never dropped for a lone food)
            elif sub:
                orders.append(sub)
    ff = bool(_FOOD_FIRST and foods and powerups and not survive)
    if ff:
        orders += [(f,) + sub for n in range(1, len(pcells) + 1) for sub in itertools.permutations(pcells, n)
                   for f in foods]          # v19.13 FOOD_FIRST_V1913 (filtered below)
    if any(k == "freeze" for k in powerups.values()):
        orders = [od for od in orders if all(edibles[c] != "freeze" for c in od[:-1])]   # v19.13: the freeze last
    cands = []
    memo = {}
    reach_memo = {}                 # v19.12: food cell -> farthest BFS distance (END_MEAL_TIGHT_V1912)
    late_meals = 0
    for od in orders:
        r = _route(board, body, grow, heading, gap, od, edibles, food_set, tick_s, life, memo=memo)
        if r is None:
            continue
        mv, cl, tu, fb, fg, hits, fh, fgp = r
        if ff and len(od) > 1 and edibles[od[0]] == "food":
            base = _route(board, body, grow, heading, gap, od[1:], edibles, food_set, tick_s, life, memo=memo)
            if base is not None and len(mv) > len(base[0]) + FOOD_FIRST_EXTRA:
                continue                # the food is not on the way to the item
        if _late_meal(od, mv, edibles, clock_left, tick_s, slot, life, cl, board, reach_memo):
            late_meals += 1
            continue
        # v19.6: inside the guard window the powerups-only order ranks before a lone meal (powerups first)
        npow = -sum(1 for c in od if edibles[c] != "food") if ((endg and END_MEAL_V196) or ITEM_ALONE_V199) else 0
        cands.append(((-len(od), npow, len(mv), tu, hits, od), od, mv, cl, tu, fb, fg, fh, fgp))
    cands.sort(key=lambda x: x[0])
    checked = 0
    for key, od, mv, cl, tu, fb, fg, fh, fgp in cands:
        checked += 1
        if _end_ok(board, od, edibles, fb, fg, fh, fgp):
            return _done(SimplePlan(mv[0], cl, od, tuple(edibles[c] for c in od), "route",
                                    _why(od, edibles, mv, tu), tu, True), t0)
    # the shortest plans are not tail-safe: the same orders with another first move (next-shortest)
    if cands:
        tried = set()
        alts = []
        for key, od, mv, cl, tu, fb, fg, fh, fgp in cands[:4]:
            for d in ORDER:
                if d == mv[0] or (od, d) in tried:
                    continue
                tried.add((od, d))
                r = _route(board, body, grow, heading, gap, od, edibles, food_set, tick_s, life, first=d, memo=memo)
                if r is None:
                    continue
                mv2, cl2, tu2, fb2, fg2, hits2, fh2, fgp2 = r
                if _late_meal(od, mv2, edibles, clock_left, tick_s, slot, life, cl2, board, reach_memo):
                    continue
                npow = (-sum(1 for c in od if edibles[c] != "food") if ((endg and END_MEAL_V196) or ITEM_ALONE_V199)
                        else 0)
                alts.append(((-len(od), npow, len(mv2), tu2, hits2), od, mv2, cl2, tu2, fb2, fg2, fh2, fgp2))
        alts.sort(key=lambda x: x[0])
        for key, od, mv, cl, tu, fb, fg, fh, fgp in alts:
            if _end_ok(board, od, edibles, fb, fg, fh, fgp):
                return _done(SimplePlan(mv[0], cl, od, tuple(edibles[c] for c in od), "route",
                                        _why(od, edibles, mv, tu) + " (next-shortest safe)", tu, True), t0)
    if late_meals and not cands:
        # v19.2: every target is a meal inside the level's last seconds: the no-target behaviour (straight on)
        # the food cells are walls for this move when that still leaves the tail path (no meal by accident)
        fboard = Board(width, height, blocked | set(foods), wrap)
        p = fallback(fboard, body, grow, heading, gap, edibles, "no target")
        if p.direction is None or p.mode != "tail":
            p = fallback(board, body, grow, heading, gap, edibles, "no target")
        p.reason = p.reason.replace("no target", "level end: no meal", 1)
        return _done(p, t0)
    p = fallback(board, body, grow, heading, gap, edibles,
                 "no safe route" if cands else ("no target" if not orders else "no route"),
                 margin=bool((survive or (_CAREFUL and CAREFUL_MARGIN_V1910)) and SURVIVE_MARGIN_V199))
    if survive:
        p.reason = "T10 survive (v19.6): " + p.reason
    return _done(p, t0)


def _end_ok(board: Board, od, edibles, fb, fg, fh, fgp) -> bool:
    """A route's end check: is_safe after the last pickup (SAFE_MARGIN, LONG_MARGIN_V1910). v19.13: a route that ends
    on a snowflake (_TAKE_FREEZE) also needs the straight move after the freeze (no key is pressed while frozen) and
    the tail path from there."""
    m = SAFE_MARGIN if SELFTRAP_V196 else 0
    if _PLAYON and PO_SLACK_V1913 > m:
        m = PO_SLACK_V1913              # v19.13 play-on: more tail slack after the last pickup
    if not is_safe(board, fb, fg + m + _long_extra(fb, fg), fh, fgp):
        return False
    if od and edibles.get(od[-1]) == "freeze" and fh is not None:
        sim = simulate(board, fb, fg, [fh], {})
        if sim is None:
            return False
        b2, g2, _ = sim
        return is_safe(board, b2, g2 + (SAFE_MARGIN if SELFTRAP_V196 else 0), fh, _gap_after(fgp, fh, fh))
    return True


def _long_extra(body, grow) -> int:
    """v19.10 LONG_MARGIN_V1910: the extra end-check slack of a long snake."""
    return LONG_MARGIN_V1910 if (LONG_MARGIN_V1910 and _CAREFUL and len(body) + grow >= LONG_LEN_V1910) else 0


def _hug(board: Board, body, cell) -> int:
    occ = set(body)
    n = 0
    for d in ORDER:
        nc = board.step(cell, d)
        if nc is None or nc in occ:
            n += 1
    return n


def chase(board: Board, body, grow, heading, gap):
    """v19.1: the tail chase. The shortest legal path (route move rules, time-aware body) to the first body cell the
    head can enter once it is free: the cell that frees soonest among those the head can reach. (moves, cells) or
    None."""
    if len(body) < 2:
        return None
    r = leg(board, body, grow, heading, gap, frozenset(body[1:]), prev_cell=body[1], pairs=PAIR_TAIL_TP)
    if r is None or not r[0]:
        return None
    return r[0], r[1]


def fallback(board: Board, body, grow, heading, gap, edibles, why="", margin=False) -> SimplePlan:
    """No safe plan. v19.1: chase the tail: among the sendable moves that keep a legal path to the tail cell, the
    one whose head reaches a freed body cell soonest (the cell that frees first); with no target on the board,
    straight on whenever straight keeps the tail path (no key: the next food usually appears within a cell, and a
    turn key sent now blocks the reaction to it). With no tail path at all: the soonest chase, then the most room
    (move-rule flood), hugging walls and body. A sendable turn (MIN_TURN_GAP) first."""
    if SELFTRAP_V196:
        return _fallback_v196(board, body, grow, heading, gap, edibles, why, margin=margin)
    no_target = why == "no target"
    if no_target and heading is not None:
        # v19.1 fast path: straight on when it keeps the tail path (the usual case; no other move is searched)
        sim = simulate(board, body, grow, [heading], edibles)
        if sim is not None:
            b, g, _ = sim
            tp = tail_path(board, b, g, heading, _gap_after(gap, heading, heading))
            if tp is not None:
                return SimplePlan(heading, [b[0]] + list(tp[1]), (), (), "tail",
                                  f"{why}: follow the tail (straight)", 0, True)
    best = None
    for d in ORDER:
        if heading is not None and d == OPP[heading]:
            continue
        sim = simulate(board, body, grow, [d], edibles)
        if sim is None:
            continue
        b, g, _ = sim
        sendable = heading is None or d == heading or gap >= MIN_TURN_GAP or (FREE_PAIR_TP and gap == 1)
        if not sendable and FORCED_TURN_V191:
            sc = board.step(body[0], heading)       # v19.1: a forced turn (straight on is fatal) goes out at once
            sendable = ((sc is None and not (SOFT_WALLS and _wall(board, body[0], heading)))
                        or (sc is not None and (sc in body[:-1] or (grow > 0 and sc == body[-1]))))
        g2 = _gap_after(gap, heading, d)
        tp = tail_path(board, b, g, d, g2)
        ch = chase(board, b, g, d, g2)
        tail, n, ts = room(board, b, g, d, g2)
        straight = d == heading
        # with no target on the board, a forced turn goes to the side with more room (the next food spawns anywhere:
        # the larger open side is nearer to it on average); with an unsafe target, the soonest tail chase
        key = (sendable, tp is not None, bool(no_target and straight and tp is not None),
               n if no_target else 0, ch is not None, -(len(ch[0]) if ch is not None else 0), tail, n,
               _hug(board, b[1:], b[0]), straight)
        if best is None or key > best[0]:
            best = (key, d, b, n, tp, ch)
    if best is None:
        return SimplePlan(None, [], (), (), "none", f"no legal move ({why})" if why else "no legal move")
    key, d, b, n, tp, ch = best
    if key[1]:
        mode, txt = "tail", ("follow the tail (straight)" if key[2] else
                             f"follow the tail, more room ({n} cells)" if no_target else
                             f"chase the tail ({len(ch[0]) + 1} moves)" if ch is not None else "follow the tail")
    elif ch is not None:
        mode, txt = "chase", f"chase the tail, no tail path ({len(ch[0]) + 1} moves)"
    else:
        mode, txt = "room", f"most room ({n} cells)"
    rest = tp[1] if tp else (ch[1] if ch else [])
    path = [b[0]] + list(rest)
    return SimplePlan(d, path, (), (), mode, f"{why}: {txt}" if why else txt, 0 if d == heading else 1, key[1])


def _sendable(board: Board, body, grow, heading, gap, d) -> bool:
    if heading is None or d == heading or gap >= MIN_TURN_GAP or (FREE_PAIR_TP and gap == 1):   # turnpair (pair_start)
        return True
    if not FORCED_TURN_V191:
        return False
    sc = board.step(body[0], heading)           # v19.1: a forced turn (straight on is fatal) goes out at once
    return ((sc is None and not (SOFT_WALLS and _wall(board, body[0], heading)))
            or (sc is not None and (sc in body[:-1] or (grow > 0 and sc == body[-1]))))


def tail_slack(board: Board, body, grow, heading, gap, top: Optional[int] = None):
    """v19.6s: the most extra ticks m (0..top) the tail can be held while the head still reaches the tail cell (the
    tail path with ``grow + m``): the room to stall before the tail. -1: no tail path. Returns (m, path or None)."""
    if top is None:
        top = SLACK_MAX
    if len(body) < 3:
        return top, None
    tp = tail_path(board, body, grow + top, heading, gap)
    if tp is not None or top <= 0:
        return (top, tp) if tp is not None else (-1, None)
    tp0 = tail_path(board, body, grow, heading, gap)       # most often the answer is the top, 0 or none
    if tp0 is None:
        return -1, None
    for m in range(top - 1, 0, -1):
        tp = tail_path(board, body, grow + m, heading, gap)
        if tp is not None:
            return m, tp
    return 0, tp0


def shorter(body, grow):
    """v19.6s: the same snake one cell shorter (a phantom +1: a tail drawn a tick late, the food beside the tail read
    as a ring, or a hidden-tail estimate held after it)."""
    if grow > 0:
        return tuple(body), grow - 1
    if len(body) > 2:
        return tuple(body[:-1]), 0
    return tuple(body), 0


def survival_walk(board: Board, body, grow, heading, gap, cap: Optional[int] = None, budget: Optional[int] = None):
    """v19.6s: the survival walk. The longest legal walk the head can make (route move rules: no reversal, turns
    MIN_TURN_GAP apart, forced pairs only as FORCED_TURN_V191 allows), on the time-aware board (body cell i frees after
    len - i + grow + TAIL_SOLID moves, the walk's own cells stay body), up to ``cap`` moves (default: the snake's
    length + grow + 1: by then every cell of the present body has been released, so the walk is the snake's own
    trail). Depth-first, Warnsdorff order (fewest onward exits first, straight on breaks ties), ``budget`` nodes.
    Returns (moves, cells): the longest walk found."""
    if budget is None:
        budget = SURVIVE_NODES
    head = body[0]
    n = len(body) + grow
    if cap is None:
        cap = n + 1
    free = _free_step(body, grow)
    W, H = board.w, board.h
    blocked = board.blocked
    wrap = board.wrap
    path_cells = {head}
    best = [0, []]
    nodes = [0]
    cur = []

    def nb(c, d):
        dx, dy = DIRS[d]
        x, y = c[0] + dx, c[1] + dy
        if wrap:
            x, y = x % W, y % H
        elif not (0 <= x < W and 0 <= y < H):
            return None
        if (x, y) in blocked:
            return None
        return (x, y)

    def ok(c, s):
        return c is not None and c not in path_cells and free.get(c, 0) <= s

    def dfs(c, hd, g, s):
        # s: moves made so far; the next move is move s + 1
        if s > best[0]:
            best[0] = s
            best[1] = list(cur)
        if s >= cap or nodes[0] >= budget:
            return s >= cap
        nodes[0] += 1
        opts = []
        for d in ORDER:
            if hd is not None and d == OPP[hd]:
                continue
            turn = hd is not None and d != hd
            if turn and g < MIN_TURN_GAP:
                if not FORCED_TURN_V191:
                    continue
                sc = nb(c, hd)
                if sc is None:
                    if SOFT_WALLS and _wall(board, c, hd):
                        continue
                elif ok(sc, s + 1):
                    continue                    # straight is open: no forced pair
            nc = nb(c, d)
            if not ok(nc, s + 1):
                continue
            ng = _gap_after(g, hd, d)
            ex = 0
            for d2 in ORDER:
                if d2 == OPP[d]:
                    continue
                if d2 != d and ng < MIN_TURN_GAP:
                    continue
                if ok(nb(nc, d2), s + 2):
                    ex += 1
            opts.append((ex == 0, ex, 0 if d == hd else 1, d, nc, ng))
        opts.sort()
        for _, _, _, d, nc, ng in opts:
            path_cells.add(nc)
            cur.append(nc)
            done = dfs(nc, d, ng, s + 1)
            cur.pop()
            path_cells.discard(nc)
            if done:
                return True
            if nodes[0] >= budget:
                return False
        return False

    dfs(head, heading, gap if gap is not None else MIN_TURN_GAP, 0)
    moves = []
    prev = head
    for c in best[1]:
        for d in ORDER:
            if nb(prev, d) == c:
                moves.append(d)
                break
        prev = c
    return moves, best[1]


def _clear_ahead(board: Board, body, grow, d, cap) -> int:
    """v19.9 B5: free cells straight on from the head along ``d`` (time-aware body), up to ``cap``."""
    free = _free_step(body, grow)
    c = body[0]
    for k in range(1, cap + 1):
        c = board.step(c, d)
        if c is None or free.get(c, 0) > k:
            return k - 1
    return cap


def _late_ok(board: Board, body, grow, heading, d) -> bool:
    """v19.9 B7: the move ``d`` taken one cell late (straight on once more, then ``d``) stays legal; straight on itself
    being fatal holds the server for the key (no late copy). Straight on is always late-safe."""
    if heading is None or d == heading:
        return True
    free = _free_step(body, grow)
    l0 = board.step(body[0], heading)
    if l0 is None:
        return not (SOFT_WALLS and _wall(board, body[0], heading))
    if free.get(l0, 0) > 1:
        return True
    l1 = board.step(l0, d)
    return l1 is not None and free.get(l1, 0) <= 2


def _ring(board: Board, c: Cell) -> int:
    """v19.9 B5: the cell's distance to the board edge (0 = on the outer row or column)."""
    return min(c[0], c[1], board.w - 1 - c[0], board.h - 1 - c[1])


def _fallback_v196(board: Board, body, grow, heading, gap, edibles, why="", margin=False) -> SimplePlan:
    """v19.6s: the survival fallback (see SELFTRAP_V196). Every move that is legal at the seen length or at the length
    one shorter is ranked, in order, by:
    1. sendable now (MIN_TURN_GAP, or a forced pair while FORCED_TURN_V191);
    2. the tail path holds with SAFE_MARGIN ticks of slack, then at the exact tail time;
    3. no target: straight on (no key; the next food spawns within a cell or two);
    4. the most tail slack (0..SLACK_MAX ticks): the room to stall before the tail. The snake stretches out into the
       room it has instead of chasing its tail to the tick;
    5. with no tail path at all: the survival walk reaches the cap at the seen length (the present body is all
       released before the walk ends); then the move that is safe at the length one shorter (a phantom +1: the tail
       path holds there, or its survival walk reaches the cap), the most slack there, straight on (no key); then the
       longest walk at the seen length, then at one shorter;
    6. v19.1's order: no target: the larger room; the soonest tail chase; room; hug; straight."""
    no_target = why == "no target"
    if no_target and heading is not None:
        # v19.1 fast path, with the margin: straight on while the tail path keeps SAFE_MARGIN ticks of slack
        sim = simulate(board, body, grow, [heading], edibles)
        if sim is not None:
            b, g, _ = sim
            tp = tail_path(board, b, g + SAFE_MARGIN, heading, _gap_after(gap, heading, heading))
            if tp is not None and (not margin or (_clear_ahead(board, b, g, heading, SURVIVE_CLEAR_V199)
                                                  >= SURVIVE_CLEAR_V199
                                                  and _ring(board, b[0]) >= SURVIVE_RING_V199)):
                return SimplePlan(heading, [b[0]] + list(tp[1]), (), (), "tail",
                                  f"{why}: follow the tail (straight)", 0, True)
    sb0, sg0 = shorter(body, grow)
    approach = bool(_PLAYON and PO_APPROACH_V1913 and not no_target and edibles)
    rows = []
    for d in ORDER:
        if heading is not None and d == OPP[heading]:
            continue
        sim = simulate(board, body, grow, [d], edibles)
        seen_ok = sim is not None
        if not seen_ok:
            sim = simulate(board, sb0, sg0, [d], edibles)      # legal only if the snake is one cell shorter
            if sim is None:
                continue
        b, g, _ = sim
        r = dict(d=d, b=b, g=g, g2=_gap_after(gap, heading, d), seen_ok=seen_ok, straight=d == heading,
                 sendable=_sendable(board, body, grow, heading, gap, d), slack=-1, tp=None, ch=None, tail=False,
                 n=0, surv=0, walk=None, cap=len(b) + g + 1, slack_s=-1, tp_s=None, surv_s=0, walk_s=None, cap_s=1)
        r["clear"], r["ring"] = 0, 0
        r["late"] = (not ((margin and SURVIVE_LATE_V199) or (_BOOST and (BOOST_FB_LATE_V1910 or (_CAREFUL and CAREFUL_LATE_V1910)))
                          or (_PLAYON and PO_FB_LATE_V1913))
                     or _late_ok(board, body, grow, heading, d))
        r["near"] = 0
        if margin:
            r["clear"] = min(SURVIVE_CLEAR_V199, _clear_ahead(board, b, g, d, SURVIVE_CLEAR_V199))
            r["ring"] = min(SURVIVE_RING_V199, _ring(board, b[0]))
        if seen_ok:
            r["slack"], r["tp"] = tail_slack(board, b, g, d, r["g2"])
            r["ch"] = chase(board, b, g, d, r["g2"])
            r["tail"], r["n"], _ = room(board, b, g, d, r["g2"])
            r["bs"], r["gs"] = shorter(b, g)
            if approach and r["slack"] >= SAFE_MARGIN:
                # v19.13 PO_APPROACH: the legal path length from here to the nearest target (fewer is better)
                tg = frozenset(c for c in edibles if c != b[0])
                lg = leg(board, b, g, d, r["g2"], tg, prev_cell=b[1] if len(b) > 1 else None) if tg else None
                r["near"] = -(len(lg[0]) + 1) if lg is not None else -999
        else:
            r["bs"], r["gs"] = b, g
        rows.append(r)
    if not rows:
        return SimplePlan(None, [], (), (), "none", f"no legal move ({why})" if why else "no legal move")
    if not any(r["slack"] >= 0 for r in rows if r["sendable"]):
        # no sendable move keeps the tail path: the survival walks, at the seen length and at one shorter
        for r in rows:
            if not r["sendable"]:
                continue
            if r["seen_ok"]:
                mv, cl = survival_walk(board, r["b"], r["g"], r["d"], r["g2"], r["cap"])
                r["surv"], r["walk"] = len(mv), cl
            if r["surv"] >= r["cap"]:
                continue
            bs, gs = r["bs"], r["gs"]
            r["cap_s"] = len(bs) + gs + 1
            r["slack_s"], r["tp_s"] = tail_slack(board, bs, gs, r["d"], r["g2"])
            if r["slack_s"] >= 0:
                r["surv_s"] = r["cap_s"]
            else:
                mv, cl = survival_walk(board, bs, gs, r["d"], r["g2"], r["cap_s"])
                r["surv_s"], r["walk_s"] = len(mv), cl

    def key(r):
        sl = r["slack"]
        ch = r["ch"]
        opt = r["surv_s"] >= r["cap_s"]
        return (r["sendable"], sl >= 0 and r["late"], sl >= SAFE_MARGIN, sl >= 0,    # v19.9 B7 (True off)
                r["clear"], r["ring"],                                                  # v19.9 B5 (0, 0 off)
                bool(no_target and r["straight"] and sl >= 0), r["near"], sl,          # v19.13 PO_APPROACH
                r["surv"] >= r["cap"], opt, r["slack_s"], bool(opt and r["straight"]), r["surv"], r["surv_s"],
                r["n"] if no_target else 0, ch is not None, -(len(ch[0]) if ch is not None else 0), r["tail"], r["n"],
                _hug(board, r["b"][1:], r["b"][0]), r["straight"])

    best = max(rows, key=key)
    d, b, n, tp, ch = best["d"], best["b"], best["n"], best["tp"], best["ch"]
    sl = best["slack"]
    if sl >= 0:
        mode = "tail"
        if no_target and best["straight"]:
            txt = "follow the tail (straight)"
        elif no_target:
            txt = f"follow the tail, more room ({n} cells, slack {sl})"
        elif approach and best["near"] > -999 and sl >= SAFE_MARGIN:
            txt = f"toward the target, tail kept ({-best['near']} moves to it, slack {sl})"
        elif ch is not None:
            txt = f"chase the tail ({len(ch[0]) + 1} moves, slack {sl})"
        else:
            txt = f"follow the tail (slack {sl})"
        rest = tp[1] if tp else (ch[1] if ch else [])
    elif best["surv"] >= best["cap"]:
        mode, txt = "survive", f"survival walk ({best['surv']} moves: the body is released)"
        rest = best["walk"] or []
    elif best["surv_s"] >= best["cap_s"]:
        mode, txt = "survive", f"safe if one cell shorter (seen length: {best['surv']} moves)"
        rest = (best["tp_s"][1] if best["tp_s"] else best["walk_s"]) or []
    elif ch is not None:
        mode, txt = "chase", f"chase the tail, no tail path ({len(ch[0]) + 1} moves)"
        rest = ch[1]
    else:
        mode, txt = "room", f"most room ({n} cells, survival {max(best['surv'], best['surv_s'])} moves)"
        rest = best["walk"] or best["walk_s"] or []
    path = [b[0]] + list(rest)
    p = SimplePlan(d, path, (), (), mode, f"{why}: {txt}" if why else txt, 0 if d == heading else 1, sl >= 0)
    p.rank = key(best)
    return p


def _why(od, edibles, mv, tu) -> str:
    parts = [f"{edibles[c]} at {c}" for c in od]
    return " then ".join(parts) + f" in {len(mv)} moves, {tu} turns"


def _done(p: SimplePlan, t0: float) -> SimplePlan:
    p.ms = (time.perf_counter() - t0) * 1000.0
    return p
