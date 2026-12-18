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
import itertools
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
COMBO_V18F = False          # F5: keep the first three score items the same kind (the one-time x2 combo)
MEAL_TIMING_V18F = False    # F6: with an untaken item about to expire, eat the next food just after it expires
L5_SURVIVAL_V18F = True     # F7: level 5: food routes robust 2+ (items unchanged: L5 triples are as common as L4)
# v18.1 follow-up 6 (routing.md M4): "target eaten" is declared from the forecast body (pending key assumed landed).
# When that key lands late the target is still on the board but the route has moved on (food still there 1 s after
# 34 % of v18 target_eaten replans). The eaten target is remembered for MISSED_MEAL_S; if it shows up again outside
# the forecast body with the same kind (the forecast no longer covers it: the key landed past it), the core replans
# at once (event "target_missed") instead of keeping the route to the next target.
MISSED_MEAL_V18B = True
MISSED_MEAL_S = 1.5
ITEM_ROBUST_V18F = True     # F2/F3 (score.md 5.2): non-triple items on robust-2 routes, or robust 1 within +2 of food
# v18.2 part B
COMBO_ROUND_V18C = True     # 1: F5 state per round (ComboRound): HUD score steps + item_taken, never cleared, decided
                            #    (fired or impossible) = never skip again, unsure = take the item
HELMET_TARGET_V18C = True   # 2: user 2026-12-11: the helmet is a tier-2 target again (the core keeps walls solid)
SPEED_ANY_LEVEL_V18C = True  # 2: user 2026-12-11: the lightning is a target at every level (snowflake: obstacle)
FREEZE_TARGET_V18C = False  # experiment only (user: keep the snowflake an obstacle): the snowflake as a tier-2 target
TIER_RECHECK_V18C = True    # 3: a kept route: once per head cell, one build for the higher-tier items on the board
# v18.4: a re-check route is taken only when it also passes _validate one cell
# ahead (the body stepped along its first move, the floor it will be kept at). Live v18.3 215105 (L5): the re-check
# took a robust-3 triple route that _validate dropped one cell later ("unsafe", survival floor 2), 11 times in 1.6 s:
# an alternating chained staircase whose late key turned into a bar.
# OFF: capped scored sim, seeds 100-199: on vs off, completed L5 87/87 clean, 54/62 noisy,
# 70/67 freeze; L4/L5 deaths 12/11, 33/25, 23/25. The ship rule (no fewer completions, no more L4/L5 deaths) fails.
RECHECK_VALIDATE_V18E = False
EXIT_FOOD_V18C = True       # 4: among item routes within +1 move, the one whose pickup exit is closest to the food
NO_BANK_V18C = True         # 4: no "food first, then the item" routes (that meal spawns nothing: an item is up)
BODY_EXIT_V18C = True       # 4: a pickup with the body straight ahead is allowed when a turn out is tail-safe (the
                            #    server holds the fatal straight move until the turn key arrives); cost +mu_late, robust 1
EARLY_GRACE_V18C = True     # 4: _early_ok models the grace hold: an early landing whose next straight cell is the wall
                            #    is held by the server, so it is survivable when a turn out is tail-safe (robust 2, no ban)
SPAWN_UNBLOCK_V18C = True   # 5: clear the slot: short snakes take any robust-1 item route; long snakes need robust 2
                            #    (no "+2 of food" exemption) and leave the lightning while coiling
# v18.3 part B (live analysis section 7.1,
# score.md section 3, ordering.md section 7). User rules 2026-12-11: a score counts only
# when all 5 levels are completed (finishing L5 alive first, score second); never the lightning in L5; helmets are taken.
SPEED_GATE_V18D = True      # (a) lightning: never from L4 (decision 2026-12-11, the death analysis sim: 46 vs 32
                            #     finished; the user rule is "never in L5"); L1-L3 only while the boosted tick (level
                            #     tick / 1.43) leaves a margin over the learned latency + jitter (with speed_never_level
                            #     5, L4 also needs a calm session: jitter <= 10 ms); taken only on robust-2 routes with
                            #     two tail-safe exits; otherwise an obstacle
SURVIVAL_V18D = True        # (b) survival-first from L5 entry or the round's 10th triple, whichever comes first (not
                            #     L4: analyst's sim): food (and a pre-cap triple) the only targets, robust 2 for every
                            #     route with no relax below it, the region after the target >= 1.5 x the length, items
                            #     in the open only, no body exits
SPEED_NEVER_LEVEL_V18D = 4  # (a) the lightning never from this level (4: the death analysis; 5: the user's rule)
SPEED_NEVER_L5_V18D = True  # v18.3 integration: the lightning is never a target in L5 (user rule, firm), whatever the
                            #     gate switches say (the gate's own never-level is capped at 5 as well)
SURVIVAL_ITEMS_SAFE_V18D = True   # (b) True = in survival the other items are slot-clearers on strict routes in the open
MEAL_GUARD_S_V18D = 8.0     # (e) the guard window, s (user: ~8 s)
SURVIVAL_FOOD_ONLY_V18D = False  # (b) True = the analyst's survL5 (food only, a pre-cap triple not chased either)
NO_BODY_EXIT_FOOD_V18D = True  # (c) P3: BODY_EXIT_V18C only for items, never a food (live 112317, 112549)
EXIT_REGION_V18D = True     # (c) P4: a free straight cell after the pickup earns cap 3 only when the state one move
                            #     straight on is still tail-safe (live 114029: straight led into a 4-cell dead end)
FALLBACK_EARLY_V18D = True  # (c) P6: the fallback prefers turns whose early landing is also safe (live 095556)
PICKUP_EXIT_V18D = True     # (d1) CoreDecision.exit_move: the first move after the pickup (toward the next target),
                            #      late/early checked, for the controller to chain with the turn into the target
EXIT_WIDE_V18D = True       # (d2) _exit_pick looks at arrivals up to +4 moves when the item + food total is 2+ shorter
PAIR_ORDER_V18D = True      # (d3) gated food-first detour (saves 2+ moves with the respawn, item in time, no triple,
                            #      level <= 3 or length <= 12)
R1_POCKET_V18D = True       # (c) pocket entry: a robust-1 (or 0) route must end with the static region A0 >= 1.5 x the
                            #     length (live 101030: a robust-1 U-turn into a 27-cell box at length 21)
MEAL_GUARD_V18D = True      # (e) no meal in the last ~8 s of the level clock (the item it spawns would be wiped) unless
                            #     eating is the only safe move. v18.7: off through MEAL_GUARD_OFF_V18I (below)
# v18.5. Each switch alone restores v18.4.
CLOCK_FALLBACK_V18G = True  # 1: with the HUD clock unread, the level clock left is the level end estimated from the
                            #    level start (first call with the HUD level number) + LEVEL_S, moved to every clock
                            #    read of that level (live v18.3: first level read + length = clock end within 0.6 s)
COMBO_X50_V18G = False      # 2: while no score item has been eaten this round, an extra10 is left (at most
                            #    combo_first_skips per round), so that the combo kind is extra50; then the hold as before
                            #    (v18.6: off. It leaves edibles on the board; the v18.5 sim showed no gain: g_2)
SPEED_L13_V18G = True       # 3: L1-L3 with the lightning gate open (speed_gate_open, unchanged): the lightning is
                            #    taken on the ordinary item route rules (no robust-2 floor, no two-exit pickup); L4 and
                            #    L5 stay closed (speed_never_level, SPEED_NEVER_L5_V18D)
TRIPLE_BANK_V18G = False    # 4: the one exception to NO_BANK_V18C: a triple may wait for 1-2 foods on the way (food
                            #    first, then the triple, when it still arrives with triple_bank_left_s of life left);
                            #    never in survival (v18.6: off. A forced detour; SHORT_ORDER_V18H takes the food first
                            #    only when that order is shorter)
L5_SCORE_V18G = False       # 5: L5 before the cap: extras and triples on robust-2 routes without the open-pickup test
                            #    (two tail-safe exits); the pocket test stays
# v18.6: the shortest safe route. All three ship
# OFF (all off = v18.5's route choice): in the scored sim (clean, seeds 100-199) each cost completions against
# v18.5's 84: a 58, a+c 59, b alone 62, b with item margins and a 2-move gain 75.
SHORT_ROUTE_V18H = True     # a: routes are searched moves first (the cost terms only break ties between equal lengths)
                            #    and each target takes its shortest route that is alive, robust 1 (a late key is not
                            #    fatal; triples 0 as before) and leaves an escape after the pickup (_end_short: some move
                            #    out reaches a state whose tail is reachable or whose free area holds the body,
                            #    time-aware, growth included). Longer routes only when no shortest one passes: a turn
                            #    whose late landing is fatal is searched around, then the cost search's routes. This
                            #    replaces, for the route choice: the survival floors (robust 2, the open pickup, the
                            #    1.5 x area), the robust-1 pocket ban, the exit-region cap, the no-body-exit-at-food
                            #    rule, the F7 L5 food floor, the exit pick, the pair order and the food bank. A kept
                            #    route is rebuilt once per head cell when a route 2+ moves shorter exists (E3). A robust-1
                            #    shortest route gives way to a robust-2+ one at most short_robust_extra (2) moves longer
SHORT_ORDER_V18H = True     # b: with several targets on the board (food and items, up to short_max_targets), every
                            #    order is costed: the first leg's route (a's, or without a v18.5's route to that target
                            #    alone), then time-aware shortest legs from the replayed body; a later item counts only
                            #    when reached with margin before its expiry. The order that collects the most (triples
                            #    first), then in the fewest moves, wins (without a: only when it saves 2+ moves); the
                            #    route goes to its first target. Its re-check replaces TIER_RECHECK_V18C
SHORT_SAFE_V18H = False     # c: with a, the shortest route keeps v18.5's safety tests: the floors (survival robust 2,
                            #    F7, the lightning gate), _end_ok (survival area, open pickup, exit region, no body exit
                            #    at food), the robust-1 pocket ban, the item acceptance and the early-landing ban; only
                            #    the choice among the safe routes changes (fewest moves first)
SHORT_SCALE_V18H = 0.002    # a: penalty scale of the route search in short mode (1.0 = v18.5's cost search: the order of
                            #    b and the safety of c with v18.5's route shapes)
SHORT_ORDER_GAIN_V18H = 2   # b: another first target replaces the priority-order one only when its order collects as
                            #    much and saves at least this many moves (0 = the best order always)
SHORT_REBUILD_V18H = True   # a: E3 (_rebuild_cell) in short mode: a kept route is rebuilt once per head cell
LEVEL_S = {1: 60.0, 2: 90.0, 3: 120.0, 4: 150.0, 5: 180.0}   # level clock lengths (fixed)
TRIPLE_CAP = 10             # the game spawns at most 10 triples per round (score.md section 3); expired ones count
LEVEL_TICK_MS = {1: 190.0, 2: 178.5, 3: 167.0, 4: 163.5, 5: 152.5}   # flow_timing.LEVEL_TRUE_TICK_MS (measured)

# ---- v18.7
ITEM_ORDER_V18I = True      # 4: a later item of an order counts when reached with x1.15 + 1.0 s over the shortest legs
                            #    (was x1.3 + 2.0 s: 5 of 7 live item-first orders reached the item 1.7-3.7 s early
                            #    when taken food first). False: the v18.6 margins
ITEM_ORDER_RATIO_V18I = 1.15
ITEM_ORDER_SLACK_V18I = 1.0
MEAL_GUARD_OFF_V18I = True  # 5: no level-end meal guard (the user reads the circling as "not going for food").
                            #    False: MEAL_GUARD_V18D decides as in v18.6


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
    # ---- v18.2 part B
    combo_round: bool = field(default_factory=lambda: COMBO_ROUND_V18C)
    helmet_target: bool = field(default_factory=lambda: HELMET_TARGET_V18C)
    speed_any_level: bool = field(default_factory=lambda: SPEED_ANY_LEVEL_V18C)
    freeze_target: bool = field(default_factory=lambda: FREEZE_TARGET_V18C)
    tier_recheck: bool = field(default_factory=lambda: TIER_RECHECK_V18C)
    recheck_max_ms: float = 6.0     # 3: no re-check once the decision has used this long
    exit_food: bool = field(default_factory=lambda: EXIT_FOOD_V18C)
    exit_extra: int = 1             # 4: an item route may be this many moves longer when its exit is nearer the food
    bank: bool = field(default_factory=lambda: not NO_BANK_V18C)
    body_exit: bool = field(default_factory=lambda: BODY_EXIT_V18C)
    early_grace: bool = field(default_factory=lambda: EARLY_GRACE_V18C)
    early_grace_body: bool = False  # 4: ... also the body and bars ahead (off: live v17 151943)
    early_extra: int = 4            # 4: a held-early route beats a search-around detour more than this many moves longer
    spawn_unblock: bool = field(default_factory=lambda: SPAWN_UNBLOCK_V18C)
    short_len: int = 12             # 5: up to this length any robust-1 item route clears the slot
    long_len: int = 30              # 5: from this length item routes (not the scissors) need robust 2
    combo_max_skips: int = 3        # 5: at most this many score items per round are left for the combo
    # ---- v18.3 part B
    speed_gate: bool = field(default_factory=lambda: SPEED_GATE_V18D)
    speed_factor: float = 1.43      # (a) the lightning's tick factor (measured live)
    speed_never_level: int = field(default_factory=lambda: SPEED_NEVER_LEVEL_V18D)   # (a) user: 5; death analysis: 4
    gate_latency_ms: float = 105.0  # (a) latency when the controller passes none (flow_timing BAYES_PRIOR_V18C)
    gate_jitter_ms: float = 10.0    # (a) jitter when unknown: at the noisy threshold (L4 closed, L1-L3 by the margin)
    gate_jit_k: float = 1.0         # (a) margin = boosted tick - (latency + k x jitter)
    gate_margin_ms: float = 0.0     # (a) ... must be at least this
    l4_noisy_jitter_ms: float = 10.0  # (a): L4 lightning off above this jitter
    speed_min_level: int = 2        # (a) a lightning route needs this robustness (and two tail-safe exits)
    speed_never_l5: bool = field(default_factory=lambda: SPEED_NEVER_L5_V18D)   # user rule: never in L5
    survival: bool = field(default_factory=lambda: SURVIVAL_V18D)
    survival_level: int = 5         # (b) survival from this level on (and after the cap)
    survival_strict_level: int = 99  # (b) optional strict band below it (L4 in the first draft; off: analyst's sim)
    survival_triples: bool = field(default_factory=lambda: not SURVIVAL_FOOD_ONLY_V18D)   # (b) a pre-cap triple stays
                                    #     a target in survival (strict route); False = food only (analyst's survL5)
    survival_items: str = field(default_factory=lambda: "safe" if SURVIVAL_ITEMS_SAFE_V18D else "food")   # (b) other items in survival: "food" not chased (first spec); "safe" = taken on
                                    #     strict routes in the open as slot-clearers (the user's first wording)
    survival_area: float = 1.5      # (b) the region after the pickup holds at least this x the length
    survival_area_static: bool = False  # (b) ... measured as the static region A0 (True) or time-aware (analyst)
    survival_wall_relax: bool = True  # (b) relaxed food (progress monitor) before the cap: a wall/bar exit with a strict
                                      #     tail-safe turn out counts robust 2 (else a corner food is never eaten)
    postcap_no_speed: bool = True   # (b) after the cap the lightning is an obstacle at every level (no value, x1.43)
    no_body_exit_food: bool = field(default_factory=lambda: NO_BODY_EXIT_FOOD_V18D)
    exit_region: bool = field(default_factory=lambda: EXIT_REGION_V18D)
    fallback_early: bool = field(default_factory=lambda: FALLBACK_EARLY_V18D)
    pickup_exit: bool = field(default_factory=lambda: PICKUP_EXIT_V18D)
    exit_wide: bool = field(default_factory=lambda: EXIT_WIDE_V18D)
    exit_extra_wide: int = 4        # (d2) arrivals up to this many moves longer ...
    exit_wide_gain: int = 2         # (d2) ... when the item + food total is at least this much shorter
    pair_order: bool = field(default_factory=lambda: PAIR_ORDER_V18D)
    pair_gain: int = 2              # (d3) food first must save this many moves (counting the respawn)
    pair_margin_s: float = 1.0      # (d3) the item is reached this long before its expiry
    pair_max_level: int = 3         # (d3) only up to this level, or ...
    pair_max_len: int = 12          # (d3) ... up to this length
    pair_max_ms: float = 5.0        # (d3) skipped once the decision has used this long
    r1_pocket: bool = field(default_factory=lambda: R1_POCKET_V18D)
    r1_pocket_area: float = 1.5     # (c) A0 at the end of a robust-1 route >= this x the length
    meal_guard: bool = field(default_factory=lambda: MEAL_GUARD_V18D and not MEAL_GUARD_OFF_V18I)
    meal_guard_s: float = field(default_factory=lambda: MEAL_GUARD_S_V18D)   # (e) no meal with this little clock
    # ---- v18.5
    clock_fallback: bool = field(default_factory=lambda: CLOCK_FALLBACK_V18G)
    combo_x50: bool = field(default_factory=lambda: COMBO_X50_V18G)
    combo_first_skips: int = 4      # 2: extra10s left before the first score item of the round (score100m.md E2)
    speed_l13: bool = field(default_factory=lambda: SPEED_L13_V18G)
    speed_l13_level: int = 3        # 3: up to this level
    triple_bank: bool = field(default_factory=lambda: TRIPLE_BANK_V18G)
    triple_bank_left_s: float = 2.0  # 4: the banked triple route arrives with at least this much life left
    triple_bank_max: int = 2        # 4: foods banked per triple
    l5_score: bool = field(default_factory=lambda: L5_SCORE_V18G)
    # ---- v18.6
    short_route: bool = field(default_factory=lambda: SHORT_ROUTE_V18H)
    short_order: bool = field(default_factory=lambda: SHORT_ORDER_V18H)
    short_scale: float = field(default_factory=lambda: SHORT_SCALE_V18H)   # a: penalty scale of the moves-first search (a 60-move route's terms stay < 1 move)
    short_max_targets: int = 4      # b: orders over at most this many targets (tier order decides which when more)
    short_safe: bool = field(default_factory=lambda: SHORT_SAFE_V18H)
    # b: a later item of an order counts only when reached with these margins over the shortest legs (the sim: items
    #    left for later expired twice as often); v18.7 ITEM_ORDER_V18I: x1.15 + 1.0 s (v18.6: x1.3 + 2.0 s)
    short_item_ratio: float = field(default_factory=lambda: ITEM_ORDER_RATIO_V18I if ITEM_ORDER_V18I else 1.3)
    short_item_slack_s: float = field(default_factory=lambda: ITEM_ORDER_SLACK_V18I if ITEM_ORDER_V18I else 2.0)
    short_order_gain: int = field(default_factory=lambda: SHORT_ORDER_GAIN_V18H)
    short_robust_extra: int = 2     # a: a robust-1 shortest route (a key whose early landing or wall turn must be on
                                    #    time) gives way to a robust-2+ route at most this many moves longer (0 = never)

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
    then: Optional[int] = None    # v18.3 (PAIR_ORDER_V18D): a food route taken before this item cell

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
    # v18.3 (PICKUP_EXIT_V18D): the first move after the pickup at the route's end, for the controller to chain with the
    # turn into the target. None, or {"cell": (x, y) the target (the exit turn acts there), "dir": 'u'/'r'/'d'/'l',
    # "chained": the move into the target is itself a turn (exit = second key of a pair), "late_safe": one cell late
    # is alive and tail-safe (always True when emitted), "early_safe": one cell early (before the target: the target
    # is missed) is alive and tail-safe, "next": (x, y) of the next target, "next_moves": moves to it, "kind": the
    # route's target kind}. Only a turn is emitted (an exit straight on needs no key).
    exit_move: Optional[dict] = None
    survival: int = 0           # v18.3 (SURVIVAL_V18D): 0 normal, 1 strict (survival_strict_level, off), 2 strict (L5 / cap)


def _turns(h0: int, dirs) -> int:
    t, prev = 0, h0
    for d in dirs:
        if d != prev:
            t += 1
        prev = d
    return t


# ------------------------------------------------------------------------------------- v18.2 combo state

class ComboRound:
    """v18.2 (COMBO_ROUND_V18C): the one-time x2 combo state of ONE round, read from the HUD score steps and the item
    tracker's pickups.

    Scope: one object per round.  It lives on the core, the core rides on the round's ``flow_planner``, and
    ``runtime._fresh_controller`` hands that planner to every probe controller (level changes, recoveries), so every
    controller instance of a round shares it; a new round (``new_round``) builds a new planner, core and state.  It
    can also be passed to ``FlowCore(combo=...)`` explicitly.  Nothing clears it within a round: the v18.1 state was
    cleared whenever the score passed in fell below 10 or below half the last one, and at every level change the HUD
    is blank for a moment, so the controller passed its own running estimate (0 in a fresh probe controller, never
    doubled by the combo).  The first score item after the level change then started a new one-kind list and every
    item of the other kind was planned as an obstacle (live 222557, 223413, 225451: 24 items).

    HUD steps (score ``a`` -> ``b``, ``F`` foods or +1 items in between): +10 / +50 (``v <= b - a <= v + F``), the
    combo ``b = 2 (a + v) (+ food)``, the triple ``b = 3 a (+ food)``.  An ambiguous step is settled by a pickup the
    tracker reported; a step that matches nothing makes the state ``unsure``.  A pickup the HUD never shows while it
    is readable was false and is dropped.  ``decided`` (the combo fired, the score kinds differ, or three score items
    were taken): never skip again.  ``unsure`` (an unreadable step, or the round was joined after its start): never
    skip.  Lower HUD readings (misreads) are ignored; one held for ``LOW_HOLD_S`` becomes the new reference."""

    FOOD_PER_S = 0.6            # foods (and +1 items) per second allowed between two readings
    PENDING_S = 4.0             # a pickup waits this long for its HUD step (the HUD lags ~1 s, reads at 1 Hz)
    LIVE_AFTER_S = 3.0          # ... and is dropped as false when the HUD was readable this long after it
    LOW_HOLD_S = 3.0

    def __init__(self):
        self.kinds: list = []       # confirmed score kinds, pickup order
        self.pending: list = []     # [(t, kind)] pickups (score items and triples) not yet seen on the HUD
        self.decided = False
        self.fired = False
        self.unsure = False
        self.hud = None             # last accepted HUD score
        self.hud_t = None
        self.live_t = None          # last call with a HUD reading
        self.low = None             # (since, value) of a lower reading
        self.log: list = []         # (t, a, b, label) steps, for diagnostics
        self._keys: set = set()
        self.skipped: set = set()   # (cell, kind) of the score items left for the combo (SPAWN_UNBLOCK cap)
        self.skipped_first: set = set()  # v18.5 (COMBO_X50_V18G): (cell, kind) of the extra10s left before the first
        # v18.3 (SURVIVAL_V18D): the round's triple count (the game spawns at most TRIPLE_CAP; expired ones count)
        self.triples_taken = 0
        self.triples_spawned = 0
        self._tri: dict = {}        # triple cell -> [first seen, last seen, calls seen, counted]
        self.cap_t = None           # when the cap was first reached (diagnostics)

    TRIPLE_GAP_S = 9.0          # a triple seen again at a cell after this long is a new spawn (life 8 s)
    TRIPLE_CALLS = 3            # a triple sighting counts as a spawn after this many calls (sprite misreads)

    # -- inputs
    def update(self, hud, taken, now):
        for ev in taken or ():
            try:
                t, kind = float(ev[0]), ev[1]
            except (TypeError, ValueError, IndexError):
                continue
            if kind not in POINTS and kind != "triple":
                continue
            cell = ev[2] if len(ev) > 2 else None
            key = (round(t, 3), kind, tuple(cell) if isinstance(cell, (list, tuple)) else cell)
            if key in self._keys:
                continue
            self._keys.add(key)
            self.pending.append((now, kind))
            if kind == "triple":
                self.triples_taken += 1
                # taken before its sighting was confirmed (or never seen by the core): it was a spawn too
                self._tri_seen(tuple(cell) if isinstance(cell, (list, tuple)) else cell, now, confirm=True)
                self._cap_check(now)
        if isinstance(hud, bool) or not isinstance(hud, (int, float)) or hud < 0:
            hud = None
        if hud is not None:
            hud = int(hud)
            self.live_t = now
            if self.hud is None:
                self.hud, self.hud_t = hud, now
                if hud >= 10:
                    self.unsure = True      # joined after a score item may already have been taken
                    self.log.append((now, None, hud, "joined late"))
            elif hud > self.hud:
                self._step(self.hud, hud, now)
                self.hud, self.hud_t, self.low = hud, now, None
            elif hud < self.hud:
                if self.low is None or self.low[1] != hud:
                    self.low = (now, hud)
                elif now - self.low[0] >= self.LOW_HOLD_S:
                    self.log.append((now, self.hud, hud, "reference lowered"))
                    self.hud, self.hud_t, self.low = hud, now, None
            else:
                self.low = None
        keep = []
        for t, k in self.pending:
            if now - t <= self.PENDING_S:
                keep.append((t, k))
            elif k in POINTS and not self.decided and not (self.live_t is not None
                                                           and self.live_t >= t + self.LIVE_AFTER_S):
                self.unsure = True          # the HUD was not readable to confirm it
                self.log.append((now, None, None, f"unconfirmed {k}"))
        self.pending = keep

    def _step(self, a, b, now):
        dt = max(0.0, now - (self.hud_t if self.hud_t is not None else now))
        F = min(12, 2 + int(self.FOOD_PER_S * dt))
        d = b - a
        if d <= F:
            return                          # food (a triple on a score of 0-1 too: not a combo item)
        cands = []
        for kind, v in (("extra10", 10), ("extra50", 50)):
            if v <= d <= v + F:
                cands.append(("item", kind))
            lo = 2 * (a + v)
            if not self.fired and lo <= b <= lo + 3 * F:
                cands.append(("combo", kind))
        if a > 0 and 3 * a <= b <= 3 * (a + F) + F:
            cands.append(("triple", None))
        if len(cands) > 1:
            pk = [k for _t, k in self.pending]
            if pk:
                first = pk[0]
                m = [c for c in cands if (c[0] == "triple") == (first == "triple") and (c[1] is None or c[1] == first)]
                if len(m) > 1:
                    # item or combo of the same kind: the combo only when the two before were that kind
                    ck = self.kinds[:2]
                    m2 = [c for c in m if (c[0] == "combo") == (len(self.kinds) == 2 and ck == [c[1]] * 2)]
                    m = m2 or m
                cands = m
        if len(cands) != 1:
            self.unsure = True
            self.log.append((now, a, b, "unreadable step" if not cands else "ambiguous step"))
            return
        what, kind = cands[0]
        self._consume("triple" if what == "triple" else kind)
        self.log.append((now, a, b, what if kind is None else f"{what} {kind}"))
        if what == "triple":
            return
        self.kinds.append(kind)
        if what == "combo":
            self.fired = True
        if self.fired or len(self.kinds) >= 3 or len(set(self.kinds)) > 1:
            self.decided = True

    def _consume(self, kind):
        for i, (_t, k) in enumerate(self.pending):
            if k == kind:
                del self.pending[i]
                return

    def _tri_seen(self, cell, now, confirm=False):
        rec = self._tri.get(cell)
        if rec is None or now - rec[1] > self.TRIPLE_GAP_S:
            rec = self._tri[cell] = [now, now, 0, False]
        rec[1] = now
        rec[2] += 1
        if not rec[3] and (confirm or rec[2] >= self.TRIPLE_CALLS):
            rec[3] = True
            self.triples_spawned += 1

    def _cap_check(self, now):
        if self.cap_t is None and (self.triples_taken >= TRIPLE_CAP or self.triples_spawned >= TRIPLE_CAP):
            self.cap_t = now

    def note_items(self, triple_cells, now):
        """v18.3: the triple cells on the board this call (spawn counter; a sighting counts after TRIPLE_CALLS
        calls, the same cell again after TRIPLE_GAP_S is a new spawn)."""
        for c in triple_cells:
            self._tri_seen(c, now)
        for c in [c for c, r in self._tri.items() if now - r[1] > 2 * self.TRIPLE_GAP_S]:
            del self._tri[c]
        self._cap_check(now)

    def post_cap(self, triple_on_board=False) -> bool:
        """The round's triples are all spent: the 10th was taken, or 10 spawned and none is left on the board."""
        return self.triples_taken >= TRIPLE_CAP or (self.triples_spawned >= TRIPLE_CAP and not triple_on_board)

    # -- query
    def state(self, kind, score, frac, cell=None, max_skips=None, first_skips=None):
        """"complete" (taking ``kind`` fires the combo), "skip" (it would end a live combo and is worth less than
        ``frac`` x the score) or None (take it).  ``max_skips``: once this many distinct items were left for the
        combo, the next one is taken (each untaken item blocks spawns for its 8 s life).

        v18.5 ``first_skips`` (COMBO_X50_V18G, score100m.md section 5.3): while no score item has been eaten this
        round, an extra10 is "skip" for up to this many distinct extra10s, so that the round's first score items,
        and so the combo, are extra50 (an extra50 combo doubles x1.74 on average, an extra10 one x1.58)."""
        if self.decided or self.unsure:
            return None
        ck = (self.kinds + [k for _t, k in self.pending if k in POINTS])[:3]
        if first_skips is not None and not ck and kind == "extra10":
            key = (cell, kind)
            if key in self.skipped_first or len(self.skipped_first) < first_skips:
                self.skipped_first.add(key)
                return "skip"
            return None
        if not ck or len(ck) >= 3 or len(set(ck)) > 1:
            return None
        if kind == ck[0]:
            return "complete" if len(ck) == 2 else None
        if isinstance(score, (int, float)) and POINTS[kind] < frac * score:
            key = (cell, kind)
            if max_skips is not None and key not in self.skipped and len(self.skipped) >= max_skips:
                return None
            self.skipped.add(key)
            return "skip"
        return None


_NO_HUD = object()


# ---------------------------------------------------------------------------------------------- core

class FlowCore:
    """Committed execution-robust route planner.  ``decide(...)`` once per frame on the forecast state."""

    combo_inputs = True     # v18.2: decide() takes hud_score= and taken= (the controller passes them when set)

    def __init__(self, params: Optional[CoreParams] = None, combo: Optional[ComboRound] = None):
        self.p = params or CoreParams()
        self._combo_given = combo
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
        # v18.2 (COMBO_ROUND_V18C): the round's combo state (see ComboRound); kept by reset() when one was given
        self.combo = self._combo_given if getattr(self, "_combo_given", None) is not None else ComboRound()
        self._rc_key = None             # v18.2 (TIER_RECHECK_V18C): (head cell, heading) of the last re-check
        self._score_seen: dict = {}     # score item cell index -> kind, last call
        self._feed_seen: dict = {}      # v18.3: the same for the round feed (_combo_feed)
        self._level = None
        self._items_now: dict = {}      # cell index -> (kind, remaining) of this call
        # v18.3 part B
        self._timing: dict = {}         # (a) {latency_ms, jitter_ms, base_tick_ms} from the controller (timing_dict)
        self._gate_memo: dict = {}      # (a) lightning cell -> (level, open): decided once per item and level
        self._sv = 0                    # (b) survival level of this decision
        self._postcap = False           # (b) the round's triples are spent
        self._relax_now = frozenset()   # (b) relaxed targets of this decision (for _end_ok)
        self._tl = None                 # (e) (HUD clock value, first seen, level)
        self._lvc = None                # v18.5 (CLOCK_FALLBACK_V18G): [level, level end estimate, "start" / "clock"]
        self._lv_cand = None            # v18.5: (another level number, first seen)
        self._x50_off = False           # v18.5: this decision ignores the extra50-combo skips (no safe move with them)
        self._tri_bank: dict = {}       # v18.5 (TRIPLE_BANK_V18G): (triple cell, level) -> food cells banked on its way
        self._guard = False             # (e) the level-end meal guard is on for this decision
        self._pair = None               # (d3) (item cell, food cell) of a committed food-first order
        self._exit_cache = (None, None)  # (d1) (key, exit_move)
        self._wb = None                 # (d1) (world, body, pending) of this decision
        self._short_goal = None         # v18.6: the targets the current plan was built over
        self._short_miss: set = set()   # v18.6 (SHORT_ORDER_V18H): targets the current plan leaves out

    timing_inputs = True    # v18.3: decide() takes timing= (FlowCore.timing_dict) and time_left= (the HUD clock)

    @staticmethod
    def timing_dict(t) -> dict:
        """v18.3 (SPEED_GATE_V18D): {latency_ms, jitter_ms, base_tick_ms} from a FlowTiming (missing keys = unknown).
        ``jitter_ms`` is the per-cell arrival jitter: ``t.cell_jitter_ms`` when the timing provides it (median |raw -
        smoothed| over ~30 cells), else the median absolute deviation of this level's
        steady per-cell intervals / sqrt 2 (an interval is the difference of two arrivals).  ``base_tick_ms`` is the
        un-boosted tick (the lightning's revert factor taken out).  Never raises."""
        out = {}
        if t is None:
            return out
        try:
            v = getattr(t, "latency_ms", None)
            if isinstance(v, (int, float)) and v > 0:
                out["latency_ms"] = float(v)
        except Exception:
            pass
        try:
            T = getattr(t, "tick_ms", None)
            rv = getattr(t, "_speed_revert", None)
            if isinstance(T, (int, float)) and T > 0:
                out["base_tick_ms"] = float(T) * (float(rv[1]) if rv is not None else 1.0)
        except Exception:
            pass
        try:
            j = getattr(t, "cell_jitter_ms", None)
            if isinstance(j, (int, float)) and j >= 0:
                out["jitter_ms"] = float(j)
            else:
                xs = [float(x) for x in list(getattr(t, "_steady_ticks", None) or ())[-30:]]
                if len(xs) >= 8:
                    xs.sort()
                    m = xs[len(xs) // 2]
                    dev = sorted(abs(x - m) for x in xs)
                    out["jitter_ms"] = dev[len(dev) // 2] / 1.4142
        except Exception:
            pass
        return out

    # ------------------------------------------------------------------ public entry
    def decide(self, width: int, height: int, snake, heading: str, *, obstacles=(), food=(), items=None,
               pending: int = 0, score=None, level=None, tick_s: float = 0.19, now: float = 0.0,
               stall: bool = False, hud_score=_NO_HUD, taken=None, timing=None, time_left=None) -> CoreDecision:
        """``snake`` head first [(x, y)], ``heading`` 'u'/'r'/'d'/'l' at the decision cell, ``items`` {(x, y):
        (kind, remaining_s)}.  ``obstacles`` must already exclude the tail ghost (the controller's job).

        v18.2: ``hud_score`` is the HUD reading alone (None while it is blank; ``score`` may be the controller's
        estimate then) and ``taken`` the item tracker's recent pickups [(t, kind, cell)]; both feed the round's
        combo state.  Without ``hud_score`` the ``score`` is read as the HUD; without ``taken`` the pickups are
        inferred from score items vanishing under the snake's front.

        v18.3: ``timing`` = :meth:`timing_dict` of the controller's FlowTiming (the lightning gate) and
        ``time_left`` the HUD level clock in s (the level-end meal guard); both optional."""
        if (self.p.combo and self.p.combo_round) or self.p.survival:
            # every call, also when the decision below is cached: a HUD step or a pickup is never missed
            try:
                self._combo_feed(snake, width, items or {}, score if hud_score is _NO_HUD else hud_score, taken, now)
            except Exception:           # bookkeeping must never stop a decision; unsure = take every item
                self.combo.unsure = True
            try:
                self.combo.note_items([c for c, v in (items or {}).items() if v and v[0] == "triple"], now)
            except Exception:
                pass
        if isinstance(timing, dict):
            self._timing = timing
        self._note_clock(time_left, level, now)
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
                if self._guard:
                    # v18.3 (MEAL_GUARD_V18D): the last seconds of the level clock: a meal now would spawn an item
                    # that the level end wipes (it still counts against the round's budget); the food is avoided
                    blocked.add(i)
                    continue
                grow.add(i)
                targets.append((3, 0, i, "food", INF))
        if p.speed_gate and self._gate_memo:
            cur = {idx(x) for x in items}
            for c in [c for c in self._gate_memo if c not in cur]:
                del self._gate_memo[c]
        for c, (kind, rem) in items.items():
            i = idx(c)
            if i in snake_set:
                continue
            avoid = kind in OBSTACLE_KINDS or (kind == "speed" and not p.speed_any_level and level is not None
                                               and level > p.speed_max_level)
            if kind == "speed" and not avoid and p.speed_never_l5 and (self._gate_level(level) or 0) >= 5:
                avoid = True            # v18.3 (SPEED_NEVER_L5_V18D): never the lightning in L5 (user rule)
            if kind == "speed" and not avoid and p.speed_gate and (
                    (self._postcap and p.postcap_no_speed) or not self._speed_ok(i, level)):
                # v18.3 (SPEED_GATE_V18D): never in L5; L1-L4 only with a reaction margin at the boosted tick; after
                # the round's 10th triple it has no value at all: an obstacle
                avoid = True
            if kind == "freeze" and p.freeze_target and p.score_policy:
                avoid = False           # experiment only (FREEZE_TARGET_V18C, default off)
            if (kind == "speed" and avoid is False and p.spawn_unblock and p.score_policy
                    and length > p.coil_fill * max(1, g.n - len(blocked))):
                # 5: a coiling snake leaves the lightning (5.5 s of x1.43 speed is a real risk when the body fills
                # this much of the board); it is still passable, only not a target
                blocked.discard(i)
                grow.add(i)
                continue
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
                    if not (self._sv >= 2 and not p.survival_triples):
                        targets.append((1, 0, i, kind, rem))
                elif self._sv >= 2 and p.survival_items == "food":
                    # v18.3 (SURVIVAL_V18D): food is the only target (no helmet, score item or scissors chases);
                    # the item stays passable (a growth cell)
                    continue
                elif self._postcap and (kind in POINTS or kind == "shrink" or (kind == "shield" and p.helmet_target)):
                    # v18.3 (SURVIVAL_V18D): the round's triples are spent, so points no longer matter: every item
                    # is a slot-clearer (no combo skip), the scissors first (a shorter snake survives better). The
                    # survival checks (robust 2, open pickup) decide whether it is taken at all
                    targets.append((2, 0 if kind == "shrink" else 1, i, kind, rem))
                elif kind in POINTS:
                    st = self._combo_state(kind, score, i)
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
                elif kind == "shield" and p.helmet_target:
                    # v18.2 (user 2026-12-11): the helmet is a target again: any item on the board blocks spawns
                    # (live v18.1: 14 % of play blocked by untaken helmets). The v18 border blackout that made it
                    # neutral in v18.1 was a perception bug, fixed in v18.1 (BORDER_PER_FRAME_V18 off).
                    targets.append((2, 0, i, kind, rem))
                elif kind == "freeze" and p.freeze_target:
                    targets.append((2, 1, i, kind, rem))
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
    def _combo_feed(self, snake, width, items, hud, taken, now):
        """v18.2: one update of the round's combo state.  Without the tracker's pickups, a score item that left the
        board under the snake's front counts as a pickup (to be confirmed by the HUD step)."""
        if taken is None:
            W = width
            now_cells = {c[1] * W + c[0]: k for c, (k, _r) in items.items() if k in POINTS or k == "triple"}
            front = {c[1] * W + c[0] for c in list(snake)[:8]}
            # v18.3: (x, y) cells, as the tracker reports them (the triple counter keys on the cell)
            seen = getattr(self, "_feed_seen", {})
            taken = [(now, k, (c % W, c // W)) for c, k in seen.items() if now_cells.get(c) != k and c in front]
            self._feed_seen = now_cells     # v18.3: own memory (the v18f _combo_update path keeps _score_seen)
        self.combo.update(hud, taken, now)

    def _combo_state(self, kind, score, cell=None):
        """F5: "complete" (taking it fires the x2 combo), "skip" (it would end a live combo and is worth less than
        combo_frac x the score), or None."""
        p = self.p
        if not p.combo:
            return None
        if p.combo_round:
            return self.combo.state(kind, score, p.combo_frac, cell,
                                    p.combo_max_skips if p.spawn_unblock else None,
                                    p.combo_first_skips if p.combo_x50 and not self._x50_off else None)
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

    # ------------------------------------------------------------------ v18.3 part B helpers
    def _note_clock(self, time_left, level, now):
        """(e) The HUD clock (whole seconds, read about once a second): remember when each value was first seen."""
        if self.p.clock_fallback:
            self._note_level_end(time_left, level, now)
        if isinstance(time_left, bool) or not isinstance(time_left, (int, float)) or time_left < 0:
            if self._tl is not None and (level != self._tl[2] or now - self._tl[1] > 3.0):
                self._tl = None         # a new level, or the clock has not been read for a while
            return
        if self._tl is None or self._tl[0] != time_left or self._tl[2] != level:
            self._tl = (time_left, now, level)

    LEVEL_NEXT_S = 1.5          # v18.5: the next level number is believed after this long (one read is a slip)
    LEVEL_SWITCH_S = 2.5        # v18.5: another level number (not the next one) is believed after this long

    def _note_level_end(self, time_left, level, now):
        """v18.5 (CLOCK_FALLBACK_V18G): the level end estimate. A new level ends LEVEL_S after the first call with its
        HUD level number, once that number has held for LEVEL_NEXT_S (the next level) or LEVEL_SWITCH_S (any other: an
        OCR slip, or the last round's "Nivel 5" still on the hint when this round starts); the round's first level at
        once. Every HUD clock value of that level moves the end to now + the value."""
        if isinstance(level, bool) or not isinstance(level, int) or level not in LEVEL_S:
            return
        lc = self._lvc
        if lc is None:
            lc = self._lvc = [level, now + LEVEL_S[level], "start"]
        elif level != lc[0]:
            cand = getattr(self, "_lv_cand", None)
            if cand is None or cand[0] != level:
                self._lv_cand = (level, now)
                return
            if now - cand[1] < (self.LEVEL_NEXT_S if level == lc[0] + 1 else self.LEVEL_SWITCH_S):
                return
            lc = self._lvc = [level, cand[1] + LEVEL_S[level], "start"]
            self._lv_cand = None
        else:
            self._lv_cand = None
        if (not isinstance(time_left, bool) and isinstance(time_left, (int, float))
                and 0.0 <= time_left <= LEVEL_S[level] + 1.0):
            if lc[2] == "start" and time_left < 3.0 and lc[1] - now > 10.0:
                return                  # the last level's clock (about 0) still on the hint at this level's start
            lc[1], lc[2] = now + float(time_left), "clock"

    def clock_left(self, now, level=None):
        """(e) Estimated level clock left, s (None = unknown): the value counts down from when it was first seen, but
        never more than 1 s below the shown value (the HUD may be read late).  v18.5 (CLOCK_FALLBACK_V18G): with no
        recent clock value, the level end estimate of :meth:`_note_level_end` (for ``level``, when given)."""
        if self._tl is None:
            lc = self._lvc if self.p.clock_fallback else None
            if lc is None or (level is not None and level != lc[0]):
                return None
            left = lc[1] - now
            return left if left >= -2.0 else None
        v, t0, _lv = self._tl
        return max(v - 1.0, v - max(0.0, now - t0))

    def _meal_guard_on(self, now, level):
        p = self.p
        if not p.meal_guard:
            return False
        left = self.clock_left(now, level)
        return left is not None and 0.0 <= left <= p.meal_guard_s

    def _survival_of(self, level, triple_on_board):
        """(b) 0 normal, 1 strict (L4), 2 fully strict (L5, or the round's triples are spent)."""
        p = self.p
        self._postcap = bool(p.survival and self.combo.post_cap(triple_on_board))
        if not p.survival:
            return 0
        if self._postcap or (level is not None and level >= p.survival_level):
            return 2
        if level is not None and level >= p.survival_strict_level:
            return 1
        return 0

    def speed_gate_open(self, level):
        """(a) The lightning may be a target at this level: never from ``speed_never_level`` (user rule); else the
        boosted tick (the level's un-boosted tick / 1.43) must exceed the learned latency + k x the per-cell jitter by
        ``gate_margin_ms``; at L4 the session must also be calm (jitter <= ``l4_noisy_jitter_ms``).  Unknown jitter
        counts as the noisy threshold, unknown latency as the prior.  Level unknown: read from the tick."""
        p = self.p
        ti = self._timing or {}
        T = ti.get("base_tick_ms")
        lv = self._gate_level(level)
        if lv is not None and lv >= min(p.speed_never_level, 5):
            return False
        if not T:
            T = LEVEL_TICK_MS.get(lv, 0.0)
        if not T:
            return False
        L = ti.get("latency_ms") or p.gate_latency_ms
        J = ti.get("jitter_ms")
        J = p.gate_jitter_ms if J is None else J
        if lv is not None and lv >= 4 and J > p.l4_noisy_jitter_ms:
            return False            # L4 lightning (114 ms) only in a calm session
        return T / p.speed_factor - (L + p.gate_jit_k * J) >= p.gate_margin_ms

    def _gate_level(self, level):
        """The level for the lightning rules: the HUD's, else read from the un-boosted tick (None: unknown)."""
        if level is not None:
            return level
        T = (self._timing or {}).get("base_tick_ms")
        if not T:
            return None
        return 5 if T < 158.0 else 4 if T < 165.0 else 3 if T < 173.0 else 2 if T < 184.0 else 1

    def _speed_ok(self, cell, level):
        """(a) The gate, decided once per lightning item and level (no flip-flop while the jitter estimate moves)."""
        m = self._gate_memo.get(cell)
        if m is None or m[0] != level:
            m = self._gate_memo[cell] = (level, self.speed_gate_open(level))
            self.stats["speed_gate_" + ("open" if m[1] else "closed")] = (
                self.stats.get("speed_gate_" + ("open" if m[1] else "closed"), 0) + 1)
        return m[1]

    def _exits(self, w, fb, fp, hd, area_k=0.0):
        """Tail-safe moves out of the head cell of ``(fb, fp)`` (straight and both turns); with ``area_k`` also the
        static region (:meth:`_a0`) at least ``area_k`` x the length."""
        n = 0
        for d in range(4):
            if d == OPP[hd]:
                continue
            r = step(w, fb, fp, d)
            if r is None or not tail_check(w, r[0], r[1])[0]:
                continue
            if area_k and len(r[0]) >= 4:
                a = self._a0(w, r[0]) if self.p.survival_area_static else tail_check(w, r[0], r[1])[1]
                if a < area_k * len(r[0]):
                    continue
            n += 1
        return n

    @staticmethod
    def _a0(w, body):
        """Static region of the head: free cells reachable with the whole body solid (deaths.md "A0"; the
        survival-mode pocket test, 1.5 x the length: deaths.md section 7.1 P7 b)."""
        nb, blocked = w.g.nb, w.blocked
        bs = set(body)
        seen = {body[0]}
        frontier = [body[0]]
        while frontier:
            nxt = []
            for c in frontier:
                for m in nb[c]:
                    if m < 0 or blocked[m] or m in seen or m in bs:
                        continue
                    seen.add(m)
                    nxt.append(m)
            frontier = nxt
        return len(seen) - 1

    def _r1_pocket(self, w, states, lvl):
        """(c) R1_POCKET_V18D: a route that is safe only with on-time keys (robust 1 or 0) ends in a static region
        smaller than ``r1_pocket_area`` x the length: one late or early key there leaves no room (live 101030)."""
        p = self.p
        if not p.r1_pocket or lvl > 1 or (p.short_route and not p.short_safe):
            return False
        fb = states[-1][0]
        return len(fb) >= 4 and self._a0(w, fb) < p.r1_pocket_area * len(fb)

    def _needs_open(self, kind):
        """(a)/(b) Item routes that must end in the open (two tail-safe exits after the pickup, no corner): the
        lightning when the gate is on; in survival every item (triples only when fully strict).

        v18.5: not the lightning on the L1-L3 plain rules (SPEED_L13_V18G); not an extra or a triple in L5 before the
        cap (L5_SCORE_V18G: robust 2 and the pocket test only)."""
        if kind is None or kind == "food":
            return False
        if kind == "speed" and self.p.speed_gate and not self._speed_plain():
            return True
        if self._sv >= 2:
            if self.p.l5_score and not self._postcap and (kind == "triple" or kind in POINTS):
                return False
            return True
        return self._sv == 1 and kind != "triple"

    def _speed_plain(self):
        """v18.5 (SPEED_L13_V18G): the lightning (the gate already open for it: _classify) is routed on the ordinary
        item rules: L1-L3 (``speed_l13_level``), not in survival. L4 and L5 never get here (the gate is closed)."""
        p = self.p
        if not (p.speed_l13 and p.speed_gate) or self._sv:
            return False
        top = min(p.speed_l13_level, p.speed_never_level - 1, 4)
        lv = self._gate_level(self._level)
        if lv is None or lv > top:
            return False
        tl = self._gate_level(None) if (self._timing or {}).get("base_tick_ms") else None
        return tl is None or tl <= top      # a stale or misread HUD level: the measured tick must agree

    def _min_level(self, kind, cell, relax):
        """Lowest route robustness accepted for a target."""
        p = self.p
        base = 0 if cell in relax else 1
        if p.short_route and not p.short_safe:
            # v18.6 (SHORT_ROUTE_V18H): one floor at every level and in survival: a late key is not fatal (a target the
            # progress monitor relaxed: on-time keys); triples outside survival as before (F4); the lightning's
            # reaction gate keeps its own floor off the L1-L3 plain rules
            if kind == "triple" and p.triple_policy and not self._sv:
                return 0
            if kind == "speed" and p.speed_gate and not self._speed_plain():
                return max(base, p.speed_min_level)
            return base
        if self._sv:
            # v18.3 (SURVIVAL_V18D): no robust-1 and no relaxed routes (deaths.md P1, P5: the anti-loop relax bypassed
            # l5_food_level in 104813 and 114029); triples keep robust 1 in the strict (L4) band only
            return 1 if (kind == "triple" and p.triple_policy and self._sv == 1) else 2
        if kind == "speed" and p.speed_gate:
            if self._speed_plain():
                return 1                # v18.5 (SPEED_L13_V18G): the item floor, but never a relaxed robust-0 route
            return max(base, p.speed_min_level)     # v18.3 (SPEED_GATE_V18D): robust routes only (no relax)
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
        if p.spawn_unblock and kind != "shrink":
            n = getattr(self, "_len", 0)
            if n >= p.long_len:
                return False            # 5: a long snake takes a non-scissors item only on a robust-2 route
            if n <= p.short_len:
                return True             # 5: a short snake clears the slot on any robust-1 route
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

    def _paths_to(self, w, sr, target, kind=None):
        """Candidate routes to ``target`` (one per arrival heading), cheapest first: (cost, dirs, cells, t).
        v18.3: ``kind`` (None = unknown, the v18.2 behaviour) drops body-exit arrivals at a food
        (NO_BODY_EXIT_FOOD_V18D) and every body-exit arrival in survival (capped at robust 1)."""
        no_body = kind is not None and ((kind == "food" and self.p.no_body_exit_food) or self._sv > 0)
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
                    if not (self.p.body_exit and self.p.grace_hold) or no_body:
                        continue        # the body straight ahead after the pickup: only an exact turn gets out
                    # v18.2 (BODY_EXIT_V18C): the server holds the fatal straight move until the turn out arrives;
                    # _end_ok demands a tail-safe turn out and caps the route at robust 1 (like a wall exit). Marked
                    # 2: it does not take one of the n cheapest candidate slots of _build (_top)
                    wall_exit = 2
                    cost = best[s] + self.p.mu_late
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

    @staticmethod
    def _top(cands, n):
        """The ``n`` cheapest candidates, plus any v18.2 body-exit candidate (wall_exit == 2) among the cheaper ones:
        those extra arrivals must not push the plain routes out of the slots (223413 at 264.9 s: the only valid food
        route was the 4th candidate)."""
        out, plain = [], 0
        for c in cands:
            if c[4] == 2:
                out.append(c)
                continue
            if plain >= n:
                break
            out.append(c)
            plain += 1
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
        self.last_early_held = True     # v18.2: every early-fatal key of this route is a held wall landing
        self._early_dead = False
        self._early_held = False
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
                            level = min(level, 2 if self._early_held else 1)
                            self.last_early_held = self.last_early_held and self._early_held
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
                    level = min(level, 2 if self._early_held else 1)
                    self.last_early_held = self.last_early_held and self._early_held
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
        r1 = r
        if r is not None:
            r = step(w, r1[0], r1[1], d)
        self._early_dead = r is None
        self._early_held = False
        p = self.p
        if r is None and r1 is not None and p.early_grace and p.grace_hold:
            ahead = w.g.nb[r1[0][0]][d]
            if ahead < 0 or (p.early_grace_body and (p.grace_bars or not w.blocked[ahead])):
                # v18.2 (EARLY_GRACE_V18C): the next straight move runs into the wall, so the server holds it until
                # a turn key arrives (the route's next key or the controller's fatal-straight escape): survivable
                # when a turn out is tail-safe. Walls only by default: live v17 151943 died from an early landing
                # in front of its own body (test_flow_v18.EarlyFatal)
                self._early_held = self._exit_ok(w, r1[0], r1[1], d)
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

    def _end_ok(self, w, states, dirs, kind=None, cell=None):
        """(tail-safe after the last move, level cap from the exit: 3 straight cell free, 1 wall exit, 0 none).

        v18.3 (``kind`` given; None = the v18.2 rule): EXIT_REGION_V18D, the free straight cell earns cap 3 only
        when the state one move straight on is still tail-safe (else the turn-out cap); NO_BODY_EXIT_FOOD_V18D, no
        body exit at a food; SURVIVAL_V18D, the region after the pickup holds ``survival_area`` x the length, items end
        in the open (``_needs_open``: two tail-safe exits) and a relaxed food before the cap may take a wall exit
        with a strict turn out (robust 2)."""
        p = self.p
        if p.short_route and not p.short_safe:
            return self._end_short(w, states, dirs)
        fb, fp = states[-1]
        ok, area, _td = tail_check(w, fb, fp)
        if not ok:
            return False, 0
        hd = dirs[-1]
        strict = kind is not None and self._sv > 0
        if strict and len(fb) >= 4 and (self._a0(w, fb) if p.survival_area_static else area) < p.survival_area * len(fb):
            return False, 0             # (b) pocket: the region after the target is smaller than the snake needs
        if self._needs_open(kind) and self._exits(w, fb, fp, hd) < 2:
            return False, 0             # (a)/(b) a corner or dead end: one exact exit
        a1 = w.g.nb[fb[0]][hd]
        st = step(w, fb, fp, hd)
        if st is not None:
            if kind is not None and p.exit_region and not tail_check(w, st[0], st[1])[0]:
                # (c) P4: straight on after the pickup leads into a dead end: only a turn out gets away
                return (True, 1) if self._exit_ok(w, fb, fp, hd) else (True, 0)
            return True, 3
        if self._grace_exit(w, a1):
            # v18f E2: any fatal straight cell (wall, bar or body) with a tail-safe turn out: the turn is held
            return (True, 2) if self._exit_ok(w, fb, fp, hd) else (True, 0)
        if (a1 < 0 or w.blocked[a1]) and self._exit_ok(w, fb, fp, hd):
            if (strict and kind == "food" and p.survival_wall_relax and not self._postcap and cell is not None
                    and cell in self._relax_now and self._exits(w, fb, fp, hd, p.survival_area) >= 1):
                # (b) a food the progress monitor found blocked (a corner or bar-backed food has no other arrival):
                # the server holds the fatal move at the wall until the turn out, which leads into the open
                return True, 2
            return True, 1
        if (p.body_exit and p.grace_hold and not (kind == "food" and p.no_body_exit_food)
                and self._exit_ok(w, fb, fp, hd)):
            return True, 1              # v18.2 (BODY_EXIT_V18C): the body ahead, a held turn out
        return True, 0

    @staticmethod
    def _escape(w, body, pend):
        """v18.6 (SHORT_ROUTE_V18H): the state has a guaranteed way on: its tail is reachable (time-aware, so the
        snake can follow it) or the reachable free area holds the whole body (growth still pending included)."""
        ok, area, td = tail_check(w, body, pend)
        if ok:
            return True
        if len(body) <= 2:
            return area >= 3
        return td >= 0 or area >= len(body) + pend

    def _end_short(self, w, states, dirs):
        """v18.6 (SHORT_ROUTE_V18H): (escape after the pickup, level cap). Straight on out of the target leads to an
        escape state: cap 3 (a late or early exit key does not matter); only a turn out does: cap 1 (that turn must be
        on time, as a wall turn); no move out does: rejected."""
        fb, fp = states[-1]
        hd = dirs[-1]
        st = step(w, fb, fp, hd)
        if st is not None and self._escape(w, st[0], st[1]):
            return True, 3
        for d in range(4):
            if d == hd or d == OPP[hd]:
                continue
            r = step(w, fb, fp, d)
            if r is not None and self._escape(w, r[0], r[1]):
                return True, 1
        return False, 0

    def _leg(self, w, body, pend, dst):
        """v18.6 (SHORT_ORDER_V18H): time-aware shortest moves from the head of ``(body, pend)`` to ``dst``, and the
        state after them (None when the replayed path crosses its own trail: the estimate then ends there)."""
        nb, blocked = w.g.nb, w.blocked
        n = len(body)
        ct = {c: n - k + pend + 1 for k, c in enumerate(body)}
        neck = body[1] if n > 1 else -1
        par = {body[0]: -1}
        frontier, t = [body[0]], 0
        found = body[0] == dst
        while frontier and not found:
            t += 1
            nxt = []
            for c in frontier:
                for d in range(4):
                    m = nb[c][d]
                    if m < 0 or blocked[m] or m in par or (t == 1 and m == neck):
                        continue
                    v = ct.get(m)
                    if v is not None and t < v:
                        continue
                    par[m] = (c, d)
                    if m == dst:
                        found = True
                        break
                    nxt.append(m)
                if found:
                    break
            frontier = nxt
        if not found or dst == body[0]:
            return None
        dirs = []
        c = dst
        while par[c] != -1:
            c, d = par[c]
            dirs.append(d)
        dirs.reverse()
        b, pp = body, pend
        for d in dirs:
            r = step(w, b, pp, d)
            if r is None:
                return len(dirs), None, None
            b, pp = r[0], r[1]
        return len(dirs), b, pp

    def _short_route(self, w, body, pend, h0, sr, t, tick_s, relax, notes, floor=None):
        """v18.6 (SHORT_ROUTE_V18H): the shortest acceptable route to target ``t`` from search result ``sr`` (one
        candidate per arrival heading, fewest moves first; equal lengths: the more robust, then the cheaper).
        Returns (route or None, a failing late-landing transition to search around or None)."""
        tier, rank, cell, kind, rem = t
        p = self.p
        min_level = self._min_level(kind, cell, relax) if floor is None else floor
        efb = bad_e = None
        cands = sorted(self._paths_to(w, sr, cell, None), key=lambda c: (c[3], c[0]))
        best = None
        bad0 = None
        for cost, dirs, cells, tt, _we in cands:
            if best is not None and tt > best.moves:
                break
            if rem != INF and tt * tick_s > rem - self._item_margin(tt):
                notes.append(f"{kind}: too far ({tt} moves)")
                continue
            states = self._replay(w, body, pend, dirs)
            if states is None:
                notes.append(f"{kind}: replay dies")
                continue
            ok, cap = (self._end_ok(w, states, dirs, kind, cell) if p.short_safe
                       else self._end_short(w, states, dirs))
            if not ok:
                notes.append(f"{kind}: no escape after pickup")
                continue
            lvl, bad = self._robust(w, body, pend, h0, dirs, states)
            lvl = min(lvl, cap)
            if p.short_safe and self._r1_pocket(w, states, lvl):
                notes.append(f"{kind}: robust-1 route into a pocket")
                continue
            if lvl < min_level:
                if lvl == 0 and bad is not None and bad0 is None:
                    bad0 = bad
                notes.append(f"{kind}: not robust")
                continue
            r = Route(cell, kind, tier, [body[0]] + cells, dirs, cost, lvl, len(dirs), _turns(h0, dirs))
            r._h0 = h0
            r._end = states[-1]
            if p.short_safe:
                if (p.score_policy or p.triple_policy) and not self._route_ok(r, kind, rank, cell, relax):
                    notes.append(f"{kind}: not robust enough for an item")
                    continue
                eb_ = getattr(self, "last_early_bad", None)
                held = eb_ is not None and getattr(self, "last_early_held", False) and p.early_grace
                if p.early_fatal_ban and eb_ is not None and (lvl == 1 or (held and lvl == 2)):
                    # v18 early-landing ban: this route is the target's fallback; a route without that turn is
                    # searched for first (the caller bans it)
                    r._held = held
                    if efb is None:
                        efb, bad_e = r, eb_
                    notes.append(f"{kind}: early landing fatal, banned a turn")
                    continue
            if best is None or (r.moves, -r.level, r.cost) < (best.moves, -best.level, best.cost):
                best = r
        if best is None and efb is not None:
            # c (SHORT_SAFE_V18H): only routes with a fatal early landing: the first is kept for this target
            # (``_efb``) and its turn is returned for a search around it
            self._short_efb[cell] = efb
            return None, bad_e
        return best, (None if best is not None else bad0)

    def _short_plan(self, w, first, rest, tick_s):
        """v18.6 (SHORT_ORDER_V18H): the best order of ``rest`` after route ``first``: (triples, targets collected,
        total moves, order) over every permutation; an item counts only when reached before its expiry."""
        best = None
        n0 = 1
        tri0 = 1 if first.kind == "triple" else 0
        b0, p0 = first._end
        for perm in (itertools.permutations(rest) if rest else [()]):
            b, pp, tot, n, tri, order, got = b0, p0, first.moves, n0, tri0, [first.kind], {first.target}
            for tier, rank, cell, kind, rem in perm:
                if b is None:
                    break
                leg = self._leg(w, b, pp, cell)
                if leg is None:
                    continue
                m, b2, p2 = leg
                if rem != INF and ((tot + m) * tick_s * self.p.short_item_ratio + self.p.short_item_slack_s
                                   > rem - self._item_margin(tot + m)):
                    continue        # a later item counts only with room for the real route's extra moves
                tot += m
                n += 1
                tri += kind == "triple"
                order.append(kind)
                got.add(cell)
                b, pp = b2, p2
            k = (-tri, -n, tot)
            if best is None or k < best[0]:
                best = (k, order, got)
        return best

    def _build_short(self, w, body, pend, h0, targets, tick_s, food_cells, banned, relax=frozenset(), rebuild=False):
        """v18.6 (SHORT_ROUTE_V18H, SHORT_ORDER_V18H): the shortest safe route.  Per target, the shortest acceptable
        route of a moves-first search (:meth:`_short_route`); a turn whose late landing is fatal is banned and
        searched around (within ``max_runs``), and when a target still has no route the cost search's routes (other
        shapes, longer) are tried once.  With several targets, the route to the first target of the best order
        (:meth:`_short_plan`); without the order switch, the first target in priority order that has a route.
        Returns (route or None, notes); ``self._short_miss`` = targets left out of the chosen plan."""
        p = self.p
        notes = []
        self._short_miss = set()
        self._short_goal = {t[2] for t in targets}
        self._short_efb = {}
        if not targets:
            return None, notes
        tg = sorted(targets)[:max(1, p.short_max_targets)]
        goal = frozenset(t[2] for t in tg)
        routes = {}
        bans = set(banned)
        runs = 0
        todo = list(tg)
        while todo:
            sr = self._search(w, body, pend, h0, bans, goal, scale=p.short_scale)
            runs += 1
            left, retry = [], False
            for t in todo:
                r, bad = self._short_route(w, body, pend, h0, sr, t, tick_s, relax, notes)
                if r is not None:
                    routes[t[2]] = r
                    continue
                left.append(t)
                if bad is not None and bad not in bans:
                    bans.add(bad)
                    retry = True
                    notes.append(f"{t[3]}: late landing unsafe, banned a turn")
            todo = left
            if not (todo and retry and runs < p.max_runs and self._used_ms() < p.rerun_budget_ms):
                break
        if todo and runs <= p.max_runs and self._used_ms() < p.rerun_budget_ms:
            sr = self._search(w, body, pend, h0, bans, goal)
            self.stats["short_cost_tries"] = self.stats.get("short_cost_tries", 0) + 1
            for t in todo:
                r, _bad = self._short_route(w, body, pend, h0, sr, t, tick_s, relax, notes)
                if r is not None:
                    routes[t[2]] = r
        for t in tg:
            if t[2] not in routes and t[2] in self._short_efb:
                routes[t[2]] = self._short_efb[t[2]]     # c: the early-fatal fallback, as v18.5
                self.stats["early_bans"] = self.stats.get("early_bans", 0) + 1
        weak = [t for t in tg if t[2] in routes and routes[t[2]].level < 2]
        if (weak and p.short_robust_extra > 0 and runs <= p.max_runs + 1
                and self._used_ms() < p.rerun_budget_ms):
            # a robust-1 shortest route: a robust-2+ route of the cost search at most short_robust_extra moves longer
            # replaces it (the landing margin of v18.5's routes for a move or two)
            sr = self._search(w, body, pend, h0, bans, goal)
            for t in weak:
                r2, _bad = self._short_route(w, body, pend, h0, sr, t, tick_s, relax, notes, floor=2)
                if r2 is not None and r2.moves <= routes[t[2]].moves + p.short_robust_extra:
                    routes[t[2]] = r2
                    self.stats["short_robust_swaps"] = self.stats.get("short_robust_swaps", 0) + 1
        if not routes:
            self._short_miss = set(goal)
            return None, notes
        if not (p.short_order and len(tg) > 1):
            for t in tg:
                if t[2] in routes:
                    r = routes[t[2]]
                    self._short_miss = set(goal) - {r.target}
                    return r, notes
        best = None
        for t in tg:
            r = routes.get(t[2])
            if r is None:
                continue
            pl = self._short_plan(w, r, [x for x in tg if x[2] != t[2]], tick_s)
            k = pl[0] + (t[0], t[1])
            if best is None or k < best[0]:
                best = (k, r, pl[1], pl[2])
        k, r, order, got = best
        self.stats["short_orders"] = self.stats.get("short_orders", 0) + 1
        if len(order) > 1:
            r._order = f" (order {', '.join(order)}: {k[2]} moves)"
        self._short_miss = set(goal) - got
        return r, notes

    def _build(self, w, body, pend, h0, targets, tick_s, food_cells, banned, relax=frozenset(), rebuild=False):
        """Best route over the targets in priority order.  Returns (route or None, notes).

        A target in ``relax`` (the progress monitor found it blocked too long) also accepts routes that are safe
        only when every key lands on time.  v18f (``rank_moves``): the acceptable candidates of a target are ranked
        moves first (a more robust route may cost ``robust_extra`` more moves, cost only breaks ties within
        ``rank_band``); with ``detour_cap`` a moves-first search adds the short routes when the cost search found
        only a long detour or nothing."""
        p = self.p
        if p.short_route:
            return self._build_short(w, body, pend, h0, targets, tick_s, food_cells, banned, relax, rebuild)
        if p.short_order:
            return self._build_order(w, body, pend, h0, targets, tick_s, food_cells, banned, relax, rebuild)
        return self._build_v185(w, body, pend, h0, targets, tick_s, food_cells, banned, relax, rebuild)

    def _build_order(self, w, body, pend, h0, targets, tick_s, food_cells, banned, relax=frozenset(),
                     rebuild=False):
        """v18.6 (SHORT_ORDER_V18H without SHORT_ROUTE_V18H): v18.5's route to each target (:meth:`_build_v185` on
        that target alone: its search, floors, exit and early-landing rules), then the order of :meth:`_short_plan`
        over the targets that have one: the route goes to the first target of the order that collects the most
        (triples first) in the fewest moves.  ``self._short_miss`` = targets left out of the chosen plan."""
        p = self.p
        self._short_miss = set()
        self._short_goal = {t[2] for t in targets}
        if len(targets) <= 1:
            r, notes = self._build_v185(w, body, pend, h0, targets, tick_s, food_cells, banned, relax, rebuild)
            if r is None:
                self._short_miss = {t[2] for t in targets}
            return r, notes
        tg = sorted(targets)[:max(1, p.short_max_targets)]
        goal = {t[2] for t in tg}
        routes, notes = {}, []
        for t in tg:
            if self._used_ms() > p.rerun_budget_ms and routes:
                break
            b = set(banned)
            r, n = self._build_v185(w, body, pend, h0, [t], tick_s, food_cells, b, relax, rebuild)
            notes += n
            if r is not None and r.target == t[2]:
                if getattr(r, "_end", None) is None:
                    st = self._replay(w, body, pend, r.dirs)
                    if st is None:
                        continue
                    r._end = st[-1]
                routes[t[2]] = (t, r)
        if not routes:
            self._short_miss = goal
            return None, notes
        best = base = None
        for t, r in routes.values():
            pl = self._short_plan(w, r, [x for x in tg if x[2] != t[2]], tick_s)
            k = pl[0] + (t[0], t[1])
            if base is None or (t[0], t[1]) < base[0][3:]:
                base = (k, r, pl[1], pl[2])
            if best is None or k < best[0]:
                best = (k, r, pl[1], pl[2])
        if best is not base and not (best[0][:2] <= base[0][:2] and best[0][2] <= base[0][2] - p.short_order_gain):
            best = base             # the priority order's first target unless another order is clearly better
        k, r, order, got = best
        self.stats["short_orders"] = self.stats.get("short_orders", 0) + 1
        if len(order) > 1:
            r._order = f" (order {', '.join(order)}: {k[2]} moves)"
        self._short_miss = goal - got
        self._short_goal = goal
        return r, notes

    def _build_v185(self, w, body, pend, h0, targets, tick_s, food_cells, banned, relax=frozenset(), rebuild=False):
        """v18.5's :meth:`_build` (both v18.6 route switches off)."""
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
            cands = self._paths_to(w, sr, cell, kind)
            if not cands:
                notes.append(f"{kind}@{cell}: unreachable")
            for cost, dirs, cells, t, _wall_exit in self._top(cands, 3):
                if t * tick_s > rem - self._item_margin(t):
                    notes.append(f"{kind}: too far ({t} moves)")
                    if p.rank_moves:
                        continue
                    break
                states = self._replay(w, body, pend, dirs)
                if states is None:
                    notes.append(f"{kind}: replay dies")
                    continue
                ok, cap = self._end_ok(w, states, dirs, kind, cell)
                if not ok:
                    notes.append(f"{kind}: tail not reachable after pickup")
                    continue
                lvl, bad = self._robust(w, body, pend, h0, dirs, states)
                lvl = min(lvl, cap)
                if self._r1_pocket(w, states, lvl):
                    notes.append(f"{kind}: robust-1 route into a pocket")
                    continue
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
                eb_ = getattr(self, "last_early_bad", None)
                held = eb_ is not None and getattr(self, "last_early_held", False) and p.early_grace
                bad_e = eb_ if (lvl == 1 or (held and lvl == 2)) else None
                if (p.early_fatal_ban and bad_e is not None and runs < p.max_runs
                        and bad_e not in banned and self._used_ms() < p.rerun_budget_ms):
                    # v18: search around the turn whose early landing is fatal (within the search cap); the first
                    # such route stays the fallback
                    if cell not in early_fb:
                        early_fb[cell] = r
                        r._held = held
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
            if accepted is None and cell in relax and banned and runs < p.max_runs and not self._sv:
                # (v18.3 SURVIVAL_V18D: never in survival: this route ignores the robustness floor)
                # the bans came from on-time-safe turns: search once more without them for this target
                sr0 = self._search(w, body, pend, h0, set(), goal)
                runs += 1
                for cost, dirs, cells, t, _we in self._top(self._paths_to(w, sr0, cell, kind), 2):
                    states = self._replay(w, body, pend, dirs)
                    if states is None or t * tick_s > rem - self._item_margin(t):
                        continue
                    ok, cap = self._end_ok(w, states, dirs, kind, cell)
                    if ok:
                        lvl, _bad = self._robust(w, body, pend, h0, dirs, states)
                        accepted = Route(cell, kind, tier, [body[0]] + cells, dirs, cost, min(lvl, cap), len(dirs),
                                         _turns(h0, dirs))
                        accepted._h0 = h0
                        break
            fb = early_fb.get(cell)
            if fb is not None and (accepted is None or accepted.level < fb.level
                                   or (getattr(fb, "_held", False) and accepted.moves > fb.moves + p.early_extra)):
                # v18.2 (EARLY_GRACE_V18C): a route whose only early-fatal keys land at a wall the server holds
                # (robust 2) beats a search-around detour more than early_extra moves longer (live 223413 at 88-92 s:
                # food 1 move away, a 19-move robust-3 loop won)
                if accepted is not None and getattr(fb, "_held", False) and accepted.level >= fb.level:
                    self.stats["early_held"] = self.stats.get("early_held", 0) + 1
                accepted = fb
            elif fb is not None and accepted is not None and accepted.level >= 2:
                self.stats["early_avoided"] = self.stats.get("early_avoided", 0) + 1
            if accepted is not None:
                if tier < 3 and food_cells and p.exit_food and accepted.second is None:
                    accepted = self._exit_pick(w, body, pend, h0, sr, accepted, rank, rem, tick_s, food_cells,
                                               relax) or accepted
                if tier < 3 and food_cells and runs <= p.bank_max_searches and p.bank:
                    accepted = self._bank(w, body, pend, h0, accepted, rem, tick_s, food_cells, sr, banned) or accepted
                elif (tier < 3 and food_cells and runs <= p.bank_max_searches and p.triple_bank
                      and accepted.kind == "triple" and accepted.second is None and not self._sv):
                    accepted = self._triple_bank(w, body, pend, h0, accepted, rem, tick_s, food_cells, sr,
                                                 banned) or accepted
                if tier < 3 and food_cells and p.pair_order and not rebuild and accepted.second is None:
                    accepted = self._pair_order(w, body, pend, h0, sr, accepted, rem, tick_s, food_cells, targets,
                                                relax) or accepted
                return accepted, notes
            queue.pop(0)
        return None, notes

    def _cands_eval(self, w, body, pend, h0, sr, cell, kind, tier, rank, rem, tick_s, min_level, relax):
        """Acceptable routes to ``cell`` from search result ``sr`` (no bans, no reruns)."""
        out = []
        for cost, dirs, cells, t, _we in self._top(self._paths_to(w, sr, cell, kind), 3):
            if t * tick_s > rem - self._item_margin(t):
                continue
            states = self._replay(w, body, pend, dirs)
            if states is None:
                continue
            ok, cap = self._end_ok(w, states, dirs, kind, cell)
            if not ok:
                continue
            lvl, _bad = self._robust(w, body, pend, h0, dirs, states)
            lvl = min(lvl, cap)
            if lvl < min_level or self._r1_pocket(w, states, lvl):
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

    def _exit_pick(self, w, body, pend, h0, sr, acc, rank, rem, tick_s, food_cells, relax):
        """v18.2 (EXIT_FOOD_V18C): eat sooner after a pickup.  Among the routes to the item (one per arrival
        heading) that arrive in time, are at least as robust as ``acc`` and at most ``exit_extra`` moves longer, the
        one with the fewest moves to the item plus moves from the pickup to the nearest food; ``acc`` on a tie.
        None = keep ``acc``."""
        p = self.p
        cell = acc.target
        gone = frozenset([cell])
        w2 = World(w.g, w.blocked, w.grow - gone, w.shrink - gone)

        def food_moves(states):
            fb, fp = states[-1]
            dm = self._dist_map(w2, fb, fp)
            return min((dm.get(f, 99) for f in food_cells if f != cell), default=99)
        st0 = self._replay(w, body, pend, acc.dirs)
        if st0 is None:
            return None
        best, best_key = acc, (acc.moves + food_moves(st0), acc.moves)
        acc_total = best_key[0]
        # v18.3 (EXIT_WIDE_V18D, ordering.md P2): arrivals up to exit_extra_wide moves longer, but beyond the v18.2
        # band of exit_extra only when the item + food total is at least exit_wide_gain moves shorter
        band = max(p.exit_extra, p.exit_extra_wide) if p.exit_wide else p.exit_extra
        for cost, dirs, cells, t, _we in self._paths_to(w, sr, cell, acc.kind):
            if list(dirs) == list(acc.dirs):
                continue
            if len(dirs) > acc.moves + band or t * tick_s > rem - self._item_margin(t):
                continue
            if self._used_ms() > p.rerun_budget_ms:
                break
            states = self._replay(w, body, pend, dirs)
            if states is None:
                continue
            ok, cap = self._end_ok(w, states, dirs, acc.kind, cell)
            if not ok:
                continue
            lvl, _bad = self._robust(w, body, pend, h0, dirs, states)
            lvl = min(lvl, cap)
            if lvl < acc.level:
                continue
            r = Route(cell, acc.kind, acc.tier, [body[0]] + cells, dirs, cost, lvl, len(dirs), _turns(h0, dirs))
            r._h0 = h0
            if not self._route_ok(r, acc.kind, rank, cell, relax):
                continue
            key = (r.moves + food_moves(states), r.moves)
            if r.moves > acc.moves + p.exit_extra and key[0] > acc_total - p.exit_wide_gain:
                continue
            if key < best_key:
                best, best_key = r, key
        if best is None or best is acc:
            return None
        self.stats["exit_food"] = self.stats.get("exit_food", 0) + 1
        return best

    def _pair_order(self, w, body, pend, h0, sr, acc, rem, tick_s, food_cells, targets, relax):
        """v18.3 (PAIR_ORDER_V18D, ordering.md P3): the food first, then the item, when that is clearly quicker to the
        next productive meal.  Item first costs A = moves to the item + moves item -> food (that meal can spawn);
        food first costs B = moves to the food + moves food -> item + the expected distance from the item to a
        respawned food (the busy meal spawns nothing).  Taken only when A - B >= ``pair_gain`` (>= 0 while the same
        pair is already committed: no flip-flop), the item is reached ``pair_margin_s`` before it expires, the item
        is not a triple, the level is at most ``pair_max_level`` or the snake at most ``pair_max_len`` long (the busy
        meal adds a length), and never in survival.  Returns a food route marked ``then = item`` or None."""
        p = self.p
        I = acc.target
        if (acc.kind == "triple" or self._sv or len(food_cells) != 1 or self._used_ms() > p.pair_max_ms
                or sum(1 for t in targets if t[0] < 3) != 1):
            return None
        lv = self._level
        if not ((lv is not None and lv <= p.pair_max_level) or len(body) <= p.pair_max_len):
            return None
        F = food_cells[0]
        w_noI = World(w.g, w.blocked, w.grow - {I}, w.shrink - {I})
        st0 = self._replay(w, body, pend, acc.dirs)
        if st0 is None:
            return None
        dIF = self._dist_map(w_noI, st0[-1][0], st0[-1][1]).get(F)
        if dIF is None:
            return None
        A = acc.moves + dIF
        foods = self._cands_eval(w, body, pend, h0, sr, F, "food", 3, 0, INF, tick_s,
                                 self._min_level("food", F, relax), relax)
        if not foods:
            return None
        rf = min(foods, key=lambda r: (-r.level, r.moves, r.cost))
        stf = self._replay(w, body, pend, rf.dirs)
        if stf is None:
            return None
        w_noF = World(w.g, w.blocked, w.grow - {F}, w.shrink - {F})
        m2 = self._dist_map(w_noF, stf[-1][0], stf[-1][1]).get(I)
        if m2 is None or (rf.moves + m2) * tick_s > rem - p.pair_margin_s:
            return None
        B = rf.moves + m2 + self._mean_dist(w, I)
        committed = self._pair == (I, F)
        if A - B < (0 if committed else p.pair_gain):
            if committed:
                self._pair = None
            return None
        rf.then = I
        self._pair = (I, F)
        self.stats["pair_order"] = self.stats.get("pair_order", 0) + (0 if committed else 1)
        return rf

    def _mean_dist(self, w, c):
        """Mean static BFS distance from ``c`` to the free cells (where a respawned food lands, on average)."""
        nb, blocked = w.g.nb, w.blocked
        seen = {c: 0}
        frontier, t, tot = [c], 0, 0
        while frontier:
            t += 1
            nxt = []
            for x in frontier:
                for m in nb[x]:
                    if m < 0 or blocked[m] or m in seen:
                        continue
                    seen[m] = t
                    tot += t
                    nxt.append(m)
            frontier = nxt
        return tot / max(1, len(seen) - 1)

    def _bank(self, w, body, pend, h0, item_route, rem, tick_s, food_cells, sr, banned, margin_s=None, kind=None):
        """Two-leg route: food first, then the item, when that costs at most ``bank_extra`` moves.  v18.5: ``margin_s``
        (life left at the arrival, default item_margin_s) and ``kind`` (the end checked as for that target)."""
        p = self.p
        best = None
        margin = p.item_margin_s if margin_s is None else margin_s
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
                if len(dirs) > item_route.moves + p.bank_extra or len(dirs) * tick_s > rem - margin:
                    continue
                full = self._replay(w, body, pend, dirs)
                if full is None:
                    continue
                ok, cap = self._end_ok(w, full, dirs) if kind is None else self._end_ok(w, full, dirs, kind,
                                                                                        item_route.target)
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

    def _triple_bank(self, w, body, pend, h0, item_route, rem, tick_s, food_cells, sr, banned):
        """v18.5 (TRIPLE_BANK_V18G, score100m.md section 5.5): the one exception to NO_BANK_V18C. A triple multiplies
        the score of the moment, so a food eaten on the way counts x3; with a triple up, the meal spawns nothing. Food
        first, then the triple, at most ``bank_extra`` more moves, arriving with ``triple_bank_left_s`` of the triple's
        life left, the end checked as for the triple itself, at most ``triple_bank_max`` foods per triple."""
        p = self.p
        up = {(t[2], self._level) for t in (getattr(self, "_targets_now", None) or ()) if t[3] == "triple"}
        up.add((item_route.target, self._level))
        for c in [c for c in self._tri_bank if c not in up]:
            del self._tri_bank[c]       # that triple is gone (taken, expired or wiped): a new one starts at 0
        done = self._tri_bank.setdefault((item_route.target, self._level), set())
        cells = [f for f in food_cells if f in done or len(done) < p.triple_bank_max]
        if not cells:
            return None
        r = self._bank(w, body, pend, h0, item_route, rem, tick_s, cells, sr, banned,
                       margin_s=max(p.item_margin_s, p.triple_bank_left_s), kind=item_route.kind)
        if r is not None and r.second not in done:
            done.add(r.second)
            self.stats["triple_bank"] = self.stats.get("triple_bank", 0) + 1     # (triple, food) pairs planned
        return r

    def _validate(self, w, body, pend, h0, route: Route, start: int, min_level: int = 1):
        """The remaining route from position ``start``, or None when it is no longer safe."""
        dirs = route.dirs[start:]
        if not dirs:
            return None
        states = self._replay(w, body, pend, dirs)
        if states is None:
            return None
        ok, cap = self._end_ok(w, states, dirs, route.kind, route.target)
        if not ok:
            return None
        lvl, _bad = self._robust(w, body, pend, h0, dirs, states)
        lvl = min(lvl, cap)
        if lvl < min_level:
            return None
        r = Route(route.target, route.kind, route.tier, route.cells[start:], dirs, route.cost, lvl, len(dirs),
                  _turns(h0, dirs), route.second if route.second in route.cells[start + 1:] else None, route.then)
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
            early = True
            if d != h0:
                r2 = step(w, body, pend, h0)
                ahead0 = g.nb[body[0]][h0]
                if (r2 is None and p.fallback_early and p.grace_hold
                        and (p.grace_bars or ahead0 < 0 or not w.blocked[ahead0])):
                    robust = ok             # v18.3: straight on is held by the server: late = on time
                else:
                    r2 = step(w, r2[0], r2[1], d) if r2 is not None else None
                    robust = r2 is not None and tail_check(w, r2[0], r2[1])[0]
                if p.fallback_early:
                    # v18.3 (FALLBACK_EARLY_V18D, deaths.md P6): the key acting one cell early (live 095556: the
                    # "most room" l landed early into a bar); a held wall landing counts as safe (EARLY_GRACE_V18C)
                    early = self._early_ok(w, body, pend, [(body, pend)], 0, d) or self._early_held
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
                        if a is None and p.fallback_early and p.grace_hold:
                            ahead = g.nb[b1[0]][d]
                            if p.grace_bars or ahead < 0 or not w.blocked[ahead]:
                                # v18.3 (FALLBACK_EARLY_V18D): the server holds the fatal straight move until the
                                # turn arrives, so the late variant is the turn on time (as _robust models it; live
                                # 095556: straight to the wall was rated not robust, leaving only the early-fatal l)
                                a = step(w, b1, p1, d2)
                                if a is not None and tail_check(w, a[0], a[1])[0]:
                                    nxt = True
                                    break
                                continue
                        a = step(w, a[0], a[1], d2) if a is not None else None
                        if a is None:
                            continue
                    if tail_check(w, a[0], a[1])[0]:
                        nxt = True
                        break
            tdist = min((abs(b1[0] % g.w - c % g.w) + abs(b1[0] // g.w - c // g.w) for c in targets_cells),
                        default=0)
            cands.append(dict(d=d, ok=ok, robust=robust and nxt, area=area, tail_d=tail_d, run=min(run, 3),
                              straight=d == h0, tdist=tdist, body=b1, early=early))
        if not cands:
            return None, "space", "no legal move"
        rob = [c for c in cands if c["ok"] and c["robust"]]
        if p.fallback_early and rob and any(c["early"] for c in rob):
            rob = [c for c in rob if c["early"]]
        if rob:
            if coil:
                rob.sort(key=lambda c: (-c["tail_d"], -c["area"], not c["straight"]))
                return rob[0], "fallback-tail", "follow the tail (longest path)"
            rob.sort(key=lambda c: (-c["area"], -c["run"], c["tdist"], not c["straight"]))
            return rob[0], "fallback-room", "robust move with the most room"
        safe = [c for c in cands if c["ok"]]
        if safe:
            safe.sort(key=lambda c: (not c["robust"], not c["early"], -c["run"], -c["area"], not c["straight"]))
            return safe[0], "fallback-nonrobust", "no robust move; tail reachable"
        cands.sort(key=lambda c: (-c["area"], -c["run"]))
        return cands[0], "space", "nothing keeps the tail reachable; max area"

    # ------------------------------------------------------------------ decision
    def _decide(self, g, snake, h0, obstacles, food, items, pending, score, level, tick_s, now, stall):
        """v18.3: the survival level and the level-end meal guard for this call around :meth:`_decide1`; a guarded
        decision that finds no robust tail-safe move is made again with the food allowed (the meal may be needed to
        survive)."""
        tri_on = any(v and v[0] == "triple" for v in items.values())
        self._sv = self._survival_of(level, tri_on)
        self._guard = bool(food) and self._meal_guard_on(now, level)
        dec = self._decide1(g, snake, h0, obstacles, food, items, pending, score, level, tick_s, now, stall)
        if self._guard and dec.mode not in ("route", "fallback-room", "fallback-tail"):
            self.stats["meal_guard_released"] = self.stats.get("meal_guard_released", 0) + 1
            self._guard = False
            self._cache_key = None
            dec = self._decide1(g, snake, h0, obstacles, food, items, pending, score, level, tick_s, now, stall)
        elif self._guard:
            self.stats["meal_guard"] = self.stats.get("meal_guard", 0) + 1
            dec.reason += " (level-end meal guard)"
        if (dec.mode not in ("route", "fallback-room", "fallback-tail") and self.p.combo_x50
                and self.combo.skipped_first and any(v and v[0] == "extra10" for v in items.values())):
            # v18.5 (COMBO_X50_V18G): an extra10 left for the extra50 combo is a wall to the core; with no robust
            # tail-safe move the decision is made again with it a target (it may be the way out)
            self._x50_off = True
            self._cache_key = None
            try:
                dec = self._decide1(g, snake, h0, obstacles, food, items, pending, score, level, tick_s, now, stall)
            finally:
                self._x50_off = False
            self.stats["combo_x50_released"] = self.stats.get("combo_x50_released", 0) + 1
        dec.survival = self._sv
        return dec

    def _decide1(self, g, snake, h0, obstacles, food, items, pending, score, level, tick_s, now, stall):
        W = g.w
        body = tuple(c[1] * W + c[0] for c in snake)
        bset = set(body)
        self._level = level
        self._len = len(body)
        if self.p.combo and not self.p.combo_round:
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
        self._relax_now = relax
        self._wb = (w, body, pending)
        self._targets_now = targets
        min_keep = 0 if route is not None and route.target in relax else 1
        if route is not None and (self._sv or (route.kind == "speed" and self.p.speed_gate)):
            min_keep = self._min_level(route.kind, route.target, relax)     # v18.3: the floor it was accepted at
        if self._pair is not None and (self._pair[0] not in target_cells or self._pair[1] not in target_cells):
            self._pair = None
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
        if event is None and kept is not None and self.p.tier_recheck and not self._postcap:
            # (v18.3: after the cap the items are slot-clearers only: a kept food route is not dropped for one)
            rc = self._recheck_tiers(w, body, pending, h0, kept, targets, tick_s, relax)
            if rc is not None:
                self.route = rc
                self.stats["replans"]["recheck"] = self.stats["replans"].get("recheck", 0) + 1
                return self._emit(g, rc, "route", f"{rc.kind} at {self._xy(g, rc.target)} in {rc.moves} moves, "
                                  f"{rc.turns} turns, robust {rc.level} (re-check)", "recheck")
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
                              f"{new.turns} turns, robust {new.level}" + (" (food banked)" if new.second else "")
                              + getattr(new, "_order", ""),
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

    def _recheck_tiers(self, w, body, pending, h0, kept, targets, tick_s, relax):
        """v18.2 (TIER_RECHECK_V18C): while a route is kept and an item of a higher tier than its target is on the
        board, one build for those items per new head cell (no reruns: one search).  v18.1 looked at an item only
        when it appeared; one that failed that first build (unreachable, too far) was never looked at again while
        the food route was kept (live 223413 at 265-270 s: a triple 2-3 moves from the head expired behind a
        43-move food route).  The new route replaces the kept one when it reaches a higher-tier target."""
        p = self.p
        if p.short_order:
            return self._recheck_short(w, body, pending, h0, kept, targets, tick_s, relax)
        higher = [t for t in targets if t[0] < kept.tier and t[2] != kept.target]
        if self._pair is not None and kept.kind == "food" and kept.target == self._pair[1]:
            higher = [t for t in higher if t[2] != self._pair[0]]   # v18.3 (PAIR_ORDER_V18D): the food first
        if not higher:
            return None
        key = (body[0], h0)
        if key == self._rc_key or self._used_ms() > p.recheck_max_ms:
            return None
        self._rc_key = key
        saved = p.max_runs
        p.max_runs = 1
        try:
            new, _notes = self._build(w, body, pending, h0, higher, tick_s, [] if p.bank else self._food_now, set(),
                                      relax, rebuild=True)
        finally:
            p.max_runs = saved
        self.stats["rechecks"] = self.stats.get("rechecks", 0) + 1
        if new is not None and new.tier < kept.tier:
            if RECHECK_VALIDATE_V18E and not self._kept_next_cell(w, body, pending, new, relax):
                self.stats["recheck_vetoes"] = self.stats.get("recheck_vetoes", 0) + 1
                return None
            return new
        return None

    def _recheck_short(self, w, body, pending, h0, kept, targets, tick_s, relax):
        """v18.6 (SHORT_ORDER_V18H): the re-check of TIER_RECHECK_V18C for the ordered plan: while a target is on the
        board that the kept plan left out (unreachable or too far then) or did not know (it appeared since), one full
        build per new head cell; its route replaces the kept one when its plan collects more targets and it passes
        the one-cell-later keep check of RECHECK_VALIDATE_V18E."""
        p = self.p
        miss = getattr(self, "_short_miss", set())
        goal = getattr(self, "_short_goal", None)
        cur = {t[2] for t in targets}
        fresh = (cur - goal) if goal is not None else set()
        if not ((miss & cur) or fresh) or kept.target in miss:
            return None
        key = (body[0], h0)
        if key == self._rc_key or self._used_ms() > p.recheck_max_ms:
            return None
        self._rc_key = key
        n_kept = len(cur - miss - fresh)
        saved = p.max_runs
        p.max_runs = 1
        try:
            new, _notes = self._build(w, body, pending, h0, targets, tick_s, self._food_now, set(), relax,
                                      rebuild=True)
        finally:
            p.max_runs = saved
        self.stats["rechecks"] = self.stats.get("rechecks", 0) + 1
        if new is not None and new.target != kept.target and len(cur - self._short_miss) > n_kept:
            if RECHECK_VALIDATE_V18E and not self._kept_next_cell(w, body, pending, new, relax):
                self.stats["recheck_vetoes"] = self.stats.get("recheck_vetoes", 0) + 1
            else:
                return new
        if new is not None and new.target == kept.target:
            return None             # the kept target still comes first: the new plan (goal, left-out) is adopted
        self._short_miss, self._short_goal = miss, goal
        return None

    def _kept_next_cell(self, w, body, pending, r, relax):
        """v18.4 (RECHECK_VALIDATE_V18E): ``r`` is still kept one cell later: the body stepped along its first move
        passes ``_validate`` from index 1 at the floor the keep check applies then (min_keep).  A one-move route ends
        on its target and needs no keep check."""
        if len(r.dirs) <= 1:
            return True
        st = step(w, body, pending, r.dirs[0])
        if st is None:
            return False
        min_keep = 0 if r.target in relax else 1
        if self._sv or (r.kind == "speed" and self.p.speed_gate):
            min_keep = self._min_level(r.kind, r.target, relax)
        return self._validate(w, st[0], st[1], r.dirs[0], r, 1, min_keep) is not None

    def _rebuild_cell(self, w, body, pending, h0, route, kept, target_cells, tick_s, relax):
        """E3: once per new head cell, a fresh build for the kept route's target (one cost search, plus the
        moves-first search when needed); the new route replaces the kept one when it is at least ``keep_moves``
        moves shorter and robust 1 or better.  Skipped when it cannot win (the kept route is within ``keep_moves``
        of the time-aware distance), for banked two-leg routes, and when the decision is already slow."""
        p = self.p
        key = (body[0], h0)
        if not (p.rebuild_cell or (p.short_route and SHORT_REBUILD_V18H)) or key == self._e3_key:
            return None
        self._e3_key = key
        tgt = target_cells.get(route.target)
        d = self._dist.get(route.target)
        if (tgt is None or d is None or kept.second is not None or kept.moves < d + p.keep_moves
                or self._used_ms() > p.rebuild_max_ms):
            return None
        saved = p.max_runs
        p.max_runs = 1
        miss = getattr(self, "_short_miss", set())
        goal = getattr(self, "_short_goal", None)
        try:
            new, _notes = self._build(w, body, pending, h0, [tgt], tick_s, [], set(), relax, rebuild=True)
        finally:
            p.max_runs = saved
            self._short_miss, self._short_goal = miss, goal     # v18.6: a one-target rebuild leaves the plan as it was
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
        if r.then is not None:
            why += " (food first, then the item)"
        dec = CoreDecision(DIRS[d0], chain, [self._xy(g, c) for c in r.cells[1:]], keys, mode, why,
                           self._xy(g, r.target), r.kind, r.level, event)
        if self.p.pickup_exit:
            try:
                dec.exit_move = self._exit_move(g, r)
            except Exception:           # diagnostics-grade extra: never stop a decision
                dec.exit_move = None
        return dec

    def _exit_move(self, g, r):
        """v18.3 (PICKUP_EXIT_V18D, ordering.md P1): the first move after the pickup at the end of ``r``: among the
        tail-safe moves out of the target cell, the one with the fewest moves to the next target (the nearest food
        after an item; the top item target after a food), straight on a tie.  Emitted only when it is a turn whose
        one-cell-late landing is alive and tail-safe (the server's grace hold counts); ``early_safe`` tells whether
        it may also land a cell early (before the target: the target is then missed).  See CoreDecision.exit_move."""
        if self._wb is None or not r.dirs:
            return None
        w, body, pend = self._wb
        if r.kind == "food":
            nxt = [t[2] for t in getattr(self, "_targets_now", ()) if t[0] < 3 and t[2] != r.target]
        else:
            nxt = [f for f in self._food_now if f != r.target]
        if not nxt:
            return None
        nc = nxt[0]
        key = (body, pend, tuple(r.dirs), nc)
        if self._exit_cache[0] == key:
            return self._exit_cache[1]
        em = None
        states = self._replay(w, body, pend, r.dirs)
        if states is not None:
            p = self.p
            fb, fp = states[-1]
            hd = r.dirs[-1]
            best = None
            for d in range(4):
                if d == OPP[hd]:
                    continue
                st = step(w, fb, fp, d)
                if st is None or not tail_check(w, st[0], st[1])[0]:
                    continue
                dn = self._dist_map(w, st[0], st[1]).get(nc)
                k = (dn if dn is not None else 999, d != hd)
                if best is None or k < best[0]:
                    best = (k, d)
            if best is not None and best[1] != hd and best[0][0] < 999:
                d = best[1]
                prev = r.dirs[-2] if len(r.dirs) >= 2 else r._h0
                chained = r.dirs[-1] != prev
                s1 = step(w, fb, fp, hd)
                if s1 is None:
                    ahead = w.g.nb[fb[0]][hd]
                    late_ok = p.grace_hold and (p.grace_bars or ahead < 0 or not w.blocked[ahead])
                else:
                    s2 = step(w, s1[0], s1[1], d)
                    late_ok = s2 is not None and tail_check(w, s2[0], s2[1])[0]
                if late_ok and chained:
                    # the pair's first key (the turn into the target) late: one more cell straight, then both turns
                    pb, pp = states[-2]
                    x = step(w, pb, pp, prev)
                    if x is not None:
                        x = step(w, x[0], x[1], hd)
                        x = step(w, x[0], x[1], d) if x is not None else None
                        late_ok = x is not None and tail_check(w, x[0], x[1])[0]
                if late_ok:
                    early_ok = True if chained else bool(self._early_ok(w, body, pend, states, len(r.dirs), d)
                                                         or self._early_held)
                    em = {"cell": self._xy(g, r.target), "dir": DIRS[d], "chained": chained, "late_safe": True,
                          "early_safe": early_ok, "next": self._xy(g, nc), "next_moves": best[0][0],
                          "kind": r.kind}
        self._exit_cache = (key, em)
        return em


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
