"""v14 decision layer for the IQOS Maze: time-indexed safe-path search (Ms. Pac-Man bot techniques).

Drop-in replacement of ``JunctionMazePlanner.choose`` (same facade: belief/sanitize hook, ``cfg``, ``last_route``,
``legacy`` tour attributes for the controller's pre-send).  Selected by ``Controller.MAZE_PLANNER = 'v14'``.

Established techniques used (design only, no code copied):
  * ghost arrival-time / reachable-position analysis by PATH distance (walls and tunnels), per flame, heading aware
    (flames do not reverse: live 0.73 % of moves) -- "safe junction" reasoning of Bom, Henken & Wiering (2013):
    a move is safe when the player can keep reaching cells strictly before any flame can be there;
  * worst case over every non-reversing flame route for the near horizon (HARD): backward-induction
    survivability V_t over the time-expanded maze graph (exact for that flame model, no saturating flood:
    a flame that went past a cell cannot be back there before it loops round);
  * calibrated stochastic flame model (Markov chain over (cell, heading), live-measured chase bias near the player,
    speed ratio per board) for the longer horizon (SOFT): expected-death cost per path (Pepels & Winands 2012
    Ms. Pac-Man MCTS use the same kind of ghost model in their playouts; here it is propagated analytically, which
    is cheaper than playouts in Python);
  * depth-limited search over junction decisions (corridors are followed, dead ends are walked out) maximising
    expected value: edible flames (top priority) > survival (death cost) > power-ups by ability > dots, with a
    finish-the-segment / no-stragglers term so areas are not left half eaten;
  * power-up semantics: freeze (flames edible + stationary), flameHunter (edible, random, half speed), speed
    (player 1.55x), shield/magnet/goldRush (small values; shield is never treated as protection);
  * commitment: bonus for continuing the previous plan, reversal cost (input latency), so no ping-pong.
"""
from __future__ import annotations

import copy
import math
import os
_DBG = bool(os.environ.get("V14_DBG"))
import time
from typing import Optional

import numpy as np

from .junction_planner import JunctionMazePlanner
from .maze import MazeState
from .model import Direction, Plan

__all__ = ["V14MazePlanner", "V14Config"]

_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
_DIDX = {d: i for i, d in enumerate(_DIRS)}
_REV = (2, 3, 0, 1)
_DXY = ((0, -1), (1, 0), (0, 1), (-1, 0))


class V14Config:
    h_hard: int = 12            # worst-case (non-reversing flames) survivability horizon, ticks after the landing
    h_strict: int = 4           # worst-case failures this early are never accepted (while any alternative exists)
    occ_w: float = 0.6          # death-cost fraction for a worst-case failure at tick t (scaled (Hh+1-t)/Hh)
    h_soft: int = 34            # stochastic model / search horizon, ticks
    max_decisions: int = 5      # junction decisions per path
    max_steps: int = 2600       # corridor-step budget per call
    margin: int = 1             # extra ticks a flame cell stays occupied (timing / latency jitter)
    speed_slack_lo: float = 0.10
    speed_slack_hi: float = 0.06
    rev_first_near: int = 4     # flames this close (walking) may reverse on their first step (worst case)
    p_chase: float = 0.40       # live calibration (calib_flames.py)
    chase_range: int = 10
    # rev5: live flames chase by MANHATTAN distance
    # to the player at ANY range (where BFS-greedy and straight-line-greedy exits differ they take the straight-line
    # one 58% vs 36%; Manhattan-only fit per level L1..L5 0.32/0.38/0.46/0.48/0.60, distance-independent).
    # chase_man: the soft (stochastic) flame model uses that instead of BFS-greedy within chase_range.
    chase_man: bool = False
    p_man: dict = {(21, 15): 0.35, (23, 15): 0.46, (23, 17): 0.48, (25, 17): 0.60}
    # rev5 life-start latency: at a level start / respawn the player stands until its first key acts (live: first
    # observed move ~0.3 s after the first key, flames already running) and the NEXT key cannot act before the start
    # is observed (live: missed first turns, L5 start deaths 13/38). While the player has not moved in this life the
    # lethal flames are advanced by this many seconds more (worst case and soft model). 0 = off.
    idle_ex_s: float = 0.25        # rev5 default (rev5h screens 301:401 + 401:501: GO 69 vs 71, deaths 348 vs 359)
    # rev5 life-start commitment: while the player has not moved in this life, the search cannot turn at a junction
    # reached in the first idle_straight ticks (the second key acts only after the start was observed: live missed
    # first turns, e.g. 20261208T162340124Z / 180119382Z L5 starts); it goes straight on where it can. 0 = off.
    idle_straight: int = 2         # rev5 default (with idle_ex_s)
    # rev5 life-start strictness: while the player has not moved in this life, worst-case failures up to this tick
    # are pruned like h_strict ones (falls back to the relaxed pass when nothing survives). Live/rev5h: at the L5
    # start the bot walked into the 3-cell bottom-row pocket next to the start (dots there) and the far flame
    # closed it (20261208T134517871Z, 2 deaths in 5 s). 0 = off (h_strict only).
    idle_strict: int = 0
    gamma: float = 0.985
    dot: float = 0.0            # dots are valued through the time-to-clear (tour) cost
    orb: float = 0.5            # v14b: speedhunt's 2.0 kept out (sim seeds 113-124: +7 deaths with orb 2.0)
    death: float = 250.0        # value of a life in dot units (ticks); rev3: 150 -> 250
    eat: float = 70.0           # edible flame
    dist_w: float = 0.6         # leaf: walking distance to the first uneaten dot of the global tour order
    seg_w: float = 1.0          # leaf: per corridor/pocket segment still holding dots
    clear_bonus: float = 40.0   # leaf: every dot of the level eaten
    w_time: float = 1.0         # value of one tick (dot units): collection = minimise time-to-clear
    back_w: float = 4.0         # leaf: come-back cost per skipped order dot at the entry
    order_k: int = 6            # leaf: first K uneaten order dots considered
    hot_r: int = 7              # leaf: order dots within this walking distance of a lethal flame are 'hot'
    hot_w: float = 0.0
    tour_evals: int = 400       # 2-opt / Or-opt move evaluations per call (anytime tour improvement)
    tour_nn: int = 6
    rev_cost: float = 5.0       # reversing the heading (input latency)
    commit: float = 5.0         # continuing the previous plan
    soft_kappa: float = 1.0     # scale of the stochastic per-tick collision probability
    edible_total: dict = {"freeze": 6.5, "flameHunter": 5.5, "edible?": 5.0}
    eat_margin_s: float = 0.6   # contact must happen this long before the estimated end of the edible window
    effect_s: dict = {"freeze": 9.5, "flameHunter": 6.6}   # rev2 spec: hunt windows (10.3 s / 7.4 s effects)
    commit_hold: bool = False    # v14b: keep the previous route until a worst-case violation or a clear gain
    commit_fail: int = 6        # ... switch when the committed route's worst case fails within this many ticks
    commit_margin_rev: float = 40.0   # ... or another route is better by this much (switch = reversal)
    commit_margin: float = 15.0       # ... (switch = other turn)
    rev_lock_s: float = 0.0     # v14b (review F2): no second reversal within this time unless the best
                                #   non-reversing option fails the worst case by tick h_strict + 2
    rev_lock_hunt: float = 0.0      # ... a reversal that gains this much while edible flames are huntable passes
    # v19.5m3 fix B (anti-jiggle; live rec 20261214T204018035Z L2 t=141.0-148.6: 21 alternating u/d keys in 7.6 s at
    # (7,1)-(7,3), 11 dots, no flame on the board, a utility icon up (so no calm_follow), nothing eaten). The leaf
    # search plans from the 1-tick forecast cell, so at this near-tie fork the reverse of the current heading won by
    # 1-2 points on every call ("down -33.0" vs "right -34.0" heading up, "up -41.0" vs "left -42.7" heading down; the
    # open-loop replay of the recording reproduces every candidate) and nothing damped it (commit_hold / rev_lock_s off
    # since v14b). Lock: no second reversal within jiggle_lock_s of the first while the board is CALM for it -- the
    # best non-reversing move is worst-case safe over the whole horizon and survives with p >= 0.98 (calm_follow's
    # test) -- unless the reversal gains >= jiggle_margin. Not during the end sweep or while an edible flame is
    # huntable. A reversal re-decided within 0.6 s (key latency) is the same reversal. Danger (a non-calm
    # alternative) and the diamond must-take (applied later) are never overridden.
    # GATE (seeds 1-150, rec-archive-maze pool, 1.0 s vs off): rev10h deaths 153 -> 165, early clears 4 -> 11,
    # game-overs 22 -> 20; rev5h deaths 253 -> 237, game-overs 48 -> 42, early 8 -> 6. It raised deaths and early
    # clears on rev10h, so it is NOT kept: off by default (0.0 = v16.12, the code is inert).
    jiggle_lock_s: float = 0.0      # 0 = off (v16.12); 1.0 = the gated lock
    jiggle_margin: float = 25.0     # value points (the jiggle's ties were 1-2 points; icon / threat swings are larger)
    respawn_warn_s: float = 999.0     # v14b (review F3): eaten flame's home is lethal from t_eat + this ...
    respawn_max_s: float = 16.0     # ... until it is seen again or this long after the eat
    respawn_ex: int = 2             # ... seeded this many ticks early (~3 cells clearance with lag)
    max_sources: int = 99           # v14b (review F5d): more single-cell lethal sources -> merged into one blob
    excursion_t: int = 0        # v14b: first-leg mid-corridor turn-back branches up to this tick (0 = off)
    excursion_budget: int = 90  # ... search steps per branch
    excursion_total: int = 180  # ... and per first move in total (it starved the forward search: fewer hunts)
    heading_gate: bool = False   # v14b (review F1): heading only from a current, uncrowded track of <= 2 cells
    lastdot_ctg: bool = False   # live fix: time-to-clear also from the last dot eaten (overshoot)
    best_first: bool = False    # live fix: expand siblings toward the next order dot first
    calm_follow: bool = False   # live fix: no threat within calm_dist, no hunt, no icon -> follow the dot order
    calm_dist: int = 10
    calm_keep: int = 6          # keep the calm target unless the order head is this much nearer
    prefix_calm: bool = True    # fix1c: prefix leaves only with no edible target and no lethal flame within 16 steps
    prefix_clear: int = 999      # dot-cell candidate leaves past the hard horizon only this far from lethal flames
    rev_memory_s: float = 0.0   # v14b (review F1): a flame whose heading flipped this recently is omni (first step)
    tailer_range: int = 4       # v14b: lethal flame behind the player, heading at it, within this walking distance
    tailer_speed: float = 0.9   # ... and at least this speed ratio -> treated as one tick closer
    tailer_ticks: int = 0
    wrap_margin: int = 0        # v14b: extra worst-case margin on corridors containing a wrap-tunnel mouth
    speed_table: dict = {(21, 15): 0.80, (23, 15): 0.86, (23, 17): 0.94, (25, 17): 0.98}
    # speed hunt -- PURSUIT of MOVING edible flames:
    # closed-loop chase credit p = pursuit_p0 * pursuit_g ** (t + T), T = D(v, flame) / (1 - pursuit_close * s_e),
    # only when t + T fits the flame's remaining edible ticks minus pursuit_margin. Max with the Markov table.
    pursuit: bool = False
    pursuit_p0: float = 0.75
    pursuit_g: float = 0.92
    pursuit_margin: float = 4.0
    pursuit_close: float = 0.5
    edible_speed: float = 0.5
    # speed hunt -- DIAMONDS: goldRush ("Scor x3") worth 45 while the icon is alive (8.3 s - 0.4 s from first
    # sight); icon value of every kind only counts at path ticks <= its remaining life.
    # v16 DIAMOND-FIRST (live HUD, rec 20261207T152016022Z): the goldRush "Scor x3" pickup multiplies the WHOLE game
    # total by 3. Its value dwarfs dots / flames / clears; it is valued at ``gold`` and a path that takes it may
    # carry soft death risk up to about gold / (gold + death) and is exempt from the strict worst-case filter
    # (its occupancy penalty is scaled by gold_occ); icon life (live ~8.3-8.4 s) is enforced for it.
    gold_life_s: float = 8.3    # rev6 (rev5 7.9); diamond visible ~7.8-8.1 s (blink in the last 2 s): plan with ~7.5 s (margin 0.4)
    icon_cycle: float = 50.0    # rev3: 15 -> 50; v16: every icon pickup frees the single icon slot (next spawn 3 s after it is gone)
    # v16 LEVEL CLOCK + ICON FARMING (HUD: at clock 0 with dots left the game simply advances; no life, no penalty;
    # icons spawn purely by time). Clock = board first-seen time + limit by board size (vision has no HUD timer).
    farm: bool = True
    net_dots: int = 15          # endgame safety net (analyzer): <= this many dots, ...
    net_flame: int = 8          # ... no lethal flame within this many steps, ...
    net_idle_s: float = 3.0     # ... nothing eaten for this long -> walk the BFS shortest path to the nearest dot
    farm_k: int = 3             # with <= this many dots left, stop finishing them and farm icons until the clock ends
    farm_clear_pen: float = 400.0   # eating the last dot while farming / while a diamond is up
    farm_near_pen: float = 60.0     # farming: passing within 2 cells of the LAST farm dot early in the path
    farm_near_r: int = 2            # rev3: (configurable radius / path prefix; +1 / x1.6 under speed)
    farm_near_n: int = 10
    center_w: float = 1.0       # farming: prefer cells with a low mean distance to every open cell (icon spawns)
    farm_safe_w: float = 0.0    # farming: + this * min(flame distance, farm_safe_cap) at the leaf (park away from flames)
    farm_safe_cap: int = 12
    farm_last_life: bool = True     # farm on the last life too
    level_limits: dict = {(21, 15): 85.0, (23, 15): 80.0, (23, 17): 75.0, (25, 17): 70.0}  # 95 - 5*L (21x15: L1 90/L2 85)
    level_limit_default: float = 70.0
    final_wh: tuple = ()        # rev3: FINAL level boards cleared shortly before their clock ends -- none: every level
                                #   (L5 included) is farmed to the end of its clock (rev2: ((25, 17),))
    final_margin_s: float = 6.0
    final_tour_mult: float = 1.6
    clock_margin_s: float = 1.0
    clock_gap_s: float = 12.0   # a board unseen this long (or refilled with dots) starts a new level clock
    gold_occ: float = 0.25
    gold: float = 120.0         # fallback diamond value (gold_dynamic off)
    # rev2 (power-up spec): a diamond is worth accepting death risk up to q = 2F/(3F-1) on the last life, +0.1 per
    # spare life (cap 0.8); F = 3^(n p) expected future multiplier, n = icon spawns left in the game, p = 0.077*0.9.
    # value = death_eff * q / (1 - q) * gold_scale (capped at gold_cap)
    gold_dynamic: bool = True
    gold_scale: float = 0.5
    gold_cap: float = 700.0     # rev3: 400 -> 700 (follows death 250)
    gold_last_strict: bool = False   # strict worst-case filter for diamonds on the last life (spec: risk still pays)
    # rev2: the cost of a death scales with the game still to play (L5 late: the score is kept, little is lost)
    death_floor: float = 0.35   # death_eff = death * (floor + (1 - floor) * remaining_play / full_game_play)
    last_life_mult: float = 1.3     # ... times this on the last life (the run ends)
    level_index: dict = {(21, 15): 1.5, (23, 15): 3, (23, 17): 4, (25, 17): 5}
    shield_s: float = 11.8      # shield ('utility') duration; counted only for diamond grabs, minus shield_safety_s
    shield_safety_s: float = 1.5
    icon_life_s: float = 99.0   # v14b: speedhunt's 8.3 s cut-off is live-correct but cost 13 deaths / 20 eats in sim
                                #   (fewer freeze/flameHunter pickups); off until v15-pre live data says otherwise
    icon_life_margin_s: float = 0.3     # rev6 (rev5 0.4)
    # rev3 FARM-TO-CLOCK (user: "keep at least one orb alive until the end of the round, use all the time"): clearing
    # gives no bonus and ends the level's icon spawns; the clock running out just advances the game (no penalty).
    # A path that eats the last farm_keep dots -- walked over OR pulled by an active / picked-up magnet -- is charged
    # farm_clear_pen while more than clear_ok_s seconds are left on the level clock.
    farm_to_clock: bool = True
    farm_keep: int = 1
    clear_ok_s: float = 0.0
    mag_r: int = 6              # magnet pull: Chebyshev 4 through walls (spec) + 2 cells position/latency margin
    mag_s: float = 6.0          # magnet duration (spec ~6 s)
    mag_check_n: int = 40       # magnet sweeps are checked with <= this many dots left
    # rev3: the runtime's HUD level timer (``time_left_hint``, seconds, None when stale) replaces the board-size
    # estimate; a reading far below the estimate right after a new board is the previous level's timer: ignored
    use_time_hint: bool = True
    hint_new_s: float = 3.0
    hint_stale_gap: float = 8.0
    # rev3: while the speed power-up runs, flames cover fewer cells per (shorter) player tick: factor = the board's
    # nominal server period / the observed player period (both from tick_s, so they stay consistent)
    speed_aware: bool = True
    nominal_period: dict = {(21, 15): 0.165, (23, 15): 0.150, (23, 17): 0.141, (25, 17): 0.134}
    # rev3 icon cycling / value balance
    icon_risk_pow: float = 1.0  # non-diamond icon value x palive ** this (1 = rev2)
    coll_l1: float = 1.0        # collection weight (time-to-clear, open segments) multiplier per level L1..L5
    coll_l2: float = 1.0
    coll_l3: float = 1.0
    coll_l4: float = 0.25       # rev3: L4/L5 dot-collection urgency (w_time, seg_w) x0.25
    coll_l5: float = 0.25
    coll_last: float = 1.0      # ... times this on the last life
    icon_rp_last: float = 3.0   # icon_risk_pow on the last life (0 = icon_risk_pow); rev4: 0 -> 3 (held-out GO 65 -> 57)
    # rev3 game-over control: a leaf inside a bridge-cut pocket (dead-end tree or a ring hanging off one corridor,
    # Topo.pocket_mask) costs farm_pocket_w while farming, and pocket_w * (1 - flame distance / pocket_r) always
    farm_pocket_w: float = 0.0
    pocket_w: float = 0.0
    pocket_r: int = 12
    last_margin: int = -1       # worst-case occupancy margin (ticks) on the last life (-1 = margin)
    # rev3 refuge territory (Voronoi-style "safe area" of Ms. Pac-Man bots): a leaf from which fewer than terr_cap
    # cells are reachable strictly before every lethal flame (omni, terr_margin ticks) costs terr_w * shortfall
    terr_w: float = 0.0
    terr_cap: int = 30
    terr_margin: float = 1.0
    # rev4 ICON ECONOMY: the game spawns the next icon
    # only after icon_dots pellets (dots incl. blue orbs) were eaten since the previous icon SPAWNED (and >= 3 s
    # after it is gone). Farming with one dot left therefore yields no icons at all; dots are the icon currency.
    icon_dots: int = 10
    icon_new_s: float = 1.5     # an icon cell unseen this long and seen again = a new spawn (counter reset)
    # dot PACING: once the counter is full (next spawn already earned), eat no more dots unless the level has more
    # dots than the clock can turn into icons (surplus = dots - 1 - icon_dots * (spawns the clock still allows - 1))
    pace: bool = True
    pace_cycle_s: float = 5.5   # expected icon cycle on the clock (rev6: 6.5 -> 5.5; sim cycle ~5.7 s, a shorter value keeps a bigger pellet reserve)
    pace_tail_s: float = 2.0    # an icon spawning in the last pace_tail_s of the clock is worthless
    pace_slack: int = 4         # surplus dots above which collection stays free (no pacing)
    pace_pen: float = 3.0       # pacing: each dot a path walks over costs this (dot units)
    pace_last_life: bool = True
    pace_wait_s: float = 6.0    # safety: no icon seen for this long (3 s gap + margin) with the counter full -> the
                                #   spawn rule did not hold (vision miscount / other game): stop pacing, collect
    econ_known_only: bool = True    # icon economy only on the four known IQOS board sizes (unknown: rev3 behaviour)
    # DRY CLEAR: no icon up and the counter can no longer reach icon_dots without eating the last dot -> farming
    # only adds risk: clear the level (the next level's clock / dots / icons are independent of this one's)
    dry_clear: bool = False         # rev6: off (never clear early; user hard rule) [True]
    # MAGNET ECONOMY: a magnet icon whose estimated pull (mag_waste_k x dots within mag_box of it) exceeds the
    # surplus is avoided (value -mag_avoid); while a magnet runs and the bot paces, a path costs pace_pen x
    # mag_pace_k per dot inside its bounding box grown by mag_box (dots the pull would take)
    mag_econ: bool = True
    mag_box: int = 4
    mag_waste_k: float = 2.0
    mag_avoid: float = 20.0
    mag_pace_k: float = 1.0
    pace_empty_center: bool = False  # pacing: park near the EMPTY cells (live: icons spawn on cells without a pellet)
    # ---------------------------------------------------------------------------------------------------------------
    # rev6. Every behaviour has a flag;
    # the rev5 value of each is given in brackets.
    # TURN GAP (oscillation / circling, user report 20261209T070126493Z t=47.4-50.8): the planner decides at the
    # forecast landing cell; a second key can only act after the first one was seen to act (~0.3 s: send -> visible
    # delay), so a path that turns again within that time is not executable. Under speed x1.9 the landing overshot the
    # junction the plan needed, the planner reversed at every call (left/right at (9..13, 11) for 3.4 s) and the diamond
    # expired. In the search a junction turn needs >= turn_gap_s since the path's previous key turn (else straight on
    # where possible). [0 = off]
    turn_gap_s: float = 0.25
    # reversal hysteresis: a reversal must beat the best non-reversing first move by rev_hyst (dot units) unless that
    # one fails the worst case by tick h_strict + 2 (real danger). [0 = off]
    rev_hyst: float = 12.0          # rev6 [0]
    # SPEED TURN-BACK (note, live: at speed 34% of reversal keys turn back to a junction 1-2 cells behind the
    # forecast landing, 6% normally; keys land on the planned cell 86%): while the speed power-up runs, a reversal
    # whose plan turns off within speed_rev_d cells behind the landing must also beat the best non-reversing move by
    # speed_rev_w x (2 d + 2) (the cells it wastes + a stop tick); real danger exempts it as for rev_hyst [0 = off]
    speed_rev_w: float = 6.0        # rev7: ON (rev6 shipped 0 = off, unvalidated) [0]
    speed_rev_d: int = 3
    # rev7 SPEED COMMITMENT (live v16.8 graded moves: ping-pong 3.6 vs 2.0 / 100 cells at speed, 25 of 87 ping-pongs
    # in 1/10 of the play time; landing 2-3 cells ahead, a turn-back costs 2 x that): under the speed power-up every
    # reversal needs speed_hyst_mult x rev_hyst (real danger still exempts it) and continuing the previous plan earns
    # speed_commit_mult x commit, so near-equal leaves cannot swap the route back and forth [1.0 / 1.0 = off]
    speed_hyst_mult: float = 2.5
    speed_commit_mult: float = 3.0
    # rev8 FLEE COMMITMENT (graded live v16.8: L4/L5 flee sequences flip between two exits for 4-8 decisions before a
    # death): while fleeing (the best move fails the worst case within h_strict + 2 + lag) and the previous call was a
    # flee within flee_commit_s, the previous escape route's next cell is kept unless it is clearly worse: it fails
    # the worst case by h_strict, or the other move survives the worst case flee_commit_t ticks longer, or is
    # flee_commit_alive more likely to survive (soft model), or better by flee_commit_margin [False = off]
    flee_commit: bool = True
    flee_commit_s: float = 0.6
    flee_commit_t: int = 2
    flee_commit_alive: float = 0.15
    flee_commit_margin: float = 40.0
    # ... live: in 54 of 67 flee direction changes the previous escape move was not even a candidate any more (pruned:
    # its worst case failed within h_strict on that frame; flame cells jitter by one, a flame drawn over two cells).
    # During a flee commitment the previous route's first move is pruned only below h_strict - flee_prune_relax.
    flee_prune_relax: int = 2
    # rev8 DIAMOND ROUTE REVERSAL HYSTERESIS (live v16.6 t=555.77: at speed a must-take reversal on a 30-point gap,
    # landing 4 cells ahead, while the forward route also took the diamond): inside must-take a reversal needs
    # gold_rev_margin (x speed_hyst_mult at speed) over the best non-reversing route that also takes the diamond
    # inside its planned life [0 = off]
    gold_rev_margin: float = 30.0
    # rev9 FLAME LEAD CELL: a moving lethal flame straddling two cells (maze_belief FireTrack.lead) is one source on
    # its leading cell, not two (the trailing cell made it a 2-cell source that grows backwards for omni / reversing
    # worst cases and flips every other frame) [False]
    flame_lead: bool = True
    # rev9 PRUNE HYSTERESIS per exit: a first move whose worst case passed h_strict on the previous call (within
    # prune_hyst_s) is pruned this call only below h_strict - prune_hyst (a one-tick dip on one frame does not remove
    # the exit) [0 = off]
    prune_hyst: int = 1
    prune_hyst_s: float = 0.35
    # ICON MEMORY (live: a diamond in its last 2 s is reported as an icon in 42% of frames, nothing in 36%, an
    # unidentified static HAZARD on its cell in 21%; the planner dropped it, reset its first-seen time when it came
    # back (full life again) and fled from the hazard): icons stay targets for icon_hold_s after the last sighting,
    # keep their first-seen time across gaps < icon_new_s, and hazards on a remembered icon cell are ignored.
    icon_hold_s: float = 0.6        # [0 = off]
    icon_hazard_mask: bool = True   # [False]
    # (gold_life_s 7.9 -> 8.3, icon_life_margin_s 0.4 -> 0.3: live diamond episodes last 8.4-8.5 s first to last sighting)
    # EDIBLE FLAMES (user: "it does not eat the blue flames"). Live: an eaten flame does NOT come back for the rest of
    # the level (356 of 361 eats) -- eating is also permanent safety; frozen flames are edible; moving edible flames
    # (flameHunter) run at ~0.5 of the player speed with a weak flee bias. The window estimates were far too short
    # (freeze 6.5 s of 10.3, flameHunter 5.5 of 6.6-7.1 s blue).
    edible_freeze_s: float = 9.6    # assumed total edible time of a freeze window [0 = edible_total 6.5]
    edible_hunter_s: float = 6.6    # ... of a flameHunter window [0 = edible_total 5.5]
    eat_rm_w: float = 0.0       # + this x min(1, level time left / eat_rm_t) per flame: permanent removal [0]
    eat_rm_t: float = 40.0
    hunt_leaf_w: float = 0.0    # leaf: edible flames not yet caught, reachable from the leaf inside their window [0]
    hunt_leaf_g: float = 0.95
    # BASE BANKING (research lever 3): mystery pellets (~61 points, one counter pellet like a dot) as the counter
    # pellets in L1/L2: orb value there (dot units, per orb eaten) [cfg.orb 0.5]
    orb_l12: float = 0.0            # [0 = orb]
    # L4/L5 SURVIVAL (research lever 5): worst-case occupancy margin (ticks) on L4/L5 boards (lag margin) [-1 = margin]
    margin_l45: int = -1
    # the returned plan path ends at the diamond it takes: the runtime's reversal damping (controller._damp_reversal,
    # 2 s) exempts plans whose LAST cell is a power-up, not paths that pass one (live 20261209T070126493Z t=54.2-55.4:
    # "left would reverse again within 2 s" held the bot 2 cells from a diamond until it expired) [False]
    gold_path_end: bool = True      # rev6 [False]
    # pacing also while edible flames are huntable (rev4 stopped pacing then; with the live-length windows that freed
    # dot eating for ~10 s per freeze: the counter-full pellets eaten then are wasted and L5 ran dry) [False]
    pace_hunt: bool = False
    # Voronoi admission for WAITING spots (research lever 5 / route planner's refuge admission): while farming / pacing,
    # a leaf whose own region (cells it reaches strictly before every lethal flame) is below terr_cap costs
    # terr_farm_w x shortfall (on top of terr_w) [0]
    terr_farm_w: float = 0.0
    # NEVER CLEAR EARLY (user hard rule: "time should not be wasted by finishing a level early"): eating the last
    # dot (walked over or magnet-pulled) while the level clock runs costs clear_hard_pen instead of farm_clear_pen,
    # i.e. it loses to every non-clearing move; the only exception is an escape: every non-clearing move is
    # near-certain death (alive < clear_escape_alive and worst case failing within h_strict + 2) while a clearing
    # one is not. dry_clear (finish a board that can no longer spawn an icon) is off by default for the same rule.
    clear_hard: bool = True
    clear_hard_pen: float = 10000.0
    clear_escape_alive: float = 0.5
    # ... a magnet must not sweep the last dot: with <= mag_forbid_dots dots left a magnet icon within 2 x mag_r
    # (Chebyshev) of a remaining dot costs clear_hard_pen (never picked unless escaping), and during an active magnet the dots within mag_r of the plan's
    # last cell count as pulled too (the bot keeps moving after a short plan ends; sim pulls last 7 s)
    mag_forbid_dots: int = 15
    # DIAMOND MUST-TAKE (user hard rule #2): while a goldRush diamond is visible and reachable inside its planned
    # life, the move is the best one whose plan takes it, overriding dots / icons / flames / pacing / commitment /
    # the reversal lock; only near-certain death (alive < gold_must_alive or the worst case failing within
    # h_strict) or clearing the level stops it. Route commitment: the previous route's move is kept unless another
    # diamond route is better by gold_commit_margin.
    gold_must: bool = True
    gold_must_alive: float = 0.5
    gold_commit_margin: float = 60.0
    # ---------------------------------------------------------------------------------------------------------------
    # rev10. v16.10 value in brackets.
    # BLUE ORBS FIRST: a mystery orb (state.bonuses; ~61 points, 25-250) counts as one icon-counter pellet like a white
    # dot (10 points), so the counter pellets should be orbs and the reserve / kept dots white.
    # The three ORB ROUTE values below are OFF by default: rev10h (300 games, orb values 25-250) -- orbs-only arm
    # score/3^diamonds -2.3%, all-on -3.6%, sweep + keep_white +6.4%. ~95% of
    # orbs are eaten by the level end anyway; the higher collection value only adds detours (v14b: orb 2.0 +deaths).
    #  * orb value in the collection search (0 = cfg.orb 0.5; tested 2.0) [0.5]
    orb_v10: float = 0.0
    #  * farming (<= farm_k dots, not pacing): an orb walked over is worth farm_orb_v (bank it; keep the white) (tested 2.0) [0]
    farm_orb_v: float = 0.0
    #  * pacing: an orb walked over costs pace_pen x pace_orb_k (a white one pace_pen) (tested 0.5) [1.0]
    pace_orb_k: float = 1.0
    #  * KEPT DOT WHITE: while the never-clear rule holds, a path that would leave only orbs (every white dot eaten,
    #    >= 1 orb left) costs keep_white_pen; checked with <= keep_white_max white dots left [False]
    keep_white: bool = True         # v19.5m3: on (rev10 / v16.12; user-requested white kept dot)
    keep_white_pen: float = 30.0
    keep_white_max: int = 8
    # END-OF-LEVEL SWEEP: in the last end_sweep_s seconds of the level clock (HUD time_left_hint minus clock_margin_s)
    # clearing costs nothing (live: a clear and a time-out both lead to the next level ~8.25 s later; no clear bonus
    # seen), so the never-clear rule, farming and pacing stop and every pellet the path eats before the clock's end
    # (minus the lag) is worth sweep_dot / sweep_orb (orbs first). Safety terms are unchanged (worst-case filter, death
    # cost). Only on a FRESH HUD reading (<= sweep_hint_s old) that ran consistently for sweep_consist_s
    # (a misread HUD digit never opens the sweep early) [0 = off]
    end_sweep_s: float = 3.0        # v19.5m3: rev10 / v16.12 (user-requested last-3-s sweep)
    sweep_dot: float = 3.0
    sweep_orb: float = 15.0
    sweep_hint_s: float = 3.0
    sweep_consist_s: float = 4.0
    # ... PRE-SWEEP: farming with <= presweep_n dots in the presweep_s seconds before the sweep window, a leaf costs
    # presweep_w per cell of walking distance beyond farm_near_r + 1 to the nearest kept dot (park within reach of the
    # sweep; the never-clear rule still holds) [0 = off]
    presweep_s: float = 5.0
    presweep_w: float = 1.0         # v19.5m3: rev10 / v16.12
    presweep_n: int = 6
    sweep_tol_s: float = 1.5
    # DIRECT HUNT (with freeze / flameHunter, go straight for the flames). The junction search values an edible
    # flame only inside its h_soft horizon and through a diffused position table, so a far or moving blue flame is
    # often worth less than the next dots. While edible flames are catchable inside their window (no diamond is
    # visible, and the bot is not fleeing), walk the SHORTEST WORST-CASE-SAFE route to the nearest one:
    # a time-layered BFS that never enters a cell a lethal flame (or an edible flame turning lethal at its window's
    # end) may occupy at that tick (h_hard horizon), arrives inside the window (closing speed for moving flames),
    # ends on a survivable cell, and keeps the soft survival estimate >= direct_hunt_alive. Eaten flames stay gone for
    # the rest of the level (live), so every catch is points AND permanent safety. Re-planned every decision tick
    # (closed-loop pursuit of moving flames). The route obeys the same rules as the search: never clear the level
    # early (``survivors(path, keep_n) >= keep_n`` over every dot, farmed ones and magnet pulls included), a visible
    # diamond always wins, and a first step the controller blocked (re-plan) is never taken.
    # WINDOWS ONLY by default: the host turns it on with ``direct_hunt_hint`` (Windows backend or the profile's
    # maze_direct_hunt). In the macOS offline replay it ate more blue flames per edible window (0.77 vs 0.64) but
    # was score-neutral with slightly fewer diamonds taken. [True = on everywhere]
    # L4/L5 SAFETY (live Windows, 2 games: no life lost on L1-L3, all three lost within 25 s on L4 23x17 with three
    # lethal flames at 0.94 of the player speed and ~0.4 s key-to-screen latency, ~0.1 s more than this planner was
    # tuned with; every death was a flee whose worst case already failed within 1-4 ticks). On L4/L5 boards the
    # planner runs with the existing safety levers ON: +1 worst-case occupancy tick (latency margin), refuge
    # territory (leaves with few cells reachable before every flame cost up to l45_terr_w), pocket penalty
    # (dead-end pockets near flames cost up to l45_pocket_w) and a higher death-cost floor.
    # HIGH LATENCY ONLY: the levers cost score and lives at ~290 ms (offline replay), so they apply only when the
    # host's measured key latency (``delay_hint_ms``) is >= l45_min_delay_ms; before a measurement exists the host
    # fallback ``l45_hint`` (profile / platform: on for Windows) decides. The diamond must-take filter keeps the
    # base h_strict. [False = rev10 behaviour]
    l45_safety: bool = True
    l45_min_delay_ms: float = 360.0
    l45_margin: int = 2
    l45_terr_w: float = 80.0
    l45_pocket_w: float = 40.0
    l45_death_floor: float = 0.7
    # ... LATENCY HORIZON (live Windows, 14 L4 life losses, 10 of them in the first 15 s of the level): a key acts
    # ~0.4 s = ~2.8 L4 ticks after it is sent, so a worst-case failure first seen at tick h_strict (4) left about one
    # tick to react, and the escape key arrived after the corridor had closed (trace: 5 s circling one pillar with
    # 'late risk 12/12 .. 9/12', then 'flee' at 7, 5, 1). On L4/L5 a worst-case failure within l45_h_strict ticks is
    # never accepted while an alternative exists, and the worst case is checked l45_h_hard ticks ahead.
    l45_h_strict: int = 7
    l45_h_hard: int = 14
    gold_h_strict: int = 0          # diamond must-take filter tick (0 = h_strict; the L4/L5 levers pin the base)
    # ICON CHASE (live Windows, 9 games: 99 of 211 non-diamond icons expired unpicked, most after the full ~8.3 s
    # life, 10-33 cells away and often with no flame on the board; the single icon slot was blocked ~560 s, while
    # the next spawn may be a goldRush diamond that triples the whole score). The search values an icon only inside
    # its h_soft horizon, so far icons lost to dots. When an icon is up, the search's route does not take it, and
    # no hunt / flee / visible diamond holds, walk the shortest worst-case-safe route to the icon reachable first
    # inside its real life (icon_chase_life_s), with soft survival >= icon_chase_alive (same BFS and rules as
    # DIRECT HUNT). Magnets the economy marks as harmful (negative value) are not chased.
    # OFF by default: in the offline replay it cost lives (more L3/L5 deaths, twice the game-overs). [True = on]
    icon_chase: bool = False
    icon_chase_alive: float = 0.85
    icon_chase_life_s: float = 8.2
    direct_hunt: bool = False
    direct_hunt_alive: float = 0.8
    direct_hunt_max: int = 80       # BFS layers (ticks)
    # ... aim at where a MOVING blue flame is now, not where it was captured: the frame is ``lag`` player ticks old
    # (Windows live: ~0.4 s key-to-screen, ~0.1 s frames), so the target is advanced along the flame's observed
    # heading by speed x lag cells, following its corridor and stopping at the first junction or wall. [False]
    direct_hunt_lead: bool = True


class _Topo:
    """Per-board static topology (cached by walls/size)."""

    def __init__(self, state: MazeState):
        W, H, walls = state.width, state.height, state.walls
        self.wh = (W, H)
        cells = [(x, y) for y in range(H) for x in range(W) if (x, y) not in walls]
        self.cells = cells
        self.idx = {c: i for i, c in enumerate(cells)}
        N = self.N = len(cells)
        nbr = [[-1] * 4 for _ in range(N)]
        for i, c in enumerate(cells):
            for k, d in enumerate(_DIRS):
                n = state.neighbor(c, d)
                if n is not None and n not in walls:
                    nbr[i][k] = self.idx[n]
        self.nbr = nbr
        self.deg = [sum(1 for v in row if v >= 0) for row in nbr]
        # gather arrays with a sentinel index N (always False/blocked)
        self.g = [np.array([row[k] if row[k] >= 0 else N for row in nbr], dtype=np.int32) for k in range(4)]
        # all-pairs walking distance
        INF = 10 ** 4
        D = np.full((N, N), INF, dtype=np.int32)
        for s in range(N):
            dist = D[s]
            dist[s] = 0
            frontier = [s]
            dd = 0
            while frontier:
                dd += 1
                nxt = []
                for u in frontier:
                    for v in nbr[u]:
                        if v >= 0 and dist[v] == INF:
                            dist[v] = dd
                            nxt.append(v)
                frontier = nxt
        self.D = D
        self.Dl = D.tolist()
        # (cell, heading) state transitions for non-reversing movers: state = 4*i + k (k = heading INTO cell i)
        src, dst = [], []
        for i in range(N):
            for k in range(4):
                exits = [e for e in range(4) if nbr[i][e] >= 0 and e != _REV[k]]
                if not exits:
                    exits = [e for e in range(4) if nbr[i][e] >= 0]
                for e in exits:
                    src.append(4 * i + k)
                    dst.append(4 * nbr[i][e] + e)
        self.t_src = np.array(src, dtype=np.int32)
        self.t_dst = np.array(dst, dtype=np.int32)
        self.t_cell_dst = self.t_dst // 4
        cnt = np.bincount(self.t_src, minlength=4 * N)
        self.t_nexit = cnt[self.t_src].astype(np.float64)
        self._cxy = None

        # segments: dead-end trees (pruned leaves) as one unit, deg-2 core corridors as units
        deg = list(self.deg)
        alive = [True] * N
        stack = [i for i in range(N) if deg[i] <= 1]
        while stack:
            u = stack.pop()
            if not alive[u]:
                continue
            alive[u] = False
            for v in nbr[u]:
                if v >= 0 and alive[v]:
                    deg[v] -= 1
                    if deg[v] <= 1:
                        stack.append(v)
        self.core = alive
        seg = [-1] * N
        nseg = 0
        for i in range(N):
            if seg[i] >= 0:
                continue
            if alive[i] and self.deg[i] >= 3:
                continue            # core junction cells: no segment
            pocket = not alive[i]
            seg[i] = nseg
            st = [i]
            while st:
                u = st.pop()
                for v in nbr[u]:
                    if v < 0 or seg[v] >= 0:
                        continue
                    if pocket and not alive[v]:
                        seg[v] = nseg
                        st.append(v)
                    elif (not pocket) and alive[v] and self.deg[v] == 2:
                        seg[v] = nseg
                        st.append(v)
            nseg += 1
        self.seg = seg
        self.nseg = nseg
        # v14b: corridor segments that contain a wrap-tunnel mouth (an edge across the board border)
        wrap_cells = set()
        for i, c in enumerate(cells):
            for k in range(4):
                v = nbr[i][k]
                if v >= 0:
                    cv = cells[v]
                    if abs(cv[0] - c[0]) + abs(cv[1] - c[1]) > 1:
                        wrap_cells.add(i)
        wrap_segs = {seg[i] for i in wrap_cells if seg[i] >= 0}
        wm = np.zeros(N + 1, dtype=bool)
        for i in range(N):
            if i in wrap_cells or (seg[i] >= 0 and seg[i] in wrap_segs):
                wm[i] = True
        self.wrap_mask = wm
        self._pocket = None


    def cxy(self):
        """rev5: (x array, y array) of the cell coordinates (Manhattan chase model), cached."""
        if self._cxy is None:
            self._cxy = (np.array([c[0] for c in self.cells], dtype=np.int32),
                         np.array([c[1] for c in self.cells], dtype=np.int32))
        return self._cxy

    def pocket_mask(self):
        """rev3: cells outside the largest 2-edge-connected component (Tarjan bridges, iterative): dead-end trees
        AND closed rings hanging off a single corridor -- a wait there has one way out (flames close it)."""
        if self._pocket is not None:
            return self._pocket
        N, nbr = self.N, self.nbr
        disc = [-1] * N
        low = [0] * N
        bridges = set()
        tm = 0
        for root in range(N):
            if disc[root] >= 0:
                continue
            disc[root] = low[root] = tm
            tm += 1
            stack = [(root, -1, 0, False)]
            while stack:
                u, par, ei, skipped = stack[-1]
                if ei < 4:
                    v = nbr[u][ei]
                    if v >= 0 and v == par and not skipped:
                        stack[-1] = (u, par, ei + 1, True)      # the tree edge back to the parent (once)
                        continue
                    stack[-1] = (u, par, ei + 1, skipped)
                    if v < 0:
                        continue
                    if disc[v] < 0:
                        disc[v] = low[v] = tm
                        tm += 1
                        stack.append((v, u, 0, False))
                    else:
                        low[u] = min(low[u], disc[v])
                    continue
                stack.pop()
                if par >= 0:
                    low[par] = min(low[par], low[u])
                    if low[u] > disc[par]:
                        bridges.add((par, u))
                        bridges.add((u, par))
        comp = [-1] * N
        sizes = []
        for s0 in range(N):
            if comp[s0] >= 0:
                continue
            c = len(sizes)
            comp[s0] = c
            st, n = [s0], 0
            while st:
                u = st.pop()
                n += 1
                for v in nbr[u]:
                    if v >= 0 and comp[v] < 0 and (u, v) not in bridges:
                        comp[v] = c
                        st.append(v)
            sizes.append(n)
        main = max(range(len(sizes)), key=sizes.__getitem__) if sizes else -1
        self._pocket = [comp[i] != main for i in range(N)]
        return self._pocket


class V14MazePlanner(JunctionMazePlanner):
    """MazePlanner-compatible facade (belief + v14 safe-path search)."""

    _OWN = JunctionMazePlanner._OWN | frozenset({"v14", "_topo", "_topo_key", "_prev", "_san", "v14stats",
                                                 "_order", "_fh", "_homes", "_eaten", "_pedible", "_t0",
                                                 "_lrev", "_topo_cache", "last_candidates", "_calm_tgt",
                                                 "_icon_seen", "lives_hint", "_gold_v", "_death_v", "_net",
                                                 "time_left_hint", "farming_now", "_sf", "_lvl_est",
                                                 "pacing_now", "icon_ctr", "pace_wait_ok", "econ_dbg",
                                                 "_icon_mem", "_eat_v", "_gold_status", "_gold_ep",
                                                 "gold_episodes", "sweep_now", "_sw_anchor", "delay_hint_ms",
                                                 "l45_hint", "direct_hunt_hint", "_jig_rev"})

    def __init__(self, config=None, legacy=None, clock=time.thread_time, v14: Optional[V14Config] = None):
        object.__setattr__(self, "v14", v14 or V14Config())
        object.__setattr__(self, "_topo", None)
        object.__setattr__(self, "_topo_key", None)
        object.__setattr__(self, "lives_hint", None)    # v16: lives left, set by the host when it knows them
        object.__setattr__(self, "time_left_hint", None)    # rev3: HUD level timer (s left), set by the host
        object.__setattr__(self, "delay_hint_ms", None)     # measured key latency (ms), set by the host; None = unknown
        object.__setattr__(self, "l45_hint", None)          # L4/L5 safety before a latency measurement (host fallback)
        object.__setattr__(self, "direct_hunt_hint", None)  # DIRECT HUNT on for this host (Windows), set by the host
        object.__setattr__(self, "farming_now", False)
        object.__setattr__(self, "_sf", 1.0)
        object.__setattr__(self, "_lvl_est", None)
        object.__setattr__(self, "pacing_now", False)
        object.__setattr__(self, "icon_ctr", None)
        object.__setattr__(self, "pace_wait_ok", True)
        object.__setattr__(self, "econ_dbg", None)
        object.__setattr__(self, "sweep_now", False)     # rev10: end-of-level sweep active on the last call
        object.__setattr__(self, "_sw_anchor", None)     # rev10: (time, HUD seconds, board key) of a consistent run
        super().__init__(config, legacy, clock)

    def __getattr__(self, name):
        if name in V14MazePlanner._OWN:
            raise AttributeError(name)
        return getattr(self.legacy, name)

    def __setattr__(self, name, value):
        if name in V14MazePlanner._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(self.legacy, name, value)

    def _chase_weights(self, T, state, p0):
        """Per flame-transition probability of the soft model (the flame's next-state choice at a junction):
        random exit, or (p_chase within chase_range, by walking distance) the exit greedy toward the player.
        rev5 chase_man: greedy by MANHATTAN distance with p_man[board size] at any range (live calibration)."""
        cfg = self.v14
        D = T.D
        dpl = D[p0]
        if cfg.chase_man:
            cxy = T.cxy()
            px_, py_ = state.player
            dd = (np.abs(cxy[0][T.t_cell_dst] - px_) + np.abs(cxy[1][T.t_cell_dst] - py_)).astype(np.float64)
        else:
            dd = dpl[T.t_cell_dst].astype(np.float64)
        # greedy exits per source state: minimal distance to the player among that state's exits
        mins = np.full(4 * T.N, 1e9)
        np.minimum.at(mins, T.t_src, dd)
        greedy = dd <= mins[T.t_src] + 1e-9
        gcnt = np.bincount(T.t_src, weights=greedy.astype(np.float64), minlength=4 * T.N)
        w_uni = 1.0 / T.t_nexit
        if cfg.chase_man:
            pm = float(cfg.p_man.get((state.width, state.height), 0.5))
            return (1 - pm) * w_uni + pm * greedy / np.maximum(gcnt[T.t_src], 1)
        nearsrc = dpl[T.t_src // 4] <= cfg.chase_range
        w_ch = (1 - cfg.p_chase) * w_uni + cfg.p_chase * greedy / np.maximum(gcnt[T.t_src], 1)
        return np.where(nearsrc, w_ch, w_uni)

    def _life_idle(self, state, T):
        """rev5: True while the player has not moved since this life / level began. A life begins at the first call,
        on a board-size change, or on a jump the player cannot have walked in the time since the last call (respawn);
        any other cell change ends it (the planner is not called on every cell of a corridor)."""
        pc = state.player
        now = float(getattr(state, "timestamp", 0.0) or 0.0)
        last = getattr(self, "_s5_last", None)
        wh = (state.width, state.height)
        if last is None or last[1] != wh or last[0] not in T.idx or T.idx.get(pc) is None:
            idle = True
        elif last[0] == pc:
            idle = getattr(self, "_s5_idle", True)
        else:
            tick = self.tick_s() or 0.15
            walked = int(T.D[T.idx[last[0]], T.idx[pc]])
            idle = walked > max(0.0, now - last[2]) / tick + 3
        self._s5_last, self._s5_idle = (pc, wh, now), idle
        return idle

    def reset(self) -> None:
        super().reset()
        self._s5_last = None
        self._s5_idle = True
        self._prev = None
        self._san = None
        self._order = None
        self._fh = {}          # fid -> (heading k, last flip ts)
        self._homes = {}       # fid -> home cell (first seen within 1 s of the life/level start)
        self._eaten = []       # [(home cell, t_eat)]
        self._pedible = {}     # fid -> cell of edible tracks last frame
        self._t0 = None
        self._lrev = -1e9
        self._jig_rev = None            # v19.5m3 fix B: (last reversal ts, its direction, first decision ts)
        self.last_candidates = []      # [[dir, score, hard, alive], ...] per call (decision recorder)
        self._calm_tgt = None
        self._icon_seen = {}            # speed hunt: (cell, kind) -> first-seen timestamp (icon expiry)
        self._icon_mem = {}             # rev6: cell -> [kind, first seen, last seen] from the OBSERVED frames
        self._eat_v = None
        self._gold_status = None
        self._gold_ep = {}
        self.gold_episodes = []
        self.v14stats = dict(calls=0, errors=0, hard_safe=0, soft=0, hunt=0, power=0, ms_max=0.0)

    def _sanitize(self, state, now: Optional[float] = None):
        out = super()._sanitize(state, now)
        self._san = out
        try:
            self._icon_mem_update(state, float(getattr(state, "timestamp", 0.0) or 0.0) if now is None else float(now))
        except Exception:
            pass
        return out

    def _icon_mem_update(self, obs, ts):
        """rev6: icon memory from an OBSERVED frame (blinking icons drop out / turn into hazards in vision)."""
        cfg = self.v14
        if cfg.icon_hold_s <= 0 and not cfg.icon_hazard_mask:
            return
        mem = self._icon_mem
        if mem is None:
            mem = self._icon_mem = {}
        kinds = dict(getattr(obs, "powerup_kinds", None) or ())
        for c in obs.powerups:
            k = kinds.get(c, "utility")
            m = mem.get(c)
            if m is None or ts - m[2] > cfg.icon_new_s or m[0] != k or ts < m[2]:
                mem[c] = [k, ts, ts]
            else:
                m[2] = ts
        pl = obs.player
        for c in list(mem):
            m = mem[c]
            if c == pl and c not in obs.powerups:
                del mem[c]                      # picked up
            elif ts - m[2] > max(cfg.icon_new_s, cfg.icon_hold_s) + 0.5 or ts < m[2] - 1.0:
                del mem[c]

    def _held_icons(self, state, now, T):
        """rev6: remembered icons not in this (forecast) state: unseen <= icon_hold_s, not on the observed-player ->
        landing segment (the forecast consumed those), not under the player. {cell: (kind, first seen)}"""
        cfg = self.v14
        out = {}
        mem = self._icon_mem or {}
        if cfg.icon_hold_s <= 0 or not mem:
            return out
        obs = getattr(self, "_obs_state", None) if self._observed_ts == "hooked" else None
        po = obs.player if obs is not None else state.player
        pl = state.player
        i_o, i_l = T.idx.get(po), T.idx.get(pl)
        vis_obs = set(obs.powerups) if obs is not None else set(state.powerups)
        for c, (k, first, last) in mem.items():
            if c in state.powerups or c == pl or c == po:
                continue
            if c in vis_obs:
                continue                        # seen now but not in the forecast: consumed on the landing path
            if now - last > cfg.icon_hold_s:
                continue
            ic = T.idx.get(c)
            if ic is None:
                continue
            if i_o is not None and i_l is not None and int(T.D[i_o, ic]) + int(T.D[ic, i_l]) <= int(T.D[i_o, i_l]):
                continue                        # on the way to the landing cell: will be picked
            out[c] = (k, first)
        return out

    # ------------------------------------------------------------------ choose
    def choose(self, state: MazeState) -> Plan:
        t0 = self.clock()
        self.stats["calls"] += 1
        self.v14stats["calls"] += 1
        state = self._apply_belief(state)
        now = float(getattr(state, "timestamp", 0.0) or 0.0)
        plan, mode = None, "v14"
        try:
            base = self.v14
            hot = self._l45_cfg(state)
            if hot is not None:
                object.__setattr__(self, "v14", hot)
            try:
                plan, mode = self._v14(state, now)
            finally:
                object.__setattr__(self, "v14", base)
        except Exception as exc:                    # never break the controller: v12 path stands
            self.v14stats["errors"] += 1
            self.stats["errors"] = self.stats.get("errors", 0) + 1
            self.last_detail = f"v14 error {exc!r}"
            plan = None
        if plan is None:
            return JunctionMazePlanner.choose(self, state)
        self.last_mode = mode
        try:
            self.runlog.decision(mode)
        except Exception:
            pass
        dt = self.clock() - t0
        self.stats["total_s"] += dt
        self.stats["max_call_s"] = max(self.stats["max_call_s"], dt)
        self.v14stats["ms_max"] = max(self.v14stats["ms_max"], dt * 1000.0)
        self.decision_log.append((now, state.player, mode, plan.direction.value if plan.direction else None,
                                  plan.reason[:80]))
        return plan

    # ------------------------------------------------------------------ core
    def _topology(self, state):
        key = (state.width, state.height, state.wrap, hash(state.walls))
        if self._topo_key != key:
            cache = getattr(self, "_topo_cache", None)
            if cache is None:
                cache = {}
                object.__setattr__(self, "_topo_cache", cache)
            old = self._topo
            T = cache.pop(key, None) or _Topo(state)
            cache[key] = T
            while len(cache) > 3:
                cache.pop(next(iter(cache)))
            self._topo = T
            self._topo_key = key
            # keep the dot order / route across small wall diffs (re-indexed by cell); drop on a new board size
            if old is not None and getattr(old, "wh", None) == (state.width, state.height):
                try:
                    if self._order is not None:
                        self._order = [T.idx[old.cells[v]] for v in self._order if old.cells[v] in T.idx]
                    if self._prev is not None:
                        self._prev = [T.idx[old.cells[v]] for v in self._prev if old.cells[v] in T.idx]
                except Exception:
                    self._order = None
                    self._prev = None
            else:
                self._prev = None
                self._order = None
        return self._topo

    def _gold_log(self, state, now, T, gold_cells, path, tick):
        """rev6: one record per diamond episode (first seen, ETA of the first committed plan, outcome, miss reason)
        in ``gold_episodes`` (last 64) and v14stats gold_taken / gold_miss_<reason>."""
        ep = self._gold_ep
        if ep is None:
            ep = self._gold_ep = {}
        if self.gold_episodes is None:
            self.gold_episodes = []
        live = set()
        for gi, gexp in gold_cells:
            c = T.cells[gi]
            live.add(c)
            e = ep.get(c)
            if e is None:
                e = ep[c] = {"cell": c, "seen": round(now, 2), "eta": None, "path": None, "status": None,
                             "committed_s": 0.0, "last": now}
            st = self._gold_status
            if st == "commit" and gi in path:
                if e["eta"] is None:
                    e["eta"] = round(now + (path.index(gi) + 1) * tick, 2)
                    e["path"] = [T.cells[j] for j in path[:path.index(gi) + 1]]
                e["committed_s"] += max(0.0, min(0.5, now - e["last"]))
            e["status"] = st
            e["last"] = now
        pl = state.player
        for c in [c for c in ep if c not in live]:
            e = ep.pop(c)
            taken = pl is not None and abs(pl[0] - c[0]) + abs(pl[1] - c[1]) <= 1
            e["outcome"] = "taken" if taken else "missed"
            e["end"] = round(now, 2)
            if not taken:
                e["reason"] = {"commit": "committed-but-lost", "unsafe": "unsafe", "no-path": "unreachable"}.get(
                    e["status"], str(e["status"]))
            key = "gold_taken" if taken else "gold_miss_" + e.get("reason", "?")
            self.v14stats[key] = self.v14stats.get(key, 0) + 1
            self.gold_episodes = (self.gold_episodes + [e])[-64:]

    def _flames(self, state, now, T, tick):
        """(lethal sources, edible targets, lag_ticks, hazards) from the last OBSERVED (sanitized) frame.
        lethal: list of (cells idx list, heading k or None, speed ratio, extra ticks early)
        edible: list of (cell idx, heading k or None, remaining ticks from landing, frozen?, full remaining)"""
        obs = self._san if (self._observed_ts == "hooked" and self._san is not None) else state
        obs_ts = float(getattr(obs, "timestamp", now) or now)
        lag = max(0.0, (now - obs_ts) / tick) if tick > 0 else 0.0
        cfg = self.v14
        # speed hunt: flames cover fewer cells per player tick while the speed power-up runs
        sf = self._speed_factor()
        base = cfg.speed_table.get((state.width, state.height), 0.95) / sf
        lethal_cells = set(obs.enemies) | set(obs.frozen_enemies)
        edible_cells = set(getattr(obs, "edible_enemies", None) or ()) - lethal_cells
        lethal, edible = [], []
        seen = set()
        belief = self.belief
        kinds = {e.kind for e in belief.active_effects(obs_ts)}
        if self._t0 is None:
            self._t0 = obs_ts
        fh = self._fh if self._fh is not None else {}
        homes = self._homes if self._homes is not None else {}
        cur_edible = {}
        pl_obs = T.idx.get(obs.player) if obs.player is not None else None
        for c in list(lethal_cells) + list(edible_cells):
            if c in seen or c not in T.idx:
                continue
            f = belief.fire_at(c)
            group = [c]
            hk = None
            if f is not None:
                group = [x for x in f.cells if x in T.idx and (x in lethal_cells or x in edible_cells)] or [c]
                ld_ = getattr(f, "lead", None)
                if (cfg.flame_lead and len(group) == 2 and ld_ in group and c in lethal_cells
                        and all(x in lethal_cells for x in group)):
                    seen.update(group)
                    group = [ld_]
                    self.v14stats["lead"] = self.v14stats.get("lead", 0) + 1
                if f.heading is not None and f.move_ts is not None and obs_ts - f.move_ts < 0.6:
                    hk = _DIDX[f.heading]
                    # review F1: trust a heading only when the track is current, isolated and stable;
                    # otherwise omni first step (stale track / merged tween group / identity swap / reversal)
                    ph = fh.get(f.fid)
                    flip = ph[1] if ph else -1e9
                    if ph and ph[0] is not None and ph[0] == _REV[hk]:
                        flip = obs_ts
                    fh[f.fid] = (hk, flip)
                    if c in lethal_cells and (obs_ts - flip < cfg.rev_memory_s or (cfg.heading_gate and (
                            abs(float(f.last_ts) - obs_ts) > 1e-3
                            or (f.crowded_lethal_ts is not None and abs(f.crowded_lethal_ts - obs_ts) <= 1e-3)
                            or len(group) > 2))):
                        hk = None
                        self.v14stats["omni"] = self.v14stats.get("omni", 0) + 1
            seen.update(group)
            idxs = [T.idx[x] for x in group]
            if c in lethal_cells:
                frozen = c in obs.frozen_enemies
                lethal.append((idxs, hk, 0.0 if frozen else base, 0.0))
                if f is not None and f.fid not in homes and obs_ts - self._t0 < 1.0:
                    homes[f.fid] = idxs[0]
            else:
                if f is not None:
                    cur_edible[f.fid] = idxs[0]
                # remaining edible time (s): flicker-derived lower bound when expiring, else assumed total
                rem = 2.0
                if f is not None:
                    try:
                        lb, basis = belief.contact_window(f, obs_ts)
                    except Exception:
                        lb, basis = 1.5, "none"
                    if f.expiring or basis == "flicker-onset":
                        rem = lb
                    else:
                        kind = "freeze" if "freeze" in kinds else ("flameHunter" if "flameHunter" in kinds
                                                                   else "edible?")
                        since = f.edible_since if f.edible_since is not None else obs_ts
                        tot_ = cfg.edible_total.get(kind, 5.0)
                        if kind == "freeze" and cfg.edible_freeze_s > 0:
                            tot_ = cfg.edible_freeze_s
                        elif kind == "flameHunter" and cfg.edible_hunter_s > 0:
                            tot_ = cfg.edible_hunter_s
                        rem = max(lb, tot_ - (obs_ts - since))
                frozen = ("freeze" in kinds) or (f is not None and (f.move_ts is None or obs_ts - f.move_ts > 0.8))
                rem_ticks = (rem - cfg.eat_margin_s) / tick - lag
                # speed hunt: flame cells per player tick for the pursuit credit (0 when frozen)
                if frozen:
                    s_e = 0.0
                elif f is not None and f.speed and f.move_ts is not None and obs_ts - f.move_ts < 0.6:
                    s_e = min(0.95, max(0.2, f.speed * tick))
                else:
                    s_e = cfg.edible_speed / sf
                edible.append((idxs[0], hk, rem_ticks, frozen, rem / tick - lag, s_e))
        # review F5d: pathological source counts (vision overlay read as flames) -> one multi-source blob
        singles = [e for e in lethal if len(e[0]) == 1 and e[2] > 0.0]
        if len(lethal) > cfg.max_sources and len(singles) > cfg.max_sources // 2:
            keep = [e for e in lethal if not (len(e[0]) == 1 and e[2] > 0.0)]
            singles.sort(key=lambda e: int(T.D[pl_obs, e[0][0]]) if pl_obs is not None else 0)
            k_ = max(1, cfg.max_sources - len(keep) - 1)
            blob = [e[0][0] for e in singles[k_:]]
            lethal = keep + singles[:k_] + ([(blob, None, base, 0.0)] if blob else [])
            self.v14stats["blob"] = self.v14stats.get("blob", 0) + 1
        # review F3: respawn points. An edible track that vanished next to the player was eaten: its home becomes
        # a lethal omni source (early by respawn_ex ticks) from t_eat + respawn_warn_s until a flame shows there
        live_fids = set(cur_edible)
        for c in lethal_cells:
            f_ = belief.fire_at(c)
            if f_ is not None and f_.last_ts is not None and abs(float(f_.last_ts) - obs_ts) <= 1e-3:
                live_fids.add(f_.fid)
        if pl_obs is not None:
            for fid, ci in (self._pedible or {}).items():
                if fid not in live_fids and int(T.D[pl_obs, ci]) <= 2:
                    home = homes.get(fid)
                    if home is None and homes:
                        home = min(homes.values(), key=lambda h: int(T.D[ci, h]))
                    if home is not None:
                        self._eaten = [e for e in (self._eaten or []) if e[0] != home] + [(home, obs_ts, fid)]
        self._pedible = cur_edible
        keep_e = []
        lethal_idx = [i for e in lethal for i in e[0]]
        for home, t_eat, efid in (self._eaten or []):
            age = obs_ts - t_eat
            if age > cfg.respawn_max_s or efid in live_fids:
                continue                      # expired, or the "eaten" track is visible again (dropout)
            if age > 1.0 and any(int(T.D[home, i]) <= 2 for i in lethal_idx):
                continue                      # it is back (seen): the live track is the source now
            keep_e.append((home, t_eat, efid))
            if age >= cfg.respawn_warn_s:
                lethal.append(([home], None, base, float(cfg.respawn_ex)))
                self.v14stats["respawn_src"] = self.v14stats.get("respawn_src", 0) + 1
        self._eaten = keep_e
        self._fh = fh if len(fh) <= 64 else {}
        self._homes = homes
        hz = obs.hazards
        if cfg.icon_hazard_mask and hz and self._icon_mem:
            mem = self._icon_mem
            # rev6: a blinking icon is reported as an unidentified hazard on its own cell (live diamonds 21%)
            hz = [c for c in hz if not (c in mem and obs_ts - mem[c][2] <= max(cfg.icon_new_s, cfg.icon_hold_s))]
        hazards = [T.idx[c] for c in hz if c in T.idx]
        return lethal, edible, lag, hazards

    def _v14(self, state, now):
        cfg = self.v14
        self.last_candidates = []
        T = self._topology(state)
        if state.player not in T.idx:
            return None, "v14-none"
        tick = self.tick_s()
        self._sf = self._speed_effect_factor(state, now, tick) if cfg.speed_aware else 1.0
        lethal, edible, lag, hazards = self._flames(state, now, T, tick)
        life_idle = ((cfg.idle_ex_s > 0.0 or cfg.idle_straight > 0 or cfg.idle_strict > 0) and tick > 0
                     and self._life_idle(state, T))
        idle_n = int(cfg.idle_straight) if life_idle else 0
        if life_idle and cfg.idle_ex_s > 0.0:
            extra = cfg.idle_ex_s / tick
            lethal = [(idxs, hk, s, ex0 + extra if s > 0.0 else ex0) for idxs, hk, s, ex0 in lethal]
            self.v14stats["idle_ex"] = self.v14stats.get("idle_ex", 0) + 1
        N = T.N
        p0 = T.idx[state.player]
        h0 = _DIDX.get(state.direction, 0)
        Hh, Hs = cfg.h_hard, cfg.h_soft
        D = T.D
        # ------------------------------------------------ worst-case occupancy (hard), per player tick 0..Hh+1
        occ = np.zeros((Hh + 3, N + 1), dtype=bool)
        near_any = False
        for idxs, hk, s, ex0 in lethal:
            dmin = min(int(D[p0, i]) for i in idxs)
            if dmin <= 16:
                near_any = True
            if s <= 0.0:
                for i in idxs:
                    occ[:, i] = True
                continue
            slo, shi = max(0.3, s - cfg.speed_slack_lo), min(1.0, s + cfg.speed_slack_hi)
            # v14b: a same-speed tailer (behind the player, heading at it) is one tick closer: one stalled tick
            # at a bend or a late turn key must not be fatal
            ex = ex0
            if hk is not None and s >= cfg.tailer_speed and dmin <= cfg.tailer_range and dmin > 0:
                fi = min(idxs, key=lambda i: int(D[p0, i]))
                fn = T.nbr[fi][hk]
                pn = T.nbr[p0][h0]
                if (fn >= 0 and int(D[fn, p0]) < dmin and (pn < 0 or int(D[pn, fi]) >= dmin)):
                    ex = float(cfg.tailer_ticks)
                    self.v14stats["tailer"] = self.v14stats.get("tailer", 0) + 1
            nmax = int(math.ceil(shi * (Hh + 2 + lag + ex))) + 1
            S = np.zeros(4 * N, dtype=bool)
            for i in idxs:
                if hk is None or dmin <= cfg.rev_first_near:
                    S[4 * i:4 * i + 4] = True
                else:
                    S[4 * i + hk] = True
            layers = [S.reshape(N, 4).any(axis=1)]
            for _ in range(nmax):
                nS = np.zeros(4 * N, dtype=bool)
                nS[T.t_dst[S[T.t_src]]] = True
                S = nS
                layers.append(S.reshape(N, 4).any(axis=1))
            for t in range(Hh + 3):
                lo = int(math.floor(slo * (t + lag + ex))) - 0
                hi = int(math.ceil(shi * (t + lag + ex)))
                lo = max(0, lo - 1)        # observation staleness: may be one step behind
                for n in range(lo, min(hi, nmax) + 1):
                    occ[t, :N] |= layers[n]
        for i in hazards:
            occ[:, i] = True
        # edible flames turn lethal at the (estimated) end of their window: omni spread from their cell after that
        base_s = cfg.speed_table.get((state.width, state.height), 0.95) / self._speed_factor()
        for ci, hk, rem_ticks, frozen, rem_full, _s_e in edible:
            t_end = max(0.0, rem_full - 1.0)
            dci = D[ci]
            for t in range(Hh + 3):
                if t >= t_end:
                    r = int(math.ceil(base_s * (t - t_end))) + (0 if frozen else 1)
                    occ[t, :N] |= dci <= r
        # time dilation: occupied at t if occupied at t-1 (swap) .. t+margin
        occd = occ.copy()
        occd[1:] |= occ[:-1]
        mg = cfg.margin
        if cfg.margin_l45 >= 0 and self._level_no(state) in (4, 5):
            mg = max(mg, cfg.margin_l45)
        if cfg.last_margin >= 0 and self._last_life():
            mg = cfg.last_margin              # rev3: wider worst-case timing margin on the last life
        for m in range(1, mg + 1):
            occd[:-m] |= occ[m:]
        wm = T.wrap_mask
        for m in range(mg + 1, mg + 1 + cfg.wrap_margin):
            occd[:-m, wm] |= occ[m:, wm]
        # ------------------------------------------------ backward survivability V_t (t = 0..Hh)
        V = np.zeros((Hh + 1, N + 1), dtype=bool)
        V[Hh, :N] = ~occd[Hh, :N]
        g0, g1, g2, g3 = T.g
        for t in range(Hh - 1, -1, -1):
            nxt = V[t + 1]
            V[t, :N] = ~occd[t, :N] & (nxt[g0] | nxt[g1] | nxt[g2] | nxt[g3])
        # graded worst-case survival length (fallback ranking)
        Ls = np.zeros((Hh + 1, N + 1), dtype=np.int32)
        Ls[:, N] = -1
        Ls[Hh, :N] = np.where(occd[Hh, :N], -1, 0)
        for t in range(Hh - 1, -1, -1):
            nx = Ls[t + 1]
            best = np.maximum(np.maximum(nx[g0], nx[g1]), np.maximum(nx[g2], nx[g3]))
            Ls[t, :N] = np.where(occd[t, :N], -1, best + 1)
        # ------------------------------------------------ stochastic occupancy probability (soft), ticks 0..Hs
        q = np.zeros((Hs + 2, N), dtype=np.float64)
        if lethal:
            wts = self._chase_weights(T, state, p0)
            for idxs, hk, s, ex0 in lethal:
                P = np.zeros(4 * N)
                for i in idxs:
                    if hk is None:
                        P[4 * i:4 * i + 4] += 0.25 / len(idxs)
                    else:
                        P[4 * i + hk] += 1.0 / len(idxs)
                if s <= 0.0:
                    q[:, :] += P.reshape(N, 4).sum(axis=1)[None, :]
                    continue
                # advance by the observation lag first
                steps = lag + ex0
                while steps > 1e-6:
                    a = min(1.0, steps)
                    mv = np.bincount(T.t_dst, weights=P[T.t_src] * wts, minlength=4 * N)
                    P = (1 - s * a) * P + s * a * mv
                    steps -= a
                prev = P.reshape(N, 4).sum(axis=1)
                q[0] += prev
                for t in range(1, Hs + 2):
                    mv = np.bincount(T.t_dst, weights=P[T.t_src] * wts, minlength=4 * N)
                    P = (1 - s) * P + s * mv
                    cur = P.reshape(N, 4).sum(axis=1)
                    q[t] += np.maximum(cur, prev)     # arrival this tick or swap with last tick's position
                    prev = cur
            np.clip(q, 0.0, 1.0, out=q)
        ql = (q * cfg.soft_kappa).tolist()
        # ------------------------------------------------ edible targets (hunt)
        eat_tabs = []        # per edible flame: list over t of dict cell->prob, valid while t < rem
        pursue = []          # speed hunt: per eat_tabs entry, (flame cell, closing divisor) or None (frozen)
        eat_meta = []        # rev6: per eat_tabs entry (flame cell, remaining ticks, closing divisor)
        for ci, hk, rem_ticks, frozen, rem_full, s_e in edible:
            if rem_ticks <= 0:
                continue
            eat_meta.append((ci, rem_ticks, 1.0 if frozen else max(0.3, 1.0 - 0.5 * s_e)))
            pursue.append(None if (frozen or not cfg.pursuit) else (ci, max(0.3, 1.0 - cfg.pursuit_close * s_e)))
            tmax = int(min(Hs, rem_ticks))
            if frozen:
                eat_tabs.append(([{ci: 1.0}] * (tmax + 1), tmax))
                continue
            P = np.zeros(4 * N)
            if hk is None:
                P[4 * ci:4 * ci + 4] = 0.25
            else:
                P[4 * ci + hk] = 1.0
            w_uni = 1.0 / T.t_nexit
            se = min(0.95, cfg.edible_speed / self._speed_factor())
            tabs = []
            prevc = P.reshape(N, 4).sum(axis=1)
            for t in range(tmax + 1):
                if t > 0:
                    mv = np.bincount(T.t_dst, weights=P[T.t_src] * w_uni, minlength=4 * N)
                    P = (1 - se) * P + se * mv
                cur = P.reshape(N, 4).sum(axis=1)
                both = np.maximum(cur, prevc)
                nz = np.nonzero(both > 0.02)[0]
                tabs.append({int(i): float(both[i]) for i in nz})
                prevc = cur
            eat_tabs.append((tabs, tmax))
        # ------------------------------------------------ targets
        idx = T.idx
        dots = {}
        orb_v = cfg.orb_v10 if cfg.orb_v10 > 0 else cfg.orb
        if cfg.orb_l12 > 0 and self._level_no(state) in (1, 2):
            orb_v = cfg.orb_l12
        for c in state.pellets:
            i = idx.get(c)
            if i is not None:
                dots[i] = cfg.dot
        orb_set = set()
        for c in state.bonuses:
            i = idx.get(c)
            if i is not None:
                dots[i] = orb_v
                orb_set.add(i)
        white_set = {i for i in dots if i not in orb_set}       # rev10: white dots (pellets that are not orbs)
        # rev2: level clock first (death cost / diamond value depend on the game still to play)
        clk = self._level_clock(state, now, len(dots)) if (cfg.farm or cfg.gold_dynamic) else None
        # rev10 end-of-level sweep (fresh HUD reading only)
        sw_ok = self._sweep_clock_ok(state, now, clk) if (cfg.end_sweep_s > 0 and clk is not None) else False
        sweep = bool(sw_ok and dots and clk[0] <= cfg.end_sweep_s)
        sw_T = None
        if sweep:
            sw_T = clk[0] / tick - lag if tick > 0 else 0.0
            for i in list(dots):
                dots[i] = cfg.sweep_orb if i in orb_set else cfg.sweep_dot
            self.v14stats["sweep"] = self.v14stats.get("sweep", 0) + 1
        self.sweep_now = sweep
        death_eff, gold_v = self._phase_values(state, clk)
        self._gold_v = gold_v
        # rev6: an eaten flame stays gone for the rest of the level (live): + permanent-removal value
        eat_v = cfg.eat
        if cfg.eat_rm_w > 0 and clk is not None:
            eat_v += cfg.eat_rm_w * min(1.0, max(0.0, clk[0]) / max(1.0, cfg.eat_rm_t))
        self._eat_v = eat_v
        self._death_v = death_eff
        kinds = dict(getattr(state, "powerup_kinds", None) or ())
        icons = {}
        gold_cells = []      # v16: (cell index, ticks left) of visible diamonds
        icon_age = {}        # icon cell index -> seconds since first sighting (ICON CHASE)
        if self._icon_seen is None:
            self._icon_seen = {}
        seen_icons = self._icon_seen
        live_icons = set()
        n_lethal = len(lethal)
        held = self._held_icons(state, now, T) if cfg.icon_hold_s > 0 else {}
        mem_ = self._icon_mem or {}
        for c in list(state.powerups) + list(held):
            i = idx.get(c)
            if i is None:
                continue
            if c in held:
                kind = held[c][0]
            else:
                kind = kinds.get(c, "utility")          # review F5c: unknown kind = no power
            key = (c, kind)
            live_icons.add(key)
            first_seen = seen_icons.setdefault(key, now)
            if cfg.icon_hold_s > 0 and c in mem_ and mem_[c][0] == kind:
                first_seen = min(first_seen, mem_[c][1])     # rev6: first sighting survives blink gaps
            life_ = cfg.gold_life_s if kind in ("goldRush", "triple") else cfg.icon_life_s
            exp_t = (life_ - cfg.icon_life_margin_s - max(0.0, now - first_seen)) / tick - lag
            if exp_t <= 0:
                continue                # rev2: expired (about to vanish): not a target, not "power", no last-dot rule
            if kind in ("goldRush", "triple"):
                gold_cells.append((i, exp_t))
            v_, kd_ = self._icon_value(kind, i, lethal, T, len(dots), tick)
            icons[i] = (v_, kd_, exp_t)
            icon_age[i] = max(0.0, now - first_seen)
        for key in [k_ for k_ in seen_icons if k_ not in live_icons]:
            del seen_icons[key]
        # rev4 icon economy: pellets eaten since the last icon spawn (class-level per board: survives a death)
        pacing = False
        dry = False
        ctr = self._icon_counter(state, now, live_icons) if (
            (cfg.pace or cfg.dry_clear or cfg.mag_econ) and (not cfg.econ_known_only or self._level_no(state) > 0)) \
            else None
        self.icon_ctr = ctr
        surplus = None
        dbox = None
        if ctr is not None and clk is not None and dots:
            nd_ = len(dots)
            spawns = max(0.0, clk[0] - cfg.pace_tail_s) / max(0.5, cfg.pace_cycle_s)
            need_ = max(0, cfg.icon_dots - ctr)
            surplus = nd_ - 1 - need_ - cfg.icon_dots * max(0.0, spawns - 1.0)
            if cfg.dry_clear and not icons and ctr + nd_ - 1 < cfg.icon_dots:
                dry = True                    # no further spawn possible on this board: finish it
            elif (cfg.pace and not sweep and ctr >= cfg.icon_dots and (cfg.pace_last_life or not self._last_life())
                  and (cfg.pace_hunt or not any(e[2] > 0 for e in edible))):
                pacing = surplus <= cfg.pace_slack and self.pace_wait_ok
            if cfg.mag_econ and not dry:
                dbox = self._dot_box(state, dots, T)
                for i_, iv_ in list(icons.items()):
                    if iv_[1] == "magnet":
                        x_, y_ = T.cells[i_]
                        waste = cfg.mag_waste_k * dbox(x_ - cfg.mag_box, y_ - cfg.mag_box, x_ + cfg.mag_box,
                                                       y_ + cfg.mag_box)
                        if waste > max(0.0, surplus):
                            # rev4: a magnet pulls every dot within Chebyshev 4 (live: 1723 of 2253 pulls at
                            # exactly 4) for ~6 s: on a dot-scarce board that burns several icons' worth of dots
                            icons[i_] = (-cfg.mag_avoid, iv_[1], iv_[2])
        if (cfg.clear_hard and cfg.farm_to_clock and dots and len(dots) <= cfg.mag_forbid_dots
                and (clk is None or clk[0] > cfg.clear_ok_s) and not sweep):
            reach_ = 2 * int(cfg.mag_r)
            dcs_ = [T.cells[j_] for j_ in dots]
            for i_, iv_ in list(icons.items()):
                if iv_[1] == "magnet":
                    mx_, my_ = T.cells[i_]
                    if any(max(abs(x_ - mx_), abs(y_ - my_)) <= reach_ for x_, y_ in dcs_):
                        icons[i_] = (-float(cfg.clear_hard_pen), iv_[1], iv_[2])
        self.pacing_now = pacing
        # v16 level clock + icon FARMING: leave the last farm_k dots, cycle icons until the clock runs out
        farm_dots = ()
        farming = False
        if dry:
            pass                              # rev4: no farming on a dry board
        elif pacing:
            farming = True                    # rev4: park like farming, every dot walked over costs pace_pen
        elif cfg.farm and clk is not None and dots and (cfg.farm_last_life or not self._last_life()) and len(dots) <= cfg.farm_k:
            tleft, final = clk
            if final:
                need = (max(T.Dl[p0][i] for i in dots) * cfg.final_tour_mult + 2) * tick + cfg.final_margin_s
                farming = tleft > need
            else:
                farming = True
            if cfg.farm_to_clock and (tleft <= cfg.clear_ok_s or sweep):
                farming = False               # rev3: the clock is (almost) out -- clearing costs nothing now
        self.farming_now = farming
        self.econ_dbg = (ctr, surplus, pacing, dry, farming, len(dots) + len(farm_dots))
        if farming:
            farm_dots = tuple(dots)
            dots = {}
            if getattr(T, "meanD", None) is None:
                Dm = np.where(T.D < 10 ** 4, T.D, 0)
                T.meanD = (Dm.sum(axis=1) / max(1, T.N)).tolist()
        seg = T.seg
        seg_left = [0] * T.nseg
        for i in dots:
            if seg[i] >= 0:
                seg_left[seg[i]] += 1
        nseg_left = sum(1 for x in seg_left if x > 0)
        dot_idx = np.array(sorted(dots), dtype=np.int32) if dots else None
        order = self._dot_order(T, p0, dots)
        Drow_list = Dl0 = T.Dl
        opos = {v: i for i, v in enumerate(order)}
        S_ = [0] * max(1, len(order))
        for i in range(1, len(order)):
            S_[i] = S_[i - 1] + Dl0[order[i - 1]][order[i]]
        eaten_stack = []
        eaten_t = []          # time each eaten_stack dot was eaten (same push/pop discipline)
        w_time, back_w, order_k = cfg.w_time, cfg.back_w, cfg.order_k
        # rev3: dots are worth little once the score is big (diamonds multiply the total): the collection terms
        # (time-to-clear, open segments) are scaled per level, so survival / icons weigh relatively more late
        coll = float(getattr(cfg, "coll_l%d" % self._level_no(state), 1.0))
        if self._last_life():
            coll *= cfg.coll_last
        w_time *= coll
        # dots next to a lethal flame are postponed (the order target skips them while they are hot)
        odanger = [0.0] * N
        fdl = [10 ** 4] * N
        if lethal:
            fd = np.min(np.stack([D[i] for idxs, hk, s, ex0 in lethal for i in idxs]), axis=0)
            fdl = fd.tolist()
            hot = np.maximum(0, cfg.hot_r - fd) * cfg.hot_w
            odanger = hot.tolist()
        # rev3 refuge territory: ticks until the first lethal flame can be at each cell (omni, path distance /
        # speed ratio, frozen = its own cell only); a leaf's territory = cells it reaches strictly before that
        arr_f = None
        terr_cache = {}
        terr_wt = cfg.terr_w + (cfg.terr_farm_w if farming else 0.0)
        if lethal and terr_wt:
            arr_f = np.full(N, 1e9)
            for idxs, hk, s_, ex0 in lethal:
                for i in idxs:
                    if s_ > 0.0:
                        np.minimum(arr_f, D[i, :N] / max(0.3, s_) - lag - ex0, out=arr_f)
                    else:
                        arr_f[i] = 0.0
            arr_f -= cfg.terr_margin
        visited = np.zeros(N, dtype=bool)
        vcount = [0] * N
        blocked_first = {idx[c] for c in getattr(state, "enemy_predictions", ()) if c in idx}
        powered_kinds = {"freeze", "flameHunter"}
        eff_ticks = {k: v / tick for k, v in cfg.effect_s.items()}
        gam = [cfg.gamma ** t for t in range(Hs + 2)]
        nbr, deg = T.nbr, T.deg
        occl = occd.tolist()
        Vl = V.tolist()
        dist_w, seg_w, death = cfg.dist_w, cfg.seg_w * coll, (self._death_v or cfg.death)
        h_strict = cfg.h_strict
        gap_n = int(math.ceil(cfg.turn_gap_s / tick - 1e-9)) if (cfg.turn_gap_s > 0 and tick > 0) else 0
        h_prune = max(h_strict, int(cfg.idle_strict)) if (life_idle and cfg.idle_strict > 0) else h_strict
        h_prune0 = h_prune
        hp_cur = [h_prune]          # rev8: per-first-move prune tick (flee commitment relaxes it for the kept route)
        fp0_ = getattr(self, "_s8_flee", None)
        flee_on = bool(cfg.flee_commit and fp0_ is not None and 0.0 <= now - fp0_ <= cfg.flee_commit_s)
        occ_pen = (self._death_v or cfg.death) * cfg.occ_w
        Ls = Ls.tolist()
        budget = [cfg.max_steps]
        n_eat = len(eat_tabs)
        p0_pur, g_pur, mrg_pur = cfg.pursuit_p0, cfg.pursuit_g, cfg.pursuit_margin
        best_leaf = {}
        prev = self._prev
        prev_next = None
        if prev is not None:
            pth = prev
            if p0 in pth:
                j = pth.index(p0)
                if j + 1 < len(pth):
                    prev_next = pth[j + 1]

        n_order = len(order) if order else 10 ** 9
        n_o_all = len(order) if order else 0
        # rev3 farm-to-clock: the path may not eat the last keep_n dots while the clock still runs
        tleft_now = clk[0] if clk is not None else None
        no_clear = bool(cfg.farm_to_clock) and (tleft_now is None or tleft_now > cfg.clear_ok_s) and not dry \
            and not sweep
        # rev10 kept dot white: (white dot cells, pen) while the never-clear rule holds and orbs are left
        kw_set = white_set if (cfg.keep_white and no_clear and orb_set and white_set
                               and len(white_set) <= cfg.keep_white_max) else None
        orb_farm = orb_set if (cfg.farm_orb_v or cfg.pace_orb_k != 1.0) else set()
        pre_rows = None
        if (cfg.presweep_w > 0 and sw_ok and farm_dots and len(farm_dots) <= cfg.presweep_n and tleft_now is not None
                and cfg.end_sweep_s < tleft_now <= cfg.end_sweep_s + cfg.presweep_s):
            pre_rows = [Dl0[fd] for fd in farm_dots]      # rev10 pre-sweep: park within reach of the kept dots
            pre_r = cfg.farm_near_r + 1
        keep_n = max(1, int(cfg.farm_keep)) if no_clear else 1
        n_clear = max(1, n_order - (keep_n - 1)) if order else n_order
        clear_pen = float(cfg.clear_hard_pen) if cfg.clear_hard else float(cfg.farm_clear_pen)
        # rev3: magnet pulls (active effect, or picked up on the path) can eat the kept dots through walls
        all_dots = list(dots) + list(farm_dots)
        mag_rem = 0
        mag_icons = {i for i, iv in icons.items() if iv[1] == "magnet"}
        if no_clear and all_dots and len(all_dots) <= cfg.mag_check_n:
            try:
                for e_ in self.belief.active_effects(now):
                    if e_.kind == "magnet":
                        mag_rem = max(mag_rem, int(math.ceil((cfg.mag_s - (now - e_.onset)) / tick)) + 1)
            except Exception:
                mag_rem = 0
        mag_on = no_clear and bool(all_dots) and len(all_dots) <= cfg.mag_check_n and (mag_rem > 0 or bool(mag_icons))
        mag_ticks = int(math.ceil(cfg.mag_s / tick)) + 1
        mag_zone = {}
        if mag_on:
            cells_ = T.cells
            R_ = cfg.mag_r
            for d_ in all_dots:
                dx_, dy_ = cells_[d_]
                mag_zone[d_] = {j for j, (x_, y_) in enumerate(cells_) if abs(x_ - dx_) <= R_ and abs(y_ - dy_) <= R_}

        def survivors(path, limit):
            """rev3: dots of the level left after the path (walked over or magnet-pulled), counting up to limit."""
            a_ = 0 if mag_rem > 0 else None
            if a_ is None and mag_on:
                for j_, c_ in enumerate(path):
                    if c_ in mag_icons:
                        a_ = j_
                        break
            win = set(path[a_:a_ + max(mag_rem, mag_ticks)]) if (mag_on and a_ is not None) else None
            if win is not None and cfg.clear_hard and path and a_ + max(mag_rem, mag_ticks) > len(path):
                win.add(path[-1])         # rev6: the pull outlasts the plan: the bot is still around its end
            pset = set(path)
            n_ = 0
            for d_ in all_dots:
                if d_ in pset:
                    continue
                if win is not None and not mag_zone[d_].isdisjoint(win):
                    continue
                n_ += 1
                if n_ >= limit:
                    break
            return n_

        def leaf_value(u, t, val, palive, nsl):
            # cost to clear the level from the leaf: entry into the remaining global order (first K candidates,
            # hot dots postponed, skipped order dots cost a come-back) + the order's remaining edge length with
            # the dots this path ate cut out (runs of removed order positions)
            n_o = len(order)
            if n_o == 0:
                return val - death * (1.0 - palive)
            rem_idx = sorted(opos[v] for v in eaten_stack)
            if len(rem_idx) >= n_o:
                return val + palive * cfg.clear_bonus - w_time * t - death * (1.0 - palive)
            removed = set(rem_idx)
            f = 0
            while f in removed:
                f += 1
            base = S_[n_o - 1] - S_[f]
            i = 0
            nr = len(rem_idx)
            while i < nr:
                a = rem_idx[i]
                b = a
                while i + 1 < nr and rem_idx[i + 1] == b + 1:
                    i += 1
                    b += 1
                i += 1
                if a <= f:
                    continue
                pa = order[a - 1]
                cut = Dl0[pa][order[a]] + (S_[b] - S_[a])
                if b + 1 < n_o:
                    nx = order[b + 1]
                    cut += Dl0[order[b]][nx] - Dl0[pa][nx]
                base -= cut
            def entry(cell):
                best = None
                j = 0
                k = f
                row = Dl0[cell]
                while k < n_o and j < order_k:
                    if k not in removed:
                        o = order[k]
                        sc = row[o] + odanger[o] + back_w * j
                        if best is None or sc < best:
                            best = sc
                        j += 1
                    k += 1
                return best or 0
            tt = t + entry(u)
            if cfg.lastdot_ctg and eaten_stack and eaten_stack[-1] != u:
                # live/sim fix: a leaf is forced on to the next junction / decision; charge the time to clear
                # from the last dot eaten when that is shorter (the tail past it is not committed). Without this
                # a path that wanders first and ends exactly at a dot beat the direct one (abandoned dots, loops)
                tt = min(tt, eaten_t[-1] + entry(eaten_stack[-1]))
            return val - w_time * (base + tt) - seg_w * nsl - death * (1.0 - palive)

        results = {}
        gold_res = {}            # rev6 must-take: per first move, the best plan that takes a diamond
        gold_must = bool(cfg.gold_must)

        def walk(u, k, t, dec, val, palive, nsl, eatp, pw_until, hard, path, first, lk=-99):
            # move from u in direction k, follow the corridor until a decision, dead end handled by reversal
            while True:
                if budget[0] <= 0:
                    break
                budget[0] -= 1
                v = nbr[u][k]
                t += 1
                powered = t < pw_until or t < shield_t
                if not powered:
                    if t <= Hh and occl[t][v]:
                        if t <= hp_cur[0] and hard_mode[0] and not gold_open:
                            return
                        if t < hard:
                            hard = t
                    # worst-case-safe so far and inside the hard horizon: the stochastic risk is already covered
                    qq = ql[t][v] if (t <= Hs and (t > Hh or hard <= t)) else 0.0
                    if qq > 0.0:
                        palive *= (1.0 - qq) if qq < 1.0 else 0.0
                path.append(v)
                undo = None
                vc = vcount[v]
                if vc == 0:
                    w = dots.get(v)
                    if w is not None:
                        if sw_T is None or t <= sw_T:
                            val += palive * gam[t] * w
                        visited[v] = True
                        s_ = seg[v]
                        if s_ >= 0:
                            seg_left[s_] -= 1
                            if seg_left[s_] == 0:
                                nsl -= 1
                        undo = v
                        eaten_stack.append(v)
                        eaten_t.append(t)
                    iv = icons.get(v)
                    if iv is not None and t <= iv[2]:
                        # rev3: non-diamond icons are discounted by palive ** icon_risk_pow (cycle icons safely)
                        val += (palive if (icon_rp == 1.0 or iv[1] in ("goldRush", "triple"))
                                else palive ** icon_rp) * gam[t] * iv[0]
                        if iv[1] in powered_kinds:
                            pw_until = max(pw_until, t + eff_ticks.get(iv[1], 30))
                if n_eat:
                    neweat = None
                    for e in range(n_eat):
                        tabs, tmax = eat_tabs[e]
                        if t <= tmax and eatp[e] < 0.999:
                            pe = tabs[t].get(v)
                            pu_ = pursue[e]
                            if pu_ is not None:
                                tc = t + Drow_list[v][pu_[0]] / pu_[1]
                                if tc <= tmax - mrg_pur:
                                    pp = p0_pur * g_pur ** tc
                                    if pe is None or pp > pe:
                                        pe = pp
                            if pe:
                                if neweat is None:
                                    neweat = list(eatp)
                                if pe > neweat[e]:
                                    gain = pe - neweat[e]
                                    neweat[e] = pe
                                    val += palive * gam[t] * eat_v * gain
                    if neweat is not None:
                        eatp = neweat
                vcount[v] = vc + 1
                clr = undo is not None and len(eaten_stack) >= n_clear
                if clr:
                    # (rev3: charged BEFORE the dot-cell leaf below, which used to score the clear unpenalised)
                    if no_clear:
                        val -= clear_pen               # rev3 farm-to-clock: never eat the last farm_keep dots
                    elif icons and not (sweep and not gold_cells) and not gold_taken(path):
                        val -= cfg.farm_clear_pen      # never clear the level while ANY icon is up (spawn cycle)
                                                       # (rev10 sweep: only while a diamond is up)
                if undo is not None and t >= 2 and fdl[v] >= cfg.prefix_clear and palive > 0.97:
                    # live/sim fix (calm areas): every dot eaten is also a candidate leaf, so a path that wanders
                    # first and ends exactly at a dot no longer beats the direct one (abandoned dots, loops)
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp)
                if clr:
                    # live/sim fix: the level is cleared HERE; ending the path at the last dot (instead of at the
                    # next junction / horizon) stops "clear later but end the path sooner" from winning (loops)
                    pending_undo.append(undo)
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp)
                    return
                if prefix_ok and undo is not None and t >= h_strict:
                    # fix1c (-loops, real-board replay: deaths 125->115, loop time 702->464 s): in calm
                    # collection also score the path right after each eaten dot -- the cost-to-go assumes free
                    # reversal, the search does not, so deep leaves lost to short junction-dense loops
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp)
                stop = t >= Hs
                if not stop:
                    d = deg[v]
                    if d == 2:
                        nk = next(e for e in range(4) if nbr[v][e] >= 0 and e != _REV[k])
                        # continue corridor without recursion (undo list handled by unwinding path)
                        pending_undo.append(undo)
                        if dec == 0 and t <= cfg.excursion_t and undo is not None and exc_left[0] > 0:
                            # v14b: first-leg excursion = turn back inside the corridor after eating here
                            # (partial corridor sweeps instead of all-or-nothing corridors)
                            b0 = budget[0]
                            budget[0] = min(b0, cfg.excursion_budget)
                            used0 = budget[0]
                            mark = len(path)
                            walk(v, _REV[k], t, dec + 1, val - cfg.rev_cost, palive, nsl, eatp, pw_until, hard,
                                 path, first, t)
                            unwind(mark)
                            budget[0] = b0 - (used0 - budget[0])
                            exc_left[0] -= cfg.excursion_budget
                        u, k = v, nk
                        continue
                    if d == 1:
                        pending_undo.append(undo)
                        u, k = v, _REV[k]
                        continue
                    if dec >= cfg.max_decisions:
                        stop = True
                if stop:
                    pending_undo.append(undo)
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp)
                    return
                pending_undo.append(undo)
                exits = [e for e in range(4) if nbr[v][e] >= 0 and e != _REV[k]]
                if t < idle_n and k in exits:
                    exits = [k]                # rev5 idle_straight: no second key yet at the life start
                elif gap_n and t - lk < gap_n and k in exits:
                    exits = [k]                # rev6 turn gap: the previous key has not been seen to act yet
                if len(exits) > 1 and n_o_all and cfg.best_first:
                    # live/sim fix: the step budget runs out in dense junction areas before later siblings are
                    # searched; expand the branch toward the next uneaten order dot first (best-first siblings)
                    j_ = 0
                    while j_ < n_o_all and visited[order[j_]]:
                        j_ += 1
                    if j_ < n_o_all:
                        row_t = Dl0[order[j_]]
                        exits.sort(key=lambda e: row_t[nbr[v][e]])
                for e in exits:
                    mark = len(path)
                    walk(v, e, t, dec + 1, val, palive, nsl, eatp, pw_until, hard, path, first,
                         lk if e == k else t)
                    unwind(mark)
                return

        pending_undo = []

        def unwind(mark):
            while len(path_ref) > mark:
                c = path_ref.pop()
                vcount[c] -= 1
                und = pending_undo.pop()
                if und is not None:
                    visited[und] = False
                    eaten_stack.pop()
                    eaten_t.pop()
                    s_ = seg[und]
                    if s_ >= 0:
                        seg_left[s_] += 1

        def gold_taken(path):
            for gi, gexp in gold_cells:
                if gi in path and path.index(gi) + 1 <= gexp:
                    return True
            return False

        def finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp=()):
            # hard leaf check: worst-case survivable to the hard horizon from the leaf
            gold = gold_open and gold_taken(path)
            if t < Hh and t >= pw_until and not Vl[t][v]:
                ft = t + 1 + int(Ls[t][v]) if Ls[t][v] >= 0 else t
                if ft <= hp_cur[0] and hard_mode[0] and not gold:
                    return
                if ft < hard:
                    hard = ft
            if gold_open and hard <= hp_cur[0] and hard_mode[0] and not gold:
                return       # v16: the walk let it through only for the diamond
            score = leaf_value(v, t, val, palive, nsl)
            if hunt_leaf and eatp:
                # rev6: edible flames not yet caught on this path that the leaf can still reach inside the window
                row_ = Drow_list[v]
                for e_, (ci_, rt_, cl_) in enumerate(eat_meta):
                    left_ = 1.0 - eatp[e_]
                    if left_ > 0.3:
                        tc_ = t + row_[ci_] / cl_
                        if tc_ <= rt_:
                            score += hunt_leaf * palive * left_ * eat_v * cfg.hunt_leaf_g ** (tc_ - t)
            if hard <= Hh:
                x = (Hh + 1 - hard) / Hh
                score -= occ_pen * (cfg.gold_occ if gold else 1.0) * x * x
            if mag_on and not farm_dots and len(eaten_stack) < n_clear and survivors(path, keep_n) < keep_n:
                score -= clear_pen                     # rev3: the magnet would pull the last dots
            if farm_dots:
                if pacing:
                    # rev4 (many dots): set arithmetic instead of the per-dot list scan of the farm branch
                    n_eat_ = len(pace_set.intersection(path))
                    left_ = [fd for fd in farm_dots if fd not in path] if len(farm_dots) - n_eat_ <= keep_n + 1 \
                        else farm_dots
                    score -= cfg.pace_pen * n_eat_
                    if orb_farm and n_eat_:
                        # rev10: an orb eaten while pacing costs pace_pen x pace_orb_k (eat blue, save white)
                        score += cfg.pace_pen * (1.0 - cfg.pace_orb_k) * len(orb_farm.intersection(path))
                    if mag_pace_t > 0:
                        pre = path[:mag_pace_t]
                        xs_ = [cxs[j] for j in pre]
                        ys_ = [cys[j] for j in pre]
                        mb = cfg.mag_box
                        score -= cfg.pace_pen * cfg.mag_pace_k * dbox(min(xs_) - mb, min(ys_) - mb,
                                                                     max(xs_) + mb, max(ys_) + mb)
                else:
                    left_ = [fd for fd in farm_dots if fd not in path]
                    if orb_farm and cfg.farm_orb_v:
                        score += cfg.farm_orb_v * palive * len(orb_farm.intersection(path))   # rev10: bank orbs
                if not left_ or (no_clear and len(left_) < min(keep_n, len(farm_dots))) or (
                        mag_on and survivors(path, keep_n) < keep_n):
                    score -= clear_pen if no_clear else cfg.farm_clear_pen   # would clear the level: farming ends
                elif len(left_) <= keep_n and any(not farm_near_of(x).isdisjoint(path[:near_n]) for x in left_):
                    score -= cfg.farm_near_pen         # latency: a key late near the last dot eats it
                score -= cfg.center_w * (meanE[v] if meanE is not None else meanD[v])
                if pre_rows is not None:
                    score -= cfg.presweep_w * max(0, min(r_[v] for r_ in pre_rows) - pre_r)
                if cfg.farm_safe_w:
                    score += cfg.farm_safe_w * min(fdl[v], cfg.farm_safe_cap)
                if pocket_m is not None and pocket_m[v]:
                    score -= cfg.farm_pocket_w
            if kw_set is not None and all(c_ in path for c_ in kw_set):
                # rev10 kept dot white: every white dot eaten, only orbs would be left to hold the level open
                score -= cfg.keep_white_pen
            if pocket_g is not None and pocket_g[v] and fdl[v] < cfg.pocket_r:
                score -= cfg.pocket_w * (1.0 - fdl[v] / cfg.pocket_r)
            if arr_f is not None and not gold:
                key_ = (v, t)
                tr = terr_cache.get(key_)
                if tr is None:
                    tr = terr_cache[key_] = int(np.count_nonzero(D[v, :N] + t < arr_f))
                if tr < cfg.terr_cap:
                    score -= terr_wt * (1.0 - tr / cfg.terr_cap)
            r = results.get(first)
            if r is None or score > r[0]:
                results[first] = (score, tuple(path), hard, palive, val, max(eatp) if eatp else 0.0)
            if gold and gold_must:
                r = gold_res.get(first)
                if r is None or score > r[0]:
                    gold_res[first] = (score, tuple(path), hard, palive, val, max(eatp) if eatp else 0.0)

        icon_rp = float(cfg.icon_risk_pow)
        hunt_leaf = float(cfg.hunt_leaf_w) if eat_meta else 0.0
        if cfg.icon_rp_last > 0 and self._last_life():
            icon_rp = float(cfg.icon_rp_last)
        pocket_m = T.pocket_mask() if (farm_dots and cfg.farm_pocket_w) else None
        pocket_g = T.pocket_mask() if cfg.pocket_w else None
        hard_mode = [True]
        prefix_ok = cfg.prefix_calm and n_eat == 0 and not near_any
        meanD = T.meanD if farm_dots else None
        pace_set = set(farm_dots) if pacing else None
        meanE = None
        if pacing and cfg.pace_empty_center:
            emp = np.array([j for j in range(N) if j not in pace_set], dtype=np.int32)
            if len(emp):
                Dm_ = D[:N][:, emp]
                meanE = np.where(Dm_ < 10 ** 4, Dm_, 0).mean(axis=1).tolist()
        mag_pace_t = 0
        cxs = cys = None
        if pacing and cfg.mag_econ and dbox is not None:
            try:
                for e_ in self.belief.active_effects(now):
                    if e_.kind == "magnet":
                        mag_pace_t = max(mag_pace_t, int(math.ceil((cfg.mag_s - (now - e_.onset)) / tick)) + 1)
            except Exception:
                mag_pace_t = 0
            if mag_pace_t > 0:
                cxs = [c_[0] for c_ in T.cells]
                cys = [c_[1] for c_ in T.cells]
        # rev3: under the speed power-up a late key overshoots ~2x the cells: wider / longer near-last-dot check
        fast = self._sf > 1.2
        near_r = cfg.farm_near_r + (1 if fast else 0)
        near_n = int(cfg.farm_near_n * (1.6 if fast else 1.0))
        farm_near = {}

        def farm_near_of(fd):
            # rev4: lazily (pacing farms over many dots; the near-last-dot zone is needed for the last few only)
            z = farm_near.get(fd)
            if z is None:
                z = farm_near[fd] = {j for j in range(T.N) if 0 < T.Dl[fd][j] <= near_r}
            return z
        gold_open = bool(gold_cells) and cfg.gold > 0 and not (cfg.gold_last_strict and self._last_life())
        # rev2: an active shield (one hit, spec) is counted ONLY for a diamond grab: flames non-lethal until
        # shield_s - shield_safety_s after its pickup
        shield_t = 0
        if gold_open:
            try:
                for e_ in self.belief.active_effects(now):
                    if e_.kind in ("utility", "shield"):
                        shield_t = max(shield_t, int((cfg.shield_s - cfg.shield_safety_s - (now - e_.onset)) / tick))
            except Exception:
                shield_t = 0
        exc_left = [0]
        path_ref = []
        firsts = [k for k in range(4) if nbr[p0][k] >= 0]
        ph0_ = getattr(self, "_s9_hard", None)
        prev_hard = ph0_[1] if (ph0_ is not None and 0.0 <= now - ph0_[0] <= cfg.prune_hyst_s) else {}
        if firsts and all(nbr[p0][k] in blocked_first for k in firsts):
            blocked_first = set()          # controller re-plan blocked everything: rate all moves again
        for attempt in (0, 1):
            hard_mode[0] = attempt == 0
            results.clear()
            gold_res.clear()
            for k in firsts:
                v = nbr[p0][k]
                if v in blocked_first:
                    continue
                budget[0] = cfg.max_steps // max(1, len(firsts))
                exc_left[0] = cfg.excursion_total
                path_ref.clear()
                pending_undo.clear()
                bonus = 0.0
                if k == _REV[h0] and nbr[p0][h0] >= 0:
                    bonus -= cfg.rev_cost
                if prev_next is not None and v == prev_next:
                    bonus += cfg.commit * (cfg.speed_commit_mult if self._sf > 1.2 else 1.0)
                hp_cur[0] = (max(0, h_prune0 - cfg.flee_prune_relax) if (flee_on and prev_next is not None
                                                                          and v == prev_next) else h_prune0)
                ph_ = prev_hard.get(T.cells[v]) if cfg.prune_hyst > 0 else None
                if ph_ is not None and ph_ > h_prune0:
                    hp_cur[0] = min(hp_cur[0], max(0, h_prune0 - cfg.prune_hyst))
                walk(p0, k, 0, 0, bonus, 1.0, nseg_left, [0.0] * n_eat, -1, 99, path_ref, k,
                     -99 if (k == h0 and nbr[p0][h0] >= 0) else 0)
                unwind(0)
            if results:
                break
        mode = "collect"
        if not results:
            return None, "v14-none"
        k_best = max(results, key=lambda k: results[k][0])
        rev_margin = cfg.rev_hyst * (cfg.speed_hyst_mult if (self._sf > 1.2 and cfg.rev_hyst > 0) else 1.0)
        if cfg.speed_rev_w > 0 and self._sf > 1.2 and nbr[p0][h0] >= 0 and k_best == _REV[h0]:
            pth_ = results[k_best][1]
            kr_ = _REV[h0]
            cur_, d_ = p0, None
            for j_, c_ in enumerate(pth_[:cfg.speed_rev_d + 1]):
                if nbr[cur_][kr_] != c_:
                    d_ = j_                    # the plan leaves the straight way back after j_ cells
                    break
                cur_ = c_
            if d_ is not None and 1 <= d_ <= cfg.speed_rev_d:
                rev_margin = max(rev_margin, 0.0) + cfg.speed_rev_w * (2 * d_ + 2)
                self.v14stats["speed_rev_chk"] = self.v14stats.get("speed_rev_chk", 0) + 1
        if rev_margin > 0 and nbr[p0][h0] >= 0 and k_best == _REV[h0]:
            keep_ = [k for k in results if k != k_best]
            if keep_:
                kb_ = max(keep_, key=lambda k: results[k][0])
                if results[kb_][2] > h_strict + 2 and results[k_best][0] - results[kb_][0] < rev_margin:
                    k_best = kb_
                    self.v14stats["rev_hyst"] = self.v14stats.get("rev_hyst", 0) + 1
        # live fix (routing / calm ping-pong): with no threat, no hunt and no power-up in play, FOLLOW the global
        # dot order (open TSP, kept across calls) instead of re-ranking 34-tick leaves every tick. The leaf ranking
        # is horizon-limited and flips between near-equal routes (loops, abandoned dots); the order does not.
        calm_k = None
        if (cfg.calm_follow and order and not icons and not any(e[2] > 0 for e in edible)
                and fdl[p0] >= cfg.calm_dist):
            # keep the target until it is eaten (the anytime 2-opt may reshuffle the order head every call)
            tg = self._calm_tgt if (self._calm_tgt is not None and self._calm_tgt in dots
                                     and Dl0[p0][self._calm_tgt] <= Dl0[p0][order[0]] + cfg.calm_keep) else order[0]
            self._calm_tgt = tg
            row_t = Dl0[tg]
            cand = [k for k in results if results[k][2] > Hh and results[k][3] >= 0.98]
            if cand:
                calm_k = min(cand, key=lambda k: (row_t[nbr[p0][k]], 0 if nbr[p0][k] in dots else 1,
                                                 0 if k == h0 else 1))
                if row_t[nbr[p0][calm_k]] < row_t[p0] or tg == p0:
                    k_best = calm_k
                    self.v14stats["calm"] = self.v14stats.get("calm", 0) + 1
                else:
                    calm_k = None
        # v14b route commitment (anti back-and-forth): the per-tick shift of the worst-case flame sets makes two
        # near-equal routes (e.g. both "fail late") swap rank every tick -> keep the committed route unless it is
        # about to violate worst-case safety, an alternative is worst-case safe while it is not, or the gain is clear
        if cfg.commit_hold and prev_next is not None and calm_k is None:
            kc = next((k for k in results if nbr[p0][k] == prev_next), None)
            if kc is not None and kc != k_best:
                sb, _, hb = results[k_best][:3]
                sc, _, hc = results[kc][:3]
                is_rev = k_best == _REV[h0] and T.deg[p0] > 1
                margin = cfg.commit_margin_rev if is_rev else cfg.commit_margin
                if not ((hb > Hh and hc <= Hh) or hc <= cfg.commit_fail or sb - sc > margin):
                    k_best = kc
                    self.v14stats["commit_hold"] = self.v14stats.get("commit_hold", 0) + 1
        # review F2: reversal LOCK (a penalty cannot work: value swings are 15-200). After a reversal, refuse
        # another one for rev_lock_s unless the best non-reversing option fails the worst case imminently.
        if cfg.rev_lock_s > 0 and nbr[p0][h0] >= 0 and k_best == _REV[h0]:
            keep = [k for k in results if k != k_best]
            lt, lk, lfirst = self._lrev if isinstance(self._lrev, tuple) else (-1e9, None, -1e9)
            same = lk == k_best and 0.0 <= now - lt <= 0.6      # the same reversal re-decided (key latency)
            if keep and not same and 0.0 <= now - lfirst < cfg.rev_lock_s:
                kb = max(keep, key=lambda k: results[k][0])
                hunt_gain = (results[k_best][0] - results[kb][0]) if any(e[2] > 0 for e in edible) else 0.0
                if results[kb][2] > h_strict + 2 and hunt_gain < cfg.rev_lock_hunt:
                    k_best = kb
                    self.v14stats["rev_lock"] = self.v14stats.get("rev_lock", 0) + 1
                    if _DBG:
                        print("LOCK", round(now, 2), T.cells[p0], "gain", round(hunt_gain, 1), "edible",
                              [(round(e[2], 1)) for e in edible], {(_DIRS[k].value): round(r[0], 1) for k, r in results.items()})
            if k_best == _REV[h0]:
                self._lrev = (now, k_best, lfirst if same else now)
        # v19.5m3 fix B: anti-jiggle reversal lock (see V14Config.jiggle_lock_s)
        if cfg.jiggle_lock_s > 0:     # (also at a corner / T where going straight on is a wall: the live jiggle)
            # (last decision ts, reversal direction, first decision ts, acted = the heading has turned to it since)
            jr_ = self._jig_rev if isinstance(self._jig_rev, tuple) else (-1e9, None, -1e9, True)
            if jr_[1] == h0 and not jr_[3]:
                jr_ = (jr_[0], jr_[1], jr_[2], True)
                self._jig_rev = jr_
            if k_best == _REV[h0]:
                # the same, not yet acted reversal re-decided while its key is in flight
                jsame_ = jr_[1] == k_best and not jr_[3] and 0.0 <= now - jr_[0] <= 0.6
                if (not jsame_ and 0.0 <= now - jr_[2] < cfg.jiggle_lock_s and not sweep
                        and not any(e[2] > 0 for e in edible)):
                    jk_ = [k for k in results if k != k_best]
                    if jk_:
                        jb_ = max(jk_, key=lambda k: results[k][0])
                        if (results[jb_][2] > Hh and results[jb_][3] >= 0.98
                                and results[k_best][0] - results[jb_][0] < cfg.jiggle_margin):
                            k_best = jb_
                            self.v14stats["jiggle_lock"] = self.v14stats.get("jiggle_lock", 0) + 1
                if k_best == _REV[h0]:
                    self._jig_rev = (now, k_best, jr_[2] if jsame_ else now, False)
        # rev6 NEVER CLEAR EARLY: escape exception only (every non-clearing move near-certain death)
        if cfg.clear_hard and no_clear and len(results) > 1:
            clr_ = [k for k in results if results[k][0] < -0.5 * clear_pen]
            nc_ = [k for k in results if results[k][0] >= -0.5 * clear_pen]
            if clr_ and nc_ and all(results[k][3] < cfg.clear_escape_alive and results[k][2] <= h_strict + 2
                                    for k in nc_):
                kc_ = max(clr_, key=lambda k: results[k][0])
                if results[kc_][3] >= cfg.clear_escape_alive:
                    k_best = kc_
                    self.v14stats["clear_escape"] = self.v14stats.get("clear_escape", 0) + 1
        # rev8 FLEE COMMITMENT (see V14Config.flee_commit)
        if cfg.flee_commit and flee_on:
            self.v14stats["flee_on"] = self.v14stats.get("flee_on", 0) + 1
            if prev_next is None:
                self.v14stats["flee_on_noprev"] = self.v14stats.get("flee_on_noprev", 0) + 1
        if cfg.flee_commit and prev_next is not None and len(results) > 1:
            fp_ = getattr(self, "_s8_flee", None)
            lag_t_ = h_strict + 2 + int(math.ceil(lag))
            if fp_ is not None and 0.0 <= now - fp_ <= cfg.flee_commit_s and results[k_best][2] <= lag_t_:
                kc_ = next((k for k in results if nbr[p0][k] == prev_next), None)
                self.v14stats["flee_chk"] = self.v14stats.get("flee_chk", 0) + 1
                if kc_ is None:
                    self.v14stats["flee_chk_nokc"] = self.v14stats.get("flee_chk_nokc", 0) + 1
                elif kc_ == k_best:
                    self.v14stats["flee_chk_same"] = self.v14stats.get("flee_chk_same", 0) + 1
                if kc_ is not None and kc_ != k_best:
                    sb_, _, hb_, ab_ = results[k_best][:4]
                    sc_, _, hc_, ac_ = results[kc_][:4]
                    if hc_ > h_strict - cfg.flee_prune_relax and not (hb_ >= hc_ + cfg.flee_commit_t or ab_ >= ac_ + cfg.flee_commit_alive
                                               or sb_ - sc_ > cfg.flee_commit_margin):
                        k_best = kc_
                        self.v14stats["flee_commit"] = self.v14stats.get("flee_commit", 0) + 1
        # rev6 DIAMOND MUST-TAKE (overrides dots / icons / flames / pacing / commitment / reversal lock)
        gold_k = None
        if gold_must and gold_open and gold_res:
            gold_hs = int(cfg.gold_h_strict or h_strict)
            ok_ = [k for k, r in gold_res.items() if r[3] >= cfg.gold_must_alive and r[2] > gold_hs
                   and not (cfg.clear_hard and no_clear and r[0] < -0.5 * clear_pen)]
            if ok_:
                gold_k = max(ok_, key=lambda k: gold_res[k][0])
                kc_ = next((k for k in ok_ if prev_next is not None and nbr[p0][k] == prev_next), None)
                if kc_ is not None and gold_res[gold_k][0] - gold_res[kc_][0] < cfg.gold_commit_margin:
                    gold_k = kc_
                # rev8: no diamond-route reversal for a small value gap (another route also takes it)
                if cfg.gold_rev_margin > 0 and nbr[p0][h0] >= 0 and gold_k == _REV[h0]:
                    nr_ = [k for k in ok_ if k != gold_k]
                    if nr_:
                        kn_ = max(nr_, key=lambda k: gold_res[k][0])
                        gm_ = cfg.gold_rev_margin * (cfg.speed_hyst_mult if self._sf > 1.2 else 1.0)
                        if gold_res[gold_k][0] - gold_res[kn_][0] < gm_:
                            gold_k = kn_
                            self.v14stats["gold_rev_hyst"] = self.v14stats.get("gold_rev_hyst", 0) + 1
                if gold_k != k_best or not gold_taken(list(results[k_best][1])):
                    self.v14stats["gold_must"] = self.v14stats.get("gold_must", 0) + 1
                k_best = gold_k
                results[k_best] = gold_res[k_best]
        self._gold_status = ("commit" if gold_k is not None else
                             ("unsafe" if gold_res else "no-path")) if (gold_open and gold_cells) else None
        score, path, hard, palive, val, eat_gain = results[k_best]
        self.last_candidates = [[_DIRS[k].value, round(float(r[0]), 1), int(r[2]), round(float(r[3]), 3)]
                                for k, r in sorted(results.items(), key=lambda kv: -kv[1][0])]
        if hard > Hh:
            self.v14stats["hard_safe"] += 1
        else:
            self.v14stats["soft"] += 1
            # review F2: "survive" (controller PRESEND_OVERRIDE_MODES, fear holds) only when the failure is
            # imminent; a late worst-case failure is ordinary collection with a risk note
            if hard <= h_strict + 2 + int(math.ceil(lag)):
                mode = "survive"
        self._s8_flee = now if mode == "survive" else None
        if cfg.prune_hyst > 0:
            self._s9_hard = (now, {T.cells[nbr[p0][k]]: int(r_[2]) for k, r_ in results.items()})
        # v16 endgame safety net
        nd_now = len(state.pellets) + len(state.bonuses)
        net = getattr(self, "_net", None)
        if net is None or nd_now < net[1] or nd_now > net[1] + 20:
            net = self._net = [now, nd_now]
        if (dots and not farm_dots and len(dots) <= cfg.net_dots and not icons and not any(e[2] > 0 for e in edible)
                and not (cfg.clear_hard and no_clear and len(dots) <= keep_n) and not sweep
                and fdl[p0] >= cfg.net_flame and now - net[0] >= cfg.net_idle_s):
            tg = min(dots, key=lambda i: Dl0[p0][i])
            ks = [k for k in range(4) if nbr[p0][k] >= 0]
            if ks and Dl0[p0][tg] < 10 ** 4:
                kn = min(ks, key=lambda k: (Dl0[nbr[p0][k]][tg], 0 if k == h0 else 1))
                pl_, c_ = [nbr[p0][kn]], nbr[p0][kn]
                while c_ != tg and len(pl_) < 60:
                    c_ = min((nbr[c_][k] for k in range(4) if nbr[c_][k] >= 0), key=lambda j: Dl0[j][tg])
                    pl_.append(c_)
                if kn != k_best:
                    self.v14stats["net"] = self.v14stats.get("net", 0) + 1
                k_best, path = kn, tuple(pl_)
                mode = "collect"
        # DIRECT HUNT (see V14Config.direct_hunt). Never while a diamond is visible (must-take); the route keeps the
        # never-clear rule (the search's own survivors test) and skips first steps the controller blocked.
        dh_keep = (lambda pth: survivors(pth, keep_n) >= keep_n) if no_clear else None
        dh_skip = blocked_first or None
        if ((cfg.direct_hunt or getattr(self, "direct_hunt_hint", None)) and eat_meta and mode != "survive"
                and not (gold_open and gold_cells)):
            dh_targets = eat_meta
            if cfg.direct_hunt_lead:
                dh_targets = [(self._hunt_lead(T, ci, hk, s_e * lag) if (not frozen and hk is not None) else ci,
                               rem_ticks, 1.0 if frozen else max(0.3, 1.0 - 0.5 * s_e))
                              for ci, hk, rem_ticks, frozen, _rf, s_e in edible if rem_ticks > 0]
            dh = self._direct_hunt(T, p0, dh_targets, occl, Vl, ql, Hh, Hs, nbr, keep=dh_keep, skip_first=dh_skip)
            if dh is not None:
                kn, pl_, pa_ = dh
                if kn != k_best or tuple(pl_) != tuple(path):
                    self.v14stats["direct_hunt"] = self.v14stats.get("direct_hunt", 0) + 1
                k_best, path, palive, eat_gain = kn, tuple(pl_), pa_, 1.0
                mode = "hunt"
        # ICON CHASE (see V14Config.icon_chase): same rules as DIRECT HUNT
        chased = False
        if (cfg.icon_chase and icons and mode not in ("survive", "hunt") and tick > 0
                and not (gold_open and gold_cells)
                and not any(c_ in icons and icons[c_][0] > 0 for c_ in path)):
            ic_targets = []
            for i_, iv_ in icons.items():
                if iv_[0] <= 0 or iv_[1] in ("goldRush", "triple"):
                    continue
                rem_ = (cfg.icon_chase_life_s - cfg.icon_life_margin_s - icon_age.get(i_, 0.0)) / tick - lag
                if rem_ > 0:
                    ic_targets.append((i_, rem_, 1.0))
            if ic_targets:
                dh = self._direct_hunt(T, p0, ic_targets, occl, Vl, ql, Hh, Hs, nbr, keep=dh_keep,
                                       skip_first=dh_skip, alive=cfg.icon_chase_alive)
                if dh is not None:
                    kn, pl_, pa_ = dh
                    self.v14stats["icon_chase"] = self.v14stats.get("icon_chase", 0) + 1
                    k_best, path, palive = kn, tuple(pl_), pa_
                    mode = "power"
                    chased = True
        d = _DIRS[k_best]
        if cfg.gold_path_end and gold_open and gold_cells:
            gset_ = {gi for gi, gexp in gold_cells}
            for j_, c_ in enumerate(path):
                if c_ in gset_:
                    path = tuple(path[:j_ + 1])
                    break
        path_cells = tuple(T.cells[i] for i in path)
        # describe
        hunt = any(True for e in edible if e[2] > 0)
        why = "collect"
        if gold_open and gold_taken(list(path)):
            mode = "power"
            why = "diamond (risk %.2f)" % (1.0 - palive)
            self.v14stats["power"] += 1
        elif hunt and eat_tabs and eat_gain >= 0.05:      # speed hunt: 'hunt' only when the path goes for one
            mode = "hunt" if mode != "survive" else mode
            why = "eat blue"
            self.v14stats["hunt"] += 1
        elif any(T.idx.get(c) in icons for c in path_cells[:12] if c in idx):
            if mode == "collect":
                mode = "power"
            why = "power-up"
            self.v14stats["power"] += 1
        if chased and mode == "power":
            why = "power-up (chase %d cells)" % len(path)
        if mode == "survive":
            why = "flee (worst case fails at %d/%d)" % (hard, Hh)
        elif hard <= Hh and mode in ("collect", "power"):
            why += " (late risk %d/%d)" % (hard, Hh)
        elif near_any and mode in ("collect", "power"):
            why += " (safe path)"
        reason = f"{why}: v14 {d.value} value {score:.1f} alive {palive:.2f} path {len(path)}"
        self._gold_log(state, now, T, gold_cells, path, tick)
        self._prev = list(path)
        self._prev.insert(0, p0)
        # controller pre-send aids
        try:
            self.legacy.tour = path_cells
            self.legacy._tour_from = state.player
        except Exception:
            pass
        self.last_route = (state.player, d, path_cells, len(path_cells)) if near_any else None
        self.last_detail = reason
        return Plan(d, path_cells, reason), mode

    _BOARD_CLOCK: dict = {}     # class level (survives the planner re-creation after a death): key -> [t0, last, nd]

    @staticmethod
    def _hunt_lead(T, ci, hk, cells):
        """Cell index ``cells`` (rounded) steps from ``ci`` along heading ``hk``; stops before a wall and at the
        first junction (the flame's choice there is unknown)."""
        n = int(round(max(0.0, cells)))
        cur = ci
        for _ in range(n):
            nxt = T.nbr[cur][hk]
            if nxt < 0:
                break
            cur = nxt
            if T.deg[cur] >= 3:
                break
        return cur

    def _direct_hunt(self, T, p0, eat_meta, occl, Vl, ql, Hh, Hs, nbr, keep=None, alive=None, skip_first=None):
        """(first direction k, path of cell indices, soft survival) of the shortest worst-case-safe route to the
        nearest edible flame catchable inside its window, or None.

        eat_meta: (flame cell, remaining edible ticks, closing divisor) per edible flame (divisor 1 = frozen).
        occl[t][v]: worst-case lethal occupancy at tick t (rows 0..Hh+2); Vl[t][v]: survivable from (t, v) to Hh;
        ql[t][v]: soft per-tick collision probability (rows 0..Hs+1). keep: ``keep(path) -> bool``, False when the
        path would break the never-clear rule (the search's survivors test), or None. skip_first: first cells the
        controller blocked (re-plan); routes starting there are not taken."""
        cfg = self.v14
        Dl = T.Dl
        targets = {}
        for ci, rem, div in eat_meta:
            if rem <= 0 or Dl[p0][ci] >= 10 ** 4 or Dl[p0][ci] / div > rem:
                continue
            old = targets.get(ci)
            if old is None or rem > old[0]:
                targets[ci] = (rem, div)
        if not targets:
            return None
        tmax = int(min(cfg.direct_hunt_max, max(r * d for r, d in targets.values()) + 1))
        n_occ = len(occl)
        n_q = len(ql)
        layers = [{p0: None}]
        for t in range(1, tmax + 1):
            cur = {}
            occ_t = occl[t] if t < n_occ else None
            for u in layers[-1]:
                for k in range(4):
                    v = nbr[u][k]
                    if v < 0 or v in cur or (occ_t is not None and occ_t[v]):
                        continue
                    if t == 1 and skip_first and v in skip_first:
                        continue
                    cur[v] = u
            if not cur:
                return None
            layers.append(cur)
            hits = [v for v in cur if v in targets and t / targets[v][1] <= targets[v][0]]
            for v in sorted(hits, key=lambda c: targets[c][0]):
                if t <= Hh and not Vl[t][v]:
                    continue
                path = [v]
                for j in range(t, 1, -1):
                    path.append(layers[j][path[-1]])
                path.reverse()
                if keep is not None and not keep(path):
                    continue
                pa = 1.0
                for j, c in enumerate(path, 1):
                    if Hh < j < n_q:
                        q_ = ql[j][c]
                        pa *= (1.0 - q_) if q_ < 1.0 else 0.0
                if pa < (cfg.direct_hunt_alive if alive is None else alive):
                    continue
                k0 = next(k for k in range(4) if nbr[p0][k] == path[0])
                return k0, path, pa
        return None

    def _level_clock(self, state, now, nd):
        """v16: (seconds left on the level clock, final level?) from the board's first-seen time."""
        cfg = self.v14
        key = self._topo_key
        clocks = V14MazePlanner._BOARD_CLOCK
        rec = clocks.get(key)
        if rec is None or now < rec[1] - 1e-6 or now - rec[1] > cfg.clock_gap_s or nd > rec[2] + 20:
            rec = [now, now, nd]
            clocks.pop(key, None)
            clocks[key] = rec
            while len(clocks) > 16:
                clocks.pop(next(iter(clocks)))
        rec[1] = now
        rec[2] = nd
        wh = (state.width, state.height)
        limit = cfg.level_limits.get(wh, cfg.level_limit_default)
        age = now - rec[0]
        est = limit - age
        final = wh in cfg.final_wh
        if len(rec) < 5:
            rec.extend([None, None])
        h = self._time_hint() if cfg.use_time_hint else None
        if h is not None and age < cfg.hint_new_s and h < est - cfg.hint_stale_gap:
            h = None                          # the previous level's timer is still on the HUD reader
        if h is not None:
            rec[3], rec[4] = h, now
            # rev3: level number from the HUD clock (95 - 5 L s at the board's first sight): 21x15 is L1 or L2
            tot = h + age
            if wh == (21, 15):
                self._lvl_est = 1 if tot > 87.5 else 2
            return h - cfg.clock_margin_s, final
        if rec[3] is not None and now - rec[4] < 30.0:
            return rec[3] - (now - rec[4]) - cfg.clock_margin_s, final     # last good HUD reading, extrapolated
        return est - cfg.clock_margin_s, final

    @staticmethod
    def _dot_box(state, dots, T):
        """rev4: f(x0, y0, x1, y1) -> number of the given dot cells inside the (clipped) rectangle (2-D prefix sums)."""
        W, H = int(state.width), int(state.height)
        P = np.zeros((H + 1, W + 1), dtype=np.int32)
        for i in dots:
            x, y = T.cells[i]
            if 0 <= x < W and 0 <= y < H:
                P[y + 1, x + 1] += 1
        P = P.cumsum(axis=0).cumsum(axis=1).tolist()

        def box(x0, y0, x1, y1):
            x0 = max(0, x0)
            y0 = max(0, y0)
            x1 = min(W - 1, x1)
            y1 = min(H - 1, y1)
            if x1 < x0 or y1 < y0:
                return 0
            return P[y1 + 1][x1 + 1] - P[y0][x1 + 1] - P[y1 + 1][x0] + P[y0][x0]
        return box

    def _icon_counter(self, state, now, live_icons):
        """rev4: pellets (dots + orbs) eaten since the last icon spawn on this board. A pellet cell that vanishes
        counts once (it un-counts if it reappears: vision flicker); an icon cell seen after icon_new_s unseen is a
        new spawn and resets the counter. Stored in the board's class-level clock record (survives deaths)."""
        rec = V14MazePlanner._BOARD_CLOCK.get(self._topo_key)
        if rec is None:
            return None
        while len(rec) < 6:
            rec.append(None)
        st = rec[5]
        cur = set(state.pellets) | set(state.bonuses)
        if st is None:
            st = rec[5] = {"ctr": 0, "gone": set(), "prev": None, "icons": {}}
        prev = st["prev"]
        if prev is not None:
            gone = st["gone"]
            back = cur & gone
            if back:
                gone -= back
                st["ctr"] = max(0, st["ctr"] - len(back))
            new = prev - cur
            if new:
                st["ctr"] += len(new - gone)
                gone |= new
        st["prev"] = cur
        seen = st["icons"]
        if live_icons:
            st["last_icon"] = now
        ref = st.get("last_icon")
        if ref is None:
            ref = rec[0] + 4.5                # first icon of a level: ~4.5 s after the board appears
        self.pace_wait_ok = bool(live_icons) or now - ref <= self.v14.pace_wait_s
        for key in live_icons:
            c = key[0]
            last = seen.get(c)
            if last is None or now - last > self.v14.icon_new_s:
                st["ctr"] = 0
            seen[c] = now
        return st["ctr"]

    def _l45_cfg(self, state):
        """A copy of the config with the L4/L5 SAFETY overrides (V14Config.l45_safety), or None (off, not L4/L5, or
        the key latency is not high: see ``_l45_latency_ok``)."""
        cfg = self.v14
        if (not getattr(cfg, "l45_safety", False) or not self._l45_latency_ok()
                or self._level_no(state) not in (4, 5)):
            return None
        hot = copy.copy(cfg)
        hot.gold_h_strict = int(cfg.gold_h_strict or cfg.h_strict)     # diamond must-take keeps the base filter
        hot.margin_l45 = max(int(cfg.margin_l45), int(cfg.l45_margin))
        hot.terr_w = max(float(cfg.terr_w), float(cfg.l45_terr_w))
        hot.pocket_w = max(float(cfg.pocket_w), float(cfg.l45_pocket_w))
        hot.death_floor = max(float(cfg.death_floor), float(cfg.l45_death_floor))
        hot.h_strict = max(int(cfg.h_strict), int(cfg.l45_h_strict))
        hot.h_hard = max(int(cfg.h_hard), int(cfg.l45_h_hard))
        self.v14stats["l45"] = self.v14stats.get("l45", 0) + 1
        return hot

    def _l45_latency_ok(self) -> bool:
        """L4/L5 safety only at high key latency: the host's measured ``delay_hint_ms`` >= l45_min_delay_ms; with no
        measurement yet, the host fallback ``l45_hint`` (profile / platform default; None = off)."""
        d = getattr(self, "delay_hint_ms", None)
        if d is not None:
            try:
                return float(d) >= float(self.v14.l45_min_delay_ms)
            except (TypeError, ValueError):
                pass
        return bool(getattr(self, "l45_hint", None))

    def _level_no(self, state) -> int:
        """rev3: level number from the board size (21x15: HUD-clock estimate, else 1); 0 = unknown board size
        (no per-level tuning)."""
        wh = (state.width, state.height)
        if wh == (21, 15):
            return self._lvl_est if self._lvl_est in (1, 2) else 1
        return {(23, 15): 3, (23, 17): 4, (25, 17): 5}.get(wh, 0)

    def _sweep_clock_ok(self, state, now, clk):
        """rev10: the end-of-level sweep may open only on a fresh HUD timer reading (<= sweep_hint_s old) that has
        run consistently (each reading within sweep_tol_s of the anchor reading minus the elapsed time) for at least
        sweep_consist_s: one misread HUD digit cannot open the sweep early. Called every planner call."""
        cfg = self.v14
        h = self._time_hint() if cfg.use_time_hint else None
        rec = V14MazePlanner._BOARD_CLOCK.get(self._topo_key)
        fresh = (rec is not None and len(rec) >= 5 and rec[3] is not None and rec[4] is not None
                 and 0.0 <= now - rec[4] <= cfg.sweep_hint_s)
        anc = self._sw_anchor
        if h is None or not fresh:
            return False
        wh = (state.width, state.height)      # board size, not the wall hash (wall flicker must not reset the run)
        if (anc is None or anc[2] != wh or now < anc[0] - 1e-6
                or abs((anc[1] - (now - anc[0])) - h) > cfg.sweep_tol_s):
            anc = self._sw_anchor = (now, h, wh)
        return now - anc[0] >= cfg.sweep_consist_s

    def _time_hint(self):
        """rev3: the host's HUD level timer in seconds (``time_left_hint``) or None (absent / stale / garbage)."""
        h = getattr(self, "time_left_hint", None)
        if h is None:
            return None
        try:
            h = float(h)
        except (TypeError, ValueError):
            return None
        if h != h or h < 0.0 or h > 120.0:
            return None
        return h

    def _phase_values(self, state, clk):
        """rev2: (death value, diamond value) in dot units from lives left and the game still to play."""
        cfg = self.v14
        lvl = cfg.level_index.get((state.width, state.height), 5)
        if (state.width, state.height) == (21, 15) and self._lvl_est in (1, 2):
            lvl = self._lvl_est               # rev3: from the HUD clock
        left = max(0.0, clk[0]) if clk is not None else 0.5 * max(10.0, 95.0 - 5.0 * lvl)
        rem = left + sum(95.0 - 5.0 * l for l in range(int(math.floor(lvl)) + 1, 6))
        full = sum(95.0 - 5.0 * l for l in range(1, 6))
        last = self._last_life()
        death_eff = cfg.death * (cfg.death_floor + (1.0 - cfg.death_floor) * min(1.0, rem / full))
        if last:
            death_eff *= cfg.last_life_mult
        if not cfg.gold_dynamic:
            return death_eff, cfg.gold
        n = rem / (3.0 + 4.0)
        F = 3.0 ** (n * 0.077 * 0.9)
        q = 2.0 * F / (3.0 * F - 1.0)
        lives = getattr(self, "lives_hint", None)
        try:
            lives = int(lives) if lives is not None else 2
        except (TypeError, ValueError):
            lives = 2
        if lives > 1:
            q = min(0.8, q + 0.1 * (lives - 1))
        q = min(q, 0.95)
        return death_eff, min(cfg.gold_cap, death_eff * q / (1.0 - q) * cfg.gold_scale)

    def _last_life(self) -> bool:
        """v16: True when the host says this is the last life (lives_hint == 1)."""
        lv = getattr(self, "lives_hint", None)
        try:
            return lv is not None and int(lv) <= 1
        except (TypeError, ValueError):
            return False

    def _speed_factor(self) -> float:
        """speed hunt: the player's speed multiplier (controller-set ``speed_factor``; 1.0 when absent).
        rev3: or the observed speed power-up factor (``_speed_effect_factor``) when larger."""
        try:
            f = float(getattr(self, "speed_factor", 1.0) or 1.0)
        except (AttributeError, TypeError, ValueError):
            f = 1.0
        try:
            f = max(f, float(self._sf or 1.0))
        except (TypeError, ValueError):
            pass
        return min(3.0, max(0.5, f))

    def _speed_effect_factor(self, state, now, tick) -> float:
        """rev3: speed power-up active (belief pickup, capped 6.2 s) -> nominal board period / observed tick_s
        (clipped 1..2); the observed tick median adapts within ~8 cells, the factor follows it, so flame cells per
        player tick stay consistent with the time base of every other estimate. 1.0 otherwise."""
        try:
            if not any(e.kind == "speed" for e in self.belief.active_effects(now)):
                return 1.0
        except Exception:
            return 1.0
        nom = self.v14.nominal_period.get((state.width, state.height))
        if not nom or tick <= 0:
            return 1.0
        return min(2.0, max(1.0, nom / tick))

    def _dot_order(self, T, p0, dots):
        """Global collection order (open TSP over the remaining dots, fixed start = player): kept across calls,
        eaten dots dropped, new dots inserted cheaply; nearest-neighbour seed (chain ends first) and anytime
        2-opt / Or-opt improvement with a per-call budget (classic TSP local search on walking distances)."""
        Dl = T.Dl
        order = self._order
        if order is not None:
            have = set(order)
            if sum(1 for v in dots if v not in have) > 10:
                order = None            # review F5b: many new dots (L1->L2 same walls, re-detect): reseed with NN
        if order is None:
            order = []
            rem = set(dots)
            cur = p0
            while rem:
                row = Dl[cur]
                best = min(rem, key=lambda v: (row[v], sum(1 for w in T.nbr[v] if w in rem), v))
                order.append(best)
                rem.discard(best)
                cur = best
        else:
            order = [v for v in order if v in dots]
            have = set(order)
            for v in dots:
                if v not in have:
                    if not order:
                        order.append(v)
                        continue
                    j = min(range(len(order)), key=lambda i: Dl[order[i]][v])
                    order.insert(j + 1, v)
        order = _improve_order(Dl, p0, order, self.v14.tour_evals, self.v14.tour_nn)
        self._order = order
        return order

    def _icon_value(self, kind, i, lethal, T, n_dots, tick):
        """(value in dot units, kind). Freeze/flameHunter: worth the flames they make edible and reachable."""
        D = T.D
        if kind in ("freeze", "flameHunter"):
            eff = self.v14.effect_s.get(kind, 5.5) / tick
            reach = 0
            for idxs, hk, s, ex0 in lethal:
                dd = min(int(D[i, j]) for j in idxs)
                if dd <= eff * (0.75 if kind == "freeze" else 0.55):
                    reach += 1
            ev_ = self._eat_v if getattr(self, "_eat_v", None) is not None else self.v14.eat
            v = 12.0 + 0.5 * ev_ * min(3, reach)
        elif kind == "speed":
            v = 6.0
        elif kind in ("utility", "shield"):
            v = 4.0
        elif kind == "magnet":
            v = 2.0 + min(4.0, n_dots / 25.0)
        elif kind in ("goldRush", "triple"):        # v16: whole-game x3 diamond, time-limited via icons[i][2]
            v = self._gold_v if getattr(self, "_gold_v", None) is not None else self.v14.gold
        else:
            v = 4.0
        return (v + self.v14.icon_cycle, kind)


def _improve_order(D, start, order, budget, nn_k):
    """2-opt + Or-opt (runs of 1..3) on an open path start -> order, first improvement, ``budget`` evaluations."""
    s = [start] + list(order)
    n = len(s) - 1
    if n < 3:
        return list(order)
    evals = 0
    pos = None
    while evals < budget:
        improved = False
        pos = {v: i for i, v in enumerate(s)}
        members = s[1:]
        for i in range(1, n + 1):
            a, b = s[i - 1], s[i]
            row = D[a]
            dab = row[b]
            cand = sorted(members, key=row.__getitem__)[:nn_k]
            for c in cand:
                j = pos[c]
                if j <= i:
                    continue
                evals += 1
                if j < n:
                    d = s[j + 1]
                    delta = row[c] + D[b][d] - dab - D[c][d]
                else:
                    delta = row[c] - dab
                if delta < 0:
                    s[i:j + 1] = s[i:j + 1][::-1]
                    improved = True
                    break
            if improved or evals >= budget:
                break
        if improved:
            continue
        for length in (1, 2, 3):
            for i in range(1, n - length + 2):
                e = i + length - 1
                first, last = s[i], s[e]
                prv = s[i - 1]
                nxt = s[e + 1] if e < n else -1
                gain = D[prv][first] + (D[last][nxt] - D[prv][nxt] if nxt >= 0 else 0)
                if gain <= 0:
                    continue
                for k in range(0, n + 1):
                    if i - 1 <= k <= e:
                        continue
                    u = s[k]
                    w = s[k + 1] if k < n else -1
                    evals += 1
                    base = D[u][w] if w >= 0 else 0
                    fwd = D[u][first] + (D[last][w] if w >= 0 else 0) - base
                    rev = D[u][last] + (D[first][w] if w >= 0 else 0) - base
                    if min(fwd, rev) < gain:
                        seg = s[i:e + 1] if fwd <= rev else s[i:e + 1][::-1]
                        rest = s[:i] + s[e + 1:]
                        at = k + 1 if k < i else k + 1 - length
                        s = rest[:at] + seg + rest[at:]
                        improved = True
                        break
                    if evals >= budget:
                        break
                if improved or evals >= budget:
                    break
            if improved or evals >= budget:
                break
        if not improved:
            break
    return s[1:]
