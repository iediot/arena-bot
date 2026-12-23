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
from dataclasses import replace as _dc_replace
from typing import Optional

import numpy as np

from .junction_planner import JunctionMazePlanner
from .maze import MazeState
from .model import Direction, Plan

__all__ = ["V14MazePlanner", "V14Config"]

# ---------------------------------------------------------------------------------------------------------------------
# maze v18. One module switch per fix; False = the v16.12+ behaviour, byte-for-byte
# Shipped ON: S1 and S6 (region_loop_min 30). Gate pooled over seeds 1-300 on rev10h and rev5h vs v16.12+ (S1+S6:
# deaths +2 / -15, game-overs 0 / -4). S2-S5 stay OFF. With all six off the
# search is the v16.12+ search frame for frame (the knobs live in V14Config and are only read when their switch is on).
#  S1 COAST GUARD (never clear early, live 20261218T150128143Z L2 t=158.9-159.6: the last 5 dots in one row, a 0.6 s
#     "player not found" / sprite-transition pause with no input, the player coasted through all of them; level cleared
#     with 23 s on the clock): while the never-clear rule holds and few dots are left, a path is also charged when the
#     player would clear the level by coasting straight on (late key / vision gap) at one of its first turns or its end.
MAZE_COAST_GUARD_V18 = True
#  S2 DIAMOND HOLD (live 20261218T142043224Z L2 t=113.3-121.3: "diamond (risk 0.2-0.46)" alternated with "collect (safe
#     path)" / flee for 8 s, diamond missed): after a must-take commit, the commitment survives looser thresholds for
#     gold_hold_s (hysteresis), so a dip of the survival estimate does not drop the diamond for one call.
MAZE_GOLD_HOLD_V18 = False
#  S3 SOFT-RISK CALIBRATION (42 live v16.12+ rounds, 95,730 decisions: chosen moves rated alive 0.7-0.8 died within
#     4.6 s in 4.7 % of cases vs 24.3 % predicted, 0.8-0.9: 2.7 % vs 14.1 %): the open-loop stochastic flame risk of a
#     worst-case-safe path beyond the hard horizon (ticks Hh+1..Hs, where the bot re-plans before it gets there) is
#     scaled by soft_far_k. Risk after a worst-case failure is unchanged.
MAZE_SOFT_FAR_V18 = False
#  S4 STALL BREAKER (live 20261218T150128143Z L5 t=364-407: 88 dots left, none eaten for 40 s, the bot circled the
#     lower half while every dot sat in the upper half): while nothing has been eaten for stall_s with more than
#     farm_k dots left (not farming / pacing / sweeping), the collection weight grows with the stall time.
MAZE_STALL_V18 = False
#  S5 LEVEL-START MARGIN (live: 3 of 5 v19.12m lives lost 4.0-4.6 s into L5 while the board is re-found): during the
#     first start_s seconds of an L4/L5 board the worst-case occupancy margin is start_margin ticks.
MAZE_START_MARGIN_V18 = False
#  S6 LOOP REGIONS (live 20261218T150128143Z L5 t=364-407: 80 of the 85 dots left sat in the 82-cell upper half that
#     hangs off the single cell (23,8) but has 6 loops inside; the bot never entered it. 42 live rounds: 12 such regions
#     with >= 5 dots left, never entered in the last 30 s, 8 of them on L5): there is no dead-end penalty in v16.12+
#     (pocket_w = 0); what kept it out is the open-loop flame risk of a long path behind one entrance. Inside a
#     single-entrance region whose own 2-edge-connected part has >= region_loop_min cells (room to dodge, Topo.
#     loop_region_mask), the soft risk on worst-case-safe ticks is scaled by region_k. Dead-end trees and small rings
#     keep the full risk.
MAZE_LOOP_REGION_V18 = True
#  v20 RESERVE THEN SPEND (live spawn rule,
#     a power-up spawns once 10 pellets were eaten since the previous one SPAWNED, the count restarts at each spawn and
#     extra pellets are lost; v18 L1/L2 end with ~20 s and no icons because the dots ran out). On L1-L2 (rs_max_level),
#     once the level is down to its last ~R + rs_sel_extra dots, one compact block of R white dots (10 per expected
#     late power-up) is set aside: the bot plays as before on the other dots and pays rs_pen per block dot a path walks
#     over. The block is released for the last stretch (clock <= its cycles x rs_cycle_s, or the other dots are gone);
#     then the v18 pacing spends it 10 dots per power-up, with rs_pace_pen per dot while the counter is full and NO
#     dot penalty while a power-up is on screen. Also keeps the icon counter across small backward forecast
#     timestamps on those levels (rs_clock_jit_s). In the spend phase a magnet near the dots is refused while <=
#     rs_mag_forbid_dots are left (it would pull the compact block empty). Never-clear, diamond must-take and
#     blue-first rules unchanged. Gate (seeds 1-300, rev10h + rev5h): the reserve on L1-L2 only (rs_max_level 2).
#     False = v18 frame for frame.
MAZE_RESERVE_SPEND_V20 = True

# ---------------------------------------------------------------------------------------------------------------------
# maze v19.
# One module switch per fix; all False = the v18 search frame for frame (knobs in V14Config, read only when on).
#  E1 POWER-UP AS ESCAPE (live 20261220T023556572Z L4 t=281.085: the controller's forecast landed ON a flameHunter
#     (it consumes icons on the landing path) and the planner, with no icon and no active effect, fled "down" into a
#     trap; 20261221T050008584Z L3 t=209.63: the icon 1 cell away was pruned because a flame could reach it the same
#     tick; 44 of 84 lost lives had a freeze/flameHunter/shield on the board in the 10 s before): (a) an icon consumed
#     between the observed cell and the landing counts as picked up at tick 0; (b) a worst-case failure before a
#     freeze/flameHunter/shield pickup is forgiven when it is only the timing margin (not a raw worst-case contact) or
#     a tie at the icon on its pickup tick; (c) a shield (active or picked up on the path) absorbs one contact
#     everywhere (one hit: shield_hit_ticks), not only on diamond paths; (d) escape icons get a survival term while
#     the player's own worst case fails inside the horizon and no palive**3 last-life discount.
MAZE_PU_ESCAPE_V19 = True
#  E2 HUNT (moving edible flames; live 287 flameHunter windows: 204 eaten of 293-424 catchable, "eat blue" <->
#     "collect" flips on 2-15 point gaps, 20261219T225449035Z L3 t=220.4): a calibrated edible-flame model (speed
#     hunt_speed, Manhattan flee bias hunt_flee_p, no 0.02 cut-off), a pursuit credit at the leaf (expected distance
#     to the flame / closing speed against its remaining window), commitment to the hunted flame across calls, and
#     hunt reversals exempt from rev_hyst.
MAZE_HUNT_V19 = True
#  E3 TURN GAP AFTER A REVERSAL + WIDER NET (live 20261220T003405211Z L1 t=61.6-85.6: 24 s round a 3x3 wall ring
#     next to dots, no flame on the board): a reversing first move is not a key turn for the turn gap (the path may
#     turn at the cell it reverses into), and the endgame safety net works up to net_dots_v19 dots.
MAZE_TURNGAP_V19 = False
#  E4 S1 HYSTERESIS (live 20261220T030452588Z L3 t=234: 29 reversals in 9.4 s; 20261220T052700546Z L1 t=66): after a
#     call where the v18 coast charge decided the move, the route it chose is kept for s1_hold_s (bonus s1_commit to
#     its next cell while it stays calm), so the charge flipping cell by cell no longer flips the move.
MAZE_S1_HYST_V19 = True      # v21: ON (calm-movement bundle)
#  E5 CALM ANTI-JIGGLE: the v19.5m3 reversal lock (jiggle_lock_s) at jig_calm_s, only with no lethal flame within
#     jig_calm_dist walking cells and both the reversal and the kept move calm.
MAZE_JIGGLE_CALM_V19 = True    # v21: ON

# ---------------------------------------------------------------------------------------------------------------------
# maze v21:
#  CALM REVERSAL (anti back-and-forth). 62 % of the live reversals were at a corner or T where going straight on is a
#     wall: there the v14 search gave the turn-back no reversal cost and rev_hyst did not apply (`nbr[p0][h0] >= 0`),
#     so two near-equal leaves (277 of 417 corner reversals won by < 12 points, most by 0-5) flipped the bot back
#     and forth. With the switch on (a) a turn-back at any cell with another exit is a reversal (rev_cost, rev_hyst);
#     (b) with no lethal flame within rev_calm_dist walking cells and no edible flame in play, a reversal must beat
#     the best other move by rev_calm (not rev_hyst); (c) a reversal already decided whose key is still in flight is
#     not taken back by the hysteresis (no double-reversal). Real danger (the kept move fails the worst case by
#     h_strict + 2), hunting, the diamond must-take and the never-clear escape still override it. False = v20.
MAZE_CALM_REV_V21 = True

# ---------------------------------------------------------------------------------------------------------------------
# maze v22. False = v21 frame for frame.
#  FAR USELESS POWER-UP: let a power-up that does nothing now expire when it is far out of the way, and collect dots
#     meanwhile. Every icon carried + icon_cycle (50) for freeing the icon slot, so a shield with every flame dead was worth
#     54 ticks and pulled the bot across the maze (12 live Script games: 336 such power-ups with > 3 dots left, 286
#     taken, 228 of them > 8 extra steps). A power-up that does nothing now (_v22_useful) is a target only when it costs
#     at most pu_detour_v22 extra steps against the dot route (dots eaten on the way count). One decision per power-up:
#     taken on = kept; skipped = no value, no parking for the next spawn, dots as usual, until it is within
#     pu_near_v22 extra steps. Diamonds: never touched. Not with <= farm_k dots left (nothing else to do then).
MAZE_PU_DETOUR_V22 = False
#     Script mode only (planner.script_exact, set by direct/maze_exact.ScriptPilot): in the vision gate (300 games) the
#     rule broke the ship limits (deaths 390 -> 411, game-overs 59 -> 69, early clears 4 -> 9), in the Script-mode sim it
#     did not (185 -> 189, 17 -> 16, 6 -> 2). True = also when playing by vision.
MAZE_PU_DETOUR_VISION_V22 = False
#  TARGET DEBOUNCE: with a power-up up, v21's calm reversal margin (rev_calm_v21) was off, so collect <-> power-up flips
#     turned the bot round on 12-point gaps. On: a calm turn-back needs the full margin unless only it takes the
#     power-up (the turn that starts the trip); never for a diamond.
#     OFF: 300 gate games gave 4 % fewer reversals but diamonds 3.32 -> 3.26 a game and one more early clear.
MAZE_PU_DEBOUNCE_V22 = False

# ---------------------------------------------------------------------------------------------------------------------
# maze v23. Collect as many dots as possible, also on the way to a power-up, and leave exactly one until the time is up.
#  ALL DOTS: no rationing. The v20 reserve block (30 dots on L1/L2), the rev4 pacing (once 10 dots were eaten since the
#     last power-up spawn every further dot cost points: the biggest cause, live ~12 s a level on L1-L3) and the "this
#     magnet would waste dots" rule are off. False = they run as in v22b.
MAZE_ALL_DOTS_V23 = False
#  DOTS ON THE WAY: every dot a path eats is worth dot_v23 (a blue orb orb_v23), so of two ways to a power-up / diamond /
#     flame that both arrive in time the one with more dots wins. False = dots count only through the time to clear.
MAZE_DOTS_ON_WAY_V23 = True
#  KEEP ONE: exactly one dot, a white one, is left. With <= keep_sel_v23 dots left one "keeper" is chosen (_v23_keeper):
#     alone, not on the way to the others. Every other dot is collected as usual, down to the last one (v22b stopped at
#     farm_k = 3). The keeper stays until the clock has run out: no end sweep of it, no early clear in the last second.
MAZE_KEEP_ONE_V23 = True

# ---------------------------------------------------------------------------------------------------------------------
# maze v24. All off = v23b.
#  SHIELD STATE (Script mode): a shield lasts until the first hit, not shield_s from the pickup. The planner uses the
#     server's own value (shield_held): not held = no protection (2 live deaths 3-4 s after it was used up), held = full.
MAZE_SHIELD_TRUE_V24 = True
#  CORNERED: when every first move that is left fails the worst case within corner_at_v24 ticks, the strict prune no longer
#     decides alone. It cut the way ahead for one tick and so forced a turn-back, then cut the way back and forced the
#     next one, while the flames closed in. All first moves down to corner_prune_v24 are then rated by risk, and the
#     flee commitment can hold the route it had.
MAZE_CORNERED_V24 = True
#  THREAT REVERSAL: the v21 corner rule (a turn-back where straight on is a wall is a reversal too: rev_cost, rev_hyst)
#     also with a flame near, except while pacing or hunting. Imminent danger on the kept move still overrides it.
MAZE_THREAT_REV_V24 = True
#     The same at every corner in every phase, also while pacing and hunting. OFF: 300 sim games gave 21 % fewer turn-backs and
#     a third less dithering at equal deaths, but .7 power-ups a game less.
MAZE_THREAT_REV_ALL_V24 = False
#  DIAMOND TURN: once the bot has turned away from a diamond route it does not turn round again within gold_turn_s_v24 onto
#     a route that fails the worst case within h_strict ticks while another move is safe for longer. (Live L5: away at
#     risk, back one tick later, into two flames: every turn costs two steps.) A route with more room is taken as before.
MAZE_GOLD_TURN_V24 = True
#  FINISH: in the last ~8 s the dots other than the kept one come before a power-up that is no diamond.
MAZE_FINISH_V24 = True

#  F1-F3 LIVE FLAME MODEL (773 live level segments, 216k flame steps;
#     the server moves the flames: fixed per-level speed (accumulator), never reverses, at a junction p[L]
#     Manhattan-greedy to the player else a uniform non-reverse exit; no scatter, no personalities; eaten flames never return):
#  F1 KINEMATICS: lethal speed per LEVEL (fm_speed, not per board size), speed slack fm_slack, no first-step reversal
#     (rev_first_near -1), edible speed fm_edible_k x lethal.
MAZE_FM_KIN_V19 = False
#  D1 AN ICON IS NOT A DOT (cause B: vision also reads the diamond's
#     white facets as a dot on its cell, 166 of 190 diamond spawns; the never-clear logic then kept the diamond as the
#     "last dot" and the level cleared ~20 s early, diamond lost: 021427 L2, 060914 L2, 015357 L3): pellet / orb cells
#     that hold a visible (or just-consumed / held) power-up are dropped from the planner's dot set.
MAZE_ICON_NOT_DOT_V19 = True
#  D2 SEEK A FAR DIAMOND (cause A: the must-take step needs a search path that ENDS on the diamond; with
#     5 junction decisions / 34 ticks and branches sorted toward dots, a diamond 6 junctions away was never reached:
#     013923 L1, 020057 L2, 095405 L2): while a diamond is up, junction exits are expanded nearest-to-diamond first,
#     and a path that ends without it but can still reach it inside its life gets gold_seek_w x palive x gamma^(t+D) x
#     the diamond value. Safety filters (prune, hard > h_strict, gold_must_alive) unchanged.
MAZE_GOLD_SEEK_V19 = True
#  F2 SOFT CHAIN: Manhattan chase with the fitted per-level p (fm_p_chase) at any range, and a deterministic
#     accumulator step clock instead of the lazy chain (P = (1-s)P + s mv).
MAZE_FM_CHAIN_V19 = False
#  F3 CLOSED-LOOP DEATH CALIBRATION ("too scared"): the open-loop soft risk is 3-10x pessimistic because the bot
#     re-plans every tick (recorded risk 0.1-0.35 died ~8x less on L1-3, 3.5x on L4, 3x on L5): the leaf's death cost
#     death x (1 - palive) becomes death x g_L(1 - palive), g_L = the isotonic live map (234k
#     decisions, HUD-confirmed deaths within 4.6 s; piecewise linear through the bin centres). The worst-case filter
#     and its occupancy penalty stay as the guard.
MAZE_FM_CALIB_V19 = False
_FM_G = {   # (open-loop risk 1 - palive, observed death rate within 4.6 s), bin centres
    "L1-3": ((0.0, 0.0), (0.001, 0.0012), (0.045, 0.0059), (0.097, 0.0065), (0.111, 0.0122), (0.126, 0.015),
             (0.157, 0.0169), (0.194, 0.0228), (0.222, 0.0289), (0.258, 0.0349), (0.334, 0.0756), (0.436, 0.226),
             (0.565, 0.3862), (0.822, 0.449), (1.0, 0.449)),
    "L4": ((0.0, 0.0), (0.001, 0.0029), (0.002, 0.0145), (0.005, 0.0194), (0.043, 0.0247), (0.097, 0.033),
           (0.119, 0.0373), (0.134, 0.0396), (0.146, 0.0411), (0.166, 0.0431), (0.187, 0.0516), (0.208, 0.0538),
           (0.239, 0.0625), (0.334, 0.0954), (0.462, 0.2151), (0.619, 0.3173), (0.863, 0.4054), (1.0, 0.4054)),
    "L5": ((0.0, 0.0005), (0.001, 0.0096), (0.029, 0.0442), (0.093, 0.0553), (0.173, 0.0663), (0.229, 0.0802),
           (0.282, 0.0923), (0.381, 0.1478), (0.491, 0.1852), (0.771, 0.3877), (1.0, 0.7273)),
}


def _fm_g(lv: int, x: float) -> float:
    """F3: calibrated death probability for an open-loop risk x on level lv (piecewise linear, clamped)."""
    pts = _FM_G["L5" if lv >= 5 else ("L4" if lv == 4 else "L1-3")]
    if x <= pts[0][0]:
        return pts[0][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0) if x1 > x0 else y1
    return pts[-1][1]


_ESC_KINDS = ("freeze", "flameHunter", "utility", "shield")

_DIRS =(Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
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
    # rev3 FARM-TO-CLOCK (keep a dot alive until the end of the level, use all the time): clearing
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
    # EDIBLE FLAMES (blue flames were not eaten). Live: an eaten flame does NOT come back for the rest of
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
    # NEVER CLEAR EARLY (hard rule: no level is finished before its clock): eating the last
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
    # ---------------------------------------------------------------------------------------------------------------
    # maze v18 knobs (each read only when its module switch is on; see MAZE_*_V18 above)
    coast_n: int = 12           # S1: checked with <= this many dots left on the level (dots + farm dots)
    coast_r: int = 4            # S1: cells the player coasts straight on (wall stops it): ~0.3 s key delay + a gap
    coast_t: int = 10           # S1: path turns / the path end within this many ticks are checked
    coast_pen: float = 200.0    # S1: value lost by a path whose coast would eat every remaining dot
    gold_hold_s: float = 1.5    # S2: hysteresis window after a must-take commit
    gold_hold_alive: float = 0.3    # S2: ... survival floor inside it (gold_must_alive 0.5 otherwise)
    gold_hold_strict: int = 2       # S2: ... worst-case failure tick floor inside it (h_strict otherwise)
    soft_far_k: float = 0.4     # S3: soft risk factor beyond the hard horizon on worst-case-safe paths
    region_loop_min: int = 30   # S6: a single-entrance region needs a 2-edge-connected part this big (cells; 12 failed the gate)
    region_k: float = 0.5       # S6: soft risk factor inside it on worst-case-safe ticks
    # maze v20 reserve-then-spend knobs (read only when MAZE_RESERVE_SPEND_V20 is on)
    rs_levels: tuple = (1, 2, 3)    # icon-counter clock fix on these (L4/L5 have no idle tail: v18 there)
    rs_max_level: int = 2       # the reserve itself only up to this level (gate: L3 gained no power-ups)
    rs_tail_s: dict = {1: 20.0, 2: 20.0, 3: 13.0}   # late-level seconds the reserve should fund, per level
    rs_tail_k: float = 1.0      # x rs_tail_s (gate knob)
    rs_cycle_s: float = 6.5     # live power-up cycle: ~3.4 s to the pickup + ~3.1 s slot gap
    rs_sel_extra: int = 40      # the block is chosen when the level is down to R + this many dots
    rs_main_min: int = 20       # ... and only if at least this many other dots are left then
    rs_pen: float = 5.0         # main phase: each block dot a path walks over costs this (dot units = ticks)
    rs_pen_icon: float = 2.0    # ... while a power-up is on screen (the route to it is not bent much)
    rs_release_n: int = 3       # release the block when this few other dots are left
    rs_pace_pen: float = 6.0    # spend phase: pacing dot cost while the counter is full and no power-up is up
    rs_icon_free: bool = True   # spend phase: no dot penalty while a power-up is on screen
    rs_near_r: int = 6          # block choice: a block within this walking distance of the player costs ...
    rs_near_w: float = 2.0      # ... this per cell closer (the bot must not stop in the middle of eating it)
    rs_pocket_w: float = 10.0   # block choice: x share of block cells in dead-end pockets (safe to come back to)
    rs_periph_w: float = 1.0    # block choice: - this x the block's mean distance to every cell (off the main routes)
    rs_thru_w: float = 100.0    # block choice: + this x the block's mean share of shortest routes through it
    rs_clock_jit_s: float = 1.0     # keep the level record (icon counter) across backward timestamps <= this
    rs_mag_forbid_dots: int = 45    # spend phase: the never-clear magnet rule (mag_forbid_dots 15) up to this many
                                    #   dots: a magnet pulls a compact block empty (gate: most sim early clears)
    stall_s: float = 6.0        # S4: no pellet eaten this long -> collection weight escalates
    stall_tau: float = 4.0      # S4: ... +1x per stall_tau seconds beyond stall_s
    stall_max: float = 4.0      # S4: ... up to this factor
    start_s: float = 8.0        # S5: level-start window on L4/L5 boards (from the board's first sight)
    start_margin: int = 2       # S5: worst-case occupancy margin (ticks) inside it (cfg.margin 1 otherwise)
    # ---------------------------------------------------------------------------------------------------------------
    # maze v19 knobs (each read only when its module switch is on; see MAZE_*_V19 above)
    esc_tie: int = 0            # E1: raw worst-case contact allowed this many ticks before the pickup tick (0 = tie)
    esc_reach: int = 8          # E1: a failure is deferred only with an escape icon this close (walking cells)
    esc_w: float = 0.6          # E1: survival term = esc_w x death cost x threat (player's worst case fails early)
    esc_shield_k: float = 0.6   # E1: ... times this for a shield (one hit)
    shield_hit_ticks: int = 3   # E1: a shield absorbs contacts for this many ticks after the first one (one hit)
    shield_soft_k: float = 0.5  # E1: soft risk factor while an unused shield runs
    hunt_speed: float = 0.48    # E2: edible (flameHunter) flame speed / player speed (live 3.2 cells/s, 0.45-0.5)
    hunt_flee_p: float = 0.24   # E2: P(exit away from the player) bias (live Manhattan-closer 48 % vs 63 % random)
    hunt_cut: float = 0.004     # E2: contact-table cut-off (v18: 0.02)
    hunt_p: float = 0.85        # E2: catch probability when the chase fits the window (freeze-window conversion)
    hunt_g: float = 0.97        # E2: per-tick discount of the pursuit credit (ticks to the catch)
    hunt_fade: float = 6.0      # E2: the credit fades over the last this-many ticks of slack before the window end
    hunt_leaf_v19: float = 1.0  # E2: weight of the leaf pursuit credit
    hunt_commit: float = 20.0   # E2: bonus x catch share for paths that keep chasing the committed flame
    gold_seek_w: float = 0.6    # D2: weight of the "can still reach the diamond" leaf credit
    gold_seek_margin: float = 2.0   # D2: ... only when t + D(leaf, diamond) <= its remaining ticks - this
    gold_seek_detour_g: float = 0.9  # D2: ... x this per tick of detour versus walking straight to the diamond
    hunt_p_still: float = 0.85  # E2: leaf catch probability of an edible flame that is not moving (freeze/parked);
                                #     the walk already counts it 1.0 inside the horizon. 0.98 (with E2x) was not better
    hunt_commit_s: float = 1.0  # E2: the commitment lapses this long after the last hunt decision
    hunt_rev_min: float = 0.25  # E2: a reversal whose catch share beats the kept move's by this is not held back
    net_dots_v19: int = 40      # E3: endgame safety net dot limit (v18 net_dots 15)
    s1_hold_s: float = 1.5      # E4: keep the route an S1-decided call chose for this long
    s1_commit: float = 25.0     # E4: ... bonus to its next cell (only while that move is calm)
    s1_endgame: bool = True     # E4: the hold is armed in every coast-guarded endgame call (<= coast_n dots, never-clear),
                                #     not only after charge-decided ones (052700 L1 66: walled column, forced turn-backs)
    jig_calm_s: float = 1.0     # E5: the reversal lock time (v19.5m3 jiggle_lock_s gate value)
    jig_calm_dist: int = 10     # E5: ... only with no lethal flame within this many walking cells
    # live flame model (F1/F2 and the E2 edible chain)
    fm_speed: dict = {1: 0.720, 2: 0.778, 3: 0.853, 4: 0.906, 5: 0.973}     # lethal speed / player per level
    fm_slack: float = 0.03      # F1: speed slack of the worst case (both sides; v18 -0.10 / +0.06)
    fm_edible_k: float = 0.55   # F1/E2: edible flame speed = this x lethal
    fm_p_chase: dict = {1: 0.35, 2: 0.39, 3: 0.45, 4: 0.52, 5: 0.61}   # F2: P(Manhattan-greedy exit) lethal
    fm_p_flee: dict = {1: 0.36, 2: 0.45, 3: 0.47, 4: 0.55, 5: 0.62}    # E2: P(Manhattan-farthest exit) edible
    # E2 flameHunter icon value: live eat share by walking distance (icon -> flame) at pickup, per 4-cell bucket
    fh_eat_share: tuple = (0.83, 0.67, 0.62, 0.51, 0.43, 0.29, 0.32)
    rev_calm_v21: float = 25.0      # v21: reversal margin in calm play (no lethal flame within rev_calm_dist, no hunt)
    rev_calm_dist_v21: int = 8      # v21: ... walking cells
    pu_detour_v22: float = 12.0     # v22: most extra steps for a power-up that does nothing now (12 = ~2 s)
    pu_near_v22: float = 6.0        # v22: a skipped one is taken after all within this many extra steps
    pu_catch_v22: float = 0.4       # v22: flameHunter is useful from this live catch share (flame < 20 cells from it)
    pu_freeze_r_v22: int = 30       # v22: freeze is useful with a flame at most this many cells from it
    rev_pace_v21: bool = False      # v21: the corner rule also while pacing for the next power-up spawn (gate: True cost
                                    #      power-ups, diamonds and +6 game-overs per 300; pacing keeps the v20 rules)
    # maze v23 knobs (read only when their MAZE_*_V23 switch is on)
    dot_v23: float = 1.5            # DOTS ON THE WAY: value of a white dot on the path (dot units = ticks)
    orb_v23: float = 2.5            # ... of a blue orb
    coll_l45_v23: float = 0.5       # collection urgency on L4/L5 (v22b: coll_l4 / coll_l5 0.25)
    keep_sel_v23: int = 20          # KEEP ONE: the keeper is chosen with this many dots left (or <= 3 white ones)
    keep_iso_v23: int = 5           # ... distance to the nearest other dot counts up to this
    keep_pen_v23: float = 25.0      # ... cost of eating the keeper while others are left
    keep_few_v23: int = 3           # ... only when this few others would be left then (else 2: another one is chosen)
    keep_mag_v23: int = 8           # ... no magnet within this many cells (Chebyshev) of it
    mag_r_v23: int = 5              # ... Script mode: magnet reach (live 4, all but 9 of 732 pulls) + 1 cell
    coast_r_v23: int = 2            # ... Script mode: coast-guard cells (x2 under speed; vision: coast_r)
    rev_tail_v23: float = 60.0      # ... only the keeper left, calm, no power-up: margin a turn-back needs (no jitter)
    # maze v24 knobs (read only when their MAZE_*_V24 switch is on)
    corner_at_v24: int = 6          # CORNERED: ... when no first move is worst-case safe for longer than this
    corner_prune_v24: int = 1       # CORNERED: worst-case failures up to this tick stay pruned
    gold_turn_s_v24: float = 1.5    # DIAMOND TURN: how long a turn away from a diamond route holds
    finish_s_v24: float = 7.0       # FINISH: from this level clock on (minus clock_margin_s: 8 s shown) the last dots come first
    eat_rm_v19: float = 40.0    # E2: + this x min(1, level time left / eat_rm_t) per flame eaten (never returns)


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
        self._comp2, self._size2, self._main2 = comp, sizes, main
        return self._pocket

    def loop_region_mask(self, loop_min):
        """v18 S6: cells of a 2-edge-connected component other than the largest one with >= loop_min cells -- a
        region behind a single entrance (bridge) that still has loops inside to dodge flames in (rec
        20261218T150128143Z L5: the 82-cell upper half off (23,8)). Dead-end trees and small rings are not in it."""
        key = int(loop_min)
        cache = self.__dict__.setdefault("_loopreg", {})
        if key not in cache:
            self.pocket_mask()
            comp, sizes, main = self._comp2, self._size2, self._main2
            cache[key] = [comp[i] != main and sizes[comp[i]] >= key for i in range(self.N)]
        return cache[key]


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
        chase_man = cfg.chase_man or MAZE_FM_CHAIN_V19
        if chase_man:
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
        if chase_man:
            pm = float(cfg.p_man.get((state.width, state.height), 0.5))
            if MAZE_FM_CHAIN_V19 and self._level_no(state) in cfg.fm_p_chase:
                pm = float(cfg.fm_p_chase[self._level_no(state)])     # v19 F2: fitted per level
            return (1 - pm) * w_uni + pm * greedy / np.maximum(gcnt[T.t_src], 1)
        nearsrc = dpl[T.t_src // 4] <= cfg.chase_range
        w_ch = (1 - cfg.p_chase) * w_uni + cfg.p_chase * greedy / np.maximum(gcnt[T.t_src], 1)
        return np.where(nearsrc, w_ch, w_uni)

    def _flee_weights(self, T, state, pf):
        """v19 E2: per transition probability of an EDIBLE flame's next state: random exit, or (pf) an exit farthest
        from the player by Manhattan distance (live flameHunter flames lean away: Manhattan-closer exit 48 % vs 63 %
        at random -> pf ~0.24)."""
        cxy = T.cxy()
        px_, py_ = state.player
        dd = (np.abs(cxy[0][T.t_cell_dst] - px_) + np.abs(cxy[1][T.t_cell_dst] - py_)).astype(np.float64)
        maxs = np.full(4 * T.N, -1e9)
        np.maximum.at(maxs, T.t_src, dd)
        far = dd >= maxs[T.t_src] - 1e-9
        fcnt = np.bincount(T.t_src, weights=far.astype(np.float64), minlength=4 * T.N)
        w_uni = 1.0 / T.t_nexit
        return (1 - pf) * w_uni + pf * far / np.maximum(fcnt[T.t_src], 1)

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
        self._v21_rev = None            # v21: (first decision ts, direction) of a reversal whose key is in flight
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
        lv_fm = self._level_no(state) if (MAZE_FM_KIN_V19 or MAZE_FM_CHAIN_V19 or MAZE_HUNT_V19) else 0
        if MAZE_FM_KIN_V19 and lv_fm in cfg.fm_speed:
            base = cfg.fm_speed[lv_fm] / sf        # v19 F1: live lethal speed per level
        lethal_cells = set(obs.enemies) | set(obs.frozen_enemies)
        edible_cells = set(getattr(obs, "edible_enemies", None) or ()) - lethal_cells
        lethal, edible = [], []
        seen = set()
        self._fm_phase = {}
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
                if MAZE_FM_CHAIN_V19 and f is not None and f.move_ts is not None and tick > 0 and not frozen:
                    # v19 F2: step-clock phase of the accumulator (fraction of a cell since the last step)
                    self._fm_phase[idxs[0]] = min(0.999, max(0.0, base * (obs_ts - f.move_ts) / tick))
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
                elif MAZE_FM_KIN_V19 and lv_fm in cfg.fm_speed:
                    s_e = cfg.fm_edible_k * cfg.fm_speed[lv_fm] / sf     # v19 F1: live edible speed per level
                elif f is not None and f.speed and f.move_ts is not None and obs_ts - f.move_ts < 0.6:
                    s_e = min(0.95, max(0.2, f.speed * tick))
                else:
                    s_e = cfg.edible_speed / sf
                edible.append((idxs[0], hk, rem_ticks, frozen, rem / tick - lag, s_e,
                               f.fid if f is not None else None))       # v19 E2: track id (hunt commitment)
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
        if MAZE_ICON_NOT_DOT_V19:
            state = self._v19_icon_not_dot(state)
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
        h0_known_ = state.direction in _DIDX           # v21: a real heading (not the up default)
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
            if MAZE_FM_KIN_V19:
                slo, shi = max(0.3, s - cfg.fm_slack), min(1.0, s + cfg.fm_slack)     # v19 F1
            else:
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
                if hk is None or (dmin <= cfg.rev_first_near and not MAZE_FM_KIN_V19):   # v19 F1: never reverse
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
        if MAZE_FM_KIN_V19 and self._level_no(state) in cfg.fm_speed:
            base_s = cfg.fm_speed[self._level_no(state)] / self._speed_factor()
        for ci, hk, rem_ticks, frozen, rem_full, _s_e, _fid in edible:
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
        if MAZE_START_MARGIN_V18 and self._v18_level_age(state, now) <= cfg.start_s \
                and self._level_no(state) in (4, 5):
            mg = max(mg, cfg.start_margin)        # v18 S5: the board was just (re)found
            self.v14stats["v18_start"] = self.v14stats.get("v18_start", 0) + 1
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
                if MAZE_FM_CHAIN_V19:
                    # v19 F2: deterministic step clock (accumulator): the whole mass moves one cell when it fires
                    acc = (self._fm_phase or {}).get(idxs[0], 0.5) + s * (lag + ex0)
                    while acc >= 1.0:
                        P = np.bincount(T.t_dst, weights=P[T.t_src] * wts, minlength=4 * N)
                        acc -= 1.0
                    prev = P.reshape(N, 4).sum(axis=1)
                    q[0] += prev
                    for t in range(1, Hs + 2):
                        acc += s
                        if acc >= 1.0:
                            acc -= 1.0
                            P = np.bincount(T.t_dst, weights=P[T.t_src] * wts, minlength=4 * N)
                            cur = P.reshape(N, 4).sum(axis=1)
                        else:
                            cur = prev
                        q[t] += np.maximum(cur, prev)
                        prev = cur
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
        hunt_on = bool(MAZE_HUNT_V19)
        hunt_meta = []       # v19 E2: per eat_tabs entry (expected-distance rows over t or None, remaining ticks,
        hunt_fids = []       #   closing speed, flame cell); per entry the flame's track id
        w_flee = None
        Dcap = None
        for ci, hk, rem_ticks, frozen, rem_full, s_e, fid_ in edible:
            if rem_ticks <= 0:
                continue
            eat_meta.append((ci, rem_ticks, 1.0 if frozen else max(0.3, 1.0 - 0.5 * s_e)))
            pursue.append(None if (frozen or not cfg.pursuit) else (ci, max(0.3, 1.0 - cfg.pursuit_close * s_e)))
            tmax = int(min(Hs, rem_ticks))
            if frozen:
                eat_tabs.append(([{ci: 1.0}] * (tmax + 1), tmax))
                if hunt_on:
                    hunt_meta.append((None, rem_ticks, 1.0, ci))
                    hunt_fids.append(fid_)
                continue
            P = np.zeros(4 * N)
            if hk is None:
                P[4 * ci:4 * ci + 4] = 0.25
            else:
                P[4 * ci + hk] = 1.0
            w_uni = 1.0 / T.t_nexit
            se = min(0.95, cfg.edible_speed / self._speed_factor())
            cut = 0.02
            if hunt_on:
                # v19 E2: live edible flames move at ~0.48 of the player with a weak flee bias (Manhattan-closer exit
                # 48 % vs 63 % at random): exits farthest (Manhattan) from the player get hunt_flee_p extra weight
                lv_h = self._level_no(state)
                if w_flee is None:
                    w_flee = self._flee_weights(T, state, float(cfg.fm_p_flee.get(lv_h, cfg.hunt_flee_p)))
                w_uni = w_flee
                sp_h = cfg.fm_edible_k * cfg.fm_speed[lv_h] if lv_h in cfg.fm_speed else cfg.hunt_speed
                se = min(0.95, sp_h / self._speed_factor())
                cut = float(cfg.hunt_cut)
            tabs = []
            rows = [] if hunt_on else None
            prevc = P.reshape(N, 4).sum(axis=1)
            for t in range(tmax + 1):
                if t > 0:
                    mv = np.bincount(T.t_dst, weights=P[T.t_src] * w_uni, minlength=4 * N)
                    P = (1 - se) * P + se * mv
                cur = P.reshape(N, 4).sum(axis=1)
                both = np.maximum(cur, prevc)
                nz = np.nonzero(both > cut)[0]
                tabs.append({int(i): float(both[i]) for i in nz})
                prevc = cur
                if rows is not None:
                    rows.append(cur)
            eat_tabs.append((tabs, tmax))
            if hunt_on:
                if Dcap is None:
                    Dcap = np.minimum(D, 60).astype(np.float64)
                ed_ = (np.array(rows) @ Dcap).tolist()      # expected walking distance to the flame, per t, per cell
                hunt_meta.append((ed_, rem_ticks, max(0.3, 1.0 - se), ci))
                hunt_fids.append(fid_)
        # ------------------------------------------------ targets
        idx = T.idx
        dots = {}
        orb_v = cfg.orb_v10 if cfg.orb_v10 > 0 else cfg.orb
        dot_v = cfg.dot
        if MAZE_DOTS_ON_WAY_V23:
            dot_v, orb_v = float(cfg.dot_v23), float(cfg.orb_v23)
        if cfg.orb_l12 > 0 and self._level_no(state) in (1, 2):
            orb_v = cfg.orb_l12
        for c in state.pellets:
            i = idx.get(c)
            if i is not None:
                dots[i] = dot_v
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
        finish_ = bool(MAZE_FINISH_V24 and MAZE_KEEP_ONE_V23 and clk is not None and len(dots) > 1
                       and self._sweep_clock_ok(state, now, clk) and clk[0] <= cfg.finish_s_v24)
        # v20 reserve then spend: res_idx = the held block (left out of the collection set, rs_pen per dot walked
        # over), rs_spend = the block was released on this level (spend it 10 dots per power-up)
        res_idx, rs_spend = (self._v20_reserve(state, now, T, p0, dots, orb_set, clk, sweep)
                             if MAZE_RESERVE_SPEND_V20 and not MAZE_ALL_DOTS_V23 else (None, False))
        if res_idx:
            for i_ in res_idx:
                dots.pop(i_, None)
        # v23 KEEP ONE: the dot that stays (left out of the collection set while others are left)
        keeper = None
        if MAZE_KEEP_ONE_V23 and dots and not res_idx:
            keeper = self._v23_keeper(state, T, p0, dots, orb_set)
            if len(dots) > 1 and keeper is not None:
                del dots[keeper]
        keep_only = bool(MAZE_KEEP_ONE_V23 and len(dots) == 1 and keeper in dots)
        if keep_only:
            keeper = None                     # only the keeper is left: the farming branch below guards it
        death_eff, gold_v = self._phase_values(state, clk)
        self._gold_v = gold_v
        # rev6: an eaten flame stays gone for the rest of the level (live): + permanent-removal value
        eat_v = cfg.eat
        if cfg.eat_rm_w > 0 and clk is not None:
            eat_v += cfg.eat_rm_w * min(1.0, max(0.0, clk[0]) / max(1.0, cfg.eat_rm_t))
        if MAZE_HUNT_V19 and cfg.eat_rm_v19 > 0 and clk is not None:
            # v19 E2: an eaten flame never comes back this level (live 498/501): permanent safety on top of points
            eat_v += cfg.eat_rm_v19 * min(1.0, max(0.0, clk[0]) / max(1.0, cfg.eat_rm_t))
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
        esc_on = bool(MAZE_PU_ESCAPE_V19)
        esc_icons = {}       # v19 E1: icon index -> kind, for escape kinds whose kind is known (not the default)
        threat = 0.0
        if esc_on:
            ls0_ = int(Ls[0, p0])
            if ls0_ < Hh:
                threat = (Hh - max(0, ls0_)) / float(Hh)     # the player's own worst case fails inside the horizon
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
            v_, kd_ = self._icon_value(kind, i, lethal, T, len(dots), tick, threat)
            icons[i] = (v_, kd_, exp_t)
            icon_age[i] = max(0.0, now - first_seen)
            if esc_on and kind in _ESC_KINDS and (kind in ("freeze", "flameHunter") or c in held or c in kinds):
                esc_icons[i] = kind
        for key in [k_ for k_ in seen_icons if k_ not in live_icons]:
            del seen_icons[key]
        skipped_ = (self._v22_far_icons(state, T, p0, dots, icons, lethal, edible, threat)
                    if (MAZE_PU_DETOUR_V22 and (MAZE_PU_DETOUR_VISION_V22 or getattr(self, "script_exact", False))
                        and icons and not sweep and len(dots) > cfg.farm_k) else ())
        for i_ in skipped_:
            del icons[i_]
            esc_icons.pop(i_, None)
        if finish_ and threat <= 0.0:
            for i_, iv_ in list(icons.items()):       # v24: the last dots first (under threat every escape still counts)
                if iv_[1] == "magnet":
                    icons[i_] = (0.0, iv_[1], iv_[2])     # no goal, but what it would pull on the way still counts
                elif iv_[1] not in ("goldRush", "triple"):
                    del icons[i_]
                    esc_icons.pop(i_, None)
            self.v14stats["v24_finish"] = self.v14stats.get("v24_finish", 0) + 1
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
            nd_ = len(dots) + (len(res_idx) if res_idx else 0) + (keeper is not None)   # v20: the held block still counts
            spawns = max(0.0, clk[0] - cfg.pace_tail_s) / max(0.5, cfg.pace_cycle_s)
            need_ = max(0, cfg.icon_dots - ctr)
            surplus = nd_ - 1 - need_ - cfg.icon_dots * max(0.0, spawns - 1.0)
            if cfg.dry_clear and not icons and ctr + nd_ - 1 < cfg.icon_dots:
                dry = True                    # no further spawn possible on this board: finish it
            elif (cfg.pace and not MAZE_ALL_DOTS_V23 and not sweep and not finish_ and ctr >= cfg.icon_dots and (cfg.pace_last_life or not self._last_life())
                  and (cfg.pace_hunt or not any(e[2] > 0 for e in edible))):
                pacing = surplus <= cfg.pace_slack and self.pace_wait_ok and not skipped_
            if cfg.mag_econ and not MAZE_ALL_DOTS_V23 and not dry:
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
        if MAZE_KEEP_ONE_V23 and not res_idx:
            # v23: a magnet is refused only next to the keeper (v22b: next to any of the last 15 / 45 dots); what it
            # would pull on the way is checked per path (survivors)
            kd_ = next(iter(dots)) if keep_only else keeper
            if kd_ is not None:
                kx_, ky_ = T.cells[kd_]
                for i_, iv_ in list(icons.items()):
                    if iv_[1] == "magnet" and max(abs(T.cells[i_][0] - kx_), abs(T.cells[i_][1] - ky_)) <= cfg.keep_mag_v23:
                        icons[i_] = (-float(cfg.clear_hard_pen), iv_[1], iv_[2])
        elif (cfg.clear_hard and cfg.farm_to_clock and dots and not res_idx
                and len(dots) <= (cfg.rs_mag_forbid_dots if rs_spend else cfg.mag_forbid_dots)
                and (clk is None or clk[0] > cfg.clear_ok_s) and not sweep):
            reach_ = 2 * int(cfg.mag_r)
            dcs_ = [T.cells[j_] for j_ in dots]
            for i_, iv_ in list(icons.items()):
                if iv_[1] == "magnet":
                    mx_, my_ = T.cells[i_]
                    if any(max(abs(x_ - mx_), abs(y_ - my_)) <= reach_ for x_, y_ in dcs_):
                        icons[i_] = (-float(cfg.clear_hard_pen), iv_[1], iv_[2])
        self.pacing_now = pacing
        pace_pen_ = cfg.pace_pen
        if rs_spend and pacing:
            # v20 spend phase: a full counter makes a dot worthless until the next spawn; no dot penalty while a
            # power-up is on screen (the bot just goes for it)
            pace_pen_ = (0.0 if (cfg.rs_icon_free and any(iv_[0] > 0 for iv_ in icons.values()))
                         else float(cfg.rs_pace_pen))
            self.v14stats["v20_pace"] = self.v14stats.get("v20_pace", 0) + 1
        # v16 level clock + icon FARMING: leave the last farm_k dots, cycle icons until the clock runs out
        farm_dots = ()
        farming = False
        if dry:
            pass                              # rev4: no farming on a dry board
        elif pacing:
            farming = True                    # rev4: park like farming, every dot walked over costs pace_pen
        elif MAZE_KEEP_ONE_V23:
            farming = keep_only               # v23: only the kept dot is left; it stays until the clock is out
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
        if (MAZE_ALL_DOTS_V23 or MAZE_DOTS_ON_WAY_V23) and self._level_no(state) in (4, 5):
            coll = float(cfg.coll_l45_v23)
        if self._last_life():
            coll *= cfg.coll_last
        if MAZE_STALL_V18:
            stall_ = self._v18_stall_s(state, now)
            if (stall_ > cfg.stall_s and not farming and not pacing and not sweep and not dry
                    and len(dots) > max(3, cfg.farm_k)):
                # v18 S4: nothing eaten for a while with dots left: the collection weight escalates (up to stall_max)
                f_ = min(float(cfg.stall_max), 1.0 + (stall_ - cfg.stall_s) / max(0.5, cfg.stall_tau))
                coll *= f_
                self.v14stats["v18_stall"] = self.v14stats.get("v18_stall", 0) + 1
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
        far_k = float(cfg.soft_far_k) if MAZE_SOFT_FAR_V18 else 1.0
        lreg = T.loop_region_mask(cfg.region_loop_min) if MAZE_LOOP_REGION_V18 else None
        reg_k = float(cfg.region_k)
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
        if MAZE_KEEP_ONE_V23 and cfg.farm_to_clock and not dry:
            no_clear = True                   # v23: also in the last seconds; the clock ends the level, not the bot
        # rev10 kept dot white: (white dot cells, pen) while the never-clear rule holds and orbs are left
        kw_set = white_set if (cfg.keep_white and no_clear and orb_set and white_set
                               and len(white_set) <= cfg.keep_white_max) else None
        orb_farm = orb_set if (cfg.farm_orb_v or cfg.pace_orb_k != 1.0) else set()
        pre_rows = None
        if (cfg.presweep_w > 0 and sw_ok and not MAZE_KEEP_ONE_V23 and farm_dots and len(farm_dots) <= cfg.presweep_n and tleft_now is not None
                and cfg.end_sweep_s < tleft_now <= cfg.end_sweep_s + cfg.presweep_s):
            pre_rows = [Dl0[fd] for fd in farm_dots]      # rev10 pre-sweep: park within reach of the kept dots
            pre_r = cfg.farm_near_r + 1
        keep_n = max(1, int(cfg.farm_keep)) if no_clear else 1
        n_clear = max(1, n_order - (keep_n - 1)) if order else n_order
        clear_pen = float(cfg.clear_hard_pen) if cfg.clear_hard else float(cfg.farm_clear_pen)
        # rev3: magnet pulls (active effect, or picked up on the path) can eat the kept dots through walls
        all_dots = list(dots) + list(farm_dots)
        rs_pen_ = 0.0
        if res_idx:
            # v20: the held block keeps the level open (the other dots may all be eaten); walking over it costs
            n_clear = 10 ** 9
            all_dots += list(res_idx)
            rs_pen_ = float(cfg.rs_pen_icon if any(iv_[0] > 0 for iv_ in icons.values()) else cfg.rs_pen)
            self.v14stats["v20_hold"] = self.v14stats.get("v20_hold", 0) + 1
        if keeper is not None:
            n_clear = 10 ** 9                 # v23: the keeper holds the level open; finish() guards it
            all_dots.append(keeper)
        mag_rem = 0
        mag_icons = {i for i, iv in icons.items() if iv[1] == "magnet"}
        if no_clear and all_dots and len(all_dots) <= cfg.mag_check_n:
            try:
                for e_ in self.belief.active_effects(now):
                    if e_.kind == "magnet":
                        mag_rem = max(mag_rem, int(math.ceil((cfg.mag_s - (now - e_.onset)) / tick)) + 1)
            except Exception:
                mag_rem = 0
            ml_ = getattr(self, "magnet_left_s", None) if MAZE_KEEP_ONE_V23 else None
            if ml_ is not None and tick > 0:
                mag_rem = int(math.ceil(ml_ / tick)) + 2 if ml_ > 0.0 else 0      # v23: Script mode: the server's own value
        mag_on = no_clear and bool(all_dots) and len(all_dots) <= cfg.mag_check_n and (mag_rem > 0 or bool(mag_icons))
        mag_ticks = int(math.ceil(cfg.mag_s / tick)) + 1
        mag_exact = bool(MAZE_KEEP_ONE_V23 and getattr(self, "script_exact", False))
        mag_run = mag_rem if (mag_exact and mag_rem > 0) else max(mag_rem, mag_ticks)   # v23: exact in Script mode
        mag_zone = {}
        if mag_on:
            cells_ = T.cells
            R_ = cfg.mag_r_v23 if mag_exact else cfg.mag_r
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
            win = set(path[a_:a_ + mag_run]) if (mag_on and a_ is not None) else None
            if win is not None and cfg.clear_hard and path and a_ + mag_run > len(path):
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

        lv_cal = self._level_no(state) if MAZE_FM_CALIB_V19 else 0
        if lv_cal > 0:
            def gcal(x):
                return _fm_g(lv_cal, x)          # v19 F3: closed-loop calibrated death probability
        else:
            def gcal(x):
                return x

        def leaf_value(u, t, val, palive, nsl):
            # cost to clear the level from the leaf: entry into the remaining global order (first K candidates,
            # hot dots postponed, skipped order dots cost a come-back) + the order's remaining edge length with
            # the dots this path ate cut out (runs of removed order positions)
            n_o = len(order)
            if n_o == 0:
                return val - death * gcal(1.0 - palive)
            rem_idx = sorted(opos[v] for v in eaten_stack)
            if len(rem_idx) >= n_o:
                return val + palive * cfg.clear_bonus - w_time * t - death * gcal(1.0 - palive)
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
            return val - w_time * (base + tt) - seg_w * nsl - death * gcal(1.0 - palive)

        results = {}
        gold_res = {}            # rev6 must-take: per first move, the best plan that takes a diamond
        gold_must = bool(cfg.gold_must)

        def walk(u, k, t, dec, val, palive, nsl, eatp, pw_until, hard, path, first, lk=-99, xs=None):
            # move from u in direction k, follow the corridor until a decision, dead end handled by reversal
            # v19 E1 xs = (first deferred failure tick, first deferred RAW contact tick, shield end tick, shield hit
            # tick or -1); None = off
            if xs is not None:
                ef, er, se, sh = xs
            while True:
                if budget[0] <= 0:
                    break
                budget[0] -= 1
                v = nbr[u][k]
                t += 1
                powered = t < pw_until or t < shield_t
                if not powered:
                    if t <= Hh and occl[t][v]:
                        if xs is not None and t < se and (sh < 0 or t <= sh + sh_hit_n):
                            if sh < 0:
                                sh = t             # v19 E1: the shield takes this contact (one hit)
                                xs = (ef, er, se, sh)
                        elif xs is not None and esc_icons and esc_defer(t, v):
                            # v19 E1: deferred; forgiven if the path picks up an escape icon in time (else finish)
                            if t < ef:
                                ef = t
                            if occr[t][v] and t < er:
                                er = t
                            xs = (ef, er, se, sh)
                        else:
                            if t <= hp_cur[0] and hard_mode[0] and not gold_open:
                                return
                            if t < hard:
                                hard = t
                    # worst-case-safe so far and inside the hard horizon: the stochastic risk is already covered
                    qq = ql[t][v] if (t <= Hs and (t > Hh or hard <= t)) else 0.0
                    if qq > 0.0 and hard > t:
                        qq *= far_k        # v18 S3: open-loop risk beyond the hard horizon (1.0 when off)
                        if lreg is not None and lreg[v]:
                            qq *= reg_k    # v18 S6: room to dodge inside a single-entrance loop region
                    if qq > 0.0 and xs is not None and t < se and sh < 0:
                        qq *= sh_soft_k    # v19 E1: an unused shield absorbs one contact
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
                        val += (palive if (icon_rp == 1.0 or iv[1] in ("goldRush", "triple")
                                           or (xs is not None and iv[1] in _ESC_KINDS))
                                else palive ** icon_rp) * gam[t] * iv[0]
                        if iv[1] in powered_kinds:
                            pw_until = max(pw_until, t + eff_ticks.get(iv[1], 30))
                        if xs is not None and v in esc_icons:
                            # v19 E1: deferred failures before the pickup are forgiven if they were margin only, or
                            # raw contacts at most esc_tie ticks before it (tie at the icon on its pickup tick)
                            hit_ = False
                            if ef < 99 and (er >= 99 or t - er <= esc_tie):
                                hit_ = er < 99
                                ef = er = 99
                            if esc_icons[v] in ("utility", "shield"):
                                se = max(se, t + sh_ticks)
                                sh = t if hit_ else -1
                            xs = (ef, er, se, sh)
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
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp, xs)
                if clr:
                    # live/sim fix: the level is cleared HERE; ending the path at the last dot (instead of at the
                    # next junction / horizon) stops "clear later but end the path sooner" from winning (loops)
                    pending_undo.append(undo)
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp, xs)
                    return
                if prefix_ok and undo is not None and t >= h_strict:
                    # fix1c (-loops, real-board replay: deaths 125->115, loop time 702->464 s): in calm
                    # collection also score the path right after each eaten dot -- the cost-to-go assumes free
                    # reversal, the search does not, so deep leaves lost to short junction-dense loops
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp, xs)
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
                                 path, first, t, xs)
                            unwind(mark)
                            budget[0] = b0 - (used0 - budget[0])
                            exc_left[0] -= cfg.excursion_budget
                        if keeper is not None and nbr[v][nk] == keeper and vc == 0:
                            # v23: the cell next to the keeper: a turn back here too (the corridor runs over the keeper)
                            mark = len(path)
                            walk(v, _REV[k], t, dec + 1, val - cfg.rev_cost, palive, nsl, eatp, pw_until, hard,
                                 path, first, t, xs)
                            unwind(mark)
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
                    finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp, xs)
                    return
                pending_undo.append(undo)
                exits = [e for e in range(4) if nbr[v][e] >= 0 and e != _REV[k]]
                if t < idle_n and k in exits:
                    exits = [k]                # rev5 idle_straight: no second key yet at the life start
                elif gap_n and t - lk < gap_n and k in exits:
                    exits = [k]                # rev6 turn gap: the previous key has not been seen to act yet
                if len(exits) > 1 and seek_g:
                    # v19 D2: a diamond is up and not on this path yet: expand toward it first
                    exits.sort(key=lambda e: min(Dl0[gi_][nbr[v][e]] for gi_ in seek_g))
                elif len(exits) > 1 and n_o_all and cfg.best_first:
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
                         lk if e == k else t, xs)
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

        def finish(v, t, val, palive, nsl, hard, path, first, pw_until, eatp=(), xs=None):
            if xs is not None and xs[0] < 99:
                # v19 E1: a deferred failure whose escape icon was not picked up counts as it would have in walk
                if xs[0] <= hp_cur[0] and hard_mode[0] and not gold_open:
                    return
                if xs[0] < hard:
                    hard = xs[0]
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
            if seek_g and not gold:
                # v19 D2: the path ends short of the diamond but can still reach it inside its life
                best_ = 0.0
                for gi_, gexp_ in gold_cells:
                    tt_ = t + Dl0[v][gi_]
                    if tt_ <= gexp_ - seek_m:
                        # detour ticks versus going straight there (a hunt / dot detour first loses the credit)
                        best_ = max(best_, cfg.gamma ** tt_ * seek_dg ** max(0, tt_ - Dl0[p0][gi_]))
                score += seek_w * palive * gold_v_seek * best_
            if hunt_leaf and eatp:
                # rev6: edible flames not yet caught on this path that the leaf can still reach inside the window
                row_ = Drow_list[v]
                for e_, (ci_, rt_, cl_) in enumerate(eat_meta):
                    left_ = 1.0 - eatp[e_]
                    if left_ > 0.3:
                        tc_ = t + row_[ci_] / cl_
                        if tc_ <= rt_:
                            score += hunt_leaf * palive * left_ * eat_v * cfg.hunt_leaf_g ** (tc_ - t)
            if hunt_meta:
                # v19 E2: pursuit credit at the leaf: expected walking distance to each uncaught edible flame /
                # closing speed must fit its window (fading over the last hunt_fade ticks of slack); best flame
                # full weight, the next ones halved (one chase at a time)
                crs_ = []
                hshare = (0.0, None)
                for e_, (ed_, rt_, cl_, ci_) in enumerate(hunt_meta):
                    got_ = eatp[e_] if eatp else 0.0
                    left_ = 1.0 - got_
                    cr_ = 0.0
                    if left_ > 0.02 and t < rt_:
                        d_ = ed_[t if t < len(ed_) else -1][v] if ed_ is not None else Dl0[ci_][v]
                        tc_ = t + d_ / cl_
                        sl_ = rt_ - tc_
                        if sl_ > 0.0:
                            cr_ = left_ * (hunt_p_ if ed_ is not None else hunt_ps_) * hunt_g_ ** tc_ * min(
                                1.0, sl_ / hunt_fade_)
                            crs_.append(cr_)
                    sh_ = got_ + cr_
                    if sh_ > hshare[0]:
                        hshare = (sh_, e_)
                    if e_ == hunt_ce:
                        score += cfg.hunt_commit * sh_      # keep chasing the committed flame
                if crs_:
                    crs_.sort(reverse=True)
                    score += hunt_leaf_v_ * palive * eat_v * sum(c_ * w_ for c_, w_ in zip(crs_, (1.0, 0.5, 0.25, 0.125)))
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
                    score -= pace_pen_ * n_eat_
                    if orb_farm and n_eat_:
                        # rev10: an orb eaten while pacing costs pace_pen x pace_orb_k (eat blue, save white)
                        score += pace_pen_ * (1.0 - cfg.pace_orb_k) * len(orb_farm.intersection(path))
                    if mag_pace_t > 0:
                        pre = path[:mag_pace_t]
                        xs_ = [cxs[j] for j in pre]
                        ys_ = [cys[j] for j in pre]
                        mb = cfg.mag_box
                        score -= pace_pen_ * cfg.mag_pace_k * dbox(min(xs_) - mb, min(ys_) - mb,
                                                                     max(xs_) + mb, max(ys_) + mb)
                else:
                    left_ = [fd for fd in farm_dots if fd not in path]
                    if orb_farm and cfg.farm_orb_v:
                        score += cfg.farm_orb_v * palive * len(orb_farm.intersection(path))   # rev10: bank orbs
                if not res_idx and ((keeper is None and (
                        not left_ or (no_clear and len(left_) < min(keep_n, len(farm_dots))))) or (
                        mag_on and survivors(path, keep_n) < keep_n)):
                    score -= clear_pen if no_clear else cfg.farm_clear_pen   # would clear the level: farming ends
                elif not res_idx and keeper is None and len(left_) <= keep_n and any(not farm_near_of(x).isdisjoint(path[:near_n])
                                                                  for x in left_):
                    score -= cfg.farm_near_pen         # latency: a key late near the last dot eats it
                score -= cfg.center_w * (meanE[v] if meanE is not None else meanD[v])
                if pre_rows is not None:
                    score -= cfg.presweep_w * max(0, min(r_[v] for r_ in pre_rows) - pre_r)
                if cfg.farm_safe_w:
                    score += cfg.farm_safe_w * min(fdl[v], cfg.farm_safe_cap)
                if pocket_m is not None and pocket_m[v]:
                    score -= cfg.farm_pocket_w
            if rs_pen_:
                score -= rs_pen_ * len(res_idx.intersection(path))     # v20: block dots eaten before the spend
            if keeper is not None and keeper in path:
                # v23: eating the keeper costs next to nothing while enough others stay (a new one is chosen), some
                # when few do, everything when it empties the level
                left_k = sum(1 for d_ in all_dots if d_ not in path)
                score -= clear_pen if not left_k else (cfg.keep_pen_v23 if left_k <= cfg.keep_few_v23 else 2.0)
            if kw_set is not None and all(c_ in path for c_ in kw_set):
                # rev10 kept dot white: every white dot eaten, only orbs would be left to hold the level open
                score -= cfg.keep_white_pen
            coast_c = 0.0
            if coast_on and coast_hit(path):
                score -= cfg.coast_pen                 # v18 S1: a late key / vision gap here clears the level
                coast_c = cfg.coast_pen
                self.v14stats["v18_coast"] = self.v14stats.get("v18_coast", 0) + 1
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
                if hunt_meta:
                    hunt_res[first] = hshare
            if s1h_on and coast_on:
                r = nc_res.get(first)
                if r is None or score + coast_c > r:
                    nc_res[first] = score + coast_c       # v19 E4: the same leaf without the S1 charge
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
        # v18 S1 coast guard: the never-clear rule also covers coasting straight on at a turn / the path end
        coast_on = bool(MAZE_COAST_GUARD_V18 and no_clear and all_dots and len(all_dots) <= cfg.coast_n)
        coast_r_, coast_t_ = int(cfg.coast_r), int(cfg.coast_t)
        if MAZE_KEEP_ONE_V23 and getattr(self, "script_exact", False):
            # Script mode knows the cell exactly and sends the turn-back even when the tick message is late (retreat
            # below), so a dot next to the keeper may be eaten; not at 2 cells a step, which cannot stop between them
            coast_r_ = 4 if self._speed_factor() > 1.2 else (int(cfg.coast_r_v23) if keep_only else 0)

        def coast_hit(path):
            """True when, at one of the path's first coast_t cells where it turns (or where it ends), the player
            coasting coast_r cells straight on (no key acting; a wall stops it) would eat every dot left."""
            eaten_ = set()
            prev_ = p0
            n_ = len(path)
            for j_, c_ in enumerate(path):
                if j_ > coast_t_:
                    break
                row_ = nbr[prev_]
                if c_ not in row_:
                    return False
                k_in = row_.index(c_)
                if c_ in all_set_:
                    eaten_.add(c_)
                end_ = j_ == n_ - 1
                if end_ or nbr[c_][k_in] != path[j_ + 1]:
                    left_n = len(all_set_) - len(eaten_)
                    if 0 < left_n <= coast_r_:
                        u_ = c_
                        hit_ = 0
                        for _ in range(coast_r_):
                            u_ = nbr[u_][k_in]
                            if u_ < 0:
                                break
                            if u_ in all_set_ and u_ not in eaten_:
                                hit_ += 1
                        if hit_ >= left_n:
                            return True
                prev_ = c_
            return False
        all_set_ = set(all_dots) if coast_on else set()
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
        # v19 D2 (read by walk / finish at call time)
        seek_g = [gi_ for gi_, gexp_ in gold_cells] if (MAZE_GOLD_SEEK_V19 and gold_open) else []
        seek_w, seek_m, seek_dg = float(cfg.gold_seek_w), float(cfg.gold_seek_margin), float(cfg.gold_seek_detour_g)
        gold_v_seek = (self._gold_v if getattr(self, "_gold_v", None) is not None else cfg.gold) + cfg.icon_cycle
        # rev2: an active shield (one hit, spec) is counted ONLY for a diamond grab: flames non-lethal until
        # shield_s - shield_safety_s after its pickup
        shield_t = 0
        shield_true_ = bool(MAZE_SHIELD_TRUE_V24 and getattr(self, "script_exact", False))
        shield_n_ = (int((cfg.shield_s - cfg.shield_safety_s) / tick)
                     if shield_true_ and tick > 0 and getattr(self, "shield_held", False) else 0)
        if gold_open and shield_true_:
            shield_t = shield_n_
        elif gold_open:
            try:
                for e_ in self.belief.active_effects(now):
                    if e_.kind in ("utility", "shield"):
                        shield_t = max(shield_t, int((cfg.shield_s - cfg.shield_safety_s - (now - e_.onset)) / tick))
            except Exception:
                shield_t = 0
        # ------------------------------------------------ v19 per-call state
        esc_tie = int(cfg.esc_tie)
        sh_hit_n = int(cfg.shield_hit_ticks)
        sh_soft_k = float(cfg.shield_soft_k)
        sh_ticks = int((cfg.shield_s - cfg.shield_safety_s) / tick) if tick > 0 else 0
        occr = occ.tolist() if esc_on else None
        esc_rows = [(j_, Dl0[j_], icons[j_][2]) for j_ in esc_icons] if esc_on else []
        esc_reach = int(cfg.esc_reach)

        def esc_defer(t, v):
            """v19 E1: a worst-case failure at (t, v) may wait for an escape pickup: margin only (no raw contact)
            with an escape icon within esc_reach, or a raw contact within esc_tie cells of one (the tie)."""
            lim_ = esc_tie if occr[t][v] else esc_reach
            for j_, row_, life_ in esc_rows:
                d_ = row_[v]
                if d_ <= lim_ and t + d_ <= life_:
                    return True
            return False
        pw0, se0 = -1, 0
        if esc_on:
            if not gold_open and shield_true_:
                se0 = shield_n_
            elif not gold_open:
                try:
                    for e_ in self.belief.active_effects(now):
                        if e_.kind in ("utility", "shield"):
                            se0 = max(se0, int((cfg.shield_s - cfg.shield_safety_s - (now - e_.onset)) / tick))
                except Exception:
                    se0 = 0
            # (a) an icon consumed on the observed -> landing segment (maze_timing.forecast drops it) is picked up
            obs_ = getattr(self, "_obs_state", None) if self._observed_ts == "hooked" else None
            io_ = idx.get(obs_.player) if (obs_ is not None and obs_.player is not None) else None
            if io_ is not None and io_ != p0:
                okinds_ = dict(getattr(obs_, "powerup_kinds", None) or ())
                for c_ in obs_.powerups:
                    ic_ = idx.get(c_)
                    kd_ = okinds_.get(c_)
                    if ic_ is None or c_ in state.powerups or kd_ not in _ESC_KINDS:
                        continue
                    if int(D[io_, ic_]) + int(D[ic_, p0]) != int(D[io_, p0]):
                        continue
                    back_ = int(D[ic_, p0])
                    if kd_ in powered_kinds:
                        pw0 = max(pw0, int(eff_ticks.get(kd_, 30)) - back_)
                    else:
                        se0 = max(se0, sh_ticks - back_)
                    self.v14stats["v19_landing"] = self.v14stats.get("v19_landing", 0) + 1
        xs0 = (99, 99, se0, -1) if esc_on else None
        hunt_res = {}
        hunt_p_, hunt_g_, hunt_fade_ = float(cfg.hunt_p), float(cfg.hunt_g), max(1e-6, float(cfg.hunt_fade))
        hunt_leaf_v_ = float(cfg.hunt_leaf_v19)
        hunt_ps_ = float(cfg.hunt_p_still)        # E2: a flame that is not moving (freeze / parked) is a near-certain catch
        hunt_ce = None
        hc_ = getattr(self, "_v19_hunt", None) if hunt_meta else None
        if hc_ is not None and 0.0 <= now - hc_[0] <= cfg.hunt_commit_s and hc_[1] is not None:
            hunt_ce = next((e_ for e_, f_ in enumerate(hunt_fids) if f_ == hc_[1]), None)
        s1h_on = bool(MAZE_S1_HYST_V19)
        # v21: calm = no lethal flame within rev_calm_dist walking cells and no edible flame in play (under threat the
        # v20 reversal rules apply unchanged)
        v21_calm_ = bool(MAZE_CALM_REV_V21 and fdl[p0] >= cfg.rev_calm_dist_v21 and not any(e[2] > 0 for e in edible)
                         and (cfg.rev_pace_v21 or not pacing))
        # v24: ... and with a lethal flame near, but not while pacing or hunting (there it cost power-ups)
        v24_near_ = bool(MAZE_THREAT_REV_V24 and lethal and fdl[p0] < cfg.rev_calm_dist_v21 and not pacing
                         and not any(e[2] > 0 for e in edible)) or MAZE_THREAT_REV_ALL_V24
        nc_res = {}
        exc_left = [0]
        path_ref = []
        firsts = [k for k in range(4) if nbr[p0][k] >= 0]
        ph0_ = getattr(self, "_s9_hard", None)
        prev_hard = ph0_[1] if (ph0_ is not None and 0.0 <= now - ph0_[0] <= cfg.prune_hyst_s) else {}
        if firsts and all(nbr[p0][k] in blocked_first for k in firsts):
            blocked_first = set()          # controller re-plan blocked everything: rate all moves again
        tries_ = [(True, h_prune0), (False, h_prune0)]
        while tries_:
            hard_mode[0], h_prune0 = tries_.pop(0)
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
                if k == _REV[h0] and (nbr[p0][h0] >= 0 or ((v21_calm_ or v24_near_) and h0_known_ and T.deg[p0] > 1)):
                    bonus -= cfg.rev_cost
                if prev_next is not None and v == prev_next:
                    bonus += cfg.commit * (cfg.speed_commit_mult if self._sf > 1.2 else 1.0)
                hp_cur[0] = (max(0, h_prune0 - cfg.flee_prune_relax) if (flee_on and prev_next is not None
                                                                          and v == prev_next) else h_prune0)
                ph_ = prev_hard.get(T.cells[v]) if cfg.prune_hyst > 0 else None
                if ph_ is not None and ph_ > h_prune0:
                    hp_cur[0] = min(hp_cur[0], max(0, h_prune0 - cfg.prune_hyst))
                walk(p0, k, 0, 0, bonus, 1.0, nseg_left, [0.0] * n_eat, pw0, 99, path_ref, k,
                     -99 if ((k == h0 and nbr[p0][h0] >= 0) or (MAZE_TURNGAP_V19 and k == _REV[h0])) else 0, xs0)
                unwind(0)
            if (MAZE_CORNERED_V24 and results and hard_mode[0] and h_prune0 > cfg.corner_prune_v24
                    and max(r_[2] for r_ in results.values()) <= cfg.corner_at_v24):
                tries_ = [(True, int(cfg.corner_prune_v24)), (False, h_prune0)]
                self.v14stats["v24_corner"] = self.v14stats.get("v24_corner", 0) + 1
                continue
            if results:
                break
        mode = "collect"
        if not results:
            return None, "v14-none"
        if MAZE_TURNGAP_V19:
            # v19 E3: exact ties (e.g. a lap of an empty ring vs straight on, 003405 L1 62-66) keep the heading
            k_best = max(results, key=lambda k: (round(results[k][0], 6), 1 if k == h0 else 0))
        else:
            k_best = max(results, key=lambda k: results[k][0])
        if s1h_on and coast_on:
            # v19 E4: S1 hysteresis. Within s1_hold_s of a call where the coast charge decided the move, the route that
            # call chose keeps a bonus on its next cell (while that move stays calm), so the charge flipping cell by
            # cell does not flip the move back toward the last dots.
            k_raw_ = k_best
            h_ = getattr(self, "_v19_s1", None)
            if h_ is not None and 0.0 <= now - h_ <= cfg.s1_hold_s and prev_next is not None:
                kc_ = next((k for k in results if nbr[p0][k] == prev_next), None)
                if kc_ is not None and results[kc_][2] > Hh and results[kc_][3] >= 0.98:
                    results[kc_] = (results[kc_][0] + cfg.s1_commit,) + tuple(results[kc_][1:])
                    k_new_ = max(results, key=lambda k: results[k][0])
                    if k_new_ != k_best:
                        self.v14stats["v19_s1_hold"] = self.v14stats.get("v19_s1_hold", 0) + 1
                    k_best = k_new_
            if cfg.s1_endgame or (nc_res and max(nc_res, key=lambda k: nc_res[k]) != k_raw_):
                self._v19_s1 = now                 # the coast charge (not the hold) decided this call / endgame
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
        rv_on_ = nbr[p0][h0] >= 0
        if MAZE_CALM_REV_V21:
            # v21: a turn-back at a corner / T (straight on is a wall) is a reversal too; calm play needs rev_calm
            rv_on_ = rv_on_ or ((v21_calm_ or v24_near_) and h0_known_ and T.deg[p0] > 1)
            vr_ = getattr(self, "_v21_rev", None)
            if vr_ is not None and vr_[1] == h0:
                vr_ = self._v21_rev = None             # the decided reversal has acted
            if k_best == _REV[h0] and rv_on_:
                if vr_ is not None and vr_[1] == k_best and 0.0 <= now - vr_[0] <= 0.6:
                    rev_margin = 0.0                   # the same reversal, key in flight: do not take it back
                    self.v14stats["v21_rev_same"] = self.v14stats.get("v21_rev_same", 0) + 1
                elif v21_calm_ and not icons and not sweep and not pacing:
                    # (a power-up on the board, or pacing for the next spawn: rev_hyst only)
                    rev_margin = max(rev_margin, cfg.rev_calm_v21)
                elif (MAZE_PU_DEBOUNCE_V22 and v21_calm_ and icons and not gold_cells and not sweep and not pacing):
                    # v22: only the turn-back that alone leads to the power-up passes on the small margin
                    ks_ = [k for k in results if k != k_best]
                    good_ = {i_ for i_, iv_ in icons.items() if iv_[0] > 0}
                    if ks_ and (good_.isdisjoint(results[k_best][1])
                                or not good_.isdisjoint(results[max(ks_, key=lambda k: results[k][0])][1])):
                        rev_margin = max(rev_margin, cfg.rev_calm_v21)
                        self.v14stats["v22_deb"] = self.v14stats.get("v22_deb", 0) + 1
                if keep_only and rev_margin > 0 and min(Dl0[p0][i_] for i_ in farm_dots) > 6 and v21_calm_ and not any(iv_[0] > 0 for iv_ in icons.values()):
                    rev_margin = max(rev_margin, cfg.rev_tail_v23)     # v23: nothing left to do: no back and forth
        if rev_margin > 0 and rv_on_ and k_best == _REV[h0]:
            keep_ = [k for k in results if k != k_best]
            if keep_:
                kb_ = max(keep_, key=lambda k: results[k][0])
                hunt_x_ = bool(hunt_res) and ((hunt_res.get(k_best) or (0.0, None))[0]
                                              - (hunt_res.get(kb_) or (0.0, None))[0] >= cfg.hunt_rev_min)
                if hunt_x_ and results[kb_][2] > h_strict + 2 and results[k_best][0] - results[kb_][0] < rev_margin:
                    self.v14stats["v19_hunt_rev"] = self.v14stats.get("v19_hunt_rev", 0) + 1   # v19 E2: hunt turn
                elif results[kb_][2] > h_strict + 2 and results[k_best][0] - results[kb_][0] < rev_margin:
                    k_best = kb_
                    self.v14stats["rev_hyst"] = self.v14stats.get("rev_hyst", 0) + 1
        if MAZE_CALM_REV_V21 and rv_on_ and k_best == _REV[h0]:
            vr_ = getattr(self, "_v21_rev", None)
            if vr_ is None or vr_[1] != k_best or not (0.0 <= now - vr_[0] <= 0.6):
                self._v21_rev = (now, k_best)          # first decision of this reversal (key latency window)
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
        jig_s_ = cfg.jig_calm_s if MAZE_JIGGLE_CALM_V19 else cfg.jiggle_lock_s
        if jig_s_ > 0:     # (also at a corner / T where going straight on is a wall: the live jiggle)
            # (last decision ts, reversal direction, first decision ts, acted = the heading has turned to it since)
            jr_ = self._jig_rev if isinstance(self._jig_rev, tuple) else (-1e9, None, -1e9, True)
            if jr_[1] == h0 and not jr_[3]:
                jr_ = (jr_[0], jr_[1], jr_[2], True)
                self._jig_rev = jr_
            if k_best == _REV[h0]:
                # the same, not yet acted reversal re-decided while its key is in flight
                jsame_ = jr_[1] == k_best and not jr_[3] and 0.0 <= now - jr_[0] <= 0.6
                if (not jsame_ and 0.0 <= now - jr_[2] < jig_s_ and not sweep
                        and not any(e[2] > 0 for e in edible)
                        and (not MAZE_JIGGLE_CALM_V19 or (fdl[p0] >= cfg.jig_calm_dist and results[k_best][2] > Hh
                                                          and not pacing))):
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
            g_alive_, g_strict_ = cfg.gold_must_alive, int(cfg.gold_h_strict or h_strict)
            gh_ = getattr(self, "_v18_ghold", None) if MAZE_GOLD_HOLD_V18 else None
            if gh_ is not None and 0.0 <= now - gh_[0] <= cfg.gold_hold_s and gh_[1] & {gi for gi, _ge in gold_cells}:
                # v18 S2: committed to this diamond within gold_hold_s: hold the commitment on looser thresholds
                g_alive_ = min(g_alive_, cfg.gold_hold_alive)
                g_strict_ = min(g_strict_, int(cfg.gold_hold_strict))
            ok_ = [k for k, r in gold_res.items() if r[3] >= g_alive_ and r[2] > g_strict_
                   and not (cfg.clear_hard and no_clear and r[0] < -0.5 * clear_pen)]
            if gh_ is not None and ok_ and not any(gold_res[k][3] >= cfg.gold_must_alive and gold_res[k][2] > h_strict
                                                   for k in ok_):
                self.v14stats["v18_ghold"] = self.v14stats.get("v18_ghold", 0) + 1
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
        if MAZE_GOLD_TURN_V24 and gold_open:
            on_ = gold_taken(list(results[k_best][1]))
            gt_ = getattr(self, "_v24_gold", None) or (False, -1e9)     # (last decision on a diamond route, turned away at)
            if on_ and not gt_[0] and k_best == _REV[h0] and results[k_best][2] <= h_strict \
                    and 0.0 <= now - gt_[1] <= cfg.gold_turn_s_v24:
                away_ = [k for k in results if k != k_best and results[k][2] > h_strict + 2]
                if away_:
                    k_best, gold_k, on_ = max(away_, key=lambda k: results[k][0]), None, False
                    self.v14stats["v24_gold_turn"] = self.v14stats.get("v24_gold_turn", 0) + 1
            self._v24_gold = (on_, now if gt_[0] and not on_ else gt_[1])
        elif not gold_cells:
            self._v24_gold = None
        self._gold_status = ("commit" if gold_k is not None else
                             ("unsafe" if gold_res else "no-path")) if (gold_open and gold_cells) else None
        if MAZE_GOLD_HOLD_V18:
            if gold_k is not None:
                self._v18_ghold = (now, {gi for gi, _ge in gold_cells if gi in results[k_best][1]})
            elif not gold_cells:
                self._v18_ghold = None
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
        if (dots and not farm_dots and len(dots) <= (cfg.net_dots_v19 if MAZE_TURNGAP_V19 else cfg.net_dots) and not icons and not any(e[2] > 0 for e in edible)
                and not (cfg.clear_hard and no_clear and keeper is None and len(dots) <= keep_n) and not sweep
                and fdl[p0] >= cfg.net_flame and now - net[0] >= cfg.net_idle_s):
            tg = min(dots, key=lambda i: Dl0[p0][i])
            ks = [k for k in range(4) if nbr[p0][k] >= 0]
            if ks and Dl0[p0][tg] < 10 ** 4:
                kn = min(ks, key=lambda k: (Dl0[nbr[p0][k]][tg], 0 if k == h0 else 1))
                pl_, c_ = [nbr[p0][kn]], nbr[p0][kn]
                while c_ != tg and len(pl_) < 60:
                    c_ = min((nbr[c_][k] for k in range(4) if nbr[c_][k] >= 0), key=lambda j: Dl0[j][tg])
                    pl_.append(c_)
            if ks and Dl0[p0][tg] < 10 ** 4 and MAZE_TURNGAP_V19 and coast_on and coast_hit(pl_):
                self.v14stats["v19_net_coast"] = self.v14stats.get("v19_net_coast", 0) + 1   # E3: never clear early
            elif ks and Dl0[p0][tg] < 10 ** 4 and MAZE_KEEP_ONE_V23 and (
                    (kn in results and results[kn][0] < -0.5 * clear_pen) or (coast_on and coast_hit(pl_))
                    or (mag_on and survivors(pl_, keep_n) < keep_n)):
                self.v14stats["v23_net_coast"] = self.v14stats.get("v23_net_coast", 0) + 1   # never onto the keeper
            elif ks and Dl0[p0][tg] < 10 ** 4 and not (keeper is not None and keeper in pl_):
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
                              for ci, hk, rem_ticks, frozen, _rf, s_e, _fid in edible if rem_ticks > 0]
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
        if MAZE_KEEP_ONE_V23 and (keeper is not None or keep_only) and path:
            path = self._v23_retreat(T, p0, tuple(path), all_dots)
        if cfg.gold_path_end and gold_open and gold_cells:
            gset_ = {gi for gi, gexp in gold_cells}
            for j_, c_ in enumerate(path):
                if c_ in gset_:
                    path = tuple(path[:j_ + 1])
                    break
        path_cells = tuple(T.cells[i] for i in path)
        # describe
        hunt = any(True for e in edible if e[2] > 0)
        hres_ = hunt_res.get(k_best) if hunt_res else None
        if hunt_on:
            # v19 E2: commit to the flame the chosen path chases (kept across calls for hunt_commit_s)
            if hres_ is not None and hres_[1] is not None and hres_[0] >= 0.3 and path == results[k_best][1]:
                self._v19_hunt = (now, hunt_fids[hres_[1]])
            elif not hunt_meta:
                self._v19_hunt = None
        why = "collect"
        if gold_open and gold_taken(list(path)):
            mode = "power"
            why = "diamond (risk %.2f)" % (1.0 - palive)
            self.v14stats["power"] += 1
        elif hunt and eat_tabs and (eat_gain >= 0.05 or (hres_ is not None and hres_[0] >= 0.3)):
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
        jit_ = 1e-6
        if MAZE_RESERVE_SPEND_V20 and self._level_no(state) in cfg.rs_levels:
            jit_ = max(jit_, float(cfg.rs_clock_jit_s))     # v20: forecast timestamps run back a little: same level
        if rec is None or now < rec[1] - jit_ or now - rec[1] > cfg.clock_gap_s or nd > rec[2] + 20:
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

    _RS20: dict = {}            # v20 class level (survives the planner re-creation after a death): board size -> record

    def _v20_reserve(self, state, now, T, p0, dots, orb_set, clk, sweep):
        """v20 reserve then spend: (held block as a set of cell indices or None, spend phase on?). One record per
        level (a refill of > 20 dots, a jump back of > rs_clock_jit_s or a gap of > clock_gap_s starts a new one).
        The block is chosen once, when the level is down to R + rs_sel_extra dots (R = 10 per late cycle), and
        released when the clock reaches its cycles x rs_cycle_s (+ pace_tail_s + end_sweep_s), when <= rs_release_n
        other dots are left, when fewer than icon_dots of it are left, or at the end sweep."""
        cfg = self.v14
        lv = self._level_no(state)
        if lv not in cfg.rs_levels or lv > cfg.rs_max_level or clk is None:
            return None, False
        wh = (state.width, state.height)
        nd = len(dots)
        recs = V14MazePlanner._RS20
        rec = recs.get(wh)
        if (rec is None or now < rec["last"] - float(cfg.rs_clock_jit_s) or now - rec["last"] > cfg.clock_gap_s
                or nd > rec["nd"] + 20):
            rec = recs[wh] = {"t0": now, "last": now, "nd": nd, "cells": None, "released": False, "t_spend": 0.0}
        rec["last"] = now
        rec["nd"] = nd
        if rec["released"]:
            return None, True
        tleft = clk[0]
        cells = rec["cells"]
        if cells is None:
            n_cyc = max(0, int(round(float(cfg.rs_tail_s.get(lv, 0.0)) * cfg.rs_tail_k / max(0.5, cfg.rs_cycle_s))))
            R = int(cfg.icon_dots) * n_cyc
            t_spend = n_cyc * cfg.rs_cycle_s + cfg.pace_tail_s + cfg.end_sweep_s
            if R <= 0 or sweep or tleft <= t_spend:
                rec["cells"] = ()             # too late (or nothing to fund): v18 for the rest of this level
                return None, False
            if nd > R + cfg.rs_sel_extra:
                return None, False
            if nd - R < cfg.rs_main_min:
                rec["cells"] = ()
                return None, False
            blk = self._v20_pick(T, p0, dots, orb_set, R)
            if not blk:
                rec["cells"] = ()
                return None, False
            cells = rec["cells"] = tuple(T.cells[i] for i in blk)
            rec["t_spend"] = t_spend
            self.v14stats["v20_pick"] = self.v14stats.get("v20_pick", 0) + 1
        if not cells:
            return None, False
        idx = T.idx
        held = {idx[c] for c in cells if c in idx and idx[c] in dots}
        if (sweep or tleft <= rec["t_spend"] or nd - len(held) <= cfg.rs_release_n or len(held) < cfg.icon_dots):
            rec["released"] = True
            self.v14stats["v20_release"] = self.v14stats.get("v20_release", 0) + 1
            return None, True
        return held, False

    def _v23_keeper(self, state, T, p0, dots, orb_set):
        """v23: index of the one dot that stays, or None (too many left). White if there is one. Sticky; chosen again
        when it was eaten, when it stands next to other dots and a better one exists, or when it cuts the others off."""
        cfg = self.v14
        white = [i for i in dots if i not in orb_set]
        if len(dots) > cfg.keep_sel_v23 and len(white) > 3:
            self._v23_keep = None
            return None
        cand = white or list(dots)
        if len(cand) == 1:
            self._v23_keep = T.cells[cand[0]]
            return cand[0]
        Dl, nbr = T.Dl, T.nbr
        cur = T.idx.get(getattr(self, "_v23_keep", None))
        rest = set(dots)

        def rate(k):
            near = min((Dl[k][j] for j in rest if j != k), default=99)
            seen, todo = {k, p0}, [p0]        # the others must be reachable without walking over it
            for u in todo:
                for v in nbr[u]:
                    if v >= 0 and v not in seen:
                        seen.add(v)
                        todo.append(v)
            cut = sum(1 for j in rest if j not in seen)
            return (4.0 * min(near, cfg.keep_iso_v23) - 40.0 * (cut > 0) - 20.0 * (Dl[p0][k] <= 2)
                    + 0.1 * min(30, Dl[p0][k]) + 3.0 * (T.deg[k] == 1))
        if cur is not None and cur in cand:
            r_ = rate(cur)
            if r_ >= 4.0 * min(3, cfg.keep_iso_v23):
                return cur
        best = max(cand, key=lambda k: (rate(k), -k))
        if cur is not None and cur in cand and rate(best) < r_ + 6.0:
            best = cur
        self._v23_keep = T.cells[best]
        return best

    def _v23_retreat(self, T, p0, path, all_dots):
        """v23: a plan that ends with one dot left and that dot straight ahead (or round the next bend) goes on with the
        way back, so the turn-back is part of the plan and also goes out when the tick message is late."""
        left = [d for d in all_dots if d not in path]
        if len(left) != 1:
            return path
        nbr, u = T.nbr, path[-1]
        prev = path[-2] if len(path) > 1 else p0
        if u == prev or prev not in nbr[u]:
            return path
        a, b = prev, u
        for _ in range(3):
            k = nbr[a].index(b)
            nx = nbr[b][k]
            if nx < 0:
                ways = [v for v in nbr[b] if v >= 0 and v != a]
                if len(ways) != 1:
                    return path
                nx = ways[0]
            if nx == left[0]:
                break
            a, b = b, nx
        else:
            return path
        out, a, b = list(path), u, prev
        for _ in range(4):
            out.append(b)
            k = nbr[a].index(b)
            nx = nbr[b][k]
            if nx < 0:
                nx = next((v for v in nbr[b] if v >= 0 and v != a), a)
            a, b = b, nx
        self.v14stats["v23_retreat"] = self.v14stats.get("v23_retreat", 0) + 1
        return tuple(out)

    def _v20_pick(self, T, p0, dots, orb_set, R):
        """v20: the reserve block: R white dots nearest (walking) to a seed, the seed chosen for the smallest such
        ball (compact), off the main routes (high mean distance to every cell), away from the player (it must not stop in the middle of eating it) and out of dead-end
        pockets (safe to come back to). Ties: lowest cell index. Returns a list of cell indices or None."""
        cfg = self.v14
        cand = sorted(i for i in dots if i not in orb_set)
        if len(cand) < R or R <= 0:
            return None
        ca = np.array(cand, dtype=np.int64)
        sub = T.D[np.ix_(ca, ca)]
        pocket = T.pocket_mask()
        dp = T.D[p0]
        Dm = np.where(T.D < 10 ** 4, T.D, 0)
        meanD = Dm.sum(axis=1) / max(1, T.N)       # mean walking distance to every cell: high = off the main routes
        btw = self._v20_through(T)
        best = None
        for j in range(len(cand)):
            ordr = np.argsort(sub[j], kind="stable")[:R]
            ball = ca[ordr]
            rad = float(sub[j][ordr[-1]])
            near = float(min(int(dp[i]) for i in ball))
            pk = sum(1 for i in ball if pocket[i]) / float(R)
            per = float(np.mean(meanD[ball]))
            thr = float(np.mean(btw[ball]))
            sc = (rad - cfg.rs_periph_w * per + cfg.rs_thru_w * thr + cfg.rs_near_w * max(0.0, cfg.rs_near_r - near)
                  + cfg.rs_pocket_w * pk)
            if best is None or sc < best[0]:
                best = (sc, [int(i) for i in ball])
        return best[1]

    @staticmethod
    def _v20_through(T):
        """v20: share of all shortest cell-to-cell routes that pass through each cell (Brandes betweenness, 0..1,
        cached on the topology): a block on a busy corridor would bend the bot's routes."""
        b = T.__dict__.get("_v20_btw")
        if b is not None:
            return b
        N, nbr = T.N, T.nbr
        cb = [0.0] * N
        for s_ in range(N):
            order_, sig = [], [0.0] * N
            dist, pred = [-1] * N, [[] for _ in range(N)]
            sig[s_], dist[s_] = 1.0, 0
            q = [s_]
            h = 0
            while h < len(q):
                u = q[h]
                h += 1
                order_.append(u)
                for v in nbr[u]:
                    if v < 0:
                        continue
                    if dist[v] < 0:
                        dist[v] = dist[u] + 1
                        q.append(v)
                    if dist[v] == dist[u] + 1:
                        sig[v] += sig[u]
                        pred[v].append(u)
            dl = [0.0] * N
            for w in reversed(order_):
                for u in pred[w]:
                    dl[u] += sig[u] / sig[w] * (1.0 + dl[w])
                if w != s_:
                    cb[w] += dl[w]
        b = np.array(cb) / max(1.0, float(N) * float(N - 1))
        T.__dict__["_v20_btw"] = b
        return b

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

    def _v18_level_age(self, state, now) -> float:
        """v18 S5: seconds since this board size was first seen (a new size, a refill of > 20 pellets or a time jump
        back of more than 1 s restarts it; small backward forecast jitter does not)."""
        wh = (state.width, state.height)
        nd = len(state.pellets) + len(state.bonuses)
        rec = getattr(self, "_v18_lv", None)
        if rec is None or rec[0] != wh or nd > rec[2] + 20 or now < rec[1] - 1.0:
            rec = [wh, now, nd]
        rec[2] = nd
        self._v18_lv = rec
        return now - rec[1]

    def _v18_stall_s(self, state, now) -> float:
        """v18 S4: seconds since the pellet count (dots + orbs) last went down on this board (refills / new boards
        restart it)."""
        wh = (state.width, state.height)
        nd = len(state.pellets) + len(state.bonuses)
        rec = getattr(self, "_v18_st", None)
        if rec is None or rec[0] != wh or nd < rec[2] or nd > rec[2] + 20 or now < rec[1] - 1.0:
            rec = [wh, now, nd]
        self._v18_st = rec
        return now - rec[1]

    def _v19_icon_not_dot(self, state):
        """v19 D1: drop pellet / orb cells that hold a power-up (the state's, the observed frame's: the forecast
        consumes icons on the landing path, and held icons) from the dot set."""
        cells = set(getattr(state, "powerups", None) or ())
        obs = self._san if (self._observed_ts == "hooked" and getattr(self, "_san", None) is not None) else None
        if obs is not None:
            cells |= set(getattr(obs, "powerups", None) or ())
        mem_ = getattr(self, "_icon_mem", None) or {}
        now_ = float(getattr(state, "timestamp", 0.0) or 0.0)
        for c, m in mem_.items():
            if now_ - m[2] <= max(self.v14.icon_new_s, self.v14.icon_hold_s):
                cells.add(c)
        if not cells:
            return state
        pel, bon = frozenset(state.pellets), frozenset(state.bonuses)
        if not (pel & cells or bon & cells):
            return state
        self.v14stats["v19_icon_dot"] = self.v14stats.get("v19_icon_dot", 0) + 1
        try:
            return _dc_replace(state, pellets=pel - cells, bonuses=bon - cells)
        except (TypeError, ValueError):
            return state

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

    def _v22_useful(self, kind, i, T, lethal, edible, threat):
        """v22: does this power-up do something right now? An escape while threatened, a realistic flame catch, or a
        shield (held until a hit) while a flame lives and none is held."""
        cfg = self.v14
        cells = [idxs for idxs, hk, s, ex0 in lethal] + [(e[0],) for e in edible]
        if not cells or kind not in _ESC_KINDS:
            return False
        if threat > 0.0:
            return True
        ds = [min(int(T.D[i, j]) for j in idxs) for idxs in cells]
        if kind == "freeze":
            return min(ds) <= cfg.pu_freeze_r_v22
        if kind == "flameHunter":
            sh = cfg.fh_eat_share
            return sh[min(len(sh) - 1, min(ds) // 4)] >= cfg.pu_catch_v22
        return not getattr(self, "shield_held", False)

    def _v22_extra(self, T, p0, i, dots):
        """v22: extra steps of p0 -> power-up -> next dot against the nearest-dot route that eats as many dots."""
        Dl, nbr = T.Dl, T.nbr
        L = Dl[p0][i]
        if L >= 10 ** 4:
            return None
        row_i, row_p = Dl[i], Dl[p0]
        best = {p0: (0, ())}                      # cell -> (dots on the way, those dots), shortest ways only
        for step_ in range(L):
            nxt_ = {}
            for u, (n_, e_) in best.items():
                for w in nbr[u]:
                    if w >= 0 and row_p[w] == step_ + 1 and row_i[w] == L - step_ - 1:
                        c_ = (n_ + 1, e_ + (w,)) if w in dots else (n_, e_)
                        if w not in nxt_ or c_[0] > nxt_[w][0]:
                            nxt_[w] = c_
            best = nxt_
        n_, e_ = best[i]
        rest = set(dots).difference(e_)
        back = min((row_i[j] for j in rest), default=0)
        left, cur, s_ = set(dots), p0, 0
        for _ in range(min(n_ + 1, len(left))):
            row = Dl[cur]
            j = min(left, key=lambda q: (row[q], q))
            s_ += row[j]
            left.discard(j)
            cur = j
        return L + back - s_

    def _v22_far_icons(self, state, T, p0, dots, icons, lethal, edible, threat):
        """v22: icon indices that are not worth the way (see MAZE_PU_DETOUR_V22)."""
        cfg = self.v14
        mem = getattr(self, "_v22_icon", None) or {}
        out, keep = [], {}
        for i, (v, kind, exp_t) in icons.items():
            if kind in ("goldRush", "triple") or v <= 0:
                continue
            key = (T.cells[i], kind)
            was = mem.get(key)
            if self._v22_useful(kind, i, T, lethal, edible, threat):
                keep[key] = "useful"        # judged again as a detour once the reason is gone (flame eaten / away)
                continue
            x = self._v22_extra(T, p0, i, dots)
            if x is not None and x <= (cfg.pu_near_v22 if was == "skip" else
                                       cfg.pu_detour_v22 + (cfg.pu_near_v22 if was == "go" else 0.0)):
                keep[key] = "go"
                continue
            keep[key] = "skip"
            out.append(i)
            if was != "skip":
                self.v14stats["v22_skip"] = self.v14stats.get("v22_skip", 0) + 1
        self._v22_icon = keep
        return out

    def _icon_value(self, kind, i, lethal, T, n_dots, tick, threat=0.0):
        """(value in dot units, kind). Freeze/flameHunter: worth the flames they make edible and reachable.
        v19 E1: escape kinds (freeze, flameHunter, shield) + esc_w x death cost x threat while threatened."""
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
            if MAZE_HUNT_V19 and kind == "flameHunter":
                # v19 E2: live eat share by walking distance from the icon to each lethal flame (best three)
                sh_ = self.v14.fh_eat_share
                ps_ = sorted((sh_[min(len(sh_) - 1, min(int(D[i, j]) for j in idxs) // 4)]
                              for idxs, hk, s, ex0 in lethal if s > 0.0), reverse=True)[:3]
                v = 12.0 + ev_ * sum(ps_)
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
        if threat > 0.0 and kind in _ESC_KINDS:
            dv_ = self._death_v if getattr(self, "_death_v", None) else self.v14.death
            v += self.v14.esc_w * dv_ * threat * (self.v14.esc_shield_k if kind in ("utility", "shield") else 1.0)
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
