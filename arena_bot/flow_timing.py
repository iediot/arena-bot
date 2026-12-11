"""Online timing model for IQOS Flow (Snake): tick, input latency, send lead.

How the game moves (observed in the game client)
------------------------------------------------
* The snake is simulated on the server. Every tick the server sends a
  snapshot (head cells + direction); the client draws the head gliding from
  where it is towards the new cell over 1.25 ticks. In steady state the drawn
  head therefore moves at one cell per tick and lags the server: a straight
  move becomes visible (the drawn head crosses into the new cell) 0.75 tick
  after the snapshot arrived, the first cell after a turn 0.625 tick after.
* A key is read by the client's frame loop (``key.isDown``), sent to the
  server, and applied on the first server tick after it arrives. Seen from the
  bot: a key sent at time ``t`` acts on the first snapshot that arrives at or
  after ``t + L`` (``L`` = key-to-snapshot latency, including capture delay).
* The client keeps one turn in flight: a second turn is queued (at most two)
  and sent when the server confirms the first, so it acts exactly one cell
  after the first (a "chain"). Turns two or more cells apart must be timed.

What is learned
---------------
* ``tick_ms``: median of recent snapshot-arrival intervals. Arrival times come
  from the observed cell changes corrected by the head's tween progress, so
  the estimate is not quantised by the capture rate. Three samples in a row
  that disagree with the estimate by more than 20 % in the same direction
  replace the window at once (speed boost, slow-down, a new level).
* ``latency_ms`` (``L``): every acknowledged turn gives an interval
  ``(A_hit - T - t_sent, A_hit - t_sent]`` (it acted on snapshot ``A_hit`` and
  not on the one before). The estimate is the middle of the (trimmed)
  intersection of recent intervals.
* Landing: each turn's planned cell is compared with the cell where it really
  turned (hit / early / late), logged for the recorder.

Lead
----
``prepare(now)`` finds the first snapshot ``A_j >= now + L`` (one more if the
slack is below ``LATE_MARGIN_MS``): the key sent now turns the snake at the
cell the server head holds just before ``A_j``. ``horizon`` is the number of
cells from the visible head to that cell; the planner plans from the forecast
state there. ``should_wait(now)`` holds a turn while the next frame would land
it on the same cell with the send time closer to the middle of its window, so
an error of up to half a tick in ``L`` still lands on the planned cell.

Values are kept per board size and level in
``flow_timing.json`` next to the settings file (:func:`arena_bot.platform.paths.settings_dir`, or the
directory of ``ARENA_BOT_SETTINGS``; override with
``ARENA_FLOW_TIMING_FILE``; ``ARENA_FLOW_TIMING_STORE=0`` disables it), so the
next round starts calibrated.
"""
from __future__ import annotations

import json
import math
import os
import statistics
import time
from collections import deque
from dataclasses import replace
from pathlib import Path
from typing import Optional

from .model import Cell, Direction, GameState
from .planner import advance
from .timing import InputTiming, _heading, _step_direction, _steps_between

__all__ = ["FlowTiming", "FlowTimingStore", "default_store_path"]

SEED_TICK_MS = 190.0        # measured live 2026-12-09 (26 rounds, 21x14, level 1): 186-200 ms per cell
# v8: per-level seed when flow_timing.json has no row for the level yet. Level 2 measured from 16 recorded v6
# level-2 starts (head position in the shots, straight runs of 7-9 shots): 173-184 ms, median 180 ms.
LEVEL_SEED_TICK_MS = {1: SEED_TICK_MS, 2: 180.0}
SEED_LATENCY_MS = 110.0     # key -> snapshot arrival, measured on the acknowledged live turns
GLIDE_STRAIGHT = 0.75       # visible cell change after the snapshot, in ticks (client glide 1.25 ticks)
GLIDE_TURN = 0.625          # first cell after a turn (the new axis glides from 0 to 1 over 1.25 ticks)
LATE_MARGIN_MS = 25.0       # slack below this: the key is planned for the next cell
# v7: open (non-wall) turns aim at this fraction of a tick of send slack. Live v5, 1015 open turns: late 15-18 %
# around the old 0.5 aim (send slack 65-125 ms), ~10 % at 95-145 ms, early 2-4 % there. The latency learner
# still learns from the observed landing tick only.
OPEN_TARGET = 0.62
# v10: live v8 landings by send slack: late 6 % at 100-150 ms, 12-18 % at 50-100 ms, at every level. The L3+ tick
# (164-169 ms) pulled the fractional targets down to ~100 ms slack and late landings to 13 %.
OPEN_SLACK_MS = 118.0       # = OPEN_TARGET x 190 ms (level 1)
WALL_SLACK_MS = 142.0       # = WALL_TARGET x 190 ms
ABS_SLACK_CAP = 0.85        # never aim above this share of the tick (early landings)
EARLY_TARGET = 0.45         # v9: target when a turn one cell early is fatal (a barrier or wall beside the path)
WALL_TARGET = 0.75          # send-slack target (fraction of a tick) when the cell after the turn is fatal
# v4 aim, from 2597 live v3 turns: the real key-to-tick latency is spread over ~230 ms around the learned value
# and skewed late. Late landings by send slack: 47 % at 25-50 ms, 19 % at 100-125 ms, 9 % at 125-150 ms,
# 2 % at 150-175 ms (early 7 %). v3 aimed at half a tick (~95 ms) and landed 35 % of its turns late.
SAFE_MARGIN_FRAC = 0.32    # live v3: 47 % of keys sent with 25-50 ms slack landed late, 27 % at 50-75 ms
AIM_TARGET = 0.82           # initial send-slack target (fraction of a tick); adapted per landing
AIM_MIN, AIM_MAX = 0.5, 0.9
AIM_LATE_STEP = 0.06        # a late landing moves the target this much earlier ...
AIM_EARLY_STEP = 0.03       # ... an early one this much later: balance at early = 2 x late
AIM_MARGIN_GAP = 0.3        # slack below (target - this) of a tick: plan the key for the next cell
AIM_WALL_EXTRA = 0.08       # extra target when going straight past the turn cell is fatal
AIM_EARLY_LESS = 0.15       # v9: smaller target when turning one cell early is fatal (a barrier or wall beside)
MIN_TICK_MS, MAX_TICK_MS = 60.0, 600.0
# v18: a landing seen sooner than this after the key was caused by an earlier key (live v17: every key-caused
# turn moved the head >= 0.24 s after the key; 161 graded "early" turns moved it 0.02-0.2 s after)
PRECAUSED_HI_MS = 60.0
LAT_MIN_MS, LAT_MAX_MS = 60.0, 110.0   # v18 (A4): live v17 drifted to 120-200 ms (true ~100), saved 159.6 ms
TS_PG_COEF = 1.25                      # v18 (A3): after a turn the new axis glides at 0.8 cell/tick
# v18a (A7): live 163025 (7.37M, L4) at 324.588: three short intervals switched the tick 167 -> 92 ms with no
# lightning or level change; the key timed on that frame landed 2 cells early into a bar. v17: 74 tick changes in
# 27 rounds, ~13 explained by lightning or a level change, 11 physically impossible. A change of more than 20 %
# needs a speed pickup, a lightning expiry or a level change within TICK_EVENT_S, else TICK_CHANGE_RUN agreeing
# samples in a row; the estimate stays in [TICK_MIN_MS, TICK_MAX_MS]; the frame of a change times keys with the
# previous tick.
TICK_EVENT_S = 1.5
TICK_CHANGE_RUN = 6
TICK_MIN_MS, TICK_MAX_MS = 100.0, 205.0
CHAIN_WINDOW_S = 60.0                  # v18 (A6): CHAIN_ADAPT judges only the last minute of chained landings
# v18a (A5): aim on the lead x = A_j - t_key (snapshot arrival of the turn minus the key time), not on the slack
# against the learned latency. Live v17: late 5 % at x = 128 ms
# and 1 % at 159; early 1 % at x - T = 54 and 5 % at 73. Open turns aim at 157 ms (at most T + 40 under the
# lightning), turns whose straight cell is fatal at T - 10 (the server holds a late key there), turns whose early
# landing is fatal at 140. A key is planned for the next cell when its lead would fall below LEAD_MIN_MS.
LEAD_OPEN_MS = 157.0
LEAD_OPEN_OVER_T_MS = 40.0
LEAD_EARLY_FATAL_MS = 140.0
LEAD_WALL_UNDER_T_MS = 10.0
LEAD_MIN_MS = 125.0
DELTA_SEED_MS = 34.0                   # frame time -> key time (live v17 median 34 ms, p5/p95 28/57)
# v18a (latency floor): the band learner took the middle of (hi - T, hi], and for a hit hi is the lead the key was
# aimed at, so it tracked the aim (x - T/2) instead of the latency: it drifted by (slack - delay - T/2)/2 per
# landing (down at level 1 in the simulator, to the 60 ms floor; up at L4-L5 live, to 120-200 ms). The latency is
# now the posterior mean of a censored model: a key with lead x lands on time when L_key is in (x - T, x], late
# when L_key > x, early when L_key <= x - T, with L_key logistic around L (scale 12 ms) and a normal prior around
# the seed (sd 25 ms). Replayed on the live landings (bot grades, TS arrival fixed): v17 p10/50/90 82/102/122 ms,
# v15 72/81/96 (true-grade replay 83/100/113 and 73/82/96); insensitive to the prior mean (80-130).
BAYES_SCALE_MS = 12.0
BAYES_PRIOR_SD_MS = 25.0
BAYES_N = 40
BAYES_LAT_MAX_MS = 220.0
# batch-2 live check: below 80 ms of latency 10-20 % of live turns land late: the learned value (and the prior mean)
# never go below 85 ms; the prior mean (seed, saved value) is capped at 110 (rounds started at 180-200 ms saved)
BAYES_LAT_MIN_MS = 85.0
LEAD_OVER_LAT_MS = 45.0               # the open aim is at least the learned latency plus this
LEAD_MIN_OVER_LAT_MS = 15.0
# ---- v18.1 timing follow-ups. Class switches off here
# (the unit tests of the earlier learners construct FlowTiming directly); the Snake controller turns them on per
# instance (Controller.FLOW_*_V18B).
# T1 (TICK_LEARN_V18B): tick samples from every observed move, not only straight one-cell moves (the filter threw
#     away half the samples: steady tick error |e|>15 ms 24.5 % -> 12.8 % with WINDOW 15 on the v18 frames); the
#     phase reset on a stall stays (TICK_STRAIGHT_V18). WINDOW_V18B samples.
# T2 (TICK_SEED_V18B): no tick saved while a lightning effect is active (flow_timing.json held L2 = 124.9 ms, the
#     lightning tick; L2 runs at ~180), the level change marks a tick event (set_board cleared _obs_times first, so
#     _tick_event_t was always None), and a saved seed is sanitised on load: within SEED_TOL_FAR of the level's
#     nominal tick it is clamped to +-SEED_TOL, farther away it is replaced by the nominal tick.
WINDOW_V18B = 15
LEVEL_NOMINAL_TICK_MS = {1: 190.0, 2: 180.0, 3: 170.0, 4: 160.0, 5: 150.0}
SEED_TOL = 0.10
SEED_TOL_FAR = 0.25
# T3 (BAYES_V18B): a likelihood scale that matches the real spread and room for a slow session (replay on the v18
# keys: within +-10 ms of the true latency in 19 of 22 rounds); a timed key never has less lead than L + 15 ms (194813
# sent 19 keys below its own L under the 0.95 T cap).
BAYES_SCALE_V18B_MS = 25.0
BAYES_LAT_MAX_V18B_MS = 300.0
# S7 (START_SEED_V18B, routing.md M3, live 195618: the level-start tick read 202 -> 145 -> 184 -> 202 ms in the first
#     second, the horizon flipped 1-2-3-1 and the first turn was re-timed cell by cell from (7,6) to (12,6)): after a
#     level / round start the first START_SKIP move intervals (the start transient) are no tick samples, and the
#     (sanitised) seed tick stays until START_MIN_SAMPLES samples agree.
START_SKIP = 2
START_MIN_SAMPLES = 3
# T4 (LEAD_FIXED_V18B): the open aim is 180 ms (at most T + 40 under the lightning) and only a slow pipeline
#     (L + 45 > 180) lengthens it; v18 aimed at max(157, L + 45).
LEAD_OPEN_V18B_MS = 180.0


def sanitise_seed_tick(level, tick):
    """v18.1 (T2): the saved tick seed of ``level`` brought into its plausible range (None: no usable seed)."""
    if not isinstance(tick, (int, float)) or not (MIN_TICK_MS <= tick <= MAX_TICK_MS):
        return None
    nom = LEVEL_NOMINAL_TICK_MS.get(level)
    if nom is None:
        return float(tick)
    if abs(tick / nom - 1.0) > SEED_TOL_FAR:
        return float(nom)
    return float(max(nom * (1.0 - SEED_TOL), min(nom * (1.0 + SEED_TOL), tick)))


def default_store_path() -> Optional[Path]:
    if os.environ.get("ARENA_FLOW_TIMING_STORE", "1").strip().lower() in ("0", "off", "no", "false"):
        return None
    p = os.environ.get("ARENA_FLOW_TIMING_FILE")
    if p:
        return Path(p).expanduser()
    settings = os.environ.get("ARENA_BOT_SETTINGS")     # keep it next to a relocated settings file
    if settings:
        return Path(settings).expanduser().parent / "flow_timing.json"
    from .platform.paths import settings_dir
    return settings_dir() / "flow_timing.json"


class FlowTimingStore:
    """Learned tick/latency per board key (``"21x14:L1"``), one small JSON file. Never raises."""

    def __init__(self, path: Optional[Path]):
        self.path = Path(path) if path else None
        self.errors = 0

    def load(self, key: str) -> dict:
        if self.path is None:
            return {}
        try:
            data = json.loads(self.path.read_text())
            row = data.get("boards", {}).get(key) or {}
            return row if isinstance(row, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception:
            self.errors += 1
            return {}

    def save(self, key: str, row: dict) -> bool:
        if self.path is None:
            return False
        try:
            try:
                data = json.loads(self.path.read_text())
                if not isinstance(data, dict):
                    data = {}
            except Exception:
                data = {}
            data.setdefault("format", "flow-timing-1")
            data.setdefault("boards", {})[key] = row
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
            os.replace(tmp, self.path)
            return True
        except Exception:
            self.errors += 1
            return False


class FlowTiming(InputTiming):
    """Drop-in for ``InputTiming`` in the Snake controller (same contract, plus lead and chain)."""
    LEVEL_RESEED = True     # v8: a new level re-seeds the tick (stored row of the level, else LEVEL_SEED_TICK_MS)

    WINDOW = 9
    SAVE_INTERVAL_S = 3.0
    # Adaptive late aim. Off: aiming late in the window biases the latency learner upward (a hit only says
    # the latency lies in a one-tick window around where the key was aimed), which made it worse in the
    # live-calibrated simulator. Kept for experiments.
    AIM_V4 = False
    # Two more aim experiments, off: both lowered the score in the live-calibrated simulator (whose latency
    # model does not yet reproduce the live late rate, so they deserve a live A/B).
    ABS_SLACK = True        # v10: aim at least the level-1 slack (ms) when the tick is faster (L3+: 164-169 ms)
    OPEN_AIM = True         # v7: open turns aim at OPEN_TARGET instead of the middle of the tick
    SAFE_MARGIN = False     # a key with less than SAFE_MARGIN_FRAC of a tick of slack is planned a cell later
    PHASE_WAIT = False      # with the tick phase unknown, hold a non-urgent turn until the next cell change
    CHAIN_ADAPT = True      # v4: stop chaining turns once most chained turns land late (live v3: 61 % late)
    CHAIN_MIN_SAMPLES = 5
    CHAIN_MAX_LATE = 0.4
    # v13: a tick sample is the difference of two snapshot arrivals, and each arrival is corrected for the glide
    # with the tick estimate T. With T taken at each sample's own time, a change of T feeds back into the next
    # sample with the opposite sign: after a level reseed the estimate flipped between ~123 and ~201 ms every cell
    # while the real tick was a steady ~160 ms (live v12 085815, L4, the 596k round; 15 of 31 L4 updates jumped by
    # more than 40 ms). Recompute both arrivals with the current T before taking the difference.
    TICK_SAME_T = True
    # v16: live v12-v15: turns within 2 moves after a helmet wrap landed off the plan 60 % of the time (43 % early,
    # n=51) against 6-9 % otherwise. The game draws the head on the far edge without a tween, so the progress of that
    # first cell reads 0.0 instead of about -0.4, and the snapshot arrival came out ~0.4 tick too early: keys were
    # planned a cell too far and landed "early". The first cell after an edge jump is timed by the tick clock only.
    WRAP_TICK_CLOCK = True
    LAT_CLAMP_V18 = True        # A4: latency clamped to [60, 110] ms (learned, seeded and loaded), early landing -0.25 T
    TS_ARRIVAL_V18 = True       # A3: turn_seen arrival = now - 1.25 pg T; samples far above the current latency dropped
    CHAIN_ADAPT_V18 = True      # A6: CHAIN_ADAPT needs 8 samples within the last 60 s
    CHAIN_GAP_V18 = True
    FORECAST_TAIL_SOLID_V18 = True  # E1: forecasts treat the cell the tail leaves as fatal (live v17 153756, 154006)        # A8: the chained key may follow the first one on the next frame (no 100 ms gap)
    LAT_PRECAUSED_V18 = True    # v18: no latency sample / grade from a landing caused by an earlier key
    # v18a switches. Off on the class (the unit tests of the earlier aims and learners construct FlowTiming
    # directly); the Snake controller turns them on per instance (Controller.FLOW_*_V18A, default on).
    LAT_BAYES_V18 = False       # v18a: censored latency model on the graded landings (see BAYES_*)
    LEAD_AIM_V18 = False        # v18a (A5): aim on the lead (LEAD_*), not on the slack against the latency
    LAT_FIRST_KEY_V18 = False   # v18a (A4): learn only from the first key of a turn (no resend, no chained key)
    LAND_PATH_V18 = False       # v18a (A6): grade only landings whose turn cell is on the head path
    TICK_STRAIGHT_V18 = False   # v18a (A7): tick samples from straight one-cell moves only; phase reset on a stall
    TICK_GUARD_V18 = False      # v18a (A7): no tick jump without a speed/level event (see _add_tick)
    TICK_LEARN_V18B = False     # v18.1 T1: tick samples from every move, WINDOW_V18B samples
    TICK_SEED_V18B = False      # v18.1 T2: no lightning tick saved, level change = tick event, seeds sanitised
    BAYES_V18B = False          # v18.1 T3: Bayes scale 25 ms, cap 300 ms, lead_min >= L + 15
    LEAD_FIXED_V18B = False     # v18.1 T4: open aim a fixed 180 ms lead
    START_SEED_V18B = False     # v18.1 follow-up 7: level start keeps the seed tick (START_SKIP, START_MIN_SAMPLES)
    JUMP_V18 = False            # v18a (C2 consumer): a ``state.jumped`` frame re-anchors the phase and is not graded
    # v16: the visual acknowledgement of a key is given up after the latency plus the cells it was planned ahead
    # plus 1.5 ticks (at least 0.3 s); v15 waited 3 ticks past the current horizon, about 1 s at the lightning tick
    # (live v14 120203: the snake ran into the wall while the controller waited). See Controller.FLOW_NO_REVERSE.
    ACK_TIMEOUT_V16 = True
    # v16d: game stalls (live v15 123213, L5: 64.4, 182.0, 258.4, 283.5, 324.4, 449.2 s). Frames keep arriving while
    # the head and its progress stay still for more than STALL_TICKS ticks, or no frame arrives for that long and
    # the head then moved fewer cells than the tick clock says (a capture gap alone moves it the full count). After 283.5 the tick estimate went 144 -> 131 -> 161 ms and the next two turns landed
    # late. While a stall is on and until the phase is re-anchored the timing is unreliable (``unreliable``):
    # - tick, latency and landing samples within STALL_GUARD_TICKS ticks before the stall (dropped again) and after
    #   it are not learned and not counted as early or late;
    # - after the resume the phase is re-anchored on the first STALL_REANCHOR observed moves;
    # - a key in flight during a stall may act 1-2 cells late: its landing is not graded and its acknowledgement
    #   wait is 2 ticks longer.
    STALL_V16D = True
    STALL_TICKS = 1.6
    STALL_GUARD_TICKS = 2.0
    STALL_REANCHOR = 2

    def __init__(self, initial_delay_ms: float = 0, *, seed_tick_ms: float = SEED_TICK_MS,
                 seed_latency_ms: float = SEED_LATENCY_MS, store: Optional[FlowTimingStore] = None,
                 use_store: bool = True, max_horizon: int = 8, clock=time.monotonic):
        self.seed_tick_ms = float(seed_tick_ms)
        self.seed_latency_ms = float(seed_latency_ms)
        if store is None and use_store:
            store = FlowTimingStore(default_store_path())
        self.store = store
        self.clock = clock
        self.level = 1
        self.board_key: Optional[str] = None
        super().__init__(initial_delay_ms, max_horizon=max_horizon)

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        super().reset()
        self._arr_samples: deque[float] = deque(maxlen=WINDOW_V18B if self.TICK_LEARN_V18B else self.WINDOW)
        self._lat_lo: deque[float] = deque(maxlen=12)
        self._lat_hi: deque[float] = deque(maxlen=12)
        self._latency: Optional[float] = None
        self._tick: Optional[float] = None
        self._arrival: Optional[float] = None       # arrival time of the snapshot holding the visible head
        self._prev_arrival: Optional[float] = None
        self._last_mv: Optional[Direction] = None
        self._obs_times: deque[float] = deque(maxlen=16)
        self._planned: Optional[Cell] = None
        self._planned_k: Optional[int] = None
        self._chain: Optional[tuple[Direction, float]] = None
        self._chained_planned: Optional[Cell] = None
        self.last_slack_ms: Optional[float] = None
        self.last_horizon: int = 0
        self.landings: list[dict] = []              # recent turns (recorder drains ``new_landings``)
        self.new_landings: list[dict] = []
        self.tick_changes = 0
        self.lost_turns = 0
        self.chains = 0
        self.hits = self.early = self.late = 0
        self.chain_hits = self.chain_late = 0
        self._landing_chained = False
        self.aim = AIM_TARGET
        self._dirty = False
        self._last_save = -1e9
        self._seeded_from: Optional[str] = None
        self.level_changes = 0
        self.level_samples = 0                      # v13: tick samples since the round or level started
        self._start_moves = 0                       # v18.1 S7: move intervals since the round or level started
        self._bayes: deque = deque(maxlen=BAYES_N)  # v18a: (lead ms, result, tick ms) of graded first keys
        self._lat_bayes: Optional[float] = None
        self._delta_ms = DELTA_SEED_MS
        self._key_x: Optional[float] = None
        self._key_first = True
        self._last_key = None
        self._prev_turned = False
        self.last_lead_ms: Optional[float] = None
        self._stall_reset()

    def _stall_reset(self) -> None:
        self.stall_active = False
        self._stall_t0 = None
        self._stall_end = -1e9
        self._reanchor = 0
        self._last_move_t = None
        self._last_obs_t = None
        self._last_pg = None
        self._last_head = None
        self._sample_log: deque = deque(maxlen=64)   # (time, kind, payload) of learned samples, for the purge
        self.stalls = getattr(self, "stalls", 0)
        self.stall_purged = getattr(self, "stall_purged", 0)
        self._obs_now = None

    def unreliable(self, now: Optional[float] = None) -> bool:
        """v16d: a stall is on, or the phase has not been re-anchored since one."""
        return bool(self.STALL_V16D and (self.stall_active or self._reanchor > 0))

    def _stall_guard(self) -> bool:
        """Samples observed now are not learned (stall on, or within the guard after it)."""
        if not self.STALL_V16D:
            return False
        now = self._obs_now
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        if getattr(self, "_jump_frame", False):
            return True
        return (self.stall_active or getattr(self, "_guard_move", False)
                or (now is not None and now <= self._stall_end + self.STALL_GUARD_TICKS * T))

    def _stall_begin(self, t0: float, now: float) -> None:
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        self.stall_active = True
        self._stall_t0 = t0
        self.stalls += 1
        if self.TICK_STRAIGHT_V18:
            # v18a (A7): the game stopped; the old phase says nothing about when it moves again (live v17: 8 of ~50
            # keys around stalls landed early). The first move after the stall gives the phase again.
            self._arrival = self._prev_arrival = None
            self._arrival_parts = None
        if self._pending_dir is not None:
            self._planned = self._planned_k = None      # the key may act 1-2 cells late: its landing is not graded
        cut = t0 - self.STALL_GUARD_TICKS * T
        keep = deque(maxlen=self._sample_log.maxlen)
        for row in self._sample_log:
            if row[0] < cut:
                keep.append(row)
                continue
            self.stall_purged += 1
            kind, val = row[1], row[2]
            if kind == "tick":
                try:
                    self._arr_samples.remove(val)
                except ValueError:
                    pass
            elif kind == "lat":
                for dq, v in ((self._lat_hi, val[0]), (self._lat_lo, val[1])):
                    try:
                        dq.remove(v)
                    except ValueError:
                        pass
            elif kind == "land":
                res, r = val
                if res == "hit":
                    self.hits = max(0, self.hits - 1)
                elif res == "early":
                    self.early = max(0, self.early - 1)
                    self.aim = max(AIM_MIN, min(AIM_MAX, self.aim + AIM_EARLY_STEP))
                elif res == "late":
                    self.late = max(0, self.late - 1)
                    self.aim = max(AIM_MIN, min(AIM_MAX, self.aim - AIM_LATE_STEP))
                r["result"] = "stall"
        self._sample_log = keep
        if len(self._arr_samples) >= 2:
            self._tick = statistics.median(self._arr_samples)
        if self._lat_hi:
            self._update_latency()

    def _stall_end_at(self, now: float) -> None:
        self.stall_active = False
        self._stall_end = now
        self._reanchor = self.STALL_REANCHOR

    def _stall_observe(self, state: GameState, now: float, progress: Optional[float]) -> None:
        """Stall detection, called at the start of ``observe``. It keeps its own head and clock memory across
        ``reset_tracking`` (a fresh controller after a stop keeps the learner, and a stall often causes the stop)."""
        self._obs_now = now
        self._guard_move = False
        if not self.STALL_V16D:
            return
        head = state.snake[0]
        last = self._last_head
        moved = last is not None and head != last
        steps = 0
        if moved:
            dx, dy = abs(head[0] - last[0]), abs(head[1] - last[1])
            dx, dy = min(dx, state.width - dx), min(dy, state.height - dy)
            steps = max(1, dx + dy)
        self._last_head = head
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        lim = self.STALL_TICKS * T
        frozen = self.frozen(now)
        last_obs = self._last_obs_t
        if moved:
            gap = now - last_obs if last_obs is not None else 0.0
            if (not self.stall_active and not frozen and last_obs is not None and gap > lim
                    and self._last_move_t is not None and steps < (now - self._last_move_t) / T - 0.75):
                # no frame for a while and the head moved fewer cells than the clock says: the game stalled
                # (a capture gap alone moves the head the full count)
                self._stall_begin(last_obs, now)
            if self.stall_active:
                self._stall_end_at(now)
            elif self._reanchor > 0:
                self._reanchor -= 1
                self._guard_move = True                     # the re-anchoring moves give no samples either
            self._last_move_t = now
        elif not frozen and not self.stall_active and self._last_move_t is not None:
            still = progress is None or self._last_pg is None or abs(progress - self._last_pg) < 0.05
            if still and now - self._last_move_t > lim:
                self._stall_begin(self._last_move_t, now)
        if frozen:
            self._last_move_t = now
        self._last_obs_t = now
        self._last_pg = progress

    def reset_tracking(self) -> None:
        super().reset_tracking()
        # the stall memory (head, clocks, sample log, guard) survives: see _stall_observe
        self._arrival = self._prev_arrival = None
        self._last_mv = None
        self._chain = None
        self._planned = self._planned_k = None

    def set_board(self, width: int, height: int, level: Optional[int] = None, now: Optional[float] = None) -> None:
        """Select the stored calibration for this board size/level (seeds tick and latency once)."""
        old_level = self.level
        if level is not None:
            self.level = int(level)
        key = f"{int(width)}x{int(height)}:L{self.level}"
        if key == self.board_key:
            return
        self.flush()
        new_level = self.board_key is not None and self.level > old_level
        self.board_key = key
        row = self.store.load(key) if self.store is not None else {}
        tick, lat = row.get("tick_ms"), row.get("latency_ms")
        if new_level and self.LEVEL_RESEED:
            # The next level runs at its own speed: drop the tick learned on the previous level (the latency is
            # the input pipeline and stays) and start from this level's stored row, else its default seed.
            self._tick = None
            self._arr_samples.clear()
            self._obs_times.clear()
            # v18.1 T2: the event time is this frame (``now``), else the last observation (read before the clear)
            ev_t = now if now is not None else (self._obs_times[-1] if self._obs_times else None)
            self._arrival = self._prev_arrival = None
            self._chain = None
            self._planned = self._planned_k = None
            if self.level in LEVEL_SEED_TICK_MS:
                self.seed_tick_ms = float(LEVEL_SEED_TICK_MS[self.level])
            if self.TICK_SEED_V18B:
                self._tick_event_t = ev_t
                if self.level in LEVEL_NOMINAL_TICK_MS and self.level not in LEVEL_SEED_TICK_MS:
                    self.seed_tick_ms = LEVEL_NOMINAL_TICK_MS[self.level]
            else:
                self._tick_event_t = self._obs_times[-1] if self._obs_times else None
            self.level_changes += 1
            self.level_samples = 0
            self._start_moves = 0
        if self.TICK_SEED_V18B:
            tick = sanitise_seed_tick(self.level, tick)
        if isinstance(tick, (int, float)) and MIN_TICK_MS <= tick <= MAX_TICK_MS:
            self.seed_tick_ms = float(tick)
        if isinstance(lat, (int, float)) and 0 <= lat <= 400:
            self.seed_latency_ms = float(lat)
        self._seeded_from = key if row else None

    # ------------------------------------------------------------ estimates
    @property
    def tick_ms(self) -> Optional[float]:
        if self._tick is not None:
            return self._tick
        return self.seed_tick_ms

    @property
    def latency_ms(self) -> float:
        if self.LAT_BAYES_V18 and getattr(self, "_lat_bayes", None) is not None:
            return self._lat_bayes
        v = self._latency if self._latency is not None else self.seed_latency_ms
        if self.LAT_CLAMP_V18:
            v = max(LAT_MIN_MS, min(LAT_MAX_MS, v))
        return v

    @property
    def delay_ms(self) -> float:
        """Key-to-snapshot latency (the v1 key-to-visible median is ``visible_delay_ms``)."""
        return self.latency_ms

    @property
    def visible_delay_ms(self) -> float:
        return super().delay_ms

    @property
    def frame_ms(self) -> float:
        t = list(self._obs_times)
        if len(t) < 3:
            return 60.0
        return max(10.0, min(200.0, statistics.median(b - a for a, b in zip(t, t[1:])) * 1000.0))

    @property
    def phase_known(self) -> bool:
        return self._arrival is not None

    # ------------------------------------------------------------- observing
    def observe(self, state: GameState, now: float, progress: Optional[float] = None) -> None:
        if not state.snake:
            return
        self._effects_tick(now)
        self._obs_times.append(now)
        self._jump_frame = bool(self.JUMP_V18 and getattr(state, "jumped", False))
        if self._jump_frame:
            # v18a: a fast-forward after a freeze: the old phase is void, this move gives no tick sample and the
            # landing seen on it is not graded
            self._arrival = self._prev_arrival = None
            self._arrival_parts = None
            self._planned = self._planned_k = None
            self.jump_frames = getattr(self, "jump_frames", 0) + 1
        prev = self._last_state
        moved = prev is not None and prev.snake and state.snake[0] != prev.snake[0]
        pend = (self._pending_dir, self._pending_time, self._pending_head)
        heading = _heading(state)
        arrival = None
        mv_dir = None
        self._stall_observe(state, now, progress)
        wrapped = moved and self.WRAP_TICK_CLOCK and _wrap_step(prev, state) is not None
        if moved:
            steps = _steps_between(prev, state)
            T = self.tick_ms or self.seed_tick_ms
            mv_dir = _step_direction(state, prev.snake[0], state.snake[0]) if steps == 1 else None
            if wrapped:
                steps, mv_dir = 1, _wrap_step(prev, state)
            # Turned = the head really moved along a new axis (the head sprite turns earlier, when the
            # snapshot arrives, so the drawn heading alone cannot tell).
            turned = mv_dir is not None and self._last_mv is not None and mv_dir != self._last_mv
            self._last_mv = mv_dir
            glide = GLIDE_TURN if turned else GLIDE_STRAIGHT
            speed = 1.25 if turned else 1.0
            # arrival = base - coef * T: the parts that do not depend on the tick estimate
            parts = getattr(self, "_arrival_parts", None)
            if wrapped and self._arrival is not None:
                # v16: the head drawn right after an edge jump is not tweened (progress reads 0.0 for the whole
                # cell), so its progress says nothing about the snapshot time: the tick clock places it one tick
                # after the previous arrival, and it gives no tick sample
                if parts is not None and parts[0] == self._arrival:
                    base, coef = parts[1], parts[2] - 1.0
                else:
                    base, coef = self._arrival, -1.0
                self.wrap_clock = getattr(self, "wrap_clock", 0) + 1
            elif progress is not None and -0.55 <= progress <= 0.55 and not wrapped:
                base, coef = now, (progress + 0.5) * speed + glide
            else:
                base, coef = now - 0.5 * self.frame_ms / 1000.0, glide
            arrival = base - coef * T / 1000.0
            straight_ok = (not self.TICK_STRAIGHT_V18 or self.TICK_LEARN_V18B
                           or (steps == 1 and mv_dir is not None and not turned and not self._prev_turned))
            self._prev_turned = bool(turned or mv_dir is None or wrapped)
            if (self._arrival is not None and steps >= 1 and not wrapped and not self._stall_guard()
                    and straight_ok):
                prev_arrival = self._arrival
                if self.TICK_SAME_T and parts is not None and parts[0] == self._arrival:
                    prev_arrival = parts[1] - parts[2] * T / 1000.0     # the previous arrival with today's T
                per = (arrival - prev_arrival) * 1000.0 / steps
                if MIN_TICK_MS <= per <= MAX_TICK_MS:
                    self._add_tick(per)
            self._prev_arrival, self._arrival = self._arrival, arrival
            self._arrival_parts = (arrival, base, coef)
        # Chain: both turns may become visible in one frame (dropped frames).
        ch = self._chain
        super().observe(state, now)
        seen = (not moved and getattr(state, "turn_seen", False) and prev is not None and prev.snake
                and state.snake[0] == prev.snake[0])
        if moved and pend[0] is not None and self._pending_dir is None:
            self._landed(prev, state, pend, arrival, mv_dir)
            if ch is not None:
                self._promote_chain(state, ch)
        elif seen and pend[0] is not None and self._pending_dir is None:
            # v17: the turn seen in the corner cell itself (iqos_flow.TURN_SEEN_V17): the turn cell is the head cell,
            # and the head left its centre ``progress`` cells ago
            T = self.tick_ms or self.seed_tick_ms
            pg = progress if progress is not None and 0.0 <= progress <= 0.8 else 0.25
            coef = TS_PG_COEF if self.TS_ARRIVAL_V18 else 1.0
            self._landed_at(prev, state, pend, now - coef * pg * T / 1000.0)
            if ch is not None:
                self._promote_chain(state, ch)
        elif (moved and pend[0] is not None and ch is not None and heading == ch[0]
              and state.snake[0] != pend[2] and self._both_turns_seen(prev, state, pend[2], ch[0])):
            self.clear_pending()
            self.acknowledged += 1
            self._chain = None
            self._record_landing(pend[0], pend[1], None, None, arrival, note="chain_both")
        self._maybe_save()

    @staticmethod
    def _both_turns_seen(prev: GameState, state: GameState, head0, d2: Direction) -> bool:
        """Both chained turns are visible: the heading is the chained key's direction.

        An S chain (the chained key equals the heading drawn before the first turn) shows that heading before
        either turn lands; there both turns are visible only once the head has left the straight line it was
        on when the first key was sent."""
        if prev is None or _heading(prev) != d2:
            return True
        c = head0
        for _ in range(state.width + state.height):
            c = state.neighbor(c, d2)
            if c is None:
                break
            if c == state.snake[0]:
                return False
        return True

    def _add_tick(self, per: float) -> None:
        if self.START_SEED_V18B:
            self._start_moves = getattr(self, "_start_moves", 0) + 1
            if self._start_moves <= START_SKIP:
                return                      # v18.1 S7: the start transient is not a tick sample
        if self.STALL_V16D and self._obs_now is not None:
            self._sample_log.append((self._obs_now, "tick", per))
        cur = self._tick
        self.level_samples = getattr(self, "level_samples", 0) + 1
        self._arr_samples.append(per)
        run = 3
        if self.TICK_GUARD_V18:
            ev = getattr(self, "_tick_event_t", None)
            now = self._obs_now
            if not (ev is not None and now is not None and 0.0 <= now - ev <= TICK_EVENT_S):
                run = TICK_CHANGE_RUN
        if cur is not None and len(self._arr_samples) >= run:
            last = list(self._arr_samples)[-run:]
            if all(x > 1.2 * cur for x in last) or all(x < cur / 1.2 for x in last):
                self._arr_samples.clear()
                self._arr_samples.extend(last)
                self.tick_changes += 1
                self._tick_change_at, self._tick_before = self._obs_now, cur
        need = 2
        if self.START_SEED_V18B and getattr(self, "level_samples", 0) < 2 * START_MIN_SAMPLES:
            need = START_MIN_SAMPLES        # v18.1 S7: the seed stays until three samples agree
        if len(self._arr_samples) >= need:
            self._tick = statistics.median(self._arr_samples)
            if self.TICK_GUARD_V18:
                self._tick = max(TICK_MIN_MS, min(TICK_MAX_MS, self._tick))
        self._dirty = True

    def _landed_at(self, prev: GameState, state: GameState, pend, arrival: float) -> None:
        """v17: a landing seen in the turn cell itself (turn_seen): grade it and learn the latency."""
        d, t_sent, head0 = pend
        T = self.tick_ms or self.seed_tick_ms
        hi = (arrival - t_sent) * 1000.0
        lo = hi - T
        guard = self._stall_guard()
        if self.LAT_PRECAUSED_V18 and hi < PRECAUSED_HI_MS:
            # v18: the turn was already under way when the key went out (a key repeated for a stale heading):
            # it says nothing about the latency and is not a landing of this key (live v17: 161 bogus "early")
            self.precaused = getattr(self, "precaused", 0) + 1
            self._planned = self._planned_k = None
            guard = True
        # a fixed reference (the clamp ceiling): against the current estimate the cut ratchets the latency down
        ts_late_mark = self.TS_ARRIVAL_V18 and hi > max(self.latency_ms, LAT_MAX_MS) + T / 2.0
        if ts_late_mark:
            # v18 (A3): the first turn_seen frame came a frame late (12 % of live TS landings): no latency sample
            self.ts_late_marks = getattr(self, "ts_late_marks", 0) + 1
        if -50.0 <= hi <= 600.0 and not guard and not ts_late_mark:
            self._lat_hi.append(max(0.0, hi))
            self._lat_lo.append(lo)
            if self.STALL_V16D and self._obs_now is not None:
                self._sample_log.append((self._obs_now, "lat", (max(0.0, hi), lo)))
            self._update_latency()
        if guard:
            self._planned = self._planned_k = None
        self.turn_seen_landings = getattr(self, "turn_seen_landings", 0) + 1
        self._record_landing(d, t_sent, state.snake[0], head0, arrival, prev=prev)

    def _landed(self, prev: GameState, state: GameState, pend, arrival: float, mv_dir=None) -> None:
        d, t_sent, head0 = pend
        T = self.tick_ms or self.seed_tick_ms
        if mv_dir is not None and mv_dir != d:
            # The head sprite already shows the new direction while the head is still gliding into
            # the turn cell: the turn snapshot arrived one tick after this cell's snapshot.
            turn_cell = state.snake[0]
            arrival = arrival + T / 1000.0
        else:
            turn_cell = state.neighbor(state.snake[0], d.opposite)
            if (self.LAND_PATH_V18 and turn_cell is not None and len(state.snake) > 1
                    and state.snake[1] != turn_cell):
                turn_cell = None                        # v18a (A6): the body does not show a turn there
                self.path_mismatch = getattr(self, "path_mismatch", 0) + 1
        hi = (arrival - t_sent) * 1000.0
        lo = hi - T
        guard = self._stall_guard()
        if self.LAT_PRECAUSED_V18 and hi < PRECAUSED_HI_MS:
            # v18: the turn was already under way when the key went out (a key repeated for a stale heading):
            # it says nothing about the latency and is not a landing of this key (live v17: 161 bogus "early")
            self.precaused = getattr(self, "precaused", 0) + 1
            self._planned = self._planned_k = None
            guard = True
        if -50.0 <= hi <= 600.0 and not guard:
            self._lat_hi.append(max(0.0, hi))
            self._lat_lo.append(lo)
            if self.STALL_V16D and self._obs_now is not None:
                self._sample_log.append((self._obs_now, "lat", (max(0.0, hi), lo)))
            self._update_latency()
        if guard:
            self._planned = self._planned_k = None      # not graded: the stall moved the landing
        self._record_landing(d, t_sent, turn_cell, head0, arrival, prev=prev)

    def _record_landing(self, d, t_sent, turn_cell, head0, arrival, prev=None, note=""):
        planned = self._planned
        res = "unknown"
        if planned is not None and turn_cell is not None:
            if turn_cell == planned:
                res = "hit"
                self.hits += 1
            elif prev is not None and head0 is not None:
                k_act = _cells_along(prev, head0, _heading(prev), turn_cell)
                k_plan = self._planned_k
                if k_act is not None and k_plan is not None:
                    res = "early" if k_act < k_plan else "late"
                elif self.LAND_PATH_V18 and k_act is None:
                    # v18a (A6): the turn cell is not on the head's line: not a landing of this key (live v17: 54
                    # cell-mismatch grades, one of them locked chains out for 400 s)
                    res = "mismatch"
                    self.path_mismatch = getattr(self, "path_mismatch", 0) + 1
                else:
                    res = "late"
                if res == "early":
                    self.early += 1
                elif res == "late":
                    self.late += 1
        if not self._landing_chained and res in ("late", "early"):
            step = AIM_LATE_STEP if res == "late" else -AIM_EARLY_STEP
            self.aim = max(AIM_MIN, min(AIM_MAX, self.aim + step))
            if res == "early" and self.LAT_CLAMP_V18 and not self.LAT_BAYES_V18:
                # v18 (A4): a real early landing means the latency is overestimated: step it down
                T = self.tick_ms or self.seed_tick_ms
                self._latency = max(LAT_MIN_MS, self.latency_ms - 0.25 * T)
        if self._landing_chained and res in ("hit", "late", "early"):
            if res == "hit":
                self.chain_hits += 1
            else:
                self.chain_late += 1
            if self.CHAIN_ADAPT_V18:
                now = self._obs_times[-1] if self._obs_times else 0.0
                cr = self.__dict__.setdefault("_chain_res", [])
                cr.append((now, res != "hit"))
        if (self.LAT_BAYES_V18 and res in ("hit", "early", "late") and not self._landing_chained
                and self._key_x is not None and (self._key_first or not self.LAT_FIRST_KEY_V18)):
            self._bayes.append((self._key_x, res, float(self.tick_ms or self.seed_tick_ms)))
            self._bayes_update()
        self._key_x = None
        self._last_key = None
        self._landing_chained = False
        row = {"dir": d.value if hasattr(d, "value") else str(d),
               "planned": list(planned) if planned else None,
               "actual": list(turn_cell) if turn_cell else None, "result": res,
               "latency_hi_ms": round((arrival - t_sent) * 1000.0, 1),
               "latency_ms": round(self.latency_ms, 1), "tick_ms": round(self.tick_ms or 0.0, 1)}
        if note:
            row["note"] = note
        self.landings.append(row)
        if self.STALL_V16D and self._obs_now is not None and res in ("hit", "early", "late"):
            self._sample_log.append((self._obs_now, "land", (res, row)))
        del self.landings[:-40]
        self.new_landings.append(row)
        self._planned = self._planned_k = None

    def _update_latency(self) -> None:
        lo, hi = sorted(self._lat_lo), sorted(self._lat_hi)
        if len(lo) >= 4:
            lo_b, hi_b = lo[-2], hi[1]           # trim one outlier on each side
        else:
            lo_b, hi_b = lo[-1], hi[0]
        if lo_b <= hi_b:
            est = 0.5 * (max(0.0, lo_b) + hi_b)
        else:
            est = max(0.0, statistics.median(hi) - 0.5 * (self.tick_ms or self.seed_tick_ms))
        est = min(400.0, est)
        self._latency = est if self._latency is None or len(hi) <= 2 else 0.5 * self._latency + 0.5 * est
        if self.LAT_CLAMP_V18:
            self._latency = max(LAT_MIN_MS, min(LAT_MAX_MS, self._latency))
        self._dirty = True

    def _bayes_update(self) -> None:
        """v18a: posterior mean of the latency under the censored landing model (see BAYES_*)."""
        import numpy as np
        mu = max(BAYES_LAT_MIN_MS, min(LAT_MAX_MS, self.seed_latency_ms))
        scale = BAYES_SCALE_V18B_MS if self.BAYES_V18B else BAYES_SCALE_MS
        cap = BAYES_LAT_MAX_V18B_MS if self.BAYES_V18B else BAYES_LAT_MAX_MS
        grid = np.arange(40.0, cap + 41.0, 2.0)
        lp = -0.5 * ((grid - mu) / BAYES_PRIOR_SD_MS) ** 2
        if self._bayes:
            x = np.array([r[0] for r in self._bayes])[:, None]
            tk = np.array([r[2] for r in self._bayes])[:, None]
            code = np.array([{"hit": 0, "late": 1, "early": 2}[r[1]] for r in self._bayes])[:, None]
            f1 = 1.0 / (1.0 + np.exp(-np.clip((x - grid) / scale, -40, 40)))
            f0 = 1.0 / (1.0 + np.exp(-np.clip((x - tk - grid) / scale, -40, 40)))
            p = np.where(code == 0, f1 - f0, np.where(code == 1, 1.0 - f1, f0))
            lp = lp + np.log(np.maximum(p, 1e-3)).sum(axis=0)
        w = np.exp(lp - lp.max())
        est = float((w * grid).sum() / w.sum())
        self._lat_bayes = max(BAYES_LAT_MIN_MS, min(cap, est))
        self._dirty = True

    def _promote_chain(self, state: GameState, ch) -> None:
        d2, t2 = ch
        self._chain = None
        self._pending_dir, self._pending_time, self._pending_head = d2, t2, state.snake[0]
        self._planned = self._chained_planned or state.snake[0]
        self._planned_k = 0
        self._landing_chained = True
        self._chained_planned = None

    # ------------------------------------------------------------ item effects
    def expect_speed(self, factor: float, now: float, duration_s: float) -> None:
        """A speed item was taken: scale the tick at once (and back after ``duration_s``)."""
        if self._tick is None:
            self._tick = self.seed_tick_ms
        self._tick = max(MIN_TICK_MS, min(MAX_TICK_MS, self._tick / factor))
        self._tick_event_t = now
        self._arr_samples.clear()
        self._arr_samples.extend([self._tick] * 2)
        self._speed_revert = (now + duration_s, factor)

    def expect_freeze(self, now: float, duration_s: float) -> None:
        """A freeze item was taken: the snake stops; forget phase and pending keys until it moves again."""
        self._frozen_until = now + duration_s
        self.clear_pending()
        self._chain = None
        self._arrival = self._prev_arrival = None

    def end_freeze(self, now: float) -> None:
        """The snake moved: the freeze is over (phase unknown until the next cell change)."""
        self._frozen_until = -1.0
        self._arrival = self._prev_arrival = None

    def frozen(self, now: float) -> bool:
        return getattr(self, "_frozen_until", -1.0) > now

    def _effects_tick(self, now: float) -> None:
        rv = getattr(self, "_speed_revert", None)
        if rv is not None and now >= rv[0]:
            self._speed_revert = None
            self._tick_event_t = now
            if self._tick is not None:
                self._tick = max(MIN_TICK_MS, min(MAX_TICK_MS, self._tick * rv[1]))
                self._arr_samples.clear()
                self._arr_samples.extend([self._tick] * 2)

    def note_lost(self) -> None:
        """A turn that was never acknowledged (dropped or not delivered): forget it, keep learning."""
        self.lost_turns += 1
        self.clear_pending()
        self._chain = None
        self._planned = self._planned_k = None

    # --------------------------------------------------------------- lead
    def prepare(self, now: float) -> int:
        """Compute ``horizon``/``last_slack_ms`` for a key sent at ``now``."""
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        if (self.TICK_GUARD_V18 and self._obs_times and getattr(self, "_tick_change_at", None) == self._obs_times[-1]
                and getattr(self, "_tick_before", None)):
            T = self._tick_before / 1000.0          # v18a (A7): not on the frame the tick changed
        L = self.latency_ms / 1000.0
        self.last_lead_ms = None
        if self._arrival is None and self.TICK_STRAIGHT_V18 and self.stall_active:
            self.last_slack_ms = None
            self.last_horizon = 0               # v18a (A7): the game is stopped: a key acts on the next move
            return 0
        if self._arrival is None or T <= 0:
            self.last_slack_ms = None
            self.last_horizon = max(0, min(self.max_horizon, math.floor((L + GLIDE_STRAIGHT * T) / T)))
            return self.last_horizon
        a0 = self._arrival
        if self.LEAD_AIM_V18:
            # v18a (A5): the first snapshot the key reaches with at least the minimum lead
            dl = self._delta_ms / 1000.0
            xlo = self.lead_min_ms() / 1000.0
            j = max(1, math.ceil((now + dl + xlo - a0) / T - 1e-9))
            self.last_lead_ms = (a0 + j * T - now - dl) * 1000.0
            self.last_slack_ms = (a0 + j * T - (now + L)) * 1000.0
            self.last_horizon = max(0, min(self.max_horizon, j - 1))
            return self.last_horizon
        j = max(1, math.ceil((now + L - a0) / T - 1e-9))
        slack = a0 + j * T - (now + L)
        if self.AIM_V4:
            margin = max(LATE_MARGIN_MS, (self.aim - AIM_MARGIN_GAP) * T * 1000.0)
        elif self.SAFE_MARGIN:
            margin = max(LATE_MARGIN_MS, SAFE_MARGIN_FRAC * T * 1000.0)
        else:
            margin = LATE_MARGIN_MS
        if slack * 1000.0 < margin:
            j += 1
            slack += T
        self.last_slack_ms = slack * 1000.0
        self.last_horizon = max(0, min(self.max_horizon, j - 1))
        return self.last_horizon

    @property
    def horizon(self) -> int:
        return self.last_horizon

    def should_wait(self, now: float, wall_ahead: bool = False, early_fatal: bool = False) -> bool:
        """True if sending one frame later lands on the same cell nearer the middle of its window.

        ``wall_ahead``: going straight past the turn cell is fatal, so a late landing kills while an
        early one (one cell before the corner) usually does not: aim at 3/4 of the window instead of
        its middle (send earlier)."""
        s = self.last_slack_ms
        if self.LEAD_AIM_V18 and self.last_lead_ms is not None:
            T = self.tick_ms or self.seed_tick_ms
            x, dt = self.last_lead_ms, self.frame_ms
            target = self.lead_target_ms(wall_ahead, early_fatal)
            return x - dt >= self.lead_min_ms() and x > target + 0.5 * dt
        if s is None:
            # v4: the phase is unknown (new controller, after a freeze): the next cell change gives it
            return bool(self.PHASE_WAIT and not wall_ahead and self.last_horizon >= 1)
        T = self.tick_ms or self.seed_tick_ms
        dt = self.frame_ms
        if self.AIM_V4:
            adj = AIM_WALL_EXTRA if wall_ahead else (-AIM_EARLY_LESS if early_fatal else 0.0)
            target = max(0.4, min(0.95, self.aim + adj)) * T
            return s - dt >= LATE_MARGIN_MS and s > target + 0.5 * dt
        target = (WALL_TARGET if wall_ahead else (OPEN_TARGET if self.OPEN_AIM else 0.5)) * T
        if self.ABS_SLACK and self.OPEN_AIM:
            # v10: the input latency spread is in ms, not in ticks; keep the level-1 slack at faster ticks
            target = max(target, min(ABS_SLACK_CAP * T, (WALL_SLACK_MS if wall_ahead else OPEN_SLACK_MS)))
        if early_fatal and not wall_ahead:
            target = EARLY_TARGET * T
        return s - dt >= LATE_MARGIN_MS and s > target + 0.5 * dt

    def lead_open_ms(self) -> float:
        T = self.tick_ms or self.seed_tick_ms
        if self.LEAD_FIXED_V18B:
            # a fixed 180 ms (a lower learned L no longer shortens it); a slow pipeline (L + 45 > 180) still lengthens
            # it: with the fixed lead alone the flow game model at 140-180 ms latency hit the wall in 3 of 4 seeds
            x = min(LEAD_OPEN_V18B_MS, T + LEAD_OPEN_OVER_T_MS)
            if self.LAT_BAYES_V18:
                x = max(x, self.latency_ms + LEAD_OVER_LAT_MS)
            return x
        x = min(LEAD_OPEN_MS, T + LEAD_OPEN_OVER_T_MS)
        if self.LAT_BAYES_V18:
            x = max(x, self.latency_ms + LEAD_OVER_LAT_MS)      # a slow input pipeline (learned, no drift)
        return x

    def lead_min_ms(self) -> float:
        """v18a (A5): the smallest lead a timed key is sent with (else it is planned for the next cell)."""
        T = self.tick_ms or self.seed_tick_ms
        x = min(LEAD_MIN_MS, self.lead_open_ms() - 25.0)
        if self.LAT_BAYES_V18:
            x = max(x, self.latency_ms + LEAD_MIN_OVER_LAT_MS)
        x = min(x, 0.95 * T)
        if self.BAYES_V18B:
            x = max(x, self.latency_ms + LEAD_MIN_OVER_LAT_MS)     # never below the bot's own L + 15
        return x

    def lead_target_ms(self, wall_ahead: bool = False, early_fatal: bool = False) -> float:
        T = self.tick_ms or self.seed_tick_ms
        if wall_ahead:
            target = T - LEAD_WALL_UNDER_T_MS
        elif early_fatal:
            target = LEAD_EARLY_FATAL_MS
        else:
            target = self.lead_open_ms()
        return max(target, self.lead_min_ms())

    def command_sent(self, direction: Direction, state: GameState, now: float,
                     planned: Optional[Cell] = None) -> bool:
        ok = super().command_sent(direction, state, now)
        if ok:
            h = self.last_horizon
            self._planned_k = h
            self._planned = planned if planned is not None else _ahead(state, h)
            self._note_key(direction, now, h)
        return ok

    def _note_key(self, direction: Direction, now: float, h: int) -> None:
        """v18a: the send delay (frame -> key), the key's lead, and whether it is the first key of its turn."""
        if self._obs_times:
            dms = (now - self._obs_times[-1]) * 1000.0
            if 0.0 <= dms <= 150.0:
                self._delta_ms = 0.8 * self._delta_ms + 0.2 * dms
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        self._key_x = (self._arrival + (h + 1) * T - now) * 1000.0 if self._arrival is not None else None
        lk = self._last_key
        # a key repeating the previous one that never landed (lost, timed out, dropped) is not a first key
        self._key_first = not (lk is not None and lk[0] == direction and now - lk[1] < 1.5)
        self._last_key = (direction, now)

    def timed_out(self, now: float) -> bool:
        if self._pending_dir is None:
            return False
        T = (self.tick_ms or self.seed_tick_ms) / 1000.0
        limit = max(0.45, self.latency_ms / 1000.0 + (self.last_horizon + 3) * T)
        if self.ACK_TIMEOUT_V16:
            k = self._planned_k if self._planned_k is not None else self.last_horizon
            limit = min(limit, max(0.3, self.latency_ms / 1000.0 + (k + 1.5) * T))
        if self.STALL_V16D and self.stall_active:
            return False                                # the game is not moving: nothing can be acknowledged
        if self.unreliable(now):
            limit += 2 * T                              # a key in flight may act 1-2 cells late
        return now - self._pending_time > limit

    # -------------------------------------------------------------- chain
    def chain_ready(self, now: float, min_gap_s: float = 0.1) -> bool:
        """A second turn may be queued: one turn in flight, none chained, the first key released."""
        # The game sends the queued turn when the first is confirmed; it reaches the server in time for
        # the next tick only if the round trip is shorter than a tick.
        T = self.tick_ms or self.seed_tick_ms
        if self.CHAIN_ADAPT and self.chain_disabled:
            return False
        if self.CHAIN_GAP_V18:
            min_gap_s = 0.0
        return (self._pending_dir is not None and self._chain is None and self._planned is not None
                and self.latency_ms < T and now - (self._pending_time or now) >= min_gap_s)

    @property
    def chain_disabled(self) -> bool:
        """Chained turns measured this round land late too often (the game's round trip exceeds a tick)."""
        if self.CHAIN_ADAPT_V18:
            cr = getattr(self, "_chain_res", None) or []
            if cr:
                now = self._obs_times[-1] if self._obs_times else cr[-1][0]
                cr[:] = [x for x in cr if now - x[0] <= CHAIN_WINDOW_S]
            n = len(cr)
            return n >= 8 and sum(1 for x in cr if x[1]) > self.CHAIN_MAX_LATE * n
        n = self.chain_hits + self.chain_late
        return n >= self.CHAIN_MIN_SAMPLES and self.chain_late > self.CHAIN_MAX_LATE * n

    def forecast(self, state: GameState) -> Optional[GameState]:
        if not self.FORECAST_TAIL_SOLID_V18:
            return super().forecast(state)
        from . import planner as _pl
        old = _pl.TAIL_SOLID
        _pl.TAIL_SOLID = True
        try:
            return super().forecast(state)
        finally:
            _pl.TAIL_SOLID = old

    def chain_forecast(self, state: GameState) -> Optional[GameState]:
        if self.FORECAST_TAIL_SOLID_V18:
            from . import planner as _pl
            old = _pl.TAIL_SOLID
            _pl.TAIL_SOLID = True
            try:
                return self._chain_forecast(state)
            finally:
                _pl.TAIL_SOLID = old
        return self._chain_forecast(state)

    def _chain_forecast(self, state: GameState) -> Optional[GameState]:
        """State one cell after the pending turn's planned cell, heading the pending direction."""
        if self._pending_dir is None or self._planned is None or not state.snake:
            return None
        heading = _heading(state)
        cur = replace(state, direction=heading)
        pending = 0
        for _ in range(self.max_horizon + 1):
            if cur.snake[0] == self._planned:
                break
            res = advance(cur, heading, growth=self.growth, pending=pending)
            if res is None:
                return None
            body, pending, ate = res
            cur = replace(cur, snake=body, food=cur.food - {body[0]} if ate else cur.food)
        else:
            return None
        res = advance(cur, self._pending_dir, growth=self.growth, pending=pending)
        if res is None:
            return None
        body, pending, ate = res
        return replace(cur, snake=body, direction=self._pending_dir,
                       food=cur.food - {body[0]} if ate else cur.food)

    def chain_sent(self, direction: Direction, now: float, planned: Optional[Cell] = None) -> bool:
        if self._pending_dir is None or self._chain is not None:
            return False
        if direction in (self._pending_dir, self._pending_dir.opposite):
            return False
        self._chain = (direction, now)
        self._chained_planned = planned
        self.chains += 1
        return True

    @property
    def chained_direction(self) -> Optional[Direction]:
        return self._chain[0] if self._chain else None

    # -------------------------------------------------------------- persistence
    def snapshot(self) -> dict:
        return {"tick_ms": round(self.tick_ms or 0.0, 1), "latency_ms": round(self.latency_ms, 1),
                "slack_ms": None if self.last_slack_ms is None else round(self.last_slack_ms, 1),
                "horizon": self.last_horizon, "hits": self.hits, "early": self.early, "late": self.late,
                "lost": self.lost_turns, "chains": self.chains, "tick_changes": self.tick_changes,
                "chain_hits": self.chain_hits, "chain_late": self.chain_late, "aim": round(self.aim, 3),
                "seeded_from": self._seeded_from}

    def _maybe_save(self) -> None:
        if not self._dirty or self.store is None or self.board_key is None:
            return
        now = self.clock()
        if now - self._last_save < self.SAVE_INTERVAL_S:
            return
        self.flush(now)

    def flush(self, now: Optional[float] = None) -> None:
        if not self._dirty or self.store is None or self.board_key is None:
            return
        if self._tick is None and self._latency is None:
            return
        row = {"tick_ms": round(self.tick_ms or self.seed_tick_ms, 1),
               "latency_ms": round(self.latency_ms, 1),
               "turns": len(self._lat_hi), "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if self.TICK_SEED_V18B and getattr(self, "_speed_revert", None) is not None:
            # v18.1 T2: the lightning tick is not this level's tick: keep the stored one (or none)
            old = self.store.load(self.board_key) if self.store is not None else {}
            old_tick = sanitise_seed_tick(self.level, old.get("tick_ms")) if isinstance(old, dict) else None
            if old_tick is None:
                row.pop("tick_ms")
            else:
                row["tick_ms"] = round(old_tick, 1)
        self.store.save(self.board_key, row)
        self._dirty = False
        self._last_save = self.clock() if now is None else now


def _wrap_step(prev: GameState, state: GameState) -> Optional[Direction]:
    """Direction of a one-cell move across the board edge (head jumps to the opposite side), or None."""
    if not prev.snake or not state.snake:
        return None
    (x0, y0), (x1, y1) = prev.snake[0], state.snake[0]
    w, h = state.width, state.height
    if y0 == y1 and w > 2:
        if x0 == w - 1 and x1 == 0:
            return Direction.RIGHT
        if x0 == 0 and x1 == w - 1:
            return Direction.LEFT
    if x0 == x1 and h > 2:
        if y0 == h - 1 and y1 == 0:
            return Direction.DOWN
        if y0 == 0 and y1 == h - 1:
            return Direction.UP
    return None


def _ahead(state: GameState, n: int) -> Cell:
    head = state.snake[0]
    d = _heading(state)
    for _ in range(max(0, n)):
        nxt = state.neighbor(head, d)
        if nxt is None:
            break
        head = nxt
    return head


def _cells_along(state: GameState, start: Cell, d: Direction, target: Cell) -> Optional[int]:
    cur = start
    for k in range(0, 16):
        if cur == target:
            return k
        cur = state.neighbor(cur, d)
        if cur is None:
            return None
    return None
