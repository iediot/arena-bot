"""Input-delay bookkeeping and short-horizon forecasting for the Maze bot.

Maze counterpart of ``timing.InputTiming`` with the same caller contract
(``observe`` / ``pending`` / ``command_sent`` / ``delay_ms`` / ``tick_ms`` /
``timed_out`` / ``forecast`` / ``reset`` / ``clear_pending``). It never sends
or re-sends input; the caller reports what it observed and which key it sent.

Game rules assumed (Pac-Man style)
----------------------------------
* The player moves one cell per tick along its heading and simply STOPS when
  the next cell is a wall (it does not die).
* Reversals are legal and tracked like any other turn.
* A turn that is not legal yet may be buffered by the game and taken at the
  next legal cell (so a visible turn can lag the key by more than the pure
  input latency).

What is measured
----------------
* ``tick_ms``: total elapsed ms / total cells over recent player movements.
  Cells between observations are the shortest open-maze path length (BFS),
  so skipped frames do not inflate the estimate (a hidden detour can only be
  under-counted, which over-estimates the tick). Intervals that span a stop
  at a wall, fall outside ``[min_tick_ms, max_tick_ms]`` or exceed twice the
  recent median (pauses, menus, respawn) are discarded.
* ``delay_ms``: median send-to-visible-turn time of CLEAN acknowledgements,
  else ``initial_delay_ms`` (default 230 ms: median of a real manual Maze
  recording; p90 was ~360 ms, and those numbers include intersection waits,
  rendering and capture, not pure network latency). An acknowledgement is
  clean when the turn could not have been waiting for a legal cell: the turn
  happened at the cell the key was sent from, the commanded direction was
  already open one cell before the turn cell, or the player had been standing
  at the turn cell for >= 1.5 ticks. Other (buffered / skipped-frame) samples
  are kept in ``raw_delay_samples`` for diagnostics only. Like InputTiming,
  each sample is an upper bound biased late by up to one capture interval.

Forecasting and its limits (heuristic, not a guarantee)
-------------------------------------------------------
``forecast`` projects the player ``horizon = floor(delay_ms / tick_ms)`` cells
(capped at ``max_horizon``, 0 while the tick is unknown) along its last
observed heading, stopping at walls (never walking through them), and
removes pellets on the way. Moving enemies are treated as worst-case movers at
``enemy_speed`` cells per player tick through open cells: if any enemy could
occupy a projected player cell at that time, the forecast fails closed and
returns None. The returned state's enemies are inflated by the cells an enemy
could reach in ``min(ceil(horizon*enemy_speed), enemy_blob_cap)`` steps (cap 2)
so the planner sees some of the motion without the maze filling up.

Known limits: the turn can land a cell early or late (tick phase, jitter);
a buffered turn may be taken at an EARLIER open junction than the planned
one; enemy speed is assumed, not measured; enemy blob inflation is capped
and so not a full worst case; tunnels only work when ``state.wrap`` models
them (otherwise the jump is treated as a respawn); the heading is unknown
until the player has moved, in which case the projection stays put.

IQOS semantic fields (flames, freeze, hazards, pickups)
-------------------------------------------------------
The forecast is the expected state when a key sent now lands. It only uses
what vision reported in THIS frame and never anticipates game events:

* Moving threat comes only from ``enemies - frozen_enemies`` (minus verified
  motion-tracked sources, see below). Those cells
  seed the worst-case mobility BFS and the blob described above.
* ``frozen_enemies`` (visually confirmed immobile) and ``hazards`` (static
  danger) are conservatively blocked on contact but are NOT spread: walking next to them is
  fine, entering one inside the horizon fails closed. They also stay in the
  returned state (frozen enemies remain in ``enemies``). The timing class keeps
  no enemy memory, so the first frame where vision drops an enemy from
  ``frozen_enemies`` (thaw) makes it a full mover immediately; no freeze
  duration is assumed or invented.
* ``enemy_predictions`` (observed next-step threat) are treated as occupied
  from tick 1 onward and may spread at ``enemy_speed`` from tick 2. This
  protects the immediate step and head-on crossings even when the enemy that
  produced the prediction is frozen, occluded or outside the mobility BFS.
  At horizon >= 1 predicted cells (plus their capped spread) are folded into
  the returned ``enemies``; the field itself is returned verbatim, still
  relative to the observed frame (the planner owns how to use it at horizon 0).
* Pickups: ``bonuses`` and ``powerups`` are removed only from cells the
  projection actually ENTERS (a step was taken; the start cell and a stall
  at a wall remove nothing), mirroring how pellets on the projected path are
  eaten. Eating a powerup in the forecast does NOT freeze anything:
  ``frozen_enemies`` and the moving-threat model are unchanged until a later
  frame's vision confirms frozen enemies. The next frame re-observes
  everything, so a wrong projection costs at most one stale decision.
* ``hazards``, ``frozen_enemies`` and ``enemy_predictions`` are returned
  unchanged (``dataclasses.replace``).

Observed-motion tracks (``maze_motion.MotionMazeState``)
-------------------------------------------------------
When the state carries verified motion tracks (``maze_motion.tracked_sources``
re-validates them against the state; plain ``MazeState`` or missing /
inconsistent metadata => none), those source cells are NOT mobility seeds at
tick 0: they are contact-only cells like frozen enemies (entering one inside
the horizon fails closed, so a flame that pauses still blocks its own cells),
and the flame's motion comes only from its non-reverse next steps in
``enemy_predictions`` (occupied from tick 1, spreading in every direction
from tick 2; reversal is only excluded for the first step). All untracked
moving enemies keep the tick-0 worst case. This is an observed-motion
heuristic, not a claim that flames cannot reverse. The returned state keeps
its subclass and metadata through ``dataclasses.replace``, except that any
track whose cells overlap the inflated enemy blob is dropped (together with
its ``tracked_enemies`` cells), so blob cells can only add planner threat.

Usage contract: while ``pending`` the caller must not send new directions
unless ``can_pipeline(now)`` is True (then exactly one more key may be in
flight; otherwise ``command_sent`` returns False and records nothing). See
"physical key model (v7)" below: with calibrated latency and ``now`` the
forecast lands where a key sent NOW physically acts (buffered-key
simulation), which can be one cell earlier than ``horizon``. Commands equal to the
current heading are no-ops and are not tracked; any direction is tracked
while the heading is unknown (first key). ``forecast`` raises while pending.
A changed grid size or map (> MAP_CHANGE_CELLS wall cells differ) clears the
pending turn and the tick estimate; measured delays are kept.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import statistics
from typing import Iterable, Optional

from .maze import MazeState
from .maze_motion import track_reach, tracked_sources, verified_tracks, without_edible
from .model import Cell, Direction

__all__ = ["MazeInputTiming"]

_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
_INF = 10 ** 9


def _bfs(state: MazeState, sources: Iterable[Cell], limit: int) -> dict[Cell, int]:
    """Open-cell distances from ``sources`` up to ``limit`` steps."""
    dist: dict[Cell, int] = {}
    q: deque[Cell] = deque()
    for s in sources:
        if s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        cur = q.popleft()
        if dist[cur] >= limit:
            continue
        for d in _DIRS:
            n = state.neighbor(cur, d)
            if n is None or n in dist or n in state.walls:
                continue
            dist[n] = dist[cur] + 1
            q.append(n)
    return dist


def _signed(a: int, b: int, size: int, wrap: bool) -> int:
    delta = b - a
    if wrap and size:
        delta = (delta + size // 2) % size - size // 2
    return delta


def _along(state: MazeState, a: Cell, b: Cell, d: Direction) -> int:
    """Displacement from a to b projected on direction d (wrap-aware)."""
    dx = _signed(a[0], b[0], state.width, state.wrap)
    dy = _signed(a[1], b[1], state.height, state.wrap)
    return dx * d.delta[0] + dy * d.delta[1]


class MazeInputTiming:
    """Tracks Maze player tick, visible turn acknowledgement and input delay."""

    MAP_CHANGE_CELLS = 5      # same threshold as Controller's map-change check
    OUTLIER_FACTOR = 2.0      # per-cell interval > factor * median is discarded
    DWELL_TICKS = 1.5         # standing this long at the turn cell => clean sample

    def __init__(self, initial_delay_ms: float = 230.0, *, max_horizon: int = 8, window: int = 9,
                 min_tick_ms: float = 10.0, max_tick_ms: float = 2000.0, max_jump: int = 12,
                 enemy_speed: float = 1.0, enemy_blob_cap: int = 2, min_timeout_s: float = 0.8):
        if initial_delay_ms < 0:
            raise ValueError("initial_delay_ms must be >= 0")
        if max_horizon < 0:
            raise ValueError("max_horizon must be >= 0")
        if enemy_speed < 0 or enemy_blob_cap < 0:
            raise ValueError("enemy_speed and enemy_blob_cap must be >= 0")
        self.initial_delay_ms = float(initial_delay_ms)
        self.max_horizon = max_horizon
        self.window = window
        self.min_tick_ms = min_tick_ms
        self.max_tick_ms = max_tick_ms
        self.max_jump = max_jump
        self.enemy_speed = enemy_speed
        self.enemy_blob_cap = enemy_blob_cap
        self.min_timeout_s = min_timeout_s
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        """Forget everything (new game): estimates, pending turn, history."""
        self._delay_samples: deque[float] = deque(maxlen=self.window)
        self._raw_delay_samples: deque[float] = deque(maxlen=self.window)
        # v8: latency LOWER bound proven by each clean sample (aligned with
        # ``_delay_samples``), fixed when the sample is taken: s - tick with the
        # tick of THAT stage (a later stage with another speed must not re-bound
        # old samples), or (ack - last repeat send) - tick when bend-bracket
        # repeats of the key were sent (a repeat may have acted). The upper
        # bound s >= L holds in every case. None = unknown (use current tick).
        self._sample_lo: deque[Optional[float]] = deque(maxlen=self.window)
        self.geometry_resets = 0
        self.acknowledged = 0
        self.buffered_acks = 0
        self.teleports = 0
        self.map_resets = 0
        self.pipelined = 0          # keys sent while another turn was in flight
        self.overridden_keys = 0    # pending keys superseded by the pipelined key
        # FRESH-REQ-4: observed key-order violations (a follow-up acted first,
        # or a provably lost first key behind a moot follow-up). Pipeline
        # evidence, kept across map/tracking resets like the latency samples.
        self.order_violations = 0
        self._violation_keys: set = set()
        self.last_ack_window_ms: Optional[tuple[float, float]] = None
        self.last_ack_clean: Optional[bool] = None
        self.last_forecast_reason = ""
        # v7 QA F2: a turn key that demonstrably did NOT act at the cell where it was
        # planned to act proves the physical latency exceeded (step time - send time).
        self._latency_floor_ms: Optional[float] = None
        self.missed_turns = 0
        self.inconsistent_misses = 0   # misses contradicting a clean sample (key dropped?)
        # speed hunt: player speed multiplier of the active speed power-up (1.0 = normal) and
        # the EMA of observation intervals (capture cadence), see ``set_speed_factor`` / ``observe``.
        self.speed_factor = 1.0
        self.speed_rescales = 0
        self._obs_gap_ms: Optional[float] = None
        # last measured normal-speed tick per board size (w, h); survives geometry/tracking resets
        self.tick_memory: dict = {}
        self._reset_map()

    def _reset_map(self) -> None:
        self._tick_samples: deque[tuple[float, int]] = deque(maxlen=self.window)
        self._tick_seeded = False       # the only tick sample is a seed (see ``seed_tick``)
        self._last_state: Optional[MazeState] = None
        self._last_obs_time: Optional[float] = None
        self._last_move_time: Optional[float] = None
        self._cell_since: Optional[float] = None
        self._heading: Optional[Direction] = None
        self._stalled = False
        self.clear_pending()

    def clear_pending(self) -> None:
        """Drop the pending turn(s) without recording a delay sample."""
        self._pending_dir: Optional[Direction] = None
        self._pending_time: Optional[float] = None
        self._pending_cell: Optional[Cell] = None
        self._pending_heading: Optional[Direction] = None
        # One pipelined key sent while ``_pending_dir`` was still in flight:
        # (direction, send time, cell at send). See ``can_pipeline``.
        self._next_key: Optional[tuple[Direction, float, Cell]] = None
        self._pending_pipelined = False
        self._dup_untimed = False
        self._pending_dups = 0                   # same-direction repeats of the pending key (v8 bend bracket)
        self._last_dup_time: Optional[float] = None
        self.last_horizon = 0                    # cells before the last forecast key acts
        self.last_landing_heading: Optional[Direction] = None
        self.last_landing_path: tuple = ()       # projected cells of the last forecast (pre-send/telemetry)

    def reset_geometry(self) -> None:
        """New board geometry (stage change, re-acquired grid): forget pending
        keys, pose, heading and the TICK estimate (stage speed may differ);
        keep the measured physical latency evidence (clean samples with the
        tick at which each was measured, proven floor). Latency belongs to the
        input pipeline, not to the board; the window stays honest because each
        sample's lower bound uses its own tick (v8 core contract section 3)."""
        self.geometry_resets += 1
        self._reset_map()

    def reset_tracking(self) -> None:
        """Forget pending input and pose after a gap, retaining measured timing."""
        self.clear_pending()
        self._last_state=None
        self._last_obs_time=None
        self._last_move_time=None
        self._cell_since=None
        self._heading=None
        self._stalled=False

    # ------------------------------------------------------------ properties

    @property
    def pending(self) -> bool:
        return self._pending_dir is not None

    @property
    def pending_since(self) -> Optional[float]:
        """Monotonic dispatch time of the outstanding turn, if any."""
        return self._pending_time

    @property
    def pending_direction(self) -> Optional[Direction]:
        return self._pending_dir

    @property
    def pending_heading(self) -> Optional[Direction]:
        """Observed heading when the pending key was sent (None if unknown)."""
        return self._pending_heading

    @property
    def heading(self) -> Optional[Direction]:
        """Last observed movement direction; None until the player has moved."""
        return self._heading

    @property
    def tick_ms(self) -> Optional[float]:
        if not self._tick_samples:
            return None
        return sum(ms for ms, _ in self._tick_samples) / sum(c for _, c in self._tick_samples)

    def seed_tick(self, ms: Optional[float]) -> bool:
        """prior cell time for a board whose tick has not been measured yet (level start).

        Live (v16.2/v16.4 recordings): every level started with ``tick_ms`` None until the player had moved
        a few cells (162/162 level starts), so the first keys of a life were planned with no lag
        compensation (landing = observed cell, no pre-send / bend bracket): L5 20261208T162340124Z, the
        second key "up at (11,15)" was planned from the observed cell while the player was already past it.
        The player's cell time per board size is stable live (163/148/138/128 ms for 21x15/23x15/23x17/25x17,
        p10-p90 within +-10 %), so the seed is one ordinary sample; the first REAL sample replaces it.
        No-op (False) when the tick is already known or ``ms`` is not plausible."""
        try:
            v = float(ms)
        except (TypeError, ValueError):
            return False
        if self._tick_samples or not (self.min_tick_ms <= v <= self.max_tick_ms):
            return False
        self._tick_samples.append((v / max(self.speed_factor, 1e-6), 1))
        self._tick_seeded = True
        return True

    @property
    def tick_seeded(self) -> bool:
        return bool(getattr(self, "_tick_seeded", False))

    def set_speed_factor(self, factor: float) -> bool:
        """speed hunt: the player's speed multiplier changed (speed power-up picked / ended).

        The tick window holds ms per cell measured at the OLD speed; they are rescaled by old/new so
        ``tick_ms`` (forecast landing, horizon, pre-send, step-time prediction, timeouts) is right from
        the next frame instead of after ~9 new samples (live: 1.1-1.6 s = 13-19 cells at speed, during
        which turn keys were sent for the old cell time -> wall stalls). New samples keep refining the
        estimate. Latency samples are not touched (they belong to the input pipeline). True if changed."""
        try:
            f = float(factor)
        except (TypeError, ValueError):
            return False
        if not (0.25 <= f <= 4.0) or abs(f - self.speed_factor) < 1e-6:
            return False
        r = self.speed_factor / f
        self._tick_samples = deque(((ms * r, c) for ms, c in self._tick_samples), maxlen=self.window)
        self.speed_factor = f
        self.speed_rescales += 1
        return True

    @property
    def delay_ms(self) -> float:
        base = statistics.median(self._delay_samples) if self._delay_samples else self.initial_delay_ms
        floor = self._latency_floor_ms
        if floor is not None:
            # a visible-turn sample s >= L > floor; on average s ~ L + tick/2
            base = max(base, floor + 0.5 * (self.tick_ms or 0.0))
        return base

    @property
    def latency_floor_ms(self) -> Optional[float]:
        """Lower bound on the physical latency proven by a missed turn (or None)."""
        return self._latency_floor_ms

    @property
    def pending_pipelined(self) -> bool:
        """The pending key was sent behind another one (its ack is not clean)."""
        return self._pending_pipelined or self._next_key is not None

    @property
    def pipelined_key(self) -> Optional[tuple[Direction, float, Cell]]:
        """The ONE follow-up key sent behind the pending turn: (direction,
        send time, cell at send), or None. Read-only (fresh-v8 FRESH-REQ-2)."""
        return self._next_key

    def note_missed_turn(self, prev_time: Optional[float]) -> Optional[tuple[Direction, float, Cell, Optional[Direction]]]:
        """The pending key provably did not act on the step it was planned for.

        The player was observed at the planned turn cell at ``prev_time`` (after
        the send) and then moved on without turning although the turn was legal
        there, so the key had not arrived by that step: L > prev_time - send.
        Records that floor (it only ever raises the delay estimate), drops the
        pending turn and returns it as ``(direction, send time, cell, heading)``
        so the caller can re-adopt it (``restore_pending``) or override it."""
        if self._pending_dir is None or self.pending_pipelined:
            return None
        stale = (self._pending_dir, self._pending_time, self._pending_cell, self._pending_heading)
        if prev_time is not None and prev_time > self._pending_time:
            lb = (prev_time - self._pending_time) * 1000.0
            # A clean sample s proves L <= s. A "missed" turn at or beyond that
            # is not latency evidence: the key was more likely dropped (a game
            # that does not buffer keys, reproduced with --key-model once:
            # 440 ms floor vs 230 ms latency, then every turn sent too early).
            if not self._delay_samples or lb < min(self._delay_samples):
                self._latency_floor_ms = max(self._latency_floor_ms or 0.0, lb)
            else:
                self.inconsistent_misses += 1
        self.missed_turns += 1
        self.clear_pending()
        return stale

    def note_duplicate(self, direction: Direction, now: Optional[float] = None) -> bool:
        """A repeat of the PENDING key was sent at ``now`` (v8 bend bracket; not
        tracked as a new key). The acknowledgement still proves L <= s (s from
        the FIRST send), but the repeat may be the copy that acted, so the
        sample's lower bound becomes (ack - last repeat) - tick. Without
        ``now`` the ack is not used as a sample at all. True if recorded."""
        if self._pending_dir is None or direction is not self._pending_dir:
            return False
        self._pending_dups += 1
        if now is None:
            self._dup_untimed = True
        else:
            self._last_dup_time = now          # the LATEST repeat bounds L from below
        self.duplicate_keys = getattr(self, "duplicate_keys", 0) + 1
        return True

    def restore_pending(self, stale: tuple[Direction, float, Cell, Optional[Direction]]) -> None:
        """Re-adopt a missed key that will still act before any new key could.
        Its eventual acknowledgement is classified by ``_clean`` as usual: a
        reversal, or a turn that was also legal on the step before, is a clean
        latency sample (it would have acted earlier had it arrived)."""
        self._pending_dir, self._pending_time, self._pending_cell, self._pending_heading = stale

    def stale_key_may_act(self, state: MazeState, direction: Direction, now: float) -> bool:
        """True if a buffered ``direction`` key could become legal on a predicted
        step before a key sent now can arrive (upper latency estimate). The
        stale key may already have arrived, so every such step counts."""
        tick = self.tick_ms
        if not tick or self._heading is None:
            return True                      # unknown motion: do not fight the key
        hi = max(self.delay_ms, (self._latency_floor_ms or 0.0) + tick) / 1000.0
        times = self._step_times(now, now + hi + 1e-6) or [now + tick / 1000.0]
        cur = state.player
        for _ in times:
            if state.passable(state.neighbor(cur, direction)):
                return True
            nxt = state.neighbor(cur, self._heading)
            if not state.passable(nxt):
                return True                  # stopped at a wall: the key decides
            cur = nxt
        return False                         # a key sent now arrives first and overrides it

    @property
    def delay_samples(self) -> tuple[float, ...]:
        return tuple(self._delay_samples)

    @property
    def raw_delay_samples(self) -> tuple[float, ...]:
        return tuple(self._raw_delay_samples)

    @property
    def horizon(self) -> int:
        """floor(delay_ms / tick_ms) in [0, max_horizon]; 0 while the tick is unknown."""
        tick = self.tick_ms
        if not tick or tick <= 0:
            return 0
        return max(0, min(self.max_horizon, math.floor(self.delay_ms / tick)))

    # ------------------------------------------------- physical key model (v7)
    #
    # A clean sample s is "key sent -> first VISIBLE step in the new direction".
    # With a constant physical latency L the key arrives at t_send + L and acts
    # on the first player step at or after the arrival, so s = L + wait with
    # wait in [0, tick): L lies in (s - tick, s]. The number of cells the player
    # still moves along its heading before a key sent NOW acts is the number
    # of predicted steps strictly before now + L (step times are extrapolated
    # from the last observed movement and the measured tick). floor(s / tick)
    # (``horizon``) overcounts by one cell whenever the key was sent on a
    # movement frame. Nothing about the true game clock is assumed beyond what
    # the samples and tick show; uncalibrated timing keeps ``horizon``.

    PIPELINE_MIN_SAMPLES = 2     # clean samples needed before a second key may be in flight

    @property
    def latency_window_ms(self) -> Optional[tuple[float, float]]:
        """(lo, hi]: constant physical latency consistent with every clean
        sample, or None (uncalibrated, or samples spread a full tick apart)."""
        tick = self.tick_ms
        if not tick or not self._delay_samples:
            return None
        samples = list(self._delay_samples)
        los = list(self._sample_lo)[-len(samples):]
        los = [None] * (len(samples) - len(los)) + los          # samples injected without a bound
        lo = max((s - tick) if b is None else b for s, b in zip(samples, los))
        if self._latency_floor_ms is not None:
            lo = max(lo, self._latency_floor_ms)
        hi = min(self._delay_samples)
        if lo >= hi:
            return None
        return max(0.0, lo), hi

    # Delivery jitter the pipelining order guard must tolerate (FRESH-REQ-4):
    # the reviewer's supported key range 60-160 ms (evidence bound ~158 ms).
    # Jitter below one tick cannot be observed from visible turns, so it is
    # an explicit allowance, not a measurement.
    PIPELINE_JITTER_MS = 100.0
    # FRESH-REQ-4b first-key corner guard: measured net harmful (live physics
    # cycles 0-1: deaths 14 -> 15, dots 1261 -> 1239; constant-latency fixture
    # s5f2 survival lost), so OFF by default; kept for A/B.
    PIPELINE_CORNER_GUARD = False

    def note_order_violation(self, key_time: Optional[float] = None) -> None:
        """Evidence that two in-flight keys were not applied in send order
        (idempotent per key send time)."""
        if key_time is not None:
            if key_time in self._violation_keys:
                return
            self._violation_keys.add(key_time)
        self.order_violations += 1

    def pipeline_overwrite_risk(self, direction: Direction, now: Optional[float]) -> bool:
        """fresh-v8 FRESH-REQ-4/4b: True when a pipelined ``direction`` key sent
        now could REPLACE the pending turn harmfully.

        ``can_pipeline`` orders the two keys under a CONSTANT latency (window
        lo is the max per-sample lower bound). Delivery jitter below one tick
        is invisible in the samples; with it a buffered last-key-wins game can
        receive the follow-up before the step that applies the pending turn
        (reviewer live-physics D: DOWN at a corner, then a dip-back UP 140 ms
        later, both delivered inside one tick, UP illegal at the corner ->
        player stopped at the wall, caught). The order must then hold with
        ``PIPELINE_JITTER_MS`` taken off the window lo:
        * REQ-4b (only with ``PIPELINE_CORNER_GUARD``; off: measured net
          harmful), from the first key: CATASTROPHIC case only -- the pending
          turn acts at a cell where the arriving heading is blocked (corner /
          dead end: a lost turn is a wall stop) and ``direction`` is illegal
          there (an overwrite leaves an illegal buffered key: stop + ack wait);
        * REQ-4, after an observed order violation (``order_violations``):
          any follow-up illegal at the pending turn cell.
        At a junction without evidence an overwrite only runs straight past
        the turn (recoverable), so constant-latency pipelining is unchanged."""
        if now is None or self._pending_dir is None or self._last_state is None:
            return False
        win = self.latency_window_ms
        if win is None:
            return False
        st = self._last_state
        hi = win[1] / 1000.0
        keys = [(self._pending_time + hi, self._pending_dir)]
        tick_s = (self.tick_ms or 0.0) / 1000.0
        times = self._step_times(now, self._pending_time + hi + 3 * tick_s)
        path, _, applied = self._simulate(st, times, keys, self._heading)
        if 0 not in applied:
            return bool(self.order_violations)   # turn not predicted to act: only with evidence
        k = times.index(applied[0])
        cell = st.player if k == 0 else path[k - 1]
        if st.passable(st.neighbor(cell, direction)):
            return False                          # an overwrite would still turn: not lossy
        corner = self.PIPELINE_CORNER_GUARD and self._lost_turn_stops(st, path, k, cell)
        if not corner and not self.order_violations:
            return False
        earliest = now + max(0.0, win[0] - self.PIPELINE_JITTER_MS) / 1000.0
        _, _, early = self._simulate(st, self._step_times(now, earliest + 1e-6), keys, self._heading)
        return not (0 in early and early[0] <= earliest + 1e-6)

    def _lost_turn_stops(self, st: MazeState, path: list, k: int, cell: Cell) -> bool:
        """REQ-4b: the heading the player arrives with at the pending turn cell
        is blocked there (corner / dead end), so losing the turn is a wall stop."""
        prev = st.player if k <= 1 else path[k - 2]
        arriving = next((d for d in Direction if prev != cell and st.neighbor(prev, d) == cell), None)
        if arriving is None:
            arriving = self._heading if k == 0 else None
        return arriving is None or not st.passable(st.neighbor(cell, arriving))

    def _latency_ms(self) -> Optional[float]:
        """Point estimate of the physical latency, None while uncalibrated."""
        tick = self.tick_ms
        # One sample can be a stale buffered key acting (reproduced after a
        # recovery at 450 ms true latency: a "clean" 160 ms sample), so the
        # physical model needs corroboration; until then ``horizon`` rules.
        if (not tick or len(self._delay_samples) < self.PIPELINE_MIN_SAMPLES
                or self._last_move_time is None):
            return None
        win = self.latency_window_ms
        if win is not None:
            return 0.5 * (win[0] + win[1])
        return max(0.0, self.delay_ms - 0.5 * tick)

    def control_lag_ticks(self) -> Optional[int]:
        """Cells the player moves along its heading before a key sent now acts,
        for the ``MazeState.control_lag_ticks`` planner field (corridors
        contract): ``max(1, last_horizon)`` of the LAST forecast/escape
        forecast, i.e. the same physical landing estimate (buffered-key
        simulation at the latency point estimate when calibrated, else
        ``horizon`` = floor(delay/tick)) that produced the planner state.
        Floored at the planner default 1 so the field never makes the exit
        rule braver than before it existed. A worst-case ceil(hi/tick) variant
        was measured and rejected: it made the exit rule reject safe trips
        (blue_moving@330 and random_f3_s2@230 died; see fixes report).
        None while the tick is unknown (caller keeps the default)."""
        tick = self.tick_ms
        if not tick or tick <= 0:
            return None
        return max(1, int(self.last_horizon or 0))

    def _step_times(self, now: float, until: float) -> list[float]:
        """Predicted player step times in (now, until) from the observed phase."""
        tick_s = (self.tick_ms or 0.0) / 1000.0
        lm = self._last_move_time
        if tick_s <= 0 or lm is None:
            return []
        k = max(1, math.floor((now - lm) / tick_s))
        out: list[float] = []
        while len(out) < self.max_horizon + 2:
            t = lm + k * tick_s
            if t >= until - 1e-9:
                break
            if t > now + 1e-9:
                out.append(t)
            k += 1
        return out

    @staticmethod
    def _simulate(state: MazeState, times: list[float], keys: list[tuple[float, Direction]],
                  heading: Optional[Direction]):
        """Buffered-key physics: at each step the latest ARRIVED key is applied
        if legal at the current cell, then the player moves (stops at walls).
        Returns (cells after each step, final heading, step time each key was applied)."""
        cur = state.player
        path: list[Cell] = []
        applied: dict[int, float] = {}
        for t in times:
            active = None
            for i, (arrival, d) in enumerate(keys):
                if arrival <= t + 1e-9:
                    active = i
            if active is not None:
                d = keys[active][1]
                if state.passable(state.neighbor(cur, d)):
                    applied.setdefault(active, t)
                    heading = d
            if heading is not None:
                nxt = state.neighbor(cur, heading)
                if state.passable(nxt):
                    cur = nxt  # type: ignore[assignment]
            path.append(cur)
        return path, heading, applied

    def can_pipeline(self, now: Optional[float]) -> bool:
        """True when ONE more key may be sent while a turn is still pending.

        Requires consistent calibration (``latency_window_ms``, at least
        ``PIPELINE_MIN_SAMPLES`` clean samples) and that the pending key, at the
        LATEST latency of the window, is predicted to act on a step no later
        than the EARLIEST arrival of a key sent now (so the new key cannot
        override it) at a cell where it is legal. Jittery calibration => False
        (the v6 one-key-at-a-time behaviour). See also
        ``pipeline_overwrite_risk`` (FRESH-REQ-4, per direction)."""
        if (now is None or self._pending_dir is None or self._next_key is not None
                or self._last_state is None or len(self._delay_samples) < self.PIPELINE_MIN_SAMPLES):
            return False
        win = self.latency_window_ms
        if win is None:
            return False
        lo, hi = win[0] / 1000.0, win[1] / 1000.0
        earliest = now + lo
        times = self._step_times(now, earliest + 1e-6)
        _, _, applied = self._simulate(self._last_state, times,
                                       [(self._pending_time + hi, self._pending_dir)], self._heading)
        return 0 in applied and applied[0] <= earliest + 1e-6

    def _landing(self, state: MazeState, now: Optional[float], ignore_pending: bool = False):
        """(cells moved per step before a key sent now acts, landing heading).

        Calibrated + ``now`` given: buffered-key simulation of the in-flight key
        (if any) over the predicted steps before now + L. Otherwise the v6
        projection: ``horizon`` cells straight along the heading.

        ``ignore_pending``: project as if no key were in flight. Exact only
        while the pending key is illegal on every projected cell (a pre-sent
        buffered turn proven by the controller's corridor check); the caller
        checks that the landing does not pass the pre-sent turn cell."""
        pend = None if ignore_pending else self._pending_dir
        L = self._latency_ms() if now is not None else None
        if L is None:
            if pend is not None:
                raise RuntimeError("forecast() called while a turn is pending; wait for acknowledgement")
            path, heading, _ = self._simulate(state, [0.0] * self.horizon, [], self._heading)
            return path, heading
        if pend is not None and not self.can_pipeline(now):
            raise RuntimeError("forecast() called while a turn is pending and cannot be pipelined")
        times = self._step_times(now, now + L / 1000.0)[:self.max_horizon]
        keys = [] if pend is None else [(self._pending_time + L / 1000.0, self._pending_dir)]
        path, heading, _ = self._simulate(state, times, keys, self._heading)
        return path, heading

    # ------------------------------------------------------------- observing

    def _map_changed(self, prev: MazeState, cur: MazeState) -> bool:
        return ((prev.width, prev.height) != (cur.width, cur.height)
                or len(prev.walls ^ cur.walls) > self.MAP_CHANGE_CELLS)

    def _movement(self, prev: MazeState, cur: MazeState) -> tuple[Optional[int], Optional[Direction]]:
        """(cells moved, step direction if exactly one adjacent step); (None, None) on a jump."""
        for d in _DIRS:
            if cur.neighbor(prev.player, d) == cur.player:
                return 1, d
        steps = _bfs(cur, [prev.player], self.max_jump).get(cur.player)
        return steps, None

    def observe(self, state: Optional[MazeState], now: float) -> None:
        """Feed every recognised frame (including unchanged ones), oldest first."""
        if state is None:
            return
        prev, prev_time = self._last_state, self._last_obs_time
        if prev_time is not None and 0.0 < now - prev_time <= 0.25:
            gap = (now - prev_time) * 1000.0
            self._obs_gap_ms = gap if self._obs_gap_ms is None else 0.8 * self._obs_gap_ms + 0.2 * gap
        if prev is not None and self._map_changed(prev, state):
            self.map_resets += 1
            self._reset_map()
            prev = prev_time = None
        self._last_state, self._last_obs_time = state, now
        if prev is None:
            self._cell_since = now
            return
        if state.player == prev.player:
            if self._heading is not None and not state.passable(state.neighbor(state.player, self._heading)):
                self._stalled = True   # stopped against a wall: next interval is not a tick
            return

        steps, step_dir = self._movement(prev, state)
        if steps is None:              # respawn / unmodelled tunnel: context lost
            self.teleports += 1
            self.clear_pending()
            self._heading = None
            self._last_move_time = self._cell_since = now
            self._stalled = False
            return

        if self._last_move_time is not None and not self._stalled:
            per_cell = (now - self._last_move_time) * 1000.0 / steps
            ok = self.min_tick_ms <= per_cell <= self.max_tick_ms
            if ok and len(self._tick_samples) >= 3:
                med = statistics.median(ms / c for ms, c in self._tick_samples)
                # speed hunt: + one capture interval of slack. Samples are quantised to the capture
                # cadence (~55 ms live): with a fast player (speed power-up, ~83 ms/cell) the window filled
                # with 1-frame samples (median ~55 ms), every 2-frame sample (110 ms) exceeded 2 x median and
                # was dropped, so the estimate LATCHED at the capture period (live rec 20261207T122700077Z
                # t=191-197: 56-60 ms for 6 s while the player moved at 83-140 ms/cell) and normal-speed
                # samples could never re-enter it.
                ok = per_cell <= self.OUTLIER_FACTOR * med + (self._obs_gap_ms or 0.0)
            if ok and not getattr(self, "no_learn", False):
                if getattr(self, "_tick_seeded", False):
                    self._tick_samples.clear()      # the first real sample replaces the seed
                    self._tick_seeded = False
                self._tick_samples.append(((now - self._last_move_time) * 1000.0, steps))
        dwell_s = (prev_time - self._cell_since) if (prev_time is not None and self._cell_since is not None) else 0.0
        self._last_move_time = self._cell_since = now
        self._stalled = False

        pd = self._pending_dir
        if step_dir is not None:
            moved_pending = step_dir == pd
            new_heading: Optional[Direction] = step_dir
        else:
            moved_pending = pd is not None and _along(state, prev.player, state.player, pd) > 0
            axial = [d for d in _DIRS if _along(state, prev.player, state.player, d) == steps]
            new_heading = pd if moved_pending else (axial[0] if axial else state.direction)

        # Moving in the commanded direction is new information (commands equal
        # to the heading are not tracked). The player may be back on the
        # pending cell after a lagged reversal, so the cell is not compared.
        nk = self._next_key
        if pd is not None and moved_pending:
            upper = (now - self._pending_time) * 1000.0
            lower = max(0.0, (prev_time - self._pending_time) * 1000.0)
            # A key sent while another was in flight is ordered behind it, so
            # its visible turn is not a clean latency measurement.
            untimed_dup = bool(self._pending_dups) and (self._last_dup_time is None
                                                        or getattr(self, "_dup_untimed", False))
            clean = (step_dir is not None and not self._pending_pipelined and not untimed_dup
                     and self._clean(state, prev.player, pd, dwell_s))
            if getattr(self, "no_learn", False):
                clean = False              # v19b: a dead-reckoned (hidden) player's turn is no latency sample
            self._raw_delay_samples.append(upper)
            if clean:
                self._delay_samples.append(upper)
                tick_now = self.tick_ms
                if self._pending_dups and self._last_dup_time is not None:
                    last = (now - self._last_dup_time) * 1000.0
                    self._sample_lo.append(max(0.0, last - tick_now) if tick_now else 0.0)
                else:
                    self._sample_lo.append(max(0.0, upper - tick_now) if tick_now else None)
                if self._latency_floor_ms is not None and upper <= self._latency_floor_ms:
                    self._latency_floor_ms = None    # contradicted (s >= L): latency dropped
            else:
                self.buffered_acks += 1
            self.last_ack_window_ms = (min(lower, upper), upper)
            self.last_ack_clean = clean
            self.acknowledged += 1
            self.clear_pending()
            if nk is not None and nk[0] is not new_heading:
                # The pipelined key becomes the pending turn (timer from its send).
                self._pending_dir, self._pending_time, self._pending_cell = nk
                self._pending_heading = pd
                self._pending_pipelined = True
            elif nk is not None:
                self.acknowledged += 1        # both keys already visible in one jump
        elif pd is not None and nk is not None and step_dir is nk[0]:
            # The pipelined key acted first (the pending one was overridden or
            # never legal): both are resolved; raw diagnostics only.
            self._raw_delay_samples.append((now - nk[1]) * 1000.0)
            self.buffered_acks += 1
            self.overridden_keys += 1
            self.note_order_violation(nk[1])
            self.last_ack_clean = False
            self.acknowledged += 1
            self.clear_pending()
        self._heading = new_heading

    def _clean(self, state: MazeState, turn_cell: Cell, d: Direction, dwell_s: float) -> bool:
        """True for an observable turn that could not be intersection-buffered.

        Unknown initial heading can acknowledge direction alignment but cannot
        calibrate latency: the same motion may already have been in progress.
        """
        # With no observed heading before dispatch, matching motion may have
        # already been in progress. It acknowledges alignment, not latency.
        if self._pending_heading is None:
            return False
        if turn_cell == self._pending_cell:
            return True
        tick = self.tick_ms
        if tick and dwell_s * 1000.0 >= self.DWELL_TICKS * tick:
            return True
        ph = self._pending_heading
        before = state.neighbor(turn_cell, ph.opposite)
        return before is not None and state.passable(state.neighbor(before, d))

    def command_sent(self, direction: Direction, state: Optional[MazeState], now: float) -> bool:
        """Record a key the caller has ALREADY sent. True if it is now tracked.

        Not tracked: a turn is already pending, no state, or the direction
        equals the known heading (no-op). Reversals are tracked. ``state``
        should be the observation the decision was based on.
        """
        if state is None:
            return False
        if self._pending_dir is not None:
            # At most ONE pipelined key, only when ordering is guaranteed.
            if direction is self._pending_dir or not self.can_pipeline(now):
                return False
            self._next_key = (direction, now, state.player)
            self.pipelined += 1
            return True
        if self._heading is not None and direction == self._heading:
            return False
        self._pending_dir = direction
        self._pending_time = now
        self._pending_cell = state.player
        self._pending_heading = self._heading
        return True

    def chain_sent(self, direction: Direction, state: Optional[MazeState], now: float) -> bool:
        """speed bend chain: record a follow-up key sent behind the pending
        turn WITHOUT the ``can_pipeline`` latency-window proof. True if tracked.

        The caller (``Controller._bend_chain``) proves ordering from the
        board instead: the pending key is a turn at a pure bend (or its turn is
        already visible), and ``direction`` is illegal on every cell before the
        next forced bend, so it cannot override the pending key wherever it
        arrives. Same bookkeeping as a pipelined key (``_next_key``; the ack in
        ``observe`` promotes it to the pending turn, its delay is not clean)."""
        if (state is None or self._pending_dir is None or self._next_key is not None
                or direction is self._pending_dir):
            return False
        self._next_key = (direction, now, state.player)
        self.pipelined += 1
        self.chained = getattr(self, "chained", 0) + 1
        return True

    def timed_out(self, now: float) -> bool:
        """Pending turn unacknowledged after max(0.8 s, 3*delay + 3*tick)."""
        if self._pending_dir is None:
            return False
        limit = max(self.min_timeout_s, (3.0 * self.delay_ms + 3.0 * (self.tick_ms or 0.0)) / 1000.0)
        return now - self._pending_time > limit

    # ------------------------------------------------------------ forecasting

    def forecast(self, state: MazeState, now: Optional[float] = None,
                 ignore_pending: bool = False) -> Optional[MazeState]:
        """Expected state when a key sent now takes effect, or None if the
        player could touch any threat before then (fail closed). Without
        ``now`` (or uncalibrated) the player is projected ``horizon`` cells
        along the last observed heading and this raises while a turn is
        pending. With ``now`` and calibrated latency the landing cell comes
        from the buffered-key simulation (``_landing``), which also models one
        in-flight key when ``can_pipeline(now)`` (else it raises).
        ``last_horizon`` / ``last_landing_heading`` describe the landing.
        See "IQOS semantic fields" in the module doc for the threat model.
        ``ignore_pending``: see ``_landing`` (pre-sent buffered turn)."""
        if (not ignore_pending and self._pending_dir is not None
                and (now is None or not self.can_pipeline(now))):
            raise RuntimeError("forecast() called while a turn is pending; wait for acknowledgement")
        # Positively identified edible (blue) flames are targets, never contact
        # or threat; they stay listed in ``edible_enemies`` only.
        state = without_edible(state)
        p = state.player
        frozen = state.frozen_enemies
        # Verified observed-motion sources (maze_motion): their next steps are
        # in enemy_predictions, so they are contact-only (a pausing flame still
        # blocks its own cells) and do not seed the all-direction spread.
        # Plain MazeState / missing or inconsistent metadata => empty.
        tracked = tracked_sources(state)
        static = frozen | state.hazards | tracked    # contact blocked, never spread
        moving = state.enemies - frozen - tracked    # mobility sources at t0
        if p in state.walls or p in state.enemies or p in static:
            self.last_forecast_reason = "player on wall/enemy/hazard"
            return None
        path, landing_heading = self._landing(state, now, ignore_pending)
        n = len(path)
        self.last_horizon, self.last_landing_heading = n, landing_heading
        self.last_landing_path = tuple(path)
        speed = self.enemy_speed
        reach = math.ceil(n * speed)
        enemy_dist = _bfs(state, moving, reach + 1) if moving else {}
        # v7 QA F1: verified tracks keep their no-reversal motion on every
        # tick (reverse only at a dead end), not only for the first step; their
        # own next cells are therefore not omnidirectional prediction seeds.
        tracks = verified_tracks(state)
        own_next = frozenset(c for t in tracks for c in t.next_cells)
        track_dist = track_reach(state, tracks, reach + 1) if tracks and n else {}
        preds = state.enemy_predictions - own_next
        # A predicted cell is occupied from tick 1 on; it spreads one tick later.
        pred_reach = math.ceil(max(0, n - 1) * speed)
        pred_dist = _bfs(state, preds, pred_reach + 1) if preds and n else {}
        cur, pellets, moved = p, set(state.pellets), 0
        bonuses, powerups = set(state.bonuses), set(state.powerups)
        for i, nxt in enumerate(path, 1):
            if nxt != cur:
                cur, moved = nxt, moved + 1
                # Pickups are consumed only on cells the projection enters.
                bonuses.discard(cur)
                powerups.discard(cur)
            if cur in static:
                kind = ("frozen enemy" if cur in frozen else "static hazard" if cur in state.hazards
                        else "tracked enemy")
                self.last_forecast_reason = f"{kind} at {cur} entered within {i} ticks"
                return None
            if enemy_dist.get(cur, _INF) <= math.ceil(i * speed):
                self.last_forecast_reason = f"enemy can reach {cur} within {i} ticks"
                return None
            if pred_dist.get(cur, _INF) <= math.ceil((i - 1) * speed):
                self.last_forecast_reason = f"predicted enemy can reach {cur} within {i} ticks"
                return None
            if 0 < track_dist.get(cur, _INF) <= math.ceil(i * speed):
                self.last_forecast_reason = f"predicted (tracked, no reversal) enemy can reach {cur} within {i} ticks"
                return None
            pellets.discard(cur)
        blob_r = min(reach, self.enemy_blob_cap)
        blob = {c for c, dist in enemy_dist.items() if dist <= blob_r}
        cone: set = set()
        if n:
            pred_r = min(pred_reach, self.enemy_blob_cap)
            blob.update(c for c, dist in pred_dist.items() if dist <= pred_r)
            # Same radius as a prediction blob (next cell + pred_r), but only
            # along the heading-aware reach; track cells (0) are not in it.
            cone = {c for c, dist in track_dist.items() if 0 < dist <= pred_r + 1}
        # Frozen enemies stay in the contact set even if vision omitted them from enemies.
        enemies = state.enemies | frozen | frozenset(blob) | frozenset(cone)
        stopped = landing_heading is not None and moved < n
        self.last_forecast_reason = f"{moved}/{n} cells" + (" (stopped at wall)" if stopped else "")
        return self._projected(state, cur, pellets, bonuses, powerups, moved, enemies, blob, n,
                               landing_heading)

    def _projected(self, state: MazeState, cur: Cell, pellets, bonuses, powerups, moved: int,
                   enemies: frozenset, blob: set, n: int,
                   heading: Optional[Direction] = None) -> MazeState:
        tick = self.tick_ms or 0.0
        extra = {}
        if hasattr(state, "tracked_enemies") and blob:
            # Blob cells are untracked contact cells for the planner (seed 0).
            # A track overlapping any blob cell is dropped so its cells are
            # seeded at 0 too: inflation can only add threat, never hide it.
            keep = tuple(t for t in getattr(state, "motion_tracks", ()) if not (t.cells & blob))
            kept_cells = frozenset(c for t in keep for c in t.cells)
            extra = dict(motion_tracks=keep, tracked_enemies=state.tracked_enemies & kept_cells)
        kinds = getattr(state, "powerup_kinds", None)
        if kinds and moved:
            # Keep (cell, kind) metadata consistent with the consumed power-ups.
            left = frozenset(powerups)
            extra["powerup_kinds"] = frozenset(k for k in kinds if k[0] in left)
        return replace(state, player=cur, pellets=frozenset(pellets), enemies=enemies,
                       bonuses=frozenset(bonuses) if moved else state.bonuses,
                       powerups=frozenset(powerups) if moved else state.powerups,
                       direction=heading or self._heading or state.direction,
                       timestamp=state.timestamp + n * tick / 1000.0, **extra)

    def escape_forecasts(self, state: MazeState, now: Optional[float] = None,
                         ignore_pending: bool = False) -> list[tuple[int, MazeState]]:
        """Fallback targets for when ``forecast`` failed closed.

        ``forecast`` returns None when a worst-case enemy (speed ``enemy_speed``,
        any direction) COULD touch the straight projection inside the horizon.
        Not sending a key does not avoid that: the player keeps running along
        its heading. These targets use the SAME projection and landing cell as
        ``forecast`` (same horizon, same heading; unknown heading stays put),
        so a key planned from them is never an earlier turn than a normal
        forecast would plan. Only the threat model is weakened, step by step:
        ``(r, state)`` for ``r = min(ceil(horizon*enemy_speed), enemy_blob_cap)``
        down to 0, where moving enemies are inflated by ``r`` open cells and
        predictions by ``r - 1`` (folded into ``enemies`` as contact), i.e.
        the most conservative threat model in which the projected path is
        still alive comes first. ``r == 0`` is the observed scene at the
        landing cell (planner keeps its own one-tick reach rule).

        Returns [] (caller stops, as before) while the player is on a
        wall/contact cell, when any observed contact cell (enemy, frozen
        enemy, hazard, tracked flame) lies on the projected path or landing
        cell, or when every weakened model still covers the path. Frozen
        enemies and hazards are never relaxed; no freeze duration, immunity
        or pickup effect is assumed. Raises while a turn is pending.
        """
        if (not ignore_pending and self._pending_dir is not None
                and (now is None or not self.can_pipeline(now))):
            raise RuntimeError("escape_forecasts() called while a turn is pending")
        state = without_edible(state)
        p = state.player
        frozen = state.frozen_enemies
        tracked = tracked_sources(state)
        contact = state.enemies | frozen | state.hazards | tracked
        if p in state.walls or p in contact:
            return []
        path, landing_heading = self._landing(state, now, ignore_pending)
        n = len(path)
        self.last_horizon, self.last_landing_heading = n, landing_heading
        self.last_landing_path = tuple(path)
        cur, pellets, moved = p, set(state.pellets), 0
        bonuses, powerups = set(state.bonuses), set(state.powerups)
        for nxt in path:
            if nxt != cur:
                cur, moved = nxt, moved + 1
                bonuses.discard(cur)
                powerups.discard(cur)
            pellets.discard(cur)
        cells = set(path) | {cur}
        if cells & contact:
            return []
        moving = state.enemies - frozen - tracked
        preds = state.enemy_predictions
        cap = min(math.ceil(n * self.enemy_speed), self.enemy_blob_cap)
        edist = _bfs(state, moving, cap) if moving else {}
        pdist = _bfs(state, preds, max(0, cap - 1)) if preds and n else {}
        out: list[tuple[int, MazeState]] = []
        for r in range(cap, -1, -1):
            blob = {c for c, d in edist.items() if 0 < d <= r}
            if r >= 1:
                blob.update(c for c, d in pdist.items() if d <= r - 1)
            if cells & blob:
                continue
            enemies = state.enemies | frozen | frozenset(blob)
            out.append((r, self._projected(state, cur, pellets, bonuses, powerups, moved, enemies, blob, n,
                                            landing_heading)))
        return out
