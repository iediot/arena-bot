"""Adaptive input-delay bookkeeping for the desktop Snake bot (stdlib only).

``InputTiming`` never sends input and never replays keys. The caller (root
controller) tells it what it observed (``observe``) and what single key it
sent (``command_sent``); this module only measures and forecasts.

What is measured
----------------
* ``tick_ms``: time per grid cell, from observed head movement, computed as
  total elapsed time / total cells over the recent window. A median of single
  intervals would be biased by frame sampling (e.g. 68 ms frames on a 100 ms
  tick give intervals of 68 or 136 ms per cell). Steps between observations
  are counted from where the previous head sits in the new body, so skipped
  frames do not inflate the estimate (falls back to a wrapped Manhattan
  distance when the snake is too short to tell, which can only under-count
  steps and so over-estimate the tick). Intervals implying a per-cell time
  outside [min_tick_ms, max_tick_ms] (pauses, menus) are discarded.
* ``delay_ms``: end-to-end time from ``command_sent`` until the first observed
  frame whose head has moved AND whose newest segment points the commanded
  way. This lumps together everything: OS event posting, browser/renderer
  latency, any client/server round trip, waiting for the next game tick (tick
  quantization, 0..1 tick depending on phase), display/compositor latency,
  screen-capture latency and the frame sampling interval. It does NOT isolate
  network latency or any single component.

Bounds on a single sample (reported by ``last_ack_window_ms``): the turn
became visible somewhere between the previous observation and the
acknowledging one. Samples use the upper end, so they are biased late by at
most one capture interval (more if frames were dropped). ``delay_ms`` is the
median of recent samples, which tolerates occasional dropped frames but not a
systematic change until half the window has turned over.

* ``cell_lag``: for each acknowledged turn, the number of cells the snake
  travelled in the OLD direction after the observed state the key was sent
  from (found by locating that state's head in the acknowledging body). This
  is exactly the count ``forecast`` needs, because forecasts are applied to
  observed (already slightly stale) states.

Forecasting and its limits
--------------------------
``forecast`` advances the current heading ``horizon`` cells (capped at
``max_horizon``). ``horizon`` is the (low) median of measured ``cell_lag``
samples when any exist, else ``floor(delay_ms / tick_ms)`` (``ms_horizon``).

Why not always ``floor(delay_ms / tick_ms)``: with a fixed lag of L ticks the
send->visible time is (L*tick, (L+1)*tick + capture interval] depending on
where in the tick the key was sent. A bot that sends right after it sees the
snake move (as ``controller.py`` does) always sends early in the tick, so the
samples cluster near (L+1)*tick and the floor flips between L and L+1. The
cell count does not have this bias. ``ms_horizon`` remains as the fallback
(e.g. the snake is too short to locate the old head after dropped frames,
or ``initial_delay_ms`` was given and nothing has been measured yet).

All of this is a statistical estimate, not a guarantee:

* Phase: the true number of cells travelled before a turn lands depends on
  where in the tick the key arrives, so for any single command the turn can
  land one cell EARLIER or LATER than forecast. Early corners are the risky
  case: a turn planned for cell k+1 that lands at cell k can clip a wall,
  obstacle or body segment next to the corner. Planning on the forecast does
  not make tight corners safe; the caller should prefer moves that are also
  safe one cell early/late, or slow down when the board is tight.
* Latency that is not a whole number of ticks, or that jitters, makes the
  true cell lag alternate between two values (L and L+1) from one command to
  the next; ``horizon`` picks the low median, so individual turns can still be
  off by one cell. A lag that changes systematically is only followed once
  about half the sample window has turned over.
* ``cell_lag`` needs a snake longer than lag+1 cells (and no turn hidden
  inside dropped frames); otherwise only the ms fallback is available.
* Growth: ``GameState`` cannot express pending growth, so food eaten inside
  the forecast horizon is reflected in body length but any still-pending
  growth after the horizon is lost; it is exposed as
  ``forecast_pending_growth`` for the caller.
* Food that appears during the horizon, moving hazards and other snakes are
  not modelled.
* Only ``wrap`` / walls / ``obstacles`` / self-collision are checked, using
  the same movement rule as ``planner.advance`` (tail vacates unless growing).

Usage contract (enforced softly):
* While ``pending`` is True the caller must not send NEW directions; it keeps
  calling ``observe``. ``command_sent`` returns False and records nothing in
  that case.
* Call ``forecast`` only when nothing is pending (it raises otherwise).
* Commands equal to the current heading (no-ops) and reversals (which the game
  ignores; root's planner forbids them) are not tracked: returns False.
* If ``timed_out`` becomes True the caller decides what to do (e.g. stop, or
  ``clear_pending`` and re-observe). This module never re-sends.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace
import math
import statistics
from typing import Optional

from .model import Cell, Direction, GameState
from .planner import advance

__all__ = ["InputTiming"]

_DIRECTIONS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)


def _step_direction(state: GameState, a: Cell, b: Cell) -> Optional[Direction]:
    """Direction d with neighbor(a, d) == b, or None if not adjacent."""
    for d in _DIRECTIONS:
        if state.neighbor(a, d) == b:
            return d
    return None


def _heading(state: GameState) -> Direction:
    """Latest movement direction: neck -> head when visible, else state.direction.

    v17 (Snake only; Maze states never set it): a state marked ``turn_seen`` already shows the new heading."""
    if getattr(state, "turn_seen", False):
        return state.direction
    if len(state.snake) >= 2:
        d = _step_direction(state, state.snake[1], state.snake[0])
        if d is not None:
            return d
    return state.direction


def _steps_between(prev: GameState, cur: GameState) -> int:
    """Number of cells the head advanced from ``prev`` to ``cur`` (>= 1 if moved)."""
    old_head = prev.snake[0]
    if old_head in cur.snake:
        k = cur.snake.index(old_head)
        if k > 0:
            return k
    dx = abs(cur.snake[0][0] - old_head[0])
    dy = abs(cur.snake[0][1] - old_head[1])
    if cur.wrap:
        dx = min(dx, cur.width - dx)
        dy = min(dy, cur.height - dy)
    return max(1, dx + dy)


class InputTiming:
    """Tracks cell tick interval, visible turn acknowledgement and input delay.

    Parameters
    ----------
    initial_delay_ms:
        Used for ``delay_ms`` until the first real acknowledgement is
        measured; afterwards only measurements are used. Default 0 (unknown).
    growth:
        Segments added per food eaten (matches ``planner.choose_move``).
    max_horizon:
        Upper bound on forecast cells (default 8).
    window:
        Number of recent samples kept for the median estimates.
    min_tick_ms / max_tick_ms:
        Per-cell intervals outside this range are discarded (pauses, menus,
        clock glitches).
    """

    def __init__(self, initial_delay_ms: float = 0, *, growth: int = 1, max_horizon: int = 8,
                 window: int = 9, min_tick_ms: float = 10.0, max_tick_ms: float = 2000.0):
        if initial_delay_ms < 0:
            raise ValueError("initial_delay_ms must be >= 0")
        if max_horizon < 0:
            raise ValueError("max_horizon must be >= 0")
        self.initial_delay_ms = float(initial_delay_ms)
        self.growth = growth
        self.max_horizon = max_horizon
        self.window = window
        self.min_tick_ms = min_tick_ms
        self.max_tick_ms = max_tick_ms
        self.reset()

    # ------------------------------------------------------------------ state

    def reset(self) -> None:
        """Forget everything (new game / new board): estimates, pending turn, history."""
        self._tick_samples: deque[tuple[float, int]] = deque(maxlen=self.window)  # (ms, cells)
        self._delay_samples: deque[float] = deque(maxlen=self.window)
        self._cell_lag_samples: deque[int] = deque(maxlen=self.window)
        self._last_state: Optional[GameState] = None
        self._last_obs_time: Optional[float] = None
        self._last_move_time: Optional[float] = None
        self._pending_dir: Optional[Direction] = None
        self._pending_time: Optional[float] = None
        self._pending_head: Optional[Cell] = None
        self.last_ack_window_ms: Optional[tuple[float, float]] = None
        self.acknowledged = 0
        self.forecast_pending_growth = 0

    def clear_pending(self) -> None:
        """Drop a pending turn without recording a delay sample (e.g. after timeout)."""
        self._pending_dir = None
        self._pending_time = None
        self._pending_head = None

    def reset_tracking(self) -> None:
        """Clear in-flight/pose history after reacquisition, retaining learned rates."""
        self.clear_pending()
        self._last_state=None
        self._last_obs_time=None
        self._last_move_time=None

    # ------------------------------------------------------------ properties

    @property
    def pending(self) -> bool:
        """True while a sent direction change has not yet been seen on screen."""
        return self._pending_dir is not None

    @property
    def pending_since(self) -> Optional[float]:
        """Monotonic dispatch time of the outstanding turn, if any."""
        return self._pending_time

    @property
    def pending_direction(self) -> Optional[Direction]:
        return self._pending_dir

    @property
    def tick_ms(self) -> Optional[float]:
        """Recent time per cell (sum of ms / sum of cells), or None before two movements."""
        if not self._tick_samples:
            return None
        return sum(ms for ms, _ in self._tick_samples) / sum(c for _, c in self._tick_samples)

    @property
    def delay_ms(self) -> float:
        """Median measured send-to-visible-turn time (ms); ``initial_delay_ms`` if none yet.

        End-to-end only: includes tick quantization and capture latency; see
        module docstring for the bounds.
        """
        if self._delay_samples:
            return statistics.median(self._delay_samples)
        return self.initial_delay_ms

    @property
    def delay_samples(self) -> tuple[float, ...]:
        return tuple(self._delay_samples)

    @property
    def cell_lag_samples(self) -> tuple[int, ...]:
        return tuple(self._cell_lag_samples)

    @property
    def ms_horizon(self) -> int:
        """floor(delay_ms / tick_ms) bounded to [0, max_horizon]; 0 if tick unknown."""
        tick = self.tick_ms
        if not tick or tick <= 0:
            return 0
        return max(0, min(self.max_horizon, math.floor(self.delay_ms / tick)))

    @property
    def horizon(self) -> int:
        """Cells ``forecast`` advances: median measured cell lag, else ``ms_horizon``."""
        if self._cell_lag_samples:
            return max(0, min(self.max_horizon, statistics.median_low(self._cell_lag_samples)))
        return self.ms_horizon

    # ------------------------------------------------------------- observing

    def observe(self, state: GameState, now: float) -> None:
        """Feed every recognised frame (including unchanged ones), oldest first."""
        if not state.snake:
            return
        prev, prev_time = self._last_state, self._last_obs_time
        self._last_state, self._last_obs_time = state, now
        if (getattr(state, "turn_seen", False) and prev is not None and prev.snake
                and state.snake[0] == prev.snake[0] and self._pending_dir is not None):
            # v17 (Snake): the turn is under way in the corner cell; acknowledge it now (no tick sample)
            if _heading(state) == self._pending_dir:
                upper = (now - self._pending_time) * 1000.0
                lower = max(0.0, ((prev_time if prev_time is not None else now) - self._pending_time) * 1000.0)
                self._delay_samples.append(upper)
                self.last_ack_window_ms = (min(lower, upper), upper)
                self.acknowledged += 1
                self.turn_seen_acks = getattr(self, "turn_seen_acks", 0) + 1
                self.clear_pending()
            return
        if prev is None or not prev.snake or state.snake[0] == prev.snake[0]:
            return  # first frame or no head movement: nothing to learn

        steps = _steps_between(prev, state)
        if self._last_move_time is not None:
            elapsed = (now - self._last_move_time) * 1000.0
            if self.min_tick_ms <= elapsed / steps <= self.max_tick_ms:
                self._tick_samples.append((elapsed, steps))
        self._last_move_time = now

        if self._pending_dir is None:
            return
        # Acknowledge only on real head movement away from where it was when
        # the key was sent, with the newest segment pointing the commanded way.
        if state.snake[0] != self._pending_head and _heading(state) == self._pending_dir:
            upper = (now - self._pending_time) * 1000.0
            lower = max(0.0, ((prev_time if prev_time is not None else now) - self._pending_time) * 1000.0)
            self._delay_samples.append(upper)
            self.last_ack_window_ms = (min(lower, upper), upper)
            # Old head sits at index k+1 after k old-direction cells and 1 new one.
            if self._pending_head in state.snake[1:]:
                self._cell_lag_samples.append(state.snake.index(self._pending_head) - 1)
            self.acknowledged += 1
            self.clear_pending()

    def command_sent(self, direction: Direction, state: GameState, now: float) -> bool:
        """Record a key the caller has ALREADY sent. Returns True if it is now tracked.

        Not tracked (returns False): a turn is already pending, the direction
        equals the current heading (no-op), or it reverses the heading.
        ``state`` should be the observation the decision was based on.
        """
        if self._pending_dir is not None or not state.snake:
            return False
        heading = _heading(state)
        if direction == heading or direction == heading.opposite:
            return False
        self._pending_dir = direction
        self._pending_time = now
        self._pending_head = state.snake[0]
        return True

    def timed_out(self, now: float) -> bool:
        """True if the pending turn is unacknowledged after max(0.8 s, 3*delay + 3*tick)."""
        if self._pending_dir is None:
            return False
        limit = max(0.8, (3.0 * self.delay_ms + 3.0 * (self.tick_ms or 0.0)) / 1000.0)
        return now - self._pending_time > limit

    # ------------------------------------------------------------ forecasting

    def forecast(self, state: GameState) -> Optional[GameState]:
        """Where the snake will be when a key sent now is expected to take effect.

        Advances ``state`` along its current heading for ``horizon`` cells with
        tail motion and growth. Returns None if that straight run collides
        (wall, obstacle or own body). Expected, not guaranteed: see module
        docstring (phase error of +/- one cell, early corners).
        Raises RuntimeError if a turn is pending.
        """
        if self._pending_dir is not None:
            raise RuntimeError("forecast() called while a turn is pending; wait for acknowledgement")
        self.forecast_pending_growth = 0
        if not state.snake:
            return None
        n = self.horizon
        if n == 0:
            return state
        heading = _heading(state)
        body = tuple(state.snake)
        food = frozenset(state.food)
        pending = 0
        cur = replace(state, direction=heading)
        for _ in range(n):
            res = advance(cur, heading, growth=self.growth, pending=pending)
            if res is None:
                return None
            body, pending, ate = res
            if ate:
                food = food - {body[0]}
            cur = replace(cur, snake=body, food=food)
        self.forecast_pending_growth = pending
        tick = self.tick_ms or 0.0
        return replace(cur, timestamp=state.timestamp + n * tick / 1000.0)
