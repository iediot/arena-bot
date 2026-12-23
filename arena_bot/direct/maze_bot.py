"""Maze script mode: the Maze bot plays from the game's own WebSocket messages instead of screenshots.

Read-only, like Snake's script mode: the extension (or a debug Chrome's DevTools) copies the page's game-socket
frames to 127.0.0.1; nothing is ever sent on the game socket, no game API is called, no score is touched. Keys are
the vision bot's own native keystrokes (``native.DesktopIO.tap``), so Chrome must be in front, exactly as in vision.

What is shared with vision, unchanged: the whole decision stack. The socket state (``maze_state.MazeDirectState``)
goes through ``maze_state.ScriptMazeTracker`` into the SAME ``controller.Controller`` (+ ``maze_motion.MotionTracker``,
``maze_timing.MazeInputTiming``, the v14 planner and every hold / bend / pre-send / retry rule) inside the same
``runtime.ContinuousController``; the planner file is not touched. What script mode changes:

* one observation per server tick, timestamped with the page's receive time (no capture, render or OCR delay);
* decisions only on ``maze:tick`` (the snake lesson, events a few ms apart must not each
  drive a key). Events between ticks only update the state; a pellet / orb / icon on the player's cell is taken even
  if its event comes after the tick (``MazeDirectState.CONSUME_AT_PLAYER``);
* the tick is seeded from ``levelConfig.tick_ms`` and the input delay from ``SCRIPT_INPUT_DELAY_MS`` (below one
  tick: a key sent right after tick N acts on tick N+1, as in Snake, where > 91 % of keys acted on the next tick);
  ``MazeInputTiming`` keeps measuring both;
* lives and the level clock go to the planner's ``lives_hint`` / ``time_left_hint`` every tick, exact (no HUD OCR);
* the level-start key is planned from the socket's board as soon as ``maze:levelPrepared`` arrives (the client holds
  the last press until ``levelStarted``), instead of reading the dimmed countdown board;
* the next game starts by the extension's button report (``autorestart.ScriptRestart``, game "maze"): no OCR loop,
  OCR only as a bounded fallback (v19.13 scan budget).

Fallback: when the feed drops (no tick for ``FEED_STALE_TICKS`` ticks in a running level, the extension never
connects, no game frames, or the dot counter shows a missed message) the session returns ``fallback`` and the app runs
the ordinary vision loop meanwhile; the socket keeps being read and recorded in the background, and script play
resumes as soon as a level is in sync again (``ready_to_resume``).
"""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .maze_state import MazeDirectState, ScriptMazeTracker

FRAME_TOKEN = "script-frame"              # the controller's "frame": never read (ScriptMazeTracker ignores it)
RESUME_REASON = "Script feed is back"
SCRIPT_INPUT_DELAY_MS = 90.0        # seed below the fastest tick (L5 ~132 ms; speed effect ~0.7x): horizon 0


class TickPhase:
    """v19b LATE_TICK_V19B: when will the NEXT server tick arrive, at the earliest?

    The server steps on a fixed clock (live: period = levelConfig.tick_ms within 0.1 ms); its tick messages reach the
    page 0-40 ms late (p90) and sometimes 100-200 ms late, followed by a catch-up tick a few ms behind. A key acts on
    the next step only if it is sent at least ~62 ms (page side) before that step's tick arrives (passive capture
    20261221T160109: margin >= 70 ms 100 % on time, 60-70 ms 78 %, < 50 ms ~0 %).
    The earliest arrival of tick i+1 is the lower envelope of (arrival - index * tick) over the last ``window``
    ticks, plus (i+1) * tick. Causal; resets per level."""

    def __init__(self, window: int = 8):
        self.window = window
        self.reset()

    def reset(self):
        self._off = []
        self.index = None
        self.tick_s = None

    def tick(self, index, at: float, tick_s: float):
        if index is None or not tick_s:
            return
        if self.index is not None and (index <= self.index or tick_s != self.tick_s):
            self._off = []                  # new level / restart: a new clock
        self.index, self.tick_s = int(index), float(tick_s)
        self._off = (self._off + [at - self.index * self.tick_s])[-self.window:]

    def delay(self) -> Optional[float]:
        """How late the newest tick arrived against the envelope (s), or None."""
        if not self._off:
            return None
        return self._off[-1] - min(self._off)

    def next_earliest(self) -> Optional[float]:
        if not self._off or self.index is None:
            return None
        return min(self._off) + (self.index + 1) * self.tick_s


@dataclass
class Outcome:
    kind: str                       # 'stop' | 'fallback' | 'switch'
    why: str = ""
    game: Optional[str] = None


class MazeScriptSession:
    FEED_STALE_TICKS = 6            # running level, no tick for this many tick periods ...
    FEED_STALE_MIN_S = 1.0          # ... and at least this long: the feed dropped
    STARTUP_GRACE_S = 8.0           # no extension connection / no game frame by then: vision plays meanwhile
    BETWEEN_LEVELS_S = 15.0         # levelEnded -> levelPrepared ~2.5 s, prepared -> started ~5 s (client timers)
    DISCONNECT_GRACE_S = 3.0        # the extension's worker reconnects within ~2 s
    UNSYNCED_GRACE_S = 0.4          # a dot-counter mismatch this old in a running level: vision plays
    RESUME_TICKS = 3                # resume script play after this many in-sync ticks of a running level
    RESUME_FRESH_S = 0.5            # ... the newest of them at most this old
    STALE_TICK_FRAC = 0.75          # a tick older than this part of a tick period gets no key (the next one will)
    CADENCE_WAIT_MAX_S = 0.1        # wait out the client's 70 / 100 ms throttle if the tick is still fresh after it
    # v19b SEND_WINDOW_V19B: a key
    # sent within ~60 ms (page side) of a tick turns on the next tick 100 % of the time, one sent 80 ms or later turns a
    # tick late 86-98 % of the time, while the planner assumes the next tick. On: a key goes out only inside
    # SEND_WINDOW_FRAC of a tick after the tick (39-51 ms bot side, + ~7 ms to the page), the throttle wait never runs
    # past it; later, the decision is rolled back and the next tick decides again. Off: STALE_TICK_FRAC (0.75).
    SEND_WINDOW_V19B = True
    SEND_WINDOW_FRAC = 0.3
    # v19b LATE_TICK_V19B: a tick that itself arrived late (TickPhase) leaves less than ONTIME_MARGIN_S before the
    # next tick's earliest arrival; a key sent then acts a tick late (one cell past the cell it was planned for). Its
    # decision is rolled back and the next tick (a catch-up, usually 10-60 ms away) decides. Never two such deferrals
    # in a row (a lasting delay shift must not silence the bot: the envelope adapts within TICK_PHASE_WINDOW ticks).
    LATE_TICK_V19B = True
    ONTIME_MARGIN_S = 0.075         # 62 ms page-side cut-off + ~10 ms bot tap -> page send
    TICK_PHASE_WINDOW = 8
    # v22 EXACT_V22: plan on every tick from the server's own cell,
    # two cells per step under speed, and send each turn ahead while it is still closed (the server keeps the key), so
    # a tick that arrives late no longer costs the turn. Send window: until ONTIME_MARGIN_S before the next step only.
    # A tick that is already too late for a key only updates the beliefs (its catch-up tick is ~10 ms away). False =
    # the vision controller's path (v19b).
    EXACT_V22 = True
    # v22 COAST_V22: a tick message COAST_S overdue (1 in 4 comes 100-220 ms late; the server itself is on time): the
    # key for the step after it is sent from the current plan, at the cell the server's rule says the player is on now.
    # At most one key per missing tick; the message, once here, corrects everything.
    COAST_V22 = True
    # Messages are dated by the page and need ~20 ms (p90 28) through the extension, so 45 ms is overdue; the key still
    # makes the next step at 130 ms a tick (limit: ONTIME_MARGIN_S before it).
    COAST_S = 0.045
    # v23 COAST2_V23: the same for a second late message in a row (turning back next to the one dot that stays failed on
    # exactly those: 8 of 11 early clears in 500 simulated levels).
    COAST2_V23 = True
    # v22 WAKE_V22: OFF, needs a live trial. In the captures the late ticks nearly vanish (31 % -> 0-3 %) when the page
    # has sent anything in the ~80 ms before the tick is due (Wi-Fi power saving is the likely cause). On: a tick
    # without a key gets one repeat of the current heading / held key WAKE_LEAD_S before the next step.
    WAKE_V22 = False
    WAKE_LEAD_S = 0.065
    # v22 PRIORITY_V22: OFF, unproven. The playing thread at QoS USER_INTERACTIVE with 1 ms GIL hand-offs (Snake's v18d
    # setting). A tick costs ~2 ms of CPU offline; the ~22 ms from page to key is mostly the way through the extension
    # (events are dated by the page), and 1 ms hand-offs were no faster next to a busy thread.
    PRIORITY_V22 = False
    SWITCH_INTERVAL_S = 0.001
    PREKEY = True                   # level-start key from levelPrepared (the client holds it until levelStarted)
    PREKEY_DELAY_S = 0.5
    STATUS_EVERY_S = 0.25

    def __init__(self, source, io=None, *, send_keys: bool = True, recorder=None, restarter=None,
                 clock: Callable[[], float] = time.monotonic, say: Callable[[str], None] = lambda s: None,
                 wrap: bool = True, input_delay_ms: float = SCRIPT_INPUT_DELAY_MS, auto: bool = False,
                 controller_factory: Optional[Callable] = None, allow_fallback: bool = True,
                 sleep: Callable[[float], None] = time.sleep, planner_factory: Optional[Callable] = None):
        self.source, self.io, self.send_keys = source, io, bool(send_keys)
        self.recorder, self.restarter, self.clock, self.say = recorder, restarter, clock, say
        self.sleep = sleep
        self.auto = bool(auto)
        self.allow_fallback = bool(allow_fallback)
        self.state = MazeDirectState(wrap=wrap)
        self.tracker = ScriptMazeTracker(self.state)
        self.input_delay_ms = input_delay_ms
        self.planner_factory = planner_factory
        self.pilot = None
        if self.EXACT_V22:
            from .maze_exact import ScriptPilot
            self.pilot = ScriptPilot(self.state)
        self._factory = controller_factory or self._controller
        from ..runtime import ContinuousController
        self.ctrl = ContinuousController(self._factory)
        self.ctrl.PREKEY = False        # the frame-reading countdown pre-key; script mode has its own (below)
        self.ctrl.suspend('Waiting for a Maze level', now=self.clock())
        self.lock = threading.RLock()
        self.started_at = clock()
        self.last_tap = None            # (monotonic time, Direction) of the last delivered key (client throttle)
        self.keys = 0
        self.deferred = 0
        self.stale_skipped = 0
        self.late_deferred = 0          # v19b LATE_TICK_V19B: decisions rolled back because the tick came late
        self._late_index = None         # tick index of the last such deferral (never two ticks in a row)
        self.phase = TickPhase(self.TICK_PHASE_WINDOW)
        self._wake_index = self._coast_index = None
        self._coast_n = 0               # overdue steps already coasted since tick _coast_index
        self.wakes = 0
        self.decisions = 0
        self.prekeys = 0
        self.rounds = []                # (level, total score, won) per finished game
        self.fallbacks = 0
        self.resumes = 0
        self._pending_tick = None       # arrival time of a tick not decided yet
        self._prekey_level = None
        self._unsynced_at = None
        self._gone_at = None
        self._paused = False
        self._status_at = -1e9
        self.last_status = ""
        self.last_reason = ""
        self.switch_to = None
        self._bg = None
        self._bg_stop = threading.Event()
        self._resync = False

    # -- controller --------------------------------------------------------------------------------------------
    def _controller(self):
        from ..controller import Controller
        # The same construction as the vision worker's Maze controller (app.DesktopWorker.run controller_factory),
        # with the socket tracker in the recogniser slot and the script input-delay seed.
        c = Controller(None, kind='maze', tracker=self.tracker, input_delay_ms=self.input_delay_ms,
                       transient_grace_ms=200, max_missed_steps=2, motion_tracking=True)
        c.script_pilot = self.pilot
        return c

    def _seed_timing(self):
        t = getattr(self.ctrl.current, 'timing', None)
        if t is not None and getattr(t, 'tick_ms', None) is None and self.state.tick_ms:
            fn = getattr(t, 'seed_tick', None)
            if fn is not None:
                fn(float(self.state.tick_ms))

    def _hints(self, now):
        from ..hud import apply_hints
        st = self.state
        apply_hints(self.ctrl, {'lives': st.lives, 'time_left': st.time_left_s(now)})

    # -- messages ----------------------------------------------------------------------------------------------
    def handle(self, ev, background: bool = False) -> Optional[str]:
        """One source event. In ``background`` (vision plays) only the state and the recording follow it."""
        with self.lock:
            if self.recorder is not None:
                try:
                    self.recorder.event(ev)
                except Exception:
                    pass
            m = ev.msg
            if ev.outgoing:
                return None
            name = self.state.feed(m, ev.at)
            if name is None:
                return None
            if name == 'maze:tick':
                idx = m.get('tickIndex') if isinstance(m, dict) else None
                self.phase.tick(idx if isinstance(idx, (int, float)) else self.state.tick_seq, ev.at,
                                (self.state.tick_ms or 160.0) / 1000.0)
                if self.pilot is not None:
                    self.pilot.on_tick(self.phase.index)
            elif name == 'maze:playerCaught' and self.pilot is not None:
                self.pilot.life()
            elif name == 'maze:levelPrepared':
                self.phase.reset()
                if self.pilot is not None:
                    self.pilot.life(self.state.player)
                self._late_index = None
            if background:
                if name == 'maze:levelPrepared':
                    self._resync = True
                return name
            if name == 'maze:tick':
                self._pending_tick = ev.at
            elif name == 'maze:levelPrepared':
                self._level_prepared(ev.at)
            elif name == 'maze:playerCaught':
                self.ctrl.invalidate_view('Caught · waiting for the respawn', now=ev.at)
                self._status(f'Caught · {self.state.lives} lives left', force=True)
            elif name == 'maze:levelEnded':
                self._level_ended(ev.at)
            elif name == 'sessionReplaced':
                if self.restarter is not None:
                    self.restarter.cancel(ev.at, 'session replaced')
                self._status('The game was opened elsewhere (session replaced)', force=True)
            elif name == 'levelBlocked':
                if self.restarter is not None:
                    self.restarter.cancel(ev.at, 'level blocked')
                self._status('Game blocked: ' + str(m.get('message') or '')[:80], force=True)
            elif name in ('levelPrepared', 'gameTick') and self.auto and not str(name).startswith('maze:'):
                self.switch_to = 'flow'
            return name

    def _level_prepared(self, at):
        st = self.state
        if st.level == 1:
            self.ctrl.new_round(now=at)     # a new game: fresh controller, planner and history (vision: restart)
            self.ctrl.PREKEY = False
        else:
            self.ctrl.invalidate_view(f'Level {st.level} prepared', now=at)
        self._prekey_level = None
        if self.restarter is not None:
            msg = self.restarter.level_prepared(at)
            if msg:
                self._status(msg, force=True)
        self._status(f'Level {st.level} prepared · {st.cols}x{st.rows} · {len(st.pellets)} pellets · '
                     f'tick {st.tick_ms:.0f} ms', force=True)

    def _level_ended(self, at):
        st = self.state
        msg = st.end_msg or {}
        if st.phase == 'over':
            won = msg.get('winner') == 1 and msg.get('gameFinished', True) is not False
            self.rounds.append((msg.get('level', st.level), st.total_score, bool(won)))
            if self.recorder is not None and hasattr(self.recorder, 'note'):
                self.recorder.note(at, 'maze_game_over', level=msg.get('level', st.level),
                                   total=st.total_score, won=bool(won), reason=msg.get('reason'))
            if self.restarter is not None:
                self.restarter.round_over(at, won)
            self._status(f"Game over ({msg.get('reason') or ('cleared' if won else 'ended')}) · score "
                         f"{st.total_score}", force=True)
        else:
            self._status(f'Level {st.level - 1} done · score {st.total_score} · next level {st.level}', force=True)

    # -- decisions ---------------------------------------------------------------------------------------------
    def decide(self) -> Optional[object]:
        """Decide on the newest undecided tick (one decision per tick). Returns the controller's Decision or None."""
        with self.lock:
            at, self._pending_tick = self._pending_tick, None
            st = self.state
            if at is None or st.phase != 'running' or not st.synced:
                return None
            now = self.clock()
            if self.io is not None and self.send_keys:
                if self.io.emergency_pressed():
                    return None
                if not self.io.frontmost():
                    if not self._paused:
                        self.ctrl.invalidate_view('Chrome is not in front', now=now)
                        self._paused = True
                    self._status('Paused · return to Chrome to resume')
                    return None
            self._paused = False
            self._seed_timing()
            try:
                self.ctrl.active._ensure_maze_planner()     # so the hints below reach this tick's decision
            except Exception:
                pass
            self._hints(at)
            from ..dispatch import cadence_ok, defer_command, flow_tap, should_send
            if self.pilot is not None:
                deadline, late = self.send_deadline(at, (st.tick_ms or 160.0) / 1000.0)
                self.pilot.plan_ok = not (late and self.clock() > deadline)
                if not self.pilot.plan_ok:
                    self.late_deferred += 1
                    self._late_index = self.phase.index
                    self._note(now, 'maze_late_tick', delay_ms=round(1000.0 * (self.phase.delay() or 0.0), 1))
            result = self.ctrl.process(FRAME_TOKEN, now=at)
            self.decisions += 1
            self.last_reason = result.reason
            send = (should_send(self.ctrl, result) if self.pilot is None else
                    result.plan is not None and not result.stop and not self.ctrl.recovering
                    and self.pilot.want is not None and result.plan.direction is self.pilot.want)
            if not self.send_keys or self.io is None or not send:
                self._status(self._line(result.reason))
                return result
            d = result.plan.direction
            tick_s = (st.tick_ms or 160.0) / 1000.0
            now = self.clock()
            deadline, late = self.send_deadline(at, tick_s)
            if now > deadline:
                if late:
                    self.late_deferred += 1
                    self._late_index = self.phase.index
                    self._note(now, 'maze_late_tick', delay_ms=round(1000.0 * (self.phase.delay() or 0.0), 1),
                               key=d.value[0])
                else:
                    self.stale_skipped += 1
                defer_command(self.ctrl, d, now)       # roll back: the next tick decides again
                return result
            if not cadence_ok(self.last_tap, d, now):
                from ..dispatch import MIN_CHANGE_S, MIN_SAME_S
                gap = now - self.last_tap[0]
                need = (MIN_SAME_S if d == self.last_tap[1] else MIN_CHANGE_S) - gap + 0.002
                if need <= self.CADENCE_WAIT_MAX_S and now + need <= deadline:
                    self.sleep(max(0.0, need))
                    now = self.clock()
                else:
                    self.deferred += 1
                    defer_command(self.ctrl, d, now)
                    return result
            if not flow_tap(self.io, d, 'maze'):
                self.ctrl.suspend('Input target changed', now=now)
                return result
            self.last_tap = (self.clock(), d)
            self.ctrl.command_sent(d, now=now)
            if self.pilot is not None:
                nxt = self.phase.next_earliest()
                self.pilot.sent(d, self.phase.index, late=nxt is not None and now > nxt - self.ONTIME_MARGIN_S)
            self.keys += 1
            if self.recorder is not None:
                try:
                    self.recorder.key(d.value[0], self.last_tap[0], result.reason)
                except Exception:
                    pass
            self._status(self._line(f'{d.value}: {result.reason}'))
            return result

    def send_deadline(self, at: float, tick_s: float):
        """(latest send time for a key decided on the tick that arrived at ``at``, the deadline is the late-tick one).

        Off switches: ``at + STALE_TICK_FRAC * tick``. SEND_WINDOW_V19B: ``at + SEND_WINDOW_FRAC * tick``.
        LATE_TICK_V19B: also no later than ONTIME_MARGIN_S before the next tick's earliest arrival, unless the
        previous tick was already deferred for that (``_late_index``)."""
        frac = self.SEND_WINDOW_FRAC if self.SEND_WINDOW_V19B else self.STALE_TICK_FRAC
        deadline = at + frac * tick_s
        idx = self.phase.index
        if self.pilot is not None and self.phase.next_earliest() is not None:
            deadline = max(deadline, self.phase.next_earliest() - self.ONTIME_MARGIN_S)     # v22: the server's own limit
        if self.LATE_TICK_V19B and not (idx is not None and self._late_index is not None
                                        and idx - 1 <= self._late_index <= idx):
            nxt = self.phase.next_earliest()
            if nxt is not None:
                late_by = nxt - self.ONTIME_MARGIN_S
                if late_by < deadline or (self.pilot is not None and late_by <= deadline):
                    return late_by, True
        return deadline, False

    def _poll_s(self) -> float:
        """Wait for messages at most until an overdue tick must be coasted."""
        nxt = self.phase.next_earliest()
        if self.pilot is None or not self.COAST_V22 or nxt is None:
            return 0.02
        done = self._coast_n if self._coast_index == self.phase.index else 0
        if done >= (2 if self.COAST2_V23 else 1):
            return 0.02
        left = nxt + done * self.phase.tick_s + self.COAST_S - self.clock()
        return min(0.02, max(0.002, left)) if left > -0.05 else 0.02

    def coast_tick(self) -> bool:
        """v22 COAST_V22: see the switch. True when a key went out."""
        st, p, nxt, idx = self.state, self.pilot, self.phase.next_earliest(), self.phase.index
        if (not self.COAST_V22 or p is None or not self.send_keys or self.io is None or nxt is None or st.paused
                or st.phase != 'running' or self._pending_tick is not None or self.ctrl.recovering):
            return False
        done = self._coast_n if self._coast_index == idx else 0
        m = 2 if self.COAST2_V23 and self.clock() >= nxt + self.phase.tick_s + self.COAST_S else 1
        due = nxt + (m - 1) * self.phase.tick_s
        if done >= m or not due + self.COAST_S <= self.clock() <= due + self.phase.tick_s - self.ONTIME_MARGIN_S + 0.005:
            return False
        from ..dispatch import cadence_ok, flow_tap
        self._coast_index, self._coast_n = idx, m
        with self.lock:
            d = p.coast(idx) if m == 1 else p.coast(idx, m)
            now = self.clock()
            if (d is None or self.io.emergency_pressed() or not self.io.frontmost()
                    or not cadence_ok(self.last_tap, d, now) or not flow_tap(self.io, d, 'maze')):
                return False
            self.last_tap = (self.clock(), d)
            self.ctrl.command_sent(d, now=now)
            p.sent(d, idx + m - 1, late=True)       # acts on the step after the missing one
            self.keys += 1
            if self.recorder is not None:
                try:
                    self.recorder.key(d.value[0], self.last_tap[0], 'coast: tick message late')
                except Exception:
                    pass
        return True

    def wake_tick(self) -> bool:
        """v22 WAKE_V22 (off): see the switch. The repeated key is what the server already does or holds: a no-op."""
        st, p, nxt = self.state, self.pilot, self.phase.next_earliest()
        if (not self.WAKE_V22 or p is None or not self.send_keys or self.io is None or nxt is None or st.paused
                or st.phase != 'running' or self._wake_index == self.phase.index
                or not nxt - self.WAKE_LEAD_S <= self.clock() < nxt):
            return False
        from .maze_state import DIRECTION
        from ..dispatch import cadence_ok, flow_tap
        d = p.q or DIRECTION.get(st.server_dir or '')
        self._wake_index = self.phase.index
        with self.lock:
            now = self.clock()
            if (d is None or self.io.emergency_pressed() or not self.io.frontmost()
                    or not cadence_ok(self.last_tap, d, now) or not flow_tap(self.io, d, 'maze')):
                return False
            self.last_tap = (self.clock(), d)
            self.wakes += 1
        return True

    def prekey_tick(self, now: Optional[float] = None) -> Optional[object]:
        """Level start: once per level, PREKEY_DELAY_S after levelPrepared and before levelStarted, press the
        planned first move (own planner instance, as the vision countdown pre-key; never tracked)."""
        st = self.state
        if (not self.PREKEY or not self.send_keys or self.io is None or st.phase != 'prepared' or not st.synced
                or self._prekey_level == (st.game_no, st.level) or st.prepared_at is None):
            return None
        now = self.clock() if now is None else now
        if now - st.prepared_at < self.PREKEY_DELAY_S:
            return None
        with self.lock:
            if self.io.emergency_pressed() or not self.io.frontmost():
                return None                 # tried again on the next loop while the countdown lasts
            self._prekey_level = (st.game_no, st.level)
            state = st.maze_state(now)
            if state is None:
                return None
            if self.planner_factory is not None:
                pl = self.planner_factory()
            else:
                from ..v14_planner import V14MazePlanner
                pl = V14MazePlanner()
            san = getattr(pl, 'sanitize', None)
            if san is not None:
                try:
                    state = san(state, now)
                except Exception:
                    pass
            try:
                plan = pl.choose(state)
            except Exception:
                return None
            d = getattr(plan, 'direction', None)
            if d is None or not state.passable(state.neighbor(state.player, d)):
                return None
            from ..dispatch import cadence_ok, flow_tap
            if not cadence_ok(self.last_tap, d, now) or not flow_tap(self.io, d, 'maze'):
                return None
            self.last_tap = (self.clock(), d)
            self.prekeys += 1
            if self.pilot is not None:
                self.pilot.sent(d, None)
            if self.recorder is not None:
                try:
                    self.recorder.key(d.value[0], self.last_tap[0], 'level-start pre-key: ' + plan.reason)
                except Exception:
                    pass
            self._status(f'Level {st.level} start key {d.value} (held by the game until Go)', force=True)
            return plan

    # -- health / fallback -------------------------------------------------------------------------------------
    def health(self, now: Optional[float] = None) -> Optional[str]:
        """None while script play is possible, else why vision should play now."""
        now = self.clock() if now is None else now
        st, src = self.state, self.source
        meta = getattr(src, 'meta', None) or {}
        if st.phase == 'running':
            tick_s = (st.tick_ms or 160.0) / 1000.0
            last = st.tick_at if st.tick_at is not None else st.started_at
            limit = max(self.FEED_STALE_MIN_S, self.FEED_STALE_TICKS * tick_s)
            if last is not None and now - last > limit and meta.get('vis') != 'hidden':
                return f'no game ticks for {now - last:.1f} s'
            if not st.synced:
                if self._unsynced_at is None:
                    self._unsynced_at = now
                if now - self._unsynced_at >= self.UNSYNCED_GRACE_S:
                    return 'out of sync: ' + st.sync_reason
            else:
                self._unsynced_at = None
        elif st.phase == 'idle' and now - self.started_at > self.STARTUP_GRACE_S:
            clients = getattr(src, 'clients', None)
            frames = getattr(src, 'frames', None)
            if clients is not None and clients <= 0:
                return 'the extension is not connected'
            if frames is not None and frames == 0:
                return 'no game frames (reload the game page after loading the extension)'
            if st.messages == 0:
                return 'no Maze messages yet'
        elif st.phase in ('prepared', 'ended'):
            last = st.last_msg_at
            if last is not None and now - last > self.BETWEEN_LEVELS_S:
                return f'no game messages for {now - last:.0f} s between levels'
        clients = getattr(src, 'clients', None)
        if clients is not None and clients <= 0 and st.phase != 'idle':
            if self._gone_at is None:
                self._gone_at = now
            if now - self._gone_at > self.DISCONNECT_GRACE_S:
                return 'the extension disconnected'
        else:
            self._gone_at = None
        return None

    def ready_to_resume(self) -> bool:
        """True when a running level is in sync with fresh ticks (vision fallback hands back)."""
        with self.lock:
            st = self.state
            if not st.synced or st.phase != 'running' or st.tick_at is None:
                return False
            if st.tick_seq < self.RESUME_TICKS or self.clock() - st.tick_at > self.RESUME_FRESH_S:
                return False
            return True

    def start_background(self):
        """Vision plays: keep reading (state + recording) on a thread."""
        self.stop_background()
        self._bg_stop.clear()

        def run():
            while not self._bg_stop.is_set():
                try:
                    for ev in self.source.poll(0.05):
                        self.handle(ev, background=True)
                except Exception:
                    self._bg_stop.wait(0.2)
        self._bg = threading.Thread(target=run, name='maze-script-bg', daemon=True)
        self._bg.start()

    def stop_background(self):
        t, self._bg = self._bg, None
        if t is not None:
            self._bg_stop.set()
            t.join(timeout=1.0)

    def resumed(self, now: Optional[float] = None):
        """Script play takes over again: a fresh controller for a new game seen meanwhile, else a clean recovery."""
        now = self.clock() if now is None else now
        with self.lock:
            self.resumes += 1
            if self._resync and self.state.level == 1:
                self.ctrl.new_round(now=now)
                self.ctrl.PREKEY = False
            else:
                self.ctrl.invalidate_view('Resumed from vision', now=now)
            self._resync = False
            self._unsynced_at = None
            self._pending_tick = None
            self._prekey_level = (self.state.game_no, self.state.level)
            self._note(now, 'maze_resume')

    # -- loop --------------------------------------------------------------------------------------------------
    def play(self, cancel) -> Outcome:
        """Until cancelled, a game switch (Auto mode) or a fallback. Polls, decides once per tick, restarts."""
        if not self.PRIORITY_V22:
            return self._play(cancel)
        prev = None
        try:
            from ..native import set_thread_qos_interactive
            set_thread_qos_interactive()            # this thread only; a no-op off macOS or on failure
            prev = sys.getswitchinterval()
            sys.setswitchinterval(self.SWITCH_INTERVAL_S)
        except Exception:
            pass
        try:
            return self._play(cancel)
        finally:
            if prev is not None:
                sys.setswitchinterval(prev)

    def _play(self, cancel) -> Outcome:
        last_meta = 0.0
        while not cancel.is_set():
            if self.io is not None and self.send_keys and self.io.emergency_pressed():
                return Outcome('stop', 'Escape pressed')
            for ev in self.source.poll(self._poll_s()):
                self.handle(ev)
            if self.switch_to is not None:
                return Outcome('switch', 'Detected Snake · switching', self.switch_to)
            if self._pending_tick is not None:
                self.decide()
            self.prekey_tick()
            self.coast_tick()
            self.wake_tick()
            if self.restarter is not None:
                try:
                    msg = self.restarter.tick(cancel.is_set)
                except Exception as exc:
                    msg = f'Auto restart error ({type(exc).__name__})'
                if msg:
                    self._status(msg, force=True)
            now = self.clock()
            if self.allow_fallback:
                why = self.health(now)
                if why is not None:
                    self.fallbacks += 1
                    self._note(now, 'maze_fallback', why=why)
                    return Outcome('fallback', why)
            if now - last_meta > 1.0:
                last_meta = now
                if self.state.phase == 'idle':
                    self._status(f'Script mode (Maze) · {getattr(self.source, "status", "")} · waiting for a level')
        return Outcome('stop', 'Stopped')

    # -- status ------------------------------------------------------------------------------------------------
    def _line(self, reason: str) -> str:
        st = self.state
        tl = st.time_left_s(self.clock())
        clock = f' · {tl:.0f} s' if tl is not None else ''
        return f'Script · L{st.level} · lives {st.lives} · score {st.total_score}{clock} · {reason[:70]}'

    def _status(self, text: str, force: bool = False):
        now = self.clock()
        if text == self.last_status or (not force and now - self._status_at < self.STATUS_EVERY_S):
            return
        self.last_status, self._status_at = text, now
        try:
            self.say(text)
        except Exception:
            pass

    def _note(self, at, what, **fields):
        if self.recorder is not None and hasattr(self.recorder, 'note'):
            try:
                self.recorder.note(at, what, **fields)
            except Exception:
                pass

    def close(self):
        self.stop_background()


# -- passive capture (Maze played by vision) -----------------------------------------------------------------------
class PassiveCapture:
    """While Maze plays by VISION: open the bridge and record every game-socket frame the extension forwards, so an
    ordinary vision game is also a full Maze capture. Read-only, no decisions, no keys. ``start`` returns None
    when the bridge port is busy (another bot) or the switch is off."""
    ENABLED = True

    def __init__(self, source, recorder):
        self.source, self.recorder = source, recorder
        self.state = MazeDirectState()
        self.frames = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, name='maze-capture', daemon=True)

    @classmethod
    def start(cls, port: Optional[int] = None, directory=None):
        if not cls.ENABLED:
            return None
        from .sources import BRIDGE_PORT, BridgeSource, Recorder
        try:
            src = BridgeSource(port=BRIDGE_PORT if port is None else port)
        except OSError:
            return None
        try:
            d = directory if directory is not None else _recordings_dir()
            d.mkdir(parents=True, exist_ok=True)
            rec = Recorder(d / time.strftime('%Y%m%dT%H%M%S-maze-capture.jsonl'))
        except OSError:
            src.close()
            return None
        cap = cls(src, rec)
        cap._t.start()
        return cap

    def _run(self):
        while not self._stop.is_set():
            try:
                for ev in self.source.poll(0.1):
                    self.recorder.event(ev)
                    self.frames += 1
                    if not ev.outgoing:
                        self.state.feed(ev.msg, ev.at)
            except Exception:
                self._stop.wait(0.2)

    def stop(self):
        self._stop.set()
        if self._t.is_alive():
            self._t.join(timeout=1.0)
        for o in (self.source, self.recorder):
            try:
                o.close()
            except Exception:
                pass


def _recordings_dir():
    from ..appinfo import settings_path
    return settings_path().parent / 'direct'


# -- the app worker's entry ----------------------------------------------------------------------------------------
def run_maze_script(send_keys: bool, transport: str, cancel, publish: Callable[[str], None], *,
                    make_io: Optional[Callable] = None, record: bool = True, built=None, roi=None,
                    restarter=None, vision: Optional[Callable] = None, auto: bool = False, wrap: bool = True,
                    session_kw: Optional[dict] = None) -> Outcome:
    """Maze script mode until Stop. ``vision(resume)``: runs the vision loop until it returns; ``resume()`` says
    when script play can take over again (it must return ``RESUME_REASON`` then). ``built``: (source, io) for tests.
    Returns the final Outcome ('stop' or 'switch')."""
    from .sources import BRIDGE_PORT, CDP_PORT, BridgeSource, CDPSource, Recorder
    if cancel.is_set():
        return Outcome('stop', 'Stopped')       # nothing opened, no key path built
    try:
        if built is not None:
            src, io = built
        else:
            src = CDPSource(port=CDP_PORT) if transport == 'cdp' else BridgeSource(port=BRIDGE_PORT)
            io = None
            if send_keys:
                if make_io is None:
                    from ..native import DesktopIO
                    make_io = DesktopIO
                io = make_io()
    except OSError as exc:
        if vision is not None:
            publish(f'Script mode unavailable ({exc}) · playing by vision')
            r = vision(None)
            return Outcome('stop', r or 'Stopped')
        return Outcome('stop', f'Bridge port {BRIDGE_PORT} busy ({exc}); is another Arena Bot running?')
    rec = None
    if record:
        try:
            d = _recordings_dir()
            d.mkdir(parents=True, exist_ok=True)
            rec = Recorder(d / time.strftime('%Y%m%dT%H%M%S-maze.jsonl'))
        except OSError:
            rec = None
    if restarter is None and built is None and send_keys and io is not None:
        try:
            from .app_glue import build_restarter
            restarter = build_restarter(None, lambda: io, roi, meta=lambda: getattr(src, 'meta', None) or {},
                                        game='maze')
        except Exception as exc:
            publish(f'Auto restart unavailable ({type(exc).__name__}) · press "Începe din nou" after each game')
            restarter = None
    sess = MazeScriptSession(src, io, send_keys=send_keys, recorder=rec, restarter=restarter, say=publish,
                             wrap=wrap, auto=auto, allow_fallback=vision is not None, **(session_kw or {}))
    publish(f'Script mode (Maze, {transport}) · {getattr(src, "status", "")}')
    try:
        while not cancel.is_set():
            out = sess.play(cancel)
            if out.kind != 'fallback' or vision is None:
                return out
            publish(f'Script feed: {out.why} · playing by vision until it is back')
            sess.start_background()
            try:
                reason = vision(sess.ready_to_resume)
            finally:
                sess.stop_background()
            if reason != RESUME_REASON:
                return Outcome('stop', reason or 'Stopped')
            sess.resumed()
            publish('Script feed is back · playing from the game\'s messages')
        return Outcome('stop', 'Stopped')
    finally:
        sess.close()
        for o in (src, rec):
            try:
                o and o.close()
            except Exception:
                pass
