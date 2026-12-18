"""v19.11: script mode starts the next round by itself.

The click is the vision bot's own restart path (arena_bot/restart.py ``RestartAutomation``): an on-device OCR scan of
the screen for the result card's "Începe din nou" (or the Snake page's "Începe acum"), two stable sightings, then one
ordinary left click at the button through ``native.DesktopIO.click``. That click keeps every guard: the emergency key,
Chrome in front, the hit-test window under the point, at most two clicks per screen. Nothing is sent on the game
socket and no page script is run.

What script mode changes is *when* it looks. Vision infers the round end from a lost board; here the server says it:
``levelEnded`` without ``nextLevel`` arms the scan (the client shows the result card 2 s after a death, at once after
a clear: ``onLose``, L1440). The next round's ``levelPrepared`` disarms it
(the card's click remounts the game, which opens a new socket and prepares level 1; live, the board shows 6-7.6 s
after the click, the game's own countdown). ``sessionReplaced`` disarms without a click: the game is open elsewhere.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

from ..restart import RestartAutomation, RestartGate

CLICK_TEXT = "Începe din nou"


class _RoundBoard:
    """The few controller attributes RestartAutomation.tick reads, driven by the socket instead of a capture."""

    def __init__(self):
        self.state = None          # not None once the next round's levelPrepared arrived (board ready)
        self.recovering = True     # between rounds: RestartAutomation scans for the button
        self.new_rounds = 0
        self.fresh_plans = 0

    def new_round(self, now=None):
        self.new_rounds += 1

    def request_fresh_plan(self):
        self.fresh_plans += 1

    def invalidate_view(self, reason, now=None):
        pass


class ScriptButtonScan(RestartAutomation):
    """RestartAutomation for script mode. With no board region known (``roi`` None: no vision calibration), only the
    whole-window scan runs, and it needs the game-over context next to the button (restart_vision)."""

    def __init__(self, **kw):
        super().__init__(**kw)
        if self.game:
            self._detector_kw = {'game': self.game}     # also for an injected detector (tests)

    def _find(self, io, roi, now):
        if roi is not None:
            return super()._find(io, roi, now)
        if self.detector is None:
            from ..restart_vision import find_game_button
            self.detector = find_game_button
            self._detector_kw = {'game': self.game} if self.game else {}
            if self.reader is None:
                from ..platform.ocr import default_text_reader
                self.reader = default_text_reader()
        if now < self.next_full and not self.gate.visible:
            return None
        self.next_full = now + 2.
        candidates = []
        for display in getattr(io, 'displays', lambda: [])():
            bounds = tuple(round(v) for v in (display.x, display.y, display.width, display.height))
            frame = io.capture(bounds, native=True)
            found = self.detector(frame, reader=self.reader, require_context=True, **self._detector_kw)
            if found is not None:
                candidates.append(self._target(found, frame, bounds))
        return candidates[0] if len(candidates) == 1 else None


def _valid_roi(roi):
    try:
        r = tuple(float(v) for v in roi)
    except (TypeError, ValueError):
        return None
    if len(r) != 4 or not all(math.isfinite(v) for v in r) or r[2] <= 0 or r[3] <= 0:
        return None
    return tuple(int(round(v)) for v in r)


class ScriptRestart:
    """Armed by ``round_over``, polled by ``tick`` from the script loop, disarmed by ``level_prepared``."""

    AUTO_RESTART = True             # kill switch (False: the user presses "Începe din nou", as in direct-v1)
    CARD_DELAY_S = 1.0              # the result card shows 2 s after a death (at once after a clear)
    NOTICE_S = 45.0                 # armed this long with no new round: ask the user to press the button

    def __init__(self, io, roi=None, automation: Optional[RestartAutomation] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.io = io
        self.roi = _valid_roi(roi) if roi is not None else None
        self.auto = automation if automation is not None else ScriptButtonScan(enabled=True, game='flow')
        self.clock = clock
        self.board = _RoundBoard()
        self.armed_at: Optional[float] = None
        self.won = False
        self.clicks = 0
        self.rounds_started = 0
        self.noticed = False
        self.log = []               # (at, what)

    @property
    def armed(self) -> bool:
        return self.armed_at is not None

    def round_over(self, at: float, won: bool = False) -> None:
        if not self.AUTO_RESTART or self.armed:
            return
        self.armed_at, self.won, self.noticed = at, bool(won), False
        self.board = _RoundBoard()
        self.auto.gate = RestartGate()
        self.auto.next_scan = self.auto.next_full = -math.inf
        self.log.append((at, 'armed'))

    def level_prepared(self, at: float) -> Optional[str]:
        """The next round is being prepared (whoever clicked): stop looking."""
        if not self.armed:
            return None
        self.armed_at = None
        self.board.state = True
        self.board.recovering = False
        self.rounds_started += 1
        self.log.append((at, 'new round'))
        return 'New round · level 1 prepared'

    def cancel(self, at: float, why: str) -> None:
        if self.armed:
            self.armed_at = None
            self.log.append((at, 'cancelled: ' + why))

    def tick(self, cancelled: Callable[[], bool] = lambda: False, now: Optional[float] = None) -> Optional[str]:
        """One step while armed (the OCR scan runs at most every 0.5 s). Returns a status message or None."""
        if not self.armed:
            return None
        now = self.clock() if now is None else now
        if now - self.armed_at < (0.0 if self.won else self.CARD_DELAY_S):
            return None
        try:
            u = self.auto.tick(self.io, self.board, self.roi, cancelled=cancelled, now=now)
        except Exception as exc:          # OCR / capture unavailable: leave the restart to the user
            self.armed_at = None
            self.log.append((now, f'error: {type(exc).__name__}'))
            return f'Auto restart unavailable ({type(exc).__name__}: {exc}) · press "{CLICK_TEXT}"'
        if u.clicked:
            self.clicks += 1
            self.log.append((now, 'clicked'))
        msg = u.message
        if not msg and u.block_inputs and not self.io.frontmost():
            msg = f'Auto restart waits for Chrome in front · or press "{CLICK_TEXT}"'
        if not self.noticed and now - self.armed_at > self.NOTICE_S:
            self.noticed = True
            msg = f'No new round after {int(self.NOTICE_S)} s · press "{CLICK_TEXT}" to continue'
        return msg or None
