"""v19.11: script mode starts the next round by itself.

The click is the vision bot's own restart path (arena_bot/restart.py ``RestartAutomation``): an on-device OCR scan of
the screen for the result card's "Începe din nou" (or the Snake page's "Începe acum"), two stable sightings, then one
ordinary left click at the button through ``native.DesktopIO.click``. That click keeps every guard: the emergency key,
Chrome in front, the hit-test window under the point, at most two clicks per screen. Nothing is sent on the game
socket and no page script is run.

What script mode changes is *when* it looks. Vision infers the round end from a lost board; here the server says it:
``levelEnded`` without ``nextLevel`` arms the scan (the client shows the result card 2 s after a death, at once after
a clear). The next round's ``levelPrepared`` disarms it
(the card's click remounts the game, which opens a new socket and prepares level 1; live, the board shows 6-7.6 s
after the click, the game's own countdown). ``sessionReplaced`` disarms without a click: the game is open elsewhere.

v19.13:
* SCAN_BUDGET_V1913: at most MAX_SCANS scans per round end (about 20 s of 0.5 s scans; live median about 8), then it
  stops with a status line. The next round end arms it again.
* ScriptButtonScan.WINDOW_ONLY_V1913: no whole-display grabs. The quick scan (calibrated board region) and the 2 s
  wider scan read only the front Chrome window's rectangle (window metadata, no capture, gives the rectangle).
* PAGE_BUTTON_V1913 (extension 1.2.0): the page reports the visible button's rectangle, its viewport size and
  devicePixelRatio in its status message (read from the DOM; nothing is clicked or sent by the page). The bot maps it
  to screen points with the Chrome window's rectangle and clicks with the same native click and guards. No capture at
  all. OCR (above) only for an older extension, an unusable mapping, or a click that left the button on the page.
  The page's "no attempts left" card stops the restart.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional, Tuple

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


def front_window_rect(io) -> Optional[Tuple[int, int, int, int]]:
    """The front Chrome window's global rectangle (points), from window metadata (no capture); None when unknown or
    Chrome is not in front. Fakes may provide ``io.target_window_bounds()``."""
    own = getattr(io, 'target_window_bounds', None)
    if own is not None:
        r = own()
        return tuple(int(round(v)) for v in r[:4]) if r else None
    try:
        from ..app import front_target_window       # the live app has it loaded already
        r = front_target_window(io)
    except Exception:
        return None
    return tuple(int(round(v)) for v in r[:4]) if r else None


def _clip(rect, box):
    x, y, w, h = rect
    bx, by, bw, bh = box
    x0, y0, x1, y1 = max(x, bx), max(y, by), min(x + w, bx + bw), min(y + h, by + bh)
    return (x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None


class ScriptButtonScan(RestartAutomation):
    """RestartAutomation for script mode. With no board region known (``roi`` None: no vision calibration), only the
    whole-window scan runs, and it needs the game-over context next to the button (restart_vision).
    v19.13 WINDOW_ONLY_V1913: every grab is clipped to the front Chrome window; no whole-display grab."""

    WINDOW_ONLY_V1913 = True

    def __init__(self, window_rect: Optional[Callable] = None, **kw):
        super().__init__(**kw)
        self.window_rect = window_rect or front_window_rect
        if self.game:
            self._detector_kw = {'game': self.game}     # also for an injected detector (tests)

    def _detector_ready(self):
        if self.detector is None:
            from ..restart_vision import MacTextReader, find_game_button
            self.detector = find_game_button
            self._detector_kw = {'game': self.game} if self.game else {}
            if self.reader is None:
                self.reader = MacTextReader()

    def _window_bounds(self, io):
        """The front Chrome window's rectangle clipped to the display it is on (most of it), or None."""
        win = self.window_rect(io)
        if not win:
            return None
        best = None
        for d in getattr(io, 'displays', lambda: [])():
            c = _clip(win, tuple(round(v) for v in (d.x, d.y, d.width, d.height)))
            if c is not None and (best is None or c[2] * c[3] > best[2] * best[3]):
                best = c
        return best

    def _find(self, io, roi, now):
        if self.WINDOW_ONLY_V1913:
            return self._find_window(io, roi, now)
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

    def _find_window(self, io, roi, now):
        """v19.13: the quick board-region scan, then (every 2 s) the front Chrome window; nothing outside it."""
        from ..restart import scan_roi
        self._detector_ready()
        win = self._window_bounds(io)
        if win is None:
            return None                     # no front Chrome window known: no capture at all
        candidates = []
        if roi is not None:
            rx, ry, rw, rh = scan_roi(roi, win, self.game)
            quick = _clip((rx - 20, ry - 35, rw + 40, rh + 105), win)
            if quick is not None:
                frame = io.capture(quick, native=True)
                found = self.detector(frame, reader=self.reader, require_context=False, **self._detector_kw)
                if found is not None:
                    return self._target(found, frame, quick)
        if now < self.next_full and not self.gate.visible:
            return None
        self.next_full = now + 2.
        frame = io.capture(win, native=True)
        found = self.detector(frame, reader=self.reader, require_context=True, **self._detector_kw)
        return self._target(found, frame, win) if found is not None else None


def page_point(btn, win) -> Optional[Tuple[float, float]]:
    """v19.13 PAGE_BUTTON_V1913: the global point (points) of the centre of the button the page reported, or None
    when the mapping is not trustworthy. ``btn``: {x, y, w, h} (CSS px, viewport), iw / ih (viewport CSS size), dpr.
    ``win``: the Chrome window's rectangle (points). The viewport spans the window's width and sits at its bottom
    (the toolbar is above it); CSS px -> points = window width / innerWidth (the page zoom), checked against
    devicePixelRatio (= page zoom x the display's backing scale 1, 2 or 3) and the toolbar's height."""
    try:
        x, y, w, h = (float(btn[k]) for k in ('x', 'y', 'w', 'h'))
        iw, ih = float(btn['iw']), float(btn['ih'])
        wx, wy, ww, wh = (float(v) for v in win[:4])
    except (KeyError, TypeError, ValueError):
        return None
    if iw <= 0 or ih <= 0 or ww <= 0 or wh <= 0 or w <= 0 or h <= 0:
        return None
    zoom = ww / iw
    if not 0.25 <= zoom <= 5.0:
        return None
    dpr = btn.get('dpr')
    if isinstance(dpr, (int, float)) and dpr > 0:
        if min(abs(dpr / zoom - k) for k in (1.0, 2.0, 3.0)) > 0.08:
            return None                     # a side panel (DevTools) or an odd zoom: the width does not match
    toolbar = wh - ih * zoom
    if not -2.0 <= toolbar <= 200.0:
        return None
    cx, cy = x + w / 2.0, y + h / 2.0
    if not (0.0 <= cx <= iw and 0.0 <= cy <= ih):
        return None                         # off screen (scrolled away)
    return (wx + cx * zoom, wy + toolbar + cy * zoom)


def _btn_key(btn):
    if not isinstance(btn, dict):
        return None
    try:
        return tuple(int(round(float(btn[k]))) for k in ('x', 'y', 'w', 'h', 'iw', 'ih'))
    except (KeyError, TypeError, ValueError):
        return None


_OCR = object()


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
    SCAN_BUDGET_V1913 = True        # v19.13: stop scanning after MAX_SCANS scans per round end
    MAX_SCANS = 40
    PAGE_BUTTON_V1913 = True        # v19.13: click where extension 1.2.0 says the button is (no capture)
    PAGE_STABLE = 2                 # the same rectangle in this many page reports before the click
    PAGE_CHECK_S = 3.0              # the button still on the page this long after a click: the click missed
    # maze-script: "Ai rămas fără încercări..." is the TITLE of every lost-game result card (Snake and Maze),
    # right above "Începe din nou". The page hook's
    # card: "noattempts" is therefore set on every ordinary game over; it means "no attempts left" only when no
    # restart button is shown with it.
    NOATT_NEEDS_NO_BUTTON = True

    def __init__(self, io, roi=None, automation: Optional[RestartAutomation] = None,
                 clock: Callable[[], float] = time.monotonic, meta: Optional[Callable[[], dict]] = None,
                 window_rect: Optional[Callable] = None, game: str = 'flow'):
        self.io = io
        self.game = game                # maze-script: 'maze' (the OCR fallback reads the Maze card)
        self.roi = _valid_roi(roi) if roi is not None else None
        self.window_rect = window_rect or front_window_rect
        self.auto = automation if automation is not None else ScriptButtonScan(enabled=True, game=game,
                                                                                window_rect=self.window_rect)
        self.clock = clock
        self.meta = meta                # the extension's page status (BridgeSource.meta), for PAGE_BUTTON_V1913
        self.scans = 0
        self.page_clicks = 0
        self.gave_up = 0
        self._page_fallback = False
        self._btn_at = self._btn_prev = None
        self._btn_hits = 0
        self._page_click_at = None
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
        self.scans = 0
        self._page_fallback = False
        self._btn_at = self._btn_prev = None
        self._btn_hits = 0
        self._page_click_at = None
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
        if self.PAGE_BUTTON_V1913 and self.meta is not None:
            r = self._page_tick(cancelled, now)
            if r is not _OCR:
                return self._notice(r, now)
        before = self.auto.next_scan
        try:
            u = self.auto.tick(self.io, self.board, self.roi, cancelled=cancelled, now=now)
        except Exception as exc:          # OCR / capture unavailable: leave the restart to the user
            self.armed_at = None
            self.log.append((now, f'error: {type(exc).__name__}'))
            return f'Auto restart unavailable ({type(exc).__name__}: {exc}) · press "{CLICK_TEXT}"'
        if u.clicked:
            self.clicks += 1
            self.log.append((now, 'clicked'))
        if self.auto.next_scan != before:
            self.scans += 1             # a scan (capture + OCR) ran
        msg = u.message
        if not msg and u.block_inputs and not self.io.frontmost():
            msg = f'Auto restart waits for Chrome in front · or press "{CLICK_TEXT}"'
        if self.SCAN_BUDGET_V1913 and self.scans >= self.MAX_SCANS and not u.clicked:
            self.armed_at = None
            self.gave_up += 1
            self.log.append((now, f'gave up after {self.scans} scans'))
            return f'Auto restart stopped looking · press "{CLICK_TEXT}" to continue'
        return self._notice(msg, now)

    def _notice(self, msg, now):
        if self.armed and not self.noticed and now - self.armed_at > self.NOTICE_S:
            self.noticed = True
            msg = f'No new round after {int(self.NOTICE_S)} s · press "{CLICK_TEXT}" to continue'
        return msg or None

    def _page_tick(self, cancelled, now):
        """v19.13 PAGE_BUTTON_V1913: one step from the page's report. Returns a status (or None), or _OCR to scan."""
        try:
            m = self.meta() or {}
        except Exception:
            return _OCR
        if 'btn' not in m or self._page_fallback:
            return _OCR                 # extension < 1.2.0 (no report), or the page path failed this round end
        if m.get('card') == 'noattempts' and not (self.NOATT_NEEDS_NO_BUTTON and isinstance(m.get('btn'), dict)):
            self.armed_at = None
            self.log.append((now, 'no attempts left'))
            return 'No attempts left · auto restart stopped'
        btn = m.get('btn')
        at = btn.get('at') if isinstance(btn, dict) else None
        if at is not None and at != self._btn_at:
            self._btn_at = at
            key = _btn_key(btn)
            self._btn_hits = self._btn_hits + 1 if (key is not None and key == self._btn_prev) else int(key is not None)
            self._btn_prev = key
        if not isinstance(btn, dict):
            self._btn_hits, self._btn_prev = 0, None
            return None                 # no button on the page (yet, or the card is gone): wait, no capture
        if self._page_click_at is not None:
            if now - self._page_click_at < self.PAGE_CHECK_S:
                return None
            self._page_fallback = True  # still there: the click did not land on it
            self.log.append((now, 'page click had no effect'))
            return _OCR
        if self._btn_hits < self.PAGE_STABLE:
            return 'Confirming game button'
        if cancelled() or self.io.emergency_pressed() or not self.io.frontmost():
            return f'Auto restart waits for Chrome in front · or press "{CLICK_TEXT}"'
        pt = page_point(btn, self.window_rect(self.io))
        if pt is None:
            self._page_fallback = True
            self.log.append((now, 'page button: no usable mapping'))
            return _OCR
        self.io.release_all()
        if self.io.click(*pt):
            self.clicks += 1
            self.page_clicks += 1
            self._page_click_at = now
            self.log.append((now, 'clicked (page)'))
            label = 'Start' if str(btn.get('t', '')).strip().endswith('acum') else 'Restart'
            return f'{label} clicked · waiting for the next round'
        self._page_fallback = True
        self.log.append((now, 'page click refused'))
        return _OCR
