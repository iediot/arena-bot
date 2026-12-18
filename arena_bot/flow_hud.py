"""Low-frequency HUD reader for IQOS Flow (Snake): time left, score and level.

Layout measured on a Chrome screenshot of a running Flow round (logical board
124, 359, 456 x 304): a row "TIMP RĂMAS: <bar> 45s" about 86 px above the board top and a row of pills
"Scor 3 | Combo ○○○ | Nivel 1" about 38 px above it, both inside the board's width. Flow shows no lives.

The worker's Flow capture is the board only, so this reader grabs its own small strip above the board at most
once per ``interval_s`` and hands it to the shared OCR thread of :class:`arena_bot.hud.HudReader`. It never
blocks the game loop (a strip arriving while OCR still runs is dropped) and every failure is swallowed.
"""
from __future__ import annotations

import re
from typing import Any

from .hud import HudReader, _norm

_TIME_LEFT = re.compile(r"timp\W{0,3}(?:ramas)?\W{0,3}(\d{1,3})\s*s?\b")
# v18d (score.md §3.1): the 10th triple takes the score past 10M; ``\d{1,7}\b`` cannot match 8 digits, so every read
# above 9,999,999 had no score (live 111541, 113129, 114029). The HUD draws the score as plain digits (9709340 read
# fine in 092254); strict thousands groups ("12,345,678" / "12.345.678") are read as one number too, and a digit run
# that continues after a separator in any other way ("12,34", 10+ digits) is no score.
# HUD_9DIGITS_V18D False: the v18c pattern.
HUD_9DIGITS_V18D = True
_SCORE_V18C = re.compile(r"scor\w?\W{0,3}(\d{1,7})\b")
_SCORE_V18D = re.compile(r"scor\w?\W{0,3}(\d{1,3}(?:[,.]\d{3}){1,2}(?![\d,.]*\d)|\d{1,9}(?![,.]\d))\b")
_SCORE = _SCORE_V18D
_LEVEL = re.compile(r"nivel\w?\W{0,3}(\d{1,2})\b")
_COMBO = re.compile(r"combo\W{0,3}x?\s?(\d{1,2})\b")

STRIP_ABOVE = 0.42      # strip height above the board, in board heights (Chrome: 128 px for a 304 px board)
STRIP_PAD = 0.06        # extra width on each side, in board widths


def parse_flow_hud(boxes: Any) -> dict[str, int]:
    items = []
    for b in boxes or ():
        text = getattr(b, "text", b)
        rect = getattr(b, "rect", None)
        if isinstance(text, str):
            items.append(((rect[1] if rect else 0.0), (rect[0] if rect else 0.0), text))
    items.sort(key=lambda it: (round(it[0] / 40.0), it[1]))
    line = _norm(" ".join(t for _, _, t in items))
    out: dict[str, int] = {}
    m = _TIME_LEFT.search(line)
    if m and 0 <= int(m.group(1)) <= 900:
        out["time_left"] = int(m.group(1))
    m = (_SCORE_V18D if HUD_9DIGITS_V18D else _SCORE_V18C).search(line)
    if m:
        out["score"] = int(re.sub(r"[,.]", "", m.group(1)))
    m = _LEVEL.search(line)
    if m:
        out["level"] = int(m.group(1))
    m = _COMBO.search(line)
    if m:
        out["combo"] = int(m.group(1))
    return out


def strip_roi(board_roi) -> tuple[int, int, int, int] | None:
    """Global logical rectangle above the board that holds the HUD rows."""
    try:
        x, y, w, h = (int(v) for v in board_roi)
    except (TypeError, ValueError):
        return None
    if w < 100 or h < 60:
        return None
    sh = int(round(STRIP_ABOVE * h))
    pad = int(round(STRIP_PAD * w))
    top = y - sh
    return (x - pad, top, w + 2 * pad, sh)


class FlowHudReader(HudReader):
    """HudReader with the Flow parser; the strip is captured by :meth:`poll` instead of cut from the frame."""

    #: v18.5 (hud.CLOCK_COUNTDOWN_V18G): a new level's clock is confirmed by a second reading that counts down from it
    countdown_confirm = True

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self._level = None
        self.capture_errors = 0
        self.last_logged = None

    def _run_one(self, strip, ts) -> None:
        try:
            if self.reader is None:
                from .platform.ocr import default_text_reader
                self.reader = default_text_reader()
            got = parse_flow_hud(self.reader.read(strip))
        except Exception:
            self.errors += 1
            if self.errors >= 5 and self.reads == 0:
                self.disabled = True
            return
        self.reads += 1
        self.ingest(got, ts)
        if "level" in got:
            with self._lock:
                self._level = (got["level"], ts)

    def hints(self, now: float | None = None) -> dict[str, Any]:
        out = super().hints(now)
        now = self.clock() if now is None else now
        with self._lock:
            out["level"] = self._level[0] if self._level and now - self._level[1] <= self.stale_s * 4 else None
        out.pop("lives", None)
        return out

    def poll(self, io: Any, board_roi, now: float | None = None) -> bool:
        """At most once per interval: capture the strip above the board and queue it for OCR."""
        if self.disabled:
            return False
        now = self.clock() if now is None else now
        if now < self.next_due:
            return False
        self.next_due = now + self.interval_s
        roi = strip_roi(board_roi)
        if roi is None:
            return False
        with self._lock:
            if self._busy:
                self.dropped += 1
                return False
        try:
            strip = io.capture(roi)
        except Exception:
            self.capture_errors += 1
            return False
        if not self.threaded:
            self._run_one(strip, now)
            return True
        import threading
        with self._lock:
            self._job = (strip, now)
            self._busy = True
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="flow-hud-ocr")
            self._thread.start()
        self._wake.set()
        return True


def feed_flow_hud(hud: FlowHudReader, io: Any, board_roi, ctrl: Any, now: float | None = None) -> None:
    """Poll the Flow HUD, hand the hints to the snake planner (``time_left_hint``/``score_hint`` if it declares
    them) and log changes to the recorder. Never raises."""
    try:
        hud.poll(io, board_roi, now)
        hints = hud.hints(now)
        hints["hud_live"] = bool(hud.reads > 0 and not hud.disabled)     # v10: the reader works (intro guard)
        for c in (ctrl, getattr(ctrl, "active", None), getattr(ctrl, "probe", None)):
            if c is not None and hasattr(c, "flow_planner"):
                try:
                    c.flow_hud_hint = dict(hints)     # timing: per-level calibration key
                except Exception:
                    pass
            p = getattr(c, "flow_planner", None) if c is not None else None
            if p is None:
                continue
            for key, attr in (("time_left", "time_left_hint"), ("score", "score_hint"), ("level", "level_hint")):
                if hasattr(p, attr):
                    setattr(p, attr, hints.get(key))
        key = (hints.get("score"), hints.get("level"), hud.reads // 10)
        if key != hud.last_logged:
            hud.last_logged = key
            from . import decision_rec
            rec = decision_rec.recorder()
            if rec is not None and rec.t0 is not None:
                rec.event("hud", time_left=hints.get("time_left"), score=hints.get("score"),
                          level=hints.get("level"), raw=dict(hud.last_raw), reads=hud.reads, errors=hud.errors,
                          capture_errors=hud.capture_errors)
    except Exception:
        hud.errors += 1


__all__ = ["FlowHudReader", "feed_flow_hud", "parse_flow_hud", "strip_roi"]
