"""Which Arena game is open: Maze (Pac-Man) or Snake (Flow), for the app's Auto mode.

Evidence, strongest first (all read-only, from one capture of the game window):

1. The Arena page's tab control "IQOS Maze | IQOS Flow": the selected tab sits on a light pill
   (:func:`arena_bot.restart_vision.detect_arena_tab`). Seen on both start pages.
2. Page text that only one game shows: "Explorează IQOS Maze" (Maze start page), "Ai rămas fără încercări"
   (Maze result card), "... nu ai completat nivelul" / "Ai finalizat nivelul" (Snake result card).
3. The board: the Maze wall grid (``adapters.locate_iqos_maze``) or the flat grey Snake board with cyan sprites
   (``geometry.detect_flow_board``). Only one of the two may be found, and it must be a real board size.

:class:`AutoGame` turns these readings into a switch decision. It only looks while the running game's own
recogniser has had no board for ``idle_s`` (a menu, a start page, a result card, the other game), never while a
round is being played, and it needs ``need`` agreeing readings in a row before it asks for a switch.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from .restart_vision import (SNAKE_RESULT_PHRASES, TextBox, detect_arena_tab, normalize_text)

AUTO_SWITCH = True        # kill switch: with it off, AutoGame never asks for a switch
GAMES = ('maze', 'flow')

_MAZE_TEXT = ('exploreaza iqos maze', 'ai ramas fara incercari')
_FLOW_TEXT = tuple(SNAKE_RESULT_PHRASES)
_TEXT_MIN_CONFIDENCE = 0.3
_BOARD_MIN_WIDTH = 0.15   # a located board narrower than this share of the capture is not a board
_CYAN_MIN_PIXELS = 40


def _words(text: str) -> str:
    return ' ' + ' '.join(''.join(ch if ch.isalnum() else ' ' for ch in normalize_text(text)).split()) + ' '


def text_game(boxes: Sequence[TextBox]) -> str | None:
    """Game named by page text only one game shows; ``None`` when absent or contradictory."""
    found = set()
    for b in boxes:
        if b.confidence < _TEXT_MIN_CONFIDENCE:
            continue
        line = _words(b.text)
        if any(f' {p} ' in line for p in _MAZE_TEXT):
            found.add('maze')
        if any(f' {p} ' in line for p in _FLOW_TEXT):
            found.add('flow')
    return found.pop() if len(found) == 1 else None


def _flow_board_with_snake(rgb: np.ndarray) -> bool:
    from .geometry import detect_flow_board
    rect = detect_flow_board(rgb)
    if rect is None:
        return False
    x, y, w, h = rect
    if w < _BOARD_MIN_WIDTH * rgb.shape[1]:
        return False
    crop = rgb[y:y + h, x:x + w].astype(np.int16)
    cyan = (crop[..., 1] - crop[..., 0] > 40) & (crop[..., 2] - crop[..., 0] > 40)
    return int(cyan.sum()) >= _CYAN_MIN_PIXELS


def _maze_board(rgb: np.ndarray) -> bool:
    from .adapters import locate_iqos_maze
    try:
        _x, _y, w, _h = locate_iqos_maze(rgb)
    except ValueError:
        return False
    return w >= _BOARD_MIN_WIDTH * rgb.shape[1]


def board_game(rgb: Any) -> str | None:
    """``"maze"`` / ``"flow"`` when exactly one game's board is visible in ``rgb``, else ``None``."""
    img = np.ascontiguousarray(np.asarray(rgb)[..., :3])
    maze, flow = _maze_board(img), _flow_board_with_snake(img)
    if maze == flow:
        return None
    return 'maze' if maze else 'flow'


def detect_game(rgb: Any, boxes: Sequence[TextBox] | None) -> str | None:
    """The open game from one capture (``boxes``: its OCR read, or ``None`` to use the board only)."""
    if boxes:
        tab = detect_arena_tab(rgb, boxes)
        if tab is not None:
            return tab
        text = text_game(boxes)
        if text is not None:
            return text
    return board_game(rgb)


class AutoGame:
    """Debounced game switch for Auto mode.

    ``tick(now, board_ready, look)`` is called once per bot loop. ``board_ready``: the running game's recogniser has
    a board (a round is being played): never look then. ``look()`` captures the game window and returns
    :func:`detect_game`'s answer. Returns the game to switch to, or ``None``."""

    def __init__(self, current: str, *, need: int = 2, interval: float = 1.5, idle_s: float = 2.0,
                 enabled: bool = True):
        if current not in GAMES:
            raise ValueError(f'unknown game {current!r}')
        self.current, self.need, self.interval, self.idle_s = current, need, interval, idle_s
        self.enabled = enabled
        self.no_board_since: float | None = None
        self.next_look = -np.inf
        self.candidate: str | None = None
        self.streak = 0
        self.looks = 0
        self.last_seen: str | None = None

    def reset(self) -> None:
        self.candidate, self.streak = None, 0

    def tick(self, now: float, board_ready: bool, look: Callable[[], str | None]) -> str | None:
        if not (self.enabled and AUTO_SWITCH):
            return None
        if board_ready:
            self.no_board_since = None
            self.reset()
            return None
        if self.no_board_since is None:
            self.no_board_since = now
        if now - self.no_board_since < self.idle_s or now < self.next_look:
            return None
        self.next_look = now + self.interval
        self.looks += 1
        seen = look()
        self.last_seen = seen
        if seen is None:
            return None                       # nothing readable: keep the streak, decide on evidence only
        if seen == self.current:
            self.reset()
            return None
        if seen != self.candidate:
            self.candidate, self.streak = seen, 0
        self.streak += 1
        if self.streak >= self.need:
            self.reset()
            return seen
        return None


def look_window(io: Any, rect: Sequence[float] | None, reader: Any) -> str | None:
    """Capture ``rect`` (the game window, global points) at native pixels and name the open game.

    The board is checked first (~0.1 s); the OCR read (tabs, page text) only runs when no board is found, so a
    level change or a respawn of the running game costs no text read. Read-only; never raises (an unreadable
    screen is "no evidence")."""
    if rect is None:
        return None
    try:
        frame = io.capture(tuple(int(round(v)) for v in rect), native=True)
    except Exception:
        return None
    try:
        board = board_game(frame)
    except Exception:
        board = None
    if board is not None:
        return board
    boxes = None
    if reader is not None:
        try:
            boxes = list(reader.read(frame))
        except Exception:
            boxes = None
    if not boxes:
        return None
    try:
        return detect_arena_tab(frame, boxes) or text_game(boxes)
    except Exception:
        return None
