"""Recognise the Romanian game-over restart button ("Începe din nou") in a frame.

Pipeline (all local, read-only; nothing here clicks or uploads anything):

1. A text reader returns :class:`TextBox` items in *pixel* coordinates of the
   input frame. :class:`MacTextReader` uses Apple Vision on-device OCR; tests
   inject any object exposing ``read(rgb) -> list[TextBox]``.
2. Text is normalised strictly (NFKD, accents stripped, casefold, whitespace
   collapsed) and must equal ``"incepe din nou"`` exactly. Same-line word
   boxes may be joined (bounded to the label's three words). Extra words next
   to / inside the button reject the candidate.
3. The label must sit inside a visible, rounded, light, achromatic pill with
   dark text: OpenCV connected component around the text, bounded (not
   touching the crop or image border), realistic aspect/padding/size. The
   returned rect is the *pill* bounds, so ``center`` is the button centre.
4. With ``require_context=True`` (full-window scans) a game-over heading
   ``"ai ramas fara incercari"`` must appear above the button, horizontally
   near it, so unrelated site buttons with the same caption are ignored.
5. More than one distinct valid button -> ambiguous -> ``None``.

The intro screen's start button ("Începe acum") uses the same pipeline with its
own exact label and *mandatory* context: an intro heading "Explorează IQOS Maze"
or "Explorează IQOS Flow" above the button in the same panel
(:func:`find_start_button`). Nav tabs ("IQOS Maze") or a bare "Explorează" are
not context. :func:`find_game_button` runs both detectors on a single OCR read
and returns the unique button of either kind; :func:`button_kind` tells them
apart from ``RestartButton.text``.

Coordinates are pixels of the array passed in. Converting to logical points
(e.g. /2 on Retina) and to screen coordinates is the caller's job.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
import sys
import threading
from typing import Any, Protocol
import unicodedata

import cv2
import numpy as np

__all__ = [
    "LABEL",
    "CONTEXT_HEADING",
    "DEFAULT_MIN_CONFIDENCE",
    "TextBox",
    "RestartButton",
    "RestartDetection",
    "TextReader",
    "RestartVisionError",
    "TextRecognitionUnavailableError",
    "TextRecognitionError",
    "MacTextReader",
    "normalize_text",
    "matches_label",
    "matches_context_heading",
    "detect_restart_button",
    "find_restart_button",
    "START_LABEL",
    "START_CONTEXT_HEADINGS",
    "matches_start_label",
    "matches_start_heading",
    "button_kind",
    "detect_start_button",
    "find_start_button",
    "detect_game_button",
    "find_game_button",
    "detect_arena_tab",
]

LABEL = "incepe din nou"
CONTEXT_HEADING = "ai ramas fara incercari"
DEFAULT_MIN_CONFIDENCE = 0.5

START_LABEL = "incepe acum"
# Intro headings seen on the live site. "Descopera IQOS Flow" is deliberately
# absent until there is real evidence of it; generic "Exploreaza" is not enough.
START_CONTEXT_HEADINGS = ("exploreaza iqos maze", "exploreaza iqos flow")

# The Snake page has no "Explorează" heading: its intro card reads "IQOS Arena / Premii zilnice garantate" above
# "Începe acum" (game code: FlowDaily card, targetAction "IQOS Arena Flow Game - Start"). Accepted only when the
# caller says the bot plays Snake (``game="flow"``); the Maze path is unchanged.
SNAKE_START_HEADINGS = ("premii zilnice garantate", "iqos arena premii zilnice garantate")
SNAKE_START = True          # kill switch for the Snake page heading
# The sort game's page has the same heading and button. The Snake page shows the game art next to the card: a
# flat grey board (~100, 100, 100) with cyan sprites. Require it when the Snake heading is the only context.
SNAKE_ART = True

# The Snake result card has no "Ai rămas fără încercări": it reads "Deși ai obținut un scor bun, nu ai completat
# nivelul." (or "Ai finalizat nivelul 30, ultimul nivel") above "Începe din nou". In Snake mode a full-window scan
# accepts those lines as the game-over context, so the restart button is found where Maze finds its own (the whole
# window) and not only inside the board crop. Maze and the default path are unchanged.
SNAKE_RESULT_PHRASES = ("nu ai completat nivelul", "ai finalizat nivelul")
SNAKE_RESULT_CONTEXT = True     # kill switch

# v15: SNAKE_ART never passed on the live page. The gif panel sits under the card and the window cuts it off
# (live screenshot 2026-12-10: 260 px of grey visible, 420 px required). The Arena page has a tab control above the
# card, "IQOS Maze | IQOS Flow", and the selected tab sits on a light cyan pill (190, 239, 240) while the other
# one is on the dark page (41, 44, 48). In Snake mode the selected "IQOS Flow" tab now confirms the Snake card
# (and lets the label pass at the reader's 0.3 confidence step); a selected "IQOS Maze" tab rejects it. Without
# readable tabs (scrolled away) the SNAKE_ART check still applies. Maze mode is unchanged.
SNAKE_TAB = True                # kill switch
SNAKE_TAB_MIN_CONFIDENCE = 0.3
ARENA_TABS = {("iqos", "maze"): "maze", ("iqos", "flow"): "flow"}
_TAB_MIN_CONFIDENCE = 0.3
_TAB_LIGHT_LUMA = 150.0
_TAB_DARK_LUMA = 110.0

_LABEL_TOKENS = tuple(LABEL.split())
_HEADING_TOKENS = tuple(CONTEXT_HEADING.split())
_START_TOKENS = tuple(START_LABEL.split())
_START_HEADING_TOKENS = tuple(tuple(h.split()) for h in START_CONTEXT_HEADINGS)

# ----------------------------------------------------------------------------- tunables
# Geometry is expressed relative to the OCR text height so it is scale free.
_MIN_TEXT_H = 8.0            # px; below this OCR + shape checks are meaningless
_MIN_PILL_H = 18             # px
_MIN_PILL_W = 50             # px
_PILL_ASPECT = (1.8, 9.0)    # pill w / h
_PILL_H_OVER_TEXT_H = (1.3, 4.5)
_PILL_W_OVER_TEXT_W = (1.05, 3.0)
_MIN_FILL_RATIO = 0.80       # filled pill area / bbox area (stadium @1.8:1 ~ 0.88)
_MIN_CORNER_EMPTY_MEAN = 0.35
_MIN_CORNER_EMPTY_EACH = 0.15
_LIGHT_LUMA = 150.0          # pill pixels: bright ...
_MAX_CHROMA = 40.0           # ... and achromatic (white/gray, any gradient in that band)
_ACCENT_MIN_RED_GAP = 25     # hover pill: turquoise means G and B both well above R ...
_ACCENT_MAX_GB_GAP = 35      # ... and G ~ B (rejects yellow/green/blue promo buttons)
_TEXT_CONTRAST = 70.0       # glyph pixels this much darker than the pill median
_TEXT_DARK_FRACTION = (0.03, 0.75)
_LINE_GAP_FACTOR = 1.2       # max horizontal word gap, in text heights
_LINE_OVERLAP = 0.5          # min vertical overlap (fraction of smaller height)
_LINE_HEIGHT_RATIO = 1.6
_DEDUPE_IOU = 0.5


# ----------------------------------------------------------------------------- errors

class RestartVisionError(RuntimeError):
    """Base error for restart-button recognition."""


class TextRecognitionUnavailableError(RestartVisionError):
    """The on-device OCR backend cannot be used (e.g. PyObjC Vision missing on macOS, no OCR engine
    installed on Windows/Linux)."""


class TextRecognitionError(RestartVisionError):
    """The OCR backend was available but the request failed."""


# ----------------------------------------------------------------------------- data

Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class TextBox:
    """One recognised text line/word. ``rect`` is (x, y, w, h) in input-frame pixels, top-left origin."""

    text: str
    rect: Rect
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TypeError("TextBox.text must be str")
        r = tuple(float(v) for v in self.rect)
        if len(r) != 4 or not all(np.isfinite(r)) or r[2] < 0 or r[3] < 0:
            raise ValueError(f"TextBox.rect must be finite (x, y, w>=0, h>=0), got {self.rect!r}")
        conf = float(self.confidence)
        if not np.isfinite(conf):
            raise ValueError("TextBox.confidence must be finite")
        object.__setattr__(self, "rect", r)
        object.__setattr__(self, "confidence", conf)


@dataclass(frozen=True)
class RestartButton:
    """Detected button. ``rect`` is the pill bounds (x, y, w, h) in input-frame pixels."""

    rect: tuple[int, int, int, int]
    text: str
    confidence: float

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.rect
        return (x + w / 2.0, y + h / 2.0)


@dataclass(frozen=True)
class RestartDetection:
    """Diagnostic result. ``reason`` is ``"ok"`` when ``button`` is set, otherwise why not."""

    button: RestartButton | None
    reason: str
    candidates: tuple[RestartButton, ...] = field(default_factory=tuple)
    label_boxes: int = 0


class TextReader(Protocol):
    def read(self, rgb: np.ndarray) -> Sequence[TextBox]: ...


# ----------------------------------------------------------------------------- text normalisation

def normalize_text(text: str) -> str:
    """NFKD, drop combining marks (ă/â/î/ș/ț -> a/a/i/s/t), casefold, collapse whitespace."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(stripped.casefold().split())


def _label_tokens(text: str) -> list[str]:
    tokens = normalize_text(text).split()
    return tokens


def _fix_leading_capital_i(tokens: list[str], first: str = _LABEL_TOKENS[0]) -> list[str]:
    # In sans-serif UI fonts a capital "I" is the same glyph as "l" / "|", and OCR
    # without Romanian support sometimes reads "Începe" as "lncepe". Only the very
    # first character of the label is repaired: no Romanian word starts "lncepe".
    if tokens and tokens[0][:1] in ("l", "|") and tokens[0][1:] == first[1:]:
        return ["i" + tokens[0][1:], *tokens[1:]]
    return tokens


def matches_label(text: str) -> bool:
    """True only for exactly "Începe din nou" (accent/case/whitespace-insensitive)."""
    return tuple(_fix_leading_capital_i(_label_tokens(text))) == _LABEL_TOKENS


def _heading_tokens(text: str) -> list[str]:
    norm = normalize_text(text).rstrip(" .!?:")  # "…" decomposes to "..." under NFKD
    return norm.split()


def matches_context_heading(text: str) -> bool:
    """True for "Ai rămas fără încercări" with optional trailing ellipsis/punctuation."""
    return tuple(_heading_tokens(text)) == _HEADING_TOKENS


def _start_tokenizer(text: str) -> list[str]:
    return _fix_leading_capital_i(_label_tokens(text), _START_TOKENS[0])


def matches_start_label(text: str) -> bool:
    """True only for exactly "Începe acum" (accent/case/whitespace-insensitive)."""
    return tuple(_start_tokenizer(text)) == _START_TOKENS


def matches_start_heading(text: str) -> bool:
    """True for "Explorează IQOS Maze" / "Explorează IQOS Flow" (optional trailing punctuation)."""
    return tuple(_heading_tokens(text)) in _START_HEADING_TOKENS


def button_kind(button: "RestartButton | None") -> str | None:
    """``"restart"`` / ``"start"`` from the matched label in ``button.text``, else ``None``."""
    if button is None:
        return None
    if matches_label(button.text):
        return "restart"
    if matches_start_label(button.text):
        return "start"
    return None


# ----------------------------------------------------------------------------- image helpers

def _as_uint8_rgb(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected HxWx3 RGB(A) array, got shape {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError("image contains non-finite values")
        scale = 255.0 if arr.size and float(arr.max()) <= 1.0 else 1.0
        return np.ascontiguousarray(np.clip(arr * scale, 0, 255).round().astype(np.uint8))
    if np.issubdtype(arr.dtype, np.integer):
        return np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    raise ValueError(f"unsupported image dtype {arr.dtype}")


def _luma(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32)
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def _union(rects: Iterable[Rect]) -> Rect:
    rs = list(rects)
    x0 = min(r[0] for r in rs)
    y0 = min(r[1] for r in rs)
    x1 = max(r[0] + r[2] for r in rs)
    y1 = max(r[1] + r[3] for r in rs)
    return (x0, y0, x1 - x0, y1 - y0)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ax1, ay1 = a[0] + a[2], a[1] + a[3]
    bx1, by1 = b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


# ----------------------------------------------------------------------------- same-line grouping

def _same_line(a: Rect, b: Rect) -> bool:
    ha, hb = a[3], b[3]
    if ha <= 0 or hb <= 0 or max(ha, hb) / min(ha, hb) > _LINE_HEIGHT_RATIO:
        return False
    overlap = min(a[1] + ha, b[1] + hb) - max(a[1], b[1])
    return overlap >= _LINE_OVERLAP * min(ha, hb)


def _gap(left: Rect, right: Rect) -> float:
    return right[0] - (left[0] + left[2])


def _find_phrase_runs(boxes: Sequence[TextBox], target: tuple[str, ...], tokenizer) -> list[tuple[int, ...]]:
    """Index runs of left-to-right same-line boxes whose joined tokens equal ``target``.

    Runs are bounded to ``len(target)`` boxes; a run must not have another
    same-line box immediately before/after it (that would be extra words).
    """
    tokens = [tokenizer(b.text) for b in boxes]
    runs: list[tuple[int, ...]] = []
    for start, toks in enumerate(tokens):
        if not toks or tuple(toks) != target[: len(toks)]:
            continue
        run = [start]
        acc = list(toks)
        while len(acc) < len(target) and len(run) < len(target):
            last = boxes[run[-1]].rect
            h = last[3]
            best, best_gap = None, None
            for j, b in enumerate(boxes):
                if j in run or not _same_line(last, b.rect):
                    continue
                g = _gap(last, b.rect)
                if -0.3 * h <= g <= _LINE_GAP_FACTOR * h and (best_gap is None or g < best_gap):
                    best, best_gap = j, g
            if best is None:
                break
            nxt = acc + tokens[best]
            if tuple(nxt) != target[: len(nxt)]:
                break
            run.append(best)
            acc = nxt
        if tuple(acc) != target:
            continue
        span = _union(boxes[i].rect for i in run)
        h = max(boxes[i].rect[3] for i in run)
        crowded = False
        for j, b in enumerate(boxes):
            if j in run or not b.text.strip() or not _same_line(span, b.rect):
                continue
            if -0.3 * h <= _gap(span, b.rect) <= _LINE_GAP_FACTOR * h or \
               -0.3 * h <= _gap(b.rect, span) <= _LINE_GAP_FACTOR * h:
                crowded = True
                break
        if not crowded:
            runs.append(tuple(run))
    return runs


def _label_tokenizer(text: str) -> list[str]:
    return _fix_leading_capital_i(_label_tokens(text))


def _is_label_fragment(text: str, label: tuple[str, ...] = _LABEL_TOKENS, tokenizer=_label_tokenizer) -> bool:
    """Whole label or a contiguous piece of it (duplicate OCR reports of the same button)."""
    toks = tuple(tokenizer(text))
    n = len(toks)
    return 0 < n <= len(label) and any(
        label[i:i + n] == toks for i in range(len(label) - n + 1)
    )


@dataclass(frozen=True)
class _ButtonSpec:
    """Exact label + accepted context headings for one button kind (internal)."""

    label: tuple[str, ...]
    tokenizer: Any
    headings: tuple[tuple[str, ...], ...]


_RESTART_SPEC = _ButtonSpec(_LABEL_TOKENS, _label_tokenizer, (_HEADING_TOKENS,))
_START_SPEC = _ButtonSpec(_START_TOKENS, _start_tokenizer, _START_HEADING_TOKENS)
_SNAKE_START_SPEC = _ButtonSpec(_START_TOKENS, _start_tokenizer,
                                _START_HEADING_TOKENS + tuple(tuple(h.split()) for h in SNAKE_START_HEADINGS))


def _start_spec(game: str | None) -> _ButtonSpec:
    return _SNAKE_START_SPEC if (game == "flow" and SNAKE_START) else _START_SPEC


def _snake_art(img: np.ndarray, button: "RestartButton") -> bool:
    """A flat grey board-like panel with cyan sprites, at least 5 pill heights on each side, anywhere in frame."""
    ph = max(8.0, float(button.rect[3]))
    step = max(1, int(ph // 6))
    a = img[::step, ::step].astype(np.int16)
    mx, mn = a.max(-1), a.min(-1)
    grey = ((mx - mn) <= 8) & (mx >= 85) & (mx <= 125)
    if not grey.any():
        return False
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grey.astype(np.uint8), connectivity=4)
    need = 5.0 * ph / step
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < need or h < need or area < 0.6 * w * h:
            continue
        crop = img[y * step:(y + h) * step, x * step:(x + w) * step].astype(np.int16)
        cyan = (crop[..., 2] - crop[..., 0] > 40) & (crop[..., 1] - crop[..., 0] > 40)
        if int(cyan.sum()) >= 20:
            return True
    return False


def _tab_game(text: str) -> str | None:
    tokens = normalize_text(text).strip(" .:|").split()
    if tokens and tokens[0][:1] in ("l", "|", "1") and tokens[0][1:] == "qos":
        tokens[0] = "iqos"                       # "IQOS" read as "lQOS"
    return ARENA_TABS.get(tuple(tokens))


def _ring_luma(img: np.ndarray, rect: Rect) -> float | None:
    """Median luma of a band around a text box (the box itself excluded): the tab's own background."""
    H, W = img.shape[:2]
    x, y, w, h = rect
    mx, my = 0.6 * h, 0.45 * h
    x0, y0 = max(0, int(x - mx)), max(0, int(y - my))
    x1, y1 = min(W, int(np.ceil(x + w + mx))), min(H, int(np.ceil(y + h + my)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    luma = _luma(img[y0:y1, x0:x1])
    keep = np.ones(luma.shape, bool)
    keep[max(0, int(y) - y0):max(0, int(np.ceil(y + h)) - y0), max(0, int(x) - x0):max(0, int(np.ceil(x + w)) - x0)] = False
    return float(np.median(luma[keep])) if keep.any() else None


def detect_arena_tab(rgb: Any, boxes: Sequence[TextBox]) -> str | None:
    """``"maze"`` / ``"flow"``: the selected tab of the Arena page's "IQOS Maze | IQOS Flow" control, else ``None``.

    Both tab labels must be read on one line, side by side; exactly one sits on a light background (the selected
    pill) and the other on a dark one."""
    img = _as_uint8_rgb(rgb)
    tabs: dict[str, list[TextBox]] = {}
    for b in boxes:
        game = _tab_game(b.text)
        if game is not None and b.confidence >= _TAB_MIN_CONFIDENCE and b.rect[3] >= _MIN_TEXT_H:
            tabs.setdefault(game, []).append(b)
    if len(tabs.get("maze", ())) != 1 or len(tabs.get("flow", ())) != 1:
        return None
    m, f = tabs["maze"][0].rect, tabs["flow"][0].rect
    if not _same_line(m, f) or max(_gap(m, f), _gap(f, m)) < m[3]:
        return None                                  # overlapping, or not side by side on one line
    if max(_gap(m, f), _gap(f, m)) > 25 * max(m[3], f[3]):
        return None
    lm, lf = _ring_luma(img, m), _ring_luma(img, f)
    if lm is None or lf is None:
        return None
    if lm >= _TAB_LIGHT_LUMA and lf < _TAB_DARK_LUMA:
        return "maze"
    if lf >= _TAB_LIGHT_LUMA and lm < _TAB_DARK_LUMA:
        return "flow"
    return None


def _detect_start(img: np.ndarray, boxes, game: str | None, min_confidence: float) -> RestartDetection:
    spec = _start_spec(game)
    if spec is _START_SPEC:
        return _detect(img, boxes, spec, require_context=True, min_confidence=min_confidence)
    tab = detect_arena_tab(img, boxes) if SNAKE_TAB else None
    conf = min(min_confidence, SNAKE_TAB_MIN_CONFIDENCE) if tab == "flow" else min_confidence
    det = _detect(img, boxes, spec, require_context=True, min_confidence=conf)
    if det.button is None:
        return det
    if tab == "maze":                                # the Maze game is selected: not the Snake start
        return RestartDetection(None, "maze_tab", det.candidates, det.label_boxes)
    if tab == "flow" or not SNAKE_ART:
        return det
    plain = _detect(img, boxes, _START_SPEC, require_context=True, min_confidence=min_confidence)
    if plain.button is not None or _snake_art(img, det.button):
        return det
    return RestartDetection(None, "no_snake_art", det.candidates, det.label_boxes)


# ----------------------------------------------------------------------------- pill check

@dataclass(frozen=True)
class _PillResult:
    rect: tuple[int, int, int, int] | None
    reason: str


def _corner_empty_fraction(filled: np.ndarray, s: int) -> tuple[float, float]:
    h, w = filled.shape
    s = max(1, min(s, h // 2, w // 2))
    corners = (filled[:s, :s], filled[:s, w - s:], filled[h - s:, :s], filled[h - s:, w - s:])
    empties = [1.0 - float(np.count_nonzero(c)) / c.size for c in corners]
    return float(np.mean(empties)), float(min(empties))


def _check_pill(rgb: np.ndarray, text_rect: Rect) -> _PillResult:
    H, W = rgb.shape[:2]
    tx, ty, tw, th = text_rect
    if th < _MIN_TEXT_H or tw < _MIN_TEXT_H:
        return _PillResult(None, "too_small")
    if tx <= 0 or ty <= 0 or tx + tw >= W or ty + th >= H:
        return _PillResult(None, "clipped")

    mx = int(round(0.9 * tw + 2.0 * th))
    my = int(round(2.5 * th))
    cx0 = max(0, int(np.floor(tx)) - mx)
    cy0 = max(0, int(np.floor(ty)) - my)
    cx1 = min(W, int(np.ceil(tx + tw)) + mx)
    cy1 = min(H, int(np.ceil(ty + th)) + my)
    crop = rgb[cy0:cy1, cx0:cx1]
    luma = _luma(crop)
    f = crop.astype(np.int16)
    chroma = f.max(axis=2) - f.min(axis=2)
    achromatic = (luma >= _LIGHT_LUMA) & (chroma <= _MAX_CHROMA)
    first = _check_pill_mask(achromatic, luma, (cx0, cy0), (W, H), text_rect)
    if first.rect is not None:
        return first
    # Hover style: the same pill turns into a bright turquoise gradient
    # (LIVE restartcheck_224328Z, 2026-12-06 UTC: (98,209,211) -> (171,234,236), dark-teal text).
    # Only that theme hue (R well below G~B) is admitted; every shape, padding
    # and text-contrast gate below still applies unchanged.
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    accent = (luma >= _LIGHT_LUMA) & (
        (chroma <= _MAX_CHROMA)
        | ((g - r >= _ACCENT_MIN_RED_GAP) & (b - r >= _ACCENT_MIN_RED_GAP) & (np.abs(g - b) <= _ACCENT_MAX_GB_GAP))
    )
    if not np.any(accent & ~achromatic):
        return first
    return _check_pill_mask(accent, luma, (cx0, cy0), (W, H), text_rect)


def _check_pill_mask(mask: np.ndarray, luma: np.ndarray, origin, frame, text_rect: Rect) -> _PillResult:
    cx0, cy0 = origin
    W, H = frame
    tx, ty, tw, th = text_rect
    light = mask.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(light, connectivity=8)
    if n <= 1:
        return _PillResult(None, "no_pill")

    # Text rect in crop coordinates.
    lx0 = int(round(tx)) - cx0
    ly0 = int(round(ty)) - cy0
    lx1 = int(round(tx + tw)) - cx0
    ly1 = int(round(ty + th)) - cy0
    k = max(2, int(round(0.15 * th)))
    ch, cw = labels.shape
    strips = [
        labels[ly0:ly1, max(0, lx0 - k):lx0],          # left
        labels[ly0:ly1, lx1:min(cw, lx1 + k)],          # right
        labels[max(0, ly0 - k):ly0, lx0:lx1],           # above
        labels[ly1:min(ch, ly1 + k), lx0:lx1],          # below
    ]
    if any(s.size == 0 for s in strips):
        return _PillResult(None, "clipped")
    ring = np.concatenate([s.ravel() for s in strips])
    ring = ring[ring > 0]
    if ring.size == 0:
        return _PillResult(None, "no_pill")
    comp = int(np.bincount(ring).argmax())
    for s in strips:
        if float(np.count_nonzero(s == comp)) / s.size < 0.5:
            return _PillResult(None, "no_pill")

    x, y, w, h, _area = (int(v) for v in stats[comp])
    if x <= 0 or y <= 0 or x + w >= cw or y + h >= ch:
        # Touches the crop: either clipped by the image border or the light
        # region is a page/panel background rather than a bounded button.
        return _PillResult(None, "clipped" if (x + cx0 <= 0 or y + cy0 <= 0 or x + cx0 + w >= W or y + cy0 + h >= H) else "unbounded")
    if h < _MIN_PILL_H or w < _MIN_PILL_W:
        return _PillResult(None, "too_small")
    aspect = w / h
    if not (_PILL_ASPECT[0] <= aspect <= _PILL_ASPECT[1]):
        return _PillResult(None, "bad_shape")
    if not (_PILL_H_OVER_TEXT_H[0] <= h / th <= _PILL_H_OVER_TEXT_H[1]):
        return _PillResult(None, "bad_padding")
    if not (_PILL_W_OVER_TEXT_W[0] <= w / tw <= _PILL_W_OVER_TEXT_W[1]):
        return _PillResult(None, "bad_padding")
    # Text inside pill with some padding on every side, roughly centred.
    pad_l, pad_r = lx0 - x, (x + w) - lx1
    pad_t, pad_b = ly0 - y, (y + h) - ly1
    if min(pad_l, pad_r) < 0.2 * th or min(pad_t, pad_b) < 0.05 * th:
        return _PillResult(None, "bad_padding")
    if abs((lx0 + lx1) / 2 - (x + w / 2)) > 0.15 * w + 2 or abs((ly0 + ly1) / 2 - (y + h / 2)) > 0.2 * h + 2:
        return _PillResult(None, "bad_padding")

    comp_mask = (labels[y:y + h, x:x + w] == comp).astype(np.uint8)
    contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(comp_mask)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    fill_ratio = float(np.count_nonzero(filled)) / filled.size
    if fill_ratio < _MIN_FILL_RATIO:
        return _PillResult(None, "bad_shape")
    mean_empty, min_empty = _corner_empty_fraction(filled, max(2, int(round(0.08 * h))))
    if mean_empty < _MIN_CORNER_EMPTY_MEAN or min_empty < _MIN_CORNER_EMPTY_EACH:
        return _PillResult(None, "not_rounded")

    # Dark, legible glyphs on the light pill (rejects disabled/low-contrast styles).
    sx = max(1, int(round(0.1 * (lx1 - lx0))))
    sy = max(1, int(round(0.1 * (ly1 - ly0))))
    text_luma = luma[ly0 + sy:ly1 - sy, lx0 + sx:lx1 - sx]
    pill_luma = float(np.median(luma[labels == comp]))
    if text_luma.size == 0:
        return _PillResult(None, "too_small")
    dark = float(np.count_nonzero(text_luma < pill_luma - _TEXT_CONTRAST)) / text_luma.size
    if not (_TEXT_DARK_FRACTION[0] <= dark <= _TEXT_DARK_FRACTION[1]):
        return _PillResult(None, "low_contrast")
    return _PillResult((x + cx0, y + cy0, w, h), "ok")


# ----------------------------------------------------------------------------- detection

def _contains_center(rect: Sequence[float], box: Rect) -> bool:
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return rect[0] <= cx <= rect[0] + rect[2] and rect[1] <= cy <= rect[1] + rect[3]


def _has_context(button: RestartButton, headings: Sequence[Rect]) -> bool:
    bx, by, bw, bh = button.rect
    bcx = bx + bw / 2
    for hx, hy, hw, hh in headings:
        bottom = hy + hh
        if bottom > by:                      # heading must be above the button
            continue
        if by - bottom > 14.0 * bh:          # ... in the same panel, not far away
            continue
        if abs((hx + hw / 2) - bcx) > 1.5 * max(bw, hw):
            continue
        return True
    return False


def _clean_boxes(raw: Iterable[Any]) -> list[TextBox]:
    out: list[TextBox] = []
    for b in raw:
        if not isinstance(b, TextBox):
            raise TypeError(f"reader returned {type(b).__name__}, expected TextBox")
        out.append(b)
    return out


def _read_boxes(rgb: Any, reader: TextReader | None, min_confidence: float) -> tuple[np.ndarray, list[TextBox]]:
    if not (0.0 < min_confidence <= 1.0):
        raise ValueError("min_confidence must be in (0, 1]")
    img = _as_uint8_rgb(rgb)
    if reader is None:
        reader = _default_reader()
    return img, _clean_boxes(reader.read(img))


def _detect(
    img: np.ndarray,
    boxes: Sequence[TextBox],
    spec: _ButtonSpec,
    *,
    require_context: bool,
    min_confidence: float,
) -> RestartDetection:
    runs = _find_phrase_runs(boxes, spec.label, spec.tokenizer)
    if not runs:
        return RestartDetection(None, "no_label")
    reasons: list[str] = []
    candidates: list[RestartButton] = []
    for run in runs:
        conf = min(boxes[i].confidence for i in run)
        if conf < min_confidence:
            reasons.append("low_confidence")
            continue
        text_rect = _union(boxes[i].rect for i in run)
        pill = _check_pill(img, text_rect)
        if pill.rect is None:
            reasons.append(pill.reason)
            continue
        others = [b for j, b in enumerate(boxes)
                  if j not in run and b.text.strip()
                  and not _is_label_fragment(b.text, spec.label, spec.tokenizer)]
        if any(_contains_center(pill.rect, b.rect) for b in others):
            reasons.append("extra_text")
            continue
        text = " ".join(boxes[i].text.strip() for i in sorted(run, key=lambda i: boxes[i].rect[0]))
        candidates.append(RestartButton(rect=pill.rect, text=text, confidence=conf))

    # The same physical button can be reported more than once (e.g. line + words).
    distinct: list[RestartButton] = []
    for c in sorted(candidates, key=lambda c: -c.confidence):
        if not any(_iou(c.rect, d.rect) >= _DEDUPE_IOU for d in distinct):
            distinct.append(c)

    if require_context and distinct:
        headings = [
            _union(boxes[i].rect for i in run)
            for target in spec.headings
            for run in _find_phrase_runs(boxes, target, _heading_tokens)
            if min(boxes[i].confidence for i in run) >= min_confidence
        ]
        with_ctx = [c for c in distinct if _has_context(c, headings)]
        if not with_ctx:
            return RestartDetection(None, "no_context", tuple(distinct), len(runs))
        distinct = with_ctx

    if len(distinct) > 1:
        return RestartDetection(None, "ambiguous", tuple(distinct), len(runs))
    if not distinct:
        reason = reasons[0] if len(set(reasons)) == 1 else ",".join(sorted(set(reasons)))
        return RestartDetection(None, reason or "no_pill", (), len(runs))
    return RestartDetection(distinct[0], "ok", tuple(distinct), len(runs))


def detect_restart_button(
    rgb: Any,
    *,
    reader: TextReader | None = None,
    require_context: bool = False,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> RestartDetection:
    """Like :func:`find_restart_button` but also explains a miss (for logs/UI)."""
    img, boxes = _read_boxes(rgb, reader, min_confidence)
    return _detect(img, boxes, _RESTART_SPEC, require_context=require_context, min_confidence=min_confidence)


def find_restart_button(
    rgb: Any,
    *,
    reader: TextReader | None = None,
    require_context: bool = False,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> RestartButton | None:
    """Return the unique "Începe din nou" button in ``rgb`` (pixel coords) or ``None``.

    ``reader`` defaults to a shared :class:`MacTextReader` (raises
    :class:`TextRecognitionUnavailableError` if Vision cannot be used).
    Use ``require_context=True`` when scanning a whole window/screen.
    """
    return detect_restart_button(
        rgb, reader=reader, require_context=require_context, min_confidence=min_confidence
    ).button


def _require_start_context(require_context: bool) -> None:
    if not require_context:
        raise ValueError("the start button always requires its intro heading; require_context=False is unsupported")


def detect_start_button(
    rgb: Any,
    *,
    reader: TextReader | None = None,
    require_context: bool = True,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    game: str | None = None,
) -> RestartDetection:
    """Like :func:`find_start_button` but also explains a miss (for logs/UI)."""
    _require_start_context(require_context)
    img, boxes = _read_boxes(rgb, reader, min_confidence)
    return _detect_start(img, boxes, game, min_confidence)


def find_start_button(
    rgb: Any,
    *,
    reader: TextReader | None = None,
    require_context: bool = True,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    game: str | None = None,
) -> RestartButton | None:
    """Return the unique intro "Începe acum" button in ``rgb`` (pixel coords) or ``None``.

    The heading "Explorează IQOS Maze" / "Explorează IQOS Flow" must sit above the
    button in the same panel, even for ROI crops; ``require_context=False``
    raises :class:`ValueError`. ``button.text`` is the matched OCR label.
    """
    return detect_start_button(
        rgb, reader=reader, require_context=require_context, min_confidence=min_confidence, game=game
    ).button


def _snake_result_lines(boxes: Sequence[TextBox], min_confidence: float) -> list[Rect]:
    """Rects of OCR lines holding a Snake result-card phrase (punctuation ignored)."""
    out = []
    for b in boxes:
        if b.confidence < min_confidence:
            continue
        words = "".join(ch if ch.isalnum() else " " for ch in normalize_text(b.text)).split()
        line = " " + " ".join(words) + " "
        if any(" " + p + " " in line for p in SNAKE_RESULT_PHRASES):
            out.append(b.rect)
    return out


def _detect_restart(img: np.ndarray, boxes, game: str | None, require_context: bool,
                    min_confidence: float) -> RestartDetection:
    det = _detect(img, boxes, _RESTART_SPEC, require_context=require_context, min_confidence=min_confidence)
    if det.button is not None or not require_context or game != "flow" or not SNAKE_RESULT_CONTEXT:
        return det
    if det.reason != "no_context":
        return det
    lines = _snake_result_lines(boxes, min_confidence)
    found = [c for c in det.candidates if _has_context(c, lines)]
    if len(found) == 1:
        return RestartDetection(found[0], "ok", (found[0],), det.label_boxes)
    return RestartDetection(None, "ambiguous" if found else det.reason, tuple(found) or det.candidates,
                            det.label_boxes)


def detect_game_button(
    rgb: Any,
    *,
    reader: TextReader | None = None,
    require_context: bool = True,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    game: str | None = None,
) -> RestartDetection:
    """One OCR read, both detectors. ``require_context`` applies to restart only
    (start always needs its intro heading). Valid buttons of both kinds -> ``"ambiguous"``."""
    img, boxes = _read_boxes(rgb, reader, min_confidence)
    restart = _detect_restart(img, boxes, game, require_context, min_confidence)
    start = _detect_start(img, boxes, game, min_confidence)
    labels = restart.label_boxes + start.label_boxes
    found = [d.button for d in (restart, start) if d.button is not None]
    if "ambiguous" in (restart.reason, start.reason) or len(found) > 1:
        cands = tuple(c for d in (restart, start) if d.reason in ("ok", "ambiguous") for c in d.candidates)
        return RestartDetection(None, "ambiguous", cands, labels)
    if found:
        return RestartDetection(found[0], "ok", (found[0],), labels)
    if restart.reason == start.reason:
        return RestartDetection(None, restart.reason, (), labels)
    return RestartDetection(None, f"restart:{restart.reason};start:{start.reason}", (), labels)


def find_game_button(
    rgb: Any,
    *,
    reader: TextReader | None = None,
    require_context: bool = True,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    game: str | None = None,
) -> RestartButton | None:
    """Unique restart *or* start button from a single OCR read, else ``None``.

    Use :func:`button_kind` on the result to pick the matching retry budget.
    """
    return detect_game_button(
        rgb, reader=reader, require_context=require_context, min_confidence=min_confidence, game=game
    ).button


# ----------------------------------------------------------------------------- Apple Vision OCR

class MacTextReader:
    """On-device OCR via Apple Vision (``VNRecognizeTextRequest``). No network, no files.

    Frameworks are imported lazily on first ``read``; Vision text recognition
    needs no TCC permission, so this never triggers a permission prompt.
    """

    def __init__(
        self,
        *,
        languages: Sequence[str] = ("ro-RO", "en-US"),
        accurate: bool = True,
        language_correction: bool = False,
        platform: str | None = None,
    ) -> None:
        self.languages = tuple(languages)
        self.accurate = accurate
        self.language_correction = language_correction
        self._platform = platform if platform is not None else sys.platform
        self._mods: tuple[Any, Any, Any, Any] | None = None
        self._lock = threading.Lock()
        self._resolved_languages: list[str] | None = None

    def _modules(self) -> tuple[Any, Any, Any, Any]:
        if self._mods is None:
            if self._platform != "darwin":
                raise TextRecognitionUnavailableError(
                    f"MacTextReader needs macOS (Apple Vision); running on {self._platform!r}. Inject a reader instead."
                )
            try:
                import objc  # type: ignore[import-not-found]
                import Foundation  # type: ignore[import-not-found]
                import Quartz  # type: ignore[import-not-found]
                import Vision  # type: ignore[import-not-found]
            except ImportError as exc:
                raise TextRecognitionUnavailableError(
                    f"PyObjC Vision bridge unavailable ({exc}); install pyobjc-framework-Vision "
                    "(plus pyobjc-framework-Quartz / -Cocoa)"
                ) from exc
            self._mods = (objc, Foundation, Quartz, Vision)
        return self._mods

    def available(self) -> bool:
        try:
            self._modules()
        except TextRecognitionUnavailableError:
            return False
        return True

    def _cgimage(self, rgb: np.ndarray) -> Any:
        _objc, Foundation, Quartz, _Vision = self._modules()
        h, w = rgb.shape[:2]
        rgba = np.empty((h, w, 4), dtype=np.uint8)
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
        data = rgba.tobytes()
        nsdata = Foundation.NSData.dataWithBytes_length_(data, len(data))
        provider = Quartz.CGDataProviderCreateWithCFData(nsdata)
        space = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
        info = Quartz.kCGImageAlphaNoneSkipLast | Quartz.kCGBitmapByteOrderDefault
        image = Quartz.CGImageCreate(w, h, 8, 32, w * 4, space, info, provider, None, False,
                                     Quartz.kCGRenderingIntentDefault)
        if image is None:
            raise TextRecognitionError("CGImageCreate failed")
        return image

    def _languages_for(self, request: Any) -> list[str]:
        if self._resolved_languages is None:
            wanted = list(self.languages)
            try:
                supported, _err = request.supportedRecognitionLanguagesAndReturnError_(None)
                supported_set = {str(s) for s in (supported or [])}
                if supported_set:
                    wanted = [lang for lang in wanted if lang in supported_set]
            except Exception:  # older Vision: keep requested list
                pass
            self._resolved_languages = wanted
        return self._resolved_languages

    def read(self, rgb: Any) -> list[TextBox]:
        img = _as_uint8_rgb(rgb)
        h, w = img.shape[:2]
        if h == 0 or w == 0:
            return []
        objc, Foundation, _Quartz, Vision = self._modules()
        with self._lock, objc.autorelease_pool():
            cg = self._cgimage(img)
            request = Vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(
                Vision.VNRequestTextRecognitionLevelAccurate if self.accurate
                else Vision.VNRequestTextRecognitionLevelFast
            )
            request.setUsesLanguageCorrection_(bool(self.language_correction))
            langs = self._languages_for(request)
            if langs:
                request.setRecognitionLanguages_(langs)
            # A bridged empty Python dict raises "key does not exist" in current
            # PyObjC; an explicit empty NSDictionary is accepted.
            options = Foundation.NSDictionary.dictionary()
            handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, options)
            ok, err = handler.performRequests_error_([request], None)
            if not ok:
                raise TextRecognitionError(f"Vision text request failed: {err}")
            out: list[TextBox] = []
            for obs in request.results() or []:
                cands = obs.topCandidates_(1)
                if not cands:
                    continue
                cand = cands[0]
                bb = obs.boundingBox()  # normalised, origin bottom-left
                nx, ny = float(bb.origin.x), float(bb.origin.y)
                nw, nh = float(bb.size.width), float(bb.size.height)
                out.append(TextBox(
                    text=str(cand.string()),
                    rect=(nx * w, (1.0 - ny - nh) * h, nw * w, nh * h),
                    confidence=float(cand.confidence()),
                ))
            return out


_DEFAULT_READER: Any = None
_DEFAULT_READER_LOCK = threading.Lock()


def _default_reader() -> Any:
    """The OS's OCR reader (macOS: :class:`MacTextReader`; see :mod:`arena_bot.platform.ocr`)."""
    global _DEFAULT_READER
    with _DEFAULT_READER_LOCK:
        if _DEFAULT_READER is None:
            from .platform.ocr import default_text_reader
            reader = default_text_reader()
            prepare = getattr(reader, "_modules", None) or reader.ensure
            prepare()  # fail fast with a typed error
            _DEFAULT_READER = reader
        return _DEFAULT_READER
