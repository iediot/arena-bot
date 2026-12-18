"""v18c: recognise the site's error page and stop the bot instead of idling on it.

Live round 20261210T231854180Z: at ~344 s, with the snake alive, the IQOS site replaced the whole page with its
error page ("Oops / Ceva nu a mers bine. Te rugăm să reîncarci pagina." and a "Reîncarcă pagina" outline button).
The bot only saw ``board_not_found`` and waited on that page for 8.4 hours.

The page is recognised from its pictogram, image-only (numpy + OpenCV, no OCR), centred on one anchor:

* an orange disk (~ (210, 137, 85)) with a white "!" inside it, diameter ``d``;
* the white outline "shoulders" around it: side walls at ~ +-1.55 d, shoulder tops at ~ 1.6 d above the disk;
* the white outline head ring, radius ~ 1.0 d, centred ~ 3.0 d above the disk;
* all of it on the page's flat dark background (~ (30, 31, 33)): no grey game board around the disk.

The game's own orange items (the "+50" hexagon has the same orange) sit on the grey board and have no head ring /
shoulders, the Restart card, the intro page, the leaderboard and the countdown have no orange disk with that
outline. Every length is relative to ``d``, so the frame can be the native board ROI, the recorder's 1/4 shots or a
whole Chrome window. Parts cut off by the frame edge are skipped, but enough of the pictogram must be visible.

:class:`SiteErrorWatch` is the temporal gate the runtime uses: the page must be seen on every check for
``confirm_s`` (and at least ``min_hits`` checks) before it reports; a single miss starts over. It never clicks,
reloads or sends input: the caller stops the bot.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

__all__ = ["SITE_ERROR_PAGE_V18C", "SITE_ERROR_GAMES", "SITE_ERROR_STATUS", "SiteErrorHit",
           "detect_site_error_page", "SiteErrorWatch", "SiteErrorMonitor", "window_frame"]

SITE_ERROR_PAGE_V18C = True     # kill switch (app.DesktopWorker reads it at start; False = no check at all)
SITE_ERROR_GAMES = ("flow",)    # games the runtime checks (validated on Snake recordings only)
# The stop reason / status text. The simple UI shows "Stopped: <reason>" cut at 72 characters, so keep it <= 63.
SITE_ERROR_STATUS = "Site error page (Oops… Reîncarcă pagina) · reload it by hand"

# ----------------------------------------------------------------------------- tunables
WORK_MAX_SIDE = 640            # frames are downscaled (INTER_AREA) so the longer side is at most this
MIN_DISK_PX = 6.0              # disk diameter in working pixels
DISK_ASPECT_MAX = 1.35
DISK_FILL = (0.45, 0.92)       # orange pixels / bbox (a disk is 0.785, minus the "!")
BANG_WHITE = (0.02, 0.35)      # light pixels inside the disk (the "!")
BANG_LIGHT_MIN = 120           # min channel of a "!" pixel (the orange is ~85; blurred white stays above)
WHITE_MIN = 130                # min channel of an outline stroke pixel (achromatic)
SURROUND_DARK_MIN = 0.55       # around the disk: page background
SURROUND_GREY_MAX = 0.10       # ... and no flat mid-grey (the game board is ~ (100..110) grey)
SURROUND_VISIBLE_MIN = 0.40
SIDE_ROWS_MIN = 0.70           # rows of the side-wall band that show a white wall pixel
TOP_ROWS_MIN = 0.50
HEAD_ANGLES_MIN = 10           # head ring angles inside the frame needed to judge it
HEAD_HIT_MIN = 0.70
HEAD_INSIDE_WHITE_MAX = 0.12

# geometry, in disk diameters relative to the disk centre (from the live shots)
SIDE_DX = (1.25, 1.90)
SIDE_DY = (-1.05, -0.25)
TOP_DX = (0.55, 1.30)
TOP_DY = (-1.90, -1.30)
HEAD_DY = -3.0
HEAD_R = (0.78, 1.25)
HEAD_INSIDE_R = 0.55
SURROUND_DX = 1.40
SURROUND_DY = (-1.50, 1.20)


@dataclass(frozen=True)
class SiteErrorHit:
    center: tuple[float, float]       # disk centre, pixels of the input frame
    diameter: float                   # disk diameter, pixels of the input frame
    head_seen: bool
    sides: int                        # shoulder side walls checked (inside the frame) and found


def _rgb(image) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"expected HxWx3 RGB(A) array, got shape {arr.shape}")
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _classes(img: np.ndarray):
    f = img.astype(np.int16)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    mx = f.max(axis=2)
    mn = f.min(axis=2)
    orange = (r >= 150) & (r - b >= 70) & (g - b >= 15) & (r - g >= 35) & (r - g <= 140)
    white = (mn >= WHITE_MIN) & (mx - mn <= 60)       # outline strokes (thin: blurred at small scales)
    dark = mx <= 75
    grey = (mn >= 80) & (mx <= 140) & (mx - mn <= 22)
    return orange, white, dark, grey


def _box(img_shape, cx, cy, x0, x1, y0, y1):
    """Clipped integer box [x0, x1) x [y0, y1) (offsets already in pixels), and its unclipped area."""
    h, w = img_shape[:2]
    ax0, ax1, ay0, ay1 = cx + x0, cx + x1, cy + y0, cy + y1
    full = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    bx0, bx1 = max(0, int(math.floor(ax0))), min(w, int(math.ceil(ax1)))
    by0, by1 = max(0, int(math.floor(ay0))), min(h, int(math.ceil(ay1)))
    return bx0, bx1, by0, by1, full


def _surround_ok(shape, cx, cy, d, white, dark, grey, orange) -> bool:
    bx0, bx1, by0, by1, full = _box(shape, cx, cy, -SURROUND_DX * d, SURROUND_DX * d,
                                    SURROUND_DY[0] * d, SURROUND_DY[1] * d)
    if bx1 <= bx0 or by1 <= by0 or full <= 0:
        return False
    ys, xs = np.mgrid[by0:by1, bx0:bx1]
    keep = (xs + .5 - cx) ** 2 + (ys + .5 - cy) ** 2 > (0.75 * d) ** 2
    n = int(keep.sum())
    if n < SURROUND_VISIBLE_MIN * full * 0.85:
        return False
    sl = (slice(by0, by1), slice(bx0, bx1))
    dark_f = float(dark[sl][keep].sum()) / n
    grey_f = float(grey[sl][keep].sum()) / n
    orange_f = float(orange[sl][keep].sum()) / n
    return dark_f >= SURROUND_DARK_MIN and grey_f <= SURROUND_GREY_MAX and orange_f <= 0.05


def _rows_with_white(white, cx, cy, dx0, dx1, dy0, dy1):
    """Fraction of rows in the band that hold a white pixel, or None when the band is not fully inside the frame
    horizontally or has fewer than 3 visible rows."""
    h, w = white.shape
    x0, x1 = cx + dx0, cx + dx1
    if x0 < 0 or x1 > w:
        return None
    bx0, bx1 = int(math.floor(x0)), int(math.ceil(x1))
    by0, by1 = max(0, int(math.floor(cy + dy0))), min(h, int(math.ceil(cy + dy1)))
    if by1 - by0 < 3 or bx1 <= bx0:
        return None
    return float(white[by0:by1, bx0:bx1].any(axis=1).mean())


def _sides(white, cx, cy, d):
    """(checked, found) side walls of the shoulders."""
    checked = found = 0
    for sign in (-1, 1):
        a, b = sorted((sign * SIDE_DX[0] * d, sign * SIDE_DX[1] * d))
        frac = _rows_with_white(white, cx, cy, a, b, SIDE_DY[0] * d, SIDE_DY[1] * d)
        if frac is None:
            continue
        checked += 1
        found += frac >= SIDE_ROWS_MIN
    return checked, found


def _tops(white, cx, cy, d):
    checked = found = 0
    for sign in (-1, 1):
        a, b = sorted((sign * TOP_DX[0] * d, sign * TOP_DX[1] * d))
        # columns, not rows: the shoulder top is a horizontal arc
        h, w = white.shape
        x0, x1 = cx + a, cx + b
        y0, y1 = cy + TOP_DY[0] * d, cy + TOP_DY[1] * d
        if x0 < 0 or x1 > w or y0 < 0 or y1 > h:
            continue
        bx0, bx1 = int(math.floor(x0)), int(math.ceil(x1))
        by0, by1 = int(math.floor(y0)), int(math.ceil(y1))
        if bx1 - bx0 < 3 or by1 <= by0:
            continue
        checked += 1
        found += float(white[by0:by1, bx0:bx1].any(axis=0).mean()) >= TOP_ROWS_MIN
    return checked, found


def _head(white, cx, cy, d):
    """(visible angles, hit fraction, inside white fraction) of the head ring."""
    h, w = white.shape
    hx, hy = cx, cy + HEAD_DY * d
    radii = np.linspace(HEAD_R[0] * d, HEAD_R[1] * d, max(4, int(round((HEAD_R[1] - HEAD_R[0]) * d)) + 2))
    visible = hits = 0
    for k in range(24):
        a = 2 * math.pi * k / 24
        xs = np.round(hx + radii * math.cos(a)).astype(int)
        ys = np.round(hy + radii * math.sin(a)).astype(int)
        if xs.min() < 0 or ys.min() < 0 or xs.max() >= w or ys.max() >= h:
            continue
        visible += 1
        hits += bool(white[ys, xs].any())
    frac = hits / visible if visible else 0.0
    bx0, bx1, by0, by1, _ = _box(white.shape, hx, hy, -HEAD_INSIDE_R * d, HEAD_INSIDE_R * d,
                                 -HEAD_INSIDE_R * d, HEAD_INSIDE_R * d)
    inside = float(white[by0:by1, bx0:bx1].mean()) if bx1 > bx0 and by1 > by0 else 0.0
    return visible, frac, inside


def _disks(orange, light, min_px):
    """Orange disk candidates with a white mark inside: (cx, cy, d) in working pixels."""
    n, labels, stats, cents = cv2.connectedComponentsWithStats(orange.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        if bw < min_px or bh < min_px or max(bw, bh) > DISK_ASPECT_MAX * min(bw, bh):
            continue
        if not DISK_FILL[0] <= area / float(bw * bh) <= DISK_FILL[1]:
            continue
        d = (bw + bh) / 2.0
        cx, cy = x + bw / 2.0, y + bh / 2.0
        ys, xs = np.mgrid[y:y + bh, x:x + bw]
        inner = (xs + .5 - cx) ** 2 + (ys + .5 - cy) ** 2 <= (0.42 * d) ** 2
        if not inner.any():
            continue
        wf = float(light[y:y + bh, x:x + bw][inner].mean())
        if not BANG_WHITE[0] <= wf <= BANG_WHITE[1]:
            continue
        out.append((cx, cy, d))
    return out


def detect_site_error_page(image, *, debug: bool = False):
    """The site's error-page pictogram in ``image`` (HxWx3 RGB, any scale) -> :class:`SiteErrorHit` or None."""
    img = _rgb(image)
    h0, w0 = img.shape[:2]
    if h0 < 16 or w0 < 16:
        return None
    scale = min(1.0, WORK_MAX_SIDE / float(max(h0, w0)))
    if scale < 1.0:
        img = cv2.resize(img, (max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))),
                         interpolation=cv2.INTER_AREA)
    orange, white, dark, grey = _classes(img)
    if int(orange.sum()) < MIN_DISK_PX * MIN_DISK_PX * 0.5:
        return None
    light = (img.min(axis=2) >= BANG_LIGHT_MIN) & ~orange
    for cx, cy, d in _disks(orange, light, MIN_DISK_PX):
        if not _surround_ok(img.shape, cx, cy, d, white, dark, grey, orange):
            if debug:
                print("  disk", (round(cx), round(cy), round(d, 1)), "surround fail")
            continue
        s_checked, s_found = _sides(white, cx, cy, d)
        t_checked, t_found = _tops(white, cx, cy, d)
        visible, frac, inside = _head(white, cx, cy, d)
        head_judged = visible >= HEAD_ANGLES_MIN
        head_ok = head_judged and frac >= HEAD_HIT_MIN and inside <= HEAD_INSIDE_WHITE_MAX
        if debug:
            print("  disk", (round(cx), round(cy), round(d, 1)), "sides", (s_checked, s_found),
                  "tops", (t_checked, t_found), "head", (visible, round(frac, 2), round(inside, 2)))
        if s_checked == 0 or s_found < s_checked:
            continue
        if t_checked and t_found < t_checked:
            continue
        if head_judged:
            if not head_ok:
                continue
        elif s_found < 2 or t_found < 1:
            continue        # head cut off by the frame: both shoulder walls and a shoulder top instead
        return SiteErrorHit((cx / scale, cy / scale), d / scale, head_ok, s_found)
    return None


class SiteErrorWatch:
    """Temporal gate: the error page on every check for ``confirm_s`` (and ``min_hits`` checks) -> confirmed.

    ``observe(hit, now)`` returns True once, when the page is confirmed. A miss (``hit`` falsy) resets the streak.
    """

    def __init__(self, confirm_s: float = 2.0, min_hits: int = 4, interval_s: float = 0.25):
        self.confirm_s = confirm_s
        self.min_hits = min_hits
        self.interval_s = interval_s
        self.streak = 0
        self.since = None
        self.next_check = -math.inf
        self.confirmed = False
        self.checks = 0
        self.last_hit = None
        self.last_t = None

    def due(self, now: float) -> bool:
        return not self.confirmed and now >= self.next_check

    def reset(self):
        self.streak = 0
        self.since = None

    def observe(self, hit, now: float) -> bool:
        self.next_check = now + self.interval_s
        self.last_t = now
        self.checks += 1
        if self.confirmed:
            return False
        if not hit:
            self.last_hit = None
            self.reset()
            return False
        self.last_hit = hit
        if self.streak == 0:
            self.since = now
        self.streak += 1
        if self.streak >= self.min_hits and now - self.since >= self.confirm_s:
            self.confirmed = True
            return True
        return False


def window_frame(io, rect):
    """Native capture of the game window ``rect`` (global points), clipped to the display holding most of it, or
    None (no rect / no display / capture failed). Read-only: the error page centres its pictogram in the page, and
    with another window width it may lie outside the board ROI."""
    if rect is None:
        return None
    try:
        x, y, w, h = (int(round(v)) for v in rect)
        best = None
        for d in getattr(io, "displays", lambda: [])():
            x0, y0 = max(x, int(round(d.x))), max(y, int(round(d.y)))
            x1 = min(x + w, int(round(d.x + d.width)))
            y1 = min(y + h, int(round(d.y + d.height)))
            if x1 - x0 >= 40 and y1 - y0 >= 40 and (best is None or (x1 - x0) * (y1 - y0) > best[2] * best[3]):
                best = (x0, y0, x1 - x0, y1 - y0)
        if best is None:
            return None
        return io.capture(best, native=True)
    except Exception:
        return None


class SiteErrorMonitor:
    """The runtime hook (app.DesktopWorker): checks the captured board-ROI frame while no board is recognised.

    ``tick(frame, now, board=..., window=...)`` returns True once, when the error page has been seen on every check
    for ``CONFIRM_S`` (at least ``MIN_HITS`` checks, one every ``INTERVAL_S``). A recognised board or one check
    without the page starts over. After ``WINDOW_AFTER_S`` without a board, a check whose ROI frame misses also
    looks at ``window()`` (a callable returning the whole game window, or None): on every check while the window
    shows the page, else at most once per ``WINDOW_RETRY_S`` (a capture of the whole window is not free; a check
    without one is a miss, as the streak is already broken). Detector errors count as a miss.
    It never clicks, reloads or sends a key: the caller stops the bot.
    """
    CONFIRM_S = 2.0
    MIN_HITS = 4
    INTERVAL_S = 0.25
    WINDOW_AFTER_S = 3.0
    WINDOW_RETRY_S = 1.0

    def __init__(self, detect=None):
        self.detect = detect_site_error_page if detect is None else detect
        self.watch = SiteErrorWatch(self.CONFIRM_S, self.MIN_HITS, self.INTERVAL_S)
        self.no_board_since = None
        self.hit = None             # the confirming detection
        self.source = None          # "roi" or "window" of the last hit
        self.window_checks = 0
        self.window_miss_t = None   # time of the last window capture without the page
        self.errors = 0

    def _look(self, frame):
        if frame is None:
            return None
        try:
            return self.detect(frame)
        except Exception:
            self.errors += 1
            return None

    def tick(self, frame, now, *, board, window=None) -> bool:
        if self.watch.confirmed:
            return False
        if board:
            self.no_board_since = None
            self.window_miss_t = None
            self.watch.reset()
            return False
        if self.no_board_since is None:
            self.no_board_since = now
        if not self.watch.due(now):
            return False
        hit, source = self._look(frame), "roi"
        if (hit is None and window is not None and now - self.no_board_since >= self.WINDOW_AFTER_S
                and (self.window_miss_t is None or now - self.window_miss_t >= self.WINDOW_RETRY_S)):
            self.window_checks += 1
            try:
                wf = window()
            except Exception:
                self.errors += 1
                wf = None
            hit, source = self._look(wf), "window"
            self.window_miss_t = None if hit is not None else now
        if hit is not None:
            self.source = source
        if self.watch.observe(hit, now):
            self.hit = hit
            return True
        return False

    def event_fields(self) -> dict:
        h = self.hit
        out = {"source": self.source, "checks": self.watch.checks, "streak": self.watch.streak,
               "seen_s": (round(self.watch.last_t - self.watch.since, 2)
                          if self.watch.since is not None and self.watch.last_t is not None else None)}
        if h is not None:
            out.update(center=[round(h.center[0], 1), round(h.center[1], 1)], d=round(h.diameter, 1),
                       head=h.head_seen, sides=h.sides)
        return out
