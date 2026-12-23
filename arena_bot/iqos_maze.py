"""Read-only recognizer for the IQOS Arena "Maze" board (a Pac-Man-like grid).

Works purely on captured RGB pixels (a board crop or a full screenshot): no
clicks, no inputs, no network/DOM access and no game internals. Produces the
same ``MazeObservation``/``MazeState`` as ``arena_bot.maze`` so the existing
planner (``choose_maze_move``) can consume it.

Calibrated:

* board: 21 x 15 grid of gray rounded wall cells (fill ~(82,84,88), rim ~(93,95,99))
  on a dark background (~(32,34,37) .. (36,44,47)); the wall layout changes between
  rounds, so it is re-read from every frame (no static wall map);
* pellets: tiny white dots (~7 px wide at 2x) -> brightness components, not medians;
* bonuses: small cyan diamonds (~17 px at 2x) -> pellets too (also in ``bonuses``);
  the icon-less required power orb (round turquoise disc, r .15-.23 pitch pulse) too;
* player: cyan IQOS "droplet" ring drawn as three thin arcs -> a cyan sprite with a
  low fill ratio (hollow). It must be unique, otherwise the frame fails closed;
* everything else colored and sprite-sized is danger (``enemies``) unless it is
  POSITIVELY identified as a known pickup (see "Sprite semantics" below);
* large cyan pills ("Inghet", "+200", "+5" toasts) are overlays: cells under them
  are occluded and keep their last known wall/pellet state.

Sprites tween between cells; positions are quantized to the nearest passable cell
and an enemy that straddles two cells occupies both.

Sprite semantics (measured on live-maze-board-00..23 and live-latency-maze/, see
tests/test_maze_semantics.py for the replay evidence)
--------------------------------------------------------------------------------
Every non-player sprite's colour mask is sampled in a one-cell window, resized to
32x32 and compared (soft IoU, +-2 px shift) with two binary silhouettes averaged
from the real captures (``_FREEZE_ART``/``_FLAME_ART``). Measured on both
recordings (pitch 49.5 and 45.4 px): freeze icon 0.88..0.90 vs. every other class
<= 0.74; flame silhouette (red/yellow and cyan frozen) 0.87..0.89 vs. cyan icons
<= 0.56.

* ``powerups`` = positively identified, collectible utility pickups. No effect is
  implied (no immunity, no duration): the planner may rank them, nothing else
  is relaxed. Two classes, each a strict silhouette match (``powerup_kinds``
  maps reported cells to ``"freeze"``/``"utility"`` for diagnostics):
  - freeze: a cyan sprite matching the freeze icon (head disc, side dots, bowl
    with a star cut-out) by a wide margin over the flame silhouette;
  - utility: the cyan heart-with-arrow icon (``_HEART_ART``), beating BOTH the
    freeze and the flame silhouettes by ``shape_margin``. Live (pitch 45.4, real
    frames resampled to 30..57 px): heart 0.84..0.91; leaf 0.72 (fails both the
    threshold and the margin), bust/players/flames/freeze icon <= 0.56. Evidence
    that it is a safe pickup: live-latency-maze frame 19 it vanished as the ring
    reached the neighbouring cell and was then drawn inside the ring until frame
    361; the game carried on. (No flame touched the player during the carry, so
    nothing is assumed about protection.)
  Either needs a board pitch >= ``shape_min_pitch`` and the same class at the
  same spot in two consecutive frames; until then it stays an enemy (and a
  hazard). Once confirmed it is remembered while occluded (toast/flame over it)
  or briefly invisible (the freeze icon blinks dim before expiring), dropped as
  soon as the player's cell enters it (consumed; no longer when merely
  unseen with the ring <= 1.1 cells away -- a blinking diamond next to the player
  was faked as a pickup), after ``powerup_grace`` s unseen, on reset and on a layout change. It is never
  in ``enemies``/``pellets``; the player carrying an icon in its ring is the
  player.
  - flameHunter (2026-12-04, peer-reviewed P2): the cyan bust-with-sparkles icon
    (``_BUST_ART``; public client sprite power-frenzy = flameHunter), >=
    ``bust_min_score`` and beating freeze, flame, heart AND leaf silhouettes by
    ``shape_margin``; same pitch floor, 2-frame confirmation, grace and consume
    rules. Kind ``"flameHunter"`` is value-only: no edibility, no duration.
  - P3 (2026-12-04, peer fb066ae3 gates G1-G4 passed): heart, bust and the leaf
    (public power-speed, ``_LEAF_ART``) form one non-freeze collectible GROUP
    (``_is_group``: best of the three >= 0.80 and beating freeze AND flame by
    ``shape_margin``; label = argmax -> "utility" / "flameHunter" / "speed"). All
    value-only; in-group label swaps change no decision. Freeze is tested first.
  - CV: magnet (public power-magnet, cyan 5-point star, ``_MAGNET_ART``) beating
    every other cyan silhouette by ``shape_margin``; goldRush/x3 (public power-gold-rush,
    low-saturation blue+white faceted diamond, NOT cyan) via a blue-hue gate and a
    colour|white silhouette (``_GOLDRUSH_ART``). Both derived from the cached first-party
    sprites, value-only labels. A FIRST sighting of any
    pickup candidate is a static hazard (blocked, not a mover) unless something lethal or
    moving was next to it in the previous frame (then it stays an enemy, as before).
    Labels are icons on the board, never active-effect truth.
  Any unmatched cyan shape stays a hazard.
* ``frozen_enemies``: a cyan sprite with the flame silhouette that stayed put
  (<= ``still_tolerance`` cells) for >= ``frozen_min_s``. It stays in ``enemies``
  (contact lethal); a moving or not-yet-verified cyan flame is a normal enemy.
* ``hazards``: danger sprites that are neither flames nor confirmed pickups
  (other cyan icons seen live: a "leaf", a bust with sparkles, and freeze- or
  heart-shaped candidates awaiting confirmation). They are also in
  ``enemies``; ``unidentified`` lists them for diagnostics.
* ``enemy_predictions``: next-step cells for non-cyan flames tracked by colour
  class (red/yellow/purple...). Only when exactly one flame of that class is seen
  now and in the previous frame (<= ``track_max_gap`` s ago), the jump passes a
  speed gate, and the motion has a clear axis. The leading cell's passable
  neighbours except straight back (no reversal was observed in ~1240 tracked
  frame pairs) bounded by walls and the grid (wrap only when ``wrap``). A paused
  flame keeps its last direction for ``track_max_gap`` s. No prediction otherwise.

All semantic/temporal memory (pickup anchors/memory, frozen anchors, flame tracks,
occluded pellets, player history) is cleared by ``reset()``, when the board
geometry changes, when >= 3 wall cells seen in both frames change (new layout;
remembered walls are dropped too), and when time runs backwards; anchors and
tracks also need consecutive frames <= ``track_max_gap`` apart.

Phantom walls: a flame's dark inner shading can pass the gray wall test at a cell
centre (107 of 842 recorded 23x15 frames). Sprites only stand on passable cells,
so a centre patch covered by sprite pixels keeps its previous wall state
(passable if unknown). Replay: 60 such cells fixed, no real wall ever removed.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import time
from typing import Any

import cv2
import numpy as np

from dataclasses import fields as _dc_fields

from .maze import MazeObservation, MazeState
from .model import Cell, Direction

_STATE_FIELDS = frozenset(f.name for f in _dc_fields(MazeState))

__all__ = [
    "IQOSMazeConfig", "IQOSMazeTracker", "BoardGeometry", "Sprite",
    "find_maze_grid", "locate_maze_board", "DEFAULT_COLS", "DEFAULT_ROWS",
    "FREEZE_SILHOUETTE", "FLAME_SILHOUETTE", "HEART_SILHOUETTE", "shape_window",
    "silhouette_scores", "shape_scores", "BUST_SILHOUETTE", "LEAF_SILHOUETTE", "bust_scores", "magnet_score", "goldrush_scores", "MAGNET_SILHOUETTE", "GOLDRUSH_SILHOUETTE",
]

DEFAULT_COLS = 21
DEFAULT_ROWS = 15

# HSV thresholds (OpenCV scale: H 0..179, S/V 0..255).
WALL_S_MAX = 70
WALL_V_MIN, WALL_V_MAX = 62, 165
WHITE_S_MAX, WHITE_V_MIN = 70, 170
COLOR_S_MIN, COLOR_V_MIN = 80, 80
WEAK_S_MIN, WEAK_V_MIN = 50, 60      # includes the dim thin sides of the player ring
CYAN_H_MIN, CYAN_H_MAX = 78, 102


# ------------------------------------------------------------------ geometry

@dataclass(frozen=True)
class BoardGeometry:
    """Board rectangle in input-image pixels plus the grid it holds."""
    x: float
    y: float
    pitch_x: float
    pitch_y: float
    cols: int
    rows: int

    @property
    def width(self) -> float:
        return self.pitch_x * self.cols

    @property
    def height(self) -> float:
        return self.pitch_y * self.rows

    @property
    def rect(self) -> tuple[int, int, int, int]:
        return (int(round(self.x)), int(round(self.y)),
                int(round(self.width)), int(round(self.height)))

    @classmethod
    def from_rect(cls, rect: tuple[float, float, float, float], cols: int, rows: int) -> "BoardGeometry":
        x, y, w, h = (float(v) for v in rect)
        if w <= 0 or h <= 0 or cols < 2 or rows < 2:
            raise ValueError(f"bad board rect {rect} / grid {cols}x{rows}")
        return cls(x, y, w / cols, h / rows, int(cols), int(rows))


def _to_rgb_u8(rgb: Any) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"expected HxWx3/4 image, got shape {arr.shape}")
    arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.max(initial=0) <= 1.0 else 1.0
        arr = np.clip(arr * scale, 0, 255)
    return np.ascontiguousarray(arr.astype(np.uint8))


def _wall_mask(hsv: np.ndarray) -> np.ndarray:
    s, v = hsv[..., 1], hsv[..., 2]
    return (s <= WALL_S_MAX) & (v >= WALL_V_MIN) & (v <= WALL_V_MAX)


def find_maze_grid(rgb: Any, cols: int | None = None, rows: int | None = None) -> BoardGeometry | None:
    """Find the densest lattice of equal gray rounded squares (the wall cells).

    Works on a board crop or a full screenshot at any scale. ``cols``/``rows``
    (if given) must match the detected grid, otherwise None is returned.
    """
    return _find_grid(_to_rgb_u8(rgb), cols, rows)[0]


def _find_grid(img: np.ndarray, cols: int | None, rows: int | None) -> tuple[BoardGeometry | None, str]:
    geo, why, _info = _find_grid_info(img, cols, rows)
    return geo, why


def _circular_phase(v: np.ndarray, period: float) -> float:
    """Lattice phase of positions ``v`` (0..period). A plain median of
    ``v mod period`` breaks when the phase sits at the 0/period seam (half the
    centroids just below a multiple, half just above: median lands mid-cell)."""
    ang = 2.0 * np.pi * np.asarray(v, float) / period
    phase = np.arctan2(np.sin(ang).mean(), np.cos(ang).mean()) * period / (2.0 * np.pi)
    return float(phase % period)


EDGE_MIN = 0.75   # IQOS boards: every perimeter row/column is >= 75% wall squares (tunnels excepted)
# REQ-CV-1: a smaller board aligned inside the locked lattice must show a clearly
# complete perimeter (real boards: perimeter 0.93, densest interior line 0.81).
SHRINK_EDGE_MIN = 0.85
# REQ-CV-2: known wall cells that may vanish into an open (2x2+) area before the
# frame is treated as obscured by an overlay; player cells needed to accept a
# persistent open area as a genuine layout.
OBSCURED_MIN_WALLS = 3
OPEN_AREA_ACCEPT_CELLS = 3
# REQ-CV-3 visible-board evidence for an open region vs its local background:
# median colour difference (max channel), share of pixels > STRUCT_DELTA away
# (text, borders, box edges; pellets/sprites excluded), new-level wall changes.
REGION_DIFF_MAX = 4.0
REGION_STRUCT_DELTA = 14
REGION_STRUCT_MAX = 0.004
REGION_CELL_STRUCT = 0.02
BROAD_CHANGE_WALLS = 6


GRID_ON_CROP = True      # kill switch
GRID_CROP_MARGIN = 1.5   # cells around the locked board


def _find_grid_info(img: np.ndarray, cols: int | None, rows: int | None
                    ) -> tuple[BoardGeometry | None, str, dict[str, float]]:
    """``_find_grid`` plus diagnostics: ``edge_cov`` = minimum over the four
    lattice edges of the fraction of edge positions holding a wall square (a
    clipped capture or a lattice cut by an overlay has an interior row/column
    as its edge, far below ``EDGE_MIN``)."""
    info: dict[str, float] = {}
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    mask = _wall_mask(hsv).astype(np.uint8)
    n, _lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=4)
    if n <= 1:
        return None, "no gray pixels", info
    w, h, a = st[1:, 2].astype(float), st[1:, 3].astype(float), st[1:, 4].astype(float)
    ok = (w >= 5) & (h >= 5) & (w / np.maximum(h, 1) <= 1.35) & (h / np.maximum(w, 1) <= 1.35) \
        & (a >= 0.7 * w * h)
    idx = np.nonzero(ok)[0]
    if len(idx) < 8:
        return None, f"only {len(idx)} gray squares", info
    size = (w[idx] + h[idx]) / 2
    # Dominant square size: the one most other squares agree with (+-15%).
    agree = (np.abs(size[:, None] - size[None, :]) <= 0.15 * size[:, None]).sum(axis=1)
    best = int(np.argmax(agree + size / (size.max() * 10)))  # tie -> larger
    s0 = float(np.median(size[np.abs(size - size[best]) <= 0.15 * size[best]]))
    keep = idx[np.abs(size - s0) <= 0.18 * s0]
    if len(keep) < 8:
        return None, f"only {len(keep)} equal gray squares", info
    pts = cen[1:][keep]
    dx = pts[None, :, 0] - pts[:, None, 0]
    dy = pts[None, :, 1] - pts[:, None, 1]
    same_row = (np.abs(dy) < 0.3 * s0) & (dx > s0 * 0.9) & (dx < s0 * 1.7)
    same_col = (np.abs(dx) < 0.3 * s0) & (dy > s0 * 0.9) & (dy < s0 * 1.7)
    if not same_row.any() or not same_col.any():
        return None, "squares do not form a grid", info
    px = float(np.median(dx[same_row]))
    py = float(np.median(dy[same_col]))
    # Largest cluster of squares linked across at most one empty row/column
    # (the tunnel row has no walls at all).
    link = (np.abs(dx) <= 2.6 * px) & (np.abs(dy) <= 2.6 * py)
    m = len(pts)
    label = -np.ones(m, dtype=int)
    cur = 0
    for i in range(m):
        if label[i] >= 0:
            continue
        stack = [i]
        label[i] = cur
        while stack:
            j = stack.pop()
            for k in np.nonzero(link[j] & (label < 0))[0]:
                label[k] = cur
                stack.append(int(k))
        cur += 1
    pts = pts[label == np.bincount(label).argmax()]
    if len(pts) < 8:
        return None, f"largest wall cluster has only {len(pts)} squares", info
    # Lattice phase (circular mean: robust at the 0/pitch seam); drop squares off the lattice.
    phx = _circular_phase(pts[:, 0], px)
    phy = _circular_phase(pts[:, 1], py)
    gx = (pts[:, 0] - phx) / px
    gy = (pts[:, 1] - phy) / py
    on = (np.abs(gx - np.round(gx)) < 0.2) & (np.abs(gy - np.round(gy)) < 0.2)
    if on.mean() < 0.85:
        return None, f"only {on.mean():.0%} of wall squares on one lattice", info
    pts = pts[on]
    x0, x1 = float(pts[:, 0].min()), float(pts[:, 0].max())
    y0, y1 = float(pts[:, 1].min()), float(pts[:, 1].max())
    nc = int(round((x1 - x0) / px)) + 1
    nr = int(round((y1 - y0) / py)) + 1
    if nc < 3 or nr < 3:
        return None, f"grid too small ({nc}x{nr})", info
    if (cols is not None and nc != cols) or (rows is not None and nr != rows):
        return None, f"found {nc}x{nr} grid, expected {cols}x{rows}", info
    px = (x1 - x0) / (nc - 1)
    py = (y1 - y0) / (nr - 1)
    ix = np.round((pts[:, 0] - x0) / px).astype(int)
    iy = np.round((pts[:, 1] - y0) / py).astype(int)
    occ = np.zeros((nr, nc), bool)
    occ[np.clip(iy, 0, nr - 1), np.clip(ix, 0, nc - 1)] = True
    info["edge_cov"] = float(min(occ[0].mean(), occ[-1].mean(), occ[:, 0].mean(), occ[:, -1].mean()))
    info["squares"] = float(occ.sum())
    info["occ"] = occ           # v19.5m2: wall-square occupancy (rows x cols) for _snap_known_grid
    return BoardGeometry(x0 - px / 2, y0 - py / 2, px, py, nc, nr), "ok", info


# v19.5m2 (L5 "Maze board is clipped: 27x17 lattice", live v19.5 2026-12-14, 2/2 L5 starts): the IQOS boards come
# in four sizes only (rec-archive-maze, 451 level starts: L1-L2 21x15, L3 23x15, L4 23x17, L5 25x17). The 25-column
# L5 board fills the game panel, so a few gray, square-ish blobs at the panel edge can sit on the lattice phase and
# link to the board across one empty column (the cluster link spans 2.6 pitches): a 27-column lattice whose outer
# column is sparse fails the perimeter check, and v16.10 then rejected every L5 frame. _snap_known_grid accepts the
# known-size board INSIDE such a lattice. Used only where the tracker would otherwise report "clipped", and only for
# a lattice that is not itself a known size (a known-size lattice with a weak edge is a real clip / overlay: as before).
KNOWN_GRIDS = ((21, 15), (23, 15), (23, 17), (25, 17))
SNAP_KNOWN_GRID = True      # kill switch: False = v16.10 (reject the whole lattice as clipped)
SNAP_MAX_OUTSIDE = 0.10     # wall squares outside the snapped board: at most this share of all lattice squares


def _snap_known_grid(geo: BoardGeometry, info: dict) -> tuple[BoardGeometry | None, str]:
    """The single known-size board inside an over-wide lattice ``geo`` (from ``_find_grid_info``), or None.

    Accepted only when: the lattice is not itself a known size; the sub-board has a strong perimeter (every edge
    >= SHRINK_EDGE_MIN, the REQ-CV-1 bar: real perimeters 0.93, densest interior line 0.81); every trimmed
    row/column is sparse (< EDGE_MIN: it cannot be a board perimeter); at most SNAP_MAX_OUTSIDE of the squares lie
    outside; and the largest such sub-board is unique (no ambiguity about where the board is)."""
    occ = info.get("occ") if isinstance(info, dict) else None
    if occ is None or not SNAP_KNOWN_GRID:
        return None, "no occupancy"
    nr, nc = occ.shape
    if (nc, nr) in KNOWN_GRIDS:
        return None, "lattice is a known size"
    total = float(occ.sum())
    col_cov = occ.mean(axis=0)
    row_cov = occ.mean(axis=1)
    found = []
    for kc, kr in KNOWN_GRIDS:
        if kc > nc or kr > nr:
            continue
        for oy in range(nr - kr + 1):
            for ox in range(nc - kc + 1):
                sub = occ[oy:oy + kr, ox:ox + kc]
                cov = float(min(sub[0].mean(), sub[-1].mean(), sub[:, 0].mean(), sub[:, -1].mean()))
                if cov < SHRINK_EDGE_MIN:
                    continue
                trimmed = list(col_cov[:ox]) + list(col_cov[ox + kc:]) + list(row_cov[:oy]) + list(row_cov[oy + kr:])
                if trimmed and max(trimmed) >= EDGE_MIN:
                    continue
                if total <= 0 or (total - float(sub.sum())) > SNAP_MAX_OUTSIDE * total:
                    continue
                found.append((kc * kr, kc, kr, ox, oy, cov))
    if not found:
        return None, "no known-size board inside"
    top = max(f[0] for f in found)
    best = [f for f in found if f[0] == top]
    if len(best) != 1:
        return None, "ambiguous"
    _a, kc, kr, ox, oy, cov = best[0]
    return (BoardGeometry(geo.x + ox * geo.pitch_x, geo.y + oy * geo.pitch_y, geo.pitch_x, geo.pitch_y, kc, kr),
            f"{nc}x{nr} -> {kc}x{kr} at +{ox},+{oy} (edge {cov:.2f})")


def locate_maze_board(rgb: Any, cols: int | None = None, rows: int | None = None) -> tuple[int, int, int, int]:
    """Return the board rectangle ``(x, y, w, h)`` in input pixels.

    Raises ValueError when no wall lattice (of the requested size) is found.
    """
    geo, why = _find_grid(_to_rgb_u8(rgb), cols, rows)
    if geo is None:
        raise ValueError(f"maze board not found: {why}")
    return geo.rect


# -------------------------------------------------------------------- shapes

def _solidity(mask: np.ndarray) -> float:
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is None:
        return 1.0
    hull = cv2.contourArea(cv2.convexHull(pts))
    return float(min(1.0, mask.sum() / hull)) if hull > 0 else 1.0


def _hole_fraction(mask: np.ndarray, cell: float) -> float:
    """Area enclosed by the (lightly closed) mask that is not part of it,
    relative to the filled shape: ~0.2-0.6 for the hollow player ring (with or
    without an icon inside), ~0 for filled sprites.

    The closing kernel is the odd size nearest 0.12 cell. (``round() | 1`` gave
    5 px = 0.17 cell at a 30 px pitch, which filled the thin dark gap between the
    ring and a carried icon: the carrying player was lost in 35% of the 30 px
    frames, now 14%; 34..57 px are unchanged.)"""
    k = max(3, 2 * int(round((0.12 * cell - 1) / 2)) + 1)
    m = np.pad(mask.astype(np.uint8), k + 2)
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    flood = closed.copy()
    cv2.floodFill(flood, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 1)
    hole = flood == 0
    filled = int((closed.astype(bool) | hole).sum())
    return float(hole.sum()) / filled if filled else 0.0


# ------------------------------------------------------------ sprite silhouettes
# 32x32 colour-mask silhouettes in a one-cell window centred on the sprite's
# bbox, binarized means of the real captures (freeze icon: live-maze-board-00/01
# at (3,9) + live-latency-maze frames 425..645 at (2,11); flame: red/yellow and
# cyan frozen flames of both recordings).
_FREEZE_ART = """
................................
................................
................................
................................
...............#................
............#######.............
...........########.............
...........#########............
..........###########...........
..........###########...........
.....####.###########..###......
.....###############..#####.....
.....#####.#########..#####.....
.....#####..#######...#####.....
......###....####......###......
................................
....########........########....
...##########################...
...##########################...
...##########################...
....###########..###########....
.......######.....#######.......
.......#######....#######.......
.......#######....#######.......
.......##################.......
.......#################........
........################........
...............##...............
................................
................................
................................
................................
"""
_FLAME_ART = """
................................
................................
................................
...............##...............
.............#####..............
.............####...............
............#####...............
...........######...............
...........######...............
...........#######..##..........
...........#######..###.........
...........########.####........
........##.#############........
.......##################.......
.......##################.......
......#########.##########......
......#########.##########......
......#########..#########......
......#########..#########......
.....##########...#########.....
......#########....#######......
......######.##.....######......
......######.##.....######......
......######........######......
.......#####........#####.......
........####........####........
........####........####........
..........###......####.........
...........###....###...........
................................
................................
................................
"""
# Heart-with-arrow utility icon: colour mask of live-latency-maze frames 0..18 at
# (13,13) (the only sighting; static, so all 19 windows are identical). Frame 19:
# it vanished as the player ring reached the neighbouring cell and was then drawn
# inside the ring until frame 361; the game carried on (see tests).
_HEART_ART = """
................................
................................
................................
................................
..........#...........#.........
.........###........####........
......#########..##########.....
.....#######################....
.....#######################....
....#########################...
...##########################...
...#################....######..
...##################...######..
...#################....######..
....###############..##.#####...
....########..####..###.#####...
.....######..#.##..####.####....
.....#####..##....##########....
.......##..####..##########.....
..........################......
.........################.......
..........##############........
..........#############.........
............##########..........
............#########...........
.............#######............
...............####.............
...............###..............
................................
................................
................................
................................
"""
# flameHunter ("power-frenzy") icon: bust + two sparkles. Binarized mean colour
# mask of live-latency-maze frames 735/760/800/840/858 at (11,2) (single sighting).
# Identity: public client texture table Y.flameHunter -> power-frenzy.d48010b8...webp
# and real-crop IoU best match at 4 scales.
# Value-only collectible: no edibility or duration is inferred from the icon.
_BUST_ART = """
................................
................................
................................
................................
................................
...............###..............
.............#######............
............#########...........
............#########...........
............#########...........
............#########....##.....
............#########....###....
......#.....#########....###....
.....###....#########....##.....
....#####.....#####.............
.....###.......###..............
.....###....###.................
...........#############........
.........################.......
.........################.......
........#################.......
........#################.......
........#################.......
........#################.......
........#################.......
.........################.......
..........#############.........
................................
................................
................................
................................
................................
"""
# "Leaf" (public power-speed) icon at (7,11), frames 106..300. NEGATIVE competitor
# only: the leaf stays an unidentified hazard (its margin vs the heart is < 0.2).
_LEAF_ART = """
................................
................................
................................
..................##............
.................###............
.....####.......#####...........
....#######.....######....##....
....########...#############....
....#########################...
...##########################...
...##########################...
...##########################...
...##########################...
...##########################...
...#########################....
...#########################....
...########################.....
...######################.......
...#####################........
...#####################........
.....##################.........
.....#################..........
......###############...........
......###############...........
......###############...........
........############............
........############............
..........#########.............
.............#####..............
................................
................................
................................
"""
# CV: magnet (public power-magnet.04cade56...webp, sha256 2a0b084d...). Colour mask of
# the sprite rendered at 0.82 pitch (the scale at which the public freeze/shield/frenzy/speed
# sprites reproduce the capture-derived arts above at IoU 0.88/0.84/0.84/0.92).
_MAGNET_ART = """
................................
................................
................................
................................
...............##...............
..............###...............
..............####..............
.............#####..............
.............######.............
............########............
............########............
.........##############.........
...#########################....
...##########################...
....########################....
.....######################.....
......####################......
.......##################.......
........################........
........###############.........
........###############.........
........###############.........
........################........
........################........
........################........
........######...#######........
........####........####........
........##............##........
................................
................................
................................
................................
"""
# CV: goldRush/x3 (public power-gold-rush.34a3689c...webp, sha256 6ced2873...): faceted
# diamond, median hue 205 deg, sat 0.40 -> half its pixels miss the colour mask; silhouette
# of colour|bright pixels at 0.82 pitch.
_GOLDRUSH_ART = """
................................
................................
................................
................................
................................
..........############..........
........################........
......####################......
.....######################.....
....########################....
...##########################...
...##########################...
...##########################...
....########################....
.....######################.....
......####################......
.......##################.......
........################........
.........##############.........
.........#############..........
..........###########...........
...........#########............
............#######.............
.............######.............
..............####..............
...............##...............
................................
................................
................................
................................
................................
................................
"""
SHAPE_N = 32
SHAPE_SHIFT = 2


def _art(text: str) -> np.ndarray:
    rows = [ln for ln in text.strip("\n").splitlines()]
    arr = np.array([[ch == "#" for ch in ln] for ln in rows], np.float32)
    if arr.shape != (SHAPE_N, SHAPE_N):
        raise ValueError(f"silhouette must be {SHAPE_N}x{SHAPE_N}, got {arr.shape}")
    return arr


def _shifted(t: np.ndarray, s: int = SHAPE_SHIFT) -> np.ndarray:
    out = []
    for dy in range(-s, s + 1):
        for dx in range(-s, s + 1):
            m = np.zeros_like(t)
            ys = slice(max(0, dy), SHAPE_N + min(0, dy))
            yd = slice(max(0, -dy), SHAPE_N + min(0, -dy))
            xs = slice(max(0, dx), SHAPE_N + min(0, dx))
            xd = slice(max(0, -dx), SHAPE_N + min(0, -dx))
            m[ys, xs] = t[yd, xd]
            out.append(m)
    return np.stack(out)


FREEZE_SILHOUETTE = _art(_FREEZE_ART)
FLAME_SILHOUETTE = _art(_FLAME_ART)
HEART_SILHOUETTE = _art(_HEART_ART)
_FREEZE_SHIFTS = _shifted(FREEZE_SILHOUETTE)
_FLAME_SHIFTS = _shifted(FLAME_SILHOUETTE)
_HEART_SHIFTS = _shifted(HEART_SILHOUETTE)
BUST_SILHOUETTE = _art(_BUST_ART)
LEAF_SILHOUETTE = _art(_LEAF_ART)
_BUST_SHIFTS = _shifted(BUST_SILHOUETTE)
_LEAF_SHIFTS = _shifted(LEAF_SILHOUETTE)
MAGNET_SILHOUETTE = _art(_MAGNET_ART)
GOLDRUSH_SILHOUETTE = _art(_GOLDRUSH_ART)
_MAGNET_SHIFTS = _shifted(MAGNET_SILHOUETTE)
_GOLDRUSH_SHIFTS = _shifted(GOLDRUSH_SILHOUETTE)


def shape_window(mask: np.ndarray, cx: float, cy: float, wx: float, wy: float) -> np.ndarray:
    """``mask`` (bool, any size) sampled in a ``wx`` x ``wy`` px window centred at
    (cx, cy) px (zero outside), resized to SHAPE_N x SHAPE_N coverage values."""
    x0, y0 = int(round(cx - wx / 2)), int(round(cy - wy / 2))
    w, h = max(1, int(round(wx))), max(1, int(round(wy)))
    out = np.zeros((h, w), np.float32)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(mask.shape[1], x0 + w), min(mask.shape[0], y0 + h)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = mask[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (SHAPE_N, SHAPE_N), interpolation=cv2.INTER_AREA)


def _best_iou(shifts: np.ndarray, win: np.ndarray) -> float:
    inter = np.minimum(shifts, win[None]).sum(axis=(1, 2))
    union = np.maximum(shifts, win[None]).sum(axis=(1, 2))
    return float(np.max(inter / np.maximum(union, 1e-6)))


def silhouette_scores(win: np.ndarray) -> tuple[float, float]:
    """(freeze icon, flame) best soft IoU of a SHAPE_N x SHAPE_N window."""
    return _best_iou(_FREEZE_SHIFTS, win), _best_iou(_FLAME_SHIFTS, win)


def shape_scores(win: np.ndarray) -> tuple[float, float, float]:
    """(freeze icon, flame, heart-with-arrow icon) best soft IoU of a window."""
    return (_best_iou(_FREEZE_SHIFTS, win), _best_iou(_FLAME_SHIFTS, win),
            _best_iou(_HEART_SHIFTS, win))


def bust_scores(win: np.ndarray) -> tuple[float, float]:
    """(flameHunter bust icon, leaf icon) best soft IoU of a window."""
    return _best_iou(_BUST_SHIFTS, win), _best_iou(_LEAF_SHIFTS, win)


def magnet_score(win: np.ndarray) -> float:
    """magnet (cyan star) best soft IoU of a window."""
    return _best_iou(_MAGNET_SHIFTS, win)


def goldrush_scores(win: np.ndarray) -> tuple[float, float]:
    """(goldRush diamond, flame) best soft IoU of a colour|white window."""
    return _best_iou(_GOLDRUSH_SHIFTS, win), _best_iou(_FLAME_SHIFTS, win)


# goldRush hue gate (OpenCV hue units): >= 90% of the coloured pixels in the cyan..blue band
# and >= 15% strictly bluer than cyan. Flames: red ~177/-3, yellow 24, purple 133 -> excluded.
GOLD_H_MAX = 118
GOLD_BAND_MIN = 0.90
GOLD_BLUE_MIN = 0.15


_FLAME_HUES = {"red": -3.0, "yellow": 24.0, "purple": 133.0}   # measured median hues


def _hue_class(h: float) -> str:
    """Flame colour identity: nearest measured flame hue (<= 14 apart), else a bin."""
    h2 = h - 180.0 if h >= 150.0 else h
    name, ref = min(_FLAME_HUES.items(), key=lambda kv: abs(kv[1] - h2))
    return name if abs(ref - h2) <= 14.0 else f"hue{int(h // 15)}"


# -------------------------------------------------------------------- tracker

@dataclass
class IQOSMazeConfig:
    """``roi``: optional fixed board rect (x, y, w, h) in input pixels; otherwise
    the board is located in every frame (crop or full screenshot).
    ``wrap``: whether the open tunnel row wraps around (not verified live)."""
    roi: tuple[float, float, float, float] | None = None
    cols: int = DEFAULT_COLS
    rows: int = DEFAULT_ROWS
    wrap: bool = False
    # v8: derive cols/rows/pitch/origin from the pixels of every frame (cols/rows
    # above are then only ignored defaults). A changed grid after a lock must be
    # seen in ``confirm_frames`` consecutive frames before it is accepted.
    adaptive: bool = False
    confirm_frames: int = 2
    center_fraction: float = 0.3      # wall sampling patch, relative to a cell
    tween_tolerance: float = 0.2      # enemy offset (cells) that also claims the next cell
    pellet_offset_max: float = 0.3    # pellet centroid distance (cells) from the cell centre
    player_hole_min: float = 0.1      # player ring is hollow: enclosed hole / filled area ...
    player_solidity_max: float = 0.6  # ... or colored pixels / convex hull area
    # LIVE: a ring candidate with a confident pickup silhouette (group/magnet gates) and a box no
    # larger than this (cells; live player ring 0.84..0.93, pulsing icons 0.62..0.79) is an icon, not the player.
    icon_ring_max_size: float = 0.80
    # --- sprite semantics (see module docstring)
    # freeze-icon silhouette IoU (live 0.88..0.90 native, others <= 0.74). v8: was
    # 0.82; real frames resampled to 24..45 px give the freeze icon 0.81..0.90
    # (40 px: 0.80..0.86 -> the icon fell to "unknown hazard" in ~25% of frames)
    # while every other cyan class stays <= 0.66 on this template
    # the 0.2 margin over the
    # flame silhouette and the two-frame confirmation are unchanged.
    freeze_min_score: float = 0.78
    flame_min_score: float = 0.78     # flame silhouette IoU for cyan frozen flames (live >= 0.87)
    heart_min_score: float = 0.80     # heart-with-arrow icon IoU (live 0.84..0.91 at 30..57 px, others <= 0.72)
    # flameHunter bust icon IoU (real 25..45 px: 0.85..0.92, margin >= 0.20 vs
    # freeze/flame/heart/leaf)
    bust_min_score: float = 0.80
    magnet_min_score: float = 0.80    # magnet star (public sprite renders 0.91..0.97)
    # speed hunt: 0.78 -> 0.74. The REAL x3 diamond (native L5 capture,
    # pitch 41.3, every frame) scores 0.779 with the hue gate passed (band 1.00, blue 0.64) and flame 0.43 -> it fell
    # 0.001 short and stayed an 'unknown' static HAZARD (blocked by every planner/execution check), the "diamond the
    # bot never takes" (live rec 20261207T122700077Z: 3 diamonds 7.8-7.9 s each, never approached closer than 5 cells).
    # The blue-hue gate and the 0.20 flame margin are unchanged.
    goldrush_min_score: float = 0.74
    # C3: a first-sighting pickup candidate is a static hazard instead of an enemy
    first_sight_static: bool = True
    first_sight_guard: float = 1.5    # cells: lethal/moving sprite last frame -> keep enemy
    leaf_min_score: float = 0.80      # P3 leaf/speed (same value as heart/bust; real leaf 0.90..0.94)
    shape_margin: float = 0.2         # winning silhouette must beat the other by this
    # px per cell needed to positively identify a pickup. Real frames resampled
    # to 28.1..30 px: heart >= 0.84 (margin >= 0.30) vs leaf <= 0.72 (<= 0.16);
    # freeze >= 0.82 (margin >= 0.24) vs bust <= 0.65 (<= 0.17). At 27.2 px the
    # freeze icon dropped to 0.81 (< the old 0.82 threshold), hence the old floor 28.
    # v8 (pickup_scale_v8.py, real frames resampled 24..45 px, 2 sub-pixel phases):
    # freeze 0.81..0.90, heart 0.84..0.94, leaf/bust <= 0.66 freeze / <= 0.72 heart
    # => floor lowered to 25 px (1 px above the lowest resampled evidence) with
    # freeze_min_score 0.78. Below it pickups stay hazards (fail-safe).
    shape_min_pitch: float = 25.0
    resplit_fraction: float = 0.08    # finer grouping kernel (cells) to split merged sprites
    still_tolerance: float = 0.12     # cells: "same spot" for pickup / frozen anchors
    frozen_min_s: float = 0.1         # cyan flame must stay put this long to be frozen
    powerup_grace: float = 0.4        # s a confirmed pickup may stay unseen (blinks ~0.17 s)
    track_max_gap: float = 0.3        # s between frames for flame association / anchors
    flame_max_speed: float = 10.0     # cells/s speed gate (measured median ~6)
    blue_track_dist: float = 1.25     # cells a blue flame may move between consecutive frames
    # rev6 (live v16.2-v16.4, 5-10% of flameHunter frames, 0% under freeze): a MOVING blue flame's mid-step
    # animation frame is a stretched cyan sprite (real L5 frames 430.872 / 431.145: 1.09 x 0.82 cells, flame
    # IoU 0.28-0.46) -> "unknown" (static hazard), and the next, normal frame had no cyan anchor -> lethal.
    # Bridge: a flame-sized all-cyan "unknown" sprite next to a blue/cyan flame anchor of the previous frame
    # continues that blue flame (at most ``blue_bridge_frames`` consecutive frames without the silhouette),
    # and a bridged sprite is itself an anchor. Cyan is never a lethal flame colour; danger-wins is unchanged.
    blue_bridge: bool = True
    blue_bridge_frames: int = 2
    blue_bridge_long: float = 1.35    # cells: max bbox side of a bridged sprite (stretched along the motion)
    blue_bridge_short: float = 0.95   # cells: max bbox side across the motion


@dataclass(frozen=True)
class Sprite:
    kind: str                 # "player" | "enemy" | "overlay" | "powerup"
    center: tuple[float, float]   # in cell units (0,0 = centre of cell (0,0))
    size: tuple[float, float]     # bbox in cell units
    area: float               # colored pixels, in cell^2
    fill: float               # colored pixels / bbox area
    cyan: float               # fraction of cyan pixels
    hue: float
    solidity: float = 1.0     # colored pixels / convex hull area
    hole: float = 0.0         # enclosed hole / filled area (weak colour mask)
    # "flame" | "cyan_flame" | "frozen_flame" | "freeze_candidate" | "freeze_pickup"
    # | "utility_candidate" | "utility_pickup" | "flamehunter_candidate"
    # | "flamehunter_pickup" | "unknown" | "player" | "overlay"
    label: str = ""
    freeze_score: float = 0.0  # silhouette IoU vs. the freeze icon
    flame_score: float = 0.0   # silhouette IoU vs. the flame
    core: tuple[float, float] | None = None  # non-cyan pixel centre (flame tracking)
    core_hue: float = -1.0     # circular mean hue of the non-cyan pixels
    heart_score: float = 0.0   # silhouette IoU vs. the heart-with-arrow utility icon
    # how the sprite was separated: "" (own colour group), "resplit" (split off a
    # merged overlay-sized group) or "warm"/"cyan" (colour split of a flame over an icon)
    part: str = ""
    bust_score: float = 0.0    # silhouette IoU vs. the flameHunter bust icon
    leaf_score: float = 0.0    # silhouette IoU vs. the (unidentified-in-CV) leaf icon
    magnet_score: float = 0.0  # silhouette IoU vs. the magnet star
    gold_score: float = 0.0    # colour|white silhouette IoU vs. the goldRush diamond


def blind_walk(start, heading, first_s, cell_s, elapsed_s, hints, passable, neighbor, covered, max_out_s=None):
    """v19b BLIND_DR_V19B: where a player hidden under the effect label / score popup is now.

    ``start``: the cell it was last seen on, moving along ``heading`` (None: standing); its next cell change came
    ``first_s`` after that sighting, then one every ``cell_s``. ``hints``: [(direction, act_s)] of the keys the bot
    sent, ``act_s`` relative to the sighting (when the key can act). As in the game (passive capture: 85 of 85 keys
    that were illegal on arrival acted at the first cell where they became legal), the newest key that can act is
    the buffered direction, taken at the first cell where it is legal. The player stops at walls.
    ``covered``: cells where the player cannot be seen; a step into any other cell would have been seen, so the walk
    waits there for ``max_out_s`` (default one cell time, timing jitter) and then gives up.
    Returns (cell, heading, cells moved) or None (it must have come out into view: genuinely not found)."""
    cell, d, moved = start, heading, 0
    hints = sorted(hints or (), key=lambda h: h[1])
    max_out_s = cell_s if max_out_s is None else max_out_s
    k = 0
    while True:
        t_k = first_s + k * cell_s
        if t_k > elapsed_s or k > 400:
            break
        k += 1
        want = None
        for hd, act in hints:
            if act <= t_k:
                want = hd
        if want is not None and passable(*neighbor(cell, want)):
            d = want
        if d is None:
            continue
        nxt = neighbor(cell, d)
        if not passable(*nxt):
            continue                    # stopped at a wall; a later key may still turn it
        if nxt not in covered:
            if elapsed_s - t_k > max_out_s:
                return None             # it would be in view by now
            break
        cell = nxt
        moved += 1
    return cell, d, moved


_DIRS = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
_OPPOSITE = {Direction.UP: Direction.DOWN, Direction.DOWN: Direction.UP,
             Direction.LEFT: Direction.RIGHT, Direction.RIGHT: Direction.LEFT}
TRACK_MIN_FLAME = 0.6   # flame-silhouette IoU needed to update a motion track


class IQOSMazeTracker:
    def __init__(self, config: Any = None):
        cfg = config if config is not None else IQOSMazeConfig()
        self.roi = getattr(cfg, "roi", None)
        self.cols = int(getattr(cfg, "cols", DEFAULT_COLS) or DEFAULT_COLS)
        self.rows = int(getattr(cfg, "rows", DEFAULT_ROWS) or DEFAULT_ROWS)
        if self.cols < 3 or self.rows < 3:
            raise ValueError("cols and rows must be >= 3")
        self.wrap = bool(getattr(cfg, "wrap", False))
        self.center_fraction = float(getattr(cfg, "center_fraction", 0.3))
        self.tween_tolerance = float(getattr(cfg, "tween_tolerance", 0.2))
        self.pellet_offset_max = float(getattr(cfg, "pellet_offset_max", 0.3))
        self.player_hole_min = float(getattr(cfg, "player_hole_min", 0.1))
        self.player_solidity_max = float(getattr(cfg, "player_solidity_max", 0.6))
        self.icon_ring_max_size = float(getattr(cfg, "icon_ring_max_size", 0.80))
        d = IQOSMazeConfig()
        for name in ("freeze_min_score", "flame_min_score", "heart_min_score", "bust_min_score",
                     "leaf_min_score", "magnet_min_score", "goldrush_min_score", "first_sight_guard", "shape_margin",
                     "shape_min_pitch", "resplit_fraction",
                     "still_tolerance", "frozen_min_s", "powerup_grace", "track_max_gap",
                     "flame_max_speed", "blue_track_dist"):
            setattr(self, name, float(getattr(cfg, name, getattr(d, name))))
        self.adaptive = bool(getattr(cfg, "adaptive", False))
        self.confirm_frames = max(1, int(getattr(cfg, "confirm_frames", 2)))
        self.first_sight_static = bool(getattr(cfg, "first_sight_static", True))
        self.blue_bridge = bool(getattr(cfg, "blue_bridge", d.blue_bridge))
        self.blue_bridge_frames = int(getattr(cfg, "blue_bridge_frames", d.blue_bridge_frames))
        self.blue_bridge_long = float(getattr(cfg, "blue_bridge_long", d.blue_bridge_long))
        self.blue_bridge_short = float(getattr(cfg, "blue_bridge_short", d.blue_bridge_short))
        # Board identity.
        # These survive reset(): the Controller resets and re-observes the same
        # frame on a new board, which must yield the same epoch (no reset loop).
        self.geometry_epoch = 0          # bumps when the accepted (cols, rows) change
        self.layout_epoch = 0            # bumps on every semantic board/layout reset
        self.geometry_status = "init"    # locked | held | changing | clipped | not found | ...
        self.geometry_events: list[tuple] = []
        self._accepted_dims: tuple[int, int] | None = None
        self.semantic_resets = 0
        self.reset()
        self.semantic_resets = 0
        self.last_reset_reason = "init"

    def reset(self) -> None:
        self._geometry: BoardGeometry | None = None
        self._shape: tuple[int, ...] | None = None
        self._pending: BoardGeometry | None = None
        self._pending_count = 0
        self._veto: dict[str, Any] | None = None          # REQ-CV-2 obscured-area tracking
        self._patch = None                               # small obscured patch played around (this frame)
        self._accept_open: np.ndarray | None = None
        self._walls: np.ndarray | None = None
        self._wall_known: np.ndarray | None = None
        self.last_geometry: BoardGeometry | None = None
        self.last_sprites: tuple[Sprite, ...] = ()
        self._reset_semantics("reset")

    def _reset_semantics(self, why: str) -> None:
        """Forget everything learned over time (not the board-geometry lock)."""
        self._allowed_open: np.ndarray | None = None      # accepted genuine open area (REQ-CV-2)
        self._hidden_since = None
        self._turn_hints = []               # v19b: [(direction, act ts)] of the bot's last keys (set_motion_hint)
        self.last_player_estimated = False  # v19b: this frame's player is the blind_walk estimate
        self.last_covered_cells: frozenset[Cell] = frozenset()
        self.banner_cells: frozenset[Cell] = frozenset()
        self._flip = None
        self._pellets: frozenset[Cell] = frozenset()
        self._player_pos: tuple[float, float] | None = None
        self._player_ts: float | None = None
        self._direction = Direction.RIGHT
        self._last_ts: float | None = None
        self._layout_geo: BoardGeometry | None = None
        # [x, y, first_ts, last_ts, count] anchors of stationary cyan sprites
        self._pickup_anchors: dict[str, list[list[float]]] = {k: [] for k, _c in self._PICKUPS.values()}
        self._frozen_anchors: list[list[float]] = []
        self._powerup_mem: dict[Cell, float] = {}      # confirmed pickup -> last seen ts
        self._powerup_kind: dict[Cell, str] = {}       # confirmed pickup -> "freeze" | "utility" | "flameHunter"
        self.powerup_kinds: dict[Cell, str] = {}       # diagnostics: reported powerups' kinds
        self._tracks: dict[str, dict[str, Any]] = {}  # flame colour class -> track
        self.bonuses: frozenset[Cell] = frozenset()
        self.occluded: frozenset[Cell] = frozenset()
        self.powerups: frozenset[Cell] = frozenset()
        self.frozen_enemies: frozenset[Cell] = frozenset()
        self.edible_enemies: frozenset[Cell] = frozenset()
        self.hazards: frozenset[Cell] = frozenset()
        self.enemy_predictions: frozenset[Cell] = frozenset()
        self.unidentified: frozenset[Cell] = frozenset()
        self.powerup_candidates: frozenset[Cell] = frozenset()
        # C4 observation hooks (icon-on-board facts, NOT active-effect truth):
        # pickup_events: this frame's confirmed-icon disappearances (ts, cell, kind, how),
        # how = "consumed" (vanished at/next to the player ring) | "expired" | "invalid".
        self.pickup_events: tuple = ()
        self.uncertain_pickups: frozenset[Cell] = frozenset()   # C3 first sightings
        self._prev_guard: list[tuple[float, float, str]] = []   # last frame: lethal/candidate sprites
        self._prev_guard_ts: float | None = None
        self.flame_directions: dict[str, Direction] = {}
        self.semantic_resets += 1
        self.last_reset_reason = why

    @property
    def player_position(self) -> tuple[float,float] | None:
        """Last recognized continuous player centre, in grid-cell coordinates."""
        return self._player_pos

    # -- geometry
    def _geometry_for(self, img: np.ndarray) -> tuple[BoardGeometry | None, str]:
        if self.roi is not None:
            return BoardGeometry.from_rect(self.roi, self.cols, self.rows), "ok"
        if not self.adaptive:
            geo = find_maze_grid(img, self.cols, self.rows)
            if geo is not None:
                self._accept(geo, img.shape, None)
                return geo, "ok"
            if self._geometry is not None and self._shape == img.shape:
                self.geometry_status = "held"
                return self._geometry, "ok"  # e.g. a corner briefly hidden: keep the last lock
            self.geometry_status = "not found"
            return None, "maze board not found"
        return self._adaptive_geometry(img)

    @staticmethod
    def _same_geometry(a: BoardGeometry, b: BoardGeometry) -> bool:
        """Same board placement: dims, pitch (3%) and origin (0.25 cell)."""
        return ((a.cols, a.rows) == (b.cols, b.rows)
                and abs(a.pitch_x - b.pitch_x) <= 0.03 * a.pitch_x
                and abs(a.pitch_y - b.pitch_y) <= 0.03 * a.pitch_y
                and abs(a.x - b.x) <= 0.25 * a.pitch_x and abs(a.y - b.y) <= 0.25 * a.pitch_y)

    @staticmethod
    def _sub_lattice_offset(lock: BoardGeometry, cand: BoardGeometry) -> tuple[int, int] | None:
        """(col, row) offset of ``cand`` inside the locked lattice when it is
        part of it (same pitch, aligned, inside), else None. Either an overlay
        hides part of the locked board, or a smaller board at the same pitch
        (fix1: ``_outside_empty`` tells them apart)."""
        if (abs(lock.pitch_x - cand.pitch_x) > 0.03 * lock.pitch_x
                or abs(lock.pitch_y - cand.pitch_y) > 0.03 * lock.pitch_y):
            return None
        fx = (cand.x - lock.x) / lock.pitch_x
        fy = (cand.y - lock.y) / lock.pitch_y
        if abs(fx - round(fx)) > 0.2 or abs(fy - round(fy)) > 0.2:
            return None
        c0, r0 = int(round(fx)), int(round(fy))
        if c0 >= 0 and r0 >= 0 and c0 + cand.cols <= lock.cols and r0 + cand.rows <= lock.rows:
            return c0, r0
        return None

    @classmethod
    def _sub_lattice(cls, lock: BoardGeometry, cand: BoardGeometry) -> bool:
        return cls._sub_lattice_offset(lock, cand) is not None

    @staticmethod
    def _outside_empty(img: np.ndarray, lock: BoardGeometry, cand: BoardGeometry, off: tuple[int, int]) -> bool:
        """REQ-CV-1: the locked board's cells OUTSIDE a smaller aligned
        candidate look like plain background (no gray wall squares, no bright
        pellets/text, no coloured sprites/toasts) -> the board really shrank.

        A complete perimeter alone is not enough: on the real boards an interior
        row reaches 0.81 wall coverage (perimeter 0.93), above EDGE_MIN, so a
        band overlay that hides the outer rows would otherwise read as a smaller
        board. A middle-band dialog leaves the other half's walls visible, a
        dialog/toast has text or colour -> held, as before."""
        c0, r0 = off
        side_x = max(2, int(round(0.6 * lock.pitch_x)))
        side_y = max(2, int(round(0.6 * lock.pitch_y)))
        H, W = img.shape[:2]
        outside = [(c, r) for r in range(lock.rows) for c in range(lock.cols)
                   if not (c0 <= c < c0 + cand.cols and r0 <= r < r0 + cand.rows)]
        if not outside:
            return False
        patches = []
        for c, r in outside:
            cx = lock.x + (c + 0.5) * lock.pitch_x
            cy = lock.y + (r + 0.5) * lock.pitch_y
            x0, y0 = int(round(cx - side_x / 2)), int(round(cy - side_y / 2))
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x0 + side_x), min(H, y0 + side_y)
            if x1 > x0 and y1 > y0:
                patches.append(img[y0:y1, x0:x1].reshape(-1, 3))
        if not patches:
            return False
        px = cv2.cvtColor(np.concatenate(patches)[None], cv2.COLOR_RGB2HSV)[0]
        s, v = px[:, 1], px[:, 2]
        wall = float(np.mean((s <= WALL_S_MAX) & (v >= WALL_V_MIN) & (v <= WALL_V_MAX)))
        bright = float(np.mean((s <= WHITE_S_MAX) & (v >= WHITE_V_MIN)))
        colour = float(np.mean((s >= COLOR_S_MIN) & (v >= COLOR_V_MIN)))
        return wall < 0.03 and bright < 0.005 and colour < 0.005

    def _accept(self, geo: BoardGeometry, shape: tuple[int, ...], ts: float | None, why: str = "") -> None:
        dims = (geo.cols, geo.rows)
        if dims != self._accepted_dims:
            self.geometry_epoch += 1
            self._accepted_dims = dims
            self._log(ts, geo, why or "new grid")
        elif self._geometry is not None and not self._same_geometry(self._geometry, geo):
            self._log(ts, geo, why or "board moved/rescaled")
        self.cols, self.rows = dims
        self._geometry, self._shape = geo, shape
        self._pending, self._pending_count = None, 0
        self.geometry_status = "locked"

    def _log(self, ts: float | None, geo: BoardGeometry, why: str) -> None:
        self.geometry_events.append((ts, self.geometry_epoch, geo.cols, geo.rows, round(geo.pitch_x, 2),
                                     round(geo.pitch_y, 2), round(geo.x, 1), round(geo.y, 1), why))
        del self.geometry_events[:-32]

    def _adaptive_geometry(self, img: np.ndarray, ts: float | None = None) -> tuple[BoardGeometry | None, str]:
        """Detect the grid from pixels; accept/hold/confirm (v8 contract).

        * no lock yet (start, after reset()): accept a complete lattice at once;
        * same dims as the lock: accept (moved/rescaled board -> semantic reset
          by ``_check_continuity``);
        * different dims: needs ``confirm_frames`` consecutive matching frames;
          meanwhile no state ("Maze geometry changing");
        * nothing found, or only a part of the locked lattice (overlay over the
          edge): keep the lock while the frame size is unchanged (the perimeter
          check downstream still rejects a stale lock on a different board);
        * a lattice with an incomplete perimeter that is NOT part of the lock:
          clipped capture -> no state ("Maze board is clipped").
        """
        ts = self._obs_ts
        lock = self._geometry if (self._geometry is not None and self._shape == img.shape) else None
        if lock is not None and GRID_ON_CROP:
            # while locked, look for the SAME complete lattice in the locked board rectangle +
            # GRID_CROP_MARGIN cells (the live capture ROI pads the board by 30 % per side, so the full-frame search
            # spends most of its HSV/mask/connected-components work outside the board). Anything else (not found,
            # incomplete perimeter, moved/rescaled/other dims) falls through to the unchanged full-frame path.
            m = GRID_CROP_MARGIN
            cx0 = max(0, int(np.floor(lock.x - m * lock.pitch_x)))
            cy0 = max(0, int(np.floor(lock.y - m * lock.pitch_y)))
            cx1 = min(img.shape[1], int(np.ceil(lock.x + lock.width + m * lock.pitch_x)))
            cy1 = min(img.shape[0], int(np.ceil(lock.y + lock.height + m * lock.pitch_y)))
            sub, _swhy, sinfo = _find_grid_info(img[cy0:cy1, cx0:cx1], None, None)
            if sub is not None:
                sub = BoardGeometry(sub.x + cx0, sub.y + cy0, sub.pitch_x, sub.pitch_y, sub.cols, sub.rows)
                if sinfo.get("edge_cov", 0.0) >= EDGE_MIN and self._same_geometry(lock, sub):
                    self.grid_crop_hits = getattr(self, "grid_crop_hits", 0) + 1
                    self._accept(sub, img.shape, ts)     # follow sub-pixel drift (as the full-frame path)
                    return sub, "ok"
            self.grid_crop_misses = getattr(self, "grid_crop_misses", 0) + 1
        cand, why, info = _find_grid_info(img, None, None)
        if cand is None:
            self._pending, self._pending_count = None, 0
            if lock is not None:
                self.geometry_status = "held"
                return lock, "ok"
            self.geometry_status = "not found"
            return None, f"Maze wall grid not found: {why}"
        complete = info.get("edge_cov", 0.0) >= EDGE_MIN
        if lock is not None and self._same_geometry(lock, cand):
            if complete:
                self._accept(cand, img.shape, ts)     # follow sub-pixel drift
                return cand, "ok"
            self.geometry_status = "held"
            return lock, "ok"
        off = self._sub_lattice_offset(lock, cand) if lock is not None else None
        strong = info.get("edge_cov", 0.0) >= SHRINK_EDGE_MIN
        if off is not None and not (strong and self._outside_empty(img, lock, cand, off)):
            # part of the locked board hidden (toast/dialog over an edge, band
            # overlay): keep the lock. REQ-CV-1: a COMPLETE smaller board at the
            # same pitch whose surroundings are empty background falls through to
            # the confirmation path below (2 frames, epoch+1).
            self._pending, self._pending_count = None, 0
            self.geometry_status = "held"
            return lock, "ok"
        if info.get("edge_cov", 0.0) < EDGE_MIN:
            snap, snap_why = _snap_known_grid(cand, info)
            if snap is not None:
                # v19.5m2: the known-size board inside an over-wide lattice (stray panel-edge squares); continues
                # through the unchanged accept / confirm path below
                self.grid_snaps = getattr(self, "grid_snaps", 0) + 1
                self.last_grid_snap = snap_why
                cand = snap
            else:
                self._pending, self._pending_count = None, 0
                self.geometry_status = "clipped"
                self.clip_rejects = getattr(self, "clip_rejects", 0) + 1
                return None, (f"Maze board is clipped: {cand.cols}x{cand.rows} lattice without a full wall "
                              f"perimeter (capture region too small or board partly hidden)")
        if self._geometry is None or (self._geometry.cols, self._geometry.rows) == (cand.cols, cand.rows):
            self._accept(cand, img.shape, ts)
            return cand, "ok"
        if self._pending is not None and self._same_geometry(self._pending, cand):
            self._pending_count += 1
        else:
            self._pending, self._pending_count = cand, 1
        if self._pending_count >= self.confirm_frames:
            old = self._geometry
            self._accept(cand, img.shape, ts, f"grid {old.cols}x{old.rows} -> {cand.cols}x{cand.rows}")
            return cand, "ok"
        self.geometry_status = "changing"
        old = self._geometry
        return None, (f"Maze geometry changing: {old.cols}x{old.rows} -> {cand.cols}x{cand.rows} "
                      f"(confirming {self._pending_count}/{self.confirm_frames})")

    # the player hidden under an effect pill / score toast. Live (v16.2 clean set): 54 "player not found"
    # episodes outlived the 0.2 s grace with the player last seen under/next to an overlay at the top or bottom
    # centre, 316 s in all (7.5 s per game), up to 37-46 s: with no key the player runs to the wall stop under the
    # pill and stays hidden until the effect ends. The player cannot have left the covered cells without being
    # seen, so once it must have reached the wall stop along its last direction inside the covered cells, it is
    # reported THERE (the controller plans a key out). Bounded: HIDDEN_MAX_S, and only while every cell of that
    # walk is covered.
    HIDDEN_PLAYER = True
    HIDDEN_MAX_S = 12.0
    HIDDEN_CELL_S = 0.19          # slowest live cell time (163 ms on 21x15) + margin
    HIDDEN_MIN_S = 0.25           # beyond the controller's 0.2 s transient grace
    HIDDEN_MAX_OVERLAY = 20       # cells: pill / toast cover <= ~12 (v16.10; used 32 for the banner zone)
    # v19b BLIND_DR_V19B (60 % of vision freezes and all 27
    # watchdog guess keys were at the top / bottom centre). The hidden player is dead-reckoned from its last sighting
    # one cell per tick (the controller's measured tick, ``set_motion_hint``) along its heading, taking the bot's last
    # key where it becomes legal (the game buffers it), stopping at walls, through the cells under the label / popup
    # AND the cells beside it (banner zone, for the player only: walls and pellets keep the v16.10 reading).
    # Reported from the first unseen frame (no HIDDEN_MIN_S wait): the controller plans the next turn from the
    # estimate. ``last_player_estimated`` / ``last_covered_cells`` tell the controller. Off: (wall stop only,
    # after the dwell, the heading seen last; the 16:02 L1 61.45 s stop: the "right" key had turned it, kept it
    # at (9,13) heading down for 1.3 s while it stood at the (11,13) wall).
    BLIND_DR_V19B = True
    BLIND_MAX_COVER = 40          # covered cells incl. the side band (the banner zone of a 6-cell pill is ~24)
    BLIND_CELL_MIN_S = 0.06       # plausible controller cell times (speed effect ~0.07 s, L1 0.17 s)
    BLIND_CELL_MAX_S = 0.30

    def set_motion_hint(self, direction, act_ts: float | None, cell_s: float | None = None) -> None:
        """v19b: the controller sent ``direction`` at a time such that it can act from ``act_ts`` (this tracker's
        clock); ``cell_s``: its measured cell time. Used only while the player is hidden (``blind_walk``)."""
        hints = getattr(self, "_turn_hints", None)
        if hints is None:
            hints = self._turn_hints = []
        if direction is None or act_ts is None:
            hints.clear()
        elif hints and hints[-1][0] is direction:
            pass                        # a repeat of the newest key: its first copy may act first
        else:
            hints.append((direction, float(act_ts)))
            del hints[:-8]
        if cell_s is not None and self.BLIND_CELL_MIN_S <= float(cell_s) <= self.BLIND_CELL_MAX_S:
            self._cell_hint = float(cell_s)

    # effect-label pill (top centre, on the perimeter row) / score toast (bottom centre). Measured on the v16.8 /
    # v16.10 recordings: the pill is 2.7-5.6 cells wide and 1.1-1.4 cells high,
    # centred on row 0 (bottom toast on row rows-1); it fades in/out, glows and merges with the player ring when the
    # player passes under it in row 1. Cells next to it (one cell around the box, rows 0-1 / rows-2..rows-1) are read
    # through the glow / fade and the player there is hidden. The banner zone keeps the wall memory (walls are static
    # within a layout), keeps remembered pellets, never counts as a layout change, and hides the player for R6.
    # Kill switches: EDGE_BANNER (zone), WALL_DEBOUNCE (single-frame wall flips outside the zone).
    EDGE_BANNER = False           # v19.5m2/m3: off = v16.10 vision (live v19.5: phantom row-1 pellets, early clears)
    WALL_DEBOUNCE = True          # v19.5m3: on (v16.12): flame-shading phantom walls 0.55-1.92/min -> 0.17-0.20/min live
    WALL_FLIP_FRAMES = 3          # consecutive frames a remembered wall cell must read differently to flip

    # v19.5m3 fix A (live rec 20261214T204735314Z L2 t=119.3-121.1, goldRush at (2,7)): before it expires an icon
    # blinks; its dim phase reads for 2-3 frames (<= 0.18 s) as a WALL with no sprite on the icon cell (12
    # walls_change events in 1.7 s). The wall reading dropped the icon from the pickup memory ("invalid") and closed
    # the cell, so the planner fell back to "collect" from 1-2 cells away; 15 of the 17 diamonds that reached this
    # state in ~100 Maze recordings were lost. ICON_BLINK_RESTORE (controller) only covers the 'H' (hazard) phase
    # and WALL_DEBOUNCE only cells next to a sprite in the current frame. Here: an open cell that holds a
    # remembered pickup last seen within ICON_WALL_HOLD_S and now reads as a NEW wall stays open, so the pickup memory
    # keeps the icon (same kind) through the blink. The memory is not refreshed by such a frame: the icon is dropped
    # as before when eaten (player on the cell) or unseen for longer than powerup_grace (expired).
    ICON_WALL_HOLD = True         # kill switch: False = v16.12 (a blink wall frame drops the icon and closes the cell)
    ICON_WALL_HOLD_S = 0.45       # = controller ICON_BLINK_S; powerup_grace (0.4 s) bounds it in practice

    def _icon_blink_walls(self, walls, prev, ts):
        """Fix A: keep a just-seen pickup cell open (not a new wall) through the icon's dim blink phase."""
        mem = getattr(self, "_powerup_mem", None)
        if not mem or prev is None or prev.shape != walls.shape:
            return walls
        rows, cols = walls.shape
        hold = [(c, r) for (c, r), last in mem.items()
                if 0 <= r < rows and 0 <= c < cols and walls[r, c] and not prev[r, c]
                and 0.0 <= ts - last <= self.ICON_WALL_HOLD_S]
        if hold:
            walls = walls.copy()
            for c, r in hold:
                walls[r, c] = False
            self.icon_wall_holds = getattr(self, "icon_wall_holds", 0) + len(hold)
        return walls

    @staticmethod
    def _banner_zone(boxes, cols, rows) -> set:
        zone: set = set()
        for c0, c1, r0, r1, cy in boxes:
            if cy <= 1.0 and r0 <= 0:
                band = (0, 1)
            elif cy >= rows - 2.0 and r1 >= rows - 1:
                band = (rows - 2, rows - 1)
            else:
                continue
            if c1 - c0 + 1 > cols // 2 or r1 - r0 + 1 > 3:
                continue                      # a full-board dialog / band, not the pill or toast
            zone |= {(c, r) for c in range(max(0, c0 - 1), min(cols - 1, c1 + 1) + 1) for r in band}
        return zone

    STATIC_NEW_LAYOUT = 6         # seen cells disagreeing with the static layout memory -> a new layout

    def _update_static(self, walls, seen, geo):
        """Layout wall memory that survives semantic resets (a 3-cell glow/fade flicker resets the tracker's memory,
        which used to re-block every cell under the pill). Cleared on another grid size, or when
        >= STATIC_NEW_LAYOUT clean cells disagree (a new level)."""
        st = getattr(self, "_static", None)
        key = (geo.cols, geo.rows)
        if st is None or st[0] != key or st[1].shape != walls.shape:
            st = self._static = [key, walls.copy(), seen.copy(), np.zeros(walls.shape, np.int16)]
            return
        sw, sk = st[1], st[2]
        if int(((walls != sw) & sk & seen).sum()) >= self.STATIC_NEW_LAYOUT:
            self._static = [key, walls.copy(), seen.copy(), np.zeros(walls.shape, np.int16)]
            return
        # a known cell follows a clean reading only after WALL_FLIP_FRAMES consecutive agreeing frames
        dis = (walls != sw) & sk & seen
        st[3] = np.where(dis, st[3] + 1, 0).astype(np.int16)
        upd = (seen & ~sk) | (dis & (st[3] >= self.WALL_FLIP_FRAMES))
        sw[upd] = walls[upd]
        sk |= seen

    def _banner_walls(self, walls, prev, known, banner, overlay_cells, cols, rows, probe=None):
        """Walls in the banner zone: the remembered layout where it was seen before; the perimeter row is always wall
        (451/451 recorded IQOS layouts have full top/bottom perimeter rows); without memory an interior cell keeps this
        frame's reading unless the pill itself covers its centre (then blocked, as before)."""
        w = walls.copy()
        st = getattr(self, "_static", None)
        for c, r in banner:
            if r in (0, rows - 1):
                w[r, c] = True
            elif st is not None and st[2].shape == w.shape and st[2][r, c]:
                w[r, c] = bool(st[1][r, c])
            elif prev is not None and (known is None or known[r, c]):
                w[r, c] = bool(prev[r, c])
            elif (c, r) in overlay_cells:
                seen_part = probe(c, r) if probe is not None else None
                w[r, c] = seen_part if seen_part is not None else (True if prev is None else bool(prev[r, c]))
        return w

    def _debounce_walls(self, walls, prev, seen):
        """A remembered wall cell next to a flame/icon sprite (``seen`` is restricted to those cells by the caller)
        flips only after WALL_FLIP_FRAMES consecutive differing frames: a flame's dark shading reads as a one-frame
        phantom wall (live v16.8: ~25 one-frame walls_change events). Elsewhere a change is taken at once (v8
        contract: genuine same-dims wall additions/removals are accepted immediately)."""
        if prev is None or prev.shape != walls.shape:
            self._flip = None
            return walls
        flip = getattr(self, "_flip", None)
        if flip is None or flip.shape != walls.shape:
            flip = np.zeros(walls.shape, np.int16)
        diff = (walls != prev) & seen
        flip = np.where(diff, flip + 1, 0).astype(np.int16)
        self._flip = flip
        hold = diff & (flip < self.WALL_FLIP_FRAMES)
        if hold.any():
            walls = walls.copy()
            walls[hold] = prev[hold]
            self.wall_flips_held = getattr(self, "wall_flips_held", 0) + int(hold.sum())
        return walls

    def _hidden_player_v19b(self, covered, passable, ts, cols, rows):
        """BLIND_DR_V19B: the dead-reckoned hidden player (see ``blind_walk``), or None."""
        if not covered or self._player_pos is None or self._player_ts is None:
            return None
        if len(covered) > self.BLIND_MAX_COVER or any(2 < r < rows - 3 for _c, r in covered):
            return None
        if getattr(self, "_hidden_since", None) is None:
            seen_at = self._player_ts
            if not 0 <= ts - seen_at <= 1.5:
                return None
            self._hidden_since = seen_at
            px, py = self._player_pos
            self._hidden_from = (int(round(px)) % cols if self.wrap else int(round(px)), int(round(py)))
            self._hidden_dir = self._direction
            # where along the heading the sprite centre was: the next cell change comes when it crosses the edge
            off = 0.0
            if self._hidden_dir is not None:
                dx, dy = self._hidden_dir.delta
                off = (px - round(px)) * dx + (py - round(py)) * dy
            self._hidden_off = max(-0.5, min(0.5, off))
        since = self._hidden_since
        if ts - since > self.HIDDEN_MAX_S:
            return None
        start = self._hidden_from
        near = start in covered or any(
            ((start[0] + dx) % cols, (start[1] + dy) % rows) in covered
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if not near or not passable(*start):
            return None
        cell_s = getattr(self, "_cell_hint", None) or self.HIDDEN_CELL_S
        hints = list(getattr(self, "_turn_hints", None) or ())
        # keys that can act after the sighting, plus the newest one before it (it may still be buffered)
        before = [h for h in hints if h[1] <= since]
        rel = [(h[0], h[1] - since) for h in (before[-1:] + [h for h in hints if h[1] > since])]

        def neighbor(c, d):
            dx, dy = d.delta
            return (((c[0] + dx) % cols, (c[1] + dy) % rows) if self.wrap else (c[0] + dx, c[1] + dy))

        first = (0.5 - self._hidden_off) * cell_s
        res = blind_walk(start, self._hidden_dir, first, cell_s, ts - since, rel, passable, neighbor, covered)
        if res is None:
            return None
        cell, _d, _n = res
        if cell not in covered and ts - since > first + cell_s:
            return None                 # standing on a cell in view and still not seen: genuinely not found
        self.hidden_reports = getattr(self, "hidden_reports", 0) + 1
        self.blind_reports = getattr(self, "blind_reports", 0) + 1
        return Sprite("player", (float(cell[0]), float(cell[1])), (0.8, 0.8), 0.3, 0.5, 1.0, 90.0)

    def _hidden_player(self, overlay_cells, passable, ts, cols, rows):
        if (not self.HIDDEN_PLAYER or not overlay_cells or self._player_pos is None
                or self._player_ts is None):
            return None
        # only the small label pill (top centre) / score toast (bottom centre), never a full-board banner
        if (len(overlay_cells) > self.HIDDEN_MAX_OVERLAY
                or any(2 < r < rows - 3 for _c, r in overlay_cells)):
            return None
        if getattr(self, "_hidden_since", None) is None:
            seen_at = self._player_ts
            if not 0 <= ts - seen_at <= 1.5:
                return None
            self._hidden_since = seen_at
            self._hidden_from = (int(round(self._player_pos[0])), int(round(self._player_pos[1])))
            self._hidden_dir = self._direction
        since = self._hidden_since
        if ts - since > self.HIDDEN_MAX_S:
            return None
        start = self._hidden_from
        near = start in overlay_cells or any(
            ((start[0] + dx) % cols, (start[1] + dy) % rows) in overlay_cells
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))
        if not near or not passable(*start):
            return None
        cell, path = start, []
        d = self._hidden_dir
        if d is not None:
            dx, dy = d.delta
            for _ in range(max(cols, rows)):
                nxt = ((cell[0] + dx) % cols, (cell[1] + dy) % rows) if self.wrap else (cell[0] + dx, cell[1] + dy)
                if not passable(*nxt):
                    break
                if nxt not in overlay_cells:
                    return None          # it would have come out into view: genuinely not found
                cell = nxt
                path.append(nxt)
        if cell not in overlay_cells:
            return None
        if ts - since < max(self.HIDDEN_MIN_S, len(path) * self.HIDDEN_CELL_S + 0.1):
            return None
        self.hidden_reports = getattr(self, "hidden_reports", 0) + 1
        return Sprite("player", (float(cell[0]), float(cell[1])), (0.8, 0.8), 0.3, 0.5, 1.0, 90.0)

    # -- main entry
    def observe(self, rgb: Any, timestamp: float | None = None) -> MazeObservation:
        ts = time.monotonic() if timestamp is None else float(timestamp)
        self.last_player_estimated = False
        try:
            img = _to_rgb_u8(rgb)
        except ValueError as exc:
            return MazeObservation(None, f"invalid frame: {exc}")
        self._obs_ts = ts
        try:
            geo, why = self._geometry_for(img)
        except ValueError as exc:
            return MazeObservation(None, f"invalid roi: {exc}")
        if geo is None:
            return MazeObservation(None, why)
        self.last_geometry = geo
        ix0, iy0 = max(0, int(np.floor(geo.x))), max(0, int(np.floor(geo.y)))
        ix1 = min(img.shape[1], int(np.ceil(geo.x + geo.width)))
        iy1 = min(img.shape[0], int(np.ceil(geo.y + geo.height)))
        if ix1 - ix0 < geo.cols * 4 or iy1 - iy0 < geo.rows * 4:
            return MazeObservation(None, "board too small or outside the frame")
        crop = img[iy0:iy1, ix0:ix1]
        ox, oy = geo.x - ix0, geo.y - iy0
        px, py = geo.pitch_x, geo.pitch_y
        cols, rows = geo.cols, geo.rows
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        cell_area = px * py

        def to_cell(x: float, y: float) -> tuple[float, float]:
            return (x - ox) / px - 0.5, (y - oy) / py - 0.5

        def inside(c: int, r: int) -> bool:
            return 0 <= c < cols and 0 <= r < rows

        # ---- colored groups: overlays, sprites, bonus diamonds
        color = (hsv[..., 1] >= COLOR_S_MIN) & (hsv[..., 2] >= COLOR_V_MIN)
        weak = (hsv[..., 1] >= WEAK_S_MIN) & (hsv[..., 2] >= WEAK_V_MIN)
        k = max(3, int(round(0.18 * min(px, py))) | 1)
        grouped = cv2.dilate(color.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        n, lab, st, _cen = cv2.connectedComponentsWithStats(grouped, connectivity=8)
        sprites: list[Sprite] = []
        diamonds: set[Cell] = set()
        overlay_cells: set[Cell] = set()
        overlay_boxes: list[tuple[int, int, int, int, float]] = []   # (c0, c1, r0, r1, centre row)
        sprite_boxes: list[tuple[str, Sprite]] = []
        sprite_px = np.zeros(color.shape, bool)   # coloured pixels of sprites/diamonds
        hue = hsv[..., 0]
        hint = (self._player_pos if self._player_ts is not None and 0 <= ts - self._player_ts <= 0.25
                else None)
        lab, groups = self._split_merged(lab, st, n, color, hue, px, py, to_cell, hint)
        for i, gx, gy, gw, gh, part in groups:
            sub = (lab[gy:gy + gh, gx:gx + gw] == i) & color[gy:gy + gh, gx:gx + gw]
            area = int(sub.sum())
            if area == 0:
                continue
            ys, xs = np.nonzero(sub)
            bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            bw, bh = (bx1 - bx0) / px, (by1 - by0) / py
            a = area / cell_area
            hh = hue[gy:gy + gh, gx:gx + gw][sub]
            cyan = float(np.mean((hh >= CYAN_H_MIN) & (hh <= CYAN_H_MAX)))
            cx, cy = to_cell(gx + (bx0 + bx1) / 2, gy + (by0 + by1) / 2)
            fill = area / float((bx1 - bx0) * (by1 - by0))
            if bw > 1.6 or bh > 1.6 or a > 1.0:
                sp = Sprite("overlay", (cx, cy), (bw, bh), a, fill, cyan, float(np.median(hh)))
                sprites.append(sp)
                # Occluded = the overlay box reaches the central half of the cell.
                c0 = int(np.floor((gx + bx0 - ox) / px - 0.75)) + 1
                c1 = int(np.ceil((gx + bx1 - ox) / px - 0.25)) - 1
                r0 = int(np.floor((gy + by0 - oy) / py - 0.75)) + 1
                r1 = int(np.ceil((gy + by1 - oy) / py - 0.25)) - 1
                overlay_cells |= {(c, r) for c in range(c0, c1 + 1) for r in range(r0, r1 + 1) if inside(c, r)}
                overlay_boxes.append((c0, c1, r0, r1, cy))
                continue
            if a < 0.025 and max(bw, bh) < 0.3:
                continue  # speck / antialias noise
            sprite_px[gy:gy + gh, gx:gx + gw] |= sub
            if a <= 0.12 and max(bw, bh) <= 0.5 and cyan >= 0.6:
                c, r = int(round(cx)), int(round(cy))
                if inside(c, r) and abs(cx - c) <= self.pellet_offset_max and abs(cy - r) <= self.pellet_offset_max:
                    diamonds.add((c, r))
                continue
            if max(bw, bh) < 0.35:
                continue  # small non-cyan colored speck: not sprite sized
            solidity = _solidity(sub)
            if (part == "" and 0.12 < a <= 0.20 and max(bw, bh) <= 0.52 and cyan >= 0.8 and fill >= 0.62
                    and solidity >= 0.9 and 0.8 <= bw / max(bh, 1e-6) <= 1.25):
                # small-grid S1: fill floor 0.62 (was 0.68): a pixel disc of radius 5..7 px
                # measures 0.66..0.68 (ideal pi/4), so on <= ~36 px cells the large pulse phases fell
                # out of the band and the orb flickered to an 'unknown' hazard. Diamonds/stars <= ~0.5.
                # F2: the client's icon-less required power orb (powerCircle r = .2 pitch,
                # turquoise, pulsing scale .75-1.15) outgrows the diamond gate at its larger
                # phases. A centred round turquoise disc in this band is a required pellet;
                # anything not centred falls through to the sprite path unchanged.
                c, r = int(round(cx)), int(round(cy))
                if inside(c, r) and abs(cx - c) <= self.pellet_offset_max and abs(cy - r) <= self.pellet_offset_max:
                    diamonds.add((c, r))
                    continue
            wsub =(lab[gy:gy + gh, gx:gx + gw] == i) & weak[gy:gy + gh, gx:gx + gw]
            hole = _hole_fraction(wsub, min(px, py))
            is_player = (cyan >= 0.6 and min(bw, bh) >= 0.6 and max(bw, bh) <= 1.5
                         and (hole >= self.player_hole_min or solidity <= self.player_solidity_max))
            if part in ('warm','cyan'):
                # These parts were split from a flame crossing a static icon
                # away from the last player. A partial leaf can look hollow.
                is_player=False
            if is_player and self._is_remembered_icon(cx, cy, bw, bh, hint):
                is_player = False   # LIVE: dim/blinking remembered pickup icon, not the player ring
            fz = fl = ht = bs = lf = mg = gr = 0.0
            core = None
            core_hue = -1.0
            label = "player"
            big = cyan >= 0.8 and min(px, py) >= self.shape_min_pitch
            if not is_player or big:
                bcx, bcy = gx + (bx0 + bx1) / 2, gy + (by0 + by1) / 2
                wx0, wy0 = max(0, int(bcx - px)), max(0, int(bcy - py))
                wx1, wy1 = min(crop.shape[1], int(bcx + px) + 1), min(crop.shape[0], int(bcy + py) + 1)
                lw = lab[wy0:wy1, wx0:wx1]
                swin = shape_window((lw == i) & color[wy0:wy1, wx0:wx1], bcx - wx0, bcy - wy0, px, py)
                fz, fl, ht = shape_scores(swin)
                if big:
                    bs, lf = bust_scores(swin)
                    mg = magnet_score(swin)
                if big and not self._is_freeze(fz, fl) and not self._is_heart(fz, fl, ht):
                    # The pickup blinks dim before expiring: only part of it passes
                    # the colour mask (it can even look hollow like the player ring),
                    # the weak mask still holds the full icon (live: 0.86 vs <= 0.72).
                    wwin = shape_window(((lw == i) | (lw == 0)) & weak[wy0:wy1, wx0:wx1],
                                        bcx - wx0, bcy - wy0, px, py)
                    fzw, flw, htw = shape_scores(wwin)
                    bsw, lfw = bust_scores(wwin)
                    mgw = magnet_score(wwin)
                    if self._is_freeze(fzw, flw) or self._is_heart(fzw, flw, htw):
                        fz, fl, ht, bs, lf = fzw, flw, htw, bsw, lfw
                        mg = mgw
                    elif (not self._is_magnet(fz, fl, ht, bs, lf, mg)
                          and not self._is_group(fz, fl, ht, bs, lf)
                          and self._is_magnet(fzw, flw, htw, bsw, lfw, mgw)):
                        fz, fl, ht, bs, lf, mg = fzw, flw, htw, bsw, lfw, mgw
                    elif (not self._is_group(fz, fl, ht, bs, lf)
                          and self._is_group(fzw, flw, htw, bsw, lfw)):
                        fz, fl, ht, bs, lf = fzw, flw, htw, bsw, lfw
                        mg = mgw
                if is_player and self._is_freeze(fz, fl):
                    is_player = False   # a freeze icon is never the player ring
                elif (is_player and big and max(bw, bh) <= self.icon_ring_max_size
                      and (self._is_group(fz, fl, ht, bs, lf) or self._is_magnet(fz, fl, ht, bs, lf, mg))):
                    # LIVE: a pulsing bust/leaf/heart/magnet icon can pass the ring gate through
                    # its solidity branch; smaller than the player ring + confident icon silhouette ->
                    # classify it as the icon (otherwise it became an 'unknown' lethal enemy or made
                    # the frame 'ambiguous player').
                    is_player = False
                elif (is_player and big and solidity > self.player_solidity_max
                      and fl >= self.flame_min_score and fl - fz >= self.shape_margin):
                    # CV: a turquoise (hunted/frozen) flame has a dark inner cutout whose weak-mask hole
                    # fraction straddles player_hole_min (native L5 41.3 px: 0.00..0.13 frame to frame). It entered
                    # the ring gate only through that hole branch (solid like a flame, not like the ring <= 0.6) and
                    # has a confident flame silhouette by the cyan_flame rule (live .81-.86 vs player ring <= .39):
                    # it is a cyan flame, not a player candidate. It still needs the unchanged 2-frame track
                    # confirmation to become edible; a single frame stays a lethal enemy.
                    is_player = False
                # (a heart-shaped player sprite stays the player: the ring carries
                # the collected icon inside it)
            if not is_player:
                hue_sub = hue[gy:gy + gh, gx:gx + gw]
                warm = sub & ~((hue_sub >= CYAN_H_MIN) & (hue_sub <= CYAN_H_MAX))
                if warm.sum() >= 0.6 * area:
                    wys, wxs = np.nonzero(warm)
                    core = to_cell(gx + (wxs.min() + wxs.max() + 1) / 2, gy + (wys.min() + wys.max() + 1) / 2)
                    ang = hue_sub[warm].astype(np.float64) * (np.pi / 90.0)  # circular (red wraps)
                    core_hue = float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2.0) % 180.0
                if (cyan < 0.8 and min(px, py) >= self.shape_min_pitch and part == ""
                        and max(bw, bh) >= 0.6 and min(bw, bh) >= 0.4 and max(bw, bh) <= 1.1):
                    # (small-grid S2: colour-mask bbox misses the white lower tip -> min side 0.51 at 25 px)
                    band = float(np.mean((hh >= CYAN_H_MIN) & (hh <= GOLD_H_MAX)))
                    blue = float(np.mean((hh > CYAN_H_MAX) & (hh <= GOLD_H_MAX)))
                    if band >= GOLD_BAND_MIN and blue >= GOLD_BLUE_MIN:
                        wsat = cv2.cvtColor(crop[wy0:wy1, wx0:wx1], cv2.COLOR_RGB2HSV)
                        bright = (wsat[..., 1] <= WHITE_S_MAX) & (wsat[..., 2] >= WHITE_V_MIN)
                        gwin = shape_window((lw == i) & (color[wy0:wy1, wx0:wx1] | bright),
                                            bcx - wx0, bcy - wy0, px, py)
                        gr, gfl = goldrush_scores(gwin)
                        if gr - gfl < self.shape_margin:
                            gr = 0.0
                label = self._classify(cyan, fz, fl, min(px, py), ht, bs, lf, mg, gr)
            sp = Sprite("player" if is_player else "enemy", (cx, cy), (bw, bh), a, fill, cyan,
                        float(np.median(hh)), solidity, hole, label, fz, fl, core, core_hue, ht, part,
                        bs, lf, mg, gr)
            sprites.append(sp)
            sprite_boxes.append((sp.kind, sp))

        # ---- walls: median of a centre patch per cell
        side_x = max(1, int(round(px * self.center_fraction)))
        side_y = max(1, int(round(py * self.center_fraction)))
        sx = np.clip(np.round(ox + (np.arange(cols) + 0.5) * px - side_x / 2).astype(int)[:, None]
                     + np.arange(side_x)[None, :], 0, crop.shape[1] - 1)
        sy = np.clip(np.round(oy + (np.arange(rows) + 0.5) * py - side_y / 2).astype(int)[:, None]
                     + np.arange(side_y)[None, :], 0, crop.shape[0] - 1)
        patches = hsv[sy[:, None, :, None], sx[None, :, None, :]]  # rows, cols, ph, pw, 3
        med = np.median(patches.reshape(rows, cols, -1, 3), axis=2)
        walls = (med[..., 1] <= WALL_S_MAX) & (med[..., 2] >= WALL_V_MIN) & (med[..., 2] <= WALL_V_MAX)
        prev = self._walls if self._walls is not None and self._walls.shape == walls.shape else None
        # Sprites only ever stand on passable cells, but a flame's dark inner
        # shading can pass the gray wall test (live: 107/842 recorded frames had
        # such a phantom wall, which also shifted the flame's cell). A centre
        # patch covered by sprite pixels keeps its last state (passable if none).
        cover = sprite_px[sy[:, None, :, None], sx[None, :, None, :]].reshape(rows, cols, -1).mean(axis=2)
        covered = (cover >= 0.1) & walls
        if covered.any():
            walls[covered] = prev[covered] if prev is not None else False
        # Cells actually seen this frame (not under a toast, not a sprite-covered guess).
        seen = ~covered
        for c, r in overlay_cells:
            seen[r, c] = False
        banner = self._banner_zone(overlay_boxes, cols, rows) if self.EDGE_BANNER else set()
        self.banner_cells = frozenset(banner)
        banner_mask = np.zeros(walls.shape, bool)
        for c, r in banner:
            banner_mask[r, c] = True
        seen &= ~banner_mask
        known = self._wall_known if (prev is not None and self._wall_known is not None
                                     and self._wall_known.shape == walls.shape) else None
        # REQ-CV-2: an opaque overlay INSIDE the perimeter hides walls (read as
        # open corridor) and sprites. Veto the frame (no state, no memory update).
        players_now = [sp for kind, sp in sprite_boxes if kind == "player"]
        white_px = (hsv[..., 1] <= WHITE_S_MAX) & (hsv[..., 2] >= WHITE_V_MIN)
        obscured = self._obscured(walls, prev, known, cover >= 0.1, overlay_cells, players_now, ts,
                                  (crop, white_px, sprite_px, ox, oy, px, py, _wall_mask(hsv)))
        if obscured:
            self.geometry_status = "obscured"
            return MazeObservation(None, obscured)
        patch = self._patch
        if patch is not None:
            # small obscured patch: remembered walls stay walls; its open cells become hazards below
            walls[patch & prev] = True
            patch_open = {(int(c), int(r)) for r, c in zip(*np.nonzero(patch & ~walls))}
        else:
            patch_open = set()
        self._check_continuity(geo, walls, prev, seen if known is None else seen & known, ts)
        if self._accept_open is not None:   # after a possible semantic reset above
            self._allowed_open, self._accept_open = self._accept_open, None
        if self._walls is None:          # semantics were reset with the walls: start fresh
            prev, known = None, None
            walls[covered] = False
        for c, r in overlay_cells:
            walls[r, c] = bool(prev[r, c]) if prev is not None else True  # unknown -> blocked
        if self.EDGE_BANNER:
            self._update_static(walls, seen, geo)
        if banner:
            def probe(c: int, r: int):
                # the part of an edge-row cell farthest from the pill (pill on row 0 -> lower part of row 1)
                fy = 0.82 if r <= 1 else 0.18
                x0 = int(round(ox + (c + 0.35) * px)); x1 = int(round(ox + (c + 0.65) * px))
                y0 = int(round(oy + (r + fy - 0.07) * py)); y1 = int(round(oy + (r + fy + 0.07) * py))
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(hsv.shape[1], max(x1, x0 + 1)), min(hsv.shape[0], max(y1, y0 + 1))
                patch = hsv[y0:y1, x0:x1].reshape(-1, 3)
                if patch.size == 0 or float(np.mean(color[y0:y1, x0:x1])) >= 0.1:
                    return None               # still under the pill / its colour: unknown
                m = np.median(patch, axis=0)
                return bool(m[1] <= WALL_S_MAX and WALL_V_MIN <= m[2] <= WALL_V_MAX)
            walls = self._banner_walls(walls, prev, known, banner, overlay_cells, cols, rows, probe)
        if self.WALL_DEBOUNCE:
            near = np.zeros(walls.shape, bool)       # cells within one cell of a non-player sprite (flame shading)
            for kind, sp in sprite_boxes:
                if kind != "player":
                    c, r = int(round(sp.center[0])), int(round(sp.center[1]))
                    near[max(0, r - 1):r + 2, max(0, c - 1):c + 2] = True
            walls = self._debounce_walls(walls, prev, seen & near)
        if self.ICON_WALL_HOLD:
            walls = self._icon_blink_walls(walls, prev, ts)
        self._wall_known = seen if known is None else (seen | known)
        self._walls = walls.copy()
        if walls.sum() < 0.15 * cols * rows:
            self.geometry_status = "no walls"
            return MazeObservation(None, f"board not recognized: only {int(walls.sum())} wall cells")
        # IQOS layouts have a wall perimeter with a small tunnel opening. A
        # cropped lattice must not become a smaller board with invented wrap.
        if min(float(walls[0].mean()),float(walls[-1].mean()),
               float(walls[:,0].mean()),float(walls[:,-1].mean()))<EDGE_MIN:
            self.geometry_status = "clipped"
            return MazeObservation(None,'Maze board is clipped or its perimeter is unrecognized')
        wall_set = frozenset((int(c), int(r)) for r, c in zip(*np.nonzero(walls)))

        def passable(c: int, r: int) -> bool:
            return inside(c, r) and not walls[r, c]

        def nearest_passable(cx: float, cy: float) -> Cell | None:
            cands = sorted(((c, r) for c in (int(np.floor(cx)), int(np.floor(cx)) + 1)
                            for r in (int(np.floor(cy)), int(np.floor(cy)) + 1)),
                           key=lambda cr: (cr[0] - cx) ** 2 + (cr[1] - cy) ** 2)
            for c, r in cands:
                if passable(c, r):
                    return (c, r)
            return None

        # ---- sprites -> cells
        players = [sp for kind, sp in sprite_boxes if kind == "player"]
        self.last_sprites = tuple(sprites)
        cover = set(overlay_cells) | set(banner)
        if self.BLIND_DR_V19B:
            cover |= self._banner_zone(overlay_boxes, cols, rows)      # the side band: player (and flames) only
        self.last_covered_cells = frozenset(cover)
        self.last_player_estimated = False
        if not players:
            if self.BLIND_DR_V19B and self.HIDDEN_PLAYER:
                hidden = self._hidden_player_v19b(cover, passable, ts, cols, rows)
            else:
                hidden = self._hidden_player(overlay_cells | banner, passable, ts, cols, rows)
            if hidden is None:
                return MazeObservation(None, "player not found")
            players = [hidden]
            self.last_player_estimated = True
        else:
            self._hidden_since = None
        if len(players) > 1:
            if self._player_pos is None or self._player_ts is None or not 0<=ts-self._player_ts<=.25:
                return MazeObservation(None, f"ambiguous player: {len(players)} candidates")
            def distance(sp):
                dx=abs(sp.center[0]-self._player_pos[0]);dy=abs(sp.center[1]-self._player_pos[1])
                if self.wrap:
                    dx=min(dx,cols-dx);dy=min(dy,rows-dy)
                return float(np.hypot(dx,dy))
            ranked=sorted(players,key=distance)
            if distance(ranked[0])>.8 or distance(ranked[1])-distance(ranked[0])<.7:
                return MazeObservation(None, f"ambiguous player: {len(players)} candidates")
            players=ranked[:1]
        pl = players[0]
        sprite_boxes=[('enemy' if kind=='player' and sp is not pl else kind,sp)
                      for kind,sp in sprite_boxes]
        pcx, pcy = pl.center
        player = nearest_passable(pcx, pcy)
        if player is None:
            return MazeObservation(None, "player not on a passable cell")
        direction = self._direction
        if self._player_pos is not None:
            ddx, ddy = pcx - self._player_pos[0], pcy - self._player_pos[1]
            if self.wrap:
                if ddx>cols/2: ddx-=cols
                elif ddx<-cols/2: ddx+=cols
                if ddy>rows/2: ddy-=rows
                elif ddy<-rows/2: ddy+=rows
            if max(abs(ddx), abs(ddy)) >= 0.08:
                if abs(ddx) >= abs(ddy):
                    direction = Direction.RIGHT if ddx > 0 else Direction.LEFT
                else:
                    direction = Direction.DOWN if ddy > 0 else Direction.UP
        # Exactly between two cells: report the one the player is heading into.
        fx, fy = pcx - player[0], pcy - player[1]
        dx, dy = direction.delta
        ahead = (player[0] + dx, player[1] + dy)
        if ((dx and abs(fx) >= 0.4 and np.sign(fx) == dx)
                or (dy and abs(fy) >= 0.4 and np.sign(fy) == dy)) and passable(*ahead):
            player = ahead
        self._player_pos, self._direction = (pcx, pcy), direction
        self._player_ts=ts

        tol = self.tween_tolerance

        def claim_of(cx: float, cy: float) -> tuple[Cell, set[Cell]]:
            base = nearest_passable(cx, cy)
            if base is None:
                base = (int(np.clip(round(cx), 0, cols - 1)), int(np.clip(round(cy), 0, rows - 1)))
            claim = {base}
            ox_, oy_ = cx - base[0], cy - base[1]
            if abs(ox_) > tol:
                claim.add((base[0] + int(np.sign(ox_)), base[1]))
            if abs(oy_) > tol:
                claim.add((base[0], base[1] + int(np.sign(oy_))))
            return base, ({c for c in claim if passable(*c)} or {base})

        # ---- semantics: confirm pickups / frozen flames over time (see docstring)
        others = [sp if sp.label != "player" else replace(sp, kind="enemy", label="unknown")
                  for kind, sp in sprite_boxes if kind == "enemy"]   # unchosen ring-like sprite
        others = self._confirm_powerups(others, player, ts, passable)
        others = self._confirm_frozen(others, ts)

        enemies: set[Cell] = set()
        enemy_cover: set[Cell] = set()
        uncertain: set[Cell] = set()
        guard_now = [(sp.center[0], sp.center[1], "cand" if sp.label in self._PICKUPS else "lethal")
                     for sp in others if sp.kind != "powerup"]
        frozen: set[Cell] = set()
        hazards: set[Cell] = set()
        seen_powerups: dict[Cell, str] = {}
        hidden_pickups: set[Cell] = set()
        for sp in others:
            cx, cy = sp.center
            if sp.kind == "powerup":
                seen_powerups[(int(round(cx)), int(round(cy)))] = self._PICKUP_KIND.get(sp.label, "freeze")
                continue
            if sp.part == "cyan" and sp.label == "unknown":
                cell = (int(round(cx)), int(round(cy)))
                if cell in self._powerup_mem and cell != player:
                    # the uncovered rest of a confirmed pickup under a flame (the
                    # flame is its own "warm" sprite): occluded, not a new hazard
                    hidden_pickups.add(cell)
                    continue
            if (sp.label == "unknown" and sp.part == "" and sp.cyan >= 0.8
                    and sp.flame_score < self.flame_min_score
                    and self._is_remembered_icon(cx, cy, sp.size[0], sp.size[1], pl.center)
                    and self._icon_hold_safe(sp, others)):
                # LIVE: a confirmed pickup blinking dim before it expires (static, centred, icon-sized,
                # not flame-shaped, nothing lethal near it now or moving near it last frame): not a flame.
                # The cell is only kept out of enemies/hazards: it is NOT re-seen, so the pickup memory is not
                # refreshed and the existing powerup_grace (0.4 s since the last real icon sighting) bounds
                # any hold -> a sprite resting there longer expires the pickup and is an enemy again.
                cell = (int(round(cx)), int(round(cy)))
                if cell != player:
                    continue
            _base, claim = claim_of(cx, cy)
            hx, hy = sp.size[0] / 2, sp.size[1] / 2
            if sp.label == "blue_flame":
                # Edible (user-confirmed): not contact, not a threat. Cells it
                # shares with any dangerous sprite stay enemies (danger wins).
                frozen |= claim
                enemy_cover |= {(c, r) for c in range(int(round(cx - hx)), int(round(cx + hx)) + 1)
                                for r in range(int(round(cy - hy)), int(round(cy + hy)) + 1) if inside(c, r)}
                continue
            if sp.label in self._PICKUPS and self._first_sight_static(sp, ts):
                # C3: icon-shaped, centred, nothing lethal or moving next to it last
                # frame -> blocked static cell (hazard), not a mobile enemy seed.
                hazards |= claim
                uncertain.add((int(round(cx)), int(round(cy))))
                enemy_cover |= {(c, r) for c in range(int(round(cx - hx)), int(round(cx + hx)) + 1)
                                for r in range(int(round(cy - hy)), int(round(cy + hy)) + 1) if inside(c, r)}
                continue
            enemies |= claim
            if sp.label == "unknown" or sp.label in self._PICKUPS:
                hazards |= claim
            enemy_cover |= {(c, r) for c in range(int(round(cx - hx)), int(round(cx + hx)) + 1)
                            for r in range(int(round(cy - hy)), int(round(cy + hy)) + 1) if inside(c, r)}
        self.last_sprites = tuple([sp for sp in sprites if sp.kind == "overlay"] + [pl] + others)
        predictions = self._predict_flames(others, ts, claim_of, passable, cols, rows)

        # ---- pellets: small white brightness components (+ diamonds)
        white = ((hsv[..., 1] <= WHITE_S_MAX) & (hsv[..., 2] >= WHITE_V_MIN)).astype(np.uint8)
        n, _lab, st, cen = cv2.connectedComponentsWithStats(white, connectivity=8)
        pellets: set[Cell] = set()
        amin, amax = max(2.0, 0.004 * cell_area), 0.05 * cell_area
        for i in range(1, n):
            _x, _y, w, h, a = st[i]
            if not (amin <= a <= amax) or w > 0.3 * px or h > 0.3 * py:
                continue
            cx, cy = to_cell(*cen[i])
            c, r = int(round(cx)), int(round(cy))
            if inside(c, r) and abs(cx - c) <= self.pellet_offset_max and abs(cy - r) <= self.pellet_offset_max:
                pellets.add((c, r))
        bonuses = frozenset(c for c in diamonds if c not in wall_set)
        pellets = {c for c in pellets if c not in wall_set} | set(bonuses)
        occluded = (overlay_cells | enemy_cover | hidden_pickups | banner) - {player}
        pellets |= {c for c in self._pellets if c in occluded and c not in wall_set}
        pellets.discard(player)
        pellet_set = frozenset(pellets)
        self._pellets = pellet_set
        self.bonuses = bonuses
        self.occluded = frozenset(occluded)

        # ---- confirmed pickups: keep while occluded / blinking, drop when consumed
        events: list[tuple] = []
        for c, kind in seen_powerups.items():
            self._powerup_mem[c] = ts
            self._powerup_kind[c] = kind
        for c, last in list(self._powerup_mem.items()):
            if c in seen_powerups:
                continue
            # runtime (rec 151614112Z t=108.49): an unseen icon was dropped as "consumed" whenever the
            # ring centre was within 1.1 cells; the goldRush diamond blinks in its last ~2 s (off-runs up to
            # 0.32 s live), so passing NEXT to it (player (8,7), icon (7,8), heading away) faked a pickup and
            # a goldRush effect, and the icon was seen again 0.2 s later. Consumed now only when the player's
            # cell enters the icon cell; an unseen icon elsewhere is a blink until powerup_grace expires.
            # (Old evidence: heart/freeze vanish with the ring ~0.9-1.0 cells away while approaching; the
            # player then enters the cell 1-2 frames later and it is consumed there.)
            if c == player or c in wall_set or ts < last:
                del self._powerup_mem[c]            # consumed (or invalid)
                events.append((ts, c, self._powerup_kind.pop(c, None),
                               "consumed" if c == player and c not in wall_set and ts >= last
                               else "invalid"))
            elif c in occluded:
                self._powerup_mem[c] = ts            # hidden, not gone: grace starts when revealed
            elif ts - last > self.powerup_grace:
                del self._powerup_mem[c]            # visible cell, icon gone (expired)
                events.append((ts, c, self._powerup_kind.pop(c, None), "expired"))
        powerups = frozenset(c for c in self._powerup_mem if c not in enemies and c != player)

        self.pickup_events = tuple(events)
        self.uncertain_pickups = frozenset(uncertain)
        self._prev_guard, self._prev_guard_ts = guard_now, ts
        self.powerups = powerups
        self.powerup_kinds = {c: self._powerup_kind.get(c, "freeze") for c in powerups}
        edible = frozenset(c for c in frozen if c not in enemies and c != player and c not in wall_set)
        self.edible_enemies = edible
        self.frozen_enemies = frozenset()   # blue flames are edible now (see edible_enemies)
        hazards |= patch_open - {player}
        self.hazards = frozenset(hazards)
        self.unidentified = frozenset(hazards)
        self.enemy_predictions = frozenset(predictions)
        self._last_ts = ts
        extra: dict[str, Any] = {}
        if "powerup_kinds" in _STATE_FIELDS:
            extra["powerup_kinds"] = frozenset(self.powerup_kinds.items())
        if "geometry_epoch" in _STATE_FIELDS:
            # Only as a real dataclass field: dataclasses.replace() downstream
            # (motion tracker) would silently drop an ad-hoc attribute.
            extra["geometry_epoch"] = self.geometry_epoch
        state = MazeState(cols, rows, player, pellet_set, wall_set, frozenset(enemies),
                          direction, self.wrap, ts,
                          bonuses=bonuses, powerups=powerups, frozen_enemies=frozenset(),
                          hazards=frozenset(hazards), enemy_predictions=frozenset(predictions),
                          edible_enemies=edible, **extra)
        return MazeObservation(state, "ok")

    # -- overlays inside the perimeter (REQ-CV-2)
    @staticmethod
    def _open_blocks(open_: np.ndarray, k: int) -> np.ndarray:
        """Cells belonging to any k x k all-open block."""
        rows, cols = open_.shape
        out = np.zeros_like(open_)
        if rows < k or cols < k:
            return out
        blk = np.ones((rows - k + 1, cols - k + 1), bool)
        for dr in range(k):
            for dc in range(k):
                blk &= open_[dr:rows - k + 1 + dr, dc:cols - k + 1 + dc]
        for dr in range(k):
            for dc in range(k):
                out[dr:rows - k + 1 + dr, dc:cols - k + 1 + dc] |= blk
        return out

    @staticmethod
    def _square_cells(wall_px: np.ndarray, shape: tuple[int, int], ox: float, oy: float,
                      px: float, py: float) -> np.ndarray:
        """Cells holding a separate wall-square component (same test as the
        lattice finder: roughly square, filled, 0.45..1.05 cell, centred)."""
        rows, cols = shape
        ok = np.zeros(shape, bool)
        n, _lab, st, cen = cv2.connectedComponentsWithStats(wall_px.astype(np.uint8), connectivity=4)
        for i in range(1, n):
            _x, _y, bw, bh, a = st[i]
            if not (0.45 * px <= bw <= 1.05 * px and 0.45 * py <= bh <= 1.05 * py):
                continue
            if bw > 1.35 * bh or bh > 1.35 * bw or a < 0.7 * bw * bh:
                continue
            cx, cy = (cen[i][0] - ox) / px - 0.5, (cen[i][1] - oy) / py - 0.5
            c, r = int(round(cx)), int(round(cy))
            if 0 <= r < rows and 0 <= c < cols and abs(cx - c) <= 0.25 and abs(cy - r) <= 0.25:
                ok[r, c] = True
        return ok

    def _region_evidence(self, comp: np.ndarray, w: np.ndarray, pix: tuple,
                         core: np.ndarray | None = None) -> dict[str, Any]:
        """Visible-board evidence for an open-cell region (REQ-CV-3).

        Compares each ``core`` cell (default: the whole region) with the board
        background just around the region (visible passable cells within 2
        cells, excluding sprites and pellet blobs). An opaque dialog shows its own
        fill colour and/or text, border and box edges and hides pellets; a genuine
        open room shows plain board background, pellets/orbs and sprites.
        A core cell is FOREIGN when its median colour differs by > REGION_DIFF_MAX
        or > REGION_CELL_STRUCT of its pixels are > REGION_STRUCT_DELTA away.
        visible = no foreign core cell and region structure <= REGION_STRUCT_MAX.
        content = pellets/orbs/sprite groups on core cells."""
        crop, white, sprite_px, ox, oy, px, py = pix[:7]
        if core is None:
            core = comp
        rows, cols = comp.shape
        H, W = crop.shape[:2]
        xs = np.clip(np.round(ox + np.arange(cols + 1) * px).astype(int), 0, W)
        ys = np.clip(np.round(oy + np.arange(rows + 1) * py).astype(int), 0, H)

        def cell_mask(cells: np.ndarray) -> np.ndarray:
            m = np.zeros((H, W), bool)
            for r, c in zip(*np.nonzero(cells)):
                m[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = True
            return m

        ring = cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~comp & ~w
        if not ring.any():
            ring = ~comp & ~w
        reg_m, ref_m = cell_mask(comp), cell_mask(ring)
        # pellet/orb-sized white blobs (allowed content) and sprite pixels, with halos
        n, lab, st, cen = cv2.connectedComponentsWithStats((white & (reg_m | ref_m)).astype(np.uint8), connectivity=8)
        pel = np.zeros((H, W), bool)
        content = 0
        cell_area = px * py
        for i in range(1, n):
            x, y, bw, bh, a = st[i]
            if a <= 0.05 * cell_area and bw <= 0.3 * px and bh <= 0.3 * py:
                pel[lab == i] = True
                cx, cy = (cen[i][0] - ox) / px - 0.5, (cen[i][1] - oy) / py - 0.5
                c, r = int(round(cx)), int(round(cy))
                if (0 <= r < rows and 0 <= c < cols and core[r, c]
                        and abs(cx - c) <= self.pellet_offset_max and abs(cy - r) <= self.pellet_offset_max):
                    content += 1
        core_m = cell_mask(core)
        spr = sprite_px & core_m
        if spr.any():   # orbs/sprites visibly on the core cells count as content
            content += int(cv2.connectedComponents(spr.astype(np.uint8), connectivity=8)[0] - 1)
        excl = cv2.dilate((pel | sprite_px).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        reg_px = crop[reg_m & ~excl].astype(np.int16)
        ref_px = crop[ref_m & ~excl].astype(np.int16)
        if len(reg_px) == 0 or len(ref_px) == 0:
            return {"visible": False, "diff": 99.0, "structure": 1.0, "content": content, "foreign": -1}
        ref = np.median(ref_px, axis=0)
        structure = float(np.mean(np.max(np.abs(reg_px - ref), axis=1) > REGION_STRUCT_DELTA))
        diff, foreign = 0.0, 0
        for r, c in zip(*np.nonzero(core)):
            cm = np.zeros((H, W), bool)
            cm[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = True
            cp = crop[cm & ~excl].astype(np.int16)
            if len(cp) < 4:
                continue        # fully covered by a sprite: no background to judge
            d = float(np.max(np.abs(np.median(cp, axis=0) - ref)))
            s = float(np.mean(np.max(np.abs(cp - ref), axis=1) > REGION_STRUCT_DELTA))
            diff = max(diff, d)
            foreign += d > REGION_DIFF_MAX or s > REGION_CELL_STRUCT
        return {"visible": foreign == 0 and structure <= REGION_STRUCT_MAX,
                "diff": diff, "structure": structure, "content": content, "foreign": foreign}

    def _obscured(self, walls: np.ndarray, prev: np.ndarray | None, known: np.ndarray | None,
                  sprite_cover: np.ndarray, overlay_cells: set[Cell], players: list, ts: float,
                  pix: tuple) -> str:
        """Non-empty reason when an opaque overlay hides part of the board.

        IQOS corridors are one cell wide on the recorded levels (0 of 867 real
        frames contain a 2x2 open block), so a wall-free area is a CANDIDATE
        hidden region; fix3 (REQ-CV-3) decides by what is VISIBLE in it
        (``_region_evidence``), because later stages are unseen and may have
        genuine open rooms:
        * fresh board (no wall memory): each 3x3+ open area is obscured unless it
          looks like visible board (background colour of its surroundings, no
          foreign structure; pellets/orbs/sprites allowed) -> a genuine room is
          played at once, without waiting for player motion;
        * continuity: an open area into which >= OBSCURED_MIN_WALLS previously
          seen walls vanished must ALSO show content (pellets/orbs/sprites) or
          come with a broad wall change elsewhere (new level); walls do not
          vanish mid-level, and a plain box in background colour would
          otherwise be indistinguishable from an eaten room.
        Fallback (kept from fix2): the same vetoed region persisting while the
        player is seen at >= 3 distinct cells outside it is accepted for this
        board (``_allowed_open``, cleared on any semantic reset).
        Toast cells count as blocked here."""
        self._patch = None
        w = walls.copy()
        for c, r in overlay_cells:
            w[r, c] = True
        # (a) wall-coloured cells without their own rounded wall square: a gray
        # opaque overlay reads as a SOLID block of "walls" (hides sprites/pellets).
        # Real wall cells are always separate squares (the lattice is built from them).
        blob = walls & ~self._square_cells(pix[7], walls.shape, pix[3], pix[4], pix[5], pix[6]) & ~sprite_cover
        for c, r in overlay_cells:
            blob[r, c] = False
        blob_area = self._open_blocks(blob, 2)
        if blob_area.any():
            self._veto = None
            return (f"Maze board partly hidden (overlay): {int(blob_area.sum())} wall-coloured cells "
                    f"without separate wall squares")
        open_ = ~w
        if self._allowed_open is not None and self._allowed_open.shape == open_.shape:
            open_ &= ~self._allowed_open
        area2 = self._open_blocks(open_, 2)
        why = ""
        region = np.zeros_like(open_)
        self.last_open_evidence = []
        cont = prev is not None and known is not None
        cand = area2 if cont else self._open_blocks(open_, 3)
        if cand.any():
            ncomp, comp_lab = cv2.connectedComponents(cand.astype(np.uint8), connectivity=4)
            vanished_all = (area2 & prev & known & ~sprite_cover) if cont else None
            if cont:
                changed_out = (w != prev) & known & ~sprite_cover & ~area2
            for q in range(1, ncomp):
                comp = comp_lab == q
                if cont:
                    nv = int((vanished_all & comp).sum())
                    if nv < OBSCURED_MIN_WALLS:
                        continue          # no known wall vanished here: ordinary corridor
                # judge the cells that would be hidden: former walls (known board)
                # or the open block itself (fresh board); the region also spans
                # visible corridor cells whose pellets must not vouch for it
                ev = self._region_evidence(comp, w, pix, (vanished_all & comp) if cont else None)
                self.last_open_evidence.append(ev)
                if cont:
                    # Walls never vanish mid-level: a visible-looking region must
                    # also show content (pellets/orbs/sprites) or come with a broad
                    # layout change elsewhere (a new level), else it is a hidden area.
                    broad = int(changed_out.sum()) >= BROAD_CHANGE_WALLS
                    ok = ev["visible"] and (ev["content"] >= 1 or broad)
                    tag = f"{nv} known wall cells read as an open area"
                else:
                    ok = ev["visible"]
                    tag = f"{int(comp.sum())}-cell open area on a new board"
                if not ok:
                    region |= comp
                    if not why:
                        why = (f"Maze board partly hidden (overlay): {tag} "
                               f"(colour diff {ev['diff']:.1f}, structure {ev['structure']:.3f}, "
                               f"content {ev['content']})")
        if not why:
            self._veto = None
            return ""
        # escape: same region persisting while the player visibly moves outside it
        v = self._veto
        same = (v is not None and v["region"].shape == region.shape
                and (v["region"] & region).sum() >= 0.7 * max(v["region"].sum(), region.sum()))
        if not same:
            v = self._veto = {"region": region, "cells": set(), "ts0": ts}
        if len(players) == 1:
            c, r = int(round(players[0].center[0])), int(round(players[0].center[1]))
            if 0 <= r < region.shape[0] and 0 <= c < region.shape[1] and not region[r, c]:
                v["cells"].add((c, r))
        if len(v["cells"]) >= OPEN_AREA_ACCEPT_CELLS:
            self._veto = None
            self._accept_open = area2 | self._open_blocks(open_, 3)
            return ""
        # SMALL PATCH (Windows, see SMALL_PATCH): a few known walls reading as open next to a visible player is a
        # local glitch / small toast, not a dialog over the board. Live Windows: ~1 such veto per 1-2 min, median
        # 1.3 s and up to 5.2 s with no key at all while the game ran on (the player parked at a wall as flames
        # closed in). Keep playing: the remembered walls stay walls and the patch's open cells are reported as
        # hazards (never entered) until the area reads normal again. Large regions and fresh boards keep the veto.
        if (self.SMALL_PATCH and cont and len(players) == 1 and 0 < int(region.sum()) <= self.SMALL_PATCH_CELLS):
            c, r = int(round(players[0].center[0])), int(round(players[0].center[1]))
            if 0 <= r < region.shape[0] and 0 <= c < region.shape[1] and not region[r, c]:
                self._patch = region.copy()
                self.small_patches = getattr(self, "small_patches", 0) + 1
                return ""
        return why

    # Windows only: off by default (macOS recordings never show such patches, and a contentless vanished area must
    # keep its veto until the player has moved, see ObscuredBoardTests); the host turns it on per tracker for the
    # Windows backend or a profile (``maze_small_patch``).
    SMALL_PATCH = False
    SMALL_PATCH_CELLS = 12      # largest obscured region (cells) played around instead of vetoed

    # -- merged colour groups
    def _split_merged(self, lab: np.ndarray, st: np.ndarray, n: int, color: np.ndarray, hue: np.ndarray,
                      px: float, py: float, to_cell, hint: tuple[float, float] | None):
        """Separate sprites the 0.18-cell grouping dilation merged.

        Returns ``(labels, groups)``; ``groups`` = (label id, x, y, w, h, part tag).

        * "resplit": an overlay-sized group (> 1.6 cells or > 1 cell^2) that falls
          apart into >= 2 sprite-sized parts (>= 1 of them >= 0.5 cell) with a
          ``resplit_fraction`` kernel. Live: the player ring one cell from the
          freeze icon (latency frame 645: 6 px gap, read as an "overlay" -> player
          not found) and a flame leaving the leaf (frame 157: neither was an enemy).
          All 1403 toast/pill overlays of both recordings stay a single part.
        * "warm"/"cyan": a sprite-sized group of mixed colour (0.3 < cyan < 0.8)
          whose cyan part sits on a cell centre away from the player: a flame
          (drawn on top) passing a static icon. The warm part is a normal flame
          (tracked, predicted); the cyan part is classified on its own (an icon
          remainder is "unknown" -> hazard unless it is a confirmed pickup).
        """
        cell_area = px * py
        ks = max(3, 2 * int(round((self.resplit_fraction * min(px, py) - 1) / 2)) + 1)
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
        is_cyan = (hue >= CYAN_H_MIN) & (hue <= CYAN_H_MAX)
        groups: list[tuple[int, int, int, int, int, str]] = []
        out = lab
        nxt = n

        def box(m: np.ndarray) -> tuple[float, float, float, float]:
            ys, xs = np.nonzero(m)
            return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

        for i in range(1, n):
            gx, gy, gw, gh, _ = (int(v) for v in st[i])
            reg = lab[gy:gy + gh, gx:gx + gw] == i
            sub = reg & color[gy:gy + gh, gx:gx + gw]
            area = int(sub.sum())
            if area == 0:
                groups.append((i, gx, gy, gw, gh, ""))
                continue
            x0, x1, y0, y1 = box(sub)
            bw, bh, a = (x1 - x0) / px, (y1 - y0) / py, area / cell_area
            parts: list[tuple[np.ndarray, np.ndarray, str]] = []   # (label region, colour px, tag)
            if bw > 1.6 or bh > 1.6 or a > 1.0:
                m2, l2 = cv2.connectedComponents(cv2.dilate(sub.astype(np.uint8), kern), connectivity=8)
                cand, ok, big = [], m2 > 2, 0
                for q in range(1, m2):
                    pr = (l2 == q) & reg
                    pc = pr & sub
                    pa = pc.sum() / cell_area
                    if pa < 0.025:
                        continue                         # speck, dropped as before
                    qx0, qx1, qy0, qy1 = box(pc)
                    qw, qh = (qx1 - qx0) / px, (qy1 - qy0) / py
                    if qw > 1.6 or qh > 1.6 or pa > 1.0:
                        ok = False
                        break
                    big += max(qw, qh) >= 0.5
                    cand.append((pr, pc, "resplit"))
                if ok and big >= 2 and len(cand) >= 2:
                    parts = cand
            if not parts and max(bw,bh)<=2.2 and a<=1.0:
                cy_px = sub & is_cyan[gy:gy + gh, gx:gx + gw]
                frac = cy_px.sum() / area
                warm = sub & ~cy_px
                hw = hue[gy:gy + gh, gx:gx + gw][warm]
                blue_warm = hw.size > 0 and float(np.mean((hw > CYAN_H_MAX) & (hw <= GOLD_H_MAX))) >= GOLD_BAND_MIN
                if (0.3 < frac < 0.8 and min(cy_px.sum(), warm.sum()) >= 0.08 * cell_area
                        and not blue_warm):
                    cx0, cx1, cy0, cy1 = box(cy_px)
                    ccx, ccy = to_cell(gx + (cx0 + cx1) / 2, gy + (cy0 + cy1) / 2)
                    wx0, wx1, wy0, wy1 = box(warm)
                    on_centre = abs(ccx - round(ccx)) <= 0.3 and abs(ccy - round(ccy)) <= 0.3
                    near_player = hint is not None and np.hypot(ccx - hint[0], ccy - hint[1]) <= 0.8
                    flame_sized = max(wx1 - wx0, wy1 - wy0) >= 0.35 * min(px, py)
                    if hint is not None and on_centre and not near_player and flame_sized:
                        parts = [(reg & ~cy_px, warm, "warm"), (cy_px, cy_px, "cyan")]
            if not parts:
                groups.append((i, gx, gy, gw, gh, ""))
                continue
            if out is lab:
                out = lab.copy()
            sl = out[gy:gy + gh, gx:gx + gw]
            sl[reg] = 0
            for pr, pc, tag in parts:
                sl[pr] = nxt
                qx0, qx1, qy0, qy1 = box(pr | pc)
                groups.append((nxt, gx + int(qx0), gy + int(qy0), int(qx1 - qx0), int(qy1 - qy0), tag))
                nxt += 1
        return out, groups

    # -- semantics helpers
    def _is_freeze(self, fz: float, fl: float) -> bool:
        return fz >= self.freeze_min_score and fz - fl >= self.shape_margin

    def _is_heart(self, fz: float, fl: float, ht: float) -> bool:
        """Heart-with-arrow icon: must beat BOTH other silhouettes by the margin
        (mutually exclusive with ``_is_freeze``: that needs fz >= 0.82)."""
        return ht >= self.heart_min_score and ht - max(fz, fl) >= self.shape_margin

    def _is_bust(self, fz: float, fl: float, ht: float, bs: float, lf: float) -> bool:
        """flameHunter bust icon: must beat freeze, flame, heart AND leaf by the margin."""
        return bs >= self.bust_min_score and bs - max(fz, fl, ht, lf) >= self.shape_margin

    def _is_group(self, fz: float, fl: float, ht: float, bs: float, lf: float) -> bool:
        """P3 non-freeze collectible GROUP (heart/shield, leaf/speed, bust/flameHunter; all
        value-only): best group IoU >= 0.80 (= heart/bust_min_score) and beating freeze
        AND flame by ``shape_margin``. In-group labels are behaviour-neutral (planners
        special-case only "freeze"). Freeze is always tested first by the callers."""
        # argmax member with ITS OWN class threshold (all 0.80 by default), so per-class
        # config knobs keep working (e.g. heart_min_score=99 disables the heart)
        g, thr = max((ht, self.heart_min_score), (lf, self.leaf_min_score), (bs, self.bust_min_score))
        return g >= thr and g - max(fz, fl) >= self.shape_margin

    def _is_magnet(self, fz: float, fl: float, ht: float, bs: float, lf: float, mg: float) -> bool:
        """magnet star: must beat freeze, flame, heart, bust AND leaf by the margin."""
        return mg >= self.magnet_min_score and mg - max(fz, fl, ht, bs, lf) >= self.shape_margin

    def _is_remembered_icon(self, cx: float, cy: float, bw: float, bh: float, hint) -> bool:
        """LIVE: sprite centred (<= 0.25) on a confirmed-pickup cell remembered from earlier frames, no larger
        than an icon, and not at/next to the last player position (the ring collecting it stays the player)."""
        c = (int(round(cx)), int(round(cy)))
        if c not in self._powerup_mem or c not in self._powerup_kind:
            return False
        if abs(cx - c[0]) > 0.25 or abs(cy - c[1]) > 0.25 or max(bw, bh) > self.icon_ring_max_size:
            return False
        if hint is not None and max(abs(hint[0] - cx), abs(hint[1] - cy)) <= 0.8:
            return False
        return True

    def _icon_hold_safe(self, sp: Sprite, others) -> bool:
        """No OTHER lethal sprite within first_sight_guard cells now, and none last frame within that radius that
        was displaced from the icon spot by more than still_tolerance (a static entry there is the icon itself)."""
        x, y = sp.center
        g = self.first_sight_guard
        for o in others:
            if o is sp or o.kind == "powerup" or o.label in self._PICKUPS or o.label == "blue_flame":
                continue
            if max(abs(o.center[0] - x), abs(o.center[1] - y)) <= g:
                return False
        if self._prev_guard_ts is None:
            return True
        for px_, py_, what in self._prev_guard:
            d = max(abs(px_ - x), abs(py_ - y))
            if what == "lethal" and self.still_tolerance < d <= g:
                return False
        return True

    def _first_sight_static(self, sp: Sprite, ts: float) -> bool:
        """C3 guard for an unconfirmed pickup candidate. Static hazard only if: enabled;
        a previous frame exists within track_max_gap; the sprite sits on a cell centre
        (<= 0.25 cells); no lethal sprite (flame/cyan/blue flame/unknown) was within
        first_sight_guard cells last frame; and no candidate last frame lies within that
        radius but displaced by more than still_tolerance (a moving icon-shaped thing)."""
        if not self.first_sight_static or self._prev_guard_ts is None:
            return False
        if not 0 < ts - self._prev_guard_ts <= self.track_max_gap:
            return False
        x, y = sp.center
        if abs(x - round(x)) > 0.25 or abs(y - round(y)) > 0.25:
            return False
        g = self.first_sight_guard
        for px_, py_, what in self._prev_guard:
            d = max(abs(px_ - x), abs(py_ - y))
            if d > g:
                continue
            if what == "lethal" or d > self.still_tolerance:
                return False
        return True

    def _classify(self, cyan: float, fz: float, fl: float, pitch: float, ht: float = 0.0,
                  bs: float = 0.0, lf: float = 0.0, mg: float = 0.0, gr: float = 0.0) -> str:
        if cyan >= 0.8:
            if pitch >= self.shape_min_pitch and self._is_freeze(fz, fl):
                return "freeze_candidate"
            if pitch >= self.shape_min_pitch and self._is_magnet(fz, fl, ht, bs, lf, mg):
                return "magnet_candidate"
            if pitch >= self.shape_min_pitch and self._is_heart(fz, fl, ht):
                return "utility_candidate"
            if pitch >= self.shape_min_pitch and self._is_group(fz, fl, ht, bs, lf):
                if ht >= max(lf, bs):
                    return "utility_candidate"
                return "speed_candidate" if lf >= bs else "flamehunter_candidate"
            if fl >= self.flame_min_score and fl - fz >= self.shape_margin:
                return "cyan_flame"
            return "unknown"
        if pitch >= self.shape_min_pitch and gr >= self.goldrush_min_score:
            return "goldrush_candidate"   # gr is 0 unless the blue gate + flame margin passed
        if cyan <= 0.3:
            return "flame"   # red/yellow/purple: always a (mobile) enemy
        return "unknown"     # mixed colours, e.g. a flame over a pickup

    def _check_continuity(self, geo: BoardGeometry, walls: np.ndarray, prev: np.ndarray | None,
                          comparable: np.ndarray, ts: float) -> None:
        """Reset temporal semantics on a new board placement, a new wall layout
        (>= 3 changed cells among those seen now and before), or time running
        backwards. On a layout change the remembered walls are dropped too."""
        lg = self._layout_geo
        why = None
        if lg is not None and (lg.cols, lg.rows) != (geo.cols, geo.rows):
            why = "grid changed"
        elif lg is not None and (abs(lg.pitch_x - geo.pitch_x) > 0.03 * lg.pitch_x
                                 or abs(lg.x - geo.x) > 0.25 * lg.pitch_x
                                 or abs(lg.y - geo.y) > 0.25 * lg.pitch_y):
            why = "board moved"
        elif prev is not None:
            if int(((walls != prev) & comparable).sum()) >= 3:
                why = "layout changed"
        if why is None and self._last_ts is not None and ts < self._last_ts:
            why = "time went backwards"
        if why is not None:
            self._reset_semantics(why)
            if why != "time went backwards":
                self._walls = self._wall_known = None   # old layout memory is meaningless
        self._layout_geo = geo

    def _match(self, anchors: list[list[float]], pos: tuple[float, float], ts: float) -> list[float]:
        """Continue the anchor at ``pos`` from the previous frame, or start one."""
        for a in anchors:
            if (abs(a[0] - pos[0]) <= self.still_tolerance and abs(a[1] - pos[1]) <= self.still_tolerance
                    and 0 < ts - a[3] <= self.track_max_gap):
                return [a[0], a[1], a[2], ts, a[4] + 1]
        return [pos[0], pos[1], ts, ts, 1]

    _PICKUPS = {"freeze_candidate": ("freeze", "freeze_pickup"),
                "utility_candidate": ("utility", "utility_pickup"),
                "flamehunter_candidate": ("flameHunter", "flamehunter_pickup"),
                "speed_candidate": ("speed", "speed_pickup"),
                "magnet_candidate": ("magnet", "magnet_pickup"),
                "goldrush_candidate": ("goldRush", "goldrush_pickup")}
    _PICKUP_KIND = {confirmed: kind for kind, confirmed in _PICKUPS.values()}

    def _confirm_powerups(self, sprites: list[Sprite], player: Cell, ts: float, passable) -> list[Sprite]:
        """Candidate -> confirmed pickup after two consistent frames of the SAME
        class at the same spot (or one frame on a remembered cell of that class)."""
        out, cands = [], set()
        anchors: dict[str, list[list[float]]] = {k: [] for k, _c in self._PICKUPS.values()}
        for sp in sprites:
            if sp.label not in self._PICKUPS:
                out.append(sp)
                continue
            kind, confirmed = self._PICKUPS[sp.label]
            cell = (int(round(sp.center[0])), int(round(sp.center[1])))
            on_centre = abs(sp.center[0] - cell[0]) <= 0.3 and abs(sp.center[1] - cell[1]) <= 0.3
            a = self._match(self._pickup_anchors[kind], sp.center, ts)
            anchors[kind].append(a)
            remembered = cell in self._powerup_mem and self._powerup_kind.get(cell) == kind
            if on_centre and passable(*cell) and cell != player and (a[4] >= 2 or remembered):
                out.append(replace(sp, kind="powerup", label=confirmed))
            else:
                cands.add(cell)
                out.append(sp)
        self._pickup_anchors = anchors
        self.powerup_candidates = frozenset(cands)
        return out

    def _confirm_frozen(self, sprites: list[Sprite], ts: float) -> list[Sprite]:
        """Cyan flame silhouette -> ``blue_flame`` (edible, user-confirmed) when a
        cyan flame was also seen in the previous frame (<= ``track_max_gap`` s)
        within ``blue_track_dist`` cells: moving blue flames qualify, a single
        frame does not (it stays a lethal enemy). Only the current look counts:
        no memory, no duration; a flame that turns back to red/yellow is a
        ``flame`` again on that frame.

        rev6 ``blue_bridge``: a flame-sized all-cyan ``unknown`` sprite (a moving
        blue flame's stretched mid-step frame) next to a previous-frame anchor
        continues it as ``blue_flame``; anchors carry the count of consecutive
        frames without the flame silhouette (bounded by ``blue_bridge_frames``)."""
        out, anchors = [], []
        prev = self._frozen_anchors
        bridge = bool(getattr(self, "blue_bridge", False))
        for sp in sprites:
            sil = sp.label == "cyan_flame"
            stretched = (bridge and sp.label == "unknown" and sp.part == "" and sp.kind == "enemy"
                         and sp.cyan >= 0.8
                         and max(sp.size) <= self.blue_bridge_long and min(sp.size) <= self.blue_bridge_short)
            if not sil and not stretched:
                out.append(sp)
                continue
            x, y = sp.center
            near = [a for a in prev if 0 < ts - a[3] <= self.track_max_gap
                    and abs(a[0] - x) <= self.blue_track_dist and abs(a[1] - y) <= self.blue_track_dist]
            if sil:
                anchors.append([x, y, ts, ts, 1, 0])
                if near:
                    sp = replace(sp, label="blue_flame")
            else:
                live = [a for a in near if (a[5] if len(a) > 5 else 0) < self.blue_bridge_frames]
                if live:
                    miss = 1 + min((a[5] if len(a) > 5 else 0) for a in live)
                    anchors.append([x, y, ts, ts, 1, miss])
                    sp = replace(sp, label="blue_flame")
            out.append(sp)
        self._frozen_anchors = anchors
        return out

    def _predict_flames(self, sprites: list[Sprite], ts: float, claim_of, passable,
                        cols: int, rows: int) -> set[Cell]:
        """Next-step cells of mobile flames from unambiguous frame-to-frame motion."""
        by_class: dict[str, list[Sprite]] = {}
        for sp in sprites:
            if sp.label == "flame" and sp.core is not None and sp.core_hue >= 0:
                by_class.setdefault(_hue_class(sp.core_hue), []).append(sp)
        tracks: dict[str, dict[str, Any]] = {}
        preds: set[Cell] = set()
        self.flame_directions = {}

        def step(cell: Cell, d: Direction) -> Cell | None:
            x, y = cell[0] + d.delta[0], cell[1] + d.delta[1]
            if self.wrap:
                x, y = x % cols, y % rows
            return (x, y) if passable(x, y) else None

        for key, group in by_class.items():
            if len(group) != 1:
                continue                               # two flames of one colour: ambiguous
            sp = group[0]
            pos = sp.core
            tr = {"pos": pos, "ts": ts, "dir": None, "dir_ts": None, "paused": False}
            old = self._tracks.get(key)
            if old is not None and 0 < ts - old["ts"] <= self.track_max_gap and sp.flame_score >= TRACK_MIN_FLAME:
                dt = ts - old["ts"]
                ddx, ddy = pos[0] - old["pos"][0], pos[1] - old["pos"][1]
                if self.wrap:
                    ddx -= cols * round(ddx / cols)
                    ddy -= rows * round(ddy / rows)
                dist = float(np.hypot(ddx, ddy))
                if dist <= min(2.0, 0.5 + self.flame_max_speed * dt):
                    major, minor = max(abs(ddx), abs(ddy)), min(abs(ddx), abs(ddy))
                    if dist >= 0.08 and major >= 2.0 * minor:
                        if abs(ddx) >= abs(ddy):
                            tr["dir"] = Direction.RIGHT if ddx > 0 else Direction.LEFT
                        else:
                            tr["dir"] = Direction.DOWN if ddy > 0 else Direction.UP
                        tr["dir_ts"] = ts
                    elif dist < 0.08 and old["dir"] is not None and ts - old["dir_ts"] <= self.track_max_gap:
                        tr["dir"], tr["dir_ts"], tr["paused"] = old["dir"], old["dir_ts"], True
            elif sp.flame_score < TRACK_MIN_FLAME:
                continue                               # shape unclear: do not start a track
            tracks[key] = tr
            d = tr["dir"]
            if d is None:
                continue
            base, claim = claim_of(*pos)   # warm-pixel core: merged diamonds do not shift it
            _b, sprite_claim = claim_of(*sp.center)
            claim = claim | sprite_claim
            lead = base
            ahead = step(base, d)
            if not tr["paused"] and ahead is not None and ahead in claim:
                lead = ahead                           # already tweening into the next cell
            back = _OPPOSITE[d]
            for nd in _DIRS:
                if nd is back:
                    continue
                n = step(lead, nd)
                if n is not None and n not in claim:
                    preds.add(n)
            self.flame_directions[key] = d
        self._tracks = tracks
        return preds
