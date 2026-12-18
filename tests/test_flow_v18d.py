"""Snake v18 perception.

Every item is behind a switch in ``arena_bot.iqos_flow`` (or ``arena_bot.geometry``); each test also checks that the
old behaviour comes back with the switch off.
"""
import os
import sys
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from arena_bot import geometry, iqos_flow  # noqa: E402
from arena_bot.iqos_flow import (CALIBRATED_BACKGROUND, FlowDetection, FlowError, IQOSFlowConfig,  # noqa: E402
                                 IQOSFlowTracker, Sprite, rebuild_snake, recognize, turn_from_offset)
from arena_bot.model import Direction, GameState  # noqa: E402

D = Direction
BG = CALIBRATED_BACKGROUND
INNER = (3, 3, 907, 603)
PX, PY = 904 / 21, 600 / 14
TEMPLATES = HERE.parent / "arena_bot" / "templates"


def _tpl(name):
    # The sprite crops of the game's art are not part of the public source; tests that render with them skip.
    path = TEMPLATES / name
    if not path.is_file():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


HEAD = _tpl("iqos_flow_head_right.png")
RING = _tpl("iqos_flow_ring_up.png")
HEAD_ROT = {D.RIGHT: 0, D.UP: 1, D.LEFT: 2, D.DOWN: 3}
RING_ROT = {D.UP: 0, D.LEFT: 1, D.DOWN: 2, D.RIGHT: 3}


def render(head_uv, direction, body_uv=(), food=(), ring_dir=None):
    """2x capture of the board; sprites at continuous grid positions (cell centres at integers)."""
    if HEAD is None or RING is None:
        raise unittest.SkipTest("needs the sprite templates in arena_bot/templates (not shipped)")
    img = Image.new("RGB", (912, 608), (62, 61, 75))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, 910, 606), radius=21, fill=(148, 209, 154))
    d.rounded_rectangle((3, 3, 906, 602), radius=18, fill=BG)
    arr = np.asarray(img).copy()

    def paste(sprite, uv, k):
        s = np.rot90(sprite, k)
        cx, cy = INNER[0] + (uv[0] + 0.5) * PX, INNER[1] + (uv[1] + 0.5) * PY
        x0, y0 = int(round(cx - s.shape[1] / 2)), int(round(cy - s.shape[0] / 2))
        region = arr[y0:y0 + s.shape[0], x0:x0 + s.shape[1]]
        s = s[:region.shape[0], :region.shape[1]]
        m = s[..., 3] > 0
        region[m] = s[..., :3][m]

    for f in food:
        paste(RING, f, 0)
    for seg in reversed(list(body_uv)):
        paste(RING, seg, RING_ROT[ring_dir or direction])
    paste(HEAD, head_uv, HEAD_ROT[direction])
    return arr


@contextmanager
def switch(name, value, module=iqos_flow):
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


def gs(snake, direction=D.DOWN, food=(), **kw):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(), direction, False, **kw)


def tracker_at(state, ts=1.0, frame=10):
    tr = IQOSFlowTracker()
    tr._last = state
    tr._frame = tr._last_frame = frame
    tr._last_ts = ts
    tr._food_hint = set(state.food)
    return tr


# --------------------------------------------------------------------------- C1 frozen display

class FrozenDisplay(unittest.TestCase):
    SNAKE = [(6, 6), (5, 6), (4, 6)]

    def frame(self, u):
        return render((u, 6.0), D.RIGHT, [(u - 1, 6.0), (u - 2, 6.0)], food=[(15, 3)])

    def test_identical_image_is_marked(self):
        tr = IQOSFlowTracker()
        a = self.frame(6.0)
        o1 = tr.observe(a, timestamp=1.0)
        self.assertEqual(o1.reason, "ok")
        self.assertFalse(o1.state.display_frozen)
        o2 = tr.observe(a.copy(), timestamp=1.06)
        self.assertTrue(o2.state.display_frozen)
        self.assertAlmostEqual(o2.state.frozen_s, 0.06, places=6)
        self.assertEqual(o2.state.snake, o1.state.snake)
        self.assertEqual(o2.state.timestamp, 1.06)
        o3 = tr.observe(a.copy(), timestamp=1.12)
        self.assertAlmostEqual(o3.state.frozen_s, 0.12, places=6)
        o4 = tr.observe(self.frame(6.3), timestamp=1.18)          # the image moves again
        self.assertFalse(o4.state.display_frozen)
        self.assertEqual(o4.state.frozen_s, 0.0)
        with switch("FROZEN_V18", False):
            tr = IQOSFlowTracker()
            tr.observe(a, timestamp=1.0)
            self.assertFalse(tr.observe(a.copy(), timestamp=1.06).state.display_frozen)

    def test_repeated_image_keeps_the_frame_counter(self):
        # a repeated image is not a new frame: the jump budget after a freeze is the one of the last real frame
        tr = tracker_at(gs(self.SNAKE, D.RIGHT), ts=1.0)
        a = self.frame(6.0)
        tr.observe(a, timestamp=1.0)
        n = tr._frame
        for k in range(5):
            self.assertTrue(tr.observe(a.copy(), timestamp=1.06 + 0.06 * k).state.display_frozen)
        self.assertEqual(tr._frame, n)
        self.assertEqual(tr.frozen_frames, 5)

    def test_cost_under_a_millisecond(self):
        tr = IQOSFlowTracker()
        a = np.random.default_rng(1).integers(0, 255, (612, 920, 3), dtype=np.uint8)
        tr._fz_obs = iqos_flow.Observation(gs(self.SNAKE), "ok", None)
        tr._fz_key = None
        tr._frozen(a, 0.0)
        n = 200
        t0 = time.perf_counter()
        for i in range(n):
            tr._frozen(a, 0.01 * i)            # identical: compare + repeat
        same = (time.perf_counter() - t0) / n
        b = a.copy()
        t0 = time.perf_counter()
        for i in range(n):
            b[0, 0, 0] = i % 256
            tr._frozen(b, 0.01 * i)            # changed: compare + copy
        changed = (time.perf_counter() - t0) / n
        self.assertLess(max(same, changed), 0.001, (same, changed))


# --------------------------------------------------------------------------- C2 catch-up jump

class CatchUpJump161755(unittest.TestCase):
    """Live 161755 121.828: the display froze at (1,12) heading down; the server turned right at (1,13). The first
    frame after the freeze drew the head at (2,13)+0.45 heading right and the body cell-centred down column 1. The
    fresh chain broke (head 1.45 cells from the neck ring), and the continuity rebuild went straight through (2,12)
    (the false turn_seen heading 'r' of the frame before), so (1,13) became an obstacle and the bot sent 'l'."""

    BODY = [(1, 13), (1, 12), (1, 11), (1, 10), (1, 9), (1, 8), (1, 7), (2, 7), (3, 7), (4, 7), (4, 6)]
    LAST = [(1, 12), (1, 11), (1, 10), (1, 9), (1, 8), (1, 7), (2, 7), (3, 7), (4, 7), (4, 6), (4, 5)]

    def frame(self):
        return render((2.45, 13.0), D.RIGHT, [(float(u), float(v)) for u, v in self.BODY], ring_dir=D.RIGHT)

    def observe(self):
        last = gs(self.LAST, D.RIGHT, turn_seen=True)              # the recorded state at 121.768
        tr = tracker_at(last, ts=1.0)
        return tr.observe(self.frame(), timestamp=1.06)

    def test_rebuilt_through_the_ringed_cell(self):
        obs = self.observe()
        self.assertIsNotNone(obs.state, obs.reason)
        self.assertEqual(obs.state.snake[:3], ((2, 13), (1, 13), (1, 12)))
        self.assertEqual(obs.state.direction, D.RIGHT)
        self.assertNotIn((1, 13), obs.state.obstacles)
        self.assertTrue(obs.state.jumped)

    def test_switch_off_reproduces_the_live_bug(self):
        with switch("JUMP_V18", False):
            obs = self.observe()
        self.assertEqual(obs.state.snake[:3], ((2, 13), (2, 12), (1, 12)))
        self.assertFalse(obs.state.jumped)

    def test_static_ring_filter_skipped_after_a_jump(self):
        # head mid-tween, body drawn cell-centred right behind it: the fresh parse needs every ring
        head = (8.35, 5.0)
        body = [(7.2, 5.0), (6.0, 5.0), (5.0, 5.0), (4.0, 5.0)]
        frame = render(head, D.RIGHT, body)
        det = recognize(frame, IQOSFlowConfig(), prev_head=(5, 5))
        self.assertEqual(len(det.snake), 5)
        det = recognize(frame, IQOSFlowConfig(), prev_head=(7, 5))  # no jump: static rings stay out
        self.assertEqual(len(det.snake), 2)
        with switch("JUMP_V18", False):
            det = recognize(frame, IQOSFlowConfig(), prev_head=(5, 5))
            self.assertEqual(len(det.snake), 2)

    def test_heading_from_the_triangle_after_a_jump(self):
        cfg = IQOSFlowConfig()
        # the triangle says right, the sprite sits 0.25 cell off the line: after a jump the triangle wins over
        # the sideways offset (turn_seen)
        frame = render((9.0, 4.75), D.RIGHT, [(8.0, 5.0), (7.0, 5.0), (6.0, 5.0)])
        det = recognize(frame, cfg, prev_head=(6, 5))
        self.assertIs(det.direction, D.RIGHT)
        self.assertFalse(det.turn_seen)
        det = recognize(frame, cfg, prev_head=(8, 5))
        self.assertIs(det.direction, D.UP)
        self.assertTrue(det.turn_seen)
        with switch("JUMP_V18", False):
            self.assertIs(recognize(frame, cfg, prev_head=(6, 5)).direction, D.UP)


# --------------------------------------------------------------------------- D1 full-grid check

class FullGrid(unittest.TestCase):
    def board(self, cover_left=0.0, cut_left=0):
        img = render((10.0, 6.0), D.RIGHT, [(9.0, 6.0), (8.0, 6.0)], food=[(15, 3)])
        if cover_left:
            img[3:603, :3 + int(round(cover_left * PX))] = (60, 75, 86)
        if cut_left:
            img = img[:, cut_left:]
        return img

    def test_cut_side_and_columns_reported(self):
        cfg = IQOSFlowConfig()
        roi, cut = iqos_flow.locate_board_cut(self.board(), cfg)
        self.assertEqual(cut, "")
        roi, cut = iqos_flow.locate_board_cut(self.board(cut_left=3 + 19), cfg)   # 151141: x0 at -19 px
        self.assertIn("L", cut.split(","))
        self.assertIn("cols", cut.split(","))
        with switch("GRID_CHECK_V18", False):
            self.assertEqual(iqos_flow.locate_board_cut(self.board(cut_left=3 + 19), cfg)[1], "L")

    def test_tracker_counts_cut_frames_and_asks_to_relocate(self):
        tr = IQOSFlowTracker()
        img = self.board(cut_left=22)
        for i in range(iqos_flow.CUT_RELOCATE_FRAMES):
            img2 = img.copy()
            img2[0, 0, 0] = i              # distinct frames (no freeze)
            tr.observe(img2, timestamp=1.0 + 0.06 * i)
            if i < iqos_flow.CUT_RELOCATE_FRAMES - 1:
                self.assertFalse(tr.cut_relocate_due(1.0 + 0.06 * i))
        self.assertTrue(tr.cut_relocate_due(2.0))
        self.assertFalse(tr.cut_relocate_due(2.0))         # counter restarts, back-off
        tr.observe(self.board(), timestamp=3.0)
        self.assertEqual(tr.cut_frames, 0)
        with switch("GRID_CHECK_V18", False):
            tr.cut_frames = 99
            self.assertFalse(tr.cut_relocate_due(100.0))

    def _page(self, cover=None):
        page = np.zeros((1000, 1400, 3), np.uint8) + np.array((60, 75, 86), np.uint8)
        b = render((10.0, 6.0), D.RIGHT, [(9.0, 6.0), (8.0, 6.0)])[:, :, :]
        b = b.copy()
        b[(b == (62, 61, 75)).all(-1)] = (60, 75, 86)
        page[200:808, 300:1212] = b
        x, y = 300 + 3, 200 + 3
        if cover == "col0":
            page[y:y + 600, x:x + int(round(PX))] = (61, 62, 66)          # a bar column
        if cover == "cut":
            page[:, :x + int(PX * 0.44)] = (60, 75, 86)
        return page

    def test_detect_flow_board_extends_a_covered_column(self):
        full = geometry.detect_flow_board(self._page())
        self.assertIsNotNone(full)
        self.assertEqual(geometry.detect_flow_board(self._page("col0")), full)
        self.assertIsNone(geometry.detect_flow_board(self._page("cut")))
        with switch("FULL_GRID_V18", False, geometry):
            self.assertNotEqual(geometry.detect_flow_board(self._page("col0")), full)
            self.assertIsNotNone(geometry.detect_flow_board(self._page("cut")))

    def test_club_preview_kept(self):
        # IQOS CLUB app preview: 21x17, gray 694x568 at 2x (aspect 1.22), thin bright border
        page = np.zeros((900, 1100, 3), np.uint8) + np.array((60, 75, 86), np.uint8)
        x, y, w, h = 200, 150, 694, 568
        page[y - 4:y + h + 4, x - 4:x + w + 4] = (101, 206, 190)
        page[y:y + h, x:x + w] = BG
        self.assertEqual(geometry.detect_flow_board(page), (x - 3, y - 3, w + 6, h + 6))

    def test_aspect_band(self):
        page = self._page()
        squeezed = np.ascontiguousarray(page[:, ::1][:, :])
        # a 1.40 board (between the CLUB 1.22 and Chrome 1.506 bands) is no board
        import cv2
        x0, y0, w, h = 300, 200, 912, 608
        crop = cv2.resize(page[y0:y0 + h, x0:x0 + w], (int(h * 1.40), h), interpolation=cv2.INTER_NEAREST)
        squeezed[:, :] = (60, 75, 86)
        squeezed[y0:y0 + h, x0:x0 + crop.shape[1]] = crop
        self.assertIsNone(geometry.detect_flow_board(squeezed))
        with switch("FULL_GRID_V18", False, geometry):
            self.assertIsNotNone(geometry.detect_flow_board(squeezed))


# --------------------------------------------------------------------------- D2 length drops

def det_for(head, rings, snake=None, food=(), head_angle=None, items=()):
    h = Sprite("head", 0, 0, float(head[0]), float(head[1]), 1, angle=head_angle,
               strength=0.2 if head_angle is not None else 0.0)
    rs = tuple(Sprite("ring", 0, 0, float(c[0]), float(c[1]), 1, angle=30.0, strength=0.1) for c in rings)
    return FlowDetection((0, 0, 1, 1), (1.0, 1.0), h, rs, (), snake=tuple(snake or ()), food=tuple(food),
                         direction=D.DOWN, head_direction=D.DOWN, items=tuple(items))


@contextmanager
def fake_recognize(dets):
    """iqos_flow.recognize returns the given detections in turn (a FlowError instance is raised)."""
    it = iter(dets)

    def fake(*_a, **_k):
        d = next(it)
        if isinstance(d, FlowError):
            raise d
        return d
    old = iqos_flow.recognize
    iqos_flow.recognize = fake
    try:
        yield
    finally:
        iqos_flow.recognize = old


def frames(n):
    return [np.full((4, 4, 3), i, np.uint8) for i in range(n)]


class LengthDrop(unittest.TestCase):
    """154909 46.96 s: a length-19 snake read as 4 for two frames was confirmed (ok:recovered); body rings then
    became food targets."""

    LONG = [(10, 2), (10, 1), (9, 1), (8, 1), (7, 1), (6, 1), (5, 1), (4, 1), (3, 1), (2, 1)]

    def run_drop(self, n_frames=3, expect_shrink=False, partial_rings=False):
        last = gs(self.LONG, D.DOWN)
        tr = tracker_at(last)
        if expect_shrink:
            tr.expect_shrink_until = 10.0
        new_head = (10, 3)
        body = [new_head] + self.LONG[:-1]
        rings = body[1:] if not partial_rings else body[1:6]
        short = body[:4]
        dets = [det_for(new_head, rings, snake=short)]
        for k in range(1, n_frames):
            dets.append(det_for(new_head, rings, snake=short))
        out = []
        with fake_recognize(dets):
            for i, f in enumerate(frames(n_frames)):
                out.append(tr.observe(f, timestamp=1.06 + 0.06 * i))
        return out

    def test_drop_rebuilt_from_the_previous_snake(self):
        # half the body rings visible: v17's 0.8 cover fails, the relaxed 0.5 cover keeps the snake
        out = self.run_drop(partial_rings=True)
        for o in out:
            self.assertEqual(o.reason, "ok:continuity")
            self.assertEqual(len(o.state.snake), len(self.LONG))
        with switch("DROP_GUARD_V18", False):
            out = self.run_drop(partial_rings=True)
        self.assertEqual([o.reason for o in out][:2], ["length_drop", "ok:recovered"])
        self.assertEqual(len(out[1].state.snake), 4)

    def test_scissors_drop_accepted(self):
        out = self.run_drop(expect_shrink=True, partial_rings=True)
        self.assertEqual(out[1].reason, "ok:recovered")
        self.assertEqual(len(out[1].state.snake), 4)

    def test_scissors_pickup_seen_by_the_tracker(self):
        tr = IQOSFlowTracker()
        d1 = det_for((5, 5), [], snake=[(5, 5)], items=[((6, 5), "shrink")])
        d2 = det_for((6, 5), [], snake=[(6, 5)])
        with fake_recognize([d1, d2]):
            tr.observe(frames(2)[0], timestamp=1.0)
            self.assertFalse(tr._shrink_expected(1.06))
            tr.observe(frames(2)[1], timestamp=1.06)
        self.assertTrue(tr._shrink_expected(1.5))

    def test_unexplained_drop_needs_more_frames(self):
        # no rebuild possible (no rings): the drop needs DROP_CONFIRM frames instead of 2
        last = gs(self.LONG, D.DOWN)
        tr = tracker_at(last)
        short = [(10, 3), (10, 2), (10, 1), (9, 1)]
        n = iqos_flow.DROP_CONFIRM
        with fake_recognize([det_for((10, 3), short[1:], snake=short) for _ in range(n)]):
            reasons = [tr.observe(f, timestamp=1.06 + 0.06 * i).reason for i, f in enumerate(frames(n))]
        self.assertEqual(reasons, ["length_drop"] * (n - 1) + ["ok:recovered"])

    def test_body_rings_not_food_after_a_drop(self):
        last = gs(self.LONG, D.DOWN)
        tr = tracker_at(last)
        tr.expect_shrink_until = 10.0
        short = [(10, 3), (10, 2), (10, 1), (9, 1)]
        d = [det_for((10, 3), short[1:], snake=short, food=[(5, 1)]) for _ in range(2)]
        d.append(det_for((10, 4), short[:3], snake=[(10, 4)] + short[:3], food=[(5, 1)]))
        with fake_recognize(d):
            out = [tr.observe(f, timestamp=1.06 + 0.06 * i) for i, f in enumerate(frames(3))]
        self.assertEqual(out[1].reason, "ok:recovered")
        self.assertNotIn((5, 1), out[1].state.food)
        self.assertIn((5, 1), out[1].state.obstacles)
        self.assertNotIn((5, 1), out[2].state.food)
        with switch("DROP_GUARD_V18", False):
            tr = tracker_at(last)
            d = [det_for((10, 3), short[1:], snake=short, food=[(5, 1)]) for _ in range(2)]
            with fake_recognize(d):
                out = [tr.observe(f, timestamp=1.06 + 0.06 * i) for i, f in enumerate(frames(2))]
            self.assertIn((5, 1), out[1].state.food)


# --------------------------------------------------------------------------- D3 corner turn_seen

class CornerTurnSeen(unittest.TestCase):
    """After a corner (old heading down, now right) the sprite sits 0.2-0.47 cell toward up (= -old)."""

    def test_threshold(self):
        cell = (5, 5)
        # offset 0.25 toward up, neck is a corner: no mark
        self.assertEqual(turn_from_offset(D.RIGHT, 5.0, 4.75, cell, D.DOWN), (D.RIGHT, False))
        self.assertEqual(turn_from_offset(D.RIGHT, 5.0, 4.65, cell, D.DOWN), (D.UP, True))
        # the other side, or a straight neck, keeps 0.20
        self.assertEqual(turn_from_offset(D.RIGHT, 5.0, 5.25, cell, D.DOWN), (D.DOWN, True))
        self.assertEqual(turn_from_offset(D.RIGHT, 5.0, 4.75, cell, D.RIGHT), (D.UP, True))
        with switch("TURN_CORNER_V18", False):
            self.assertEqual(turn_from_offset(D.RIGHT, 5.0, 4.75, cell, D.DOWN), (D.UP, True))

    def test_assemble_passes_the_corner(self):
        frame = render((6.0, 4.75), D.RIGHT, [(5.0, 5.0), (5.0, 4.0), (5.0, 3.0)])
        det = recognize(frame, IQOSFlowConfig())
        self.assertEqual(det.snake[:2], ((6, 5), (5, 5)))
        self.assertFalse(det.turn_seen)
        with switch("TURN_CORNER_V18", False):
            self.assertTrue(recognize(frame, IQOSFlowConfig()).turn_seen)


# --------------------------------------------------------------------------- D4 phantom tail

class PhantomTail(unittest.TestCase):
    LAST = [(10, 6), (9, 6), (8, 6), (7, 6), (7, 7), (7, 8)]

    def test_rebuild_drops_a_ringless_tail(self):
        last = gs(self.LAST, D.RIGHT)
        cfg = IQOSFlowConfig()
        # head moved to (11,6); rings on (10,6)..(7,7) but none on the tail (7,8)
        det = det_for((11, 6), [(10, 6), (9, 6), (8, 6), (7, 6), (7, 7)])
        last7 = gs(self.LAST + [(7, 9)], D.RIGHT)
        snake = rebuild_snake(det, last7, cfg)[0]
        self.assertEqual(snake[-1], (7, 7))
        with switch("TAIL_TIP_V18", False):
            self.assertEqual(rebuild_snake(det, last7, cfg)[0][-1], (7, 8))

    def test_fresh_read_one_shorter_accepted(self):
        last = gs(self.LAST, D.RIGHT)
        tr = tracker_at(last)
        new = [(11, 6), (10, 6), (9, 6), (8, 6), (7, 6)]
        with fake_recognize([det_for((11, 6), new[1:], snake=new)]):
            o = tr.observe(frames(1)[0], timestamp=1.06)
        self.assertEqual(o.reason, "ok")
        self.assertEqual(o.state.snake, tuple(new))
        with switch("TAIL_TIP_V18", False):
            tr = tracker_at(last)
            with fake_recognize([det_for((11, 6), new[1:], snake=new)]):
                o = tr.observe(frames(1)[0], timestamp=1.06)
            self.assertNotEqual(o.reason, "ok")


# --------------------------------------------------------------------------- D5 neck food, kind hysteresis

class NeckFood(unittest.TestCase):
    """151829: length 2 at a level start, food at (3,8) beside the head taken for the neck."""

    def det(self, head_dir):
        d = det_for((3, 9), [(3, 8)], snake=[(3, 9), (3, 8)])
        from dataclasses import replace
        return replace(d, direction=D.DOWN, head_direction=head_dir)

    def observe(self, head_dir):
        last = gs([(4, 9)], D.LEFT, food=[(3, 8)])
        tr = tracker_at(last)
        with fake_recognize([self.det(head_dir)]):
            return tr.observe(frames(1)[0], timestamp=1.06)

    def test_food_beside_a_length_one_head(self):
        for hd in (D.LEFT, None):          # triangle across the neck, or no triangle reading
            o = self.observe(hd)
            self.assertEqual(o.state.snake, ((3, 9),))
            self.assertIs(o.state.direction, D.LEFT)
            self.assertIn((3, 8), o.state.food)
        o = self.observe(D.DOWN)           # the triangle agrees with the neck: a real length-2 snake
        self.assertEqual(len(o.state.snake), 2)
        with switch("NECK_FOOD_V18", False):
            self.assertEqual(len(self.observe(D.LEFT).state.snake), 2)


class KindHysteresis(unittest.TestCase):
    def run_kinds(self, kinds):
        tr = IQOSFlowTracker()
        dets = [det_for((5, 5), [], snake=[(5, 5)], items=[((9, 9), k)]) for k in kinds]
        out = []
        with fake_recognize(dets):
            for i, f in enumerate(frames(len(kinds))):
                tr.observe(f, timestamp=1.0 + 0.06 * i)
                out.append(dict(tr.last_detection.items)[(9, 9)])
        return out

    def test_flicker_is_held(self):
        self.assertEqual(self.run_kinds(["triple", "shrink", "triple", "shrink", "triple"]), ["triple"] * 5)
        h = iqos_flow.KIND_HYST                     # v18.3 FRAME_GUARDS_V18D: 5 frames at the 30 ms loop (v18.2: 3)
        self.assertEqual(self.run_kinds(["speed"] + ["freeze"] * (h + 1)), ["speed"] * h + ["freeze"] * 2)
        with switch("KIND_HYST_V18", False):
            self.assertEqual(self.run_kinds(["triple", "shrink", "triple"]), ["triple", "shrink", "triple"])


if __name__ == "__main__":
    unittest.main()
