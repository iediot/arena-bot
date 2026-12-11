"""Snake v15: the Snake page's "Începe acum" start button, on the real page.

Live screenshot (2026-12-10): OCR read "Începe acum", "IQOS Arena", "Premii zilnice garantate" and the tabs
"IQOS Maze | IQOS Flow"; the pill and the heading checks passed, and the v9 SNAKE_ART check rejected the page: the
snake gif sits under the card and the window cut it off (260 px of grey visible, 5 pill heights = 420 px wanted).
v15 takes the selected tab instead ("IQOS Flow" on its light pill). Real-page tests need the local fixtures
(tests/fixtures_local/start_pages) and Apple Vision; the synthetic ones run anywhere.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from arena_bot import restart_vision  # noqa: E402
from arena_bot.native import Rect  # noqa: E402
from arena_bot.restart import RestartAutomation  # noqa: E402
from arena_bot.restart_vision import (MacTextReader, TextBox, button_kind, detect_arena_tab,  # noqa: E402
                                      detect_game_button, find_game_button)
from test_flow_v8b import FakeReader, snake_card  # noqa: E402

PAGES = HERE / "fixtures_local" / "start_pages"
VISION = sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None


def load(name):
    img = cv2.imread(str(PAGES / name))
    return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


_READS = {}


def read_page(name):
    """(rgb, OCR boxes) of a fixture, OCR'd once per test run."""
    if name not in _READS:
        rgb = load(name)
        _READS[name] = (rgb, MacTextReader().read(rgb))
    return _READS[name]


def tab_bar(img, y, selected, x0=100, w=900, h=70, labels=("IQOS Maze", "IQOS Flow")):
    """Arena tab control: dark track, the selected half on a light cyan pill. Returns the label boxes."""
    cv2.rectangle(img, (x0, y), (x0 + w, y + h), (41, 44, 48), cv2.FILLED)
    half = w // 2
    boxes = []
    for i, label in enumerate(labels):
        hx = x0 + i * half
        if (selected == "maze" and i == 0) or (selected == "flow" and i == 1):
            cv2.rectangle(img, (hx + 6, y + 6), (hx + half - 6, y + h - 6), (190, 239, 240), cv2.FILLED)
        tw, th = 170, 32
        boxes.append(TextBox(label, (hx + half / 2 - tw / 2, y + h / 2 - th / 2, tw, th), 0.5))
    return boxes


def card_with_tabs(selected, *, art=False, label_conf=0.95, label="Începe acum"):
    img, boxes, pill = snake_card(art=art, label=label)
    boxes = [TextBox(b.text, b.rect, label_conf) if b.text == label else b for b in boxes]
    boxes += tab_bar(img, 120, selected)
    return img, boxes, pill


def restore():
    restart_vision.SNAKE_TAB = True
    restart_vision.SNAKE_ART = True
    restart_vision.SNAKE_START = True


class ArenaTabTests(unittest.TestCase):
    def test_selected_tab(self):
        for sel in ("maze", "flow"):
            img = np.full((400, 1200, 3), (30, 34, 38), np.uint8)
            boxes = tab_bar(img, 100, sel)
            self.assertEqual(detect_arena_tab(img, boxes), sel)

    def test_no_selection_or_one_tab_or_not_side_by_side(self):
        img = np.full((400, 1200, 3), (30, 34, 38), np.uint8)
        boxes = tab_bar(img, 100, None)
        self.assertIsNone(detect_arena_tab(img, boxes))                  # both dark
        img2 = np.full((400, 1200, 3), (30, 34, 38), np.uint8)
        boxes2 = tab_bar(img2, 100, "flow")
        self.assertIsNone(detect_arena_tab(img2, boxes2[1:]))             # one tab only
        moved = [boxes2[0], TextBox(boxes2[1].text, (boxes2[1].rect[0], 300, 170, 32), 0.5)]
        self.assertIsNone(detect_arena_tab(img2, moved))                  # not on one line

    def test_ocr_variants_of_tab_text(self):
        img = np.full((400, 1200, 3), (30, 34, 38), np.uint8)
        boxes = tab_bar(img, 100, "flow", labels=("lQOS Maze", "IQOS FLOW"))
        self.assertEqual(detect_arena_tab(img, boxes), "flow")


class SnakeTabGateTests(unittest.TestCase):
    tearDown = staticmethod(restore)

    def test_flow_tab_replaces_the_art(self):
        img, boxes, pill = card_with_tabs("flow")
        b = find_game_button(img, reader=FakeReader(boxes), game="flow")
        self.assertIsNotNone(b, detect_game_button(img, reader=FakeReader(boxes), game="flow"))
        self.assertEqual(button_kind(b), "start")
        for g, w in zip(b.rect, pill):
            self.assertLessEqual(abs(g - w), 3)

    def test_kill_switch_restores_v9(self):
        img, boxes, _ = card_with_tabs("flow")
        restart_vision.SNAKE_TAB = False
        det = detect_game_button(img, reader=FakeReader(boxes), game="flow")
        self.assertIsNone(det.button)
        self.assertIn("no_snake_art", det.reason)

    def test_maze_tab_rejects_the_card_in_snake_mode(self):
        img, boxes, _ = card_with_tabs("maze", art=True)
        det = detect_game_button(img, reader=FakeReader(boxes), game="flow")
        self.assertIsNone(det.button)
        self.assertIn("maze_tab", det.reason)

    def test_no_tabs_falls_back_to_the_art(self):
        img, boxes, _ = snake_card(art=True)
        self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))
        img, boxes, _ = snake_card(art=False)
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))

    def test_low_confidence_label_needs_the_flow_tab(self):
        img, boxes, _ = card_with_tabs("flow", label_conf=0.3)
        self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))
        restart_vision.SNAKE_TAB = False
        restart_vision.SNAKE_ART = False
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), game="flow"))

    def test_label_ocr_variants(self):
        for label in ("Incepe acum", "lncepe acum", "ÎNCEPE ACUM", "incepe  acum"):
            img, boxes, _ = card_with_tabs("flow", label=label)
            self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes), game="flow"), label)

    def test_maze_mode_unchanged(self):
        img, boxes, _ = card_with_tabs("flow")
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes), game="maze"))
        self.assertIsNone(find_game_button(img, reader=FakeReader(boxes)))
        img, boxes, _ = snake_card(art=False, heading=("Explorează IQOS Maze",))
        boxes += tab_bar(img, 120, "maze")
        for flag in (True, False):
            restart_vision.SNAKE_TAB = flag
            self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes), game="maze"))
            self.assertIsNotNone(find_game_button(img, reader=FakeReader(boxes)))


class PageIO:
    """A single display showing ``page`` (pixels at ``scale`` per point); captures crop it. Never clicks for real."""

    def __init__(self, page, scale, front=True):
        self.page, self.scale, self.front = page, scale, front
        self.clicks = []
        self.captures = []

    def displays(self):
        h, w = self.page.shape[:2]
        return [Rect(0, 0, w / self.scale, h / self.scale)]

    def capture(self, bounds, native=False):
        x, y, w, h = (int(round(v * self.scale)) for v in bounds)
        self.captures.append(tuple(bounds))
        return np.ascontiguousarray(self.page[y:y + h, x:x + w])

    def frontmost(self):
        return self.front

    def emergency_pressed(self):
        return False

    def release_all(self):
        pass

    def click(self, x, y):
        self.clicks.append((x, y))
        return True


class CachedReader:
    """Apple Vision on each captured frame (quick-scan crops and full-window scans alike), cached per frame."""
    cache = {}

    def read(self, rgb):
        key = (rgb.shape, hash(rgb.tobytes()))
        if key not in self.cache:
            self.cache[key] = MacTextReader().read(rgb)
        return self.cache[key]


def bot():
    return NS(state=None, recovering=True, invalidate_view=Mock(), new_round=Mock(), request_fresh_plan=Mock())


@unittest.skipUnless(VISION, "Apple Vision not available")
class RealSnakeStartPageTests(unittest.TestCase):
    """tests/fixtures_local/start_pages/snake_start_2x.png: a Chrome window on the Snake start page."""

    def setUp(self):
        if load("snake_start_2x.png") is None:
            self.skipTest("local fixture missing")
        self.rgb, self.boxes = read_page("snake_start_2x.png")

    tearDown = staticmethod(restore)

    def test_root_cause_snake_art_rejects_the_real_page(self):
        restart_vision.SNAKE_TAB = False
        det = detect_game_button(self.rgb, reader=FakeReader(self.boxes), game="flow")
        self.assertIsNone(det.button)
        self.assertIn("no_snake_art", det.reason)

    def test_real_page_found_with_the_flow_tab(self):
        self.assertEqual(detect_arena_tab(self.rgb, self.boxes), "flow")
        det = detect_game_button(self.rgb, reader=FakeReader(self.boxes), game="flow")
        self.assertIsNotNone(det.button, det)
        self.assertEqual(button_kind(det.button), "start")
        cx, cy = det.button.center                        # the white pill under the card (~(703, 1236) px)
        self.assertAlmostEqual(cx, 703, delta=12)
        self.assertAlmostEqual(cy, 1236, delta=12)
        self.assertIsNone(find_game_button(self.rgb, reader=FakeReader(self.boxes), game="maze"))

    def run_bot(self, game, front=True, times=(0.0, 0.6, 1.2, 1.8, 2.4)):
        io = PageIO(self.rgb, 2, front)
        a = RestartAutomation(reader=CachedReader(), poll_seconds=.5, game=game)
        roi = (124, 300, 455, 303)                        # last Snake board (points), as profile.roi holds it
        return io, [a.tick(io, bot(), roi, now=t) for t in times]

    def test_bot_clicks_once_like_maze(self):
        io, out = self.run_bot("flow")
        self.assertEqual(len(io.clicks), 1, [u.message for u in out])
        self.assertTrue(any("Start clicked" in u.message for u in out))
        x, y = io.clicks[0]
        self.assertAlmostEqual(x, 703 / 2, delta=6)
        self.assertAlmostEqual(y, 1236 / 2, delta=6)

    def test_no_click_when_not_in_front_or_in_maze_mode(self):
        io, _ = self.run_bot("flow", front=False)
        self.assertEqual(io.clicks, [])
        io, _ = self.run_bot("maze")
        self.assertEqual(io.clicks, [])


@unittest.skipUnless(VISION, "Apple Vision not available")
class RealMazeStartPageTests(unittest.TestCase):
    def setUp(self):
        if load("maze_start_1x.png") is None:
            self.skipTest("local fixture missing")
        self.rgb, self.boxes = read_page("maze_start_1x.png")

    tearDown = staticmethod(restore)

    def test_maze_start_unchanged_and_not_taken_by_snake_mode(self):
        self.assertEqual(detect_arena_tab(self.rgb, self.boxes), "maze")
        for flag in (True, False):
            restart_vision.SNAKE_TAB = flag
            b = find_game_button(self.rgb, reader=FakeReader(self.boxes), game="maze")
            self.assertIsNotNone(b)
            self.assertEqual(button_kind(b), "start")
        restart_vision.SNAKE_TAB = True
        det = detect_game_button(self.rgb, reader=FakeReader(self.boxes), game="flow")
        self.assertIsNone(det.button)
        self.assertIn("maze_tab", det.reason)


if __name__ == "__main__":
    unittest.main()
