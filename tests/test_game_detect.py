"""v15 Auto mode: which game is open (game_detect) and when the worker asks to switch (AutoGame).

Real-page tests use tests/fixtures_local/start_pages (Chrome window crops: both start pages, a Maze round, a
Snake round) and skip without them or without Apple Vision. No Qt is imported.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from arena_bot import appinfo, game_detect  # noqa: E402
from arena_bot.game_detect import AutoGame, board_game, detect_game, look_window, text_game  # noqa: E402
from arena_bot.restart_vision import TextBox  # noqa: E402
from test_flow_v15_start import PageIO, load, read_page, tab_bar  # noqa: E402

VISION = sys.platform == "darwin" and importlib.util.find_spec("Vision") is not None


def tb(text, conf=1.0, y=10):
    return TextBox(text, (10, y, 300, 30), conf)


class TextEvidenceTests(unittest.TestCase):
    def test_game_specific_lines(self):
        self.assertEqual(text_game([tb("Explorează IQOS Maze")]), "maze")
        self.assertEqual(text_game([tb("Ai rămas fără încercări...")]), "maze")
        self.assertEqual(text_game([tb("Deși ai obținut un scor bun, nu ai completat nivelul.")]), "flow")
        self.assertEqual(text_game([tb("Ai finalizat nivelul 30, ultimul nivel")]), "flow")

    def test_shared_or_contradictory_text_is_no_evidence(self):
        for lines in (["IQOS Arena", "Premii zilnice garantate", "Începe acum"], ["IQOS Maze", "IQOS Flow"],
                      ["Explorează IQOS Maze", "nu ai completat nivelul"], []):
            self.assertIsNone(text_game([tb(t, y=40 * i) for i, t in enumerate(lines)]), lines)
        self.assertIsNone(text_game([tb("Explorează IQOS Maze", conf=0.1)]))

    def test_tab_wins_over_text_and_board(self):
        img = np.full((400, 1200, 3), (30, 34, 38), np.uint8)
        boxes = tab_bar(img, 100, "flow") + [tb("Ai rămas fără încercări", y=300)]
        self.assertEqual(detect_game(img, boxes), "flow")

    def test_blank_screen_is_no_evidence(self):
        img = np.full((600, 900, 3), (30, 34, 38), np.uint8)
        self.assertIsNone(board_game(img))
        self.assertIsNone(detect_game(img, []))
        self.assertIsNone(detect_game(img, None))


class AutoGameTests(unittest.TestCase):
    def setUp(self):
        game_detect.AUTO_SWITCH = True

    tearDown = setUp

    def run_seq(self, auto, seq, start=0.0, step=0.5, board=False):
        it = iter(seq)
        out = []
        t = start
        for _ in range(len(seq) * 10):
            r = auto.tick(t, board, lambda: next(it, None))
            if r:
                out.append((round(t, 2), r))
            t += step
        return out

    def test_switch_after_two_agreeing_looks_and_idle_time(self):
        a = AutoGame("maze")
        t, got = 0.0, None
        while got is None and t < 20:
            got = a.tick(t, False, lambda: "flow")
            t += 0.25
        self.assertEqual(got, "flow")
        self.assertGreaterEqual(t - 0.25, a.idle_s + a.interval)       # first look after idle_s, then interval
        self.assertEqual(a.looks, 2)

    def test_never_looks_while_a_round_is_played(self):
        a = AutoGame("flow")
        calls = []
        for i in range(40):
            self.assertIsNone(a.tick(i * 0.5, True, lambda: calls.append(1) or "maze"))
        self.assertEqual(calls, [])

    def test_board_back_resets_the_streak(self):
        a = AutoGame("maze", idle_s=1.5)
        self.assertIsNone(a.tick(0.0, False, lambda: "flow"))
        self.assertIsNone(a.tick(2.0, False, lambda: "flow"))           # first look: streak 1
        self.assertIsNone(a.tick(2.1, True, lambda: "flow"))            # round resumed
        self.assertIsNone(a.tick(2.2, False, lambda: "flow"))
        self.assertIsNone(a.tick(4.0, False, lambda: "flow"))           # idle again: streak restarts at 1
        self.assertEqual(a.tick(5.6, False, lambda: "flow"), "flow")

    def test_current_game_seen_resets_and_none_keeps(self):
        a = AutoGame("maze")
        self.assertEqual(self.run_seq(a, ["flow", "maze", "flow", None, None]), [])
        a = AutoGame("maze")
        self.assertEqual([r for _, r in self.run_seq(a, ["flow", None, "flow"])], ["flow"])

    def test_kill_switches(self):
        game_detect.AUTO_SWITCH = False
        self.assertEqual(self.run_seq(AutoGame("maze"), ["flow"] * 4), [])
        game_detect.AUTO_SWITCH = True
        self.assertEqual(self.run_seq(AutoGame("maze", enabled=False), ["flow"] * 4), [])

    def test_unknown_game_rejected(self):
        with self.assertRaises(ValueError):
            AutoGame("sort")


class SettingsTests(unittest.TestCase):
    def test_auto_is_default_and_remembered(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "settings.json"
            self.assertTrue(appinfo.remembered_auto(p))
            self.assertTrue(appinfo.remember_auto(False, p))
            self.assertFalse(appinfo.remembered_auto(p))
            appinfo.remember_game("flow", p)
            self.assertEqual(json.loads(p.read_text()), {"auto": False, "game": "flow"})
            p.write_text(json.dumps({"auto": "yes"}))
            self.assertTrue(appinfo.remembered_auto(p))


@unittest.skipUnless(VISION, "Apple Vision not available")
class RealPagesTests(unittest.TestCase):
    CASES = {"snake_start_2x.png": "flow", "snake_ingame_2x.png": "flow",
             "maze_start_1x.png": "maze", "maze_ingame_1x.png": "maze"}

    def test_each_real_page(self):
        for name, want in self.CASES.items():
            if load(name) is None:
                self.skipTest("local fixture missing")
            rgb, boxes = read_page(name)
            with self.subTest(name):
                self.assertEqual(detect_game(rgb, boxes), want)

    def test_boards_alone(self):
        for name, want in (("snake_ingame_2x.png", "flow"), ("maze_ingame_1x.png", "maze"),
                           ("snake_start_2x.png", None), ("maze_start_1x.png", None)):
            rgb = load(name)
            if rgb is None:
                self.skipTest("local fixture missing")
            with self.subTest(name):
                self.assertEqual(board_game(rgb), want)

    def test_look_window_reads_the_capture(self):
        rgb = load("snake_start_2x.png")
        if rgb is None:
            self.skipTest("local fixture missing")
        from arena_bot.restart_vision import MacTextReader
        io = PageIO(rgb, 2)
        h, w = rgb.shape[:2]
        self.assertEqual(look_window(io, (0, 0, w / 2, h / 2), MacTextReader()), "flow")
        self.assertIsNone(look_window(io, None, MacTextReader()))
        self.assertEqual(io.clicks, [])

    def test_look_window_never_raises(self):
        class Broken:
            def capture(self, *a, **k):
                raise ValueError("off-screen")
        self.assertIsNone(look_window(Broken(), (0, 0, 10, 10), None))


if __name__ == "__main__":
    unittest.main()
