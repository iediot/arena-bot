"""v19.12:

* END_MEAL_TIGHT_V1912 (flow_simple): the level-end meal guard window is the walk from the food to the farthest cell
  of the board (where the card a meal draws may spawn) plus END_MEAL_TIGHT_MARGIN_S, capped at the v19.6 8 s; the
  controller (and Script mode) drop the level clock once the round's 10 triples are spent.
* RESTART_STICKY_KEEP_V1912 (Controller): a round once kept by the restart gate is never abandoned later in the same
  game (the verdict latch is per Controller; a recovery builds a new one); a fresh game on the same planner clears it.

No Qt, no screen, no keyboard or mouse, no network."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo  # noqa: E402
from arena_bot import flow_simple as fs  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.direct.flow_bot import DirectFlowController  # noqa: E402

BODY = [(5, 5), (4, 5), (3, 5), (2, 5)]       # heading r; the food (10, 5) is 5 moves ahead


def pin(test, obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    test.addCleanup(setattr, obj, name, old)


class Window(unittest.TestCase):
    def test_defaults(self):
        self.assertTrue(fs.END_MEAL_TIGHT_V1912)
        self.assertEqual(fs.END_MEAL_TIGHT_MARGIN_S, 1.5)
        self.assertEqual(fs.END_MEAL_TIGHT_MIN_TICK_S, 0.15)
        self.assertEqual(fs.end_meal_w(), 8.0)                 # the cap: v19.6's window

    def test_farthest_cells(self):
        b = fs.Board(21, 14)
        self.assertEqual(fs.farthest_cells(b, (0, 0)), 33)
        self.assertEqual(fs.farthest_cells(b, (10, 7)), 17)
        self.assertEqual(fs.farthest_cells(b, (10, 5)), 18)
        # a bar column with one gap at the bottom: the walk around it, not the Manhattan distance
        wall = fs.Board(21, 14, {(10, y) for y in range(13)})
        self.assertEqual(fs.farthest_cells(wall, (9, 0)), 13 + 13 + 11)
        # the helmet's wrap is ignored (it may end first)
        self.assertEqual(fs.farthest_cells(fs.Board(21, 14, (), True), (0, 0)), 33)

    def test_window(self):
        b = fs.Board(21, 14)
        self.assertAlmostEqual(fs.end_meal_window(b, (10, 5), 0.17), 18 * 0.17 + 1.5)
        self.assertAlmostEqual(fs.end_meal_window(b, (0, 0), 0.17), 33 * 0.17 + 1.5)
        self.assertEqual(fs.end_meal_window(b, (0, 0), 0.30), 8.0)                  # capped
        self.assertAlmostEqual(fs.end_meal_window(b, (10, 5), 0.11), 18 * 0.15 + 1.5)   # boosted: L5's tick
        memo = {}
        fs.end_meal_window(b, (10, 5), 0.17, memo)
        self.assertEqual(memo, {(10, 5): 18})

    def test_switch_off_is_the_fixed_window(self):
        pin(self, fs, "END_MEAL_TIGHT_V1912", False)
        self.assertEqual(fs.end_meal_window(fs.Board(21, 14), (10, 5), 0.17), 8.0)


class Plans(unittest.TestCase):
    def plan(self, clock, food=((10, 5),), items=None, life=None, level=2, skip=()):
        return fs.plan(21, 14, BODY, "r", food=list(food), items=items, level=level, tick_s=0.17, clock_left=clock,
                       life=life, skip_kinds=skip)

    def test_centre_food_eaten_later(self):
        # window 18 x 0.17 + 1.5 = 4.56 s; the meal is 0.85 s after now
        for clock in (9.5, 7.0, 6.0, 5.5):
            p = self.plan(clock)
            self.assertEqual(p.mode, "route", (clock, p.reason))
            self.assertEqual(p.kinds, ("food",))
        for clock in (5.2, 4.0, 2.0):
            p = self.plan(clock)
            self.assertTrue(p.reason.startswith("level end: no meal"), (clock, p.reason))

    def test_switch_off_holds_from_eight_seconds(self):
        pin(self, fs, "END_MEAL_TIGHT_V1912", False)
        for clock in (8.5, 7.0, 6.0, 5.5):
            self.assertTrue(self.plan(clock).reason.startswith("level end: no meal"), clock)

    def test_corner_food_keeps_a_longer_window(self):
        body = [(17, 13), (16, 13), (15, 13), (14, 13)]     # heading r; the food (20, 13) is 3 moves ahead
        w = fs.end_meal_window(fs.Board(21, 14), (20, 13), 0.17)
        self.assertAlmostEqual(w, 33 * 0.17 + 1.5)          # 7.11 s
        p = fs.plan(21, 14, body, "r", food=[(20, 13)], level=2, tick_s=0.17, clock_left=7.4)   # meal at 6.89 s
        self.assertTrue(p.reason.startswith("level end: no meal"), p.reason)
        p = fs.plan(21, 14, body, "r", food=[(20, 13)], level=2, tick_s=0.17, clock_left=7.8)   # meal at 7.29 s
        self.assertEqual(p.kinds, ("food",), p.reason)

    def test_item_on_the_board_still_frees_the_meal(self):
        p = self.plan(3.0, items={(3, 10): "extra10"}, life={(3, 10): 6.0}, skip={"extra10"})
        self.assertEqual(p.kinds, ("food",), p.reason)     # the skipped extra10 holds the slot: no card is drawn

    def test_level5_has_no_guard(self):
        self.assertEqual(self.plan(2.0, level=5).mode, "route")


class _RS:
    def __init__(self, t10=False, verdict=(None, None, "")):
        self._t10 = t10
        self.verdict = verdict

    def t10(self):
        return self._t10

    def restart_verdict(self, thr=None):
        return self.verdict


def ctl(rs, planner, level=2, hud=5000):
    c = Controller.__new__(Controller)
    c._v196_round = lambda: rs
    c.flow_planner = planner
    c._flow_level = lambda: level
    c.flow_hud_hint = {"score": hud}
    c._v1910_thr = lambda: 300
    return c


class T10Clock(unittest.TestCase):
    def test_no_clock_after_t10(self):
        c = ctl(_RS(t10=True), NS())
        self.assertIsNone(c._v1912_clock(5.0))
        self.assertEqual(c.flow_v1912_t10_noguard, 1)
        self.assertIsNone(c._v1912_clock(None))

    def test_clock_kept_before_t10(self):
        self.assertEqual(ctl(_RS(t10=False), NS())._v1912_clock(5.0), 5.0)

    def test_switch_off(self):
        pin(self, fs, "END_MEAL_TIGHT_V1912", False)
        self.assertEqual(ctl(_RS(t10=True), NS())._v1912_clock(5.0), 5.0)


ST = NS(snake=((10, 7), (9, 7), (8, 7), (7, 7), (6, 7), (5, 7)))


class StickyKeep(unittest.TestCase):
    KEEP = ("keep", 328, "T1 s0 328, combo done: projection 328 vs 300")
    ABANDON = ("abandon", 22, "T1 s0 11, combo open: projection 22 vs 300")

    def test_defaults(self):
        self.assertTrue(Controller.RESTART_STICKY_KEEP_V1912)
        self.assertTrue(Controller.RESTART_GATE_V1910)

    def test_kept_round_is_never_abandoned_later(self):
        rs, planner = _RS(verdict=self.KEEP), NS()
        c1 = ctl(rs, planner)
        self.assertIsNone(c1._v1910_restart(ST, 34.5, False, True))
        self.assertTrue(planner._v1912_kept)
        # a recovery builds a new Controller on the same planner; the round object was reset by a misread and its
        # "first triple" now reads s0 11
        rs.verdict = self.ABANDON
        c2 = ctl(rs, planner, level=4)
        self.assertIsNone(c2._v1910_restart(ST, 300.0, False, True))
        self.assertEqual(c2._v1910_verdict[0], "keep")
        self.assertIn("kept earlier this round", c2._v1910_verdict[2])
        self.assertEqual(c2.flow_v1912_sticky_keep, 1)

    def test_switch_off_abandons(self):
        pin(self, Controller, "RESTART_STICKY_KEEP_V1912", False)
        rs, planner = _RS(verdict=self.KEEP), NS()
        ctl(rs, planner)._v1910_restart(ST, 34.5, False, True)
        rs.verdict = self.ABANDON
        d = ctl(rs, planner)._v1910_restart(ST, 300.0, False, True)
        self.assertIsNotNone(d)
        self.assertIn("Restart gate", d.reason)

    def test_fresh_game_on_the_same_planner_clears_it(self):
        rs, planner = _RS(verdict=self.KEEP), NS()
        ctl(rs, planner)._v1910_restart(ST, 34.5, False, True)
        # a new game: level 1, a 3-cell snake, the HUD at 0 (the round object reset itself; no verdict yet)
        rs.verdict = (None, None, "")
        c = ctl(rs, planner, level=1, hud=0)
        self.assertIsNone(c._v1910_restart(NS(snake=((5, 6), (4, 6), (3, 6))), 400.0, False, True))
        self.assertFalse(planner._v1912_kept)
        self.assertEqual(c.flow_v1912_sticky_cleared, 1)
        rs.verdict = self.ABANDON
        d = ctl(rs, planner, level=1, hud=11)._v1910_restart(ST, 430.0, False, True)
        self.assertIsNotNone(d)
        self.assertIn("Restart gate", d.reason)

    def test_short_snake_mid_round_does_not_clear(self):
        # a scissors pickup leaves 3 cells, but the HUD is far above 10: the same game
        rs, planner = _RS(verdict=self.KEEP), NS()
        ctl(rs, planner, level=1)._v1910_restart(ST, 34.5, False, True)
        c = ctl(rs, planner, level=1, hud=984)
        c._v1910_restart(NS(snake=((5, 6), (4, 6), (3, 6))), 40.0, False, True)
        self.assertTrue(planner._v1912_kept)


# ------------------------------------------------------------------------------------------------- Script mode
def xy(cells):
    return [{"x": x, "y": y} for x, y in cells]


SNAKE = [(5, 7), (4, 7), (3, 7)]


class ScriptMode(unittest.TestCase):
    """DirectFlowController: the same planner window; the clock is dropped once 10 triples are eaten."""

    def setUp(self):
        self._dir = tempfile.mkdtemp()
        self._env = os.environ.get(appinfo.SETTINGS_ENV)
        os.environ[appinfo.SETTINGS_ENV] = os.path.join(self._dir, "settings.json")

    def tearDown(self):
        if self._env is None:
            os.environ.pop(appinfo.SETTINGS_ENV, None)
        else:
            os.environ[appinfo.SETTINGS_ENV] = self._env

    def round_near_the_end(self, triples):
        c = DirectFlowController(observes_outgoing=False)
        c.on_message({"type": "prepareLevel", "userId": 1, "dcsId": "x", "level": 1, "gameId": 1,
                      "gameSignature": "s"}, 1.0, outgoing=True)
        c.on_message({"event": "levelPrepared", "snake": xy(SNAKE), "food": {"x": 15, "y": 2}, "obstacles": [],
                      "levelDuration": 60000}, 1.0)
        c.on_message({"event": "levelStarted"}, 1.01)
        c.on_message({"event": "foodEaten", "snake": xy(SNAKE), "food": {"x": 15, "y": 2}, "totalScore": 200}, 2.0)
        score = 250
        c.on_message({"event": "superFoodEaten", "superFood": {"type": "extra50Points"}, "snake": xy(SNAKE),
                      "totalScore": score, "comboSlots": ["extra50Points", None, None]}, 2.1)
        for i in range(triples):
            score *= 3
            c.on_message({"event": "superFoodEaten", "superFood": {"type": "triplePoints"}, "snake": xy(SNAKE),
                          "totalScore": score, "comboSlots": ["extra50Points", None, None]}, 2.2 + 0.1 * i)
        # ~6 s of level 1 left; the food (15, 2) is 15 moves away (2.25 s at 150 ms): the meal lands at ~3.7 s
        return c, c.on_message({"event": "gameTick", "snake": xy(SNAKE), "direction": "right", "tickMs": 150,
                                "activeEffects": {}, "serverTs": 1_000_000}, 55.0)

    def test_before_t10_the_guard_holds(self):
        c, d = self.round_near_the_end(3)
        self.assertEqual(c.verdict[1], "keep")
        self.assertIn("level end: no meal", d.reason)
        self.assertEqual(c.stats.t10_noguard, 0)

    def test_after_t10_the_food_is_eaten(self):
        c, d = self.round_near_the_end(10)
        self.assertEqual(c.state.triples_eaten, 10)
        self.assertNotIn("level end", d.reason)
        self.assertIn("food at (15, 2)", d.reason)
        self.assertGreaterEqual(c.stats.t10_noguard, 1)

    def test_switch_off_holds_after_t10(self):
        pin(self, fs, "END_MEAL_TIGHT_V1912", False)
        c, d = self.round_near_the_end(10)
        self.assertIn("level end: no meal", d.reason)


if __name__ == "__main__":
    unittest.main()
