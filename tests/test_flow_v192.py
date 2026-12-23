"""Snake v19.2: the score and death levers of the v19.1 live rounds (
). Pure planner / controller-helper tests: no Qt, no screen or keyboard I/O."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arena_bot import appinfo  # noqa: E402
from arena_bot import flow_simple as fs  # noqa: E402

BODY = [(5, 5), (4, 5), (3, 5), (2, 5)]


class Tag(unittest.TestCase):
    def test_tag(self):
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5, v19.4, v19.3)


class LevelEndMeal(unittest.TestCase):
    """LEVEL_END_MEAL_V192: no meal whose arrival falls in the level clock's last END_MEAL_W_S (levels 1-4).
    Pins v19.2's 3.5 s window and its every-late-meal rule: flow_simple.END_MEAL_V196 off (v19.6: tests/test_flow_v196)."""

    @classmethod
    def setUpClass(cls):
        cls._v196 = fs.END_MEAL_V196
        fs.END_MEAL_V196 = False

    @classmethod
    def tearDownClass(cls):
        fs.END_MEAL_V196 = cls._v196

    def plan(self, clock, level=2, food=((10, 5),), items=None):
        return fs.plan(21, 14, BODY, "r", food=list(food), items=items, level=level, tick_s=0.17, clock_left=clock)

    def test_defaults(self):
        self.assertTrue(fs.LEVEL_END_MEAL_V192)
        self.assertEqual(fs.END_MEAL_W_S, 3.5)
        self.assertEqual(fs.END_MEAL_LEVELS, (1, 2, 3, 4))

    def test_food_far_from_the_end_is_eaten(self):
        for clock in (None, 30.0, 10.0, 5.0):
            p = self.plan(clock)
            self.assertEqual(p.mode, "route", clock)
            self.assertEqual(p.targets, ((10, 5),))

    def test_meal_inside_the_window_is_dropped(self):
        # 5 moves at 0.17 s: arrival 0.85 s later; clock 4.0 -> 3.15 s left at the meal (inside 3.5)
        for clock in (4.0, 2.0, 1.0):
            p = self.plan(clock)
            self.assertNotEqual(p.mode, "route", clock)
            self.assertTrue(p.reason.startswith("level end: no meal"), p.reason)
            self.assertEqual(p.direction, "r")          # the no-target behaviour: straight on, no turn key

    def test_meal_after_the_clock_end_is_a_normal_target(self):
        p = self.plan(0.2)                              # arrival 0.65 s past the end: the level ends first
        self.assertEqual(p.mode, "route")

    def test_powerup_still_taken_food_after_it_dropped(self):
        p = self.plan(3.0, items={(8, 8): "triple"})
        self.assertEqual(p.mode, "route")
        self.assertEqual(p.targets, ((8, 8),))
        self.assertEqual(p.kinds, ("triple",))

    def test_powerup_then_food_when_the_food_is_late_enough(self):
        p = self.plan(20.0, items={(8, 8): "triple"})
        self.assertEqual(p.targets, ((8, 8), (10, 5)))

    def test_level5_and_switch_off(self):
        self.assertEqual(self.plan(2.0, level=5).mode, "route")
        old = fs.LEVEL_END_MEAL_V192
        fs.LEVEL_END_MEAL_V192 = False
        try:
            self.assertEqual(self.plan(2.0).mode, "route")
        finally:
            fs.LEVEL_END_MEAL_V192 = old

    def test_no_accidental_meal_straight_ahead(self):
        # the food right ahead: the guard's no-target move turns away instead of eating it (it can: open board)
        p = fs.plan(21, 14, BODY, "r", food=[(6, 5)], level=3, tick_s=0.17, clock_left=2.0)
        self.assertTrue(p.reason.startswith("level end: no meal"), p.reason)
        self.assertNotEqual(p.direction, "r")
        self.assertIn(p.direction, ("u", "d"))

    def test_closed_loop_no_meal_until_the_end_then_eats(self):
        body, hd, food, clock, grow = tuple(BODY), "r", [(12, 5)], 3.4, 0
        board = fs.Board(21, 14)
        eaten_at = None
        for k in range(40):
            p = fs.plan(21, 14, body, hd, food=food, level=2, tick_s=0.17, clock_left=clock, grow=grow)
            self.assertIsNotNone(p.direction)
            sim = fs.simulate(board, body, grow, [p.direction], {c: "food" for c in food})
            self.assertIsNotNone(sim, f"step {k}: {p.reason}")
            body, grow, ate = sim
            hd = p.direction
            if ate and eaten_at is None:
                eaten_at = clock - 0.17
                food = []
            clock -= 0.17
            if clock < -0.6:
                break
        self.assertTrue(eaten_at is None or eaten_at <= fs.END_MEAL_AFTER_S + 1e-9, eaten_at)


class ClockHelper(unittest.TestCase):
    """Controller._v192_clock_left: the HUD hint's counting-down clock, kept for a few seconds when it goes blank."""

    def setUp(self):
        from arena_bot.controller import Controller
        self.o = Controller.__new__(Controller)

    def test_counts(self):
        o = self.o
        o.flow_hud_hint = {"time_left": 7.5, "level": 2}
        self.assertEqual(o._v192_clock_left(100.0, 2), 7.5)
        o.flow_hud_hint = {"time_left": None, "level": 2}
        self.assertAlmostEqual(o._v192_clock_left(101.0, 2), 6.5)
        self.assertIsNone(o._v192_clock_left(101.0, 3))          # another level: dropped
        o.flow_hud_hint = {"time_left": 5.0, "level": 2}
        self.assertEqual(o._v192_clock_left(102.0, 2), 5.0)
        o.flow_hud_hint = {}
        self.assertIsNone(o._v192_clock_left(102.0 + o.V192_CLOCK_STALE_S + 0.1, 2))


if __name__ == "__main__":
    unittest.main()


class JumpPath(unittest.TestCase):
    """iqos_flow.JUMP_PATH_V192: after a display freeze the head may reappear 3-12 cells on; the body continuity
    rebuild bridges it by the straight run or one turn whose cells all carry rings (live 20261214T024052 at 573.5)."""

    def setUp(self):
        from arena_bot import iqos_flow as F
        from arena_bot.model import Direction, GameState
        self.F, self.D, self.GS = F, Direction, GameState
        self.cfg = F.IQOSFlowConfig(cols=21, rows=14)

    def det(self, head, rings):
        F = self.F
        S = lambda c, kind: F.Sprite(kind, 0.0, 0.0, float(c[0]), float(c[1]), 100, None, 0.0)
        return F.FlowDetection((0, 0, 10, 10), (1.0, 1.0), S(head, "head"), tuple(S(c, "ring") for c in rings), ())

    def last(self, snake, d):
        return self.GS(width=21, height=14, snake=tuple(snake), direction=d)

    def test_straight_run_after_a_freeze(self):
        old = [(16, 12), (16, 13), (15, 13), (14, 13), (13, 13), (12, 13), (11, 13), (10, 13)]
        new_head = (16, 7)
        body = [(16, 7), (16, 8), (16, 9), (16, 10), (16, 11), (16, 12), (16, 13), (15, 13)]
        out = self.F.rebuild_snake(self.det(new_head, body[1:]), self.last(old, self.D.UP), self.cfg)
        self.assertIsNotNone(out)
        self.assertEqual(tuple(out[0]), tuple(body))

    def test_one_turn_path(self):
        old = [(5, 10), (4, 10), (3, 10), (2, 10), (1, 10), (0, 10)]
        # went right to (8,10), then up to (8,8): head 5 cells away
        body = [(8, 8), (8, 9), (8, 10), (7, 10), (6, 10), (5, 10)]
        out = self.F.rebuild_snake(self.det((8, 8), body[1:]), self.last(old, self.D.RIGHT), self.cfg)
        self.assertIsNotNone(out)
        self.assertEqual(tuple(out[0]), tuple(body))

    def test_no_rings_on_the_run_is_refused(self):
        old = [(16, 12), (16, 13), (15, 13), (14, 13), (13, 13), (12, 13), (11, 13), (10, 13)]
        rings = [(16, 12), (16, 13), (15, 13)]
        self.assertIsNone(self.F.rebuild_snake(self.det((16, 7), rings), self.last(old, self.D.UP), self.cfg))

    def test_two_paths_ringed_is_refused(self):
        old = [(5, 10), (4, 10), (3, 10), (2, 10)]
        rings = [(6, 10), (7, 10), (8, 10), (8, 9), (5, 9), (5, 8), (6, 8), (7, 8), (5, 10), (4, 10)]
        self.assertIsNone(self.F.rebuild_snake(self.det((8, 8), rings), self.last(old, self.D.RIGHT), self.cfg))

    def test_switch_off(self):
        F = self.F
        old = [(16, 12), (16, 13), (15, 13), (14, 13), (13, 13), (12, 13), (11, 13), (10, 13)]
        body = [(16, 7), (16, 8), (16, 9), (16, 10), (16, 11), (16, 12), (16, 13), (15, 13)]
        prev = F.JUMP_PATH_V192
        F.JUMP_PATH_V192 = False
        try:
            self.assertIsNone(F.rebuild_snake(self.det((16, 7), body[1:]), self.last(old, self.D.UP), self.cfg))
        finally:
            F.JUMP_PATH_V192 = prev


class FreezeHold(unittest.TestCase):
    """Controller.V192_FREEZE_HOLD: a board lost within V192_FREEZE_LOSS_S of a display freeze is not a stop for
    V192_FREEZE_HOLD_S (no suspend: the same tracker re-reads the jumped snake); otherwise the old stop."""

    def mk(self):
        from types import SimpleNamespace
        from arena_bot.controller import Controller
        c = Controller(None, kind="flow", tracker=SimpleNamespace(observe=None, last_detection=None),
                       input_delay_ms=0, transient_grace_ms=90)
        c.timing.store = None
        c.FLOW_BLIND = False
        c.FLOW_ITEMS = False
        return c

    def lost(self, c, t, reason="snake_ambiguous"):
        from arena_bot.vision import Observation
        return c._process_observation(Observation(None, reason, None), t)

    def test_hold_after_a_freeze_then_stop(self):
        c = self.mk()
        c._v192_fz_t = 10.0                 # the last frozen frame
        d1 = self.lost(c, 10.1)
        self.assertFalse(d1.stop)
        self.assertIsNone(d1.plan)
        self.assertIn("display freeze", d1.reason)
        self.assertFalse(self.lost(c, 10.1 + c.V192_FREEZE_HOLD_S - 0.05).stop)
        self.assertTrue(self.lost(c, 10.1 + c.V192_FREEZE_HOLD_S + 0.05).stop)

    def test_no_freeze_no_hold(self):
        c = self.mk()
        self.assertTrue(self.lost(c, 10.0).stop)
        c._v192_fz_t = 1.0                  # a freeze long ago
        self.assertTrue(self.lost(c, 10.0).stop)

    def test_switch_off(self):
        c = self.mk()
        c.V192_FREEZE_HOLD = False
        c._v192_fz_t = 10.0
        self.assertTrue(self.lost(c, 10.1).stop)

    def test_defaults(self):
        from arena_bot.controller import Controller
        self.assertTrue(Controller.V192_FREEZE_HOLD)
        self.assertFalse(Controller.V192_LATE_FATAL_AIM)     # off: the wall aim sends later (sim 104/105/111)
        self.assertEqual(Controller.V192_FREEZE_HOLD_S, 0.8)
        self.assertTrue(fs.TRIPLE_PAIR_V192)
        self.assertFalse(fs.LATE_FIRST_V192)


class TriplePair(unittest.TestCase):
    """TRIPLE_PAIR_V192: a triple only a forced turn pair reaches is taken (live 20261213T231841 at 231.08: the
    triple at (17,1) above the bar (17..20,2) expired while the bot went for a food)."""

    BODY = [(9, 12), (10, 12), (11, 12), (12, 12), (13, 12), (14, 12), (15, 12), (16, 12), (17, 12), (18, 12),
            (19, 12), (20, 12), (20, 13), (19, 13), (18, 13), (17, 13), (16, 13), (15, 13), (14, 13), (13, 13)]
    BARS = [(0, 10), (1, 10), (2, 10), (3, 10), (4, 10), (17, 2), (18, 2), (19, 2), (20, 2)]

    def plan(self):
        return fs.plan(21, 14, self.BODY, "l", obstacles=self.BARS, food=[(0, 3)], items={(17, 1): "triple"},
                       level=3, tick_s=0.116, min_gap=2)

    def test_triple_taken(self):
        p = self.plan()
        self.assertEqual(p.mode, "route")
        self.assertIn("triple", p.kinds, p.reason)

    def test_switch_off_goes_for_the_food(self):
        self.addCleanup(setattr, fs, "FREE_PAIR_TP", fs.FREE_PAIR_TP)
        fs.FREE_PAIR_TP = False     # turnpair: the v19 rule (no turn pairs); pairs: tests/test_flow_turnpair.py
        old = fs.TRIPLE_PAIR_V192
        fs.TRIPLE_PAIR_V192 = False
        try:
            p = self.plan()
        finally:
            fs.TRIPLE_PAIR_V192 = old
        self.assertNotIn("triple", p.kinds, p.reason)
