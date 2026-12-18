"""Snake v15: the plan hold (the rest of the previous food plan is kept while it is still among the shortest
paths to the same target), the early- and late-landing guards for chained keys, the stalemate relaxation, and the
v15 item policy (tier 2 = lightning and scissors, the score floor, the measured lightning). Each test fails with its
change switched off."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

from arena_bot.controller import Controller
from arena_bot import flow_items as FI

from arena_bot.flow_planner import FlowPlanner
from arena_bot.model import Direction, GameState

D = Direction


def gs(snake, food=(), obst=(), heading=None):
    return GameState(21, 14, tuple(map(tuple, snake)), frozenset(map(tuple, food)), frozenset(map(tuple, obst)),
                     heading, False)


def manhattan(src):
    return lambda c: abs(c[0] - src[0]) + abs(c[1] - src[1])


class PlanHoldTests(unittest.TestCase):
    def setUp(self):
        self._hold = FlowPlanner.PLAN_HOLD

    def tearDown(self):
        FlowPlanner.PLAN_HOLD = self._hold

    ST = gs([(10, 7), (9, 7), (8, 7)], [(13, 10)], heading=D.RIGHT)
    DOWN_FIRST = ((10, 8), (11, 8), (12, 8), (13, 8), (13, 9), (13, 10))

    def plan(self, hold):
        fp = FlowPlanner()
        fp._hold = hold
        return fp.choose(self.ST), fp

    def test_previous_plan_is_kept_among_equal_paths(self):
        p, fp = self.plan(((10, 7), self.DOWN_FIRST))
        self.assertEqual(p.direction, D.DOWN, p.reason)
        self.assertEqual(fp._hold[1], self.DOWN_FIRST)
        p, _ = self.plan(((9, 7), ((10, 7),) + self.DOWN_FIRST))      # one cell further along the same plan
        self.assertEqual(p.direction, D.DOWN)
        FlowPlanner.PLAN_HOLD = False
        p, _ = self.plan(((10, 7), self.DOWN_FIRST))
        self.assertEqual(p.direction, D.RIGHT)

    def test_a_longer_or_stale_plan_is_not_kept(self):
        longer = ((10, 6), (11, 6), (12, 6), (13, 6), (13, 7), (13, 8), (13, 9), (13, 10))
        self.assertEqual(self.plan(((10, 7), longer))[0].direction, D.RIGHT)
        other = ((10, 8), (10, 9), (10, 10), (11, 10), (12, 10), (13, 10))
        self.assertEqual(self.plan(((4, 4), other))[0].direction, D.RIGHT)          # the head is not on it
        st = gs([(10, 7), (9, 7), (8, 7)], [(2, 2)], heading=D.RIGHT)
        fp = FlowPlanner()
        fp._hold = ((10, 7), self.DOWN_FIRST)                                      # another target now
        self.assertNotEqual(fp.choose(st).direction, D.DOWN)



class ChainEarlyTests(unittest.TestCase):
    # live v14 111809 at 135.115 s (L2, length 33, the helmet on): heading down at (16,1), "right" in flight planned
    # at (16,2), the plan chained "up". The right turn acted one cell early at (16,1); "up" then reached (17,0), where
    # going on wraps into the body at (17,13), and the next key could not be sent in time.
    BODY = [(16, 1), (16, 0), (16, 13), (17, 13), (18, 13), (18, 12), (18, 11), (18, 10), (18, 9), (18, 8), (18, 7),
            (18, 6), (18, 5), (18, 4), (17, 4), (17, 5), (17, 6), (17, 7), (17, 8), (16, 8), (15, 8), (14, 8),
            (13, 8), (12, 8), (11, 8), (10, 8), (9, 8), (8, 8), (7, 8), (6, 8), (5, 8), (4, 8), (4, 7)]
    OBST = [(4, 6), (13, 11), (14, 11), (15, 10), (15, 11), (16, 11), (17, 11)]

    def state(self):
        return replace(gs(self.BODY, [(17, 2)], self.OBST, D.DOWN), wrap=True)

    def test_live_chain_111809_is_held_back(self):
        st = self.state()
        self.assertFalse(Controller._flow_chain_early_ok(st, D.RIGHT, (16, 2), D.UP))
        self.assertTrue(Controller._flow_chain_early_ok(st, D.RIGHT, (16, 2), D.RIGHT))
        open_st = gs([(5, 5), (5, 4), (5, 3)], [(15, 9)], heading=D.DOWN)
        self.assertTrue(Controller._flow_chain_early_ok(open_st, D.RIGHT, (5, 7), D.DOWN))

    def test_switch(self):
        c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
        c.timing.store = None
        self.assertFalse(c._flow_chain_allowed(self.state(), D.RIGHT, (16, 2), D.UP))
        saved, Controller.FLOW_CHAIN_EARLY = Controller.FLOW_CHAIN_EARLY, False
        try:
            self.assertTrue(c._flow_chain_allowed(self.state(), D.RIGHT, (16, 2), D.UP))
        finally:
            Controller.FLOW_CHAIN_EARLY = saved


class ChainLateTests(unittest.TestCase):
    # live v14 113053 at 180.91 s (L3, length 4 after scissors): the forecast head (6,2) heading down, the plan
    # chained "right"; it acted one cell late at (6,3) and turned into the bar at (7,3).
    BARS = [(7, 3), (8, 3), (9, 3), (10, 3), (16, 4), (16, 5), (16, 6)]
    FC = gs([(6, 2), (6, 1), (5, 1), (4, 1)], [(10, 1)], BARS, D.DOWN)

    def test_live_chain_113053_is_held_back(self):
        c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
        c.timing.store = None
        drawn = gs([(6, 1), (5, 1), (4, 1), (3, 1)], [(10, 1)], self.BARS, D.DOWN)
        self.assertFalse(c._flow_chain_allowed(drawn, D.DOWN, (6, 1), D.RIGHT, self.FC))
        self.assertTrue(Controller._flow_chain_late_safe(self.FC, D.DOWN, D.LEFT))
        saved, Controller.FLOW_CHAIN_LATE = Controller.FLOW_CHAIN_LATE, False
        try:
            self.assertTrue(c._flow_chain_allowed(drawn, D.DOWN, (6, 1), D.RIGHT, self.FC))
        finally:
            Controller.FLOW_CHAIN_LATE = saved


L4_BARS = [(3, 11), (3, 12), (3, 13), (10, 11), (11, 11), (12, 11), (15, 2), (16, 2), (17, 2), (18, 2), (19, 2)]


class StalemateTests(unittest.TestCase):
    # live v14 112034 (L4, 300-341 s): the food (2,11) in the pocket between the left wall and the bar (3,11)-(3,13)
    # stayed on the board for 41 s while the snake circled it.
    def test_controller_levels(self):
        c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
        st = gs([(5, 5), (4, 5), (3, 5)], [(2, 11)], heading=D.RIGHT)
        for now, level in ((0.0, 0), (5.9, 0), (6.1, 1), (12.5, 2)):
            c._flow_stalemate_update(st, now)
            self.assertEqual(c.flow_stalemate, level)
        c._flow_stalemate_update(replace(st, food=frozenset([(9, 9)])), 13.0)       # a meal
        self.assertEqual(c.flow_stalemate, 0)

    def test_level1_prefers_separated_turns(self):
        # 312.63 s: heading down at (1,10), the food one down and one right. v14: right then down at once (a turn on
        # consecutive cells, the second key waits for the first to show and the head overshot to (3,10)).
        st = gs([(1, 10), (1, 9), (2, 9), (3, 9), (3, 8), (3, 7), (2, 7), (1, 7), (1, 6)], [(2, 11)],
                [(1, 5)] + L4_BARS, D.DOWN)
        fp = FlowPlanner()
        self.assertEqual(fp.choose(st).direction, D.RIGHT)
        fp.stalemate = 1
        self.assertEqual(fp.choose(st).direction, D.DOWN)
        self.assertEqual(fp.EAT_RUNWAY, FlowPlanner.EAT_RUNWAY)                     # restored after the call

    def test_level2_takes_the_pocket_food(self):
        # 304.94 s: heading left at (1,10) above the pocket; v14 found "no safe food path" and stepped away.
        st = gs([(1, 10), (2, 10), (2, 9), (2, 8), (2, 7), (3, 7), (4, 7), (4, 8), (4, 9)], [(2, 11)],
                [(4, 10)] + L4_BARS, D.LEFT)
        fp = FlowPlanner()
        self.assertIn("no safe food path", fp.choose(st).reason)
        fp.stalemate = 2
        p = fp.choose(st)
        self.assertEqual((p.direction, len(p.path)), (D.DOWN, 2))
        self.assertNotIn("ENCLOSURE", fp.__dict__)

    def test_switch(self):
        c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
        c.flow_stalemate = 2
        seen = []
        c.flow_planner.choose = lambda st: seen.append(c.flow_planner.stalemate) or NS(direction=None)
        st = gs([(5, 5), (4, 5), (3, 5)], [(2, 11)], heading=D.RIGHT)
        c._choose_flow(st)
        saved, Controller.FLOW_STALEMATE = Controller.FLOW_STALEMATE, False
        try:
            c._choose_flow(st)
        finally:
            Controller.FLOW_STALEMATE = saved
        self.assertEqual(seen, [2, 0])


class RunwayLateSafeTests(unittest.TestCase):
    # live v14 112034 at 612.16 s (L5, length 6): heading down at (6,12), the food (1,12) five cells left, next to the
    # wall. v14 went on to the bottom row for a straight run after the meal and turned on (6,13); the turn landed
    # late and the snake hit the wall.
    ST = gs([(6, 12), (6, 11), (6, 10), (7, 10), (7, 11), (7, 12)], [(1, 12)],
            [(0, 10), (1, 10), (2, 10), (3, 10), (9, 10), (10, 4), (10, 10), (11, 4), (11, 10), (12, 4), (12, 10),
             (13, 4), (13, 10), (14, 4), (17, 9), (17, 10), (17, 11), (17, 12), (17, 13)], D.DOWN)

    def test_no_wall_row_detour(self):
        self.assertEqual(FlowPlanner().choose(self.ST).direction, D.LEFT)
        saved, FlowPlanner.RUNWAY_LATE_SAFE = FlowPlanner.RUNWAY_LATE_SAFE, False
        try:
            self.assertEqual(FlowPlanner().choose(self.ST).direction, D.DOWN)
        finally:
            FlowPlanner.RUNWAY_LATE_SAFE = saved


class AltLateSafeTests(unittest.TestCase):
    # live v14 114209 at 91.13 s (L2, the lightning just taken): heading left at (15,8) under the bar (12-15,5); the
    # longer straight run after the meal turned up toward the bar and needed a turn at (15,6); it landed late.
    BODY = [(15, 8), (16, 8), (17, 8), (18, 8), (19, 8), (19, 9), (19, 10), (19, 11), (18, 11)]

    def test_lightning_path_avoids_the_bar_turn(self):
        st = gs(self.BODY, [(2, 1)], [(12, 5), (13, 5), (14, 5), (15, 5)], D.LEFT)
        fp = FlowPlanner()
        fp.speed_mode = True
        self.assertEqual(fp.choose(st).direction, D.LEFT)
        saved, FlowPlanner.RUNWAY_LATE_SAFE = FlowPlanner.RUNWAY_LATE_SAFE, False
        try:
            self.assertEqual(fp.choose(st).direction, D.UP)
        finally:
            FlowPlanner.RUNWAY_LATE_SAFE = saved


class ItemsV15Tests(unittest.TestCase):
    NAMES = ("TIERS_V15", "SPEED_ALL_LEVELS_V15", "SCORE_FLOOR_V15", "SPEED_V15")

    def setUp(self):
        self.saved = {n: getattr(FI, n) for n in self.NAMES}
        # these tests pin the pre-v18 item policy (floor, neutral helmet, scissors from length 7)
        from arena_bot import flow_core as FC
        self._policy = (FC.SCORE_POLICY_V18F, FI.SCORE_POLICY_V18F)
        FC.SCORE_POLICY_V18F = FI.SCORE_POLICY_V18F = False

    def tearDown(self):
        for n, v in self.saved.items():
            setattr(FI, n, v)
        from arena_bot import flow_core as FC
        FC.SCORE_POLICY_V18F, FI.SCORE_POLICY_V18F = self._policy

    S = gs([(5, 5), (4, 5), (3, 5)], [(15, 5)], heading=D.RIGHT)

    def pick(self, items, score=None, tick=0.18, st=None):
        return FI.choose_target(st or self.S, items, None, 0.0, tick, manhattan((5, 5)), score)

    def test_helmet_is_not_a_target(self):
        self.assertIsNone(self.pick({(8, 5): "shield"}))
        FI.TIERS_V15 = False
        self.assertEqual(self.pick({(8, 5): "shield"})[1], "shield")

    def test_scissors_from_length_7(self):
        self.assertIsNone(self.pick({(8, 6): "shrink"}))                      # length 3
        long = gs([(5, 5)] + [(4 - i, 5) for i in range(4)] + [(1, 6 + i) for i in range(4)], [(15, 5)],
                  heading=D.RIGHT)
        self.assertEqual(self.pick({(8, 6): "shrink"}, st=long)[1], "shrink")
        FI.TIERS_V15 = False
        self.assertEqual(self.pick({(8, 6): "shrink"})[1], "shrink")

    def test_score_floor(self):
        self.assertIsNone(self.pick({(8, 6): "extra50"}, score=60000))
        self.assertEqual(self.pick({(8, 6): "extra50"}, score=40000)[1], "extra50")
        self.assertIsNone(self.pick({(8, 6): "extra10"}, score=12000))
        self.assertEqual(self.pick({(8, 6): "triple"}, score=900000)[1], "triple")
        FI.SCORE_FLOOR_V15 = False
        self.assertEqual(self.pick({(8, 6): "extra50"}, score=60000)[1], "extra50")

    def test_lightning_levels(self):
        old_follow = FI.SPEED_FOLLOW_CORE_V18C      # v18.2 integration: the v18.1 tick rule (the core's flag: test_flow_v18c_int)
        FI.SPEED_FOLLOW_CORE_V18C = False
        self.addCleanup(setattr, FI, "SPEED_FOLLOW_CORE_V18C", old_follow)
        self.assertIsNone(self.pick({(8, 6): "speed"}, tick=0.15))           # off by default (simulation)
        self.assertEqual(self.pick({(8, 6): "speed"}, tick=0.18)[1], "speed")
        FI.SPEED_ALL_LEVELS_V15 = True
        self.assertEqual(self.pick({(8, 6): "speed"}, tick=0.15)[1], "speed")

    def test_measured_lightning(self):
        # v19.1: the revert at 4.75 s after the confirmed pickup (196 live lightnings: median end 4.96 s, minus one
        # key lead); 5.5 s before. v19.6 moved it to 5.05 s (FI.SPEED_END_V196, tests/test_flow_v196): pinned off here
        FI.SPEED_END_V196 = False
        self.addCleanup(setattr, FI, "SPEED_END_V196", True)
        self.assertEqual(FI.speed_effect(), (1.43, 4.75))
        FI.SPEED_END_V191 = False
        self.addCleanup(setattr, FI, "SPEED_END_V191", True)
        self.assertEqual(FI.speed_effect(), (1.43, 5.5))
        FI.SPEED_V15 = False
        self.assertEqual(FI.speed_effect(), (1.5, 5.0))



# v17: these tests exercise the v12-v16 rules that remain as the fallback path; the core is off while they run
# (Controller.FLOW_CORE_V17). The v17 behaviour on the same live states is in test_flow_v17.py.
_CORE0 = None


def setUpModule():
    global _CORE0
    from arena_bot.controller import Controller as _C
    _CORE0 = _C.FLOW_CORE_V17
    _C.FLOW_CORE_V17 = False


def tearDownModule():
    from arena_bot.controller import Controller as _C
    _C.FLOW_CORE_V17 = _CORE0

if __name__ == "__main__":
    unittest.main()
