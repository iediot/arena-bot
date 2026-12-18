"""Snake v13: growth from collectibles that vanished under the server head, no turn whose late landing is fatal,
the level-start guard, the item policy (helmet, scissors and lightning taken within a detour budget), lightning
mode, scissors length, no keys at the end of a level, and the (off by default) straight-run tie-break.
Each test fails with its change switched off."""
import unittest
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from v18_pin import v18_strategy  # noqa: E402  (v19)
from types import SimpleNamespace as NS

from arena_bot import flow_items as FI
from arena_bot.controller import Controller
from arena_bot.flow_planner import FlowPlanner
from arena_bot.flow_timing import FlowTiming
from arena_bot.model import Direction, GameState
from arena_bot.planner import _grid_of

D = Direction

SWITCHES = [(Controller, "FLOW_VANISHED_GROWTH"), (Controller, "FLOW_LATE_FATAL"),
            (Controller, "FLOW_LEVEL_START_GUARD"), (Controller, "FLOW_EARLY_MARGIN"),
            (Controller, "FLOW_LEVEL_END_GUARD"), (Controller, "FLOW_SCISSORS_LEN"),
            (Controller, "FLOW_LENGTH_EST"), (FlowPlanner, "STRAIGHT_TIES"), (FI, "ITEMS_V13"),
            (FI, "TAKE_SPEED"), (FI, "DETOUR_BUDGET"), (Controller, "FLOW_TIMING_SUSPECT"),
            (Controller, "FLOW_STILL_HEAD"), (FlowTiming, "TICK_SAME_T"), (FI, "ITEMS_V14"),
            (FI, "ITEM_TIERS"), (FI, "LIFETIME_V14"), (FI, "TRIPLE_V14"), (FI, "TARGET_KEEP"),
            (FlowPlanner, "STRAIGHT_FIRST"), (FlowPlanner, "RUNWAY_FRAGILE")]


def gs(snake, food=(), obst=(), heading=None):
    return GameState(21, 14, tuple(map(tuple, snake)), frozenset(map(tuple, food)), frozenset(map(tuple, obst)),
                     heading, False)


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
    c.timing.store = None
    c.timing._tick = 180.0
    c.timing._arr_samples.extend([180.0] * 3)
    c.timing.level_samples = 20
    c._now = 10.0
    c.flow_item_tracker = None
    return c


class Base(unittest.TestCase):
    def setUp(self):
        self._saved = [(o, n, getattr(o, n)) for o, n in SWITCHES]

    def tearDown(self):
        for o, n, v in self._saved:
            setattr(o, n, v)


def vanish(c, before, now_state, items_before=None):
    c.tracker.last_detection = NS(items=list((items_before or {}).items()))
    c._flow_vanish_update(before, 9.9)
    c.tracker.last_detection = NS(items=[])
    c._flow_vanish_update(now_state, 10.0)


class VanishedGrowthTests(Base):
    def chain_082535(self):
        # live v11 082535 (the only v11 death): heading down, "right" in flight planned at (9,5); the food at
        # (10,5) vanished one frame earlier (the server head was on it). The chained look-ahead stepped onto
        # (10,5) without growth, freed the tail cell (10,4) and sent "up" into it.
        body = [(9, 5), (9, 4), (9, 3), (9, 2), (9, 1), (8, 1), (7, 1), (6, 1), (6, 0), (7, 0), (8, 0), (9, 0),
                (10, 0), (10, 1), (10, 2), (10, 3), (10, 4)]
        cur = gs(body, [(14, 11)], [(11, 1)], D.DOWN)
        c = ctrl()
        vanish(c, gs(body, [(10, 5)], [(11, 1)], D.DOWN), cur)
        t = c.timing
        t._pending_dir, t._pending_time, t._pending_head, t._planned = D.RIGHT, 9.95, (9, 5), (9, 5)
        items = {(11, 1): "extra50"}
        st = c._flow_plan_state(cur, items, 10.0)
        fc = c._flow_forecast(t.chain_forecast, st, items)
        c.flow_items_seen = items
        return c._choose_flow(fc).direction, len(fc.snake)

    def test_chained_lookahead_counts_the_vanished_food(self):
        d, n = self.chain_082535()
        self.assertNotEqual(d, D.UP)
        self.assertEqual(n, 18)
        Controller.FLOW_VANISHED_GROWTH = False
        FlowPlanner.STRAIGHT_FIRST = FlowPlanner.RUNWAY_FRAGILE = False     # v14 avoids this move on its own
        self.assertEqual(self.chain_082535(), (D.UP, 17))

    def normal_073142(self):
        # live v9 073142 (278k, L3): heading left, the food at (12,6) vanished, a one-cell forecast; the plan
        # sent "down" into the tail cell (12,7) that the eaten food kept occupied
        body = [(13, 6), (14, 6), (14, 5), (14, 4), (15, 4), (15, 5), (15, 6), (15, 7), (15, 8), (14, 8), (13, 8),
                (12, 8), (11, 8), (11, 7), (12, 7)]
        cur = gs(body, [(1, 6)], heading=D.LEFT)
        c = ctrl()
        vanish(c, gs(body, [(12, 6)], heading=D.LEFT), cur)
        c.timing.last_horizon = 1
        fc = c._flow_forecast(c.timing.forecast, cur, {})
        return c._choose_flow(fc).direction, len(fc.snake)

    def test_normal_lookahead_counts_the_vanished_food(self):
        self.assertEqual(self.normal_073142(), (D.LEFT, 16))
        Controller.FLOW_VANISHED_GROWTH = False
        FlowPlanner.STRAIGHT_FIRST = FlowPlanner.RUNWAY_FRAGILE = False     # v14 avoids this move on its own
        self.assertEqual(self.normal_073142(), (D.DOWN, 15))

    def test_vanished_cells_expire_and_must_lie_ahead(self):
        c = ctrl()
        body = [(5, 5), (4, 5), (3, 5)]
        vanish(c, gs(body, [(7, 5), (5, 9)], heading=D.RIGHT), gs(body, [(1, 1)], heading=D.RIGHT))
        self.assertEqual(c._flow_vanished_ahead(gs(body, heading=D.RIGHT)), frozenset({(7, 5)}))
        c._flow_vanish_update(gs(body, [(1, 1)], heading=D.RIGHT), 10.0 + 1.6 * 0.18)
        self.assertEqual(c._flow_vanished_ahead(gs(body, heading=D.RIGHT)), frozenset())

    def test_scissors_and_snowflake_do_not_count(self):
        c = ctrl()
        body = [(5, 5), (4, 5), (3, 5)]
        vanish(c, gs(body, heading=D.RIGHT), gs(body, heading=D.RIGHT),
               items_before={(7, 5): "shrink", (8, 5): "freeze", (9, 5): "extra10"})
        self.assertEqual(c._flow_vanished_ahead(gs(body, heading=D.RIGHT)), frozenset({(9, 5)}))


BARS_291K = [(5, 11), (5, 12), (5, 13), (10, 9), (11, 9), (12, 9), (13, 9), (14, 9), (14, 2), (14, 3), (14, 4),
             (14, 5), (14, 6), (18, 8), (18, 9), (18, 10), (18, 11), (18, 12)]
BODY_291K = [(19, 7), (19, 6), (19, 5), (19, 4), (19, 3), (19, 2), (19, 1), (18, 1), (17, 1), (16, 1), (15, 1),
             (14, 1), (13, 1), (12, 1), (11, 1), (10, 1), (9, 1), (8, 1), (7, 1), (6, 1)]


class LateFatalTests(Base):
    def setUp(self):
        super().setUp()
        Controller.FLOW_LEVEL_START_GUARD = False

    def defer(self, slack, c=None):
        # live v10 081431 (L5, 291,398 points): forecast head (19,7) heading down, "left" sent with 47 ms slack
        # landed one cell late at (19,8) and turned into the bar at (18,8)
        c = c or ctrl()
        c.timing.last_slack_ms = slack
        fc = gs(BODY_291K, [(4, 11)], BARS_291K, D.DOWN)
        return c._flow_defer(fc, D.DOWN, D.LEFT, 10.0)

    def test_late_fatal_turn_is_deferred(self):
        self.assertIn("late landing would be fatal", self.defer(47.0))
        self.assertIn("late landing would be fatal", self.defer(143.0))     # live v12 085815: 143 ms
        self.assertEqual(self.defer(160.0), "")
        Controller.FLOW_LATE_FATAL = False
        self.assertEqual(self.defer(47.0), "")

    def test_late_fatal_detection(self):
        fc = gs(BODY_291K, [], BARS_291K, D.DOWN)
        self.assertTrue(Controller._flow_late_fatal(fc, D.DOWN, D.LEFT))
        self.assertFalse(Controller._flow_late_fatal(fc, D.DOWN, D.RIGHT))
        wall = gs([(19, 13), (19, 12)], [], [], D.DOWN)      # straight is fatal: the key must go
        self.assertFalse(Controller._flow_late_fatal(wall, D.DOWN, D.LEFT))

    def test_lightning_raises_the_threshold(self):
        Controller.FLOW_TIMING_SUSPECT = False
        c = ctrl()
        self.assertEqual(self.defer(155.0, c), "")
        c.flow_item_tracker = FI.ItemTracker()
        c.flow_item_tracker.effects["speed"] = 99.0              # 0.75 x 180 ms tick = 135 ms... at least 150
        c.timing._tick = 240.0
        self.assertIn("late landing", self.defer(170.0, c))
        FI.ITEMS_V13 = False
        self.assertEqual(self.defer(170.0, c), "")


class LevelStartTests(Base):
    def defer(self, seeded):
        # live v9 073621: level 2, 1.1 s in (tick not yet learned), "down" landed one cell early into a bar
        c = ctrl()
        if seeded:
            c.timing.level_samples = 3
        c.timing.last_slack_ms = 131.0
        fc = gs([(4, 10), (5, 10)], [(3, 12)], [(5, 11), (5, 12), (5, 13)], D.LEFT)
        return c._flow_defer(fc, D.LEFT, D.DOWN, 10.0)

    def test_level_start_guard(self):
        self.assertTrue(Controller._flow_early_fatal(gs([(4, 10), (5, 10)], [], [(5, 11)], D.LEFT),
                                                     D.LEFT, D.DOWN))
        self.assertIn("level start", self.defer(True))
        self.assertEqual(self.defer(False), "")
        Controller.FLOW_LEVEL_START_GUARD = False
        self.assertEqual(self.defer(True), "")

    def test_early_margin_ships_on(self):
        self.assertTrue(self._saved[[n for _o, n, _v in self._saved].index("FLOW_EARLY_MARGIN")][2])


class ItemPolicyTests(Base):
    def setUp(self):
        super().setUp()
        for n in ("ITEMS_V14", "ITEM_TIERS", "LIFETIME_V14", "TRIPLE_V14", "TARGET_KEEP"):
            setattr(FI, n, False)          # the v13 policy (v14: test_flow_v14)

    def target(self, items, length=5, food=(15, 5), tracker=None):
        body = [(5 - i, 5) for i in range(length)] if length <= 5 else \
            [(5 - i, 5) for i in range(5)] + [(0, 5 + i) for i in range(1, length - 4)]
        s = gs(body, [food], heading=D.RIGHT)
        dist = lambda c: abs(c[0] - 5) + abs(c[1] - 5)      # noqa: E731
        return FI.choose_target(s, items, tracker, 0.0, 0.18, dist)

    def test_helmet_scissors_lightning_taken_within_budget(self):
        for kind in ("shield", "shrink", "speed"):
            pick = self.target({(8, 8): kind})                   # detour 6 + 10 - 10 = 6 moves: within budget
            self.assertIsNotNone(pick, kind)
            self.assertEqual(pick[:2], ((8, 8), kind))
        self.assertIsNone(self.target({(8, 13): "shield"}))      # detour 11 + 15 - 10 = 16 moves: too far
        FI.ITEMS_V13 = False
        self.assertIsNone(self.target({(8, 8): "shield"}))
        self.assertIsNone(self.target({(8, 8): "speed"}))

    def test_snowflake_never_a_target_and_stays_an_obstacle(self):
        self.assertIsNone(self.target({(6, 5): "freeze"}))
        s = gs([(5, 5), (4, 5)], [(15, 5)], [(6, 5), (7, 5)], D.RIGHT)
        p = FI.planning_state(s, {(6, 5): "speed", (7, 5): "freeze"}, None, 0.0)
        self.assertEqual(p.obstacles, frozenset({(7, 5)}))
        FI.TAKE_SPEED = False
        p = FI.planning_state(s, {(6, 5): "speed", (7, 5): "freeze"}, None, 0.0)
        self.assertEqual(p.obstacles, frozenset({(6, 5), (7, 5)}))

    def test_lightning_only_at_slow_levels(self):
        old_follow = FI.SPEED_FOLLOW_CORE_V18C      # v18.2 integration: the v18.1 tick rule (the core's flag: test_flow_v18c_int)
        FI.SPEED_FOLLOW_CORE_V18C = False
        self.addCleanup(setattr, FI, "SPEED_FOLLOW_CORE_V18C", old_follow)
        body = [(5, 5), (4, 5), (3, 5)]
        s = gs(body, [(15, 5)], [(8, 8)], D.RIGHT)
        dist = lambda c: abs(c[0] - 5) + abs(c[1] - 5)      # noqa: E731
        self.assertEqual(FI.choose_target(s, {(8, 8): "speed"}, None, 0.0, 0.18, dist)[:2], ((8, 8), "speed"))
        self.assertIsNone(FI.choose_target(s, {(8, 8): "speed"}, None, 0.0, 0.166, dist))     # level 3 tick
        self.assertIn((8, 8), FI.planning_state(s, {(8, 8): "speed"}, None, 0.0, tick_s=0.166).obstacles)
        self.assertNotIn((8, 8), FI.planning_state(s, {(8, 8): "speed"}, None, 0.0, tick_s=0.19).obstacles)

    def test_scissors_budget_grows_with_length(self):
        FI.ITEMS_V14 = False                    # pins the v13 budgets (v14: test_flow_v14)
        self.assertEqual(FI.detour_budget("shrink", 8), 8)
        self.assertEqual(FI.detour_budget("shrink", 20), 16)
        self.assertGreater(FI.item_value("shrink", 25), FI.item_value("shrink", 5))

    def test_item_too_late_is_skipped(self):
        tr = FI.ItemTracker()
        tr.first_seen[(8, 8)] = ("shield", -5.0)                  # 0.5 s left, 6 moves away
        self.assertIsNone(self.target({(8, 8): "shield"}, tracker=tr))


class LightningTests(Base):
    def test_planner_runway_longer_while_lightning(self):
        fp = FlowPlanner()
        seen = []
        orig = fp._choose
        fp._choose = lambda st: (seen.append(fp.EAT_RUNWAY), orig(st))[1]
        s = gs([(5, 5), (4, 5), (3, 5)], [(9, 5)], heading=D.RIGHT)
        base = fp.EAT_RUNWAY
        fp.speed_mode = True
        fp.choose(s)
        fp.speed_mode = False
        fp.choose(s)
        self.assertEqual(seen, [max(base, FlowPlanner.SPEED_RUNWAY), base])
        self.assertEqual(fp.EAT_RUNWAY, base)

    def test_controller_sets_speed_mode(self):
        c = ctrl()
        seen = []
        fp = c.flow_planner if getattr(c, "flow_planner", None) is not None else None
        if fp is None:
            self.skipTest("no planner object")
        orig = fp.choose
        fp.choose = lambda st: (seen.append(fp.speed_mode), orig(st))[1]
        c.flow_item_tracker = FI.ItemTracker()
        c.flow_item_tracker.effects["speed"] = 99.0
        c._choose_flow(gs([(5, 5), (4, 5), (3, 5)], [(9, 5)], heading=D.RIGHT))
        FI.ITEMS_V13 = False
        c._choose_flow(gs([(5, 5), (4, 5), (3, 5)], [(9, 5)], heading=D.RIGHT))
        self.assertEqual(seen, [True, False])
        self.assertFalse(fp.speed_mode)


class ScissorsLengthTests(Base):
    def test_scissors_keep_the_head_plus_half(self):
        Controller.FLOW_LENGTH_EST = True
        c = Controller.__new__(Controller)
        body = [(i, 5) for i in range(11, 0, -1)]                # 11 cells
        c._flow_length_update(gs(body), 1.0)
        c._flow_len_picked = ("shrink",)
        short = body[:3]                                         # the tracker catches up slowly
        self.assertEqual(c._flow_length_update(gs(short), 1.1), 6 - 3)
        self.assertEqual(c._flow_length_update(gs(short), 2.5), 3)   # held for 2 s after the scissors
        Controller.FLOW_SCISSORS_LEN = False
        c = Controller.__new__(Controller)
        c._flow_length_update(gs(body), 1.0)
        c._flow_len_picked = ("shrink",)
        self.assertEqual(c._flow_length_update(gs(short), 1.1), 5 - 3)


class LevelEndTests(Base):
    def clock(self, first_len=1, lv=None):
        c = ctrl()
        c.flow_hud_hint = {"level": lv} if lv else {}
        c._flow_level_clock(0.0, gs([(5 - i, 5) for i in range(first_len)], heading=D.RIGHT))
        return c

    def test_no_normal_key_at_the_end_of_level_1(self):
        c = self.clock()
        self.assertFalse(c._flow_level_over(59.5))
        self.assertTrue(c._flow_level_over(60.2))
        self.assertTrue(c._flow_level_over(63.0))
        self.assertFalse(c._flow_level_over(64.0))
        Controller.FLOW_LEVEL_END_GUARD = False
        self.assertFalse(c._flow_level_over(60.2))

    def test_clock_started_mid_round_holds_nothing_in_level_1(self):
        c = self.clock(first_len=12)
        self.assertFalse(c._flow_level_over(60.2))
        self.assertFalse(c._flow_level_over(60.2, early_s=1.0))

    def test_later_levels_hold_blind_keys_only(self):
        c = self.clock()
        c.flow_hud_hint = {"level": 2}
        c._flow_level_clock(61.0, gs([(5, 5)], heading=D.RIGHT))
        el = 61.0 + 2.5 + 90.0                                   # the banner, then 90 s of level 2
        self.assertFalse(c._flow_level_over(el))
        self.assertTrue(c._flow_level_over(el, early_s=1.0))
        self.assertFalse(c._flow_level_over(el - 5.0, early_s=1.0))

    def test_blind_frame_at_level_end_sends_nothing(self):
        c = self.clock()
        st = gs([(5, 5), (4, 5), (3, 5)], [(9, 9)], heading=D.RIGHT)
        c._flow_last_good = (st, 60.0)
        c.timing._arrival = 59.95
        dec = c._flow_blind(NS(reason="length_drop"), 60.1)
        self.assertIsNone(dec.plan)
        self.assertIn("no key", dec.reason)
        Controller.FLOW_LEVEL_END_GUARD = False
        dec = c._flow_blind(NS(reason="length_drop"), 60.1)
        self.assertNotIn("level ending", dec.reason if dec is not None else "")


class StraightTiesTests(Base):
    def test_equal_length_path_without_a_staircase(self):
        body = [(17, 5), (17, 4), (17, 3)]
        s = GameState(21, 14, tuple(body), frozenset({(13, 9)}),
                      frozenset({(6, 11), (11, 8), (13, 8), (16, 0), (17, 6), (17, 10)}), D.DOWN, False)
        res = {}
        for on in (False, True):
            FlowPlanner.STRAIGHT_TIES = on
            fp = FlowPlanner()
            p = fp.choose(s)
            res[on] = (len(p.path), fp._stairs(_grid_of(s), s.snake[0], s.direction, p.path))
        self.assertEqual(res[True][0], res[False][0])
        self.assertGreater(res[False][1], 0)
        self.assertEqual(res[True][1], 0)

    def test_ships_off(self):
        self.assertFalse(self._saved[[n for _o, n, _v in self._saved].index("STRAIGHT_TIES")][2])


# Live v12 085815 (the 596k round), level 4 from the board's first frame (279.27 s, times relative to 279 s):
# (time, head-tween progress, drawn snake). The real tick was a steady ~160 ms.
L4_FRAMES = [
    (0.268, -0.1, ((5, 6),)),
    (0.326, -0.08, ((5, 6),)),
    (0.385, 0.18, ((5, 6),)),
    (0.442, 0.38, ((5, 6),)),
    (0.498, -0.02, ((6, 6),)),
    (0.56, 0.26, ((6, 6),)),
    (0.617, -0.5, ((6, 5),)),
    (0.676, -0.24, ((6, 5),)),
    (0.734, 0.09, ((6, 5),)),
    (0.795, 0.49, ((6, 5),)),
    (0.852, 0.12, ((6, 4),)),
    (0.911, 0.38, ((6, 4),)),
    (0.969, -0.34, ((7, 4),)),
    (1.028, 0.01, ((7, 4),)),
    (1.091, 0.34, ((7, 4),)),
    (1.15, -0.34, ((8, 4),)),
    (1.215, 0.1, ((8, 4),)),
    (1.275, 0.48, ((8, 4),)),
    (1.334, -0.15, ((9, 4),)),
    (1.392, 0.28, ((9, 4),)),
    (1.452, -0.36, ((10, 4),)),
    (1.517, 0.08, ((10, 4),)),
    (1.576, 0.4, ((10, 4),)),
    (1.628, -0.25, ((11, 4),)),
    (1.689, 0.12, ((11, 4),)),
    (1.75, 0.5, ((11, 4),)),
    (1.803, -0.15, ((12, 4),)),
    (1.867, 0.21, ((12, 4),)),
    (1.924, -0.41, ((13, 4),)),
    (1.984, -0.04, ((13, 4),)),
    (2.043, 0.33, ((13, 4),)),
    (2.101, -0.25, ((14, 4),)),
    (2.16, -0.18, ((14, 4),)),
    (2.23, -0.37, ((14, 3), (14, 4))),
    (2.289, -0.09, ((14, 3), (14, 4))),
    (2.35, 0.34, ((14, 3), (14, 4))),
    (2.409, -0.09, ((14, 2), (14, 3))),
    (2.467, 0.21, ((14, 2), (14, 3))),
    (2.526, -0.46, ((15, 2), (14, 2))),
    (2.586, 0.12, ((15, 2), (14, 2))),
    (2.65, 0.38, ((15, 2), (14, 2))),
    (2.702, -0.35, ((15, 3), (15, 2))),
    (2.759, -0.06, ((15, 3), (15, 2))),
    (2.82, 0.28, ((15, 3), (15, 2))),
    (2.878, -0.4, ((15, 4), (15, 3))),
    (2.936, -0.02, ((15, 4), (15, 3))),
    (2.994, 0.36, ((15, 4), (15, 3))),
    (3.052, -0.27, ((15, 5), (15, 4))),
    (3.11, 0.1, ((15, 5), (15, 4))),
    (3.169, 0.46, ((15, 5), (15, 4))),
    (3.242, -0.12, ((15, 6), (15, 5))),
    (3.299, 0.25, ((15, 6), (15, 5))),
    (3.359, -0.38, ((15, 7), (15, 6))),
    (3.417, -0.03, ((15, 7), (15, 6))),
    (3.475, 0.34, ((15, 7), (15, 6))),
    (3.535, -0.28, ((15, 8), (15, 7))),
    (3.592, 0.05, ((15, 8), (15, 7))),
    (3.65, 0.43, ((15, 8), (15, 7))),
    (3.709, -0.23, ((15, 9), (15, 8))),
    (3.767, 0.16, ((15, 9), (15, 8))),
    (3.827, -0.41, ((15, 10), (15, 9))),
    (3.885, -0.04, ((15, 10), (15, 9))),
    (3.941, 0.27, ((15, 10), (15, 9))),
    (4.001, -0.36, ((15, 11), (15, 10))),
    (4.06, 0.03, ((15, 11), (15, 10))),
    (4.118, 0.39, ((15, 11), (15, 10))),
    (4.176, -0.01, ((15, 12), (15, 11))),
    (4.24, 0.29, ((15, 12), (15, 11))),
    (4.301, -0.38, ((14, 12), (15, 12))),
    (4.359, -0.14, ((14, 12), (15, 12))),
    (4.417, 0.21, ((14, 12), (15, 12))),
    (4.477, -0.11, ((13, 12), (14, 12))),
    (4.534, 0.15, ((13, 12), (14, 12))),
    (4.592, 0.43, ((13, 12), (14, 12))),
    (4.651, -0.03, ((13, 13), (13, 12))),
    (4.711, 0.24, ((13, 13), (13, 12))),
    (4.775, -0.49, ((14, 13), (13, 13))),
    (4.832, -0.13, ((14, 13), (13, 13))),
    (4.889, 0.16, ((14, 13), (13, 13))),
    (4.951, -0.4, ((15, 13), (14, 13))),
    (5.01, 0.16, ((15, 13), (14, 13))),
    (5.067, 0.41, ((15, 13), (14, 13))),
    (5.126, -0.31, ((15, 12), (15, 13))),
    (5.184, 0.08, ((15, 12), (15, 13))),
    (5.253, 0.5, ((15, 12), (15, 13))),
    (5.311, -0.16, ((15, 11), (15, 12))),
    (5.375, 0.2, ((15, 11), (15, 12))),
    (5.426, -0.43, ((15, 10), (15, 11))),
]


class TickSameTTests(Base):
    def estimates(self):
        t = FlowTiming(seed_tick_ms=161.6, store=None, use_store=False)
        out = []
        for ts, pg, sn in L4_FRAMES:
            before = t._tick
            t.observe(gs(sn), ts, progress=pg)
            if t._tick is not None and t._tick != before:
                out.append(t._tick)
        return out

    def test_tick_estimate_steady_on_the_596k_level_4(self):
        est = self.estimates()[-10:]
        self.assertLess(max(est) - min(est), 15.0, est)
        self.assertTrue(all(150.0 <= e <= 170.0 for e in est), est)
        FlowTiming.TICK_SAME_T = False
        est = self.estimates()[-10:]
        self.assertGreater(max(est) - min(est), 40.0, est)     # flips every cell, as live


class TimingSuspectTests(Base):
    def setUp(self):
        super().setUp()
        Controller.FLOW_LEVEL_START_GUARD = False

    def ctrl_596k(self, landings=4):
        c = ctrl()
        c.timing.landings = [{"result": "late"}] * landings + [{"result": "hit"}] * (4 - landings)
        return c

    def defer_596k(self, c, slack):
        # the 596k decision: forecast head (15,11) heading up, "left" for the +10 at (12,13); one cell late it turns
        # at (15,10) into the bar end (14,10)
        bars = [(10, 3), (11, 3), (12, 3), (13, 3), (11, 10), (12, 10), (13, 10), (14, 10), (17, 1), (17, 2), (17, 3)]
        fc = gs([(15, 11), (15, 12)], [(14, 9)], bars + [(12, 13)], D.UP)
        c.timing.last_slack_ms = slack
        return c._flow_defer(fc, D.UP, D.LEFT, 10.0)

    def test_suspect_timing_defers_whatever_the_slack(self):
        self.assertIn("unsteady", self.defer_596k(self.ctrl_596k(), 201.0))
        self.assertEqual(self.defer_596k(self.ctrl_596k(1), 201.0), "")
        Controller.FLOW_TIMING_SUSPECT = False
        self.assertEqual(self.defer_596k(self.ctrl_596k(), 201.0), "")

    def test_596k_turn_deferred(self):
        self.assertIn("late landing would be fatal", self.defer_596k(self.ctrl_596k(), 142.6))

    def test_suspect_conditions(self):
        c = self.ctrl_596k(0)
        self.assertFalse(c._flow_timing_suspect(10.0))
        c.timing._tick = 122.0                                # the tick jumped within a second
        self.assertTrue(c._flow_timing_suspect(10.3))
        c = self.ctrl_596k(0)
        c._flow_periods = [0.12, 0.18, 0.12, 0.18, 0.18, 0.12]   # mean 150 ms against a 180 ms tick
        self.assertTrue(c._flow_timing_suspect(10.0))
        c._flow_periods = [0.12, 0.24, 0.18, 0.18, 0.18, 0.18]   # mean 180 ms
        self.assertFalse(c._flow_timing_suspect(10.0))
        c._flow_periods = [0.15] * 5                             # too few cells
        self.assertFalse(c._flow_timing_suspect(10.0))
        Controller.FLOW_TIMING_SUSPECT = False
        c._flow_periods = [0.15] * 6
        self.assertFalse(c._flow_timing_suspect(10.0))


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class StillHeadTests(Base):
    def test_no_key_once_the_head_stops(self):
        c = ctrl()
        st = gs([(15, 10), (15, 11)], [(14, 9)], heading=D.UP)
        c.last_snake, c.last_change = st.snake, 10.0
        dec = c._flow_v2_decide(st, 10.5, False)
        self.assertIsNone(dec.plan)
        self.assertIn("not moved", dec.reason)
        Controller.FLOW_STILL_HEAD = False
        dec = c._flow_v2_decide(st, 10.5, False)
        self.assertNotIn("not moved", dec.reason)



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
