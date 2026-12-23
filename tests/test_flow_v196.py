"""Snake v19.6: the x50 combo skip, the 8 s level-end guard with its clock fallback, and T10 survive
Pure planner / tracker /
controller-helper tests: no Qt, no screen or keyboard I/O."""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arena_bot import appinfo  # noqa: E402
from arena_bot import flow_combo as fc  # noqa: E402
from arena_bot import flow_simple as fs  # noqa: E402

DT = 0.05
FAR = ((0, 13), (1, 13), (2, 13))           # a snake far from every item cell used below


def frames(rs, t0, t1, items, snake=FAR, level=1, hud=None, taken=()):
    t = t0
    while t < t1 - 1e-9:
        rs.update(round(t, 3), items, snake, level, hud, taken)
        t += DT
    return t1


def item(rs, t0, cell, kind, life, eaten, level=1, after=0.6, hud=None):
    """``kind`` on ``cell`` for ``life`` s, then gone: the head in the cell (eaten) or far away (expired)."""
    t = frames(rs, t0, t0 + life, {cell: kind}, level=level, hud=hud)
    snake = (cell, (cell[0] - 1, cell[1]), (cell[0] - 2, cell[1])) if eaten else FAR
    return frames(rs, t, t + after, {}, snake=snake, level=level, hud=hud)


class Tag(unittest.TestCase):
    def test_tag_and_defaults(self):
        from arena_bot.controller import Controller
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6)
        self.assertEqual(appinfo.MAZE_PLANNER_TAG, "v24")    # maze v19 (was v18, v16.12+)    # v19.13: maze v17 reverted (v19.12 had v16.12+pf)
        self.assertTrue(Controller.COMBO50_V196)
        self.assertTrue(Controller.CLOCK_FALLBACK_V196)
        self.assertIn(Controller.T10_SURVIVE_V196, (True, False))
        self.assertTrue(fs.END_MEAL_V196)
        self.assertEqual(fs.END_MEAL_W_V196_S, 8.0)
        self.assertEqual(fs.end_meal_w(), 8.0)
        self.assertEqual(fs.END_MEAL_LEVELS, (1, 2, 3, 4))
        self.assertTrue(fs.L5_LIGHTNING_V194)           # the lightning is still taken at every level


class ComboFire(unittest.TestCase):
    def test_three_extra50_eaten_fire(self):
        rs = fc.RoundScore196()
        self.assertEqual(rs.combo, "open")
        self.assertTrue(rs.skip_extra10())
        t = item(rs, 0.0, (10, 5), "extra50", 2.0, True)
        t = item(rs, t, (12, 7), "extra50", 3.0, True)
        self.assertEqual((rs.combo, rs.x50_eaten), ("open", 2))
        item(rs, t, (4, 4), "extra50", 1.0, True)
        self.assertEqual((rs.combo, rs.x50_eaten), ("done", 3))
        self.assertFalse(rs.skip_extra10())

    def test_hud_combo_step_fires_even_with_a_missed_pickup(self):
        rs = fc.RoundScore196()
        t = item(rs, 0.0, (10, 5), "extra50", 2.0, True, hud=20)
        t = frames(rs, t, t + 1.0, {}, hud=70)                  # +50
        self.assertEqual(rs.combo, "open")
        frames(rs, t, t + 1.0, {}, hud=2 * (70 + 50) + 1)       # the combo step 2 (s + 50) (+ a food)
        self.assertEqual(rs.combo, "done")
        self.assertTrue(rs.fired)

    def test_hud_x50_count_closes_the_combo_when_the_board_missed_one(self):
        rs = fc.RoundScore196()
        hud = 5
        t = 0.0
        for k in range(3):
            # the item vanished far from the head (a misread board), the HUD shows +50 each time
            t = item(rs, t, (3 + 4 * k, 3), "extra50", 2.0, eaten=(k < 2), hud=hud)
            hud += 50
            t = frames(rs, t, t + 1.0, {}, hud=hud)
        self.assertEqual(rs.x50_eaten, 3)
        self.assertEqual(rs.combo, "done")

    def test_tracker_pickups_count_for_extra50(self):
        rs = fc.RoundScore196()
        taken = ((1.0, "extra50", (3, 3)), (5.0, "extra50", (6, 3)), (9.0, "extra50", (9, 3)))
        frames(rs, 0.0, 10.0, {}, taken=taken)
        self.assertEqual(rs.combo, "done")


class ComboDie(unittest.TestCase):
    def test_extra10_eaten_while_open_kills_it(self):
        rs = fc.RoundScore196()
        t = item(rs, 0.0, (10, 5), "extra50", 2.0, True)
        item(rs, t, (12, 7), "extra10", 3.0, True)
        self.assertEqual(rs.combo, "dead")
        self.assertFalse(rs.skip_extra10())
        self.assertEqual(rs.x10_eaten, 1)

    def test_extra10_expired_beside_the_head_is_no_pickup(self):
        rs = fc.RoundScore196()
        t = frames(rs, 0.0, 8.0, {(10, 5): "extra10"})
        beside = ((10, 6), (9, 6), (8, 6))                      # head next to the cell, not in it
        frames(rs, t, t + 1.0, {}, snake=beside)
        self.assertEqual(rs.combo, "open")
        self.assertEqual(len(rs.skipped_x10), 1)

    def test_extra10_vanished_early_but_not_under_the_body_is_no_pickup(self):
        rs = fc.RoundScore196()
        item(rs, 0.0, (10, 5), "extra10", 3.0, False)           # a misread board: gone, the snake never there
        self.assertEqual(rs.combo, "open")

    def test_tracker_extra10_pickup_alone_does_not_kill(self):
        rs = fc.RoundScore196()
        frames(rs, 0.0, 2.0, {}, taken=((1.0, "extra10", (3, 3)),))
        self.assertEqual(rs.combo, "open")

    def test_hud_plus10_without_an_extra10_leaving_is_an_ocr_slip(self):
        rs = fc.RoundScore196()
        t = frames(rs, 0.0, 1.0, {}, hud=100)
        frames(rs, t, t + 1.0, {}, hud=110)
        self.assertEqual(rs.combo, "open")

    def test_hud_plus50_relabels_an_extra10_pickup(self):
        rs = fc.RoundScore196()
        t = frames(rs, 0.0, 1.0, {}, hud=100)
        t = item(rs, t, (10, 5), "extra10", 2.0, True, hud=100)     # a kind misread on the board
        self.assertEqual(rs.combo, "dead")
        frames(rs, t, t + 1.0, {}, hud=151)                         # +50 (+ a food)
        self.assertEqual(rs.combo, "open")
        self.assertEqual(rs.x50_eaten, 1)

    def test_extra10_after_the_combo_is_harmless(self):
        rs = fc.RoundScore196()
        t = 0.0
        for k in range(3):
            t = item(rs, t, (3 + 4 * k, 3), "extra50", 2.0, True)
        item(rs, t, (10, 9), "extra10", 2.0, True)
        self.assertEqual(rs.combo, "done")


class Robust(unittest.TestCase):
    def test_flicker_is_not_a_vanish(self):
        rs = fc.RoundScore196()
        t = frames(rs, 0.0, 2.0, {(10, 5): "extra10"})
        snake = ((10, 5), (9, 5), (8, 5))
        t = frames(rs, t, t + 0.2, {}, snake=snake)               # 0.2 s missing (under a misread head)
        frames(rs, t, t + 2.0, {(10, 5): "extra10"})
        self.assertEqual(rs.combo, "open")
        self.assertEqual(rs.x10_eaten, 0)

    def test_freeze_then_resume_judges_the_vanish(self):
        rs = fc.RoundScore196()
        t = frames(rs, 0.0, 2.0, {(10, 5): "extra50"})
        t += 1.4                                                    # display frozen: no good frames fed
        frames(rs, t, t + 0.6, {}, snake=((14, 5), (13, 5), (12, 5), (11, 5), (10, 5), (9, 5)))
        self.assertEqual(rs.x50_eaten, 1)

    def test_long_gap_closes_items_unjudged(self):
        rs = fc.RoundScore196()
        t = frames(rs, 0.0, 2.0, {(10, 5): "extra10"})
        t += 3.0                                                    # board lost for 3 s
        frames(rs, t, t + 1.0, {}, snake=((10, 5), (9, 5), (8, 5)))
        self.assertEqual(rs.combo, "open")

    def test_level_change_wipes_without_a_pickup_and_keeps_the_round(self):
        rs = fc.RoundScore196()
        t = item(rs, 0.0, (10, 5), "extra50", 2.0, True, level=1)
        t = frames(rs, t, t + 3.0, {(4, 4): "extra10"}, level=1)
        # the level ends: the next level's first frame, the start cell over the old item's cell
        frames(rs, t + 0.1, t + 2.0, {}, snake=((4, 4),), level=2)
        self.assertEqual(rs.combo, "open")
        self.assertEqual(rs.x50_eaten, 1)                           # kept across the level change
        self.assertEqual(rs.level, 2)

    def test_new_round_on_level_one_again(self):
        rs = fc.RoundScore196()
        t = 0.0
        for k in range(3):
            t = item(rs, t, (3 + 4 * k, 3), "extra50", 2.0, True, level=4)
        self.assertEqual(rs.combo, "late")                          # joined at level 4
        rs2 = fc.RoundScore196()
        t = frames(rs2, 0.0, 1.0, {}, level=1)
        t = frames(rs2, t, t + 1.0, {}, level=3)
        for k in range(3):
            t = item(rs2, t, (3 + 4 * k, 3), "extra50", 2.0, True, level=3)
        self.assertEqual(rs2.combo, "done")
        frames(rs2, t, t + 1.0, {}, level=1)                        # a new round without new_round()
        self.assertEqual(rs2.combo, "open")

    def test_joined_late_never_skips(self):
        rs = fc.RoundScore196()
        frames(rs, 0.0, 1.0, {}, snake=((5, 5), (4, 5), (3, 5), (2, 5), (1, 5)), level=1)
        self.assertEqual(rs.combo, "late")
        self.assertFalse(rs.skip_extra10())

    def test_lower_hud_misread_ignored(self):
        rs = fc.RoundScore196()
        t = frames(rs, 0.0, 1.0, {}, hud=300)
        t = frames(rs, t, t + 0.5, {}, hud=30)                      # a dropped digit
        frames(rs, t, t + 1.0, {}, hud=301)
        self.assertEqual(rs.hud, 301)
        self.assertEqual(rs.combo, "open")


class T10(unittest.TestCase):
    def eat_triples(self, rs, n, t=0.0, hud=None):
        for k in range(n):
            t = item(rs, t, (2 + (k % 9) * 2, 2 + (k // 9) * 2), "triple", 2.0, True)
        return t

    def test_ten_eaten(self):
        rs = fc.RoundScore196()
        t = self.eat_triples(rs, 9)
        self.assertFalse(rs.t10())
        self.eat_triples(rs, 1, t)
        self.assertTrue(rs.t10())
        self.assertEqual(rs.triples_spawned, 10)

    def test_hud_only_count_needs_the_board(self):
        rs = fc.RoundScore196()
        rs.hud_triples = 10
        self.eat_triples(rs, 8)
        self.assertFalse(rs.t10())                                  # a HUD x3 slip must not stop the meals
        rs2 = fc.RoundScore196()
        rs2.hud_triples = 10
        self.eat_triples(rs2, 9)
        self.assertTrue(rs2.t10())

    def test_spawned_ten_with_expired_ones(self):
        rs = fc.RoundScore196()
        t = self.eat_triples(rs, 8)
        t = item(rs, t, (15, 10), "triple", 8.0, False)             # expired
        t = frames(rs, t, t + 3.0, {(17, 10): "triple"})            # the 10th on the board
        self.assertFalse(rs.t10())
        frames(rs, t, t + 1.0, {})                                  # gone (expired)
        self.assertEqual(rs.triples_spawned, 10)
        self.assertTrue(rs.t10())

    def test_spawned_ten_but_too_few_eaten(self):
        rs = fc.RoundScore196()
        t = self.eat_triples(rs, 7)
        for k in range(3):
            t = item(rs, t, (3 + 4 * k, 11), "triple", 8.0, False)
        self.assertEqual(rs.triples_spawned, 10)
        self.assertFalse(rs.t10())


BODY = [(5, 5), (4, 5), (3, 5), (2, 5)]


class SkipPlanning(unittest.TestCase):
    def test_extra10_is_an_obstacle_while_skipped(self):
        p = fs.plan(21, 14, BODY, "r", food=[(12, 5)], items={(8, 5): "extra10"}, level=2, tick_s=0.17,
                    skip_kinds={"extra10"})
        self.assertEqual(p.mode, "route")
        self.assertEqual(p.kinds, ("food",))
        self.assertNotIn((8, 5), p.path)
        self.assertFalse(p.forced_skip)
        q = fs.plan(21, 14, BODY, "r", food=[(12, 5)], items={(8, 5): "extra10"}, level=2, tick_s=0.17)
        self.assertIn("extra10", q.kinds)                           # a normal target otherwise

    def test_extra50_and_triple_still_targets(self):
        p = fs.plan(21, 14, BODY, "r", food=[(12, 5)], items={(8, 8): "extra50"}, level=2, tick_s=0.17,
                    skip_kinds={"extra10"})
        self.assertEqual(p.kinds, ("extra50", "food"))

    def test_forced_eat_when_no_other_plan_is_safe(self):
        # a one-cell corridor along the top row (obstacles under it): the extra10 lies in the only way on
        obs = [(x, 1) for x in range(1, 20)]
        body = [(3, 0), (2, 0), (1, 0)]
        kw = dict(obstacles=obs, food=[(20, 6)], items={(6, 0): "extra10"}, level=2, tick_s=0.17)
        p = fs.plan(21, 14, body, "r", skip_kinds={"extra10"}, **kw)
        self.assertIsNotNone(p.direction)
        self.assertTrue(p.forced_skip, p.reason)
        self.assertIn("combo skip off", p.reason)
        self.assertIn((6, 0), p.path)


class Guard(unittest.TestCase):
    """Pins v19.6's fixed 8 s window: flow_simple.END_MEAL_TIGHT_V1912 off (v19.12: tests/test_flow_v1912)."""

    @classmethod
    def setUpClass(cls):
        cls._v1912 = fs.END_MEAL_TIGHT_V1912
        fs.END_MEAL_TIGHT_V1912 = False

    @classmethod
    def tearDownClass(cls):
        fs.END_MEAL_TIGHT_V1912 = cls._v1912

    def plan(self, clock, items=None, life=None, skip=(), food=((10, 5),), level=2):
        return fs.plan(21, 14, BODY, "r", food=list(food), items=items, level=level, tick_s=0.17, clock_left=clock,
                       life=life, skip_kinds=skip)

    def test_eight_second_window(self):
        for clock in (30.0, 9.5):
            self.assertEqual(self.plan(clock).mode, "route", clock)
        for clock in (8.5, 7.0, 4.0):                               # arrival 0.85 s later: inside 8 s
            p = self.plan(clock)
            self.assertTrue(p.reason.startswith("level end: no meal"), (clock, p.reason))
            self.assertEqual(p.direction, "r")                      # straight on while the tail path holds
        self.assertEqual(self.plan(5.0, level=5).mode, "route")    # not in level 5

    def test_food_eaten_while_an_item_holds_the_slot(self):
        its = {(3, 10): "extra10"}
        p = self.plan(7.0, items=its, life={(3, 10): 6.0}, skip={"extra10"})
        self.assertEqual(p.mode, "route")                          # the skipped extra10 is still up: no card
        self.assertEqual(p.kinds, ("food",))
        q = self.plan(7.0, items=its, life={(3, 10): 0.5}, skip={"extra10"})
        self.assertTrue(q.reason.startswith("level end: no meal"), q.reason)    # it expires before the meal

    def test_item_taken_food_after_it_dropped(self):
        p = self.plan(7.0, items={(8, 8): "triple"}, life={(8, 8): 6.0})
        self.assertEqual(p.targets, ((8, 8),))
        self.assertEqual(p.kinds, ("triple",))

    def test_switch_off_is_v195(self):
        old = fs.END_MEAL_V196
        fs.END_MEAL_V196 = False
        try:
            self.assertEqual(self.plan(7.0).mode, "route")          # 3.5 s window
            p = self.plan(3.0, items={(3, 10): "extra10"}, life={(3, 10): 6.0}, skip={"extra10"})
            self.assertTrue(p.reason.startswith("level end: no meal"), p.reason)
        finally:
            fs.END_MEAL_V196 = old


class ClockFallback(unittest.TestCase):
    def setUp(self):
        from arena_bot.controller import Controller
        self.o = Controller.__new__(Controller)
        self.o.timing = SimpleNamespace(level_t0=100.0, level_t0_lv=2, level_t0_hud=True, level_t0_first=10.0,
                                        level_t0_fresh=True)

    def test_level_start_fallback_when_the_hud_never_read(self):
        o = self.o
        o.flow_hud_hint = {"time_left": None, "level": 2}
        # 90 s level, banner 2.5 s, margin 1 s: at 100 + 2.5 + 80 s, 9 s are left
        self.assertAlmostEqual(o._v192_clock_left(182.5, 2), 9.0)
        self.assertAlmostEqual(o._v192_clock_left(190.0, 2), 1.5)
        self.assertIsNone(o._v192_clock_left(182.5, 3))             # another level: unknown

    def test_hud_anchor_outlives_the_stale_hint(self):
        o = self.o
        o.flow_hud_hint = {"time_left": 20.0, "level": 2}
        self.assertEqual(o._v192_clock_left(150.0, 2), 20.0)
        o.flow_hud_hint = {"time_left": None, "level": 2}
        self.assertAlmostEqual(o._v192_clock_left(152.0, 2), 18.0)  # v19.2's 3 s hold
        self.assertAlmostEqual(o._v192_clock_left(163.0, 2), 7.0)   # v19.6: the anchored level end
        self.assertAlmostEqual(o._v192_clock_left(169.0, 2), 1.0)

    def test_level_one_joined_mid_way_is_unknown(self):
        o = self.o
        o.timing = SimpleNamespace(level_t0=100.0, level_t0_lv=1, level_t0_hud=False, level_t0_first=100.0,
                                   level_t0_fresh=False)
        o.flow_hud_hint = {}
        self.assertIsNone(o._v192_clock_left(150.0, 1))
        o.timing.level_t0_fresh = True
        self.assertAlmostEqual(o._v192_clock_left(150.0, 1), 9.0)   # 60 - 50 - 1

    def test_switch_off_is_v195(self):
        o = self.o
        o.CLOCK_FALLBACK_V196 = False
        o.flow_hud_hint = {"time_left": None, "level": 2}
        self.assertIsNone(o._v192_clock_left(182.5, 2))


class Survive(unittest.TestCase):
    # T10 survive applies from flow_simple.T10_MIN_LEN_V196 (8) cells: a folded 9-cell body, head (5,5) going right
    LONG = [(5, 5), (4, 5), (3, 5), (2, 5), (1, 5), (1, 6), (2, 6), (3, 6), (4, 6)]

    def test_food_is_not_eaten(self):
        p = fs.plan(21, 14, self.LONG, "r", food=[(8, 5)], level=4, tick_s=0.16, survive=True)
        self.assertNotIn((8, 5), p.path[:3])
        self.assertTrue(p.reason.startswith("T10 survive"), p.reason)
        self.assertTrue(p.safe)

    def test_triple_still_a_target_others_not(self):
        p = fs.plan(21, 14, self.LONG, "r", food=[(12, 5)], items={(5, 9): "triple", (9, 2): "extra50"}, level=4,
                    tick_s=0.16, survive=True)
        self.assertEqual(p.kinds, ("triple",))
        self.assertNotIn((9, 2), p.path)

    def test_eats_when_it_is_the_only_safe_move(self):
        obs = [(x, 1) for x in range(1, 20)]
        body = [(3, 0), (2, 0), (1, 0)]
        old = fs.T10_MIN_LEN_V196
        fs.T10_MIN_LEN_V196 = 0                      # the forced-eat path itself, below the minimum length too
        try:
            p = fs.plan(21, 14, body, "r", obstacles=obs, food=[(6, 0)], level=4, tick_s=0.16, survive=True)
        finally:
            fs.T10_MIN_LEN_V196 = old
        self.assertIsNotNone(p.direction)
        self.assertIn("T10 survive off", p.reason)

    def test_short_snake_does_not_survive_into_a_dead_end(self):
        # sim seed 109 L5: length 1 after T10, straight along the bottom row into the corner sealed by the bar (20,12)
        obs = frozenset({(20, 11), (18, 4), (20, 8), (19, 4), (9, 9), (6, 9), (20, 10), (7, 9), (16, 2), (8, 9),
                         (17, 2), (20, 9), (18, 2), (20, 12), (16, 4), (17, 4)})
        for snake in (((16, 13),), ((16, 13), (15, 13)), tuple((16 - i, 13) for i in range(7))):
            p = fs.plan(21, 14, snake, "r", gap=2, obstacles=obs, food=[(4, 8)], level=5, tick_s=0.146, survive=True)
            self.assertFalse(p.reason.startswith("T10"), p.reason)
            self.assertEqual(p.mode, "route", p.reason)
        p = fs.plan(21, 14, self.LONG, "r", food=[(8, 5)], level=4, tick_s=0.16, survive=True)
        self.assertGreaterEqual(len(self.LONG), fs.T10_MIN_LEN_V196)
        self.assertTrue(p.reason.startswith("T10 survive"), p.reason)


class ControllerModes(unittest.TestCase):
    def setUp(self):
        from arena_bot.controller import Controller
        self.o = Controller.__new__(Controller)
        self.o.flow_planner = SimpleNamespace()

    def test_modes_follow_the_round_state(self):
        o = self.o
        rs = o._v196_round()
        self.assertIs(o._v196_round(), rs)                          # one object per planner (round)
        self.assertIs(o.flow_planner.round196, rs)
        self.assertEqual(o._v196_modes({}), (frozenset({"extra10"}), False))
        t = 0.0
        for k in range(3):
            t = item(rs, t, (3 + 4 * k, 3), "extra50", 2.0, True)
        self.assertEqual(o._v196_modes({}), (frozenset(), False))
        for k in range(10):
            t = item(rs, t, (2 + (k % 9) * 2, 9 + (k // 9) * 2), "triple", 2.0, True)
        # v19.10 tree (was v19.9, v19.8, survive after T10): D1 PLAY_ON_V199 drops the T10 survive mode
        self.assertEqual(o._v196_modes({}), (frozenset(), o.T10_SURVIVE_V196 and not o.PLAY_ON_V199))

    def test_switches_off(self):
        o = self.o
        o.COMBO50_V196 = False
        o.T10_SURVIVE_V196 = False
        self.assertEqual(o._v196_modes({}), (frozenset(), False))

    def test_new_planner_new_round(self):
        o = self.o
        rs = o._v196_round()
        rs.late = True
        o.flow_planner = SimpleNamespace()                          # runtime.new_round builds a new controller
        self.assertEqual(o._v196_round().combo, "open")


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------- completion fixes
class PostFreezeTickRel(unittest.TestCase):
    def ctl(self, tick_ms, fz, gap, on=True):
        from arena_bot.controller import Controller
        o = Controller.__new__(Controller)
        o.POSTFREEZE_TICKREL_V196 = on
        o.timing = SimpleNamespace(tick_ms=tick_ms, phase_arrival=lambda: 0.5, _last_state=None)
        o._flow_fz_ep_s = fz
        o._v192_fz_t = 10.0 - gap
        o._v194_begin(None, 10.0)
        return getattr(o, "_v194", None)

    def test_135611_still_engages(self):
        self.assertIsNotNone(self.ctl(119.0, 0.097, 0.035))     # boosted L3: 0.132 >= 0.089
        self.assertIsNotNone(self.ctl(170.0, 0.097, 0.035))     # 0.132 >= 0.1275

    def test_micro_stall_stays_out(self):
        self.assertIsNone(self.ctl(170.0, 0.05, 0.03))
        self.assertIsNone(self.ctl(119.0, 0.04, 0.03))

    def test_switch_off_is_the_flat_gate(self):
        self.assertIsNone(self.ctl(119.0, 0.097, 0.035, on=False))
        self.assertIsNotNone(self.ctl(170.0, 0.12, 0.03, on=False))


class LateFatalLead(unittest.TestCase):
    def test_lead(self):
        from arena_bot import flow_timing as ft
        t = ft.FlowTiming(use_store=False)
        t._tick = 170.0
        t._latency = 100.0
        open_ = t.lead_target_ms()
        lf = t.lead_target_ms(late_fatal=True)
        self.assertAlmostEqual(lf, min(t.lead_open_ms() + ft.LEAD_LATE_FATAL_EXTRA_MS, 170.0 + 100.0 - 20.0))
        self.assertGreater(lf, open_)
        self.assertLessEqual(lf - open_, ft.LEAD_LATE_FATAL_EXTRA_MS + 1e-9)
        t._tick = 100.0
        t._latency = 60.0                                       # fast tick, fast pipeline: capped, never below open
        self.assertGreaterEqual(t.lead_target_ms(late_fatal=True), t.lead_open_ms())
        self.assertLessEqual(t.lead_target_ms(late_fatal=True), max(t.lead_open_ms(), 140.0))

    def test_controller_switch(self):
        from arena_bot.controller import Controller
        self.assertTrue(hasattr(Controller, "LATE_FATAL_AIM_V196"))
        self.assertFalse(Controller.V192_LATE_FATAL_AIM)


class LightningEnd(unittest.TestCase):
    def timing(self):
        from arena_bot import flow_timing as ft
        t = ft.FlowTiming(use_store=False)
        t.SPEED_DETECT_V196 = True
        t._tick = 170.0
        t.expect_speed(1.43, 100.0, 5.05)
        return t

    def test_fallback(self):
        from arena_bot import flow_items as fi
        self.assertEqual(fi.speed_effect(), (1.43, 5.05))
        old = fi.SPEED_END_V196
        fi.SPEED_END_V196 = False
        try:
            self.assertEqual(fi.speed_effect(), (1.43, 4.75))
        finally:
            fi.SPEED_END_V196 = old

    def test_slow_interval_ends_the_boost(self):
        t = self.timing()
        fast = t._tick
        t._speed_end_detect(fast, 104.5)                        # still fast
        self.assertIsNotNone(t._speed_revert)
        t._speed_end_detect(fast * 1.43, 104.2)                 # too soon after the pickup
        self.assertIsNotNone(t._speed_revert)
        t._speed_end_detect(fast * 1.43 * 2.0, 104.5)           # a stall, not a tick
        self.assertIsNotNone(t._speed_revert)
        t._speed_end_detect(fast * 1.40, 104.6)
        self.assertIsNotNone(t._speed_revert)                   # one slow interval is not enough
        t._speed_end_detect(fast * 1.42, 104.75)
        self.assertIsNone(t._speed_revert)
        self.assertGreater(t._tick, fast * 1.3)
        self.assertEqual(t.speed_end_detected, 1)

    def test_class_default_off(self):
        from arena_bot import flow_timing as ft
        from arena_bot.controller import Controller
        self.assertFalse(ft.FlowTiming.SPEED_DETECT_V196)
        self.assertEqual(Controller._V18A_TIMING["SPEED_END_DETECT_V196"], "SPEED_DETECT_V196")
        self.assertTrue(Controller.SPEED_END_DETECT_V196)


class PostMealMargin(unittest.TestCase):
    def test_meal_time_recorded(self):
        from arena_bot.controller import Controller
        o = Controller.__new__(Controller)
        o._now = 12.5
        o._flow_prev_food = frozenset({(6, 5)})
        o._flow_score_update(SimpleNamespace(snake=((5, 5), (4, 5)), food=frozenset({(9, 9)})))
        self.assertEqual(o._v196_meal_t, 12.5)          # the food moved before the drawn head reached its cell
        o._now = 13.0
        o._flow_score_update(SimpleNamespace(snake=((6, 5), (5, 5)), food=frozenset({(9, 9)})))
        self.assertEqual(o._v196_meal_t, 12.5)          # the same food: no new meal
        self.assertTrue(Controller.POSTMEAL_MARGIN_V196 in (True, False))

    def test_extra_growth_rejects_the_exact_margin_route(self):
        # the head must enter the old tail's cell exactly when it frees: with one more growth it is not free in time
        body = [(5, 5), (5, 6), (4, 6), (4, 5), (4, 4), (5, 4)]
        free0 = fs._free_step(tuple(body), 0)
        free1 = fs._free_step(tuple(body), 1)
        self.assertEqual(free1[(5, 4)], free0[(5, 4)] + 1)


class AfterDeathEscape(unittest.TestCase):
    def ctl(self, on=True):
        from arena_bot.controller import Controller
        o = Controller.__new__(Controller)
        o.AFTER_DEATH_ESCAPE_V196 = on
        o.timing = SimpleNamespace(frame_ms=33.0)
        o._v195_grid = lambda ep: [0.0, 0.1, 0.2, 0.3, 0.4]
        o._v195_lead = lambda: 0.1
        return o

    def send(self, o, now):
        p = SimpleNamespace(reason="r", direction="u")
        return o._v195_send(None, now, False, {"esc": None}, None, p, ((5, 5),), "r", 1, True,
                            None, None, 0, "r", "r", 2, None, {}, None)

    def test_no_escape_after_the_hold(self):
        # target = g[2] + 0.12 - 0.1 = 0.22; at 0.6 the key would land well past the hold
        d = self.send(self.ctl(), 0.6)
        self.assertIsNone(d.plan)
        self.assertIn("server hold at (5, 5) is over", d.reason)

    def test_timed_escape_untouched(self):
        d = self.send(self.ctl(), 0.0)
        self.assertIn("timed into the server hold", d.reason)

    def test_172405_late_landing_into_the_bar(self):
        # 'l' planned at (15,4); the drawn head went on up to (15,3); left of it is the bar (14,3): a death hold
        o = self.ctl()
        board = fs.Board(21, 14, {(14, 1), (14, 2), (14, 3)})
        body = ((15, 3), (15, 4), (15, 5), (15, 6), (16, 6))
        o._v196_lastkey = ("l", (15, 4), 370.713)
        self.assertTrue(o._v196_late_death(body, board, 371.47))
        self.assertFalse(o._v196_late_death(body, board, 372.0))           # too old
        o._v196_lastkey = ("r", (15, 4), 370.713)
        self.assertFalse(o._v196_late_death(body, board, 371.47))          # its late turn is free
        o._v196_lastkey = ("l", (15, 4), 370.713)
        turned = ((14, 4), (15, 4), (15, 5), (15, 6), (16, 6))
        self.assertFalse(o._v196_late_death(turned, board, 371.47))        # it landed at its cell
        p = SimpleNamespace(reason="r", direction="u")
        d = o._v195_send(None, 371.47, False, {"esc": None}, None, p, ((15, 0),), "u", 1, True,
                         board, body, 0, "u", "u", 2, None, {}, None)
        self.assertIn("landed late into a fatal cell", d.reason)


class OutsideInput(unittest.TestCase):
    def ctl(self):
        from arena_bot.controller import Controller
        o = Controller.__new__(Controller)
        o.flow_planner = SimpleNamespace()
        o.kind = "flow"
        return o

    def walk(self, o, cells, t0=0.0):
        for k, c in enumerate(cells):
            o._v196_outside(SimpleNamespace(snake=(c,)), t0 + 0.17 * k)

    def test_turn_without_a_key_is_logged(self):
        o = self.ctl()
        self.walk(o, [(5, 5), (6, 5), (7, 5), (7, 6)])
        self.assertEqual(getattr(o, "flow_v196_outside", 0), 1)

    def test_turn_with_a_key_is_not(self):
        o = self.ctl()
        o._v196_keys().append((0.3, "d"))
        self.walk(o, [(5, 5), (6, 5), (7, 5), (7, 6)])
        self.assertEqual(getattr(o, "flow_v196_outside", 0), 0)
        self.assertEqual(len(o.flow_planner.keys196), 1)        # kept on the round's planner


class LenConfirm(unittest.TestCase):
    """LEN_CONFIRM_V196: a +1 without a meal needs 2 consecutive frames."""

    def _o(self):
        from arena_bot.controller import Controller
        o = Controller.__new__(Controller)
        o._flow_level = lambda: 4
        return o

    @staticmethod
    def _st(n, food=((20, 1),)):
        return SimpleNamespace(snake=tuple((x, 5) for x in range(n + 2, 2, -1)), food=frozenset(food))

    def test_one_frame_blip_ignored(self):
        o = self._o()
        t = 10.0
        for _ in range(3):
            o._flow_length_update(self._st(35), t); t += 0.04
        self.assertEqual(o._flow_length_update(self._st(36), t), -1)   # 36 seen once: still 35
        self.assertEqual(o._flow_len_est, 35)
        self.assertEqual(o._flow_length_update(self._st(35), t + 0.04), 0)
        self.assertEqual(o._flow_len_est, 35)                          # not held for 3 s

    def test_two_frames_accepted(self):
        o = self._o()
        for k in range(3):
            o._flow_length_update(self._st(35), 10.0 + 0.04 * k)
        o._flow_length_update(self._st(36), 10.2)
        self.assertEqual(o._flow_length_update(self._st(36), 10.24), 0)
        self.assertEqual(o._flow_len_est, 36)

    def test_switch_off_takes_it_at_once(self):
        o = self._o()
        o.LEN_CONFIRM_V196 = False
        for k in range(3):
            o._flow_length_update(self._st(35), 10.0 + 0.04 * k)
        o._flow_length_update(self._st(36), 10.2)
        self.assertEqual(o._flow_len_est, 36)
        self.assertEqual(o._flow_length_update(self._st(35), 10.24), 1)   # held: the phantom cell

    def test_meal_counts_at_once(self):
        o = self._o()
        head = (37, 5)
        for k in range(3):
            o._flow_length_update(self._st(35, food=((38, 5),)), 10.0 + 0.04 * k)
        st = SimpleNamespace(snake=((38, 5),) + self._st(35).snake, food=frozenset({(1, 1)}))
        o._flow_length_update(st, 10.2)
        self.assertEqual(o._flow_len_est, 36)
        self.assertTrue(head in self._st(35).snake)
