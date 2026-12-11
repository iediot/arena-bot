"""Snake v10: no tight double turns when a safe alternative exists, level-1 send slack at faster ticks, safety mode
for long snakes and high levels. Each test fails with its change switched off."""
import unittest
from types import SimpleNamespace

from arena_bot import flow_timing
from arena_bot.controller import Controller
from arena_bot.flow_planner import FlowPlanner
from arena_bot.model import Direction, GameState
from arena_bot.planner import _grid_of

D = Direction


class TightTurnTests(unittest.TestCase):
    def tearDown(self):
        FlowPlanner.AVOID_TIGHT = True

    def u_state(self):
        # heading right; the food sits above the neck: the shortest path is up then left, a one-wide U whose second
        # key reverses the heading before the first turn lands
        return GameState(21, 14, ((5, 5), (4, 5), (3, 5)), frozenset([(4, 4)]), frozenset(), D.RIGHT, False)

    def test_one_wide_u_is_avoided(self):
        p = FlowPlanner().choose(self.u_state())
        self.assertEqual(p.direction, D.RIGHT, p.reason)
        self.assertFalse(FlowPlanner()._tight(_grid_of(self.u_state()), (5, 5), D.RIGHT, p.path))

    def test_switch_off_takes_the_u(self):
        FlowPlanner.AVOID_TIGHT = False
        p = FlowPlanner().choose(self.u_state())
        self.assertEqual(p.direction, D.UP)
        self.assertTrue(FlowPlanner()._tight(_grid_of(self.u_state()), (5, 5), D.RIGHT, p.path))

    def test_turn_into_the_wall_then_forced_turn_is_tight(self):
        g = _grid_of(GameState(21, 14, ((14, 12),), frozenset(), frozenset(), D.LEFT, False))
        self.assertTrue(FlowPlanner()._tight(g, (14, 12), D.LEFT, ((14, 13), (13, 13))))
        self.assertFalse(FlowPlanner()._tight(g, (14, 12), D.LEFT, ((13, 12), (12, 12))))

    def test_edge_food_is_entered_last(self):
        st = GameState(21, 14, ((14, 12), (15, 12), (16, 12)), frozenset([(12, 13)]), frozenset(), D.LEFT, False)
        self.assertEqual(FlowPlanner().choose(st).direction, D.LEFT)
        FlowPlanner.AVOID_TIGHT = False
        sf, FlowPlanner.STRAIGHT_FIRST = FlowPlanner.STRAIGHT_FIRST, False     # v14 tie-break pinned off here
        try:
            self.assertEqual(FlowPlanner().choose(st).direction, D.DOWN)
        finally:
            FlowPlanner.STRAIGHT_FIRST = sf

    def test_unavoidable_u_still_plans(self):
        # boxed in: the only way to the food is the U
        obs = frozenset({(6, 5), (6, 4), (5, 3), (4, 3), (3, 4), (5, 6), (4, 6)})
        st = GameState(21, 14, ((5, 5), (4, 5), (3, 5)), frozenset([(4, 4)]), obs, D.RIGHT, False)
        p = FlowPlanner().choose(st)
        self.assertEqual(p.direction, D.UP, p.reason)


class AbsSlackTests(unittest.TestCase):
    def tearDown(self):
        flow_timing.FlowTiming.ABS_SLACK = True

    def timing(self, tick):
        t = flow_timing.FlowTiming(seed_tick_ms=tick)       # 60 ms frames until measured
        return t

    def test_fast_tick_keeps_level_one_slack(self):
        t = self.timing(165.0)
        t.last_slack_ms = 140.0         # fractional target 0.62 x 165 = 102 ms would wait (140 > 102 + 30)
        self.assertFalse(t.should_wait(0.0))
        flow_timing.FlowTiming.ABS_SLACK = False
        self.assertTrue(t.should_wait(0.0))

    def test_level_one_tick_unchanged(self):
        for slack in (100.0, 140.0, 149.0, 150.0, 160.0):
            t = self.timing(192.0)
            t.last_slack_ms = slack
            a = t.should_wait(0.0)
            flow_timing.FlowTiming.ABS_SLACK = False
            self.assertEqual(a, t.should_wait(0.0), slack)
            flow_timing.FlowTiming.ABS_SLACK = True

    def test_capped_below_the_tick(self):
        t = self.timing(150.0)
        t.last_slack_ms = 0.85 * 150.0 + 31.0
        self.assertTrue(t.should_wait(0.0, wall_ahead=True))


class SafetyTests(unittest.TestCase):
    def setUp(self):
        Controller.FLOW_SAFETY = True

    def tearDown(self):
        Controller.FLOW_SAFETY = False

    def state(self):
        return GameState(21, 14, ((5, 5), (4, 5), (3, 5)), frozenset([(9, 5)]), frozenset(), D.RIGHT, False)

    def test_safety_mode_declines_a_meal_without_room(self):
        fp = FlowPlanner()
        fp.choose(self.state())
        self.assertEqual(fp.last_mode, "food")
        fp._roomy = lambda *a: False
        fp.choose(self.state())
        self.assertEqual(fp.last_mode, "food")            # safety off: room is not checked
        fp.safety = True
        fp.choose(self.state())
        self.assertEqual(fp.last_mode, "tail")

    def test_room_is_area_against_length(self):
        # a 4x3 pocket closed by obstacles: 12 cells, fewer than 1.5 x 9 even once the tail has moved
        obs = frozenset({(4, y) for y in range(3)} | {(x, 3) for x in range(5)})
        g = _grid_of(GameState(21, 14, ((0, 0),), frozenset(), obs, D.RIGHT, False))
        body = ((1, 2), (0, 2), (0, 1), (1, 1), (2, 1), (3, 1), (3, 0), (2, 0), (1, 0))
        self.assertFalse(FlowPlanner()._roomy(g, body, 0, 1))
        self.assertTrue(FlowPlanner()._roomy(g, body[:3], 0, 1))

    def test_controller_turns_safety_on_by_level_or_length(self):
        c = Controller.__new__(Controller)
        st = SimpleNamespace(snake=[(0, 0)] * 5)
        c.flow_hud_hint = {"level": 3}
        self.assertTrue(c.FLOW_SAFETY and c._flow_safety(st))
        c.flow_hud_hint = {"level": 2}
        self.assertFalse(c._flow_safety(st))
        self.assertTrue(c._flow_safety(SimpleNamespace(snake=[(0, 0)] * 16)))

    def test_controller_passes_safety_and_resets_it(self):
        seen = []

        class P:
            hidden_tail = 0
            safety = False

            def choose(self, st):
                seen.append(self.safety)
                return SimpleNamespace(direction=D.RIGHT, reason="x")

        c = Controller.__new__(Controller)
        c.flow_planner = P()
        c.FLOW_ITEMS = False
        c.tracker = SimpleNamespace(last_detection=None)
        c.state = GameState(21, 14, ((3, 3),), frozenset(), frozenset(), D.RIGHT, False)
        c.flow_hud_hint = {"level": 4}
        c._choose_flow(c.state)
        Controller.FLOW_SAFETY = False
        c._choose_flow(c.state)
        self.assertEqual(seen, [True, False])
        self.assertFalse(c.flow_planner.safety)


if __name__ == "__main__":
    unittest.main()


INTRO_SNAKE = ((13, 5), (12, 5), (11, 5), (10, 5), (9, 5), (8, 5), (7, 5), (6, 5), (5, 5))


class IntroAnimationTests(unittest.TestCase):
    """The page's intro animation was read as a board and played (fake rounds 061828 and 070510)."""

    def tearDown(self):
        Controller.FLOW_INTRO_GUARD = True

    def ctrl(self, hint):
        c = Controller(None, kind="flow", tracker=SimpleNamespace(last_detection=None), input_delay_ms=0)
        if c.timing is not None:
            c.timing.store = None
        c.flow_hud_hint = hint
        return c

    def decide(self, c, snake, now=5.0):
        from arena_bot.vision import Observation
        st = GameState(21, 14, snake, frozenset([(18, 2)]), frozenset(), D.RIGHT, False, timestamp=now)
        return c._process_observation(Observation(st, "ok"), now)

    def test_long_snake_without_hud_is_ignored(self):
        d = self.decide(self.ctrl({"score": None, "time_left": None, "level": None, "hud_live": True}), INTRO_SNAKE)
        self.assertIn("Intro animation", d.reason)
        self.assertIsNone(d.plan)

    def test_switch_off_plays_it(self):
        Controller.FLOW_INTRO_GUARD = False
        d = self.decide(self.ctrl({"score": None, "time_left": None, "level": None, "hud_live": True}), INTRO_SNAKE)
        self.assertNotIn("Intro animation", d.reason)

    def test_real_game_is_played(self):
        for hint, snake in (({"score": 120, "level": 2, "hud_live": True}, INTRO_SNAKE),     # HUD present
                            ({"hud_live": True}, ((5, 6),)),                                 # a round starts at 1
                            ({"hud_live": False}, INTRO_SNAKE),                              # no working reader
                            ({}, INTRO_SNAKE)):
            d = self.decide(self.ctrl(hint), snake)
            self.assertNotIn("Intro animation", d.reason, hint)

    def test_short_hud_outage_mid_round_is_played(self):
        c = self.ctrl({"score": 300, "hud_live": True})
        self.decide(c, INTRO_SNAKE, now=5.0)
        c.flow_hud_hint = {"hud_live": True}
        self.assertNotIn("Intro animation", self.decide(c, INTRO_SNAKE, now=9.0).reason)
        self.assertIn("Intro animation", self.decide(c, INTRO_SNAKE, now=16.0).reason)

    def test_feed_sets_hud_live(self):
        from arena_bot import flow_hud
        hud = SimpleNamespace(poll=lambda *a: None, hints=lambda now: {"score": None}, reads=3, disabled=False,
                              last_logged=None, last_raw={}, errors=0, capture_errors=0)
        c = SimpleNamespace(flow_planner=None)
        flow_hud.feed_flow_hud(hud, None, None, c, now=1.0)
        self.assertTrue(c.flow_hud_hint["hud_live"])
        hud.reads = 0
        flow_hud.feed_flow_hud(hud, None, None, c, now=2.0)
        self.assertFalse(c.flow_hud_hint["hud_live"])
