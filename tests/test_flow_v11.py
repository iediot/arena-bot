"""Snake v11: robust turns next to the body (no turn whose straight continuation is a dead end when a second turn
must follow at once), item detours that count the real food's growth, and the freeze ending when the snake moves.
Each test fails with its change switched off."""
import unittest
from types import SimpleNamespace

from arena_bot.controller import Controller
from arena_bot.flow_planner import FlowPlanner
from arena_bot.model import Direction, GameState, Plan
from arena_bot.planner import _grid_of

D = Direction

# Live v8 064043 (L4, 131 216 points) at 321.53 s: heading left at (15,12) after eating; up into (15,11) needs a left
# turn on the very next tick, because (15,10) is a pocket between a bar and the body.
BODY = ((15, 12), (16, 12), (16, 11), (16, 10), (16, 9), (15, 9), (14, 9), (13, 9), (12, 9), (12, 8), (12, 7), (11, 7),
        (10, 7), (9, 7), (9, 6), (9, 5), (10, 5), (10, 4), (10, 3))
BARS = frozenset({(12, 10), (13, 10), (14, 10), (18, 3), (18, 10), (19, 3), (19, 10), (20, 3), (20, 10)})
PATH = ((15, 11), (14, 11), (13, 11), (12, 11), (11, 11), (11, 10), (11, 9), (11, 8))


def live_state(food=((7, 5),)):
    return GameState(21, 14, BODY, frozenset(food), BARS, D.LEFT, False)


class FragileTurnTests(unittest.TestCase):
    def tearDown(self):
        FlowPlanner.FRAGILE = True

    def test_turn_beside_a_pocket_is_tight(self):
        st = live_state()
        g = _grid_of(st)
        fp = FlowPlanner()
        self.assertTrue(fp._tight_body(g, BODY, st.food, D.LEFT, PATH, 1))
        self.assertFalse(fp._tight(g, BODY[0], D.LEFT, PATH))           # v10 saw only walls and bars

    def test_fragile_move(self):
        st = live_state()
        g = _grid_of(st)
        fp = FlowPlanner()
        self.assertTrue(fp._fragile_move(g, BODY, 0, st.food, D.LEFT, D.UP, 1))
        self.assertFalse(fp._fragile_move(g, BODY, 0, st.food, D.LEFT, D.LEFT, 1))   # straight is never fragile

    def test_tail_chase_prefers_a_robust_move(self):
        st = GameState(21, 14, ((10, 6), (9, 6), (8, 6), (7, 6)), frozenset(), frozenset(), D.RIGHT, False)
        first = FlowPlanner().choose(st).direction
        fp = FlowPlanner()
        fp._fragile_move = lambda grid, body, p, food, heading, d, growth: d == first
        self.assertNotEqual(fp.choose(st).direction, first)
        FlowPlanner.FRAGILE = False
        fp2 = FlowPlanner()
        fp2._fragile_move = fp._fragile_move
        self.assertEqual(fp2.choose(st).direction, first)


class ItemGrowthTests(unittest.TestCase):
    def tearDown(self):
        Controller.FLOW_ITEM_GROWTH = True

    def ctrl(self, safe):
        c = Controller.__new__(Controller)
        c._flow_item_path_safe = lambda fp, st, cell, plan: safe
        c.timing = None
        c._now = 1.0
        c.flow_item_tracker = None
        c.FLOW_ITEM_ROUTE_BACK = False
        return c

    def run_item(self, c):
        import arena_bot.flow_items as fi
        fp = SimpleNamespace(choose_item=lambda st, cell: Plan(D.UP, ((5, 4),), "food"), last_mode="food")
        st = GameState(21, 14, ((5, 5), (4, 5)), frozenset([(9, 9)]), frozenset(), D.RIGHT, False)
        old = fi.choose_target
        fi.choose_target = lambda *a, **k: ((5, 3), "extra10", 10, 2)
        try:
            return c._choose_flow_item(fp, st, {(5, 3): "extra10"})
        finally:
            fi.choose_target = old

    def test_unsafe_with_the_real_food_is_dropped(self):
        self.assertIsNone(self.run_item(self.ctrl(False)))
        self.assertIsNotNone(self.run_item(self.ctrl(True)))
        Controller.FLOW_ITEM_GROWTH = False
        self.assertIsNotNone(self.run_item(self.ctrl(False)))

    def test_replay_uses_the_real_food(self):
        # heading up at (9,5); the detour crosses the real food at (8,5) and then enters (7,5) just as the tail leaves
        # it: with the growth from that food the body is still there
        body = ((9, 5), (9, 6), (8, 6), (7, 6), (7, 5), (7, 4))
        plan = Plan(D.LEFT, ((8, 5), (7, 5), (6, 5)), "food")
        c = Controller.__new__(Controller)
        fp = FlowPlanner()
        with_food = GameState(21, 14, body, frozenset([(8, 5)]), frozenset(), D.UP, False)
        without = GameState(21, 14, body, frozenset(), frozenset(), D.UP, False)
        self.assertFalse(c._flow_item_path_safe(fp, with_food, (6, 5), plan))
        self.assertTrue(c._flow_item_path_safe(fp, without, (6, 5), plan))


class FreezeTests(unittest.TestCase):
    def tearDown(self):
        Controller.FLOW_FREEZE_MOVE = True

    def ctrl(self):
        Controller.FLOW_TIMING = "v2"
        c = Controller(None, kind="flow", tracker=SimpleNamespace(last_detection=None), input_delay_ms=0)
        c.timing.store = None
        c.flow_hud_hint = {"score": 10, "level": 2, "hud_live": True}
        return c

    def decide(self, c, head, now):
        from arena_bot.vision import Observation
        x, y = head
        st = GameState(21, 14, ((x, y), (x - 1, y), (x - 2, y)), frozenset([(2, 12)]), frozenset(), D.RIGHT, False,
                       timestamp=now)
        return c._process_observation(Observation(st, "ok"), now)

    def test_freeze_ends_when_the_snake_moves(self):
        c = self.ctrl()
        self.decide(c, (8, 5), 1.0)
        c.timing.expect_freeze(1.1, 5.0)
        self.assertIn("Frozen", self.decide(c, (8, 5), 1.3).reason)
        d = self.decide(c, (9, 5), 2.0)
        self.assertNotIn("Frozen", d.reason)
        self.assertFalse(c.timing.frozen(2.0))

    def test_switch_off_waits_out_the_window(self):
        Controller.FLOW_FREEZE_MOVE = False
        c = self.ctrl()
        self.decide(c, (8, 5), 1.0)
        c.timing.expect_freeze(1.1, 5.0)
        self.decide(c, (8, 5), 1.3)
        self.assertIn("Frozen", self.decide(c, (9, 5), 2.0).reason)



# v14 changed the item policy (8 s lifetime, target tiers, triple must-take); these tests pin the earlier policy.
_V14_ITEM_SWITCHES = ("LIFETIME_V14", "ITEM_TIERS", "TRIPLE_V14", "ITEMS_V14", "TARGET_KEEP")
_v14_saved = {}


def setUpModule():
    from arena_bot import flow_items as _fi
    for _n in _V14_ITEM_SWITCHES:
        _v14_saved[_n] = getattr(_fi, _n)
        setattr(_fi, _n, False)


def tearDownModule():
    from arena_bot import flow_items as _fi
    for _n, _v in _v14_saved.items():
        setattr(_fi, _n, _v)


if __name__ == "__main__":
    unittest.main()
