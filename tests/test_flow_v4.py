"""Snake v4 changes, one test group per change (each fails with the change switched off or absent)."""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")

from arena_bot import flow_items  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_items import ItemTracker, choose_target, triple_value  # noqa: E402
from arena_bot.flow_planner import FlowPlanner  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.model import Direction, GameState  # noqa: E402


def gs(snake, food=(), direction=Direction.RIGHT, obstacles=(), w=21, h=14):
    return GameState(w, h, tuple(snake), frozenset(food), frozenset(obstacles), direction, False)


def manhattan_dist(state):
    head = state.snake[0]
    return lambda c: abs(c[0] - head[0]) + abs(c[1] - head[1])


class TripleValueTests(unittest.TestCase):
    """The triple multiplies the score by 3 (29/29 live pickups): it is worth 2 x the score."""

    def setUp(self):
        flow_items.TRIPLE_MUST_TAKE = False     # the value rule alone (v5 adds the must-take rule on top)

    def tearDown(self):
        flow_items.TRIPLE_FROM_SCORE = True
        flow_items.TRIPLE_MUST_TAKE = True

    def test_far_triple_beats_near_food_with_a_score(self):
        s = gs([(10, 7)], food=[(11, 7)])
        items = {(10, 0): "triple"}        # 7 moves away, food 1 move away
        tgt = choose_target(s, items, None, 0.0, 0.19, manhattan_dist(s), score=40)
        self.assertIsNotNone(tgt)
        self.assertEqual(tgt[1], "triple")
        self.assertEqual(tgt[2], 80.0)

    def test_v3_value_keeps_the_food(self):
        flow_items.TRIPLE_FROM_SCORE = False
        s = gs([(10, 7)], food=[(11, 7)])
        tgt = choose_target(s, {(10, 0): "triple"}, None, 0.0, 0.19, manhattan_dist(s), score=40)
        self.assertIsNone(tgt)

    def test_value_floor(self):
        self.assertEqual(triple_value(None), 3.0)
        self.assertEqual(triple_value(0), 3.0)
        self.assertEqual(triple_value(100), 200.0)


class ItemFlickerTests(unittest.TestCase):
    """An item that flickers out for a frame keeps its first sighting (live: lifetimes restarted)."""

    def test_lifetime_survives_a_short_gap(self):
        tr = ItemTracker()
        s = gs([(2, 2)])
        tr.update(s, {(15, 5): "extra50"}, 10.0)
        tr.update(s, {}, 10.3)                    # gone for a frame (board loss)
        tr.update(s, {(15, 5): "extra50"}, 10.5)
        self.assertAlmostEqual(tr.remaining((15, 5), 12.0), flow_items.ITEM_LIFETIME_S - 2.0, places=6)

    def test_new_item_after_the_gap_gets_a_new_clock(self):
        tr = ItemTracker()
        s = gs([(2, 2)])
        tr.update(s, {(15, 5): "extra50"}, 10.0)
        tr.update(s, {}, 10.3)
        tr.update(s, {(15, 5): "extra50"}, 12.0)  # longer than the flicker window: a new item
        self.assertAlmostEqual(tr.remaining((15, 5), 12.0), flow_items.ITEM_LIFETIME_S, places=6)


class SafeMarginTests(unittest.TestCase):
    """Experiment (off by default): a key with little slack is planned one cell later."""

    def mk(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=200, seed_latency_ms=100)
        tm.SAFE_MARGIN = True
        tm._tick, tm._arrival = 200.0, 10.0
        return tm

    def test_low_slack_moves_to_the_next_cell(self):
        tm = self.mk()
        self.assertEqual(tm.prepare(10.25), 2)     # 50 ms < 0.32 x 200 ms
        self.assertAlmostEqual(tm.last_slack_ms, 250.0, delta=0.5)
        self.assertEqual(tm.prepare(10.22), 1)     # 80 ms: same cell
        tm.SAFE_MARGIN = False
        self.assertEqual(tm.prepare(10.25), 1)     # v3: 25 ms margin


class AimTests(unittest.TestCase):
    """Experimental adaptive aim (off by default): keys aimed ~0.82 tick before the landing tick."""

    def mk(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=200, seed_latency_ms=100)
        tm.AIM_V4 = True
        tm._tick, tm._arrival = 200.0, 10.0
        tm._obs_times.extend([9.88, 9.94, 10.0])
        return tm

    def test_small_slack_plans_the_next_cell(self):
        tm = self.mk()
        h = tm.prepare(10.24)                     # slack 60 ms: too little for the spread
        self.assertEqual(h, 2)
        self.assertAlmostEqual(tm.last_slack_ms, 260.0, delta=0.5)
        tm.AIM_V4 = tm.SAFE_MARGIN = False
        self.assertEqual(tm.prepare(10.24), 1)    # v3: sends for the near cell

    def test_waits_until_the_v4_target(self):
        tm = self.mk()
        tm.prepare(10.06)                         # slack 240 ms (next cell 10.4 - 0.16)
        self.assertTrue(tm.should_wait(10.06))
        tm.prepare(10.14)                         # slack 160 ms <= 0.82*200 + 30
        self.assertFalse(tm.should_wait(10.14))

    def test_aim_adapts_to_landings(self):
        tm = self.mk()
        a0 = tm.aim
        tm._planned, tm._planned_k = (5, 5), 1
        prev = gs([(4, 5)])
        tm._record_landing(Direction.UP, 9.0, (6, 5), (4, 5), 9.4, prev=prev)   # late (one cell past)
        self.assertGreater(tm.aim, a0)
        tm._planned, tm._planned_k = (6, 5), 2
        a1 = tm.aim
        tm._record_landing(Direction.UP, 9.0, (5, 5), (4, 5), 9.4, prev=prev)   # early
        self.assertLess(tm.aim, a1)

    def test_phase_unknown_holds_non_urgent_turns(self):
        tm = FlowTiming(use_store=False)
        tm.PHASE_WAIT = True                      # experiment, off by default
        tm.prepare(1.0)
        self.assertIsNone(tm.last_slack_ms)
        tm.last_horizon = 1
        self.assertTrue(tm.should_wait(1.0))
        self.assertFalse(tm.should_wait(1.0, wall_ahead=True))
        tm.PHASE_WAIT = False
        self.assertFalse(tm.should_wait(1.0))


class ChainAdaptTests(unittest.TestCase):
    """Chained turns stop once most land late (live: 61 % late)."""

    def test_chain_disabled_after_late_chains(self):
        tm = FlowTiming(use_store=False)
        tm.CHAIN_ADAPT_V18 = False                  # the v4 rule (the v18 window rule: test_flow_v18)
        tm._pending_dir, tm._pending_time, tm._planned = Direction.UP, 1.0, (3, 3)
        tm._latency = 80.0
        self.assertTrue(tm.chain_ready(1.5))
        tm.chain_hits, tm.chain_late = 2, 4
        self.assertFalse(tm.chain_ready(1.5))
        tm.CHAIN_ADAPT = False
        self.assertTrue(tm.chain_ready(1.5))


class ItemPlanTests(unittest.TestCase):
    """The straight-run rule applies to meals only, not to item pickups (live re-grade: 93 needless detours)."""

    def test_item_entered_head_on(self):
        p = FlowPlanner()
        s = gs([(10, 9), (10, 8), (10, 7)], food=[(3, 3)], direction=Direction.DOWN)
        plan = p.choose_item(s, (10, 13))
        self.assertEqual(plan.path[-2], (10, 12))
        self.assertEqual(p.EAT_RUNWAY, 2)          # restored


class RunwayTests(unittest.TestCase):
    """Food against a wall is entered so the snake can go straight on after the meal."""

    def plan(self, runway):
        p = FlowPlanner()
        p.EAT_RUNWAY = runway
        s = gs([(10, 9), (10, 8), (10, 7)], food=[(10, 13)], direction=Direction.DOWN)
        return p.choose(s), p

    def test_wall_food_entered_sideways(self):
        plan, p = self.plan(2)
        self.assertEqual(p.last_mode, "food")
        last, before = plan.path[-1], plan.path[-2]
        self.assertEqual(last, (10, 13))
        self.assertEqual(before[1], 13, plan.path)          # arrives along the bottom row, not head-on

    def test_v3_goes_head_on(self):
        plan, p = self.plan(0)
        self.assertEqual(plan.path[-2], (10, 12))


class BlindTests(unittest.TestCase):
    """While the board is briefly not recognised, the snake still turns away from a wall."""

    def mk(self, blind=True):
        c = Controller(None, kind="flow", tracker=SimpleNamespace(observe=None, last_detection=None),
                       input_delay_ms=0, transient_grace_ms=90)
        c.timing.store = None
        c.FLOW_BLIND = blind
        c.FLOW_ITEMS = False
        return c

    def feed(self, c, snake, t, pg=0.0):
        from arena_bot.vision import Observation
        c.tracker.last_detection = SimpleNamespace(progress=pg, items=())
        s = gs(snake, food=[(2, 2)], direction=Direction.RIGHT)
        return c._process_observation(Observation(s, "ok"), t)

    def test_turns_from_dead_reckoning(self):
        from arena_bot.vision import Observation
        c = self.mk(True)
        t = 1.0
        for x in range(10, 16):                   # heading right along row 6, a cell every 0.19 s
            self.feed(c, [(x, 6), (x - 1, 6), (x - 2, 6)], t)
            t += 0.19
        lost = Observation(None, "unexplained_sprite:0.40", None)
        dec = None
        for k in range(10):                       # blind for up to ~0.8 s; the wall is 5 cells ahead
            dec = c._process_observation(lost, t + 0.08 * k)
            if dec.plan is not None and dec.plan.direction in (Direction.UP, Direction.DOWN):
                break
        self.assertIsNotNone(dec.plan, dec.reason)
        self.assertIn(dec.plan.direction, (Direction.UP, Direction.DOWN))
        self.assertTrue(dec.reason.startswith("Blind"), dec.reason)
        self.assertFalse(dec.stop)

    def test_v3_waits_then_stops(self):
        from arena_bot.vision import Observation
        c = self.mk(False)
        t = 1.0
        for x in range(10, 16):
            self.feed(c, [(x, 6), (x - 1, 6), (x - 2, 6)], t)
            t += 0.19
        lost = Observation(None, "unexplained_sprite:0.40", None)
        decs = [c._process_observation(lost, t + 0.08 * k) for k in range(10)]
        self.assertTrue(all(d.plan is None for d in decs))
        self.assertTrue(any(d.stop for d in decs))


class RouteBackTests(unittest.TestCase):
    """An item detour needs a tail-safe food plan after the item, not only at the item."""

    class FakePlanner:
        def __init__(self, mode):
            self.mode = mode
            self.last_mode, self.last_detail, self.last_candidates = "food", "item plan", []

        def choose(self, state):
            self.last_mode = self.mode
            from arena_bot.model import Plan
            return Plan(Direction.UP if self.mode != "none" else None, (), self.mode)

    def check(self, mode):
        from arena_bot.model import Plan
        c = Controller(None, kind="flow", tracker=SimpleNamespace(), input_delay_ms=0)
        s = gs([(5, 5), (4, 5)], food=[(10, 10)], direction=Direction.RIGHT)
        fp = self.FakePlanner(mode)
        ok = c._flow_route_back(fp, s, (7, 5), Plan(Direction.RIGHT, ((6, 5), (7, 5)), "x"))
        self.assertEqual(fp.last_mode, "food")          # the item plan's report is restored
        return ok

    def test_rejects_when_only_tail_chasing_remains(self):
        self.assertFalse(self.check("tail"))

    def test_accepts_a_safe_food_plan(self):
        self.assertTrue(self.check("food"))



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
