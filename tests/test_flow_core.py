"""Unit tests for the v17 Snake decision core (arena_bot.flow_core)."""
from __future__ import annotations

import time
import unittest

from arena_bot import flow_core as C
from arena_bot.flow_core import FlowCore, World, grid_of, step, tail_check

U, R, D, L = 0, 1, 2, 3


def idx(w, c):
    return c[1] * w + c[0]


def world(w, h, blocked=(), grow=(), shrink=()):
    g = grid_of(w, h)
    return World(g, {idx(w, c) for c in blocked}, {idx(w, c) for c in grow}, {idx(w, c) for c in shrink})


def body_of(w, cells):
    return tuple(idx(w, c) for c in cells)


def turns(heading, path, start):
    prev, cur, n = heading, start, 0
    for c in path:
        d = {(0, -1): "u", (1, 0): "r", (0, 1): "d", (-1, 0): "l"}[(c[0] - cur[0], c[1] - cur[1])]
        n += d != prev
        prev, cur = d, c
    return n


class TimeAwareBody(unittest.TestCase):
    def test_tail_cell_leaving_this_tick_kills(self):
        w = world(3, 2)
        b = body_of(3, [(1, 0), (0, 0), (0, 1), (1, 1)])        # head (1,0) heading right, tail (1,1) below it
        self.assertIsNone(step(w, b, 0, D))                   # the tail leaves (1,1) on this very tick
        self.assertIsNotNone(step(w, b, 0, R))

    def test_route_only_possible_because_the_tail_vacates(self):
        # 3x2 board fully used: the only way to (0,1) runs through cells the body holds now
        w = world(3, 2, grow=[(0, 1)])
        b = body_of(3, [(1, 0), (0, 0), (0, 1), (1, 1)])
        core = FlowCore()
        sr = core._search(w, b, 0, R, set(), frozenset([idx(3, (0, 1))]))
        cands = core._paths_to(w, sr, idx(3, (0, 1)))
        self.assertTrue(cands)
        dirs = cands[0][1]
        self.assertEqual(dirs, [R, D, L, L])                  # (2,0) (2,1) (1,1)@t3 (0,1)@t4
        self.assertIsNotNone(core._replay(w, b, 0, dirs))
        # a body that is longer by pending growth does not vacate in time
        sr2 = core._search(w, b, 2, R, set(), frozenset([idx(3, (0, 1))]))
        self.assertFalse(core._paths_to(w, sr2, idx(3, (0, 1))))

    def test_growth_at_the_pickup_makes_the_next_cell_fatal(self):
        # ring of 6 cells, snake of 5: following the tail is safe, unless a food on the way stops the tail a tick
        b = body_of(3, [(0, 1), (0, 0), (1, 0), (2, 0), (2, 1)])
        plain = world(3, 2)
        fed = world(3, 2, grow=[(1, 1)])
        core = FlowCore()
        self.assertIsNotNone(core._replay(plain, b, 0, [R, R]))
        self.assertIsNone(core._replay(fed, b, 0, [R, R]))
        tgt = idx(3, (2, 1))
        sr = core._search(plain, b, 0, D, set(), frozenset([tgt]))
        self.assertTrue(any(c[1] == [R, R] for c in core._paths_to(plain, sr, tgt)))
        sr = core._search(fed, b, 0, D, set(), frozenset([tgt]))
        self.assertFalse(any(c[1] == [R, R] for c in core._paths_to(fed, sr, tgt)))

    def test_scissors_halve_the_body_from_the_pickup(self):
        w = world(10, 3, shrink=[(5, 1)])
        b = body_of(10, [(4, 1), (3, 1), (2, 1), (1, 1), (0, 1), (0, 0), (1, 0), (2, 0)])
        r = step(w, b, 0, R)
        self.assertEqual(len(r[0]), 4)

    def test_tail_check_area(self):
        w = world(5, 5)
        b = body_of(5, [(2, 2), (2, 3), (2, 4)])
        ok, area, _ = tail_check(w, b, 0)
        self.assertTrue(ok)
        self.assertGreaterEqual(area, 3)


def _no_grace(tc):
    from arena_bot import flow_core
    old = flow_core.GRACE_HOLD
    flow_core.GRACE_HOLD = False
    tc.addCleanup(setattr, flow_core, "GRACE_HOLD", old)


class Robustness(unittest.TestCase):
    def test_late_landing_into_the_body_is_level_0(self):
        # the v17 landing model (no server hold): tests/test_flow_v18.py covers the v18 rule
        _no_grace(self)
        cells = [(1, 4), (1, 5), (0, 5), (0, 4), (0, 3), (0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2)]
        w = world(8, 8)
        b = body_of(8, cells)
        core = FlowCore()
        dirs = [U, R, R, R, R]
        states = core._replay(w, b, 0, dirs)
        self.assertIsNotNone(states)                            # on time it is fine
        lvl, bad = core._robust(w, b, 0, U, dirs, states)
        self.assertEqual(lvl, 0)                                # a late 'right' runs into (1,2)
        self.assertIsNotNone(bad)

    def test_core_avoids_the_fragile_turn(self):
        # the v17 landing model (no server hold): tests/test_flow_v18.py covers the v18 rule
        _no_grace(self)
        cells = [(1, 4), (1, 5), (0, 5), (0, 4), (0, 3), (0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2)]
        core = FlowCore()
        dec = core.decide(12, 10, cells, "u", food=[(9, 3)])
        self.assertEqual(dec.mode, "route")
        self.assertGreaterEqual(dec.level, 1)
        # the turn right at (1,3) is not in the key schedule
        self.assertNotIn(((1, 3), "r", False), dec.keys)
        self.assertNotIn(((1, 3), "r", True), dec.keys)

    def test_wall_turn_is_level_1(self):
        # the v17 landing model (no server hold): tests/test_flow_v18.py covers the v18 rule
        _no_grace(self)
        w = world(6, 6)
        b = body_of(6, [(2, 1), (2, 2), (2, 3)])                # heading up, one cell under the top wall
        core = FlowCore()
        dirs = [U, R, R]
        states = core._replay(w, b, 0, dirs)
        lvl, bad = core._robust(w, b, 0, U, dirs, states)
        self.assertEqual(lvl, 1)
        self.assertIsNone(bad)

    def test_edge_food_is_taken(self):
        # v16 looped around a food next to the top wall: an edge target must get a route
        core = FlowCore()
        snake = [(13, 6), (13, 7), (13, 8), (13, 9), (12, 9)]
        dec = core.decide(21, 14, snake, "u", food=[(13, 0)])
        self.assertEqual(dec.mode, "route")
        dec = FlowCore().decide(21, 14, [(6, 6), (6, 7), (6, 8)], "u", food=[(13, 0)])
        self.assertEqual(dec.mode, "route")
        self.assertEqual(dec.path[-1], (13, 0))


class ChainingAndTieBreaks(unittest.TestCase):
    def test_double_turn_is_chained(self):
        core = FlowCore()
        dec = core.decide(21, 14, [(5, 5), (4, 5), (3, 5)], "r", food=[(4, 4)])
        self.assertEqual(dec.mode, "route")
        self.assertEqual(dec.direction, "u")
        self.assertEqual(dec.chain, "l")
        self.assertTrue(dec.keys[0][2])

    def test_no_staircase(self):
        core = FlowCore()
        dec = core.decide(21, 14, [(4, 3), (3, 3), (2, 3)], "r", food=[(12, 10)])
        self.assertEqual(len(dec.path), 15)                     # shortest
        self.assertLessEqual(turns("r", dec.path, (4, 3)), 2)

    def test_final_approach_keeps_a_straight_cell(self):
        core = FlowCore()
        dec = core.decide(21, 14, [(4, 3), (3, 3), (2, 3)], "r", food=[(12, 10)])
        ks = dec.keys
        self.assertNotEqual(ks[-1][0], dec.path[-2])           # the last turn is not on the cell before the food


class Commitment(unittest.TestCase):
    def setUp(self):
        self.core = FlowCore()
        self.snake = [(4, 3), (3, 3), (2, 3)]
        self.dec = self.core.decide(21, 14, self.snake, "r", food=[(12, 10)], now=0.0)

    def _advance(self, snake, cell):
        return [cell] + snake[:-1]

    def test_route_is_kept_along_the_way(self):
        snake, dec = self.snake, self.dec
        path = list(dec.path)
        heading = dec.direction
        for i in range(5):
            cell = path[i]
            prev = snake[0]
            heading = {(0, -1): "u", (1, 0): "r", (0, 1): "d", (-1, 0): "l"}[(cell[0] - prev[0], cell[1] - prev[1])]
            snake = self._advance(snake, cell)
            d2 = self.core.decide(21, 14, snake, heading, food=[(12, 10)], now=0.2 * (i + 1))
            self.assertIsNone(d2.replan)
            self.assertEqual(list(d2.path), path[i + 1:])

    def test_off_route_replans(self):
        snake = self._advance(self.snake, (5, 3)) if self.dec.direction != "r" else self._advance(self.snake, (4, 2))
        heading = "r" if snake[0] == (5, 3) else "u"
        d2 = self.core.decide(21, 14, snake, heading, food=[(12, 10)], now=0.2)
        self.assertEqual(d2.replan, "off_route")

    def test_target_eaten_and_new_item(self):
        d2 = self.core.decide(21, 14, self.snake, "r", food=[(12, 10)], items={(15, 2): ("triple", 8.0)}, now=0.1)
        self.assertEqual(d2.replan, "new_item")
        self.assertEqual(d2.kind, "triple")

    def test_flicker_does_not_replan(self):
        d2 = self.core.decide(21, 14, self.snake, "r", food=[], now=0.1)   # the food sprite missed for one frame
        self.assertIsNone(d2.replan)
        self.assertEqual(d2.target, (12, 10))

    def test_no_flip_between_equal_routes(self):
        # a stall event forces a replan; an equally long route must not replace the current one
        d2 = self.core.decide(21, 14, self.snake, "r", food=[(12, 10)], now=0.1, stall=True)
        self.assertEqual(list(d2.path), list(self.dec.path))


class Targets(unittest.TestCase):
    snake = [(10, 7), (9, 7), (8, 7)]

    # these tests pin the pre-v18 item policy (floor, neutral helmet, scissors from length 7)
    def setUp(self):
        from arena_bot import flow_items as FI
        self._policy = (C.SCORE_POLICY_V18F, FI.SCORE_POLICY_V18F)
        C.SCORE_POLICY_V18F = FI.SCORE_POLICY_V18F = False
        # v18.2 part B: lightning at any level, no banking, exit toward the food: pinned off (pre-v18 policy)
        self._v18c = (C.SPEED_ANY_LEVEL_V18C, C.NO_BANK_V18C, C.EXIT_FOOD_V18C)
        C.SPEED_ANY_LEVEL_V18C, C.NO_BANK_V18C, C.EXIT_FOOD_V18C = False, False, False

    def tearDown(self):
        from arena_bot import flow_items as FI
        C.SCORE_POLICY_V18F, FI.SCORE_POLICY_V18F = self._policy
        C.SPEED_ANY_LEVEL_V18C, C.NO_BANK_V18C, C.EXIT_FOOD_V18C = self._v18c

    def test_triple_first(self):
        dec = FlowCore().decide(21, 14, self.snake, "r", food=[(12, 7)],
                                items={(3, 2): ("triple", 8.0), (14, 7): ("extra50", 8.0)})
        self.assertEqual(dec.kind, "triple")

    def test_points_floor(self):
        items = {(14, 9): ("extra10", 8.0)}
        self.assertEqual(FlowCore().decide(21, 14, self.snake, "r", food=[(2, 2)], items=items, score=500).kind,
                         "extra10")
        self.assertEqual(FlowCore().decide(21, 14, self.snake, "r", food=[(2, 2)], items=items, score=20000).kind,
                         "food")

    def test_expired_item_is_not_a_target(self):
        dec = FlowCore().decide(21, 14, self.snake, "r", food=[(12, 7)], items={(1, 1): ("extra50", 1.0)},
                                tick_s=0.19)
        self.assertEqual(dec.kind, "food")

    def test_lightning_and_scissors_policy(self):
        items = {(14, 9): ("speed", 8.0)}
        self.assertEqual(FlowCore().decide(21, 14, self.snake, "r", food=[(2, 2)], items=items, level=1).kind,
                         "speed")
        dec = FlowCore().decide(21, 14, self.snake, "r", food=[(2, 2)], items=items, level=3)
        self.assertEqual(dec.kind, "food")
        self.assertNotIn((14, 9), dec.path)
        sc = {(14, 9): ("shrink", 8.0)}
        self.assertEqual(FlowCore().decide(21, 14, self.snake, "r", food=[(2, 2)], items=sc).kind, "food")
        long_snake = [(10, 7)] + [(9 - i, 7) for i in range(8)]
        self.assertEqual(FlowCore().decide(21, 14, long_snake, "r", food=[(2, 2)], items=sc).kind, "shrink")

    def test_helmet_neutral_snowflake_avoided(self):
        dec = FlowCore().decide(21, 14, self.snake, "r", food=[(14, 7)], items={(12, 7): ("shield", 8.0)})
        self.assertEqual(dec.kind, "food")
        self.assertIn((12, 7), dec.path)                        # passable, straight line through it
        dec = FlowCore().decide(21, 14, self.snake, "r", food=[(14, 7)], items={(12, 7): ("freeze", 8.0)})
        self.assertNotIn((12, 7), dec.path)

    def test_food_banked_on_the_way(self):
        dec = FlowCore().decide(21, 14, self.snake, "r", food=[(13, 7)], items={(16, 7): ("extra50", 8.0)})
        self.assertEqual(dec.kind, "extra50")
        self.assertIn((13, 7), dec.path)


class FallbackAndProgress(unittest.TestCase):
    def test_no_food_fallback(self):
        dec = FlowCore().decide(21, 14, [(10, 7), (9, 7), (8, 7)], "r")
        self.assertTrue(dec.mode.startswith("fallback"))
        self.assertIsNotNone(dec.direction)

    def test_long_snake_follows_its_tail(self):
        snake = []
        for y in range(0, 8):
            xs = list(range(0, 20)) if y % 2 == 0 else list(range(19, -1, -1))
            snake += [(x, y) for x in xs]
        snake = [(0, 8)] + snake[::-1][:149]                    # head (0,8) heading down, body rows 0-7
        dec = FlowCore().decide(21, 14, snake, "d")
        self.assertEqual(dec.mode, "fallback-tail")

    def test_progress_monitor_relaxes_a_blocked_target(self):
        class Strict(FlowCore):
            def _robust(self, *a, **k):
                return 0, None                                  # every route "non-robust"
        core = Strict()
        snake = [(10, 7), (9, 7), (8, 7)]
        d1 = core.decide(21, 14, snake, "r", food=[(15, 3)], now=0.0)
        self.assertNotEqual(d1.mode, "route")
        # no progress (the distance did not shrink): stage 1 after (distance + 4) ticks
        d2 = core.decide(21, 14, [(10, 8), (10, 7), (9, 7)], "d", food=[(15, 3)], now=0.19 * 6)
        self.assertNotEqual(d2.mode, "route")
        d3 = core.decide(21, 14, [(10, 9), (10, 8), (10, 7)], "d", food=[(15, 3)], now=0.19 * 14)
        self.assertEqual(d3.mode, "route")
        self.assertEqual(d3.stage, 1)
        self.assertEqual(core.stats.get("relaxed"), 1)

    def test_progress_monitor_switches_an_item_target(self):
        class Strict(FlowCore):
            def _robust(self, *a, **k):
                return 0, None
        core = Strict()
        snake = [(10, 7), (9, 7), (8, 7)]
        items = {(15, 3): ("extra50", 8.0)}
        core.decide(21, 14, snake, "r", items=items, now=0.0)
        core.decide(21, 14, snake, "r", items=items, now=0.19 * 30)
        self.assertEqual(core.stats.get("switches"), 1)


class Speed(unittest.TestCase):
    def test_decision_time(self):
        snake = []
        for y in range(2, 12):
            xs = range(2, 18) if y % 2 == 0 else range(17, 1, -1)
            snake += [(x, y) for x in xs]
        snake = snake[::-1][:80]
        worst = 0.0
        for food in [(19, 1), (0, 13), (20, 7), (1, 0)]:
            t0 = time.perf_counter()
            FlowCore().decide(21, 14, snake, "l", food=[food], items={(10, 0): ("triple", 8.0)})
            worst = max(worst, time.perf_counter() - t0)
        self.assertLess(worst, 0.030)


# v18.6 (flow_core SHORT_ROUTE_V18H / SHORT_ORDER_V18H, tests/test_flow_v18h.py): the route tests of this module check
# the v18.5 route rules (cost search, survival floors, exit pick, pair order, food bank), so those switches are off here.
_V18H_PINS = {"SHORT_ROUTE_V18H": False, "SHORT_ORDER_V18H": False}
_v18h_saved = {}


def setUpModule():
    from arena_bot import flow_core as _fc
    for _n, _v in _V18H_PINS.items():
        _v18h_saved[_n] = getattr(_fc, _n)
        setattr(_fc, _n, _v)


def tearDownModule():
    from arena_bot import flow_core as _fc
    for _n, _v in _v18h_saved.items():
        setattr(_fc, _n, _v)


if __name__ == "__main__":
    unittest.main()
