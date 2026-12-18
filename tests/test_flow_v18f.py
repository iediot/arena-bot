"""Snake v18 planning and score policy. Each test fails with its switch off."""
from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot import flow_core, flow_items  # noqa: E402
from arena_bot.flow_core import CoreParams, FlowCore, Route, grid_of  # noqa: E402
from arena_bot.flow_items import ItemTracker  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402
from test_flow_core import world, body_of, idx  # noqa: E402

U, R, Dn, L = 0, 1, 2, 3


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def route(core, w, cells_xy, dirs, h0, kind="food", tier=3, level=3):
    W = w
    cells = [idx(W, c) for c in cells_xy]
    r = Route(cells[-1], kind, tier, cells, list(dirs), float(len(dirs)), level, len(dirs),
              flow_core._turns(h0, dirs))
    r._h0 = h0
    return r


class GraceExit(unittest.TestCase):
    """E2: with the own body straight ahead after the pickup the server holds the move until the turn out arrives;
    v18 still rejected such arrivals in _paths_to and capped them at level 0 in _end_ok."""

    def setUp(self):
        switch(self, flow_core, "GRACE_EXIT_V18F", True)     # ships off; tested on
        switch(self, flow_core, "BODY_EXIT_V18C", False)     # v18.2's narrower body exit (test_flow_v18c)

    CELLS = [(1, 3), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (4, 4), (4, 3), (4, 2), (4, 1)]

    def _run(self):
        w = world(8, 8, grow=[(3, 3)])
        b = body_of(8, self.CELLS)
        core = FlowCore()
        dirs = [R, R]
        states = core._replay(w, b, 0, dirs)
        cap = core._end_ok(w, states, dirs)
        sr = core._search(w, b, 0, R, set(), frozenset([idx(8, (3, 3))]))
        heads = [c[1][-1] for c in core._paths_to(w, sr, idx(8, (3, 3)))]
        return cap, heads

    def test_body_ahead_exit_is_held(self):
        cap, heads = self._run()
        self.assertEqual(cap, (True, 2))
        self.assertIn(R, heads)

    def test_switch_off(self):
        switch(self, flow_core, "GRACE_EXIT_V18F", False)
        cap, heads = self._run()
        self.assertEqual(cap, (True, 0))
        self.assertNotIn(R, heads)


class _Stub(FlowCore):
    """Fixed candidate paths: the cost search sees ``cost_paths``, the moves-first search ``moves_paths``."""

    def __init__(self, cost_paths, moves_paths=None, **kw):
        super().__init__(CoreParams(**kw))
        self.cost_paths, self.moves_paths = cost_paths, moves_paths if moves_paths is not None else cost_paths
        self._scale = 1.0

    def _search(self, w, body, pend, h0, banned, goal_cells, scale=1.0):
        self._scale = scale
        return None

    def _paths_to(self, w, sr, target, kind=None):
        out = []
        for cost, dirs in (self.cost_paths if self._scale == 1.0 else self.moves_paths):
            c, cells = self._b0, []
            for d in dirs:
                c = w.g.nb[c][d]
                cells.append(c)
            out.append((cost, list(dirs), cells, len(dirs), False))
        return sorted(out, key=lambda r: r[0])


SHORT = [R, R, R, R]                       # (2,2) -> (6,2): 4 moves
LONG = [Dn, Dn, R, R, R, R, U, U]          # 8 moves, cheaper by the stubbed cost


def _build(core):
    w = world(21, 14, grow=[(6, 2)])
    b = body_of(21, [(2, 2), (1, 2)])
    core._b0 = b[0]
    core._dist = core._dist_map(w, b, 0)
    core._food_now = [idx(21, (6, 2))]
    tgt = [(3, 0, idx(21, (6, 2)), "food", float("inf"))]
    r, _notes = core._build(w, b, 0, R, tgt, 0.19, [], set())
    return r


class RankMoves(unittest.TestCase):
    """E5: moves first; the cost decides only within +2 moves (v17: cost terms bought routes 4-10 moves longer)."""

    def setUp(self):
        switch(self, flow_core, "RANK_MOVES_V18F", True)     # ships off; tested on

    def test_shorter_route_wins_beyond_the_band(self):
        self.assertEqual(_build(_Stub([(5.0, LONG), (7.0, SHORT)])).moves, 4)

    def test_cost_breaks_ties_within_the_band(self):
        mid = [Dn, R, R, R, R, U]                     # 6 moves = within +2 of 4
        self.assertEqual(_build(_Stub([(5.0, mid), (7.0, SHORT)])).moves, 6)

    def test_switch_off(self):
        switch(self, flow_core, "RANK_MOVES_V18F", False)
        self.assertEqual(_build(_Stub([(5.0, LONG), (7.0, SHORT)])).moves, 8)

    def test_pick_caps_the_robust_detour(self):
        core = FlowCore()
        mk = lambda m, lv, c: Route(0, "food", 3, [], [0] * m, c, lv, m, 0)
        self.assertEqual(core._pick([mk(5, 1, 6.0), mk(12, 3, 13.0)], "food").moves, 12)  # +7: robust wins
        self.assertEqual(core._pick([mk(5, 1, 6.0), mk(13, 3, 14.0)], "food").moves, 13)
        self.assertEqual(core._pick([mk(5, 1, 6.0), mk(14, 3, 15.0)], "food").moves, 5)   # +9: capped
        self.assertEqual(core._pick([mk(3, 0, 4.0), mk(6, 3, 7.0)], "triple").moves, 3)   # F4: triples +2


class DetourCap(unittest.TestCase):
    """E6: the cost search found only a long detour; the moves-first search adds the short route (160944 415.8 s:
    a 43-move loop against a 3-move return)."""

    def setUp(self):
        switch(self, flow_core, "DETOUR_CAP_V18F", True)     # ships off; tested on
        switch(self, flow_core, "RANK_MOVES_V18F", True)

    def test_short_route_found(self):
        self.assertEqual(_build(_Stub([(5.0, LONG)], [(4.0, SHORT)])).moves, 4)

    def test_switch_off(self):
        switch(self, flow_core, "DETOUR_CAP_V18F", False)
        self.assertEqual(_build(_Stub([(5.0, LONG)], [(4.0, SHORT)])).moves, 8)


class RebuildCell(unittest.TestCase):
    """E3: a kept route is re-examined once per new head cell (v17 kept 29-43-move routes while fresh builds one
    cell later were 6-8 moves)."""

    def setUp(self):
        switch(self, flow_core, "REBUILD_CELL_V18F", True)     # ships off; tested on

    def _dec(self):
        core = FlowCore()
        cells = [(2, 2), (2, 3), (2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (6, 3), (6, 2)]
        dirs = [Dn, Dn, R, R, R, R, U, U]
        core.route = route(core, 21, cells, dirs, Dn)
        core.route._h0 = Dn
        return core.decide(21, 14, [(2, 2), (2, 1)], "d", food=[(6, 2)], now=1.0)

    def test_switches_to_the_shorter_route(self):
        dec = self._dec()
        self.assertEqual(dec.replan, "shorter")
        self.assertLessEqual(len(dec.path), 6)

    def test_switch_off(self):
        switch(self, flow_core, "REBUILD_CELL_V18F", False)
        dec = self._dec()
        self.assertIsNone(dec.replan)
        self.assertEqual(len(dec.path), 8)


class ItemDeadline(unittest.TestCase):
    """E4: a kept item route is replanned once it no longer arrives before the item expires (v17: 108 ticks chased
    items that expired)."""

    def setUp(self):
        switch(self, flow_core, "ITEM_DEADLINE_V18F", True)     # ships off; tested on
        switch(self, flow_core, "COMBO_X50_V18G", False)        # v18.5: the round's first extra10 would be left

    def _dec(self):
        core = FlowCore()
        cells = [(2, 2)] + [(2 + k, 2) for k in range(1, 11)]
        core.route = route(core, 21, cells, [R] * 10, R, kind="extra10", tier=1)
        return core.decide(21, 14, [(2, 2), (1, 2)], "r", food=[(2, 8)], items={(12, 2): ("extra10", 2.0)},
                           score=5, now=1.0)

    def test_late_item_route_is_dropped(self):
        dec = self._dec()
        self.assertEqual(dec.replan, "item_late")
        self.assertEqual(dec.kind, "food")

    def test_switch_off(self):
        switch(self, flow_core, "ITEM_DEADLINE_V18F", False)
        self.assertEqual(self._dec().kind, "extra10")


class LateProbability(unittest.TestCase):
    """E8: the late-trap penalty is late_trap_cost x the measured late probability (single 0.06, chained 0.12)."""

    def setUp(self):
        switch(self, flow_core, "LATE_PROB_V18F", True)     # ships off; tested on

    def _cost(self):
        w = world(10, 10, blocked=[(4, 3)])
        b = body_of(10, [(2, 2), (1, 2)])
        core = FlowCore()
        tgt = idx(10, (3, 5))
        sr = core._search(w, b, 0, R, set(), frozenset([tgt]))
        return sr[0][tgt * 4 + Dn]

    def test_single_key_costs_its_probability(self):
        on = self._cost()
        switch(self, flow_core, "LATE_PROB_V18F", False)
        self.assertAlmostEqual(self._cost() - on, 3.0 - 25.0 * 0.06, places=6)


class ScorePolicy(unittest.TestCase):
    """F1-F3: no score floor; the scissors (any length) are targets. v18.1: the helmet is neutral again."""

    def setUp(self):
        # v18.2: helmet target and the spawn-unblock robustness rule are tested in test_flow_v18c
        switch(self, flow_core, "HELMET_TARGET_V18C", False)
        switch(self, flow_items, "HELMET_TARGET_V18C", False)
        switch(self, flow_core, "SPAWN_UNBLOCK_V18C", False)
        switch(self, flow_core, "COMBO_X50_V18G", False)        # v18.5: the round's first extra10 would be left

    def _targets(self, items, score=100000, length=3):
        core = FlowCore()
        g = grid_of(21, 14)
        return {t[3]: t for t in core._classify(g, set(), (), [(1, 1)], items, score, 2, length)[3]}

    def test_targets(self):
        self.assertNotIn("shield", self._targets({(5, 5): ("shield", 8.0)}))
        t = self._targets({(5, 5): ("shrink", 8.0)})
        self.assertIn("shrink", t)
        self.assertIn("extra10", self._targets({(5, 5): ("extra10", 8.0)}))
        self.assertLess(t["shrink"][:2], t["food"][:2])

    def test_switch_off(self):
        switch(self, flow_core, "SCORE_POLICY_V18F", False)
        self.assertNotIn("shield", self._targets({(5, 5): ("shield", 8.0)}))
        self.assertNotIn("shrink", self._targets({(5, 5): ("shrink", 8.0)}))
        self.assertNotIn("extra10", self._targets({(5, 5): ("extra10", 8.0)}))

    def test_pre_core_path_mirrors(self):
        self.assertIsNone(flow_items.tier_of("shield", 3, 10 ** 6))      # v18.1: neutral
        self.assertEqual(flow_items.tier_of("shrink", 3, 10 ** 6), 2)
        self.assertEqual(flow_items.tier_of("extra10", 3, 10 ** 6), 1)
        switch(self, flow_items, "SCORE_POLICY_V18F", False)
        self.assertIsNone(flow_items.tier_of("shield", 3, 10 ** 6))
        self.assertIsNone(flow_items.tier_of("extra10", 3, 10 ** 6))

    def test_item_route_needs_robust_2_unless_close_to_food(self):
        core = FlowCore()
        core._dist = {idx(21, (1, 1)): 2}
        core._food_now = [idx(21, (1, 1))]
        r = Route(0, "shield", 2, [], [0] * 10, 10.0, 1, 10, 0)
        self.assertFalse(core._route_ok(r, "shield", 0, 0, frozenset()))
        r.moves = 4
        self.assertTrue(core._route_ok(r, "shield", 0, 0, frozenset()))
        switch(self, flow_core, "ITEM_ROBUST_V18F", False)
        r.moves = 10
        self.assertTrue(FlowCore()._route_ok(r, "shield", 0, 0, frozenset()))


class Combo(unittest.TestCase):
    """F5: while the first score items are all one kind, an other-kind item worth < 0.7 x score is left (it would end
    the one-time x2 combo); the third same-kind item ranks right after the triple."""

    def setUp(self):
        switch(self, flow_core, "COMBO_ROUND_V18C", False)   # the v18.1 per-core list (v18.2: test_flow_v18c)

    def _targets(self, kinds, items, score):
        core = FlowCore()
        core.combo_kinds = list(kinds)
        g = grid_of(21, 14)
        bl, _gr, _sh, tg = core._classify(g, set(), (), [(1, 1)], items, score, 2, 3)
        return {t[3]: t for t in tg}, bl

    def test_mismatch_skipped_and_avoided(self):
        t, bl = self._targets(["extra10"], {(5, 5): ("extra50", 8.0)}, 100)
        self.assertNotIn("extra50", t)
        self.assertIn(5 * 21 + 5, bl)
        t, _ = self._targets(["extra10"], {(5, 5): ("extra50", 8.0)}, 60)     # 50 >= 0.7 x 60: taken
        self.assertIn("extra50", t)

    def test_completing_item_ranks_first(self):
        t, _ = self._targets(["extra10", "extra10"], {(5, 5): ("extra10", 8.0)}, 100)
        self.assertEqual(t["extra10"][:2], (1, 1))

    def test_pickups_tracked(self):
        core = FlowCore()
        core.decide(21, 14, [(4, 5), (3, 5)], "r", food=[(1, 1)], items={(5, 5): ("extra10", 8.0)}, score=5)
        core.decide(21, 14, [(5, 5), (4, 5), (3, 5)], "r", food=[(1, 1)], items={}, score=15, now=0.2)
        self.assertEqual(core.combo_kinds, ["extra10"])

    def test_switch_off(self):
        switch(self, flow_core, "COMBO_V18F", False)
        t, _ = self._targets(["extra10"], {(5, 5): ("extra50", 8.0)}, 100)
        self.assertIn("extra50", t)


class Triples(unittest.TestCase):
    """F4: on-time routes from the start, no stage-2 drop, 1 s recognition grace next to the head (150706, 153048
    and 154909 misses)."""

    def test_min_level(self):
        self.assertEqual(FlowCore()._min_level("triple", 5, frozenset()), 0)
        switch(self, flow_core, "TRIPLE_V18F", False)
        self.assertEqual(FlowCore()._min_level("triple", 5, frozenset()), 1)

    def _stage2(self):
        core = FlowCore()
        w = world(21, 14, grow=[(10, 2)])
        b = body_of(21, [(2, 2), (1, 2)])
        tg = [(1, 0, idx(21, (10, 2)), "triple", 8.0)]
        core._progress(w, tg, b, 0, 0.0, 0.19)
        _r, drop, _s = core._progress(w, tg, b, 0, 5.0, 0.19)
        return drop

    def test_no_stage2_drop(self):
        self.assertFalse(self._stage2())
        switch(self, flow_core, "TRIPLE_V18F", False)
        self.assertTrue(self._stage2())

    def _gap(self):
        core = FlowCore()
        its = {(4, 2): ("triple", 6.0)}
        d1 = core.decide(21, 14, [(2, 2), (1, 2)], "r", food=[(15, 10)], items=its, score=50, now=0.0)
        self.assertEqual(d1.kind, "triple")
        core.decide(21, 14, [(2, 2), (1, 2)], "r", food=[(15, 10)], items={}, score=50, now=0.05)
        return core.decide(21, 14, [(2, 2), (1, 2)], "r", food=[(15, 10)], items={}, score=50, now=0.6)

    def test_grace_near_head(self):
        self.assertEqual(self._gap().kind, "triple")
        switch(self, flow_core, "TRIPLE_V18F", False)
        self.assertNotEqual(self._gap().kind, "triple")

    def _tracker(self):
        tr = ItemTracker()
        st = lambda head, nxt: GameState(21, 14, (head, nxt), frozenset(), frozenset(), D.RIGHT)
        tr.update(st((3, 2), (2, 2)), {(4, 2): "triple"}, 0.0)
        p1 = tr.update(st((3, 2), (2, 2)), {}, 0.1)           # vanished with the head next to it
        p2 = tr.update(st((4, 2), (3, 2)), {}, 0.3)           # head on the cell: taken
        return p1, p2

    def test_tracker_needs_the_head_on_the_cell(self):
        self.assertEqual(self._tracker(), ([], ["triple"]))
        switch(self, flow_items, "TRIPLE_TAKEN_V18F", False)
        switch(self, flow_items, "PICK_CONFIRM_V18D", False)    # v18.3: the one-frame pickup (test_flow_v18d_int)
        self.assertEqual(self._tracker(), (["triple"], []))


class MealTiming(unittest.TestCase):
    """F6: a snowflake (never taken) blocks spawns until it expires; the next meal waits for its expiry when it is
    close (v17: item end -> first meal 2.96 s against 2.47 s in v12-v16)."""

    def _dec(self):
        core = FlowCore()
        return core.decide(21, 14, [(5, 6), (4, 6)], "r", food=[(5, 9)], items={(15, 10): ("freeze", 1.5)},
                           score=10, level=2, tick_s=0.19, now=1.0)

    def test_waits_for_the_expiry(self):
        dec = self._dec()
        self.assertTrue(dec.reason.startswith("meal after the item expires"), dec.reason)
        self.assertEqual(dec.direction, "r")         # straight on, no key

    def test_switch_off(self):
        switch(self, flow_core, "MEAL_TIMING_V18F", False)
        dec = self._dec()
        self.assertEqual(dec.direction, "d")
        self.assertTrue(dec.reason.startswith("food at"), dec.reason)


class Level5(unittest.TestCase):
    """F7: level 5: food routes need robust 2; items (L5 triples are as common as in L4) are unchanged."""

    def test_levels(self):
        core = FlowCore()
        core._level = 5
        self.assertEqual(core._min_level("food", 1, frozenset()), 2)
        self.assertEqual(core._min_level("shrink", 1, frozenset()), 1)      # items keep clearing the slot
        self.assertEqual(core._min_level("triple", 1, frozenset()), 0)
        self.assertEqual(core._min_level("food", 1, frozenset([1])), 0)     # the progress monitor still relaxes
        switch(self, flow_core, "L5_SURVIVAL_V18F", False)
        core = FlowCore()
        core._level = 5
        self.assertEqual(core._min_level("food", 1, frozenset()), 1)


# v18.6 (flow_core SHORT_ROUTE_V18H / SHORT_ORDER_V18H, tests/test_flow_v18h.py): the route tests of this module check
# the v18.5 route rules (cost search, survival floors, exit pick, pair order, food bank), so those switches are off here.
_V18H_PINS = {"SHORT_ROUTE_V18H": False, "SHORT_ORDER_V18H": False, "COMBO_V18F": True,
              "MEAL_TIMING_V18F": True}
_v18h_saved = {}


def setUpModule():
    from tests.flow_test_clock import pin_fast_clock
    pin_fast_clock()                    # the search's wall-clock safety nets must not depend on the runner's speed
    from arena_bot import flow_core as _fc
    for _n, _v in _V18H_PINS.items():
        _v18h_saved[_n] = getattr(_fc, _n)
        setattr(_fc, _n, _v)


def tearDownModule():
    from tests.flow_test_clock import unpin_fast_clock
    unpin_fast_clock()
    from arena_bot import flow_core as _fc
    for _n, _v in _v18h_saved.items():
        setattr(_fc, _n, _v)


if __name__ == "__main__":
    unittest.main()


class HelmetWallsSolid(unittest.TestCase):
    """F2 takes the helmet; walls must stay solid in the core while it is on (v12-v14: border routes after helmet
    pickups, 7 deaths). The food is one wrap move away across the left border; the core must go round inside."""

    def test_no_border_wrap(self):
        core = FlowCore()
        for heading, snake in (("l", [(0, 6), (1, 6), (2, 6)]), ("u", [(4, 0), (4, 1), (4, 2)])):
            dec = core.decide(21, 14, snake, heading, food=[(20, 6) if heading == "l" else (4, 13)],
                              items={(10, 10): ("shield", 6.0)}, score=10, level=2, now=0.0)
            self.assertIsNotNone(dec.direction)
            self.assertTrue(all(0 <= x < 21 and 0 <= y < 14 for x, y in dec.path), dec.path)
            self.assertNotEqual(dec.direction, heading)          # straight on is the wall
            core.reset()
