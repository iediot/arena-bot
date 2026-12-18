"""Snake v18.3 part B: planner and survival. Each switch is tested on and off.

Live evidence: (sections 4, 7.1), score.md (section 3), ordering.md
(section 7), (section 4). The live-case replays (LiveCases) need
tests/fixtures_local/v18d_b/cases.json.gz (the core inputs of the open-loop death replays; skipped without it)."""
from __future__ import annotations

import gzip
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot import flow_core  # noqa: E402
from arena_bot.flow_core import (ComboRound, CoreDecision, CoreParams, FlowCore, Route, World, grid_of, step,  # noqa: E402
                                 tail_check)
from arena_bot.model import Direction as D, GameState  # noqa: E402
from test_flow_core import world, body_of, idx  # noqa: E402

U, R, Dn, L = 0, 1, 2, 3
HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures_local" / "v18d_b" / "cases.json.gz"
SWITCHES = ("SPEED_GATE_V18D", "SURVIVAL_V18D", "NO_BODY_EXIT_FOOD_V18D", "EXIT_REGION_V18D", "FALLBACK_EARLY_V18D",
            "PICKUP_EXIT_V18D", "EXIT_WIDE_V18D", "PAIR_ORDER_V18D", "MEAL_GUARD_V18D", "R1_POCKET_V18D",
            "SPEED_NEVER_L5_V18D")   # v18.3 integration: the firm L5 ban (on its own switch)


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def all_off(tc):
    for s in SWITCHES:
        switch(tc, flow_core, s, False)


def cls(core, items, level, length=3, food=((1, 1),), snake_set=()):
    bl, gr, sh, tg = core._classify(grid_of(21, 14), set(snake_set), (), list(food), items, 1000, level, length)
    return {t[3]: t for t in tg}, bl


# ------------------------------------------------------------------------------------------- (a) lightning gate
class SpeedGate(unittest.TestCase):
    """SPEED_GATE_V18D: never from L4 (death analysis; the user's rule is L5); L1-L3 while the boosted tick leaves a
    margin over latency + jitter; with speed_never_level 5, L4 only in a calm session."""

    def core(self, **timing):
        c = FlowCore()
        c._timing = timing
        return c

    def test_never_from_l4(self):
        c = self.core(latency_ms=60.0, jitter_ms=0.0)
        self.assertFalse(c.speed_gate_open(4))
        self.assertFalse(c.speed_gate_open(5))
        self.assertTrue(c.speed_gate_open(3))

    def test_l1_to_l3_margin(self):
        c = self.core(latency_ms=105.0, jitter_ms=8.0)
        self.assertTrue(c.speed_gate_open(1))           # 132.9 - 113 >= 0
        self.assertTrue(c.speed_gate_open(2))           # 124.8 - 113
        self.assertTrue(c.speed_gate_open(3))           # 116.8 - 113
        c = self.core(latency_ms=110.0, jitter_ms=15.0)
        self.assertTrue(c.speed_gate_open(1))           # 132.9 - 125
        self.assertFalse(c.speed_gate_open(2))          # 124.8 - 125 < 0
        self.assertFalse(c.speed_gate_open(3))

    def test_unknown_inputs_use_the_prior_and_the_noisy_threshold(self):
        c = self.core()
        self.assertTrue(c.speed_gate_open(1))           # 132.9 - (105 + 10)
        self.assertTrue(c.speed_gate_open(3))           # 116.8 - 115
        c.p.gate_latency_ms = 110.0
        self.assertFalse(c.speed_gate_open(3))

    def test_l4_calm_only_with_the_user_rule(self):
        c = self.core(latency_ms=95.0, jitter_ms=5.0, base_tick_ms=163.5)
        c.p.speed_never_level = 5
        self.assertTrue(c.speed_gate_open(4))           # 114.3 - 100
        c._timing["jitter_ms"] = 12.0                   # noisy session (> 10 ms per cell)
        self.assertFalse(c.speed_gate_open(4))
        self.assertFalse(c.speed_gate_open(5))          # user rule: never in L5

    def test_level_read_from_the_tick(self):
        c = self.core(latency_ms=100.0, jitter_ms=5.0, base_tick_ms=152.0)
        self.assertFalse(c.speed_gate_open(None))       # L5 tick
        c._timing["base_tick_ms"] = 190.0
        self.assertTrue(c.speed_gate_open(None))

    def test_closed_gate_makes_it_an_obstacle(self):
        t, bl = cls(FlowCore(), {(5, 5): ("speed", 8.0)}, 4)
        self.assertNotIn("speed", t)
        self.assertIn(5 * 21 + 5, bl)
        t, bl = cls(FlowCore(), {(5, 5): ("speed", 8.0)}, 2)
        self.assertIn("speed", t)
        self.assertNotIn(5 * 21 + 5, bl)

    def test_switch_off_restores_v18_2(self):
        switch(self, flow_core, "SPEED_GATE_V18D", False)
        switch(self, flow_core, "SPEED_NEVER_L5_V18D", False)   # v18.3 integration (test_flow_v18d_int.NeverL5)
        t, bl = cls(FlowCore(), {(5, 5): ("speed", 8.0)}, 5)
        self.assertIn("speed", t)

    def test_decided_once_per_item(self):
        c = self.core(latency_ms=105.0, jitter_ms=5.0)
        t, _ = cls(c, {(5, 5): ("speed", 8.0)}, 3)
        self.assertIn("speed", t)
        c._timing = {"latency_ms": 110.0, "jitter_ms": 30.0}   # the estimate moves: the same item keeps its verdict
        t, _ = cls(c, {(5, 5): ("speed", 8.0)}, 3)
        self.assertIn("speed", t)
        t, _ = cls(c, {(6, 6): ("speed", 8.0)}, 3)              # a new item is judged anew
        self.assertNotIn("speed", t)

    def test_lightning_route_needs_robust_2_and_two_exits(self):
        switch(self, flow_core, "SPEED_L13_V18G", False)   # v18.5: L1-L3 plain rules (test_flow_v18g.SpeedL13)
        c = FlowCore()
        self.assertEqual(c._min_level("speed", 5, frozenset({5})), 2)   # no relax below 2
        # a lightning in the top-left corner: one exit after the pickup; the food is taken instead
        d = FlowCore().decide(21, 14, [(3, 1), (4, 1), (5, 1)], "l", food=[(10, 10)], items={(0, 0): ("speed", 8.0)},
                              score=100, level=1, hud_score=100)
        self.assertEqual(d.kind, "food")
        switch(self, flow_core, "SPEED_GATE_V18D", False)
        d = FlowCore().decide(21, 14, [(3, 1), (4, 1), (5, 1)], "l", food=[(10, 10)], items={(0, 0): ("speed", 8.0)},
                              score=100, level=1, hud_score=100)
        self.assertEqual(d.kind, "speed")

    def test_open_lightning_taken_at_l1(self):
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(18, 2)], items={(10, 7): ("speed", 8.0)},
                              score=100, level=1, hud_score=100)
        self.assertEqual(d.kind, "speed")


class TimingDict(unittest.TestCase):

    def test_from_a_flow_timing(self):
        t = NS(latency_ms=101.0, tick_ms=106.0, _speed_revert=(9.0, 1.43),
               _steady_ticks=[150.0, 152.0, 148.0, 151.0, 149.0, 153.0, 147.0, 150.0, 190.0])
        d = FlowCore.timing_dict(t)
        self.assertAlmostEqual(d["latency_ms"], 101.0)
        self.assertAlmostEqual(d["base_tick_ms"], 106.0 * 1.43)
        self.assertAlmostEqual(d["jitter_ms"], 2.0 / 1.4142, places=3)   # MAD 2 ms / sqrt 2
        t.cell_jitter_ms = 12.5
        self.assertEqual(FlowCore.timing_dict(t)["jitter_ms"], 12.5)

    def test_unknown(self):
        self.assertEqual(FlowCore.timing_dict(None), {})
        d = FlowCore.timing_dict(NS(latency_ms=100.0, tick_ms=None, _steady_ticks=[1.0, 2.0]))
        self.assertNotIn("jitter_ms", d)
        self.assertNotIn("base_tick_ms", d)


class GateAgainstTheFatalView(unittest.TestCase):
    """The gate only adds core obstacles: a lightning the core routes into is never fatal in the controller's view
    (the v18.2b bug was the other way round); a gated one stays passable there (non-fatal direction)."""

    def test_core_never_routes_into_a_controller_wall(self):
        import test_flow_v18c_int as I
        g = grid_of(21, 14)
        cell = (11, 8)
        st = I.A.gs(I.SNAKE, food=[(18, 12)], obst=[cell], heading=D.RIGHT)
        for level, tick in I.LEVEL_TICK_MS.items():
            for boosted in (False, True):
                t = tick / 1.43 if boosted else tick
                blocked, _g, _s, _t = FlowCore()._classify(g, set(), [cell], [(18, 12)], {cell: ("speed", 5.0)}, 0,
                                                           level, 3)
                view = I.ctrl(t, {cell: "speed"})._flow_fatal_view(st)
                core_free = cell[1] * 21 + cell[0] not in blocked
                self.assertFalse(core_free and cell in view.obstacles, f"L{level} boosted={boosted}")


# ------------------------------------------------------------------------------------------- (b) triple counter
class TripleCounter(unittest.TestCase):

    def test_taken_counted_once(self):
        cr = ComboRound()
        for i in range(3):
            cr.update(None, [(1.0 + i, "triple", (i, i)), (1.0 + i, "triple", (i, i))], 2.0 + i)
        self.assertEqual(cr.triples_taken, 3)
        self.assertEqual(cr.triples_spawned, 3)

    def test_spawn_after_three_calls_and_gap(self):
        cr = ComboRound()
        cr.note_items([(3, 3)], 0.0)
        cr.note_items([(3, 3)], 0.06)
        self.assertEqual(cr.triples_spawned, 0)          # a one- or two-frame misread is not a spawn
        cr.note_items([(3, 3)], 0.12)
        cr.note_items([(3, 3)], 5.0)
        self.assertEqual(cr.triples_spawned, 1)
        cr.update(None, [(5.5, "triple", (3, 3))], 5.5)  # taken: the same spawn
        self.assertEqual((cr.triples_spawned, cr.triples_taken), (1, 1))
        for t in (20.0, 20.1, 20.2):                     # the same cell much later: a new spawn
            cr.note_items([(3, 3)], t)
        self.assertEqual(cr.triples_spawned, 2)

    def test_post_cap(self):
        cr = ComboRound()
        cr.triples_spawned = 10
        self.assertFalse(cr.post_cap(triple_on_board=True))   # the 10th is still there to take
        self.assertTrue(cr.post_cap(triple_on_board=False))   # expired or taken: no 11th will come
        cr = ComboRound()
        cr.triples_taken = 10
        self.assertTrue(cr.post_cap(True))

    def test_inferred_pickup_counts(self):
        core = FlowCore()
        core.decide(21, 14, [(4, 5), (3, 5)], "r", food=[(1, 1)], items={(5, 5): ("triple", 8.0)}, score=5, now=0.0)
        core.decide(21, 14, [(5, 5), (4, 5), (3, 5)], "r", food=[(1, 1)], items={}, score=15, now=0.2)
        self.assertEqual(core.combo.triples_taken, 1)

    def test_shared_round_state(self):
        cr = ComboRound()
        a, b = FlowCore(combo=cr), FlowCore(combo=cr)
        a.decide(21, 14, [(4, 5), (3, 5)], "r", food=[(1, 1)], items={}, taken=[(1.0, "triple", (9, 9))], now=1.0)
        self.assertEqual(b.combo.triples_taken, 1)


# ------------------------------------------------------------------------------------------- (b) survival
class Survival(unittest.TestCase):
    """SURVIVAL_V18D: from L5 entry or the round's 10th triple: food (and a pre-cap triple) the only targets,
    robust 2 without relax, the region after the target >= 1.5 x the length, items in the open, no body exits."""

    def test_levels(self):
        c = FlowCore()
        self.assertEqual([c._survival_of(lv, False) for lv in (1, 3, 4, 5)], [0, 0, 0, 2])
        c.combo.triples_taken = 10
        self.assertEqual(c._survival_of(2, False), 2)    # post-cap at any level
        switch(self, flow_core, "SURVIVAL_V18D", False)
        c = FlowCore()
        c.combo.triples_taken = 10
        self.assertEqual(c._survival_of(5, False), 0)

    def test_default_items_safe(self):
        # SURVIVAL_ITEMS_SAFE_V18D (sim ablation: better on all four judging metrics than food-only): in survival the
        # other items stay targets, but at robust 2 with an open pickup
        self.assertEqual(FlowCore().p.survival_items, "safe")
        c = FlowCore()
        c._sv = 2
        items = {(5, 5): ("shield", 8.0), (7, 7): ("extra50", 8.0), (3, 9): ("shrink", 8.0)}
        t, _ = cls(c, items, 5)
        self.assertTrue({"shield", "extra50", "shrink"} <= set(t))
        self.assertEqual(c._min_level("shield", 7, frozenset({7})), 2)
        self.assertTrue(c._needs_open("extra50") and c._needs_open("shield"))
        switch(self, flow_core, "SURVIVAL_ITEMS_SAFE_V18D", False)
        self.assertEqual(FlowCore().p.survival_items, "food")

    def test_food_and_triple_the_only_targets(self):
        c = FlowCore(CoreParams(survival_items="food"))
        c._sv = 2
        items = {(5, 5): ("shield", 8.0), (7, 7): ("extra50", 8.0), (9, 9): ("triple", 8.0), (3, 9): ("shrink", 8.0)}
        t, bl = cls(c, items, 5)
        self.assertEqual(set(t), {"food", "triple"})
        self.assertFalse({5 * 21 + 5, 7 * 21 + 7, 9 * 21 + 3} & set(bl))   # still passable
        c.p.survival_triples = False
        t, _ = cls(c, items, 5)
        self.assertEqual(set(t), {"food"})
        c.p.survival_items = "safe"
        c._postcap = True
        t, _ = cls(c, items, 5)
        self.assertEqual(t["shrink"][:2], (2, 0))        # slot-clearers after the cap, the scissors first
        self.assertEqual(t["extra50"][:2], (2, 1))

    def test_post_cap_lightning_is_an_obstacle(self):
        c = FlowCore()
        c._postcap = True
        t, bl = cls(c, {(5, 5): ("speed", 8.0)}, 1)
        self.assertIn(5 * 21 + 5, bl)

    def test_robust_2_without_relax(self):
        c = FlowCore()
        c._sv = 2
        self.assertEqual(c._min_level("food", 7, frozenset({7})), 2)
        self.assertEqual(c._min_level("triple", 7, frozenset()), 2)
        c._sv = 0
        self.assertEqual(c._min_level("food", 7, frozenset({7})), 0)

    def test_pocket_after_the_target(self):
        # the region after the target must hold survival_area x the length (time-aware, as the analyst's survL5)
        w = world(8, 8, grow=[(5, 2)])
        body = body_of(8, [(2, 2), (1, 2), (0, 2), (0, 3), (0, 4), (0, 5)])
        c = FlowCore()
        st = c._replay(w, body, 0, [R, R, R])
        area = tail_check(w, *st[-1])[1]
        self.assertTrue(c._end_ok(w, st, [R, R, R], "food", idx(8, (5, 2)))[0])
        c._sv = 2
        c.p.survival_area = area / len(st[-1][0]) - 0.1
        self.assertTrue(c._end_ok(w, st, [R, R, R], "food", idx(8, (5, 2)))[0])
        c.p.survival_area = area / len(st[-1][0]) + 0.1
        self.assertFalse(c._end_ok(w, st, [R, R, R], "food", idx(8, (5, 2)))[0])
        c._sv = 0
        self.assertTrue(c._end_ok(w, st, [R, R, R], "food", idx(8, (5, 2)))[0])

    def test_corner_item_not_chased(self):
        c = FlowCore()
        c._sv = 2
        self.assertTrue(c._needs_open("triple"))
        self.assertFalse(c._needs_open("food"))
        d = FlowCore().decide(21, 14, [(3, 1), (4, 1), (5, 1)], "l", food=[(10, 10)],
                              items={(0, 0): ("triple", 8.0)}, score=100, level=5, hud_score=100)
        self.assertEqual(d.kind, "food")
        self.assertEqual(d.survival, 2)
        d = FlowCore().decide(21, 14, [(3, 1), (4, 1), (5, 1)], "l", food=[(10, 10)],
                              items={(0, 0): ("triple", 8.0)}, score=100, level=3, hud_score=100)
        self.assertEqual(d.kind, "triple")


# ------------------------------------------------------------------------------------------- (c) planner fixes
class NoBodyExitOnFood(unittest.TestCase):
    """NO_BODY_EXIT_FOOD_V18D (deaths.md P3; live 112317, 112549): the v18.2 body exit for items only."""

    CELLS = [(1, 3), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (4, 4), (4, 3), (4, 2), (4, 1)]

    def _run(self, kind):
        w = world(8, 8, grow=[(3, 3)])
        b = body_of(8, self.CELLS)
        core = FlowCore()
        states = core._replay(w, b, 0, [R, R])
        cap = core._end_ok(w, states, [R, R], kind, idx(8, (3, 3)))
        sr = core._search(w, b, 0, R, set(), frozenset([idx(8, (3, 3))]))
        cands = core._paths_to(w, sr, idx(8, (3, 3)), kind)
        return cap, [x[1][-1] for x in cands]

    def test_food(self):
        cap, last = self._run("food")
        self.assertEqual(cap, (True, 0))
        self.assertNotIn(R, last)

    def test_item_keeps_it(self):
        cap, last = self._run("triple")
        self.assertEqual(cap, (True, 1))
        self.assertIn(R, last)

    def test_switch_off(self):
        switch(self, flow_core, "NO_BODY_EXIT_FOOD_V18D", False)
        cap, last = self._run("food")
        self.assertEqual(cap, (True, 1))
        self.assertIn(R, last)


class ExitRegion(unittest.TestCase):
    """EXIT_REGION_V18D (deaths.md P4; live 114029): straight on after the pickup into a dead end is not cap 3."""

    def _w(self):
        # food (2,3) arrived at heading up; straight on (2,2) leads into the dead end (2,2)-(2,1) walled by bars
        bars = [(1, 1), (1, 2), (3, 1), (3, 2), (2, 0)]
        return world(8, 8, blocked=bars, grow=[(2, 3)])

    def test_dead_end_ahead(self):
        w = self._w()
        body = body_of(8, [(2, 5), (2, 6), (2, 7), (3, 7), (4, 7)])
        c = FlowCore()
        st = c._replay(w, body, 0, [U, U])
        self.assertEqual(c._end_ok(w, st, [U, U], "food", idx(8, (2, 3))), (True, 1))
        self.assertEqual(c._end_ok(w, st, [U, U]), (True, 3))            # kind unknown: the v18.2 rule
        switch(self, flow_core, "EXIT_REGION_V18D", False)
        c = FlowCore()
        self.assertEqual(c._end_ok(w, st, [U, U], "food", idx(8, (2, 3))), (True, 3))


class FallbackEarly(unittest.TestCase):
    """FALLBACK_EARLY_V18D (deaths.md P6; live 095556): at (10,1) heading up, l lands early into the bar (9,2) and r is
    the body; straight to the wall is held by the server. v18.2 rated straight not robust and took l."""

    BODY = [(10, 1), (10, 2), (10, 3), (10, 4), (10, 5), (11, 5), (11, 4), (11, 3), (11, 2), (11, 1), (12, 1),
            (13, 1), (14, 1)]
    BARS = [(9, 2), (9, 3), (9, 4), (9, 5)]

    def _fb(self):
        g = grid_of(21, 14)
        w = World(g, {idx(21, c) for c in self.BARS}, (), ())
        body = body_of(21, self.BODY)
        c, mode, why = FlowCore()._fallback(w, body, 0, U, [], g.n - 4)
        return "urdl"[c["d"]]

    def test_straight_to_the_held_wall(self):
        self.assertEqual(self._fb(), "u")

    def test_switch_off(self):
        switch(self, flow_core, "FALLBACK_EARLY_V18D", False)
        self.assertEqual(self._fb(), "l")


class R1Pocket(unittest.TestCase):
    """R1_POCKET_V18D: a robust-1 route ends in a static region of at least 1.5 x the length."""

    def test_small_region(self):
        w = world(8, 8, blocked=[(3, 0), (3, 1), (3, 2), (0, 3), (1, 3), (2, 3)])
        fb = body_of(8, [(1, 1), (2, 1), (2, 2), (2, 3)][:3] + [(4, 4), (5, 4), (6, 4)])
        c = FlowCore()
        st = [(fb, 0)]
        self.assertTrue(c._r1_pocket(w, st, 1))      # A0 = 6 < 9
        self.assertFalse(c._r1_pocket(w, st, 2))
        switch(self, flow_core, "R1_POCKET_V18D", False)
        self.assertFalse(FlowCore()._r1_pocket(w, st, 1))


# ------------------------------------------------------------------------------------------- (d) ordering
class PickupExit(unittest.TestCase):
    """PICKUP_EXIT_V18D (ordering.md P1): the first move after the pickup, for the controller to chain."""

    def test_item_then_food_below(self):
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(10, 12)],
                              items={(10, 7): ("extra10", 8.0)}, score=100, level=2, hud_score=100)
        self.assertEqual(d.kind, "extra10")
        em = d.exit_move
        self.assertIsNotNone(em)
        self.assertEqual((em["cell"], em["dir"], em["chained"], em["late_safe"]), ((10, 7), "d", False, True))
        self.assertEqual(em["next"], (10, 12))
        self.assertTrue(em["early_safe"])

    def test_straight_exit_needs_no_key(self):
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(16, 7)],
                              items={(10, 7): ("extra10", 8.0)}, score=100, level=2, hud_score=100)
        self.assertEqual(d.kind, "extra10")
        self.assertIsNone(d.exit_move)

    def test_food_route_exits_toward_the_item(self):
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(7, 7)],
                              items={(7, 2): ("freeze", 8.0), (7, 12): ("extra10", 0.3)}, score=100, level=2)
        if d.kind == "food" and d.exit_move is not None:
            self.assertIn(d.exit_move["dir"], "ud")

    def test_switch_off(self):
        switch(self, flow_core, "PICKUP_EXIT_V18D", False)
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(10, 12)],
                              items={(10, 7): ("extra10", 8.0)}, score=100, level=2, hud_score=100)
        self.assertIsNone(d.exit_move)


class ExitWide(unittest.TestCase):
    """EXIT_WIDE_V18D (ordering.md P2): arrivals up to +4 moves when the item + food total is 2+ moves shorter."""

    class Stub(FlowCore):
        CANDS = []          # (moves, food leg)

        def _paths_to(self, w, sr, target, kind=None):
            return [(float(m), [R] * m, [0] * m, m, False) for m, _leg in self.CANDS]

        def _replay(self, w, body, pend, dirs):
            return [((len(dirs),), 0)]

        def _end_ok(self, w, states, dirs, kind=None, cell=None):
            return True, 3

        def _robust(self, w, body, pend, h0, dirs, states):
            return 3, None

        def _dist_map(self, w, body, pend):
            leg = dict(self.CANDS)[body[0]]
            return {99: leg}

    def _pick(self, cands):
        c = self.Stub()
        c.CANDS = cands
        c._t0 = __import__("time").perf_counter()
        acc = Route(5, "extra10", 1, [0] * 11, [R] * 10, 10.0, 3, 10, 0)
        acc._h0 = R
        w = world(21, 14)
        r = c._exit_pick(w, (0,), 0, R, None, acc, 3, 8.0, 0.1, [99], frozenset())
        return None if r is None else r.moves

    def test_wider_band(self):
        self.assertEqual(self._pick([(10, 8), (13, 2)]), 13)          # 18 -> 15: switched
        self.assertIsNone(self._pick([(10, 8), (14, 3)]))              # 17: only 1 shorter
        self.assertIsNone(self._pick([(10, 8), (15, 0)]))              # +5: beyond the band
        self.assertEqual(self._pick([(10, 8), (11, 6)]), 11)          # the v18.2 band: any shorter total

    def test_switch_off(self):
        switch(self, flow_core, "EXIT_WIDE_V18D", False)
        self.assertIsNone(self._pick([(10, 8), (13, 2)]))


class PairOrder(unittest.TestCase):
    """PAIR_ORDER_V18D (ordering.md P3): the food on the way first when it saves 2+ moves counting the respawn."""

    KW = dict(food=[(7, 7)], items={(18, 1): ("extra10", 8.0)}, score=100, level=2, hud_score=100, tick_s=0.19)

    def test_food_first(self):
        d = FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", **self.KW)
        self.assertEqual(d.kind, "food")
        self.assertIn("food first", d.reason)

    def test_not_for_a_triple(self):
        kw = dict(self.KW, items={(18, 1): ("triple", 8.0)})
        self.assertEqual(FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", **kw).kind, "triple")

    def test_not_long_at_l4(self):
        body = [(5, 7)] + [(x, 7) for x in range(4, -1, -1)] + [(0, y) for y in range(8, 13)] + [(1, 12), (2, 12)]
        kw = dict(self.KW, level=4)
        self.assertGreater(len(body), 12)
        self.assertEqual(FlowCore().decide(21, 14, body, "r", **kw).kind, "extra10")

    def test_item_too_late(self):
        kw = dict(self.KW, items={(18, 1): ("extra10", 4.4)})     # in time direct (19 moves), not via the food
        self.assertEqual(FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", **kw).kind, "extra10")

    def test_recheck_keeps_the_food_first(self):
        core = FlowCore()
        core.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", now=0.0, **self.KW)
        d = core.decide(21, 14, [(6, 7), (5, 7), (4, 7)], "r", now=0.2, **self.KW)
        self.assertEqual(d.kind, "food")

    def test_switch_off(self):
        switch(self, flow_core, "PAIR_ORDER_V18D", False)
        self.assertEqual(FlowCore().decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", **self.KW).kind, "extra10")


# ------------------------------------------------------------------------------------------- (e) meal guard
class MealGuard(unittest.TestCase):
    """MEAL_GUARD_V18D (score.md 9.3 item 5): no meal in the last 8 s of the level clock unless it is the only
    safe move."""

    def _d(self, left, snake=((5, 7), (4, 7), (3, 7)), food=((7, 7),), obst=(), now=0.0, core=None):
        core = core or FlowCore()
        return core.decide(21, 14, list(snake), "r", food=list(food), obstacles=list(obst), score=100, level=2,
                           now=now, time_left=left)

    def test_food_left_alone_at_the_end(self):
        self.assertEqual(self._d(30).kind, "food")
        d = self._d(6)
        self.assertNotEqual(d.kind, "food")
        self.assertIn("meal guard", d.reason)

    def test_must_eat(self):
        # a corridor along the top row: the food is the only way on
        obst = [(x, 1) for x in range(0, 21)] + [(3, 0)]
        d = self._d(5, snake=((5, 0), (4, 0)), food=((6, 0),), obst=obst)
        self.assertEqual(d.direction, "r")

    def test_clock_estimate(self):
        c = FlowCore()
        c._note_clock(9, 2, 0.0)
        c._note_clock(9, 2, 0.9)
        self.assertAlmostEqual(c.clock_left(0.9), 8.1)
        self.assertAlmostEqual(c.clock_left(5.0), 8.0)      # never more than 1 s below the shown value
        self.assertIsNone(FlowCore().clock_left(1.0))

    def test_switch_off(self):
        switch(self, flow_core, "MEAL_GUARD_V18D", False)
        self.assertEqual(self._d(6).kind, "food")


# ------------------------------------------------------------------------------------------- controller hunk
class ControllerPassesTheInputs(unittest.TestCase):

    def _ctrl(self):
        from arena_bot.controller import Controller
        tr = NS(last_detection=NS(progress=-0.25, head=NS(u=0.0, v=0.0), items=()))
        c = Controller(None, kind="flow", tracker=tr, input_delay_ms=0)
        if c.timing is not None:
            c.timing.store = None
        return c

    def test_timing_and_clock(self):
        c = self._ctrl()
        seen = {}

        class Spy:
            combo_inputs = True
            timing_inputs = True
            timing_dict = staticmethod(FlowCore.timing_dict)

            def decide(self, *a, **k):
                seen.update(k)
                return CoreDecision(None, None, [], [], "none", "spy")
        c.flow_hud_hint = {"score": 5, "level": 2, "time_left": 37}
        st = GameState(21, 14, ((5, 5), (4, 5)), frozenset({(9, 9)}), frozenset(), D.RIGHT)
        c._choose_flow_core(Spy(), st)
        self.assertEqual(seen["time_left"], 37)
        self.assertIn("latency_ms", seen["timing"])

    def test_old_core(self):
        c = self._ctrl()
        seen = {}

        class Old:
            combo_inputs = True

            def decide(self, *a, **k):
                seen.update(k)
                return CoreDecision(None, None, [], [], "none", "old")
        st = GameState(21, 14, ((5, 5), (4, 5)), frozenset({(9, 9)}), frozenset(), D.RIGHT)
        c._choose_flow_core(Old(), st)
        self.assertNotIn("timing", seen)
        self.assertNotIn("time_left", seen)


# ------------------------------------------------------------------------------------------- live cases
def _load_cases():
    if not FIX.exists():
        return None
    return json.load(gzip.open(FIX, "rt"))


def _dec_k(k):
    k = dict(k)
    k["items"] = {tuple(c): (kd, r) for c, kd, r in k["items"]}
    k["obstacles"] = frozenset(tuple(c) for c in k["obstacles"])
    k["food"] = frozenset(tuple(c) for c in k["food"])
    if "taken" in k:
        k["taken"] = tuple((t, kd, tuple(c) if c else None) for t, kd, c in k["taken"])
    return k


@unittest.skipIf(not FIX.exists(), "tests/fixtures_local/v18d_b/cases.json.gz missing")
class LiveCases(unittest.TestCase):
    """The deaths.md planner cases, open loop: the core inputs of the controller replay (live keys mirrored,
    ) on a fresh core; all v18.3 switches off reproduces the v18.2 decision."""

    CASES = _load_cases()

    def run_case(self, name, t):
        core = FlowCore()
        out = None
        for c in self.CASES[name]["calls"]:
            W, H, sn, hd = c["a"]
            k = _dec_k(c["k"])
            d = core.decide(W, H, [tuple(x) for x in sn], hd, **k)
            if abs(k["now"] - t) < 0.005:
                out = d
        self.assertIsNotNone(out)
        return out

    def both(self, name, t):
        on = self.run_case(name, t)
        for s in SWITCHES:
            switch(self, flow_core, s, False)
        off = self.run_case(name, t)
        return off, on

    def test_114029_relaxed_robust1_dead_end(self):
        off, on = self.both("114029", 563.767)
        self.assertEqual((off.kind, off.level, len(off.path)), ("food", 1, 8))
        self.assertEqual(on.kind, "food")
        self.assertGreaterEqual(on.level, 2)

    def test_112317_body_exit_hook_on_food(self):
        off, on = self.both("112317", 140.809)
        self.assertEqual((off.level, len(off.path)), (1, 2))
        self.assertGreaterEqual(on.level, 2)

    def test_112549_body_exit_hook_on_food(self):
        off, on = self.both("112549", 329.893)
        self.assertEqual((off.level, len(off.path)), (1, 2))
        self.assertGreaterEqual(on.level, 2)

    def test_104226_l4_lightning_corner(self):
        off, on = self.both("104226", 335.442)
        self.assertEqual(off.kind, "speed")
        self.assertEqual(on.kind, "food")

    def test_110559_l5_lightning_recheck_chase(self):
        off, on = self.both("110559", 566.441)
        self.assertEqual(off.kind, "speed")
        self.assertEqual(on.kind, "food")

    def test_102233_l5_lightning_box(self):
        off, on = self.both("102233", 562.481)
        self.assertEqual(off.kind, "speed")
        self.assertEqual(on.kind, "food")

    def test_095556_fallback_early_landing(self):
        off, on = self.both("095556", 532.925)
        self.assertEqual((off.direction, off.mode), ("l", "fallback-room"))
        self.assertEqual(on.direction, "u")

    def test_104813_l5_lightning_then_relaxed_food(self):
        off, on = self.both("104813", 456.273)
        self.assertEqual(off.kind, "speed")
        self.assertEqual((on.kind, on.level), ("food", 3))


# v18.6 (flow_core SHORT_ROUTE_V18H / SHORT_ORDER_V18H, tests/test_flow_v18h.py): the route tests of this module check
# the v18.5 route rules (cost search, survival floors, exit pick, pair order, food bank), so those switches are off here.
_V18H_PINS = {"SHORT_ROUTE_V18H": False, "SHORT_ORDER_V18H": False,
              "MEAL_GUARD_OFF_V18I": False}     # v18.7 turns the meal guard off; these tests check the guard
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
