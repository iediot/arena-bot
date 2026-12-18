"""Snake v18.2 part B: score and planner. Each switch is tested on and off.

Live evidence: (sections 3.3-3.6, 6) and the replays in
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot import flow_core, flow_items  # noqa: E402
from arena_bot.flow_core import ComboRound, CoreDecision, FlowCore, Route, grid_of  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402
from test_flow_core import world, body_of, idx  # noqa: E402

U, R, Dn, L = 0, 1, 2, 3


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def feed(cr, seq):
    """seq: [(t, hud or None, [(t_taken, kind, cell), ...])]"""
    for t, hud, taken in seq:
        cr.update(hud, taken, t)


# ------------------------------------------------------------------------------------------------ 1 combo
class ComboRoundState(unittest.TestCase):
    """COMBO_ROUND_V18C: the round's combo state from HUD steps (+10, +50, x3 triple, 2 (a + v) combo) and pickups."""

    # live 222557, 0-58 s: two +10 pickups, two triples, the third +10 (never reported by the tracker) fires the combo
    LIVE_222557 = [(0.1, 0, []), (3.2, 1, []), (6.8, 1, [(6.7, "extra10", (3, 3))]), (7.4, 11, []), (11.5, 12, []),
                   (12.9, 12, [(12.8, "extra10", (4, 4))]), (13.5, 22, []), (15.3, 22, [(15.3, "triple", (5, 5))]),
                   (15.5, 69, []), (20.6, 70, []), (23.6, 210, []), (24.0, 210, [(23.8, "triple", (6, 6))]),
                   (27.7, 211, []), (51.0, 222, []), (54.1, 464, []), (57.1, 465, [])]

    def test_live_222557_combo_read_from_the_hud(self):
        cr = ComboRound()
        feed(cr, self.LIVE_222557)
        self.assertTrue(cr.fired and cr.decided)
        self.assertFalse(cr.unsure)
        self.assertEqual(cr.kinds, ["extra10"] * 3)
        self.assertEqual(cr.pending, [])                    # both triples matched to their x3 steps
        self.assertIsNone(cr.state("extra50", 500, 0.7))     # decided: never skip again

    def test_live_223413_combo_and_triple(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (20.4, 8, []), (21.5, 8, [(21.4, "extra50", (1, 1))]), (22.4, 58, []),
                  (29.8, 60, [(29.7, "triple", (2, 2))]), (30.5, 180, []), (39.6, 184, []),
                  (41.0, 184, [(40.9, "extra50", (3, 3))]), (41.7, 234, []), (45.4, 234, [(45.3, "extra50", (4, 4))]),
                  (45.7, 570, [])])
        self.assertTrue(cr.fired)
        self.assertEqual(cr.kinds, ["extra50"] * 3)

    def test_hud_lag_below_10_is_not_a_reset(self):
        # the first score item is taken at a HUD score of 5 (the HUD lags ~1 s): the pickup counts at once and the
        # HUD step confirms it later without counting it twice
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (1.0, 1, []), (2.0, 2, []), (3.0, 3, []), (3.5, 4, []), (3.9, 5, []), (4.0, 5, [(4.0, "extra10", (2, 2))])])
        self.assertEqual(cr.state("extra10", 5, 0.7), None)
        self.assertEqual(cr.state("extra50", 100, 0.7), "skip")     # provisional ['extra10']
        feed(cr, [(5.0, 15, [(4.0, "extra10", (2, 2))])])          # the same pickup again: ignored
        self.assertEqual(cr.kinds, ["extra10"])
        self.assertEqual(cr.pending, [])

    def test_different_kinds_decide_it(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (7.0, 11, []), (13.0, 62, [])])
        self.assertTrue(cr.decided)
        self.assertFalse(cr.fired)
        self.assertIsNone(cr.state("extra10", 1000, 0.7))
        self.assertIsNone(cr.state("extra50", 1000, 0.7))

    def test_three_items_decide_it_even_without_the_x2(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (5.0, 10, []), (10.0, 20, []), (15.0, 30, [])])     # x2 not seen (misread)
        self.assertTrue(cr.decided)

    def test_unreadable_step_makes_it_unsure(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (5.0, 10, []), (6.0, 400, [])])
        self.assertTrue(cr.unsure)
        self.assertIsNone(cr.state("extra50", 400, 0.7))           # unsure: take the item

    def test_joined_late_is_unsure(self):
        cr = ComboRound()
        feed(cr, [(100.0, 523, [])])
        self.assertTrue(cr.unsure)
        self.assertIsNone(cr.state("extra50", 523, 0.7))

    def test_false_pickup_dropped_while_the_hud_reads(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (5.0, 11, []), (6.0, 11, [(6.0, "extra50", (4, 4))])])
        self.assertIsNone(cr.state("extra50", 100, 0.7))            # provisional [10, 50]: no skip meanwhile
        for k in range(10):
            cr.update(11, (), 6.5 + k * 0.5)
        self.assertEqual(cr.pending, [])
        self.assertFalse(cr.unsure)
        self.assertEqual(cr.state("extra50", 100, 0.7), "skip")     # back to ['extra10']

    def test_unconfirmed_pickup_while_the_hud_is_blank_is_unsure(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (5.0, 11, []), (6.0, None, [(6.0, "extra50", (4, 4))])])
        for k in range(10):
            cr.update(None, (), 6.5 + k * 0.5)
        self.assertTrue(cr.unsure)

    def test_lower_reading_ignored_then_accepted_when_held(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (5.0, 11, []), (6.0, 1, []), (6.5, 11, []), (7.0, 12, [])])
        self.assertEqual(cr.kinds, ["extra10"])
        self.assertFalse(cr.unsure)
        feed(cr, [(8.0, 2, []), (9.0, 2, []), (11.5, 2, [])])
        self.assertEqual(cr.hud, 2)

    def test_genuine_skip_capped(self):
        cr = ComboRound()
        feed(cr, [(0.1, 0, []), (5.0, 10, [])])
        for k in range(3):
            self.assertEqual(cr.state("extra50", 100, 0.7, (k, 1), 3), "skip")
        self.assertEqual(cr.state("extra50", 100, 0.7, (0, 1), 3), "skip")      # the same item again
        self.assertIsNone(cr.state("extra50", 100, 0.7, (9, 9), 3))            # a 4th item is taken
        self.assertEqual(cr.state("extra10", 100, 0.7, (9, 9), 3), None)


class ComboInTheCore(unittest.TestCase):
    """The core keeps one ComboRound per round; nothing clears it (v18.1: the HUD blank at a level change made the
    controller pass its own estimate, ~0, which cleared the list: live 222557, 223413, 225451)."""

    SNAKE = [(10, 7), (9, 7), (8, 7)]

    def _dec(self, core, now, hud, score, items=None, taken=None):
        return core.decide(21, 14, self.SNAKE, "r", food=[(2, 2)], items=items or {}, score=score, level=2,
                           now=now, hud_score=hud, taken=taken if taken is not None else ())

    def _after_level_change(self, core):
        # combo fired at 54 s (10-10-10), level change at 60 s: HUD blank, the controller passes its estimate 0
        for t, hud in ((0.1, 0), (7.4, 11), (13.5, 22), (51.0, 222), (54.1, 464), (57.1, 465)):
            self._dec(core, t, hud, hud)
        self._dec(core, 63.1, None, 0)
        self._dec(core, 63.2, 466, 466)
        # the pickup: reported by the tracker (v18.2 input) and seen vanishing under the head (v18.1 inference)
        self._dec(core, 69.4, 466, 466, items={(10, 7): ("extra10", 2.0)})
        self._dec(core, 69.5, 466, 466, taken=[(69.5, "extra10", (10, 7))])
        self._dec(core, 70.3, 477, 477)
        return self._dec(core, 78.0, 478, 478, items={(14, 7): ("extra50", 8.0)})

    def test_no_reset_at_the_level_change(self):
        core = FlowCore()
        dec = self._after_level_change(core)
        self.assertTrue(core.combo.decided)
        self.assertEqual(dec.kind, "extra50")

    def test_switch_off_restores_the_v181_reset(self):
        switch(self, flow_core, "COMBO_ROUND_V18C", False)
        core = FlowCore()
        dec = self._after_level_change(core)
        self.assertNotEqual(dec.kind, "extra50")         # the v18.1 bug: skipped as an obstacle

    def test_without_the_new_inputs_the_score_is_read_as_the_hud(self):
        core = FlowCore()
        core.decide(21, 14, [(4, 5), (3, 5)], "r", food=[(1, 1)], items={(5, 5): ("extra10", 8.0)}, score=0)
        core.decide(21, 14, [(5, 5), (4, 5), (3, 5)], "r", food=[(1, 1)], items={}, score=0, now=0.2)
        core.decide(21, 14, [(6, 5), (5, 5), (4, 5)], "r", food=[(1, 1)], items={}, score=10, now=1.2)
        self.assertEqual(core.combo.kinds, ["extra10"])

    def test_reset_keeps_a_given_round_state(self):
        cr = ComboRound()
        core = FlowCore(combo=cr)
        core.reset()
        self.assertIs(core.combo, cr)


class ComboShared(unittest.TestCase):
    """One state per round for every controller instance: runtime._fresh_controller hands the round's flow_planner
    (which carries the core and its ComboRound) to each probe; the controller passes the HUD score alone and the
    tracker's pickups."""

    def _ctrl(self):
        from arena_bot.controller import Controller
        tr = NS(last_detection=NS(progress=-0.25, head=NS(u=0.0, v=0.0), items=()))
        c = Controller(None, kind="flow", tracker=tr, input_delay_ms=0)
        if c.timing is not None:
            c.timing.store = None
        return c

    def test_probe_controllers_share_the_round_state(self):
        from arena_bot.runtime import ContinuousController
        cc = ContinuousController(self._ctrl)
        probe = cc._fresh_controller()
        self.assertIsNot(probe, cc.active)
        self.assertIs(probe.flow_planner.core17.combo, cc.active.flow_planner.core17.combo)
        cc.new_round()
        self.assertIsNot(cc.active.flow_planner.core17.combo, probe.flow_planner.core17.combo)

    def test_controller_passes_the_hud_score_and_the_pickups(self):
        c = self._ctrl()
        seen = {}

        class Spy:
            combo_inputs = True

            def decide(self, *a, **k):
                seen.update(k)
                return CoreDecision(None, None, [], [], "none", "spy")
        c.flow_hud_hint = {"score": None, "level": 2}
        c.flow_score_est = 0
        c.flow_item_tracker = NS(taken=[(1.0, "extra10", (3, 3))], remaining=lambda cell, now: 8.0, target=None)
        st = GameState(21, 14, ((5, 5), (4, 5)), frozenset({(9, 9)}), frozenset(), D.RIGHT)
        c._choose_flow_core(Spy(), st)
        self.assertIsNone(seen["hud_score"])
        self.assertEqual(seen["score"], 0)
        self.assertEqual(seen["taken"], ((1.0, "extra10", (3, 3)),))

    def test_a_core_without_the_inputs_is_called_as_before(self):
        c = self._ctrl()
        seen = {}

        class Old:
            def decide(self, *a, **k):
                seen.update(k)
                return CoreDecision(None, None, [], [], "none", "old")
        st = GameState(21, 14, ((5, 5), (4, 5)), frozenset({(9, 9)}), frozenset(), D.RIGHT)
        c._choose_flow_core(Old(), st)
        self.assertNotIn("hud_score", seen)


# --------------------------------------------------------------------------------------- 2 helmet, lightning
class HelmetAndLightning(unittest.TestCase):
    """User decisions 2026-12-11: the helmet is a target again; the lightning is a target at every level; the
    snowflake stays an obstacle.  (v18.3: pinned to the v18.2 lightning rule, SPEED_GATE_V18D off; the gate is tested
    in test_flow_v18d_b.py)"""

    def setUp(self):
        switch(self, flow_core, "SPEED_GATE_V18D", False)
        switch(self, flow_core, "SPEED_NEVER_L5_V18D", False)   # v18.3 integration: the L5 ban is its own switch

    def _cls(self, items, level=2, length=3, score=1000):
        core = FlowCore()
        bl, gr, sh, tg = core._classify(grid_of(21, 14), set(), (), [(1, 1)], items, score, level, length)
        return {t[3]: t for t in tg}, bl

    def test_helmet_is_a_tier2_target(self):
        t, bl = self._cls({(5, 5): ("shield", 8.0)})
        self.assertEqual(t["shield"][:2], (2, 0))
        self.assertFalse(bl)
        self.assertEqual(flow_items.tier_of("shield", 3, 10 ** 6), 2)
        dec = FlowCore().decide(21, 14, [(10, 7), (9, 7), (8, 7)], "r", food=[(2, 2)],
                                items={(14, 7): ("shield", 8.0)}, score=100, level=3, hud_score=100)
        self.assertEqual(dec.kind, "shield")

    def test_helmet_switch_off(self):
        switch(self, flow_core, "HELMET_TARGET_V18C", False)
        switch(self, flow_items, "HELMET_TARGET_V18C", False)
        t, bl = self._cls({(5, 5): ("shield", 8.0)})
        self.assertNotIn("shield", t)
        self.assertIsNone(flow_items.tier_of("shield", 3, 10 ** 6))

    def test_lightning_at_every_level(self):
        for lv in (1, 3, 5):
            t, bl = self._cls({(5, 5): ("speed", 8.0)}, level=lv)
            self.assertIn("speed", t, lv)
            self.assertNotIn(5 * 21 + 5, bl)

    def test_lightning_switch_off(self):
        switch(self, flow_core, "SPEED_ANY_LEVEL_V18C", False)
        t, bl = self._cls({(5, 5): ("speed", 8.0)}, level=3)
        self.assertNotIn("speed", t)
        self.assertIn(5 * 21 + 5, bl)

    def test_snowflake_stays_an_obstacle(self):
        t, bl = self._cls({(5, 5): ("freeze", 8.0)}, level=5)
        self.assertNotIn("freeze", t)
        self.assertIn(5 * 21 + 5, bl)
        switch(self, flow_core, "FREEZE_TARGET_V18C", True)        # experiment only
        t, bl = self._cls({(5, 5): ("freeze", 8.0)}, level=5)
        self.assertIn("freeze", t)

    def test_coiling_snake_leaves_the_lightning(self):
        t, bl = self._cls({(5, 5): ("speed", 8.0)}, level=5, length=120)
        self.assertNotIn("speed", t)
        self.assertNotIn(5 * 21 + 5, bl)                          # passable
        switch(self, flow_core, "SPAWN_UNBLOCK_V18C", False)
        t, _ = self._cls({(5, 5): ("speed", 8.0)}, level=5, length=120)
        self.assertIn("speed", t)

    def test_core_walls_stay_solid_with_the_helmet_target(self):
        core = FlowCore()
        dec = core.decide(21, 14, [(0, 6), (1, 6), (2, 6)], "l", food=[(20, 6)], items={(10, 10): ("shield", 6.0)},
                          score=10, level=2, now=0.0)
        self.assertTrue(all(0 <= x < 21 and 0 <= y < 14 for x, y in dec.path), dec.path)
        self.assertNotEqual(dec.direction, "l")


# ---------------------------------------------------------------------------------------------- 3 re-check
class TierRecheck(unittest.TestCase):
    """TIER_RECHECK_V18C: a triple that failed its first build (walled in) becomes reachable while the food route is
    kept."""

    def _run(self):
        core = FlowCore()
        obs = [(8, 2), (8, 4), (7, 3), (9, 3)]
        d1 = core.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", obstacles=obs, food=[(18, 12)],
                         items={(8, 3): ("triple", 8.0)}, score=50, level=2, now=0.0)
        d2 = core.decide(21, 14, [(6, 7), (5, 7), (4, 7)], "r", obstacles=[], food=[(18, 12)],
                         items={(8, 3): ("triple", 7.8)}, score=50, level=2, now=0.2)
        return d1, d2

    def test_triple_taken_once_reachable(self):
        d1, d2 = self._run()
        self.assertEqual(d1.kind, "food")
        self.assertEqual((d2.kind, d2.replan), ("triple", "recheck"))

    def test_once_per_head_cell(self):
        core = FlowCore()
        obs = [(8, 2), (8, 4), (7, 3), (9, 3)]
        for k, extra in enumerate(([], [(0, 0)], [(0, 1)])):
            core.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", obstacles=obs + extra, food=[(18, 12)],
                        items={(8, 3): ("triple", 8.0)}, score=50, level=2, now=0.05 * k)
        self.assertEqual(core.stats.get("rechecks", 0), 1)     # three decisions on one head cell: one re-check

    def test_switch_off(self):
        switch(self, flow_core, "TIER_RECHECK_V18C", False)
        d1, d2 = self._run()
        self.assertEqual(d2.kind, "food")


# --------------------------------------------------------------------------------------- 4 eat sooner
class ExitTowardsFood(unittest.TestCase):
    """EXIT_FOOD_V18C: among item routes within +1 move, the exit nearest the food (the meal after the pickup comes
    sooner; that meal is the one that can spawn the next item)."""

    def _dec(self):
        core = FlowCore()
        d = core.decide(21, 14, [(5, 7), (4, 7), (3, 7)], "r", food=[(8, 12)], items={(8, 5): ("extra10", 8.0)},
                        score=50, level=2, now=0.0)
        return d, core

    def test_exit_points_to_the_food(self):
        d, core = self._dec()
        self.assertEqual(d.kind, "extra10")
        self.assertEqual(d.path[-2], (7, 5))           # arrives heading right: the food is below, not behind
        self.assertEqual(core.stats.get("exit_food"), 1)

    def test_switch_off(self):
        switch(self, flow_core, "EXIT_FOOD_V18C", False)
        d, _ = self._dec()
        self.assertEqual(d.path[-2], (8, 6))           # arrives heading up, away from the food


class NoBank(unittest.TestCase):
    """NO_BANK_V18C: no "food first, then the item" route: that meal spawns nothing (an item is on the board)."""

    def _dec(self):
        return FlowCore().decide(21, 14, [(10, 7), (9, 7), (8, 7)], "r", food=[(12, 8)],
                                 items={(16, 7): ("extra50", 8.0)}, score=50, level=2)

    def test_item_first(self):
        d = self._dec()
        self.assertEqual(d.kind, "extra50")
        self.assertNotIn((12, 8), d.path)
        self.assertNotIn("banked", d.reason)

    def test_switch_off(self):
        switch(self, flow_core, "NO_BANK_V18C", False)
        d = self._dec()
        self.assertIn((12, 8), d.path)


class BodyExit(unittest.TestCase):
    """BODY_EXIT_V18C: a pickup with the body straight ahead (the server holds the move until the turn out) is a
    candidate when a turn out is tail-safe: cost +mu_late, robust 1 (live 230946 at 221 s: the triple 2-3 moves away
    took 44 moves)."""

    CELLS = [(1, 3), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (4, 4), (4, 3), (4, 2), (4, 1)]

    def _run(self):
        w = world(8, 8, grow=[(3, 3)])
        b = body_of(8, self.CELLS)
        core = FlowCore()
        states = core._replay(w, b, 0, [R, R])
        cap = core._end_ok(w, states, [R, R])
        sr = core._search(w, b, 0, R, set(), frozenset([idx(8, (3, 3))]))
        cands = core._paths_to(w, sr, idx(8, (3, 3)))
        return cap, cands

    def test_body_ahead_arrival_kept(self):
        cap, cands = self._run()
        self.assertEqual(cap, (True, 1))
        c = [x for x in cands if x[1][-1] == R]
        self.assertTrue(c)
        self.assertEqual(c[0][4], 2)                   # marked: not one of the n cheapest slots

    def test_switch_off(self):
        switch(self, flow_core, "BODY_EXIT_V18C", False)
        cap, cands = self._run()
        self.assertEqual(cap, (True, 0))
        self.assertNotIn(R, [x[1][-1] for x in cands])

    def test_body_exits_do_not_take_the_slots(self):
        cands = [(1.0, [0], [], 1, 2), (2.0, [1], [], 1, False), (3.0, [2], [], 1, 2), (4.0, [3], [], 1, False),
                 (5.0, [0, 1], [], 2, False), (6.0, [0, 2], [], 2, False)]
        top = FlowCore._top(cands, 3)
        self.assertEqual([c[0] for c in top], [1.0, 2.0, 3.0, 4.0, 5.0])

    def test_live_230946_triple(self):
        body = [(0, 4), (0, 3), (0, 2), (0, 1), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (6, 1), (7, 1), (8, 1), (8, 2),
                (8, 3), (8, 4), (8, 5), (8, 6), (9, 6), (10, 6), (11, 6)]
        bars = [(10, 5), (11, 5), (12, 5), (13, 5), (14, 5), (17, 2), (18, 2), (19, 2), (20, 2), (12, 7)]
        kw = dict(obstacles=bars, food=[(11, 13)], items={(1, 2): ("triple", 7.9)}, score=13100, level=3, now=221.2,
                  tick_s=0.17)
        d = FlowCore().decide(21, 14, body, "d", **kw)
        self.assertEqual((d.kind, len(d.path)), ("triple", 3))
        switch(self, flow_core, "BODY_EXIT_V18C", False)
        d = FlowCore().decide(21, 14, body, "d", **kw)
        self.assertGreater(len(d.path), 15)


class EarlyGrace(unittest.TestCase):
    """EARLY_GRACE_V18C: an early landing whose next straight cell is the wall is held by the server (a turn out
    follows): robust 2, and such a route beats a search-around detour more than early_extra moves longer. Live
    223413 at 88.16 s (forecast state, 2 cells of hidden growth): food 1 move away, v18.1 took a 19-move loop."""

    BODY = [(9, 12), (10, 12), (11, 12), (12, 12), (12, 11), (12, 10), (13, 10), (14, 10), (15, 10), (16, 10),
            (16, 9), (16, 8), (16, 7)]
    BARS = [(14, 11), (14, 12), (14, 13)]

    def _dec(self):
        return FlowCore().decide(21, 14, self.BODY, "l", obstacles=self.BARS, food=[(9, 13)], pending=2,
                                 items={(3, 4): ("freeze", 4.1)}, score=1931, level=2, tick_s=0.18, now=88.16)

    def test_live_223413_food_below_the_head(self):
        d = self._dec()
        self.assertEqual(d.path, [(9, 13)])

    def test_switch_off(self):
        switch(self, flow_core, "EARLY_GRACE_V18C", False)
        d = self._dec()
        self.assertEqual(len(d.path), 19)               # the live loop

    def test_body_ahead_is_not_held(self):
        # live v17 151943: an early landing in front of the body killed; still banned (test_flow_v18.EarlyFatal)
        self.assertFalse(flow_core.CoreParams().early_grace_body)


# ---------------------------------------------------------------------------------------- 5 spawn unblock
class SpawnUnblock(unittest.TestCase):
    """SPAWN_UNBLOCK_V18C: every item on the board blocks spawns: short snakes clear it on any robust-1 route, long
    snakes only on robust 2 (not the scissors, which make them short)."""

    def _ok(self, length, kind="shield", moves=10, level=1):
        core = FlowCore()
        core._len = length
        core._dist = {idx(21, (1, 1)): 2}
        core._food_now = [idx(21, (1, 1))]
        r = Route(0, kind, 2, [], [0] * moves, float(moves), level, moves, 0)
        return core._route_ok(r, kind, 0, 0, frozenset())

    def test_short_snake_any_robust1_route(self):
        self.assertTrue(self._ok(8))
        self.assertFalse(self._ok(20))                  # middle lengths: the v18 rule (+2 moves of the food)
        self.assertTrue(self._ok(20, moves=4))

    def test_long_snake_needs_robust_2(self):
        self.assertFalse(self._ok(40, moves=3))
        self.assertTrue(self._ok(40, moves=3, level=2))
        self.assertTrue(self._ok(40, kind="shrink", moves=3))

    def test_switch_off(self):
        switch(self, flow_core, "SPAWN_UNBLOCK_V18C", False)
        self.assertFalse(self._ok(8))
        self.assertTrue(self._ok(40, moves=3))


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
