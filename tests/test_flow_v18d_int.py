"""Snake v18.3 integration: the interfaces between the halves.

- CellJitter: FlowTiming.cell_jitter_ms (CELL_JITTER_V18D, turned on by Controller.FLOW_CELL_JITTER_V18D) feeds the
  core's lightning gate through FlowCore.timing_dict.
- GateUsesMeasuredTiming: the gate reads the controller's learned latency, not a constant.
- NeverL5: the lightning is never a target in L5 (flow_core.SPEED_NEVER_L5_V18D, Controller.FLOW_SPEED_NEVER_L5_V18D).
- PickConfirm: an item that vanishes beside the head is a pickup only once confirmed (flow_items.PICK_CONFIRM_V18D).
"""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot import flow_core, flow_items as FI, flow_timing as FT  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_core import CoreDecision, FlowCore, grid_of  # noqa: E402
from arena_bot.flow_items import ItemTracker  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402
import test_flow_v18a as A  # noqa: E402


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def timing(on=True):
    tm = FlowTiming(use_store=False, seed_tick_ms=170, seed_latency_ms=85)
    tm.CELL_JITTER_V18D = on
    tm._tick = 170.0
    return tm


def feed(tm, arrivals):
    """Arrivals one cell apart through the estimator, as observe() calls it (before ``_arrival`` moves on)."""
    for a in arrivals:
        tm._jitter_note(a, 1)
        tm._prev_arrival, tm._arrival = tm._arrival, a


class CellJitter(unittest.TestCase):

    def test_regular_arrivals_have_no_jitter(self):
        tm = timing()
        feed(tm, [10.0 + 0.170 * i for i in range(20)])
        self.assertIsNotNone(tm.cell_jitter_ms)
        self.assertLess(tm.cell_jitter_ms, 0.5)

    def test_alternating_offsets_read_as_jitter(self):
        tm = timing()
        feed(tm, [10.0 + 0.170 * i + (0.012 if i % 2 else -0.012) for i in range(40)])
        self.assertGreater(tm.cell_jitter_ms, 10.0)
        self.assertLess(tm.cell_jitter_ms, 40.0)

    def test_a_small_tick_error_is_not_jitter(self):
        tm = timing()                       # learned 170 ms, the server runs 166 ms: the period follows
        feed(tm, [10.0 + 0.166 * i for i in range(40)])
        self.assertLess(tm.cell_jitter_ms, 2.0)

    def test_unknown_until_enough_cells(self):
        tm = timing()
        feed(tm, [10.0 + 0.170 * i for i in range(5)])
        self.assertIsNone(tm.cell_jitter_ms)

    def test_switch_off(self):
        tm = timing(on=False)
        feed(tm, [10.0 + 0.170 * i for i in range(20)])
        self.assertIsNone(tm.cell_jitter_ms)
        self.assertEqual(len(tm._jit_res), 0)

    def test_lightning_cells_are_not_counted(self):
        tm = timing()
        tm._speed_revert = (99.0, 1.43)
        feed(tm, [10.0 + 0.119 * i for i in range(20)])
        self.assertEqual(len(tm._jit_res), 0)

    def test_a_phase_break_starts_a_new_run(self):
        tm = timing()
        feed(tm, [10.0 + 0.170 * i for i in range(10)])
        n = len(tm._jit_res)
        feed(tm, [20.0 + 0.170 * i for i in range(3)])     # a jump (reset or a missed cell): not a residual
        self.assertEqual(len(tm._jit_res), n + 2)
        self.assertLess(tm.cell_jitter_ms, 0.5)

    def test_a_reset_arrival_restarts_the_run(self):
        tm = timing()
        feed(tm, [10.0 + 0.170 * i for i in range(10)])
        n = len(tm._jit_res)
        tm._arrival = None                  # reset_tracking / a level change / a freeze re-anchor
        feed(tm, [10.0 + 0.170 * 10.4])
        self.assertEqual(len(tm._jit_res), n)

    def test_timing_dict_prefers_the_measured_jitter(self):
        tm = timing()
        feed(tm, [10.0 + 0.170 * i + (0.012 if i % 2 else -0.012) for i in range(40)])
        self.assertAlmostEqual(FlowCore.timing_dict(tm)["jitter_ms"], tm.cell_jitter_ms)
        tm.CELL_JITTER_V18D = False
        tm._steady_ticks = [170.0] * 30
        self.assertEqual(FlowCore.timing_dict(tm)["jitter_ms"], 0.0)        # part B's estimate from the ticks

    def test_controller_turns_it_on(self):
        c = A.ctrl()
        self.assertTrue(Controller.FLOW_CELL_JITTER_V18D)
        self.assertTrue(c.timing.CELL_JITTER_V18D)
        self.assertFalse(FlowTiming.CELL_JITTER_V18D)          # off on the class, like the other *_V18D timing switches


class GateUsesMeasuredTiming(unittest.TestCase):
    """The gate's latency is the controller's learned FlowTiming.latency_ms (the v18.3 latency cuts move it), passed
    by _choose_flow_core on every call."""

    def _run(self, c, level=3):
        seen = {}

        class Spy:
            combo_inputs = True
            timing_inputs = True
            timing_dict = staticmethod(FlowCore.timing_dict)

            def decide(self, *a, **k):
                seen.update(k)
                return CoreDecision(None, None, [], [], "none", "spy")
        c.flow_hud_hint = {"score": 5, "level": level, "time_left": 37}
        st = GameState(21, 14, ((5, 5), (4, 5)), frozenset({(9, 9)}), frozenset(), D.RIGHT)
        c._choose_flow_core(Spy(), st)
        return seen["timing"]

    def test_learned_latency_reaches_the_gate(self):
        c = A.ctrl()
        c.timing._lat_bayes = 72.0
        self.assertEqual(self._run(c)["latency_ms"], 72.0)
        c.timing._lat_bayes = 108.0
        self.assertEqual(self._run(c)["latency_ms"], 108.0)

    def test_gate_follows_the_measurement_at_l3(self):
        # L3 boosted tick 167 / 1.43 = 116.8 ms: open at 72 + 8, closed at 110 + 12
        core = FlowCore()
        core._timing = {"latency_ms": 72.0, "jitter_ms": 8.0, "base_tick_ms": 167.0}
        self.assertTrue(core.speed_gate_open(3))
        core._timing = {"latency_ms": 110.0, "jitter_ms": 12.0, "base_tick_ms": 167.0}
        self.assertFalse(core.speed_gate_open(3))


class NeverL5(unittest.TestCase):
    """User rule (firm): the lightning is never taken in L5, whatever the gate switches say."""

    def _targets(self, level, timing=None):
        core = FlowCore()
        if timing is not None:
            core._timing = timing
        bl, gr, sh, tg = core._classify(grid_of(21, 14), set(), (), [(1, 1)], {(5, 5): ("speed", 8.0)}, 1000, level, 3)
        return {t[3] for t in tg}, (5 * 21 + 5) in bl

    def test_gate_off_still_never_l5(self):
        switch(self, flow_core, "SPEED_GATE_V18D", False)
        self.assertEqual(self._targets(5), (set(["food"]), True))
        self.assertIn("speed", self._targets(3)[0])         # below L5 the v18.2 rule applies with the gate off

    def test_gate_never_level_is_capped_at_5(self):
        switch(self, flow_core, "SPEED_NEVER_LEVEL_V18D", 9)
        core = FlowCore()
        core._timing = {"latency_ms": 40.0, "jitter_ms": 0.0, "base_tick_ms": 152.5}
        self.assertFalse(core.speed_gate_open(5))

    def test_level_read_from_the_tick(self):
        switch(self, flow_core, "SPEED_GATE_V18D", False)
        self.assertTrue(self._targets(None, {"base_tick_ms": 152.5})[1])
        self.assertFalse(self._targets(None, {"base_tick_ms": 190.0})[1])

    def test_switch_off(self):
        switch(self, flow_core, "SPEED_GATE_V18D", False)
        switch(self, flow_core, "SPEED_NEVER_L5_V18D", False)
        self.assertIn("speed", self._targets(5)[0])

    def test_shipping_defaults(self):
        self.assertTrue(flow_core.SPEED_NEVER_L5_V18D and flow_core.SPEED_GATE_V18D)
        self.assertEqual(flow_core.SPEED_NEVER_LEVEL_V18D, 4)
        for lv in (4, 5):
            self.assertNotIn("speed", self._targets(lv, {"latency_ms": 40.0, "jitter_ms": 0.0})[0])

    def test_legacy_planner_tick(self):
        c = A.ctrl()
        for lv, banned in ((1, False), (3, False), (4, True), (5, True)):
            c.flow_hud_hint = {"level": lv}
            self.assertEqual(c._flow_speed_banned(), banned, lv)
        switch(self, flow_core, "SPEED_GATE_V18D", False)
        c.flow_hud_hint = {"level": 4}
        self.assertFalse(c._flow_speed_banned())
        c.flow_hud_hint = {"level": 5}
        self.assertTrue(c._flow_speed_banned())
        switch(self, Controller, "FLOW_SPEED_NEVER_L5_V18D", False)
        self.assertFalse(c._flow_speed_banned())


def st(head, nxt, prev=None):
    snake = (head, nxt) + ((prev,) if prev else ())
    return GameState(21, 14, snake, frozenset(), frozenset(), D.RIGHT)


class PickConfirm(unittest.TestCase):
    """At the 30 ms loop a one-frame item misread beside the head made a false pickup (helmet wrap, lightning tick)."""

    def _seen(self, kind="shield"):
        tr = ItemTracker()
        tr.update(st((3, 2), (2, 2)), {(4, 2): kind}, 0.0)
        return tr

    def test_one_missing_frame_is_not_a_pickup(self):
        tr = self._seen()
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {}, 0.03), [])
        self.assertFalse(tr.active("shield", 0.03) or tr.shield_since is not None)
        self.assertIn((4, 2), tr.pending_pick)

    def test_a_misread_keeps_the_first_sighting(self):
        tr = self._seen()
        tr.update(st((3, 2), (2, 2)), {}, 0.03)
        n_seen = len(tr.seen)
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {(4, 2): "shield"}, 0.06), [])
        self.assertEqual(tr.first_seen[(4, 2)], ("shield", 0.0))
        self.assertEqual(len(tr.seen), n_seen)                  # no new sighting
        self.assertEqual(tr.pick_cancels, 1)
        self.assertEqual(tr.taken, [])

    def test_confirmed_after_two_frames_and_50_ms(self):
        tr = self._seen()
        tr.update(st((3, 2), (2, 2)), {}, 0.03)
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {}, 0.06), [])       # 2 frames, 30 ms: not yet
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {}, 0.09), ["shield"])
        self.assertEqual(tr.taken[-1], (0.03, "shield", (4, 2)))            # the first missing frame's time
        self.assertEqual(tr.shield_since, 0.03)

    def test_slow_frames_confirm_on_the_second(self):
        tr = self._seen("speed")
        tr.update(st((3, 2), (2, 2)), {}, 0.06)
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {}, 0.12), ["speed"])
        self.assertAlmostEqual(tr.effects["speed"], 0.06 + FI.EFFECT_S["speed"])

    def test_head_in_the_cell_confirms_at_once(self):
        tr = self._seen()
        tr.update(st((3, 2), (2, 2)), {}, 0.03)
        self.assertEqual(tr.update(st((4, 2), (3, 2)), {}, 0.045), ["shield"])

    def test_under_the_front_is_taken_at_once(self):
        tr = self._seen("extra10")
        self.assertEqual(tr.update(st((4, 2), (3, 2)), {}, 0.03), ["extra10"])
        self.assertEqual(tr.pending_pick, {})

    def test_not_beside_the_head_expires_as_before(self):
        tr = ItemTracker()
        tr.update(st((3, 2), (2, 2)), {(9, 9): "extra50"}, 0.0)
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {}, 0.03), [])
        self.assertIn((9, 9), tr.gone)
        self.assertEqual(tr.pending_pick, {})

    def test_triples_keep_the_v18f_rule(self):
        tr = self._seen("triple")
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {}, 0.03), [])
        self.assertIn((4, 2), tr.gone)                          # TRIPLE_TAKEN_V18F: waits for the head
        self.assertEqual(tr.pending_pick, {})
        self.assertEqual(tr.update(st((4, 2), (3, 2)), {}, 0.06), ["triple"])

    def test_pending_is_not_a_planning_item(self):
        tr = self._seen()
        tr.update(st((3, 2), (2, 2)), {}, 0.03)
        self.assertEqual(FI.planning_items(st((3, 2), (2, 2)), {}, tr, 0.03), {})

    def test_switch_off(self):
        switch(self, FI, "PICK_CONFIRM_V18D", False)
        tr = self._seen()
        self.assertEqual(tr.update(st((3, 2), (2, 2)), {}, 0.03), ["shield"])

    def test_controller_head_on_item_at_confirmation(self):
        for head, expect in (((7, 5), True), ((6, 5), False)):
            c = A.ctrl()
            c.FLOW_ITEMS = True
            seen = []
            c.timing.expect_speed = lambda f, now, dur, head_on_item=None: seen.append(head_on_item)
            beside = A.gs([(6, 5), (5, 5), (4, 5)])
            c.tracker.last_detection = NS(progress=0.0, items=[((7, 5), "speed")], head=NS(u=6.0, v=5.0))
            c._flow_items_update(beside, 10.0)
            c.tracker.last_detection = NS(progress=0.0, items=[], head=NS(u=6.0, v=5.0))
            c._flow_items_update(beside, 10.03)                 # gone beside the head: pending
            self.assertEqual(seen, [])
            later = A.gs([head, (6, 5), (5, 5)] if head != (6, 5) else [(6, 5), (5, 5), (4, 5)])
            c._flow_items_update(later, 10.06 if head == (7, 5) else 10.09)
            self.assertEqual(seen, [expect])


if __name__ == "__main__":
    unittest.main()
