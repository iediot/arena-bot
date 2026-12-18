"""Snake v18: fixes from the first live v17 rounds. Each test fails with its switch off."""
from __future__ import annotations

import os
import sys
import unittest
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from v18_pin import v18_strategy  # noqa: E402  (v19)
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot import flow_core  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_core import CoreParams, FlowCore  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.model import Direction as D, GameState, Plan  # noqa: E402
from arena_bot.controller import Decision  # noqa: E402
from test_flow_core import world, body_of  # noqa: E402

U, R, Dn, L = 0, 1, 2, 3


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
    c.timing.store = None
    return c


def gs(snake, food=(), obst=(), heading=D.RIGHT, turn_seen=False):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(obst), heading, turn_seen=turn_seen)


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


class TurnSeenGate(unittest.TestCase):
    """Live v17: 131 of 1,898 keys repeated the heading the snake already had (v15: 0)."""

    def _run(self):
        c = ctrl()
        body = ((6, 6), (5, 6), (4, 6))
        c.timing._pending_dir = D.UP                  # our 'up' key is outstanding
        s1 = c._flow_turn_seen_gate(gs(body, heading=D.UP, turn_seen=True))
        self.assertEqual(s1.direction, D.UP)          # frame 1: kept, the ack clears the pending key
        c.timing._pending_dir = None
        return c._flow_turn_seen_gate(gs(body, heading=D.UP, turn_seen=True))

    def test_mark_kept_in_the_corner_after_the_ack(self):
        s2 = self._run()
        self.assertEqual(s2.direction, D.UP)          # frame 2, same corner cell: still the new heading
        self.assertTrue(s2.turn_seen)

    def test_switch_off_restores_the_stale_heading(self):
        switch(self, Controller, "FLOW_TS_GATE_V18", False)
        self.assertEqual(self._run().direction, D.RIGHT)

    def test_jitter_still_dropped(self):
        c = ctrl()
        s = c._flow_turn_seen_gate(gs(((6, 6), (5, 6), (4, 6)), heading=D.UP, turn_seen=True))
        self.assertEqual(s.direction, D.RIGHT)        # no key of ours, no remembered turn: sprite jitter


class KeySanity(unittest.TestCase):
    def _dec(self, d):
        c = ctrl()
        c._flow_ts_kept = (D.UP, (6, 6))
        st = gs(((6, 6), (5, 6), (4, 6)), heading=D.RIGHT)   # a stale heading reached the planner
        return c._flow_no_reverse(Decision(Plan(d, ((6, 5),), "x"), "x", True), st)

    def test_repeat_and_reverse_of_the_seen_turn_blocked(self):
        self.assertIsNone(self._dec(D.UP).plan)
        self.assertIsNone(self._dec(D.DOWN).plan)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_KEY_SANITY_V18", False)
        self.assertIsNotNone(self._dec(D.UP).plan)


class FatalAheadKey(unittest.TestCase):
    """Live v17 151829: 'No safe position' facing the left wall, no key, death; the game held the move."""

    def test_turn_sent_at_the_wall(self):
        c = ctrl()
        st = gs(((0, 9), (1, 9)), food=[(3, 8)], heading=D.LEFT)
        dec = c._flow_no_forecast(st, True)
        self.assertIsNotNone(dec.plan)
        self.assertIn(dec.plan.direction, (D.UP, D.DOWN))

    def test_open_cell_ahead_keeps_the_old_stop(self):
        c = ctrl()
        dec = c._flow_no_forecast(gs(((5, 9), (6, 9)), heading=D.LEFT), True)
        self.assertIsNone(dec.plan)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_WALL_LAST_KEY_V18", False)
        c = ctrl()
        dec = c._flow_no_forecast(gs(((0, 9), (1, 9)), heading=D.LEFT), True)
        self.assertIsNone(dec.plan)


class ShortHeading(unittest.TestCase):
    """Live v17 151829 at 64.57 s: length 2, the new food above the head read as the neck."""

    def _run(self):
        c = ctrl()
        c._flow_short_heading(gs(((4, 9),), heading=D.LEFT))
        c._flow_short_heading(gs(((3, 9),), heading=D.LEFT))
        return c._flow_short_heading(gs(((3, 9), (3, 8)), heading=D.DOWN))

    def test_heading_from_the_head_step(self):
        st = self._run()
        self.assertEqual(st.direction, D.LEFT)
        self.assertEqual(st.snake, ((3, 9), (4, 9)))

    def test_switch_off(self):
        switch(self, Controller, "FLOW_SHORT_HEADING_V18", False)
        self.assertEqual(self._run().direction, D.DOWN)

    def test_real_turn_untouched(self):
        c = ctrl()
        c._flow_short_heading(gs(((4, 9),), heading=D.LEFT))
        c._flow_short_heading(gs(((3, 9),), heading=D.LEFT))
        st = c._flow_short_heading(gs(((3, 8), (3, 9)), heading=D.UP))   # moved up: neck behind the step
        self.assertEqual(st.direction, D.UP)


class PrecausedLanding(unittest.TestCase):
    def _land(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=170, seed_latency_ms=80)
        tm._tick = 170.0
        tm._planned, tm._planned_k = (8, 6), 2
        prev = gs(((5, 6), (4, 6), (3, 6)), heading=D.RIGHT)
        st = gs(((5, 5), (5, 6), (4, 6)), heading=D.UP)
        # the key went out 20 ms before the move it is credited with: the turn was already under way
        tm._landed(prev, st, (D.UP, 10.00, (5, 6)), 10.02, D.UP)
        return tm

    def test_not_learned_not_graded(self):
        tm = self._land()
        self.assertEqual(len(tm._lat_hi), 0)
        self.assertEqual(tm.early, 0)

    def test_switch_off(self):
        switch(self, FlowTiming, "LAT_PRECAUSED_V18", False)
        tm = self._land()
        self.assertEqual(len(tm._lat_hi), 1)
        self.assertEqual(tm.early, 1)


class GraceHold(unittest.TestCase):
    def _wall_level(self):
        w = world(6, 6)
        b = body_of(6, [(2, 1), (2, 2), (2, 3)])            # heading up, one cell under the top wall
        core = FlowCore()
        dirs = [U, R, R]
        states = core._replay(w, b, 0, dirs)
        return core._robust(w, b, 0, U, dirs, states)

    def test_wall_turn_is_on_time(self):
        self.assertEqual(self._wall_level()[0], 3)

    def test_body_turn_is_on_time(self):
        # heading up with the own body straight ahead: the late outcome is the server hold, not a crash
        cells = [(1, 4), (1, 5), (0, 5), (0, 4), (0, 3), (0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2)]
        w = world(8, 8)
        b = body_of(8, cells)
        core = FlowCore()
        dirs = [R, R, R, R]
        # turn right at (1,4) with (1,3) free: no hold. Turn right at (1,3) facing the body at (1,2): held.
        dirs = [U, R, R, R, R]
        states = core._replay(w, b, 0, dirs)
        self.assertEqual(core._robust(w, b, 0, U, dirs, states)[0], 3)

    def test_switch_off(self):
        old = flow_core.GRACE_HOLD
        flow_core.GRACE_HOLD = False
        self.addCleanup(setattr, flow_core, "GRACE_HOLD", old)
        self.assertEqual(self._wall_level()[0], 1)


class EarlyFatal(unittest.TestCase):
    """Live v17 151943 (199.37 s, forecast state): the core kept 'up' at (11,7) although one cell early it runs up
    column 10 into the tail (10,5); v17 rated the route 'robust 1' (the early failure counted as level 2, the wall
    turn at the end as 1). The key landed early and the snake died there."""

    BODY = [(11, 7), (10, 7), (9, 7), (8, 7), (7, 7), (7, 6), (7, 5), (7, 4), (7, 3), (7, 2), (8, 2), (9, 2),
            (9, 3), (9, 4), (9, 5), (10, 5)]
    OB = [(9, 9), (10, 9), (11, 9), (12, 9), (6, 11), (6, 12), (6, 13), (8, 4)]

    def _dec(self):
        # The second search around the early-fatal turn runs only while the decision is inside the planner's
        # wall-clock safety net (rerun_budget_ms). This decision needs about 10 ms on a fast machine, so a slower
        # CI runner hits the 12 ms net and keeps the first route. The test checks the search logic, not the
        # runner's speed: no time limit here.
        params = CoreParams(rerun_budget_ms=float("inf"), rebuild_max_ms=float("inf"))
        return FlowCore(params).decide(21, 14, self.BODY, "r", obstacles=self.OB, food=[(0, 5)])

    def test_early_fatal_turn_avoided_when_an_alternative_exists(self):
        dec = self._dec()
        self.assertEqual(dec.mode, "route")
        self.assertNotIn(((11, 7), "u", False), dec.keys)
        self.assertEqual(dec.level, 3, dec)

    def test_switch_off_keeps_it(self):
        old = flow_core.EARLY_FATAL_BAN
        flow_core.EARLY_FATAL_BAN = False
        self.addCleanup(setattr, flow_core, "EARLY_FATAL_BAN", old)
        self.assertLess(self._dec().level, 3)        # a route with an early-fatal key (v17: robust 1)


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


class BoardBorder(unittest.TestCase):
    """Live v17 151141: 293 s on a board with the left column covered (shots 223 px wide instead of 230)."""

    FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures_local", "v18")

    def _shot(self, name):
        try:
            import cv2
        except ImportError:
            self.skipTest("cv2 not available")
        p = os.path.join(self.FIX, name)
        if not os.path.exists(p):
            self.skipTest("fixture not present")
        return cv2.imread(p)[:, :, ::-1].astype("int16")

    def test_shots(self):
        from arena_bot import iqos_flow as F
        bg = F.IQOSFlowConfig().background
        good = self._shot("board_full_151141_001200.jpg")
        bad = self._shot("board_left_cut_151141_000137.jpg")
        self.assertTrue(F.border_edges_ok(good, 0, 0, good.shape[1], good.shape[0], bg))
        self.assertFalse(F.border_edges_ok(bad, 0, 0, bad.shape[1], bad.shape[0], bg))

    def _synthetic(self, cover):
        import numpy as np
        from arena_bot import iqos_flow as F
        cfg = F.IQOSFlowConfig()
        img = np.zeros((520, 820, 3), dtype=np.int16) + 30
        x0, y0, x1, y1 = 50, 50, 50 + 21 * 33, 50 + 14 * 33
        img[y0 - 4:y1 + 4, x0 - 4:x1 + 4] = (90, 200, 200)        # border line
        img[y0:y1, x0:x1] = cfg.background
        if cover:
            img[y0 - 10:y1 + 10, :x0 + 15] = (60, 60, 60)          # a strip covering part of the left column
        return img, cfg

    def test_locate_rejects_a_covered_left_column(self):
        from arena_bot import iqos_flow as F
        img, cfg = self._synthetic(False)
        F.locate_board(img, cfg)
        img, cfg = self._synthetic(True)
        with self.assertRaises(F.FlowError):
            F.locate_board(img, cfg)

    def test_recognize_rejects_a_covered_left_column(self):
        # the full recogniser: the border check runs after the overlay test, before the sprites
        from arena_bot import iqos_flow as F
        img, cfg = self._synthetic(True)
        # v18.1: per frame only with BORDER_PER_FRAME_V18 (off: the helmet hides the border; test_flow_v18b)
        old_pf = F.BORDER_PER_FRAME_V18
        F.BORDER_PER_FRAME_V18 = True
        self.addCleanup(setattr, F, "BORDER_PER_FRAME_V18", old_pf)
        with self.assertRaises(F.FlowError) as cm:
            F.recognize(img.astype("uint8"), cfg)
        self.assertEqual(cm.exception.args[0], "board_edge_missing")
        old = F.BORDER_CHECK_V18
        F.BORDER_CHECK_V18 = False
        self.addCleanup(setattr, F, "BORDER_CHECK_V18", old)
        with self.assertRaises(F.FlowError) as cm:
            F.recognize(img.astype("uint8"), cfg)
        self.assertNotEqual(cm.exception.args[0], "board_edge_missing")

    def test_switch_off(self):
        from arena_bot import iqos_flow as F
        old = F.BORDER_CHECK_V18
        F.BORDER_CHECK_V18 = False
        self.addCleanup(setattr, F, "BORDER_CHECK_V18", old)
        img, cfg = self._synthetic(True)
        F.locate_board(img, cfg)                                   # accepted (aspect about 2 % off, within 3 %)


# ---------------------------------------------------------------- plan items A and B

class AckMemory(unittest.TestCase):
    """A1: after any ack, the turn cell keeps the acked heading, on non-turn_seen frames too (live v17: 213 stale
    keys, 34 of them not covered by the turn_seen-only memory)."""

    def _run(self):
        c = ctrl()
        body = ((6, 6), (5, 6), (4, 6))
        c._flow_after_observe(gs(body, heading=D.UP), D.UP)       # acked by a moved frame: pending cleared
        return c._flow_ack_memory_apply(gs(body, heading=D.RIGHT))  # next frame, same cell, axis fell back

    def test_heading_held_in_the_ack_cell(self):
        self.assertEqual(self._run().direction, D.UP)

    def test_cleared_when_the_head_leaves(self):
        c = ctrl()
        c._flow_after_observe(gs(((6, 6), (5, 6), (4, 6)), heading=D.UP), D.UP)
        st = c._flow_ack_memory_apply(gs(((6, 5), (6, 6), (5, 6)), heading=D.RIGHT))
        self.assertEqual(st.direction, D.RIGHT)
        self.assertIsNone(c._flow_ack_mem)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_ACK_MEMORY_V18", False)
        c = ctrl()
        c._flow_after_observe(gs(((6, 6), (5, 6), (4, 6)), heading=D.UP), D.UP)
        self.assertIsNone(getattr(c, "_flow_ack_mem", None))


class StaleKey(unittest.TestCase):
    """A2: no key equal to the on-screen heading; a pending reversal is dropped at once."""

    def _dec(self):
        c = ctrl()
        st = gs(((6, 6), (5, 6), (4, 6)), heading=D.RIGHT)
        return c._flow_no_reverse(Decision(Plan(D.RIGHT, ((7, 6),), "x"), "x", True), st)

    def test_same_heading_key_blocked(self):
        self.assertIsNone(self._dec().plan)

    def test_reversed_pending_key_dropped(self):
        c = ctrl()
        c.timing._pending_dir, c.timing._pending_time = D.LEFT, 1.0
        c._flow_after_observe(gs(((6, 6), (5, 6), (4, 6)), heading=D.RIGHT), D.LEFT)
        self.assertFalse(c.timing.pending)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_STALE_KEY_V18", False)
        self.assertIsNotNone(self._dec().plan)
        c = ctrl()
        c.timing._pending_dir, c.timing._pending_time = D.LEFT, 1.0
        c._flow_after_observe(gs(((6, 6), (5, 6), (4, 6)), heading=D.RIGHT), D.LEFT)
        self.assertTrue(c.timing.pending)


class VisibleTurnAck(unittest.TestCase):
    """A9: the ack timeout does not fire while the turn is visible (live v17: 12 of 13 timeouts were false)."""

    def _run(self):
        c = ctrl()
        c.timing._pending_dir, c.timing._pending_time = D.UP, 0.0
        c._flow_ack_timeout(gs(((6, 5), (6, 6), (5, 6)), heading=D.UP))
        return c

    def test_visible_turn_is_the_ack(self):
        c = self._run()
        self.assertEqual(c.timing.lost_turns, 0)
        self.assertEqual(c._flow_ack_mem, (D.UP, (6, 5)))

    def test_switch_off(self):
        switch(self, Controller, "FLOW_ACK_VISIBLE_V18", False)
        self.assertEqual(self._run().timing.lost_turns, 1)


class LevelStart(unittest.TestCase):
    """A10: no key at length <= 2 until the head has been seen moving (live v17: 18 lost round-start keys)."""

    def _dec(self):
        c = ctrl()
        st = gs(((10, 7),), food=[(10, 2)], heading=D.RIGHT)
        c._flow_after_observe(st, None)
        c._flow_seen_move = False
        return c._flow_v2_decide(st, 1.0, True)

    def test_held(self):
        self.assertIn("Level start", self._dec().reason)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_LEVEL_START_V18", False)
        self.assertNotIn("Level start", self._dec().reason)


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FatalNoWait(unittest.TestCase):
    """B1/B2: facing a fatal straight cell, a key in flight that cannot turn here and the still-head wait no longer
    block the escape turn."""

    def _dec(self):
        c = ctrl()
        st = gs(((20, 7), (19, 7), (18, 7)), heading=D.RIGHT)
        return c._flow_fatal_turn(st, True, "x"), c._flow_straight_fatal(st)

    def test_turn_sent(self):
        dec, fatal = self._dec()
        self.assertTrue(fatal)
        self.assertIn(dec.plan.direction, (D.UP, D.DOWN))

    def test_still_head_at_the_wall(self):
        c = ctrl()
        st = gs(((20, 7), (19, 7), (18, 7)), heading=D.RIGHT)
        c.last_change, c.last_snake = 0.0, st.snake
        c.timing._tick = 150.0
        dec = c._flow_v2_decide(st, 1.0, False)
        self.assertIsNotNone(dec.plan, dec.reason)
        switch(self, Controller, "FLOW_FATAL_NO_WAIT_V18", False)
        c2 = ctrl()
        c2.last_change, c2.last_snake = 0.0, st.snake
        c2.timing._tick = 150.0
        dec2 = c2._flow_v2_decide(st, 1.0, False)
        self.assertIsNone(dec2.plan, dec2.reason)


class TimingV18(unittest.TestCase):
    """A3/A4/A6/A8 in FlowTiming."""

    def test_latency_clamped(self):
        tm = FlowTiming(use_store=False)
        tm._latency = 159.6                           # the value saved by the live v17 rounds
        self.assertEqual(tm.latency_ms, 110.0)
        tm.LAT_CLAMP_V18 = False
        self.assertEqual(tm.latency_ms, 159.6)

    def test_early_landing_lowers_latency(self):
        def run(on):
            tm = FlowTiming(use_store=False)
            tm.LAT_CLAMP_V18 = on
            tm._latency, tm._tick = 100.0, 160.0
            tm._planned, tm._planned_k = (5, 5), 2
            st = gs(((4, 5), (3, 5)), heading=D.RIGHT)
            tm._record_landing(D.UP, 0.0, (4, 5), (3, 5), 0.1, prev=gs(((3, 5), (2, 5)), heading=D.RIGHT))
            return tm.early, tm._latency
        early, lat = run(True)
        self.assertEqual(early, 1)
        self.assertEqual(lat, 60.0)
        self.assertEqual(run(False)[1], 100.0)

    def test_chain_adapt_needs_8_recent(self):
        tm = FlowTiming(use_store=False)
        tm._pending_dir, tm._pending_time, tm._planned = D.UP, 1.0, (3, 3)
        tm._latency = 80.0
        tm._obs_times.append(100.0)
        tm._chain_res = [(99.0, True)] * 3 + [(99.0, False)] * 2      # 3 late of 5: v4 rule disables
        tm.chain_hits, tm.chain_late = 2, 3
        self.assertTrue(tm.chain_ready(1.5))
        tm.CHAIN_ADAPT_V18 = False
        self.assertFalse(tm.chain_ready(1.5))

    def test_chain_no_gap(self):
        tm = FlowTiming(use_store=False)
        tm._pending_dir, tm._pending_time, tm._planned = D.UP, 1.0, (3, 3)
        tm._latency = 80.0
        self.assertTrue(tm.chain_ready(1.02))
        tm.CHAIN_GAP_V18 = False
        self.assertFalse(tm.chain_ready(1.02))


class ForecastTailSolid(unittest.TestCase):
    """E1: the forecast does not pass through the cell the tail is leaving (live v17 153756, 154006)."""

    def _fc(self, on):
        tm = FlowTiming(use_store=False)
        tm.FORECAST_TAIL_SOLID_V18 = on
        tm._tick, tm._latency = 150.0, 100.0
        tm.last_horizon = 1
        tm.prepare = lambda now=None: 1
        # a 2x2 loop: the head moves into the tail's cell next tick
        st = gs(((5, 5), (4, 5), (4, 6), (5, 6), (6, 6), (6, 5)), heading=D.RIGHT)
        return tm.forecast(st)

    def test_tail_cell_fatal(self):
        self.assertIsNone(self._fc(True))

    def test_switch_off(self):
        self.assertIsNotNone(self._fc(False))


class TurnSeenArrival(unittest.TestCase):
    """A3: a turn_seen landing far above the current latency (first TS frame a frame late) gives no sample."""

    def _n(self, on):
        tm = FlowTiming(use_store=False)
        tm.TS_ARRIVAL_V18 = on
        tm._latency, tm._tick = 100.0, 150.0
        st = gs(((5, 4), (5, 5), (4, 5)), heading=D.UP)
        tm._landed_at(gs(((5, 5), (4, 5)), heading=D.RIGHT), st, (D.UP, 0.0, (4, 5)), 0.2)   # hi = 200 ms
        return len(tm._lat_hi)

    def test_dropped(self):
        self.assertEqual(self._n(True), 0)

    def test_switch_off(self):
        self.assertEqual(self._n(False), 1)
