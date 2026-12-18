"""Snake v18.3, controller half: the v18.2b live death fixes (
deaths.md section 7.2) and the lightning-lead switch-off. Each test also checks the v18.2 behaviour with its switch off.
(C1 no-suspend, C2 tail-kept turn and C3 pocket-timed frozen turn are also pinned in test_flow_v18c_a / test_flow_v18b.)
"""
import os
import sys
import unittest
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from v18_pin import v18_strategy  # noqa: E402  (v19)
from types import SimpleNamespace as NS

os.environ.setdefault("ARENA_FLOW_TIMING_STORE", "0")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_timing import FlowTiming, GLIDE_STRAIGHT  # noqa: E402
from arena_bot.model import Direction as D  # noqa: E402
import test_flow_v18a as A  # noqa: E402
from test_flow_v18b import FrozenFixes, switch  # noqa: E402
from test_flow_v18c_a import NoForecastWalk  # noqa: E402


# --------------------------------------------------------------------------- C1 no suspend

class NoSuspend(unittest.TestCase):
    def _dec(self):
        c = A.ctrl()
        c._flow_h = 0
        st = A.gs(NoForecastWalk.SNAKE, obst=NoForecastWalk.BAR + [(17, 1)], heading=D.DOWN)
        c.state = st
        return c._flow_no_forecast(st, True)

    def test_no_key_but_no_stop(self):
        dec = self._dec()
        self.assertFalse(dec.stop, dec.reason)
        self.assertIn("no suspend", dec.reason)
        switch(self, Controller, "FLOW_NO_SUSPEND_V18D", False)
        self.assertTrue(self._dec().stop)


# --------------------------------------------------------------------------- C4 overdue re-send behind a chain

class OverdueBehindChain(unittest.TestCase):
    def _c(self, chain):
        c = A.ctrl()
        c.timing = NS(pending=True, _pending_time=10.0, tick_ms=150.0, latency_ms=100.0,
                      _chain=(D.LEFT,) if chain else None, pending_promoted=lambda: False)
        return c

    def test_111541_no_resend_with_a_chained_key_queued(self):
        now = 10.0 + 0.1 + 2.0 * 0.15                      # past L + 1.5 T, inside L + 3 T
        self.assertTrue(self._c(False)._flow_pending_overdue(now))
        self.assertFalse(self._c(True)._flow_pending_overdue(now))
        self.assertTrue(self._c(True)._flow_pending_overdue(10.0 + 0.1 + 3.1 * 0.15))   # still bounded
        switch(self, Controller, "FLOW_OVERDUE_CHAIN_V18D", False)
        self.assertTrue(self._c(True)._flow_pending_overdue(now))


# --------------------------------------------------------------------------- C5 freeze catch-up frames give no tick

class TickSkip(unittest.TestCase):
    def test_skip_after_freeze(self):
        tm = A.timing(FZ_TICK_V18D=True)
        tm.skip_tick_samples(4)
        self.assertEqual([tm._tick_rejected(60.0) for _ in range(5)], [True] * 4 + [False])
        tm = A.timing(FZ_TICK_V18D=False)
        tm.skip_tick_samples(4)
        self.assertFalse(tm._tick_rejected(60.0))

    def test_floor_only_with_a_known_level(self):
        tm = A.timing(TICK_FLOOR_V18D=True)
        tm.level = 4
        self.assertFalse(tm._tick_rejected(60.0))           # level not from the HUD: no floor
        tm._level_seen = True
        self.assertTrue(tm._tick_rejected(60.0))
        self.assertFalse(tm._tick_rejected(160.0))

    def test_defaults(self):
        c = A.ctrl()
        self.assertTrue(c.timing.FZ_TICK_V18D)
        self.assertFalse(c.timing.TICK_FLOOR_V18D)          # off: biases the tick up on noisy samples
        self.assertFalse(FlowTiming.FZ_TICK_V18D)

    def test_controller_skips_on_reanchor(self):
        # the FLOW_JUMP_V18A re-anchor path calls skip_tick_samples(FZ_TICK_SKIP_MOVES) (source contract)
        import inspect
        src = inspect.getsource(Controller._process_observation)
        self.assertIn("skip_tick_samples(self.FZ_TICK_SKIP_MOVES)", src)


# --------------------------------------------------------------------------- C6a body rebuild after a board loss

class BodyRebuild(unittest.TestCase):
    BODY = [(x, 5) for x in range(14, 2, -1)]               # 12 cells, head (14,5) going right

    def _c(self):
        c = A.ctrl()
        c._flow_len_est = 12
        full = A.gs(self.BODY)
        c._flow_body_rebuild(full, 10.0)
        return c

    def test_093147_short_read_rebuilt(self):
        c = self._c()
        short = A.gs([(15, 5)] + self.BODY[:3], obst=self.BODY[3:11])   # moved one cell; 4 tracked, rest as rings
        out = c._flow_body_rebuild(short, 10.15)
        self.assertEqual(len(out.snake), 12)                 # the estimate: the head moved, the tail stayed
        self.assertEqual(list(out.snake[4:]), self.BODY[3:11])
        self.assertFalse(set(out.snake) & set(out.obstacles))
        self.assertEqual(c.flow_body_rebuilt_cells, 8)

    def test_not_from_stale_memory_or_real_obstacles(self):
        c = self._c()
        short = A.gs([(15, 5)] + self.BODY[:3], obst=self.BODY[3:11])
        self.assertEqual(len(c._flow_body_rebuild(short, 10.0 + c.BODY_MEM_S + 0.1).snake), 4)
        c = self._c()
        short = A.gs([(15, 5)] + self.BODY[:3], obst=[(9, 9)])          # the old body is not drawn: gone
        self.assertEqual(len(c._flow_body_rebuild(short, 10.15).snake), 4)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_BODY_REBUILD_V18D", False)
        import inspect
        self.assertIn("FLOW_BODY_REBUILD_V18D", inspect.getsource(Controller._process_observation))


# --------------------------------------------------------------------------- C6b / C6c / C6d blind dead reckoning

class BlindPhaseAndHead(unittest.TestCase):
    def test_provisional_arrival_from_progress(self):
        c = A.ctrl()
        c.timing._tick = 150.0
        c._flow_last_pg = (0.0, 10.0)
        self.assertAlmostEqual(c._flow_provisional_arrival(10.0), 10.0 - (0.5 + GLIDE_STRAIGHT) * 0.15, places=6)
        self.assertIsNone(c._flow_provisional_arrival(10.2))  # not the frame the progress came from

    def _blind(self, reason, moving=True, phase=True):
        c = A.ctrl()
        c.timing._tick = 150.0
        c.timing.level_samples = 50
        sn = [(10, 5), (9, 5), (8, 5), (7, 5), (6, 5)]
        st = A.gs(sn, heading=D.RIGHT, food=[(15, 9)])
        c._flow_last_good = (st, 10.0)
        c.last_change = 9.98 if moving else 9.0
        c._flow_seen_move = True
        c._flow_last_pg = (0.0, 10.0)
        if phase:
            c.timing._arrival = 9.95
        return c, c._flow_blind(NS(state=None, reason=reason), 10.06)

    def test_head_loss_dead_reckoned_only_when_moving(self):
        c, dec = self._blind("missing_head")
        self.assertIsNotNone(dec)
        self.assertTrue(dec.reason.startswith("Blind"), dec.reason)
        self.assertIsNone(self._blind("missing_head", moving=False)[1])    # the dead snake stands still first
        switch(self, Controller, "FLOW_BLIND_HEAD_V18D", False)
        self.assertIsNone(self._blind("missing_head")[1])

    def test_unknown_phase_provisional(self):
        c, dec = self._blind("unexplained_sprite:1.17", phase=False)
        self.assertIsNotNone(dec)
        self.assertIsNotNone(c._flow_prov_a0)
        switch(self, Controller, "FLOW_BLIND_PHASE_V18D", False)
        self.assertIsNone(self._blind("unexplained_sprite:1.17", phase=False)[1])

    def test_blind_walk_turn(self):
        def dec():
            c = A.ctrl()
            c._flow_h = 2
            st = A.gs(NoForecastWalk.SNAKE, obst=NoForecastWalk.BAR, heading=D.DOWN)
            c.state = st
            c._flow_blind_now = True
            return c._flow_no_forecast(st, False, blind=True)
        d = dec()
        self.assertIsNotNone(d.plan)
        self.assertIn(d.plan.direction, (D.LEFT, D.RIGHT))
        switch(self, Controller, "FLOW_BLIND_WALK_V18D", False)
        d = dec()
        self.assertTrue(d.plan is None or d.plan.direction is None)


# --------------------------------------------------------------------------- C3 pocket-timed frozen turn

@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class PocketTimed(unittest.TestCase):
    def test_planned_up_sent_before_the_wall_cell(self):
        keys = FrozenFixes()._long_freeze(60)
        self.assertTrue(keys, keys)
        self.assertEqual(keys[0][1], D.UP)
        self.assertIn("pocket-timed", keys[0][3])
        switch(self, Controller, "FLOW_FROZEN_POCKET_V18D", False)
        keys = FrozenFixes()._long_freeze(60)
        self.assertNotIn("pocket-timed", keys[0][3] if keys else "")


# --------------------------------------------------------------------------- item 4 exit turn

class ExitTurn(unittest.TestCase):
    def setUp(self):
        switch(self, Controller, "FLOW_EXIT_TURN_V18D", True)       # ships off (sim: more self deaths)

    def _c(self, em=None):
        c = A.ctrl()
        if em is not None:
            c.flow_core_dec = NS(exit_move=em)
        return c

    def _st(self):
        st = A.gs([(5, 5), (4, 5), (3, 5)], heading=D.RIGHT, food=[(5, 5)])
        return st

    def test_triple_and_straight_keep_the_hold(self):
        c, st = self._c(), self._st()
        self.assertFalse(c._flow_exit_exempt(st, st, D.RIGHT, D.UP, {(5, 5): "triple"}, True))
        self.assertFalse(c._flow_exit_exempt(st, st, D.RIGHT, D.RIGHT, {}, True))
        self.assertTrue(c._flow_exit_exempt(st, st, D.RIGHT, D.UP, {}, True))       # chained: cannot act early

    def test_core_early_safe_used_and_absence_tolerated(self):
        st = self._st()
        em = {"cell": (5, 5), "dir": "u", "chained": True, "late_safe": True, "early_safe": False}
        self.assertFalse(self._c(em)._flow_exit_exempt(st, st, D.RIGHT, D.UP, {}, False))
        em["early_safe"] = True
        self.assertTrue(self._c(em)._flow_exit_exempt(st, st, D.RIGHT, D.UP, {}, False))
        c = self._c()                                       # no exit_move (core without the field): own check
        self.assertIsInstance(c._flow_exit_exempt(st, st, D.RIGHT, D.UP, {}, False), bool)

    def test_capture_and_chain(self):
        st = A.gs([(4, 5), (3, 5), (2, 5)], heading=D.RIGHT, food=[(4, 4)])
        em = {"cell": (4, 4), "dir": "r", "chained": True, "late_safe": True, "early_safe": True}
        c = self._c(em)
        cap = c._flow_exit_capture(st, D.UP)
        self.assertEqual(cap, (D.UP, D.RIGHT, (4, 4)))
        c._flow_exit_pend = cap
        fc = A.gs([(4, 4), (4, 5), (3, 5)], heading=D.UP)
        self.assertEqual(c._flow_exit_key(fc, D.UP), D.RIGHT)
        self.assertIsNone(self._c()._flow_exit_capture(st, D.UP))                   # no exit_move: nothing
        self.assertIsNone(self._c({"cell": None})._flow_exit_capture(st, D.UP))     # malformed: nothing
        switch(self, Controller, "FLOW_EXIT_TURN_V18D", False)
        self.assertIsNone(c._flow_exit_capture(st, D.UP))
        self.assertIsNone(c._flow_exit_key(fc, D.UP))


# --------------------------------------------------------------------------- item 5 lightning lead

class SpeedLeadOff(unittest.TestCase):
    def test_exit_turn_ships_off(self):
        import inspect, re
        src = inspect.getsource(Controller)
        self.assertRegex(src, r"\n    FLOW_EXIT_TURN_V18D=False\n")

    def test_default_off(self):
        self.assertFalse(Controller.FLOW_SPEED_LEAD_V18C)
        self.assertFalse(A.ctrl().timing.SPEED_LEAD_V18C)


# --------------------------------------------------------------------------- 30 ms loop follow-ups

class ChainMinGap(unittest.TestCase):
    def _tm(self, on):
        tm = A.timing(CHAIN_GAP_V18=True, CHAIN_MIN_GAP_V18D=on)
        # (seed latency 85 ms < the 170 ms tick)
        tm._pending_dir, tm._chain, tm._planned, tm._pending_time = D.UP, None, (5, 5), 10.0
        return tm

    def test_chained_key_waits_50ms(self):
        self.assertFalse(self._tm(True).chain_ready(10.03))
        self.assertTrue(self._tm(True).chain_ready(10.05))
        self.assertTrue(self._tm(False).chain_ready(10.03))           # v18.2: the next frame
        self.assertTrue(A.ctrl().timing.CHAIN_MIN_GAP_V18D)


class FrameGuards(unittest.TestCase):
    def test_guards_scaled_to_the_30ms_loop(self):
        from arena_bot import iqos_flow
        self.assertTrue(iqos_flow.FRAME_GUARDS_V18D)
        self.assertEqual((iqos_flow.DROP_CONFIRM, iqos_flow.KIND_HYST), (7, 5))


# --------------------------------------------------------------------------- assumed landing keeps the new heading

class LandedHeading(unittest.TestCase):
    def _landed(self):
        c = A.ctrl()
        t = c.timing
        t._tick = 160.0
        st = A.gs([(13, 2), (14, 2), (15, 2), (16, 2)], heading=D.LEFT)
        t._pending_dir, t._planned, t._arrival, t._chain = D.UP, (11, 2), 9.95, None
        if hasattr(t, "_pending_time"):
            t._pending_time = 10.0
        return c, c._flow_assume_landed(st, 9.95 + 5 * 0.16)

    def test_forecast_runs_along_the_new_heading(self):
        c, cur = self._landed()
        self.assertIsNotNone(cur)
        self.assertEqual((cur.snake[0], cur.direction), ((11, 2), D.UP))
        self.assertTrue(cur.turn_seen)
        from arena_bot.timing import _heading
        self.assertEqual(_heading(cur), D.UP)
        switch(self, Controller, "FLOW_LANDED_HEADING_V18D", False)
        c, cur = self._landed()
        self.assertEqual(_heading(cur), D.LEFT)         # v18.2: forecast along the old heading


if __name__ == "__main__":
    unittest.main()
