"""Snake v18.7.

Landing precision:
  flow_timing PHASE_FIT_V18I     the tick phase from the last cells projected by the level's server tick
  flow_timing PRECISE_POST_V18I  a timed key is posted at its exact lead target (Decision.post_at, dispatch.hold_until)
  flow_timing LEAD_LEVEL_V18I    per-level open lead target
run1 fixes:
  1 flow_items LATE_TAKEN_V18I   every item kind is confirmed taken when the lagging head enters its cell (speed fires
                                 expect_speed from the vanish time)
  2 flow_timing SPEED_NO_STACK_V18I   a second lightning extends the boost, never divides the tick again
  3 flow_timing BOOST_END_NOMINAL_V18I, controller FLOW_BOOST_SUSPECT_V18I, FLOW_EARLY_POCKET_V18I
  4 flow_core ITEM_ORDER_V18I    later-item margins x1.15 + 1.0 s
  5 flow_core MEAL_GUARD_OFF_V18I
  6 controller FLOW_STILL_PENDING_V18I
Each switch is tested on and off."""
import os
import sys
import threading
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

from arena_bot import controller as C, dispatch, flow_core, flow_items as FI, flow_timing as FT  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_core import CoreParams  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def gs(snake, food=(), obst=(), heading=D.DOWN, **kw):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(obst), heading, **kw)


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=NS(progress=0.0, head=NS(u=0.0, v=0.0))),
                   input_delay_ms=0)
    c.timing.store = None
    c._flow_v18a_switches()
    c.timing._tick, c.timing.level_samples = 160.0, 50
    return c


def timing(level=2, tick=180.0):
    tm = FT.FlowTiming(use_store=False, seed_tick_ms=tick, seed_latency_ms=100)
    tm._tick = tick
    tm.level = level
    tm._level_seen = True
    return tm


# ------------------------------------------------------------------------------------------------ defaults
class Defaults(unittest.TestCase):
    def test_shipped(self):
        c = ctrl()
        self.assertTrue(c.timing.PHASE_FIT_V18I and c.timing.LEAD_LEVEL_V18I)
        self.assertFalse(c.timing.PRECISE_POST_V18I)      # off by default (scored sim: more early landings)
        self.assertFalse(FT.FlowTiming.PHASE_FIT_V18I or FT.FlowTiming.PRECISE_POST_V18I)   # off on the class
        self.assertTrue(FI.LATE_TAKEN_V18I and FT.SPEED_NO_STACK_V18I and FT.BOOST_END_NOMINAL_V18I)
        self.assertTrue(Controller.FLOW_BOOST_SUSPECT_V18I and Controller.FLOW_EARLY_POCKET_V18I
                        and Controller.FLOW_STILL_PENDING_V18I)
        p = CoreParams()
        self.assertEqual((p.short_item_ratio, p.short_item_slack_s), (1.15, 1.0))
        self.assertFalse(p.meal_guard)
        from arena_bot import appinfo
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5, v19.4, v19.3, v19.2, v19.1, v19, v18.7)


# ------------------------------------------------------------------------------------------------ phase fit
class PhaseFit(unittest.TestCase):
    def feed(self, tm, jitter, t0=10.0, T=0.18, x=2):
        """Straight moves right along row 5, one per tick, each cell's arrival off by ``jitter[i]`` seconds."""
        sn = None
        for i, j in enumerate(jitter):
            head = (x + i, 5)
            sn = [head] + [(head[0] - k, 5) for k in range(1, 4)]
            # observe() turns progress into arrival = now - ((pg + 0.5) + 0.75) * T; pg = -0.5 -> now - 0.75 T
            arr = t0 + i * T + j
            tm.observe(gs(sn, heading=D.RIGHT), arr + 0.75 * tm.tick_ms / 1000.0, progress=-0.5)
        return sn

    def test_fit_removes_cell_jitter(self):
        tm = timing()
        tm.PHASE_FIT_V18I = True
        jit = [0.0, 0.02, -0.015, 0.01, -0.02, 0.015, 0.0, 0.03]     # the last cell 30 ms late
        self.feed(tm, jit)
        raw = tm._arrival
        fit = tm.phase_arrival()
        true_last = 10.0 + 7 * 0.18
        self.assertAlmostEqual(raw, true_last + 0.03, places=3)
        self.assertLess(abs(fit - true_last), 0.012)
        self.assertGreater(tm.phase_fit_used, 0)

    def test_off_is_raw(self):
        tm = timing()
        self.feed(tm, [0.0, 0.02, -0.015, 0.01, -0.02, 0.015, 0.0, 0.03])
        self.assertEqual(tm.phase_arrival(), tm._arrival)

    def test_outside_anchor_change_restarts(self):
        tm = timing()
        tm.PHASE_FIT_V18I = True
        self.feed(tm, [0.0] * 6)
        tm._arrival += 0.05                    # e.g. a lightning anchor shift
        self.assertEqual(tm.phase_arrival(), tm._arrival)

    def test_break_restarts(self):
        tm = timing()
        tm.PHASE_FIT_V18I = True
        self.feed(tm, [0.0, 0.0, 0.0, 0.0, 0.12])       # a phase jump of 2/3 tick
        self.assertEqual(tm.phase_fit_breaks, 1)
        self.assertEqual(tm.phase_arrival(), tm._arrival)

    def test_projection_uses_server_tick(self):
        tm = timing(level=2, tick=171.0)       # the learned tick at the band edge; the server runs 180
        tm.PHASE_FIT_V18I = True
        self.assertEqual(tm._phase_T(), 180.0)

    def test_no_level_no_fit(self):
        tm = timing()
        tm._level_seen = False
        tm.PHASE_FIT_V18I = True
        self.feed(tm, [0.0, 0.02, -0.015, 0.01, -0.02, 0.015, 0.0, 0.03])
        self.assertEqual(tm.phase_arrival(), tm._arrival)


# ------------------------------------------------------------------------------------------------ precise post
class PrecisePost(unittest.TestCase):
    def setup(self, precise=True):
        tm = timing(level=2, tick=180.0)
        tm.LEAD_AIM_V18 = tm.LEAD_FIXED_V18B = True
        tm.PRECISE_POST_V18I = precise
        tm._obs_times.extend([0.0, 0.03, 0.06, 0.09])     # 30 ms frames
        tm._arrival = 1.0
        tm._delta_ms = 12.0
        return tm

    def test_waits_while_next_frame_is_on_time(self):
        tm = self.setup()
        now = 1.0 + 0.36 - 0.012 - 0.250       # lead 250 ms to the second snapshot: the next frame still on time
        tm.prepare(now)
        self.assertTrue(tm.should_wait(now))
        self.assertIsNone(tm.post_deadline(now))

    def test_posts_at_target(self):
        tm = self.setup()
        target = tm.lead_target_ms()
        now = 1.0 + 0.36 - 0.012 - (target + 20.0) / 1000.0     # lead target + 20 ms: send this frame, held 20 ms
        tm.prepare(now)
        self.assertFalse(tm.should_wait(now))
        dl = tm.post_deadline(now)
        self.assertAlmostEqual(dl, 1.0 + 0.36 - target / 1000.0, places=6)
        self.assertAlmostEqual(dl - now, 0.012 + 0.020, places=6)

    def test_held_key_keeps_send_delay(self):
        tm = self.setup()
        target = tm.lead_target_ms()
        now = 0.09                              # the last observed frame time
        tm._arrival = now + (target + 20.0 + 12.0) / 1000.0 - 0.36
        tm.prepare(now)
        self.assertFalse(tm.should_wait(now))
        tm.last_horizon = 1
        tm._note_key(D.RIGHT, tm.post_deadline(now), 1)
        self.assertEqual(tm._delta_ms, 12.0)

    def test_off_no_deadline(self):
        tm = self.setup(precise=False)
        now = 1.0 + 0.36 - 0.012 - 0.200
        tm.prepare(now)
        tm.should_wait(now)
        self.assertIsNone(tm.post_deadline(now))

    def test_other_frame_no_deadline(self):
        tm = self.setup()
        now = 1.0 + 0.36 - 0.012 - (tm.lead_target_ms() + 5.0) / 1000.0
        tm.prepare(now)
        tm.should_wait(now)
        self.assertIsNone(tm.post_deadline(now + 0.03))

    def test_hold_until(self):
        clock = [0.0]
        ev = NS(wait=lambda s: clock.__setitem__(0, clock[0] + s) or False, is_set=lambda: False)

        def tick():
            clock[0] += 0.0005
            return clock[0]
        held = dispatch.hold_until(0.03, ev, clock=tick)
        self.assertGreaterEqual(clock[0], 0.03)
        self.assertGreater(held, 0.02)
        self.assertEqual(dispatch.hold_until(None), 0.0)
        self.assertEqual(dispatch.hold_until(-1.0), 0.0)                   # past: at once
        self.assertEqual(dispatch.hold_until(10.0, clock=lambda: 0.0), 0.0)   # too far: at once

    def test_hold_until_real_clock_and_cancel(self):
        import time
        t0 = time.monotonic()
        dispatch.hold_until(t0 + 0.02, threading.Event())
        self.assertGreaterEqual(time.monotonic(), t0 + 0.02)
        ev = threading.Event()
        ev.set()
        t1 = time.monotonic()
        dispatch.hold_until(t1 + 0.05, ev)
        self.assertLess(time.monotonic() - t1, 0.04)

    def test_decision_default(self):
        self.assertIsNone(C.Decision(None, "x").post_at)


class LeadLevel(unittest.TestCase):
    def test_per_level(self):
        for lv, want in ((1, 195.0), (3, 183.0), (5, 163.0)):
            tm = timing(level=lv, tick=FT.LEVEL_NOMINAL_TICK_MS[lv])
            tm.LEAD_FIXED_V18B = True
            tm.LEAD_LEVEL_V18I = True
            self.assertEqual(tm.lead_open_ms(), want)
            tm.LEAD_LEVEL_V18I = False
            self.assertEqual(tm.lead_open_ms(), 180.0)

    def test_not_under_lightning(self):
        tm = timing(level=1, tick=190.0)
        tm.LEAD_FIXED_V18B = tm.LEAD_LEVEL_V18I = True
        tm.expect_speed(1.43, 5.0, 5.5)
        self.assertEqual(tm.lead_open_ms(), min(180.0, tm.tick_ms + FT.LEAD_OPEN_OVER_T_MS))


# ------------------------------------------------------------------------------------------------ 1 late pickup
class LateTaken(unittest.TestCase):
    def run_case(self, kind="speed", visible=2.0):
        it = FI.ItemTracker()
        cell = (18, 9)
        sn = [(18, 6), (18, 5), (18, 4)]
        it.update(gs(sn), {cell: kind}, 10.0)
        # the item vanishes while the drawn head is 3 cells short (the server took it)
        it.update(gs(sn), {}, 10.0 + visible)
        ev1 = list(it.new_events)
        picked = []
        t = 10.0 + visible
        for y in (7, 8, 9):
            t += 0.13
            picked += it.update(gs([(18, y), (18, y - 1), (18, y - 2)]), {}, t)
        return it, ev1, picked

    def test_speed_confirmed_late(self):
        it, ev1, picked = self.run_case()
        self.assertFalse(any(e["ev"] == "item_expired" for e in ev1))
        self.assertEqual(picked, ["speed"])
        self.assertEqual(it.late_pick_t["speed"], 12.0)
        self.assertTrue(any(e["ev"] == "item_taken" and e.get("late_confirm") for e in it.new_events))

    def test_off_logs_expired(self):
        switch(self, FI, "LATE_TAKEN_V18I", False)
        it, ev1, picked = self.run_case()
        self.assertTrue(any(e["ev"] == "item_expired" for e in ev1))
        self.assertEqual(picked, [])

    def test_natural_expiry_not_held(self):
        it, ev1, picked = self.run_case(visible=FI.item_lifetime() - 0.2)
        self.assertTrue(any(e["ev"] == "item_expired" for e in ev1))
        self.assertEqual(picked, [])

    def test_not_entered_expires_after_flicker(self):
        it = FI.ItemTracker()
        cell = (18, 9)
        sn = [(5, 6), (5, 5), (5, 4)]
        it.update(gs(sn), {cell: "extra50"}, 10.0)
        it.update(gs(sn), {}, 11.0)
        self.assertFalse(any(e["ev"] == "item_expired" for e in it.new_events))
        it.update(gs(sn), {}, 11.0 + FI.FLICKER_S + 0.1)
        self.assertTrue(any(e["ev"] == "item_expired" for e in it.new_events))
        self.assertFalse(it.late_cells)

    def test_controller_fires_expect_speed_from_vanish(self):
        c = ctrl()
        calls = []
        c.timing.expect_speed = lambda f, now, dur, head_on_item=None, picked_at=None: calls.append((now, picked_at))
        it = c.flow_item_tracker = FI.ItemTracker()
        cell = (18, 9)
        det = c.tracker.last_detection
        det.items = ((cell, "speed"),)
        c._flow_items_update(gs([(18, 6), (18, 5), (18, 4)]), 10.0)
        det.items = ()
        c._flow_items_update(gs([(18, 6), (18, 5), (18, 4)]), 12.0)
        for i, y in enumerate((7, 8, 9)):
            c._flow_items_update(gs([(18, y), (18, y - 1), (18, y - 2)]), 12.13 + 0.13 * i)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], 12.0)
        self.assertEqual(c.flow_speed_late, 1)
        self.assertFalse(it.late_pick_t)

    def test_late_freeze_runs_from_vanish(self):
        c = ctrl()
        calls = []
        c.timing.expect_freeze = lambda now, dur: calls.append(now)
        c.flow_item_tracker = FI.ItemTracker()
        cell = (18, 9)
        det = c.tracker.last_detection
        det.items = ((cell, "freeze"),)
        c._flow_items_update(gs([(18, 6), (18, 5), (18, 4)]), 10.0)
        det.items = ()
        c._flow_items_update(gs([(18, 6), (18, 5), (18, 4)]), 12.0)
        for i, y in enumerate((7, 8, 9)):
            c._flow_items_update(gs([(18, y), (18, y - 1), (18, y - 2)]), 12.13 + 0.13 * i)
        self.assertEqual(calls, [12.0])


# ------------------------------------------------------------------------------------------------ 2 / 3 boost
class Boost(unittest.TestCase):
    def test_no_double_boost(self):
        tm = timing(level=2, tick=180.0)
        tm.expect_speed(1.43, 10.0, 5.5)
        fast = tm._tick
        tm.expect_speed(1.43, 12.0, 5.5)
        self.assertEqual(tm._tick, fast)
        self.assertEqual(tm._speed_revert[0], 17.5)
        self.assertEqual(tm.speed_extends, 1)

    def test_double_boost_off(self):
        switch(self, FT, "SPEED_NO_STACK_V18I", False)
        tm = timing(level=2, tick=180.0)
        tm.expect_speed(1.43, 10.0, 5.5)
        fast = tm._tick
        tm.expect_speed(1.43, 12.0, 5.5)
        self.assertLess(tm._tick, fast - 30)

    def test_late_pick_runs_from_vanish(self):
        tm = timing(level=2, tick=180.0)
        tm.expect_speed(1.43, 12.4, 5.5, picked_at=12.0)
        self.assertEqual(tm._speed_revert[0], 17.5)

    def test_boost_end_nominal(self):
        tm = timing(level=2, tick=180.0)
        tm.expect_speed(1.43, 10.0, 5.5)
        tm._tick = 119.0                       # the learner drifted under the boost
        tm._effects_tick(15.6)
        self.assertEqual(tm._tick, 180.0)
        self.assertEqual(len(tm._arr_samples), tm._arr_samples.maxlen)
        self.assertEqual(tm.speed_event_t, 15.6)

    def test_boost_end_nominal_off(self):
        switch(self, FT, "BOOST_END_NOMINAL_V18I", False)
        tm = timing(level=2, tick=180.0)
        tm.expect_speed(1.43, 10.0, 5.5)
        tm._tick = 119.0
        tm._effects_tick(15.6)
        self.assertAlmostEqual(tm._tick, 119.0 * 1.43, places=3)

    def suspect_case(self):
        c = ctrl()
        c.timing.speed_event_t = 10.0
        c._flow_tick_hist = None
        c.timing._tick = 120.0
        c._flow_timing_suspect(10.2)
        c.timing._tick = 180.0
        return c

    def test_suspect_skips_boost_jump(self):
        c = self.suspect_case()
        c.timing._tick = 180.0
        self.assertFalse(c._flow_timing_suspect(10.5))
        self.assertGreater(c.flow_suspect_boost_skips, 0)
        c.timing.speed_event_t = 5.0          # an old event: the tick jump in the history is suspect again
        c._flow_tick_hist = None
        c.timing._tick = 120.0
        c._flow_timing_suspect(11.6)
        c.timing._tick = 180.0
        self.assertTrue(c._flow_timing_suspect(11.8))

    def test_suspect_boost_off(self):
        switch(self, Controller, "FLOW_BOOST_SUSPECT_V18I", False)
        c = self.suspect_case()
        self.assertTrue(c._flow_timing_suspect(10.5))


class EarlyPocket(unittest.TestCase):
    def test_pocket(self):
        # heading down column 19: straight to (19,13) is free, the cell after it is the bottom wall
        fc = gs([(19, 12), (19, 11), (19, 10)], heading=D.DOWN)
        self.assertTrue(Controller._flow_hold_pocket(fc, D.DOWN))
        fc2 = gs([(19, 8), (19, 7), (19, 6)], heading=D.DOWN)
        self.assertFalse(Controller._flow_hold_pocket(fc2, D.DOWN))
        fc3 = gs([(19, 11), (19, 10), (19, 9)], heading=D.DOWN, obst=((19, 13),))
        self.assertTrue(Controller._flow_hold_pocket(fc3, D.DOWN))

    def test_straight_blocked_is_not_pocket(self):
        fc = gs([(19, 13), (19, 12), (19, 11)], heading=D.DOWN)
        self.assertFalse(Controller._flow_hold_pocket(fc, D.DOWN))


# ------------------------------------------------------------------------------------------------ 6 still head
@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class StillPending(unittest.TestCase):
    """Run 1 at 142.65-143.36 s: the head stalls at (19,13) heading d (the bottom wall ahead) while the r sent before
    the stall is still in flight and turns into a free cell; v18.6 sent l ("turn now")."""

    def decide(self):
        c = ctrl()
        st = gs([(19, 13), (19, 12), (19, 11), (19, 10)], heading=D.DOWN)
        c.last_snake, c.last_change = st.snake, 142.60
        c.timing._pending_dir, c.timing._pending_time = D.RIGHT, 142.55
        c.timing._pending_head = (19, 12)
        return c, c._flow_v2_decide(st, 143.30, False)

    def test_waits_for_key_in_flight(self):
        c, dec = self.decide()
        self.assertTrue(dec.plan is None or dec.plan.direction is None)
        self.assertIn("key in flight turns here", dec.reason)
        self.assertEqual(c.flow_still_pending, 1)

    def test_not_timed_out_while_still(self):
        c = ctrl()
        st = gs([(19, 13), (19, 12), (19, 11), (19, 10)], heading=D.DOWN)
        c.last_snake, c.last_change = st.snake, 142.60
        c.timing._pending_dir, c.timing._pending_time = D.RIGHT, 142.55
        c.timing._pending_head = (19, 12)
        c.timing.timed_out = lambda now: True
        cleared = []
        c._flow_ack_timeout = lambda state: cleared.append(1)
        c.flow_hud_hint = None
        c.tracker.observe = lambda frame, timestamp=None: NS(state=st, reason="ok")
        c.process(None, now=143.30)
        self.assertEqual(cleared, [])
        self.assertEqual(c.flow_still_no_timeout, 1)

    def test_timeout_after_max(self):
        c = ctrl()
        st = gs([(19, 13), (19, 12), (19, 11), (19, 10)], heading=D.DOWN)
        c.last_snake, c.last_change = st.snake, 142.00
        c.timing._pending_dir, c.timing._pending_time = D.RIGHT, 141.95
        self.assertFalse(c._flow_still_pending(st, 143.30))

    def test_off_turns_now(self):
        switch(self, Controller, "FLOW_STILL_PENDING_V18I", False)
        c, dec = self.decide()
        self.assertNotIn("key in flight turns here", dec.reason or "")


if __name__ == "__main__":
    unittest.main()
