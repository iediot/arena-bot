"""Snake v18a: timing and execution. Each test fails with its switch off."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=NS(progress=0.0, head=NS(u=0.0, v=0.0))),
                   input_delay_ms=0)
    c.timing.store = None
    c._flow_v18a_switches()
    return c


def gs(snake, food=(), obst=(), heading=D.RIGHT, turn_seen=False, frozen=False, frozen_s=0.0):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(obst), heading, turn_seen=turn_seen,
                     display_frozen=frozen, frozen_s=frozen_s)


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def timing(**sw):
    tm = FlowTiming(use_store=False, seed_tick_ms=170, seed_latency_ms=85)
    for k, v in sw.items():
        setattr(tm, k, v)
    tm._tick = 170.0
    return tm


def land(tm, x, res, chained=False):
    """One graded landing of a key sent with lead ``x`` ms."""
    tm._key_x, tm._key_first, tm._landing_chained = x, True, chained
    prev = gs(((3, 5), (2, 5)), heading=D.RIGHT)
    tm._planned, tm._planned_k = (5, 5), 2
    actual = {"hit": (5, 5), "late": (6, 5), "early": (4, 5)}[res]
    tm._record_landing(D.UP, 0.0, actual, (3, 5), 0.1, prev=prev)


class ControllerSwitches(unittest.TestCase):
    def test_set_on_the_timing(self):
        c = ctrl()
        self.assertTrue(c.timing.LEAD_AIM_V18 and c.timing.LAT_BAYES_V18 and c.timing.TICK_STRAIGHT_V18)
        switch(self, Controller, "FLOW_LEAD_AIM_V18A", False)
        c._flow_v18a_switches()
        self.assertFalse(c.timing.LEAD_AIM_V18)


class BayesLatency(unittest.TestCase):
    """The latency floor: the band learner tracked the aim; the censored model learns from early/late landings."""

    def test_hits_keep_the_prior(self):
        tm = timing(LAT_BAYES_V18=True)
        for _ in range(30):
            land(tm, 150.0, "hit")
        self.assertAlmostEqual(tm.latency_ms, 90.0, delta=6.0)

    def test_late_landings_raise_it(self):
        tm = timing(LAT_BAYES_V18=True)
        for i in range(30):
            land(tm, 110.0, "late" if i % 2 else "hit")
        self.assertGreater(tm.latency_ms, 100.0)
        self.assertLess(tm.latency_ms, 125.0)

    def test_early_landings_lower_it(self):
        tm = timing(LAT_BAYES_V18=True)
        for i in range(20):
            land(tm, 240.0, "early" if i % 2 else "hit")
        self.assertEqual(tm.latency_ms, 85.0)       # the floor (batch-2: below 80 ms live turns land late)

    def test_switch_off(self):
        tm = timing(LAT_BAYES_V18=False)
        for i in range(30):
            land(tm, 110.0, "late" if i % 2 else "hit")
        self.assertLessEqual(tm.latency_ms, 85.0)


class FirstKeyOnly(unittest.TestCase):
    """A4: a resend of a key that never landed, and a chained key, give no latency sample."""

    def _n(self, on):
        tm = timing(LAT_BAYES_V18=True, LAT_FIRST_KEY_V18=on)
        tm._arrival = 10.0
        st = gs(((3, 5), (2, 5)))
        tm.command_sent(D.UP, st, 10.05)
        tm.note_lost()
        tm.command_sent(D.UP, st, 10.30)          # the same turn again
        self.assertFalse(tm._key_first)
        tm._planned, tm._planned_k = (5, 5), 2
        tm._record_landing(D.UP, 10.30, (5, 5), (3, 5), 10.5, prev=st)
        land(tm, 150.0, "late", chained=True)
        return len(tm._bayes)

    def test_not_learned(self):
        self.assertEqual(self._n(True), 0)

    def test_switch_off(self):
        self.assertEqual(self._n(False), 1)


class LeadAim(unittest.TestCase):
    """A5: the send time follows the lead x = A_j - t_key, not the slack against the learned latency."""

    def test_open_turn(self):
        tm = timing(LEAD_AIM_V18=True)
        tm._latency = 60.0                       # the floor the old learner fell to: the aim must not follow it
        tm._arrival = 10.0
        tm._obs_times.extend([9.88, 9.94, 10.0])  # 60 ms frames
        tm.prepare(10.03)
        x = tm.last_lead_ms
        self.assertGreaterEqual(x, 125.0 - 1e-6)
        # sent only once the lead is within half a frame of 157 ms
        self.assertEqual(tm.should_wait(10.03), x > 157.0 + 30.0 and x - 60.0 >= 125.0)
        for now in (10.03, 10.09, 10.15, 10.21, 10.27):
            tm.prepare(now)
            if not tm.should_wait(now):
                break
        self.assertTrue(125.0 <= tm.last_lead_ms <= 187.0, tm.last_lead_ms)

    def test_wall_turn_sent_later(self):
        tm = timing(LEAD_AIM_V18=True)
        tm._arrival = 10.0
        tm._obs_times.extend([9.88, 9.94, 10.0])
        self.assertEqual(tm.lead_target_ms(wall_ahead=True), 160.0)
        self.assertEqual(tm.lead_target_ms(early_fatal=True), 140.0)
        self.assertEqual(tm.lead_target_ms(), 157.0)

    def test_switch_off(self):
        tm = timing(LEAD_AIM_V18=False)
        tm._latency = 60.0
        tm._arrival = 10.0
        tm.prepare(10.03)
        self.assertIsNone(tm.last_lead_ms)


class LandPath(unittest.TestCase):
    """A6: a landing whose turn cell is not on the head's line is not graded (live v17: 54 cell-mismatch grades)."""

    def _res(self, on):
        tm = timing(LAND_PATH_V18=on)
        tm._planned, tm._planned_k = (5, 5), 2
        prev = gs(((3, 5), (2, 5)), heading=D.RIGHT)
        tm._record_landing(D.UP, 0.0, (4, 7), (3, 5), 0.1, prev=prev)
        return tm.landings[-1]["result"], tm.late

    def test_mismatch(self):
        self.assertEqual(self._res(True), ("mismatch", 0))

    def test_switch_off(self):
        self.assertEqual(self._res(False), ("late", 1))


class TickStraight(unittest.TestCase):
    """A7: no tick sample from a turned move; the phase is reset when a stall begins."""

    def _samples(self, on):
        tm = timing(TICK_STRAIGHT_V18=on)
        tm._tick = None
        tm.STALL_V16D = False
        frames = [(10.00, ((5, 5), (4, 5)), D.RIGHT), (10.17, ((6, 5), (5, 5)), D.RIGHT),
                  (10.34, ((6, 4), (6, 5)), D.UP), (10.51, ((6, 3), (6, 4)), D.UP),
                  (10.68, ((6, 2), (6, 3)), D.UP)]
        for t, sn, d in frames:
            tm.observe(gs(sn, heading=d), t, progress=-0.4)
        return len(tm._arr_samples)

    def test_turned_moves_give_no_sample(self):
        self.assertEqual(self._samples(True), 1)

    def test_switch_off(self):
        self.assertEqual(self._samples(False), 3)

    def test_stall_resets_phase(self):
        for on in (True, False):
            tm = timing(TICK_STRAIGHT_V18=on)
            tm._arrival = 10.0
            tm._stall_begin(10.0, 10.3)
            self.assertEqual(tm._arrival is None, on)


class TickGuard(unittest.TestCase):
    """A7 (live 163025, 7.37M at L4): three short intervals do not rewrite the tick without a speed or level event."""

    def _tick(self, on, n=3, event=False):
        tm = timing(TICK_GUARD_V18=on)
        tm._tick = 165.0
        tm._arr_samples.extend([165.0] * 5)
        tm._obs_now = 100.0
        if event:
            tm._tick_event_t = 99.5
        for _ in range(n):
            tm._add_tick(90.0)
        return tm._tick

    def test_three_short_intervals_ignored(self):
        self.assertAlmostEqual(self._tick(True), 165.0, delta=1.0)

    def test_after_a_speed_pickup(self):
        self.assertLess(self._tick(True, event=True), 110.0)

    def test_six_in_a_row(self):
        self.assertEqual(self._tick(True, n=6), 100.0)      # accepted, clamped to the floor

    def test_switch_off(self):
        self.assertAlmostEqual(self._tick(False), 90.0, delta=1.0)


class FrozenDisplay(unittest.TestCase):
    """C1: through a display freeze the clock keeps running from the last real frame: keys go out, the fatal cell
    ahead of the virtual head gets an escape turn, and neither the still-head rule nor a stall stops the input."""

    def _run(self):
        c = ctrl()
        c.timing._tick = 150.0
        c.timing.level_samples = 50
        t = 10.0
        sn = [(9, 7), (8, 7), (7, 7)]
        decs = []
        for k in range(5):                         # real frames: the head enters a new cell every 150 ms
            st = gs(sn, heading=D.RIGHT)
            c.tracker.last_detection = NS(progress=-0.25, head=NS(u=float(sn[0][0]), v=7.0))
            c._process_observation(NS(state=st, reason="ok"), t)
            t += 0.15
            sn = [(sn[0][0] + 1, 7)] + sn[:-1]
        t -= 0.15
        frozen = gs(c.state.snake, heading=D.RIGHT, frozen=True)
        sent = []
        for k in range(1, 19):                     # 1.08 s of identical images
            now = t + 0.06 * k
            st = gs(frozen.snake, heading=D.RIGHT, frozen=True, frozen_s=0.06 * k)
            dec = c._process_observation(NS(state=st, reason="ok"), now)
            decs.append(dec.reason)
            if dec.plan is not None and dec.plan.direction is not None:
                sent.append((round(now, 2), dec.plan.direction))
                c.command_sent(dec.plan.direction, now=now + 0.03)
        return c, decs, sent

    def test_keys_through_the_freeze(self):
        # v18 behaviour; with FLOW_FROZEN_FIX_V18B (3b) an early "last free cell" key is held ("No safe" frame
        # without a key): test_flow_v18b.FrozenFixes
        switch(self, Controller, "FLOW_FROZEN_FIX_V18B", False)
        # v19.3 (FREEZE_NO_DEADRECKON_V193) sends no dead-reckoned key while frozen: test_flow_v193
        switch(self, Controller, "FREEZE_NO_DEADRECKON_V193", False)
        c, decs, sent = self._run()
        self.assertTrue(sent, decs)
        self.assertIn(sent[0][1], (D.UP, D.DOWN))
        self.assertFalse([r for r in decs if "has not moved" in r or "No safe" in r], decs)
        self.assertEqual(c.timing.stalls, 0)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_FROZEN_V18A", False)
        c, decs, sent = self._run()
        self.assertFalse([r for r in decs if r.startswith("Display frozen")])


class FrozenNotBeforeTheFirstMove(unittest.TestCase):
    """C1: identical frames before the first move of a level (or on death frames) are not dead-reckoned."""

    def test_level_start(self):
        c = ctrl()
        c.timing._tick, c.timing._arrival = 150.0, 9.9
        st = gs(((5, 6),), heading=D.RIGHT, frozen=True, frozen_s=0.2)
        c._flow_last_good = (st, 9.95)
        self.assertIsNone(c._flow_frozen(st, 10.0))
        c._flow_seen_move = True
        st2 = gs(((5, 6), (4, 6), (3, 6)), heading=D.RIGHT, frozen=True, frozen_s=0.2)
        c._flow_last_good = (st2, 9.95)
        self.assertIsNotNone(c._flow_frozen(st2, 10.0))


class JumpedFrame(unittest.TestCase):
    """C2 consumer: a frame whose head jumped 2+ cells re-anchors the phase, gives no tick sample and no grade."""

    def _run(self, on):
        tm = timing(JUMP_V18=on)
        tm.STALL_V16D = False
        tm.observe(gs(((5, 5), (4, 5), (3, 5))), 10.0, progress=-0.4)
        tm.observe(gs(((6, 5), (5, 5), (4, 5))), 10.17, progress=-0.4)
        n0 = len(tm._arr_samples)
        tm._planned, tm._planned_k = (9, 5), 2
        st = GameState(21, 14, ((9, 5), (8, 5), (7, 5)), direction=D.RIGHT, jumped=True)
        tm.observe(st, 10.70, progress=-0.4)
        return len(tm._arr_samples) - n0, tm._planned

    def test_no_sample(self):
        self.assertEqual(self._run(True), (0, None))

    def test_switch_off(self):
        self.assertEqual(self._run(False)[0], 1)


class FreezeReanchor(unittest.TestCase):
    """The first frame after a display freeze re-anchors the tick phase (batch-2: 28 % late keys after freezes)."""

    def _run(self):
        c = ctrl()
        c.timing._tick, c.timing._arrival = 150.0, 9.0
        c._flow_was_frozen = True
        c.tracker.last_detection = NS(progress=0.0, head=NS(u=5.0, v=6.0))
        c._process_observation(NS(state=gs(((5, 6), (4, 6), (3, 6))), reason="ok"), 10.0)
        return c

    def test_phase_reset(self):
        self.assertIsNone(self._run().timing._arrival)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_JUMP_V18A", False)
        self.assertEqual(self._run().timing._arrival, 9.0)


class CaptureDeadline(unittest.TestCase):
    """C4 (live 20261210T163559977Z: io.capture hung 30 s at L5): a capture that hangs 5 s does not stop the taps."""

    def test_taps_go_on_while_the_capture_hangs(self):
        # The loop is counted in passes, not in wall time: a fake clock moves 30 ms per pass, so the 0.4 s restart
        # comes after the same number of passes on any runner. Only the 50 ms deadline wait is real time.
        import threading
        import time
        from arena_bot.native import DeadlineCapture

        class FakeIO:
            def __init__(self):
                self.calls = 0
                self.taps = []
                self.release = threading.Event()

            def capture(self, roi, native=False):
                self.calls += 1
                if self.calls == 3 and not getattr(self, "prefer_display_capture", False):
                    self.release.wait(5.0)          # the stuck WindowServer call
                return ("frame", self.calls)

            def tap(self, d):
                self.taps.append(d)

        clock = [0.0]
        io = FakeIO()
        events = []
        cap = DeadlineCapture(io, deadline_s=0.05, restart_s=0.4, on_event=lambda ev, **kw: events.append(ev),
                              clock=lambda: clock[0])
        self.addCleanup(cap.close)
        self.addCleanup(io.release.set)
        last = None
        passes = frozen = frozen_taps = 0
        t0 = time.monotonic()
        while passes < 200 and not ("capture_back" in events and passes >= 20):   # the bot loop: capture, decide, tap
            passes += 1
            f = cap.capture((0, 0, 10, 10), native=True)
            stale = f is None
            if stale:
                frozen += 1
                f = last
            last = f
            if f is not None:
                io.tap("up")                        # a scheduled key (the controller's decision)
                frozen_taps += stale
            clock[0] += 0.03
        took = time.monotonic() - t0
        self.assertFalse(io.release.is_set())       # the third capture stayed hung the whole time
        self.assertGreater(frozen, 3)
        self.assertGreater(frozen_taps, 3)          # keys went out while the capture hung ...
        self.assertLess(took, 4.0)                  # ... without waiting for the 5 s call to come back
        self.assertIn("capture_timeout", events)
        self.assertIn("capture_restart", events)
        self.assertTrue(getattr(io, "prefer_display_capture", False))
        self.assertIn("capture_back", events)       # the fresh worker delivers frames again

    def test_capture_stuck_marks_the_state_frozen(self):
        c = ctrl()
        c.capture_frozen_s = 0.3
        seen = {}
        c._flow_frozen = lambda st, now: seen.setdefault("st", st) and None
        c._process_observation(NS(state=gs(((5, 6), (4, 6), (3, 6))), reason="ok"), 1.0)
        self.assertTrue(seen["st"].display_frozen)
        switch(self, Controller, "FLOW_FROZEN_V18A", False)
        c2 = ctrl()
        c2.capture_frozen_s = 0.3
        c2._flow_frozen = lambda st, now: seen.setdefault("st2", st) and None
        c2._process_observation(NS(state=gs(((5, 6), (4, 6), (3, 6))), reason="ok"), 1.0)
        self.assertNotIn("st2", seen)


class ChainInFlight(unittest.TestCase):
    """B3 (live v17 160944): a chained key given up with its first key still counts as in flight."""

    def _run(self):
        c = ctrl()
        c._now = 5.0
        t = c.timing
        t._pending_dir, t._pending_time, t._chain = D.DOWN, 4.6, (D.LEFT, 4.65)
        c._flow_ack_timeout(gs(((19, 7), (18, 7), (17, 7)), heading=D.RIGHT))    # the late turn not seen yet
        st = gs(((19, 8), (19, 7), (18, 7)), heading=D.DOWN)
        return c, st

    def test_held_and_no_reverse(self):
        c, st = self._run()
        self.assertEqual(c._flow_chain_in_flight(st, 5.05), D.LEFT)
        from arena_bot.controller import Decision
        from arena_bot.model import Plan
        dec = c._flow_no_reverse(Decision(Plan(D.RIGHT, (), "x"), "x", True), st)
        self.assertIsNone(dec.plan)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_CHAIN_FLIGHT_V18A", False)
        c, st = self._run()
        self.assertIsNone(c._flow_chain_in_flight(st, 5.05))


class TargetFirstSuspectOnly(unittest.TestCase):
    """E7: the target-first hold applies only while the timing is suspect."""

    def test_steady_timing(self):
        switch(self, Controller, "FLOW_TARGET_SUSPECT_V18A", True)
        c = ctrl()
        c._flow_timing_suspect = lambda now: False
        c._flow_seeded = lambda: False
        self.assertFalse(c._flow_target_first(1.0))
        c._flow_timing_suspect = lambda now: True
        self.assertTrue(c._flow_target_first(1.0))

    def test_switch_off(self):
        switch(self, Controller, "FLOW_TARGET_SUSPECT_V18A", False)
        c = ctrl()
        c._flow_timing_suspect = lambda now: False
        c._flow_seeded = lambda: False
        self.assertTrue(c._flow_target_first(1.0))


if __name__ == "__main__":
    unittest.main()
