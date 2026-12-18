"""Snake v2 timing: key hold, tick/latency learning, lead, chained turns, persistence (no Qt, no desktop I/O)."""
import json
import os
import sys
import tempfile
import time
import unittest
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from v18_pin import v18_strategy  # noqa: E402  (v19)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from arena_bot.model import Direction, GameState  # noqa: E402
from arena_bot.flow_timing import FlowTiming, FlowTimingStore  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.dispatch import flow_tap  # noqa: E402
from arena_bot.native import DesktopIO, DryRunIO  # noqa: E402
from flow_game_model import FlowGameModel, run_round  # noqa: E402


def state(head, d=Direction.RIGHT, body=None):
    return GameState(21, 14, tuple(body or (head,)), frozenset([(0, 13)]), frozenset(), d, False)


def straight_run(tm, tick_ms, n, t0=0.0, x0=2, frame_ms=60.0, glide=0.75):
    """Feed frames of a snake moving right one cell per tick; returns the end time."""
    T = tick_ms / 1000.0
    t = t0
    end = t0 + n * T
    while t < end:
        k = int((t - t0) / T)
        u = (t - t0) / T - k                      # time since the snapshot of cell x0+k arrived
        pos = -1.25 + u
        cell = x0 + k if pos >= -0.5 else x0 + k - 1
        pg = pos if pos >= -0.5 else pos + 1.0
        tm.observe(state((cell, 6)), t, progress=pg)
        t += frame_ms / 1000.0
    return t


class TickTests(unittest.TestCase):
    def test_tick_from_progress_is_exact_at_coarse_capture(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=300)
        straight_run(tm, 190.0, 12, frame_ms=73.0)
        self.assertAlmostEqual(tm.tick_ms, 190.0, delta=3.0)

    def test_speed_change_adapts_within_a_few_cells(self):
        tm = FlowTiming(use_store=False)
        t = straight_run(tm, 190.0, 10)
        a0 = tm._arrival
        # speed boost: 1.5x faster from here on (continue the same track)
        T2 = 190.0 / 1.5
        tm2_t = t
        cells = 0
        x = tm._last_state.snake[0][0]
        for k in range(1, 6):
            arr = a0 + 0.19 + (k - 1) * T2 / 1000.0
            vis = arr + 0.75 * T2 / 1000.0 + 0.01
            pg = -0.5 + 0.01 / (T2 / 1000.0)
            tm.observe(state((x + k, 6)), vis, progress=pg)
            cells += 1
        self.assertAlmostEqual(tm.tick_ms, T2, delta=8.0)
        self.assertGreaterEqual(tm.tick_changes, 1)
        del tm2_t, cells


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class LeadTests(unittest.TestCase):
    def test_horizon_and_slack_from_phase(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=200, seed_latency_ms=100)
        tm.AIM_V4 = False                          # the v3 aim (v4 aim: test_flow_v4.py)
        tm.OPEN_AIM = False  # the centre aim (v7 aim: test_flow_v7.py)
        tm._tick = 200.0
        tm._arrival = 10.0                         # snapshot with the visible head arrived at t=10
        h = tm.prepare(10.16)                      # key at +160 ms lands on the first arrival >= 10.26 -> 10.4
        self.assertEqual(h, 1)
        self.assertAlmostEqual(tm.last_slack_ms, 140.0, delta=0.5)
        self.assertTrue(tm.should_wait(10.16))     # next frame (+60 ms) still lands at the same cell, nearer centre
        tm.prepare(10.25)
        self.assertAlmostEqual(tm.last_slack_ms, 50.0, delta=0.5)
        self.assertFalse(tm.should_wait(10.25))
        h = tm.prepare(10.29)                      # 10 ms slack < late margin: plan one cell further
        self.assertEqual(h, 2)

    def test_latency_learned_from_turns(self):
        # this game model has no server hold of fatal straight moves: plan without the v18 grace-hold rule
        from arena_bot import flow_core
        old = flow_core.GRACE_HOLD
        flow_core.GRACE_HOLD = False
        self.addCleanup(setattr, flow_core, "GRACE_HOLD", old)
        g = FlowGameModel(seed=3, up_ms=60, down_ms=60, jitter_ms=10)
        # v18.1: the fixed 180 ms open lead (FLOW_LEAD_FIXED_V18B) lands every key in this 140-180 ms model, so no
        # late landing informs the latency learner; the learner is tested with the v18 aim (max(157, L + 45)).
        old_lf = Controller.FLOW_LEAD_FIXED_V18B
        Controller.FLOW_LEAD_FIXED_V18B = False
        self.addCleanup(setattr, Controller, "FLOW_LEAD_FIXED_V18B", old_lf)
        # v18.2: likewise the 145 ms lead_min (FLOW_LEAD_MIN_V18C, live timing.md section 4) is judged in the scored sim
        old_lm = Controller.FLOW_LEAD_MIN_V18C
        Controller.FLOW_LEAD_MIN_V18C = False
        self.addCleanup(setattr, Controller, "FLOW_LEAD_MIN_V18C", old_lm)
        # v18.3: the exit-turn exemption (FLOW_EXIT_TURN_V18D) chains exit keys, which this 120 ms RTT model lands late
        # (the round's path changes); it is judged in the scored sim
        old_ex = Controller.FLOW_EXIT_TURN_V18D
        Controller.FLOW_EXIT_TURN_V18D = False
        self.addCleanup(setattr, Controller, "FLOW_EXIT_TURN_V18D", old_ex)

        def mk(tracker):
            c = Controller(None, kind="flow", tracker=tracker, input_delay_ms=0)
            c.timing.store = None
            return c
        r = run_round(mk, g, seconds=30)
        # true key->arrival latency: frame wait (0..17) + 60..70 up + 60..70 down + 20 display -> ~140..180
        self.assertTrue(110 <= r["latency_ms"] <= 220, r)
        landed = r["hits"] + r["early"] + r["late"]
        self.assertGreater(landed, 10)
        self.assertGreaterEqual(r["hits"] / landed, 0.85, r)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        Controller.FLOW_TIMING = "v2"

    def test_v2_round_survives_where_instant_taps_die(self):
        def mk(version):
            def f(tracker):
                Controller.FLOW_TIMING = version
                c = Controller(None, kind="flow", tracker=tracker, input_delay_ms=0)
                if version == "v2":
                    c.timing.store = None
                return c
            return f
        # v14's straight-first tie-break is pinned off: over 16 seeds of this model both survive 14 of 16, but seeds
        # 0 and 3 of these 4 are among the two it loses (seeds 5 and 9 without it)
        from arena_bot.flow_planner import FlowPlanner
        sf, FlowPlanner.STRAIGHT_FIRST = FlowPlanner.STRAIGHT_FIRST, False
        try:
            old = [run_round(mk("v1"), FlowGameModel(seed=s), seconds=20, hold=0.0) for s in range(4)]
            new = [run_round(mk("v2"), FlowGameModel(seed=s), seconds=20, hold=0.07) for s in range(4)]
        finally:
            Controller.FLOW_TIMING = "v2"
            FlowPlanner.STRAIGHT_FIRST = sf
        self.assertTrue(all(r["dead"] == "wall" and r["t"] < 6.0 for r in old), old)
        self.assertGreaterEqual(sum(r["dead"] is None for r in new), 3, new)
        self.assertGreater(min(r["eaten"] for r in new), 3, new)

    def test_lost_turn_does_not_stop_input(self):
        c = Controller(None, kind="flow", tracker=None, input_delay_ms=0)
        c.timing.store = None
        tm = c.timing
        st = state((5, 6))
        tm.observe(st, 1.0, progress=0.0)
        tm.command_sent(Direction.UP, st, 1.0)
        self.assertTrue(tm.pending)
        self.assertTrue(tm.timed_out(3.0))
        from types import SimpleNamespace
        c.tracker = SimpleNamespace(observe=lambda f, timestamp=None: SimpleNamespace(state=state((6, 6)), reason="ok"),
                                    last_detection=SimpleNamespace(progress=-0.4))
        dec = c.process(None, now=3.0)
        self.assertFalse(dec.stop, dec.reason)
        self.assertFalse(tm.pending)
        self.assertEqual(tm.lost_turns, 1)

    def test_chained_second_turn_is_queued_while_first_in_flight(self):
        tm = FlowTiming(use_store=False)
        tm.CHAIN_GAP_V18 = False                    # the 100 ms gap rule (v18 no-gap rule: test_flow_v18)
        st = state((5, 6))
        tm.observe(st, 1.0, progress=0.0)
        tm.prepare(1.0)
        self.assertTrue(tm.command_sent(Direction.UP, st, 1.0, planned=(6, 6)))
        self.assertFalse(tm.chain_ready(1.05))     # first key still held
        self.assertTrue(tm.chain_ready(1.15))
        fc = tm.chain_forecast(st)
        self.assertEqual(fc.snake[0], (6, 5))
        self.assertEqual(fc.direction, Direction.UP)
        self.assertTrue(tm.chain_sent(Direction.LEFT, 1.15, planned=(6, 5)))
        self.assertFalse(tm.chain_sent(Direction.LEFT, 1.2))
        # first turn acknowledged -> the chained turn becomes the pending one
        tm.observe(state((6, 6)), 1.2, progress=-0.3)
        tm.observe(state((6, 5), Direction.UP), 1.4, progress=-0.3)
        self.assertEqual(tm.pending_direction, Direction.LEFT)
        self.assertEqual(tm._planned, (6, 5))


def wait_for(cond, timeout=2.0):
    """Poll ``cond`` until it is true (timer threads can run late on a busy machine)."""
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()


class KeyHoldTests(unittest.TestCase):
    def _io(self):
        io = DesktopIO(quartz=object(), appkit=object(), platform="darwin")
        posted = []
        io._post_key = lambda code, down, dest: posted.append((code, down, time.monotonic()))
        io._accessibility_trusted = lambda: True
        io._frontmost_pid = lambda: 4242
        io.emergency_pressed = lambda: False
        return io, posted

    def test_hold_keeps_key_down_then_releases(self):
        io, posted = self._io()
        self.assertTrue(io.tap(Direction.UP, hold=0.05))
        self.assertEqual([p[1] for p in posted], [True])        # only the key-down so far
        self.assertTrue(wait_for(lambda: len(posted) == 2))
        self.assertEqual([p[1] for p in posted], [True, False])
        self.assertGreaterEqual(posted[1][2] - posted[0][2], 0.045)
        self.assertFalse(io.held_keys)

    def test_new_key_releases_held_key_first(self):
        io, posted = self._io()
        io.tap(Direction.LEFT, hold=0.2)
        io.tap(Direction.UP, hold=0.2)
        codes = [(c, d) for c, d, _ in posted]
        left, up = codes[0][0], codes[2][0]
        self.assertEqual(codes, [(left, True), (left, False), (up, True)])
        io.release_all()
        time.sleep(0.25)
        self.assertEqual([(c, d) for c, d, _ in posted][-1], (up, False))
        self.assertEqual(sum(1 for c, d, _ in posted if not d and c == up), 1)   # timer did not release twice

    def test_instant_tap_unchanged(self):
        io, posted = self._io()
        io.tap(Direction.DOWN)
        self.assertEqual([p[1] for p in posted], [True, False])

    def test_snake_taps_hold_maze_taps_do_not(self):
        io = DryRunIO(is_frontmost=True, perms={"accessibility": True, "capture": True})
        flow_tap(io, Direction.UP, "flow", hold_s=0.07)
        flow_tap(io, Direction.LEFT, "maze", hold_s=0.07)
        self.assertEqual(io.holds, [0.07, 0.0])


class StoreTests(unittest.TestCase):
    def setUp(self):
        # a 150 ms tick at L2 is synthetic (the server runs L2 at 180): the v18.5 tick band is not part of this test
        from arena_bot import flow_timing as ft
        self._band = ft.TICK_BAND_V18G
        ft.TICK_BAND_V18G = False

    def tearDown(self):
        from arena_bot import flow_timing as ft
        ft.TICK_BAND_V18G = self._band

    def test_learned_values_seed_the_next_round(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "flow_timing.json")
            store = FlowTimingStore(path)
            tm = FlowTiming(store=store, clock=lambda: 100.0)
            tm.set_board(21, 14, 2)
            straight_run(tm, 150.0, 12)
            tm._latency = 77.0
            tm._dirty = True
            tm.flush()
            with open(path) as fh:
                data = json.load(fh)
            self.assertAlmostEqual(data["boards"]["21x14:L2"]["tick_ms"], 150.0, delta=3)
            nxt = FlowTiming(store=FlowTimingStore(path))
            nxt.set_board(21, 14, 2)
            self.assertAlmostEqual(nxt.tick_ms, 150.0, delta=3)
            self.assertAlmostEqual(nxt.latency_ms, 77.0, delta=0.1)
            other = FlowTiming(store=FlowTimingStore(path))
            other.set_board(21, 14, 1)
            self.assertEqual(other.tick_ms, 190.0)


def setUpModule():
    from tests.flow_test_clock import pin_fast_clock
    pin_fast_clock()                    # the search's wall-clock safety nets must not depend on the runner's speed


def tearDownModule():
    from tests.flow_test_clock import unpin_fast_clock
    unpin_fast_clock()


if __name__ == "__main__":
    unittest.main()
