"""Snake v18 integration: the perception, timing and planning copies working together.

Each test drives the real recogniser and/or the real controller across a copy boundary:
- the recogniser marks identical images ``display_frozen`` and the controller dead-reckons through them (C1);
- the recogniser's catch-up ``jumped`` frame reaches the timing model (C2);
- a scissors pickup seen by the item tracker sets ``tracker.expect_shrink_until`` (D2);
- the planning core decides with the v18 timing (lead aim) and the v18 score policy.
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

from arena_bot import flow_core, flow_items, iqos_flow  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
from arena_bot.iqos_flow import IQOSFlowTracker  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402
import test_flow_v18d as V18D  # noqa: E402  (module import: its TestCases are not collected twice)

render, tracker_at, gs_d = V18D.render, V18D.tracker_at, V18D.gs


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def flow_ctrl(tracker):
    c = Controller(None, kind="flow", tracker=tracker, input_delay_ms=0)
    c.timing.store = None
    return c


def frame_at(u):
    return render((u, 6.0), D.RIGHT, [(u - 1, 6.0), (u - 2, 6.0), (u - 3, 6.0)], food=[(18, 2)])


def run_then_freeze(n_moving=24, n_frozen=8, tick=0.15, dt=0.05):
    """A snake moving right on rendered frames, then the same image again (a display freeze)."""
    c = flow_ctrl(IQOSFlowTracker())
    t, img = 10.0, None
    for k in range(n_moving):
        img = frame_at(6.0 + k * dt / tick)
        d = c.process(img, t)
        if d.plan is not None and d.plan.direction is not None:
            c.command_sent(d.plan.direction, now=t + 0.01)
        t += dt
    flags, reasons, keys = [], [], []
    for k in range(n_frozen):
        obs = c.tracker.observe(img.copy(), timestamp=t)
        flags.append(obs.state.display_frozen)
        d = c._process_observation(obs, t, frame=img)
        reasons.append(d.reason)
        if d.plan is not None and d.plan.direction is not None:
            keys.append(d.plan.direction)
            c.command_sent(d.plan.direction, now=t + 0.01)
        t += dt
    return c, flags, reasons, keys


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FrozenDisplayEndToEnd(unittest.TestCase):
    """Recogniser C1 -> controller C1: identical images are flagged and the controller keeps steering from the
    virtual head (the turn toward the food at column 18 goes out during the freeze)."""

    def test_flag_reaches_the_controller(self):
        # v18 behaviour: planned turns go out during a freeze (v18.1 follow-up 4 holds them: test_flow_v18b)
        switch(self, Controller, "FLOW_FROZEN_ESCAPE_ONLY_V18B", False)
        c, flags, reasons, keys = run_then_freeze()
        self.assertTrue(all(flags), flags)
        self.assertTrue(all(r.startswith("Display frozen") for r in reasons), reasons)
        self.assertGreater(getattr(c, "flow_frozen_frames", 0), 0)
        self.assertIn(D.UP, keys, reasons)
        self.assertEqual(c.timing.stalls, 0)

    def test_controller_switch_off(self):
        switch(self, Controller, "FLOW_FROZEN_V18A", False)
        c, flags, reasons, keys = run_then_freeze()
        self.assertTrue(all(flags))
        self.assertFalse([r for r in reasons if r.startswith("Display frozen")])

    def test_recogniser_switch_off(self):
        switch(self, iqos_flow, "FROZEN_V18", False)
        c, flags, reasons, keys = run_then_freeze()
        self.assertFalse(any(flags))
        self.assertFalse([r for r in reasons if r.startswith("Display frozen")])


class CaptureStuckEndToEnd(unittest.TestCase):
    """app C4 -> controller: a missed capture deadline re-feeds the last frame and sets capture_frozen_s; the
    recogniser flags the repeated image too, and the controller dead-reckons."""

    def test_refed_frame(self):
        c = flow_ctrl(IQOSFlowTracker())
        t, img = 10.0, None
        for k in range(24):
            img = frame_at(6.0 + k * 0.05 / 0.15)
            c.process(img, t)
            t += 0.05
        from arena_bot.app import _set_capture_frozen
        _set_capture_frozen(NS(kind="router", active=c, probe=None), 0.3)
        self.assertEqual(c.capture_frozen_s, 0.3)
        d = c.process(img, t)
        self.assertTrue(d.reason.startswith("Display frozen"), d.reason)
        _set_capture_frozen(NS(kind="router", active=c, probe=None), 0.0)
        self.assertEqual(c.capture_frozen_s, 0.0)


class JumpedEndToEnd(unittest.TestCase):
    """Recogniser C2 -> timing C2: the catch-up frame of live 161755 is ``jumped``; the controller's timing model
    takes it as a re-anchor frame (no tick sample, no landing grade)."""

    def _run(self):
        case = V18D.CatchUpJump161755()
        last = gs_d(case.LAST, D.RIGHT, turn_seen=True)
        tr = tracker_at(last, ts=1.0)
        c = flow_ctrl(tr)
        seen = {}
        orig = c.timing.observe

        def spy(state, *a, **kw):
            seen.setdefault("jumped", getattr(state, "jumped", False))
            r = orig(state, *a, **kw)
            seen.setdefault("frame", c.timing._jump_frame)
            return r
        c.timing.observe = spy
        c.process(case.frame(), 1.06)
        return seen

    def test_jump_reaches_the_timing(self):
        seen = self._run()
        self.assertTrue(seen.get("jumped"), seen)
        self.assertTrue(seen.get("frame"), seen)

    def test_timing_switch_off(self):
        switch(self, Controller, "FLOW_JUMP_V18A", False)
        seen = self._run()
        self.assertTrue(seen.get("jumped"))
        self.assertFalse(seen.get("frame"))


class ShrinkExpected(unittest.TestCase):
    """flow_items item_taken(shrink) -> recogniser D2: the length drop that follows is expected."""

    def _run(self):
        tr = IQOSFlowTracker()
        c = flow_ctrl(tr)
        c.flow_item_tracker = NS(update=lambda state, items, now: ["shrink"], border=object(),
                                 remaining=lambda cell, now: None)
        c._flow_frame = None
        st = GameState(21, 14, ((5, 5), (4, 5), (3, 5)), frozenset(), frozenset(), D.RIGHT)
        c._flow_items_update(st, 20.0)
        return tr

    def test_pickup_sets_the_tracker(self):
        tr = self._run()
        self.assertAlmostEqual(tr.expect_shrink_until, 20.0 + iqos_flow.SHRINK_PICKUP_S)
        self.assertTrue(tr._shrink_expected(21.0))

    def test_switch_off(self):
        switch(self, Controller, "FLOW_SHRINK_EXPECT_V18", False)
        tr = self._run()
        self.assertFalse(tr._shrink_expected(20.5))


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class CoreWithV18Timing(unittest.TestCase):
    """flow_core (v18 score policy) decides inside the controller that runs the v18 timing (lead aim, Bayes
    latency): a scissors item near the head becomes the target (F2, any length) and keys are timed by the lead-aim
    model. v18.1: the helmet is neutral again (never the target)."""

    def _run(self, kind="shrink"):
        tr = NS(last_detection=NS(progress=-0.25, head=NS(u=0.0, v=0.0), items=(((9, 3), kind),)))
        c = flow_ctrl(tr)
        c.timing._tick, c.timing.level_samples = 150.0, 50
        t, sn, decs = 10.0, [(4, 7), (3, 7), (2, 7)], []
        for k in range(10):
            st = GameState(21, 14, tuple(sn), frozenset({(18, 12)}), frozenset(), D.RIGHT)
            tr.last_detection.head = NS(u=float(sn[0][0]), v=7.0)
            d = c._process_observation(NS(state=st, reason="ok"), t)
            decs.append(d)
            if d.plan is not None and d.plan.direction is not None:
                c.command_sent(d.plan.direction, now=t + 0.01)
                break
            t += 0.15
            sn = [(sn[0][0] + 1, 7)] + sn[:-1]
        return c, decs

    def test_lead_aim_and_helmet_target(self):
        c, decs = self._run()
        self.assertTrue(c.timing.LEAD_AIM_V18 and c.timing.LAT_BAYES_V18)
        self.assertIsNotNone(c.flow_core_dec)
        self.assertEqual(c.flow_core_dec.kind, "shrink", [d.reason for d in decs])
        self.assertIn(D.UP, [d.plan.direction for d in decs if d.plan is not None], [d.reason for d in decs])

    def test_helmet_never_the_target(self):
        switch(self, flow_core, "HELMET_TARGET_V18C", False)     # v18.1 behaviour; v18.2 takes it (test_flow_v18c)
        switch(self, flow_items, "HELMET_TARGET_V18C", False)
        c, decs = self._run("shield")
        self.assertNotEqual(getattr(c.flow_core_dec, "kind", None), "shield", [d.reason for d in decs])

    def test_policy_off(self):
        switch(self, flow_core, "SCORE_POLICY_V18F", False)
        switch(self, flow_items, "SCORE_POLICY_V18F", False)
        c, decs = self._run()
        self.assertNotEqual(getattr(c.flow_core_dec, "kind", None), "shrink")


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class ChainedTurnHoldEscape(unittest.TestCase):
    """v18a B3 x v18 stale keys (scored sim, v18-final: 7 of 46 L2+ deaths): the first key of a chained pair landed
    late at the right wall, so the chained 'right' still in flight turns into the wall. B3 waited and the stale-key
    rule blocked the straight key, the only key the game's hold takes. Now the straight key goes out once per cell."""

    def _run(self):
        from arena_bot.dispatch import should_send
        import test_flow_v18a as A
        c = A.ctrl()
        c.timing._tick, c.timing.level_samples = 170.0, 50
        t, out = 10.0, []
        for y in range(4):
            sn = [(20, y)] + [(20, y - k) for k in range(1, y + 1)] + [(20 - k, 0) for k in range(1, 6 - y)]
            st = A.gs(sn, food=[(10, 10)], heading=D.DOWN)
            c.tracker.last_detection = NS(progress=-0.25, head=NS(u=20.0, v=float(y)))
            if y == 2:
                c._flow_chain_flight = (D.RIGHT, t - 0.05)
            d = c._process_observation(NS(state=st, reason="ok"), t)
            if y >= 2:
                out.append((d.plan.direction if d.plan is not None else None, should_send(c, d)))
            t += 0.17
        return out

    def test_straight_key_sent(self):
        self.assertEqual(self._run(), [(D.DOWN, True), (D.DOWN, True)])

    def test_switch_off(self):
        switch(self, Controller, "FLOW_CHAIN_ESCAPE_V18", False)
        self.assertEqual(self._run(), [(None, False), (None, False)])


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FrozenEscapeTracked(unittest.TestCase):
    """C1 x timing (scored sim with display freezes): an escape key sent during a freeze is tracked against the
    virtual head, so it is not sent again every frame and the dead reckoning takes the turn."""

    def _run(self):
        import test_flow_v18a as A
        c = A.ctrl()
        c.timing._tick, c.timing.level_samples = 150.0, 50
        t, sn = 10.0, [(9, 11), (8, 11), (7, 11)]
        for k in range(5):
            st = A.gs(sn, heading=D.RIGHT, food=[(5, 2)])
            c.tracker.last_detection = NS(progress=-0.25, head=NS(u=float(sn[0][0]), v=11.0))
            c._process_observation(NS(state=st, reason="ok"), t)
            t += 0.15
            sn = [(sn[0][0] + 1, 11)] + sn[:-1]
        t -= 0.15
        snake, keys = c.state.snake, []
        for k in range(1, 25):
            now = t + 0.06 * k
            st = A.gs(snake, heading=D.RIGHT, frozen=True, frozen_s=0.06 * k, food=[(5, 2)])
            dec = c._process_observation(NS(state=st, reason="ok"), now)
            if dec.plan is not None and dec.plan.direction is not None:
                keys.append(dec.plan.direction)
                c.command_sent(dec.plan.direction, now=now + 0.03)
        return keys

    def test_each_escape_sent_once(self):
        # the v18 behaviour (early "last free cell" key); v18.1 (3b) in test_flow_v18b.FrozenFixes
        switch(self, Controller, "FLOW_FROZEN_FIX_V18B", False)
        switch(self, Controller, "FLOW_FROZEN_ESCAPE_ONLY_V18B", False)
        switch(self, Controller, "FLOW_LANDED_HEADING_V18D", False)   # v18.3: legacy freeze pattern (old forecast heading)
        keys = self._run()
        self.assertEqual(keys, [D.UP, D.RIGHT])

    def test_switch_off(self):
        switch(self, Controller, "FLOW_FROZEN_TRACK_V18", False)
        switch(self, Controller, "FLOW_FROZEN_FIX_V18B", False)
        switch(self, Controller, "FLOW_FROZEN_ESCAPE_ONLY_V18B", False)
        switch(self, Controller, "FLOW_FROZEN_ONE_KEY_V18C", False)   # v18.2 (1d): one key per freeze
        switch(self, Controller, "FLOW_LANDED_HEADING_V18D", False)   # v18.3: legacy freeze pattern (old forecast heading)
        keys = self._run()
        self.assertGreater(keys.count(D.RIGHT), 1)


if __name__ == "__main__":
    unittest.main()
