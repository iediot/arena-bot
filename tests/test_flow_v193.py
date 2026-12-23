"""Snake v19.3: no key from a dead-reckoned position while the display is frozen (
section 5, v191-live/deaths.md class B). Controller tests on synthetic
states: no Qt, no screen or keyboard I/O."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402

FOOD = ((10, 13),)
TICK = 0.15


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=NS(progress=0.0, head=NS(u=0.0, v=0.0))),
                   input_delay_ms=0)
    c.timing.store = None
    c.timing._tick = 150.0
    c.timing.level_samples = 50
    c._flow_v18a_switches()
    return c


def gs(snake, heading=D.DOWN, food=FOOD, obst=(), frozen=False, frozen_s=0.0):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(obst), heading,
                     display_frozen=frozen, frozen_s=frozen_s)


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def feed(c, st, now, pg=-0.25):
    c.tracker.last_detection = NS(progress=pg, head=NS(u=float(st.snake[0][0]), v=float(st.snake[0][1])))
    return c._process_observation(NS(state=st, reason="ok"), now)


def key_of(dec):
    return dec.plan.direction if dec.plan is not None and dec.plan.direction is not None and not dec.stop else None


def down_col20(c, head_y, t=10.0, obst=()):
    """Real frames: the snake runs down column 20 (food at (10,13): the route turns 'l' at the wall (20,13)), the head
    entering a new cell every TICK, until it is at (20, head_y). Returns the time of the last real frame."""
    y = head_y - 4
    while True:
        sn = [(20, y - i) for i in range(3)]
        dec = feed(c, gs(sn, obst=obst), t)
        if key_of(dec) is not None:
            c.command_sent(key_of(dec), now=t + 0.03)
        if y == head_y:
            return t
        y += 1
        t += TICK


def freeze(c, t_last, n=15, dt=0.04, obst=()):
    """Identical frames of the last real state for n*dt s; the keys that go out (time, dir, reason)."""
    snake = c.state.snake if c.state is not None else None
    real = c._v193_real[0].snake if getattr(c, "_v193_real", None) else snake
    sent, reasons = [], []
    for k in range(1, n + 1):
        now = t_last + dt * k
        dec = feed(c, gs(real, obst=obst, frozen=True, frozen_s=dt * k), now)
        reasons.append(dec.reason)
        if key_of(dec) is not None:
            sent.append((round(now, 3), key_of(dec), dec.reason, getattr(dec, "post_at", None)))
            c.command_sent(key_of(dec), now=now + 0.03)
    return sent, reasons


_V195 = None


def setUpModule():
    # v19.5 (FREEZE_ESCAPE_V195): these tests pin v19.3's frozen-frame rule (the game was taken to pause); v19.5 sends one
    # escape from the run-on head instead (tests/test_flow_v195.py)
    global _V195
    _V195 = Controller.FREEZE_ESCAPE_V195
    Controller.FREEZE_ESCAPE_V195 = False


def tearDownModule():
    Controller.FREEZE_ESCAPE_V195 = _V195


class Tag(unittest.TestCase):
    def test_tag(self):
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5, v19.4, v19.3)

    def test_default_on(self):
        self.assertTrue(Controller.FREEZE_NO_DEADRECKON_V193)
        self.assertTrue(Controller.V192_FREEZE_HOLD)        # the class A hold stays on, unchanged


class NoDeadReckonedKey(unittest.TestCase):
    """225441: the game paused at (20,9); v19.1/v19.2 dead-reckoned the head to (20,12) and sent the wall turn 'l'
    during the freeze (it landed 2 cells early). v19.3: straight on from the real head is free, so no key."""

    def run_case(self):
        c = ctrl()
        t = down_col20(c, 9)
        self.assertEqual(c.state.snake[0], (20, 9))
        self.assertTrue(c.timing.phase_known)
        return c, freeze(c, t, n=18)            # 0.72 s: the virtual head passes (20,12)

    def test_no_key_while_frozen(self):
        c, (sent, reasons) = self.run_case()
        self.assertEqual(sent, [], reasons)
        self.assertTrue(all(r.startswith("Display frozen") for r in reasons), reasons)
        self.assertEqual(getattr(c, "flow_v193_frozen_holds", 0), len(reasons))
        self.assertEqual(getattr(c, "flow_v193_escapes", 0), 0)
        self.assertEqual(c.state.snake[0], (20, 9))         # the frozen decision is made on the real head

    def test_switch_off_sends_the_dead_reckoned_wall_turn(self):
        switch(self, Controller, "FREEZE_NO_DEADRECKON_V193", False)
        c, (sent, reasons) = self.run_case()
        self.assertTrue(sent, reasons)
        self.assertEqual(sent[0][1], D.LEFT)                # the v19.2 key from the virtual head


class EscapeFromTheRealHead(unittest.TestCase):
    """The one key allowed while frozen: straight on from the last REAL head is fatal (the server holds the snake
    there until a key arrives). It is planned from that head (no cells ahead) and goes out at once."""

    def test_wall_ahead_of_the_real_head(self):
        c = ctrl()
        t = down_col20(c, 13)                               # (20,14) is off the board
        # the planner sent its 'l' for (20,13) on a real frame already: drop it (the key never reached the server)
        c.timing.clear_pending()
        c._v19_key = c._v19_commit = None
        sent, reasons = freeze(c, t, n=5)
        self.assertEqual(len(sent), 1, reasons)
        now, d, why, post_at = sent[0]
        self.assertEqual(d, D.LEFT)
        self.assertIn("Escape from the last real head", why)
        self.assertIsNone(post_at)                          # no timed post: the phase means nothing while frozen
        self.assertEqual(now, round(t + 0.04, 3))           # on the first frozen frame
        self.assertEqual(c._v19_key, ("l", (20, 13)))      # planned for the real head, not a virtual one
        self.assertEqual(c.flow_v193_escapes, 1)
        self.assertTrue(all("waiting for the key in flight" in r for r in reasons[1:]), reasons)

    def test_bar_ahead_of_the_real_head(self):
        c = ctrl()
        bar = ((20, 11),)
        t = down_col20(c, 10, obst=bar)
        c.timing.clear_pending()
        c._v19_key = c._v19_commit = None
        sent, reasons = freeze(c, t, n=3, obst=bar)
        self.assertEqual([s[1] for s in sent], [D.LEFT], reasons)
        self.assertEqual(c._v19_key, ("l", (20, 10)))

    def test_key_in_flight_is_waited_for(self):
        c = ctrl()
        t = down_col20(c, 13)
        self.assertTrue(c.timing.pending)                   # the 'l' for (20,13) went out on the real frame
        sent, reasons = freeze(c, t, n=5)
        self.assertEqual(sent, [])
        self.assertTrue(all("waiting for the key in flight" in r for r in reasons), reasons)


class PhaseUnknown(unittest.TestCase):
    """A freeze right after another one (the phase not re-anchored yet): v19.2 fell through to normal processing of
    the frozen frame (its keys timed from the latency horizon); v19.3 keeps it on the frozen path."""

    def test_no_fall_through(self):
        c = ctrl()
        t = down_col20(c, 9)
        c.timing._arrival = None
        self.assertFalse(c.timing.phase_known)
        sent, reasons = freeze(c, t, n=6)
        self.assertEqual(sent, [])
        self.assertTrue(all(r.startswith("Display frozen") for r in reasons), reasons)


class ResyncOnTheFirstMovingFrame(unittest.TestCase):
    """The game paused: the first moving frame shows the head one cell on. The controller plans from that real frame
    (the old phase dropped, FLOW_JUMP_V18A) and resumes; the wall turn then goes out for the real cell."""

    def test_resume(self):
        c = ctrl()
        t = down_col20(c, 9)
        sent, _ = freeze(c, t, n=15)
        self.assertEqual(sent, [])
        now = t + 0.04 * 15 + 0.04
        dec = feed(c, gs([(20, 10), (20, 9), (20, 8)]), now)
        self.assertFalse(dec.reason.startswith("Display frozen"), dec.reason)
        self.assertEqual(c._v193_real[0].snake[0], (20, 10))
        self.assertEqual(getattr(c, "flow_freeze_reanchors", 0), 1)
        self.assertFalse(getattr(c, "_flow_was_frozen", False))
        # run on from the real frames: the 'l' goes out for the wall cell (20,13), from real frames only
        keys = []
        for k, y in enumerate((10, 11, 12, 13)):
            st = gs([(20, y), (20, y - 1), (20, y - 2)])
            for j in range(4):
                tt = now + k * TICK + j * 0.035
                dec = feed(c, st, tt, pg=-0.4 + 0.2 * j)
                if key_of(dec) is not None:
                    keys.append((key_of(dec), c._flow_send_cell, dec.reason))
                    c.command_sent(key_of(dec), now=tt + 0.03)
            if keys:
                break
        self.assertTrue(keys)
        self.assertEqual(keys[0][0], D.LEFT)
        self.assertEqual(keys[0][1], (20, 13))
        self.assertFalse(keys[0][2].startswith("Display frozen"))


class BoardLossAfterAFreeze(unittest.TestCase):
    """A board loss with no real frame since the freeze is not dead-reckoned (_flow_blind skipped); V192_FREEZE_HOLD
    holds it with no key. After a real frame the blind path is used again."""

    def mk(self):
        c = ctrl()
        calls = []
        real = c._flow_blind

        def spy(obs, now):
            calls.append(now)
            return real(obs, now)
        c._flow_blind = spy
        return c, calls

    def lost(self, c, t, reason="snake_ambiguous"):
        from arena_bot.vision import Observation
        return c._process_observation(Observation(None, reason, None), t)

    def test_no_blind_right_after_a_freeze(self):
        c, calls = self.mk()
        t = down_col20(c, 9)
        freeze(c, t, n=10)
        d = self.lost(c, t + 0.45)
        self.assertEqual(calls, [])
        self.assertIsNone(key_of(d))
        self.assertFalse(d.stop)
        self.assertIn("display freeze", d.reason)

    def test_blind_again_after_a_real_frame(self):
        c, calls = self.mk()
        t = down_col20(c, 9)
        freeze(c, t, n=10)
        feed(c, gs([(20, 10), (20, 9), (20, 8)]), t + 0.45)
        self.lost(c, t + 0.5)
        self.assertEqual(len(calls), 1)

    def test_switch_off_keeps_the_blind_path(self):
        switch(self, Controller, "FREEZE_NO_DEADRECKON_V193", False)
        c, calls = self.mk()
        t = down_col20(c, 9)
        freeze(c, t, n=10)
        self.lost(c, t + 0.45)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
