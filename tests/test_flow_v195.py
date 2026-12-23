"""Snake v19.5:
- FREEZE_ESCAPE_V195: while the display is frozen the server head is dead-reckoned from the pre-freeze tick phase (the
  game ran on in 171 of 192 freezes); only when it meets a wall, bar or body by the server's next move is ONE escape
  sent, posted into the server's hold at that cell. The key in flight counts as landed at its planned cell. Route turns
  stay forbidden while frozen; after the resume the escape is the key in flight (no second escape).
Controller tests on synthetic states: no Qt, no screen or keyboard I/O."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo, flow_simple as fs  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.model import Direction as D, GameState, Plan  # noqa: E402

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


def col(x, y, food=FOOD, obst=(), frozen=False, frozen_s=0.0):
    return gs([(x, y - i) for i in range(3)], food=food, obst=obst, frozen=frozen, frozen_s=frozen_s)


def down(c, x, y0, y1, t=10.0, food=FOOD, obst=()):
    """Real frames down column x from (x,y0) to (x,y1), one cell per TICK (3 frames a cell). Returns the last time."""
    for y in range(y0, y1 + 1):
        for j in range(3):
            dec = feed(c, col(x, y, food, obst), t + j * 0.04, pg=-0.4 + 0.25 * j)
            if key_of(dec) is not None:
                c.command_sent(key_of(dec), now=t + j * 0.04 + 0.03)
        last = t + 0.08
        t += TICK
    return last


def frozen(c, t0, n, st_of, dt=0.04):
    """n frozen frames of the state st_of(frozen_s); keys sent are recorded (at their post_at) and acknowledged as sent."""
    out = []
    for k in range(1, n + 1):
        now = t0 + dt * k
        dec = feed(c, st_of(dt * k), now)
        kd = key_of(dec)
        if kd is not None:
            at = max(now + 0.005, getattr(dec, "post_at", None) or 0.0)
            c.command_sent(kd, now=at)
        out.append((now, kd, dec.reason or "", getattr(dec, "post_at", None)))
    return t0 + dt * n, out


def wall_case(c, n=25, food=FOOD):
    """Down column 20 to (20,10), then the display freezes for n frames (40 ms): the run-on head reaches (20,13)."""
    t = down(c, 20, 4, 10, food=food)
    return frozen(c, t, n, lambda fs_: col(20, 10, food, frozen=True, frozen_s=fs_))


class Tag(unittest.TestCase):
    def test_tag(self):
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5)

    def test_defaults(self):
        self.assertTrue(Controller.FREEZE_ESCAPE_V195)
        self.assertEqual(Controller.V195_HOLD_AIM_S, 0.12)
        self.assertTrue(Controller.FREEZE_NO_DEADRECKON_V193)
        self.assertTrue(Controller.POSTFREEZE_RESYNC_V194)


class WallEscapeInTheFreeze(unittest.TestCase):
    """The game ran on: the server head meets the bottom wall at (20,13) during the freeze. One 'l', planned at (20,13),
    posted V195_HOLD_AIM_S into the server's hold there, sent on a frozen frame; no second key."""

    def test_one_escape_into_the_hold(self):
        c = ctrl()
        t, out = wall_case(c)
        sent = [o for o in out if o[1] is not None]
        self.assertEqual(len(sent), 1, [o[2] for o in out])
        now, kd, why, post = sent[0]
        self.assertEqual(kd, D.LEFT)
        self.assertIn("In-freeze escape at (20, 13) into the server hold (v19.5", why)
        self.assertEqual(c._flow_send_cell, (20, 13))
        g = c._v195_ep["grid"]
        lead = c._v195_lead()
        self.assertAlmostEqual(post, g[4] + Controller.V195_HOLD_AIM_S - lead, places=6)   # move 4 = into the wall
        self.assertGreaterEqual(post, now)
        self.assertLess(post - now, 1.3 * c.timing.frame_ms / 1000.0 + 1e-9)            # the last frame before it
        after = [o for o in out if o[0] > now]
        self.assertTrue(after and all("no second key" in o[2] for o in after), [o[2] for o in after])
        self.assertEqual(c.flow_v195_escapes, 1)
        self.assertEqual(c.timing.pending_direction, D.LEFT)

    def test_waits_for_the_hold_before(self):
        c = ctrl()
        t, out = wall_case(c)
        timed = [o for o in out if "timed into the server hold (v19.5" in o[2]]
        self.assertTrue(timed)
        first_key = min(o[0] for o in out if o[1] is not None)
        self.assertTrue(all(o[0] < first_key for o in timed))

    def test_switch_off_is_v193(self):
        switch(self, Controller, "FREEZE_ESCAPE_V195", False)
        c = ctrl()
        t, out = wall_case(c)
        self.assertTrue(all(o[1] is None for o in out), [o[2] for o in out])
        self.assertFalse(any("v19.5" in o[2] for o in out))


class OpenTurnStaysForbidden(unittest.TestCase):
    """v19.3's fix: a route turn in open space (food at (14,8): 'l' at (20,8)) is not sent from the run-on head."""

    def test_no_route_key_while_frozen(self):
        c = ctrl()
        food = ((14, 8),)
        t = down(c, 20, 3, 5, food=food)
        t, out = frozen(c, t, 12, lambda fs_: col(20, 5, food, frozen=True, frozen_s=fs_))
        self.assertTrue(all(o[1] is None for o in out), [o[2] for o in out])
        self.assertTrue(any("No key while frozen: the run-on head meets no fatal cell yet (v19.5)" in o[2]
                            for o in out), [o[2] for o in out])


class KeyInFlightCountsAsLanded(unittest.TestCase):
    """Heading right along row 2, 'u' in flight for (15,2). Frozen: the run-on head turns up at (15,2) and meets the top
    wall at (15,0): the escape is planned at (15,0), and it replaces the key in flight as the tracked key."""

    def test_escape_after_the_inflight_turn(self):
        c = ctrl()
        food = ((19, 2),)
        t = 10.0
        for x in range(9, 14):
            for j in range(3):
                st = gs([(x - i, 2) for i in range(3)], heading=D.RIGHT, food=food)
                dec = feed(c, st, t + j * 0.04, pg=-0.4 + 0.25 * j)
                self.assertIsNone(key_of(dec), dec.reason)
            t += TICK
        st = gs([(13 - i, 2) for i in range(3)], heading=D.RIGHT, food=food)
        c.state = st
        c._flow_planned = (15, 2)
        c.command_sent(D.UP, now=t - 0.06)
        c._v19_key = ("u", (15, 2))
        self.assertTrue(c.timing.pending)
        t, out = frozen(c, t - 0.07, 25,
                        lambda fs_: gs([(13 - i, 2) for i in range(3)], heading=D.RIGHT, food=food, frozen=True,
                                       frozen_s=fs_))
        sent = [o for o in out if o[1] is not None]
        self.assertEqual(len(sent), 1, [o[2] for o in out])
        self.assertIn(sent[0][1], (D.LEFT, D.RIGHT))
        self.assertIn("In-freeze escape at (15, 0)", sent[0][2])
        self.assertEqual(c._v195_ep["inflight"][:2], ("u", (15, 2)))
        self.assertEqual(c.flow_v195_inflight_landed, 1)
        self.assertEqual(c.timing.pending_direction, sent[0][1])

    def test_unknown_planned_cell_waits(self):
        c = ctrl()
        t = down(c, 20, 4, 8)
        c.state = col(20, 8)
        c.timing.command_sent(D.LEFT, c.state, t + 0.01)
        c.timing._planned = None
        c._v19_key = None
        t, out = frozen(c, t, 5, lambda fs_: col(20, 8, frozen=True, frozen_s=fs_))
        self.assertTrue(all("waiting for the key in flight" in o[2] for o in out), [o[2] for o in out])


class EscapeSide(unittest.TestCase):
    """The side must be free from the first cell past the key in flight (paused) to the run-on cell."""

    def test_swaps_to_the_side_free_if_paused(self):
        c = ctrl()
        body = ((10, 7), (10, 6), (10, 5))
        board = fs.Board(21, 14, {(9, 8)})                   # 'l' at (10,8) (walk 1) is the bar
        plan, why = c._v195_escape_dir(Plan(D.LEFT, (), "x"), "l", board, body, 0, "d", "d", 2, None, {}, 3, "d")
        self.assertEqual(plan.direction, D.RIGHT)
        self.assertIn("other side", why)

    def test_keeps_the_planner_side_when_free_everywhere(self):
        c = ctrl()
        body = ((10, 7), (10, 6), (10, 5))
        plan, why = c._v195_escape_dir(Plan(D.LEFT, (), "x"), "l", fs.Board(21, 14, set()), body, 0, "d", "d", 2,
                                       None, {}, 3, "d")
        self.assertEqual(plan.direction, D.LEFT)
        self.assertEqual(why, "safe if paused or ran on")

    def test_falls_back_to_the_ranon_side(self):
        c = ctrl()
        body = ((10, 7), (10, 6), (10, 5))
        board = fs.Board(21, 14, {(9, 8), (11, 9)})           # each side blocked at some earlier cell
        plan, why = c._v195_escape_dir(Plan(D.LEFT, (), "x"), "l", board, body, 0, "d", "d", 2, None, {}, 3, "d")
        self.assertEqual(plan.direction, D.LEFT)
        self.assertEqual(why, "safe if it ran on only")

    def test_paused_cells_start_past_the_inflight_turn(self):
        # heading r at (5,3), 'd' in flight at (6,3): walks 0-1 head r, so 'r' is only checked from walk 2 on
        c = ctrl()
        body = ((5, 3), (4, 3), (3, 3))
        board = fs.Board(21, 14, {(6, 2)})
        cm = ("d", (6, 3), 0.0)
        plan, why = c._v195_escape_dir(Plan(D.RIGHT, (), "x"), "r", board, body, 0, "r", "r", 2, cm, {}, 4, "d")
        self.assertEqual(plan.direction, D.RIGHT)
        self.assertEqual(why, "safe if paused or ran on")


class ResumeGuard(unittest.TestCase):
    """After the resume the in-freeze escape is the key in flight: no second (v19.4) escape until it shows."""

    def test_no_double_escape(self):
        c = ctrl()
        t, out = wall_case(c)
        self.assertEqual(c.flow_v195_escapes, 1)
        decs = []
        for y in (11, 12):                                   # catch-up frames, the escape not on screen yet
            t += 0.03
            decs.append(feed(c, col(20, y), t, pg=-0.3))
        self.assertTrue(all(key_of(d) is None for d in decs), [d.reason for d in decs])
        self.assertIsNotNone(c._v195_guard)
        c.timing.clear_pending()                             # its acknowledgement timed out
        t += 0.03
        dec = feed(c, col(20, 13), t, pg=-0.3)
        self.assertIsNone(key_of(dec), dec.reason)
        self.assertIn("In-freeze escape (v19.5) not on screen yet", dec.reason)

    def test_guard_ends_when_the_turn_shows(self):
        c = ctrl()
        t, out = wall_case(c)
        t += 0.03
        feed(c, col(20, 12), t, pg=-0.3)
        c.timing.clear_pending()
        t += 0.03
        feed(c, gs([(19, 13), (20, 13), (20, 12)], heading=D.LEFT), t, pg=-0.3)
        self.assertIsNone(c._v195_guard)

    def test_guard_times_out(self):
        c = ctrl()
        c._v195_guard = {"esc": ("l", (20, 13), 1.0), "until": 2.0, "ack": 0}
        self.assertTrue(c._v195_guarded(((20, 11), (20, 10)), 1.5))
        self.assertFalse(c._v195_guarded(((20, 11), (20, 10)), 2.01))
        self.assertIsNone(c._v195_guard)


class Grid(unittest.TestCase):
    def test_boost_revert_in_the_freeze(self):
        c = ctrl()
        g = c._v195_grid({"a": 0.0, "T": 0.1, "rv": (0.25, 1.43), "Ts": 0.15, "grid": None})
        self.assertEqual([round(x, 3) for x in g[:6]], [0.0, 0.1, 0.2, 0.3, 0.45, 0.6])

    def test_episode_reads_the_boost(self):
        c = ctrl()
        down(c, 20, 4, 8)
        c.timing._speed_revert = (11.0, 1.43)
        ep = c._v195_episode(10.9)
        self.assertEqual(ep["rv"], (11.0, 1.43))
        self.assertIsNotNone(ep["Ts"])
        self.assertIsNotNone(ep["a"])

    def test_reach(self):
        c = ctrl()
        ep = {"a": 0.0, "T": 0.15, "rv": None, "Ts": None, "grid": None}
        lead = c._v195_lead()
        # moves done by now + lead, plus one
        self.assertEqual(c._v195_reach(0.46 - lead, ep), 4)
        self.assertEqual(c._v195_reach(0.0, ep), 1)

    def test_no_phase_falls_back_to_v193(self):
        c = ctrl()
        t = down(c, 20, 4, 8)
        c.timing._arrival = c.timing._prev_arrival = None
        t, out = frozen(c, t, 5, lambda fs_: col(20, 8, frozen=True, frozen_s=fs_))
        self.assertIsNone(c._v195_ep["a"])
        self.assertTrue(all(o[1] is None and "v19.5" not in o[2] for o in out), [o[2] for o in out])
        self.assertEqual(c.flow_v193_frozen_holds, 5)                 # v19.3's frozen path decided each frame


if __name__ == "__main__":
    unittest.main()
