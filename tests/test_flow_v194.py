"""Snake v19.4:
- POSTFREEZE_RESYNC_V194: after a display freeze the game usually ran on and the display fast-forwards the backlog.
  Until a steady move re-anchors the tick phase: no route key; a fatal cell within the backlog reach is escaped at once.
- L5_LIGHTNING_V194 (user rule 2026-12-14): the lightning is a target in level 5 too; the boosted tick applies there.
Controller tests on synthetic states: no Qt, no screen or keyboard I/O."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.dont_write_bytecode = True

from arena_bot import appinfo, flow_items as fi, flow_simple as fs  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_timing import FlowTiming  # noqa: E402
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


def col(x, y, food=FOOD, obst=()):
    return gs([(x, y - i) for i in range(3)], food=food, obst=obst)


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


def frozen(c, t0, n, x, y, food=FOOD, obst=()):
    out = []
    for k in range(1, n + 1):
        dec = feed(c, gs([(x, y - i) for i in range(3)], food=food, obst=obst, frozen=True, frozen_s=0.04 * k),
                   t0 + 0.04 * k)
        out.append(dec)
    return t0 + 0.04 * n


class Tag(unittest.TestCase):
    def test_tag(self):
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5, v19.4)

    def test_defaults(self):
        self.assertTrue(Controller.POSTFREEZE_RESYNC_V194)
        self.assertFalse(Controller.V194_RANON_GATE)
        self.assertTrue(fs.L5_LIGHTNING_V194)
        self.assertTrue(Controller.FREEZE_NO_DEADRECKON_V193)   # v19.3's frozen-frame rule stays


class CatchUpHold(unittest.TestCase):
    """The game ran on through a 0.6 s freeze at (20,3); the display then fast-forwards (cells 30 ms apart). No route
    key goes out on the catch-up frames, the tick anchor stays void, and the first steady move ends the settle."""

    def run_case(self, food=((10, 13),)):
        c = ctrl()
        t = down(c, 20, 0, 3, food=food)
        self.assertTrue(c.timing.phase_known)
        t = frozen(c, t, 15, 20, 3, food=food)
        decs = []
        for k, y in enumerate((4, 5, 6)):                    # catch-up: 30 ms apart
            t += 0.03
            decs.append(feed(c, col(20, y, food), t, pg=-0.3))
        return c, t, decs

    def test_settle_starts_and_voids_the_anchor(self):
        c, t, decs = self.run_case()
        self.assertIsNotNone(c._v194)
        self.assertEqual(c.flow_v194_settles, 1)
        self.assertFalse(c.timing.phase_known)               # catch-up arrivals give no phase
        self.assertTrue(all(key_of(d) is None for d in decs), [d.reason for d in decs])

    def test_steady_move_ends_the_settle(self):
        c, t, _ = self.run_case()
        t += TICK
        feed(c, col(20, 7), t, pg=-0.3)
        self.assertIsNone(c._v194)
        self.assertEqual(c.flow_v194_steady, 1)
        self.assertTrue(c.timing.phase_known)                # anchored on the fresh steady move

    def test_route_turn_held_during_catch_up(self):
        # food at (15,6): the route turns 'l' at (20,6), the third catch-up cell: no key on the catch-up frames
        c, t, decs = self.run_case(food=((14, 6),))
        held = [d.reason for d in decs if "Post-freeze catch-up" in (d.reason or "")]
        self.assertTrue(all(key_of(d) is None for d in decs), [d.reason for d in decs])
        self.assertTrue(held, [d.reason for d in decs])
        self.assertGreater(c.flow_v194_holds, 0)

    def test_switch_off(self):
        switch(self, Controller, "POSTFREEZE_RESYNC_V194", False)
        c, t, decs = self.run_case()
        self.assertIsNone(getattr(c, "_v194", None))
        self.assertFalse(any("v19.4" in (d.reason or "") for d in decs))


class EscapeInsideTheReach(unittest.TestCase):
    """Freeze at (20,8) for 0.6 s (the game ran on ~4 cells). On the first moving frames the drawn head is at (20,9)-(20,10)
    but the server's may be at the wall row: the wall turn goes out at once, untimed, planned at the last free cell."""

    def test_escape(self):
        c = ctrl()
        t = down(c, 20, 4, 8)
        t = frozen(c, t, 15, 20, 8)
        sent = []
        for y in (9, 10):
            t += 0.03
            dec = feed(c, col(20, y), t, pg=-0.3)
            if key_of(dec) is not None:
                sent.append((key_of(dec), dec.reason, getattr(dec, "post_at", None), c._flow_send_cell))
                break
        self.assertTrue(sent)
        d, why, post_at, cell = sent[0]
        self.assertEqual(d, D.LEFT)
        self.assertIn("Post-freeze escape (v19.4)", why)
        self.assertIsNone(post_at)
        self.assertEqual(cell, (20, 13))
        self.assertEqual(c.flow_v194_escapes, 1)

    def test_backlog_estimate(self):
        c = ctrl()
        c._v194 = {'t0': 1.0, 'a': 0.0, 'T': 0.15, 'head': (0, 0), 'cells': 1, 'k': 1, 'last': 1.0, 'fz': 0.6,
                   'ranon': True}
        # floor(0.75 / 0.15 - 0.75) - 1 = 4 - 1
        self.assertEqual(c._v194_backlog(0.75), 3)
        c._v194['a'] = None                                  # no pre-freeze phase: the freeze length in ticks
        self.assertEqual(c._v194_backlog(0.75), 3)
        switch(self, Controller, "V194_RANON_GATE", True)
        c._v194['ranon'] = False
        self.assertEqual(c._v194_backlog(0.75), 0)

    def test_settle_times_out(self):
        c = ctrl()
        c._v194 = {'t0': 1.0, 'a': 0.0, 'T': 0.15, 'head': (0, 0), 'cells': 0, 'k': 0, 'last': None, 'fz': 0.6,
                   'ranon': False}
        self.assertIsNone(c._v194_reach(1.0 + Controller.V194_SETTLE_MAX_S + 0.01, 1))
        self.assertIsNone(c._v194)


class EscapeSide(unittest.TestCase):
    """If the game paused the escape lands cells early: the planned side must be free there too, else the other side."""

    def test_swaps_to_the_side_free_everywhere(self):
        c = ctrl()
        board = fs.Board(21, 14, {(9, 10)})
        body = ((10, 9), (10, 8), (10, 7))
        plan = NS(direction=D.LEFT, path=(), reason="r")
        from arena_bot.model import Plan
        out = c._v194_escape_dir(Plan(D.LEFT, (), "x"), "l", board, body, 0, "d", "d", 2, None, {}, 1, 3)
        self.assertEqual(out.direction, D.RIGHT)             # 'l' at (10,10) is the bar (9,10)
        out = c._v194_escape_dir(Plan(D.LEFT, (), "x"), "l", fs.Board(21, 14, set()), body, 0, "d", "d", 2, None,
                                 {}, 1, 3)
        self.assertEqual(out.direction, D.LEFT)


class L5Lightning(unittest.TestCase):
    def test_level5_lightning_is_a_target(self):
        p = fs.plan(21, 14, [(2, 2), (1, 2)], "r", food=[(8, 2)], items={(5, 9): "speed"}, level=5)
        self.assertEqual(p.targets[0], (5, 9))

    def test_level5_lightning_on_the_way_is_eaten(self):
        p = fs.plan(21, 14, [(2, 2), (1, 2)], "r", food=[(8, 2)], items={(5, 2): "speed"}, level=5)
        self.assertIn((5, 2), p.path)

    def test_switch_off_keeps_the_old_rule(self):
        switch(self, fs, "L5_LIGHTNING_V194", False)
        p = fs.plan(21, 14, [(2, 2), (1, 2)], "r", food=[(8, 2)], items={(5, 2): "speed"}, level=5)
        self.assertNotIn((5, 2), p.path)

    def test_level5_boosted_tick(self):
        t = FlowTiming(use_store=False)
        t.set_board(21, 14, 5, now=0.0)
        t._level_seen = True
        factor, dur = fi.speed_effect()
        self.assertAlmostEqual(factor, 1.43)
        self.assertAlmostEqual(dur, 5.05 if fi.SPEED_END_V196 else 4.75)    # v19.6: 5.05 s fallback (was 4.75)
        self.assertAlmostEqual(t._tick_band_centre(), 150.0, places=1)
        t._tick = 150.0
        t.expect_speed(factor, 1.0, dur)
        self.assertAlmostEqual(t._tick_band_centre(), 150.0 / 1.43, places=1)   # ~104.9 ms
        self.assertAlmostEqual(t.tick_ms, 150.0 / 1.43, delta=6.0)
        t._effects_tick(1.0 + dur + 0.01)                    # the revert at 4.75 s
        self.assertIsNone(t._speed_revert)
        self.assertAlmostEqual(t._tick_band_centre(), 150.0, places=1)


if __name__ == "__main__":
    unittest.main()
