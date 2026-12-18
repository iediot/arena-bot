"""Snake v17: the decision core (arena_bot.flow_core) inside the controller (Controller.FLOW_CORE_V17)."""
from __future__ import annotations

import os
import sys
import unittest
import os as _os, sys as _sys  # noqa: E401
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from v18_pin import v18_strategy  # noqa: E402  (v19)
from dataclasses import replace
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot.controller import Controller  # noqa: E402
from arena_bot.model import Direction as D, GameState, Plan  # noqa: E402
from arena_bot.planner import advance  # noqa: E402
from flow_game_model import FlowGameModel, run_round  # noqa: E402
import test_flow_v14 as T14  # noqa: E402


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
    c.timing.store = None
    return c


def gs(snake, food=(), obst=(), heading=D.RIGHT):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(obst), heading)


class CoreInController(unittest.TestCase):
    def test_core_is_the_planner_by_default(self):
        self.assertTrue(Controller.FLOW_CORE_V17)
        c = ctrl()
        self.assertIsNotNone(c._flow_core())
        plan = c._choose_flow(gs([(10, 7), (9, 7), (8, 7)], [(15, 3)]))
        self.assertIsNotNone(plan.direction)
        self.assertNotEqual(plan.direction, D.LEFT)
        self.assertGreater(c._flow_core().stats["calls"], 0)
        self.assertEqual(plan.path[-1], (15, 3))
        self.assertIsNotNone(c.flow_core_dec)

    def test_core_exception_falls_back_to_the_v1_planner(self):
        c = ctrl()

        def boom(*a, **k):
            raise RuntimeError("x")
        c._flow_core().decide = boom
        plan = c._choose_flow(gs([(10, 7), (9, 7), (8, 7)], [(15, 3)]))
        self.assertIsNotNone(plan.direction)
        self.assertEqual(c.flow_core_errors, 1)

    def test_switch_off_restores_v16(self):
        Controller.FLOW_CORE_V17 = False
        try:
            c = ctrl()
            self.assertIsNone(c._flow_core())
            c._choose_flow(gs([(10, 7), (9, 7), (8, 7)], [(15, 3)]))
            self.assertGreater(c.flow_planner.stats["calls"], 0)
        finally:
            Controller.FLOW_CORE_V17 = True

    def test_plug_in_point(self):
        from arena_bot.flow_core import FlowCore
        made = []

        def factory(params):
            made.append(params)
            return FlowCore(params)
        Controller.FLOW_CORE_PARAMS, Controller.FLOW_CORE_FACTORY = {"lam": 0.9}, factory
        try:
            c = ctrl()
        finally:
            Controller.FLOW_CORE_PARAMS = Controller.FLOW_CORE_FACTORY = None
        self.assertEqual(len(made), 1)
        self.assertEqual(c._flow_core().p.lam, 0.9)

    def test_no_second_turn_choice_in_the_controller(self):
        c = ctrl()
        st = gs([(10, 7), (9, 7), (8, 7)], [(15, 3)])
        self.assertEqual(c._flow_defer(st, D.RIGHT, D.UP, 1.0), "")
        plan = Plan(D.UP, ((10, 6),), "x")
        why, p2 = c._flow_key_gate(st, st, D.RIGHT, plan, {})
        self.assertEqual((why, p2), ("", plan))

    def test_target_first_hold_still_applies(self):
        c = ctrl()
        items = {(12, 12): "triple"}
        body = [(12, 13), (11, 13), (10, 13)]
        st = gs(body, [(6, 0), (12, 12)], (), D.UP)
        r = advance(st, D.UP, growth=1)
        fc = replace(st, snake=r[0])                    # the key would land on the triple itself
        why, _p = c._flow_key_gate(st, fc, D.UP, Plan(D.LEFT, (), "food"), items)
        self.assertIn("not eaten yet", why)


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class EarlyGuard(unittest.TestCase):
    """Closed-loop replay of live 112034 (311-341 s): a fresh controller (no tick phase) sent the core's "down" from
    (4,8) heading right; the key landed on the current cell, into the body at (4,9). While the phase is not known a
    turn whose early landing is fatal waits while straight is safe (Controller.FLOW_CORE_EARLY_GUARD)."""
    BODY = [(4, 8), (3, 8), (2, 8), (2, 9), (3, 9), (4, 9), (4, 10), (3, 10), (2, 10)]

    def gate(self, c):
        st = gs(self.BODY, [(2, 11)], (), D.RIGHT)
        return c._flow_key_gate(st, st, D.RIGHT, Plan(D.DOWN, ((5, 9), (2, 11)), "food"), {})

    def test_fresh_controller_goes_straight(self):
        c = ctrl()
        self.assertTrue(c._flow_seeded())
        why, plan = self.gate(c)
        self.assertIn("tick phase not known", why)
        self.assertEqual(plan.direction, D.DOWN)            # never swapped for another turn
        self.assertEqual(c.flow_core_early_holds, 1)

    def test_known_phase_sends_the_core_key(self):
        c = ctrl()
        c._flow_seeded = lambda: False
        c._flow_timing_suspect = lambda now: False
        self.assertEqual(self.gate(c)[0], "")

    def test_straight_unsafe_sends_the_core_key(self):
        c = ctrl()
        body = [(20, 8), (19, 8), (18, 8), (18, 9), (19, 9), (20, 9), (20, 10)]
        st = GameState(21, 14, tuple(body), frozenset([(2, 11)]), frozenset([(0, 8)]), D.RIGHT)
        # straight wraps to (0,8), a bar: going straight is fatal, so the core's key is not held
        why, _p = c._flow_key_gate(st, st, D.RIGHT, Plan(D.UP, ((20, 7),), "food"), {})
        self.assertEqual(why, "")

    def test_held_at_one_landing_cell_only(self):
        c = ctrl()
        self.assertIn("tick phase", self.gate(c)[0])
        self.assertIn("tick phase", self.gate(c)[0])        # same landing cell (head not moved): still held
        body = [(5, 8)] + self.BODY[:-1]                     # one cell on, same target: the core's key goes
        st = gs(body, [(2, 11)], (), D.RIGHT)
        c._flow_core_early_unsafe = lambda *a: True
        why, _p = c._flow_key_gate(st, st, D.RIGHT, Plan(D.DOWN, ((6, 9), (2, 11)), "food"), {})
        self.assertEqual(why, "")

    def test_switch_off(self):
        Controller.FLOW_CORE_EARLY_GUARD = False
        try:
            self.assertEqual(self.gate(ctrl())[0], "")
        finally:
            Controller.FLOW_CORE_EARLY_GUARD = True

    def test_closed_loop_snapshot_survives(self):
        # the replayed snapshot itself, in the flow game model: no death on the first ticks
        g = FlowGameModel(seed=2013, tick_ms=156.0, tail_solid=True, barriers=(), start=self.BODY[0])
        from flow_game_model import ModelTracker
        from arena_bot.dispatch import should_send
        g.body = list(self.BODY)
        g.dir = g.server_next = g.last_conf_dir = D.RIGHT
        g.snapshots = [(0.0, tuple(g.body), g.dir)]
        g.food = (2, 11)
        c = Controller(None, kind="flow", tracker=ModelTracker(g), input_delay_ms=0)
        c.timing.store = None
        t = 0.05
        while t < 1.5 and not g.dead:
            g.advance(t)
            if g.dead:
                break
            dec = c.process(None, now=t)
            if not dec.stop and should_send(c, dec):
                g.press(t + 0.003, dec.plan.direction, 0.07)
                c.command_sent(dec.plan.direction, now=t + 0.003)
            t += 0.06
        self.assertFalse(g.dead)


class LiveStates(unittest.TestCase):
    """Recorded death states: the core picks the move that survives three keys with any landing one cell late."""

    def test_enclosure_104212(self):
        self.assertEqual(T14.live(**T14.RunwayFragileTests.ENCL_104212).direction, D.DOWN)

    def test_enclosure_104820(self):
        self.assertEqual(T14.live(**T14.RunwayFragileTests.ENCL_104820).direction, D.LEFT)

    def test_trap_105536(self):
        # the live death went up into (6,9), a dead end walled by the body; left (v14's fix) and down both survive
        self.assertIn(T14.live(**T14.FragileRefuseTests.TRAP_105536).direction, (D.LEFT, D.DOWN))

    def test_125200_food_under_the_wall_is_eaten(self):
        # live v16 125200: the food (13,1) between the top wall and a bar; v16 circled ~900 frames. With the tick
        # phase known (live: 118 s into the round) 14 moves; with it unknown the early-landing guard holds the wall
        # turn at one landing cell only (FLOW_CORE_EARLY_GUARD): the same 14 moves, no circling.
        for known, limit in ((True, 14), (False, 14)):
            with self.subTest(phase_known=known):
                self._eat_125200(known, limit)

    def _eat_125200(self, known, limit):
        bar = [(12, 1), (12, 2), (12, 3)]
        c = ctrl()
        if known:
            c._flow_seeded = lambda: False
            c._flow_timing_suspect = lambda now: False
        st = gs([(11, 1), (11, 2), (10, 2)], [(13, 1)], bar, D.UP)
        for step in range(40):
            r = advance(st, st.direction, growth=1)
            self.assertIsNotNone(r)
            fc = replace(st, snake=r[0], food=st.food - {r[0][0]} if r[2] else st.food)
            if r[2]:
                break
            plan = c._choose_flow(fc)
            d = plan.direction
            if d is not None and d != fc.direction:
                why, p2 = c._flow_key_gate(st, fc, fc.direction, plan, {})
                d = fc.direction if why else p2.direction
            st = replace(fc, direction=d or fc.direction)
        self.assertTrue(r[2])
        self.assertLessEqual(step + 1, limit)


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class ClosedLoop(unittest.TestCase):
    def mk(self, tracker):
        c = Controller(None, kind="flow", tracker=tracker, input_delay_ms=0)
        c.timing.store = None
        self.ctls.append(c)
        return c

    def test_rounds_run_and_chain_the_core_pairs(self):
        self.ctls = []
        eaten = 0
        for s in range(3):
            r = run_round(self.mk, FlowGameModel(seed=s), seconds=30)
            eaten += r["eaten"]
        self.assertGreater(eaten, 15)
        self.assertEqual(sum(getattr(c, "flow_core_errors", 0) for c in self.ctls), 0)
        self.assertGreater(sum(getattr(c, "flow_core_chains", 0) for c in self.ctls), 0)

    def test_no_chained_key_while_the_timing_is_unreliable(self):
        self.ctls = []
        orig = None
        from arena_bot.flow_timing import FlowTiming
        orig = FlowTiming.unreliable
        FlowTiming.unreliable = lambda self, now=None: True       # a stall that never ends
        try:
            for s in range(2):
                run_round(self.mk, FlowGameModel(seed=s), seconds=20)
        finally:
            FlowTiming.unreliable = orig
        self.assertEqual(sum(getattr(c, "flow_core_chains", 0) for c in self.ctls), 0)


class TurnSeen(unittest.TestCase):
    """Turn perception lag (grid check, section 6): the turn is reported once the head sprite leaves its cell's line."""

    def test_offset_rule(self):
        from arena_bot import iqos_flow as F
        self.assertEqual(F.turn_from_offset(D.RIGHT, 6.05, 5.75, (6, 6)), (D.UP, True))
        self.assertEqual(F.turn_from_offset(D.RIGHT, 6.05, 6.25, (6, 6)), (D.DOWN, True))
        self.assertEqual(F.turn_from_offset(D.UP, 5.7, 6.0, (6, 6)), (D.LEFT, True))
        self.assertEqual(F.turn_from_offset(D.RIGHT, 6.3, 6.1, (6, 6)), (D.RIGHT, False))   # along, small across
        F.TURN_SEEN_V17 = False
        try:
            self.assertEqual(F.turn_from_offset(D.RIGHT, 6.05, 5.75, (6, 6)), (D.RIGHT, False))
        finally:
            F.TURN_SEEN_V17 = True

    def test_heading_ack_and_landing_in_the_corner_cell(self):
        from arena_bot.flow_timing import FlowTiming
        from arena_bot.timing import _heading
        tm = FlowTiming(use_store=False, seed_tick_ms=200, seed_latency_ms=100)
        body = ((6, 6), (5, 6), (4, 6))
        st = GameState(21, 14, body, frozenset(), frozenset(), D.RIGHT)
        tm.observe(st, 1.0, progress=-0.3)
        tm.prepare(1.0)
        self.assertTrue(tm.command_sent(D.UP, st, 1.0, planned=(6, 6)))
        seen = replace(st, direction=D.UP, turn_seen=True)
        self.assertEqual(_heading(seen), D.UP)
        tm.observe(seen, 1.16, progress=0.3)                        # same head cell, sprite 0.3 up
        self.assertFalse(tm.pending)
        self.assertEqual(tm.turn_seen_acks, 1)
        self.assertEqual(tm.turn_seen_landings, 1)
        self.assertEqual(tm.hits, 1)
        # the real cell change one frame later is not a second landing
        tm.observe(GameState(21, 14, ((6, 5),) + body[:2], frozenset(), frozenset(), D.UP), 1.22, progress=-0.3)
        self.assertEqual(tm.hits + tm.late + tm.early, 1)

    def test_maze_states_never_carry_it(self):
        from arena_bot.timing import _heading
        st = GameState(21, 14, ((6, 6), (5, 6)), frozenset(), frozenset(), D.UP)
        self.assertFalse(st.turn_seen)
        self.assertEqual(_heading(st), D.RIGHT)                    # neck -> head, as before

    def test_controller_keeps_it_only_for_our_own_key(self):
        c = ctrl()
        hd = NS(head=NS(u=6.05, v=5.7), progress=0.3)
        c.tracker = NS(last_detection=hd)
        st = GameState(21, 14, ((6, 6), (5, 6), (4, 6)), frozenset(), frozenset(), D.UP, turn_seen=True)
        out = c._flow_turn_seen_gate(st)                            # no key in flight: sprite jitter
        self.assertFalse(out.turn_seen)
        self.assertEqual(out.direction, D.RIGHT)
        self.assertAlmostEqual(c._flow_progress(), 0.05)
        c.timing.observe(replace(st, direction=D.RIGHT, turn_seen=False), 1.0, progress=0.0)
        c.timing.command_sent(D.UP, replace(st, direction=D.RIGHT, turn_seen=False), 1.0)
        out = c._flow_turn_seen_gate(st)
        self.assertTrue(out.turn_seen)
        self.assertEqual(out.direction, D.UP)


class BoardGuard(unittest.TestCase):
    def test_no_keys_on_the_intro_preview_board(self):
        c = ctrl()
        st = GameState(21, 13, ((5, 6), (4, 6), (3, 6)), frozenset([(0, 0)]), frozenset(), D.RIGHT)
        c.tracker = NS(observe=lambda f, timestamp=None: NS(state=st, reason="ok"), last_detection=None)
        dec = c.process(None, now=1.0)
        self.assertIsNone(dec.plan)
        self.assertIn("not the game board", dec.reason)
        self.assertEqual(c.flow_offboard_frames, 1)

    def test_aspect_tolerance(self):
        from arena_bot import iqos_flow as F
        self.assertEqual(F.BOARD_ASPECT_TOL, 0.03)
        self.assertGreater(1 - (20 / 14) / (21 / 14), F.BOARD_ASPECT_TOL)   # one covered column: rejected


if __name__ == "__main__":
    unittest.main()
