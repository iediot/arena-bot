"""Snake v18.2, survival and controller half: the v18.1 live death fixes
and the timing follow-ups (
section 11). Each test also checks the v18.1 behaviour with its switch off.
"""
import json
import os
import sys
import tempfile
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

from arena_bot import flow_timing as FT  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_timing import FlowTiming, FlowTimingStore  # noqa: E402
from arena_bot.model import Direction as D  # noqa: E402
import test_flow_v18a as A  # noqa: E402
from test_flow_v18b import FrozenFixes, switch  # noqa: E402

BAR_222557 = [(7, 3), (8, 3), (9, 3), (10, 3), (11, 3)]
# 222557 at 484.25: the virtual head at (12,3) going left, the bar straight ahead, the body behind it on row 3
SNAKE_222557 = [(12, 3), (13, 3), (14, 3), (15, 3), (16, 3), (17, 3), (17, 2), (17, 1), (18, 1), (19, 1)]


def l2t(c):
    t = c.timing
    return t.latency_ms / 1000.0 + 2.0 * t.tick_ms / 1000.0


# --------------------------------------------------------------------------- 1a tie-break

class TurnTiebreak(unittest.TestCase):

    def test_222557_down_not_up(self):
        c = A.ctrl()
        st = A.gs(SNAKE_222557, obst=BAR_222557, heading=D.LEFT)
        self.assertEqual(c._flow_last_turn(st), D.DOWN)      # run 8 against 3 (same 269-cell room)
        switch(self, Controller, "FLOW_TURN_TIEBREAK_V18C", False)
        self.assertEqual(c._flow_last_turn(st), D.UP)        # v18.1: the Direction order

    def test_230946_down_not_up_at_the_right_wall(self):
        c = A.ctrl()
        st = A.gs([(20, 3), (19, 3), (18, 3), (18, 4), (17, 4), (16, 4), (15, 4)], heading=D.RIGHT)
        self.assertEqual(c._flow_last_turn(st), D.DOWN)
        switch(self, Controller, "FLOW_TURN_TIEBREAK_V18C", False)
        self.assertEqual(c._flow_last_turn(st), D.UP)

    def test_planned_turn_breaks_an_exact_tie(self):
        c = A.ctrl()
        # head (10,6) going left into (9,6); both runs capped at 3 by (10,2) and (10,10)
        st = A.gs([(10, 6), (11, 6), (12, 6)], obst=[(9, 6), (10, 2), (10, 10)], heading=D.LEFT)
        self.assertEqual(c._flow_last_turn(st), D.UP)
        c.flow_core_dec = NS(keys=[((10, 6), "d", False)])
        self.assertEqual(c._flow_last_turn(st), D.DOWN)

    def test_room_still_first(self):
        c = A.ctrl()
        # going right at (5,6) into (6,6); up opens a long run into a closed 3-cell pocket, down the open board
        obst = [(6, 6), (4, 5), (6, 5), (4, 4), (6, 4), (4, 3), (6, 3), (5, 2)]
        st = A.gs([(5, 6), (4, 6), (3, 6)], obst=obst, heading=D.RIGHT)
        self.assertEqual(c._flow_last_turn(st), D.DOWN)

    def test_no_turn_when_straight_free(self):
        c = A.ctrl()
        self.assertIsNone(c._flow_last_turn(A.gs([(10, 6), (11, 6), (12, 6)], heading=D.LEFT)))


# --------------------------------------------------------------------------- 1b plan first

class FrozenPlanFirst(unittest.TestCase):

    def _setup(self):
        c = A.ctrl()
        c._now = 20.0
        c._flow_core_dec_t = 19.9
        # going left at (12,3), bar ahead; up: run 8 (rows 2..0 then nothing: capped by the wall at 3) ... make the
        # planned DOWN the shorter run so that the rank alone would pick UP
        st = A.gs(SNAKE_222557, obst=BAR_222557 + [(12, 6)], heading=D.LEFT)
        return c, st

    def test_planned_direction_taken(self):
        c, st = self._setup()
        self.assertEqual(c._flow_last_turn(st), D.UP)        # run 3 vs 2 (the bar cell (12,6) caps down)
        c.flow_core_dec = NS(keys=[((12, 3), "d", False)])
        self.assertEqual(c._flow_frozen_turn(st, st), D.DOWN)
        switch(self, Controller, "FLOW_FROZEN_PLAN_FIRST_V18C", False)
        self.assertEqual(c._flow_frozen_turn(st, st), D.DOWN)  # v18.3 (C2): the fresh planned turn, tail kept
        switch(self, Controller, "FLOW_TURN_TAIL_V18D", False)
        self.assertEqual(c._flow_frozen_turn(st, st), D.UP)

    def test_stale_core_decision_ignored(self):
        c, st = self._setup()
        c.flow_core_dec = NS(keys=[((12, 3), "d", False)])
        c._flow_core_dec_t = 18.0
        self.assertEqual(c._flow_frozen_turn(st, st), D.UP)

    def test_held_planned_turn_counts(self):
        c, st = self._setup()
        c._flow_fz_held = (D.DOWN, (12, 3))                   # the escape-only rule held this planned turn
        self.assertEqual(c._flow_frozen_turn(st, st), D.DOWN)

    def test_not_into_a_pocket(self):
        c, st = self._setup()
        st = A.gs(SNAKE_222557, obst=BAR_222557 + [(11, 4), (13, 4), (12, 5)], heading=D.LEFT)   # (12,4): 1 cell
        c.flow_core_dec = NS(keys=[((12, 3), "d", False)])
        self.assertEqual(c._flow_frozen_turn(st, st), D.UP)


# --------------------------------------------------------------------------- 1c, 1d frozen keys

@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FrozenWallTurnAndOneKey(unittest.TestCase):

    def test_wall_timed_planned_turn_passes_escape_only(self):
        switch(self, Controller, "FLOW_FROZEN_POCKET_V18D", False)      # v18.3 (C3) sends it earlier (pocket-timed)
        keys = FrozenFixes()._long_freeze(60)
        self.assertEqual(keys[0][1], D.UP, keys)
        self.assertIn("wall-timed turn", keys[0][3])
        switch(self, Controller, "FLOW_FROZEN_WALL_TURN_V18C", False)
        keys = FrozenFixes()._long_freeze(60)
        self.assertNotIn("wall-timed", keys[0][3] if keys else "")

    def test_one_key_per_freeze(self):
        c = A.ctrl()
        c.timing._tick = 150.0
        c._flow_fz_mark(10.0)
        self.assertTrue(c._flow_fz_blocked(10.1))
        self.assertFalse(c._flow_fz_blocked(10.0 + l2t(c) + 0.01))
        switch(self, Controller, "FLOW_FROZEN_ONE_KEY_V18C", False)
        self.assertFalse(c._flow_fz_blocked(10.1))

    def test_no_second_dead_reckoned_key_in_one_freeze(self):
        keys = FrozenFixes()._long_freeze(60)
        c = A.ctrl()
        c.timing._tick = 150.0
        for a, b in zip(keys, keys[1:]):
            self.assertGreaterEqual(b[0] - a[0], l2t(c) - 0.07, keys)

    def test_display_moving_clears_the_mark(self):
        c = A.ctrl()
        c.timing._tick, c.timing.level_samples = 150.0, 50
        c._flow_fz_mark(10.0)
        c.tracker.last_detection = NS(progress=-0.25, head=NS(u=5.0, v=6.0))
        c._process_observation(NS(state=A.gs([(5, 6), (4, 6), (3, 6)], food=[(15, 2)]), reason="ok"), 10.05)
        self.assertIsNone(c._flow_fz_key_t)


# --------------------------------------------------------------------------- 1e, timing #4b dead reckoning

class DeadReckoning(unittest.TestCase):
    SNAKE = [(18, 4), (17, 4), (16, 4), (15, 4), (14, 4), (13, 4), (12, 4), (11, 4), (10, 4), (9, 4), (8, 4),
             (7, 4), (6, 4), (5, 4)]

    def _st(self):
        return A.gs(self.SNAKE, obst=[(18, 2)], heading=D.UP)

    def test_230946_walk_through_the_scissors(self):
        c = A.ctrl()
        c.flow_items_seen = {(18, 2): "shrink"}
        st = self._st()
        self.assertEqual(c._flow_wall_cell(st), (18, 0))
        r = c._flow_dr_step(A.gs(self.SNAKE, obst=[(18, 2)], heading=D.UP), 0)
        r = c._flow_dr_step(replace_head_up(r[0]), r[1])
        self.assertEqual(r[0].snake[0], (18, 2))
        self.assertEqual(len(r[0].snake), 7)                  # 14 -> 7
        switch(self, Controller, "FLOW_VH_ITEMS_V18C", False)
        self.assertEqual(c._flow_wall_cell(st), (18, 3))     # v18.1: the item stopped the walk one cell short

    def test_growth_item(self):
        c = A.ctrl()
        c.flow_items_seen = {(18, 3): "extra10"}
        r = c._flow_dr_step(A.gs(self.SNAKE, obst=[(18, 3)], heading=D.UP), 0)
        self.assertEqual(r[0].snake[0], (18, 3))
        self.assertEqual(len(r[0].snake), len(self.SNAKE) + 1)

    def test_half_speed(self):
        c = A.ctrl()
        t = c.timing
        t._tick, t._arrival = 150.0, 10.0
        st = A.gs([(5, 6), (4, 6), (3, 6)], heading=D.RIGHT)
        now = 10.0 + 0.75 * 0.15 + 4 * 0.15 + 0.01
        self.assertEqual(c._flow_virtual_head(st, now).snake[0], (7, 6))     # 2 of the 4 cells the clock says
        switch(self, Controller, "FLOW_VH_SPEED_V18C", 1.0)
        self.assertEqual(c._flow_virtual_head(st, now).snake[0], (9, 6))


def replace_head_up(st):
    from dataclasses import replace
    return replace(st, direction=D.UP)


# --------------------------------------------------------------------------- 2 no forecast: walk to the last free cell

class NoForecastWalk(unittest.TestCase):
    # 230502 at 274.268: the d landed late at (16,1); the bar (16..19,3) two cells ahead
    SNAKE = [(16, 1), (15, 1), (14, 1), (13, 1), (12, 1), (11, 1), (10, 1), (9, 1), (8, 1), (7, 1), (6, 1), (6, 2)]
    BAR = [(16, 3), (17, 3), (18, 3), (19, 3)]

    def _dec(self, h=2, obst=()):
        c = A.ctrl()
        c._flow_h = h
        st = A.gs(self.SNAKE, obst=self.BAR + list(obst), heading=D.DOWN)
        c.state = st
        return c._flow_no_forecast(st, True)

    def test_230502_turn_sent_now(self):
        dec = self._dec()
        self.assertIsNotNone(dec.plan, dec.reason)
        self.assertIn(dec.plan.direction, (D.LEFT, D.RIGHT))
        self.assertFalse(dec.stop)
        self.assertIn("(16, 2)", dec.reason)
        switch(self, Controller, "FLOW_NO_FORECAST_WALK_V18C", False)
        dec = self._dec()
        self.assertFalse(dec.stop)                             # v18.3 (C1): no suspend, no key
        self.assertTrue(dec.plan is None or dec.plan.direction is None)
        self.assertIn("No safe position", dec.reason)
        switch(self, Controller, "FLOW_NO_SUSPEND_V18D", False)
        dec = self._dec()
        self.assertTrue(dec.stop)
        self.assertIn("No safe position", dec.reason)

    def test_early_landing_must_be_free_too(self):
        dec = self._dec(h=0)                                   # a key may land at the head cell: left is body there
        self.assertEqual(dec.plan.direction, D.RIGHT)
        dec = self._dec(h=0, obst=[(17, 1)])                  # neither turn free at both cells
        self.assertTrue(dec.plan is None or dec.plan.direction is None)
        self.assertFalse(dec.stop)                             # v18.3 (C1)
        switch(self, Controller, "FLOW_NO_SUSPEND_V18D", False)
        dec = self._dec(h=0, obst=[(17, 1)])
        self.assertTrue(dec.stop)

    def test_not_when_blind(self):
        c = A.ctrl()
        c._flow_h = 2
        st = A.gs(self.SNAKE, obst=self.BAR, heading=D.DOWN)
        self.assertTrue(c._flow_no_forecast(st, True, blind=True).stop)


# --------------------------------------------------------------------------- 3a / timing #4a phase stale

class PhaseStale(unittest.TestCase):

    def test_stall_exit(self):
        c = A.ctrl()
        t = c.timing
        t._tick, t._arrival = 150.0, None
        c._flow_seen_move = True
        st = A.gs([(1, 1), (0, 1), (0, 0)], heading=D.RIGHT)
        c._flow_dw_head, c._flow_dw_since = (1, 1), 10.0
        self.assertEqual(c._flow_phase_stale(st, 10.18), "after a stall")
        self.assertIsNone(c._flow_phase_stale(st, 10.10))     # less than a tick on the cell
        t._arrival = 10.0
        self.assertIsNone(c._flow_phase_stale(st, 10.18))     # a phase anchor: prepare() knows the dwell
        t._arrival = None
        switch(self, Controller, "FLOW_STALL_EXIT_V18C", False)
        self.assertIsNone(c._flow_phase_stale(st, 10.18))

    def test_post_freeze_window(self):
        c = A.ctrl()
        st = A.gs([(5, 6), (4, 6), (3, 6)], heading=D.RIGHT)
        c._flow_pf_moves = 2
        self.assertEqual(c._flow_phase_stale(st, 10.0), "after a freeze")
        switch(self, Controller, "FLOW_POST_FREEZE_V18C", False)
        self.assertIsNone(c._flow_phase_stale(st, 10.0))

    def _freeze_then_resume(self, frozen_frames=4):
        c = A.ctrl()
        c.timing._tick, c.timing.level_samples = 150.0, 50
        t, sn = 10.0, [(3, 11), (2, 11), (1, 11)]
        for k in range(5):
            c.tracker.last_detection = NS(progress=-0.25, head=NS(u=float(sn[0][0]), v=11.0))
            c._process_observation(NS(state=A.gs(sn, food=[(17, 2)]), reason="ok"), t)
            t += 0.15
            sn = [(sn[0][0] + 1, 11)] + sn[:-1]
        snake = c.state.snake
        for k in range(1, frozen_frames + 1):
            c._process_observation(NS(state=A.gs(snake, food=[(17, 2)], frozen=True, frozen_s=0.06 * k),
                                      reason="ok"), t - 0.15 + 0.06 * k)
        moves = []
        t = t - 0.15 + 0.06 * frozen_frames + 0.06
        sn = [(snake[0][0] + 2, 11), (snake[0][0] + 1, 11), snake[0]]
        for k in range(4):
            c.tracker.last_detection = NS(progress=-0.25, head=NS(u=float(sn[0][0]), v=11.0))
            c._process_observation(NS(state=A.gs(sn, food=[(17, 2)]), reason="ok"), t)
            moves.append(getattr(c, "_flow_pf_moves", 0))
            t += 0.15
            sn = [(sn[0][0] + 1, 11)] + sn[:-1]
        return c, moves

    def test_two_moves_after_a_freeze(self):
        c, moves = self._freeze_then_resume()
        self.assertEqual(moves, [2, 1, 0, 0])
        self.assertEqual(c.flow_post_freeze, 1)
        c, moves = self._freeze_then_resume(frozen_frames=1)  # a one-frame freeze (0.06 s) does not count
        self.assertEqual(moves[0], 0)


# --------------------------------------------------------------------------- 3b, 3c fatal keys

@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FatalFirstAndRepeat(unittest.TestCase):

    def _ctrl_at_wall(self, age):
        c = A.ctrl()
        t = c.timing
        t._tick, t.level_samples = 150.0, 50
        c.tracker.last_detection = NS(progress=-0.1, head=NS(u=20.0, v=7.0))
        c._process_observation(NS(state=A.gs(((19, 7), (18, 7), (17, 7)), heading=D.RIGHT, food=[(5, 2)]),
                                  reason="ok"), 10.0 - 0.15)
        st = A.gs(((20, 7), (19, 7), (18, 7)), heading=D.RIGHT, food=[(5, 2)])
        c.state = st
        t.command_sent(D.UP, st, 10.0 - age)
        return c, st

    def test_key_in_flight_sent_again_once_per_cell(self):
        c, st = self._ctrl_at_wall(0.2)
        dec = c._flow_v2_decide(st, 10.0, True)
        self.assertEqual(dec.plan.direction, D.UP, dec.reason)
        self.assertIn("again", dec.reason)
        c.command_sent(D.UP, now=10.03)
        dec = c._flow_v2_decide(st, 10.06, False)
        self.assertNotIn("again", dec.reason or "")
        switch(self, Controller, "FLOW_FATAL_FIRST_V18C", False)
        c, st = self._ctrl_at_wall(0.2)
        self.assertNotIn("again", c._flow_v2_decide(st, 10.0, True).reason or "")

    def test_not_before_it_could_reach_the_server(self):
        c, st = self._ctrl_at_wall(0.03)
        self.assertNotIn("again", c._flow_v2_decide(st, 10.0, True).reason or "")

    def test_repeat_held_after_a_real_send(self):
        # the overdue / still-head re-send (allow_pending): 224432 200.5 s sent 8 identical keys in 0.5 s
        c = A.ctrl()
        c.timing._tick = 150.0
        st = A.gs(((20, 7), (19, 7), (18, 7)), heading=D.RIGHT)
        c.state = st
        c._now = 10.0
        d1 = c._flow_fatal_turn(st, True, "x", allow_pending=True)
        self.assertIsNotNone(d1.plan)
        c._now = 10.06
        self.assertIsNotNone(c._flow_fatal_turn(st, False, "x", allow_pending=True).plan)   # not sent: no hold
        c.command_sent(d1.plan.direction, now=10.07)
        c._now = 10.12
        d3 = c._flow_fatal_turn(st, False, "x", allow_pending=True)
        self.assertIsNone(d3.plan)
        self.assertIn("repeat held", d3.reason)
        c._now = 10.07 + l2t(c) + 0.01
        self.assertIsNotNone(c._flow_fatal_turn(st, False, "x", allow_pending=True).plan)
        switch(self, Controller, "FLOW_FATAL_REPEAT_V18C", False)
        c.command_sent(d1.plan.direction, now=c._now)
        self.assertIsNotNone(c._flow_fatal_turn(st, False, "x", allow_pending=True).plan)

    def test_another_cell_is_no_repeat(self):
        c = A.ctrl()
        c.timing._tick = 150.0
        st = A.gs(((20, 7), (19, 7), (18, 7)), heading=D.RIGHT)
        c._now = 10.0
        d1 = c._flow_fatal_turn(st, True, "x", allow_pending=True)
        c.command_sent(d1.plan.direction, now=10.01)
        st2 = A.gs(((20, 8), (19, 8), (18, 8)), heading=D.RIGHT)    # the same wall, another cell
        c._now = 10.1
        d2 = c._flow_fatal_turn(st2, False, "x", allow_pending=True)
        self.assertIsNotNone(d2.plan, d2.reason)
        self.assertEqual(d2.plan.direction, d1.plan.direction)


# --------------------------------------------------------------------------- 5 lost metric

class UTurnPairAck(unittest.TestCase):

    def _timeout(self):
        c = A.ctrl()
        t = c.timing
        t._tick = 150.0
        st0 = A.gs([(10, 6), (11, 6), (12, 6)], heading=D.LEFT)
        t.command_sent(D.UP, st0, 10.0)
        t._chain = (D.RIGHT, 10.06)
        st = A.gs([(10, 5), (9, 5), (9, 6), (10, 6)], heading=D.RIGHT)  # the U-turn done, the up cell never drawn
        lost0 = t.lost_turns
        c._flow_ack_timeout(st)
        return c, t.lost_turns - lost0

    def test_completed_pair_is_not_lost(self):
        c, lost = self._timeout()
        self.assertEqual(lost, 0)
        self.assertEqual(c.flow_pair_acks, 1)
        self.assertIsNone(c.timing._pending_dir)
        self.assertIsNone(c.timing._chain)
        self.assertIsNone(getattr(c, "_flow_chain_flight", None))
        switch(self, Controller, "FLOW_UTURN_LOST_V18C", False)
        c, lost = self._timeout()
        self.assertEqual(lost, 1)


# --------------------------------------------------------------------------- timing follow-ups

class ChainAckClock(unittest.TestCase):

    def _promoted(self, on=True):
        tm = A.timing(CHAIN_ACK_V18C=on)
        st = A.gs([(10, 6), (9, 6), (8, 6)], heading=D.RIGHT)
        tm.command_sent(D.UP, st, 9.8)
        tm._chained_planned = (10, 5)
        tm.clear_pending()
        tm._promote_chain(st, (D.LEFT, 10.0))
        return tm

    def test_promoted_key_waits_l_plus_3t(self):
        tm = self._promoted()
        self.assertTrue(tm.pending_promoted())
        lim = tm.latency_ms / 1000.0 + 3 * 0.170
        self.assertFalse(tm.timed_out(10.0 + 0.40))
        self.assertFalse(tm.timed_out(10.0 + lim - 0.01))
        self.assertTrue(tm.timed_out(10.0 + lim + 0.01))
        self.assertTrue(self._promoted(False).timed_out(10.0 + 0.40))      # v18.1: max(0.3, L + 1.5 T)

    def test_note_lost_clears_the_chain_flag(self):
        tm = self._promoted()
        tm.note_lost()
        self.assertFalse(tm._landing_chained)
        self.assertFalse(tm.pending_promoted())

    def test_overdue_uses_the_same_clock(self):
        c = A.ctrl()
        tm = c.timing
        tm._tick = 170.0
        st = A.gs([(10, 6), (9, 6), (8, 6)], heading=D.RIGHT)
        tm._promote_chain(st, (D.UP, 10.0))
        self.assertFalse(c._flow_pending_overdue(10.40))
        self.assertTrue(c._flow_pending_overdue(10.0 + tm.latency_ms / 1000.0 + 3 * 0.17 + 0.01))
        switch(self, Controller, "FLOW_CHAIN_ACK_V18C", False)
        self.assertTrue(c._flow_pending_overdue(10.40))

    def test_controller_turns_the_timing_switches_on(self):
        t = A.ctrl().timing
        self.assertTrue(t.CHAIN_ACK_V18C and t.TICK_TABLE_V18C and t.BAYES_PRIOR_V18C)
        self.assertFalse(t.LEAD_MIN_V18C)                     # shipped off (scored sim: more deaths)
        switch(self, Controller, "FLOW_LEAD_MIN_V18C", True)
        self.assertTrue(A.ctrl().timing.LEAD_MIN_V18C)
        self.assertFalse(FlowTiming.CHAIN_ACK_V18C or FlowTiming.TICK_TABLE_V18C)


class ChainLeadCheck(unittest.TestCase):

    def test_late_chained_key_not_sent(self):
        c = A.ctrl()
        t = c.timing
        t._tick, t._arrival, t._delta_ms = 150.0, 10.0, 34.0
        t._planned = (12, 6)                                   # two cells ahead of the head
        st = A.gs([(10, 6), (9, 6), (8, 6)], heading=D.RIGHT)
        # lead = a0 + (m + 2) T - now - delta = 10 + 0.6 - now - 0.034
        self.assertFalse(c._flow_chain_lead_low(st, 10.30))   # 266 ms
        self.assertTrue(c._flow_chain_lead_low(st, 10.45))    # 116 ms < 145
        switch(self, Controller, "FLOW_CHAIN_LEAD_V18C", False)
        self.assertFalse(c._flow_chain_lead_low(st, 10.45))

    def test_phase_unknown_not_checked(self):
        c = A.ctrl()
        c.timing._arrival, c.timing._planned = None, (12, 6)
        self.assertFalse(c._flow_chain_lead_low(A.gs([(10, 6), (9, 6), (8, 6)]), 10.45))


class LeadMin(unittest.TestCase):

    def test_145(self):
        self.assertEqual(A.timing(LEAD_MIN_V18C=True, LEAD_FIXED_V18B=True).lead_min_ms(), 145.0)
        self.assertEqual(A.timing(LEAD_FIXED_V18B=True).lead_min_ms(), 125.0)


class TickTableAndPrior(unittest.TestCase):

    def test_sanitise_table(self):
        self.assertAlmostEqual(FT.sanitise_seed_tick(5, 133.6, v18c=True), 152.5 * 0.97)   # saved L5 row
        self.assertAlmostEqual(FT.sanitise_seed_tick(3, 176.5, v18c=True), 167.0 * 1.03)   # saved L3 row
        self.assertEqual(FT.sanitise_seed_tick(4, 163.0, v18c=True), 163.0)
        self.assertEqual(FT.sanitise_seed_tick(2, 124.9, v18c=True), 178.5)                # > 25 % off
        self.assertEqual(FT.sanitise_seed_tick(3, 176.5), 176.5)                           # v18.1: +-10 %

    def _store(self, rows):
        path = os.path.join(tempfile.mkdtemp(), "flow_timing.json")
        with open(path, "w") as f:
            json.dump({"format": "flow-timing-1", "boards": rows}, f)
        return path

    def test_level_seed_from_table(self):
        path = self._store({"21x14:L1": {"tick_ms": 190.0, "latency_ms": 86}})
        tm = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm.TICK_SEED_V18B = tm.TICK_TABLE_V18C = True
        tm.set_board(21, 14, 1)
        tm.set_board(21, 14, 4, now=50.0)
        self.assertEqual(tm.seed_tick_ms, 163.5)
        self.assertEqual(tm._tick_event_t, 50.0)

    def test_only_a_steady_median_is_saved(self):
        path = self._store({"21x14:L5": {"tick_ms": 152.0, "latency_ms": 90}})
        tm = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm.TICK_TABLE_V18C = True
        tm.set_board(21, 14, 5)
        tm._tick, tm._dirty = 133.6, True                      # the transient at the death flush
        tm.flush(1.0)
        with open(path) as f:
            self.assertEqual(json.load(f)["boards"]["21x14:L5"]["tick_ms"], 152.0)    # too few steady samples
        tm.level_samples = 20
        for x in (151.0, 152.0, 153.0, 152.5, 152.0, 151.5, 153.5, 152.0, 152.5):
            tm._add_tick(x)
        tm._tick, tm._dirty = 133.6, True
        tm.flush(2.0)
        with open(path) as f:
            self.assertEqual(json.load(f)["boards"]["21x14:L5"]["tick_ms"], 152.0)    # the median
        tm2 = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm2.set_board(21, 14, 5)
        tm2._tick, tm2._dirty = 133.6, True
        tm2.flush(1.0)
        with open(path) as f:
            self.assertEqual(json.load(f)["boards"]["21x14:L5"]["tick_ms"], 133.6)    # v18.1: the last value

    def test_fixed_latency_prior(self):
        path = self._store({"21x14:L2": {"tick_ms": 178.0, "latency_ms": 86.0}})
        tm = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm.BAYES_PRIOR_V18C = tm.LAT_BAYES_V18 = True
        tm._bayes = []
        tm.set_board(21, 14, 2)
        self.assertEqual(tm.seed_latency_ms, 105.0)
        tm._bayes_update()
        self.assertAlmostEqual(tm._lat_bayes, 105.0, delta=1.0)
        tm2 = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm2.set_board(21, 14, 2)
        self.assertEqual(tm2.seed_latency_ms, 86.0)


# --------------------------------------------------------------------------- lightning (follow-up)

@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class Lightning(unittest.TestCase):
    """x1.43 for 5.5 s: flow_timing SPEED_ANCHOR / SPEED_GLIDE / SPEED_EXPIRY / SPEED_LEAD (controller FLOW_SPEED_*_V18C)
    and the controller's FLOW_NO_PLAN_WALK_V18C."""

    def _tm(self, **sw):
        tm = A.timing(**sw)
        tm._tick, tm.level_samples = 150.0, 50
        tm._arrival = 10.0
        return tm

    def test_controller_turns_the_switches_on(self):
        t = A.ctrl().timing
        self.assertTrue(t.SPEED_ANCHOR_V18C and t.SPEED_GLIDE_V18C and t.SPEED_EXPIRY_V18C)
        self.assertFalse(t.SPEED_LEAD_V18C)         # v18.3 (item 5): off (truth harness: early landings while boosted)
        self.assertFalse(FlowTiming.SPEED_ANCHOR_V18C or FlowTiming.SPEED_LEAD_V18C)

    def test_anchor_one_old_tick_before_the_fast_ones(self):
        tm = self._tm(SPEED_ANCHOR_V18C=True)
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=False)
        T = tm.tick_ms / 1000.0
        self.assertAlmostEqual(T, 0.150 / 1.43, places=4)
        self.assertAlmostEqual(tm._arrival + T, 10.150, places=6)          # the move into the item cell: old tick
        self.assertAlmostEqual(tm._arrival + 2 * T, 10.150 + T, places=6)  # then fast
        tm = self._tm(SPEED_ANCHOR_V18C=True)
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=True)               # the anchor is the pickup's move
        self.assertEqual(tm._arrival, 10.0)
        tm = self._tm()
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=False)              # v18.1
        self.assertEqual(tm._arrival, 10.0)

    def test_expiry_timed_from_the_pickup_move(self):
        tm = self._tm(SPEED_EXPIRY_V18C=True)
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=False)
        self.assertAlmostEqual(tm._speed_revert[0], 10.150 + 5.5)
        tm = self._tm(SPEED_EXPIRY_V18C=True)
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=True)
        self.assertAlmostEqual(tm._speed_revert[0], 10.0 + 5.5)
        tm = self._tm()
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=True)               # v18.1: from the frame it was seen on
        self.assertAlmostEqual(tm._speed_revert[0], 10.05 + 5.5)

    def test_expiry_next_arrival_still_fast(self):
        tm = self._tm(SPEED_EXPIRY_V18C=True)
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=True)
        fast = tm.tick_ms / 1000.0
        tm._arrival = 15.45
        tm._effects_tick(15.52)
        self.assertAlmostEqual(tm.tick_ms, 150.0, places=6)
        self.assertAlmostEqual(tm._arrival + tm.tick_ms / 1000.0, 15.45 + fast, places=6)
        tm = self._tm()
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=True)
        tm._arrival = 15.45
        tm._effects_tick(15.56)
        self.assertEqual(tm._arrival, 15.45)

    def _glide_arrival(self, on):
        tm = A.timing(SPEED_GLIDE_V18C=on)
        tm._tick, tm.level_samples = 150.0, 50
        tm.observe(A.gs([(5, 5), (4, 5), (3, 5)]), 10.0, progress=0.0)
        tm.observe(A.gs([(6, 5), (5, 5), (4, 5)]), 10.15, progress=0.0)
        a = tm._arrival
        tm.expect_speed(1.43, 10.16, 5.5, head_on_item=True)
        tm.observe(A.gs([(7, 5), (6, 5), (5, 5)]), 10.27, progress=0.0)
        return tm, tm._arrival - a

    def test_glide_follows_the_client_interval(self):
        tm, da = self._glide_arrival(True)
        gm = 0.8 * 150.0 + 0.2 * tm.tick_ms
        self.assertAlmostEqual(tm._glide_mi, gm, places=6)
        _, da0 = self._glide_arrival(False)
        coef = 0.5 + FT.GLIDE_STRAIGHT
        self.assertAlmostEqual((da0 - da) * 1000.0, coef * (gm - tm.tick_ms), places=3)   # drawn glide still slow

    def test_glide_model_ends_when_converged(self):
        tm, _ = self._glide_arrival(True)
        for k in range(30):
            tm.observe(A.gs([(8 + k, 5), (7 + k, 5), (6 + k, 5)]), 10.38 + 0.105 * k, progress=0.0)
        self.assertIsNone(tm._glide_mi)

    def test_lead_keeps_its_ms_while_boosted(self):
        tm = A.timing(LEAD_FIXED_V18B=True, SPEED_LEAD_V18C=True)
        tm._tick = 150.0
        tm.expect_speed(1.43, 10.0, 5.5)
        fast = 150.0 / 1.43
        self.assertAlmostEqual(tm.lead_open_ms(), fast + 40.0)              # still the boosted tick: no early landing
        self.assertAlmostEqual(tm.lead_min_ms(), fast + 15.0)               # open - 25, not 0.95 x the boosted tick
        self.assertAlmostEqual(tm.lead_target_ms(True), fast + 15.0)        # T - 10 is below lead_min
        tm._effects_tick(16.0)                                              # expired: the plain clamps again
        self.assertAlmostEqual(tm.lead_target_ms(True), 140.0)
        tm = A.timing(LEAD_FIXED_V18B=True)
        tm._tick = 150.0
        tm.expect_speed(1.43, 10.0, 5.5)
        self.assertAlmostEqual(tm.lead_min_ms(), 0.95 * 150.0 / 1.43)     # v18.1: clamped to 0.95 T_fast

    def test_no_grading_right_after_a_speed_change(self):
        for on in (True, False):
            tm = self._tm(SPEED_GRADE_V18C=on)
            tm.expect_speed(1.43, 10.05, 5.5, head_on_item=True)
            tm._obs_times.append(10.3)                                      # within 8 boosted ticks
            tm._planned, tm._planned_k = (5, 5), 2
            aim = tm.aim
            tm._record_landing(D.UP, 10.1, (4, 5), (3, 5), 10.3, prev=A.gs([(3, 5), (2, 5)]))
            row = tm.landings[-1] if getattr(tm, "landings", None) else tm.new_landings[-1]
            if on:
                self.assertEqual(row["result"], "speed_early")
                self.assertEqual(tm.aim, aim)
            else:
                self.assertEqual(row["result"], "early")
        tm = self._tm(SPEED_GRADE_V18C=True)
        tm.expect_speed(1.43, 10.05, 5.5, head_on_item=True)
        tm._obs_times.append(11.5)                                          # later: graded again
        tm._planned, tm._planned_k = (5, 5), 2
        tm._record_landing(D.UP, 11.3, (5, 5), (3, 5), 11.5, prev=A.gs([(3, 5), (2, 5)]))
        self.assertEqual(tm.new_landings[-1]["result"], "hit")

    def test_controller_passes_head_on_item(self):
        from arena_bot import flow_items as FI
        switch(self, FI, "PICK_CONFIRM_V18D", False)    # v18.3: the one-frame pickup (test_flow_v18d_int.PickConfirm)
        c = A.ctrl()
        c.FLOW_ITEMS = True
        seen = []
        c.timing.expect_speed = lambda f, now, dur, head_on_item=None: seen.append(head_on_item)
        st = A.gs([(6, 5), (5, 5), (4, 5)])
        c.tracker.last_detection = NS(progress=0.0, items=[((7, 5), "speed")], head=NS(u=6.0, v=5.0))
        c._flow_items_update(st, 10.0)
        c.tracker.last_detection = NS(progress=0.0, items=[], head=NS(u=6.0, v=5.0))
        c._flow_items_update(st, 10.06)                                     # gone, head next to it: not on it yet
        self.assertEqual(seen, [False])

    def _sim174(self):
        # sim seed 174 L4 (part B's core takes the lightning at every level): the drawn head (15,1) going right, the
        # lightning at (16,1), bars at (17,1) and (16,2); the server is already on the lightning when the key acts
        c = A.ctrl()
        c.FLOW_ITEMS = True
        c.timing._tick = 160.0
        c._flow_h = 1
        c.flow_items_seen = {(16, 1): "speed"}
        st = A.gs([(15, 1), (14, 1), (13, 1), (13, 2), (13, 3)], obst=[(16, 1), (17, 1), (16, 2)], heading=D.RIGHT)
        c.state = st
        return c, st

    def test_lightning_is_not_a_wall_for_the_fatal_tests(self):
        c, st = self._sim174()
        self.assertFalse(c._flow_straight_fatal(st))
        dec = c._flow_no_forecast(st, True)
        self.assertEqual(dec.plan.direction, D.UP, dec.reason)           # at (16,1): down is the bar
        self.assertIn("past (16, 1)", dec.reason)
        switch(self, Controller, "FLOW_FATAL_ITEMS_V18C", False)
        c, st = self._sim174()
        self.assertFalse(c._flow_straight_fatal(st))   # integration: flow_items follows flow_core.SPEED_ANY_LEVEL_V18C
        from arena_bot import flow_items
        switch(self, flow_items, "SPEED_FOLLOW_CORE_V18C", False)
        c, st = self._sim174()
        self.assertTrue(c._flow_straight_fatal(st))                        # v18.1 view: the lightning is a wall at L4
        dec = c._flow_no_forecast(st, True)
        self.assertEqual(dec.plan.direction, D.DOWN)                       # turned one cell early, into the bar

    def test_plan_state_follows_the_core_lightning_policy(self):
        from arena_bot import flow_core, flow_items
        c, st = self._sim174()
        items = {(16, 1): "speed"}
        switch(self, flow_core, "SPEED_ANY_LEVEL_V18C", False)
        self.assertIn((16, 1), c._flow_plan_state(st, items, 10.0).obstacles)     # the core avoids it above L2
        switch(self, flow_core, "SPEED_ANY_LEVEL_V18C", True)                     # part B: a target at every level
        self.assertNotIn((16, 1), c._flow_plan_state(st, items, 10.0).obstacles)
        switch(self, Controller, "FLOW_PLAN_SPEED_V18C", False)
        self.assertNotIn((16, 1), c._flow_plan_state(st, items, 10.0).obstacles)  # integration: flow_items follows it
        switch(self, flow_items, "SPEED_FOLLOW_CORE_V18C", False)
        self.assertIn((16, 1), c._flow_plan_state(st, items, 10.0).obstacles)

    def test_no_plan_walk(self):
        S = [(16, 1), (15, 1), (14, 1), (13, 1), (12, 1), (11, 1), (10, 1), (9, 1), (8, 1), (7, 1), (6, 1), (6, 2)]
        BAR = [(16, 3), (17, 3), (18, 3), (19, 3)]
        from arena_bot.planner import Plan

        def dec():
            c = A.ctrl()
            st = A.gs(S, obst=BAR, heading=D.DOWN, food=[(2, 10)])
            c.state = st
            c._choose_flow = lambda f: Plan(None, (), "no legal move")
            return c._flow_v2_decide(st, 10.0, True)

        d = dec()
        self.assertFalse(d.stop, d.reason)
        self.assertIn(d.plan.direction, (D.LEFT, D.RIGHT))
        self.assertIn("past (16, 2)", d.reason)
        switch(self, Controller, "FLOW_NO_PLAN_WALK_V18C", False)
        d = dec()
        self.assertFalse(d.stop)                               # v18.3 (C1): no suspend, no key
        self.assertTrue(d.reason.startswith("no legal move"), d.reason)
        switch(self, Controller, "FLOW_NO_SUSPEND_V18D", False)
        d = dec()
        self.assertTrue(d.stop)
        self.assertEqual(d.reason, "no legal move")


if __name__ == "__main__":
    unittest.main()
