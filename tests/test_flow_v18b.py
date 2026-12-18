"""Snake v18.1: helmet board loss, the neutral helmet and the C1 frozen-display fixes
Each test also checks the v18 behaviour with the
switch off.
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

import numpy as np  # noqa: E402

from arena_bot import flow_core, flow_items, iqos_flow  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.flow_core import FlowCore, grid_of  # noqa: E402
from arena_bot.flow_items import ItemTracker, ShieldBorder, border_colour, border_phase, planning_state  # noqa: E402
from arena_bot.iqos_flow import FlowError, IQOSFlowTracker, recognize  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402
import test_flow_v18a as A  # noqa: E402
import test_flow_v18d as V18D  # noqa: E402

BORDER = (148, 209, 154)          # the renderer's normal border line
HELMET_BORDER = (110, 114, 117)   # the helmet look: a dull grey line ~ the background (live shots, 194031 000433)


def switch(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def helmet(img):
    """The rendered board with the border line in the helmet grey."""
    out = img.copy()
    m = (out[..., 0] == BORDER[0]) & (out[..., 1] == BORDER[1]) & (out[..., 2] == BORDER[2])
    out[m] = HELMET_BORDER
    return out


PAGE = (62, 61, 75)


def frame_at(u, look=None, pad=4):
    """A 2x capture as the app takes it: the board ROI padded by a few pixels of page beyond the border line (the
    app's ROI keeps 3 pt around the board; without them a grey helmet border runs into the image edge)."""
    img = V18D.render((u, 6.0), D.RIGHT, [(u - 1, 6.0), (u - 2, 6.0), (u - 3, 6.0)], food=[(18, 2)])
    if look == "helmet":
        img = helmet(img)
    if pad:
        h, w = img.shape[:2]
        out = np.empty((h + 2 * pad, w + 2 * pad, 3), dtype=img.dtype)
        out[:] = PAGE
        out[pad:pad + h, pad:pad + w] = img
        img = out
    return img


# --------------------------------------------------------------------------- 1. helmet border

class HelmetBorderRecogniser(unittest.TestCase):
    """The helmet hides the border line: the board is still read (edge_missing is only a diagnostic)."""

    def test_helmet_frame_is_read(self):
        img = frame_at(8.0, "helmet")
        det = recognize(img)
        self.assertEqual(det.snake[0], (8, 6))
        self.assertTrue(det.edge_missing)
        self.assertFalse(recognize(frame_at(8.0)).edge_missing)

    def test_helmet_look_is_the_shield_border(self):
        # the controller's ShieldBorder reads the same frame as the helmet (walls wrap), not a lost board
        self.assertEqual(border_phase(border_colour(frame_at(8.0))), "normal")
        self.assertEqual(border_phase(border_colour(frame_at(8.0, "helmet"))), "active")

    def test_per_frame_switch_restores_v18(self):
        switch(self, iqos_flow, "BORDER_PER_FRAME_V18", True)
        with self.assertRaises(FlowError) as cm:
            recognize(frame_at(8.0, "helmet"))
        self.assertEqual(cm.exception.args[0], "board_edge_missing")

    def test_location_check_kept(self):
        # (re)locating the board still requires the border (151141's covered column: test_flow_v18.BoardBorder)
        cfg = iqos_flow.IQOSFlowConfig()
        with self.assertRaises(FlowError) as cm:
            iqos_flow.locate_board_cut(frame_at(8.0, "helmet").astype("int16"), cfg)
        self.assertEqual(cm.exception.args[0], "board_edge_missing")
        iqos_flow.locate_board_cut(frame_at(8.0).astype("int16"), cfg)


class HelmetBorderTracker(unittest.TestCase):
    """Through a helmet (3.3 s grey border, then blinking) the tracker yields a state on every frame."""

    def test_states_through_helmet_and_blinking(self):
        tr = IQOSFlowTracker()
        t, reasons, heads = 1.0, [], []
        for k in range(40):
            u = 4.0 + k * 0.3
            look = "helmet" if 10 <= k < 30 and not (24 <= k < 30 and k % 2) else None
            obs = tr.observe(frame_at(u, look), timestamp=t)
            reasons.append(obs.reason)
            heads.append(obs.state.snake[0] if obs.state is not None else None)
            t += 0.05
        self.assertEqual(set(reasons), {"ok"}, reasons)
        self.assertNotIn(None, heads)

    def test_v18_lost_the_board(self):
        switch(self, iqos_flow, "BORDER_PER_FRAME_V18", True)
        tr = IQOSFlowTracker()
        tr.observe(frame_at(4.0), timestamp=1.0)
        obs = tr.observe(frame_at(4.3, "helmet"), timestamp=1.05)
        self.assertIsNone(obs.state)
        self.assertIn("board_edge_missing", obs.reason)


class HelmetBorderController(unittest.TestCase):
    """End to end (real recogniser + controller): the helmet frames keep the controller planning; v18 stopped."""

    def _run(self):
        c = Controller(None, kind="flow", tracker=IQOSFlowTracker(), input_delay_ms=0)
        c.timing.store = None
        t, out = 10.0, []
        for k in range(36):
            look = "helmet" if k >= 12 else None
            img = frame_at(4.0 + k / 3.0, look)
            d = c.process(img, t)
            if k >= 12:
                out.append(d)
            if d.plan is not None and d.plan.direction is not None:
                c.command_sent(d.plan.direction, now=t + 0.01)
            t += 0.05
        return c, out

    def test_keeps_planning(self):
        c, out = self._run()
        self.assertFalse([d.reason for d in out if d.stop], [d.reason for d in out])
        self.assertIsNotNone(c.state)
        it = getattr(c, "flow_item_tracker", None)
        self.assertTrue(it is not None and it.border is not None and it.border.active)

    def test_v18_stopped(self):
        switch(self, iqos_flow, "BORDER_PER_FRAME_V18", True)
        c, out = self._run()
        self.assertTrue([d for d in out if d.stop])


# --------------------------------------------------------------------------- 2. the neutral helmet

@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class NeutralHelmet(unittest.TestCase):
    """v15-v17 user order: the helmet is run over, never targeted; the wrap is still understood."""

    def setUp(self):
        # v18.2 (user 2026-12-11) takes the helmet again (test_flow_v18c): the v18.1 behaviour is pinned here
        switch(self, flow_core, "HELMET_TARGET_V18C", False)
        switch(self, flow_items, "HELMET_TARGET_V18C", False)

    def _targets(self, items, score=100000, length=3):
        core = FlowCore()
        return {t[3]: t for t in core._classify(grid_of(21, 14), set(), (), [(1, 1)], items, score, 2, length)[3]}

    def test_not_a_target_under_the_score_policy(self):
        self.assertTrue(flow_core.SCORE_POLICY_V18F and flow_items.SCORE_POLICY_V18F)
        self.assertNotIn("shield", self._targets({(5, 5): ("shield", 8.0)}))
        self.assertIsNone(flow_items.tier_of("shield", 3, 10))
        self.assertIsNone(flow_items.tier_of("shield", 20, 10 ** 6))
        # the rest of the F policy stays: scissors at any length, +10 at any score
        self.assertEqual(flow_items.tier_of("shrink", 3, 10 ** 6), 2)
        self.assertEqual(flow_items.tier_of("extra10", 3, 10 ** 6), 1)

    def test_not_an_obstacle(self):
        blocked, grow, shrink, targets = FlowCore()._classify(grid_of(21, 14), set(), (), [(1, 1)],
                                                              {(5, 5): ("shield", 8.0)}, 100, 2, 3)
        self.assertFalse(blocked)

    def test_no_detour_in_the_controller(self):
        tr = NS(last_detection=NS(progress=-0.25, head=NS(u=0.0, v=0.0), items=(((9, 6), "shield"),)))
        c = Controller(None, kind="flow", tracker=tr, input_delay_ms=0)
        c.timing.store = None
        c.timing._tick, c.timing.level_samples = 150.0, 50
        t, sn = 10.0, [(4, 7), (3, 7), (2, 7)]
        for k in range(8):
            st = GameState(21, 14, tuple(sn), frozenset({(18, 12)}), frozenset(), D.RIGHT)
            tr.last_detection.head = NS(u=float(sn[0][0]), v=7.0)
            d = c._process_observation(NS(state=st, reason="ok"), t)
            self.assertNotIn("shield", d.reason or "")
            self.assertNotEqual(getattr(c.flow_core_dec, "kind", None), "shield")
            t += 0.15
            sn = [(sn[0][0] + 1, 7)] + sn[:-1]

    def test_wrap_understood_after_an_accidental_pickup(self):
        it = ItemTracker()
        it.shield_since = 5.0
        st = GameState(21, 14, ((20, 7), (19, 7), (18, 7)), frozenset(), frozenset(), D.RIGHT)
        self.assertTrue(planning_state(st, {}, it, 6.0).wrap)
        # the fatal-cell test reads the planning view (3a): the right wall is not fatal while walls wrap
        c = A.ctrl()
        c.flow_item_tracker = it
        c._now = 6.0
        self.assertFalse(c._flow_straight_fatal(st))
        c._now = 30.0
        self.assertTrue(c._flow_straight_fatal(st))

    def test_switch_off_restores_v18(self):
        switch(self, flow_items, "SCORE_POLICY_V18F", True)
        self.assertIsNone(flow_items.tier_of("shield", 3, 10))


# --------------------------------------------------------------------------- 3. C1 frozen-display fixes

@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FrozenFixes(unittest.TestCase):

    # 3a: items are not walls
    def test_item_ahead_is_not_fatal(self):
        c = A.ctrl()
        st = A.gs([(11, 1), (10, 1), (9, 1)], obst=[(12, 1)], heading=D.RIGHT)
        c.flow_items_seen = {(12, 1): "extra50"}
        self.assertFalse(c._flow_straight_fatal(st))
        self.assertTrue(c._flow_free_turn(st, D.UP))
        c.flow_items_seen = {(12, 1): "freeze"}            # the snowflake stays an obstacle
        self.assertTrue(c._flow_straight_fatal(st))
        c.flow_items_seen = {}
        self.assertTrue(c._flow_straight_fatal(st))          # an unclassified sprite stays an obstacle
        switch(self, Controller, "FLOW_FATAL_PLAN_V18B", False)
        c.flow_items_seen = {(12, 1): "extra50"}
        self.assertTrue(c._flow_straight_fatal(st))

    def _freeze_193508(self):
        """193508: heading right on row 1 toward a +50 at (12,1); the display freezes."""
        c = A.ctrl()
        c.timing._tick, c.timing.level_samples = 150.0, 50
        t, sn = 10.0, [(7, 1), (6, 1), (5, 1)]
        c.flow_items_seen = {(12, 1): "extra50"}
        for k in range(4):
            st = A.gs(sn, obst=[(12, 1)], food=[(16, 8)], heading=D.RIGHT)
            c.tracker.last_detection = NS(progress=-0.25, head=NS(u=float(sn[0][0]), v=1.0),
                                          items=(((12, 1), "extra50"),))
            c._process_observation(NS(state=st, reason="ok"), t)
            t += 0.15
            sn = [(sn[0][0] + 1, 1)] + sn[:-1]
        t -= 0.15
        snake, reasons = c.state.snake, []
        for k in range(1, 4):
            st = A.gs(snake, obst=[(12, 1)], food=[(16, 8)], heading=D.RIGHT, frozen=True, frozen_s=0.06 * k)
            dec = c._process_observation(NS(state=st, reason="ok"), t + 0.06 * k)
            reasons.append(dec.reason)
        return reasons

    def test_193508_no_escape_into_the_wall(self):
        self.assertFalse([r for r in self._freeze_193508() if "fatal cell" in r])

    # 3b: the last-free-cell key only when it lands there
    def _long_freeze(self, frames=40):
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
        for k in range(1, frames):
            now = t + 0.06 * k
            st = A.gs(snake, heading=D.RIGHT, frozen=True, frozen_s=0.06 * k, food=[(5, 2)])
            dec = c._process_observation(NS(state=st, reason="ok"), now)
            if dec.plan is not None and dec.plan.direction is not None:
                keys.append((round(now, 2), dec.plan.direction, c.state.snake[0], dec.reason))
                c.command_sent(dec.plan.direction, now=now + 0.03)
        return keys

    def test_no_early_last_free_cell_key(self):
        switch(self, Controller, "FLOW_LANDED_HEADING_V18D", False)   # v18.3: legacy freeze pattern (old forecast heading)
        # 3b alone (the planned UP toward the food goes out during the freeze, as in v18). v18.2: the server runs at
        # full speed in this freeze (the v18.1 virtual head) and the second key is the point (one-key-per-freeze off)
        switch(self, Controller, "FLOW_FROZEN_ESCAPE_ONLY_V18B", False)
        switch(self, Controller, "FLOW_VH_SPEED_V18C", 1.0)
        switch(self, Controller, "FLOW_FROZEN_ONE_KEY_V18C", False)
        keys = self._long_freeze()
        self.assertEqual([k[1] for k in keys], [D.UP, D.RIGHT], keys)
        # the RIGHT goes out at the top wall cell, not ~4 cells early
        self.assertEqual(keys[1][2], (15, 0), keys)
        self.assertNotIn("last free cell", keys[1][3])
        switch(self, Controller, "FLOW_FROZEN_FIX_V18B", False)
        old = self._long_freeze()
        self.assertIn("last free cell", old[1][3], old)
        self.assertLess(old[1][0], keys[1][0])

    # 3c: chained keys held after a frozen escape; the stale chained key dropped
    def test_escape_holds_chain(self):
        c = A.ctrl()
        t = c.timing
        t._tick = 150.0
        t._chain = (D.LEFT, 1.0)
        c._flow_escape_hold(2.0)
        self.assertIsNone(t.chained_direction)
        hold = 2.0 + t.latency_ms / 1000.0 + 0.30
        self.assertTrue(c._flow_chain_held(2.1))
        self.assertTrue(c._flow_chain_held(hold - 0.01))
        self.assertFalse(c._flow_chain_held(hold + 0.01))
        switch(self, Controller, "FLOW_FROZEN_FIX_V18B", False)
        self.assertFalse(c._flow_chain_held(2.1))

    # 3d: the last real head faces a fatal cell: turn now, no ack wait, a stale chained key ignored
    def _hold_202034(self):
        c = A.ctrl()
        c.timing._tick, c.timing.level_samples = 150.0, 50
        t, sn = 10.0, [(4, 11), (5, 11), (6, 11)]
        for k in range(5):
            st = A.gs(sn, heading=D.LEFT, food=[(10, 3)])
            c.tracker.last_detection = NS(progress=-0.25, head=NS(u=float(sn[0][0]), v=11.0))
            c._process_observation(NS(state=st, reason="ok"), t)
            if sn[0][0] == 0:
                break
            t += 0.15
            sn = [(sn[0][0] - 1, 11)] + sn[:-1]
        c.timing._chain = (D.DOWN, t)            # a chained key of an abandoned route
        snake, out = c.state.snake, []
        for k in range(1, 6):
            st = A.gs(snake, heading=D.LEFT, frozen=True, frozen_s=0.06 * k, food=[(10, 3)])
            dec = c._process_observation(NS(state=st, reason="ok"), t + 0.06 * k)
            out.append((dec.plan.direction if dec.plan is not None else None, dec.reason))
            if dec.plan is not None and dec.plan.direction is not None:
                break
        return snake, out

    def test_202034_turn_now_in_the_hold(self):
        snake, out = self._hold_202034()
        self.assertEqual(snake[0], (0, 11))
        self.assertIn(out[0][0], (D.UP, D.DOWN), out)
        self.assertIn("last real head", out[0][1])


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FatalOverdue(unittest.TestCase):
    """3d (live 202034): facing the wall with a key in flight that would turn here but is overdue (replaced at the
    server by a later key): the turn goes out again now instead of waiting for its acknowledgement."""

    def _dec(self, age):
        c = A.ctrl()
        t = c.timing
        t._tick, t.level_samples = 150.0, 50
        st = A.gs(((20, 7), (19, 7), (18, 7)), heading=D.RIGHT, food=[(5, 2)])
        c.tracker.last_detection = NS(progress=-0.1, head=NS(u=20.0, v=7.0))
        c._process_observation(NS(state=A.gs(((19, 7), (18, 7), (17, 7)), heading=D.RIGHT, food=[(5, 2)]),
                                  reason="ok"), 10.0 - 0.15)
        c.state = st
        t.command_sent(D.UP, st, 10.0 - age)
        return c._flow_v2_decide(st, 10.0, True)

    def test_overdue_key_sent_again(self):
        switch(self, Controller, "FLOW_FATAL_FIRST_V18C", False)    # v18.2 3b re-sends it first (test_flow_v18c)
        dec = self._dec(0.45)
        self.assertIsNotNone(dec.plan, dec.reason)
        self.assertIn(dec.plan.direction, (D.UP, D.DOWN))
        self.assertIn("overdue", dec.reason)

    def test_fresh_key_waits(self):
        self.assertNotIn("overdue", self._dec(0.05).reason or "")

    def test_switch_off(self):
        switch(self, Controller, "FLOW_FATAL_OVERDUE_V18B", False)
        self.assertNotIn("overdue", self._dec(0.45).reason or "")


# --------------------------------------------------------------------------- v18.1 follow-ups (timing.md, routing.md)

from arena_bot import flow_timing as FT  # noqa: E402
from arena_bot.controller import Decision  # noqa: E402
from arena_bot.flow_timing import FlowTiming, FlowTimingStore  # noqa: E402
from arena_bot.model import Plan  # noqa: E402


class TimingFollowUps(unittest.TestCase):
    """T1-T4 and S7 (flow_timing.py), turned on per instance by the controller."""

    def test_t1_window_and_all_samples(self):
        c = A.ctrl()
        self.assertTrue(c.timing.TICK_LEARN_V18B)
        self.assertEqual(c.timing._arr_samples.maxlen, FT.WINDOW_V18B)
        tm = FlowTiming(use_store=False)
        tm.TICK_STRAIGHT_V18 = tm.TICK_LEARN_V18B = True
        tm.START_SEED_V18B = False
        for k in range(12):
            tm._add_tick(170.0 + (k % 3))
        self.assertAlmostEqual(tm._tick, 171.0)
        switch(self, Controller, "FLOW_TICK_LEARN_V18B", False)
        c2 = A.ctrl()
        self.assertEqual(c2.timing._arr_samples.maxlen, FlowTiming.WINDOW)

    def test_t2_seed_sanitised(self):
        self.assertEqual(FT.sanitise_seed_tick(2, 124.9), 180.0)       # a saved lightning L2 seed
        self.assertEqual(FT.sanitise_seed_tick(3, 141.8), 153.0)       # 17 % off: clamped to -10 %
        self.assertEqual(FT.sanitise_seed_tick(2, 176.0), 176.0)
        self.assertIsNone(FT.sanitise_seed_tick(2, None))
        import tempfile, json
        d = tempfile.mkdtemp()
        path = os.path.join(d, "flow_timing.json")
        with open(path, "w") as f:
            json.dump({"format": "flow-timing-1", "boards": {"21x14:L2": {"tick_ms": 124.9, "latency_ms": 94}}}, f)
        tm = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm.TICK_SEED_V18B = True
        tm.set_board(21, 14, 1)
        tm.set_board(21, 14, 2, now=50.0)
        self.assertEqual(tm.seed_tick_ms, 180.0)
        self.assertEqual(tm._tick_event_t, 50.0)                        # the level change is a tick event
        tm2 = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm2.set_board(21, 14, 1)
        tm2.set_board(21, 14, 2)
        self.assertEqual(tm2.seed_tick_ms, 124.9)                       # v18 took it as is

    def test_t2_no_lightning_tick_saved(self):
        import tempfile, json
        path = os.path.join(tempfile.mkdtemp(), "flow_timing.json")
        tm = FlowTiming(store=FlowTimingStore(path), use_store=True)
        tm.TICK_SEED_V18B = True
        tm.set_board(21, 14, 2)
        tm._tick, tm._dirty = 180.0, True
        tm.flush(1.0)
        tm.expect_speed(1.43, 2.0, 5.0)
        tm._dirty = True
        tm.flush(3.0)
        with open(path) as f:
            row = json.load(f)["boards"]["21x14:L2"]
        self.assertEqual(row["tick_ms"], 180.0)

    def test_t3_bayes_scale_cap_and_lead_min(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=174, seed_latency_ms=110)
        tm.LAT_BAYES_V18 = tm.BAYES_V18B = True
        tm._tick = 174.0
        for _ in range(30):
            tm._bayes.append((215.0, "late", 174.0))
        tm._bayes_update()
        self.assertGreater(tm.latency_ms, 220.0)                        # v18 capped at 220
        self.assertGreaterEqual(tm.lead_min_ms(), tm.latency_ms + 15.0 - 1e-6)
        tm.BAYES_V18B = False
        tm._bayes_update()
        self.assertLessEqual(tm.latency_ms, 220.0)
        self.assertLessEqual(tm.lead_min_ms(), 0.95 * 174 + 1e-6)

    def test_t4_open_lead(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=180, seed_latency_ms=110)
        tm.LAT_BAYES_V18 = tm.LEAD_FIXED_V18B = True
        tm._tick = 180.0
        tm._lat_bayes = 100.0
        self.assertEqual(tm.lead_open_ms(), 180.0)
        tm._lat_bayes = 160.0
        self.assertEqual(tm.lead_open_ms(), 205.0)                      # a slow pipeline still lengthens it
        tm._tick = 126.0                                                # lightning: at most T + 40
        tm._lat_bayes = 100.0
        self.assertEqual(tm.lead_open_ms(), 166.0)
        tm.LEAD_FIXED_V18B = False
        tm._tick = 180.0
        self.assertEqual(tm.lead_open_ms(), 157.0)

    def test_s7_level_start_keeps_the_seed(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=190)
        tm.START_SEED_V18B = True
        tm._add_tick(140.0)                 # start transient: skipped
        tm._add_tick(145.0)
        self.assertIsNone(tm._tick)
        tm._add_tick(188.0)
        tm._add_tick(191.0)
        self.assertIsNone(tm._tick)         # two samples are not enough at a level start
        tm._add_tick(189.0)
        self.assertAlmostEqual(tm._tick, 189.0)
        tm2 = FlowTiming(use_store=False, seed_tick_ms=190)
        tm2._add_tick(140.0)
        tm2._add_tick(145.0)
        self.assertAlmostEqual(tm2._tick, 142.5)                        # v18: the transient became the tick


@v18_strategy      # v19: tests a v18.7 layer bypassed by Controller.FLOW_SIMPLE_V19
class FrozenEscapeOnly(unittest.TestCase):
    """Follow-up 4: while the display is frozen, a planned turn waits; escape keys still go out."""

    def test_planned_key_held(self):
        import test_flow_v18_integration as I
        switch(self, Controller, "FLOW_FROZEN_POCKET_V18D", False)      # v18.3 (C3): the UP 2 cells from the wall goes
        c, flags, reasons, keys = I.run_then_freeze()
        self.assertTrue(any("escape keys only" in r for r in reasons), reasons)
        self.assertNotIn(D.UP, keys)
        switch(self, Controller, "FLOW_FROZEN_ESCAPE_ONLY_V18B", False)
        c, flags, reasons, keys = I.run_then_freeze()
        self.assertIn(D.UP, keys)

    def test_escape_still_sent(self):
        # v18.2 (1c): the route's planned UP at the wall cell is the escape and goes out as a wall-timed turn
        switch(self, Controller, "FLOW_FROZEN_POCKET_V18D", False)      # v18.3 (C3) sends it earlier (pocket-timed)
        keys = FrozenFixes()._long_freeze(60)
        self.assertTrue(keys and "wall-timed turn" in keys[0][3] and keys[0][1] == D.UP, keys)
        switch(self, Controller, "FLOW_FROZEN_WALL_TURN_V18C", False)
        keys = FrozenFixes()._long_freeze(60)
        self.assertTrue(keys and "fatal cell" in keys[0][3], keys)


class FatalKeySanity(unittest.TestCase):
    """Follow-up 4: a fatal no-wait key equal to (or the reverse of) the heading our own seen turn gave is not sent."""

    def _dec(self):
        c = A.ctrl()
        st = A.gs(((20, 7), (19, 7), (18, 7)), heading=D.RIGHT)
        c._flow_ts_kept = (D.UP, (20, 7))
        return c._flow_fatal_turn(st, True, "x")

    def test_blocked(self):
        self.assertIsNone(self._dec())

    def test_switch_off(self):
        switch(self, Controller, "FLOW_FATAL_SANITY_V18B", False)
        self.assertIsNotNone(self._dec())


class UTurnChain(unittest.TestCase):
    """Follow-up 5 (routing.md M1): the core's chained second key of a U-turn pair is checked against the pending turn,
    not the drawn heading."""

    def _check(self, d, pend=D.UP):
        c = A.ctrl()
        st = A.gs(((5, 8), (6, 8), (7, 8)), heading=D.LEFT)
        c.timing.command_sent(pend, st, 1.0)
        c._flow_chain = (d, (5, 7))
        dec = Decision(Plan(d, ((5, 7),), "food at (6, 7) in 2 moves"), "Chained turn (core route) · food", True)
        return c._flow_no_reverse(dec, st)

    def test_uturn_second_key_sent(self):
        self.assertIs(self._check(D.RIGHT).plan.direction, D.RIGHT)

    def test_reverse_of_pending_blocked(self):
        self.assertIsNone(self._check(D.DOWN).plan)

    def test_switch_off(self):
        switch(self, Controller, "FLOW_UTURN_CHAIN_V18B", False)
        self.assertIsNone(self._check(D.RIGHT).plan)


class MissedMeal(unittest.TestCase):
    """Follow-up 6 (routing.md M4): a target declared eaten from the forecast body that is still on the board outside
    the forecast (the key landed late) makes the core replan at once, and the route goes back to it."""

    def _run(self):
        from arena_bot.flow_core import FlowCore
        c = FlowCore()
        food = [(8, 4), (18, 12)]
        c.decide(21, 14, [(5, 5), (4, 5), (3, 5)], "r", food=food, now=1.0)
        d2 = c.decide(21, 14, [(8, 4), (8, 5), (7, 5)], "u", food=food, now=1.2, pending=1)
        d3 = c.decide(21, 14, [(9, 5), (8, 5), (7, 5)], "r", food=food, now=1.4)
        return c, d2, d3

    def test_missed_meal_replans(self):
        c, d2, d3 = self._run()
        self.assertEqual(d2.replan, "target_eaten")
        self.assertEqual((d3.replan, d3.target), ("target_missed", (8, 4)))
        self.assertEqual(c.stats.get("missed_meals"), 1)

    def test_eaten_meal_forgotten(self):
        from arena_bot.flow_core import FlowCore
        c = FlowCore()
        c.decide(21, 14, [(5, 5), (4, 5), (3, 5)], "r", food=[(8, 4), (18, 12)], now=1.0)
        c.decide(21, 14, [(8, 4), (8, 5), (7, 5)], "u", food=[(8, 4), (18, 12)], now=1.2, pending=1)
        d = c.decide(21, 14, [(8, 3), (8, 4), (8, 5), (7, 5)], "u", food=[(18, 12), (2, 2)], now=1.4)
        self.assertNotEqual(d.replan, "target_missed")
        c.decide(21, 14, [(8, 2), (8, 3), (8, 4), (8, 5)], "u", food=[(18, 12), (2, 2)], now=3.0)
        self.assertIsNone(c._eaten)

    def test_switch_off(self):
        from arena_bot import flow_core
        switch(self, flow_core, "MISSED_MEAL_V18B", False)
        c, d2, d3 = self._run()
        self.assertNotEqual(d3.replan, "target_missed")


if __name__ == "__main__":
    unittest.main()
