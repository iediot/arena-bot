"""v19.7:
- N1 Controller.FLOW_ADOPT_V197 (read by runtime.ContinuousController): a plan-less, non-stop probe replan keeps
  valid_frames, so the first level-start turn is sent on the frame it is decided (live 192713 at 64.585: decided, never
  sent). Snake only: a maze probe keeps the old rule.
- N2 Controller.FOOD_TAIL_HOLD_V197: the food beside the tail read as the drawn tail is kept as food for up to 0.3 s and
  the extra ring is dropped from the body (live 192147, 314.08-314.25).
- N3 Controller.LATE_FATAL_GUARD_V197: a late-fatal turn whose lead is short of its target by more than a frame is not
  sent when a replan without that turn goes straight on (or turns the other way with free late and early landings) at
  most 10 moves longer (live 192147 at 314.279 'u' into the bar (14,8); 172405 at 370.703 'l' into (14,3)).
The states are the recorded frames of those rounds (rounded to the recorder's fields). No Qt, no screen or keyboard."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot import appinfo  # noqa: E402
from arena_bot import flow_simple as fs  # noqa: E402
from arena_bot.controller import Controller, Decision  # noqa: E402
from arena_bot.dispatch import should_send  # noqa: E402
from arena_bot.model import Direction as D, GameState, Plan  # noqa: E402
from arena_bot.runtime import ContinuousController  # noqa: E402

DIRS = {"u": D.UP, "d": D.DOWN, "l": D.LEFT, "r": D.RIGHT}


def pin(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


class Tracker:
    def __init__(self):
        self.obs = None
        self.last_detection = None

    def observe(self, frame, timestamp=None):
        return self.obs

    def reset(self):
        pass


class Defaults(unittest.TestCase):
    def test_switches_and_tag(self):
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7)
        self.assertTrue(Controller.FLOW_ADOPT_V197)
        self.assertTrue(Controller.FOOD_TAIL_HOLD_V197)
        self.assertEqual(Controller.V197_FOOD_TAIL_S, 0.3)
        self.assertTrue(Controller.LATE_FATAL_GUARD_V197)
        self.assertEqual(Controller.V197_GUARD_EXTRA, 10)
        self.assertTrue(fs.FREE_PAIR_TP)
        self.assertTrue(Controller.PAIR_CHAIN_TP)          # never FREE_PAIR_TP without the chained second key
        self.assertFalse(fs.PAIR_TAIL_TP)


# ------------------------------------------------------------------------------------------------- N1
# 20261215T192713 L2 start (board back at 63.226 after the banner): a length-1 snake moving right along row 6, the
# food (12, 5), the level's bar (10, 10..13). Frames (t, head x, progress); the recorder logs some frames twice.
L2_FOOD = (12, 5)
L2_BARS = ((10, 10), (10, 11), (10, 12), (10, 13))
L2_FRAMES = [
    (63.226, 5, -0.08), (63.273, 5, -0.08), (63.273, 5, -0.08), (63.308, 5, -0.08), (63.342, 5, -0.08),
    (63.342, 5, -0.08), (63.442, 5, -0.08), (63.475, 5, -0.08), (63.475, 5, -0.08), (63.509, 5, 0.03),
    (63.542, 5, 0.14), (63.542, 5, 0.14), (63.575, 5, 0.31), (63.607, 5, 0.41), (63.607, 5, 0.41),
    (63.64, 6, -0.46), (63.673, 6, -0.32), (63.673, 6, -0.32), (63.707, 6, -0.19), (63.741, 6, -0.04),
    (63.741, 6, -0.04), (63.775, 6, 0.16), (63.808, 6, 0.28), (63.808, 6, 0.28), (63.842, 6, 0.46),
    (63.951, 7, -0.05), (63.951, 7, -0.05), (63.983, 7, 0.12), (64.017, 7, 0.4), (64.017, 7, 0.4),
    (64.115, 8, 0.23), (64.15, 9, -0.48), (64.15, 9, -0.48), (64.184, 9, -0.21), (64.217, 9, 0.02),
    (64.217, 9, 0.02), (64.25, 9, 0.11), (64.297, 9, 0.34), (64.297, 9, 0.34), (64.327, 9, 0.48),
    (64.36, 10, -0.38), (64.36, 10, -0.38), (64.585, 11, -0.12), (64.623, 11, -0.03), (64.623, 11, -0.03),
    (64.649, 11, 0.07), (64.683, 11, 0.25), (64.683, 11, 0.25), (64.714, 11, 0.31), (64.75, 12, -0.45),
    (64.75, 12, -0.45), (64.781, 12, -0.19)]


def run_l2_start():
    """The recorded frames through the live runtime, suspended at the level banner as live. Returns the keys sent
    (t, dir, head) and the last runtime decision reasons."""
    tr = Tracker()

    def make():
        c = Controller(None, kind="flow", tracker=tr, input_delay_ms=0)
        c.timing.store = None
        return c
    cc = ContinuousController(make)
    cc.suspend("Level banner", now=62.4)
    keys = []
    for t, x, pg in L2_FRAMES:
        st = GameState(21, 14, ((x, 6),), frozenset({L2_FOOD}), frozenset(L2_BARS), D.RIGHT, False, timestamp=t)
        tr.last_detection = NS(progress=pg, items=tuple((c, "barrier") for c in L2_BARS), head=NS(u=float(x), v=6.0),
                               rings=[])
        tr.obs = NS(state=st, reason="ok")
        for c in (cc.active, cc.probe):
            if c is not None:
                c.flow_hud_hint = {"score": 97, "level": 2, "time_left": None, "hud_live": True}
        dec = cc.process(None, now=t)
        if not dec.stop and should_send(cc, dec) and dec.plan is not None and dec.plan.direction is not None:
            keys.append((t, dec.plan.direction, (x, 6)))
            cc.command_sent(dec.plan.direction, now=t + 0.035)
    return keys


class FlowAdopt(unittest.TestCase):
    def test_level_start_turn_is_sent_on_its_frame(self):
        keys = run_l2_start()
        self.assertTrue(keys, keys)
        self.assertEqual(keys[0], (64.585, D.UP, (11, 6)))      # live: decided at 64.585, never sent

    def test_switch_off_loses_the_turn(self):
        pin(self, Controller, "FLOW_ADOPT_V197", False)
        keys = run_l2_start()
        self.assertFalse([k for k in keys if k[0] <= 64.6], keys)

    def _fake(self, kind, plans):
        class Probe:
            FLOW_ADOPT_V197 = True

            def __init__(self):
                self.kind = kind
                self.state = NS(snake=((1, 1),), width=21, height=14, confidence=1.0)
                self.timing = None
                self.period = None
                self.tracker = None
                self.seq = list(plans)

            def process(self, frame, now=None):
                return self.seq[0]

            def replan_current(self, now=None):
                return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]

            def command_sent(self, d, now=None):
                pass
        return Probe

    def test_plan_less_replans_keep_valid_frames_flow_only(self):
        hold = Decision(None, "Level start: no key until the head moves", False)
        for kind, kept in (("flow", True), ("maze", False)):
            Probe = self._fake(kind, [hold] * 6)
            cc = ContinuousController(Probe)
            cc._new_board = lambda state: False
            cc._scene = lambda state: None
            cc.suspend("Level banner", now=0.0)
            for i in range(4):
                cc.process(None, now=1.0 + 0.033 * i)
            self.assertTrue(cc.recovering)
            self.assertEqual(cc.valid_frames >= 2, kept, (kind, cc.valid_frames))

    def test_first_plan_frame_adopts(self):
        # the probe's frames: three plan-less decisions, then a key: the runtime adopts on the key's first frame
        hold = Decision(None, "Straight · food", False)
        key = Decision(Plan(D.UP, ((1, 0),), "food"), "food", False)
        for on in (True, False):
            Probe = self._fake("flow", [hold, hold, hold, key])
            Probe.FLOW_ADOPT_V197 = on
            cc = ContinuousController(Probe)
            cc._new_board = lambda state: False
            cc._scene = lambda state: None
            cc.suspend("Level banner", now=0.0)
            first_key_frame = adopted = None
            for i in range(8):
                pr = cc.probe
                if first_key_frame is None and pr is not None and pr.seq[0] is key:
                    first_key_frame = i
                out = cc.process(None, now=1.0 + 0.033 * i)
                if not cc.recovering:
                    adopted = i
                    break
            self.assertIsNotNone(adopted)
            self.assertEqual(out.plan.direction, D.UP)
            self.assertTrue(out.reason.startswith("Resumed"), out.reason)
            if on:
                self.assertEqual(adopted, first_key_frame, (adopted, first_key_frame))
            else:
                self.assertGreater(adopted, first_key_frame)    # the old rule: a frame of the key's own counted out


# ------------------------------------------------------------------------------------------------- N2
# 20261215T192147 L4: the food (11, 2) beside the tail (10, 2) is drawn as one more ring from 314.082 to 314.249 and is
# missing from the food list; at 314.249 the misread chain has moved on with the snake (tail (10, 2), the true tail
# (10, 3)) and the ring sprite left on (11, 2) reads as an obstacle.
FT_BARS = ((9, 9), (9, 10), (9, 11), (9, 12), (14, 2), (14, 8), (15, 2), (15, 8), (16, 2), (16, 8), (17, 2), (17, 8))
S_314049 = ((11, 9), (10, 9), (10, 8), (10, 7), (10, 6), (10, 5), (10, 4), (10, 3), (10, 2))
FT_FRAMES = [
    (314.049, S_314049, ((11, 2),), ()),
    (314.082, S_314049 + ((11, 2),), (), ()),
    (314.116, S_314049 + ((11, 2),), (), ()),
    (314.215, S_314049 + ((11, 2),), (), ()),
    (314.249, ((12, 9),) + S_314049, (), ((11, 2),)),
    (314.279, ((12, 9),) + S_314049[:-1], ((11, 2),), ()),
]


def ft_state(snake, food, extra_obs=()):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(FT_BARS) | frozenset(extra_obs), D.RIGHT, False)


class FoodTailHold(unittest.TestCase):
    def setUp(self):
        self.c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)

    def test_recorded_episode(self):
        out = [(t, self.c._v197_food_tail(ft_state(sn, fd, ob), t)) for t, sn, fd, ob in FT_FRAMES]
        for t, st in out:
            if t == 314.279:
                self.assertEqual(len(st.snake), 9)
                self.assertIsNone(self.c._v197_ft_held)            # the food is drawn again: released
            else:
                self.assertEqual(len(st.snake), 9, (t, st.snake))    # the true length all along
                self.assertIn((11, 2), st.food, t)
                self.assertNotIn((11, 2), st.obstacles, t)
                self.assertNotIn((11, 2), st.snake, t)
        self.assertEqual(out[4][1].snake[-1], (10, 3))
        self.assertEqual(self.c.flow_v197_food_tail_eps, 1)

    def test_hold_runs_out(self):
        c = self.c
        c._v197_food_tail(ft_state(S_314049, ((11, 2),)), 10.0)
        st = c._v197_food_tail(ft_state(S_314049 + ((11, 2),), ()), 10.03)
        self.assertEqual(len(st.snake), 9)
        st = c._v197_food_tail(ft_state(S_314049 + ((11, 2),), ()), 10.03 + Controller.V197_FOOD_TAIL_S + 0.01)
        self.assertEqual(len(st.snake), 10)
        self.assertNotIn((11, 2), st.food)

    def test_a_real_meal_is_not_held(self):
        # the head eats the food: no hold (the food cell is the head, not the tail)
        c = self.c
        body = ((10, 3), (10, 4), (10, 5), (10, 6))
        c._v197_food_tail(ft_state(body, ((10, 2),)), 5.0)
        st = c._v197_food_tail(ft_state(((10, 2),) + body, ()), 5.03)
        self.assertEqual(len(st.snake), 5)
        self.assertIsNone(c._v197_ft_held)

    def test_tail_that_was_body_is_not_food(self):
        # the drawn tail cell was body on the last frame (a food never there): nothing held
        c = self.c
        c._v197_food_tail(ft_state(S_314049, ((3, 3),)), 1.0)
        st = c._v197_food_tail(ft_state(((12, 9),) + S_314049[:-1], ((3, 3),)), 1.03)
        self.assertEqual(len(st.snake), 9)
        self.assertIsNone(c._v197_ft_held)

    def test_plan_keeps_the_target(self):
        # the planner on the misread frame 314.082 vs the held one
        raw = ft_state(S_314049 + ((11, 2),), ())
        p_raw = fs.plan(21, 14, raw.snake, "r", obstacles=FT_BARS, food=list(raw.food), level=4, tick_s=0.16)
        self.c._v197_food_tail(ft_state(S_314049, ((11, 2),)), 314.049)
        held = self.c._v197_food_tail(raw, 314.082)
        p = fs.plan(21, 14, held.snake, "r", obstacles=FT_BARS, food=list(held.food), level=4, tick_s=0.16)
        self.assertIn("no target", p_raw.reason)
        self.assertEqual(p.targets[:1], ((11, 2),), p.reason)

    def test_controller_switch(self):
        def feed(c):
            for t, sn, fd, ob in FT_FRAMES[:3]:
                st = ft_state(sn, fd, ob)
                c.tracker.last_detection = NS(progress=0.0, head=NS(u=float(sn[0][0]), v=float(sn[0][1])))
                c._process_observation(NS(state=st, reason="ok"), t)
            return getattr(c, "flow_v197_food_tail", 0)
        on = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
        on.timing.store = None
        self.assertGreaterEqual(feed(on), 2)
        pin(self, Controller, "FOOD_TAIL_HOLD_V197", False)
        off = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
        off.timing.store = None
        self.assertEqual(feed(off), 0)


# --------------------------------------------------------------------------- turn pairs: stale chain flight
class ChainFlightExpires(unittest.TestCase):
    def test_landed_chain_does_not_block_later_keys(self):
        # sim seed 128 L2 (first v19.7 sim): the record of a chained 'l' (turn pair K2) stayed 6 s after it landed and
        # _flow_no_reverse blocked every 'r' after it; the snake ran into the top wall. With no key in flight the
        # v19 decision drops the record.
        from test_flow_turnpair import ctrl, gs, feed
        c = ctrl()
        c._flow_chain_flight = (D.LEFT, 1.0)
        feed(c, gs([(10, 5), (10, 6), (10, 7), (10, 8)], D.UP, ((15, 5),)), 7.0)
        self.assertIsNone(c._flow_chain_flight)
        pin(self, Controller, "PAIR_CHAIN_TP", False)       # v19.6 path untouched (it never chains)
        c2 = ctrl()
        c2._flow_chain_flight = (D.LEFT, 1.0)
        feed(c2, gs([(10, 5), (10, 6), (10, 7), (10, 8)], D.UP, ((15, 5),)), 7.0)
        self.assertEqual(c2._flow_chain_flight, (D.LEFT, 1.0))


# ------------------------------------------------------------------------------------------------- N3
class Timing:
    def __init__(self, lead, target=197.0, frame=33.0):
        self.last_lead_ms = lead
        self._target = target
        self.frame_ms = frame

    def lead_target_ms(self, wall_ahead=False, early_fatal=False, late_fatal=False):
        return self._target


# 192147 at 314.279: the forecast (the head one cell on, at the turn cell (13, 9)); 'u' lands one cell late at (14, 9)
# and turns into the bar (14, 8). Lead 130 ms, late-fatal target 197 ms.
F_314279 = ((13, 9), (12, 9), (11, 9), (10, 9), (10, 8), (10, 7), (10, 6), (10, 5), (10, 4))
# 172405 at 370.703 (L4, helmet window): 'l' at (15, 4) lands late at (15, 3) into the bar (14, 3). Lead 158 ms.
F_370703 = ((15, 4), (15, 5), (15, 6), (15, 7), (15, 8), (15, 9), (15, 10), (15, 11), (15, 12), (15, 13), (14, 13),
            (13, 13), (13, 12), (13, 11), (13, 10), (13, 9), (13, 8), (13, 7))
OBS_370703 = ((4, 10), (4, 11), (4, 12), (4, 13), (14, 1), (14, 2), (14, 3), (16, 7), (17, 7), (18, 7))
ITS_370703 = {(4, 10): "barrier", (4, 13): "barrier", (17, 8): "unknown", (18, 7): "barrier", (16, 7): "barrier",
              (17, 7): "barrier", (14, 1): "barrier", (4, 11): "barrier", (14, 2): "barrier", (12, 6): "extra50",
              (4, 12): "barrier", (14, 3): "barrier"}


class LateFatalGuard(unittest.TestCase):
    def guard(self, fb, hd, obs, foods, its, lead, soft=False, level=4, tick=0.16):
        c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
        c.timing = Timing(lead)
        wb = fs.Board(21, 14, set(obs) | {k for k, v in its.items() if v in fs.OBSTACLE_KINDS})
        p = fs.plan(21, 14, fb, hd, gap=2, obstacles=obs, food=foods, items=its, level=level, tick_s=tick,
                    soft_walls=soft)
        nxt = wb.step(fb[0], hd)
        late = wb.step(nxt, p.direction)
        self.assertTrue(late is None or late in obs)           # the recorded late-fatal turn
        g = c._v197_late_guard(p, fb, hd, 2, nxt, wb, 0, False, 21, 14, frozenset(obs), foods, its, level, 0, False,
                               tick, {}, soft, None, frozenset(), False, False)
        return p, g, c

    def test_192147_other_turn_instead(self):
        p, g, c = self.guard(F_314279, "r", FT_BARS, [(11, 2)], {}, 130.0)
        self.assertEqual(p.direction, "u")
        self.assertIsInstance(g, fs.SimplePlan)
        self.assertEqual(g.direction, "d", g.reason)            # (14, 10) under the late landing is free
        self.assertIn("Late-fatal guard (v19.7)", g.reason)
        self.assertLessEqual(len(g.path[:g.path.index((11, 2)) + 1]), p.path.index((11, 2)) + 1 + 10)
        self.assertEqual(c.flow_v197_guard_swaps, 1)

    def test_192147_lead_on_target_sends(self):
        p, g, c = self.guard(F_314279, "r", FT_BARS, [(11, 2)], {}, 180.0)      # >= 197 - 33
        self.assertIsNone(g)

    def test_172405_straight_on(self):
        p, g, c = self.guard(F_370703, "u", OBS_370703, [(19, 11)], ITS_370703, 158.0, soft=True)
        self.assertEqual(p.direction, "l", p.reason)
        self.assertIsInstance(g, Decision)
        self.assertIsNone(g.plan)
        self.assertIn("straight on", g.reason)
        self.assertEqual(c.flow_v197_guard_holds, 1)

    def test_longer_than_ten_moves_sends(self):
        pin(self, Controller, "V197_GUARD_EXTRA", 5)
        p, g, c = self.guard(F_314279, "r", FT_BARS, [(11, 2)], {}, 130.0)       # the 'd' route is +6
        self.assertIsNone(g)
        self.assertEqual(c.flow_v197_guard_sent, 1)

    def test_no_free_pairs_without_the_chained_key(self):
        # the planner's pair rule is off inside a decision while PAIR_CHAIN_TP is off, and restored after it
        from test_flow_turnpair import ctrl, gs, feed
        seen = []
        orig = fs.plan

        def spy(*a, **k):
            seen.append(fs.FREE_PAIR_TP)
            return orig(*a, **k)
        pin(self, fs, "plan", spy)
        pin(self, Controller, "PAIR_CHAIN_TP", False)
        c = ctrl()
        feed(c, gs([(10, 5), (10, 6), (10, 7), (10, 8)], D.UP, ((9, 7),)), 7.0)
        self.assertTrue(seen)
        self.assertFalse(any(seen))
        self.assertTrue(fs.FREE_PAIR_TP)

    def test_switch_off_in_the_decision(self):
        pin(self, Controller, "LATE_FATAL_GUARD_V197", False)
        self.assertFalse(Controller.LATE_FATAL_GUARD_V197)


if __name__ == "__main__":
    unittest.main()
