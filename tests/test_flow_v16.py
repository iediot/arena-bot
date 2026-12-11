"""Snake v16: the tail phantom is not an obstacle, the first cell after a helmet wrap is timed by the tick clock,
no turn is sent before the target ahead is eaten, every turn key is safe one cell early, on time and one cell late,
the acknowledgement wait has a timeout and a reverse key is never sent. Each test fails with its switch off."""
import unittest
from dataclasses import replace
from types import SimpleNamespace as NS

from arena_bot.controller import Controller
from arena_bot.flow_planner import FlowPlanner
from arena_bot.flow_timing import FlowTiming
from arena_bot.model import Direction, GameState, Plan
from arena_bot.planner import advance

D = Direction


def gs(snake, food=(), obst=(), heading=None, wrap=False):
    return GameState(21, 14, tuple(map(tuple, snake)), frozenset(map(tuple, food)), frozenset(map(tuple, obst)),
                     heading, wrap)


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=None), input_delay_ms=0)
    c.timing.store = None
    return c


def ahead(st, d, cells):
    for _ in range(cells):
        r = advance(st, d, growth=1)
        st = replace(st, snake=r[0], food=st.food - {r[0][0]} if r[2] else st.food)
    return st


SWITCHES = [(Controller, "FLOW_TAIL_GHOST_V16"), (Controller, "FLOW_TARGET_FIRST"), (Controller, "FLOW_ROBUST_KEYS"),
            (Controller, "FLOW_NO_REVERSE"), (FlowTiming, "WRAP_TICK_CLOCK"), (FlowTiming, "ACK_TIMEOUT_V16"),
            (Controller, "FLOW_ROBUST_NO_OTHER"), (Controller, "FLOW_ROBUST_ONCE"), (FlowTiming, "STALL_V16D")]


class Base(unittest.TestCase):
    def setUp(self):
        self._saved = [(o, n, getattr(o, n)) for o, n in SWITCHES]

    def tearDown(self):
        for o, n, v in self._saved:
            setattr(o, n, v)


BARS_121629 = [(7, 0), (7, 1), (7, 2), (7, 3), (17, 5), (18, 5), (19, 5), (20, 5)]


class TailGhostTests(Base):
    # live v15 121629 at 233.499 s: the cell the tail had just left, (13,10), was an obstacle (body continuity); the
    # planner found "no move keeps the tail reachable" and went down into a dead end
    PREV = [(15, 11), (15, 12), (15, 13), (14, 13), (13, 13), (12, 13), (12, 12), (12, 11), (11, 11), (10, 11), (9, 11),
            (8, 11), (7, 11), (6, 11), (5, 11), (5, 10), (6, 10), (7, 10), (8, 10), (9, 10), (10, 10), (11, 10),
            (12, 10), (13, 10)]
    CUR = [(14, 11)] + PREV[:-1]

    def decide(self):
        c = ctrl()
        c.tracker = NS(last_detection=NS(items=(), barriers=tuple(BARS_121629), progress=0.0))
        c._flow_plan_state(gs(self.PREV, [(3, 13)], BARS_121629 + [(2, 10), (14, 10)], D.UP), {}, 233.323)
        st = c._flow_plan_state(gs(self.CUR, [(3, 13)], BARS_121629 + [(2, 10), (13, 10)], D.LEFT), {}, 233.499)
        return c, st, c._choose_flow(ahead(st, D.LEFT, 1))

    def test_live_121629_goes_up(self):
        c, st, plan = self.decide()
        self.assertNotIn((13, 10), st.obstacles)
        self.assertTrue(set(BARS_121629) <= st.obstacles)          # the bars stay
        self.assertIn((2, 10), st.obstacles)                        # an obstacle away from the tail stays
        self.assertEqual(plan.direction, D.UP, plan.reason)
        Controller.FLOW_TAIL_GHOST_V16 = False
        c, st, plan = self.decide()
        self.assertIn((13, 10), st.obstacles)
        self.assertEqual(plan.direction, D.DOWN)

    def test_rules(self):
        G = Controller._flow_ghosts
        snake = ((5, 5), (4, 5), (3, 5))
        prev = ((4, 5), (3, 5), (2, 5))
        self.assertEqual(G({(2, 5), (9, 9)}, snake, prev, {(2, 5): 0.0, (9, 9): 0.0}, 1.0, set()), {(2, 5)})
        self.assertEqual(G({(2, 5)}, snake, prev, {}, 1.0, {(2, 5)}), set())               # a barrier stays
        self.assertEqual(G({(2, 6)}, snake, None, {(2, 6): 0.9}, 1.0, set()), set())       # not next to the tail
        self.assertEqual(G({(3, 6)}, snake, None, {(3, 6): 0.9}, 1.0, set()), {(3, 6)})    # fresh, next to the tail
        self.assertEqual(G({(3, 6)}, snake, None, {(3, 6): 0.0}, 1.0, set()), set())       # seen for 1 s
        # a shorter body (recogniser truncation) keeps the cells it lost
        long_prev = ((4, 5), (3, 5), (2, 5), (2, 6), (2, 7))
        self.assertEqual(G({(2, 5), (2, 6)}, snake, long_prev, {}, 1.0, set()), set())


class WrapTimingTests(Base):
    def run_wrap(self):
        tm = FlowTiming(use_store=False)
        tm._tick = 180.0
        T = 0.18
        t = 10.0
        x = 16
        arrivals = []
        for i in range(6):                        # straight right along row 5; the head wraps from x=20 to x=0
            st = gs([(x, 5), ((x - 1) % 21, 5), ((x - 2) % 21, 5)], heading=D.RIGHT)
            pg = 0.0 if x == 0 else -0.4          # the wrapped head is drawn without a tween
            tm.observe(st, t + 0.05, progress=pg)
            arrivals.append(tm._arrival)
            x = (x + 1) % 21
            t += T
        return arrivals

    def test_post_wrap_cell_uses_the_tick_clock(self):
        a = self.run_wrap()                       # index 5 is the wrapped cell (x=0)
        self.assertAlmostEqual(a[5] - a[4], 0.18, delta=0.01)
        FlowTiming.WRAP_TICK_CLOCK = False
        a = self.run_wrap()
        self.assertGreater(abs(a[5] - a[4] - 0.18), 0.05)


TRIPLE_BODY = [(12, 13), (12, 0), (13, 0), (14, 0), (15, 0), (15, 13), (16, 13), (16, 0), (16, 1), (16, 2), (16, 3),
               (16, 4), (17, 4), (18, 4), (19, 4), (20, 4), (0, 4), (1, 4), (2, 4), (2, 5), (2, 6), (2, 7), (2, 8),
               (2, 9), (2, 10), (2, 11), (2, 12), (3, 12), (4, 12), (5, 12)]
BARS_121115 = [(14, 8), (14, 9), (14, 10), (14, 11), (14, 12), (17, 9), (18, 9), (19, 9)]


class TargetFirstTests(Base):
    # live v14 121115 at 224.80 s (helmet on): the head (12,13) moving up, the triple at (12,12) is the landing cell
    # of a key sent now; "left" for the next target landed one cell early and the snake missed the triple
    def test_live_121115_waits_for_the_triple(self):
        c = ctrl()
        items = {(12, 12): "triple"}
        st = gs(TRIPLE_BODY, [(6, 0)], BARS_121115 + [(5, 10), (5, 11)], D.UP, wrap=True)
        fc = ahead(st, D.UP, 1)
        why, _p = c._flow_key_gate(st, fc, D.UP, Plan(D.LEFT, (), "food"), items)
        self.assertIn("not eaten yet", why)
        far = ahead(fc, D.UP, 1)                  # one cell past the triple: the turn may go
        self.assertFalse(c._flow_target_hold(st, far, D.UP, items))
        Controller.FLOW_TARGET_FIRST = False
        why, _p = c._flow_key_gate(st, fc, D.UP, Plan(D.LEFT, (), "food"), items)
        self.assertNotIn("not eaten yet", why)


class RobustKeyTests(Base):
    # live v14 121115 at 225.88 s: heading right at the forecast cell (12,11), "down" into the triple (12,12); the
    # exit is a one-wide U between the bar (14,8)-(14,12) and the body. The key landed late at (13,11) and the snake
    # died in the dead end (13,12)-(13,13).
    BODY = [(11, 11), (10, 11), (10, 12), (10, 13), (11, 13), (12, 13), (12, 0), (13, 0), (14, 0), (15, 0), (15, 13),
            (16, 13), (16, 0), (16, 1), (16, 2), (16, 3), (16, 4), (17, 4), (18, 4), (19, 4), (20, 4), (0, 4), (1, 4),
            (2, 4), (2, 5), (2, 6), (2, 7), (2, 8), (2, 9), (2, 10)]

    def fc(self):
        st = gs(self.BODY, [(6, 0), (12, 12)], BARS_121115, D.RIGHT, wrap=True)    # the triple grows like food
        return st, ahead(st, D.RIGHT, 1)

    def test_live_121115_fragile_triple_exit(self):
        st, fc = self.fc()
        self.assertFalse(Controller._flow_robust_ok(fc, D.RIGHT, D.DOWN))
        c = ctrl()
        why, plan = c._flow_key_gate(st, fc, D.RIGHT, Plan(D.DOWN, (), "triple"), {})
        self.assertTrue(why or plan.direction != D.DOWN, (why, plan))
        Controller.FLOW_ROBUST_KEYS = False
        why, plan = c._flow_key_gate(st, fc, D.RIGHT, Plan(D.DOWN, (), "triple"), {})
        self.assertEqual((why, plan.direction), ("", D.DOWN))

    def test_open_board_key_passes(self):
        fc = gs([(10, 7), (9, 7), (8, 7)], [(15, 2)], heading=D.RIGHT)
        self.assertTrue(Controller._flow_robust_ok(fc, D.RIGHT, D.UP))


class AckAndReverseTests(Base):
    # live v14 120203 at 101.7 s (lightning): "up" in flight, a "down" went out, the game dropped it and the
    # controller waited for its acknowledgement for about 1 s while the snake ran into the top wall
    def test_reverse_key_is_not_sent(self):
        c = ctrl()
        st = gs([(5, 7), (6, 7), (7, 7)], heading=D.LEFT)
        c.timing._pending_dir = D.UP
        dec = c._flow_no_reverse(NS(plan=Plan(D.DOWN, (), "x"), changed=False), st)
        self.assertIsNone(dec.plan)
        ok = c._flow_no_reverse(NS(plan=Plan(D.UP, (), "x"), changed=False), st)
        self.assertEqual(ok.plan.direction, D.UP)
        Controller.FLOW_NO_REVERSE = False
        dec = c._flow_no_reverse(NS(plan=Plan(D.DOWN, (), "x"), changed=False), st)
        self.assertEqual(dec.plan.direction, D.DOWN)

    def test_ack_wait_times_out(self):
        tm = FlowTiming(use_store=False)
        tm._tick = 118.0                          # the lightning tick
        tm._latency = 109.0
        tm._pending_dir, tm._pending_time = D.DOWN, 101.887
        tm._planned_k = 2
        tm.last_horizon = 4
        self.assertTrue(tm.timed_out(101.887 + 0.6))
        FlowTiming.ACK_TIMEOUT_V16 = False
        self.assertFalse(tm.timed_out(101.887 + 0.6))


class RobustLoopTests(Base):
    # live v16 125200 (L2, length 3): the food (13,1) between the top wall and the bar (12,1)-(12,3). At (11,0)
    # heading up the only approach ("right" along the wall) fails the early landing; v16 sent "left" instead and
    # circled for ~900 frames. Closed loop with exact landings from the recorded state.
    BAR = [(12, 1), (12, 2), (12, 3)]

    def cells_to_eat(self, limit=40):
        c = ctrl()
        st = gs([(11, 1), (11, 2), (10, 2)], [(13, 1)], self.BAR, D.UP)
        for step in range(limit):
            r = advance(st, st.direction, growth=1)
            if r is None:
                return None
            fc = replace(st, snake=r[0], food=st.food - {r[0][0]} if r[2] else st.food)
            if r[2]:
                return step + 1
            plan = c._choose_flow(fc)
            d = plan.direction
            if d is not None and d != fc.direction:
                why, p2 = c._flow_key_gate(st, fc, fc.direction, plan, {})
                d = fc.direction if why else p2.direction
            st = replace(fc, direction=d or fc.direction)
        return None

    def test_live_125200_food_is_eaten(self):
        n = self.cells_to_eat()
        self.assertIsNotNone(n)
        self.assertLessEqual(n, 8)
        Controller.FLOW_ROBUST_NO_OTHER = Controller.FLOW_ROBUST_ONCE = False      # v16: the loop
        self.assertIsNone(self.cells_to_eat())

    def test_one_deferral_per_target(self):
        c = ctrl()
        st = gs([(10, 7), (9, 7), (8, 7)], [(15, 2)], heading=D.RIGHT)
        plan = Plan(D.UP, ((10, 6), (15, 2)), "food")
        self.assertFalse(c._flow_robust_relaxed(st, st, plan))
        c._flow_robust_refused[(15, 2)] = {(9, 7)}
        self.assertTrue(c._flow_robust_relaxed(st, st, plan))            # refused at another cell: released
        c._flow_robust_refused[(15, 2)] = {(10, 7)}
        self.assertFalse(c._flow_robust_relaxed(st, st, plan))           # same cell: still deferred
        c.flow_stalemate = 1
        self.assertTrue(c._flow_robust_relaxed(st, st, plan))            # stalemate: off


class StallTests(Base):
    # v16d: live v15 123213 (L5) stalls: frames keep coming while the head and its progress stay still (449.2-449.8 s),
    # or no frame comes for a while and the head then moved fewer cells than the clock says (283.5 s, across a
    # controller restart). Afterwards the tick estimate went 144 -> 131 -> 161 ms and two turns landed late.
    T = 0.15

    def timing(self):
        tm = FlowTiming(use_store=False, seed_tick_ms=150.0)
        tm._tick = 150.0
        return tm

    def feed(self, tm, t, x, pg):
        tm.observe(gs([(x, 5), (x - 1, 5), (x - 2, 5)], heading=D.RIGHT), t, progress=pg)

    def run_still(self):
        tm = self.timing()
        t, x = 10.0, 3
        for _ in range(6):                        # normal moves, two frames per cell
            self.feed(tm, t, x, -0.4)
            self.feed(tm, t + 0.075, x, 0.1)
            t += self.T
            x += 1
        tick0 = tm.tick_ms
        for k in range(6):                        # the head and its progress freeze for 0.36 s
            self.feed(tm, t + 0.06 * k, x - 1, 0.1)
        t += 0.36
        seen = tm.unreliable(t)
        out = [seen]
        for _ in range(3):                        # resume; the first moves after it come irregularly
            self.feed(tm, t, x, -0.4)
            t += 0.09
            x += 1
            out.append(tm.unreliable(t))
        return tm, tick0, out

    def test_still_stall(self):
        tm, tick0, flags = self.run_still()
        self.assertEqual(tm.stalls, 1)
        self.assertEqual(flags, [True, True, True, False])    # re-anchored after two moves
        self.assertAlmostEqual(tm.tick_ms, tick0, delta=1.0)    # no sample from the catch-up moves
        FlowTiming.STALL_V16D = False
        tm, tick0, flags = self.run_still()
        self.assertFalse(any(flags))
        self.assertEqual(tm.stalls, 0)

    def test_gap_stall_across_restart(self):
        tm = self.timing()
        t, x = 10.0, 3
        for _ in range(5):
            self.feed(tm, t, x, -0.4)
            t += self.T
            x += 1
        tm.reset_tracking()                       # live: a stop and a fresh controller during the stall
        self.feed(tm, t + 0.3, x + 1, -0.1)       # 0.45 s after the last move, only 2 cells further
        self.assertEqual(tm.stalls, 1)
        self.assertTrue(tm.unreliable(t + 0.3))
        c = ctrl()
        c.timing = tm
        self.assertTrue(c._flow_timing_suspect(t + 0.3))
        self.assertEqual(c.flow_suspect_why, "stall")
        tm2 = self.timing()                       # a plain capture gap: the head moved the full count
        for i in range(5):
            self.feed(tm2, 10.0 + i * self.T, 3 + i, -0.4)
        self.feed(tm2, 10.0 + 4 * self.T + 0.45, 10, -0.4)
        self.assertEqual(tm2.stalls, 0)

    def test_samples_before_the_stall_are_dropped(self):
        tm = self.timing()
        tm._sample_log.append((9.0, "tick", 150.0))
        tm._arr_samples.extend([150.0, 150.0, 120.0])
        row = {"result": "late"}
        tm.late = 1
        tm._sample_log.append((10.9, "tick", 120.0))
        tm._sample_log.append((10.95, "land", ("late", row)))
        tm._stall_begin(11.0, 11.3)               # the guard reaches 2 ticks (0.3 s) before the stall
        self.assertEqual(list(tm._arr_samples), [150.0, 150.0])
        self.assertEqual((tm.late, row["result"]), (0, "stall"))

    def test_ack_wait_holds_during_a_stall(self):
        tm = self.timing()
        tm._pending_dir, tm._pending_time = D.UP, 10.0
        tm.stall_active = True
        self.assertFalse(tm.timed_out(11.0))
        FlowTiming.STALL_V16D = False
        self.assertTrue(tm.timed_out(11.0))


class PlannerOffTests(unittest.TestCase):
    def test_planner_changes_ship_off(self):
        for name in ("ONE_TURN_ENTRY", "DOUBLE_TURN_COST", "TIGHT_COMMIT", "TIGHT_MIN_LEN_V16"):
            self.assertFalse(getattr(FlowPlanner, name), name)



# v17: these tests exercise the v12-v16 rules that remain as the fallback path; the core is off while they run
# (Controller.FLOW_CORE_V17). The v17 behaviour on the same live states is in test_flow_v17.py.
_CORE0 = None


def setUpModule():
    global _CORE0
    from arena_bot.controller import Controller as _C
    _CORE0 = _C.FLOW_CORE_V17
    _C.FLOW_CORE_V17 = False


def tearDownModule():
    from arena_bot.controller import Controller as _C
    _C.FLOW_CORE_V17 = _CORE0

if __name__ == "__main__":
    unittest.main()
