"""Turn pairs:
- flow_simple.FREE_PAIR_TP: a turn on the cell right after another turn (a 1-wide U-turn, a 1-cell step) is a legal
  route move, one pair at a time, never when the pair's copy one cell late is fatal (unless straight on from the first
  turn cell is fatal: the server holds the move there); among equally short routes the fewest pairs win. The planning
  state itself never starts a pair (``plan(pair_start=False)``).
- Controller.PAIR_CHAIN_TP: the pair's second key is tapped PAIR_CHAIN_MIN_S after the first while the first is in
  flight (a chained key: the game client sends it when the server confirms the first turn, so it acts on the next
  tick); never later than PAIR_CHAIN_MAX_T ticks after the first, never on a frozen frame.
Planner tests on synthetic boards; controller tests on synthetic frames: no Qt, no screen or keyboard I/O."""
from __future__ import annotations

import os
import random
import sys
import time
import unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True

from arena_bot import flow_simple as fs  # noqa: E402
from arena_bot.controller import Controller  # noqa: E402
from arena_bot.model import Direction as D, GameState  # noqa: E402

UP_BODY = [(10, 5), (10, 6), (10, 7), (10, 8)]          # heading up along column 10


def pin(tc, owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    tc.addCleanup(setattr, owner, name, old)


def moves_of(start, path):
    out, cur = [], start
    for c in path:
        out.append(next(k for k, v in fs.DIRS.items() if v == (c[0] - cur[0], c[1] - cur[1])))
        cur = c
    return out


def turn_steps(hd, mv):
    """indices of the moves that turn"""
    out, prev = [], hd
    for i, d in enumerate(mv):
        if d != prev:
            out.append(i)
        prev = d
    return out


def closed_loop_chained(body, hd, obstacles, food, steps, items=None, w=21, h=14, level=None):
    """Perfect execution as the controller does it: a pair planned at its first turn is executed whole (its second key
    is chained, no re-plan between the two turns). Returns (alive, eaten, why, moves)."""
    board = fs.Board(w, h, set(obstacles))
    body, food, grow, eaten, moves = tuple(body), list(food), 0, [], []
    items = dict(items or {})
    queued = None
    for k in range(steps):
        if queued is not None:
            d, queued = queued, None
        else:
            p = fs.plan(w, h, body, hd, obstacles=obstacles, food=food, items=items, grow=grow, level=level)
            if p.direction is None:
                return False, eaten, f"step {k}: no legal move ({p.reason})", moves
            d = p.direction
            mv = moves_of(body[0], p.path[:2])
            if len(mv) == 2 and d != hd and mv[1] != d:
                queued = mv[1]
        edible = {c: "food" for c in food}
        edible.update({c: kk for c, kk in items.items() if kk not in fs.OBSTACLE_KINDS})
        sim = fs.simulate(board, body, grow, [d], edible)
        if sim is None:
            return False, eaten, f"step {k}: collision {d} from {body[0]}", moves
        moves.append((body[0], d))
        body, grow, ate = sim
        hd = d
        for _, c, _k in ate:
            eaten.append(c)
            food = [x for x in food if x != c]
            items.pop(c, None)
    return True, eaten, "", moves


class PlannerPairs(unittest.TestCase):
    def test_defaults(self):
        self.assertTrue(fs.FREE_PAIR_TP)
        self.assertTrue(Controller.PAIR_CHAIN_TP)
        self.assertEqual(Controller.PAIR_CHAIN_MIN_S, 0.05)
        self.assertEqual(Controller.PAIR_CHAIN_MAX_T, 0.9)
        self.assertEqual(fs.MIN_TURN_GAP, 2)

    def test_one_wide_u_turn(self):
        # the user's case: up, one cell left, then down: 3 moves (v19.5: 2 cells left, 5 moves)
        p = fs.plan(21, 14, UP_BODY, "u", food=[(9, 7)])
        self.assertEqual(p.path, [(9, 5), (9, 6), (9, 7)], p.reason)
        pin(self, fs, "FREE_PAIR_TP", False)
        p0 = fs.plan(21, 14, UP_BODY, "u", food=[(9, 7)])
        self.assertEqual(len(p0.path), 5)
        self.assertEqual(p0.path[:2], [(9, 5), (8, 5)])           # the 2-wide U the user saw

    def test_one_cell_step(self):
        # an S step: right one cell, then on along the old heading (food one column over, behind a bar ahead)
        p = fs.plan(21, 14, UP_BODY, "u", food=[(11, 2)], obstacles=[(10, 3), (10, 2)])
        mv = moves_of(UP_BODY[0], p.path)
        self.assertEqual(mv[:2], ["r", "u"], p.reason)
        self.assertEqual(len(p.path), 4)

    def test_equal_length_prefers_no_pair(self):
        # up then left at the end, or left then up at once: equally short; the pair-free route is taken
        p = fs.plan(21, 14, UP_BODY, "u", food=[(9, 2)])
        mv = moves_of(UP_BODY[0], p.path)
        ts = turn_steps("u", mv)
        self.assertTrue(all(b - a >= 2 for a, b in zip(ts, ts[1:])), mv)
        self.assertEqual(len(p.path), 4)

    def test_late_copy_fatal_is_not_a_pair(self):
        # a bar at (9,4): the pair's copy one cell late ((10,4) then left into (9,4)) dies: no pair, the 2-wide U
        p = fs.plan(21, 14, UP_BODY, "u", food=[(9, 7)], obstacles=[(9, 4)])
        self.assertEqual(len(p.path), 5, p.reason)
        self.assertNotEqual(p.path[:2], [(9, 5), (9, 6)])

    def test_late_copy_into_own_body_is_not_a_pair(self):
        # the late copy's last cell is the snake's own body
        body = [(10, 5), (10, 6), (10, 7), (10, 8), (10, 9), (9, 9), (8, 9), (8, 8), (8, 7), (8, 6), (8, 5), (8, 4),
                (9, 4)]
        p = fs.plan(21, 14, body, "u", food=[(9, 7)])
        self.assertNotEqual(p.path[:2], [(9, 5), (9, 6)], p.reason)

    def test_straight_fatal_pair_needs_no_late_copy(self):
        # at the top wall the server holds the move until the first key arrives: the pair is legal even though its
        # late copy would leave the board
        body = [(10, 0), (10, 1), (10, 2), (10, 3)]
        p = fs.plan(21, 14, body, "u", food=[(9, 2)])
        self.assertEqual(p.path, [(9, 0), (9, 1), (9, 2)], p.reason)

    def test_helmet_wall_is_no_hold(self):
        # with the helmet on the wall wraps: no hold there, so the pair's late copy (off the board) counts
        # v19.9 tree (was v19.8, pair refused): WRAP_PAIR_V199 steps the late copy through the wrap ((10, 13), (9, 13),
        # (9, 0): free), so the pair is legal; without the helmet straight on is the wall (a hold, no late copy)
        body = [(10, 0), (10, 1), (10, 2), (10, 3)]
        old = fs.WRAP_PAIR_V199
        fs.WRAP_PAIR_V199 = False
        try:
            p = fs.plan(21, 14, body, "u", food=[(9, 2)], soft_walls=True)
        finally:
            fs.WRAP_PAIR_V199 = old
        self.assertNotEqual(p.path[:2], [(9, 0), (9, 1)], p.reason)
        if fs.WRAP_PAIR_V199:
            p = fs.plan(21, 14, body, "u", food=[(9, 2)], soft_walls=True)
            self.assertEqual(p.path[:2], [(9, 0), (9, 1)], p.reason)

    def test_planning_state_starts_no_pair(self):
        # the head just turned left at (11,5) (gap 1): its key went out unchained, so no back-to-back turn now
        body = [(10, 5), (11, 5), (11, 6), (11, 7)]
        p = fs.plan(21, 14, body, "l", food=[(10, 7)])
        self.assertNotEqual(p.direction, "d", p.reason)
        p2 = fs.plan(21, 14, body, "l", food=[(10, 7)], pair_start=True)
        self.assertEqual(p2.direction, "d", p2.reason)

    def test_gap_marker(self):
        self.assertEqual(fs._gap_after(2, "u", "l"), 1)           # a spaced turn
        self.assertEqual(fs._gap_after(1, "l", "d"), 0)           # a pair's second turn: no second pair
        self.assertEqual(fs._gap_after(0, "d", "d"), 2)           # one straight move later: a normal turn again
        self.assertEqual(fs._gap_after(1, "d", "d"), 2)
        pin(self, fs, "FREE_PAIR_TP", False)
        self.assertEqual(fs._gap_after(1, "l", "d"), 1)

    def test_property_one_pair_at_a_time_and_safe_late_copy(self):
        # random boards: every planned pair has a free late copy (or a fatal straight), no two pairs in a row
        rnd = random.Random(7)
        checked = pairs = 0
        for _ in range(160):
            bars = {(rnd.randrange(21), rnd.randrange(14)) for _ in range(rnd.randrange(0, 14))}
            x, y = rnd.randrange(2, 19), rnd.randrange(4, 10)
            body = [(x, y + i) for i in range(4)]
            if any(c in bars for c in body):
                continue
            food = (rnd.randrange(21), rnd.randrange(14))
            if food in bars or food in body:
                continue
            p = fs.plan(21, 14, body, "u", obstacles=bars, food=[food])
            if p.mode != "route":
                continue
            checked += 1
            board = fs.Board(21, 14, bars)
            free = fs._free_step(tuple(body), 0)
            cells = [body[0]] + list(p.path)
            mv = moves_of(body[0], p.path)
            ts = turn_steps("u", mv)
            for a, b in zip(ts, ts[1:]):
                if b - a == 1:
                    pairs += 1
                    c1, h0 = cells[a], ("u" if a == 0 else mv[a - 1])
                    self.assertTrue(fs._pair_ok(board, free, c1, h0, mv[a], mv[b], a + 2), (body, bars, food, mv))
            self.assertFalse(any(c - a == 2 and b - a == 1 for a, b, c in zip(ts, ts[1:], ts[2:])), mv)
        self.assertGreater(checked, 80)
        self.assertGreater(pairs, 5)

    def test_r2_pocket_left_with_chained_pairs(self):
        # live R2 L5 564.74 (test_flow_v191.R2Death): inside the pocket, food (2,12) one move away; executed as the
        # controller does (pairs chained), the snake eats it and gets out
        try:
            from test_flow_v191 import L5_BARS, R2Death
        except ImportError:
            self.skipTest("needs test_flow_v191 (local recordings)")
        pin(self, fs, "L5_LIGHTNING_V194", False)
        ok, eaten, why, moves = closed_loop_chained(R2Death.BODY_564, "d", L5_BARS, [(2, 12)], 100,
                                                    items={(19, 13): "speed"}, level=5)
        self.assertTrue(ok, why)
        self.assertIn((2, 12), eaten)

    def test_r2_food_in_pocket(self):
        try:
            from test_flow_v191 import L5_BARS, R2Death
        except ImportError:
            self.skipTest("needs test_flow_v191 (local recordings)")
        ok, eaten, why, moves = closed_loop_chained(R2Death.BODY_563, "l", L5_BARS, [(1, 12)], 100,
                                                    items={(19, 13): "speed"}, level=5)
        self.assertTrue(ok, why)
        self.assertIn((1, 12), eaten)

    @unittest.skipIf(os.environ.get("CI"), "wall-clock benchmark: shared CI runners are 2-4x slower than a desktop")
    def test_plan_time_recorded_like_state(self):
        # a 30-cell L5 body with two targets, as on the recorded frames (p99 there: see report)
        body = [(9, 10), (10, 10), (11, 10), (11, 9), (11, 8), (11, 7), (11, 6), (11, 5), (11, 4), (11, 3), (11, 2),
                (12, 2), (13, 2), (14, 2), (15, 2), (16, 2), (17, 2), (18, 2), (19, 2), (20, 2), (20, 3), (20, 4),
                (19, 4), (18, 4), (17, 4), (16, 4), (15, 4), (14, 4), (13, 4)]
        t0 = time.perf_counter()
        for _ in range(5):
            fs.plan(21, 14, body, "l", food=[(1, 12)], items={(19, 13): "speed", (4, 4): "extra10"}, level=5,
                    tick_s=0.15)
        self.assertLess((time.perf_counter() - t0) / 5 * 1000.0, 40.0)


# ---------------------------------------------------------------- controller

TICK = 0.15


def ctrl():
    c = Controller(None, kind="flow", tracker=NS(last_detection=NS(progress=0.0, head=NS(u=0.0, v=0.0))),
                   input_delay_ms=0)
    c.timing.store = None
    c.timing._tick = 150.0
    c.timing.level_samples = 50
    c._flow_v18a_switches()
    return c


def gs(snake, heading, food=(), obst=(), frozen=False):
    return GameState(21, 14, tuple(snake), frozenset(food), frozenset(obst), heading, display_frozen=frozen,
                     frozen_s=0.1 if frozen else 0.0)


def feed(c, st, now, pg=-0.25):
    c.tracker.last_detection = NS(progress=pg, head=NS(u=float(st.snake[0][0]), v=float(st.snake[0][1])))
    return c._process_observation(NS(state=st, reason="ok"), now)


def key_of(dec):
    return dec.plan.direction if dec.plan is not None and dec.plan.direction is not None and not dec.stop else None


def run_up(c, y0, y1, spawn_y, dt=0.035, obst_after=(), frozen_after_k1=False, gap_after_k1=None, t=10.0):
    """Frames up column 10 from (10,y0) to (10,y1), 4 frames a cell; a food spawns at (9, spawn_y + 1) (behind the
    drawn head) once the head reaches row spawn_y. Keys the controller returns are sent 12 ms later. Returns a log of
    (time, head, key, reason, retry)."""
    log = []
    k1_t = None
    for y in range(y0, y1 - 1, -1):
        for j in range(4):
            now = t + j * dt
            if k1_t is not None and gap_after_k1 is not None and now < k1_t + gap_after_k1:
                continue                                    # a stalled loop: no frame for a while after K1
            food = ((9, spawn_y + 1),) if y <= spawn_y else ((0, 0),)
            obst = obst_after if k1_t is not None else ()
            st = gs([(10, y + i) for i in range(4)], D.UP, food, obst,
                    frozen=frozen_after_k1 and k1_t is not None and j > 0)
            dec = feed(c, st, now, pg=-0.45 + 0.25 * j)
            k = key_of(dec)
            if k is not None:
                c.command_sent(k, now=now + 0.012)
                if k1_t is None:
                    k1_t = now + 0.012
            log.append((round(now, 3), (10, y), k, dec.reason or "", getattr(dec, "retry", False)))
        t += TICK
        if y == spawn_y - 2:
            break
    return log


class ChainedSecondKey(unittest.TestCase):
    def test_k2_chained_after_the_hold(self):
        c = ctrl()
        log = run_up(c, 12, 4, 8)
        keys = [x for x in log if x[2] is not None]
        self.assertGreaterEqual(len(keys), 2, log)
        k1, k2 = keys[0], keys[1]
        self.assertEqual(k1[2], D.LEFT)
        self.assertEqual(k2[2], D.DOWN)
        self.assertTrue(k2[3].startswith("Chained turn (turn pair) at (9, 7)"), k2[3])
        self.assertTrue(k2[4])                                     # retry: the dispatcher sends it whatever the heading
        dt = k2[0] - (k1[0] + 0.012)
        self.assertGreaterEqual(dt, Controller.PAIR_CHAIN_MIN_S - 1e-9)
        self.assertLess(dt, Controller.PAIR_CHAIN_MAX_T * TICK)
        waits = [x for x in log if k1[0] < x[0] < k2[0]]
        self.assertTrue(waits and all("waits for the first key's hold" in x[3] for x in waits), waits)
        t = c.timing
        self.assertEqual(t.pending_direction, D.LEFT)
        self.assertEqual(t.chained_direction, D.DOWN)
        self.assertEqual(t._chained_planned, (9, 7))
        self.assertEqual(c._v19_key, ("d", (9, 7)))
        self.assertEqual(c.flow_tp_chains, 1)
        after = [x for x in log if x[0] > k2[0]]
        self.assertTrue(after and "Waiting for visual turn acknowledgement" in after[0][3], after[:2])

    def test_switch_off_waits_for_the_ack(self):
        pin(self, Controller, "PAIR_CHAIN_TP", False)
        c = ctrl()
        log = run_up(c, 12, 4, 8)
        keys = [x for x in log if x[2] is not None]
        self.assertEqual(keys[0][2], D.LEFT)
        nxt = [x for x in log if keys[0][0] < x[0] <= keys[0][0] + 0.3]
        self.assertTrue(all(x[2] is None and "Waiting for visual turn acknowledgement" in x[3] for x in nxt), nxt)
        self.assertIsNone(c.timing.chained_direction)

    def test_too_late_after_k1_no_chain(self):
        # the loop stalls 0.2 s after K1 (more than PAIR_CHAIN_MAX_T ticks): the pair is dropped, no chained key
        c = ctrl()
        log = run_up(c, 12, 4, 8, gap_after_k1=0.2)
        keys = [x for x in log if x[2] is not None]
        self.assertEqual(keys[0][2], D.LEFT)
        self.assertFalse(any(x[3].startswith("Chained") for x in log), log)
        self.assertEqual(getattr(c, "flow_tp_late", 0), 1)
        self.assertIsNone(c.timing.chained_direction)

    def test_frozen_frame_no_chain(self):
        c = ctrl()
        log = run_up(c, 12, 4, 8, frozen_after_k1=True)
        self.assertFalse(any(x[3].startswith("Chained") for x in log), log)
        self.assertIsNone(c.timing.chained_direction)

    def test_new_obstacle_on_the_pair_no_chain(self):
        c = ctrl()
        log = run_up(c, 12, 4, 8, obst_after=((9, 7),))
        self.assertFalse(any(x[3].startswith("Chained") for x in log), log)

    def test_chain_promotes_and_lands(self):
        # frames that show both turns: the chained key is promoted when K1 lands and graded at (9,7); then no key
        # until the snake heads down, and the next plan does not start another pair
        c = ctrl()
        log = run_up(c, 12, 4, 8)
        keys = [x for x in log if x[2] is not None]
        t = log[-1][0] + TICK
        body = [(10, 7), (10, 8), (10, 9), (10, 10)]
        seq = [([(9, 7)] + body[:3], D.LEFT), ([(9, 8), (9, 7)] + body[:2], D.DOWN),
               ([(9, 9), (9, 8), (9, 7), (10, 7)], D.DOWN), ([(9, 10), (9, 9), (9, 8), (9, 7)], D.DOWN)]
        out = []
        for cells, hd in seq:
            for j in range(4):
                now = t + j * 0.035
                st = gs(cells, hd, ((3, 12),))
                dec = feed(c, st, now, pg=-0.45 + 0.25 * j)
                k = key_of(dec)
                if k is not None:
                    c.command_sent(k, now=now + 0.012)
                out.append((round(now, 3), cells[0], k, dec.reason or "", c.timing.pending_direction))
            t += TICK
        promoted = [x for x in out if x[4] == D.DOWN]
        self.assertTrue(promoted, out)
        self.assertGreaterEqual(c.timing.chain_hits + c.timing.hits, 1)
        before_down = [x for x in out if x[1] == (9, 7)]
        self.assertTrue(all(x[2] is None for x in before_down), before_down)


if __name__ == "__main__":
    unittest.main()
