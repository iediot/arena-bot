"""Snake v19: the simple planner (arena_bot/flow_simple.py) and its controller switch.

No Qt, no screen or keyboard I/O."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from arena_bot import flow_simple as fs  # noqa: E402


def turns_of(heading, moves):
    out, prev = [], heading
    for i, d in enumerate(moves):
        if d != prev:
            out.append(i)
        prev = d
    return out


def moves_of(start, cells):
    out, cur = [], start
    for c in cells:
        dx, dy = c[0] - cur[0], c[1] - cur[1]
        out.append({(0, -1): "u", (1, 0): "r", (0, 1): "d", (-1, 0): "l"}[(dx, dy)])
        cur = c
    return out


class ShortestPath(unittest.TestCase):
    def test_straight_line(self):
        p = fs.plan(21, 14, [(2, 2), (1, 2), (0, 2)], "r", food=[(6, 2)])
        self.assertEqual(p.direction, "r")
        self.assertEqual(p.mode, "route")
        self.assertEqual(len(p.path), 4)
        self.assertEqual(p.turns, 0)

    def test_shortest_around_a_bar(self):
        # bar between head and food: 2 extra moves at least, never more than the true shortest
        bar = [(5, y) for y in range(0, 5)]
        p = fs.plan(21, 14, [(2, 2), (1, 2)], "r", food=[(8, 2)], obstacles=bar)
        self.assertEqual(p.mode, "route")
        self.assertEqual(len(p.path), 6 + 2 * 3)      # down to row 5, across, back up to row 2
        self.assertTrue(all(c not in bar for c in p.path))

    def test_body_blocks_but_frees_with_time(self):
        # the snake's own tail lies across the way; the cell it leaves first is usable when the head gets there
        snake = [(3, 3), (3, 4), (4, 4), (5, 4), (6, 4), (7, 4), (7, 3), (7, 2)]
        p = fs.plan(12, 8, snake, "u", food=[(8, 3)])
        self.assertEqual(p.mode, "route")
        sim = fs.simulate(fs.Board(12, 8), tuple(snake), 0, moves_of(snake[0], p.path), {(8, 3): "food"})
        self.assertIsNotNone(sim)


class Order(unittest.TestCase):
    def test_powerup_before_food(self):
        # the food is 2 moves away, the extra10 8: the powerup is still first
        p = fs.plan(21, 14, [(5, 5), (4, 5)], "r", food=[(7, 5)], items={(5, 12): "extra10"})
        self.assertEqual(p.targets[0], (5, 12))
        self.assertEqual(p.kinds, ("extra10", "food"))

    def test_shortest_order_through_two_powerups(self):
        # a (3 moves) then b (2 more) then the food is shorter than b first
        items = {(8, 5): "triple", (10, 5): "shield"}
        p = fs.plan(21, 14, [(5, 5), (4, 5)], "r", food=[(15, 5)], items=items)
        self.assertEqual(p.targets, ((8, 5), (10, 5), (15, 5)))
        self.assertEqual(len(p.path), 10)

    def test_no_food_before_the_powerup_on_equal_paths(self):
        # heading down; a bar cell blocks the one-turn path; r r d d and d r r d are both 4 moves, 2 turns; the
        # first passes over the food: the second is taken
        p = fs.plan(21, 14, [(5, 5), (5, 4)], "d", food=[(6, 5)], items={(7, 7): "shield"}, obstacles=[(5, 7)])
        self.assertEqual(p.targets[0], (7, 7))
        self.assertEqual(p.path[:4], [(5, 6), (6, 6), (7, 6), (7, 7)])

    def test_expiring_powerup_skipped(self):
        p = fs.plan(21, 14, [(2, 2), (1, 2)], "r", food=[(4, 2)], items={(19, 12): "extra50"},
                    tick_s=0.15, life={(19, 12): 1.0})
        self.assertEqual(p.targets, ((4, 2),))


class Lightning(unittest.TestCase):
    def test_level5_lightning_is_an_obstacle(self):
        # the 2026-12-13 rule, kept behind flow_simple.L5_LIGHTNING_V194 = False (v19.4: the lightning is taken in L5;
        # tests/test_flow_v194.py L5Lightning)
        old, fs.L5_LIGHTNING_V194 = fs.L5_LIGHTNING_V194, False
        self.addCleanup(setattr, fs, "L5_LIGHTNING_V194", old)
        p = fs.plan(21, 14, [(2, 2), (1, 2)], "r", food=[(8, 2)], items={(5, 2): "speed"}, level=5)
        self.assertNotIn((5, 2), p.path)
        self.assertEqual(p.targets, ((8, 2),))

    def test_levels_1_to_4_take_the_lightning(self):
        for lv in (1, 2, 3, 4):
            p = fs.plan(21, 14, [(2, 2), (1, 2)], "r", food=[(8, 2)], items={(5, 9): "speed"}, level=lv)
            self.assertEqual(p.targets[0], (5, 9), lv)


class TailSafety(unittest.TestCase):
    # row 0 is a dead-end corridor (bar on row 1 from x=1), food at its end; a 10-long snake comes up column 0
    BAR = [(x, 1) for x in range(1, 8)]
    SNAKE = [(0, 2), (0, 3), (0, 4), (0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5), (6, 5)]

    def test_trap_rejected(self):
        p = fs.plan(8, 6, self.SNAKE, "u", food=[(7, 0)], obstacles=self.BAR)
        self.assertNotEqual(p.mode, "route")
        self.assertEqual(p.direction, "r")        # into the open area, not into the corridor

    def test_trap_is_unsafe_and_open_board_is_safe(self):
        b = fs.Board(8, 6, self.BAR)
        body = tuple([(7 - i, 0) for i in range(8)] + [(0, 1), (0, 2), (0, 3)])
        self.assertFalse(fs.is_safe(b, body, 0, "r", 2))
        self.assertTrue(fs.is_safe(fs.Board(21, 14), tuple(self.SNAKE), 0, "u", 2))

    def test_next_shortest_safe_plan(self):
        # the extra50 at the end of the dead-end corridor is never safe: the next plan (the food alone) is taken
        p = fs.plan(8, 6, self.SNAKE[:3], "u", food=[(4, 3)], items={(7, 0): "extra50"}, obstacles=self.BAR)
        self.assertEqual(p.mode, "route")
        self.assertEqual(p.targets, ((4, 3),))


def _closed_loop(body, hd, obstacles, food, steps, w=21, h=14, items=None):
    """Perfect execution of the planner for ``steps`` moves (no new food). Returns (alive, eaten cells, why)."""
    board = fs.Board(w, h, obstacles)
    body, food, grow, eaten = tuple(body), list(food), 0, []
    items = dict(items or {})
    for k in range(steps):
        p = fs.plan(w, h, body, hd, obstacles=obstacles, food=food, items=items, grow=grow)
        if p.direction is None:
            return False, eaten, f"step {k}: no legal move ({p.reason})"
        edible = {c: "food" for c in food}
        edible.update(items)
        sim = fs.simulate(board, body, grow, [p.direction], edible)
        if sim is None:
            return False, eaten, f"step {k}: collision {p.direction} from {body[0]} ({p.reason})"
        body, grow, ate = sim
        hd = p.direction
        for _, c, _k in ate:
            eaten.append(c)
            food = [x for x in food if x != c]
            items.pop(c, None)
    return True, eaten, ""


class OwnTrail(unittest.TestCase):
    """Sim seed 146, L2: the food inside a loop of the body. The tail check must not walk back over the cells the
    head itself just entered (they are body for the snake's length)."""

    def test_box_food_is_not_safe(self):
        sn = [(4, 0), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 5), (4, 5), (5, 5), (6, 5), (7, 5), (8, 5), (9, 5),
              (10, 5), (11, 5), (12, 5), (13, 5), (14, 5)]
        fc = [(6, 0), (5, 0)] + sn[:-2]
        obs = [(16, 1), (16, 5), (17, 1), (18, 1), (19, 1)]
        p = fs.plan(21, 14, fc, "r", obstacles=obs, food=[(4, 4)], gap=2)
        if (fs.FORCED_TURN_V191 or fs.FORCED_LAST_RESORT_V191) and p.mode == "route":
            # v19.1: with back-to-back turns where straight on is fatal, the corner food has a real way out: whatever
            # is planned must survive a closed loop (perfect execution) without walking over its own new trail
            self.assertTrue(_closed_loop(fc, "r", obs, [(4, 4)], 80)[0], p.reason)
        else:
            self.assertNotEqual(p.mode, "route", p.reason)


class Fallback(unittest.TestCase):
    def test_tail_follow_without_targets(self):
        snake = [(5, 5), (4, 5), (3, 5), (3, 6), (4, 6), (5, 6), (6, 6)]
        p = fs.plan(21, 14, snake, "r")
        self.assertIn(p.mode, ("tail", "room"))
        self.assertEqual(p.mode, "tail")
        self.assertIsNotNone(p.direction)

    def test_unreachable_food_follows_the_tail(self):
        box = [(10, 3), (11, 2), (12, 3), (11, 4)]
        p = fs.plan(21, 14, [(2, 2), (1, 2), (0, 2)], "r", food=[(11, 3)], obstacles=box)
        self.assertEqual(p.mode, "tail")


class TurnSpacing(unittest.TestCase):
    def test_no_back_to_back_when_an_equal_path_exists(self):
        # the last move was a turn (gap 1): r now would be a second turn on the next cell; u u r r is as short
        p = fs.plan(21, 14, [(3, 5), (2, 5), (1, 5)], "u", gap=1, food=[(5, 3)])
        self.assertEqual(p.direction, "u")
        self.assertEqual(len(p.path), 4)
        mv = moves_of((3, 5), p.path)
        t = turns_of("u", mv)
        self.assertTrue(all(b - a >= fs.MIN_TURN_GAP for a, b in zip(t, t[1:])))

    def test_back_to_back_pair_is_never_planned(self):
        self.addCleanup(setattr, fs, "FREE_PAIR_TP", fs.FREE_PAIR_TP)
        fs.FREE_PAIR_TP = False     # turnpair: the v19 rule (no turn pairs); pairs: tests/test_flow_turnpair.py
        # food diagonal: r then d on the next cell is 2 moves but needs two keys in flight
        p = fs.plan(21, 14, [(3, 3), (3, 4), (3, 5)], "u", food=[(4, 4)])
        mv = moves_of((3, 3), p.path)
        t = turns_of("u", mv)
        self.assertTrue(all(b - a >= fs.MIN_TURN_GAP for a, b in zip(t, t[1:])), mv)
        self.assertGreater(len(p.path), 2)

    def test_late_tolerant_turn_on_equal_paths(self):
        self.addCleanup(setattr, fs, "FREE_PAIR_TP", fs.FREE_PAIR_TP)
        fs.FREE_PAIR_TP = False     # turnpair: the v19 rule (no turn pairs); pairs: tests/test_flow_turnpair.py
        # at the top wall: left or right then down, same length and turns; right turns where straight on is the wall
        snake = [(18, 0), (18, 1), (18, 2)]
        p = fs.plan(21, 14, snake, "u", gap=2, food=[(18, 13)])
        mv = moves_of((18, 0), p.path)
        self.assertEqual(mv[0], "l")


class V187Death(unittest.TestCase):
    """L5 576.25 s, the key lands at (18,10) heading r."""
    SN = [(17, 10), (16, 10), (15, 10), (14, 10), (14, 9), (13, 9), (12, 9), (12, 8), (12, 7), (12, 6), (12, 5),
          (12, 4), (12, 3), (12, 2), (12, 1), (11, 1), (10, 1), (9, 1), (8, 1), (7, 1), (6, 1), (5, 1), (5, 2),
          (5, 3), (5, 4), (5, 5), (5, 6), (4, 6), (3, 6), (2, 6), (1, 6), (0, 6), (0, 7), (0, 8), (0, 9), (0, 10),
          (0, 11), (0, 12), (1, 12), (2, 12), (3, 12), (4, 12), (5, 12), (6, 12), (7, 12), (8, 12), (9, 12),
          (10, 12), (11, 12), (12, 12), (13, 12), (14, 12), (15, 12), (16, 12), (17, 12), (18, 12), (19, 12),
          (19, 11), (19, 10), (19, 9), (19, 8), (19, 7), (18, 7)]
    BARS = [(2, 8), (2, 9), (2, 10), (9, 11), (10, 11), (11, 11), (14, 8), (15, 1), (15, 2), (15, 3), (15, 8),
            (16, 8)]

    def test_no_pocket_pair(self):
        self.addCleanup(setattr, fs, "FREE_PAIR_TP", fs.FREE_PAIR_TP)
        fs.FREE_PAIR_TP = False     # turnpair: the v19 rule (no turn pairs); pairs: tests/test_flow_turnpair.py
        fc = [(18, 10)] + self.SN[:-1]
        p = fs.plan(21, 14, fc, "r", obstacles=self.BARS, food=[(10, 8)], items={(16, 13): "extra10"}, level=5)
        self.assertEqual(p.direction, "u")          # v18.7 planned d here, then l on the next cell (fatal pocket)
        mv = moves_of((18, 10), p.path)
        t = turns_of("r", mv)
        self.assertTrue(all(b - a >= fs.MIN_TURN_GAP for a, b in zip(t, t[1:])))
        sim = fs.simulate(fs.Board(21, 14, self.BARS), tuple(fc), 0, mv,
                          {(10, 8): "food", (16, 13): "extra10"})
        self.assertIsNotNone(sim)


class Switch(unittest.TestCase):
    def test_defaults(self):
        from arena_bot import appinfo
        from arena_bot.controller import Controller
        self.assertTrue(Controller.FLOW_SIMPLE_V19)
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5, v19.4, v19.3, v19.2, v19.1)
        self.assertIn("snake v19", appinfo.version_line())


if __name__ == "__main__":
    unittest.main()
