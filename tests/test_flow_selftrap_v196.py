"""v19.6s self-trap fix.

Every board below is a recorded planner input: the exact arguments the v19.5m3 controller passed to
``flow_simple.plan`` (open-loop controller replay of the recording, the forecast body included).
"""
import os
import sys
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from arena_bot import flow_simple as fs  # noqa: E402

W, H = 21, 14
BARS_L4 = [(2, 11), (2, 12), (2, 13), (14, 0), (14, 1), (14, 2), (14, 3), (14, 6), (14, 7), (14, 8), (14, 9), (14, 10)]

# 20261215T173553 (L4). 343.915: the drawn tail lagged a tick, the snake read 36 (it was 35) and the length estimate
# held the +1; the food (12, 11) is behind the tail. v19.5: "no route: most room (7 cells)" -> 'u' into the pocket
# (15..16, 7..10), dead 8 moves later. Straight on ('l') eats the food at the true length.
S_343915 = [(15, 11), (16, 11), (17, 11), (17, 10), (17, 9), (17, 8), (17, 7), (17, 6), (16, 6), (15, 6), (15, 5),
            (15, 4), (15, 3), (15, 2), (16, 2), (17, 2), (17, 3), (17, 4), (18, 4), (19, 4), (19, 5), (19, 6), (19, 7),
            (19, 8), (19, 9), (19, 10), (19, 11), (19, 12), (18, 12), (17, 12), (16, 12), (15, 12), (14, 12), (13, 12),
            (13, 11), (13, 10)]
# 343.885, one frame earlier, the true length (35)
S_343885 = S_343915[:-1]
# 341.474: the route to (12, 11). v19.5 planned 18 moves that enter (13, 11) at the exact tail time.
S_341474 = [(17, 2), (17, 3), (17, 4), (18, 4), (19, 4), (19, 5), (19, 6), (19, 7), (19, 8), (19, 9), (19, 10), (19, 11),
            (19, 12), (18, 12), (17, 12), (16, 12), (15, 12), (14, 12), (13, 12), (13, 11), (13, 10), (13, 9), (13, 8),
            (13, 7), (13, 6), (13, 5), (13, 4), (13, 3), (12, 3), (11, 3), (10, 3), (9, 3), (8, 3), (7, 3), (6, 3)]

# 20261215T134239 (L3) at 180.985: the food (20, 2) beside the tail was read as a ring (length 10, no food). v19.5:
# "no target: most room (1 cells)" -> 'l' into the 2-cell pocket (19, 4)-(19, 5), dead 2 moves later.
S_180985 = [(20, 4), (20, 5), (20, 6), (19, 6), (18, 6), (18, 5), (18, 4), (18, 3), (19, 3), (20, 3)]
ITEMS_180985 = {(12, 2): "barrier", (13, 2): "barrier", (14, 2): "barrier", (14, 5): "barrier", (15, 5): "barrier",
                (16, 5): "barrier", (5, 3): "freeze"}

# 20261215T134551 (L5, length 51) at 564.786, no target: straight on keeps the tail path only at the exact tail time
# (slack 0); down keeps it with 2 ticks to spare (the open rows 4..7). v19.5 went straight.
S_564786 = [(10, 3), (9, 3), (8, 3), (7, 3), (6, 3), (5, 3), (5, 2), (5, 1), (5, 0), (6, 0), (7, 0), (8, 0), (9, 0),
            (10, 0), (11, 0), (12, 0), (13, 0), (13, 1), (13, 2), (13, 3), (13, 4), (13, 5), (13, 6), (13, 7), (13, 8),
            (14, 8), (15, 8), (16, 8), (16, 9), (16, 10), (15, 10), (14, 10), (13, 10), (12, 10), (11, 10), (10, 10),
            (9, 10), (8, 10), (7, 10), (6, 10), (6, 9), (6, 8), (7, 8), (8, 8), (9, 8), (10, 8), (11, 8), (11, 7),
            (11, 6), (11, 5), (11, 4)]
ITEMS_564786 = {(12, 2): "barrier", (8, 11): "barrier", (9, 11): "barrier", (10, 11): "barrier", (12, 3): "barrier",
                (12, 4): "barrier", (12, 5): "barrier", (15, 7): "barrier", (15, 11): "barrier", (15, 12): "barrier",
                (15, 13): "barrier", (16, 7): "barrier", (17, 7): "barrier", (18, 7): "barrier", (19, 7): "barrier"}
OBS_564786 = [(12, 1), (12, 7), (7, 11)]


def _l4(snake, heading, food):
    return dict(width=W, height=H, snake=snake, heading=heading, gap=2, obstacles=[], food=food,
                items={c: "barrier" for c in BARS_L4}, level=4, grow=0, tick_s=0.157)


def _plan(st, **over):
    st = dict(st)
    st.update(over)
    return fs.plan(st.pop("width"), st.pop("height"), st.pop("snake"), st.pop("heading"), **st)


def _moves(start, path):
    out, cur = [], start
    for c in path:
        out.append(next(k for k, v in fs.DIRS.items() if (cur[0] + v[0], cur[1] + v[1]) == c))
        cur = c
    return out


class SelfTrapFlag(unittest.TestCase):
    def setUp(self):
        self.old = (fs.SELFTRAP_V196, fs.ROUTE_MARGIN, fs.SAFE_MARGIN)

    def tearDown(self):
        fs.SELFTRAP_V196, fs.ROUTE_MARGIN, fs.SAFE_MARGIN = self.old


class Live173553(SelfTrapFlag):
    def test_defaults(self):
        self.assertTrue(fs.SELFTRAP_V196)
        self.assertEqual((fs.ROUTE_MARGIN, fs.SAFE_MARGIN, fs.SLACK_MAX), (0, 1, 2))   # v19.6 ships ROUTE_MARGIN 0

    def test_phantom_length_keeps_straight_not_the_pocket(self):
        p = _plan(_l4(S_343915, "l", [(12, 11)]))
        self.assertEqual(p.direction, "l", p.reason)
        self.assertEqual(p.mode, "survive", p.reason)
        self.assertIn("one cell shorter", p.reason)

    def test_v195_behaviour_with_the_flag_off(self):
        fs.SELFTRAP_V196 = False
        p = _plan(_l4(S_343915, "l", [(12, 11)]))
        self.assertEqual(p.direction, "u")          # the live decision: into the pocket
        self.assertIn("most room", p.reason)

    def test_true_length_goes_straight(self):
        p = _plan(_l4(S_343885, "l", [(12, 11)]))
        self.assertEqual(p.direction, "l", p.reason)

    def test_route_survives_one_unseen_segment(self):
        # v19.5's 18-move route collides if the snake is one segment longer than seen; the v19.6s route does not
        board = fs.Board(W, H, BARS_L4)
        food = {(12, 11): "food"}
        fs.ROUTE_MARGIN = 1                     # the route margin itself (v19.6 ships 0; restored in tearDown)
        self.addCleanup(setattr, fs, "FREE_PAIR_TP", fs.FREE_PAIR_TP)
        fs.FREE_PAIR_TP = False     # v19.7 turnpair: v19.5's 18-move route is a spaced-turn route (pairs: 24 moves)
        for flag, collides in ((False, True), (True, False)):
            fs.SELFTRAP_V196 = flag
            p = _plan(_l4(S_341474, "u", [(12, 11)]))
            self.assertEqual(p.mode, "route", p.reason)
            mv = _moves(S_341474[0], p.path)
            k = p.path.index((12, 11)) + 1
            self.assertIsNotNone(fs.simulate(board, tuple(S_341474), 0, mv[:k], food))
            self.assertEqual(fs.simulate(board, tuple(S_341474), 1, mv[:k], food) is None, collides, (flag, p.reason))

    def test_end_check_keeps_the_margin(self):
        board = fs.Board(W, H, BARS_L4)
        p = _plan(_l4(S_341474, "u", [(12, 11)]))
        mv = _moves(S_341474[0], p.path)
        k = p.path.index((12, 11)) + 1
        fb, fg, _ = fs.simulate(board, tuple(S_341474), 0, mv[:k], {(12, 11): "food"})
        hd = mv[k - 1]
        gap = 1
        for d in reversed(mv[:k - 1]):
            if d != hd:
                break
            gap += 1
        self.assertIsNotNone(fs.tail_path(board, fb, fg + fs.SAFE_MARGIN, hd, min(gap, fs.MIN_TURN_GAP)))


class Live134239(SelfTrapFlag):
    def _st(self):
        return dict(width=W, height=H, snake=S_180985, heading="u", gap=2, obstacles=[], food=[],
                    items=ITEMS_180985, level=3, grow=0, tick_s=0.164, soft_walls=True)

    def test_food_read_as_tail_keeps_straight(self):
        p = _plan(self._st())
        self.assertEqual(p.direction, "u", p.reason)
        self.assertNotIn("(turn pair)", p.reason)

    def test_v195_turned_into_the_pocket(self):
        fs.SELFTRAP_V196 = False
        p = _plan(self._st())
        self.assertEqual(p.direction, "l")
        self.assertIn("most room", p.reason)


class Stretch134551(SelfTrapFlag):
    def _st(self):
        return dict(width=W, height=H, snake=S_564786, heading="r", gap=2, obstacles=OBS_564786, food=[],
                    items=ITEMS_564786, level=5, grow=0, tick_s=0.1425)

    def test_slack_per_move(self):
        board = fs.Board(W, H, set(OBS_564786) | set(ITEMS_564786))
        got = {}
        for d in "urd":
            b, g, _ = fs.simulate(board, tuple(S_564786), 0, [d], {})
            got[d] = fs.tail_slack(board, b, g, d, fs._gap_after(2, "r", d))[0]
        self.assertEqual(got, {"u": -1, "r": 0, "d": 2})

    def test_no_target_stretches_into_the_room(self):
        p = _plan(self._st())
        self.assertEqual(p.direction, "d", p.reason)
        self.assertEqual(p.mode, "tail")

    def test_v195_followed_the_tail_to_the_tick(self):
        fs.SELFTRAP_V196 = False
        self.assertEqual(_plan(self._st()).direction, "r")


class SurvivalWalk(unittest.TestCase):
    def test_pocket_walk_is_bounded_by_the_pocket(self):
        # a 2 x 4 pocket entered at its top: with turns 2 apart there is no U-turn in a 2-wide pocket, so the
        # longest legal walk is down 3, right 1 (the v19.1 move rules, which the walk shares with the routes)
        free = {(x, y) for x in (3, 4) for y in range(4, 8)}
        board = fs.Board(W, H, [(x, y) for x in range(W) for y in range(H) if (x, y) not in free])
        mv, cl = fs.survival_walk(board, ((3, 4),), 0, "d", 2, cap=30)
        self.assertEqual(mv, ["d", "d", "d", "r"])
        self.assertEqual(len(set(cl)), len(cl))
        # 3 wide: the snake can wind; still bounded by the 12 cells
        free = {(x, y) for x in (3, 4, 5) for y in range(4, 8)}
        board = fs.Board(W, H, [(x, y) for x in range(W) for y in range(H) if (x, y) not in free])
        mv, cl = fs.survival_walk(board, ((3, 4),), 0, "d", 2, cap=30)
        self.assertLessEqual(len(mv), 11)
        self.assertGreaterEqual(len(mv), 7)

    def test_open_board_reaches_the_cap(self):
        board = fs.Board(W, H)
        body = tuple((10 - i, 7) for i in range(12))
        mv, cl = fs.survival_walk(board, body, 0, "r", 2)
        self.assertEqual(len(mv), len(body) + 1)

    def test_released_body_cells_are_used(self):
        # boxed in by its own body: the walk must wait for the tail cells to free (time-aware)
        body = ((1, 1), (1, 2), (2, 2), (3, 2), (3, 1), (3, 0), (2, 0), (1, 0), (0, 0))
        board = fs.Board(5, 4)
        mv, cl = fs.survival_walk(board, body, 0, "u", 2, cap=len(body) + 1)
        self.assertGreater(len(mv), 0)

    def test_shorter(self):
        self.assertEqual(fs.shorter(((0, 0), (1, 0), (2, 0)), 0), (((0, 0), (1, 0)), 0))
        self.assertEqual(fs.shorter(((0, 0), (1, 0), (2, 0)), 2), (((0, 0), (1, 0), (2, 0)), 1))


class Timing(unittest.TestCase):
    @unittest.skipIf(os.environ.get("CI"), "wall-clock benchmark: shared CI runners are 2-4x slower than a desktop")
    def test_recorded_states_fit_a_frame(self):
        states = [
            (_l4(S_343915, "l", [(12, 11)]), {}),
            (_l4(S_343885, "l", [(12, 11)]), {}),
            (_l4(S_341474, "u", [(12, 11)]), {}),
            (dict(width=W, height=H, snake=S_180985, heading="u", gap=2, obstacles=[], food=[], items=ITEMS_180985,
                  level=3, grow=0, tick_s=0.164, soft_walls=True), {}),
            (dict(width=W, height=H, snake=S_564786, heading="r", gap=2, obstacles=OBS_564786, food=[],
                  items=ITEMS_564786, level=5, grow=0, tick_s=0.1425), {}),
        ]
        for st, _ in states:
            ms = min(_plan(st).ms for _ in range(3))
            self.assertLess(ms, 15.0, st["snake"][0])

    @unittest.skipIf(os.environ.get("CI"), "wall-clock benchmark: shared CI runners are 2-4x slower than a desktop")
    def test_worst_case_survival_budget(self):
        # no move keeps a tail path and a 36-cell box with no cap reachable: every survival walk runs out its budget
        body = tuple([(5, 5), (4, 5), (3, 5)] + [(x, 0) for x in range(20, -1, -1)] + [(x, 1) for x in range(21)])
        blocked = [(x, y) for x in range(W) for y in range(H) if not (2 <= x < 10 and 3 <= y < 8) and (x, y) not in body]
        t0 = time.perf_counter()
        p = min((fs.plan(W, H, body, "r", obstacles=blocked, food=[]) for _ in range(3)), key=lambda q: q.ms)
        self.assertIsNotNone(p.direction)
        self.assertLess(p.ms, 15.0)
        self.assertLess((time.perf_counter() - t0) * 1000.0, 90.0)


if __name__ == "__main__":
    unittest.main()
