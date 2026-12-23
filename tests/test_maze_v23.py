"""maze v23: collect every dot, dots on the way to a power-up, exactly one
white dot left until the clock is out. Synthetic boards, fake clock: no input, no network, no captures."""
import unittest

import arena_bot.v14_planner as VP
from arena_bot.direct.maze_exact import ScriptPilot
from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner

from tests.test_maze_v18 import L2_WALLS, WALLS
from tests.test_maze_v22 import board, pilot

U, D, L, R = Direction.UP, Direction.DOWN, Direction.LEFT, Direction.RIGHT
OPEN = [(x, y) for y, row in enumerate(L2_WALLS) for x, ch in enumerate(row) if ch != "#"]
RIGHT = [c for c in OPEN if c[0] >= 12]
TICK = 0.16


class Switches:
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: getattr(VP, k) for k in self.kw}
        for k, v in self.kw.items():
            setattr(VP, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(VP, k, v)


def planner(tl=40.0, script=True):
    V14MazePlanner._BOARD_CLOCK.clear()
    V14MazePlanner._RS20.clear()
    pl = V14MazePlanner(v14=V14Config())
    pl.lives_hint, pl.time_left_hint = 3, tl
    pl.script_exact = script
    pl.ext_tick_s = TICK
    return pl


def l2(player, heading, dots, ts=10.0, orbs=(), icon=None, **kw):
    if icon is not None:
        kw.update(powerups=frozenset({icon[0]}), powerup_kinds=frozenset({icon}))
    return MazeState(21, 15, player, pellets=frozenset(dots), bonuses=frozenset(orbs), walls=WALLS, direction=heading,
                     wrap=True, timestamp=ts, **kw)


def play(dots, orbs=(), start=(1, 1), heading=R, ticks=400, tl=80.0, icon=None, magnet_s=0.0):
    """Follow the planner cell by cell (no flames). Returns (dots left, orbs left, history of the number left, planner)."""
    pl = planner(tl)
    dots, orbs, p, hist = set(dots) - {start}, set(orbs) - {start}, start, []
    for n in range(ticks):
        pl.time_left_hint = max(0.0, tl - n * TICK)
        pl.magnet_left_s = max(0.0, magnet_s - n * TICK)
        plan = pl.choose(l2(p, heading, dots, 10.0 + n * TICK, orbs, icon))
        nxt = plan.path[0]
        heading = next(d for d in Direction if l2(p, heading, ()).neighbor(p, d) == nxt)
        p = nxt
        if pl.magnet_left_s > 0:
            near = {c for c in dots | orbs if max(abs(c[0] - p[0]), abs(c[1] - p[1])) <= 4}
            dots, orbs = dots - near, orbs - near
        dots.discard(p)
        orbs.discard(p)
        if icon is not None and p == icon[0]:
            icon = None
        hist.append(len(dots) + len(orbs))
        if not hist[-1]:
            break
    return dots, orbs, hist, pl


class Defaults(unittest.TestCase):
    def test_switches(self):
        self.assertTrue(VP.MAZE_DOTS_ON_WAY_V23 and VP.MAZE_KEEP_ONE_V23)
        self.assertIs(VP.MAZE_ALL_DOTS_V23, False)          # v23b: rationing on
        self.assertIs(VP.MAZE_PU_DETOUR_V22, False)


class NoRationing(unittest.TestCase):
    def full_counter(self, dots, all_dots):
        with Switches(MAZE_ALL_DOTS_V23=all_dots):
            pl = planner(30.0)
            pl.choose(l2((1, 1), R, dots, 10.0))
            pl.choose(l2((1, 1), R, dots[12:], 10.5, icon=((1, 13), "freeze")))     # power-up up, counter reset
            for n in range(1, 4):                                                   # 12 dots since that spawn
                pl.choose(l2((1, 1), R, dots[12 + 4 * n:], 10.5 + 0.2 * n, icon=((1, 13), "freeze")))
            pl.choose(l2((1, 1), R, dots[24:], 11.5))
            return pl

    def test_no_reserve_and_no_pacing(self):
        old, new = self.full_counter(RIGHT, False), self.full_counter(RIGHT, True)
        self.assertGreaterEqual(old.icon_ctr, 10)
        self.assertTrue(old.pacing_now)                 # v22b: every further dot costs points
        self.assertFalse(new.pacing_now)
        self.assertFalse(new.farming_now)
        for k in ("v20_hold", "v20_pace", "v20_pick"):
            self.assertFalse(new.v14stats.get(k))

    def test_reserve_block_never_held(self):
        for on in (False, True):
            with Switches(MAZE_ALL_DOTS_V23=on):
                pl = planner(60.0)
                pl.choose(l2((1, 1), R, RIGHT))
                self.assertEqual(bool(pl.v14stats.get("v20_hold")), not on)

    def test_every_dot_but_one_goes(self):
        dots, orbs, hist, pl = play(OPEN, ticks=520, tl=100.0)
        self.assertEqual(len(dots | orbs), 1)
        self.assertEqual(hist[-1], 1)


class DotsOnTheWay(unittest.TestCase):
    #  two ways of 14 steps from (9,3) to (21,3): over the top or along the bottom; other dots on the left
    ROWS = ["#######################",
            "#######################",
            "#########.............#",
            "#.........###########.#",
            "#########.............#",
            "#######################"]

    def first(self, side, kind, on=True):
        y = 2 if side == "up" else 4
        dots = {(x, y) for x in range(11, 20)} | {(x, 3) for x in range(1, 7)}
        with Switches(MAZE_DOTS_ON_WAY_V23=on):
            pl = planner()
            return pl.choose(board(self.ROWS, (9, 3), direction=R, dots=dots, powerups=frozenset({(21, 3)}),
                                   powerup_kinds=frozenset({((21, 3), kind)})))

    def test_the_way_with_the_dots(self):
        for kind in ("goldRush",):
            for side in ("up", "down"):
                plan = self.first(side, kind)
                self.assertEqual(plan.direction, U if side == "up" else D, (kind, side))
                self.assertIn((21, 3), plan.path)

    def test_never_too_late_for_a_diamond(self):
        #  short bare way (6 steps) against a long one with dots (26 steps = 4.2 s) that would miss the diamond
        rows = ["#################",
                "#...............#",
                "#.#############.#",
                "#.......#.......#",
                "#######.#.#######",
                "#######...#######",
                "#################"]
        pl = planner()
        cell = (9, 3)
        kw = dict(powerups=frozenset({cell}), powerup_kinds=frozenset({(cell, "goldRush")}))
        dots = {(x, 1) for x in range(2, 15)} | {(1, 1), (1, 2)}
        st = board(rows, (7, 3), direction=D, dots=dots, **kw)
        pl.choose(st)
        from dataclasses import replace
        plan = pl.choose(replace(st, timestamp=st.timestamp + 5.5))         # 2.5 s of its life are left
        self.assertEqual(plan.direction, D)
        self.assertIn(cell, plan.path)


class ExactlyOneKept(unittest.TestCase):
    def test_few_dots_down_to_one_white(self):
        for dots, orbs in ((OPEN[::9], OPEN[4::17]), (OPEN[:4], ()), (OPEN[40:43], OPEN[70:73]), (OPEN[-2:], ()),
                           (OPEN[:1] + OPEN[-1:], OPEN[50:55])):
            dl, ol, hist, pl = play(dots, set(orbs) - set(dots), start=(9, 7) if (9, 7) in OPEN else OPEN[60])
            self.assertEqual((len(dl), len(ol)), (1, 0), (dots, orbs, hist[-1]))

    def test_kept_to_the_last_tick(self):
        dl, ol, hist, pl = play(OPEN[:6], ticks=int(20.0 / TICK) + 3, tl=20.0)      # past the end of the clock
        self.assertEqual(len(dl), 1)
        self.assertGreater(hist.count(1), 40)

    def test_v22b_stopped_at_three_or_swept(self):
        with Switches(MAZE_KEEP_ONE_V23=False, MAZE_ALL_DOTS_V23=False, MAZE_DOTS_ON_WAY_V23=False):
            dl, ol, hist, pl = play(OPEN[:6], ticks=60, tl=80.0)
        self.assertGreater(len(dl), 1)

    def test_turn_back_is_part_of_the_plan(self):
        rows = ["##########", "#........#", "##########"]
        plan = planner().choose(board(rows, (4, 1), direction=R, dots={(7, 1), (8, 1)}))
        i = plan.path.index((7, 1))
        self.assertNotIn((8, 1), plan.path)
        self.assertEqual(plan.path[i + 1], (6, 1))          # and back, also when the tick message is late

    def test_not_next_to_it_at_two_cells_a_step(self):
        rows = ["##########", "#........#", "##########"]
        pl = planner()
        pl.speed_factor = 2.0
        plan = pl.choose(board(rows, (6, 1), direction=R, dots={(7, 1), (8, 1)}))
        self.assertEqual(plan.direction, L)

    def test_last_life_and_vision_too(self):
        pl = planner(script=False)
        pl.lives_hint = 1
        plan = pl.choose(l2((1, 1), R, [(5, 1)]))
        self.assertNotIn((5, 1), plan.path)
        self.assertTrue(pl.farming_now)


class MagnetNearTheEnd(unittest.TestCase):
    def test_magnet_next_to_the_kept_dot_is_left(self):
        pl = planner()
        plan = pl.choose(l2((9, 13) if (9, 13) in OPEN else OPEN[-9], R, [OPEN[0]], icon=(OPEN[3], "magnet")))
        self.assertNotIn(OPEN[3], plan.path)

    def test_active_magnet_leaves_one(self):
        for dots in (OPEN[:14], OPEN[-12:], OPEN[30:50], OPEN[::12]):
            dl, ol, hist, pl = play(dots, start=OPEN[60], magnet_s=6.0)
            self.assertEqual(len(dl), 1, (dots, hist))

    def test_magnet_away_from_it_is_no_longer_refused(self):
        far = [c for c in OPEN if c[0] <= 2][:1]
        near = [c for c in OPEN if c[0] >= 14][:6]
        icon = [c for c in OPEN if c[0] >= 17 and c not in near][-1]
        for keep, ok in ((True, True), (False, False)):
            with Switches(MAZE_KEEP_ONE_V23=keep):
                start = max((c for c in OPEN if c not in near and c != icon), key=lambda c: -abs(c[0] - icon[0]) - abs(c[1] - icon[1]))
                plan = planner().choose(l2(start, R, far + near, icon=(icon, "magnet")))
                self.assertEqual(icon in plan.path, ok)

    def test_server_value_is_passed_on(self):
        pl, p = V14MazePlanner(v14=V14Config()), pilot()
        p.st.effects = {"magnet": (2500.0, 0.0)}
        p.tune(pl)
        self.assertAlmostEqual(pl.magnet_left_s, 2.5)
        p.st.effects = {}
        p.tune(pl)
        self.assertEqual(pl.magnet_left_s, 0.0)


class LateTicksNextToTheKeptDot(unittest.TestCase):
    """The turn-back in front of the kept dot goes out on time although one or two tick messages in a row are late."""

    def make(self, path, heading="right", q=None, q_from=None):
        p = pilot(heading)
        rows = ["##########", "#........#", "##########"]
        st = board(rows, (5, 1), direction=R, dots={(7, 1), (8, 1)})
        p.index, p.plan, p.q, p.q_from = 20, (20, st, path), q, q_from
        return p, st

    def test_one_and_two_late(self):
        back = ((6, 1), (7, 1), (6, 1), (5, 1), (4, 1))
        p, _ = self.make(back)
        self.assertIsNone(p.coast(20))                  # after one missing step the player is at (6,1): straight on
        self.assertIs(p.coast(20, 2), L)                # after two it is at (7,1): turn back now
        p, _ = self.make(back[1:])
        self.assertIsNone(p.coast(20))                  # the plan does not fit the cell: send nothing

    def test_a_tick_too_late_keeps_the_plan(self):
        from dataclasses import replace
        p, st = self.make(((6, 1), (7, 1), (6, 1)))
        self.assertEqual(p.carry(replace(st, player=(6, 1)))[2], ((7, 1), (6, 1)))
        self.assertIsNone(p.carry(replace(st, player=(1, 1))))

    def test_session_coasts_twice_at_most(self):
        from arena_bot.direct.maze_bot import MazeScriptSession
        self.assertIs(MazeScriptSession.COAST2_V23, True)
        s, now, calls = MazeScriptSession.__new__(MazeScriptSession), [0.0], []
        import threading
        from types import SimpleNamespace as NS
        s.pilot = NS(coast=lambda i, m=1: calls.append(m))
        s.phase = NS(index=20, tick_s=0.16, next_earliest=lambda: 1.0)
        s.state = NS(paused=0, phase="running")
        s.ctrl, s.io, s.send_keys, s.clock = NS(recovering=False), NS(), True, lambda: now[0]
        s._pending_tick = s._coast_index = None
        s._coast_n, s.lock = 0, threading.RLock()
        for t in (1.0, 1.03, 1.05, 1.07, 1.15, 1.21, 1.23, 1.37, 1.6):
            now[0] = t
            s.coast_tick()
        self.assertEqual(calls, [1, 2])


if __name__ == "__main__":
    unittest.main()
