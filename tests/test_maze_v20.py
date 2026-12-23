"""maze v20: reserve then spend (v14_planner.MAZE_RESERVE_SPEND_V20).

Live spawn rule: a power-up spawns once 10 pellets were eaten
since the previous one spawned; the count restarts at each spawn. On L1-L3 the planner sets one compact block of white
dots aside late in the level, plays as v18 on the rest, and spends the block 10 dots per power-up at the end. Board:
the L2 board of tests/test_maze_v18.py."""
from __future__ import annotations

import unittest

from arena_bot import v14_planner as VP
from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner, _Topo

from tests.test_maze_v18 import L2_WALLS, WALLS

OPEN = [(x, y) for y, row in enumerate(L2_WALLS) for x, ch in enumerate(row) if ch != "#"]
RIGHT = [c for c in OPEN if c[0] >= 12]          # 64 dots: the level is down to R + rs_sel_extra -> block chosen
LOOP_A = [(2, 3), (3, 3), (3, 4), (3, 5)]       # the short way (1,3) -> (3,6) round the column-1/3 loop


from tests.v23_off import setUpModule, tearDownModule  # noqa: E402,F401  (v23 has its own tests)


class _Sw:
    def __init__(self, on):
        self.on = on

    def __enter__(self):
        self.old = VP.MAZE_RESERVE_SPEND_V20
        VP.MAZE_RESERVE_SPEND_V20 = self.on

    def __exit__(self, *a):
        VP.MAZE_RESERVE_SPEND_V20 = self.old


def _planner(tl=40.0):
    V14MazePlanner._BOARD_CLOCK.clear()
    V14MazePlanner._RS20.clear()
    pl = V14MazePlanner(v14=V14Config())
    pl.lives_hint = 3
    pl.time_left_hint = tl
    return pl


def _st(player, heading, dots, ts, orbs=(), icon=None, kind="freeze", w=21, h=15, walls=WALLS):
    kw = {}
    if icon is not None:
        kw = dict(powerups=frozenset({icon}), powerup_kinds=frozenset({(icon, kind)}))
    return MazeState(w, h, player, pellets=frozenset(dots), bonuses=frozenset(orbs), walls=walls, direction=heading,
                     wrap=True, timestamp=ts, **kw)


def _block():
    return set(V14MazePlanner._RS20[(21, 15)]["cells"] or ())


class Defaults(unittest.TestCase):
    def test_switch(self):
        self.assertIs(VP.MAZE_RESERVE_SPEND_V20, True)     # (the tag 'v20' is pinned in tests/test_maze_v18.py)

    def test_knobs(self):
        c = V14Config()
        self.assertEqual((c.rs_levels, c.rs_max_level, c.rs_mag_forbid_dots), ((1, 2, 3), 2, 45))
        self.assertEqual(c.rs_tail_s, {1: 20.0, 2: 20.0, 3: 13.0})
        self.assertEqual((c.rs_cycle_s, c.rs_sel_extra, c.rs_main_min, c.rs_release_n), (6.5, 40, 20, 3))
        self.assertEqual((c.rs_pen, c.rs_pen_icon, c.rs_pace_pen, c.rs_icon_free), (5.0, 2.0, 6.0, True))


class Off(unittest.TestCase):
    def test_off_is_v18(self):
        """Switch off: no record, and the same plan as before on a board where the block would be chosen."""
        res = {}
        for on in (False, True):
            with _Sw(on):
                pl = _planner()
                p = pl.choose(_st((3, 7), Direction.RIGHT, OPEN[:120], 100.0))
                self.assertEqual(pl.v14stats["errors"], 0)
                res[on] = (p.direction, p.reason)
                if not on:
                    self.assertEqual(V14MazePlanner._RS20, {})
        self.assertEqual(res[False], res[True])     # 120 dots > R + 40: nothing chosen yet, v18 play

    def test_not_on_l3(self):
        walls = frozenset((x, y) for x in range(23) for y in range(15) if x in (0, 22) or y in (0, 14))
        with _Sw(True):
            pl = _planner()
            dots = [(x, y) for x in range(1, 22) for y in range(1, 14) if (x + y) % 3 == 0][:60]
            pl.choose(_st((1, 1), Direction.RIGHT, dots, 100.0, w=23, h=15, walls=walls))
            self.assertEqual(pl.v14stats["errors"], 0)
            self.assertNotIn("v20_pick", pl.v14stats)

    def test_not_on_l4(self):
        walls = frozenset((x, y) for x in range(23) for y in range(17) if x in (0, 22) or y in (0, 16))
        with _Sw(True):
            pl = _planner()
            dots = [(x, y) for x in range(1, 22) for y in range(1, 16) if (x + y) % 3 == 0][:60]
            pl.choose(_st((1, 1), Direction.RIGHT, dots, 100.0, w=23, h=17, walls=walls))
            self.assertEqual(pl.v14stats["errors"], 0)
            self.assertNotIn("v20_pick", pl.v14stats)


class Pick(unittest.TestCase):
    def test_block_is_compact_white_and_away(self):
        orbs = [(19, 9), (19, 10)]
        with _Sw(True):
            pl = _planner()
            pl.choose(_st((3, 7), Direction.RIGHT, [c for c in RIGHT if c not in orbs], 100.0, orbs=orbs))
            self.assertEqual(pl.v14stats["errors"], 0)
            blk = _block()
        self.assertEqual(len(blk), 30)                  # L2: 3 late cycles x 10
        self.assertTrue(blk.isdisjoint(orbs))           # blue orbs are never kept back (blue first)
        T = _Topo(_st((3, 7), Direction.RIGHT, [], 100.0))
        ix = [T.idx[c] for c in blk]
        self.assertLessEqual(max(int(T.D[a, b]) for a in ix for b in ix), 24)
        self.assertGreaterEqual(min(int(T.D[T.idx[(3, 7)], i]) for i in ix), 6)

    def test_too_late_or_too_few(self):
        with _Sw(True):
            pl = _planner()
            pl.choose(_st((3, 7), Direction.RIGHT, OPEN[:120], 100.0))
            pl.time_left_hint = 20.0                    # 19 s left: inside the spend window already
            pl.choose(_st((3, 7), Direction.RIGHT, RIGHT, 104.0))
            self.assertEqual(V14MazePlanner._RS20[(21, 15)]["cells"], ())
            pl = _planner()
            pl.choose(_st((3, 7), Direction.RIGHT, RIGHT[:45], 100.0))     # 45 - 30 < rs_main_min
            self.assertEqual(V14MazePlanner._RS20[(21, 15)]["cells"], ())


class HoldAndSpend(unittest.TestCase):
    def _picked(self):
        pl = _planner()
        pl.choose(_st((3, 7), Direction.RIGHT, RIGHT, 100.0))
        blk = sorted(_block())
        self.assertEqual(len(blk), 30)
        return pl, blk

    def test_hold_routes_past_the_block(self):
        """Next to the block with other dots further away: where v18 steps into the block, v20 does not."""
        with _Sw(True):
            _pl, blk = self._picked()
        main = [c for c in RIGHT if c not in blk][:25]   # 9 eaten since the first call: counter not full, no pacing
        T = _Topo(_st((3, 7), Direction.RIGHT, [], 100.0))
        bs = {T.idx[c] for c in blk}
        starts = []
        for c in OPEN:
            i = T.idx[c]
            if i in bs or c in main:
                continue
            nb = [j for j in T.nbr[i] if j >= 0]
            if any(j in bs for j in nb):
                starts.append(c)
        n_off = n_on = 0
        for c in starts:
            steps = {}
            for on in (False, True):
                with _Sw(True):
                    pl, _b = self._picked()
                with _Sw(on):
                    p = pl.choose(_st(c, Direction.UP, blk + main, 101.0))
                    self.assertEqual(pl.v14stats["errors"], 0)
                    steps[on] = p.path[0]
            n_off += steps[False] in blk
            n_on += steps[True] in blk
        self.assertLess(n_on, n_off)                # e.g. (14,13): v18 right into the block, v20 left

    def test_other_dots_may_all_go_while_the_block_stays(self):
        with _Sw(True):
            pl, blk = self._picked()
            main = [c for c in RIGHT if c not in blk][:5]
            p = pl.choose(_st(main[0], Direction.UP, blk + main, 101.0))
            self.assertEqual(pl.v14stats["errors"], 0)
            self.assertGreater(float(p.reason.split("value ")[1].split()[0]), -100.0)   # no clear penalty (-400)
            self.assertNotIn("v20_release", pl.v14stats)

    def test_release_when_other_dots_gone(self):
        with _Sw(True):
            pl, blk = self._picked()
            main = [c for c in RIGHT if c not in blk][:3]
            pl.choose(_st((3, 7), Direction.RIGHT, blk + main, 101.0))
            self.assertEqual(pl.v14stats.get("v20_release"), 1)
            p = pl.choose(_st((3, 7), Direction.RIGHT, blk + main, 101.2))
            self.assertEqual(pl.v14stats["errors"], 0)
            self.assertTrue(V14MazePlanner._RS20[(21, 15)]["released"])
            self.assertNotIn(p.path[0], blk)        # (counter not full: plain collection again)

    def test_spend_pacing_pen(self):
        """Spend phase, counter full (10 eaten since the spawn): no dot penalty while the power-up is up (the
        route value is the v18 one + pace_pen x its dots), rs_pace_pen per dot once it is gone."""
        vals = {}
        for on in (False, True):
            with _Sw(on):
                pl = _planner()
                pl.choose(_st((3, 7), Direction.RIGHT, RIGHT, 100.0))
                far = sorted(RIGHT)[-20:]
                pl.time_left_hint = 20.0
                pl.choose(_st((1, 3), Direction.DOWN, LOOP_A + far, 104.0, icon=(3, 6)))   # spawn: counter 0
                pl.time_left_hint = 19.5
                p = pl.choose(_st((1, 3), Direction.DOWN, LOOP_A + far[10:], 104.5, icon=(3, 6)))
                self.assertEqual(pl.v14stats["errors"], 0)
                self.assertEqual(pl.icon_ctr, 10)
                self.assertTrue(pl.pacing_now)
                vals[on] = (p.path, float(p.reason.split("value ")[1].split()[0]))
                if on:
                    self.assertTrue(V14MazePlanner._RS20[(21, 15)]["released"])
                    self.assertGreater(pl.v14stats.get("v20_pace", 0), 0)
        self.assertEqual(vals[True][0], vals[False][0])
        n = len(set(vals[True][0]) & set(LOOP_A))
        self.assertGreater(n, 0)
        self.assertAlmostEqual(vals[True][1] - vals[False][1], V14Config.pace_pen * n, places=3)

    def test_spend_magnet_near_the_dots_is_refused(self):
        """Spend phase: a magnet next to the remaining (compact) dots would pull them all and clear the level early
        (the gate's sim early clears): it is refused up to rs_mag_forbid_dots dots (v18: 15)."""
        vals = {}
        for on in (False, True):
            with _Sw(on):
                pl = _planner()
                pl.choose(_st((3, 7), Direction.RIGHT, RIGHT, 100.0))
                far = sorted(RIGHT)[-20:]
                pl.time_left_hint = 20.0
                mag = (11, 13)
                p = pl.choose(_st((9, 13), Direction.RIGHT, far + LOOP_A, 104.0, icon=mag, kind="magnet"))
                self.assertEqual(pl.v14stats["errors"], 0)
                vals[on] = mag in p.path
        self.assertTrue(vals[False])        # v18: 24 dots > 15, the magnet is a target
        self.assertFalse(vals[True])

    def test_diamond_through_the_block(self):
        """Must-take: a diamond behind block dots is still taken."""
        with _Sw(True):
            pl, blk = self._picked()
            main = [c for c in RIGHT if c not in blk][:12]
            T = _Topo(_st((3, 7), Direction.RIGHT, [], 100.0))
            bi = [T.idx[c] for c in blk]
            inner = max(blk, key=lambda c: min(int(T.D[T.idx[c], j]) for j in range(T.N)
                                               if T.cells[j] not in blk))
            ent = min((c for c in OPEN if c not in blk), key=lambda c: min(int(T.D[T.idx[c], j]) for j in bi)
                      + int(T.D[T.idx[c], T.idx[inner]]) / 100.0)
            p = pl.choose(_st(ent, Direction.UP, blk + main, 101.0, icon=inner, kind="goldRush"))
            self.assertEqual(pl.v14stats["errors"], 0)
            self.assertIn(inner, p.path)


class ClockJitter(unittest.TestCase):
    def test_counter_survives_small_backward_timestamps(self):
        for on, kept in ((False, False), (True, True)):
            with _Sw(on):
                pl = _planner()
                pl.choose(_st((3, 7), Direction.RIGHT, OPEN[:120], 100.0))
                pl.choose(_st((3, 7), Direction.RIGHT, OPEN[:113], 100.5))
                self.assertEqual(pl.icon_ctr, 7)
                pl.choose(_st((3, 7), Direction.RIGHT, OPEN[:113], 100.2))     # forecast stamp 0.3 s back
                self.assertEqual(pl.icon_ctr == 7, kept)


if __name__ == "__main__":
    unittest.main()
