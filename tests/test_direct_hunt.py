"""DIRECT HUNT (V14Config.direct_hunt): with blue (edible) flames on the board the v14 planner walks the shortest
worst-case-safe route to the nearest catchable one, and never routes through a lethal flame to get there."""
from __future__ import annotations

import unittest

from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner, _Topo

W, H = 17, 9
# border walls + a grid of single-cell pillars (every corridor crossing is a junction)
WALLS = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                  | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})


def _planner(direct=True):
    cfg = V14Config()
    cfg.direct_hunt = direct
    return V14MazePlanner(v14=cfg)


def _state(player, edible=(), enemies=(), direction=Direction.RIGHT):
    pellets = frozenset((x, y) for x in range(10, W - 1) for y in range(1, H - 1)
                        if (x, y) not in WALLS and (x, y) != player)
    return MazeState(W, H, player, pellets=pellets, walls=WALLS, enemies=frozenset(enemies), direction=direction,
                     edible_enemies=frozenset(edible), timestamp=100.0)


class DirectHuntPlanner(unittest.TestCase):
    def test_goes_straight_for_the_blue_flame(self):
        pl = _planner()
        plan = pl.choose(_state((9, 1), edible={(3, 5)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertEqual(pl.last_mode, "hunt")
        self.assertEqual(plan.path[-1], (3, 5))
        # shortest walking route: |9-3| + |1-5| = 10 cells
        self.assertEqual(len(plan.path), 10)
        self.assertTrue(plan.reason.startswith("eat"))

    def test_off_keeps_the_search_choice(self):
        pl = _planner(direct=False)
        pl.choose(_state((9, 1), edible={(3, 5)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotIn("direct_hunt", pl.v14stats)

    def test_windows_only_by_default(self):
        # off unless the host turns it on (Windows backend / profile maze_direct_hunt)
        pl = V14MazePlanner()
        self.assertFalse(pl.v14.direct_hunt)
        pl.choose(_state((9, 1), edible={(3, 5)}))
        self.assertNotIn("direct_hunt", pl.v14stats)
        pl = V14MazePlanner()
        pl.direct_hunt_hint = True
        plan = pl.choose(_state((9, 1), edible={(3, 5)}))
        self.assertEqual(pl.last_mode, "hunt")
        self.assertEqual(plan.path[-1], (3, 5))

    def test_never_through_a_lethal_flame(self):
        pl = _planner()
        plan = pl.choose(_state((9, 1), edible={(3, 1)}, enemies={(5, 1), (5, 3)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotIn("direct_hunt", pl.v14stats)
        self.assertNotIn((5, 1), plan.path)


class DirectHuntSearch(unittest.TestCase):
    def setUp(self):
        self.pl = _planner()
        self.st = _state((1, 1))
        self.T = _Topo(self.st)
        self.N = self.T.N
        self.Hh = self.pl.v14.h_hard
        self.Hs = self.pl.v14.h_soft

    def _run(self, target, rem, blocked=(), div=1.0):
        T, N = self.T, self.N
        occl = [[False] * (N + 1) for _ in range(self.Hh + 3)]
        for t, cell in blocked:
            occl[t][T.idx[cell]] = True
        Vl = [[True] * (N + 1) for _ in range(self.Hh + 1)]
        ql = [[0.0] * N for _ in range(self.Hs + 2)]
        return self.pl._direct_hunt(T, T.idx[(1, 1)], [(T.idx[target], rem, div)], occl, Vl, ql,
                                    self.Hh, self.Hs, T.nbr)

    def test_shortest_route(self):
        k, path, alive = self._run((5, 1), rem=10)
        self.assertEqual([self.T.cells[i] for i in path], [(2, 1), (3, 1), (4, 1), (5, 1)])
        self.assertEqual(alive, 1.0)

    def test_detour_around_an_occupied_cell(self):
        # (3, 1) is lethal at tick 2: the planner may not be on it then
        k, path, _ = self._run((5, 1), rem=20, blocked=[(2, (3, 1))])
        cells = [self.T.cells[i] for i in path]
        self.assertNotEqual(cells[1], (3, 1))
        self.assertEqual(cells[-1], (5, 1))

    def test_window_too_short(self):
        self.assertIsNone(self._run((5, 1), rem=3))
        # a moving flame closes slower: 4 cells at divisor 0.75 need 5.3 ticks
        self.assertIsNone(self._run((5, 1), rem=5, div=0.75))
        self.assertIsNotNone(self._run((5, 1), rem=6, div=0.75))


class HuntLead(unittest.TestCase):
    """The target of a moving blue flame is advanced along its heading by speed x observation lag."""

    def setUp(self):
        self.T = _Topo(_state((1, 1)))

    def _lead(self, start, direction, cells):
        from arena_bot.v14_planner import _DIRS
        k = _DIRS.index(direction)
        return self.T.cells[V14MazePlanner._hunt_lead(self.T, self.T.idx[start], k, cells)]

    def test_follows_the_corridor(self):
        # row 1 is a corridor; (3, 1) is a junction (pillar row 2 has a gap at x = 3)
        self.assertEqual(self._lead((1, 1), Direction.RIGHT, 1.0), (2, 1))
        self.assertEqual(self._lead((1, 1), Direction.RIGHT, 0.4), (1, 1))

    def test_stops_at_a_junction(self):
        self.assertEqual(self._lead((1, 1), Direction.RIGHT, 5.0), (3, 1))

    def test_stops_at_a_wall(self):
        self.assertEqual(self._lead((15, 1), Direction.RIGHT, 3.0), (15, 1))


class HudStrip(unittest.TestCase):
    def test_strip_reaches_past_the_board_edges(self):
        import numpy as np
        from types import SimpleNamespace
        from arena_bot.hud import HUD_SIDE_PITCHES, hud_strip
        frame = np.zeros((400, 800, 3), np.uint8)
        geo = SimpleNamespace(pitch_x=20.0, pitch_y=20.0, x=200.0, y=100.0, width=400.0)
        strip = hud_strip(frame, geo)
        self.assertIsNotNone(strip)
        self.assertEqual(strip.shape[1], int(400 + 2 * HUD_SIDE_PITCHES * 20))
        self.assertGreaterEqual(HUD_SIDE_PITCHES, 1.0)


class IconChase(unittest.TestCase):
    """A far icon the search does not route to is walked to on a worst-case-safe route (ICON CHASE)."""

    def _run(self, on, kind="utility", enemies=()):
        W, H = 23, 17
        walls = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                          | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})
        pel = frozenset((x, y) for x in range(1, 8) for y in range(1, H - 1) if (x, y) not in walls) - {(3, 1)}
        cfg = V14Config()
        cfg.icon_chase = on
        cfg.direct_hunt = True
        pl = V14MazePlanner(v14=cfg)
        st = MazeState(W, H, (3, 1), pellets=pel, walls=walls, direction=Direction.RIGHT, timestamp=100.0,
                       enemies=frozenset(enemies), powerups=frozenset({(21, 15)}),
                       powerup_kinds=frozenset({((21, 15), kind)}))
        return pl, pl.choose(st)

    def test_far_icon_is_chased(self):
        pl, plan = self._run(True)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertEqual(pl.v14stats.get("icon_chase"), 1)
        self.assertEqual(plan.path[-1], (21, 15))
        self.assertTrue(plan.reason.startswith("power-up (chase"))

    def test_off(self):
        pl, plan = self._run(False)
        self.assertNotIn("icon_chase", pl.v14stats)
        self.assertNotEqual(plan.path[-1], (21, 15))

    def test_not_through_a_flame(self):
        pl, plan = self._run(True, enemies={(20, 15), (21, 14)})
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotIn((20, 15), plan.path)
        self.assertNotIn((21, 14), plan.path)

    def test_off_by_default(self):
        self.assertFalse(V14Config().icon_chase)


def _one_dot_board(player=(9, 1), dots=((6, 1),), **kw):
    return MazeState(W, H, player, pellets=frozenset(dots), walls=WALLS, direction=Direction.LEFT,
                     timestamp=100.0, **kw)


def _fresh(icon_chase=False):
    V14MazePlanner._BOARD_CLOCK.clear()
    cfg = V14Config()
    cfg.icon_chase = icon_chase
    cfg.direct_hunt = True
    return V14MazePlanner(v14=cfg)


class NeverClearWhileHunting(unittest.TestCase):
    """Owner rule: the level is never cleared before its clock ends. With the last dot(s) between the player and a
    blue flame (farming), the direct hunt must not walk over them; the search's detour stands."""

    def test_last_dot_on_the_hunt_route_survives(self):
        for dots in (((6, 1),), ((6, 1), (5, 1))):
            pl = _fresh()
            plan = pl.choose(_one_dot_board(dots=dots, edible_enemies=frozenset({(3, 1)})))
            self.assertEqual(pl.v14stats["errors"], 0)
            if len(dots) == 1:
                self.assertTrue(pl.farming_now)      # keep-one: farming starts when only the kept dot is left
            self.assertFalse(all(d in plan.path for d in dots), (dots, plan.path))
            self.assertNotIn("direct_hunt", pl.v14stats)

    def test_icon_chase_keeps_the_last_dot(self):
        # player (15|13, 1), utility icon far left, the one dot on the shortest route
        for px, icon, dot in [(15, (1, 1), (13, 1)), (15, (1, 1), (14, 1)), (15, (3, 7), (15, 3)),
                              (15, (1, 3), (14, 1)), (15, (1, 7), (14, 1)), (13, (1, 7), (12, 1))]:
            pl = _fresh(icon_chase=True)
            plan = pl.choose(_one_dot_board(player=(px, 1), dots=(dot,), powerups=frozenset({icon}),
                                            powerup_kinds=frozenset({(icon, "utility")})))
            self.assertEqual(pl.v14stats["errors"], 0)
            self.assertNotIn(dot, plan.path, (px, icon, dot))

    def test_keep_test_rejects_a_clearing_route(self):
        pl = _fresh()
        st = _state((1, 1))
        T = _Topo(st)
        Hh, Hs = pl.v14.h_hard, pl.v14.h_soft
        occl = [[False] * (T.N + 1) for _ in range(Hh + 3)]
        Vl = [[True] * (T.N + 1) for _ in range(Hh + 1)]
        ql = [[0.0] * T.N for _ in range(Hs + 2)]
        dot = T.idx[(3, 1)]
        res = pl._direct_hunt(T, T.idx[(1, 1)], [(T.idx[(5, 1)], 6, 1.0)], occl, Vl, ql, Hh, Hs, T.nbr,
                              keep=lambda pth: dot not in pth)
        self.assertIsNone(res)       # the only route inside the window walks over the kept dot


class DiamondFirst(unittest.TestCase):
    """Owner rule: a visible diamond is a must-take. Direct hunt / icon chase never override the search while one
    is on the board, whatever the must-take status (commit, unsafe, no-path)."""

    W, H = 25, 17

    def _walls(self):
        W, H = self.W, self.H
        return frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                         | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})

    def _run(self, gold, other, enemies, kind, hunt):
        wl = self._walls()
        pel = frozenset((x, y) for x in range(1, self.W - 1) for y in range(1, self.H - 1) if (x, y) not in wl)
        V14MazePlanner._BOARD_CLOCK.clear()
        cfg = V14Config()
        cfg.direct_hunt = hunt
        cfg.icon_chase = hunt
        pl = V14MazePlanner(v14=cfg)
        p = (11, 7)
        pu = {(gold, "goldRush")}
        kw = {}
        if kind == "edible":
            kw["edible_enemies"] = frozenset({other})
        else:
            pu.add((other, "utility"))
        st = MazeState(self.W, self.H, p, pellets=pel - {p, gold, other} - set(enemies), walls=wl,
                       direction=Direction.RIGHT, timestamp=100.0, enemies=frozenset(enemies),
                       powerups=frozenset(c for c, _ in pu), powerup_kinds=frozenset(pu), **kw)
        plan = pl.choose(st)
        return pl, plan

    def test_hunt_and_chase_never_override_a_visible_diamond(self):
        for gold in [(23, 15), (23, 1), (1, 15), (13, 15)]:
            for other in [(5, 7), (3, 1), (19, 1)]:
                for enemies, kind in [((), "edible"), (((21, 13),), "edible"), ((), "icon")]:
                    on, plan_on = self._run(gold, other, enemies, kind, True)
                    off, plan_off = self._run(gold, other, enemies, kind, False)
                    case = (gold, other, enemies, kind, on._gold_status)
                    self.assertEqual(on.v14stats["errors"], 0, case)
                    self.assertNotIn("direct_hunt", on.v14stats, case)
                    self.assertNotIn("icon_chase", on.v14stats, case)
                    self.assertEqual(plan_on.path[:1], plan_off.path[:1], case)
                    self.assertEqual(on._gold_status, off._gold_status, case)

    def test_toward_the_diamond_with_a_far_blue_flame(self):
        # diamond (23, 1), blue flame (5, 7): the bot heads for the diamond, not the flame
        pl, plan = self._run((23, 1), (5, 7), (), "edible", True)
        first = plan.path[0]
        self.assertLess(abs(first[0] - 23) + abs(first[1] - 1), abs(11 - 23) + abs(7 - 1))


class BlockedFirstStep(unittest.TestCase):
    """The controller's re-plan adds a rejected first cell to enemy_predictions; direct hunt / icon chase must not
    return that first step again."""

    def _run(self, kw, blocked, icon_chase=False):
        pel = frozenset((x, y) for x in range(10, W - 1) for y in range(1, H - 1) if (x, y) not in WALLS)
        pl = _fresh(icon_chase=icon_chase)
        st = MazeState(W, H, (9, 1), pellets=pel - {(9, 1)}, walls=WALLS, direction=Direction.DOWN,
                       timestamp=100.0, enemy_predictions=blocked, **kw)
        return pl, pl.choose(st)

    def test_hunt_skips_a_blocked_first_step(self):
        kw = dict(edible_enemies=frozenset({(3, 1)}))
        pl, plan = self._run(kw, frozenset())
        self.assertEqual(plan.path[0], (8, 1))          # unblocked: straight at the flame
        pl, plan = self._run(kw, frozenset({(8, 1)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotEqual(plan.path[0], (8, 1))

    def test_icon_chase_skips_a_blocked_first_step(self):
        kw = dict(powerups=frozenset({(1, 1)}), powerup_kinds=frozenset({((1, 1), "utility")}))
        pl, plan = self._run(kw, frozenset({(8, 1)}), icon_chase=True)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotEqual(plan.path[0], (8, 1))

    def test_bfs_seed_skips_blocked_cells(self):
        pl = _fresh()
        T = _Topo(_state((1, 1)))
        Hh, Hs = pl.v14.h_hard, pl.v14.h_soft
        occl = [[False] * (T.N + 1) for _ in range(Hh + 3)]
        Vl = [[True] * (T.N + 1) for _ in range(Hh + 1)]
        ql = [[0.0] * T.N for _ in range(Hs + 2)]
        k, path, _ = pl._direct_hunt(T, T.idx[(1, 1)], [(T.idx[(5, 1)], 20, 1.0)], occl, Vl, ql, Hh, Hs, T.nbr,
                                     skip_first={T.idx[(2, 1)]})
        self.assertNotEqual(T.cells[path[0]], (2, 1))
        self.assertEqual(T.cells[path[-1]], (5, 1))


if __name__ == "__main__":
    unittest.main()
