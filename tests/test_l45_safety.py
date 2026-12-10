"""L4/L5 SAFETY: on the 23x17 / 25x17 boards, at high measured key latency (Windows), the v14 planner runs with the
latency margin, refuge territory, pocket penalty and higher death-cost floor ON; the shared config is never modified,
L1-L3 and low latency (macOS) are unchanged, and the diamond must-take filter keeps the base h_strict."""
from __future__ import annotations

import unittest

from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner


def _state(W, H, enemies=()):
    walls = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                      | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})
    pel = frozenset((x, y) for x in range(1, W - 1) for y in range(1, H - 1) if (x, y) not in walls) - {(11, 9)}
    return MazeState(W, H, (11, 9), pellets=pel, walls=walls, enemies=frozenset(enemies),
                     direction=Direction.RIGHT, timestamp=100.0)


def _hot_planner(delay_ms=400.0):
    pl = V14MazePlanner()
    pl.delay_hint_ms = delay_ms
    return pl


class L45Safety(unittest.TestCase):
    def test_overrides_on_level_4_and_5_only(self):
        pl = _hot_planner()
        self.assertIsNone(pl._l45_cfg(_state(21, 15)))
        self.assertIsNone(pl._l45_cfg(_state(23, 15)))
        for wh in ((23, 17), (25, 17)):
            hot = pl._l45_cfg(_state(*wh))
            self.assertIsNotNone(hot)
            self.assertEqual(hot.margin_l45, pl.v14.l45_margin)
            self.assertEqual(hot.terr_w, pl.v14.l45_terr_w)
            self.assertEqual(hot.pocket_w, pl.v14.l45_pocket_w)
            self.assertEqual(hot.death_floor, pl.v14.l45_death_floor)
            self.assertEqual(hot.h_strict, pl.v14.l45_h_strict)
            self.assertEqual(hot.h_hard, pl.v14.l45_h_hard)
            self.assertEqual(hot.gold_h_strict, pl.v14.h_strict)     # diamond must-take filter unchanged
        # the shared config keeps its own values
        self.assertEqual(pl.v14.terr_w, V14Config.terr_w)
        self.assertEqual(pl.v14.margin_l45, V14Config.margin_l45)

    def test_kill_switch(self):
        cfg = V14Config()
        cfg.l45_safety = False
        pl = V14MazePlanner(v14=cfg)
        pl.delay_hint_ms = 400.0
        self.assertIsNone(pl._l45_cfg(_state(23, 17)))

    def test_gated_on_measured_latency(self):
        pl = V14MazePlanner()
        self.assertIsNone(pl._l45_cfg(_state(23, 17)))         # nothing measured, no host fallback: off
        pl.delay_hint_ms = 290.0                                # macOS median
        self.assertIsNone(pl._l45_cfg(_state(23, 17)))
        pl.l45_hint = True                                      # a measurement beats the fallback
        self.assertIsNone(pl._l45_cfg(_state(25, 17)))
        pl.delay_hint_ms = 365.0
        self.assertIsNotNone(pl._l45_cfg(_state(25, 17)))
        pl.delay_hint_ms = None                                 # not measured yet: the fallback decides
        self.assertIsNotNone(pl._l45_cfg(_state(25, 17)))
        pl.l45_hint = None
        self.assertIsNone(pl._l45_cfg(_state(25, 17)))

    def test_controller_passes_the_measured_delay(self):
        from types import SimpleNamespace
        from arena_bot.controller import Controller
        pl = V14MazePlanner()
        ctl = SimpleNamespace(MAZE_L45_HINT=True, MAZE_DIRECT_HUNT_HINT=True)
        Controller._planner_latency_sync(ctl, pl, SimpleNamespace(delay_samples=(), delay_ms=230.0))
        self.assertIsNone(pl.delay_hint_ms)                     # the profile seed is not a measurement
        self.assertTrue(pl.l45_hint)
        self.assertTrue(pl.direct_hunt_hint)
        Controller._planner_latency_sync(ctl, pl, SimpleNamespace(delay_samples=(410.0,), delay_ms=410.0))
        self.assertEqual(pl.delay_hint_ms, 410.0)

    def test_plans_on_a_level_4_board_with_three_flames(self):
        pl = _hot_planner()
        base = pl.v14
        plan = pl.choose(_state(23, 17, enemies={(3, 9), (19, 9), (11, 1)}))
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertEqual(pl.v14stats.get("l45"), 1)
        self.assertIsNotNone(plan.direction)
        self.assertIs(pl.v14, base)             # restored after the call


class DiamondFilter(unittest.TestCase):
    """The L4/L5 levers raise h_strict to 7; the diamond must-take filter keeps the base 4 (with the raised filter,
    6 of the 9 diamond commits below became 'unsafe')."""

    def test_diamond_commits_unchanged_with_the_levers_on(self):
        W, H = 25, 17
        walls = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                          | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})
        pel = frozenset((x, y) for x in range(1, W - 1) for y in range(1, H - 1) if (x, y) not in walls)
        commits = {}
        for delay in (None, 400.0):
            n = 0
            for gold in [(23, 15), (23, 1), (1, 15), (13, 15)]:
                for flame in [(5, 7), (3, 1), (19, 1)]:
                    for en in [(), ((21, 13),), ((22, 15), (23, 13))]:      # lethal flames near the diamond
                        V14MazePlanner._BOARD_CLOCK.clear()
                        pl = V14MazePlanner()
                        pl.delay_hint_ms = delay
                        st = MazeState(W, H, (11, 7), pellets=pel - {(11, 7), gold, flame} - set(en), walls=walls,
                                       direction=Direction.RIGHT, timestamp=100.0, enemies=frozenset(en),
                                       edible_enemies=frozenset({flame}), powerups=frozenset({gold}),
                                       powerup_kinds=frozenset({(gold, "goldRush")}))
                        pl.choose(st)
                        self.assertEqual(pl.v14stats["errors"], 0)
                        self.assertEqual(pl.v14stats.get("l45", 0), 1 if delay else 0)
                        n += pl._gold_status == "commit"
            commits[delay] = n
        self.assertGreater(commits[None], 0)
        self.assertGreaterEqual(commits[400.0], commits[None])


if __name__ == "__main__":
    unittest.main()
