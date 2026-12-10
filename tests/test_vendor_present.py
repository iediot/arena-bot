"""The vendored MCTS package must be importable: the junction rating (_Ctx) that the controller's turn pre-send
survival check and its last-ditch escape use imports it. Without it both fail closed silently (live Windows: no
turn was ever pre-sent and 93 last-ditch escapes kept the heading with 'rating failed: ModuleNotFoundError')."""
from __future__ import annotations

import unittest

from arena_bot.junction_planner import _DIDX, _Ctx
from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14MazePlanner


class VendorPresent(unittest.TestCase):
    def test_vendor_import(self):
        from arena_bot.vendor.montecarlo_pacman import GameNode, MonteCarloSimulator, Parameters  # noqa: F401

    def test_junction_rating_on_an_empty_board(self):
        cfg = V14MazePlanner().cfg
        W, H = 17, 9
        walls = frozenset({(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
                          | {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)})
        ctx = _Ctx(MazeState(W, H, (5, 1), walls=walls, direction=Direction.RIGHT), cfg)
        self.assertTrue(ctx.ok)
        v = ctx.m.index[(7, 1)]
        ticks, _ = ctx._settle(v, _DIDX[Direction.DOWN], 2, ctx.A[v] - 2, int(cfg.horizon))
        self.assertGreaterEqual(ticks, int(cfg.horizon))       # no flame: the branch lives the whole horizon


if __name__ == "__main__":
    unittest.main()
