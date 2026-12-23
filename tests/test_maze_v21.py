"""maze planner v21: calm movement. MAZE_CALM_REV_V21 (a turn-back at a corner / T is a
reversal; calm reversals need rev_calm_v21; a decided reversal whose key is in flight is not taken back) plus the
v19 E4 (S1 hysteresis) and E5 (calm jiggle lock) switches on. Pure planner tests: no controller, no input, no network."""
import unittest

import arena_bot.v14_planner as VP
from arena_bot.v14_planner import V14Config, V14MazePlanner
from arena_bot.maze import MazeState
from arena_bot.model import Direction


V21 = ("MAZE_CALM_REV_V21", "MAZE_S1_HYST_V19", "MAZE_JIGGLE_CALM_V19")


from tests.v23_off import setUpModule, tearDownModule  # noqa: E402,F401  (v23 has its own tests)


class _Sw:
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: getattr(VP, k) for k in self.kw}
        for k, v in self.kw.items():
            setattr(VP, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(VP, k, v)


def _new():
    V14MazePlanner._BOARD_CLOCK.clear()
    return V14MazePlanner(v14=V14Config())


class V21Switches(unittest.TestCase):
    def test_defaults(self):
        for k in V21:
            self.assertIs(getattr(VP, k), True, k)
        self.assertIs(VP.MAZE_TURNGAP_V19, False)
        c = V14Config()
        self.assertEqual(c.rev_calm_v21, 25.0)
        self.assertEqual(c.rev_calm_dist_v21, 8)
        self.assertIs(c.rev_pace_v21, False)        # pacing for the next spawn keeps the v20 reversal rules
        self.assertEqual(c.rev_hyst, 12.0)


def _corner_state(direction):
    """A 7x5 ring; the player at the top-left corner (1,1): the exits are right (along the top) and down."""
    W, H = 7, 5
    walls = set()
    for x in range(W):
        for y in range(H):
            if x in (0, W - 1) or y in (0, H - 1) or (2 <= x <= 4 and y == 2):
                walls.add((x, y))
    dots = {(2, 1), (3, 1), (4, 1), (1, 2), (1, 3), (2, 3)}
    return MazeState(W, H, (1, 1), pellets=frozenset(dots), walls=frozenset(walls), direction=direction,
                     wrap=False, timestamp=10.0)


class V21Corner(unittest.TestCase):
    def test_corner_prefers_turn_over_turn_back(self):
        # heading LEFT along the (eaten) top row into the corner (1,1): "right" is the turn-back, "down" the turn.
        st = _corner_state(Direction.LEFT)
        st = MazeState(st.width, st.height, (1, 1), pellets=frozenset({(1, 2), (1, 3), (2, 3), (5, 1), (5, 2), (5, 3)}),
                       walls=st.walls, direction=Direction.LEFT, wrap=False, timestamp=10.0)
        with _Sw(**{k: True for k in V21}):
            plan = _new().choose(st)
        self.assertIsNotNone(plan)
        self.assertEqual(plan.direction, Direction.DOWN)


if __name__ == "__main__":
    unittest.main()
