"""maze planner v19: switches, knobs and the risk calibration map."""
import unittest

import arena_bot.v14_planner as VP
from arena_bot.v14_planner import V14Config


SW = ("MAZE_PU_ESCAPE_V19", "MAZE_HUNT_V19", "MAZE_TURNGAP_V19", "MAZE_S1_HYST_V19", "MAZE_JIGGLE_CALM_V19",
      "MAZE_FM_KIN_V19", "MAZE_FM_CHAIN_V19", "MAZE_FM_CALIB_V19", "MAZE_ICON_NOT_DOT_V19", "MAZE_GOLD_SEEK_V19",
      "MAZE_CALM_REV_V21")
# shipped defaults (gate; v21: E4, E5 and the v21 calm
# reversal rule on; "all off" also switches the v21 rule off, so it is still the v18 search)
SHIPPED = {k: k in ("MAZE_PU_ESCAPE_V19", "MAZE_HUNT_V19", "MAZE_ICON_NOT_DOT_V19", "MAZE_GOLD_SEEK_V19",
                    "MAZE_S1_HYST_V19", "MAZE_JIGGLE_CALM_V19", "MAZE_CALM_REV_V21") for k in SW}


from tests.v23_off import setUpModule, tearDownModule  # noqa: E402,F401  (v23 has its own tests)


class V19Switches(unittest.TestCase):
    def test_defaults(self):
        for k, v in SHIPPED.items():
            self.assertIs(getattr(VP, k), v, k)

    def test_knobs(self):
        c = V14Config()
        self.assertEqual(c.net_dots_v19, 40)
        self.assertEqual(c.fm_speed, {1: 0.720, 2: 0.778, 3: 0.853, 4: 0.906, 5: 0.973})
        self.assertEqual(c.fm_p_chase[5], 0.61)
        self.assertEqual(c.fm_p_flee[1], 0.36)
        self.assertAlmostEqual(c.fm_edible_k, 0.55)
        self.assertEqual(c.fh_eat_share[0], 0.83)

    def test_calibration_map(self):
        g = VP._fm_g
        self.assertEqual(g(1, 0.0), 0.0)
        self.assertAlmostEqual(g(2, 0.222), 0.0289)          # an iso bin centre
        self.assertAlmostEqual(g(4, 0.334), 0.0954)
        self.assertAlmostEqual(g(5, 1.0), 0.7273)
        self.assertAlmostEqual(g(3, 0.24), (0.0289 + 0.0349) / 2, places=6)   # linear between centres
        xs = [i / 200 for i in range(201)]
        for lv in (1, 4, 5):
            ys = [g(lv, x) for x in xs]
            self.assertEqual(ys, sorted(ys), lv)               # monotone
            self.assertLess(g(lv, 0.3), 0.3 / 2.5, lv)          # mid risks: the open loop is 3-10x pessimistic


if __name__ == "__main__":
    unittest.main()
