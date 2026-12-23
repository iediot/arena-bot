"""maze v18: five planner fixes from the live v19.12m games, one module switch
each in arena_bot/v14_planner.py."""
from __future__ import annotations

import unittest
from dataclasses import replace

from arena_bot import v14_planner as VP
from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import V14Config, V14MazePlanner

SWITCHES = ("MAZE_COAST_GUARD_V18", "MAZE_GOLD_HOLD_V18", "MAZE_SOFT_FAR_V18", "MAZE_STALL_V18",
            "MAZE_START_MARGIN_V18", "MAZE_LOOP_REGION_V18")

# an L2 (21x15) walls
L2_WALLS = ["#####################",
            "#...................#",
            "#.###.###########.#.#",
            "#...#.........#.#...#",
            "#.#.#.#######.#.###.#",
            "#.#.#...#...#.#...#.#",
            "#.#.###.#.###.#.#.#.#",
            ".....................",
            "#.#.#######.#.#.#####",
            "#.#.........#.#.#...#",
            "#.###########.#.#.#.#",
            "#...#...#.....#.....#",
            "#.#.#.#.#.#########.#",
            "#.....#.............#",
            "#####################"]
WALLS = frozenset((x, y) for y, row in enumerate(L2_WALLS) for x, ch in enumerate(row) if ch == "#")


from tests.v23_off import setUpModule, tearDownModule  # noqa: E402,F401  (v23 has its own tests)


class _Switches:
    """Set module switches for one test and restore them after."""

    def __init__(self, **kw):
        self.kw = kw
        self.old = {}

    def __enter__(self):
        for k, v in self.kw.items():
            self.old[k] = getattr(VP, k)
            setattr(VP, k, v)
        return self

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(VP, k, v)


def _only(name):
    """All v18 switches off except ``name`` (None = all off)."""
    return {k: (k == name) for k in SWITCHES}


def _planner(cfg=None, lives=3, tl=40.0):
    V14MazePlanner._BOARD_CLOCK.clear()
    pl = V14MazePlanner(v14=cfg or V14Config())
    pl.lives_hint = lives
    pl.time_left_hint = tl
    return pl


def _state(player, heading, dots, ts=100.0, **kw):
    return MazeState(21, 15, player, pellets=frozenset(dots), walls=WALLS, direction=heading, wrap=True,
                     timestamp=ts, **kw)


class Defaults(unittest.TestCase):
    def test_tag(self):
        from arena_bot import appinfo
        self.assertEqual(appinfo.MAZE_PLANNER_TAG, "v24")    # v19 build (v18 switches unchanged)
        self.assertIn("maze planner v24", appinfo.version_line())

    def test_switch_defaults(self):
        # the gate decides what ships
        # gate (seeds 1-300, both sets): S1 and S6 ship on, S2-S5 off
        on = {"MAZE_COAST_GUARD_V18", "MAZE_LOOP_REGION_V18"}
        for k in SWITCHES:
            self.assertIs(getattr(VP, k), k in on, k)

    def test_knobs(self):
        c = V14Config()
        self.assertEqual((c.coast_n, c.coast_r, c.coast_t, c.coast_pen), (12, 4, 10, 200.0))
        self.assertEqual((c.gold_hold_s, c.gold_hold_alive, c.gold_hold_strict), (1.5, 0.3, 2))
        self.assertEqual(c.soft_far_k, 0.4)
        self.assertEqual((c.stall_s, c.stall_tau, c.stall_max), (6.0, 4.0, 4.0))
        self.assertEqual((c.start_s, c.start_margin), (8.0, 2))
        self.assertEqual((c.region_loop_min, c.region_k), (30, 0.5))


# ------------------------------------------------------------------ S1 coast guard
# L2 t=158.85: the forecast cell (10,1) heading left, the last dots (6..9,1) straight ahead in row 1, 23 s on the clock.
# v16.12+ planned "left, path 2" (eat two, turn later); a 0.6 s vision pause let the player coast through all of them.
ROW_DOTS = [(6, 1), (7, 1), (8, 1), (9, 1)]


class CoastGuard(unittest.TestCase):
    def _first(self, switches, dots=ROW_DOTS, cfg=None):
        with _Switches(**switches):
            pl = _planner(cfg, tl=25.0)
            plan = pl.choose(_state((10, 1), Direction.LEFT, dots, powerups=frozenset({(19, 12)}),
                                    powerup_kinds=frozenset({((19, 12), "flameHunter")})))
            self.assertEqual(pl.v14stats["errors"], 0)
            return plan.path[0], pl

    def test_v1612_runs_into_the_row(self):
        step, _pl = self._first(_only(None))
        self.assertEqual(step, (9, 1))

    def test_guard_turns_back(self):
        step, pl = self._first(_only("MAZE_COAST_GUARD_V18"))
        self.assertEqual(step, (11, 1))
        self.assertGreater(pl.v14stats.get("v18_coast", 0), 0)

    def test_no_charge_when_a_dot_elsewhere_stays(self):
        dots = [(8, 1), (9, 1), (1, 13), (2, 13), (3, 13), (4, 13), (5, 13)]
        off, _ = self._first(_only(None), dots)
        on, pl = self._first(_only("MAZE_COAST_GUARD_V18"), dots)
        self.assertEqual(off, on)
        self.assertEqual(on, (9, 1))

    def test_inert_when_clearing_is_allowed(self):
        cfg = V14Config()
        cfg.farm_to_clock = False                          # the never-clear rule is off -> nothing to guard
        step, pl = self._first(_only("MAZE_COAST_GUARD_V18"), cfg=cfg)
        self.assertEqual(step, (9, 1))
        self.assertNotIn("v18_coast", pl.v14stats)

    def test_wall_stops_the_coast(self):
        # the kept dot round a corner (a bend stops the player without a key): no charge for the bend
        with _Switches(**_only("MAZE_COAST_GUARD_V18")):
            pl = _planner(tl=25.0)
            pl.choose(_state((3, 3), Direction.UP, [(1, 3), (1, 4), (1, 5)]))
            self.assertEqual(pl.v14stats["errors"], 0)


# ------------------------------------------------------------------ S2 diamond hold
GOLD = (19, 9)


def _gold_state(ts, player=(13, 7), heading=Direction.RIGHT):
    dots = [(x, 13) for x in range(1, 6)] + [(x, 1) for x in range(1, 10)]
    return _state(player, heading, dots, ts=ts, enemies=frozenset({(19, 5)}), powerups=frozenset({GOLD}),
                  powerup_kinds=frozenset({(GOLD, "goldRush")}))


class GoldHold(unittest.TestCase):
    def _run(self, switches, hold):
        # gold_must_alive 0.99: the route's soft risk (a flame next to the diamond) is above it -> no must-take,
        # unless the hold (a commit to this diamond 0.4 s ago) applies its own floor (gold_hold_alive 0.3)
        cfg = V14Config()
        cfg.gold_must_alive = 0.999
        with _Switches(**switches):
            pl = _planner(cfg)
            if hold:
                pl.choose(_gold_state(99.6))           # first sight (sets the icon's first-seen time)
                gi = pl._topo.idx[GOLD]
                pl._v18_ghold = (99.6, {gi})
            pl.choose(_gold_state(100.0))
            self.assertEqual(pl.v14stats["errors"], 0)
            return pl

    def test_no_commit_below_the_alive_floor(self):
        pl = self._run(_only("MAZE_GOLD_HOLD_V18"), hold=False)
        self.assertNotEqual(pl._gold_status, "commit")

    def test_recent_commit_holds(self):
        pl = self._run(_only("MAZE_GOLD_HOLD_V18"), hold=True)
        self.assertEqual(pl._gold_status, "commit")

    def test_switch_off_ignores_the_hold(self):
        pl = self._run(_only(None), hold=True)
        self.assertNotEqual(pl._gold_status, "commit")

    def test_hold_expires(self):
        cfg = V14Config()
        cfg.gold_must_alive = 0.999
        with _Switches(**_only("MAZE_GOLD_HOLD_V18")):
            pl = _planner(cfg)
            pl.choose(_gold_state(99.6))
            pl._v18_ghold = (100.0 - cfg.gold_hold_s - 0.2, {pl._topo.idx[GOLD]})
            pl.choose(_gold_state(100.0))
            self.assertNotEqual(pl._gold_status, "commit")


# ------------------------------------------------------------------ S3 soft-risk calibration
class SoftFar(unittest.TestCase):
    def _cands(self, switches, enemies):
        with _Switches(**switches):
            pl = _planner()
            dots = [(x, 13) for x in range(1, 20)] + [(x, 9) for x in range(3, 12)]
            pl.choose(_state((10, 7), Direction.RIGHT, dots, enemies=frozenset(enemies)))
            self.assertEqual(pl.v14stats["errors"], 0)
            return {c[0]: c for c in pl.last_candidates}

    def test_far_risk_is_scaled(self):
        # one flame 9+ cells away: both moves are worst-case safe, only the far (tick > h_hard) soft risk differs.
        # Every route's risk can only shrink, so each move's best value can only rise.
        off = self._cands(_only(None), {(1, 7)})
        on = self._cands(_only("MAZE_SOFT_FAR_V18"), {(1, 7)})
        self.assertEqual(set(off), set(on))
        self.assertTrue(all(c[2] == 99 for c in list(on.values()) + list(off.values())), (on, off))
        self.assertTrue(all(on[k][1] >= off[k][1] - 1e-9 for k in on), (on, off))
        self.assertTrue(any(on[k][1] > off[k][1] + 1.0 for k in on), (on, off))

    def test_risk_after_a_worst_case_failure_is_unchanged(self):
        # the left move fails the worst case at tick 7 (flame at (1,1)): its value is the same with S3 on
        off = self._cands(_only(None), {(1, 1)})
        on = self._cands(_only("MAZE_SOFT_FAR_V18"), {(1, 1)})
        self.assertLessEqual(off["left"][2], 12)
        self.assertEqual(on["left"], off["left"])

    def test_no_flames_no_change(self):
        self.assertEqual(self._cands(_only(None), set()), self._cands(_only("MAZE_SOFT_FAR_V18"), set()))


# ------------------------------------------------------------------ S4 stall breaker
class Stall(unittest.TestCase):
    def test_escalates_only_after_the_stall(self):
        dots = [(x, 13) for x in range(1, 20)]
        with _Switches(**_only("MAZE_STALL_V18")):
            pl = _planner()
            for i, ts in enumerate((100.0, 103.0, 105.9)):
                pl.choose(_state((10, 7), Direction.RIGHT, dots, ts=ts))
            self.assertNotIn("v18_stall", pl.v14stats)
            pl.choose(_state((10, 7), Direction.RIGHT, dots, ts=107.0))
            self.assertEqual(pl.v14stats.get("v18_stall"), 1)
            # a pellet eaten restarts the clock
            pl.choose(_state((10, 7), Direction.RIGHT, dots[1:], ts=107.2))
            self.assertEqual(pl.v14stats.get("v18_stall"), 1)
            self.assertEqual(pl.v14stats["errors"], 0)

    def test_not_while_farming(self):
        with _Switches(**_only("MAZE_STALL_V18")):
            pl = _planner()
            for ts in (100.0, 110.0, 120.0):
                pl.choose(_state((10, 7), Direction.RIGHT, [(1, 13), (2, 13)], ts=ts))   # <= farm_k dots
            self.assertNotIn("v18_stall", pl.v14stats)

    def test_off(self):
        dots = [(x, 13) for x in range(1, 20)]
        with _Switches(**_only(None)):
            pl = _planner()
            for ts in (100.0, 110.0, 120.0):
                pl.choose(_state((10, 7), Direction.RIGHT, dots, ts=ts))
            self.assertNotIn("v18_stall", pl.v14stats)


# ------------------------------------------------------------------ S5 level-start margin
def _open_board(W, H):
    walls = {(x, y) for x in range(W) for y in range(H) if x in (0, W - 1) or y in (0, H - 1)}
    walls |= {(x, y) for x in range(2, W - 2, 2) for y in range(2, H - 2, 2)}
    return frozenset(walls)


class StartMargin(unittest.TestCase):
    def _run(self, switches, W, H, times):
        walls = _open_board(W, H)
        dots = [(x, 1) for x in range(1, W - 1)]
        with _Switches(**switches):
            pl = _planner()
            for ts in times:
                pl.choose(MazeState(W, H, (1, H - 2), pellets=frozenset(dots), walls=walls, direction=Direction.RIGHT,
                                    wrap=False, timestamp=ts, enemies=frozenset({(W - 2, H - 2)})))
            self.assertEqual(pl.v14stats["errors"], 0)
            return pl.v14stats.get("v18_start", 0)

    def test_first_seconds_of_l5(self):
        self.assertEqual(self._run(_only("MAZE_START_MARGIN_V18"), 25, 17, (100.0, 104.0, 107.9, 108.5, 112.0)), 3)

    def test_not_on_l1_l3(self):
        self.assertEqual(self._run(_only("MAZE_START_MARGIN_V18"), 21, 15, (100.0, 101.0)), 0)
        self.assertEqual(self._run(_only("MAZE_START_MARGIN_V18"), 23, 15, (100.0, 101.0)), 0)

    def test_off(self):
        self.assertEqual(self._run(_only(None), 25, 17, (100.0, 101.0)), 0)


# ------------------------------------------------------------------ S6 loop regions
# an L5 (25x17): the upper half hangs off (23,8) (from the wrap row 9) and has 6 loops inside;
# 85 dots were left at the clock, 80 of them up there; the bot spent t=364-407 circling the lower half.
L5_WALLS = ["#########################",
            "#.....#...#.........#...#",
            "#.#.#.#.#.#.###.###.#.#.#",
            "#.....#.#.............#.#",
            "#.#####.#.#####.#######.#",
            "#.........#...#...#.....#",
            "###########.#.###.#.#.###",
            "#.....#...#.#...#...#...#",
            "#.###.#.#.#.#.#.#######.#",
            ".........................",
            "#.#########.#.#######.#.#",
            "#...#.....#.#...#.....#.#",
            "#.#.#.###.#.#.#.#.#####.#",
            "#.#.#...#...#.#...#.....#",
            "#.#.###.#.###.#####.###.#",
            "#.......#...............#",
            "#########################"]
L5W = frozenset((x, y) for y, row in enumerate(L5_WALLS) for x, ch in enumerate(row) if ch == "#")
L5_DOTS = [(x, y) for y in range(1, 6) for x in range(1, 24) if (x, y) not in L5W and y != 4] + \
          [(17, 11), (18, 11), (19, 11), (20, 11)]


def _l5_state(enemies, player=(23, 10), heading=Direction.UP, ts=100.0):
    return MazeState(25, 17, player, pellets=frozenset(L5_DOTS), walls=L5W, direction=heading, wrap=True,
                     timestamp=ts, enemies=frozenset(enemies))


class LoopRegion(unittest.TestCase):
    def test_mask(self):
        T = VP._Topo(_l5_state(()))
        pm, lr = T.pocket_mask(), T.loop_region_mask(12)
        inr = {c for c, i in T.idx.items() if lr[i]}
        self.assertEqual(sum(pm), 82)                   # the whole upper half is behind the bridge
        self.assertEqual(len(inr), 69)                  # its 44 + 13 + 12-cell loop parts
        self.assertTrue(all(y <= 7 for _x, y in inr))
        for c in ((23, 8), (22, 7), (21, 6), (1, 4)):   # entrance corridor and dead-end stubs: full risk
            self.assertNotIn(c, inr)
        self.assertIn((5, 3), inr)
        self.assertNotIn((12, 5), inr)                  # the ring off the main part (11..13,5) is main-connected
        self.assertEqual(sum(T.loop_region_mask(50)), 0)
        lr30 = T.loop_region_mask(30)                   # the shipped default: only its 44-cell loop part
        self.assertEqual(sum(lr30), 44)
        self.assertTrue(all(lr[i] for i in range(T.N) if lr30[i]))

    def _cands(self, switches, enemies):
        with _Switches(**switches):
            pl = _planner(lives=1)
            pl.choose(_l5_state(enemies))
            self.assertEqual(pl.v14stats["errors"], 0)
            return {c[0]: c for c in pl.last_candidates}

    def test_entering_is_rated_safer(self):
        # a lower-half flame on the wrap row (it could follow through the entrance) and one in the bottom-left
        en = {(4, 9), (2, 15)}
        off = self._cands(_only(None), en)
        on = self._cands(_only("MAZE_LOOP_REGION_V18"), en)
        self.assertIn("up", off)
        self.assertEqual(off["up"][2], 99)
        self.assertGreater(on["up"][3], off["up"][3])
        self.assertGreaterEqual(on["up"][1], off["up"][1])

    def test_no_region_no_change(self):
        # the L2 board of the same game has no loop region behind a bridge: S6 changes nothing there
        T = VP._Topo(_state((10, 7), Direction.RIGHT, ()))
        self.assertEqual(sum(T.loop_region_mask(12)), 0)
        off = SoftFar()._cands(_only(None), {(1, 7)})
        on = SoftFar()._cands(_only("MAZE_LOOP_REGION_V18"), {(1, 7)})
        self.assertEqual(off, on)

    def test_escape_routes_through_the_region_count_too(self):
        # no dots up there: routes still pass through it (room to dodge), so its risk is lower with S6
        st = replace(_l5_state({(4, 9)}), pellets=frozenset({(17, 11), (18, 11), (19, 13)}))
        res = []
        for sw in (_only(None), _only("MAZE_LOOP_REGION_V18")):
            with _Switches(**sw):
                pl = _planner(lives=1)
                pl.choose(st)
                res.append({c[0]: c for c in pl.last_candidates})
        self.assertGreater(res[1]["up"][3], res[0]["up"][3])
        self.assertEqual(res[1]["down"], res[0]["down"])

if __name__ == "__main__":
    unittest.main()
