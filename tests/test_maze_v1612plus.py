"""flow-v19.5m3 (Maze 'v16.12+'): the v16.12 Maze (rev10) without the edge-banner zone, plus the m2 L5
known-grid snap and recorder fixes, and three fixes from the live v19.5m2 games:

A. an icon's dim blink phase read as a wall no longer drops the icon (rec 20261214T204735314Z, L2 t=119.3-121.1);
B. anti-jiggle reversal lock (rec 20261214T204018035Z, L2 t=141.0-148.6), OFF by default: it failed the replay gate;
C. the L5 snap / clip / blink-hold counters are in the Maze rec_stats event.

The fixtures below are taken from those recordings (frames.jsonl / events.jsonl), so the tests do not need the logs."""
from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from arena_bot import decision_rec
from arena_bot.iqos_maze import IQOSMazeConfig, IQOSMazeTracker
from arena_bot.maze import MazeState
from arena_bot.model import Direction
from arena_bot.v14_planner import _DIDX, V14Config, V14MazePlanner


from tests.v23_off import setUpModule, tearDownModule  # noqa: E402,F401  (v23 has its own tests)


class SwitchSet(unittest.TestCase):
    def test_vision(self):
        self.assertFalse(IQOSMazeTracker.EDGE_BANNER)
        self.assertEqual(IQOSMazeTracker.HIDDEN_MAX_OVERLAY, 20)
        self.assertTrue(IQOSMazeTracker.WALL_DEBOUNCE)
        self.assertTrue(IQOSMazeTracker.ICON_WALL_HOLD)
        from arena_bot import iqos_maze
        self.assertTrue(iqos_maze.SNAP_KNOWN_GRID)

    def test_controller(self):
        from arena_bot.controller import Controller
        self.assertTrue(Controller.CHAIN_REQUIRE_ACK)
        self.assertTrue(Controller.STUCK_WATCHDOG)

    def test_planner(self):
        cfg = V14Config()
        self.assertEqual(cfg.end_sweep_s, 3.0)
        self.assertTrue(cfg.keep_white)
        self.assertEqual(cfg.presweep_w, 1.0)
        self.assertEqual(cfg.jiggle_lock_s, 0.0)      # fix B failed the replay gate: off

    def test_tag(self):
        from arena_bot import appinfo
        self.assertEqual(appinfo.MAZE_PLANNER_TAG, "v24")    # maze v19 (was v18, v16.12+)
        self.assertEqual(appinfo.SNAKE_PLANNER_TAG, "v19.13")    # v19.13 tree, maze v16.12+ (was v19.12, v19.11, v19.10, v19.9, v19.8, v19.7, v19.6, v19.5)
        self.assertIn("maze planner v24", appinfo.version_line())


# ------------------------------------------------------------------ A: icon blink read as a wall
# rec 20261214T204735314Z, L2, goldRush at (2,7): per recorded frame, what the cell read as.
# I = the icon (in ``pu``), W = a wall (walls_change added (2,7)), H = an unknown 'H' hazard sprite on it.
BLINK = [(118.922, 'I'), (118.982, 'I'), (119.04, 'I'), (119.099, 'I'), (119.156, 'I'), (119.217, 'I'),
         (119.283, 'I'), (119.336, 'W'), (119.398, 'W'), (119.457, 'W'), (119.514, 'H'), (119.574, 'I'),
         (119.636, 'I'), (119.692, 'W'), (119.758, 'W'), (119.816, 'H'), (119.876, 'I'), (119.937, 'I'),
         (119.993, 'W'), (120.051, 'W'), (120.109, 'W'), (120.168, 'H'), (120.233, 'I'), (120.285, 'W'),
         (120.351, 'W'), (120.411, 'W'), (120.476, 'H'), (120.533, 'I'), (120.595, 'I'), (120.651, 'W'),
         (120.711, 'W'), (120.776, 'H'), (120.833, 'I'), (120.893, 'I'), (120.959, 'W'), (121.016, 'W'),
         (121.078, 'H'), (121.136, 'I'), (121.193, 'I')]
ICON = (2, 7)


def _walls(wall_at_icon):
    w = np.zeros((15, 21), bool)
    w[0, :] = w[-1, :] = True
    w[3, 2] = True                      # an unrelated wall
    if wall_at_icon:
        w[ICON[1], ICON[0]] = True
    return w


class IconBlinkWall(unittest.TestCase):
    def _run(self, hold=True):
        """Drive the tracker's wall step and pickup memory as observe() does: an icon sighting ('I') and an occluding
        'H' sprite refresh the memory; a wall frame does not (and removes the icon when the cell is a wall)."""
        tr = IQOSMazeTracker(IQOSMazeConfig(adaptive=True, wrap=True))
        tr.ICON_WALL_HOLD = hold
        prev = _walls(False)
        opened, lost = [], None
        for ts, read in BLINK:
            walls = _walls(read == 'W')
            if tr.ICON_WALL_HOLD:
                walls = tr._icon_blink_walls(walls, prev, ts)
            is_wall = bool(walls[ICON[1], ICON[0]])
            if read in ('I', 'H'):
                tr._powerup_mem[ICON] = ts
            elif is_wall and ICON in tr._powerup_mem:
                del tr._powerup_mem[ICON]           # observe(): "invalid" (the v16.12 loss)
                lost = lost or ts
            opened.append(not is_wall)
            prev = walls
        return tr, opened, lost

    def test_recorded_blink_keeps_the_diamond(self):
        tr, opened, lost = self._run(hold=True)
        self.assertTrue(all(opened))
        self.assertIsNone(lost)
        self.assertIn(ICON, tr._powerup_mem)
        self.assertEqual(tr.icon_wall_holds, sum(1 for _t, r in BLINK if r == 'W'))   # 15 wall frames

    def test_without_the_fix_the_first_wall_frame_drops_it(self):
        _tr, opened, lost = self._run(hold=False)
        self.assertEqual(lost, 119.336)
        self.assertEqual(sum(1 for o in opened if not o), 15)

    def test_hold_is_bounded_by_the_blink_period(self):
        tr = IQOSMazeTracker(IQOSMazeConfig(adaptive=True, wrap=True))
        tr._powerup_mem[ICON] = 10.0
        prev = _walls(False)
        self.assertFalse(tr._icon_blink_walls(_walls(True), prev, 10.0 + tr.ICON_WALL_HOLD_S - 0.01)[7, 2])
        self.assertTrue(tr._icon_blink_walls(_walls(True), prev, 10.0 + tr.ICON_WALL_HOLD_S + 0.01)[7, 2])

    def test_only_new_walls_on_remembered_icon_cells(self):
        tr = IQOSMazeTracker(IQOSMazeConfig(adaptive=True, wrap=True))
        tr._powerup_mem[ICON] = 10.0
        w = _walls(True)
        w[5, 5] = True                                       # a new wall elsewhere: not an icon cell
        out = tr._icon_blink_walls(w, _walls(False), 10.1)
        self.assertFalse(out[7, 2])
        self.assertTrue(out[5, 5])
        # a cell that already was a wall stays a wall
        self.assertTrue(tr._icon_blink_walls(_walls(True), _walls(True), 10.1)[7, 2])
        # no previous frame / no memory: unchanged
        self.assertTrue(tr._icon_blink_walls(_walls(True), None, 10.1)[7, 2])
        tr._powerup_mem.clear()
        self.assertTrue(tr._icon_blink_walls(_walls(True), _walls(False), 10.1)[7, 2])


# ------------------------------------------------------------------ B: anti-jiggle
# rec 20261214T204018035Z, L2 (21x15), t=141.722 / 141.901: the player at (7,2) going up, then down; the controller
# plans from the 1-tick forecast cell ((7,1) / (7,3)). Recorded candidates: heading up "down -33.0 / right -34.0",
# heading down "up -41.0 / left -42.7" -> 21 alternating u/d keys in 7.6 s.
JIG_WALLS = ["#####################",
             "#.....#.........#...#",
             "#.###.#.#.#####.#.#.#",
             "#.#.....#...#.....#.#",
             "#.#.#######.#.###.#.#",
             "#.........#.....#...#",
             "#######.#.###.#.###.#",
             ".....................",
             "#.###############.#.#",
             "#.#...#...#.......#.#",
             "#.#.#.#.#.#.#.#####.#",
             "#.#.#...#...#.#.....#",
             "#.#.#########.#.###.#",
             "#.............#.....#",
             "#####################"]
JIG_DOTS = [(6, 3), (9, 2), (9, 3), (10, 3), (11, 3), (11, 4), (11, 5), (12, 5), (13, 10), (13, 11), (13, 12)]
JIG_ORBS = [(11, 5), (13, 12)]


def _jig_state(ts, heading, forecast):
    walls = frozenset((x, y) for y, row in enumerate(JIG_WALLS) for x, ch in enumerate(row) if ch == "#")
    return MazeState(21, 15, forecast, pellets=frozenset(JIG_DOTS) - {forecast}, walls=walls, direction=heading,
                     wrap=True, timestamp=ts, bonuses=frozenset(JIG_ORBS), powerups=frozenset({(11, 10)}),
                     powerup_kinds=frozenset({((11, 10), "utility")}))


def _cfg(**kw):
    cfg = V14Config()
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def _jig_run(lock_s, v21=False):
    """v21: the calm-movement switches (MAZE_CALM_REV_V21, E4, E5) are off here unless v21=True, so the v19.5m3 lock
    is tested on its own"""
    import arena_bot.v14_planner as VP
    old = {k: getattr(VP, k) for k in ("MAZE_CALM_REV_V21", "MAZE_JIGGLE_CALM_V19", "MAZE_S1_HYST_V19")}
    for k in old:
        setattr(VP, k, v21)
    try:
        return _jig_run0(lock_s)
    finally:
        for k, v in old.items():
            setattr(VP, k, v)


def _jig_run0(lock_s):
    V14MazePlanner._BOARD_CLOCK.clear()
    pl = V14MazePlanner(v14=_cfg(jiggle_lock_s=lock_s))
    pl.lives_hint = 3
    out = []
    t = 141.722
    for i in range(12):                 # open loop: the recorded alternation, ~0.18 s per decision
        up = i % 2 == 0
        pl.time_left_hint = 40.872 - (t - 141.722)
        st = _jig_state(t, Direction.UP if up else Direction.DOWN, (7, 1) if up else (7, 3))
        plan = pl.choose(st)
        out.append((up, plan.path[0] if plan.path else None, [c[0] for c in pl.last_candidates[:2]]))
        t += 0.18
    return pl, out


class AntiJiggle(unittest.TestCase):
    def test_recorded_fork_jiggles_without_the_lock(self):
        pl, out = _jig_run(0.0)
        self.assertEqual(pl.v14stats["errors"], 0)
        # every decision is the reversal: from (7,1) back down to (7,2), from (7,3) back up to (7,2)
        self.assertTrue(all(step == (7, 2) for _up, step, _c in out), out)
        self.assertNotIn("jiggle_lock", pl.v14stats)

    def test_v21_no_jiggle_even_without_the_lock(self):
        # v21 (default): the turn-back at the corner is a reversal, calm needs rev_calm: at most the first decision
        # turns back, the rest go on
        pl, out = _jig_run(0.0, v21=True)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertLessEqual(sum(1 for _up, step, _c in out if step == (7, 2)), 1, out)

    def test_lock_refuses_the_second_reversal_within_a_second(self):
        pl, out = _jig_run(1.0)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertGreater(pl.v14stats.get("jiggle_lock", 0), 0)
        reversals = [i for i, (_up, step, _c) in enumerate(out) if step == (7, 2)]
        self.assertLessEqual(len(reversals), len(out) // 2, out)
        self.assertEqual(out[0][1], (7, 2))                         # the first reversal is free
        self.assertEqual(out[1][1], (6, 3))                         # then: left from (7,3), not back up

    def test_threat_is_never_locked(self):
        # a flame in the corridor ahead makes the non-reversing move unsafe: the reversal passes the lock
        V14MazePlanner._BOARD_CLOCK.clear()
        pl = V14MazePlanner(v14=_cfg(jiggle_lock_s=1.0))
        pl.lives_hint = 3
        pl.time_left_hint = 40.0
        pl._jig_rev = (100.0, _DIDX[Direction.DOWN], 100.0, True)  # the reversal to "down" 0.2 s ago, acted
        st = _jig_state(100.2, Direction.DOWN, (7, 3))
        st = replace(st, enemies=frozenset({(5, 3)}), enemy_predictions=frozenset({(6, 3)}))
        plan = pl.choose(st)
        self.assertEqual(pl.v14stats["errors"], 0)
        self.assertNotIn("jiggle_lock", pl.v14stats)
        self.assertEqual(plan.path[0], (7, 2))


# ------------------------------------------------------------------ C: rec_stats carries the tracker counters
class RecStatsVis(unittest.TestCase):
    def _rec(self, ctl):
        rec = decision_rec.Recorder.__new__(decision_rec.Recorder)
        rec._last_ctl = ctl
        return rec

    def test_maze_counters(self):
        from arena_bot.adapters import AdaptiveMazeTracker
        tr = AdaptiveMazeTracker()
        tr.tracker.grid_snaps = 2
        tr.tracker.last_grid_snap = "27x17 -> 25x17 at +0,+0 (edge 0.95)"
        tr.tracker.clip_rejects = 1
        tr.tracker.icon_wall_holds = 15
        vis = self._rec(SimpleNamespace(kind="maze", tracker=tr))._maze_vis()
        self.assertEqual(vis, {"vis": {"grid_snaps": 2, "last_grid_snap": "27x17 -> 25x17 at +0,+0 (edge 0.95)",
                                       "clip_rejects": 1, "icon_wall_holds": 15}})

    def test_fresh_tracker_reports_zero(self):
        from arena_bot.adapters import AdaptiveMazeTracker
        vis = self._rec(SimpleNamespace(kind="maze", tracker=AdaptiveMazeTracker()))._maze_vis()
        self.assertEqual(vis["vis"]["grid_snaps"], 0)
        self.assertIsNone(vis["vis"]["last_grid_snap"])

    def test_snake_rec_stats_unchanged(self):
        self.assertEqual(self._rec(SimpleNamespace(kind="flow", tracker=object()))._maze_vis(), {})
        self.assertEqual(self._rec(None)._maze_vis(), {})

    def test_event_carries_vis(self):
        from arena_bot.adapters import AdaptiveMazeTracker
        tr = AdaptiveMazeTracker()
        tr.tracker.grid_snaps = 1
        rec = self._rec(SimpleNamespace(kind="maze", tracker=tr))
        rec.cost_n, rec.cost_s, rec.cost_max, rec.cost_hist = 1, 0.0, 0.0, [1, 0, 0, 0]
        rec.errors, rec.last_error, rec.flushes, rec.slow = 0, "", 0, []
        seen = []
        rec.event = lambda name, **kw: seen.append((name, kw))
        rec._stats_event("periodic")
        self.assertEqual(seen[0][0], "rec_stats")
        self.assertEqual(seen[0][1]["vis"]["grid_snaps"], 1)


if __name__ == "__main__":
    unittest.main()
