"""SMALL PATCH (Windows only, off by default): a few known walls reading as open next to a visible player no longer veto the whole frame (the bot
kept no key for 1-5 s live); a large obscured region still does."""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from arena_bot.iqos_maze import IQOSMazeConfig, IQOSMazeTracker


def _boards(hole):
    rows, cols = 9, 11
    prev = np.zeros((rows, cols), bool)
    prev[0, :] = prev[-1, :] = prev[:, 0] = prev[:, -1] = True
    prev[2:7, 2:9] = True                      # a solid wall block in the middle (known)
    walls = prev.copy()
    for r, c in hole:
        walls[r, c] = False                    # known walls now read as open
    return prev, walls


def _run(tracker, hole, player=(1.0, 1.0)):
    prev, walls = _boards(hole)
    known = np.ones_like(prev)
    pix = (None,) * 7 + (None,)
    ev = {"visible": False, "content": 0, "diff": 56.0, "structure": 0.44}
    with mock.patch.object(IQOSMazeTracker, "_square_cells", staticmethod(lambda *a: walls.copy())), \
            mock.patch.object(IQOSMazeTracker, "_region_evidence", lambda self, *a, **k: ev):
        players = [SimpleNamespace(center=player)]
        return tracker._obscured(walls, prev, known, np.zeros_like(prev), set(), players, 1.0, pix)


class SmallPatch(unittest.TestCase):
    def setUp(self):
        self.t = IQOSMazeTracker(IQOSMazeConfig(cols=11, rows=9, wrap=False))
        self.t.SMALL_PATCH = True              # Windows (the host turns it on per tracker)

    def test_off_by_default(self):
        t = IQOSMazeTracker(IQOSMazeConfig(cols=11, rows=9, wrap=False))
        self.assertFalse(t.SMALL_PATCH)
        why = _run(t, [(3, 4), (3, 5), (4, 4), (4, 5)])
        self.assertIn("partly hidden", why)
        self.assertIsNone(t._patch)

    def test_small_patch_is_played_around(self):
        why = _run(self.t, [(3, 4), (3, 5), (4, 4), (4, 5)])
        self.assertEqual(why, "")
        self.assertIsNotNone(self.t._patch)
        self.assertEqual(int(self.t._patch.sum()), 4)

    def test_player_inside_the_patch_keeps_the_veto(self):
        why = _run(self.t, [(3, 4), (3, 5), (4, 4), (4, 5)], player=(4.0, 3.0))
        self.assertIn("partly hidden", why)
        self.assertIsNone(self.t._patch)

    def test_large_region_keeps_the_veto(self):
        hole = [(r, c) for r in range(2, 7) for c in range(2, 9)]      # 35 cells
        why = _run(self.t, hole)
        self.assertIn("partly hidden", why)
        self.assertIsNone(self.t._patch)

    def test_kill_switch(self):
        self.t.SMALL_PATCH = False
        why = _run(self.t, [(3, 4), (3, 5), (4, 4), (4, 5)])
        self.assertIn("partly hidden", why)


class PlatformFlags(unittest.TestCase):
    """The small patch and the L4/L5 fallback are on for the Windows backend only; a profile value wins."""

    def test_backend_defaults_and_profile_override(self):
        from arena_bot.profile import maze_platform_flags
        from arena_bot.profile import Profile

        class Win:
            MAZE_SMALL_PATCH = True
            MAZE_L45_SAFETY = True

        class Mac:
            pass
        p = Profile()
        Win.MAZE_DIRECT_HUNT = True
        self.assertEqual(maze_platform_flags(p, Win()), {"small_patch": True, "l45_safety": True, "direct_hunt": True})
        self.assertEqual(maze_platform_flags(p, Mac()),
                         {"small_patch": False, "l45_safety": False, "direct_hunt": False})
        p.maze_small_patch, p.maze_l45_safety, p.maze_direct_hunt = False, True, False
        self.assertEqual(maze_platform_flags(p, Win()),
                         {"small_patch": False, "l45_safety": True, "direct_hunt": False})
        self.assertEqual(maze_platform_flags(p, Mac()),
                         {"small_patch": False, "l45_safety": True, "direct_hunt": False})

    def test_windows_backend_class_turns_them_on(self):
        try:
            from arena_bot.platform import generic, windows
        except ImportError:
            self.skipTest("no cross-platform desktop layer in this tree")
        self.assertTrue(windows.WindowsDesktopIO.MAZE_SMALL_PATCH)
        self.assertTrue(windows.WindowsDesktopIO.MAZE_L45_SAFETY)
        self.assertTrue(windows.WindowsDesktopIO.MAZE_DIRECT_HUNT)
        self.assertFalse(generic.GuardedDesktopIO.MAZE_SMALL_PATCH)
        self.assertFalse(generic.GuardedDesktopIO.MAZE_L45_SAFETY)
        self.assertFalse(generic.GuardedDesktopIO.MAZE_DIRECT_HUNT)

    def test_applied_to_the_tracker_and_controller(self):
        from arena_bot.adapters import AdaptiveMazeTracker
        from arena_bot.profile import apply_maze_platform_flags
        tracker = AdaptiveMazeTracker(wrap=False)
        ctrl = SimpleNamespace(MAZE_L45_HINT=None, MAZE_DIRECT_HUNT_HINT=None)
        apply_maze_platform_flags(ctrl, tracker, {"small_patch": True, "l45_safety": True, "direct_hunt": True})
        self.assertTrue(tracker.tracker.SMALL_PATCH)
        self.assertTrue(ctrl.MAZE_L45_HINT)
        self.assertTrue(ctrl.MAZE_DIRECT_HUNT_HINT)
        self.assertFalse(IQOSMazeTracker.SMALL_PATCH)          # per tracker, never the class default
        apply_maze_platform_flags(ctrl, tracker, {"small_patch": False, "l45_safety": False})
        self.assertFalse(tracker.tracker.SMALL_PATCH)
        self.assertIsNone(ctrl.MAZE_L45_HINT)
        self.assertIsNone(ctrl.MAZE_DIRECT_HUNT_HINT)

    def test_profile_rejects_a_non_bool(self):
        from arena_bot.profile import Profile
        p = Profile(maze_small_patch="yes")
        with self.assertRaises(ValueError):
            p.validate()


if __name__ == "__main__":
    unittest.main()
