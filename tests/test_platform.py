"""Platform layer: backend selection, per-OS paths and the macOS backend behind the common interface.

No Qt, no screen or keyboard access: the macOS backend runs against the fake Quartz/AppKit of test_native.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from arena_bot import native, platform as plat
from arena_bot.model import Direction
from arena_bot.platform import macos, paths
from arena_bot.platform.base import Rect, WindowInfo
from tests.test_native import CHROME_PID, OTHER_PID, FakeQuartz, make_io


class BackendSelectionTest(unittest.TestCase):
    def test_native_module_keeps_the_macos_class(self):
        self.assertIs(native.DesktopIO, macos.DesktopIO)
        self.assertIs(native.Rect, Rect)
        self.assertIs(native.NativeError, plat.NativeError)

    def test_this_machine(self):
        if sys.platform == "darwin":
            self.assertEqual(plat.backend_name(), "macos")
            self.assertIs(plat.DesktopIO, native.DesktopIO)

    def test_names(self):
        self.assertEqual(plat.backend_name("darwin"), "macos")
        self.assertEqual(plat.backend_name("win32"), "windows")
        self.assertEqual(plat.backend_name("linux", {"DISPLAY": ":0"}), "x11")
        self.assertEqual(plat.backend_name("linux", {"DISPLAY": ":0", "XDG_SESSION_TYPE": "x11"}), "x11")
        self.assertEqual(plat.backend_name("linux", {"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}), "wayland")
        self.assertEqual(plat.backend_name("linux", {"XDG_SESSION_TYPE": "wayland", "DISPLAY": ":0",
                                                     "ARENA_FORCE_X11": "1"}), "x11")
        self.assertEqual(plat.backend_name("linux", {}), "unsupported")
        self.assertEqual(plat.backend_name("sunos5"), "unsupported")

    def test_io_classes(self):
        from arena_bot.platform.linux import WaylandUnavailableIO, X11DesktopIO
        from arena_bot.platform.windows import WindowsDesktopIO
        self.assertIs(plat.io_class("macos"), macos.DesktopIO)
        self.assertIs(plat.io_class("windows"), WindowsDesktopIO)
        self.assertIs(plat.io_class("x11"), X11DesktopIO)
        with self.assertRaises(plat.NativeUnavailableError) as cm:
            plat.io_class("wayland")()
        self.assertIn("X11", str(cm.exception))
        self.assertIs(plat.io_class("wayland"), WaylandUnavailableIO)
        with self.assertRaises(plat.NativeUnavailableError):
            plat.io_class("unsupported")()

    def test_capture_deadline_only_wraps_the_macos_capture(self):
        # The Snake capture deadline (a worker thread around io.capture) is for the Quartz capture only; the
        # Windows and Linux backends keep capturing on the bot thread. app.py imports Qt, so read its source.
        import ast
        from arena_bot.platform.linux import X11DesktopIO
        from arena_bot.platform.windows import WindowsDesktopIO
        self.assertIs(native.DeadlineCapture, macos.DeadlineCapture)
        src = (Path(__file__).resolve().parent.parent / "arena_bot" / "app.py").read_text(encoding="utf-8")
        worker = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ClassDef) and n.name == "DesktopWorker")
        attrs = {t.id: n.value for n in worker.body if isinstance(n, ast.Assign) for t in n.targets
                 if isinstance(t, ast.Name)}
        backends = ast.literal_eval(attrs["CAPTURE_DEADLINE_BACKENDS"])
        self.assertEqual(backends, ("macos",))
        self.assertEqual(macos.DesktopIO.platform_name, "macos")
        self.assertNotIn(WindowsDesktopIO.platform_name, backends)
        self.assertNotIn(X11DesktopIO.platform_name, backends)
        self.assertIn("getattr(io,'platform_name',None) in self.CAPTURE_DEADLINE_BACKENDS", src)

    def test_keep_awake_off_platform_is_a_no_op(self):
        from arena_bot.platform import linux, windows
        if sys.platform != "win32":
            self.assertIsNone(windows.begin_activity())
        self.assertIsNone(linux.begin_activity())
        windows.end_activity(None)
        linux.end_activity(None)


class PathsTest(unittest.TestCase):
    def test_macos_paths_unchanged(self):
        self.assertEqual(paths.settings_dir("darwin"), Path.home() / "Library" / "Application Support" / "ArenaBot")
        self.assertEqual(paths.log_dir("darwin"), Path.home() / "Library" / "Logs" / "ArenaBot")

    def test_windows_paths(self):
        with mock.patch.dict(os.environ, {"APPDATA": os.path.abspath("/x/Roaming"),
                                          "LOCALAPPDATA": os.path.abspath("/x/Local")}):
            self.assertEqual(paths.settings_dir("win32"), Path(os.path.abspath("/x/Roaming")) / "ArenaBot")
            self.assertEqual(paths.log_dir("win32"), Path(os.path.abspath("/x/Local")) / "ArenaBot" / "Logs")
        with mock.patch.dict(os.environ, {"APPDATA": "", "LOCALAPPDATA": ""}):
            self.assertEqual(paths.log_dir("win32"), Path.home() / "AppData" / "Local" / "ArenaBot" / "Logs")

    def test_linux_paths(self):
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": "", "XDG_STATE_HOME": ""}):
            self.assertEqual(paths.settings_dir("linux"), Path.home() / ".config" / "arena-bot")
            self.assertEqual(paths.log_dir("linux"), Path.home() / ".local" / "state" / "arena-bot")
        with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": os.path.abspath("/cfg"), "XDG_STATE_HOME": "relative"}):
            self.assertEqual(paths.settings_dir("linux"), Path(os.path.abspath("/cfg")) / "arena-bot")
            self.assertEqual(paths.log_dir("linux"), Path.home() / ".local" / "state" / "arena-bot")

    def test_settings_and_lock_follow_the_platform_dirs(self):
        from arena_bot import appinfo, instance_lock
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ARENA_BOT_SETTINGS", None)
            os.environ.pop("ARENA_BOT_LOCK", None)
            self.assertEqual(appinfo.settings_path(), paths.settings_dir() / "settings.json")
            self.assertEqual(instance_lock.default_path(), paths.log_dir() / "bot.lock")


def chrome_window(x, y, w, h, wid, pid=CHROME_PID, layer=0, name=""):
    return {"kCGWindowLayer": layer, "kCGWindowOwnerPID": pid, "kCGWindowNumber": wid, "kCGWindowName": name,
            "kCGWindowOwnerName": "Google Chrome" if pid == CHROME_PID else "Other",
            "kCGWindowBounds": {"X": x, "Y": y, "Width": w, "Height": h}}


class MacInterfaceTest(unittest.TestCase):
    def test_windows_front_to_back(self):
        q = FakeQuartz()
        q.windows = [chrome_window(0, 0, 300, 40, 9, pid=OTHER_PID, layer=25),
                     chrome_window(10, 20, 1200, 800, 5, name="Game")]
        io, _, _ = make_io(quartz=q)
        got = io.windows()
        self.assertEqual([w.window_id for w in got], [9, 5])
        self.assertIsInstance(got[1], WindowInfo)
        self.assertEqual(got[1].bounds, Rect(10, 20, 1200, 800))
        self.assertEqual((got[0].layer, got[1].layer, got[1].z), (25, 0, 1))
        self.assertEqual(got[1].owner_pid, CHROME_PID)
        self.assertEqual(got[1].title, "Game")

    def test_find_target_window_matches_the_old_walk(self):
        q = FakeQuartz()
        q.windows = [chrome_window(0, 0, 300, 40, 9, pid=OTHER_PID, layer=25),   # menu bar overlay: skipped
                     chrome_window(500, 500, 200, 30, 7),                         # Chrome popup: too small
                     chrome_window(10, 20, 1200, 800, 5)]
        io, _, _ = make_io(quartz=q)
        self.assertEqual(io.find_target_window(), (5, (10, 20, 1200, 800)))
        self.assertEqual(io.find_target_window(5), (5, (10, 20, 1200, 800)))
        self.assertEqual(io.find_target_window(99), (5, (10, 20, 1200, 800)))   # board window gone: first one
        self.assertEqual(macos.quartz_target_window(io, None, (300, 200)), (5, (10, 20, 1200, 800)))
        q.windows.insert(0, chrome_window(0, 0, 900, 700, 3, pid=OTHER_PID))     # another app in front
        self.assertIsNone(io.find_target_window())

    def test_find_target_window_needs_chrome_in_front(self):
        io, q, a = make_io()
        a.front = a.running[1]
        self.assertIsNone(io.find_target_window())

    def test_display_scale(self):
        io, q, _ = make_io()
        self.assertEqual(io.display_scale(), 1.0)          # fake has no display-mode API
        q.CGDisplayCopyDisplayMode = lambda did: ("mode", did)
        q.CGDisplayModeGetPixelWidth = lambda mode: 2880
        q.CGDisplayModeGetWidth = lambda mode: 1440
        self.assertEqual(io.display_scale((100, 100, 50, 50)), 2.0)

    def test_key_down_up(self):
        io, q, _ = make_io()
        self.assertTrue(io.key_down(Direction.LEFT))
        self.assertEqual(io.held_keys, frozenset({native.ARROW_KEYCODES[Direction.LEFT]}))
        io.key_up(Direction.LEFT)
        self.assertEqual(io.held_keys, frozenset())
        self.assertEqual([(p[2], p[3]) for p in q.posted], [(123, True), (123, False)])
        io.key_up(Direction.LEFT)                           # not held: nothing sent
        self.assertEqual(len(q.posted), 2)

    def test_key_down_refused_when_not_frontmost(self):
        io, q, a = make_io()
        a.front = a.running[1]
        self.assertFalse(io.key_down(Direction.UP))
        self.assertEqual(q.posted, [])

    def test_keep_awake_needs_foundation(self):
        with mock.patch.dict(sys.modules, {"Foundation": None}):
            self.assertIsNone(macos.begin_activity())
        macos.end_activity(None)


if __name__ == "__main__":
    unittest.main()


class RecorderDefaultTest(unittest.TestCase):
    """The decision recorder is on by default in the app, including the packaged entry point."""

    def _enabled(self, main, **env):
        import types
        from arena_bot import decision_rec
        module = types.ModuleType("__main__")
        for k, v in main.items():
            setattr(module, k, v)
        clean = {k: v for k, v in os.environ.items() if k not in ("ARENA_REC", "ARENA_REC_DIR")}
        clean.update(env)
        with mock.patch.dict(sys.modules, {"__main__": module}), mock.patch.dict(os.environ, clean, clear=True):
            return decision_rec._enabled_dir()

    def test_packaged_entry_records_to_the_log_dir(self):
        self.assertEqual(self._enabled({"ARENA_BOT_APP": True}), os.path.join(str(paths.log_dir()), "rec"))

    def test_rec_0_turns_it_off(self):
        self.assertIsNone(self._enabled({"ARENA_BOT_APP": True}, ARENA_REC="0"))

    def test_other_programs_do_not_record(self):
        self.assertIsNone(self._enabled({}))
        self.assertIsNone(self._enabled({"ARENA_BOT_APP": "yes"}))
