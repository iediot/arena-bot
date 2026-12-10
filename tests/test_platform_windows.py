"""Windows backend against a fake Win32 API (runs on any OS; nothing touches the real desktop)."""
from __future__ import annotations

import ctypes
import os
import sys
import time
import unittest
from unittest import mock

import numpy as np

from arena_bot.model import Direction
from arena_bot.platform import windows as win
from arena_bot.platform.base import InvalidPointError, InvalidROIError, NativePermissionError, NativeUnavailableError, Rect

CHROME, EDGE, OTHER, ME = 100, 200, 300, 400


class FakeWindow:
    def __init__(self, hwnd, pid, rect, cls="Chrome_WidgetWin_1", title="", exstyle=0, visible=True,
                 minimized=False, cloaked=False):
        self.hwnd, self.pid, self.rect, self.cls, self.title = hwnd, pid, rect, cls, title
        self.exstyle, self.visible, self.minimized, self.cloaked = exstyle, visible, minimized, cloaked


class FakeWin32:
    """Plain-Python stand-in for :class:`Win32Api` (same method names and value types)."""

    def __init__(self):
        self.names = {CHROME: "chrome.exe", EDGE: "msedge.exe", OTHER: "notepad.exe", ME: "arenabot.exe"}
        self.windows = [  # z-order, topmost first
            FakeWindow(1, OTHER, (0, 1040, 1920, 40), cls="Shell_TrayWnd", exstyle=win.WS_EX_TOPMOST | win.WS_EX_TOOLWINDOW),
            FakeWindow(2, CHROME, (100, 100, 1200, 900), title="Game - Google Chrome"),
            FakeWindow(3, OTHER, (50, 50, 800, 600), cls="Notepad", title="notes"),
            FakeWindow(4, OTHER, (0, 0, 1920, 1080), cls="Progman"),
        ]
        self.fg = 2
        self.monitor_list = [(0, 0, 1920, 1080), (1920, 0, 2560, 1440)]
        self.scales = {0: 1.0, 1920: 1.5}
        self.sent = []
        self.cursor = []
        self.escape = False
        self.activated = []
        self.integrity = {None: 0x2000, CHROME: 0x2000, EDGE: 0x2000}
        self.animation = True
        self.kernel32 = mock.Mock()
        self.winmm = mock.Mock()
        self.winmm.timeBeginPeriod.return_value = 0
        self.fail_send = False

    def _w(self, hwnd):
        return next(w for w in self.windows if w.hwnd == hwnd)

    def monitors(self):
        return list(self.monitor_list)

    def monitor_dpi_scale(self, x, y, w, h):
        return self.scales.get(x if x in self.scales else 0, 1.0)

    def top_level_windows(self):
        return [w.hwnd for w in self.windows]

    def is_visible(self, h):
        return self._w(h).visible

    def is_minimized(self, h):
        return self._w(h).minimized

    def is_cloaked(self, h):
        return self._w(h).cloaked

    def exstyle(self, h):
        return self._w(h).exstyle

    def class_name(self, h):
        return self._w(h).cls

    def title(self, h):
        return self._w(h).title

    def window_pid(self, h):
        return self._w(h).pid

    def window_rect(self, h):
        return self._w(h).rect

    def foreground(self):
        return self.fg

    def root_window_at(self, x, y):
        for w in self.windows:
            if w.cls in ("Shell_TrayWnd",) or not w.visible or w.minimized:
                continue
            rx, ry, rw, rh = w.rect
            if rx <= x < rx + rw and ry <= y < ry + rh:
                return w.hwnd
        return 0

    def process_name(self, pid):
        return self.names.get(pid, "")

    def integrity_level(self, pid=None):
        return self.integrity.get(pid)

    def send_input(self, inputs):
        if self.fail_send:
            raise win.NativeError("SendInput inserted 0 of 2 input events")
        batch = []
        for item in inputs:
            if item.type == win.INPUT_KEYBOARD:
                batch.append(("key", item.ki.wScan, item.ki.wVk, item.ki.dwFlags))
            else:
                batch.append(("mouse", item.mi.dwFlags))
        self.sent.append(batch)
        return len(inputs)

    def set_cursor(self, x, y):
        self.cursor.append((int(round(x)), int(round(y))))

    def key_down_now(self, vk):
        return vk == win.VK_ESCAPE and self.escape

    def activate(self, hwnd):
        self.activated.append(hwnd)
        self.fg = hwnd
        return True

    def client_area_animation(self):
        return self.animation

    def current_pid(self):
        return ME


class FakeGrabber:
    def __init__(self):
        self.calls = []

    def grab(self, x, y, w, h):
        self.calls.append((x, y, w, h))
        img = np.zeros((h, w, 3), np.uint8)
        img[..., 1] = 120
        return img


def make(**kw):
    api = kw.pop("api", None) or FakeWin32()
    grabber = kw.pop("grabber", None) or FakeGrabber()
    with mock.patch.dict(os.environ, {"ARENA_BROWSERS": "", "ARENA_NATIVE_DPR": ""}):
        io = win.WindowsDesktopIO(api=api, grabber=grabber, **kw)
    return io, api, grabber


KEYDOWN = win.KEYEVENTF_SCANCODE | win.KEYEVENTF_EXTENDEDKEY
KEYUP = KEYDOWN | win.KEYEVENTF_KEYUP


def wait_for(cond, timeout=2.0):
    """Poll ``cond`` until it is true (timer threads can run late on a busy machine)."""
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.01)
    return cond()


class StructureTest(unittest.TestCase):
    @unittest.skipUnless(ctypes.sizeof(ctypes.c_void_p) == 8, "x64 layout")
    def test_x64_layout(self):
        self.assertEqual(ctypes.sizeof(win.KEYBDINPUT), 24)
        self.assertEqual(ctypes.sizeof(win.MOUSEINPUT), 32)
        self.assertEqual(ctypes.sizeof(win.INPUT), 40)
        self.assertEqual(ctypes.sizeof(win.MONITORINFO), 40)
        self.assertEqual(ctypes.sizeof(win.RECT), 16)

    def test_arrow_inputs_use_extended_scan_codes(self):
        arr = win.key_inputs([(Direction.UP, True), (Direction.UP, False), (Direction.LEFT, True)])
        self.assertEqual([a.type for a in arr], [win.INPUT_KEYBOARD] * 3)
        self.assertEqual([(a.ki.wScan, a.ki.dwFlags) for a in arr], [(0x48, KEYDOWN), (0x48, KEYUP), (0x4B, KEYDOWN)])
        self.assertEqual(arr[2].ki.wVk, 0x25)

    def test_layers(self):
        self.assertEqual(win.window_layer(0), win.LAYER_NORMAL)
        self.assertEqual(win.window_layer(win.WS_EX_TOPMOST), win.LAYER_TOPMOST)
        self.assertEqual(win.window_layer(win.WS_EX_TOOLWINDOW), win.LAYER_TOOL)
        self.assertEqual(win.window_layer(win.WS_EX_TRANSPARENT | win.WS_EX_TOPMOST), win.LAYER_OVERLAY)


class WindowsFocusTest(unittest.TestCase):
    def test_chrome_in_front(self):
        io, api, _ = make()
        self.assertTrue(io.frontmost())
        self.assertEqual(io.frontmost_target_pid(), CHROME)
        names = [w.wm_class for w in io.windows()]
        self.assertEqual(names, ["Shell_TrayWnd", "Chrome_WidgetWin_1", "Notepad"])   # Progman dropped
        self.assertEqual(io.windows()[1].owner, "chrome.exe")

    def test_other_app_in_front(self):
        io, api, _ = make()
        api.fg = 3
        self.assertFalse(io.frontmost())

    def test_strict_top_window(self):
        io, api, _ = make()
        api.windows.insert(1, FakeWindow(9, OTHER, (0, 0, 500, 500), cls="Popup"))   # covers Chrome, not focused
        self.assertFalse(io.frontmost())
        self.assertEqual(io.last_front.get("top_window"), False)
        io.strict_frontmost = False
        self.assertTrue(io.frontmost())

    def test_invisible_minimized_cloaked_and_overlays_ignored(self):
        io, api, _ = make()
        api.windows.insert(1, FakeWindow(10, OTHER, (0, 0, 1920, 1080), cloaked=True))
        api.windows.insert(1, FakeWindow(11, OTHER, (0, 0, 1920, 1080), minimized=True))
        api.windows.insert(1, FakeWindow(12, OTHER, (0, 0, 1920, 1080), visible=False))
        api.windows.insert(1, FakeWindow(13, OTHER, (0, 0, 1920, 1080), exstyle=win.WS_EX_TRANSPARENT | win.WS_EX_TOPMOST))
        self.assertTrue(io.frontmost())

    def test_edge_and_web_app_windows(self):
        io, api, _ = make()
        api.windows[1] = FakeWindow(2, EDGE, (100, 100, 1200, 900), title="IQOS CLUB")
        self.assertTrue(io.frontmost())
        api.windows[1] = FakeWindow(2, CHROME, (100, 100, 1200, 900), cls="Static")
        self.assertFalse(io.frontmost())

    def test_browser_list_override(self):
        api = FakeWin32()
        with mock.patch.dict(os.environ, {"ARENA_BROWSERS": "brave.exe"}):
            io = win.WindowsDesktopIO(api=api, grabber=FakeGrabber())
        self.assertEqual(io.browsers, frozenset({"brave.exe", "chrome.exe"}))
        api.windows[1] = FakeWindow(2, EDGE, (100, 100, 1200, 900))
        self.assertFalse(io.frontmost())

    def test_target_pid_pin(self):
        io, api, _ = make(target_pid=EDGE)
        self.assertFalse(io.frontmost())

    def test_find_target_window(self):
        io, api, _ = make()
        api.windows.insert(1, FakeWindow(20, CHROME, (300, 300, 250, 40)))        # Chrome bubble: too small
        self.assertEqual(io.find_target_window(), (2, (100, 100, 1200, 900)))
        self.assertEqual(io.find_target_window(2), (2, (100, 100, 1200, 900)))
        self.assertEqual(io.find_target_window(77), (2, (100, 100, 1200, 900)))
        api.windows.insert(1, FakeWindow(21, OTHER, (0, 0, 640, 480), cls="Notepad"))
        self.assertIsNone(io.find_target_window())

    def test_focus_target(self):
        io, api, _ = make()
        api.fg = 3
        api.windows.insert(1, api.windows.pop(2))   # notepad above Chrome
        self.assertTrue(io.focus_target())
        self.assertEqual(api.activated, [2])
        self.assertTrue(io.focus_target())           # already in front: nothing activated
        self.assertEqual(api.activated, [2])


class WindowsInputTest(unittest.TestCase):
    def test_tap_is_one_batch(self):
        io, api, _ = make()
        self.assertTrue(io.tap(Direction.RIGHT))
        self.assertEqual(api.sent, [[("key", 0x4D, 0x27, KEYDOWN), ("key", 0x4D, 0x27, KEYUP)]])
        self.assertEqual(io.held_keys, frozenset())

    def test_tap_hold_releases_later_on_a_timer(self):
        io, api, _ = make()
        self.assertTrue(io.tap(Direction.UP, hold=0.05))
        self.assertEqual(api.sent, [[("key", 0x48, 0x26, KEYDOWN)]])          # key-down only so far
        self.assertEqual(io.held_keys, frozenset({Direction.UP}))
        self.assertTrue(wait_for(lambda: len(api.sent) == 2))
        self.assertEqual(api.sent[-1], [("key", 0x48, 0x26, KEYUP)])
        self.assertEqual(io.held_keys, frozenset())

    def test_new_hold_releases_the_held_key_first_in_one_batch(self):
        io, api, _ = make()
        io.tap(Direction.LEFT, hold=0.2)
        io.tap(Direction.UP, hold=0.2)
        self.assertEqual(api.sent[1], [("key", 0x4B, 0x25, KEYUP), ("key", 0x48, 0x26, KEYDOWN)])
        io.release_all()
        time.sleep(0.3)
        ups = [b for b in api.sent if b == [("key", 0x48, 0x26, KEYUP)]]
        self.assertEqual(len(ups), 1)                                          # the timer did not release twice
        self.assertEqual(io.held_keys, frozenset())

    def test_timed_release_is_sent_even_after_focus_moved(self):
        io, api, _ = make()
        io.tap(Direction.DOWN, hold=0.03)
        api.fg = 3
        self.assertTrue(wait_for(lambda: len(api.sent) == 2))
        self.assertEqual(api.sent[-1], [("key", 0x50, 0x28, KEYUP)])        # never leave an injected key down

    def test_tap_refused_when_not_in_front(self):
        io, api, _ = make()
        api.fg = 3
        self.assertFalse(io.tap(Direction.UP))
        self.assertEqual(api.sent, [])

    def test_escape_latches(self):
        io, api, _ = make()
        api.escape = True
        self.assertFalse(io.tap(Direction.UP))
        api.escape = False
        self.assertTrue(io.emergency_pressed())
        self.assertFalse(io.tap(Direction.UP))
        io.clear_emergency()
        self.assertTrue(io.tap(Direction.UP))

    def test_elevated_browser_blocks_input(self):
        io, api, _ = make()
        api.integrity[CHROME] = 0x3000
        self.assertFalse(io.permissions()["accessibility"])
        with self.assertRaises(NativePermissionError) as cm:
            io.tap(Direction.UP)
        self.assertIn("administrator", str(cm.exception))
        self.assertEqual(api.sent, [])

    def test_failed_send_keeps_key_for_release(self):
        io, api, _ = make()
        api.fail_send = True
        with self.assertRaises(win.NativeError):
            io.tap(Direction.DOWN)
        self.assertEqual(io.held_keys, frozenset({Direction.DOWN}))
        api.fail_send = False
        io.release_all()
        self.assertEqual(api.sent, [[("key", 0x50, 0x28, KEYUP)]])

    def test_key_down_up(self):
        io, api, _ = make()
        self.assertTrue(io.key_down(Direction.LEFT))
        io.key_up(Direction.LEFT)
        self.assertEqual(api.sent, [[("key", 0x4B, 0x25, KEYDOWN)], [("key", 0x4B, 0x25, KEYUP)]])

    def test_release_skips_key_up_when_another_app_is_in_front(self):
        io, api, _ = make()
        io.key_down(Direction.LEFT)
        api.fg = 3
        io.release_all()
        self.assertEqual(len(api.sent), 1)
        self.assertEqual(io.held_keys, frozenset())

    def test_click(self):
        io, api, _ = make()
        self.assertTrue(io.click(600.4, 500.6))
        self.assertEqual(io.last_click_result, "clicked")
        self.assertEqual(api.cursor, [(600, 501), (600, 501)])
        self.assertEqual(api.sent, [[("mouse", win.MOUSEEVENTF_LEFTDOWN)], [("mouse", win.MOUSEEVENTF_LEFTUP)]])

    def test_click_blocked_outside_target_window(self):
        io, api, _ = make()
        self.assertFalse(io.click(1500, 50))         # desktop / no target window there
        self.assertEqual(io.last_click_result, "blocked:point-not-in-target-window")
        api.windows.insert(1, FakeWindow(30, OTHER, (550, 450, 100, 100), cls="Notepad"))
        io.strict_frontmost = False
        self.assertFalse(io.click(600, 500))
        self.assertEqual(api.sent, [])

    def test_click_validation(self):
        io, api, _ = make()
        with self.assertRaises(InvalidPointError):
            io.click(float("nan"), 1)
        with self.assertRaises(InvalidPointError):
            io.click(-50, -50)                        # off every display
        self.assertEqual(api.sent, [])

    def test_click_focus_lost_between_down_and_up(self):
        io, api, _ = make()
        real = api.set_cursor

        def steal(x, y):
            real(x, y)
            if len(api.cursor) == 1:
                api.fg = 3
        api.set_cursor = steal
        self.assertFalse(io.click(600, 500))
        self.assertEqual(io.last_click_result, "aborted:not-frontmost")
        self.assertEqual(api.sent[-1], [("mouse", win.MOUSEEVENTF_LEFTUP)])   # the button is never left down
        self.assertIsNone(io.held_mouse)


class WindowsCaptureTest(unittest.TestCase):
    def test_displays_and_scale(self):
        io, api, _ = make()
        self.assertEqual(io.displays(), [Rect(0, 0, 1920, 1080), Rect(1920, 0, 2560, 1440)])
        self.assertEqual(io.display_scale((10, 10, 100, 100)), 1.0)
        self.assertEqual(io.display_scale((1920, 0, 100, 100)), 1.5)
        self.assertEqual(io.css_scale((1920, 0, 100, 100)), 1.5)          # restart-scan margins follow it

    def test_capture_points_and_native(self):
        io, api, g = make()
        frame = io.capture((10, 20, 300, 200))
        self.assertEqual(frame.shape, (200, 300, 3))
        self.assertEqual(g.calls, [(10, 20, 300, 200)])
        native = io.capture((10, 20, 300, 200), native=True)     # 100 %: upscaled to ~1.5 px per CSS px
        self.assertEqual(native.shape, (300, 450, 3))
        self.assertEqual(io.last_capture_scale, (1.5, 1.5))
        native = io.capture((1920, 0, 300, 300), native=True)    # 150 %: already 1.5 px per CSS px
        self.assertEqual(native.shape, (300, 300, 3))
        api.scales[1920] = 2.0
        native = io.capture((1920, 0, 300, 300), native=True)    # 200 %: already dense enough
        self.assertEqual(native.shape, (300, 300, 3))
        self.assertEqual(io.last_capture_scale, (1.0, 1.0))

    def test_native_density_env_override(self):
        api, g = FakeWin32(), FakeGrabber()
        with mock.patch.dict(os.environ, {"ARENA_NATIVE_DPR": "2"}):
            io = win.WindowsDesktopIO(api=api, grabber=g)
        self.assertEqual(io.capture((10, 20, 300, 200), native=True).shape, (400, 600, 3))

    def test_native_resampling_can_be_disabled(self):
        api, g = FakeWin32(), FakeGrabber()
        with mock.patch.dict(os.environ, {"ARENA_NATIVE_DPR": "0"}):
            io = win.WindowsDesktopIO(api=api, grabber=g)
        self.assertEqual(io.capture((10, 20, 30, 40), native=True).shape, (40, 30, 3))

    def test_roi_must_fit_one_display(self):
        io, api, g = make()
        with self.assertRaises(InvalidROIError):
            io.capture((1800, 0, 300, 300))
        self.assertEqual(g.calls, [])


class WindowsMiscTest(unittest.TestCase):
    def test_no_os_access_off_windows_until_used(self):
        if sys.platform == "win32":
            self.skipTest("real Windows")
        io = win.WindowsDesktopIO()
        with self.assertRaises(NativeUnavailableError):
            io.capture((0, 0, 10, 10))
        with self.assertRaises(NativeUnavailableError):
            io.tap(Direction.UP)
        with self.assertRaises(InvalidPointError):
            io.click(True, 1)
        io.release_all()

    def test_keep_awake(self):
        api = FakeWin32()
        token = win.begin_activity(api=api)
        api.kernel32.SetThreadExecutionState.assert_called_with(
            win.ES_CONTINUOUS | win.ES_SYSTEM_REQUIRED | win.ES_DISPLAY_REQUIRED)
        api.winmm.timeBeginPeriod.assert_called_with(1)
        win.end_activity(token)
        api.kernel32.SetThreadExecutionState.assert_called_with(win.ES_CONTINUOUS)
        api.winmm.timeEndPeriod.assert_called_with(1)

    def test_reduce_motion(self):
        api = FakeWin32()
        self.assertFalse(win.reduce_motion(api))
        api.animation = False
        self.assertTrue(win.reduce_motion(api))
        api.animation = None
        self.assertIsNone(win.reduce_motion(api))


if __name__ == "__main__":
    unittest.main()
