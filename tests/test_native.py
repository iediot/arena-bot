"""Tests for arena_bot.native.

They run headless on any OS. Quartz and AppKit are replaced by in-memory
fakes, so no real screen capture or key event can ever happen.
"""
from __future__ import annotations

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from arena_bot.model import Direction
from arena_bot.native import (
    ARROW_KEYCODES,
    ESCAPE_KEYCODE,
    DesktopIO,
    DryRunIO,
    InvalidROIError,
    NativeError,
    NativePermissionError,
    NativeUnavailableError,
    Rect,
    _normalize_to_points,
    _rgb_channel_offsets,
    validate_roi,
)

CHROME = "com.google.Chrome"
CHROME_PID = 4242
OTHER_PID = 777

BGRA_LITTLE = 0x2000 | 2  # kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst
RGBX_BIG = 0x4000 | 5  # kCGBitmapByteOrder32Big | kCGImageAlphaNoneSkipLast


# --------------------------------------------------------------------------- fakes

class FakeImage:
    """A CGImage stand-in built from an RGB array in a chosen memory layout."""

    def __init__(self, rgb: np.ndarray, bitmap_info: int = BGRA_LITTLE, pad: int = 0):
        h, w, _ = rgb.shape
        self.width, self.height = w, h
        self.bitmap_info = bitmap_info
        self.bpp, self.bpc = 32, 8
        self.stride = w * 4 + pad
        offsets = _rgb_channel_offsets(bitmap_info, 32)
        buf = np.full((h, self.stride), 0xEE, np.uint8)  # padding/alpha garbage
        px = buf[:, : w * 4].reshape(h, w, 4)
        for channel, off in enumerate(offsets):
            px[:, :, off] = rgb[:, :, channel]
        self.data = buf.tobytes()


def bounds(x, y, w, h):
    return SimpleNamespace(origin=SimpleNamespace(x=x, y=y), size=SimpleNamespace(width=w, height=h))


class FakeQuartz:
    kCGWindowListOptionOnScreenOnly = 1
    kCGWindowListExcludeDesktopElements = 16
    kCGNullWindowID = 0
    kCGWindowImageBestResolution = 8
    kCGEventSourceStateHIDSystemState = 1
    kCGEventSourceStatePrivate = -1
    kCGHIDEventTap = 0

    def __init__(self, displays=None, scale=2.0, image_factory=None):
        self.displays = displays or {1: (0, 0, 1440, 900)}
        self.scale = scale
        self.image_factory = image_factory
        self.capture_ok = True
        self.post_ok = True
        self.listen_ok = True
        self.keys_down: set[int] = set()
        self.windows = [
            {"kCGWindowLayer": 25, "kCGWindowOwnerPID": OTHER_PID, "kCGWindowBounds": {"Width": 300, "Height": 40}},
            {"kCGWindowLayer": 0, "kCGWindowOwnerPID": CHROME_PID, "kCGWindowBounds": {"Width": 1200, "Height": 800}},
        ]
        self.capture_calls: list[tuple] = []
        self.posted: list[tuple] = []
        self.fail_post_on: set[bool] = set()  # e.g. {False} makes key-up raise

    # displays
    def CGGetActiveDisplayList(self, maximum, a, b):
        ids = tuple(self.displays)
        return (0, ids, len(ids))

    def CGDisplayBounds(self, did):
        return bounds(*self.displays[did])

    def CGRectMake(self, x, y, w, h):
        return (x, y, w, h)

    # capture
    def CGWindowListCreateImage(self, rect, option, wid, image_option):
        self.capture_calls.append(("window", rect, option, wid, image_option))
        return self._make(rect)

    def _make(self, rect):
        x, y, w, h = rect
        if self.image_factory is not None:
            return self.image_factory(rect)
        pw, ph = int(round(w * self.scale)), int(round(h * self.scale))
        rgb = np.zeros((ph, pw, 3), np.uint8)
        rgb[..., 0] = 200
        return FakeImage(rgb)

    def CGImageGetWidth(self, img):
        return img.width

    def CGImageGetHeight(self, img):
        return img.height

    def CGImageGetBitsPerComponent(self, img):
        return img.bpc

    def CGImageGetBitsPerPixel(self, img):
        return img.bpp

    def CGImageGetBitmapInfo(self, img):
        return img.bitmap_info

    def CGImageGetBytesPerRow(self, img):
        return img.stride

    def CGImageGetDataProvider(self, img):
        return img

    def CGDataProviderCopyData(self, img):
        return img.data

    # permissions
    def CGPreflightScreenCaptureAccess(self):
        return self.capture_ok

    def CGPreflightPostEventAccess(self):
        return self.post_ok

    def CGPreflightListenEventAccess(self):
        return self.listen_ok

    # events
    def CGEventSourceCreate(self, state):
        return ("source", state)

    def CGEventCreateKeyboardEvent(self, source, keycode, down):
        return {"source": source, "keycode": keycode, "down": down, "flags": 0}

    def CGEventSetFlags(self, event, flags):
        event["flags"] = flags

    def CGEventPostToPid(self, pid, event):
        if event["down"] in self.fail_post_on:
            raise RuntimeError("post failed")
        self.posted.append(("pid", pid, event["keycode"], event["down"], event["flags"]))

    def CGEventPost(self, tap, event):
        if event["down"] in self.fail_post_on:
            raise RuntimeError("post failed")
        self.posted.append(("hid", tap, event["keycode"], event["down"], event["flags"]))

    def CGEventSourceKeyState(self, state, keycode):
        assert state == self.kCGEventSourceStateHIDSystemState
        return keycode in self.keys_down

    def CGWindowListCopyWindowInfo(self, options, wid):
        return list(self.windows)


class FakeApp:
    def __init__(self, bundle, pid):
        self._bundle, self._pid = bundle, pid

    def bundleIdentifier(self):
        return self._bundle

    def processIdentifier(self):
        return self._pid


class FakeAppKit:
    def __init__(self):
        self.front = FakeApp(CHROME, CHROME_PID)
        self.running = [self.front, FakeApp("com.apple.Safari", OTHER_PID)]
        ws = SimpleNamespace(frontmostApplication=lambda: self.front, runningApplications=lambda: self.running)
        self.NSWorkspace = SimpleNamespace(sharedWorkspace=lambda: ws)


def make_io(**kwargs):
    q = kwargs.pop("quartz", None) or FakeQuartz()
    a = kwargs.pop("appkit", None) or FakeAppKit()
    return DesktopIO(quartz=q, appkit=a, platform="darwin", **kwargs), q, a


# --------------------------------------------------------------------------- ROI

class ValidateROITests(unittest.TestCase):
    screens = [Rect(0, 0, 1440, 900), Rect(-1920, -200, 1920, 1080)]

    def test_accepts_valid_and_numpy_ints(self):
        self.assertEqual(validate_roi((10, 20, 300, 200), self.screens), (10, 20, 300, 200))
        self.assertEqual(validate_roi([np.int64(0), np.int32(0), 1440, 900], self.screens), (0, 0, 1440, 900))
        self.assertEqual(validate_roi(np.array([1, 2, 3, 4]), self.screens), (1, 2, 3, 4))

    def test_secondary_display_with_negative_coords(self):
        self.assertEqual(validate_roi((-1900, -100, 500, 500), self.screens), (-1900, -100, 500, 500))

    def test_rejects_malformed(self):
        for bad in [None, "1234", (1, 2, 3), (1, 2, 3, 4, 5), (1.5, 2, 3, 4), (0, 0, 10.0, 10),
                    (True, 0, 10, 10), (0, 0, "10", 10), {"x": 1}]:
            with self.subTest(roi=bad), self.assertRaises(InvalidROIError):
                validate_roi(bad, self.screens)

    def test_rejects_empty_or_negative_size(self):
        for bad in [(0, 0, 0, 10), (0, 0, 10, 0), (0, 0, -5, 10), (0, 0, 10, -1)]:
            with self.subTest(roi=bad), self.assertRaises(InvalidROIError):
                validate_roi(bad, self.screens)

    def test_rejects_implausible_size(self):
        with self.assertRaises(InvalidROIError):
            validate_roi((0, 0, 100_000, 10))

    def test_rejects_out_of_bounds(self):
        for bad in [(1400, 0, 100, 100), (0, 850, 100, 100), (1440, 0, 1, 1), (5000, 5000, 10, 10)]:
            with self.subTest(roi=bad), self.assertRaises(InvalidROIError):
                validate_roi(bad, self.screens)

    def test_rejects_roi_spanning_two_displays(self):
        with self.assertRaises(InvalidROIError):
            validate_roi((-100, 0, 200, 100), self.screens)

    def test_rejects_when_no_displays(self):
        with self.assertRaises(InvalidROIError):
            validate_roi((0, 0, 10, 10), [])

    def test_edges_inclusive(self):
        self.assertEqual(validate_roi((1439, 899, 1, 1), self.screens), (1439, 899, 1, 1))


# --------------------------------------------------------------------------- pixel helpers

class PixelHelperTests(unittest.TestCase):
    def test_channel_offsets(self):
        self.assertEqual(_rgb_channel_offsets(BGRA_LITTLE, 32), (2, 1, 0))  # B G R A in memory
        self.assertEqual(_rgb_channel_offsets(RGBX_BIG, 32), (0, 1, 2))
        self.assertEqual(_rgb_channel_offsets(0x4000 | 6, 32), (1, 2, 3))  # X R G B
        self.assertEqual(_rgb_channel_offsets(0x2000 | 5, 32), (3, 2, 1))  # X B G R
        self.assertEqual(_rgb_channel_offsets(0, 24), (0, 1, 2))
        with self.assertRaises(NativeError):
            _rgb_channel_offsets(0x100 | 1, 32)  # float components
        with self.assertRaises(NativeError):
            _rgb_channel_offsets(0x2000 | 2, 64)

    def test_normalize_integer_retina_box_average(self):
        src = np.zeros((4, 4, 3), np.uint8)
        src[0:2, 0:2] = [10, 20, 30]
        src[0:2, 2:4] = [0, 0, 0]
        src[0, 2] = [255, 255, 255]  # averaged with 3 black pixels -> 64
        out = _normalize_to_points(src, 2, 2)
        self.assertEqual(out.shape, (2, 2, 3))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(out[0, 0], [10, 20, 30])
        np.testing.assert_array_equal(out[0, 1], [64, 64, 64])

    def test_normalize_non_integer_scale(self):
        src = np.full((15, 30, 3), 77, np.uint8)
        out = _normalize_to_points(src, 20, 10)
        self.assertEqual(out.shape, (10, 20, 3))
        self.assertTrue(np.all(out == 77))


# --------------------------------------------------------------------------- capture

class CaptureTests(unittest.TestCase):
    def test_retina_capture_normalized_to_points(self):
        roi = (100, 50, 8, 4)
        pattern = np.zeros((4, 8, 3), np.uint8)
        pattern[..., 0] = np.arange(8, dtype=np.uint8)[None, :] * 10
        pattern[..., 1] = np.arange(4, dtype=np.uint8)[:, None] * 20
        pattern[..., 2] = 99
        retina = pattern.repeat(2, axis=0).repeat(2, axis=1)
        q = FakeQuartz(image_factory=lambda rect: FakeImage(retina, BGRA_LITTLE, pad=24))
        io, q, _ = make_io(quartz=q)

        out = io.capture(roi)
        self.assertEqual(out.shape, (4, 8, 3))
        self.assertEqual(out.dtype, np.uint8)
        self.assertTrue(out.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(out, pattern)
        self.assertEqual(io.last_capture_scale, (2.0, 2.0))

        kind, rect, option, wid, image_option = q.capture_calls[-1]
        self.assertEqual(rect, roi)  # Quartz receives logical points, not pixels.
        self.assertEqual(image_option, FakeQuartz.kCGWindowImageBestResolution)

        native = io.capture(roi, native=True)
        self.assertEqual(native.shape, (8, 16, 3))
        np.testing.assert_array_equal(native, retina)

    def test_non_retina_rgbx_big_endian(self):
        rgb = np.random.default_rng(0).integers(0, 256, (5, 7, 3), dtype=np.uint8)
        q = FakeQuartz(image_factory=lambda rect: FakeImage(rgb, RGBX_BIG, pad=4))
        io, _, _ = make_io(quartz=q)
        np.testing.assert_array_equal(io.capture((0, 0, 7, 5)), rgb)
        self.assertEqual(io.last_capture_scale, (1.0, 1.0))

    def test_fractional_scale_still_returns_point_size(self):
        io, _, _ = make_io(quartz=FakeQuartz(scale=1.5))
        out = io.capture((0, 0, 20, 10))
        self.assertEqual(out.shape, (10, 20, 3))
        self.assertTrue(np.all(out[..., 0] == 200))

    def test_invalid_roi_rejected_before_capture(self):
        io, q, _ = make_io()
        for bad in [(0, 0, 0, 10), (1400, 0, 100, 100), (0, 0, 1.5, 3)]:
            with self.subTest(roi=bad), self.assertRaises(InvalidROIError):
                io.capture(bad)
        self.assertEqual(q.capture_calls, [])

    def test_permission_denied_raises_without_capturing(self):
        io, q, _ = make_io()
        q.capture_ok = False
        with self.assertRaises(NativePermissionError) as ctx:
            io.capture((0, 0, 10, 10))
        self.assertIn("Screen", str(ctx.exception))
        self.assertIsInstance(ctx.exception, PermissionError)
        self.assertEqual(q.capture_calls, [])

    def test_nil_image_with_permission_is_capture_error(self):
        io, _, _ = make_io(quartz=FakeQuartz(image_factory=lambda rect: None))
        with self.assertRaises(NativeError) as ctx:
            io.capture((0, 0, 10, 10))
        self.assertNotIsInstance(ctx.exception, NativePermissionError)

    def test_nil_image_with_unknown_permission_is_permission_error(self):
        q = _without(FakeQuartz(image_factory=lambda rect: None), "CGPreflightScreenCaptureAccess")
        io, _, _ = make_io(quartz=q)
        with self.assertRaises(NativePermissionError):
            io.capture((0, 0, 10, 10))

    def test_fallback_to_display_capture_uses_local_coords(self):
        q = _without(FakeQuartz(displays={1: (0, 0, 1440, 900), 2: (1440, 0, 1000, 800)}),
                     "CGWindowListCreateImage")
        calls = []

        def by_display(did, rect):
            calls.append((did, rect))
            return FakeImage(np.full((rect[3] * 2, rect[2] * 2, 3), 5, np.uint8))

        q.CGDisplayCreateImageForRect = by_display
        io, _, _ = make_io(quartz=q)
        out = io.capture((1500, 10, 30, 20))
        self.assertEqual(calls, [(2, (60, 10, 30, 20))])
        self.assertEqual(out.shape, (20, 30, 3))

    def test_prefer_display_capture_goes_first(self):
        # set by DeadlineCapture after a stuck window-list call: the per-display API is tried first
        q = FakeQuartz()
        calls = []

        def by_display(did, rect):
            calls.append((did, rect))
            return FakeImage(np.full((rect[3] * 2, rect[2] * 2, 3), 5, np.uint8))

        q.CGDisplayCreateImageForRect = by_display
        io, _, _ = make_io(quartz=q)
        io.capture((10, 10, 30, 20))
        self.assertEqual((len(q.capture_calls), calls), (1, []))
        io.prefer_display_capture = True
        out = io.capture((10, 10, 30, 20))
        self.assertEqual((len(q.capture_calls), calls), (1, [(1, (10, 10, 30, 20))]))
        self.assertEqual(out.shape, (20, 30, 3))

    def test_short_buffer_rejected(self):
        img = FakeImage(np.zeros((4, 4, 3), np.uint8))
        img.data = img.data[:10]
        io, _, _ = make_io(quartz=FakeQuartz(image_factory=lambda rect: img))
        with self.assertRaises(NativeError):
            io.capture((0, 0, 4, 4))


class _without:
    """Proxy around a FakeQuartz that hides selected attributes, as if the API didn't exist."""

    def __init__(self, inner, *hidden):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_hidden", set(hidden))

    def __getattr__(self, name):
        if name in self._hidden:
            raise AttributeError(name)
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)
        self._hidden.discard(name)


# --------------------------------------------------------------------------- input guard

class TapGuardTests(unittest.TestCase):
    def test_pinned_pid_rejects_another_instance_of_same_bundle(self):
        io,q,a=make_io(target_pid=CHROME_PID)
        a.front=FakeApp(CHROME,OTHER_PID)
        a.running.append(a.front)
        q.windows.insert(0,{'kCGWindowLayer':0,'kCGWindowOwnerPID':OTHER_PID,
                            'kCGWindowBounds':{'Width':800,'Height':600}})
        self.assertFalse(io.frontmost())
        self.assertFalse(io.tap(Direction.UP))
        self.assertEqual(q.posted,[])
        self.assertEqual(io._target_pids(),{CHROME_PID})

    def test_pinned_pid_accepts_only_expected_instance(self):
        io,q,_=make_io(target_pid=CHROME_PID)
        self.assertTrue(io.tap(Direction.RIGHT))
        self.assertTrue(all(event[1]==CHROME_PID for event in q.posted))

    def test_invalid_pid_is_rejected(self):
        for value in (0,-1,True,'123'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                make_io(target_pid=value)

    def test_tap_posts_down_up_to_chrome_pid(self):
        io, q, _ = make_io()
        self.assertTrue(io.frontmost())
        self.assertTrue(io.tap(Direction.UP))
        self.assertTrue(io.tap("left"))
        self.assertEqual([p[:4] for p in q.posted], [
            ("pid", CHROME_PID, 126, True), ("pid", CHROME_PID, 126, False),
            ("pid", CHROME_PID, 123, True), ("pid", CHROME_PID, 123, False),
        ])
        self.assertTrue(all(p[4] == 0x00A00000 for p in q.posted))  # numpad | fn, as hardware sends
        self.assertEqual(io.held_keys, frozenset())

    def test_all_arrow_keycodes(self):
        self.assertEqual(ARROW_KEYCODES, {Direction.LEFT: 123, Direction.RIGHT: 124,
                                          Direction.DOWN: 125, Direction.UP: 126})

    def test_no_input_when_other_app_frontmost(self):
        io, q, a = make_io()
        a.front = FakeApp("com.apple.Safari", OTHER_PID)
        self.assertFalse(io.frontmost())
        self.assertFalse(io.tap(Direction.RIGHT))
        self.assertEqual(q.posted, [])

    def test_no_input_when_no_frontmost_app(self):
        io, q, a = make_io()
        a.front = None
        self.assertFalse(io.tap(Direction.RIGHT))
        self.assertEqual(q.posted, [])

    def test_bundle_id_must_match_exactly(self):
        io, q, a = make_io()
        a.front = FakeApp("com.google.Chrome.canary", CHROME_PID)
        self.assertFalse(io.tap(Direction.RIGHT))
        self.assertEqual(q.posted, [])

    def test_strict_mode_rejects_stale_workspace(self):
        io, q, _ = make_io()
        # NSWorkspace still claims Chrome, but another app's normal window is on top.
        q.windows.insert(0, {"kCGWindowLayer": 0, "kCGWindowOwnerPID": OTHER_PID,
                             "kCGWindowBounds": {"Width": 800, "Height": 600}})
        self.assertFalse(io.frontmost())
        self.assertFalse(io.tap(Direction.DOWN))
        self.assertEqual(q.posted, [])

        relaxed, q2, _ = make_io(strict_frontmost=False)
        q2.windows = list(q.windows)
        self.assertTrue(relaxed.tap(Direction.DOWN))

    def test_strict_mode_ignores_overlays_and_tiny_windows(self):
        io, q, _ = make_io()
        q.windows.insert(0, {"kCGWindowLayer": 0, "kCGWindowOwnerPID": OTHER_PID,
                             "kCGWindowBounds": {"Width": 1, "Height": 1}})
        self.assertTrue(io.tap(Direction.DOWN))

    def test_strict_mode_with_no_windows_refuses(self):
        io, q, _ = make_io()
        q.windows = []
        self.assertFalse(io.tap(Direction.DOWN))

    def test_frontmost_exceptions_mean_false(self):
        io, q, a = make_io()

        def boom():
            raise RuntimeError("objc exploded")

        a.NSWorkspace = SimpleNamespace(sharedWorkspace=boom)
        self.assertFalse(io.frontmost())
        self.assertFalse(io.tap(Direction.UP))
        self.assertEqual(q.posted, [])

    def test_missing_accessibility_raises_clear_error(self):
        io, q, _ = make_io()
        q.post_ok = False
        with self.assertRaises(NativePermissionError) as ctx:
            io.tap(Direction.UP)
        self.assertIn("Accessibility", str(ctx.exception))
        self.assertEqual(q.posted, [])

    def test_unknown_accessibility_with_injected_quartz_is_denied(self):
        io, q, _ = make_io(quartz=_without(FakeQuartz(), "CGPreflightPostEventAccess"))
        with self.assertRaises(NativePermissionError):
            io.tap(Direction.UP)

    def test_emergency_blocks_and_latches(self):
        io, q, _ = make_io()
        q.keys_down.add(ESCAPE_KEYCODE)
        self.assertTrue(io.emergency_pressed())
        self.assertFalse(io.tap(Direction.UP))
        q.keys_down.clear()
        self.assertTrue(io.emergency_pressed())  # latched
        self.assertFalse(io.tap(Direction.UP))
        self.assertEqual(q.posted, [])
        io.clear_emergency()
        self.assertFalse(io.emergency_pressed())
        self.assertTrue(io.tap(Direction.UP))

    def test_emergency_without_latch(self):
        io, q, _ = make_io(latch_emergency=False)
        q.keys_down.add(ESCAPE_KEYCODE)
        self.assertTrue(io.emergency_pressed())
        q.keys_down.clear()
        self.assertFalse(io.emergency_pressed())

    def test_other_keys_do_not_trigger_emergency(self):
        io, q, _ = make_io()
        q.keys_down.update({126, 0, 49})
        self.assertFalse(io.emergency_pressed())

    def test_hid_mode_posts_to_global_tap(self):
        io, q, _ = make_io(post_mode="hid")
        self.assertTrue(io.tap(Direction.RIGHT))
        self.assertEqual([p[:4] for p in q.posted], [("hid", 0, 124, True), ("hid", 0, 124, False)])

    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            DesktopIO(post_mode="bogus", quartz=FakeQuartz(), appkit=FakeAppKit())
        with self.assertRaises(ValueError):
            DesktopIO(target_bundle="", quartz=FakeQuartz(), appkit=FakeAppKit())
        with self.assertRaises(ValueError):
            make_io()[0].tap("diagonal")


class ReleaseTests(unittest.TestCase):
    def test_failed_keyup_is_retried_by_release_all(self):
        io, q, _ = make_io()
        q.fail_post_on = {False}
        with self.assertRaises(RuntimeError):
            io.tap(Direction.LEFT)
        self.assertEqual(io.held_keys, frozenset({123}))
        q.fail_post_on = set()
        io.release_all()
        self.assertEqual(q.posted[-1][:4], ("pid", CHROME_PID, 123, False))
        self.assertEqual(io.held_keys, frozenset())
        n = len(q.posted)
        io.release_all()  # idempotent
        self.assertEqual(len(q.posted), n)

    def test_release_all_never_raises(self):
        io, q, _ = make_io()
        q.fail_post_on = {False}
        with self.assertRaises(RuntimeError):
            io.tap(Direction.UP)
        io.release_all()  # key-up fails again, but release_all swallows the error
        self.assertEqual(io.held_keys, frozenset())

    def test_release_all_with_nothing_held_posts_nothing(self):
        io, q, _ = make_io()
        io.release_all()
        self.assertEqual(q.posted, [])

    def test_hid_release_skipped_when_target_lost_focus(self):
        io, q, a = make_io(post_mode="hid")
        q.fail_post_on = {False}
        with self.assertRaises(RuntimeError):
            io.tap(Direction.DOWN)
        q.fail_post_on = set()
        a.front = FakeApp("com.apple.Terminal", OTHER_PID)
        io.release_all()
        self.assertEqual([p for p in q.posted if not p[3]], [])  # no stray key-up to another app
        self.assertEqual(io.held_keys, frozenset())

    def test_pid_release_goes_to_original_pid_even_if_unfocused(self):
        io, q, a = make_io()
        q.fail_post_on = {False}
        with self.assertRaises(RuntimeError):
            io.tap(Direction.DOWN)
        q.fail_post_on = set()
        a.front = FakeApp("com.apple.Terminal", OTHER_PID)
        io.release_all()
        self.assertEqual(q.posted[-1][:4], ("pid", CHROME_PID, 125, False))

    def test_context_manager_releases(self):
        q = FakeQuartz()
        q.fail_post_on = {False}
        with self.assertRaises(RuntimeError):
            with DesktopIO(quartz=q, appkit=FakeAppKit(), platform="darwin") as io:
                io.tap(Direction.UP)
        # __exit__ ran release_all, which also failed but was swallowed; nothing is still tracked.
        self.assertEqual(io.held_keys, frozenset())


class PermissionsAndPlatformTests(unittest.TestCase):
    def test_permissions_dict(self):
        io, q, _ = make_io()
        self.assertEqual(io.permissions(), {"capture": True, "accessibility": True, "input_monitoring": True})
        q.capture_ok, q.post_ok, q.listen_ok = False, False, False
        self.assertEqual(io.permissions(), {"capture": False, "accessibility": False, "input_monitoring": False})

    def test_permission_probe_errors_are_false(self):
        q = FakeQuartz()

        def boom():
            raise RuntimeError("nope")

        q.CGPreflightScreenCaptureAccess = boom
        io, _, _ = make_io(quartz=q)
        self.assertFalse(io.permissions()["capture"])

    def test_non_mac_without_injection_is_unavailable_but_safe(self):
        io = DesktopIO(platform="linux")
        self.assertEqual(io.permissions(), {"capture": False, "accessibility": False, "input_monitoring": False})
        with self.assertRaises(NativeUnavailableError):
            io.capture((0, 0, 10, 10))
        with self.assertRaises(NativeUnavailableError):
            io.tap(Direction.UP)
        io.release_all()  # nothing held, no OS access needed

    def test_missing_pyobjc_reports_unavailable(self):
        with mock.patch.dict(sys.modules, {"Quartz": None, "AppKit": None}):
            io = DesktopIO(platform="darwin")
            with self.assertRaises(NativeUnavailableError):
                io.capture((0, 0, 10, 10))
            with self.assertRaises(NativeUnavailableError):
                io.frontmost()


# --------------------------------------------------------------------------- dry run

class DryRunTests(unittest.TestCase):
    def test_never_touches_os_apis(self):
        with mock.patch.dict(sys.modules, {"Quartz": None, "AppKit": None, "ScreenCaptureKit": None}):
            io = DryRunIO()
            self.assertTrue(io.tap(Direction.UP))
            self.assertEqual(io.capture((0, 0, 4, 3)).shape, (3, 4, 3))
            self.assertFalse(io.emergency_pressed())
            io.release_all()

    def test_records_taps_as_down_up(self):
        io = DryRunIO()
        self.assertTrue(io.tap(Direction.UP))
        self.assertTrue(io.tap("right"))
        self.assertEqual(io.taps, [Direction.UP, Direction.RIGHT])
        self.assertEqual(io.events, [("down", Direction.UP), ("up", Direction.UP),
                                     ("down", Direction.RIGHT), ("up", Direction.RIGHT)])

    def test_guards(self):
        io = DryRunIO(is_frontmost=False)
        self.assertFalse(io.frontmost())
        self.assertFalse(io.tap(Direction.UP))
        io.is_frontmost = True
        io.perms["accessibility"] = False
        with self.assertRaises(NativePermissionError):
            io.tap(Direction.UP)
        io.perms["accessibility"] = True
        io.escape_down = True
        self.assertFalse(io.tap(Direction.UP))
        io.escape_down = False
        self.assertTrue(io.emergency_pressed())  # latched
        io.clear_emergency()
        self.assertTrue(io.tap(Direction.UP))
        self.assertEqual(io.taps, [Direction.UP])

    def test_release_cleanup(self):
        io = DryRunIO()
        io.press(Direction.LEFT)
        io.press(Direction.DOWN)
        self.assertEqual(io.held_keys, {Direction.LEFT, Direction.DOWN})
        with io:
            pass
        self.assertEqual(io.held_keys, frozenset())
        self.assertEqual(io.events[-2:], [("up", Direction.DOWN), ("up", Direction.LEFT)])
        self.assertEqual(io.released, 1)

    def test_capture_validates_roi_and_frames(self):
        frames = [np.full((2, 3, 3), i, np.uint8) for i in (1, 2)]
        io = DryRunIO(screens=[Rect(0, 0, 100, 100)], frames=frames)
        self.assertEqual(int(io.capture((0, 0, 3, 2))[0, 0, 0]), 1)
        self.assertEqual(int(io.capture((0, 0, 3, 2))[0, 0, 0]), 2)
        self.assertEqual(int(io.capture((0, 0, 3, 2))[0, 0, 0]), 2)  # last frame repeats
        self.assertEqual(io.captures, [(0, 0, 3, 2)] * 3)
        with self.assertRaises(InvalidROIError):
            io.capture((90, 90, 20, 20))
        with self.assertRaises(InvalidROIError):
            io.capture((0, 0, 0, 5))

    def test_capture_normalizes_retina_frames(self):
        io = DryRunIO(frames=np.full((8, 12, 3), 9, np.uint8))
        self.assertEqual(io.capture((0, 0, 6, 4)).shape, (4, 6, 3))
        self.assertEqual(io.capture((0, 0, 6, 4), native=True).shape, (8, 12, 3))

    def test_capture_callable_and_bad_frames(self):
        io = DryRunIO(frames=lambda roi: np.zeros((roi[3], roi[2], 3), np.uint8))
        self.assertEqual(io.capture((5, 5, 7, 3)).shape, (3, 7, 3))
        io.frames = np.zeros((3, 7), np.uint8)
        with self.assertRaises(NativeError):
            io.capture((5, 5, 7, 3))

    def test_capture_permission(self):
        io = DryRunIO()
        io.perms["capture"] = False
        with self.assertRaises(NativePermissionError):
            io.capture((0, 0, 1, 1))
        self.assertFalse(io.permissions()["capture"])


if __name__ == "__main__":
    unittest.main()
