"""macOS desktop capture and guarded arrow-key input.

Two implementations share one interface:

* :class:`DesktopIO` uses PyObjC (``Quartz`` + ``AppKit``) to grab a screen
  region and to post arrow-key events, but only while the target app
  (Chrome by default) is frontmost. an installed Chrome web app (PWA, e.g. "IQOS CLUB") runs in its
  own app shim process (bundle id ``com.google.Chrome.app.<id>``, executable ``app_mode_loader`` in
  "Chrome Apps"); macOS reports the SHIM as frontmost and the shim owns the PWA window. The shim counts as
  the target too (see :func:`is_chrome_app_shim`).
* :class:`DryRunIO` records the same calls in memory and never touches an OS
  API. Use it for tests and headless runs.

PyObjC is imported lazily, and the modules can be injected
(``DesktopIO(quartz=..., appkit=...)``). That means this file imports cleanly
on Linux CI. Only the methods that really need the OS raise
:class:`NativeUnavailableError` there.

Coordinates: an ROI is ``(x, y, width, height)`` in *logical desktop points*,
in the global Quartz space. The origin is the top-left of the main display,
y grows downward, and displays to the left of or above the main display have
negative coordinates. On a Retina display Quartz returns about 2x as many
pixels. By default :meth:`DesktopIO.capture` resamples back to
``height x width`` so that one output pixel equals one logical point.
Pass ``native=True`` to keep the full pixel resolution.

This module does not run subprocesses, AppleScript or shell commands. It does
not move windows, steal focus or otherwise manipulate UI. The only pointer
input is :meth:`DesktopIO.click`: one guarded left click (down + up) at an
explicit global logical point. It never clicks "wherever the pointer is".

Mouse delivery decision (``click_mode``):

* ``"hid"`` (default for clicks) posts the click to ``kCGHIDEventTap``. The
  WindowServer hit-tests it like hardware input, so web content (Chrome,
  QtWebEngine) receives a normal mousedown/mouseup/click at that point. The
  visible cursor moves to the point and stays there.
* ``"pid"`` uses ``CGEventPostToPid``. That skips WindowServer hit-testing:
  AppKit works out the target window only from the event's window-number
  fields, which we fill in from the hit-test window. This is NOT a reliable
  way to press a webview button. Chromium and QtWebEngine often drop or
  misroute such events, so it is opt-in and must be checked on a local
  fixture before anyone relies on it.

In both modes the guards (Escape, Accessibility, frontmost target and PID pin,
point on a display and inside a target-owned window) run right before the
mouse-down. After the down they run again, before the up. If the target lost
focus or the point between those two moments, the mouse-up goes only to the
original PID (``CGEventPostToPid``). That way neither half of the click can
reach another app.
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Any, Optional

import numpy as np

from ..model import Direction
from .base import (
    _ACCESSIBILITY_HELP,
    _CAPTURE_HELP,
    HeldMouse,
    NativeError,
    NativePermissionError,
    NativeUnavailableError,
    Rect,
    WindowInfo,
    _normalize_to_points,
    _validate_hold,
    validate_point,
    validate_roi,
)

__all__ = [
    "ARROW_KEYCODES",
    "ESCAPE_KEYCODE",
    "DeadlineCapture",
    "DesktopIO",
    "begin_activity",
    "end_activity",
    "is_chrome_app_shim",
    "quartz_target_window",
    "reduce_motion",
    "set_thread_qos_interactive",
]

# Faster per-call OS checks for Snake runs. Each switch defaults on. The permission and focus fast paths apply only
# to a DesktopIO whose ``fast_checks`` is True (the app sets it for Snake runs; Maze keeps its per-call checks).
# Permission cache: the preflights cost a round trip on every call (CGPreflightScreenCaptureAccess ~3 ms per frame in
# capture, CGPreflightPostEventAccess ~2.6 ms per key in tap). A granted answer is reused for TCC_RECHECK_S; a
# denied / unknown answer is never cached (the NativePermissionError path runs as before), and a failed capture or
# key post drops the cached grant so the next call asks again. False: ask on every call.
TCC_CACHE = True
TCC_RECHECK_S = 1.0
# Focus reuse: one focus/window check per key. ``tap`` accepts the front PID that a strict check verified at most
# FRONT_REUSE_S earlier (the same loop iteration: the app's window check right before the key, via
# ``note_front_verified``, or a _frontmost_pid call) instead of copying the window list a third time. False: tap
# always runs _frontmost_pid.
FRONT_REUSE = True
FRONT_REUSE_S = 0.005
# Thread QoS: the capture worker thread runs at QOS_CLASS_USER_INTERACTIVE (see ``set_thread_qos_interactive``; the
# app does the same for its worker thread on Snake runs). False: default QoS.
THREAD_QOS = True
QOS_CLASS_USER_INTERACTIVE = 0x21

_qos_fn: Any = None


def set_thread_qos_interactive() -> bool:
    """``pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`` for the CALLING thread only.
    Returns True when the call succeeded; a no-op returning False off macOS, without libpthread's symbol, with
    THREAD_QOS off, or on any failure. Never raises."""
    global _qos_fn
    if not THREAD_QOS or sys.platform != "darwin":
        return False
    try:
        if _qos_fn is None:
            import ctypes
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
            fn = lib.pthread_set_qos_class_self_np
            fn.argtypes = (ctypes.c_uint, ctypes.c_int)
            fn.restype = ctypes.c_int
            _qos_fn = fn
        return int(_qos_fn(QOS_CLASS_USER_INTERACTIVE, 0)) == 0
    except Exception:
        _qos_fn = False if _qos_fn is None else _qos_fn
        return False

# macOS virtual key codes (HIToolbox/Events.h).
ARROW_KEYCODES: dict[Direction, int] = {
    Direction.LEFT: 123,
    Direction.RIGHT: 124,
    Direction.DOWN: 125,
    Direction.UP: 126,
}
ESCAPE_KEYCODE = 53

# Hardware arrow-key events carry these flags; we copy them so synthetic
# events look like real ones to the browser.
_FLAG_NUMERIC_PAD = 0x00200000  # kCGEventFlagMaskNumericPad
_FLAG_SECONDARY_FN = 0x00800000  # kCGEventFlagMaskSecondaryFn
_ARROW_FLAGS = _FLAG_NUMERIC_PAD | _FLAG_SECONDARY_FN

# Fallback values for Quartz constants, used if an injected/fake module lacks them.
_QUARTZ_DEFAULTS: dict[str, int] = {
    "kCGWindowListOptionOnScreenOnly": 1 << 0,
    "kCGWindowListExcludeDesktopElements": 1 << 4,
    "kCGNullWindowID": 0,
    "kCGWindowImageDefault": 0,
    "kCGWindowImageBestResolution": 1 << 3,
    "kCGWindowImageNominalResolution": 1 << 4,
    "kCGEventSourceStateHIDSystemState": 1,
    "kCGEventSourceStatePrivate": -1,
    "kCGHIDEventTap": 0,
    # Mouse (CGEventTypes.h).
    "kCGEventLeftMouseDown": 1,
    "kCGEventLeftMouseUp": 2,
    "kCGMouseButtonLeft": 0,
    "kCGMouseEventClickState": 1,
    "kCGMouseEventWindowUnderMousePointer": 91,
    "kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent": 92,
}

# Windows at these layers can catch a click aimed at the target: normal (0),
# floating (3), modal panels (8), utility (19). Layers from 20 up (Dock, menu
# bar, status items, cursor, our own HUD) are skipped, as _top_window_owned_by
# also does. The Dock in particular keeps an invisible full-screen window that
# would otherwise make every point look covered.
_CLICK_BLOCKING_LAYERS = range(0, 20)


def _rgb_channel_offsets(bitmap_info: int, bits_per_pixel: int) -> tuple[int, int, int]:
    """Byte offsets of R, G, B within one pixel for an 8-bit-per-channel CGImage."""
    if bitmap_info & 0x100:  # kCGBitmapFloatComponents
        raise NativeError("captured image uses float components (HDR); unsupported")
    alpha = bitmap_info & 0x1F  # kCGBitmapAlphaInfoMask
    order = bitmap_info & 0x7000  # kCGBitmapByteOrderMask
    if bits_per_pixel == 24:
        if alpha != 0:
            raise NativeError(f"unexpected 24-bit pixel layout (alpha info {alpha})")
        return (0, 1, 2)
    if bits_per_pixel != 32:
        raise NativeError(f"unsupported captured pixel size: {bits_per_pixel} bits")
    if alpha in (2, 4, 6):  # PremultipliedFirst, First, NoneSkipFirst -> A R G B
        logical = (1, 2, 3)
    elif alpha in (1, 3, 5, 0):  # PremultipliedLast, Last, NoneSkipLast, None -> R G B A
        logical = (0, 1, 2)
    else:
        raise NativeError(f"unsupported alpha layout in captured image: {alpha}")
    if order == 0x2000:  # kCGBitmapByteOrder32Little: bytes reversed within each word
        return tuple(3 - i for i in logical)  # type: ignore[return-value]
    if order in (0, 0x4000):  # default / 32Big
        return logical
    raise NativeError(f"unsupported byte order in captured image: {order:#x}")


# (C1): the live capture is 32-bit BGRA (little-endian, premultiplied/skip first). v16.5 copied the
# CFData into ``bytes`` and reordered channels with a numpy fancy index: 4.8 ms CPU per 1536x1188 frame (~9 % of a
# core at 18 fps, live ``sample``: ascontiguousarray 192 of 2088 samples) plus 1 extra copy. The fast path reads the
# CFData buffer in place and lets OpenCV swap channels (0.1 ms, bit-identical); every other layout keeps the numpy
# path. The result never aliases the CFData memory (cvtColor and the fallback both allocate).
FAST_CONVERT = True     # kill switch


def _pixel_view(data: Any) -> np.ndarray:
    """uint8 array over a CFData/NSData pixel buffer without the ``bytes`` copy (falls back to it)."""
    try:
        return np.frombuffer(memoryview(data), dtype=np.uint8)
    except (TypeError, ValueError, BufferError):
        return np.frombuffer(_buffer_bytes(data), dtype=np.uint8)


_CV_CODES: dict = {}


def _fast_rgb(rows: np.ndarray, offsets: tuple[int, int, int]) -> Optional[np.ndarray]:
    """Contiguous (h, w, 3) RGB from an (h, w, 4) pixel view via cv2.cvtColor, or None (caller's numpy path)."""
    if rows.ndim != 3 or rows.shape[2] != 4 or tuple(offsets) not in ((2, 1, 0), (0, 1, 2)):
        return None
    try:
        import cv2
    except ImportError:
        return None
    code = cv2.COLOR_BGRA2RGB if tuple(offsets) == (2, 1, 0) else cv2.COLOR_RGBA2RGB
    try:
        out = cv2.cvtColor(rows, code)
    except cv2.error:
        try:
            out = cv2.cvtColor(np.ascontiguousarray(rows), code)
        except cv2.error:
            return None
    if out.shape != rows.shape[:2] + (3,) or out.dtype != np.uint8:
        return None
    return out


def _buffer_bytes(data: Any) -> bytes:
    """Convert a CFData/NSData proxy (or anything buffer-like) to ``bytes``."""
    try:
        return bytes(memoryview(data))
    except TypeError:
        pass
    getter = getattr(data, "bytes", None)
    if callable(getter):
        raw = getter()
        if hasattr(raw, "tobytes"):
            return raw.tobytes()
        length = data.length() if callable(getattr(data, "length", None)) else len(raw)
        return bytes(raw[:length])
    raise NativeError(f"cannot read pixel buffer of type {type(data).__name__}")


# --------------------------------------------------------------------------- real macOS

def _carbon_front_process() -> Any:
    """``() -> pid`` via Carbon GetFrontProcess/GetProcessPID (ApplicationServices, read-only), or None."""
    try:
        import ctypes
        lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
        get_front, get_pid = lib.GetFrontProcess, lib.GetProcessPID
    except Exception:
        return None

    class _PSN(ctypes.Structure):
        _fields_ = [("hi", ctypes.c_uint32), ("lo", ctypes.c_uint32)]

    get_front.argtypes = [ctypes.POINTER(_PSN)]
    get_front.restype = ctypes.c_int32
    get_pid.argtypes = [ctypes.POINTER(_PSN), ctypes.POINTER(ctypes.c_int32)]
    get_pid.restype = ctypes.c_int32

    def front() -> int | None:
        psn, pid = _PSN(), ctypes.c_int32(0)
        if get_front(ctypes.byref(psn)) != 0 or get_pid(ctypes.byref(psn), ctypes.byref(pid)) != 0:
            return None
        return pid.value if pid.value > 0 else None
    return front


APP_SHIM_EXECUTABLE = "app_mode_loader"
APP_SHIM_FOLDER = "Chrome Apps"


def is_chrome_app_shim(bundle: Any, executable: Any = None, browser_bundle: str = "com.google.Chrome") -> bool:
    """Is this process an installed Chrome web app (PWA) shim of ``browser_bundle``?

    (IQOS CLUB app): Chrome launches each installed web app as its own macOS app, a shim bundle
    ``~/Applications/Chrome Apps.localized/<Name>.app`` whose executable is ``app_mode_loader`` and whose
    bundle id is ``<browser bundle>.app.<app id>`` (``com.google.Chrome.app.gfidloofeaphmbopmmcoabhhbkakcdje``).
    The shim is the frontmost app while its window is in front and (current Chrome, "remote Cocoa") it owns
    that window in the window list. Read-only, string checks only."""
    b = str(bundle or "")
    if browser_bundle and b.startswith(browser_bundle + ".app."):
        return True
    path = str(executable or "")
    if path.rsplit("/", 1)[-1] == APP_SHIM_EXECUTABLE and APP_SHIM_FOLDER in path:
        # Only shims of a Chrome-family browser (bundle prefix com.google.Chrome*) or of unknown bundle.
        return not b or b.startswith(browser_bundle or "com.google.Chrome")
    return False


def _app_executable(app: Any) -> str | None:
    """Executable path of an NSRunningApplication (or fake), None when unavailable."""
    try:
        url = getattr(app, "executableURL", None)
        url = url() if callable(url) else None
        path = url.path() if url is not None and hasattr(url, "path") else url
        return None if path is None else str(path)
    except Exception:
        return None


class DesktopIO:
    """Real macOS implementation built on PyObjC Quartz and AppKit.

    Parameters
    ----------
    target_bundle:
        Bundle identifier of the only app allowed to receive key events.
    accept_app_shims:
        also accept an installed web app (PWA) shim of ``target_bundle`` (e.g. the "IQOS CLUB" app,
        ``com.google.Chrome.app.<id>``) as the target: frontmost check, top-window guard, window lookup,
        key/click destination (the shim PID, which owns the PWA window) and :meth:`focus_target`.
        Default True; ignored while ``target_pid`` pins one process.
    quartz, appkit, screencapturekit:
        Optional injected modules (for tests). When left out, they are
        imported the first time they are needed.
    post_mode:
        ``"pid"`` (default) sends events with ``CGEventPostToPid`` straight to
        the target process. Even if focus changes during a tap, the event
        cannot reach another app. ``"hid"`` sends to the global HID tap, which
        is closest to real hardware but relies only on the frontmost check.
    strict_frontmost:
        Also checks that the top normal-layer on-screen window belongs to the
        target. This guards against a stale ``NSWorkspace`` answer.
    latch_emergency:
        Once Escape has been seen, :meth:`emergency_pressed` keeps returning
        True, and :meth:`tap` and :meth:`click` keep refusing until
        :meth:`clear_emergency`.
    click_mode:
        Channel for :meth:`click`. ``"hid"`` (default) or ``"pid"``. This is
        separate from ``post_mode``, because ``CGEventPostToPid`` mouse events
        do not reliably reach web content (see the module docstring).
    """

    def __init__(
        self,
        target_bundle: str = "com.google.Chrome",
        *,
        target_pid: int | None = None,
        quartz: Any = None,
        appkit: Any = None,
        screencapturekit: Any = None,
        post_mode: str = "pid",
        strict_frontmost: bool = True,
        latch_emergency: bool = True,
        platform: str | None = None,
        click_mode: str = "hid",
        front_process: Any = None,
        accept_app_shims: bool = True,
    ) -> None:
        if not target_bundle or not isinstance(target_bundle, str):
            raise ValueError("target_bundle must be a non-empty bundle identifier")
        if post_mode not in ("pid", "hid"):
            raise ValueError("post_mode must be 'pid' or 'hid'")
        if click_mode not in ("pid", "hid"):
            raise ValueError("click_mode must be 'pid' or 'hid'")
        if target_pid is not None and (type(target_pid) is not int or target_pid<=0):
            raise ValueError("target_pid must be a positive process ID")
        self.target_bundle = target_bundle
        self.target_pid = target_pid
        self.post_mode = post_mode
        self.strict_frontmost = strict_frontmost
        self.latch_emergency = latch_emergency
        self._platform = platform if platform is not None else sys.platform
        self._quartz = quartz
        self._appkit = appkit
        self._quartz_injected = quartz is not None
        self._screencapturekit = screencapturekit
        self._lock = threading.RLock()
        self.click_mode = click_mode
        self._held: dict[int, int | None] = {}  # keycode -> pid it was sent to (None = HID)
        self._held_mouse: HeldMouse | None = None  # left button awaiting its mouse-up
        self.last_click_result: str | None = None  # "clicked", "blocked:<why>", "aborted:<why>"
        self._source: Any = None
        self._emergency_latched = False
        self.last_capture_scale: tuple[float, float] | None = None
        # runtime: direct (uncached) frontmost-process reader, see _direct_front_pid. ``front_process`` may be
        # injected (a callable returning a PID or None); with injected Quartz and no reader it stays off (fakes).
        self._front_process = front_process
        self._front_process_ready = front_process is not None
        self._bundle_by_pid: dict[int, str | None] = {}
        self._accept_by_pid: dict[int, bool] = {}
        self.accept_app_shims = bool(accept_app_shims)
        self.last_front: dict[str, Any] = {}     # diagnostics of the last frontmost decision (recorder)
        # per-call OS check fast paths, only when ``fast_checks`` (the app: Snake runs)
        self.fast_checks = False
        self._tcc_ok: dict[str, float] = {}       # preflight name -> monotonic time of the last granted answer
        self._front_ok: tuple[float, int] | None = None   # (monotonic time, PID) of the last passed strict check
        self.tcc_cached = 0                       # calls answered from the cache (diagnostic)
        self.front_reused = 0                     # taps that reused a verified front PID (diagnostic)

    # -- lazy dependencies ------------------------------------------------------

    def _require_platform(self) -> None:
        if self._platform != "darwin" and (self._quartz is None or self._appkit is None):
            raise NativeUnavailableError(f"DesktopIO needs macOS; running on {self._platform!r}. Use DryRunIO.")

    @property
    def quartz(self) -> Any:
        if self._quartz is None:
            self._require_platform()
            try:
                import Quartz  # type: ignore[import-not-found]
            except ImportError as exc:
                raise NativeUnavailableError("PyObjC Quartz is not installed (pip install pyobjc-framework-Quartz)") from exc
            self._quartz = Quartz
        return self._quartz

    @property
    def appkit(self) -> Any:
        if self._appkit is None:
            self._require_platform()
            try:
                import AppKit  # type: ignore[import-not-found]
            except ImportError as exc:
                raise NativeUnavailableError("PyObjC AppKit is not installed (pip install pyobjc-framework-Cocoa)") from exc
            self._appkit = AppKit
        return self._appkit

    def _const(self, name: str) -> int:
        return getattr(self.quartz, name, _QUARTZ_DEFAULTS[name])

    # -- permissions --------------------------------------------------------------

    def _preflight(self, name: str) -> bool | None:
        fn = getattr(self.quartz, name, None)
        if fn is None:
            return None
        try:
            return bool(fn())
        except Exception:
            return None

    def _preflight_cached(self, name: str) -> bool | None:
        """``_preflight`` with a granted answer reused for TCC_RECHECK_S (``fast_checks`` only)."""
        if not (TCC_CACHE and self.fast_checks):
            return self._preflight(name)
        now = time.monotonic()
        t = self._tcc_ok.get(name)
        if t is not None and 0.0 <= now - t < TCC_RECHECK_S:
            self.tcc_cached += 1
            return True
        value = self._preflight(name)
        if value is True:
            self._tcc_ok[name] = now
        else:
            self._tcc_ok.pop(name, None)
        return value

    def _drop_tcc(self, name: str) -> None:
        """Forget a cached grant (after a failed capture / key post)."""
        self._tcc_ok.pop(name, None)

    def _post_access_ok(self) -> bool:
        """``tap``'s permission check: the cached CGPreflightPostEventAccess grant with ``fast_checks``,
        else (and whenever the preflight cannot answer) ``_accessibility_trusted`` as before."""
        if TCC_CACHE and self.fast_checks:
            value = self._preflight_cached("CGPreflightPostEventAccess")
            if value is not None:
                return value
        return self._accessibility_trusted()

    def _accessibility_trusted(self) -> bool:
        value = self._preflight("CGPreflightPostEventAccess")
        if value is not None:
            return value
        if self._quartz_injected:
            return False
        try:  # Older PyObjC: AXIsProcessTrusted lives in ApplicationServices.
            from ApplicationServices import AXIsProcessTrusted  # type: ignore[import-not-found]
        except ImportError:
            return False
        try:
            return bool(AXIsProcessTrusted())
        except Exception:
            return False

    def permissions(self) -> dict[str, bool]:
        """Report the current privacy grants without prompting the user.

        Keys: ``capture`` (Screen Recording) and ``accessibility`` (posting
        events), plus ``input_monitoring`` (listen access, which some macOS
        versions require before :meth:`emergency_pressed` can see Escape).
        A value that cannot be determined is reported as ``False``.
        """
        try:
            capture = bool(self._preflight("CGPreflightScreenCaptureAccess"))
            accessibility = self._accessibility_trusted()
            listen = self._preflight("CGPreflightListenEventAccess")
        except NativeUnavailableError:
            return {"capture": False, "accessibility": False, "input_monitoring": False}
        return {"capture": capture, "accessibility": accessibility, "input_monitoring": bool(listen)}

    def request_permissions(self) -> dict[str, bool]:
        """Ask macOS to show its permission prompts, then report the result.

        This is never called automatically. The root/UI decides when to call
        it. Grants usually only take effect after the host app is relaunched.
        """
        q = self.quartz
        for name in ("CGRequestScreenCaptureAccess", "CGRequestPostEventAccess"):
            fn = getattr(q, name, None)
            if fn is not None:
                try:
                    fn()
                except Exception:
                    pass
        return self.permissions()

    # -- displays & capture --------------------------------------------------------

    def displays(self) -> list[Rect]:
        """Bounds of the active displays, in logical points."""
        return [rect for _, rect in self._display_list()]

    def _display_list(self) -> list[tuple[int, Rect]]:
        q = self.quartz
        result = q.CGGetActiveDisplayList(32, None, None)
        if not isinstance(result, tuple) or len(result) != 3:
            raise NativeError(f"unexpected CGGetActiveDisplayList result: {result!r}")
        err, ids, count = result
        if err != 0:
            raise NativeError(f"CGGetActiveDisplayList failed with CGError {err}")
        out = []
        for did in list(ids or ())[: int(count)]:
            b = q.CGDisplayBounds(did)
            out.append((did, Rect(float(b.origin.x), float(b.origin.y), float(b.size.width), float(b.size.height))))
        return out

    def capture(self, roi: tuple[int, int, int, int], *, native: bool = False) -> np.ndarray:
        """Capture ``roi`` (logical points) and return a contiguous RGB uint8 array.

        The shape is ``(height, width, 3)`` by default. With ``native=True``
        it is the backing-pixel size, e.g. ``(2h, 2w, 3)`` on Retina.
        Raises :class:`InvalidROIError`, :class:`NativePermissionError`
        or :class:`NativeError`.
        """
        displays = self._display_list()
        x, y, w, h = validate_roi(roi, [r for _, r in displays])
        if self._preflight_cached("CGPreflightScreenCaptureAccess") is False:
            # If we skipped this check, the legacy API would "succeed" but return only
            # wallpaper and our own windows, so denial must be caught here.
            raise NativePermissionError(_CAPTURE_HELP)
        try:
            image = self._capture_cgimage(x, y, w, h, displays)
            pixels = self._cgimage_to_rgb(image)
        except BaseException:
            self._drop_tcc("CGPreflightScreenCaptureAccess")   # ask again on the next call
            raise
        ph, pw = pixels.shape[:2]
        self.last_capture_scale = (pw / w, ph / h)
        if native:
            return pixels
        return _normalize_to_points(pixels, w, h)

    def _capture_cgimage(self, x: int, y: int, w: int, h: int, displays: list[tuple[int, Rect]]) -> Any:
        q = self.quartz
        errors: list[str] = []
        rect = q.CGRectMake(x, y, w, h)

        if getattr(self, "prefer_display_capture", False):
            # set by DeadlineCapture after a stuck CGWindowListCreateImage call: the per-display API first
            image = self._capture_by_display(x, y, w, h, displays, errors)
            if image is not None:
                return image

        create = getattr(q, "CGWindowListCreateImage", None)
        if create is not None:
            try:
                image = create(
                    rect,
                    self._const("kCGWindowListOptionOnScreenOnly"),
                    self._const("kCGNullWindowID"),
                    self._const("kCGWindowImageBestResolution"),
                )
                if image is not None:
                    return image
                errors.append("CGWindowListCreateImage returned nil")
            except Exception as exc:  # removed/obsoleted symbol on newer macOS
                errors.append(f"CGWindowListCreateImage failed: {exc}")

        if not getattr(self, "prefer_display_capture", False):
            image = self._capture_by_display(x, y, w, h, displays, errors)
            if image is not None:
                return image

        image = self._capture_screencapturekit(x, y, w, h, errors)
        if image is not None:
            return image

        if self._preflight("CGPreflightScreenCaptureAccess") is not True:
            raise NativePermissionError(_CAPTURE_HELP + " (" + "; ".join(errors or ["no capture API available"]) + ")")
        raise NativeError("screen capture failed: " + "; ".join(errors or ["no capture API available"]))

    def _capture_by_display(self, x: int, y: int, w: int, h: int, displays: list[tuple[int, Rect]],
                            errors: list[str]) -> Any:
        """``CGDisplayCreateImageForRect`` on the display that holds the whole ROI; None if it is unavailable."""
        q = self.quartz
        by_display = getattr(q, "CGDisplayCreateImageForRect", None)
        if by_display is None:
            return None
        roi_rect = Rect(x, y, w, h)
        for did, bounds in displays:
            if bounds.contains(roi_rect):
                try:
                    image = by_display(did, q.CGRectMake(x - bounds.x, y - bounds.y, w, h))
                    if image is not None:
                        return image
                    errors.append("CGDisplayCreateImageForRect returned nil")
                except Exception as exc:
                    errors.append(f"CGDisplayCreateImageForRect failed: {exc}")
                break
        return None

    def _capture_screencapturekit(self, x: int, y: int, w: int, h: int, errors: list[str]) -> Any:
        """Last-resort fallback: ScreenCaptureKit (macOS 15.2+), if its PyObjC package is installed.

        It is only auto-imported when Quartz itself was not injected. That way,
        tests running against fakes can never reach a real capture API.
        """
        sck = self._screencapturekit
        if sck is None:
            if self._quartz_injected or self._platform != "darwin":
                return None
            try:
                import ScreenCaptureKit as sck  # type: ignore[import-not-found,no-redef]
            except ImportError:
                return None
        manager = getattr(sck, "SCScreenshotManager", None)
        if manager is None or not hasattr(manager, "captureImageInRect_completionHandler_"):
            return None
        done = threading.Event()
        box: dict[str, Any] = {}

        def handler(image: Any, error: Any) -> None:
            box["image"], box["error"] = image, error
            done.set()

        try:
            manager.captureImageInRect_completionHandler_(self.quartz.CGRectMake(x, y, w, h), handler)
        except Exception as exc:
            errors.append(f"ScreenCaptureKit failed: {exc}")
            return None
        if not done.wait(2.0):
            errors.append("ScreenCaptureKit timed out")
            return None
        if box.get("image") is None:
            errors.append(f"ScreenCaptureKit returned no image ({box.get('error')})")
        return box.get("image")

    def _cgimage_to_rgb(self, image: Any) -> np.ndarray:
        q = self.quartz
        pw, ph = int(q.CGImageGetWidth(image)), int(q.CGImageGetHeight(image))
        if pw <= 0 or ph <= 0:
            raise NativeError(f"captured image is empty ({pw}x{ph})")
        bpc = int(q.CGImageGetBitsPerComponent(image))
        bpp = int(q.CGImageGetBitsPerPixel(image))
        if bpc != 8:
            raise NativeError(f"unsupported captured image depth: {bpc} bits per component")
        offsets = _rgb_channel_offsets(int(q.CGImageGetBitmapInfo(image)), bpp)
        stride = int(q.CGImageGetBytesPerRow(image))
        data = q.CGDataProviderCopyData(q.CGImageGetDataProvider(image))
        if data is None:
            raise NativeError("could not read captured pixel data")
        raw = _pixel_view(data) if FAST_CONVERT else np.frombuffer(_buffer_bytes(data), dtype=np.uint8)
        step = bpp // 8
        if stride < pw * step or raw.size < stride * (ph - 1) + pw * step:
            raise NativeError("captured pixel buffer is smaller than its declared geometry")
        if raw.size < stride * ph:  # Last row may lack padding.
            raw = np.concatenate([raw, np.zeros(stride * ph - raw.size, np.uint8)])
        rows = raw[: stride * ph].reshape(ph, stride)[:, : pw * step].reshape(ph, pw, step)
        if FAST_CONVERT:
            out = _fast_rgb(rows, offsets)
            if out is not None:
                return out
        return np.ascontiguousarray(rows[:, :, list(offsets)])

    # -- focus guard -----------------------------------------------------------------

    def _accepts_app(self, bundle: Any, executable: Any = None) -> bool:
        """is an app with this bundle id / executable the target (Chrome itself or one of its PWA shims)?"""
        if bundle is not None and bundle == self.target_bundle:
            return True
        return (self.accept_app_shims and self.target_pid is None
                and is_chrome_app_shim(bundle, executable, self.target_bundle))

    def _app_accepted(self, app: Any) -> bool:
        if app is None:
            return False
        try:
            bundle = app.bundleIdentifier()
        except Exception:
            bundle = None
        if bundle == self.target_bundle:
            return True
        return self._accepts_app(bundle, _app_executable(app))

    def is_target_pid(self, pid: Any) -> bool:
        """does process ``pid`` belong to the target (Chrome or one of its web app shims)? Read-only,
        cached per PID. With ``target_pid`` only that process counts."""
        try:
            pid = int(pid)
        except Exception:
            return False
        if pid <= 0:
            return False
        if self.target_pid is not None:
            return pid == self.target_pid and self._bundle_of(pid) == self.target_bundle
        if pid in self._accept_by_pid:
            return self._accept_by_pid[pid]
        ok = False
        try:
            app = self.appkit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            ok = self._app_accepted(app)
        except Exception:
            ok = self._bundle_of(pid) == self.target_bundle
        if len(self._accept_by_pid) > 64:
            self._accept_by_pid.clear()
        self._accept_by_pid[pid] = ok
        return ok

    def _target_pids(self) -> set[int]:
        ws = self.appkit.NSWorkspace.sharedWorkspace()
        pids = set()
        for app in ws.runningApplications() or ():
            if self._app_accepted(app) and (self.target_pid is None or int(app.processIdentifier())==self.target_pid):
                pids.add(int(app.processIdentifier()))
        return pids

    def focus_target(self) -> bool:
        """Bring the configured app forward after the user starts a bot run.

        This never changes tabs or clicks a game control. The caller still
        verifies foreground ownership and recognizes a board before any key.

        Chrome or one of its web app shims (IQOS CLUB app) already in front -> nothing is activated
        (activating Chrome would cover the PWA window with a browser window). Otherwise the target app whose
        window is highest in the on-screen window list is activated (the PWA when it was used last), and
        Chrome itself when no target window is listed.
        """
        try:
            if self.frontmost_target_pid() is not None:
                return True
        except NativeUnavailableError:
            raise
        except Exception:
            pass
        apps = [app for app in (self.appkit.NSWorkspace.sharedWorkspace().runningApplications() or ())
                if self._app_accepted(app) and (self.target_pid is None or int(app.processIdentifier())==self.target_pid)]
        if not apps:
            return False
        by_pid = {int(app.processIdentifier()): app for app in apps}
        chosen = None
        try:
            for info in self._window_infos() or ():
                if int(info.get("kCGWindowLayer", 0)) != 0:
                    continue
                owner = int(info.get("kCGWindowOwnerPID", -1))
                if owner in by_pid:
                    chosen = by_pid[owner]
                    break
        except NativeUnavailableError:
            raise
        except Exception:
            chosen = None
        if chosen is None:
            chosen = next((app for app in apps if app.bundleIdentifier() == self.target_bundle), apps[0])
        option=getattr(self.appkit,'NSApplicationActivateIgnoringOtherApps',2)
        return bool(chosen.activateWithOptions_(option))

    def _window_infos(self) -> Any:
        """On-screen window list, front to back (owner/layer/bounds readable without Screen Recording), or
        None when the API is missing."""
        q = self.quartz
        copy = getattr(q, "CGWindowListCopyWindowInfo", None)
        if copy is None:
            return None
        options = self._const("kCGWindowListOptionOnScreenOnly") | self._const("kCGWindowListExcludeDesktopElements")
        return copy(options, self._const("kCGNullWindowID"))

    def _direct_front_pid(self) -> int | None:
        """PID of the frontmost process read straight from LaunchServices on the CALLING thread, or None.

        runtime (live "5.84 s freezes"): ``NSWorkspace.frontmostApplication`` is a cache that AppKit
        refreshes from workspace notifications on the MAIN thread. In the bot (worker thread, Qt main thread,
        bot windows hidden behind Chrome) it kept the previous app for ~5 s after a short focus loss (crash
        alert of an unrelated Python process / a click into another app), so the worker stayed "Paused ·
        return to Chrome" ~5 s after Chrome was back (system log: Chrome front again after 1.8-3.0 s, bot
        resumed 5.05 s after the pause every time). Carbon ``GetFrontProcess`` + ``GetProcessPID`` asks
        LaunchServices synchronously (read-only, ~0.01 ms after the first call). Unavailable -> None (callers
        fall back to NSWorkspace)."""
        if not self._front_process_ready:
            self._front_process_ready = True
            if not self._quartz_injected and self._platform == "darwin":
                self._front_process = _carbon_front_process()
        fn = self._front_process
        if fn is None:
            return None
        try:
            pid = fn()
        except Exception:
            return None
        return int(pid) if pid else None

    def _bundle_of(self, pid: int) -> str | None:
        if pid in self._bundle_by_pid:
            return self._bundle_by_pid[pid]
        bundle = None
        try:
            app = self.appkit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
            bundle = None if app is None else app.bundleIdentifier()
        except Exception:
            bundle = None
        if len(self._bundle_by_pid) > 64:
            self._bundle_by_pid.clear()
        self._bundle_by_pid[pid] = bundle
        return bundle

    def frontmost_target_pid(self) -> int | None:
        """PID of the target app if it is the frontmost app (no window check), else None.

        The direct LaunchServices answer wins when available (current on any thread); NSWorkspace is the
        fallback. ``last_front`` keeps both answers for diagnostics."""
        app = self.appkit.NSWorkspace.sharedWorkspace().frontmostApplication()
        ns_pid = None if app is None else int(app.processIdentifier())
        ns_ok = self._app_accepted(app)       # Chrome or a Chrome web app shim (IQOS CLUB app)
        direct = self._direct_front_pid()
        if direct is not None:
            pid = direct if (direct == ns_pid and ns_ok) or self.is_target_pid(direct) else None
        else:
            pid = ns_pid if ns_ok else None
        self.last_front = {"ns": ns_pid, "direct": direct, "pid": pid}
        if pid is not None and self.target_pid is not None and pid != self.target_pid:
            return None
        return pid

    def _frontmost_pid(self) -> int | None:
        """PID that input goes to: the frontmost app if it is the target, else None.

        with ``strict_frontmost`` the top window must belong to the frontmost app, or (Chrome <-> its web
        app shim, e.g. Chrome reported frontmost while the IQOS CLUB window is on top) to another target
        process; then that window's OWNER is returned, so keys and clicks go to the process that owns the
        visible top window (the screen capture shows that window too). Never another app."""
        self._front_ok = None
        pid = self.frontmost_target_pid()
        if pid is None:
            return None
        if self.strict_frontmost:
            owner = self._top_window_owner()
            if owner is None or (owner != pid and not (self.target_pid is None and self.is_target_pid(owner))):
                self.last_front["top_window"] = False
                return None
            if owner != pid:
                self.last_front["owner"] = owner
            self._front_ok = (time.monotonic(), owner)
            return owner
        return pid

    def note_front_verified(self, front_pid: Any, owner: Any) -> None:
        """A caller's strict check passed just now: ``front_pid`` is the frontmost target
        (``frontmost_target_pid``) and ``owner`` the owner of the top on-screen layer-0 window
        (:func:`quartz_target_window` walks the same list). Accepted under the same rule as ``_frontmost_pid``;
        anything else clears it."""
        self._front_ok = None
        try:
            front_pid, owner = int(front_pid), int(owner)
        except Exception:
            return
        if not self.strict_frontmost or front_pid <= 0 or owner <= 0:
            return
        if owner != front_pid and not (self.target_pid is None and self.is_target_pid(owner)):
            return
        if self.target_pid is not None and front_pid != self.target_pid:
            return
        self._front_ok = (time.monotonic(), owner)

    def _recent_front_pid(self) -> int | None:
        """The PID a strict check verified at most FRONT_REUSE_S ago (``fast_checks`` only), else None."""
        if not (FRONT_REUSE and self.fast_checks and self.strict_frontmost):
            return None
        got = self._front_ok
        if got is None:
            return None
        t, pid = got
        if not 0.0 <= time.monotonic() - t <= FRONT_REUSE_S:
            return None
        return pid

    def _top_window_owner(self) -> int | None:
        """Owner PID of the top on-screen layer-0 window (see :meth:`_top_window_owned_by`); None if there
        is none. Without the window API the frontmost answer is trusted (returns the front PID)."""
        q = self.quartz
        if getattr(q, "CGWindowListCopyWindowInfo", None) is None:
            return self.last_front.get("pid")
        infos = self._window_infos()
        if not infos:
            return None
        for info in infos:  # Front-to-back order.
            if int(info.get("kCGWindowLayer", 0)) != 0:
                continue
            bounds = info.get("kCGWindowBounds") or {}
            if float(bounds.get("Width", 1)) < 2 or float(bounds.get("Height", 1)) < 2:
                continue
            owner = int(info.get("kCGWindowOwnerPID", -1))
            return owner if owner > 0 else None
        return None

    def _top_window_owned_by(self, pid: int) -> bool:
        """Is the top on-screen window at layer 0 owned by ``pid``?

        Owner PID and layer can be read without Screen Recording permission.
        If the API is missing, we trust NSWorkspace alone.
        """
        q = self.quartz
        copy = getattr(q, "CGWindowListCopyWindowInfo", None)
        if copy is None:
            return True
        options = self._const("kCGWindowListOptionOnScreenOnly") | self._const("kCGWindowListExcludeDesktopElements")
        infos = copy(options, self._const("kCGNullWindowID"))
        if not infos:
            return False
        for info in infos:  # Front-to-back order.
            if int(info.get("kCGWindowLayer", 0)) != 0:
                continue  # Skip menu bar, Dock, floating overlays (including our own HUD).
            bounds = info.get("kCGWindowBounds") or {}
            if float(bounds.get("Width", 1)) < 2 or float(bounds.get("Height", 1)) < 2:
                continue
            return int(info.get("kCGWindowOwnerPID", -1)) == pid
        return False

    def frontmost(self) -> bool:
        """True when the target bundle owns focus (and the top window, if strict)."""
        try:
            return self._frontmost_pid() is not None
        except NativeUnavailableError:
            raise
        except Exception:
            return False

    # -- input -------------------------------------------------------------------------

    def _event_source(self) -> Any:
        if self._source is None:
            q = self.quartz
            # A private source keeps synthetic events out of the HID key state, so
            # emergency_pressed() only reacts to the physical keyboard.
            self._source = q.CGEventSourceCreate(self._const("kCGEventSourceStatePrivate"))
        return self._source

    def _post_key(self, keycode: int, down: bool, pid: int | None) -> None:
        q = self.quartz
        event = q.CGEventCreateKeyboardEvent(self._event_source(), keycode, down)
        if event is None:
            raise NativeError(f"CGEventCreateKeyboardEvent returned nil for key {keycode}")
        if keycode in ARROW_KEYCODES.values() and hasattr(q, "CGEventSetFlags"):
            q.CGEventSetFlags(event, _ARROW_FLAGS)
        if pid is not None:
            q.CGEventPostToPid(pid, event)
        else:
            q.CGEventPost(self._const("kCGHIDEventTap"), event)

    MAX_KEY_HOLD = 0.25   # seconds; longer holds are clamped

    def _release_key_locked(self, keycode: int) -> None:
        dest = self._held.pop(keycode)
        self._post_key(keycode, False, dest)

    def _timed_release(self, keycode: int, token: object) -> None:
        """Key-up for a held tap, unless a newer press of the key or release_all() got there first."""
        with self._lock:
            if self._hold_tokens.get(keycode) is not token or keycode not in self._held:
                return
            self._hold_tokens.pop(keycode, None)
            try:
                self._release_key_locked(keycode)
            except Exception:
                pass

    def tap(self, direction: Direction, hold: float = 0.0) -> bool:
        """Press and release one arrow key in the target app.

        ``hold`` (seconds, default 0) keeps the key down that long before the
        key-up, without blocking: a timer posts the key-up. Games that poll the
        key state once per animation frame (IQOS Flow reads ``key.isDown`` in
        its update loop) never see a key whose down and up arrive between two
        frames, so Snake taps hold the key for a few frames. Any other arrow key
        still held from an earlier tap is released first: the game checks the
        keys in a fixed order, so a held key would mask the new one.

        Returns False (and sends nothing) when the target is not frontmost or
        the emergency stop is active. Raises :class:`NativePermissionError`
        when Accessibility access is missing.
        """
        direction = Direction(direction)
        keycode = ARROW_KEYCODES[direction]
        hold = min(self.MAX_KEY_HOLD, max(0.0, float(hold or 0.0)))
        if not hasattr(self, "_hold_tokens"):
            self._hold_tokens: dict[int, object] = {}
        with self._lock:
            if self.emergency_pressed():
                return False
            if not self._post_access_ok():                     # cached grant on Snake runs
                raise NativePermissionError(_ACCESSIBILITY_HELP)
            pid = self._recent_front_pid()                      # verified <= FRONT_REUSE_S ago
            if pid is not None:
                self.front_reused += 1
            else:
                try:
                    pid = self._frontmost_pid()
                except NativeUnavailableError:
                    raise
                except Exception:
                    return False
            self._front_ok = None                               # one key per verification
            if pid is None:
                return False
            dest = pid if self.post_mode == "pid" else None
            for other in [k for k in self._hold_tokens if k in self._held]:
                self._hold_tokens.pop(other, None)
                try:
                    self._release_key_locked(other)
                except Exception:
                    pass
            try:
                self._post_key(keycode, True, dest)
            except BaseException:
                self._drop_tcc("CGPreflightPostEventAccess")   # ask again on the next key
                raise
            self._held[keycode] = dest
            if hold > 0.0:
                token = object()
                self._hold_tokens[keycode] = token
                timer = threading.Timer(hold, self._timed_release, (keycode, token))
                timer.daemon = True
                timer.start()
                return True
            # If the key-up raises, the key stays in _held so release_all() retries it.
            self._post_key(keycode, False, dest)
            self._held.pop(keycode, None)
            return True

    # -- mouse -------------------------------------------------------------------------

    def _click_window(self, pid: int, px: float, py: float) -> tuple[bool, int | None]:
        """Would a click at the point land in a window owned by ``pid``?

        Returns ``(ok, window_id)``. Walks on-screen windows front to back and
        stops at the first one at a click-blocking layer whose bounds contain
        the point. If the API is missing we trust the frontmost check alone and
        return ``(True, None)``. An empty window list means ``(False, None)``.
        """
        q = self.quartz
        copy = getattr(q, "CGWindowListCopyWindowInfo", None)
        if copy is None:
            return True, None
        options = self._const("kCGWindowListOptionOnScreenOnly") | self._const("kCGWindowListExcludeDesktopElements")
        infos = copy(options, self._const("kCGNullWindowID"))
        if not infos:
            return False, None
        for info in infos:  # Front-to-back order.
            if int(info.get("kCGWindowLayer", 0)) not in _CLICK_BLOCKING_LAYERS:
                continue
            b = info.get("kCGWindowBounds") or {}
            wx, wy = float(b.get("X", 0)), float(b.get("Y", 0))
            ww, wh = float(b.get("Width", 0)), float(b.get("Height", 0))
            if ww < 2 or wh < 2 or not Rect(wx, wy, ww, wh).contains_point(px, py):
                continue
            if int(info.get("kCGWindowOwnerPID", -1)) != pid:
                return False, None
            wid = info.get("kCGWindowNumber")
            return True, (int(wid) if wid is not None else None)
        return False, None  # Point is not over any target window (desktop, gap, other display).

    def _click_guard(self, px: float, py: float, *, expect_pid: int | None = None,
                     check_displays: bool = False) -> tuple[int, int | None] | str:
        """Return ``(pid, window_id)`` if a click may go to (px, py) now, else a reason string."""
        if check_displays:
            try:
                validate_point(px, py, self.displays())
            except NativeUnavailableError:
                raise
            except Exception:
                return "point-off-display"
        try:
            pid = self._frontmost_pid()
        except NativeUnavailableError:
            raise
        except Exception:
            return "focus-error"
        if pid is None:
            return "not-frontmost"
        if expect_pid is not None and pid != expect_pid:
            return "focus-changed"
        try:
            ok, wid = self._click_window(pid, px, py)
        except NativeUnavailableError:
            raise
        except Exception:
            return "window-info-error"
        if not ok:
            return "point-not-in-target-window"
        return pid, wid

    def _mouse_event(self, down: bool, px: float, py: float, window_id: int | None) -> Any:
        q = self.quartz
        kind = self._const("kCGEventLeftMouseDown" if down else "kCGEventLeftMouseUp")
        point = q.CGPointMake(px, py) if hasattr(q, "CGPointMake") else (px, py)
        event = q.CGEventCreateMouseEvent(self._event_source(), kind, point, self._const("kCGMouseButtonLeft"))
        if event is None:
            raise NativeError(f"CGEventCreateMouseEvent returned nil for left mouse {'down' if down else 'up'}")
        setter = getattr(q, "CGEventSetIntegerValueField", None)
        if setter is not None:
            setter(event, self._const("kCGMouseEventClickState"), 1)  # Single click, never a double-click.
            if window_id is not None:
                # Needed for PostToPid routing. The WindowServer recomputes them for HID.
                setter(event, self._const("kCGMouseEventWindowUnderMousePointer"), window_id)
                setter(event, self._const("kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent"), window_id)
        return event

    def _post_event(self, event: Any, pid: int | None) -> None:
        q = self.quartz
        if pid is not None:
            q.CGEventPostToPid(pid, event)
        else:
            q.CGEventPost(self._const("kCGHIDEventTap"), event)

    def _done(self, ok: bool, result: str) -> bool:
        self.last_click_result = result
        return ok

    def click(self, x: float, y: float, *, hold: float = 0.0) -> bool:
        """Left-click once at global logical point ``(x, y)`` in the target app.

        Returns True when both halves went out with every guard passing. It
        returns False, with :attr:`last_click_result` saying why, in two cases:
        a guard failed before the mouse-down (nothing is sent), or focus or the
        hit-test window changed between the down and the up. In that second
        case the up goes only to the original PID and never to another app.

        Raises :class:`InvalidPointError` for malformed coordinates or a point
        off every active display (no events), :class:`NativePermissionError`
        without Accessibility, and :class:`NativeError` if Quartz cannot create
        the events (checked before anything is sent). If posting the mouse-up
        raises, the button stays in :attr:`held_mouse` and :meth:`release_all`
        retries it. ``hold`` (0 to 0.5 s) is a pause between down and up.
        """
        px, py = validate_point(x, y)
        hold = _validate_hold(hold)
        with self._lock:
            if self._held_mouse is not None:
                self._release_mouse()  # Never start a click on top of a stuck button.
            if self.emergency_pressed():
                return self._done(False, "blocked:emergency")
            if not self._accessibility_trusted():
                raise NativePermissionError(_ACCESSIBILITY_HELP)
            validate_point(px, py, self.displays())
            guard = self._click_guard(px, py)
            if isinstance(guard, str):
                return self._done(False, "blocked:" + guard)
            pid, wid = guard
            down = self._mouse_event(True, px, py, wid)
            up = self._mouse_event(False, px, py, wid)  # Built up front: a nil up never strands a down.
            dest = pid if self.click_mode == "pid" else None
            self._post_event(down, dest)
            self._held_mouse = HeldMouse(px, py, pid, self.click_mode, wid)
            if hold:
                time.sleep(hold)
            # Escape between down and up does not cancel the up: the release
            # finishes cleanup and is not new input. Focus loss does change where it goes.
            recheck = self._click_guard(px, py, expect_pid=pid, check_displays=True)
            if isinstance(recheck, str):
                self._post_event(up, pid)  # PostToPid: cannot reach whatever is in front now.
                self._held_mouse = None
                return self._done(False, "aborted:" + recheck)
            self._post_event(up, dest)
            self._held_mouse = None
            return self._done(True, "clicked")

    def _release_mouse(self) -> None:
        """Deliver the pending mouse-up, if any. Never raises.

        The up goes to the original PID. It goes through the HID tap only when
        the down went that way and that process still owns focus and the
        point, so a stray mouse-up can never land in another app.
        """
        held, self._held_mouse = self._held_mouse, None
        if held is None:
            return
        try:
            dest: int | None = held.pid
            if held.mode == "hid":
                try:
                    guard = self._click_guard(held.x, held.y, expect_pid=held.pid, check_displays=True)
                except Exception:
                    guard = "error"
                if not isinstance(guard, str):
                    dest = None
            self._post_event(self._mouse_event(False, held.x, held.y, held.window_id), dest)
        except Exception:
            pass

    @property
    def held_mouse(self) -> HeldMouse | None:
        return self._held_mouse

    def release_all(self) -> None:
        """Release a pending mouse button and every key this object still believes is held. Never raises.

        In ``pid`` mode the key-up goes only to the process that got the
        key-down. In ``hid`` mode it is sent only while the target is still
        frontmost, so nothing leaks to another app. Browsers clear their
        pressed-key state when they lose focus anyway. A pending mouse-up
        follows :meth:`_release_mouse`.
        """
        with self._lock:
            self._release_mouse()
            held, self._held = dict(self._held), {}
            getattr(self, "_hold_tokens", {}).clear()
            if not held:
                return
            front: int | None = None
            if any(dest is None for dest in held.values()):
                try:
                    front = self._frontmost_pid()
                except Exception:
                    front = None
            for keycode, dest in held.items():
                if dest is None and front is None:
                    continue
                try:
                    self._post_key(keycode, False, dest)
                except Exception:
                    pass

    @property
    def held_keys(self) -> frozenset[int]:
        return frozenset(self._held)

    # -- emergency stop ----------------------------------------------------------------

    def emergency_pressed(self) -> bool:
        """True while the physical Escape key is down (latched by default).

        Reads the HID system key state, so it works whichever app has focus.
        Polling can miss a press that is shorter than the polling interval.
        """
        if self._emergency_latched:
            return True
        q = self.quartz
        try:
            pressed = bool(q.CGEventSourceKeyState(self._const("kCGEventSourceStateHIDSystemState"), ESCAPE_KEYCODE))
        except Exception:
            pressed = False
        if pressed and self.latch_emergency:
            self._emergency_latched = True
        return pressed

    def clear_emergency(self) -> None:
        self._emergency_latched = False

    # -- platform interface (additions; the bot loop above does not use them) ------------

    platform_name = "macos"

    def windows(self) -> list[WindowInfo]:
        """On-screen windows front to back (owner, layer and bounds need no Screen Recording grant;
        titles may be empty without it). Read-only."""
        out: list[WindowInfo] = []
        for z, info in enumerate(self._window_infos() or ()):
            b = info.get("kCGWindowBounds") or {}
            rect = Rect(float(b.get("X", 0)), float(b.get("Y", 0)), float(b.get("Width", 0)), float(b.get("Height", 0)))
            pid = int(info.get("kCGWindowOwnerPID", -1))
            wid = info.get("kCGWindowNumber")
            out.append(WindowInfo(
                window_id=int(wid) if wid is not None else 0,
                title=str(info.get("kCGWindowName") or ""),
                owner_pid=pid,
                owner=str(info.get("kCGWindowOwnerName") or ""),
                bounds=rect,
                z=z,
                layer=int(info.get("kCGWindowLayer", 0)),
            ))
        return out

    def find_target_window(self, window_id: Any = None, min_size: tuple[int, int] = (300, 200)) -> Any:
        """``(window_id, rect)`` of the frontmost target window that can hold the board, else None
        (:func:`quartz_target_window`)."""
        return quartz_target_window(self, window_id, min_size)

    def display_scale(self, rect: Any = None) -> float:
        """Backing scale (pixels per point) of the display holding ``rect`` (or the main display): 2.0 on
        Retina. Read-only; 1.0 when it cannot be determined."""
        try:
            q = self.quartz
            displays = self._display_list()
            did = displays[0][0] if displays else None
            if rect is not None:
                r = Rect(*(float(v) for v in rect))
                cx, cy = r.x + r.width / 2, r.y + r.height / 2
                for d, bounds in displays:
                    if bounds.contains_point(cx, cy):
                        did = d
                        break
            if did is None:
                return 1.0
            mode = q.CGDisplayCopyDisplayMode(did)
            pw, w = float(q.CGDisplayModeGetPixelWidth(mode)), float(q.CGDisplayModeGetWidth(mode))
            return pw / w if w > 0 and pw > 0 else 1.0
        except NativeUnavailableError:
            raise
        except Exception:
            return 1.0

    def key_down(self, direction: Direction) -> bool:
        """Press (and hold) one arrow key in the target app; same guards as :meth:`tap`."""
        direction = Direction(direction)
        keycode = ARROW_KEYCODES[direction]
        with self._lock:
            if self.emergency_pressed():
                return False
            if not self._accessibility_trusted():
                raise NativePermissionError(_ACCESSIBILITY_HELP)
            try:
                pid = self._frontmost_pid()
            except NativeUnavailableError:
                raise
            except Exception:
                return False
            if pid is None:
                return False
            dest = pid if self.post_mode == "pid" else None
            self._held[keycode] = dest
            self._post_key(keycode, True, dest)
            return True

    def key_up(self, direction: Direction) -> None:
        """Release an arrow key pressed with :meth:`key_down`, to the process that got the key-down."""
        keycode = ARROW_KEYCODES[Direction(direction)]
        with self._lock:
            if keycode not in self._held:
                return
            dest = self._held[keycode]
            self._post_key(keycode, False, dest)
            self._held.pop(keycode, None)

    # -- lifecycle ---------------------------------------------------------------------

    def close(self) -> None:
        self.release_all()

    def __enter__(self) -> DesktopIO:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------- target window (moved from app.py)

def quartz_target_window(io: Any, window_id: Any = None, min_size: tuple[int, int] = (300, 200)) -> Any:
    """``(window_id, rect)`` of the frontmost target (Chrome) window that holds the board, else None.
    Read-only (no focus/input). ``io`` is a :class:`DesktopIO` (or an object with the same ``quartz``,
    ``appkit``, ``target_bundle`` and optional ``frontmost_target_pid`` / ``is_target_pid`` attributes).

    Walks the on-screen layer-0 windows front to back like the strict frontmost guard; any other app's
    window first means None. Target-owned windows smaller than ``min_size`` (status bubble, omnibox/autofill
    popups, find bar) are skipped. With ``window_id`` (the board's window, ``kCGWindowNumber``) that window
    is returned even when a larger Chrome popup/bubble sits above it; if it is gone the first candidate is
    returned. See ``arena_bot.app.target_window`` for the full rationale."""
    try:
        q,appkit=io.quartz,io.appkit
        front=getattr(io,'frontmost_target_pid',None)
        if callable(front):
            pid=front()                      # direct LaunchServices answer (NSWorkspace can lag seconds)
            if pid is None:
                return None
        else:
            app=appkit.NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is None or app.bundleIdentifier()!=io.target_bundle:
                return None
            pid=int(app.processIdentifier())
        family=getattr(io,'is_target_pid',None)
        if not callable(family):
            family=None
        def is_target(owner):
            if owner==pid:
                return True
            try:
                return family is not None and owner>0 and family(owner) is True
            except Exception:
                return False
        opts=q.kCGWindowListOptionOnScreenOnly|q.kCGWindowListExcludeDesktopElements
        first=None
        top=None
        note=getattr(io,'note_front_verified',None)     # the key's focus check can reuse this one
        for info in q.CGWindowListCopyWindowInfo(opts,q.kCGNullWindowID) or ():
            if int(info.get('kCGWindowLayer',0))!=0:
                continue
            b=info.get('kCGWindowBounds') or {}
            w,h=float(b.get('Width',0)),float(b.get('Height',0))
            if w<2 or h<2:
                continue
            owner=int(info.get('kCGWindowOwnerPID',-1))
            if top is None:
                top=owner
                if callable(note):
                    # the strict frontmost rule of DesktopIO._frontmost_pid: front target + target-owned top window
                    note(pid,owner)
            if not is_target(owner):
                if first is None:
                    return None              # another app's window in front of every Chrome window
                continue
            if w<min_size[0] or h<min_size[1]:
                continue                     # Chrome child bubble/popup above the main window
            wid=info.get('kCGWindowNumber')
            wid=int(wid) if wid is not None else None
            rect=(int(round(float(b.get('X',0)))),int(round(float(b.get('Y',0)))),int(round(w)),int(round(h)))
            if window_id is None or wid==window_id:
                return wid,rect
            if first is None:
                first=(wid,rect)
        return first
    except Exception:
        return None


# --------------------------------------------------------------------------- App Nap (moved from app.py)

def begin_activity(reason='Arena Vision Bot is playing'):
    """Opt the running bot out of macOS App Nap/timer throttling.

    When every bot window is minimised or covered by Chrome, macOS may nap the
    process and stretch the worker's short waits. Returns an opaque token for
    end_activity(), or None where unavailable. Never focuses or changes windows.
    It never triggers a cold PyObjC import (slow, and racy against the worker's
    own AppKit import): it acts only once the native layer has loaded Foundation."""
    Foundation=sys.modules.get('Foundation')
    if sys.platform!='darwin' or Foundation is None:
        return None
    try:
        options=(getattr(Foundation,'NSActivityUserInitiatedAllowingIdleSystemSleep',0x00EFFFFF)
                 |getattr(Foundation,'NSActivityLatencyCritical',0xFF00000000))
        info=Foundation.NSProcessInfo.processInfo()
        return info,info.beginActivityWithOptions_reason_(options,reason)
    except Exception:
        return None

def end_activity(token):
    if token is not None:
        try:
            token[0].endActivity_(token[1])
        except Exception:
            pass


def reduce_motion() -> Any:
    """macOS 'Reduce motion' (Chrome maps it to prefers-reduced-motion), read-only. None = unknown."""
    try:
        from AppKit import NSWorkspace  # type: ignore[import-not-found]
        return bool(NSWorkspace.sharedWorkspace().accessibilityDisplayShouldReduceMotion())
    except Exception:
        return None


class DeadlineCapture:
    """``io.capture`` on a worker thread, waited for with a deadline (used for Snake on macOS).

    A single CGWindowListCreateImage call can block for many seconds (a WindowServer IPC timeout; one live round
    lost 30 s this way), and no key could go out meanwhile. ``capture`` returns the frame, re-raises the capture's
    own exception, or returns None when the frame did not come within ``deadline_s`` (the caller treats that as a
    frozen frame and keeps steering; key taps do not depend on the capture). While the worker is still busy with an
    old call, None comes back at once. A worker stuck for ``restart_s`` is abandoned (its result is dropped when it
    returns) and a fresh one starts, asking the io for the per-display capture API first
    (``prefer_display_capture``). At most ``max_abandoned`` stuck workers are left behind.
    """

    def __init__(self, io: Any, deadline_s: float = 0.25, restart_s: float = 1.0, max_abandoned: int = 4,
                 on_event: Any = None, clock: Any = time.monotonic):
        self.io = io
        self.deadline_s = float(deadline_s)
        self.restart_s = float(restart_s)
        self.max_abandoned = int(max_abandoned)
        self.on_event = on_event
        self.clock = clock
        self.timeouts = 0
        self.restarts = 0
        self.abandoned = 0
        self._lock = threading.Lock()
        self._gen = 0
        self._busy_since: Optional[float] = None
        self._stuck_since: Optional[float] = None     # first missed deadline of the current outage
        self._job: Optional[dict] = None
        self._wake = threading.Condition(self._lock)
        self._start_worker()

    # -- worker ------------------------------------------------------------------
    def _start_worker(self, gen: Optional[int] = None) -> None:
        if gen is None:
            self._gen += 1
            gen = self._gen
        th = threading.Thread(target=self._run, args=(gen,), name=f"capture-{gen}", daemon=True)
        th.start()

    def _run(self, gen: int) -> None:
        set_thread_qos_interactive()        # no-op off macOS / with THREAD_QOS off
        while True:
            with self._lock:
                while self._gen == gen and (self._job is None or self._job.get("taken")):
                    self._wake.wait(0.5)
                if self._gen != gen:
                    return
                job = self._job
                job["taken"] = True
            try:
                job["frame"] = self.io.capture(job["roi"], **job["kw"])
            except BaseException as exc:  # handed to the caller
                job["error"] = exc
            with self._lock:
                if self._gen != gen:
                    return                              # abandoned while stuck: the result is dropped
                job["done"].set()

    @property
    def stuck_s(self) -> float:
        """Seconds since the first missed deadline of the current outage (0 when frames come)."""
        return 0.0 if self._stuck_since is None else max(0.0, self.clock() - self._stuck_since)

    def _event(self, ev: str, **kw: Any) -> None:
        if self.on_event is not None:
            try:
                self.on_event(ev, **kw)
            except Exception:
                pass

    def capture(self, roi: Any, **kw: Any) -> Optional[np.ndarray]:
        now = self.clock()
        with self._lock:
            job = self._job
            if job is not None and not job["done"].is_set():
                # the previous call is still running
                if now - job["t0"] >= self.restart_s and self.abandoned < self.max_abandoned:
                    self.abandoned += 1
                    self.restarts += 1
                    try:
                        self.io.prefer_display_capture = True
                    except Exception:
                        pass
                    self._job = None
                    self._event("capture_restart", stuck_s=round(now - job["t0"], 3), n=self.restarts)
                    self._gen += 1
                    restart = self._gen
                else:
                    return None
            else:
                restart = 0
        if restart:
            self._start_worker(restart)
        done = threading.Event()
        job = {"roi": roi, "kw": kw, "t0": now, "done": done}
        with self._lock:
            self._job = job
            self._wake.notify_all()
        if not done.wait(self.deadline_s):
            self.timeouts += 1
            if self._stuck_since is None:
                self._stuck_since = now
            self._event("capture_timeout", deadline_s=self.deadline_s, n=self.timeouts)
            return None
        with self._lock:
            self._job = None
        if self._stuck_since is not None:
            self._event("capture_back", stuck_s=round(self.clock() - self._stuck_since, 3))
            self._stuck_since = None
        if "error" in job:
            raise job["error"]
        return job["frame"]

    def close(self) -> None:
        with self._lock:
            self._gen += 1
            self._wake.notify_all()
