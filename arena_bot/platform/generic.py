"""Shared guard logic for the Windows and X11 backends.

macOS can post an event to one process (``CGEventPostToPid``). Windows
(``SendInput``) and X11 (XTEST) cannot: injected input always goes to whatever
window has keyboard focus, and a click goes to whatever window is under the
pointer. So these backends re-check the target right before every injection:

* the focused (foreground / ``_NET_ACTIVE_WINDOW``) window must belong to the
  target browser, and with ``strict_frontmost`` the top normal window too;
* a click point must lie in a top-level window owned by that same process;
* the guards run again between mouse-down and mouse-up.

A key tap is sent as one batch (down + up), which ``SendInput`` and the X
server insert into the input stream without interleaving other input.

Coordinates are *desktop units*: on Windows (per-monitor DPI aware) and X11
they are physical pixels, so ``capture(roi)`` returns exactly ``height x width``
pixels. ``capture(roi, native=True)`` additionally resamples the frame to about
:data:`NATIVE_DPR` pixels per CSS pixel of the browser (see
:meth:`GuardedDesktopIO.native_factor`): the vision code was tuned on Retina
captures (2 pixels per CSS pixel), so a 100 %-scaled Windows or X11 desktop gets
its frames upscaled 2x and a 200 % one is left alone. Every consumer maps frame
pixels back to desktop units through the frame/ROI size ratio, so this needs
no change anywhere else.

Subclasses implement the small ``_os_*`` primitives; everything else is here and
is exercised by the unit tests with fake primitives.
"""
from __future__ import annotations

import os
import threading
import time
from typing import Any, Iterable, Optional

import numpy as np

from ..model import Direction
from .base import (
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

__all__ = ["GuardedDesktopIO", "MssGrabber", "NATIVE_DPR", "browser_family"]

#: Pixels per CSS pixel that ``capture(native=True)`` aims for (the Retina density the vision was tuned on).
#: ``ARENA_NATIVE_DPR=0`` turns the resampling off.
NATIVE_DPR = 2.0
_MAX_NATIVE_FACTOR = 3.0
_MIN_TOP_WINDOW = 2          # windows thinner than this (in desktop units) are ignored, as on macOS


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


def browser_family(default: Iterable[str], env: str = "ARENA_BROWSERS") -> frozenset[str]:
    """Lower-case browser identifiers to accept as the game window: ``default`` unless ``$ARENA_BROWSERS``
    (comma separated) overrides it."""
    raw = os.environ.get(env, "")
    names = [n.strip().lower() for n in raw.split(",") if n.strip()]
    return frozenset(names or (n.lower() for n in default))


def _resize(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize of an RGB uint8 image (OpenCV, Pillow as a fallback)."""
    try:
        import cv2
        return np.ascontiguousarray(cv2.resize(img, (width, height), interpolation=cv2.INTER_LINEAR))
    except ImportError:  # pragma: no cover - OpenCV is a declared dependency
        from PIL import Image
        bilinear = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
        return np.asarray(Image.fromarray(img, "RGB").resize((width, height), bilinear), dtype=np.uint8)


class MssGrabber:
    """Screen grabber built on ``mss`` (Windows GDI, X11 XGetImage/XShm). One ``mss`` instance per
    thread (its handles are thread-bound on Windows). Returns contiguous RGB uint8 frames."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _sct(self) -> Any:
        sct = getattr(self._local, "sct", None)
        if sct is None:
            try:
                import mss  # type: ignore[import-not-found]
            except ImportError as exc:
                raise NativeUnavailableError("screen capture needs the 'mss' package (pip install mss)") from exc
            factory = getattr(mss, "MSS", None) or mss.mss
            try:
                sct = factory()
            except Exception as exc:
                raise NativeError(f"screen capture failed to start: {exc}") from exc
            self._local.sct = sct
        return sct

    def grab(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        sct = self._sct()
        try:
            shot = sct.grab({"left": int(x), "top": int(y), "width": int(w), "height": int(h)})
            bgra = np.asarray(shot)
        except Exception as exc:
            raise NativeError(f"screen capture failed: {exc}") from exc
        if bgra.ndim != 3 or bgra.shape[2] < 3:
            raise NativeError(f"screen capture returned an unexpected shape {bgra.shape}")
        try:
            import cv2
            return np.ascontiguousarray(cv2.cvtColor(np.ascontiguousarray(bgra[:, :, :4] if bgra.shape[2] >= 4 else bgra),
                                                     cv2.COLOR_BGRA2RGB if bgra.shape[2] >= 4 else cv2.COLOR_BGR2RGB))
        except ImportError:  # pragma: no cover
            return np.ascontiguousarray(bgra[:, :, 2::-1])

    def close(self) -> None:
        sct = getattr(self._local, "sct", None)
        self._local.sct = None
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass


class GuardedDesktopIO:
    """Common implementation of the desktop I/O interface for backends without per-process input.

    Parameters
    ----------
    target_bundle:
        Main identifier of the target browser (Windows: process image name, X11: ``WM_CLASS`` class,
        lower case). Windows of the whole browser family (:attr:`browsers`) are accepted too, which
        covers installed web apps (PWAs): they run in the browser's own process / window class.
    target_pid:
        Pin one process: only its windows count.
    strict_frontmost:
        Also require the top normal on-screen window to belong to the target.
    latch_emergency:
        Once Escape has been seen, keep refusing input until :meth:`clear_emergency`.
    grabber:
        Object with ``grab(x, y, w, h) -> RGB array`` (default: :class:`MssGrabber`).
    native_dpr:
        Target pixels per CSS pixel for ``capture(native=True)`` (default :data:`NATIVE_DPR`, or
        ``$ARENA_NATIVE_DPR``); 0 disables the resampling.
    """

    platform_name = "generic"
    #: ``capture(native=True)`` target density when neither ``native_dpr`` nor ``$ARENA_NATIVE_DPR`` is given.
    DEFAULT_NATIVE_DPR = NATIVE_DPR
    #: Maze tuning defaults for this backend (see ``profile.maze_platform_flags``; a profile value overrides them).
    MAZE_SMALL_PATCH = False
    MAZE_L45_SAFETY = False
    MAZE_DIRECT_HUNT = False
    DEFAULT_TARGET = "chrome"
    DEFAULT_FAMILY: tuple[str, ...] = ("chrome",)
    INPUT_HELP = "keyboard/mouse input is not available"

    def __init__(
        self,
        target_bundle: str | None = None,
        *,
        target_pid: int | None = None,
        strict_frontmost: bool = True,
        latch_emergency: bool = True,
        grabber: Any = None,
        native_dpr: float | None = None,
        browsers: Iterable[str] | None = None,
    ) -> None:
        if target_bundle is not None and (not isinstance(target_bundle, str) or not target_bundle):
            raise ValueError("target_bundle must be a non-empty string")
        if target_pid is not None and (type(target_pid) is not int or target_pid <= 0):
            raise ValueError("target_pid must be a positive process ID")
        self.target_bundle = (target_bundle or self.DEFAULT_TARGET).lower()
        family = set(browser_family(self.DEFAULT_FAMILY) if browsers is None else (b.lower() for b in browsers))
        family.add(self.target_bundle)
        self.browsers = frozenset(family)
        self.target_pid = target_pid
        self.strict_frontmost = strict_frontmost
        self.latch_emergency = latch_emergency
        self.native_dpr = (_env_float("ARENA_NATIVE_DPR", self.DEFAULT_NATIVE_DPR) if native_dpr is None
                           else float(native_dpr))
        self._grabber = grabber
        self._lock = threading.RLock()
        self._held: set[Direction] = set()
        self._hold_tokens: dict[Direction, object] = {}     # keys held down by tap(hold=...) until their timer
        self._held_mouse: HeldMouse | None = None
        self.last_click_result: str | None = None
        self.last_capture_scale: tuple[float, float] | None = None
        self.last_front: dict[str, Any] = {}
        self._emergency_latched = False
        self._accept_by_pid: dict[int, bool] = {}

    # -- OS primitives (subclasses) ------------------------------------------------------------------

    def _os_displays(self) -> list[Rect]:
        raise NotImplementedError

    def _os_display_scale(self, rect: Rect) -> float:
        return 1.0

    def _os_windows(self) -> list[WindowInfo]:
        """Visible top-level windows, front to back."""
        raise NotImplementedError

    def _os_foreground(self) -> WindowInfo | None:
        """The window that receives keyboard input now, or None."""
        raise NotImplementedError

    def _os_window_at(self, x: float, y: float) -> WindowInfo | None:
        """Top-level window a click at (x, y) would hit. Default: first layer-0 window containing the point."""
        for info in self._os_windows():
            if info.layer != 0 or info.bounds.width < _MIN_TOP_WINDOW or info.bounds.height < _MIN_TOP_WINDOW:
                continue
            if info.bounds.contains_point(x, y):
                return info
        return None

    def _os_is_target(self, info: WindowInfo) -> bool:
        raise NotImplementedError

    def _os_pid_is_target(self, pid: int) -> bool:
        raise NotImplementedError

    def _os_send_keys(self, events: list[tuple[Direction, bool]]) -> None:
        """Inject ``(direction, down)`` key events, in order, as one batch."""
        raise NotImplementedError

    def _os_mouse(self, x: float, y: float, down: bool) -> None:
        """Move the pointer to (x, y) and press or release the left button there."""
        raise NotImplementedError

    def _os_escape_down(self) -> bool:
        raise NotImplementedError

    def _os_activate(self, info: WindowInfo) -> bool:
        raise NotImplementedError

    def _os_input_ok(self) -> bool:
        return True

    def _os_capture_ok(self) -> bool:
        return True

    # -- displays & capture ----------------------------------------------------------------------------

    def displays(self) -> list[Rect]:
        """Bounds of the active displays, in desktop units."""
        return list(self._os_displays())

    def display_scale(self, rect: Any = None) -> float:
        """DPI scale of the display holding ``rect`` (or the first display): 1.0 at 96 DPI / 100 %."""
        try:
            if rect is None:
                screens = self._os_displays()
                if not screens:
                    return 1.0
                r = screens[0]
            else:
                r = Rect(*(float(v) for v in rect))
            scale = float(self._os_display_scale(r))
            return scale if 0.25 <= scale <= 8.0 else 1.0
        except NativeUnavailableError:
            raise
        except Exception:
            return 1.0

    def css_scale(self, rect: Any = None) -> float:
        """Desktop units per CSS pixel of a page shown around ``rect`` (the browser renders at the display's DPI
        scale, at 100 % page zoom). Layout margins measured in CSS pixels are multiplied by this."""
        return self.display_scale(rect)

    def native_factor(self, rect: Any) -> float:
        """Upscale factor for ``capture(native=True)`` frames of ``rect``: about :attr:`native_dpr` frame
        pixels per CSS pixel, given that the browser renders at the display's DPI scale. 1.0 = no resampling."""
        if self.native_dpr <= 0:
            return 1.0
        f = self.native_dpr / max(self.display_scale(rect), 0.25)
        return min(f, _MAX_NATIVE_FACTOR) if f > 1.01 else 1.0

    def _grab(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        if self._grabber is None:
            self._grabber = MssGrabber()
        return self._grabber.grab(x, y, w, h)

    def capture(self, roi: tuple[int, int, int, int], *, native: bool = False) -> np.ndarray:
        """Capture ``roi`` (desktop units) as a contiguous RGB uint8 array.

        ``(height, width, 3)`` by default; with ``native=True`` the frame is resampled by
        :meth:`native_factor`. Raises :class:`InvalidROIError`, :class:`NativePermissionError`
        or :class:`NativeError` (its message contains "capture")."""
        x, y, w, h = validate_roi(roi, self.displays())
        if not self._os_capture_ok():
            raise NativePermissionError("screen capture is not available in this session")
        pixels = np.asarray(self._grab(x, y, w, h))
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.size == 0:
            raise NativeError(f"screen capture returned {pixels.dtype} {pixels.shape}, expected HxWx3 uint8")
        if pixels.shape[:2] != (h, w):
            pixels = _normalize_to_points(np.ascontiguousarray(pixels), w, h)
        if native:
            f = self.native_factor((x, y, w, h))
            if f > 1.0:
                pixels = _resize(pixels, int(round(w * f)), int(round(h * f)))
        ph, pw = pixels.shape[:2]
        self.last_capture_scale = (pw / w, ph / h)
        return np.ascontiguousarray(pixels)

    # -- windows & focus ---------------------------------------------------------------------------------

    def windows(self) -> list[WindowInfo]:
        """Visible top-level windows, front to back. Read-only."""
        return list(self._os_windows())

    def is_target_pid(self, pid: Any) -> bool:
        """Does process ``pid`` belong to the target browser family? Cached per PID."""
        try:
            pid = int(pid)
        except Exception:
            return False
        if pid <= 0:
            return False
        if self.target_pid is not None:
            return pid == self.target_pid
        if pid not in self._accept_by_pid:
            try:
                ok = bool(self._os_pid_is_target(pid))
            except Exception:
                ok = False
            if len(self._accept_by_pid) > 64:
                self._accept_by_pid.clear()
            self._accept_by_pid[pid] = ok
        return self._accept_by_pid[pid]

    def _window_is_target(self, info: WindowInfo | None) -> bool:
        if info is None or info.owner_pid <= 0:
            return False
        if self.target_pid is not None and info.owner_pid != self.target_pid:
            return False
        try:
            return bool(self._os_is_target(info))
        except Exception:
            return False

    def frontmost_target_pid(self) -> int | None:
        """PID of the focused window's process if it is the target, else None (no top-window check)."""
        fg = self._os_foreground()
        ok = self._window_is_target(fg)
        pid = fg.owner_pid if fg is not None and ok else None
        self.last_front = {"fg": None if fg is None else fg.window_id,
                           "direct": None if fg is None else fg.owner_pid, "pid": pid}
        return pid

    def _top_window(self) -> WindowInfo | None:
        for info in self._os_windows():
            if info.layer != 0:
                continue
            if info.bounds.width < _MIN_TOP_WINDOW or info.bounds.height < _MIN_TOP_WINDOW:
                continue
            return info
        return None

    def _frontmost_pid(self) -> int | None:
        """PID that input goes to: the focused window's process if it is the target, else None. With
        ``strict_frontmost`` the top normal window must be a target window too."""
        pid = self.frontmost_target_pid()
        if pid is None:
            return None
        if self.strict_frontmost:
            top = self._top_window()
            if top is None or (top.owner_pid != pid and not self._window_is_target(top)):
                self.last_front["top_window"] = False
                return None
        return pid

    def frontmost(self) -> bool:
        """True when a target window has keyboard focus (and is the top window, if strict)."""
        try:
            return self._frontmost_pid() is not None
        except NativeUnavailableError:
            raise
        except Exception:
            return False

    def find_target_window(self, window_id: Any = None, min_size: tuple[int, int] = (300, 200)) -> Any:
        """``(window_id, rect)`` of the frontmost target window that can hold the board, else None.

        Same walk as the macOS version: layer-0 windows front to back; another app's window before any
        target window means None; target windows smaller than ``min_size`` (popups, bubbles) are skipped;
        ``window_id`` is followed when it is still there, otherwise the first candidate is returned."""
        try:
            if self.frontmost_target_pid() is None:
                return None
            first = None
            for info in self._os_windows():
                if info.layer != 0:
                    continue
                w, h = info.bounds.width, info.bounds.height
                if w < _MIN_TOP_WINDOW or h < _MIN_TOP_WINDOW:
                    continue
                if not self._window_is_target(info):
                    if first is None:
                        return None
                    continue
                if w < min_size[0] or h < min_size[1]:
                    continue
                b = info.bounds
                rect = (int(round(b.x)), int(round(b.y)), int(round(w)), int(round(h)))
                if window_id is None or info.window_id == window_id:
                    return info.window_id, rect
                if first is None:
                    first = (info.window_id, rect)
            return first
        except Exception:
            return None

    def focus_target(self, min_size: tuple[int, int] = (300, 200)) -> bool:
        """Bring the top target window forward after the user starts a run (nothing if one is in front).
        Never changes tabs or clicks anything."""
        try:
            if self.frontmost_target_pid() is not None:
                return True
        except NativeUnavailableError:
            raise
        except Exception:
            pass
        best = None
        for info in self._os_windows():
            if info.layer != 0 or not self._window_is_target(info):
                continue
            if info.bounds.width >= min_size[0] and info.bounds.height >= min_size[1]:
                best = info
                break
            if best is None:
                best = info
        if best is None:
            return False
        try:
            return bool(self._os_activate(best))
        except NativeUnavailableError:
            raise
        except Exception:
            return False

    # -- keys -----------------------------------------------------------------------------------------------

    def _require_input(self) -> None:
        if not self._os_input_ok():
            raise NativePermissionError(self.INPUT_HELP)

    MAX_KEY_HOLD = 0.25   # seconds; longer holds are clamped

    def _timed_release(self, direction: Direction, token: object) -> None:
        """Key-up for a held tap, unless a newer press of the key or release_all() got there first. The
        key-up is sent even if the target lost focus meanwhile: an injected key left down would stay down
        system-wide (and auto-repeat on X11)."""
        with self._lock:
            if self._hold_tokens.get(direction) is not token or direction not in self._held:
                return
            self._hold_tokens.pop(direction, None)
            try:
                self._os_send_keys([(direction, False)])
                self._held.discard(direction)
            except Exception:
                pass

    def tap(self, direction: Direction, hold: float = 0.0) -> bool:
        """Press and release one arrow key in the focused target window (one batch). False (nothing sent)
        when the target is not in front or the emergency stop is active.

        ``hold`` (seconds, default 0) keeps the key down that long, without blocking: a timer sends the
        key-up. Games that poll the key state once per animation frame never see a key whose down and up
        arrive between two frames. Any arrow key still held from an earlier hold is released first, in
        the same batch, so a held key can never mask the new one."""
        direction = Direction(direction)
        hold = min(self.MAX_KEY_HOLD, max(0.0, float(hold or 0.0)))
        with self._lock:
            if self.emergency_pressed():
                return False
            self._require_input()
            try:
                pid = self._frontmost_pid()
            except NativeUnavailableError:
                raise
            except Exception:
                return False
            if pid is None:
                return False
            batch = []
            for other in sorted((d for d in self._hold_tokens if d in self._held), key=lambda d: d.value):
                self._hold_tokens.pop(other, None)
                batch.append((other, False))
            self._hold_tokens.clear()
            self._held.add(direction)
            if hold > 0.0:
                self._os_send_keys(batch + [(direction, True)])
                for other, _down in batch:
                    if other is not direction:
                        self._held.discard(other)
                token = object()
                self._hold_tokens[direction] = token
                timer = threading.Timer(hold, self._timed_release, (direction, token))
                timer.daemon = True
                timer.start()
                return True
            # If the batch raises, the key stays in _held so release_all() sends its key-up.
            self._os_send_keys(batch + [(direction, True), (direction, False)])
            for other, _down in batch:
                self._held.discard(other)
            self._held.discard(direction)
            return True

    def key_down(self, direction: Direction) -> bool:
        direction = Direction(direction)
        with self._lock:
            if self.emergency_pressed():
                return False
            self._require_input()
            try:
                pid = self._frontmost_pid()
            except NativeUnavailableError:
                raise
            except Exception:
                return False
            if pid is None:
                return False
            self._held.add(direction)
            self._os_send_keys([(direction, True)])
            return True

    def key_up(self, direction: Direction) -> None:
        direction = Direction(direction)
        with self._lock:
            if direction not in self._held:
                return
            self._os_send_keys([(direction, False)])
            self._held.discard(direction)

    @property
    def held_keys(self) -> frozenset[Direction]:
        return frozenset(self._held)

    # -- mouse ----------------------------------------------------------------------------------------------

    def _click_guard(self, px: float, py: float, *, expect_pid: int | None = None,
                     check_displays: bool = False) -> tuple[int, int | None] | str:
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
            hit = self._os_window_at(px, py)
        except NativeUnavailableError:
            raise
        except Exception:
            return "window-info-error"
        if hit is None or hit.owner_pid != pid:
            return "point-not-in-target-window"
        return pid, hit.window_id

    def _done(self, ok: bool, result: str) -> bool:
        self.last_click_result = result
        return ok

    def click(self, x: float, y: float, *, hold: float = 0.0) -> bool:
        """Left-click once at desktop point ``(x, y)`` in the target window.

        Guards run before the mouse-down and again before the mouse-up. The OS has no per-process
        channel, so the mouse-up is always sent (a lone button release is not a click, and leaving the
        button pressed would be worse); when the re-check failed the result is ``aborted:<why>``."""
        px, py = validate_point(x, y)
        hold = _validate_hold(hold)
        with self._lock:
            if self._held_mouse is not None:
                self._release_mouse()
            if self.emergency_pressed():
                return self._done(False, "blocked:emergency")
            self._require_input()
            validate_point(px, py, self.displays())
            guard = self._click_guard(px, py)
            if isinstance(guard, str):
                return self._done(False, "blocked:" + guard)
            pid, wid = guard
            self._os_mouse(px, py, True)
            self._held_mouse = HeldMouse(px, py, pid, "os", wid)
            if hold:
                time.sleep(hold)
            recheck = self._click_guard(px, py, expect_pid=pid, check_displays=True)
            self._os_mouse(px, py, False)
            self._held_mouse = None
            if isinstance(recheck, str):
                return self._done(False, "aborted:" + recheck)
            return self._done(True, "clicked")

    def _release_mouse(self) -> None:
        held, self._held_mouse = self._held_mouse, None
        if held is None:
            return
        try:
            self._os_mouse(held.x, held.y, False)
        except Exception:
            pass

    @property
    def held_mouse(self) -> HeldMouse | None:
        return self._held_mouse

    def release_all(self) -> None:
        """Release a pending mouse button, then every held key while the target is still in front (so no
        key-up reaches another app). Never raises."""
        with self._lock:
            self._release_mouse()
            held, self._held = set(self._held), set()
            timed, self._hold_tokens = set(self._hold_tokens), {}
            if not held:
                return
            for direction in sorted(held & timed, key=lambda d: d.value):
                # a timed hold's key-up is always sent (see _timed_release)
                held.discard(direction)
                try:
                    self._os_send_keys([(direction, False)])
                except Exception:
                    pass
            if not held:
                return
            try:
                front: Optional[int] = self._frontmost_pid()
            except Exception:
                front = None
            if front is None:
                return
            for direction in sorted(held, key=lambda d: d.value):
                try:
                    self._os_send_keys([(direction, False)])
                except Exception:
                    pass

    # -- emergency stop & permissions ----------------------------------------------------------------------

    def emergency_pressed(self) -> bool:
        """True while the physical Escape key is down (latched by default)."""
        if self._emergency_latched:
            return True
        try:
            pressed = bool(self._os_escape_down())
        except Exception:
            pressed = False
        if pressed and self.latch_emergency:
            self._emergency_latched = True
        return pressed

    def clear_emergency(self) -> None:
        self._emergency_latched = False

    def permissions(self) -> dict[str, bool]:
        try:
            return {"capture": bool(self._os_capture_ok()), "accessibility": bool(self._os_input_ok()),
                    "input_monitoring": True}
        except Exception:
            return {"capture": False, "accessibility": False, "input_monitoring": False}

    def request_permissions(self) -> dict[str, bool]:
        return self.permissions()

    # -- lifecycle -------------------------------------------------------------------------------------------

    def close(self) -> None:
        self.release_all()
        grabber = self._grabber
        if grabber is not None and hasattr(grabber, "close"):
            try:
                grabber.close()
            except Exception:
                pass

    def __enter__(self) -> "GuardedDesktopIO":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
