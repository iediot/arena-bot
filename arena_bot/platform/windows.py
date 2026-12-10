"""Windows backend: GDI capture (``mss``), Win32 window enumeration and ``SendInput`` keys/clicks.

Everything goes through :class:`Win32Api`, a thin ``ctypes`` wrapper around
user32 / kernel32 / shcore / dwmapi / advapi32 / winmm. Its methods take and
return plain Python values, so the unit tests replace it with a fake and run
on any OS. This module imports on every OS; only constructing the real
:class:`Win32Api` needs Windows.

Coordinates: the process is made per-monitor DPI aware (v2, which Qt 6 also
selects), so window rectangles, monitor bounds, ``mss`` captures and
``SetCursorPos`` all use physical pixels. The DPI scale of each monitor
(``GetDpiForMonitor``) is used only to resample ``capture(native=True)``
frames (see :mod:`arena_bot.platform.generic`).

Target windows: top-level windows of class ``Chrome_WidgetWin_*`` owned by
``chrome.exe`` or ``msedge.exe`` (``$ARENA_BROWSERS`` overrides the list).
Installed web apps (PWAs) are windows of the same browser process and class,
so they are recognised the same way.

Input: arrow keys are sent as extended scan codes (``KEYEVENTF_SCANCODE |
KEYEVENTF_EXTENDEDKEY``), the way a physical keyboard reports them; a tap is
one ``SendInput`` call with the key-down and key-up. Windows blocks injected
input into a process with a higher integrity level (an elevated browser) without
reporting an error, so :meth:`WindowsDesktopIO.permissions` compares the
integrity levels and reports ``accessibility: False`` in that case.
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from typing import Any, Optional

from ..model import Direction
from .base import NativeError, NativeUnavailableError, Rect, WindowInfo
from .generic import GuardedDesktopIO

__all__ = [
    "ARROW_SCANCODES",
    "INPUT",
    "Win32Api",
    "WindowsDesktopIO",
    "begin_activity",
    "end_activity",
    "ensure_dpi_awareness",
    "reduce_motion",
]

# Fixed-width Win32 types (ctypes.wintypes uses C ``long``, which is 64-bit on macOS/Linux; these
# definitions give the Windows x64 layout on every OS, so the structure tests are meaningful anywhere).
BOOL = ctypes.c_int32
WORD = ctypes.c_uint16
DWORD = ctypes.c_uint32
LONG = ctypes.c_int32
UINT = ctypes.c_uint32
ULONG_PTR = ctypes.c_size_t
HANDLE = ctypes.c_void_p
HWND = ctypes.c_void_p


class RECT(ctypes.Structure):
    _fields_ = [("left", LONG), ("top", LONG), ("right", LONG), ("bottom", LONG)]


class POINT(ctypes.Structure):
    _fields_ = [("x", LONG), ("y", LONG)]


class MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", DWORD), ("rcMonitor", RECT), ("rcWork", RECT), ("dwFlags", DWORD)]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", WORD), ("wScan", WORD), ("dwFlags", DWORD), ("time", DWORD), ("dwExtraInfo", ULONG_PTR)]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", LONG), ("dy", LONG), ("mouseData", DWORD), ("dwFlags", DWORD), ("time", DWORD),
                ("dwExtraInfo", ULONG_PTR)]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", DWORD), ("wParamL", WORD), ("wParamH", WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [("type", DWORD), ("u", _INPUTUNION)]


class PROCESS_POWER_THROTTLING_STATE(ctypes.Structure):
    _fields_ = [("Version", UINT), ("ControlMask", UINT), ("StateMask", UINT)]


INPUT_MOUSE, INPUT_KEYBOARD = 0, 1
KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_SCANCODE = 0x0001, 0x0002, 0x0008
MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004
VK_ESCAPE = 0x1B

#: Set-1 scan codes of the arrow keys (sent with the E0 "extended" prefix) and their virtual-key codes.
ARROW_SCANCODES: dict[Direction, int] = {
    Direction.UP: 0x48,
    Direction.DOWN: 0x50,
    Direction.LEFT: 0x4B,
    Direction.RIGHT: 0x4D,
}
ARROW_VK: dict[Direction, int] = {
    Direction.LEFT: 0x25,
    Direction.UP: 0x26,
    Direction.RIGHT: 0x27,
    Direction.DOWN: 0x28,
}

GWL_EXSTYLE = -20
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
GA_ROOT = 2
SW_RESTORE = 9
MONITOR_DEFAULTTONEAREST = 2
MDT_EFFECTIVE_DPI = 0
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
TOKEN_QUERY = 0x0008
TOKEN_INTEGRITY_LEVEL = 25
SPI_GETCLIENTAREAANIMATION = 0x1042
ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
PROCESS_POWER_THROTTLING_CURRENT_VERSION = 1
PROCESS_POWER_THROTTLING_EXECUTION_SPEED = 0x1
PROCESS_INFORMATION_POWER_THROTTLING = 4
DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4

# Desktop/shell windows that are never "the window in front".
_SHELL_CLASSES = frozenset({"Progman", "WorkerW"})

# Window "layers" (same meaning as on macOS: only 0 counts for the frontmost/top-window checks).
LAYER_NORMAL, LAYER_TOPMOST, LAYER_TOOL, LAYER_OVERLAY = 0, 3, 19, 25


def window_layer(exstyle: int) -> int:
    """Layer of a top-level window from its extended style: click-through overlays, tool windows and
    always-on-top windows are not "the window in front"."""
    if exstyle & WS_EX_TRANSPARENT or (exstyle & WS_EX_NOACTIVATE and exstyle & WS_EX_TOOLWINDOW):
        return LAYER_OVERLAY
    if exstyle & WS_EX_TOOLWINDOW:
        return LAYER_TOOL
    if exstyle & WS_EX_TOPMOST:
        return LAYER_TOPMOST
    return LAYER_NORMAL


def key_inputs(events: list[tuple[Direction, bool]]) -> Any:
    """``INPUT`` array for ``(direction, down)`` arrow-key events (extended scan codes)."""
    arr = (INPUT * len(events))()
    for item, (direction, down) in zip(arr, events):
        direction = Direction(direction)
        item.type = INPUT_KEYBOARD
        item.ki.wVk = ARROW_VK[direction]
        item.ki.wScan = ARROW_SCANCODES[direction]
        item.ki.dwFlags = KEYEVENTF_SCANCODE | KEYEVENTF_EXTENDEDKEY | (0 if down else KEYEVENTF_KEYUP)
        item.ki.time = 0
        item.ki.dwExtraInfo = 0
    return arr


def mouse_input(down: bool) -> Any:
    arr = (INPUT * 1)()
    arr[0].type = INPUT_MOUSE
    arr[0].mi.dwFlags = MOUSEEVENTF_LEFTDOWN if down else MOUSEEVENTF_LEFTUP
    return arr


_DPI_DONE = False


def ensure_dpi_awareness(api: Any = None) -> bool:
    """Make the process per-monitor DPI aware (v2, then v1, then system aware). Safe to call repeatedly;
    a failure because Qt already chose the same mode is fine."""
    global _DPI_DONE
    if _DPI_DONE and api is None:
        return True
    if api is None:
        if sys.platform != "win32":
            return False
        api = Win32Api()
    ok = bool(api.set_dpi_awareness())
    _DPI_DONE = True
    return ok


class Win32Api:
    """``ctypes`` bindings used by :class:`WindowsDesktopIO` (Windows only)."""

    def __init__(self) -> None:
        if sys.platform != "win32":
            raise NativeUnavailableError(f"the Windows backend needs Windows; running on {sys.platform!r}")
        W = ctypes.WinDLL  # type: ignore[attr-defined]
        self.user32 = W("user32", use_last_error=True)
        self.kernel32 = W("kernel32", use_last_error=True)
        self.advapi32 = W("advapi32", use_last_error=True)
        try:
            self.shcore = W("shcore", use_last_error=True)
        except OSError:            # Windows 7/8.0
            self.shcore = None
        try:
            self.dwmapi = W("dwmapi", use_last_error=True)
        except OSError:
            self.dwmapi = None
        try:
            self.winmm = W("winmm", use_last_error=True)
        except OSError:
            self.winmm = None
        self._names: dict[int, str] = {}
        self._integrity: dict[int, Optional[int]] = {}
        self._lock = threading.Lock()
        self._bind()

    def _bind(self) -> None:
        u, k, a = self.user32, self.kernel32, self.advapi32
        F = ctypes.WINFUNCTYPE  # type: ignore[attr-defined]
        self.WNDENUMPROC = F(BOOL, HWND, ctypes.c_ssize_t)
        self.MONITORENUMPROC = F(BOOL, HANDLE, HANDLE, ctypes.POINTER(RECT), ctypes.c_ssize_t)
        sig = [
            (u.EnumWindows, [self.WNDENUMPROC, ctypes.c_ssize_t], BOOL),
            (u.IsWindowVisible, [HWND], BOOL),
            (u.IsIconic, [HWND], BOOL),
            (u.GetWindowLongW, [HWND, ctypes.c_int], LONG),
            (u.GetClassNameW, [HWND, ctypes.c_wchar_p, ctypes.c_int], ctypes.c_int),
            (u.GetWindowTextLengthW, [HWND], ctypes.c_int),
            (u.GetWindowTextW, [HWND, ctypes.c_wchar_p, ctypes.c_int], ctypes.c_int),
            (u.GetWindowThreadProcessId, [HWND, ctypes.POINTER(DWORD)], DWORD),
            (u.GetWindowRect, [HWND, ctypes.POINTER(RECT)], BOOL),
            (u.GetForegroundWindow, [], HWND),
            (u.WindowFromPoint, [POINT], HWND),
            (u.GetAncestor, [HWND, UINT], HWND),
            (u.SendInput, [UINT, ctypes.POINTER(INPUT), ctypes.c_int], UINT),
            (u.SetCursorPos, [ctypes.c_int, ctypes.c_int], BOOL),
            (u.GetAsyncKeyState, [ctypes.c_int], ctypes.c_short),
            (u.SetForegroundWindow, [HWND], BOOL),
            (u.ShowWindow, [HWND, ctypes.c_int], BOOL),
            (u.EnumDisplayMonitors, [HANDLE, ctypes.POINTER(RECT), self.MONITORENUMPROC, ctypes.c_ssize_t], BOOL),
            (u.GetMonitorInfoW, [HANDLE, ctypes.POINTER(MONITORINFO)], BOOL),
            (u.MonitorFromRect, [ctypes.POINTER(RECT), DWORD], HANDLE),
            (u.SystemParametersInfoW, [UINT, UINT, ctypes.c_void_p, UINT], BOOL),
            (k.OpenProcess, [DWORD, BOOL, DWORD], HANDLE),
            (k.CloseHandle, [HANDLE], BOOL),
            (k.QueryFullProcessImageNameW, [HANDLE, DWORD, ctypes.c_wchar_p, ctypes.POINTER(DWORD)], BOOL),
            (k.GetCurrentProcess, [], HANDLE),
            (k.GetCurrentProcessId, [], DWORD),
            (k.SetThreadExecutionState, [DWORD], DWORD),
            (a.OpenProcessToken, [HANDLE, DWORD, ctypes.POINTER(HANDLE)], BOOL),
            (a.GetTokenInformation, [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD, ctypes.POINTER(DWORD)], BOOL),
            (a.GetSidSubAuthorityCount, [ctypes.c_void_p], ctypes.POINTER(ctypes.c_ubyte)),
            (a.GetSidSubAuthority, [ctypes.c_void_p, DWORD], ctypes.POINTER(DWORD)),
        ]
        for fn, args, res in sig:
            fn.argtypes, fn.restype = args, res
        if self.dwmapi is not None:
            self.dwmapi.DwmGetWindowAttribute.argtypes = [HWND, DWORD, ctypes.c_void_p, DWORD]
            self.dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long
        if self.shcore is not None:
            self.shcore.GetDpiForMonitor.argtypes = [HANDLE, ctypes.c_int, ctypes.POINTER(UINT), ctypes.POINTER(UINT)]
            self.shcore.GetDpiForMonitor.restype = ctypes.c_long

    # -- DPI -------------------------------------------------------------------------------------------
    def set_dpi_awareness(self) -> bool:
        fn = getattr(self.user32, "SetProcessDpiAwarenessContext", None)
        if fn is not None:
            fn.argtypes, fn.restype = [HANDLE], BOOL
            if fn(HANDLE(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)):
                return True
            if ctypes.get_last_error() == 5:      # ERROR_ACCESS_DENIED: already set (by Qt)
                return True
        if self.shcore is not None:
            try:
                hr = self.shcore.SetProcessDpiAwareness(2)
                if hr in (0, -2147024891):        # S_OK, E_ACCESSDENIED (already set)
                    return True
            except Exception:
                pass
        try:
            return bool(self.user32.SetProcessDPIAware())
        except Exception:
            return False

    def monitors(self) -> list[tuple[int, int, int, int]]:
        out: list[tuple[int, int, int, int]] = []

        def cb(hmon: Any, _hdc: Any, _rect: Any, _data: Any) -> int:
            info = MONITORINFO()
            info.cbSize = ctypes.sizeof(MONITORINFO)
            if self.user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
                r = info.rcMonitor
                out.append((r.left, r.top, r.right - r.left, r.bottom - r.top))
            return 1

        self.user32.EnumDisplayMonitors(None, None, self.MONITORENUMPROC(cb), 0)
        return out

    def monitor_dpi_scale(self, x: int, y: int, w: int, h: int) -> float:
        if self.shcore is None:
            return 1.0
        r = RECT(int(x), int(y), int(x + w), int(y + h))
        hmon = self.user32.MonitorFromRect(ctypes.byref(r), MONITOR_DEFAULTTONEAREST)
        dx, dy = UINT(0), UINT(0)
        if not hmon or self.shcore.GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, ctypes.byref(dx), ctypes.byref(dy)) != 0:
            return 1.0
        return dx.value / 96.0 if dx.value else 1.0

    # -- windows ---------------------------------------------------------------------------------------
    def top_level_windows(self) -> list[int]:
        """Top-level window handles in z-order, topmost first."""
        handles: list[int] = []

        def cb(hwnd: Any, _data: Any) -> int:
            if hwnd:
                handles.append(int(hwnd))
            return 1

        self.user32.EnumWindows(self.WNDENUMPROC(cb), 0)
        return handles

    def is_visible(self, hwnd: int) -> bool:
        return bool(self.user32.IsWindowVisible(hwnd))

    def is_minimized(self, hwnd: int) -> bool:
        return bool(self.user32.IsIconic(hwnd))

    def is_cloaked(self, hwnd: int) -> bool:
        if self.dwmapi is None:
            return False
        value = DWORD(0)
        hr = self.dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_CLOAKED, ctypes.byref(value), ctypes.sizeof(value))
        return hr == 0 and value.value != 0

    def exstyle(self, hwnd: int) -> int:
        return int(self.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)) & 0xFFFFFFFF

    def class_name(self, hwnd: int) -> str:
        buf = ctypes.create_unicode_buffer(256)
        n = self.user32.GetClassNameW(hwnd, buf, 256)
        return buf.value[:n] if n > 0 else ""

    def title(self, hwnd: int) -> str:
        n = self.user32.GetWindowTextLengthW(hwnd)
        if n <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(n + 1)
        self.user32.GetWindowTextW(hwnd, buf, n + 1)
        return buf.value

    def window_pid(self, hwnd: int) -> int:
        pid = DWORD(0)
        self.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        return int(pid.value)

    def window_rect(self, hwnd: int) -> tuple[int, int, int, int]:
        """Visible bounds (DWM extended frame, without the invisible resize borders), else GetWindowRect."""
        r = RECT()
        ok = False
        if self.dwmapi is not None:
            ok = self.dwmapi.DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(r),
                                                   ctypes.sizeof(r)) == 0
        if not ok and not self.user32.GetWindowRect(hwnd, ctypes.byref(r)):
            return (0, 0, 0, 0)
        return (r.left, r.top, r.right - r.left, r.bottom - r.top)

    def foreground(self) -> int:
        return int(self.user32.GetForegroundWindow() or 0)

    def root_window_at(self, x: float, y: float) -> int:
        h = self.user32.WindowFromPoint(POINT(int(round(x)), int(round(y))))
        if not h:
            return 0
        return int(self.user32.GetAncestor(h, GA_ROOT) or h)

    def process_name(self, pid: int) -> str:
        """Lower-case image file name of ``pid`` ("chrome.exe"), "" when unknown. Cached."""
        with self._lock:
            if pid in self._names:
                return self._names[pid]
        name = ""
        h = self.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if h:
            try:
                buf = ctypes.create_unicode_buffer(1024)
                size = DWORD(1024)
                if self.kernel32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                    name = os.path.basename(buf.value).lower()
            finally:
                self.kernel32.CloseHandle(h)
        with self._lock:
            if len(self._names) > 256:
                self._names.clear()
            self._names[pid] = name
        return name

    def integrity_level(self, pid: int | None = None) -> Optional[int]:
        """Mandatory integrity RID of ``pid`` (None = this process): 0x2000 medium, 0x3000 high. None if
        it cannot be read. Cached per PID."""
        key = -1 if pid is None else int(pid)
        with self._lock:
            if key in self._integrity:
                return self._integrity[key]
        level: Optional[int] = None
        own = pid is None
        proc = self.kernel32.GetCurrentProcess() if own else self.kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if proc:
            token = HANDLE()
            try:
                if self.advapi32.OpenProcessToken(proc, TOKEN_QUERY, ctypes.byref(token)):
                    try:
                        size = DWORD(0)
                        self.advapi32.GetTokenInformation(token, TOKEN_INTEGRITY_LEVEL, None, 0, ctypes.byref(size))
                        if size.value:
                            buf = ctypes.create_string_buffer(size.value)
                            if self.advapi32.GetTokenInformation(token, TOKEN_INTEGRITY_LEVEL, buf, size,
                                                                 ctypes.byref(size)):
                                sid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
                                count = self.advapi32.GetSidSubAuthorityCount(sid)[0]
                                if count:
                                    level = int(self.advapi32.GetSidSubAuthority(sid, count - 1)[0])
                    finally:
                        self.kernel32.CloseHandle(token)
            finally:
                if not own:
                    self.kernel32.CloseHandle(proc)
        with self._lock:
            if len(self._integrity) > 64:
                self._integrity.clear()
            self._integrity[key] = level
        return level

    # -- input -----------------------------------------------------------------------------------------
    def send_input(self, inputs: Any) -> int:
        n = len(inputs)
        sent = int(self.user32.SendInput(n, inputs, ctypes.sizeof(INPUT)))
        if sent != n:
            raise NativeError(f"SendInput inserted {sent} of {n} input events (error {ctypes.get_last_error()}); "
                              "the desktop may be locked or a secure screen is shown")
        return sent

    def set_cursor(self, x: float, y: float) -> None:
        if not self.user32.SetCursorPos(int(round(x)), int(round(y))):
            raise NativeError(f"SetCursorPos failed (error {ctypes.get_last_error()})")

    def key_down_now(self, vk: int) -> bool:
        return bool(self.user32.GetAsyncKeyState(vk) & 0x8000)

    def activate(self, hwnd: int) -> bool:
        if self.user32.IsIconic(hwnd):
            self.user32.ShowWindow(hwnd, SW_RESTORE)
        return bool(self.user32.SetForegroundWindow(hwnd))

    def client_area_animation(self) -> Optional[bool]:
        value = BOOL(0)
        if not self.user32.SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, ctypes.byref(value), 0):
            return None
        return bool(value.value)

    def current_pid(self) -> int:
        return int(self.kernel32.GetCurrentProcessId())


class WindowsDesktopIO(GuardedDesktopIO):
    """Windows implementation of the desktop I/O interface (see :class:`GuardedDesktopIO`).

    ``api`` may be injected (tests); otherwise :class:`Win32Api` is created on first use, which raises
    :class:`NativeUnavailableError` off Windows."""

    platform_name = "windows"
    # 1.5 frame pixels per CSS pixel instead of the Retina 2.0: on a 100 % desktop the 2x upscaled Maze frames
    # (~2.3 MP) held the loop at ~110 ms per frame. Live A/B on Windows (6 vs 9 games): 1.5x gave 83 ms frames,
    # 31 % instead of 39 % of frames waiting for a turn to show (blue flames eaten per edible window 1.16 vs 0.68,
    # together with the v14 hunt target lead),
    # with the board still recognised (cell pitch ~41 px, inside the 25-50 px the recognisers are tested on).
    # ``$ARENA_NATIVE_DPR`` still overrides it (2 = the previous behaviour).
    DEFAULT_NATIVE_DPR = 1.5
    # Maze on Windows: play around a small obscured patch (live: ~1 frame veto per 1-2 min with no key for up to
    # 5 s), run the L4/L5 safety levers until the key latency is measured (live ~0.4 s key-to-screen), and hunt
    # blue flames directly (live: 1.16 instead of 0.68 flames eaten per edible window, with the faster capture).
    MAZE_SMALL_PATCH = True
    MAZE_L45_SAFETY = True
    MAZE_DIRECT_HUNT = True
    DEFAULT_TARGET = "chrome.exe"
    DEFAULT_FAMILY = ("chrome.exe", "msedge.exe")
    WINDOW_CLASS_PREFIX = "Chrome_WidgetWin_"
    INPUT_HELP = (
        "Windows blocks keys and clicks sent to the browser: it runs at a higher integrity level "
        "(as administrator) than Arena Bot. Start the browser normally (not as administrator), or "
        "start Arena Bot as administrator too."
    )

    def __init__(self, target_bundle: str | None = None, *, api: Any = None, **kwargs: Any) -> None:
        super().__init__(target_bundle, **kwargs)
        self._api = api

    @property
    def api(self) -> Any:
        if self._api is None:
            api = Win32Api()
            ensure_dpi_awareness(api)
            self._api = api
        return self._api

    # -- primitives ----------------------------------------------------------------------------------
    def _os_displays(self) -> list[Rect]:
        return [Rect(float(x), float(y), float(w), float(h)) for x, y, w, h in self.api.monitors() if w > 0 and h > 0]

    def _os_display_scale(self, rect: Rect) -> float:
        return float(self.api.monitor_dpi_scale(int(rect.x), int(rect.y), int(rect.width), int(rect.height)))

    def _info(self, hwnd: int, z: int = 0, *, check_visible: bool = True) -> WindowInfo | None:
        api = self.api
        if not hwnd:
            return None
        if check_visible and (not api.is_visible(hwnd) or api.is_minimized(hwnd) or api.is_cloaked(hwnd)):
            return None
        cls = api.class_name(hwnd)
        if cls in _SHELL_CLASSES:
            return None
        x, y, w, h = api.window_rect(hwnd)
        if w <= 0 or h <= 0:
            return None
        pid = api.window_pid(hwnd)
        return WindowInfo(
            window_id=int(hwnd),
            title=api.title(hwnd),
            owner_pid=pid,
            owner=api.process_name(pid) if pid > 0 else "",
            bounds=Rect(float(x), float(y), float(w), float(h)),
            z=z,
            layer=window_layer(api.exstyle(hwnd)),
            wm_class=cls,
        )

    def _os_windows(self) -> Any:
        z = 0
        for hwnd in self.api.top_level_windows():
            try:
                info = self._info(hwnd, z)
            except Exception:
                continue
            if info is not None:
                yield info
                z += 1

    def _os_foreground(self) -> WindowInfo | None:
        hwnd = self.api.foreground()
        return self._info(hwnd, check_visible=False) if hwnd else None

    def _os_window_at(self, x: float, y: float) -> WindowInfo | None:
        hwnd = self.api.root_window_at(x, y)
        return self._info(hwnd, check_visible=False) if hwnd else None

    def _os_pid_is_target(self, pid: int) -> bool:
        return self.api.process_name(pid) in self.browsers

    def _os_is_target(self, info: WindowInfo) -> bool:
        if (info.owner or self.api.process_name(info.owner_pid)) not in self.browsers:
            return False
        return not info.wm_class or info.wm_class.startswith(self.WINDOW_CLASS_PREFIX)

    def _os_send_keys(self, events: list[tuple[Direction, bool]]) -> None:
        self.api.send_input(key_inputs(events))

    def _os_mouse(self, x: float, y: float, down: bool) -> None:
        api = self.api
        api.set_cursor(x, y)
        api.send_input(mouse_input(down))

    def _os_escape_down(self) -> bool:
        return bool(self.api.key_down_now(VK_ESCAPE))

    def _os_activate(self, info: WindowInfo) -> bool:
        return bool(self.api.activate(info.window_id))

    def _os_input_ok(self) -> bool:
        """False only when the focused target window's process runs at a higher integrity level (UIPI)."""
        try:
            fg = self._os_foreground()
            if fg is None or not self._window_is_target(fg):
                return True
            mine, theirs = self.api.integrity_level(None), self.api.integrity_level(fg.owner_pid)
            return mine is None or theirs is None or theirs <= mine
        except NativeUnavailableError:
            raise
        except Exception:
            return True


# --------------------------------------------------------------------------- keep-awake

def begin_activity(reason: str = "Arena Bot is playing", api: Any = None) -> Any:
    """Keep the system and display awake, ask for 1 ms timer resolution and opt out of power
    throttling (EcoQoS) while the bot runs. Returns a token for :func:`end_activity`, or None.
    ``SetThreadExecutionState`` is per thread: call both functions from the same (worker) thread."""
    if api is None:
        if sys.platform != "win32":
            return None
        try:
            api = Win32Api()
        except Exception:
            return None
    token: dict[str, Any] = {"api": api}
    try:
        token["exec"] = bool(api.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED))
    except Exception:
        token["exec"] = False
    try:
        token["timer"] = api.winmm is not None and api.winmm.timeBeginPeriod(1) == 0
    except Exception:
        token["timer"] = False
    try:
        token["throttle"] = _set_power_throttling(api, PROCESS_POWER_THROTTLING_EXECUTION_SPEED)
    except Exception:
        token["throttle"] = False
    return token


def end_activity(token: Any) -> None:
    if not token:
        return
    api = token.get("api")
    try:
        if token.get("exec"):
            api.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
    except Exception:
        pass
    try:
        if token.get("timer"):
            api.winmm.timeEndPeriod(1)
    except Exception:
        pass
    try:
        if token.get("throttle"):
            _set_power_throttling(api, 0)
    except Exception:
        pass


def _set_power_throttling(api: Any, control: int) -> bool:
    fn = getattr(api.kernel32, "SetProcessInformation", None)    # Windows 8+
    if fn is None:
        return False
    if isinstance(fn, ctypes._CFuncPtr):                          # real binding (fakes are plain callables)
        fn.argtypes, fn.restype = [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD], BOOL
    state = PROCESS_POWER_THROTTLING_STATE(PROCESS_POWER_THROTTLING_CURRENT_VERSION, control, 0)
    return bool(fn(api.kernel32.GetCurrentProcess(), PROCESS_INFORMATION_POWER_THROTTLING,
                   ctypes.byref(state), ctypes.sizeof(state)))


def reduce_motion(api: Any = None) -> Optional[bool]:
    """Windows "Show animations in Windows" off (Chrome maps it to prefers-reduced-motion). None = unknown."""
    try:
        api = api or (Win32Api() if sys.platform == "win32" else None)
        if api is None:
            return None
        enabled = api.client_area_animation()
        return None if enabled is None else not enabled
    except Exception:
        return None
