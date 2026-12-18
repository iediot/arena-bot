"""Desktop capture and guarded input: compatibility module.

The implementation lives in :mod:`arena_bot.platform`:

* :mod:`arena_bot.platform.base` holds the shared pieces (errors, :class:`Rect`,
  ROI/point validation, :class:`DryRunIO`, the :class:`NativeIO` protocol);
* :mod:`arena_bot.platform.macos` holds the macOS backend, :class:`DesktopIO`;
* :mod:`arena_bot.platform.windows` and :mod:`arena_bot.platform.linux` hold the
  Windows and X11 backends.

``DesktopIO`` here is always the macOS class (its tests inject fake Quartz and
AppKit modules on any OS). Code that wants the backend for the running OS uses
:func:`arena_bot.platform.create_io` or :data:`arena_bot.platform.DesktopIO`.
"""
from __future__ import annotations

import time  # noqa: F401  (the same module object the backends use; tests patch time.sleep through here)

from .platform.base import (  # noqa: F401
    _ACCESSIBILITY_HELP,
    _CAPTURE_HELP,
    _MAX_CLICK_HOLD,
    _MAX_ROI_SIDE,
    ROI,
    DryRunIO,
    HeldMouse,
    InvalidPointError,
    InvalidROIError,
    NativeError,
    NativeIO,
    NativePermissionError,
    NativeUnavailableError,
    Rect,
    WindowInfo,
    _normalize_to_points,
    _validate_hold,
    validate_point,
    validate_roi,
)
from .platform.macos import (  # noqa: F401
    _ARROW_FLAGS,
    _CLICK_BLOCKING_LAYERS,
    _QUARTZ_DEFAULTS,
    APP_SHIM_EXECUTABLE,
    APP_SHIM_FOLDER,
    ARROW_KEYCODES,
    ESCAPE_KEYCODE,
    FAST_CONVERT,
    DeadlineCapture,
    FRONT_REUSE_S,
    TCC_RECHECK_S,
    DesktopIO,
    _app_executable,
    _buffer_bytes,
    _carbon_front_process,
    _fast_rgb,
    _pixel_view,
    _rgb_channel_offsets,
    is_chrome_app_shim,
    set_thread_qos_interactive,
)

__all__ = [
    "ARROW_KEYCODES",
    "DeadlineCapture",
    "ESCAPE_KEYCODE",
    "DesktopIO",
    "DryRunIO",
    "HeldMouse",
    "InvalidPointError",
    "InvalidROIError",
    "NativeError",
    "NativeIO",
    "NativePermissionError",
    "NativeUnavailableError",
    "Rect",
    "validate_point",
    "validate_roi",
    "set_thread_qos_interactive",
]
