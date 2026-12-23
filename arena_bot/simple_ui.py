"""Arena Bot window: an Auto | Maze | Snake toggle, Start and Stop, a status line and a version label.

``SimpleWindow`` keeps every widget, method and behaviour of
:class:`arena_bot.app.MainWindow` (profile/preset handling, keyboard intent,
countdown + Chrome focus, Esc, input guards, no autostart) as hidden internals.
The visible window holds the game toggle (Auto | Maze | Snake, disabled while running;
Auto, the default, plays whichever game is open and switches with it (v15, arena_bot.game_detect);
remembered in settings.json, see ``platform.paths``), the two
fixed-size action buttons Start and Stop, a status line and a muted version
label. A launcher's ``--profile`` (or ``--game``) picks the game at startup.
The board view and calibration controls are never shown; the window title
carries the state ("Arena Bot — Maze — Running", "Paused: <reason>",
"Stopped[: <reason>]"), derived from the worker status already drained.
"""
from __future__ import annotations

from contextlib import contextmanager
import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QBoxLayout, QCheckBox, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QSizePolicy, QSplitter, QWidget)

from .app import ROOT, MainWindow
from .appinfo import (APP_NAME, APP_VERSION, GAME_LABELS, MAZE_PLANNER_TAG, SCRIPT_GAMES, SNAKE_PLANNER_TAG,
                      SOURCE_LABELS,
                      remember_auto, remember_game, remember_source, remembered_auto, remembered_game,
                      remembered_source, remembered_transport, script_supported, version_line)
from .instance_lock import InstanceLock
from .profile import Profile

PRESETS = {'flow': ROOT/'profiles'/'iqos-flow.json',
           'maze': ROOT/'profiles'/'iqos-maze.json'}
GAME_NAMES = ('Flow Snake', 'Maze Pac-Man')
TOGGLE_LABELS = {'auto': 'Auto', **GAME_LABELS}
LOCAL, OBSERVE, KEYBOARD = 0, 1, 2


class SimpleWindow(MainWindow):
    # Normal use: Start/Stop, game choice and status only. No live board, route
    # or overlay is produced or drawn unless "Show live board" is enabled in
    # Advanced. Recognition and control never depend on this window's size.
    DISPLAY_DEFAULT = False
    COMPACT = (620, 210)
    BUILD_TAG = f'{APP_VERSION} (maze {MAZE_PLANNER_TAG}, snake {SNAKE_PLANNER_TAG})'
    TITLE_CUE_MAX = 72
    _stop_reason = None      # last say() text: shown as "Stopped: <reason>" once input is off
    _pause = None            # worker "Paused · <reason>" status while running
    auto_mode = False        # v15: Auto (play whichever game is open); main() restores the remembered choice
    source = 'vision'        # direct-v1: Vision (screenshots) | Script (the game's WebSocket); main() restores it
    AUTO_SWITCH_LIMIT = (4, 60.0)    # at most 4 automatic game switches per 60 s, then stop
    _switching = False
    _switch_times = ()
    SINGLE_INSTANCE = True   # only one bot process (either game) may drive the keyboard (flock taken on Start, freed on Stop/exit)
    _instance_lock = None

    def __init__(self):
        # MainWindow.__init__ calls reset_local/mode_changed/lock, which are
        # overridden below; they fall back to the base behaviour until
        # ``_simple_ready`` is set at the end of this constructor.
        super().__init__()
        self._applying = False
        try:    # v11: read the OS Reduce Motion setting once while Stopped (~60 ms AppKit load on macOS), never mid-game
            from .maze_belief import reduce_motion
            reduce_motion()
        except Exception:
            pass
        self.setMinimumSize(520, 170)
        self.view.setMinimumSize(280, 280)
        self.view.empty_text="Press Start to find the board or the game's start button"
        root = self.centralWidget().layout()

        title = root.itemAt(0).widget()
        title.setText(APP_NAME)
        title.setStyleSheet('font-size:20px;font-weight:700;color:#e5f1ff;')
        for label in self.findChildren(QLabel):
            if label.text().startswith('Pixels'):
                self.subtitle = label
                label.hide()

        split = self.findChild(QSplitter)
        self.sidebar = split.widget(0)
        assert isinstance(self.sidebar, QScrollArea)
        for label in self.sidebar.widget().findChildren(QLabel):
            if label.text() == 'Game':
                label.hide()          # the game selector moved to the top row

        for i, name in enumerate(GAME_NAMES):
            self.variant.setItemText(i, name)
        self.variant.setMinimumWidth(170)
        self.preview = QCheckBox('Preview only (no input)')
        self.preview.setToolTip('Dry run: recognise the board and plan moves without sending any '
                                'keyboard or mouse input. This is not a graphics switch; the live '
                                'board display is in Advanced.')
        self.display_toggle = QCheckBox('Show live board (diagnostics, extra CPU)')
        self.display_toggle.setToolTip('Draw the captured board and planned route in this window. '
                                       'Off by default: the bot plays the same either way.')
        self.sidebar.widget().layout().insertWidget(0, self.display_toggle)
        self.advanced_toggle = QPushButton('Advanced')
        self.advanced_toggle.setCheckable(True)
        self.log_toggle = QPushButton('Log')
        self.log_toggle.setCheckable(True)
        top = QHBoxLayout()
        top.addWidget(title)
        top.addSpacing(16)
        top.addWidget(QLabel('Game'))
        top.addWidget(self.variant)
        top.addSpacing(12)
        top.addWidget(self.preview)
        top.addStretch()
        top.addWidget(self.advanced_toggle)
        top.addWidget(self.log_toggle)
        root.insertLayout(0, top)

        self.start.setText('Start')
        self.stop.setText('Stop (Esc)')
        big = 'font-size:18px;font-weight:bold;padding:12px;min-height:30px;'
        self.start.setStyleSheet('background:#287b72;' + big)
        self.stop.setStyleSheet('background:#7b3a3a;' + big)
        self.status.setStyleSheet('font-size:15px;padding:4px 2px;')

        self.sidebar.hide()
        self.log.hide()
        root.addStretch()        # keep controls/status at the top of a compact window
        self.advanced_toggle.toggled.connect(self.advanced_changed)
        self.log_toggle.toggled.connect(self.log.setVisible)
        self.preview.toggled.connect(self.preview_changed)
        self.display_toggle.toggled.connect(self.set_display)

        self._simple_ready = True
        # Default to playing the game in Chrome with the keyboard.  Nothing is
        # captured or pressed until Start.
        self.mode.setCurrentIndex(KEYBOARD)
        self.sync_simple()
        self.show_ready()
        self._build_two_buttons()

    # ------------------------------------------------------------ window
    # One window for both games: a Maze | Snake toggle on top, exactly two action buttons (Start, Stop) of a
    # fixed size, a one-line status and a muted version label. Everything is static: text changes only when
    # the state changes, nothing animates or redraws continuously.
    BUTTON_SIZE = (128, 42)
    WINDOW_BG = '#16191d'
    BUTTON_STYLE = (
        'QPushButton{{color:{fg};background:{bg};border:1px solid {border};border-radius:10px;'
        'font-size:15px;font-weight:600;padding:0 14px;min-height:{h}px;max-height:{h}px;}}'
        'QPushButton:hover{{background:{hover};}}'
        'QPushButton:pressed{{background:{pressed};}}'
        'QPushButton:disabled{{background:#22262c;color:#5b636d;border-color:#2b3036;}}'
        'QPushButton:focus{{outline:none;}}')
    TOGGLE_STYLE = (
        'QPushButton{{color:#aab3bd;background:transparent;border:none;border-radius:8px;'
        'font-size:13px;font-weight:600;padding:5px 18px;}}'
        'QPushButton:checked{{color:#0f1418;background:#d9e2ea;}}'
        'QPushButton:hover:!checked{{color:#e6edf3;}}'
        'QPushButton:disabled{{color:#59616a;}}'
        'QPushButton:checked:disabled{{color:#2a3036;background:#7d8790;}}'
        'QPushButton:focus{{outline:none;}}')

    def _build_two_buttons(self):
        """The user window: game toggle, Start and Stop, a status line and the version label.

        All legacy widgets (game/profile/preview/status/log/board) stay alive as
        hidden internals so behaviour, profiles and diagnostics are unchanged,
        but they are never shown or painted. Esc still stops (window shortcut +
        the worker's global emergency check)."""
        from PySide6.QtWidgets import QButtonGroup, QFrame, QVBoxLayout
        self._internals = self.takeCentralWidget()     # keep ownership, never shown
        self._internals.setParent(self)
        self._internals.hide()
        panel = QWidget()
        panel.setObjectName('twoButtons')
        panel.setStyleSheet(f'QWidget#twoButtons{{background:{self.WINDOW_BG};}}')
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(20, 16, 20, 10)
        outer.setSpacing(0)

        # segmented game toggle
        seg = QFrame()
        seg.setObjectName('gameToggle')
        seg.setStyleSheet('QFrame#gameToggle{background:#23282e;border:1px solid #2f353c;border-radius:10px;}')
        seg_box = QHBoxLayout(seg)
        seg_box.setContentsMargins(3, 3, 3, 3)
        seg_box.setSpacing(2)
        self.game_group = QButtonGroup(self)
        self.game_group.setExclusive(True)
        self.game_buttons = {}
        for game in ('auto', 'maze', 'flow'):
            b = QPushButton(TOGGLE_LABELS[game])
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setAccessibleName(f'Game: {TOGGLE_LABELS[game]}')
            b.setStyleSheet(self.TOGGLE_STYLE.format())
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.game_group.addButton(b)
            seg_box.addWidget(b)
            self.game_buttons[game] = b
            b.clicked.connect(lambda _checked=False, g=game: self.choose_game(g))
        # direct-v1: Vision | Script toggle (how the state is read; disabled while running)
        src_seg = QFrame()
        src_seg.setObjectName('sourceToggle')
        src_seg.setStyleSheet('QFrame#sourceToggle{background:#23282e;border:1px solid #2f353c;border-radius:10px;}')
        src_box = QHBoxLayout(src_seg)
        src_box.setContentsMargins(3, 3, 3, 3)
        src_box.setSpacing(2)
        self.source_group = QButtonGroup(self)
        self.source_group.setExclusive(True)
        self.source_buttons = {}
        for src, label in SOURCE_LABELS.items():
            b = QPushButton(label)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setAccessibleName(f'Source: {label}')
            b.setToolTip('Vision: reads the screen. Script: reads the game\'s own messages (Snake and Maze, '
                         'chosen per game; Maze falls back to vision if the feed drops; setup in '
                         'arena_bot/direct/README.md)')
            b.setStyleSheet(self.TOGGLE_STYLE.format())
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            self.source_group.addButton(b)
            src_box.addWidget(b)
            self.source_buttons[src] = b
            b.clicked.connect(lambda _checked=False, s_=src: self.choose_source(s_))
        top = QHBoxLayout()
        top.addStretch(1)
        top.addWidget(seg)
        top.addSpacing(8)
        top.addWidget(src_seg)
        if not script_supported():
            src_seg.setVisible(False)       # Script mode is macOS only; Vision is the only source here
        top.addStretch(1)
        outer.addLayout(top)
        outer.addStretch(1)

        # the two action buttons
        self.button_box = QBoxLayout(QBoxLayout.Direction.LeftToRight)
        self.button_box.setSpacing(12)
        self.button_box.addStretch(1)
        for button, text, colours in (
                (self.start, 'Start', ('#ffffff', '#1f9d74', '#1f9d74', '#23b384', '#1a855f')),
                (self.stop, 'Stop', ('#e8ecf0', '#2a2f35', '#3a4047', '#343a41', '#22272c'))):
            button.setText(text)
            button.setToolTip('Esc also stops' if text == 'Stop' else '')
            button.setAccessibleName(text)
            button.setFixedSize(*self.BUTTON_SIZE)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)    # Space/Enter never toggles by accident
            button.setStyleSheet(self.BUTTON_STYLE.format(fg=colours[0], bg=colours[1], border=colours[2],
                                                          hover=colours[3], pressed=colours[4],
                                                          h=self.BUTTON_SIZE[1] - 2))
            self.button_box.addWidget(button)
        self.button_box.addStretch(1)
        outer.addLayout(self.button_box)
        outer.addSpacing(10)

        self.status_line = QLabel('')
        self.status_line.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_line.setStyleSheet('color:#9aa4ae;font-size:12px;')
        self.status_line.setWordWrap(False)
        outer.addWidget(self.status_line)
        outer.addStretch(1)

        self.version_label = QLabel(version_line())
        self.version_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.version_label.setStyleSheet('color:#4c545d;font-size:10px;')
        outer.addWidget(self.version_label)

        self.setCentralWidget(panel)
        self.setStyleSheet(f'QMainWindow{{background:{self.WINDOW_BG};}}')
        self.setMinimumSize(*self.MINIMUM)
        self.resize(*self.DEFAULT_SIZE)
        self._sync_toggle()

    MINIMUM = (400, 190)            # direct-v1: room for the Vision | Script toggle
    DEFAULT_SIZE = (480, 220)

    def _sync_toggle(self):
        buttons = getattr(self, 'game_buttons', None)
        if not buttons:
            return
        kind = 'auto' if self.auto_mode else self.kind()
        for game, b in buttons.items():
            b.blockSignals(True)
            b.setChecked(game == kind)
            b.setEnabled(not self.running)
            b.blockSignals(False)
        for src, b in getattr(self, 'source_buttons', {}).items():
            b.blockSignals(True)
            b.setChecked(src == self.source)
            b.setEnabled(not self.running)
            b.blockSignals(False)

    def choose_source(self, source):
        """Vision | Script while Stopped; remembered per game."""
        if source == 'script' and not script_supported():
            source = 'vision'
        if self.running or source not in SOURCE_LABELS:
            self._sync_toggle()
            return
        self.source = source
        remember_source(source, game=self.kind())
        self._sync_toggle()
        self.refresh_title()

    def choose_game(self, game, force=False):
        """Toggle Auto | Maze | Snake while Stopped. Maze/Snake load that game's preset (profile + planner); Auto
        keeps the last game's preset and lets the worker switch to the game that is open. The choice is remembered."""
        if self.running or game not in GAME_LABELS and game != 'auto':
            self._sync_toggle()
            return
        self.auto_mode = game == 'auto'
        remember_auto(self.auto_mode)
        if not self.auto_mode:
            self.load_game(game, force)
        self._sync_toggle()
        self.refresh_title()

    def load_game(self, game, force=False):
        """Load ``game``'s preset (Maze/Snake) and remember it as the last game; Auto mode is not changed."""
        if game != self.kind() or force:
            with self._guard():
                self.variant.setCurrentIndex(0 if game == 'flow' else 1)
            self.apply_preset()
        remember_game(game)
        # maze-script: the toggle shows (and the run uses) this game's own Vision | Script choice
        self.source = remembered_source(game=game)
        self._sync_toggle()

    def worker_options(self):
        return {'auto': self.auto_mode and self.mode.currentIndex() != LOCAL,
                'countdown_s': 0 if self._switching else None,
                'source': self.source, 'transport': remembered_transport()}

    def worker_finished(self):
        worker = self.worker
        switch = getattr(worker, 'switch_to', None) if worker is not None else None
        if worker is not None and worker.cancel.is_set():
            switch = None                 # Stop/Esc won the race: stay stopped
        super().worker_finished()
        if switch not in GAME_LABELS or not self.auto_mode or self.running:
            return
        now = time.monotonic()
        count, window = self.AUTO_SWITCH_LIMIT
        self._switch_times = tuple(t for t in self._switch_times if now - t < window) + (now,)
        if len(self._switch_times) > count:
            self.say('The open game keeps changing · press Start')
            return
        self.load_game(switch)
        self._switching = True
        try:
            self.start_bot()            # the game window is already in front: no countdown
        finally:
            self._switching = False

    def _fit_buttons(self):
        """Buttons have a fixed size; kept for callers of the old resizable layout."""
        return None

    def closeEvent(self, event):
        # Closing the two-button window always stops input first, then closes.
        self.stop_bot()
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel.set()
            self.worker.wait(3000)
        if self.worker is not None and self.worker.isRunning():
            event.ignore()
            return
        self._release_instance()
        event.accept()

    def shutdown(self):
        super().shutdown()
        if self.worker is None or not self.worker.isRunning():
            self._release_instance()

    # --------------------------------------------------------- single instance
    def _take_instance(self):
        """True when this window may start the desktop bot (it holds the process-wide bot lock)."""
        if not self.SINGLE_INSTANCE:
            return True
        if self._instance_lock is None:
            self._instance_lock = InstanceLock()
        return self._instance_lock.acquire()

    def _instance_gate(self):
        """None when Start may go on (this window now holds the bot lock), else the refusal text for the title."""
        if self._take_instance():
            return None
        return self._instance_lock.refusal()

    def _release_instance(self):
        if self._instance_lock is not None:
            self._instance_lock.release()

    # ----------------------------------------------------------------- helpers
    def _ready(self):
        return getattr(self, '_simple_ready', False) and not self._applying

    @contextmanager
    def _guard(self):
        old, self._applying = self._applying, True
        try:
            yield
        finally:
            self._applying = old

    def sync_view(self):
        super().sync_view()
        split = getattr(self, 'split', None)
        sidebar = getattr(self, 'sidebar', None)
        if split is not None and sidebar is not None:
            board = self.display_enabled or self.mode.currentIndex() == LOCAL
            split.setVisible(board or not sidebar.isHidden())

    def advanced_changed(self, shown):
        self.sidebar.setVisible(shown)
        self.sync_view()

    def ensure_display(self):
        if not self.display_enabled:
            self.display_toggle.setChecked(True)    # explicit inspection: show its frame

    def wanted_mode(self):
        return OBSERVE if self.preview.isChecked() else KEYBOARD

    def sync_simple(self):
        local = self.mode.currentIndex() == LOCAL
        if not local:
            self.preview.blockSignals(True)
            self.preview.setChecked(self.mode.currentIndex() == OBSERVE)
            self.preview.blockSignals(False)
        self.preview.setEnabled(not local and not self.running)
        self.reset.setVisible(local)

    def show_ready(self):
        game = GAME_NAMES[self.variant.currentIndex()]
        if self.mode.currentIndex() == LOCAL:
            text = f'Ready. Press Start to watch the bot play a practice {game} game.'
        elif self.preview.isChecked():
            text = f'Ready. Show {game} in Chrome or the IQOS CLUB app and press Start to preview (no keys or clicks).'
        else:
            text = f'Ready. Show {game} in Chrome or the IQOS CLUB app and press Start. Rounds restart automatically. Esc stops.'
        self.status.setText(text)
        if not self.running:
            self._stop_reason = None      # a fresh profile/mode: no stale stop reason
        self.refresh_title()

    # ------------------------------------------------------------ title cue
    def title_base(self):
        src = ' · Script' if self.source == 'script' and self.kind() in SCRIPT_GAMES else ''
        if self.auto_mode:
            return f"{APP_NAME} — Auto ({GAME_LABELS[self.kind()]}){src}"
        return f"{APP_NAME} — {GAME_LABELS[self.kind()]}{src}"

    def refresh_title(self):
        """Window title = 'Arena Bot — <Maze|Snake> — <state>', mirrored in the status line."""
        if not self._ready():
            return
        if self.running:
            cue = f'Paused: {self._pause}' if self._pause else 'Running'
        else:
            reason = (self._stop_reason or '').strip()
            cue = f'Stopped: {reason}' if reason and reason != 'Stopped' else 'Stopped'
        if len(cue) > self.TITLE_CUE_MAX:
            cue = cue[:self.TITLE_CUE_MAX - 1] + '…'
        title = f'{self.title_base()} — {cue}'
        if self.windowTitle() != title:
            self.setWindowTitle(title)
        line = getattr(self, 'status_line', None)
        if line is not None:
            shown = 'Maze or Snake' if self.auto_mode else GAME_LABELS[self.kind()]
            text = cue if cue != 'Stopped' else f'Ready · show {shown} and press Start'
            if line.text() != text:
                line.setText(text)
        self._sync_toggle()

    def say(self, text):
        super().say(text)
        if not self.running:
            self._stop_reason = text      # start/preset failures and local-run stop reasons
        self.refresh_title()

    def desktop_stopped(self, reason):
        self._stop_reason = reason        # the worker's final reason; shown once input is off (lock(False))
        super().desktop_stopped(reason)

    def show_frame(self, rgb, plan, info):
        super().show_frame(rgb, plan, info)
        if self.running:
            text = info or ''
            self._pause = (text[6:].lstrip(' ·:') or 'paused') if text.startswith('Paused') else None
            self.refresh_title()

    def profile_unconfigured(self):
        """True for the blank colour profile that cannot run on Chrome."""
        p, blank = self.profile, Profile()
        if p.engine.startswith('iqos-'):
            return p.engine != f'iqos-{self.kind()}'
        return not p.calibrated and p.palette == blank.palette and list(p.roi) == blank.roi

    def apply_preset(self):
        try:
            preset = Profile.load(PRESETS[self.kind()])
        except Exception as exc:
            self.say(f'Could not load the {GAME_NAMES[self.variant.currentIndex()]} settings: {exc}')
            return False
        self.apply_profile(preset)
        return True

    # --------------------------------------------------------------- overrides
    def apply_profile(self, p):
        if not self._ready() or self.running:
            return super().apply_profile(p)
        with self._guard():
            super().apply_profile(p)
            if self.mode.currentIndex() != LOCAL:
                self.mode.setCurrentIndex(self.wanted_mode())
        self.sync_simple()
        self.show_ready()

    def reset_local(self):
        super().reset_local()
        if not self._ready():
            return
        if self.mode.currentIndex() != LOCAL and self.profile_unconfigured():
            self.apply_preset()
        self.show_ready()

    def mode_changed(self):
        super().mode_changed()
        if not self._ready():
            return
        self.sync_simple()
        if self.mode.currentIndex() != LOCAL and self.profile_unconfigured():
            self.apply_preset()
        self.show_ready()

    def preview_changed(self, checked):
        if self._applying or self.running or self.mode.currentIndex() == LOCAL:
            return
        self.mode.setCurrentIndex(OBSERVE if checked else KEYBOARD)

    def lock(self, running):
        super().lock(running)
        if not running:
            self._release_instance()     # the worker has ended (Stop, round end, error): free the bot lock
        if running:
            self._stop_reason = None
        self._pause = None
        if self._ready():
            self.sync_simple()
            self.refresh_title()

    def start_bot(self):
        if not self._ready():
            return super().start_bot()
        if self.running:
            return
        if self.mode.currentIndex() != LOCAL:
            if self.mode.currentIndex() != self.wanted_mode():
                self.mode.setCurrentIndex(self.wanted_mode())
            if self.profile_unconfigured() and not self.apply_preset():
                return
            refusal = self._instance_gate()
            if refusal:
                self.say(refusal)             # title: "Stopped: Another bot is already running (PID n) ..."
                return
        result = super().start_bot()
        if not self.running:
            self._release_instance()     # Start failed (no worker): do not keep the lock
        return result


def main():
    import sys
    import argparse
    from PySide6.QtWidgets import QApplication
    parser = argparse.ArgumentParser(description='Visual Snake and Pac-Man automation')
    parser.add_argument('--profile', help='Open a saved calibration without starting input')
    parser.add_argument('--game', choices=sorted(GAME_LABELS), help='Open this game (default: the last one used)')
    parser.add_argument('--source', choices=sorted(SOURCE_LABELS), help='Vision or Script (default: the last one used)')
    args, remaining = parser.parse_known_args()
    app = QApplication([sys.argv[0], *remaining])
    app.setApplicationName(APP_NAME)
    window = SimpleWindow()
    if args.profile:
        try:
            window.apply_profile(Profile.load(args.profile))
        except Exception as exc:
            window.say(str(exc))
    elif args.game:
        window.choose_game(args.game, force=True)
    else:
        window.load_game(remembered_game(), force=True)
        window.choose_game('auto' if remembered_auto() else remembered_game())
    window.choose_source(args.source or remembered_source(game=window.kind()))
    app.aboutToQuit.connect(window.shutdown)
    window.show()
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
