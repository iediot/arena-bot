"""Application name, version and the small persistent settings file (no Qt imports here)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .platform.paths import settings_dir

APP_NAME = 'Arena Bot'
APP_VERSION = '1.5.0'
MAZE_PLANNER_TAG = 'v24'
MAZE_IO_TAG = 'v24'             # Script mode's input layer; Vision's is v19b
SNAKE_PLANNER_TAG = 'v19.13'
GAME_LABELS = {'maze': 'Maze', 'flow': 'Snake'}
SETTINGS_ENV = 'ARENA_BOT_SETTINGS'
DEFAULT_GAME = 'maze'


def version_line() -> str:
    return f'{APP_VERSION} · maze planner {MAZE_PLANNER_TAG} · maze input {MAZE_IO_TAG} · snake {SNAKE_PLANNER_TAG}'


def settings_path() -> Path:
    env = os.environ.get(SETTINGS_ENV)
    if env:
        return Path(env)
    return settings_dir() / 'settings.json'


def load_settings(path=None) -> dict:
    p = Path(path) if path is not None else settings_path()
    try:
        data = json.loads(p.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_settings(values: dict, path=None) -> bool:
    """Merge ``values`` into the settings file (atomic replace). False when it cannot be written."""
    p = Path(path) if path is not None else settings_path()
    data = load_settings(p)
    data.update(values)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
        os.replace(tmp, p)
        return True
    except OSError:
        return False


def remembered_game(path=None) -> str:
    game = load_settings(path).get('game')
    return game if game in GAME_LABELS else DEFAULT_GAME


def remember_game(game: str, path=None) -> bool:
    if game not in GAME_LABELS:
        return False
    return save_settings({'game': game}, path)


# v15 Auto mode: the window plays whichever game is open (arena_bot.game_detect). On by default; choosing Maze or
# Snake in the toggle turns it off and is remembered.
AUTO_DEFAULT = True


def remembered_auto(path=None) -> bool:
    value = load_settings(path).get('auto', AUTO_DEFAULT)
    return value if isinstance(value, bool) else AUTO_DEFAULT


def remember_auto(on: bool, path=None) -> bool:
    return save_settings({'auto': bool(on)}, path)


# v19.10 Snake restart gate (Controller.RESTART_GATE_V1910): settings.json "snake_restart_threshold" overrides the
# build default flow_combo.RESTART_THR_V1910 (300; 500 for the best single game, 150 for a summed board). 0 keeps
# every round. None: not set (or not a number in 0..100000).
def snake_restart_threshold(path=None):
    value = load_settings(path).get('snake_restart_threshold')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 100000:
        return None
    return value


# direct-v1: how the bot gets the game state. 'vision' (default, unchanged): screenshots. 'script': the page's own
# WebSocket messages (arena_bot/direct), read through the 'extension' bridge (normal Chrome or the IQOS CLUB app) or
# 'cdp' (a separate Chrome profile started with --remote-debugging-port=9222). Script mode plays Snake
# and Maze. Remembered like the game choice.
SOURCE_LABELS = {'vision': 'Vision', 'script': 'Script'}
DEFAULT_SOURCE = 'vision'
TRANSPORTS = ('extension', 'cdp')
DEFAULT_TRANSPORT = 'extension'
SCRIPT_GAMES = ('flow', 'maze')         # Maze plays from the socket too (falls back to vision)
# The Vision | Script choice is remembered per game. Snake keeps the old 'source' key (an existing Script choice stays
# Snake-only); Maze has its own 'maze_source' (Vision until Script is picked for Maze).
SOURCE_KEYS = {'flow': 'source', 'maze': 'maze_source'}
# Script mode (arena_bot/direct: the Chrome extension and the local bridge) is built and tested on macOS only;
# elsewhere the app keeps to Vision.
SCRIPT_PLATFORMS = ('darwin',)


def script_supported(platform: str | None = None) -> bool:
    return (platform or sys.platform) in SCRIPT_PLATFORMS


def remembered_source(path=None, game: str = 'flow') -> str:
    v = load_settings(path).get(SOURCE_KEYS.get(game, 'source'))
    if v == 'script' and not script_supported():
        return DEFAULT_SOURCE
    return v if v in SOURCE_LABELS else DEFAULT_SOURCE


def remember_source(source: str, path=None, game: str = 'flow') -> bool:
    if source not in SOURCE_LABELS:
        return False
    return save_settings({SOURCE_KEYS.get(game, 'source'): source}, path)


def remembered_transport(path=None) -> str:
    v = load_settings(path).get('transport')
    return v if v in TRANSPORTS else DEFAULT_TRANSPORT


def remember_transport(transport: str, path=None) -> bool:
    if transport not in TRANSPORTS:
        return False
    return save_settings({'transport': transport}, path)


def effective_source(source: str, game: str) -> str:
    """The source a run actually uses: script mode only for the games it plays (Snake, Maze), else vision."""
    return 'script' if source == 'script' and game in SCRIPT_GAMES and script_supported() else 'vision'


# While Maze plays by vision the bridge can also record the game socket (arena_bot/direct/maze_bot.py PassiveCapture),
# to check Script mode against ordinary games. Off by default: vision then opens no local port. settings.json
# "maze_capture": true turns it on (only where Script mode is supported).
def maze_capture_enabled(path=None) -> bool:
    return script_supported() and load_settings(path).get('maze_capture', False) is True
