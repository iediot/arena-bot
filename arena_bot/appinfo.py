"""Application name, version and the small persistent settings file (no Qt imports here)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from .platform.paths import settings_dir

APP_NAME = 'Arena Bot'
APP_VERSION = '1.3.0'
MAZE_PLANNER_TAG = 'v16.12'
SNAKE_PLANNER_TAG = 'v18.1'
GAME_LABELS = {'maze': 'Maze', 'flow': 'Snake'}
SETTINGS_ENV = 'ARENA_BOT_SETTINGS'
DEFAULT_GAME = 'maze'


def version_line() -> str:
    return f'{APP_VERSION} · maze planner {MAZE_PLANNER_TAG} · snake {SNAKE_PLANNER_TAG}'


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
