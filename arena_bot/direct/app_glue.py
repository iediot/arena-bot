"""The app worker's script-mode body, without Qt (app.DesktopWorker.run calls ``run_script`` when the source is
'script'). Builds the transport, the key sender and a recorder, then runs DirectRunner until cancelled."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

from .runner import DirectRunner
from .sources import BRIDGE_PORT, CDP_PORT, BridgeSource, CDPKeySender, CDPSource, NativeKeySender, Recorder


def recordings_dir() -> Path:
    from ..appinfo import settings_path
    return settings_path().parent / 'direct'


def build(transport: str, send_keys: bool, make_io: Optional[Callable] = None, cdp_port: int = CDP_PORT,
          bridge_port: int = BRIDGE_PORT):
    """(source, sender) for a transport. With the extension the keys are real keystrokes (Chrome must be in
    front, as in vision mode); with CDP they are DevTools key events into the game tab."""
    if transport == 'cdp':
        src = CDPSource(port=cdp_port)
        sender = CDPKeySender(src.cdp) if send_keys else None
        return src, sender
    src = BridgeSource(port=bridge_port)
    sender = None
    if send_keys:
        if make_io is None:
            from ..platform import DesktopIO     # this OS's backend
            make_io = DesktopIO
        sender = NativeKeySender(make_io())
    return src, sender


def build_restarter(sender, make_io: Optional[Callable] = None, roi=None, meta: Optional[Callable] = None,
                    game: str = 'flow'):
    """v19.11: the auto restart (autorestart.ScriptRestart) on the vision bot's DesktopIO: the extension's key
    sender's own io, else a new one (CDP keys). None when it is switched off or the native layer is unavailable."""
    from .autorestart import ScriptRestart
    if not ScriptRestart.AUTO_RESTART:
        return None
    io = getattr(sender, 'io', None)
    if io is None:
        if make_io is None:
            from ..platform import DesktopIO     # this OS's backend
            make_io = DesktopIO
        io = make_io()
    # v19.13: meta = the page's status (extension 1.2.0 button report); maze-script: game 'maze'
    return ScriptRestart(io, roi, meta=meta, game=game)


def run_script(kind: str, send_keys: bool, transport: str, cancel, publish: Callable[[str], None],
               make_io: Optional[Callable] = None, record: bool = True, built=None, roi=None,
               restarter=None) -> str:
    """Returns the stop reason. ``built``: an already built (source, sender) (tests). ``roi``: the Snake board's
    calibrated screen region (the restart scan's quick area; None: whole-window scans only). ``restarter``: an
    already built auto restart (tests); built here for a real run with keys."""
    if kind == 'maze':
        # maze-script: Maze has its own loop (direct/maze_bot.py; the app worker calls run_maze_script directly so
        # it can fall back to vision). Called here without a vision fallback it plays from the socket only.
        from .maze_bot import run_maze_script
        return run_maze_script(send_keys, transport, cancel, publish, make_io=make_io, record=record, roi=roi,
                               restarter=restarter).why
    if kind != 'flow':
        return 'Script mode plays Snake and Maze only'
    try:
        src, sender = built if built is not None else build(transport, send_keys, make_io)
    except OSError as exc:
        if transport == 'cdp':
            return f'No debug Chrome on 127.0.0.1:{CDP_PORT} ({exc}); start Chrome with --remote-debugging-port={CDP_PORT} and its own --user-data-dir'
        return f'Bridge port {BRIDGE_PORT} busy ({exc}); is another Arena Bot running?'
    rec = None
    if record:
        try:
            d = recordings_dir()
            d.mkdir(parents=True, exist_ok=True)
            rec = Recorder(d / time.strftime('%Y%m%dT%H%M%S.jsonl'))
        except OSError:
            rec = None
    if restarter is None and built is None and send_keys:
        try:
            restarter = build_restarter(sender, make_io, roi, meta=lambda: getattr(src, 'meta', None) or {})
        except Exception as exc:
            publish(f'Auto restart unavailable ({type(exc).__name__}) · press "Începe din nou" after each round')
            restarter = None
    publish(f'Script mode ({transport}) · {getattr(src, "status", "")}')
    runner = DirectRunner(src, sender, 'flow', rec, say=publish, restarter=restarter)
    last_meta = 0.0
    seen_meta = None
    failed = 0
    try:
        while not cancel.is_set():
            for ev in src.poll(0.02):
                runner.handle(ev)
            runner.tick_restart(cancel.is_set)
            now = time.monotonic()
            if now - last_meta > 1.0:
                last_meta = now
                meta = getattr(src, 'meta', {}) or {}
                # fix1: the page's visibility / focus / frame rate go into the recording when they change, and keys
                # the native layer refused (game window not in front) are counted there and on the status line
                fps = meta.get('fps')
                key = (meta.get('vis'), meta.get('focus'), isinstance(fps, (int, float)) and fps < 20,
                       meta.get('url'))
                if rec is not None and key != seen_meta and any(v is not None for v in key[:2]):
                    try:
                        rec.note(now, 'page', vis=meta.get('vis'), focus=meta.get('focus'), fps=fps,
                                 url=meta.get('url'), ext=meta.get('extension'))
                    except Exception:
                        pass
                seen_meta = key
                nf = getattr(sender, 'failed', 0) or 0
                if nf > failed:
                    if rec is not None:
                        try:
                            rec.note(now, 'keys_not_delivered', count=nf - failed, total=nf)
                        except Exception:
                            pass
                    failed = nf
                    publish(f'Warning · {nf} key(s) not delivered: keep the game window in front')
                elif meta.get('vis') == 'hidden':
                    publish('Paused · the game tab is hidden: keys would be lost (and the page reloads on return)')
                elif isinstance(meta.get('fps'), (int, float)) and meta['fps'] < 20:
                    publish(f'Warning · the game window draws {meta["fps"]} frames/s: keep it visible')
                elif runner.flow.state.phase == 'idle':
                    publish(f'Script mode ({transport}) · {getattr(src, "status", "")} · waiting for a level')
        return 'Stopped'
    finally:
        for o in (sender, src, rec):
            try:
                o and o.close()
            except Exception:
                pass
