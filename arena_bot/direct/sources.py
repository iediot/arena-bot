"""Where script mode's messages come from, and how its keys go out. Everything is localhost; nothing here connects
to the game's server or sends anything to it.

Sources (each yields ``Event(at, outgoing, msg)``, ``at`` = local monotonic receive time):

* ``BridgeSource`` (recommended): a WebSocket server on 127.0.0.1 that the unpacked extension in
  ``arena_bot/direct/extension`` connects to. The extension copies the game socket's frames (both ways) from the page;
  the bridge accepts only ``chrome-extension://`` origins. Works in the user's normal Chrome and in the installed
  IQOS CLUB app (a Chrome PWA of the same profile), with the user's own login.
* ``CDPSource``: Chrome DevTools Protocol on 127.0.0.1 (Chrome started with --remote-debugging-port and a dedicated
  --user-data-dir). Reads ``Network.webSocketFrameReceived`` / ``Sent`` for the game socket only.
* ``ReplaySource``: a recorded JSONL stream (tests, offline analysis). ``Recorder`` writes that format.

Key senders: ``CDPKeySender`` (``Input.dispatchKeyEvent``: trusted events, no window focus needed) and
``NativeKeySender`` (the vision bot's real keystrokes, Chrome must be frontmost).
"""
from __future__ import annotations

import json
import queue
import re
import socket
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional

from .wsproto import WSClosed, client_connect, server_handshake

GAME_SOCKET_HOST = "prod-iqos-club-arena.gft-dev.ro"     # main.js config module 46177: gameSocketUrl
# fix1: any arena socket host on the game's domains (a renamed / staging arena host), never the activity feed
_ARENA_HOST = re.compile(r"^wss?://[a-z0-9.-]*arena[a-z0-9.-]*\.(?:gft-dev\.ro|iqos\.ro|iqos-club\.gd\.ro)(?::\d+)?(?:/|$)",
                         re.IGNORECASE)


def is_game_socket_url(u) -> bool:
    """The Arena game socket (Flow and Maze share it), as page_hook.js matches it."""
    u = str(u or "")
    return GAME_SOCKET_HOST in u or bool(_ARENA_HOST.match(u))

PAGE_HINTS = ("iqos.ro/club", "iqos-club")
BRIDGE_PORT = 47811
CDP_PORT = 9222


@dataclass
class Event:
    at: float
    outgoing: bool
    msg: dict
    page_ms: Optional[float] = None       # the page's Date.now() at the frame (extension), or CDP's timestamp * 1000


def _parse(text) -> Optional[dict]:
    if isinstance(text, dict):
        return text
    try:
        m = json.loads(text)
    except (TypeError, ValueError):
        return None
    return m if isinstance(m, dict) else None


class _QueueSource:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.q: "queue.Queue[Event]" = queue.Queue()
        self.status = "starting"
        self.meta: dict = {}

    def poll(self, timeout: float = 0.05) -> List[Event]:
        out = []
        try:
            out.append(self.q.get(timeout=timeout))
            while True:
                out.append(self.q.get_nowait())
        except queue.Empty:
            pass
        return out

    def _push(self, outgoing, payload, page_ms=None, at=None, wall_ms=None):
        """``wall_ms``: the page's Date.now() for the frame (same machine): the event is dated by it, so a frame
        replayed or delayed in transit is not taken as fresh."""
        m = _parse(payload)
        if m is None:
            return
        if at is None:
            at = self.clock()
            if isinstance(wall_ms, (int, float)):
                at -= min(60.0, max(0.0, (time.time() * 1000.0 - wall_ms) / 1000.0))
        self.q.put(Event(at, bool(outgoing), m, page_ms))

    observes_outgoing = True


# -- extension bridge ----------------------------------------------------------------------------------------------
def extension_origin_ok(origin: str) -> bool:
    return origin.startswith("chrome-extension://")


class BridgeSource(_QueueSource):
    """Accepts the extension's connection on 127.0.0.1:``port``. Frames from the extension:
    {"k": "in"|"out", "u": socket url, "t": page Date.now(), "d": raw frame text} and {"k": "meta", ...}
    (page visibility, frame rate, url; see extension/page_hook.js)."""
    HANDSHAKE_TIMEOUT_S = 5.0

    def __init__(self, port: int = BRIDGE_PORT, host: str = "127.0.0.1", clock=time.monotonic,
                 origin_ok: Callable[[str], bool] = extension_origin_ok):
        super().__init__(clock)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise ValueError("the bridge binds to localhost only")
        self.origin_ok = origin_ok
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.srv.bind((host, port))
            self.srv.listen(2)
        except OSError:
            self.srv.close()                # maze-script: a busy port no longer leaks the socket
            raise
        self.port = self.srv.getsockname()[1]
        self.stop_event = threading.Event()
        self.clients = 0
        self.frames = 0                     # fix1: game frames received (in + out), for the status line
        self.last_frame_at: Optional[float] = None
        self._status = "waiting for the extension"
        threading.Thread(target=self._accept, name="direct-bridge", daemon=True).start()

    @property
    def status(self) -> str:
        """fix1: 'extension connected, 0 game frames' (the extension's worker is up but no game page feeds it:
        reload the game page) vs 'receiving frames'."""
        if self._status == "extension connected":
            if self.frames == 0:
                return "extension connected, 0 game frames (reload the game page)"
            age = None if self.last_frame_at is None else self.clock() - self.last_frame_at
            if age is not None and age > 10.0:
                return f"extension connected, no game frames for {int(age)} s ({self.frames} before)"
            return f"receiving frames ({self.frames})"
        return self._status

    @status.setter
    def status(self, v: str) -> None:
        self._status = v

    def _accept(self):
        self.srv.settimeout(0.5)
        while not self.stop_event.is_set():
            try:
                sock, _ = self.srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(sock,), daemon=True).start()

    def _serve(self, sock):
        try:
            sock.settimeout(self.HANDSHAKE_TIMEOUT_S)
            conn, _, hdr = server_handshake(sock, self.origin_ok)
        except (WSClosed, OSError):
            try:
                sock.close()                    # fix1: a failed / timed-out handshake no longer leaks (CLOSE_WAIT)
            except OSError:
                pass
            return
        self.clients += 1
        self.status = "extension connected"
        self.meta["origin"] = hdr.get("origin")
        try:
            while not self.stop_event.is_set():
                text = conn.recv_text(timeout=0.5)
                if text is None:
                    continue
                f = _parse(text)
                if f is None:
                    continue
                k = f.get("k")
                if k in ("in", "out"):
                    if not is_game_socket_url(f.get("u", GAME_SOCKET_HOST)):
                        continue
                    self.frames += 1
                    self.last_frame_at = self.clock()
                    self._push(k == "out", f.get("d"), f.get("t"), wall_ms=f.get("t"))
                elif k == "meta":
                    self.meta.update({kk: v for kk, v in f.items() if kk != "k" and v is not None})
                elif k == "hello":                  # fix1: the extension's keep-alive (version, hooked sockets)
                    self.meta["extension"] = {kk: v for kk, v in f.items() if kk != "k"}
        except (WSClosed, OSError):
            pass
        finally:
            self.clients -= 1
            if self.clients <= 0:
                self.status = "extension disconnected"
            conn.close()

    def close(self):
        self.stop_event.set()
        try:
            self.srv.close()
        except OSError:
            pass


# -- Chrome DevTools -----------------------------------------------------------------------------------------------
def cdp_targets(port: int = CDP_PORT, host: str = "127.0.0.1", timeout: float = 2.0) -> list:
    with urllib.request.urlopen(f"http://{host}:{port}/json/list", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def pick_target(targets: Iterable[dict], hints=PAGE_HINTS) -> Optional[dict]:
    pages = [t for t in targets if t.get("type") in ("page", "app") and t.get("webSocketDebuggerUrl")]
    for t in pages:
        if any(h in t.get("url", "") for h in hints):
            return t
    return None


class CDPConnection:
    """One DevTools session (a page target). ``call`` is thread-safe; events go to ``on_event``."""

    def __init__(self, ws_url: str, on_event: Callable[[str, dict], None]):
        rest = ws_url.split("://", 1)[1]
        hostport, path = rest.split("/", 1)
        host, port = hostport.rsplit(":", 1)
        if host not in ("127.0.0.1", "localhost", "[::1]"):
            raise ValueError("DevTools must be on localhost")
        self.conn = client_connect(host, int(port), "/" + path)
        self.on_event = on_event
        self.lock = threading.Lock()
        self.next_id = 0
        self.closed = False
        threading.Thread(target=self._read, name="direct-cdp", daemon=True).start()

    def call(self, method: str, params: Optional[dict] = None) -> int:
        with self.lock:
            self.next_id += 1
            self.conn.send_text(json.dumps({"id": self.next_id, "method": method, "params": params or {}}))
            return self.next_id

    def _read(self):
        try:
            while not self.closed:
                text = self.conn.recv_text(timeout=0.5)
                if text is None:
                    continue
                m = _parse(text)
                if m and "method" in m:
                    self.on_event(m["method"], m.get("params") or {})
        except (WSClosed, OSError):
            self.closed = True

    def close(self):
        self.closed = True
        self.conn.close()


class CDPSource(_QueueSource):
    """Reads the game socket's frames through DevTools ``Network`` events (no page script, nothing injected)."""

    def __init__(self, port: int = CDP_PORT, clock=time.monotonic, connect=True):
        super().__init__(clock)
        self.port = port
        self.game_ids = set()
        self.cdp: Optional[CDPConnection] = None
        if connect:
            self.connect()

    def connect(self):
        t = pick_target(cdp_targets(self.port))
        if t is None:
            self.status = "no IQOS CLUB tab in the debug Chrome"
            raise ConnectionError(self.status)
        self.cdp = CDPConnection(t["webSocketDebuggerUrl"], self.handle)
        self.cdp.call("Network.enable")
        self.status = "DevTools connected"
        self.meta["url"] = t.get("url")

    def handle(self, method: str, p: dict):
        """DevTools event -> queue (public for tests)."""
        if method == "Network.webSocketCreated":
            if GAME_SOCKET_HOST in p.get("url", ""):
                self.game_ids.add(p.get("requestId"))
            return
        if method in ("Network.webSocketFrameReceived", "Network.webSocketFrameSent"):
            if p.get("requestId") not in self.game_ids:
                return
            r = p.get("response") or {}
            if r.get("opcode", 1) != 1:
                return
            ts = p.get("timestamp")
            self._push(method.endswith("Sent"), r.get("payloadData"), ts * 1000.0 if ts else None)
        elif method == "Network.webSocketClosed":
            self.game_ids.discard(p.get("requestId"))

    def close(self):
        if self.cdp:
            self.cdp.close()


# -- replay / recording --------------------------------------------------------------------------------------------
class ReplaySource:
    """A JSONL stream: {"at": s, "out": bool, "msg": {...}} per line (``Recorder``'s format). ``poll`` returns
    everything (offline); ``events()`` iterates."""
    observes_outgoing = True

    def __init__(self, lines: Iterable[str]):
        self._ev = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not isinstance(r, dict) or not isinstance(r.get("msg"), dict):
                continue                        # the recorder's key / note lines
            self._ev.append(Event(float(r["at"]), bool(r.get("out")), r["msg"], r.get("page_ms")))
        self.status = "replay"

    def events(self):
        return iter(self._ev)

    def poll(self, timeout: float = 0.0):
        out, self._ev = self._ev, []
        return out


class Recorder:
    """Writes every event (and every key) of a script-mode run as JSONL for later analysis."""

    def __init__(self, path):
        # fix1: line-buffered, so a live recording shows its frames at once (a block-buffered file read 0 bytes for
        # its first 8 KB and looked like "no frames")
        self.f = open(path, "a", encoding="utf-8", buffering=1)

    def event(self, e: Event):
        self.f.write(json.dumps({"at": round(e.at, 4), "out": e.outgoing, "page_ms": e.page_ms, "msg": e.msg},
                                separators=(",", ":")) + "\n")

    def key(self, letter: str, at: float, reason: str = ""):
        self.f.write(json.dumps({"at": round(at, 4), "key": letter, "why": reason[:160]}, separators=(",", ":"))
                     + "\n")

    def note(self, at: float, what: str, **fields):
        """v19.11: a bot-side event (the restart-gate verdict, an auto-restart click)."""
        self.f.write(json.dumps({"at": round(at, 4), "note": what, **fields}, separators=(",", ":"), default=str)
                     + "\n")

    def close(self):
        self.f.close()


# -- keys ----------------------------------------------------------------------------------------------------------
KEYS = {"u": ("ArrowUp", 38), "d": ("ArrowDown", 40), "l": ("ArrowLeft", 37), "r": ("ArrowRight", 39)}


def cdp_key_events(letter: str):
    """The two Input.dispatchKeyEvent parameter sets (down, up) for an arrow key."""
    key, code = KEYS[letter]
    base = {"key": key, "code": key, "windowsVirtualKeyCode": code, "nativeVirtualKeyCode": code}
    return dict(base, type="rawKeyDown"), dict(base, type="keyUp")


class _SerialSender:
    """Taps run one at a time on a worker thread (key-up before the next key-down: the client polls ``isDown``
    each frame with priority left > right > up > down, so two held arrows would hide the later one).

    ``_down_up`` returns only after the key's hold (fix1: the native tap is non-blocking, see NativeKeySender), and
    False when the key was not delivered (``failed`` counts those; ``last_failed_at`` monotonic)."""

    def __init__(self, hold_s: float):
        self.hold_s = hold_s
        self.q: "queue.Queue[Optional[str]]" = queue.Queue()
        self.sent = 0
        self.failed = 0
        self.last_failed_at: Optional[float] = None
        threading.Thread(target=self._run, name="direct-keys", daemon=True).start()

    def tap(self, letter: str) -> None:
        if letter in KEYS:
            self.q.put(letter)

    def _run(self):
        while True:
            letter = self.q.get()
            if letter is None:
                return
            try:
                ok = self._down_up(letter)
            except Exception:
                ok = False
            if ok is False:
                self.failed += 1
                self.last_failed_at = time.monotonic()
            else:
                self.sent += 1

    def close(self):
        self.q.put(None)


class CDPKeySender(_SerialSender):
    HOLD_S = 0.05            # >= 2 animation frames at 60 Hz: the game reads isDown once per frame

    def __init__(self, cdp: CDPConnection, hold_s: float = HOLD_S):
        self.cdp = cdp
        super().__init__(hold_s)

    def _down_up(self, letter):
        down, up = cdp_key_events(letter)
        self.cdp.call("Input.dispatchKeyEvent", down)
        time.sleep(self.hold_s)
        self.cdp.call("Input.dispatchKeyEvent", up)


class NativeKeySender(_SerialSender):
    """The vision bot's keystroke path (native.DesktopIO.tap with the Snake hold).

    fix1: DesktopIO.tap(hold=...) returns at once (a timer posts the key-up) and releases any arrow still held
    before it presses the next one. The planner's turn pairs come 2-3 ms apart (an item event, then the tick of the
    same server step), so the first key was down for ~2 ms, between two animation frames: the game never saw it and
    dropped the second as a reversal (live 20261217T225433: 4 of 4 pairs lost, one death). The worker now waits out
    the hold (plus GAP_S) before the next key, as CDPKeySender always did."""
    NAMES = {"u": "up", "d": "down", "l": "left", "r": "right"}
    GAP_S = 0.005

    def __init__(self, io, hold_s: Optional[float] = None):
        from .. import dispatch
        self.io = io
        super().__init__(dispatch.FLOW_KEY_HOLD_S if hold_s is None else hold_s)

    def _down_up(self, letter):
        from ..dispatch import flow_tap
        from ..model import Direction
        t0 = time.monotonic()
        ok = flow_tap(self.io, Direction(self.NAMES[letter]), "flow", self.hold_s)
        rest = self.hold_s + self.GAP_S - (time.monotonic() - t0)
        if rest > 0:
            time.sleep(rest)
        return ok is not False
