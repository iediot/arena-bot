"""A minimal RFC 6455 WebSocket codec on the standard library (no new dependency).

Used by script mode for two local links only:

* the CDP client (``cdp.py``): this process -> Chrome's DevTools socket on 127.0.0.1;
* the extension bridge server (``bridge.py``): the unpacked extension -> this process on 127.0.0.1.

Text and close frames, client masking, fragmented messages and ping/pong are handled. Nothing here talks to the
game's own server: the game socket is only ever observed inside the browser.
"""
from __future__ import annotations

import base64
import hashlib
import os
import socket
import struct
from typing import Optional, Tuple

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
OP_CONT, OP_TEXT, OP_BIN, OP_CLOSE, OP_PING, OP_PONG = 0x0, 0x1, 0x2, 0x8, 0x9, 0xA
MAX_MESSAGE = 16 * 1024 * 1024


class WSClosed(Exception):
    pass


def accept_key(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")


def encode_frame(payload: bytes, opcode: int = OP_TEXT, mask: bool = False) -> bytes:
    head = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    mbit = 0x80 if mask else 0
    if n < 126:
        head.append(mbit | n)
    elif n < 1 << 16:
        head.append(mbit | 126)
        head += struct.pack("!H", n)
    else:
        head.append(mbit | 127)
        head += struct.pack("!Q", n)
    if mask:
        key = os.urandom(4)
        head += key
        payload = bytes(b ^ key[i & 3] for i, b in enumerate(payload))
    return bytes(head) + payload


class FrameReader:
    """Incremental frame parser: ``feed(bytes)`` then ``next()`` -> (opcode, payload) or None."""

    def __init__(self):
        self.buf = bytearray()
        self._frag_op: Optional[int] = None
        self._frag = bytearray()

    def feed(self, data: bytes) -> None:
        self.buf += data

    def _frame(self) -> Optional[Tuple[bool, int, bytes]]:
        b = self.buf
        if len(b) < 2:
            return None
        fin, op = bool(b[0] & 0x80), b[0] & 0x0F
        masked, n = bool(b[1] & 0x80), b[1] & 0x7F
        i = 2
        if n == 126:
            if len(b) < 4:
                return None
            n = struct.unpack("!H", bytes(b[2:4]))[0]
            i = 4
        elif n == 127:
            if len(b) < 10:
                return None
            n = struct.unpack("!Q", bytes(b[2:10]))[0]
            i = 10
        if n > MAX_MESSAGE:
            raise WSClosed("frame too large")
        key = b""
        if masked:
            if len(b) < i + 4:
                return None
            key = bytes(b[i:i + 4])
            i += 4
        if len(b) < i + n:
            return None
        payload = bytes(b[i:i + n])
        del b[:i + n]
        if masked:
            payload = bytes(x ^ key[j & 3] for j, x in enumerate(payload))
        return fin, op, payload

    def next(self) -> Optional[Tuple[int, bytes]]:
        while True:
            f = self._frame()
            if f is None:
                return None
            fin, op, payload = f
            if op >= 0x8:                       # control frames are never fragmented
                return op, payload
            if op == OP_CONT:
                if self._frag_op is None:
                    continue
                self._frag += payload
                if fin:
                    op, payload = self._frag_op, bytes(self._frag)
                    self._frag_op, self._frag = None, bytearray()
                    return op, payload
                continue
            if not fin:
                self._frag_op, self._frag = op, bytearray(payload)
                continue
            return op, payload


def _read_http_head(sock: socket.socket, limit: int = 65536) -> Tuple[bytes, bytes]:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            raise WSClosed("closed during handshake")
        data += chunk
        if len(data) > limit:
            raise WSClosed("handshake too large")
    head, rest = data.split(b"\r\n\r\n", 1)
    return head, rest


def _headers(head: bytes) -> Tuple[str, dict]:
    lines = head.decode("latin-1").split("\r\n")
    hdr = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            hdr[k.strip().lower()] = v.strip()
    return lines[0], hdr


class WSConn:
    """One open WebSocket on a connected socket (either side)."""

    def __init__(self, sock: socket.socket, client: bool, rest: bytes = b""):
        self.sock, self.client = sock, client
        self.reader = FrameReader()
        if rest:
            self.reader.feed(rest)
        self.closed = False

    def send_text(self, text: str) -> None:
        self.sock.sendall(encode_frame(text.encode("utf-8"), OP_TEXT, mask=self.client))

    def close(self) -> None:
        """Send a close frame (unless the peer's close / EOF was already seen) and always close the socket.
        fix1: after the peer closed, ``closed`` was already True and the socket was never closed: the bridge's side of
        every extension disconnect stayed in CLOSE_WAIT."""
        if not self.closed:
            self.closed = True
            try:
                self.sock.sendall(encode_frame(b"", OP_CLOSE, mask=self.client))
            except OSError:
                pass
        try:
            self.sock.close()
        except OSError:
            pass

    def recv_text(self, timeout: Optional[float] = None) -> Optional[str]:
        """The next text message, None on timeout. Raises WSClosed when the peer closes."""
        self.sock.settimeout(timeout)
        while True:
            m = self.reader.next()
            if m is not None:
                op, payload = m
                if op == OP_TEXT:
                    return payload.decode("utf-8", "replace")
                if op == OP_PING:
                    self.sock.sendall(encode_frame(payload, OP_PONG, mask=self.client))
                    continue
                if op == OP_CLOSE:
                    self.closed = True
                    raise WSClosed("peer closed")
                continue
            try:
                chunk = self.sock.recv(65536)
            except socket.timeout:
                return None
            if not chunk:
                self.closed = True
                raise WSClosed("eof")
            self.reader.feed(chunk)


def client_connect(host: str, port: int, path: str, timeout: float = 5.0, origin: Optional[str] = None) -> WSConn:
    """Open a client WebSocket (no TLS: local DevTools only)."""
    sock = socket.create_connection((host, port), timeout=timeout)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    req = (f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
           + (f"Origin: {origin}\r\n" if origin else "") + "\r\n")
    sock.sendall(req.encode("ascii"))
    head, rest = _read_http_head(sock)
    status, hdr = _headers(head)
    if " 101 " not in status + " " or hdr.get("sec-websocket-accept") != accept_key(key):
        sock.close()
        raise WSClosed(f"handshake refused: {status}")
    return WSConn(sock, client=True, rest=rest)


def server_handshake(sock: socket.socket, allowed_origins=None) -> Tuple[WSConn, str, dict]:
    """Answer a client's upgrade on an accepted socket. ``allowed_origins``: None = any, else a predicate or a
    collection of Origin values (anything else gets 403). Returns (conn, request path, headers)."""
    head, rest = _read_http_head(sock)
    line, hdr = _headers(head)
    parts = line.split(" ")
    path = parts[1] if len(parts) > 1 else "/"
    origin = hdr.get("origin", "")
    ok = True
    if allowed_origins is not None:
        ok = allowed_origins(origin) if callable(allowed_origins) else origin in allowed_origins
    if not ok or hdr.get("upgrade", "").lower() != "websocket" or "sec-websocket-key" not in hdr:
        sock.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        sock.close()
        raise WSClosed(f"refused origin {origin!r}")
    resp = ("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept_key(hdr['sec-websocket-key'])}\r\n\r\n")
    sock.sendall(resp.encode("ascii"))
    return WSConn(sock, client=False, rest=rest), path, hdr
