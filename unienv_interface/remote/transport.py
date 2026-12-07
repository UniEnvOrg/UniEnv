"""Frame transports: TCP and Unix stream sockets, WebSocket, and in-memory pairs.

Addresses are URLs: ``tcp://host:port``, ``unix:///path/to.sock`` and
``ws://host:port``. Port ``0`` picks a free port. Every transport sends one
frame per :meth:`Transport.send` (thread-safe) and returns
``(json, buffers)`` from :meth:`Transport.recv` (one reader thread).
"""

from __future__ import annotations

import logging
import math
import os
import select
import socket
import stat
import struct
import time
from queue import SimpleQueue
from threading import Condition, Lock, Thread
from typing import Any, Callable, List, Optional, Sequence, Tuple
from urllib.parse import urlsplit

import numpy as np

from .wire import DEFAULT_MAX_FRAME_SIZE, WireError, read_header, split

__all__ = ["Transport", "StreamTransport", "MemoryTransport", "WebSocketTransport", "connect", "listen",
           "parse_address"]

_MAX_IOV = 512
_ACCEPT_RETRY_DELAY = 0.05  # seconds between retries after a failed accept()
_log = logging.getLogger(__name__)
_NONBLOCKING_SEND = hasattr(socket, "MSG_DONTWAIT") and hasattr(select, "poll")
Frame = Tuple[Any, List[Any]]


class Transport:
    """A reliable, ordered connection carrying whole frames."""

    max_frame_size: int = DEFAULT_MAX_FRAME_SIZE
    #: Send timeout in seconds; ``None`` waits forever. On expiry the connection is closed
    #: and :meth:`send` raises ``TimeoutError``. For streams (on platforms with ``MSG_DONTWAIT``
    #: and ``poll``) this bounds time without progress; for WebSockets it bounds the entire send,
    #: excluding time waiting for another send on the same transport.
    send_timeout: Optional[float] = None

    def send(self, parts: Sequence[Any], size: int) -> None:
        """Send the frame ``parts`` (``size`` bytes in total). Thread-safe."""
        raise NotImplementedError

    def recv(self) -> Frame:
        """Block for the next frame; raise ``ConnectionError`` once closed."""
        raise NotImplementedError

    def close(self) -> None:
        """Close the connection, unblocking ``recv`` (idempotent)."""
        raise NotImplementedError


class StreamTransport(Transport):
    """Frames over a connected stream socket; each frame goes out in one ``sendmsg``."""

    def __init__(self, sock: socket.socket, max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> None:
        self.sock, self.max_frame_size = sock, max_frame_size
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._file = sock.makefile("rb", buffering=1 << 16)
        self._send_lock = Lock()
        self._closed = False

    def send(self, parts: Sequence[Any], size: int) -> None:
        if len(parts) > _MAX_IOV:
            parts = [b"".join(parts)]
        with self._send_lock:
            if self._closed:
                raise ConnectionError("Connection closed")
            if self.send_timeout is not None and _NONBLOCKING_SEND:
                try:
                    self._send_with_timeout(parts, self.send_timeout)
                except TimeoutError:
                    self.close()
                    raise
                return
            sent = self.sock.sendmsg(parts)
            if sent < size:  # partial write: send the rest part by part
                for part in parts:
                    view = memoryview(part).cast("B")
                    if sent >= len(view):
                        sent -= len(view)
                        continue
                    self.sock.sendall(view[sent:])
                    sent = 0

    def _send_with_timeout(self, parts: Sequence[Any], timeout: float) -> None:
        """Send without blocking for more than ``timeout`` seconds without progress."""
        views = [view for view in (memoryview(part).cast("B") for part in parts) if len(view)]
        poller = None
        while views:
            try:
                sent = self.sock.sendmsg(views, (), socket.MSG_DONTWAIT)
            except (BlockingIOError, InterruptedError):
                sent = 0
            if sent:
                while sent:
                    if sent >= len(views[0]):
                        sent -= len(views.pop(0))
                    else:
                        views[0], sent = views[0][sent:], 0
                continue
            if poller is None:
                poller = select.poll()
                poller.register(self.sock, select.POLLOUT)
            if not poller.poll(timeout * 1000):
                raise TimeoutError(f"The peer has read nothing for {timeout} s")

    def _read_into(self, buffer: Any) -> None:
        view = memoryview(buffer).cast("B")
        while view:
            count = self._file.readinto(view)
            if not count:
                raise ConnectionError("Connection closed by peer")
            view = view[count:]

    def _read(self, size: int) -> bytes:
        data = self._file.read(size)
        if len(data) < size:
            raise ConnectionError("Connection closed by peer")
        return data

    def recv(self) -> Frame:
        try:
            count, length = read_header(self._read(8), self.max_frame_size)
            overhead = 8 + 8 * count + length
            if overhead > self.max_frame_size:
                raise WireError(f"Frame exceeds the {self.max_frame_size}-byte limit")
            sizes = struct.unpack(f"<{count}Q", self._read(8 * count)) if count else ()
            if overhead + sum(sizes) > self.max_frame_size:
                raise WireError(f"Frame exceeds the {self.max_frame_size}-byte limit")
            document = self._read(length)
            buffers = []
            for size in sizes:
                buffer = np.empty(size, np.uint8)  # writable; not zero-filled
                self._read_into(buffer)
                buffers.append(buffer)
            return document, buffers
        except (OSError, ValueError) as exc:
            self._file.close()
            if self._closed:
                raise ConnectionError("Connection closed") from None
            if isinstance(exc, (ConnectionError, WireError)):
                raise
            raise ConnectionError(str(exc)) from exc

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


class _Queue:
    def __init__(self) -> None:
        self.items: SimpleQueue = SimpleQueue()
        self.closed = False


class MemoryTransport(Transport):
    """In-process pair (tests); frames are copied, as on a real connection."""

    def __init__(self, incoming: _Queue, outgoing: _Queue, max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> None:
        self._incoming, self._outgoing, self.max_frame_size = incoming, outgoing, max_frame_size

    @classmethod
    def pair(cls, max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> Tuple[MemoryTransport, MemoryTransport]:
        left, right = _Queue(), _Queue()
        return cls(left, right, max_frame_size), cls(right, left, max_frame_size)

    def send(self, parts: Sequence[Any], size: int) -> None:
        if self._outgoing.closed:
            raise ConnectionError("Connection closed")
        self._outgoing.items.put(bytearray(b"".join(parts)))

    def recv(self) -> Frame:
        data = self._incoming.items.get()
        if data is None:
            raise ConnectionError("Connection closed")
        return split(data, self.max_frame_size)

    def close(self) -> None:
        for queue in (self._incoming, self._outgoing):
            if not queue.closed:
                queue.closed = True
                queue.items.put(None)


class WebSocketTransport(Transport):
    """One frame per binary WebSocket message (requires ``websockets``)."""

    def __init__(self, connection: Any, max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> None:
        self.connection, self.max_frame_size = connection, max_frame_size
        self._send_lock = Lock()
        self._send_condition = Condition()
        self._send_deadline: Optional[float] = None
        self._send_expired = False
        self._watching = False
        self._closed = False

    def _watch_sends(self) -> None:
        # websockets.sync.send has no timeout. Don't set a socket timeout: the
        # library's independent reader (including its control frames) shares it.
        with self._send_condition:
            while not self._closed:
                if self._send_deadline is None:
                    self._send_condition.wait()
                    continue
                remaining = self._send_deadline - time.monotonic()
                if remaining > 0:
                    self._send_condition.wait(remaining)
                    continue
                self._send_expired = self._closed = True
                try:
                    # A graceful close would need the lock held by the blocked send.
                    # Shutdown interrupts both I/O directions; websockets then cleans up.
                    self.connection.socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def send(self, parts: Sequence[Any], size: int) -> None:
        from websockets.exceptions import ConnectionClosed
        with self._send_lock:
            timeout = self.send_timeout
            if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
                raise ValueError("send_timeout must be finite and positive or None")
            with self._send_condition:
                if self._closed:
                    raise ConnectionError("Connection closed")
                if timeout is not None:
                    if not self._watching:
                        Thread(target=self._watch_sends, name="unienv-remote-ws-send", daemon=True).start()
                        self._watching = True
                    self._send_deadline = time.monotonic() + timeout
                    self._send_condition.notify()
            try:
                self.connection.send([memoryview(p).cast("B") for p in parts] if size > 65536 else b"".join(parts))
            except ConnectionClosed as exc:
                raise ConnectionError(str(exc)) from None
            finally:
                if timeout is not None:
                    with self._send_condition:
                        self._send_deadline = None
                        self._send_condition.notify()
                        if self._send_expired:
                            raise TimeoutError(f"WebSocket send exceeded {timeout} s") from None

    def recv(self) -> Frame:
        from websockets.exceptions import ConnectionClosed
        try:
            message = self.connection.recv()
        except ConnectionClosed as exc:
            raise ConnectionError(str(exc)) from None
        if not isinstance(message, bytes):
            raise WireError("Expected a binary WebSocket message")
        return split(bytearray(message), self.max_frame_size)

    def close(self) -> None:
        try:
            self.connection.close()
        finally:
            with self._send_condition:
                self._closed = True
                self._send_condition.notify()


def parse_address(address: str) -> Tuple[str, str, Optional[int]]:
    """Return ``(scheme, host or path, port)`` for a transport URL."""
    parts = urlsplit(address)
    if parts.scheme == "unix":
        path = parts.netloc + parts.path
        if not path:
            raise ValueError(f"Missing socket path in {address!r}")
        return "unix", path, None
    if parts.scheme in ("tcp", "ws"):
        if parts.hostname is None or parts.port is None:
            raise ValueError(f"Expected {parts.scheme}://host:port, got {address!r}")
        return parts.scheme, parts.hostname, parts.port
    raise ValueError(f"Unsupported address {address!r}; use tcp://, unix:// or ws://")


def _format(scheme: str, host: str, port: int) -> str:
    return f"{scheme}://{'[' + host + ']' if ':' in host else host}:{port}"


def connect(address: str, *, timeout: Optional[float] = 10.0,
            max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> Transport:
    """Open a client transport to ``address``."""
    scheme, host, port = parse_address(address)
    if scheme == "ws":
        from websockets.sync.client import connect as ws_connect
        connection = ws_connect(address, max_size=max_frame_size, compression=None, open_timeout=timeout,
                                close_timeout=1, proxy=None)
        return WebSocketTransport(connection, max_frame_size)
    if scheme == "tcp":
        sock = socket.create_connection((host, port), timeout=timeout)
    else:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(host)
        except OSError:
            sock.close()
            raise
    sock.settimeout(None)
    return StreamTransport(sock, max_frame_size)


class Listener:
    """A background accept loop; ``close`` stops accepting (open connections stay)."""

    address: str

    def close(self) -> None:
        raise NotImplementedError


class _SocketListener(Listener):
    def __init__(self, sock: socket.socket, address: str, on_connect: Callable[[Transport], None],
                 max_frame_size: int, path: Optional[str] = None) -> None:
        self.sock, self.address, self.path = sock, address, path
        self._on_connect, self._max_frame_size = on_connect, max_frame_size
        self._closed = False
        self._thread = Thread(target=self._accept, name="unienv-remote-accept", daemon=True)
        self._thread.start()

    def _accept(self) -> None:
        while True:
            try:
                connection, _ = self.sock.accept()
            except OSError as exc:
                if self._closed:
                    return
                # A transient failure (EMFILE, ENOBUFS, ECONNABORTED, ...) must not stop the listener.
                _log.warning("Accepting a connection on %s failed: %s", self.address, exc)
                time.sleep(_ACCEPT_RETRY_DELAY)
                continue
            if self._closed:
                connection.close()
                return
            try:
                self._on_connect(StreamTransport(connection, self._max_frame_size))
            except Exception:
                _log.exception("Setting up a connection on %s failed", self.address)
                connection.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self._thread.join()
        if self.path is not None:
            try:
                os.unlink(self.path)
            except OSError:
                pass


class _WebSocketListener(Listener):
    def __init__(self, host: str, port: int, serve_connection: Callable[[Transport], None],
                 max_frame_size: int) -> None:
        from websockets.sync.server import serve

        def handler(connection: Any) -> None:
            serve_connection(WebSocketTransport(connection, max_frame_size))

        self._server = serve(handler, host, port, max_size=max_frame_size, compression=None, close_timeout=1)
        bound = self._server.socket.getsockname()
        self.address = _format("ws", host, bound[1])
        self._thread = Thread(target=self._server.serve_forever, name="unienv-remote-ws", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._thread.join()


def listen(address: str, *, on_connect: Callable[[Transport], None], serve_connection: Callable[[Transport], None],
           max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> Listener:
    """Start accepting connections on ``address``.

    Stream connections are handed to ``on_connect`` (which must not block);
    WebSocket connections run ``serve_connection`` on the library's handler thread.
    """
    scheme, host, port = parse_address(address)
    if scheme == "ws":
        return _WebSocketListener(host, port, serve_connection, max_frame_size)
    if scheme == "tcp":
        family = socket.AF_INET6 if ":" in host else socket.AF_INET  # an IPv6 literal, e.g. tcp://[::1]:7000
        sock = socket.create_server((host, port), family=family)
        return _SocketListener(sock, _format("tcp", host, sock.getsockname()[1]), on_connect, max_frame_size)
    if os.path.exists(host) and stat.S_ISSOCK(os.stat(host).st_mode):
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(host)
        except OSError:
            os.unlink(host)  # stale socket file left by an earlier server
        else:
            raise OSError(f"Another server is listening on {host}")
        finally:
            probe.close()
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.bind(host)
        sock.listen()
    except OSError:
        sock.close()
        raise
    return _SocketListener(sock, "unix://" + host, on_connect, max_frame_size, path=host)
