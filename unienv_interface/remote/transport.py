"""Frame transports: TCP and Unix stream sockets, WebSocket, and in-memory pairs.

Addresses are URLs: ``tcp://host:port``, ``unix:///path/to.sock`` and
``ws://host:port``. Port ``0`` picks a free port. Every transport sends one
frame per :meth:`Transport.send` (thread-safe) and returns
``(json, buffers)`` from :meth:`Transport.recv` (one reader thread).
"""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import select
import socket
import stat
import struct
import time
from queue import SimpleQueue
from threading import Lock, Thread, local
from typing import Any, Callable, List, Optional, Sequence, Tuple, TYPE_CHECKING
from urllib.parse import urlsplit

import numpy as np

from .wire import DEFAULT_MAX_FRAME_SIZE, FrameBuffers, WireError, read_header, split

if TYPE_CHECKING:
    from .lossless import LinkTuner

__all__ = ["Transport", "StreamTransport", "MemoryTransport", "WebSocketTransport", "connect", "listen",
           "parse_address"]

_MAX_IOV = 512
_SMALL_FRAME_BYTES = 64 * 1024
_ACCEPT_RETRY_DELAY = 0.05  # seconds between retries after a failed accept()
_log = logging.getLogger(__name__)
_NONBLOCKING_SEND = (hasattr(socket, "MSG_DONTWAIT") and hasattr(select, "poll")
                     and hasattr(socket.socket, "sendmsg"))
_send_timeout_warning_lock = Lock()
_warned_unsupported_send_timeout = False
Frame = Tuple[Any, List[Any]]


def _normalize_send_timeout(value: Optional[float]) -> Optional[float]:
    if value is None or value == math.inf:
        return None
    if isinstance(value, (bool, np.bool_)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"send_timeout must be positive, infinity, or None, got {value!r}")
    return value


def _check_send_timeout_supported(timeout: Optional[float], *, socket_supported: bool = True) -> None:
    global _warned_unsupported_send_timeout
    if timeout is None or (_NONBLOCKING_SEND and socket_supported):
        return
    with _send_timeout_warning_lock:
        if _warned_unsupported_send_timeout:
            return
        _warned_unsupported_send_timeout = True
    _log.warning("send_timeout is set but cannot be enforced on this platform or socket")


class _SendIdleTimeout(TimeoutError):
    """Distinguish socket write timeouts from websockets' own close deadlines."""


def _send_with_timeout(sock: socket.socket, parts: Sequence[Any], timeout: float) -> None:
    """Send without blocking for more than ``timeout`` seconds without progress."""
    views = [view for view in (memoryview(part).cast("B") for part in parts) if len(view)]
    poller = None
    while views:
        try:
            sent = sock.sendmsg(views, (), socket.MSG_DONTWAIT)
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
            poller.register(sock, select.POLLOUT)
        if not poller.poll(timeout * 1000):
            raise _SendIdleTimeout(f"The peer has read nothing for {timeout} s")


def _non_loopback(sock: Optional[socket.socket]) -> bool:
    if sock is None or sock.family not in (socket.AF_INET, socket.AF_INET6):
        return False
    try:
        peer = ipaddress.ip_address(sock.getpeername()[0])
    except (OSError, ValueError):
        return False
    if isinstance(peer, ipaddress.IPv6Address) and peer.ipv4_mapped is not None:
        peer = peer.ipv4_mapped
    return not peer.is_loopback


class Transport:
    """A reliable, ordered connection carrying whole frames."""

    max_frame_size: int = DEFAULT_MAX_FRAME_SIZE
    _send_timeout: Optional[float] = None
    _codec_link: Optional[LinkTuner] = None
    _exact_sizes: bool = False

    @property
    def send_timeout(self) -> Optional[float]:
        """Seconds without write progress before ``send`` closes the connection and raises
        ``TimeoutError``. ``None`` or positive infinity disables the timeout. Supported on
        plain sockets with ``MSG_DONTWAIT``, ``sendmsg`` and ``poll`` (Linux, macOS).
        """
        return self._send_timeout

    @send_timeout.setter
    def send_timeout(self, value: Optional[float]) -> None:
        self._send_timeout = _normalize_send_timeout(value)

    @property
    def non_loopback(self) -> bool:
        """Whether this transport has a connected non-loopback IP peer."""
        return False

    def send(self, parts: Sequence[Any], size: int) -> None:
        """Send the frame ``parts`` (``size`` bytes in total). Thread-safe."""
        raise NotImplementedError

    def recv(self) -> Frame:
        """Block for the next frame; raise ``ConnectionError`` once closed."""
        raise NotImplementedError

    def close(self) -> None:
        """Close the connection, unblocking ``recv`` (idempotent)."""
        raise NotImplementedError


class _StreamTiming:
    """Sum time in socket reads, not time processing frames on the reader."""

    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.measure = False
        self.elapsed = 0.0
        self.first = True

    def readinto(self, buffer: Any) -> int:
        if not self.measure:
            return self.sock.recv_into(buffer)
        if self.first:
            self.first = False
            # Exclude the idle wait but don't prefetch a whole block outside
            # the measurement. Once the first byte arrives, time wire reads.
            return self.sock.recv_into(buffer, 1)
        start = time.monotonic()
        count = self.sock.recv_into(buffer)
        self.elapsed += time.monotonic() - start
        return count


class StreamTransport(Transport):
    """Frames over a connected stream socket; each frame goes out in one ``sendmsg``."""

    @property
    def non_loopback(self) -> bool:
        return _non_loopback(self.sock)

    def __init__(self, sock: socket.socket, max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> None:
        self.sock, self.max_frame_size = sock, max_frame_size
        if sock.family in (socket.AF_INET, socket.AF_INET6):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._file = sock.makefile("rb", buffering=1 << 16)
        self._measured_reader: Optional[_StreamTiming] = None
        self._send_lock = Lock()
        self._closed = False

    @Transport.send_timeout.setter
    def send_timeout(self, value: Optional[float]) -> None:
        self._send_timeout = _normalize_send_timeout(value)
        _check_send_timeout_supported(self._send_timeout)

    def send(self, parts: Sequence[Any], size: int) -> None:
        if len(parts) > _MAX_IOV:
            parts = [b"".join(parts)]
        with self._send_lock:
            if self._closed:
                raise ConnectionError("Connection closed")
            timeout = self.send_timeout
            if timeout is not None and _NONBLOCKING_SEND:
                try:
                    _send_with_timeout(self.sock, parts, timeout)
                except TimeoutError as exc:
                    self.close()
                    raise TimeoutError(str(exc)) from None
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
            link = self._codec_link
            if link is not None and self._measured_reader is None:
                # Keep the existing BufferedReader (including any prefetched
                # frames). It was created over this SocketIO object.
                original = self._file.raw
                measured = self._measured_reader = _StreamTiming(self.sock)
                original.readinto = measured.readinto
            measured = self._measured_reader
            if measured is not None:
                measured.measure = link is not None
                measured.elapsed, measured.first = 0.0, True
            count, length = read_header(self._read(8), self.max_frame_size)
            overhead = 8 + 8 * count + length
            if overhead > self.max_frame_size:
                raise WireError(f"Frame exceeds the {self.max_frame_size}-byte limit")
            sizes = struct.unpack(f"<{count}Q", self._read(8 * count)) if count else ()
            total = overhead + sum(sizes)
            if total > self.max_frame_size:
                raise WireError(f"Frame exceeds the {self.max_frame_size}-byte limit")
            if count and total < _SMALL_FRAME_BYTES:
                body = bytearray(total - 8 - 8 * count)
                self._read_into(body)
                view = memoryview(body)
                offset = length
                buffers = FrameBuffers(overhead) if link is not None or self._exact_sizes else []
                for size in sizes:
                    part = view[offset:offset + size]
                    # The malloc-backed body is aligned, but the JSON and
                    # earlier attachments can leave this slice unaligned.
                    buffers.append(np.frombuffer(part, np.uint8).copy() if size and offset % 8 else part)
                    offset += size
                if link is not None:
                    link.observe(total, measured.elapsed)
                return bytes(view[:length]), buffers
            document = self._read(length)
            buffers = FrameBuffers(overhead) if link is not None or self._exact_sizes else []
            for size in sizes:
                buffer = np.empty(size, np.uint8)  # writable; not zero-filled
                self._read_into(buffer)
                buffers.append(buffer)
            if link is not None:
                link.observe(total, measured.elapsed)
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


class _WebSocketTiming:
    """Track delivered socket bytes without including time blocked before a message."""

    def __init__(self) -> None:
        self.started = 0.0
        self.size = 0
        self.link: Optional[LinkTuner] = None

    def read(self) -> None:
        if not self.started:
            # Called once data arrives, not when a recv starts blocking.
            self.started = time.monotonic()

    def fragment(self, size: int, final: bool) -> None:
        link = self.link
        if link is None:
            return
        self.size += size
        if final:
            if self.started:
                link.observe(self.size, time.monotonic() - self.started)
            self.started = 0.0
            self.size = 0


class _WebSocketSocket:
    """A socket facade for receive timestamps and WebSocket write-idle limits."""

    def __init__(self, sock: socket.socket, timing: Optional[_WebSocketTiming] = None) -> None:
        self._sock = sock
        self._timing = timing
        self.send_timeout: Optional[float] = None
        self.sending = local()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)

    def recv(self, size: int) -> bytes:
        data = self._sock.recv(size)
        if data and self._timing is not None and self._timing.link is not None:
            self._timing.read()
        return data

    def sendall(self, data: Any) -> None:
        timeout = self.send_timeout
        if timeout is None:
            self._sock.sendall(data)
        else:
            try:
                _send_with_timeout(self._sock, (data,), timeout)
            except _SendIdleTimeout as exc:
                # For fragmented messages websockets can replace the original
                # exception while cleaning up the connection. Keep it for send().
                self.sending.error = exc
                raise


class WebSocketTransport(Transport):
    """One frame per binary WebSocket message (requires ``websockets``)."""

    @property
    def non_loopback(self) -> bool:
        return _non_loopback(self.connection.socket)

    def __init__(self, connection: Any, max_frame_size: int = DEFAULT_MAX_FRAME_SIZE) -> None:
        self.connection, self.max_frame_size = connection, max_frame_size
        self._send_lock = Lock()
        self._closed = False
        self._socket: Optional[_WebSocketSocket] = None
        sock = connection.socket
        self._timing = _WebSocketTiming()
        if sock is not None:
            try:
                from ssl import SSLSocket
            except ImportError:  # Python built without TLS support.
                is_tls = False
            else:
                is_tls = isinstance(sock, SSLSocket)
            connection.socket = _WebSocketSocket(sock, self._timing)
            if _NONBLOCKING_SEND and not is_tls:
                # Also bound library writes (e.g. pongs) on the receive thread.
                # Don't alter blocking mode or enforce idle deadlines on TLS.
                self._socket = connection.socket

    @property
    def _codec_link(self) -> Optional[LinkTuner]:
        return self._timing.link

    @_codec_link.setter
    def _codec_link(self, link: Optional[LinkTuner]) -> None:
        self._timing.link = link
        if link is not None and not hasattr(self, "_process_event"):
            from websockets.frames import DATA_OPCODES, Frame

            process_event = self._process_event = self.connection.process_event
            timing = self._timing

            def measured_event(event):
                # Timestamp fragments on the WebSocket reader, before the
                # assembler wakes the RPC reader. Keep its normal recv path.
                if isinstance(event, Frame) and event.opcode in DATA_OPCODES:
                    timing.fragment(len(event.data), event.fin)
                elif not timing.size:
                    # A stand-alone control message is not the start of a data sample.
                    timing.started = 0.0
                process_event(event)

            self.connection.process_event = measured_event

    @Transport.send_timeout.setter
    def send_timeout(self, value: Optional[float]) -> None:
        timeout = self._send_timeout = _normalize_send_timeout(value)
        if self._socket is not None:
            self._socket.send_timeout = timeout
        _check_send_timeout_supported(timeout, socket_supported=self._socket is not None)

    def send(self, parts: Sequence[Any], size: int) -> None:
        from websockets.exceptions import ConnectionClosed
        with self._send_lock:
            if self._closed:
                raise ConnectionError("Connection closed")
            sock = self._socket
            try:
                self.connection.send([memoryview(p).cast("B") for p in parts] if size > 65536 else b"".join(parts))
            except ConnectionClosed as exc:
                self._closed = True
                # websockets has already shut down this socket and woken its reader.
                error = getattr(sock.sending, "error", None) if sock is not None else None
                if error is not None:
                    raise TimeoutError(f"WebSocket send stalled: {error}") from None
                raise ConnectionError(str(exc)) from None
            finally:
                if sock is not None:
                    sock.sending.error = None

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
        if not self._closed:
            self._closed = True
            self.connection.close()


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
