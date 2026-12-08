"""Connect to a :class:`RemoteServer` and call hosted objects."""

from __future__ import annotations

import logging
import warnings
from contextlib import ExitStack
from contextvars import ContextVar
from copy import deepcopy
from itertools import count
from math import isfinite
from queue import Empty, SimpleQueue
from threading import Condition, Lock, RLock, Thread, TIMEOUT_MAX, current_thread
from time import monotonic
from typing import Any, Dict, Iterator, List, Literal, NamedTuple, Optional, Sequence, Tuple, TYPE_CHECKING, Union

from unienv_interface.backends.numpy import NumpyComputeBackend

from . import wire
from .errors import RemoteError
from .protocol import (ADAPTIVE_CODEC, BATCH_END, BATCH_VERSION, CODEC_LINK, DECODE_QUEUE_TIMEOUT,
                       DECODE_QUEUE_VERSION, ELAPSED_TIME_ERROR,
                       ERROR, EVENT, LOSSLESS_CODEC, MISSING_ELAPSED_TIME, OK, PROTOCOL_VERSION, STREAM_SOURCE_VERSION, STREAM_VERSION)
from .transport import Transport, connect

if TYPE_CHECKING:
    from unienv_interface.backends import ComputeBackend
    from .lossless import LinkTuner
    from .stream_codecs import StreamDecoder
    from .proxies import RemoteDataTransformation, RemoteEnv, RemotePolicy, RemoteWorld, RemoteWorldNode

__all__ = ["RemoteClient", "Subscription", "SubscriptionEvent"]

_log = logging.getLogger(__name__)
_LOST = ("Connection to the server was lost; a call in flight may or may not have run on the server")

_decode_deadline: ContextVar[Optional[float]] = ContextVar("unienv_decode_deadline", default=None)
_stream_decoder: ContextVar[Optional["StreamDecoder"]] = ContextVar("unienv_stream_decoder", default=None)


def _unpack_spaces(descriptor: Dict[str, Any]) -> Dict[str, Any]:
    """Unpack the ``[version, spaces]`` of a descriptor; note the spaces that could not be rebuilt."""
    version, spaces = descriptor.pop("spaces")
    descriptor.update(version=version, spaces=spaces)
    errors = [f"{attr}: {space.message}" for attr, space in spaces.items() if isinstance(space, wire.SpaceError)]
    if errors:
        descriptor["unavailable"] = "; ".join(errors)
    return descriptor


def _unavailable(name: str, descriptor: Dict[str, Any], backend: Any) -> TypeError:
    return TypeError(f"{name!r} cannot be used with the {backend.simplified_name} backend: its spaces cannot be "
                     f"represented ({descriptor['unavailable']})")


class _Pending:
    __slots__ = ("lock", "message", "buffers", "error")

    def __init__(self) -> None:
        self.lock = Lock()
        self.lock.acquire()
        self.message: Any = None
        self.buffers: List[Any] = []
        self.error: Optional[BaseException] = None


class _PendingBatch:
    def __init__(self) -> None:
        self.replies: SimpleQueue = SimpleQueue()


class SubscriptionEvent(NamedTuple):
    """The result of a ``reset`` / ``reload`` / ``step`` of a subscribed env."""

    kind: str
    """Name of the method that produced ``value``."""
    sequence: int
    """Per-env call counter; gaps mean intermediate results were skipped."""
    value: Any
    """The method's return value, converted to the client's backend and device."""


class Subscription:
    """Iterator over the latest results of a hosted env (latest wins, never queued).

    Use it as a context manager or call :meth:`close`; ``next(timeout=...)``
    raises ``TimeoutError`` if no new result arrives in time.
    """

    def __init__(self, client: RemoteClient, name: str) -> None:
        self.client, self.name = client, name
        self._condition = Condition()
        self._latest: Optional[Tuple[Any, List[Any]]] = None
        self._error: Optional[BaseException] = None
        self.closed = False

    def _push(self, message: Any, buffers: List[Any]) -> None:
        with self._condition:
            self._latest = (message, buffers)
            self._condition.notify_all()

    def _fail(self, error: BaseException) -> None:
        with self._condition:
            self._error = error
            self._condition.notify_all()

    def next(self, timeout: Optional[float] = None) -> SubscriptionEvent:
        deadline = monotonic() + timeout if timeout is not None else None
        with self._condition:
            if not self._condition.wait_for(lambda: self.closed or self._error or self._latest, timeout):
                raise TimeoutError(f"No new result from {self.name!r} within {timeout} s")
            if self.closed:
                raise StopIteration
            if self._latest is None:
                raise self._error
            (message, buffers), self._latest = self._latest, None
        token = _decode_deadline.set(deadline) if deadline is not None and self.client._lossless is not None else None
        try:
            kind, sequence, value = self.client._restore(message, buffers)
        except wire._DecodeWaitTimeout:
            raise TimeoutError(f"No new result from {self.name!r} within {timeout} s") from None
        finally:
            if token is not None:
                _decode_deadline.reset(token)
        return SubscriptionEvent(kind, sequence, value)

    def __iter__(self) -> Iterator[SubscriptionEvent]:
        return self

    def __next__(self) -> SubscriptionEvent:
        return self.next()

    def close(self) -> None:
        if self._end():
            self.client._unsubscribe(self)

    def _end(self) -> bool:
        """Stop the iteration (``next`` raises ``StopIteration``); ``False`` if it had already stopped."""
        with self._condition:
            if self.closed:
                return False
            self.closed = True
            self._condition.notify_all()
        return True

    def __enter__(self) -> Subscription:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


class RemoteClient:
    """A connection to a :class:`RemoteServer`. Thread-safe: calls may be concurrent.

    Results are converted to ``backend`` arrays on ``device``. A remote exception
    is re-raised as :class:`RemoteError`; a lost connection raises
    ``ConnectionError``, in which case a call that was in flight may or may not
    have run on the server. ``timeout`` (seconds, ``None`` = wait forever) bounds
    each call (or the wait for the next entry reply in a batch). A timed-out
    call may keep running. On a batch timeout or interruption the client asks
    the server to skip later entries without closing this connection.

    Objects the server hosts through ``register_factory`` are opened (built on the
    server if needed) the first time this client gets their proxy or calls them, and
    released by :meth:`release`, ``close()`` on their proxy, or closing the client.
    """

    _FACTORY_STUB = {"kind": None, "factory": True}

    def __init__(self, transport: Transport, *, backend: ComputeBackend = NumpyComputeBackend,
                 device: Optional[Any] = None, timeout: Optional[float] = None,
                 stream_codecs: Optional[Dict[str, Any]] = None,
                 compress: Optional[Dict[str, str]] = None, lossless: Union[bool, Literal["auto", "always"], None] = None) -> None:
        if compress:
            from .compression import parse_spec
            parse_spec(compress)  # fail early on a bad spec
        self.transport, self.backend, self.device, self.timeout = transport, backend, device, timeout
        self._max_frame_size = transport.max_frame_size
        self._lossless: Optional[str] = None
        self._decode_budget = wire.DecodeBudget()
        self._decode_queue = False
        self._codec_link: Optional[LinkTuner] = None
        offer: Dict[str, Any] = {"batch": [BATCH_VERSION]}
        self._stream_spec = {}
        self._scoped_sources = {}
        self._env_sources = {}
        self._source_warnings = set()
        self._stream_lock = Lock()  # bookkeeping only, never across an RPC
        self._stream_locks: Dict[str, Any] = {}
        self._streams: Dict[str, StreamDecoder] = {}
        self._stream_resync = set()
        stream_offer = {}
        if stream_codecs:
            from .stream_codecs import parse_spec
            try:
                stream_offer = parse_spec(stream_codecs)
            except ValueError:
                transport.close()
                raise
            if stream_offer:
                try:
                    self._decode_budget.configure(self.max_frame_size)
                except ValueError as exc:
                    _log.warning("Declining stream compression: %s", exc)
                    stream_offer = {}
            if stream_offer:
                # A kind-only peer must decline the whole scoped offer rather
                # than encoding an unselected camera or rejecting hello.
                version = (STREAM_SOURCE_VERSION if any("sources" in v for v in stream_offer.values()) else STREAM_VERSION)
                offer["stream_codecs"] = {"version": version, "leaves": stream_offer}
        if lossless is None:
            lossless = "auto" if getattr(transport, "non_loopback", False) else False
        if lossless is True:
            lossless = "always"  # retain the explicit opt-in spelling
        if lossless is not False:
            if lossless not in ("auto", "always"):
                transport.close()
                raise ValueError('lossless must be None, a bool, "auto", or "always"')
            from .lossless import available
            if available():
                # Reserve the local receive limit before offering the codec.
                # A peer may lower that limit but need not advertise one at all.
                try:
                    self._decode_budget.configure(self.max_frame_size)
                except ValueError as exc:
                    _log.warning("Declining lossless compression: %s", exc)
                else:
                    offer["codecs"] = [ADAPTIVE_CODEC if lossless == "auto" else LOSSLESS_CODEC]
                    offer["decode_queue"] = [DECODE_QUEUE_VERSION]
        self._codec_offer = offer.get("codecs")
        self.closed = False
        self._ids = count(1)
        self._pending: Dict[int, Union[_Pending, _PendingBatch]] = {}
        self._subscriptions: Dict[str, List[Subscription]] = {}
        self._proxies: Dict[str, Any] = {}
        self._lock = Lock()
        self._subscribe_lock = RLock()
        self._open_lock = Lock()
        self._error: BaseException = ConnectionError("Client is closed")
        self._reader = Thread(target=self._read, name="unienv-remote-client", daemon=True)
        self._reader.start()
        try:
            hello = self._request("", "hello", [], {"version": PROTOCOL_VERSION, "compress": compress,
                                                    "factories": True, "features": offer,
                                                    "max_frame_size": transport.max_frame_size},
                                  timeout=30.0 if timeout is None else timeout, lenient_spaces=True)
            features = hello.get("features")
            batch = features.get("batch") if isinstance(features, dict) else None
            self._supports_batch = type(batch) is int and batch == BATCH_VERSION
            server_limit = hello.get("max_frame_size")
            if type(server_limit) is int and server_limit > 0:
                self._max_frame_size = min(self._max_frame_size, server_limit)
            streams = features.get("stream_codecs") if isinstance(features, dict) else None
            if (stream_offer and type(streams) is dict and type(streams.get("version")) is int
                    and streams["version"] == offer["stream_codecs"]["version"]):
                leaves = streams.get("leaves")
                if type(leaves) is dict and leaves and all(stream_offer.get(k) == v for k, v in leaves.items()):
                    self._stream_spec = leaves
                    self._scoped_sources = {kind: opts["sources"] for kind, opts in leaves.items() if "sources" in opts}
                    self.transport._exact_sizes = True
            if self._decode_budget.frame_limit:
                self._decode_budget.configure(self.max_frame_size if self._lossless is not None or self._stream_spec else 0)
            if stream_offer and set(stream_offer) - set(self._stream_spec):
                if (offer["stream_codecs"]["version"] == STREAM_SOURCE_VERSION
                        and (type(streams) is not dict or streams.get("version") != STREAM_SOURCE_VERSION)):
                    _log.warning("Peer does not support stream sources; using stateless encoding for the whole stream offer")
                else:
                    _log.warning("Using stateless encoding for unnegotiated stream kinds: %s",
                                 ", ".join(sorted(set(stream_offer) - set(self._stream_spec))))
        except BaseException:
            self.close()
            raise
        self.resources: Dict[str, Dict[str, Any]] = hello["resources"]
        """Descriptor of every hosted resource, by name (``kind`` is ``None`` for a factory not opened yet).

        A resource whose spaces this client's backend cannot represent has an ``unavailable``
        entry (the reason); getting its proxy raises ``TypeError``.
        """
        try:
            for descriptor in self.resources.values():
                if "spaces" in descriptor:
                    _unpack_spaces(descriptor)
            if self._scoped_sources:
                self._check_stream_sources(self.resources)
        except BaseException:
            self.close()
            raise

    @property
    def max_frame_size(self) -> int:
        """Maximum frame size in bytes (including headers), for sizing requests and replies.

        The lesser of the configured client and server limits, or the local limit
        alone if an older server doesn't advertise its limit.
        """
        return self._max_frame_size

    @classmethod
    def connect(cls, address: str, *, timeout: Optional[float] = None, connect_timeout: float = 10.0,
                backend: ComputeBackend = NumpyComputeBackend, device: Optional[Any] = None,
                compress: Optional[Dict[str, str]] = None, stream_codecs: Optional[Dict[str, Any]] = None,
                max_frame_size: int = wire.DEFAULT_MAX_FRAME_SIZE,
                lossless: Union[bool, Literal["auto", "always"], None] = None) -> RemoteClient:
        """Connect to ``tcp://host:port``, ``unix:///path`` or ``ws://host:port``.

        ``stream_codecs`` opts named observation kinds into ordered codecs; an
        optional ``sources`` list per kind selects exact leaf metadata sources.
        A peer without source filtering declines a scoped offer.
        Subscriptions remain stateless. ``compress`` opts into lossy compression of server-to-client data, e.g.
        ``{"image": "jpeg:90"}`` JPEG-encodes uint8 image leaves (spaces whose
        ``metadata["kind"] == "image"``) at quality 90. ``max_frame_size`` sets the
        local limit; inspect the connected client's :attr:`max_frame_size` for
        the effective limit after the handshake. ``lossless`` defaults to
        adaptive lossless compression on non-loopback IP links. Set ``"auto"``
        to use it even locally, ``"always"`` (or ``True``) to ignore link speed,
        or ``False`` to disable it.
        """
        transport = connect(address, timeout=connect_timeout, max_frame_size=max_frame_size)
        return cls(transport, backend=backend, device=device, timeout=timeout, compress=compress, lossless=lossless,
                   stream_codecs=stream_codecs)

    # ------------------------------------------------------------------ requests

    def _finish_codec_hello(self, message: List[Any]) -> None:
        # Install transport timing before the reader enters its next recv.
        # The hello frame itself never contains attachments using the codec.
        if message[:2] != [1, OK] or not isinstance(message[2], dict):
            return
        features = message[2].get("features")
        selected = features.get("codecs") if isinstance(features, dict) else None
        if selected is not None and selected == self._codec_offer:
            self._lossless = LOSSLESS_CODEC
            version = features.get("decode_queue")
            self._decode_queue = type(version) is int and version == DECODE_QUEUE_VERSION
            self.transport._exact_sizes = True
            if selected == [ADAPTIVE_CODEC]:
                from .lossless import LinkTuner
                self._codec_link = self.transport._codec_link = LinkTuner(self.transport)

    def _read(self) -> None:
        try:
            while True:
                document, buffers = self.transport.recv()
                message = wire.parse(document)
                if type(message) is not list or len(message) < 3:
                    raise wire.WireError("Invalid message")
                if message[1] == CODEC_LINK:
                    if self._codec_link is None:
                        raise wire.WireError("Adaptive compression was not negotiated")
                    self._codec_link.receive(message, buffers)
                    continue
                if message[1] == EVENT:
                    for subscription in self._subscriptions.get(message[0], ()):
                        subscription._push(message[2], buffers)
                    continue
                with self._lock:
                    pending = self._pending.get(message[0])
                    if not isinstance(pending, _PendingBatch) or message[1] != OK:
                        self._pending.pop(message[0], None)
                if isinstance(pending, _PendingBatch):
                    pending.replies.put((message, buffers))
                elif pending is not None:
                    if self._codec_offer is not None:
                        self._finish_codec_hello(message)
                        self._codec_offer = None
                    pending.message, pending.buffers = message, buffers
                    pending.lock.release()
        except wire.WireError as exc:
            self._shutdown(ConnectionError(f"Closed the connection after a malformed frame: {exc}"))
        except BaseException:
            self._shutdown(ConnectionError(_LOST))

    def _shutdown(self, error: BaseException) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed, self._error = True, error
            pending, self._pending = self._pending, {}
            subscriptions = [s for group in self._subscriptions.values() for s in group]
        for item in pending.values():
            if isinstance(item, _PendingBatch):
                item.replies.put(error)
            else:
                item.error = error
                item.lock.release()
        for subscription in subscriptions:
            subscription._fail(error)
        self._decode_budget.close()
        if self._codec_link is not None:
            self._codec_link.close()
            self.transport._codec_link = None
        self.transport.close()

    def _send_request(self, request_id: int, pending: Union[_Pending, _PendingBatch],
                      frame: Tuple[List[Any], int]) -> None:
        with self._lock:
            if self.closed:
                raise ConnectionError(str(self._error))
            self._pending[request_id] = pending
        try:
            self.transport.send(*frame)
        except TimeoutError:
            self._shutdown(ConnectionError(_LOST))
            raise
        except (ConnectionError, OSError):
            self._shutdown(ConnectionError(_LOST))

    def _request_frame(self, request_id: int, target: str, method: str, args: List[Any], kwargs: Dict[str, Any],
                       timeout: Optional[float] = None):
        if self._lossless is None:
            return wire.encode([request_id, target, method, args, kwargs], max_size=self.max_frame_size)
        codec, rate = None, None
        if target or method == "batch":
            codec, rate = self._codec_link.encoding() if self._codec_link is not None else (self._lossless, None)
        wait = wire._NO_WAIT_FIELD
        if codec and self._decode_queue:
            wait = (min(TIMEOUT_MAX, max(0.0, float(timeout)))
                    if timeout is not None and isfinite(timeout) else None)
        return wire.encode([request_id, target, method, args, kwargs], max_size=self.max_frame_size,
                           lossless=codec, lossless_rate=rate, lossless_wait=wait,
                           lossless_backoff=self._codec_link.backoff if rate is not None else None)

    @staticmethod
    def _decode_admission_error(message: List[Any], target: str, method: str,
                                timeout: Optional[float]) -> TimeoutError:
        if len(message) != 3 or message[2] is not None:
            raise ConnectionError("Malformed lossless admission response")
        return RemoteClient._response_timeout(target, method, timeout)

    def _restore(self, message: Any, buffers: List[Any], *, lenient_spaces: bool = False) -> Any:
        stream = _stream_decoder.get() if self._stream_spec else None
        if (self._lossless is None and stream is None) or not buffers:
            return wire.restore(message, buffers, self.backend, self.device, lenient_spaces=lenient_spaces)
        reservation = self._decode_budget.reservation(_decode_deadline.get())
        try:
            return wire.restore(message, buffers, self.backend, self.device, lenient_spaces=lenient_spaces,
                                lossless=self._lossless, max_size=self.max_frame_size,
                                reserve=reservation.reserve, stream=stream)
        finally:
            reservation.close()

    @staticmethod
    def _response_timeout(target: str, method: str, timeout: Optional[float]) -> TimeoutError:
        return TimeoutError(f"{target or 'server'}.{method} did not answer within {timeout} s "
                            "(the call may still run on the server)")

    def _request(self, target: str, method: str, args: List[Any], kwargs: Dict[str, Any],
                 timeout: Union[float, None, str] = "default", lenient_spaces: bool = False) -> Any:
        if target == "" and method == "batch":
            return self._request_batch(args[0])
        guard = None
        if self._stream_spec and self._ordered_stream(target, method):
            guard = self._stream_guard(target)
            guard.acquire()
        sent = False
        try:
            if guard is not None:
                self._resync_streams([target])
            request_id = next(self._ids)
            timeout = self.timeout if timeout == "default" else timeout
            if self._lossless is None:
                frame = wire.encode([request_id, target, method, args, kwargs], max_size=self._max_frame_size)
            else:
                frame = self._request_frame(request_id, target, method, args, kwargs, timeout)
            pending = _Pending()
            sent = True
            self._send_request(request_id, pending, frame)
            deadline = (monotonic() + timeout
                        if timeout is not None and (self._lossless is not None or guard is not None) else None)
            try:
                if not pending.lock.acquire(timeout=-1 if timeout is None else timeout):
                    raise self._response_timeout(target, method, timeout)
            except BaseException:
                with self._lock:
                    self._pending.pop(request_id, None)
                raise
            if pending.error is not None:
                raise ConnectionError(str(pending.error))
            message, buffers = pending.message, pending.buffers
            if self._decode_queue and message[1] == DECODE_QUEUE_TIMEOUT:
                raise self._decode_admission_error(message, target, method, timeout)
            if deadline is None and guard is None:
                return self._decode_response(message, buffers, lenient_spaces)
            return self._decode_timed(target, message, buffers, lenient_spaces, guard is not None,
                                      deadline, method, timeout)
        except BaseException:
            # A local encoding error cannot have changed the server's reference.
            if guard is not None and sent:
                self._lose_streams([target])
            raise
        finally:
            if guard is not None:
                guard.release()

    @property
    def negotiated_stream_codecs(self) -> Dict[str, Any]:
        """Accepted options by kind, with scoped sources limited to known matches.

        A factory's sources count after it is opened; an unresolved env's
        sources count after it publishes its spaces. This report does not
        change the connection's offer or its decoder.
        """
        options = deepcopy(self._stream_spec)
        if self._scoped_sources:
            with self._lock:
                known = self._known_stream_sources()
            for kind, sources in self._scoped_sources.items():
                matches = [source for source in sources if source in known[kind]]
                if matches:
                    options[kind]["sources"] = matches
                else:
                    del options[kind]
        return options

    def _known_stream_sources(self):
        available = {kind: set() for kind in self._scoped_sources}
        for env in self._env_sources.values():
            for kind, sources in env.items():
                available[kind].update(sources)
        return available

    def _check_stream_sources(self, names):
        from .stream_codecs import source_mismatch, space_sources

        diagnostics = []
        with self._lock:
            for name in names:
                descriptor = self.resources.get(name, {})
                if descriptor.get("kind") != "env":
                    continue
                spaces = descriptor.get("spaces", {})
                outputs = (spaces.get("observation_space"), spaces.get("context_space"))
                self._env_sources[name] = space_sources(self._scoped_sources, outputs)
            known = self._known_stream_sources()
            for name in names:
                for kind, available in self._env_sources.get(name, {}).items():
                    key = name, kind
                    if key in self._source_warnings:
                        continue
                    sources = self._scoped_sources[kind]
                    partial = not available.isdisjoint(sources)
                    # For a heterogeneous fleet, another known env can satisfy
                    # the rest of a list, but report envs with no match at all.
                    missing = [source for source in sources if not partial or source not in known[kind]]
                    if missing:
                        self._source_warnings.add(key)
                        diagnostics.append(f"{name!r}: {source_mismatch(kind, available, missing, partial=partial)}")
        for message in diagnostics:
            warnings.warn(message, UserWarning, stacklevel=3)

    def _ordered_stream(self, target, method):
        return (self._stream_spec and method in ("step", "reset", "reload")
                and self.resources.get(target, {}).get("kind") == "env")

    def _stream_guard(self, name):
        with self._stream_lock:
            guard = self._stream_locks.get(name)
            if guard is None:
                self._stream_locks[name] = guard = RLock()
            return guard

    def _lose_streams(self, targets):
        with self._stream_lock:
            for name in targets:
                self._streams.pop(name, None)
                if not self.closed:
                    self._stream_resync.add(name)

    def _resync_streams(self, targets):
        with self._stream_lock:
            names = sorted(set(targets) & self._stream_resync)
        if names:
            self._request("", "stream_resync", names, {})
            with self._stream_lock:
                self._stream_resync.difference_update(names)

    def _decode_ordered(self, target, message, buffers, lenient_spaces=False):
        from .stream_codecs import StreamDecoder
        with self._stream_lock:
            stream = self._streams.get(target)
            if stream is None:
                stream = StreamDecoder(self._stream_spec)
                if not self.closed:
                    self._streams[target] = stream
        token = _stream_decoder.set(stream)
        try:
            value = self._decode_response(message, buffers, lenient_spaces)
            stream.finish()
            return value
        finally:
            _stream_decoder.reset(token)

    def _decode_timed(self, target, message, buffers, lenient_spaces, ordered, deadline, method, timeout):
        token = _decode_deadline.set(deadline)
        try:
            if ordered:
                return self._decode_ordered(target, message, buffers, lenient_spaces)
            return self._decode_response(message, buffers, lenient_spaces)
        except wire._DecodeWaitTimeout:
            raise self._response_timeout(target, method, timeout) from None
        finally:
            _decode_deadline.reset(token)

    def _decode_response(self, message: List[Any], buffers: List[Any], lenient_spaces: bool = False) -> Any:
        if message[1] == ERROR:
            error = message[2]
            if type(error) is not list or len(error) != 3 or not all(type(e) is str for e in error):
                raise ConnectionError("Malformed error response")
            raise RemoteError(*error)
        result = self._restore(message[2:], buffers, lenient_spaces=lenient_spaces)
        if len(result) > 1:
            self._apply_updates(result[1])
        return result[0]

    def _batch(self, calls: Sequence[Tuple]) -> List[Any]:
        """Issue ordered same-group calls; an optional fifth field marks elapsed-time checks."""
        if not calls:
            return []
        if not self._supports_batch:
            return self._batch_individually(calls)
        return self._request("", "batch", [[list(call) for call in calls]], {})

    def _batch_individually(self, calls: Sequence) -> List[Any]:
        results = []
        for index, (target, method, args, kwargs, *tick) in enumerate(calls):
            try:
                value = self._request(target, method, args, kwargs)
                if tick and value is None:
                    raise AssertionError(ELAPSED_TIME_ERROR)
                results.append(value)
            except RemoteError as exc:
                exc.batch_index, exc.batch_results = index, tuple(results)
                raise
        return results

    def _cancel_batch(self, request_id: int, last_index: int) -> None:
        if self.closed or not self._supports_batch:
            return
        frame = self._request_frame(next(self._ids), "", "batch_cancel", [request_id, last_index], {})
        try:
            # Don't wait for the ack or register it as pending. The outstanding
            # batch replies and this frame's ack are both ignored by the reader.
            self.transport.send(*frame)
        except OSError:
            self._shutdown(ConnectionError(_LOST))

    def _request_batch(self, calls: Sequence) -> List[Any]:
        if not self._stream_spec:
            return self._request_batch_ordered(calls)
        names = sorted({target for target, method, *_ in calls if self._ordered_stream(target, method)})
        with ExitStack() as locks:
            for name in names:
                locks.enter_context(self._stream_guard(name))
            self._resync_streams(names)
            try:
                return self._request_batch_ordered(calls)
            except BaseException:
                self._lose_streams(names)
                raise

    def _request_batch_ordered(self, calls: Sequence) -> List[Any]:
        request_id = next(self._ids)
        try:
            frame = self._request_frame(request_id, "", "batch", [calls], {}, self.timeout)
        except (TypeError, ValueError):
            # Nothing has been sent. A request can be too large/deep when combined
            # even though the calls work individually. Never fall back after send.
            return self._batch_individually(calls)
        if len(frame[0]) - 2 > wire.MAX_BUFFERS:
            return self._batch_individually(calls)
        pending = _PendingBatch()
        results = []
        sent = finished = False
        index = 0
        try:
            self._send_request(request_id, pending, frame)
            sent = True
            for index, (target, method, *_) in enumerate(calls):
                timeout = self.timeout
                deadline = monotonic() + timeout if (self._lossless is not None or self._stream_spec) and timeout is not None else None
                try:
                    reply = pending.replies.get(timeout=timeout)
                except Empty:
                    error = self._response_timeout(target, method, timeout)
                    error.batch_index = index
                    raise error from None
                if isinstance(reply, BaseException):
                    raise ConnectionError(str(reply))
                message, buffers = reply
                if message[1] == BATCH_END:
                    failure = message[2]
                    if (type(failure) is not list or len(failure) not in (2, 4)
                            or type(failure[0]) is not int or not index <= failure[0] < len(calls)
                            or not all(type(x) is str for x in failure[1:]) or buffers):
                        raise ConnectionError("Malformed batch status")
                    failed, *fields = failure
                    if fields == [MISSING_ELAPSED_TIME] and failed == index:
                        finished = True
                        raise AssertionError(ELAPSED_TIME_ERROR)
                    if len(fields) != 3:
                        raise ConnectionError("Malformed batch error response")
                    finished = True
                    raise RemoteError(*fields, batch_index=failed, batch_results=results)
                if self._decode_queue and message[1] == DECODE_QUEUE_TIMEOUT:
                    finished = True
                    error = self._decode_admission_error(message, target, method, timeout)
                    error.batch_index = index
                    raise error
                if message[1] == ERROR:
                    finished = True  # request was rejected before the batch started
                elif message[1] != OK:
                    raise ConnectionError("Malformed batch reply")
                token = _decode_deadline.set(deadline) if deadline is not None else None
                try:
                    if self._ordered_stream(target, method):
                        results.append(self._decode_ordered(target, message, buffers))
                    else:
                        results.append(self._decode_response(message, buffers))
                except wire._DecodeWaitTimeout:
                    error = self._response_timeout(target, method, timeout)
                    error.batch_index = index
                    raise error from None
                finally:
                    if token is not None:
                        _decode_deadline.reset(token)
            # N successful entry frames already establish success; no additional
            # response deadline for the trailing success status.
            finished = True
            return results
        finally:
            with self._lock:
                self._pending.pop(request_id, None)
            if sent and not finished:
                self._cancel_batch(request_id, index)

    def _apply_updates(self, updates: Dict[str, Any]) -> None:
        with self._lock:
            for name, (version, spaces) in updates.items():
                descriptor = self.resources.get(name)
                if descriptor is None or "version" not in descriptor or version <= descriptor["version"]:
                    continue  # unknown, released meanwhile, or older than one applied already
                descriptor.update(version=version, spaces=spaces)
                proxy = self._proxies.get(name)
                if proxy is not None:
                    proxy._set_spaces(spaces)
        if self._scoped_sources:
            self._check_stream_sources(updates)

    def call(self, name: str, method: str, *args: Any, **kwargs: Any) -> Any:
        """Call an allowed ``method`` of the hosted resource ``name``."""
        self._open(name)
        return self._request(name, method, list(args), kwargs)

    # ------------------------------------------------------------------ factory-hosted objects

    def _open(self, name: str) -> None:
        """Open factory-hosted ``name`` unless this client already has (no-op for other resources)."""
        descriptor = self.resources.get(name)
        if descriptor is None or not descriptor.get("factory") or descriptor.get("open"):
            return
        with self._open_lock:
            if self.resources[name].get("open"):
                return
            opened = _unpack_spaces(self._request("", "open", [name], {}, lenient_spaces=True))
            if "unavailable" in opened:
                try:
                    self._request("", "release", [name], {})
                except ConnectionError:
                    pass
                raise _unavailable(name, opened, self.backend)
            opened["open"] = True
            with self._lock:
                self.resources[name] = opened
        if self._scoped_sources:
            self._check_stream_sources((name,))

    def release(self, name: str) -> None:
        """Stop using factory-hosted ``name``: the server closes it once no client uses it.

        Its proxy stops working and its subscriptions end (``next`` raises ``StopIteration``);
        getting the proxy again opens it again (possibly a newly built object). A no-op for
        resources registered with ``register``.
        """
        descriptor = self.resources.get(name)
        if descriptor is None or not descriptor.get("factory"):
            return
        with ExitStack() as locks:
            if self._stream_spec:
                locks.enter_context(self._stream_guard(name))
                with self._stream_lock:
                    self._streams.pop(name, None)
                    self._stream_resync.discard(name)
            locks.enter_context(self._open_lock)
            if not self.resources[name].get("open"):
                return
            with self._subscribe_lock:
                with self._lock:
                    self._proxies.pop(name, None)
                    self._env_sources.pop(name, None)
                    self.resources[name] = dict(self._FACTORY_STUB)
                    subscriptions = self._subscriptions.pop(name, [])
                for subscription in subscriptions:
                    subscription._end()  # the server drops them with the release
            if not self.closed:
                try:
                    self._request("", "release", [name], {})
                except ConnectionError:
                    pass  # the server releases what a lost connection used

    # ------------------------------------------------------------------ proxies

    def resource(self, name: str) -> Union[RemoteEnv, RemoteWorld, RemoteWorldNode, RemoteDataTransformation,
                                           RemotePolicy]:
        """The proxy of hosted resource ``name`` (one shared proxy per name)."""
        proxy = self._proxies.get(name)
        if proxy is None:
            from .proxies import RemoteDataTransformation, RemoteEnv, RemotePolicy, RemoteWorld, RemoteWorldNode
            if name not in self.resources:
                raise KeyError(f"The server hosts no resource named {name!r}; it has {sorted(self.resources)}")
            self._open(name)
            if "unavailable" in self.resources[name]:
                raise _unavailable(name, self.resources[name], self.backend)
            kind = self.resources[name]["kind"]
            proxy = {"env": RemoteEnv, "world": RemoteWorld, "node": RemoteWorldNode,
                     "transformation": RemoteDataTransformation, "policy": RemotePolicy}[kind](self, name)
            proxy = self._proxies.setdefault(name, proxy)
        return proxy

    def _typed(self, name: str, kind: str) -> Any:
        proxy = self.resource(name)
        if self.resources[name]["kind"] != kind:
            raise TypeError(f"{name!r} is a {self.resources[name]['kind']}, not a {kind}")
        return proxy

    def env(self, name: str) -> RemoteEnv:
        """Proxy of a hosted ``Env``."""
        return self._typed(name, "env")

    def world(self, name: str) -> RemoteWorld:
        """Proxy of a hosted ``World`` (e.g. ``"sim/world"`` for a ``WorldEnv`` registered recursively as ``"sim"``)."""
        return self._typed(name, "world")

    def node(self, name: str) -> RemoteWorldNode:
        """Proxy of a hosted ``WorldNode`` (e.g. ``"sim/node"``, ``"sim/node/camera"``)."""
        return self._typed(name, "node")

    def transformation(self, name: str) -> RemoteDataTransformation:
        """Proxy of a hosted ``DataTransformation``."""
        return self._typed(name, "transformation")

    def policy(self, name: str) -> RemotePolicy:
        """Proxy of a hosted ``Policy``."""
        return self._typed(name, "policy")

    # ------------------------------------------------------------------ observers

    def subscribe(self, name: str) -> Subscription:
        """Follow the ``reset`` / ``reload`` / ``step`` results of hosted env ``name``.

        Results of calls by any client are delivered, latest wins: a slow
        subscriber skips results rather than slowing the server down.
        """
        self._open(name)
        subscription = Subscription(self, name)
        with self._subscribe_lock:
            with self._lock:
                group = self._subscriptions.get(name, [])
                self._subscriptions[name] = group + [subscription]
            if not group:
                try:
                    self._request("", "subscribe", [name], {})
                except BaseException:
                    with self._lock:
                        self._subscriptions.pop(name, None)
                    raise
        return subscription

    def _unsubscribe(self, subscription: Subscription) -> None:
        with self._subscribe_lock:
            with self._lock:
                group = [s for s in self._subscriptions.get(subscription.name, ()) if s is not subscription]
                if group:
                    self._subscriptions[subscription.name] = group
                else:
                    self._subscriptions.pop(subscription.name, None)
            if not group and not self.closed:
                try:
                    self._request("", "unsubscribe", [subscription.name], {})
                except ConnectionError:
                    pass

    # ------------------------------------------------------------------ lifetime

    def close(self) -> None:
        """Close the connection (hosted objects stay open on the server)."""
        self._shutdown(ConnectionError("Client is closed"))
        if current_thread() is not self._reader:
            self._reader.join()
        with self._stream_lock:
            self._streams.clear()
            self._stream_resync.clear()
            self._stream_locks.clear()

    def __enter__(self) -> RemoteClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
