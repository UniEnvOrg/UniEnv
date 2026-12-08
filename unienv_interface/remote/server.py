"""Host environments, worlds, nodes, data transformations and policies for remote clients."""

from __future__ import annotations

import logging
import traceback
from itertools import count
from queue import SimpleQueue
from sys import getsizeof
from threading import BoundedSemaphore, Condition, Event, Lock, Thread, Timer, TIMEOUT_MAX
from time import monotonic
from typing import Any, Callable, Collection, Dict, List, Optional, Set, Tuple, TYPE_CHECKING, Union
from urllib.parse import quote

from unienv_interface.env_base.env import Env
from unienv_interface.policy import FuncPolicy, Policy
from unienv_interface.space.space_utils.serialization_utils import space_to_json
from unienv_interface.transformations.transformation import DataTransformation
from unienv_interface.world.env_composer import WorldEnv
from unienv_interface.world.node import WorldNode
from unienv_interface.world.world import World

from . import wire
from .protocol import (ADAPTIVE_CODEC, ATTRIBUTES, BATCH_END, BATCH_VERSION, CODEC_LINK, DECODE_QUEUE_TIMEOUT,
                       DECODE_QUEUE_VERSION, DEFAULT_DECODE_WAIT, ERROR, EVENT,
                       LOSSLESS_CODEC, MAX_BATCH_CALLS,
                       METHODS, MISSING_ELAPSED_TIME, OK, OPTIONAL_METHODS,
                       PRIORITIES, PROTOCOL_VERSION, PUBLISHED_METHODS, RESET_METHODS, SPACES, STREAM_SOURCE_VERSION, STREAM_VERSION)
from .transport import (Listener, MemoryTransport, Transport, _check_send_timeout_supported, _normalize_send_timeout,
                        listen)

if TYPE_CHECKING:
    from unienv_interface.backends import ComputeBackend
    from .client import RemoteClient
    from .lossless import LinkTuner
    from .stream_codecs import StreamEncoder

__all__ = ["RemoteServer"]

Hosted = Union[Env, World, WorldNode, DataTransformation, Policy]
_log = logging.getLogger(__name__)
_group_ids = count(1)


# Bound lightweight queue entries as well as live compressed payloads. A busy
# handler may let many rounds of decode jobs expire before it drains the FIFO.
_MAX_QUEUED_DECODES = 1024


class _DecodeSlot:
    __slots__ = ("item",)

    def __init__(self) -> None:
        self.item = None


class _GroupQueue(SimpleQueue):
    """SimpleQueue hand-off for ordinary RPCs; detachable slots for parked decodes."""

    def __init__(self) -> None:
        super().__init__()
        self._decode_slots = BoundedSemaphore(_MAX_QUEUED_DECODES)

    def put_decode(self, slot: _DecodeSlot, item: Tuple) -> bool:
        if not self._decode_slots.acquire(blocking=False):
            return False
        slot.item = item
        self.put(slot)
        return True

    def get(self) -> Any:
        take = super().get
        while True:
            item = take()
            if type(item) is not _DecodeSlot:
                return item
            item = item.item
            self._decode_slots.release()
            if item is not None:
                return item


class _Group:
    """One worker thread per registered root object: all its calls run there, serially."""

    def __init__(self, label: str) -> None:
        self.id = next(_group_ids)
        self.queue = _GroupQueue()
        self.resources: List[_Resource] = []
        self.owned: List[Hosted] = []  # registered objects closed with the server
        self.version = 0  # bumped whenever a space of one of the resources changes
        self.thread = Thread(target=self._run, name=f"unienv-remote:{label}", daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                return
            try:
                item[0](*item[1])
            except BaseException:  # the worker must outlive any failure (calls report theirs themselves)
                _log.exception("A remote worker task failed")
            finally:
                del item


class _Resource:
    def __init__(self, name: str, obj: Hosted, kind: str, group: _Group) -> None:
        self.name, self.obj, self.kind, self.group = name, obj, kind, group
        self.methods = frozenset(m for m in METHODS[kind]
                                 if m not in OPTIONAL_METHODS or callable(getattr(obj, m, None)))
        try:
            self.backend, self.device = obj.backend, obj.device
        except AttributeError:  # a node without a world, a transformation
            self.backend, self.device = None, None
        self.related: Dict[str, Any] = _related(obj, kind)  # objects whose names are linked if hosted
        self.spaces: Tuple[Any, ...] = ()
        self.documents: Tuple[Any, ...] = ()
        self.version = 0
        self.sequence = 0
        self.subscribers: Tuple[_Connection, ...] = ()
        self.publish_results = True  # False: the object publishes its own events (RemoteServer.publish)
        self.publish_lock = Lock()  # one event at a time, so sequence numbers follow the publishing order
        self.static: Dict[str, Any] = {}
        self.factory: Optional[_Factory] = None  # set for objects built by a factory
        self.released = False  # a factory-built object that has since been closed
        if kind != "world":
            self.spaces = tuple(getattr(obj, attr, None) for attr in SPACES)
            self.documents = tuple(_document(space) for space in self.spaces)

    def descriptor(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {"kind": self.kind, "methods": sorted(self.methods)}
        attributes = {}
        for attr in ATTRIBUTES:
            try:
                value = getattr(self.obj, attr)
            except Exception:
                continue
            if attr == "metadata" and isinstance(value, dict):
                value = {key: item for key, item in value.items() if _portable(item)}
            if _portable(value):
                attributes[attr] = value
        result["attributes"] = attributes
        if self.kind == "node":
            result["priorities"] = {attr: sorted(getattr(self.obj, attr, ())) for attr in PRIORITIES}
        return result

    def space_update(self) -> List[Any]:
        return [self.version, {attr: None if doc is None else wire.SpaceJSON(doc)
                               for attr, doc in zip(SPACES, self.documents)}]


class _Factory:
    """An object built on demand (:meth:`RemoteServer.register_factory`) on its own worker."""

    def __init__(self, name: str, make: Callable[[], Hosted], release_after: Optional[float],
                 backend: Optional[ComputeBackend], device: Optional[Any]) -> None:
        self.name, self.make, self.release_after = name, make, release_after
        self.backend, self.device = backend, device
        self.group = _Group(name)
        self.resource: Optional[_Resource] = None  # while the object exists
        self.users: Set[_Connection] = set()  # connections that opened it
        self.generation = 0  # bumped by every open and release; a stale release does nothing
        self.timer: Optional[Timer] = None


def _kind(obj: Any) -> str:
    """The resource kind of a hostable object (``TypeError`` for anything else)."""
    if isinstance(obj, FuncPolicy):
        raise TypeError("A FuncPolicy passes its state through every call; host it as a Policy with "
                        "FuncPolicyBasedPolicy(func_policy)")
    if not isinstance(obj, (Env, World, WorldNode, DataTransformation, Policy)):
        raise TypeError(f"Expected an Env, World, WorldNode, DataTransformation or Policy, got {type(obj).__name__}")
    return ("env" if isinstance(obj, Env) else "world" if isinstance(obj, World)
            else "transformation" if isinstance(obj, DataTransformation)
            else "policy" if isinstance(obj, Policy) else "node")


def _related(obj: Hosted, kind: str) -> Dict[str, Any]:
    """The world / root node / child nodes ``obj`` links to (resolved to names at ``hello``)."""
    base = obj.unwrapped if isinstance(obj, Env) else obj
    if isinstance(base, WorldEnv):
        return {"world": base.world, "node": base.node}
    if kind == "node":
        return {"world": obj.world, "children": {child.name: child for child in getattr(obj, "nodes", ())}}
    return {}


def _portable(value: Any) -> bool:
    try:
        wire.encode(value)
    except (TypeError, ValueError):
        return False
    return True


def _document(space: Any) -> Optional[Dict[str, Any]]:
    if space is None:
        return None
    try:
        return space_to_json(space)
    except NotImplementedError as exc:
        raise TypeError(f"Cannot serve a space of type {type(space).__name__}: {exc}") from None


def _not_open(name: str) -> Exception:
    return PermissionError(f"{name!r} is built on demand and this connection has not opened it (or released it): "
                           "get it through RemoteClient.resource / env / ... first")


def _error_fields(exc: BaseException) -> List[str]:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return [type(exc).__name__, str(exc), text]


def _error(request_id: Any, exc: BaseException) -> Tuple[List[Any], int]:
    return wire.encode([request_id, ERROR, _error_fields(exc)])


def _parsed_size(node: Any, remaining: int) -> int:
    """Conservatively count retained Python JSON objects, stopping at the cap."""
    total = 0
    stack = [iter((node,))]
    end = object()
    while stack and total <= remaining:
        child = next(stack[-1], end)
        if child is end:
            stack.pop()
            continue
        total += getsizeof(child)
        if type(child) is list:
            stack.append(iter(child))
        elif type(child) is dict:
            total += sum(map(getsizeof, child))  # keys as well as the mapping and its values
            stack.append(iter(child.values()))
    return total


class _ParkedDecode:
    """A group job with a detachable, still-compressed request payload."""

    def __init__(self, request_id: int, payload: Tuple, size: int, retained: int,
                 reservation: wire._DecodeReservation, batch: bool, timeout_reply: bool) -> None:
        self.request_id, self.payload = request_id, payload
        self.slot = _DecodeSlot()
        self.size, self.retained = size, retained
        self.reservation, self.batch = reservation, batch
        self.timeout_reply = timeout_reply


class _Connection:
    """Per-client state. Events go out through a lazily started writer (latest wins)."""

    def __init__(self, server: RemoteServer, transport: Transport) -> None:
        self.server, self.transport = server, transport
        # Largest frame sent to this client: the transport's limit, lowered by the client's own
        # limit if it sends one in ``hello`` (older clients do not).
        self.max_frame_size: int = transport.max_frame_size
        self.compress: Dict[str, Any] = {}
        self.compress_key: Any = None
        self.lossless: Optional[str] = None
        self.codec_link: Optional[LinkTuner] = None
        self.decode_budget = wire.DecodeBudget()
        self.decode_queue = False
        self.stream: Optional[StreamEncoder] = None
        self._parked: Dict[int, _ParkedDecode] = {}
        self._parked_bytes = 0
        self._decode_condition = Condition()
        self._decode_timer: Optional[Thread] = None
        self.batch = False
        self.batch_lock = Lock()
        self.batch_limits: Dict[int, int] = {}  # live request ID -> last entry allowed to start
        self.seen: Dict[_Group, int] = {}
        self.subscriptions: Dict[str, _Resource] = {}
        self.factories: Set[_Factory] = set()  # factory-built objects this connection opened
        self.closed = False
        self._events: Dict[str, Tuple[List[Any], int]] = {}
        self._condition = Condition()
        self._writer: Optional[Thread] = None

    def restore(self, message: List[Any], buffers: List[Any], backend: Optional[ComputeBackend] = None,
                device: Optional[Any] = None, *, lossless: Optional[str] = None) -> Any:
        # Only the negotiated lossless codec is accepted in requests, never JPEG
        # or other codecs registered in the hosting process. The reader has
        # preflighted the entire frame before allowing this codec in a worker.
        decoder = wire._Decoder(buffers, backend, device, allow_codecs=False, lossless=lossless)
        # Keep the same depth as decoding the pair as a list.
        args, kwargs = decoder.value(message[3], 1), decoder.value(message[4], 1)
        decoder.finish()
        return args, kwargs

    def encoding(self) -> Tuple[Optional[str], Optional[int]]:
        link = self.codec_link
        return link.encoding() if link is not None else (self.lossless, None)

    def park(self, group: _Group, request_id: int, payload: Tuple, size: int, retained: int,
             deadline: Optional[float], batch_count: int = 0) -> None:
        with self._decode_condition:
            if self.closed:
                return
            if request_id in self._parked:
                raise wire.WireError("Request ID already in use")
            # The reader stays available for control frames even under load.
            if (len(self._parked) < 64 and self._parked_bytes + retained <= 4 * self.max_frame_size
                    and wire._try_park(retained)):
                try:
                    if batch_count:
                        self.start_batch(request_id, batch_count)
                except ValueError:
                    wire._unpark(retained)
                    raise
                job = _ParkedDecode(request_id, payload, size, retained,
                                    self.decode_budget.reservation(deadline), bool(batch_count), self.decode_queue)
                self._parked[request_id] = job
                self._parked_bytes += retained
                if group.queue.put_decode(job.slot, (self._decode_parked, (job,))):
                    if deadline is not None:
                        if self._decode_timer is None:
                            self._decode_timer = Thread(target=self._expire_decodes, name="unienv-remote-decode-deadlines",
                                                        daemon=True)
                            self._decode_timer.start()
                        self._decode_condition.notify()
                    return
                self._take_parked(job)
                job.reservation.close()
                if job.batch:
                    with self.batch_lock:
                        self.batch_limits.pop(request_id, None)
        self.send(_error(request_id, RuntimeError("Pending lossless request queue is full")))

    def start_batch(self, request_id: int, count: int) -> None:
        with self.batch_lock:
            if request_id in self.batch_limits:
                raise ValueError("Batch request ID already in use")
            self.batch_limits[request_id] = count - 1

    def _take_parked(self, job: _ParkedDecode) -> Optional[Tuple]:
        # Caller holds _decode_condition. Expiry and close leave only an empty
        # slot in the FIFO. A worker that took the slot earlier cannot claim
        # an expired payload; membership is checked under the same lock.
        if self._parked.get(job.request_id) is not job:
            return None
        del self._parked[job.request_id]
        job.slot.item = None
        self._parked_bytes -= job.retained
        wire._unpark(job.retained)
        payload, job.payload = job.payload, None
        return payload

    def _expire_decodes(self) -> None:
        while True:
            with self._decode_condition:
                if self.closed:
                    return
                deadlines = [(job.reservation.deadline, job) for job in self._parked.values()
                             if job.reservation.deadline is not None]
                if not deadlines:
                    self._decode_condition.wait()
                    continue
                now = monotonic()
                first = min(deadline for deadline, _ in deadlines)
                if first > now:
                    self._decode_condition.wait(min(first - now, TIMEOUT_MAX))
                    continue
                expired = [job for deadline, job in deadlines if deadline <= now]
                for job in expired:
                    self._take_parked(job)
                    job.reservation.cancel()
                    if job.batch:
                        with self.batch_lock:
                            self.batch_limits.pop(job.request_id, None)
            for job in expired:
                if self.closed:
                    return
                frame = (wire.encode([job.request_id, DECODE_QUEUE_TIMEOUT, None]) if job.timeout_reply else
                         _error(job.request_id, TimeoutError("Timed out waiting for lossless decode capacity")))
                self.send(frame)

    def _decode_parked(self, job: _ParkedDecode) -> None:
        # Take a FIFO ticket only when this group's worker is ready to decode.
        # Neither queued group calls nor already-decoded handler arguments hold
        # process budget. In particular, a gateway handler can make a nested RPC.
        payload = None
        keeps_batch = False
        try:
            if self.closed or job.reservation.cancelled:
                return
            try:
                job.reservation.reserve(job.size)
            except (wire._DecodeWaitTimeout, ConnectionError):
                return  # the deadline monitor or connection teardown owns the response
            with self._decode_condition:
                payload = self._take_parked(job)
            if payload is None or self.closed:
                return
            prepare, args = payload
            function, call_args = prepare(*args)
            keeps_batch = job.batch and function == self.server._execute_batch
        except wire.WireError as exc:
            _log.warning("Closing a connection that sent a malformed frame: %s", exc)
            self.close()
            return
        except Exception as exc:
            function, call_args = self.send, (_error(job.request_id, exc),)
        finally:
            job.reservation.close()
            if job.batch and payload is not None and not keeps_batch:
                # If still parked, expiry owns this ID. Otherwise only a live
                # _execute_batch job will clear its own cancellation state.
                with self.batch_lock:
                    self.batch_limits.pop(job.request_id, None)
        # _execute_batch also owns cleanup if close races the end of decoding.
        if not self.closed or keeps_batch:
            function(*call_args)

    def send(self, frame: Tuple[List[Any], int]) -> None:
        try:
            self.transport.send(*frame)
        except TimeoutError as exc:
            _log.warning("Closing a connection that stopped reading: %s", exc)
            self.close()
        except (ConnectionError, OSError):
            self.close()

    def post(self, name: str, frame: Tuple[List[Any], int]) -> None:
        with self._condition:
            if self.closed:
                return
            self._events[name] = frame  # replaces an unsent older event
            if self._writer is None:
                self._writer = Thread(target=self._write_events, name="unienv-remote-events", daemon=True)
                self._writer.start()
            self._condition.notify()

    def _write_events(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self.closed or self._events)
                if self.closed:
                    return
                frame = self._events.pop(next(iter(self._events)))
            self.send(frame)

    def unsubscribe(self, name: str) -> None:
        resource = self.subscriptions.pop(name, None)
        if resource is not None:
            with self.server._lock:
                resource.subscribers = tuple(c for c in resource.subscribers if c is not self)
        with self._condition:
            self._events.pop(name, None)

    def close(self) -> None:
        with self._condition:
            if self.closed:
                return
            self.closed = True
            self._events.clear()
            self._condition.notify_all()
        self.decode_budget.close()
        if self.stream is not None:
            self.stream.close()
        with self._decode_condition:
            for job in tuple(self._parked.values()):
                self._take_parked(job)
                if job.batch:
                    with self.batch_lock:
                        self.batch_limits.pop(job.request_id, None)
            self._decode_condition.notify_all()
        if self.codec_link is not None:
            self.codec_link.close()
            self.transport._codec_link = None
        self.transport.close()
        # ``subscribe`` and ``_open`` check ``closed`` and register this connection under the
        # server lock, so this snapshot cannot miss one that saw the connection still open.
        with self.server._lock:
            names, factories = list(self.subscriptions), list(self.factories)
        for name in names:
            self.unsubscribe(name)
        for factory in factories:
            self.server._release_use(self, factory)


class RemoteServer:
    """Serve registered objects to :class:`RemoteClient` connections.

    Example::

        with RemoteServer() as server:
            server.register("sim", env)  # or register_recursive() to also host its world and nodes
            server.serve("tcp://0.0.0.0:7000")  # blocks; or listen() in the background

    Each registered root runs on its own worker thread, shared by every hosted object
    with the same world; calls on them are executed there one at a time, in arrival
    order, whichever client sent them. Only the methods in ``protocol.METHODS`` can be
    called. :meth:`register_factory` hosts an object that is built when a client first
    opens it and closed once no client uses it.

    Replies are sent from the worker, so a client that stops reading would stall every
    client of that worker. ``send_timeout`` bounds time without write progress on TCP,
    Unix and plain WebSocket sockets where supported (see :class:`Transport`). On
    expiry only that connection is closed. ``None`` or positive infinity disables it.
    Set ``lossless=False`` to decline clients' optional lossless codec offers.
    ``stream_codecs=False`` disables ordered sensor codecs, or pass an allow-list
    of codec names. ``max_nvenc_sessions`` limits live hardware encoders per
    server (default 2, 0 selects CPU fallback only).
    """

    @property
    def send_timeout(self) -> Optional[float]:
        """Write-idle timeout for new connections; ``None`` disables it."""
        return self._send_timeout

    @send_timeout.setter
    def send_timeout(self, value: Optional[float]) -> None:
        self._send_timeout = _normalize_send_timeout(value)
        _check_send_timeout_supported(self._send_timeout)

    def __init__(self, *, max_frame_size: int = wire.DEFAULT_MAX_FRAME_SIZE,
                 send_timeout: Optional[float] = 60.0, lossless: bool = True,
                 stream_codecs: Union[bool, Collection[str]] = True, max_nvenc_sessions: int = 2) -> None:
        self.max_frame_size, self.send_timeout = max_frame_size, send_timeout
        self.lossless = lossless
        if type(max_nvenc_sessions) is not int or max_nvenc_sessions < 0:
            raise ValueError("max_nvenc_sessions must be a non-negative integer")
        if not isinstance(stream_codecs, bool):
            if (not isinstance(stream_codecs, Collection) or isinstance(stream_codecs, str)
                    or not all(isinstance(name, str) for name in stream_codecs)):
                raise ValueError("stream_codecs must be a bool or a collection of codec names")
            stream_codecs = frozenset(stream_codecs)
        self._stream_allow = stream_codecs
        self._max_nvenc_sessions = max_nvenc_sessions
        self._video_sessions = None
        self._resources: Dict[str, _Resource] = {}
        self._factories: Dict[str, _Factory] = {}
        self._names: Dict[int, str] = {}  # id(object) -> resource name
        self._groups: Dict[int, _Group] = {}  # id(world or base env) -> group
        self._listeners: List[Listener] = []
        self._connections: List[_Connection] = []
        self._threads: List[Thread] = []
        self._lock = Lock()
        self._closed = Event()

    # ------------------------------------------------------------------ registration

    def register(self, name: str, obj: Hosted, *, close: bool = True,
                 backend: Optional[ComputeBackend] = None, device: Optional[Any] = None,
                 publish_results: bool = True) -> str:
        """Host ``obj`` (an ``Env``, ``World``, ``WorldNode``, ``DataTransformation`` or ``Policy``) under ``name``.

        Only ``obj`` itself is exposed; use :meth:`register_recursive` to also expose
        the world and nodes it is built from. Objects sharing a world (e.g. an env and
        its world registered separately) run on the same worker. Registering an object
        that is already hosted returns its existing name. With ``close=True`` the server
        closes ``obj`` (on its worker) when it shuts down.

        A ``Policy`` runs on its own worker like an env; the observations and contexts a
        client sends are rebuilt on the policy's backend / device. Host a ``FuncPolicy``
        as ``FuncPolicyBasedPolicy(func_policy)``.

        A ``DataTransformation`` has no backend of its own: ``backend`` / ``device``
        (default: numpy, no device) are where the source spaces and data of its
        calls are rebuilt on the server. Other objects use their own.
        """
        return self._register(name, obj, close=close, recursive=False, backend=backend, device=device,
                              publish_results=publish_results)

    def register_recursive(self, name: str, obj: Hosted, *, close: bool = True) -> str:
        """Like :meth:`register`, but also expose everything ``obj`` is built from.

        An env built on a ``WorldEnv`` also exposes ``name/world`` and ``name/node``
        (the root node), and every node exposes its world (``<node name>/world``, unless
        already hosted) and its children as ``<node name>/<child>``, so clients can
        compose them in components mode. Objects already hosted keep their first name.
        """
        return self._register(name, obj, close=close, recursive=True)

    def _register(self, name: str, obj: Hosted, *, close: bool, recursive: bool,
                  backend: Optional[ComputeBackend] = None, device: Optional[Any] = None,
                  publish_results: bool = True) -> str:
        if not isinstance(name, str) or not name:
            raise ValueError("Resource names must be non-empty strings")
        _kind(obj)
        if (backend is not None or device is not None) and not isinstance(obj, DataTransformation):
            raise ValueError("backend / device are only given for a DataTransformation (others have their own)")
        base = obj.unwrapped if isinstance(obj, (Env, Policy)) else obj
        world = base.world if isinstance(base, (WorldEnv, WorldNode)) else (base if isinstance(base, World) else None)
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Server is closed")
            group = self._groups.get(id(world)) if world is not None else None
            group = group or self._groups.get(id(base))
            created = group is None
            if created:
                group = _Group(name)
            added: Dict[str, _Resource] = {}
            names: Dict[int, str] = {}
            try:
                self._expose(name, obj, group, added, names, recursive)
            except Exception:
                if created:
                    group.queue.put(None)
                raise
            for resource in added.values():
                if resource.kind == "transformation":
                    from unienv_interface.backends.numpy import NumpyComputeBackend
                    resource.backend, resource.device = backend or NumpyComputeBackend, device
                resource.publish_results = publish_results
                resource.static = resource.descriptor()
            self._resources.update(added)
            self._names.update(names)
            group.resources.extend(added.values())
            for key in {id(base), id(world)} - {id(None)}:
                self._groups.setdefault(key, group)
            if close and all(owned is not obj for owned in group.owned):
                group.owned.append(obj)
        return self._names[id(obj)]

    def _expose(self, name: str, obj: Hosted, group: _Group, added: Dict[str, _Resource],
                names: Dict[int, str], recursive: bool) -> str:
        existing = self._names.get(id(obj)) or names.get(id(obj))
        if existing is not None:
            return existing
        if name in self._resources or name in added or name in self._factories:
            raise ValueError(f"Resource name {name!r} is already registered")
        kind = _kind(obj)
        resource = _Resource(name, obj, kind, group)
        added[name], names[id(obj)] = resource, name
        if recursive:
            related = resource.related
            for key in ("world", "node"):
                if related.get(key) is not None:
                    self._expose(f"{name}/{key}", related[key], group, added, names, recursive)
            for child_name, child in related.get("children", {}).items():
                self._expose(f"{name}/{quote(child_name, safe='')}", child, group, added, names, recursive)
        return name

    def register_factory(self, name: str, factory: Callable[[], Hosted], *, release_after: Optional[float] = 60.0,
                         backend: Optional[ComputeBackend] = None, device: Optional[Any] = None) -> str:
        """Host the object ``factory()`` builds, only while clients use it.

        The object is built on its own worker thread when a client first opens ``name``
        (``client.env(name)``, ``client.resource(name)``, ...; its spaces and attributes
        are read then), and closed there ``release_after`` seconds after the last client
        that opened it disconnects or calls ``close()`` on its proxy (``0``: at once,
        ``None``: never). The next client gets a newly built object, which it resets
        first like any fresh env. ``backend`` / ``device`` are given for a factory of
        ``DataTransformation`` s, as in :meth:`register`. Only the object itself is
        hosted (no :meth:`register_recursive` counterpart).
        """
        if not isinstance(name, str) or not name:
            raise ValueError("Resource names must be non-empty strings")
        if not callable(factory):
            raise TypeError(f"factory must be callable, got {type(factory).__name__}")
        if release_after is not None and not release_after >= 0:
            raise ValueError(f"release_after must be >= 0 seconds or None, got {release_after!r}")
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError("Server is closed")
            if name in self._resources or name in self._factories:
                raise ValueError(f"Resource name {name!r} is already registered")
            record = _Factory(name, factory, release_after, backend, device)
            self._factories[name] = record
            self._groups[id(record)] = record.group
        return name

    # ------------------------------------------------------------------ factory-built objects

    def _open(self, connection: _Connection, record: _Factory, request_id: int) -> None:
        """Worker side of ``open``: build the object if needed and count ``connection`` as a user."""
        try:
            with self._lock:
                record.generation += 1  # a release queued before this open no longer applies
            if record.resource is None:
                self._build(record)
            with self._lock:
                if connection.closed:  # its close() already released what it used
                    if not record.users:
                        self._schedule_release(record)
                    return
                record.users.add(connection)
                connection.factories.add(record)
                resource = record.resource
            group = record.group
            descriptor = dict(self._descriptor(connection, resource), factory=True)
            frame = wire.encode([request_id, OK, descriptor], max_size=connection.max_frame_size)
            connection.seen[group] = group.version
        except BaseException as exc:  # e.g. SystemExit from the factory: still answer, keep the worker
            frame = _error(request_id, exc)
        connection.send(frame)

    def _build(self, record: _Factory) -> None:
        obj = record.make()
        try:
            kind = _kind(obj)
            if kind != "transformation" and (record.backend is not None or record.device is not None):
                raise ValueError("backend / device are only given for a DataTransformation (others have their own)")
            resource = _Resource(record.name, obj, kind, record.group)
            if kind == "transformation":
                from unienv_interface.backends.numpy import NumpyComputeBackend
                resource.backend, resource.device = record.backend or NumpyComputeBackend, record.device
            resource.static = resource.descriptor()
        except BaseException:
            self._close_quietly(obj)
            raise
        resource.factory = record
        group = record.group
        group.version += 1  # clients see the spaces of a rebuilt object as an update
        resource.version = group.version
        with self._lock:
            record.resource = resource
            group.resources, group.owned = [resource], [obj]
            self._resources[record.name] = resource

    def _release_use(self, connection: _Connection, record: _Factory) -> None:
        """``connection`` stopped using ``record``'s object (``release`` call or disconnect)."""
        with self._lock:
            connection.factories.discard(record)
            if connection in record.users:
                record.users.discard(connection)
                if not record.users:
                    self._schedule_release(record)
        connection.unsubscribe(record.name)  # a connection only follows what it has open

    def _schedule_release(self, record: _Factory) -> None:
        """Queue closing the object in ``release_after`` seconds, unless it is opened again (holds the lock)."""
        record.generation += 1
        if record.timer is not None:
            record.timer.cancel()
            record.timer = None
        if record.resource is None or record.release_after is None or self._closed.is_set():
            return
        task = (self._release_if_idle, (record, record.generation))
        if record.release_after == 0:
            record.group.queue.put(task)
        else:
            record.timer = Timer(record.release_after, record.group.queue.put, args=(task,))
            record.timer.daemon = True
            record.timer.start()

    def _release_if_idle(self, record: _Factory, generation: int) -> None:
        """Worker side of a release: close the object if nobody opened it since the release was queued."""
        with self._lock:
            resource = record.resource
            if record.generation != generation or record.users or resource is None or self._closed.is_set():
                return
            record.resource, record.timer = None, None
            record.group.resources, record.group.owned = [], []
            self._resources.pop(record.name, None)
            resource.released = True
            subscribers, resource.subscribers = resource.subscribers, ()
        for connection in subscribers:
            connection.subscriptions.pop(record.name, None)
        self._close_quietly(resource.obj)

    @staticmethod
    def _close_quietly(obj: Any) -> None:
        if not callable(getattr(obj, "close", None)):
            return
        try:
            obj.close()
        except Exception:
            _log.exception("Closing a hosted object failed")

    def _links(self, resource: _Resource) -> Dict[str, Any]:
        """Names of the hosted objects ``resource`` links to (unhosted ones are left out)."""
        def hosted(obj: Any) -> Optional[str]:
            return None if obj is None else self._names.get(id(obj))
        links: Dict[str, Any] = {}
        related = resource.related
        if "world" in related:
            links["world"] = hosted(related["world"])
        if "node" in related:
            links["node"] = hosted(related["node"])
        if "children" in related:
            links["children"] = {key: hosted(child) for key, child in related["children"].items()
                                 if hosted(child) is not None}
        return links

    def _descriptor(self, connection: _Connection, resource: _Resource) -> Dict[str, Any]:
        descriptor = dict(resource.static, **self._links(resource), spaces=resource.space_update())
        if connection.batch:
            descriptor["group"] = resource.group.id
        return descriptor

    @property
    def resources(self) -> List[str]:
        """Names of every hosted resource (factories included, built or not)."""
        return list(dict.fromkeys([*self._resources, *self._factories]))

    # ------------------------------------------------------------------ connections

    def listen(self, address: str = "tcp://127.0.0.1:0") -> str:
        """Accept connections on ``address`` in the background; return the bound address.

        ``address`` is ``tcp://host:port``, ``unix:///path`` or ``ws://host:port``
        (the latter requires ``websockets``, from the ``network`` extra).
        """
        if self._closed.is_set():
            raise RuntimeError("Server is closed")
        listener = listen(address, on_connect=self._accept, serve_connection=self._serve,
                          max_frame_size=self.max_frame_size)
        with self._lock:
            self._listeners.append(listener)
        return listener.address

    def serve(self, address: str = "tcp://127.0.0.1:0") -> None:
        """Listen on ``address`` and block until :meth:`close` (or Ctrl-C)."""
        _log.info("Serving %s on %s", ", ".join(self._resources), self.listen(address))
        try:
            self._closed.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.close()

    def connect(self, **client_options: Any) -> RemoteClient:
        """An in-process client over a :class:`MemoryTransport` (mainly for tests)."""
        from .client import RemoteClient
        client_side, server_side = MemoryTransport.pair(self.max_frame_size)
        self._accept(server_side)
        return RemoteClient(client_side, **client_options)

    def _accept(self, transport: Transport) -> None:
        thread = Thread(target=self._serve, args=(transport,), name="unienv-remote-reader", daemon=True)
        with self._lock:
            self._threads = [t for t in self._threads if t.is_alive()] + [thread]
        thread.start()

    def _serve(self, transport: Transport) -> None:
        """Read requests from one connection until it closes."""
        transport.send_timeout = self.send_timeout
        connection = _Connection(self, transport)
        with self._lock:
            if self._closed.is_set():
                transport.close()
                return
            self._connections.append(connection)
        try:
            while not connection.closed:
                document, buffers = transport.recv()
                message = wire.parse(document)
                if type(message) is list and len(message) >= 2 and message[1] == CODEC_LINK:
                    if connection.codec_link is None:
                        raise wire.WireError("Adaptive compression was not negotiated")
                    connection.codec_link.receive(message, buffers)
                    continue
                self._dispatch(connection, message, buffers)
                del document, message, buffers
        except wire.WireError as exc:
            _log.warning("Closing a connection that sent a malformed frame: %s", exc)
        except (ConnectionError, OSError):
            pass
        except Exception:  # never let a bad request kill the reader thread uncleanly
            _log.exception("Closing a connection after an unexpected error")
        finally:
            connection.close()
            with self._lock:
                if connection in self._connections:
                    self._connections.remove(connection)

    def _dispatch(self, connection: _Connection, message: Any, buffers: List[Any]) -> None:
        if (type(message) is not list or len(message) not in (5, 6) or type(message[0]) is not int
                or type(message[1]) is not str or type(message[2]) is not str):
            raise wire.WireError("Requests must be [id, target, method, args, kwargs]")
        received = monotonic() if buffers and connection.lossless is not None else None
        request_id, target, method = message[0], message[1], message[2]
        batch = target == "" and method == "batch"
        size = 0
        if received is not None and (target or batch):
            size = wire._preflight_lossless(message[3:5], buffers, connection.max_frame_size)
        wait = DEFAULT_DECODE_WAIT
        if len(message) == 6:
            wait = message.pop()
            if (not size or not connection.decode_queue or (wait is not None
                    and (type(wait) not in (int, float) or not 0 <= wait <= TIMEOUT_MAX))):
                raise wire.WireError("Invalid lossless request admission timeout")
        if size:
            wire_size = getattr(buffers, "overhead", 8 + 8 * len(buffers)) + sum(map(len, buffers))
            retained = wire_size + _parsed_size(message, 4 * connection.max_frame_size - wire_size)
            deadline = received + wait if wait is not None else None
        if target == "" and method in ("open", "release"):
            args = connection.restore(message, buffers)[0]
            valid = type(args) is list and len(args) == 1 and type(args[0]) is str
            record = self._factories.get(args[0]) if valid else None
            if record is None:
                connection.send(_error(request_id, KeyError(f"No factory-hosted resource named {args!r}")))
            elif method == "open":
                record.group.queue.put((self._open, (connection, record, request_id)))
            else:
                self._release_use(connection, record)
                if connection.stream is not None:
                    connection.stream.release(args[0])
                connection.send(wire.encode([request_id, OK, None]))
            return
        if batch:
            try:
                group, plan = self._plan_batch(connection, message)
                if plan is None:
                    return
                args = connection, request_id, plan, buffers, LOSSLESS_CODEC if size else None
                if size:
                    connection.park(group, request_id, (self._prepare_batch, args), size, retained, deadline,
                                    batch_count=len(plan))
                else:
                    invoke = self._prepare_batch(*args)
                    if invoke[0] == self._execute_batch:
                        connection.start_batch(request_id, len(plan))
                        group.queue.put(invoke)
                    else:
                        invoke[0](*invoke[1])
            except wire.WireError:
                raise
            except Exception as exc:
                connection.send(_error(request_id, exc))
            return
        if target == "":
            try:
                args, kwargs = connection.restore(message, buffers)
                if method == "stream_resync" and connection.stream is not None:
                    if (type(args) is not list or not args or kwargs or len(args) > MAX_BATCH_CALLS
                            or any(type(name) is not str or name not in self._resources for name in args)):
                        raise ValueError("Invalid stream resync targets")
                    connection.stream.resync(args, request_id)
                    value = None
                else:
                    value = self._protocol_call(connection, method, args, kwargs)
                if method == "hello":
                    negotiated = {}
                    if connection.batch:
                        negotiated["batch"] = BATCH_VERSION
                    if connection.lossless is not None:
                        negotiated["codecs"] = [ADAPTIVE_CODEC if connection.codec_link is not None else LOSSLESS_CODEC]
                    if connection.decode_queue:
                        negotiated["decode_queue"] = DECODE_QUEUE_VERSION
                    offered_stream = kwargs.get("features")
                    if isinstance(offered_stream, dict) and "stream_codecs" in offered_stream:
                        version = offered_stream["stream_codecs"]
                        version = version.get("version") if type(version) is dict else None
                        negotiated["stream_codecs"] = {
                            "version": STREAM_SOURCE_VERSION if version == STREAM_SOURCE_VERSION else STREAM_VERSION,
                            "leaves": connection.stream.spec if connection.stream else {},
                            "max_nvenc_sessions": self._max_nvenc_sessions if self._stream_allow else 0,
                        }
                    if negotiated:
                        value["features"] = negotiated
                connection.send(wire.encode([request_id, OK, value], max_size=connection.max_frame_size))
            except wire.WireError:
                raise
            except Exception as exc:
                connection.send(_error(request_id, exc))
            return
        resource = self._resources.get(target)
        exc = None
        if ((resource is not None and resource.factory is not None and connection not in resource.factory.users)
                or (resource is None and target in self._factories)):
            exc = _not_open(target)
        elif resource is None or method not in resource.methods:
            exc = (KeyError(f"No resource named {target!r}") if resource is None else
                   AttributeError(f"{resource.kind} {target!r} does not expose {method!r}"))
        if exc is not None:
            if not size:
                connection.restore(message, buffers)  # validate without admitting an unauthorized decode
            connection.send(_error(request_id, exc))
            return
        if size:
            payload = self._prepare_lossless_call, (connection, resource, message, buffers)
            connection.park(resource.group, request_id, payload, size, retained, deadline)
            return
        try:
            args, kwargs = connection.restore(message, buffers, resource.backend, resource.device)
            if type(args) is not list or type(kwargs) is not dict:
                raise wire.WireError("Request args must be a list and kwargs a dict")
            resource.group.queue.put((self._execute, (connection, resource, request_id, method, args, kwargs)))
        except wire.WireError:
            raise
        except Exception as exc:  # e.g. the hosted backend cannot represent a dtype
            connection.send(_error(request_id, exc))

    def _prepare_lossless_call(self, connection: _Connection, resource: _Resource, message: List[Any],
                               buffers: List[Any]) -> Tuple:
        request_id, _, method = message[:3]
        args, kwargs = connection.restore(message, buffers, resource.backend, resource.device, lossless=LOSSLESS_CODEC)
        if type(args) is not list or type(kwargs) is not dict:
            raise wire.WireError("Request args must be a list and kwargs a dict")
        return self._execute, (connection, resource, request_id, method, args, kwargs)

    def _protocol_call(self, connection: _Connection, method: str, args: Any, kwargs: Any) -> Any:
        if method == "hello":
            if connection.lossless is not None or connection.stream is not None:
                raise ValueError("Cannot renegotiate a lossless connection" if connection.lossless is not None
                                 else "Cannot renegotiate a stream codec connection")
            version = kwargs.get("version")
            if version != PROTOCOL_VERSION:
                raise ValueError(f"Protocol version {version!r} is not supported (server: {PROTOCOL_VERSION})")
            limit = kwargs.get("max_frame_size")
            if type(limit) is int and limit > 0:
                connection.max_frame_size = min(limit, connection.transport.max_frame_size)
            if kwargs.get("compress"):
                from .compression import parse_spec
                connection.compress = parse_spec(kwargs["compress"])
                connection.compress_key = repr(sorted(connection.compress.items()))
            features = kwargs.get("features")
            versions = features.get("batch") if isinstance(features, dict) else None
            codecs = features.get("codecs") if isinstance(features, dict) else None
            if connection.codec_link is not None:
                connection.codec_link.close()
                connection.codec_link = connection.transport._codec_link = None
            connection.lossless = None
            connection.decode_queue = False
            connection.transport._exact_sizes = False
            if self.lossless and isinstance(codecs, list):
                adaptive = ADAPTIVE_CODEC in codecs
                if adaptive or LOSSLESS_CODEC in codecs:
                    from .lossless import available, LinkTuner
                    if available():
                        try:
                            connection.decode_budget.configure(connection.max_frame_size)
                        except ValueError as exc:
                            _log.warning("Declining lossless compression: %s", exc)
                        else:
                            connection.lossless = LOSSLESS_CODEC
                    if connection.lossless is not None:
                        queue_versions = features.get("decode_queue")
                        connection.decode_queue = (isinstance(queue_versions, list) and any(
                            type(v) is int and v == DECODE_QUEUE_VERSION for v in queue_versions))
                        connection.transport._exact_sizes = True
                        if adaptive:
                            connection.codec_link = connection.transport._codec_link = LinkTuner(connection.transport)
            offer = features.get("stream_codecs") if isinstance(features, dict) else None
            if (type(offer) is dict and type(offer.get("version")) is int
                    and offer["version"] in (STREAM_VERSION, STREAM_SOURCE_VERSION)):
                from .stream_codecs import parse_spec, source_mismatch, space_sources, StreamEncoder
                allow = self._stream_allow
                offered = offer.get("leaves")
                if isinstance(offered, dict) and allow is not True:
                    offered = {k: v for k, v in offered.items()
                               if allow and isinstance(v, dict) and type(v.get("codec")) is str and v["codec"] in allow}
                spec = parse_spec(offered, allow_sources=offer["version"] == STREAM_SOURCE_VERSION) if allow else {}
                if spec:
                    scoped = {kind: opts["sources"] for kind, opts in spec.items() if "sources" in opts}
                    if scoped:
                        with self._lock:
                            hosted = [r.spaces for r in self._resources.values()
                                      if r.kind == "env" and r.factory is None]
                            has_factories = bool(self._factories and kwargs.get("factories"))
                        outputs = [tuple(space for attr, space in zip(SPACES, spaces) if attr != "action_space")
                                   for spaces in hosted]
                        obs_index = SPACES.index("observation_space")
                        unresolved = any(spaces[obs_index] is None for spaces in hosted)
                        if not (has_factories or unresolved):
                            available = space_sources(scoped, (space for spaces in outputs for space in spaces))
                            errors = []
                            for kind, sources in scoped.items():
                                names = available.get(kind, set())
                                missing = [source for source in sources if source not in names]
                                if missing:
                                    errors.append(source_mismatch(kind, names, missing, partial=len(missing) < len(sources)))
                            if errors:
                                raise ValueError("; ".join(errors))
                    try:
                        connection.decode_budget.configure(connection.max_frame_size)
                    except ValueError as exc:
                        _log.warning("Declining stream compression: %s", exc)
                    else:
                        sessions = None
                        if spec.get("image", {}).get("codec") == "h264":
                            from .stream_video import VideoSessions
                            with self._lock:
                                if self._video_sessions is None:
                                    self._video_sessions = VideoSessions(self._max_nvenc_sessions)
                                sessions = self._video_sessions
                        connection.stream = StreamEncoder(spec, sessions)
                        connection.transport._exact_sizes = True
            connection.batch = (isinstance(versions, list)
                                and any(type(v) is int and v == BATCH_VERSION for v in versions))
            resources = {}
            for name, resource in list(self._resources.items()):
                if resource.factory is not None:
                    continue  # listed below, opened on demand
                group = resource.group
                connection.seen.setdefault(group, group.version)  # read before the spaces
                resources[name] = self._descriptor(connection, resource)
            if kwargs.get("factories"):  # clients that know how to open them
                for name in list(self._factories):
                    resources[name] = {"kind": None, "factory": True}
            return {"version": PROTOCOL_VERSION, "resources": resources, "max_frame_size": connection.max_frame_size}
        if method == "batch_cancel":
            if not connection.batch:
                raise ValueError("The batch feature was not negotiated")
            if (type(args) is not list or len(args) != 2 or not all(type(arg) is int for arg in args)
                    or not 0 <= args[1] < MAX_BATCH_CALLS or kwargs != {}):
                raise ValueError("batch_cancel needs [batch request ID, last entry index] and no kwargs")
            request_id, last_index = args
            with connection.batch_lock:
                if request_id in connection.batch_limits:
                    connection.batch_limits[request_id] = min(connection.batch_limits[request_id], last_index)
            return None
        if method in ("subscribe", "unsubscribe"):
            name = args[0]
            if method == "unsubscribe" and (name in connection.subscriptions or name in self._factories):
                connection.unsubscribe(name)  # allowed after the factory object was released
                return None
            resource = self._resources.get(name)
            if resource is None and name in self._factories or (
                    resource is not None and resource.factory is not None and connection not in resource.factory.users):
                raise _not_open(name)
            if resource is None or resource.kind != "env":
                raise KeyError(f"No environment named {name!r}")
            if method == "subscribe":
                with self._lock:  # see _Connection.close
                    if connection.closed:
                        raise ConnectionError("Connection closed")
                    if name not in connection.subscriptions:
                        connection.subscriptions[name] = resource
                        resource.subscribers += (connection,)
            elif method == "unsubscribe":
                connection.unsubscribe(name)
            return None
        raise AttributeError(f"Unknown protocol method {method!r}")

    # ------------------------------------------------------------------ worker side

    def _plan_batch(self, connection: _Connection, message: List[Any]) -> Tuple[Any, Optional[List]]:
        """Validate routing before queueing a raw or compressed batch."""
        request_id, args, kwargs = message[0], message[3], message[4]
        if not connection.batch:
            raise ValueError("The batch feature was not negotiated")
        if (type(args) is not list or len(args) != 1 or type(args[0]) is not list or kwargs != {}
                or not 1 <= len(args[0]) <= MAX_BATCH_CALLS):
            raise wire.WireError(f"A batch needs a list of 1 to {MAX_BATCH_CALLS} calls and no kwargs")
        group, plan = None, []
        for index, entry in enumerate(args[0]):
            if (type(entry) is not list or len(entry) not in (4, 5) or type(entry[0]) is not str
                    or type(entry[1]) is not str or (len(entry) == 5 and entry[4] is not True)):
                raise wire.WireError("Batch entries must be [target, method, args, kwargs, optional tick flag]")
            target, method, raw_args, raw_kwargs = entry[:4]
            stop_on_none = len(entry) == 5
            try:
                resource = self._resources.get(target)
                if resource is None:
                    if target in self._factories:
                        raise _not_open(target)
                    raise KeyError(f"No resource named {target!r}")
                self._check_batch_access(connection, resource)
                if method not in resource.methods:
                    raise AttributeError(f"{resource.kind} {target!r} does not expose {method!r}")
                if stop_on_none and (resource.kind != "world" or method != "step"):
                    raise ValueError("Only a World.step call can require elapsed time")
                if group is not None and resource.group is not group:
                    raise ValueError("Batch calls must share one resource group")
                group = resource.group
                plan.append((resource, method, raw_args, raw_kwargs, stop_on_none))
            except Exception as exc:
                self._end_batch(connection, request_id, [index, *_error_fields(exc)])
                return None, None
        return group, plan

    def _prepare_batch(self, connection: _Connection, request_id: int, plan: List,
                       buffers: List[Any], codec: Optional[str]) -> Tuple:
        # Validate the entire batch before running any entry.
        decoder = wire._Decoder(buffers, None, None, allow_codecs=False, lossless=codec)
        calls = []
        for index, (resource, method, raw_args, raw_kwargs, stop_on_none) in enumerate(plan):
            try:
                decoder.set_backend(resource.backend, resource.device)
                args, kwargs = decoder.value(raw_args, 4), decoder.value(raw_kwargs, 4)
                if (type(args) is not list or type(kwargs) is not dict or not all(type(k) is str for k in kwargs)):
                    raise wire.WireError("Batch call args must be a list and kwargs a string-keyed dict")
                calls.append((resource, method, args, kwargs, stop_on_none))
            except wire.WireError:
                raise
            except Exception as exc:
                self._end_batch(connection, request_id, [index, *_error_fields(exc)])
                return None
        decoder.finish()
        return self._execute_batch, (connection, request_id, calls)

    @staticmethod
    def _check_batch_access(connection: _Connection, resource: _Resource) -> None:
        if resource.released or (resource.factory is not None and connection not in resource.factory.users):
            raise _not_open(resource.name)

    def _entry_reply(self, connection: _Connection, resource: _Resource, request_id: int, method: str,
                     args: List[Any], kwargs: Dict[str, Any], stop_on_none: bool = False):
        # Both dispatch paths format host errors here, with the same traceback.
        try:
            if resource.released:
                raise _not_open(resource.name)
            group = resource.group
            seen = connection.seen.get(group, 0)
            value = getattr(resource.obj, method)(*args, **kwargs)
            if method in RESET_METHODS:
                self._check_spaces(group)
            if resource.subscribers and method in PUBLISHED_METHODS and resource.publish_results:
                self._publish(resource, method, value)
            if connection.stream is not None:
                value = connection.stream.result(resource, method, value, kwargs.get("mask"),
                                                 connection.max_frame_size, request_id)
            if connection.compress:
                value = self._compress(connection, resource, method, value)
            if stop_on_none and value is None:
                return None, [MISSING_ELAPSED_TIME]
            message = [request_id, OK, value]
            if group.version > seen:
                message.append({r.name: r.space_update() for r in group.resources if r.version > seen})
            if connection.lossless is None:
                frame = wire.encode(message, max_size=connection.max_frame_size)
            else:
                codec, rate = connection.encoding()
                link = connection.codec_link
                frame = wire.encode(message, max_size=connection.max_frame_size,
                                    lossless=codec, lossless_rate=rate,
                                    lossless_backoff=link.backoff if rate is not None and link is not None else None)
            connection.seen[group] = group.version
            return frame, None
        except BaseException as exc:  # e.g. SystemExit from the hosted object: still answer, keep the worker
            if connection.stream is not None:
                connection.stream.invalidate(resource.name)
            return None, _error_fields(exc)

    def _execute(self, connection: _Connection, resource: _Resource, request_id: int, method: str,
                 args: List[Any], kwargs: Dict[str, Any]) -> None:
        frame, error = self._entry_reply(connection, resource, request_id, method, args, kwargs)
        connection.send(frame if error is None else wire.encode([request_id, ERROR, error]))

    @staticmethod
    def _end_batch(connection: _Connection, request_id: int, error: Optional[List[Any]]) -> None:
        if not connection.closed:
            connection.send(wire.encode([request_id, BATCH_END, error]))

    def _execute_batch(self, connection: _Connection, request_id: int,
                       calls: List[Tuple[_Resource, str, List[Any], Dict[str, Any], bool]]) -> None:
        complete = False
        try:
            if connection.closed:
                return
            # Factory access can change while the job is queued. Do not start a partial batch.
            for index, (resource, *_) in enumerate(calls):
                try:
                    self._check_batch_access(connection, resource)
                except Exception as exc:
                    self._end_batch(connection, request_id, [index, *_error_fields(exc)])
                    return
            for index, (resource, method, args, kwargs, stop_on_none) in enumerate(calls):
                with connection.batch_lock:
                    if connection.closed or index > connection.batch_limits[request_id]:
                        return
                frame, error = self._entry_reply(connection, resource, request_id, method, args, kwargs, stop_on_none)
                if error is not None:
                    self._end_batch(connection, request_id, [index, *error])
                    return
                # Send before the next hook/tick can reuse the value's buffers, just as
                # for a single call. No aggregate frame or extra copy is needed.
                connection.send(frame)
            self._end_batch(connection, request_id, None)
            complete = True
        finally:
            with connection.batch_lock:
                cancelled = connection.batch_limits.pop(request_id) < len(calls) - 1
            if connection.stream is not None and (cancelled or not complete):
                for resource, *_ in calls:
                    connection.stream.invalidate(resource.name)

    def _check_spaces(self, group: _Group) -> None:
        """Bump the version of resources whose spaces changed (cheap identity check first)."""
        for resource in group.resources:
            if resource.kind == "world":
                continue
            spaces = tuple(getattr(resource.obj, attr, None) for attr in SPACES)
            if all(new is old for new, old in zip(spaces, resource.spaces)):
                continue
            documents = tuple(_document(space) for space in spaces)
            resource.spaces = spaces
            if documents != resource.documents:
                resource.documents = documents
                group.version += 1
                resource.version = group.version

    def _compress(self, connection: _Connection, resource: _Resource, method: str, value: Any) -> Any:
        if not connection.compress:
            return value
        from .compression import compress_result
        return compress_result(value, resource, method, connection.compress)

    def publish(self, name: str, method: str, value: Any) -> None:
        """Send ``value`` to the subscribers of hosted env ``name`` as the result of ``method``.

        For results the server did not produce itself, e.g. steps of a hosted env driven on the
        server's side while remote clients watch. ``method`` is ``"reset"``, ``"reload"`` or
        ``"step"``; ``value`` is what that method returned. Thread-safe; a no-op without subscribers.
        Register objects that publish all their own events with ``publish_results=False``, so the
        server does not publish their remote calls a second time.
        """
        if method not in PUBLISHED_METHODS:
            raise ValueError(f"Only {sorted(PUBLISHED_METHODS)} results are published, not {method!r}")
        resource = self._resources.get(name)
        if resource is None or resource.kind != "env":
            raise KeyError(f"No hosted environment named {name!r}")
        if resource.subscribers:
            self._publish(resource, method, value)

    def _publish(self, resource: _Resource, method: str, value: Any) -> None:
        with resource.publish_lock:
            self._publish_locked(resource, method, value)

    def _publish_locked(self, resource: _Resource, method: str, value: Any) -> None:
        resource.sequence += 1
        frames: Dict[Any, Optional[Tuple[List[Any], int]]] = {}  # by compression: None if it failed
        for connection in resource.subscribers:
            codec, rate = connection.encoding()
            link = connection.codec_link
            backoff = link.backoff if rate is not None and link is not None else None
            # Raw and forced frames are shareable; adaptive peers have their
            # own incompressibility backoff and should not share its state.
            key = (connection.compress_key, codec, rate, backoff, connection.max_frame_size if codec else None)
            if key not in frames:
                try:
                    payload = self._compress(connection, resource, method, value)
                    frames[key] = wire.encode([resource.name, EVENT, [method, resource.sequence, payload]], copy=True,
                                              lossless=codec, lossless_rate=rate, lossless_backoff=backoff,
                                              max_size=connection.max_frame_size if codec else None)
                except Exception as exc:  # never fails the call that produced the result
                    _log.warning("Cannot publish %s of %r: %s", method, resource.name, exc)
                    frames[key] = None
            frame = frames[key]
            if frame is None:
                continue
            if frame[1] > connection.max_frame_size:
                _log.warning("Cannot publish %s of %r to a client: the %d-byte frame exceeds its %d-byte limit",
                             method, resource.name, frame[1], connection.max_frame_size)
                continue
            connection.post(resource.name, frame)

    # ------------------------------------------------------------------ shutdown

    def close(self) -> None:
        """Stop listening, drop every connection, close owned objects on their workers."""
        with self._lock:
            if self._closed.is_set():
                return
            self._closed.set()
            listeners, connections, threads = list(self._listeners), list(self._connections), list(self._threads)
            for record in self._factories.values():
                if record.timer is not None:
                    record.timer.cancel()
        for connection in connections:
            connection.close()
        for listener in listeners:
            listener.close()
        for thread in threads:
            thread.join()
        groups = {id(group): group for group in self._groups.values()}.values()
        for group in groups:
            group.queue.put((self._close_owned, (group,)))
            group.queue.put(None)
        for group in groups:
            group.thread.join()

    @staticmethod
    def _close_owned(group: _Group) -> None:
        for obj in reversed(group.owned):
            try:
                obj.close()
            except Exception:
                _log.exception("Closing a hosted object failed")

    def __enter__(self) -> RemoteServer:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
