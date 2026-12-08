"""Safe wire format: one JSON document plus raw binary attachments. No pickle.

A frame is::

    u32 buffer count | u32 JSON length | u64 length per buffer | UTF-8 JSON | buffers...

(all little-endian). Plain JSON carries ``None``, bools, ints, strings, lists and
string-keyed dicts. Everything else is a JSON object tagged with the reserved key
``"__t"``:

==========  ===========================================================  ======================
tag         fields                                                       decodes to
==========  ===========================================================  ======================
``tuple``   ``v``: list of values                                        ``tuple``
``dict``    ``v``: list of ``[key, value]`` pairs                         ``dict`` (any hashable
                                                                         keys, or one using
                                                                         ``"__t"`` as a key)
``float``   ``v``: ``"nan"``, ``"inf"`` or ``"-inf"``                    non-finite ``float``
``bytes``   ``b``: buffer index                                          ``bytes``
``nd``      ``d``: dtype string, ``s``: shape, ``b``: buffer index;      array of the receiver's
            or ``c``: codec, ``o``: codec options, ``b``: index list     backend and device
``space``   ``v``: ``space_to_json`` document                            ``Space``
``graph``   ``v``: dict of the ``GraphInstance`` fields                  ``GraphInstance``
==========  ===========================================================  ======================

NumPy scalars travel as 0-d arrays (``np.str_`` / ``np.bytes_`` as ``str`` / ``bytes``); torch / JAX
arrays are sent as NumPy arrays.
Anything else raises ``TypeError``: no arbitrary objects are ever reconstructed.
Decoding validates every frame (sizes, buffer references, dtype allowlist,
shape x itemsize == length, nesting depth) and raises ``WireError`` otherwise.
"""

from __future__ import annotations

import json
import math
import re
import struct
import sys
from collections import deque
from functools import lru_cache
from threading import Condition, TIMEOUT_MAX
from time import monotonic
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

from weakref import WeakSet

import numpy as np

from unienv_interface.backends import get_backend_from_tensor
from unienv_interface.backends.serialization import _dtype_context, _dtype_table
from unienv_interface.space import Space
from unienv_interface.space.spaces.graph import GraphInstance
from unienv_interface.space.space_utils.serialization_utils import json_to_space, space_to_json

from .protocol import LOSSLESS_CODEC

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

if TYPE_CHECKING:
    from unienv_interface.backends import ComputeBackend
    from .lossless import CompressionBackoff

__all__ = [
    "StreamCodec", "register_stream_codec", "WireError", "SpaceJSON", "SpaceError", "CodecArray", "ArrayCodec", "register_codec", "get_codec",
    "encode", "split", "parse", "restore", "dumps", "loads", "DEFAULT_MAX_FRAME_SIZE",
]

DEFAULT_MAX_FRAME_SIZE: int = 256 * 1024 * 1024
MAX_DEPTH: int = 64
MAX_BUFFERS: int = 1 << 16
MAX_NDIM: int = 32
TAG: str = "__t"

_HEAD = struct.Struct("<II")
_GRAPH_FIELDS: Tuple[str, ...] = ("n_nodes", "n_edges", "nodes_features", "edges_features", "edges")
_DTYPE_RE = re.compile(r"[<>|=]?(b1|[iu][1248]|f[248]|c(8|16))")
_DTYPES: Dict[str, np.dtype] = {}
_NONFINITE = {"nan": math.nan, "inf": math.inf, "-inf": -math.inf}
_SMALL_ARRAY_BYTES = 2048  # below this, ``tobytes`` is cheaper than a zero-copy view
# orjson's Unicode, float and oversized integer spelling need not match the
# v2 stdlib envelope. Keep its fast path for documents whose spelling agrees.
# A cheap C-level check for long digit runs. Matches inside strings only
# cause conservative fallback; they never affect accepted input or values.
_JSON_DIGITS = bytes.maketrans(b"0123456789", b"1" * 10)
_JSON_WIDE_INTEGER = b"1" * 19
_dumps = json.JSONEncoder(allow_nan=False, check_circular=False, separators=(",", ":")).encode


class WireError(ValueError):
    """A frame is malformed or violates the wire format's limits."""


class FrameBuffers(list):
    """Attachments and the exact number of wire bytes before them."""

    def __init__(self, overhead: int) -> None:
        super().__init__()
        self.overhead = overhead


_decode_capacity = Condition()
_decode_limit = 4 * DEFAULT_MAX_FRAME_SIZE
_decode_used = 0
_parked_used = 0
_decode_tickets = deque()
_decode_connections = WeakSet()


def set_lossless_decode_budget(max_bytes: int) -> None:
    """Set the process-wide cap for each of the lossless decode and parked request pools.

    The cap must cover the frame limit of every lossless connection. Configure
    smaller frame limits when using a smaller budget. Already admitted decodes
    and parked requests are unaffected; arrays retained by application code are not counted.
    """
    if type(max_bytes) is not int or max_bytes <= 0:
        raise ValueError("Lossless decode budget must be a positive number of bytes")
    global _decode_limit
    with _decode_capacity:
        if any(peer.frame_limit > max_bytes for peer in _decode_connections):
            raise ValueError("Lossless decode budget must cover every negotiated frame limit")
        _decode_limit = max_bytes
        _decode_capacity.notify_all()


def _try_park(size: int) -> bool:
    global _parked_used
    with _decode_capacity:
        if _parked_used + size > _decode_limit:
            return False
        _parked_used += size
        return True


def _unpark(size: int) -> None:
    global _parked_used
    with _decode_capacity:
        _parked_used -= size


class DecodeBudget:
    """Per-connection slice of the process-wide lossless decode budget."""

    def __init__(self) -> None:
        self.used = 0
        self.closed = False
        self.frame_limit = 0

    def configure(self, frame_limit: int) -> None:
        with _decode_capacity:
            if self.closed:
                raise ConnectionError("Connection closed while configuring lossless decode capacity")
            if frame_limit > _decode_limit:
                raise ValueError(f"Lossless decode budget of {_decode_limit} bytes cannot cover "
                                 f"the negotiated {frame_limit}-byte frame limit")
            self.frame_limit = frame_limit
            if frame_limit:
                _decode_connections.add(self)
            else:
                _decode_connections.discard(self)

    def reservation(self, deadline: Optional[float] = None) -> _DecodeReservation:
        return _DecodeReservation(self, deadline)

    def close(self) -> None:
        with _decode_capacity:
            self.closed = True
            _decode_connections.discard(self)
            _decode_capacity.notify_all()


class _DecodeWaitTimeout(TimeoutError):
    pass


class _DecodeReservation:
    def __init__(self, budget: DecodeBudget, deadline: Optional[float]) -> None:
        self.budget, self.deadline = budget, deadline
        self.size = 0
        self.cancelled = False

    def reserve(self, size: int) -> None:
        # Admit whole frames in ticket order. Only decode-ready jobs take a
        # ticket; a job behind a running handler must not block other groups.
        global _decode_used
        assert not self.size and 0 < size <= self.budget.frame_limit
        with _decode_capacity:
            _decode_tickets.append(self)
            try:
                while not (self.budget.closed or self.cancelled):
                    left = None if self.deadline is None else self.deadline - monotonic()
                    if left is not None and left <= 0:
                        raise _DecodeWaitTimeout("Timed out waiting for lossless decode capacity")
                    if (_decode_tickets[0] is self and self.budget.used + size <= 2 * self.budget.frame_limit
                            and _decode_used + size <= _decode_limit):
                        _decode_used += size
                        self.budget.used += size
                        self.size = size
                        return
                    _decode_capacity.wait(None if left is None else min(left, TIMEOUT_MAX))
                raise ConnectionError("Connection closed or request cancelled while waiting for lossless decode capacity")
            finally:
                _decode_tickets.remove(self)
                _decode_capacity.notify_all()

    def cancel(self) -> None:
        with _decode_capacity:
            self.cancelled = True
            _decode_capacity.notify_all()

    def close(self) -> None:
        if self.size:
            global _decode_used
            with _decode_capacity:
                _decode_used -= self.size
                self.budget.used -= self.size
                self.size = 0
                _decode_capacity.notify_all()


class SpaceJSON:
    """An already serialized space (``space_to_json`` output); encodes as a ``space`` tag."""

    __slots__ = ("document",)

    def __init__(self, document: Dict[str, Any]) -> None:
        self.document = document


class CodecArray:
    """An array leaf the encoder compresses with a registered :class:`ArrayCodec`."""

    __slots__ = ("array", "codec", "options")

    def __init__(self, array: np.ndarray, codec: str, options: Dict[str, Any]) -> None:
        self.array, self.codec, self.options = array, codec, options


class StreamArray:
    """A negotiated stream leaf with pre-encoded payloads and reference metadata."""

    def __init__(self, dtype, shape, codec, options, blobs):
        self.dtype, self.shape, self.codec, self.options, self.blobs = dtype, shape, codec, options, blobs


class StreamCodec:
    """Stateful array codec; each invocation gets its own opaque row reference.

    ``encode`` returns ``(blob, new_reference, keyframe)`` (or None for a raw
    fallback). ``decode`` returns ``(array, new_reference)``. A missing encoder
    reference requires an independently decodable keyframe. References belong
    to the connection, not the registered codec object.
    """

    kind: str
    temporal = True
    device_input = mosaic = False

    def available(self):
        return True

    def supports(self, dtype, shape, options):
        raise NotImplementedError

    def encode(self, array, previous, options):
        raise NotImplementedError

    def decode(self, blob, dtype, shape, previous, key, options):
        raise NotImplementedError


_STREAM_CODECS: Dict[str, StreamCodec] = {}


def register_stream_codec(name: str, codec: StreamCodec) -> None:
    """Register a named ordered-stream codec on both peers."""
    if name in _STREAM_CODECS:
        raise ValueError(f"Stream codec {name!r} is already registered")
    _STREAM_CODECS[name] = codec


class ArrayCodec:
    """Interface of a pluggable array codec (see :func:`register_codec`)."""

    def encode(self, array: np.ndarray, options: Dict[str, Any]) -> List[bytes]:
        raise NotImplementedError

    def decode(self, blobs: Sequence[memoryview], dtype: np.dtype, shape: Tuple[int, ...],
               options: Dict[str, Any]) -> np.ndarray:
        raise NotImplementedError


_CODECS: Dict[str, ArrayCodec] = {}


def register_codec(name: str, codec: ArrayCodec) -> None:
    """Register an array codec under ``name`` (needed on both peers)."""
    _CODECS[name] = codec


def get_codec(name: Any) -> ArrayCodec:
    if name == LOSSLESS_CODEC:
        from . import lossless  # noqa: F401  registers the optional built-in codec
    else:
        from . import compression  # noqa: F401  registers the lossy codecs
    codec = _CODECS.get(name) if isinstance(name, str) else None
    if codec is None:
        raise WireError(f"Unknown array codec {name!r}")
    return codec


def _wire_dtype(dtype: np.dtype) -> bool:
    return dtype.fields is None and _DTYPE_RE.fullmatch(dtype.str) is not None


def _dtype(text: Any) -> np.dtype:
    dtype = _DTYPES.get(text) if isinstance(text, str) else None
    if dtype is None:
        if not isinstance(text, str) or _DTYPE_RE.fullmatch(text) is None:
            raise WireError(f"Unsupported array dtype {text!r}")
        dtype = _DTYPES[text] = np.dtype(text)
    return dtype


def _shape(shape: Any, itemsize: int) -> Tuple[int, ...]:
    if type(shape) is not list or len(shape) > MAX_NDIM:
        raise WireError(f"Invalid array shape {shape!r}")
    extent = itemsize
    for n in shape:
        if type(n) is not int or n < 0:
            raise WireError(f"Invalid array shape {shape!r}")
        if n:  # NumPy checks the nonzero extent even for empty arrays.
            extent *= n
    if extent > sys.maxsize:
        raise WireError(f"Array shape {shape!r} is too large")
    return tuple(shape)


# ---------------------------------------------------------------------------- encoding

def _planar_image(array: np.ndarray) -> bool:
    # Dense CHW viewed as HWC: copy one contiguous plane at a time instead
    # of reading channels interleaved. Leave other strides/layouts to NumPy.
    if (array.ndim != 3 or array.shape[2] not in (3, 4)
            or array.dtype.itemsize > 4 or array.nbytes < 64 * 1024):
        return False
    height, width, _ = array.shape
    itemsize = array.dtype.itemsize
    return array.strides == (width * itemsize, itemsize, height * width * itemsize)


def _copy_planar_image(array: np.ndarray) -> np.ndarray:
    out = np.empty(array.shape, array.dtype)
    for channel in range(array.shape[2]):
        out[..., channel] = array[..., channel]
    return out


class _Encoder:
    __slots__ = ("buffers", "sizes", "copy", "lossless", "lossless_rate", "lossless_backoff", "saved", "lossless_bytes", "stdlib_json")

    def __init__(self, copy: bool, lossless: Optional[str], lossless_rate: Optional[int],
                 lossless_backoff: Optional[CompressionBackoff]) -> None:
        self.buffers: List[Any] = []
        self.sizes: List[int] = []
        self.copy, self.lossless, self.lossless_rate = copy, lossless, lossless_rate
        self.lossless_backoff = lossless_backoff
        self.saved = self.lossless_bytes = 0
        self.stdlib_json = False

    def attach(self, data: Any, size: int) -> int:
        self.buffers.append(data)
        self.sizes.append(size)
        return len(self.buffers) - 1

    def array(self, array: np.ndarray) -> Dict[str, Any]:
        dtype = array.dtype
        if not _wire_dtype(dtype):
            raise TypeError(f"Cannot send arrays of dtype {dtype}")
        if self.lossless == LOSSLESS_CODEC:
            from .lossless import try_encode
            encoded = try_encode(array, self.lossless_rate, self.lossless_backoff)
            if encoded is not None:
                blob, options = encoded
                size = len(blob)
                self.saved += array.nbytes - size
                self.lossless_bytes += size
                return {TAG: "nd", "d": dtype.str, "s": list(array.shape), "c": self.lossless,
                        "o": options, "b": [self.attach(blob, size)]}
        if array.nbytes < _SMALL_ARRAY_BYTES:
            data = array.tobytes()
        elif not array.flags.c_contiguous and _planar_image(array):
            data = _copy_planar_image(array).reshape(-1).view(np.uint8)
        elif self.copy:
            data = array.tobytes()
        else:
            # Zero-copy: the caller sends the frame before the array can change.
            data = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        return {TAG: "nd", "d": dtype.str, "s": list(array.shape), "b": self.attach(data, array.nbytes)}

    def value(self, value: Any, depth: int) -> Any:
        kind = type(value)
        if kind is str or kind is int or kind is bool or value is None:
            return value
        if kind is float:
            if math.isfinite(value):
                # These four exact spellings are common in step replies. For
                # other floats, keep the original encoder's formatting.
                if _orjson is not None and value not in (0.0, 1.0, -1.0):
                    self.stdlib_json = True
                return value
            return {TAG: "float", "v": "nan" if value != value else ("inf" if value > 0 else "-inf")}
        if depth >= MAX_DEPTH:
            raise ValueError(f"Values nested deeper than {MAX_DEPTH} levels cannot be sent")
        depth += 1
        if kind is np.ndarray:
            return self.array(value)
        if isinstance(value, dict):
            if all(type(key) is str for key in value) and TAG not in value:
                return {key: self.value(item, depth) for key, item in value.items()}
            return {TAG: "dict", "v": [[self.value(key, depth), self.value(item, depth)] for key, item in value.items()]}
        if isinstance(value, list):
            return [self.value(item, depth) for item in value]
        if isinstance(value, tuple):
            return {TAG: "tuple", "v": [self.value(item, depth) for item in value]}
        if isinstance(value, np.generic) and not isinstance(value, (str, bytes)):  # np.str_ / np.bytes_: below
            return self.array(np.asarray(value))
        if isinstance(value, (bool, int, str)):  # subclasses, e.g. IntEnum
            return self.value((bool if isinstance(value, bool) else int if isinstance(value, int) else str)(value), depth)
        if isinstance(value, float):
            return self.value(float(value), depth)
        if isinstance(value, (bytes, bytearray, memoryview)):
            data = value if type(value) is bytes and not self.copy else bytes(value)
            return {TAG: "bytes", "b": self.attach(data, len(data))}
        if isinstance(value, Space):
            try:
                document = space_to_json(value)
            except NotImplementedError as exc:
                raise TypeError(str(exc)) from exc
            return {TAG: "space", "v": self.value(document, depth)}
        if isinstance(value, SpaceJSON):
            return {TAG: "space", "v": self.value(value.document, depth)}
        if isinstance(value, GraphInstance):
            return {TAG: "graph", "v": {name: self.value(getattr(value, name), depth) for name in _GRAPH_FIELDS}}
        if isinstance(value, StreamArray):
            self.stdlib_json = True
            return {TAG: "nd", "d": value.dtype.str, "s": list(value.shape), "t": value.codec,
                    "o": value.options, "b": [self.attach(blob, len(blob)) for blob in value.blobs]}
        if isinstance(value, CodecArray):
            self.stdlib_json = True  # options are already a JSON document
            array = value.array
            blobs = get_codec(value.codec).encode(array, value.options)
            return {TAG: "nd", "d": array.dtype.str, "s": list(array.shape), "c": value.codec,
                    "o": value.options, "b": [self.attach(blob, len(blob)) for blob in blobs]}
        try:
            array = get_backend_from_tensor(value).to_numpy(value)
        except Exception:
            raise TypeError(f"Cannot send a value of type {type(value).__module__}.{type(value).__qualname__}") from None
        return self.array(np.asarray(array))


def _json_bytes(value: Any, stdlib: bool) -> bytes:
    if _orjson is not None and not stdlib:
        try:
            document = _orjson.dumps(value)
        except _orjson.JSONEncodeError:
            pass
        else:
            if document.isascii() and b"\x7f" not in document:
                return document
    return _dumps(value).encode()


_NO_WAIT_FIELD = object()


def encode(value: Any, *, copy: bool = False, max_size: Optional[int] = None,
           lossless: Optional[str] = None, lossless_rate: Optional[int] = None,
           lossless_backoff: Optional[CompressionBackoff] = None,
           lossless_wait: Any = _NO_WAIT_FIELD) -> Tuple[List[Any], int]:
    """Encode ``value`` into frame parts ``[header, json, *buffers]`` and the frame size.

    Large arrays are attached zero-copy unless ``copy`` is set, so the parts must be
    sent before those arrays change. ``lossless`` selects a negotiated codec for
    eligible attachments without increasing the frame budget. Raises ``TypeError``
    for unsupported values. ``lossless_rate`` supplies an adaptive bandwidth estimate.
    For a negotiated request envelope, ``lossless_wait`` adds an admission timeout
    only if the resulting frame has lossless attachments.
    """
    encoder = _Encoder(copy, lossless, lossless_rate, lossless_backoff)
    node = encoder.value(value, 0)
    if encoder.saved and lossless_wait is not _NO_WAIT_FIELD:
        node.append(lossless_wait)  # negotiated request-only admission deadline
        encoder.stdlib_json = True
    document = _dumps(node).encode() if _orjson is None else _json_bytes(node, encoder.stdlib_json)
    sizes = encoder.sizes
    header = _HEAD.pack(len(sizes), len(document))
    if sizes:
        header += struct.pack(f"<{len(sizes)}Q", *sizes)
    total = len(header) + len(document) + sum(sizes)
    if encoder.saved:
        from .lossless import expansion_limit
        if encoder.saved + encoder.lossless_bytes > expansion_limit(encoder.lossless_bytes):
            return encode(value, copy=copy, max_size=max_size)
    if max_size is not None and encoder.saved and total + encoder.saved > max_size:
        # Do not use compression to bypass the frame budget. Near the limit,
        # try the original encoding in case only the codec tags pushed it over.
        return encode(value, copy=copy, max_size=max_size)
    if max_size is not None and total > max_size:
        raise ValueError(f"Frame of {total} bytes exceeds the {max_size}-byte limit")
    return [header, document, *encoder.buffers], total


def dumps(value: Any) -> bytes:
    """Encode ``value`` as one contiguous frame."""
    return b"".join(encode(value, copy=True)[0])


# ---------------------------------------------------------------------------- decoding

def read_header(head: bytes, max_size: int) -> Tuple[int, int]:
    """Validate the fixed 8-byte header; return ``(buffer count, JSON length)``."""
    count, length = _HEAD.unpack(head)
    if count > MAX_BUFFERS or length > max_size:
        raise WireError("Frame header exceeds the size limits")
    return count, length


def split(data: Any, max_size: int = DEFAULT_MAX_FRAME_SIZE) -> Tuple[memoryview, List[memoryview]]:
    """Split one contiguous (preferably writable) frame into its JSON and buffers."""
    view = memoryview(data).cast("B")
    if len(view) > max_size:
        raise WireError(f"Frame of {len(view)} bytes exceeds the {max_size}-byte limit")
    if len(view) < 8:
        raise WireError("Truncated frame header")
    count, length = read_header(bytes(view[:8]), max_size)
    offset = 8 + 8 * count
    if offset > len(view):
        raise WireError("Truncated frame header")
    sizes = struct.unpack(f"<{count}Q", view[8:offset]) if count else ()
    if offset + length + sum(sizes) != len(view):
        raise WireError("Frame length does not match its header")
    document = view[offset:offset + length]
    offset += length
    buffers = FrameBuffers(offset)
    for size in sizes:
        buffers.append(view[offset:offset + size])
        offset += size
    return document, buffers


def _reject_constant(name: str) -> Any:
    raise WireError(f"Non-standard JSON constant {name}")


def parse(document: Any) -> Any:
    """Parse the JSON part of a frame (strict JSON; tags are not resolved yet)."""
    try:
        raw = bytes(document)
        # orjson can round wide integers to float. Let the stdlib handle them.
        # Error text also comes from there, including the rejection of named
        # constants and overflow/Unicode cases orjson does not accept.
        if _orjson is not None and _JSON_WIDE_INTEGER not in raw.translate(_JSON_DIGITS):
            try:
                return _orjson.loads(raw)
            except _orjson.JSONDecodeError:
                pass
        return json.loads(raw, parse_constant=_reject_constant)
    except WireError:
        raise
    except (ValueError, RecursionError) as exc:
        raise WireError(f"Invalid frame JSON: {exc}") from None


#: Dtypes used, in order, when the receiving backend lacks one: wider (lossless) ones first,
#: then narrower ones, as JAX itself does for 64-bit types without ``jax_enable_x64``.
_FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "int8": ("int16", "int32", "int64"), "int16": ("int32", "int64"), "int32": ("int64",), "int64": ("int32",),
    "uint8": ("int16", "int32", "int64"), "uint16": ("int32", "int64", "uint32"),
    "uint32": ("int64", "uint64", "int32"), "uint64": ("int64", "uint32"),
    "float16": ("float32", "float64"), "float32": ("float64",), "float64": ("float32",),
    "complex64": ("complex128",), "complex128": ("complex64",),
}


def _resolve_backend_dtype(name: str, alternatives: Tuple[str, ...], backend: ComputeBackend,
                           context: Optional[bool]) -> Tuple[Optional[str], Any]:
    dtypes = _dtype_table(backend, context)
    if name in dtypes:
        return name, dtypes[name]
    for alternative in alternatives:
        if alternative in dtypes:
            return alternative, dtypes[alternative]
    return None, None


@lru_cache(maxsize=128)
def _cached_backend_dtype(name: str, alternatives: Tuple[str, ...], backend: ComputeBackend,
                          context: bool) -> Tuple[Optional[str], Any]:
    return _resolve_backend_dtype(name, alternatives, backend, context)


def _backend_dtype(name: str, backend: ComputeBackend) -> Tuple[Optional[str], Any]:
    context = _dtype_context(backend)
    alternatives = _FALLBACKS.get(name, ())
    if context is None:
        return _resolve_backend_dtype(name, alternatives, backend, context)
    return _cached_backend_dtype(name, alternatives, backend, context)


def _backend_dtype_name(name: str, backend: ComputeBackend) -> Optional[str]:
    """The dtype name ``backend`` stores ``name`` data as (``None`` if it has no suitable one)."""
    return _backend_dtype(name, backend)[0]


def _to_backend(array: np.ndarray, backend: ComputeBackend, device: Optional[object]) -> Any:
    if not array.dtype.isnative:
        array = array.astype(array.dtype.newbyteorder("="))
    source = array.dtype.name
    name, dtype = _backend_dtype(source, backend)
    if name is None:
        raise TypeError(f"{backend.simplified_name} cannot represent dtype {source}")
    if name != source:
        array = array.astype(name)
    return backend.from_numpy(array, dtype=dtype, device=device)


def _space_document_for(document: Any, backend: ComputeBackend) -> Any:
    """``document`` with the dtypes ``backend`` lacks replaced like :func:`_to_backend` does for arrays."""
    if isinstance(document, list):
        return [_space_document_for(item, backend) for item in document]
    if not isinstance(document, dict):
        return document
    result = {key: _space_document_for(item, backend) for key, item in document.items()}
    dtype = result.get("dtype")
    if isinstance(dtype, str):
        result["dtype"] = _backend_dtype_name(dtype, backend) or dtype
    return result


class SpaceError:
    """Stands in for a space the receiver cannot rebuild (see ``restore(space_errors=...)``)."""

    __slots__ = ("message",)

    def __init__(self, message: str) -> None:
        self.message = message

    def __repr__(self) -> str:
        return f"SpaceError({self.message!r})"


def _preflight_lossless(node: Any, buffers: Sequence[Any], max_size: int, *, stream: bool = False) -> int:
    """Validate the entire lossless expansion before any array is allocated."""
    from .lossless import expansion_limit

    expanded = compressed = 0
    indices = set()
    stream_expanded = stream_compressed = 0
    # Stack depth follows JSON nesting; don't recurse into codec options.
    end = object()
    stack = [iter((node,))]
    while stack:
        item = next(stack[-1], end)
        if item is end:
            stack.pop()
            continue
        if type(item) is list:
            stack.append(iter(item))
        elif type(item) is dict:
            if item.get(TAG) != "nd":
                stack.append(iter(item.values()))
                continue
            stream_leaf = stream and "t" in item
            if not stream_leaf and item.get("c") != LOSSLESS_CODEC:
                continue
            dtype = _dtype(item.get("d"))
            shape = _shape(item.get("s"), dtype.itemsize)
            refs = item.get("b")
            if type(refs) is not list or not refs or (not stream_leaf and len(refs) != 1):
                raise WireError("Invalid codec array")
            length = 0
            for index in refs:
                if type(index) is not int or not 0 <= index < len(buffers) or index in indices:
                    raise WireError(f"Invalid buffer reference {index!r}")
                indices.add(index)
                length += len(buffers[index])
            size = math.prod(shape) * dtype.itemsize
            if stream_leaf:
                stream_expanded += size
                stream_compressed += length
            else:
                expanded += size
                compressed += length
    if indices:
        wire_size = getattr(buffers, "overhead", 8 + 8 * len(buffers)) + sum(map(len, buffers))
        if wire_size + expanded - compressed + stream_expanded - stream_compressed > max_size:
            raise WireError(f"Frame exceeds the {max_size}-byte limit")
        if expanded > expansion_limit(compressed):
            raise WireError(f"Lossless frame exceeds the {expansion_limit(compressed)}-byte expansion limit")
    return expanded + stream_expanded


class _Decoder:
    __slots__ = ("buffers", "used", "backend", "device", "convert", "allow_codecs", "lenient_spaces",
                 "lossless", "stream")

    def __init__(self, buffers: Sequence[Any], backend: Optional[ComputeBackend], device: Optional[object],
                 allow_codecs: bool = True, lenient_spaces: bool = False, *,
                 lossless: Optional[str] = None, stream=None) -> None:
        self.buffers = buffers
        self.used = [False] * len(buffers)
        self.set_backend(backend, device)
        self.allow_codecs, self.lenient_spaces = allow_codecs, lenient_spaces
        self.lossless = lossless
        self.stream = stream

    def set_backend(self, backend: Optional[ComputeBackend], device: Optional[object]) -> None:
        self.backend, self.device = backend, device
        self.convert = backend is not None and backend.simplified_name != "numpy"

    def finish(self) -> None:
        if not all(self.used):
            raise WireError("Frame has unreferenced buffers")

    def take(self, index: Any) -> Any:
        if type(index) is not int or not 0 <= index < len(self.buffers) or self.used[index]:
            raise WireError(f"Invalid buffer reference {index!r}")
        self.used[index] = True
        return self.buffers[index]

    def array(self, node: Dict[str, Any]) -> Any:
        dtype = _dtype(node.get("d"))
        shape = _shape(node.get("s"), dtype.itemsize)
        codec = node.get("c")
        if "t" in node:
            if self.stream is None or codec is not None:
                raise WireError("Stream codec was not negotiated")
            indices, options = node.get("b"), node.get("o")
            if type(indices) is not list or type(options) is not dict:
                raise WireError("Invalid stream array")
            array = self.stream(node["t"], dtype, shape, options, [self.take(index) for index in indices])
        elif codec is None:
            data = self.take(node.get("b"))
            if math.prod(shape) * dtype.itemsize != len(data):
                raise WireError("Array shape and dtype do not match the buffer length")
            array = np.ndarray(shape, dtype=dtype, buffer=data)
            # Shared buffer slices can be misaligned. For complex128 (the
            # only 16-byte wire dtype), PyTorch needs 16-byte alignment even
            # when NumPy reports an 8-byte-aligned array as aligned.
            if (dtype.alignment > 1 and not array.flags.aligned
                    or dtype.itemsize == 16 and array.ctypes.data % 16):
                array = array.copy()
        else:
            if codec == LOSSLESS_CODEC:
                if codec != self.lossless:
                    raise WireError("Lossless compression was not negotiated")
            elif not self.allow_codecs:
                raise WireError("Compressed arrays are not accepted here")
            indices, options = node.get("b"), node.get("o", {})
            if type(indices) is not list or type(options) is not dict:
                raise WireError("Invalid codec array")
            blobs = [self.take(index) for index in indices]
            decoder = get_codec(codec)
            try:
                array = decoder.decode(blobs, dtype, shape, options)
            except WireError:
                raise
            except Exception as exc:
                raise WireError(f"Codec {codec!r} cannot decode the array: {type(exc).__name__}: {exc}") from None
            if array.dtype != dtype or array.shape != shape:
                raise WireError(f"Codec {codec!r} returned a mismatched array")
        return _to_backend(array, self.backend, self.device) if self.convert else array

    def value(self, node: Any, depth: int) -> Any:
        kind = type(node)
        if kind is not list and kind is not dict:
            return node
        if depth >= MAX_DEPTH:
            raise WireError(f"Frame nesting exceeds {MAX_DEPTH} levels")
        depth += 1
        if kind is list:
            return [self.value(item, depth) for item in node]
        tag = node.get(TAG)
        if tag is None:
            return {key: self.value(item, depth) for key, item in node.items()}
        if tag == "nd":
            return self.array(node)
        if tag == "tuple":
            return tuple(self.value(item, depth) for item in self._list(node))
        if tag == "dict":
            result = {}
            for pair in self._list(node):
                if type(pair) is not list or len(pair) != 2:
                    raise WireError("Invalid dict entry")
                try:
                    result[self.value(pair[0], depth)] = self.value(pair[1], depth)
                except TypeError as exc:
                    raise WireError(f"Invalid dict key: {exc}") from None
            return result
        if tag == "float":
            if not isinstance(node.get("v"), str) or node["v"] not in _NONFINITE:
                raise WireError("Invalid non-finite float")
            return _NONFINITE[node["v"]]
        if tag == "bytes":
            return bytes(self.take(node.get("b")))
        if tag == "space":
            document = self.value(node.get("v"), depth)
            from unienv_interface.backends.numpy import NumpyComputeBackend
            try:
                if self.convert:
                    document = _space_document_for(document, self.backend)
                return json_to_space(document, self.backend or NumpyComputeBackend, self.device)
            except Exception as exc:
                if self.lenient_spaces:
                    return SpaceError(f"{type(exc).__name__}: {exc}")
                raise WireError(f"Invalid space: {exc}") from None
        if tag == "graph":
            fields = node.get("v")
            if type(fields) is not dict or set(fields) != set(_GRAPH_FIELDS):
                raise WireError("Invalid graph fields")
            return GraphInstance(**{name: self.value(fields[name], depth) for name in _GRAPH_FIELDS})
        raise WireError(f"Unknown tag {tag!r}")

    @staticmethod
    def _list(node: Dict[str, Any]) -> List[Any]:
        items = node.get("v")
        if type(items) is not list:
            raise WireError("Invalid tagged container")
        return items


def restore(node: Any, buffers: Sequence[Any], backend: Optional[ComputeBackend] = None,
            device: Optional[object] = None, *, allow_codecs: bool = True, lenient_spaces: bool = False,
            lossless: Optional[str] = None, max_size: int = DEFAULT_MAX_FRAME_SIZE,
            reserve: Optional[Callable[[int], None]] = None, stream=None) -> Any:
    """Resolve the tags of a parsed frame; arrays become ``backend`` arrays on ``device``.

    Every buffer must be referenced exactly once. Arrays share memory with the
    (writable) buffers when no backend conversion is needed. With ``allow_codecs=False``
    codecs are rejected except for the negotiated ``lossless`` codec, whose decoded
    attachments must also fit within ``max_size``.

    Data of a dtype ``backend`` lacks is converted to the closest one it has (e.g.
    float64 -> float32 for JAX without x64), spaces included. With ``lenient_spaces``
    a space that still cannot be rebuilt decodes to a :class:`SpaceError` instead of
    failing the whole frame.
    """
    if (lossless is not None or stream is not None) and buffers:
        size = _preflight_lossless(node, buffers, max_size, stream=stream is not None)
        if size and reserve is not None:
            reserve(size)
    return _restore_preflighted(node, buffers, backend, device, allow_codecs, lenient_spaces, lossless, stream)


def _restore_preflighted(node, buffers, backend, device, allow_codecs, lenient_spaces, lossless, stream=None):
    decoder = _Decoder(buffers, backend, device, allow_codecs, lenient_spaces, lossless=lossless, stream=stream)
    value = decoder.value(node, 0)
    decoder.finish()
    return value


def loads(data: Any, backend: Optional[ComputeBackend] = None, device: Optional[object] = None,
          max_size: int = DEFAULT_MAX_FRAME_SIZE) -> Any:
    """Decode one contiguous frame (copied once so that arrays are writable)."""
    document, buffers = split(bytearray(data), max_size)
    return restore(parse(document), buffers, backend, device)
