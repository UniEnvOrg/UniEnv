"""Opt-in codecs for ordered RemoteEnv replies (never subscription events)."""

from __future__ import annotations

import logging
import math
from threading import Lock, local
from typing import Any, Dict, Optional

import numpy as np

from unienv_interface.backends import get_backend_from_tensor
from unienv_interface.space import DictSpace, TupleSpace
from unienv_interface.space.spaces.union import UnionSpace

from .lossless import _load_zstd, available as zstd_available
from .protocol import SPACES
from .wire import StreamArray, StreamCodec, WireError, register_stream_codec, _STREAM_CODECS
from .errors import StreamSyncError

_MAX_ROWS = 512
_local = local()
_log = logging.getLogger(__name__)


def _zstd(value):
    raw = np.ascontiguousarray(value).view(np.uint8)
    compressor = getattr(_local, "compressor", None)
    if compressor is None:
        compressor = _local.compressor = _load_zstd().ZstdCompressor(level=3)
    return compressor.compress(raw)


def _unzstd(blob, dtype, shape):
    size = math.prod(shape) * dtype.itemsize
    zstd = _load_zstd()
    params = zstd.get_frame_parameters(blob)
    if params.content_size != size or params.window_size > size:
        raise WireError("Zstandard stream payload does not match its declared shape")
    decoder = getattr(_local, "decoder", None)
    if decoder is None:
        decoder = _local.decoder = zstd.ZstdDecompressor()
    data = decoder.decompress(blob, max_output_size=size, allow_extra_data=False)
    if len(data) != size:
        raise WireError("Invalid Zstandard stream payload length")
    return np.frombuffer(data, dtype).reshape(shape)


def _scale(options):
    scale = options.get("scale", 0.001)
    if type(scale) not in (float, int) or not math.isfinite(scale) or not 1e-12 <= scale <= 1e12:
        raise ValueError("Depth scale must be a positive finite number of metres per code (1e-12 to 1e12)")
    return float(scale)


class Predictor(StreamCodec):
    """One independent reference per row; keys and deltas use the same zstd extra."""

    def __init__(self, kind, *, quantized=False, temporal=True):
        self.kind, self.quantized, self.temporal = kind, quantized, temporal

    def available(self):
        return zstd_available()

    def supports(self, dtype, shape, options):
        return bool(shape) and (dtype == np.uint8 if self.kind == "image" else dtype.kind == "f" and dtype.itemsize == 4)

    def _shuffle(self, value):
        return value.reshape(-1).view(np.uint8).reshape(-1, value.dtype.itemsize).T.copy()

    def encode(self, value, previous, options):
        value = np.ascontiguousarray(value)
        if self.quantized:
            scale = _scale(options)
            # Reject rather than silently change an invalid mask or clip a distance.
            if np.any(np.isnan(value) | (value < 0) | (np.isfinite(value) & (value > np.float32(65534 * scale)))):
                return None
            finite = np.isfinite(value)
            absolute = np.full(value.shape, 65535, dtype="<u2")
            absolute[finite] = np.rint(value[finite].astype(np.float64) / scale).clip(0, 65534).astype(np.uint16)
        elif self.kind == "depth":
            absolute = value.view(np.dtype(value.dtype.str.replace("f", "u")))
        else:
            absolute = value
        # Copy any source array which a hosted env can mutate on its next tick.
        state = absolute if self.quantized else absolute.copy()
        def compressed(data):
            return _zstd(self._shuffle(data) if data.dtype.itemsize > 1 else data)

        if self.temporal and previous is not None:
            previous_value, key_size = previous
            delta = (np.bitwise_xor(absolute, previous_value) if self.kind == "depth" and not self.quantized
                     else np.subtract(absolute, previous_value, dtype=absolute.dtype.type))
            # NumPy returns native endian; put the delta back in wire byte order.
            blob = compressed(delta.astype(absolute.dtype, copy=False))
            # Clearly cheap deltas need only one compression. Compare borderline
            # ones against an actual key, and refresh the estimate on each key.
            if len(blob) + 8 <= key_size // 2:
                return blob, (state, key_size), False
            key = compressed(absolute)
            if len(blob) + 8 < len(key):
                return blob, (state, len(key)), False
        else:
            key = compressed(absolute)
        return key, (state, len(key)) if self.temporal else None, True

    def decode(self, blob, dtype, shape, previous, key, options):
        bits = np.dtype("<u2") if self.quantized else (np.dtype(dtype.str.replace("f", "u")) if self.kind == "depth" else dtype)
        if not self.temporal and not key:
            raise WireError("Stateless depth codec cannot decode a delta")
        if bits.itemsize == 1:
            value = _unzstd(blob, bits, shape)
        else:
            raw = _unzstd(blob, np.dtype("u1"), (bits.itemsize, math.prod(shape)))
            value = raw.T.copy().view(bits).reshape(shape)
        if not key:
            op = np.bitwise_xor if self.kind == "depth" and not self.quantized else np.add
            value = op(value, previous).astype(bits, copy=False)
        if self.quantized:
            out = (value.astype(np.float64) * _scale(options)).astype(dtype)
            out[value == 65535] = np.inf
        else:
            # A caller must not be able to mutate the decoder reference (nor can
            # downstream backends import a read-only bytes allocation safely).
            out = value.view(dtype).copy()
        return out, value if self.temporal else None


register_stream_codec("rgb-delta", Predictor("image"))
register_stream_codec("depth-xor", Predictor("depth"))
register_stream_codec("depth-mm", Predictor("depth", quantized=True, temporal=False))
register_stream_codec("depth-mm-delta", Predictor("depth", quantized=True))


def parse_spec(spec: Any, *, allow_sources: bool = True) -> Dict[str, Any]:
    """Parse metadata-kind selectors; everything in this offer is JSON-safe."""
    if not isinstance(spec, dict) or set(spec) - {"image", "depth"}:
        raise ValueError("stream_codecs must be a mapping of image/depth to a codec name or options")
    from . import stream_video  # registers H.264 without importing PyAV or torch
    parsed = {}
    for kind, options in spec.items():
        options = {"codec": options} if isinstance(options, str) else options
        if not isinstance(options, dict) or not isinstance(options.get("codec"), str):
            raise ValueError(f"Invalid stream codec options for {kind}")
        name = options["codec"]
        codec = _STREAM_CODECS.get(name)
        if codec is None or codec.kind != kind:
            raise ValueError(f"Unsupported stream codec {name!r} for {kind}")
        extra = {"scale"} if getattr(codec, "quantized", False) else {"encoder", "qp"} if name == "h264" else set()
        if set(options) - ({"codec", "key_interval"} | extra | ({"sources"} if allow_sources else set())):
            raise ValueError(f"Unknown options for {name}")
        interval = options.get("key_interval", 60)
        if type(interval) is not int or not 1 <= interval <= 10000:
            raise ValueError("key_interval must be an integer from 1 to 10000")
        entry = dict(options, key_interval=interval)
        if "sources" in options:
            sources = options["sources"]
            if (not isinstance(sources, (list, tuple)) or not sources or len(sources) > 512
                    or any(type(source) is not str or not source for source in sources)
                    or len(set(sources)) != len(sources)):
                raise ValueError(f"{kind} sources must be a nonempty list of distinct names (up to 512)")
            entry["sources"] = list(sources)
        if "scale" in extra:
            entry["scale"] = _scale(entry)
        if name == "h264":
            entry.setdefault("encoder", "auto")
            entry.setdefault("qp", 20)
            if entry["encoder"] not in ("auto", "cpu") or type(entry["qp"]) is not int or not 0 <= entry["qp"] <= 51:
                raise ValueError("h264 needs encoder='auto' or 'cpu' and qp from 0 to 51")
        if codec.available():
            parsed[kind] = entry
        else:
            _log.warning("Stream codec %s unavailable; using stateless encoding for %s", name, kind)
    return parsed


def missing_sources(spec, spaces):
    """Return a diagnostic for each scoped kind without a match in the given spaces."""
    available = {kind: set() for kind, options in spec.items() if "sources" in options}
    if not available:
        return {}

    def visit(space):
        if isinstance(space, DictSpace):
            for child in space.spaces.values():
                visit(child)
        elif isinstance(space, (TupleSpace, UnionSpace)):
            for child in space.spaces:
                visit(child)
        elif space is not None and getattr(space, "spaces", None) is None:
            kind, source = space.metadata.get("kind"), space.metadata.get("source")
            if isinstance(kind, str) and kind in available and isinstance(source, str):
                available[kind].add(source)

    for space in spaces:
        visit(space)
    return {kind: (f"No {kind} stream leaves match sources {spec[kind]['sources']!r}; "
                   f"available {kind} sources: {sorted(names)!r}")
            for kind, names in available.items() if names.isdisjoint(spec[kind]["sources"])}


def _rows(resource, value, mask, reset, space):
    """Map compact masked reset results back to their stable env row indices."""
    n = getattr(resource.obj, "batch_size", None)
    shape = tuple(value.shape)
    if type(n) is not int or n <= 0 or not shape:
        return None
    selected = range(n)
    if reset and mask is not None:
        try:
            if not isinstance(mask, np.ndarray):
                mask = np.asarray(get_backend_from_tensor(mask).to_numpy(mask))
            if mask.shape == (n,) and mask.dtype == np.bool_:
                selected = np.flatnonzero(mask).tolist()
        except (TypeError, ValueError, AttributeError):
            pass
    # UniEnv spaces normally include the leading batch dimension. Do not
    # reinterpret an unrelated image dimension as an env row.
    if tuple(getattr(space, "shape", ()))[0:1] != (n,):
        return None
    if shape[0] == n:
        return tuple(range(n))
    if shape[0] == len(selected):
        return tuple(selected)
    return None


class StreamEncoder:
    """Connection-owned predictor maps, separated by resource and leaf path."""

    def __init__(self, spec, video_sessions=None, *, deferred_sources=()):
        self.spec = spec
        self._deferred_sources = {kind: spec[kind] for kind in deferred_sources}
        self._checked_sources = set()
        self.video_sessions = video_sessions
        self._video_unavailable = set()
        self._warned = set()
        self._lock = Lock()
        self._resources = {}
        self._resync = {}
        self.closed = False

    def invalidate(self, name):
        # Detach the map, rather than modifying codec contexts in use by a
        # group worker (e.g. batch_cancel arrives on the reader thread).
        with self._lock:
            prior = self._resources.get(name)
            if prior is not None:
                self._resources[name] = ({}, prior[1])

    def release(self, name):
        with self._lock:
            self._resources.pop(name, None)
            self._resync.pop(name, None)

    def _warn_once(self, resource, path, reason, message):
        with self._lock:
            key = (resource.name, path, reason)
            if key in self._warned or len(self._warned) >= 128:
                return
            self._warned.add(key)
        _log.warning(message, resource.name, path, reason)

    def _fallback(self, resource, path, reason):
        self._warn_once(resource, path, reason, "Using stateless encoding for %s %r: %s")

    def check_deferred_sources(self, resource):
        if not self._deferred_sources or resource.kind != "env":
            return
        with self._lock:
            if self.closed or resource.name in self._checked_sources:
                return
            spaces = tuple(space for attr, space in zip(SPACES, resource.spaces) if attr != "action_space")
            if all(space is None for space in spaces):
                return  # some environments do not expose spaces until reset
            self._checked_sources.add(resource.name)
        for reason in missing_sources(self._deferred_sources, spaces).values():
            _log.warning("%s: %s; using stateless encoding for that kind", resource.name, reason)

    def resync(self, names, cutoff):
        with self._lock:
            if not self.closed:
                for name in names:
                    self._resync[name] = cutoff

    def close(self):
        with self._lock:
            self.closed = True
            self._resources.clear()
            self._resync.clear()
            self._checked_sources.clear()

    def result(self, resource, method, value, mask, max_size, request_id):
        reset = method in ("reset", "reload")
        if resource.kind != "env" or not isinstance(value, tuple) or not (
                (reset and len(value) == 3) or (method == "step" and len(value) == 5)):
            return value
        self.check_deferred_sources(resource)
        with self._lock:
            if self.closed:
                return value
            previous, seq = self._resources.get(resource.name, ({}, 0))
            if resource.name in self._resync and request_id > self._resync[resource.name]:
                del self._resync[resource.name]
                previous = {}
            current = {}
            if not reset:
                # A step cannot carry context. Keep its video encoder for the
                # next reset, which always emits a key, even with a reused session.
                current.update((path, base) for path, base in previous.items()
                               if path[0] == "context" and base[0][0] == "h264")
            self._resources[resource.name] = (current, seq + 1)
        remaining = max_size

        def leaf(item, space, path):
            nonlocal remaining
            options = self.spec.get(space.metadata.get("kind"))
            if options is None or not hasattr(item, "shape"):
                return item
            sources = options.get("sources")
            if sources is not None and space.metadata.get("source") not in sources:
                return item
            name = options["codec"]
            codec = _STREAM_CODECS[name]
            options = dict(options, layout=space.metadata.get("layout", "HWC"), format=space.metadata.get("format", "rgb"))
            rows = _rows(resource, item, mask, reset, space)
            shape = tuple(item.shape)
            if ((rows is None and getattr(resource.obj, "batch_size", None) is not None)
                    or (rows is not None and (not rows or len(rows) > _MAX_ROWS))):
                if rows != ():
                    self._fallback(resource, path, "unsupported batch shape or more than 512 rows")
                return item
            if not isinstance(item, np.ndarray) and not codec.device_input:
                try:
                    item = np.asarray(get_backend_from_tensor(item).to_numpy(item))
                except (TypeError, ValueError, RuntimeError, AttributeError):
                    self._fallback(resource, path, "cannot convert the array")
                    return item
            try:
                dtype = np.dtype(item.dtype if isinstance(item, np.ndarray) else str(item.dtype).split(".")[-1])
            except TypeError:
                self._fallback(resource, path, "unsupported dtype")
                return item
            if not shape or math.prod(shape) == 0 or not codec.supports(dtype, shape[1:] if rows is not None else shape, options):
                self._fallback(resource, path, "unsupported dtype or shape")
                return item
            size = math.prod(shape) * dtype.itemsize
            if size > remaining:
                self._fallback(resource, path, "decoded frame limit")
                return item
            remaining -= size
            identity = (name, dtype.str, shape, rows, options["layout"], options["format"])
            base = previous.get(path)
            same = base is not None and base[0] == identity
            force_key = reset or not same or seq % options["key_interval"] == 0
            states = base[1] if same or (base is not None and name == "h264") else ()
            if name == "h264":
                if path[0] == "context":
                    # Reset-only keys must not reserve a slot needed by a
                    # continuous observation stream on this or another env.
                    options["encoder"] = "cpu"
                options["canvas_rows"] = min(_MAX_ROWS, resource.obj.batch_size or 1)
                options["video_sessions"] = self.video_sessions
                options["video_unavailable"] = self._video_unavailable
                options["warn_video_cap"] = lambda: self._warn_once(
                    resource, path, "NVENC session cap reached", "Using libx264 for %s %r: %s")
            options["force_key"] = force_key
            if force_key and not codec.mosaic:
                states = ()
            # A video codec shares one mosaic encoder across all consumed rows.
            values = (item,) if codec.mosaic or rows is None else item
            result, keys, next_states = [], [], []
            for i, row in enumerate(values):
                coded = codec.encode(row, states[i] if states else None, options)
                if coded is None:
                    self._fallback(resource, path, f"{name} declined the input or its encoder is unavailable")
                    return item
                blob, state, key = coded
                result.append(blob)
                keys.append(key)
                next_states.append(state)
            if codec.temporal:
                current[path] = identity, next_states
            meta = {"path": list(path), "seq": seq, "keys": keys, "rows": list(rows) if rows is not None else None,
                    "layout": options["layout"], "format": options["format"]}
            for key in ("scale", "canvas_rows"):
                if key in options:
                    meta[key] = options[key]
            return StreamArray(dtype, shape, name, meta, result)

        if reset:
            return (_walk(value[0], resource.obj.context_space, ("context",), leaf),
                    _walk(value[1], resource.obj.observation_space, ("observation",), leaf), value[2])
        return (_walk(value[0], resource.obj.observation_space, ("observation",), leaf), *value[1:])


def _walk(value, space, path, leaf):
    if space is None:
        return value
    if isinstance(space, DictSpace) and isinstance(value, dict):
        return {k: _walk(v, space.spaces.get(k), (*path, k), leaf) if type(k) in (str, int) else v for k, v in value.items()}
    if isinstance(space, TupleSpace) and isinstance(value, (list, tuple)) and len(value) == len(space.spaces):
        out = [_walk(v, sub, (*path, i), leaf) for i, (v, sub) in enumerate(zip(value, space.spaces))]
        return out if isinstance(value, list) else tuple(out)
    if isinstance(space, UnionSpace) and isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], (int, np.integer)) and 0 <= value[0] < len(space.spaces):
        return (value[0], _walk(value[1], space.spaces[int(value[0])], (*path, int(value[0])), leaf))
    return value if getattr(space, "spaces", None) is not None else leaf(value, space, path)


class StreamDecoder:
    """Decode one resource's ordered replies; discard partial state on failure."""

    def __init__(self, spec):
        self.spec = spec
        self.previous = {}
        self.current = {}
        self.last_sequence = self.sequence = None

    def finish(self):
        self.previous, self.current = self.current, {}
        self.last_sequence, self.sequence = self.sequence, None

    def __call__(self, name, dtype, shape, options, blobs):
        path, seq, keys, rows = (options.get(k) for k in ("path", "seq", "keys", "rows"))
        codec = _STREAM_CODECS.get(name) if type(name) is str else None
        spec = self.spec.get(codec.kind) if codec is not None else None
        if not spec or spec["codec"] != name:
            raise WireError("Stream codec was not negotiated")
        if (type(path) is not list or not path or len(path) > 64 or any(type(x) not in (str, int) for x in path)
                or type(seq) is not int or seq < 0 or type(keys) is not list or any(type(x) is not bool for x in keys)
                or (rows is not None and (type(rows) is not list or not rows or not shape or len(rows) != shape[0]
                    or len(rows) > _MAX_ROWS or any(type(x) is not int or x < 0 for x in rows) or len(set(rows)) != len(rows)))):
            raise WireError("Invalid stream leaf metadata")
        path = tuple(path)
        if path in self.current or (self.sequence is not None and self.sequence != seq):
            raise WireError("Inconsistent stream leaf sequence or path")
        if self.last_sequence is not None and seq != self.last_sequence + 1:
            raise StreamSyncError(f"Missing reference for stream leaf {path!r} at sequence {seq}")
        self.sequence = seq
        rows = tuple(rows) if rows is not None else None
        row_shape = shape if rows is None else shape[1:]
        count = 1 if codec.mosaic or rows is None else len(rows)
        if (len(blobs) != count or len(keys) != count or not codec.supports(dtype, row_shape, options)
                or ("scale" in spec and options.get("scale") != spec["scale"])):
            raise WireError("Stream payload does not match its negotiated format")
        identity = (name, dtype.str, shape, rows, options.get("layout"), options.get("format"), options.get("canvas_rows"))
        base = self.previous.get(path)
        if not all(keys) and (base is None or base[:2] != (identity, seq - 1)):
            raise StreamSyncError(f"Missing reference for stream leaf {path!r} at sequence {seq}")
        out, states = [], []
        for i, (blob, key) in enumerate(zip(blobs, keys)):
            try:
                value, state = codec.decode(blob, dtype, shape if codec.mosaic else row_shape,
                                            None if key else base[2][i], key, options)
            except WireError:
                raise
            except Exception as exc:
                raise WireError(f"Cannot decode {name!r} stream leaf: {exc}") from None
            expected = shape if codec.mosaic else row_shape
            if value.dtype != dtype or value.shape != expected:
                raise WireError("Stream codec returned a mismatched array")
            out.append(value)
            states.append(state)
        self.current[path] = identity, seq, states
        if codec.mosaic or rows is None:
            return out[0]
        # np.stack normalizes non-native byte order on some NumPy versions.
        result = np.empty(shape, dtype=dtype)
        for dest, row in zip(result, out):
            dest[...] = row
        return result
