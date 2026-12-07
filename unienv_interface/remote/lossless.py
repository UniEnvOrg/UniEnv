"""Optional lossless wire codec, distinct from the opt-in lossy image spec."""

import logging
import math
from collections import deque
from functools import lru_cache
from threading import Condition, Lock, Thread, local
from time import monotonic
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import CODEC_LINK, LOSSLESS_CODEC
from .wire import ArrayCodec, WireError, encode, register_codec

# The audit's 8 KiB state batches don't pay for compression on LAN; camera
# payloads around 1 MiB do on 1 GbE/Wi-Fi. Try only large attachments, and
# transmit raw if they save less than 1/8 of the original bytes.
MIN_BYTES = 256 * 1024
# The fast strategy measured a higher break-even bandwidth than level 1
# on the audit's RGB and float-depth data, at a modest cost in wire bytes.
_LEVEL = -4
_log = logging.getLogger(__name__)
_load_lock = Lock()
_local = local()


@lru_cache(maxsize=1)
def _load_zstd():
    try:
        import zstandard
    except ImportError:
        _log.info("Lossless remote compression unavailable; install unienv[lossless] to enable it")
        return None
    return zstandard


def available() -> bool:
    # lru_cache alone doesn't serialize concurrent cache misses (or the log).
    with _load_lock:
        return _load_zstd() is not None


class _Zstd(ArrayCodec):
    def encode(self, array: np.ndarray, options: Dict[str, Any]) -> List[bytes]:
        zstd = _load_zstd()
        if zstd is None:
            raise WireError("Zstandard is not installed")
        compressor = getattr(_local, "compressor", None)
        if compressor is None:
            compressor = _local.compressor = zstd.ZstdCompressor(level=_LEVEL)
        raw = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
        if options.get("shuffle", False):
            raw = raw.reshape(-1, array.dtype.itemsize).T.copy()
        return [compressor.compress(raw)]

    def decode(self, blobs: Sequence[Any], dtype: np.dtype, shape: Tuple[int, ...],
               options: Dict[str, Any]) -> np.ndarray:
        nbytes = math.prod(shape) * dtype.itemsize
        shuffle = options.get("shuffle", False)
        if (len(blobs) != 1 or nbytes < MIN_BYTES or set(options) - {"shuffle"}
                or type(shuffle) is not bool or (shuffle and dtype.kind != "f")):
            raise WireError("Invalid lossless array")
        zstd = _load_zstd()
        if zstd is None:
            raise WireError("Zstandard is not installed")
        blob = blobs[0]
        # The wire decoder checks the negotiated size budget before this call.
        # Never allocate based on a different size/window advertised by zstd.
        frame = zstd.get_frame_parameters(blob)
        if frame.content_size != nbytes or frame.window_size > nbytes:
            raise WireError("Lossless array size does not match the Zstandard frame")
        decompressor = getattr(_local, "decompressor", None)
        if decompressor is None:
            decompressor = _local.decompressor = zstd.ZstdDecompressor()
        raw = decompressor.decompress(blob, max_output_size=nbytes, allow_extra_data=False)
        if len(raw) != nbytes:
            raise WireError("Lossless array size does not match the decoded buffer")
        if shuffle:
            planes = np.frombuffer(raw, np.uint8).reshape(dtype.itemsize, -1)
            return np.ascontiguousarray(planes.T).view(dtype).reshape(shape)
        return np.frombuffer(bytearray(raw), dtype=dtype).reshape(shape)


_codec = _Zstd()
register_codec(LOSSLESS_CODEC, _codec)


def try_encode(array: np.ndarray, rate: Optional[int] = None) -> Optional[Tuple[bytes, Dict[str, bool]]]:
    if array.nbytes < MIN_BYTES:
        return None
    options = {"shuffle": True} if array.dtype.kind == "f" else {}
    (blob,) = _codec.encode(array, options)
    saved = array.nbytes - len(blob)
    if saved < array.nbytes // 8:
        return None
    if rate is not None:
        # Conservative budget from the camera/depth benchmarks: include both
        # sides of the codec (with shuffling), and leave headroom for RPC costs.
        cost = 0.0002 + array.nbytes * (6e-9 if options else 7e-9)
        if saved <= rate * cost:
            return None
    return blob, options


# Off/on bands are narrower than the hot codec break-even: synchronous RPC
# adds scheduling/copy overhead that the codec microbenchmark doesn't capture.
_ENTER_RATE = 60_000_000
_EXIT_RATE = 75_000_000
_RATE_BUCKET = 5_000_000
_REPORT_EVERY = 0.75
_REPORT_TTL = 2.0


class LinkTuner:
    """One connection: estimate incoming speed, use the peer's report for outgoing frames."""

    def __init__(self, transport) -> None:
        self._transport = transport
        self._condition = Condition()
        self._pending: Optional[int] = None  # latest wins; never block the reader on writes
        self._writer: Optional[Thread] = None
        self._closed = False
        self._incoming_slow = False
        self._last_sample = 0.0
        self._streak = 0
        self._recent = deque(maxlen=3)
        self._last_report = 0.0
        self._peer_report = (0, 0.0)

    def observe(self, size: int, elapsed: float) -> None:
        """Called on the transport reader; elapsed excludes waiting for the first bytes."""
        # An off link needs a complete camera-sized sample to turn on. A
        # compressed link can use smaller frames to detect that it sped up.
        if size < (MIN_BYTES // 2 if self._incoming_slow else MIN_BYTES) or elapsed <= 0:
            return
        now = monotonic()
        if self._last_sample and now - self._last_sample >= _REPORT_TTL:
            self._incoming_slow = False
            self._streak = 0
            self._recent.clear()
        self._last_sample = now
        rate = size / elapsed
        crossing = rate >= _EXIT_RATE if self._incoming_slow else rate <= _ENTER_RATE
        self._streak = self._streak + 1 if crossing else 0
        changed = self._streak >= (2 if self._incoming_slow else 3)
        if changed:
            self._incoming_slow = not self._incoming_slow
            self._streak = 0
        self._recent.append(rate)
        if changed or (self._incoming_slow and now - self._last_report >= _REPORT_EVERY):
            # Use the fastest recent sample and round upward (conservative).
            # Quantization also lets event subscribers share encoded frames.
            measured = min(_EXIT_RATE, max(_RATE_BUCKET, math.ceil(max(self._recent) / _RATE_BUCKET) * _RATE_BUCKET))
            report = measured if self._incoming_slow else 0
            self._report(report)
            self._last_report = now

    def _report(self, rate: int) -> None:
        with self._condition:
            if self._closed:
                return
            self._pending = rate
            if self._writer is None:
                self._writer = Thread(target=self._write, name="unienv-codec-link", daemon=True)
                self._writer.start()
            self._condition.notify()

    def _write(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                rate, self._pending = self._pending, None
            try:
                self._transport.send(*encode([0, CODEC_LINK, rate]))
            except OSError:
                self._transport.close()
                return

    def receive(self, message: Any, buffers: Sequence[Any]) -> None:
        if (len(message) != 3 or type(message[0]) is not int or message[0] != 0 or buffers
                or type(message[2]) is not int or not 0 <= message[2] <= _EXIT_RATE
                or message[2] % _RATE_BUCKET != 0):
            raise WireError("Invalid codec link report")
        self._peer_report = (message[2], monotonic())

    def encoding(self) -> Tuple[Optional[str], Optional[int]]:
        rate, updated = self._peer_report
        if rate and monotonic() - updated < _REPORT_TTL:
            return LOSSLESS_CODEC, rate
        # Start raw and revert to raw if feedback runs out (including after
        # compression makes every message too small to measure reliably).
        return None, None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify()
