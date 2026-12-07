"""Optional lossless wire codec, distinct from the opt-in lossy image spec."""

import logging
import math
from functools import lru_cache
from threading import Lock, local
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import LOSSLESS_CODEC
from .wire import ArrayCodec, WireError, register_codec

# The audit's 8 KiB state batches don't pay for compression on LAN; camera
# payloads around 1 MiB do on 1 GbE/Wi-Fi. Try only large attachments, and
# transmit raw if they save less than 1/8 of the original bytes.
MIN_BYTES = 256 * 1024
# The fast strategy measured a higher break-even bandwidth than level 1
# on the audit's RGB and float-depth data, at a modest cost in wire bytes.
_LEVEL = -3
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


def try_encode(array: np.ndarray) -> Optional[Tuple[bytes, Dict[str, bool]]]:
    if array.nbytes < MIN_BYTES:
        return None
    options = {"shuffle": True} if array.dtype.kind == "f" else {}
    (blob,) = _codec.encode(array, options)
    return (blob, options) if len(blob) <= array.nbytes * 7 // 8 else None
