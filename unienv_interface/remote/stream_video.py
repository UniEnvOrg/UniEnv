"""Low-latency H.264 for the opt-in ordered stream protocol."""
from __future__ import annotations

import logging
import math
from threading import Lock
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .wire import StreamCodec, WireError, register_stream_codec


@lru_cache(maxsize=1)
def _av():
    try:
        import av
        return av
    except ImportError:
        return None


_log = logging.getLogger(__name__)
# FFmpeg AVColorSpace/AVColorPrimaries/AVColorTransferCharacteristic values:
# SMPTE 170M (BT.601), studio/limited range.
_BT601 = 6
_LIMITED = 1


class VideoSessions:
    """Server-wide nonblocking NVENC admission; each live context owns a slot."""

    def __init__(self, limit):
        self.limit = limit
        self._lock = Lock()
        self.active = 0

    def acquire(self):
        with self._lock:
            if self.active >= self.limit:
                return None
            self.active += 1
        return _Session(self)

    def release(self):
        with self._lock:
            self.active -= 1


class _Session:
    def __init__(self, pool):
        self.pool = pool
        self.ctx = None

    def __del__(self):
        # Drop the hardware context before making its slot available again.
        self.ctx = None
        self.pool.release()


def _tile_size(h, w):
    # Keep both 4:2:0 sampling and H.264 macroblocks inside each tile.
    return (h + 15) & ~15, (w + 15) & ~15


def _geometry(shape, layout, canvas_rows=None):
    h, w = shape[-2:] if layout == "CHW" else shape[-3:-1]
    n = shape[0] if len(shape) == 4 else 1
    slots = n if canvas_rows is None else canvas_rows
    columns = math.isqrt(slots - 1) + 1
    rows = (slots + columns - 1) // columns
    tile_h, tile_w = _tile_size(h, w)
    # H.264 NVENC rejects sub-146x128 surfaces on the audited driver.
    return n, h, w, columns, max(128, tile_h * rows), max(160, tile_w * columns)


def _rgb_mosaic(value, layout, fmt, geometry, torch=None):
    n, h, w, cols, height, width = geometry
    if layout == "CHW":
        value = value.movedim(-3, -1) if torch is not None else np.moveaxis(value, -3, -1)
    images = value.reshape(n, h, w, 3)
    if fmt == "bgr":
        images = images.flip((-1,)) if torch is not None else images[..., ::-1]
    th, tw = _tile_size(h, w)
    if h == th and w == tw and n % cols == 0 and h * (n // cols) == height and w * cols == width:
        tiled = images.reshape(-1, cols, h, w, 3).swapaxes(1, 2).reshape(height, width, 3)
        return tiled.contiguous() if torch is not None else np.ascontiguousarray(tiled)
    padded = (torch.zeros((height, width, 3), dtype=torch.uint8, device=value.device) if torch is not None
              else np.zeros((height, width, 3), np.uint8))
    for i, image in enumerate(images):
        y, x = (i // cols) * th, (i % cols) * tw
        # Replicate the last row/column into the 2x2 chroma block, not black
        # or another environment's pixels. The remaining padding stays black.
        tile = padded[y:y+th, x:x+tw]
        tile[:h, :w] = image
        if w != tw:
            tile[:h, w:] = image[:, -1:]
        if h != th:
            tile[h:] = tile[h-1:h]
    return padded


def _cuda_source(value):
    device = getattr(value, "__dlpack_device__", None)
    if device is None or device()[0] != 2:  # DLPack kDLCUDA
        return None
    try:
        import torch
        return value if isinstance(value, torch.Tensor) else torch.utils.dlpack.from_dlpack(value)
    except (ImportError, BufferError, TypeError, ValueError, RuntimeError):
        return None


def _cuda_frame(value, options, geometry, context):
    import torch
    from av.video.frame import CudaContext

    av = _av()
    height, width = geometry[-2:]
    index = value.device.index
    with torch.cuda.device(index):
        # Torch's primary context and the PyAV hardware frames must agree on
        # the worker thread. Keep Y/UV storage on the source device.
        rgb = _rgb_mosaic(value, options["layout"], options["format"], geometry, torch).float()
        r, g, b = rgb.unbind(-1)
        # NVENC uses a single pitch and reads UV immediately after the Y
        # raster. Passing separately allocated planes is not safe even though
        # PyAV accepts them: adjacent CUDA memory would be read as chroma.
        nv12 = torch.empty((height * 3 // 2, width), dtype=torch.uint8, device=value.device)
        y, uv = nv12[:height], nv12[height:]
        y.copy_((16.0 + .257 * r + .504 * g + .098 * b).round().clamp(16, 235))
        r, g, b = rgb.reshape(height // 2, 2, width // 2, 2, 3).mean((1, 3)).unbind(-1)
        chroma = torch.stack((128.0 - .148*r - .291*g + .439*b, 128.0 + .439*r - .368*g - .071*b), -1)
        uv.copy_(chroma.round().clamp(16, 240).reshape(height // 2, width))
        # A PyAV CUDA frame wraps the tensors without going through host RAM.
        torch.cuda.current_stream(index).synchronize()
        if context is None:
            context = CudaContext(index, primary_ctx=False, current_ctx=True)
        frame = av.VideoFrame.from_dlpack((y, uv), format="nv12", width=width, height=height,
                                          device_id=index, cuda_context=context)
    return frame, context


def _encoder(name, geometry, fmt, qp, device):
    av = _av()
    ctx = av.CodecContext.create(name, "w")
    ctx.height, ctx.width = geometry[-2:]
    ctx.time_base, ctx.framerate = Fraction(1, 50), Fraction(50)
    ctx.pix_fmt, ctx.thread_count, ctx.max_b_frames, ctx.gop_size = fmt, 1, 0, 10001
    ctx.colorspace = ctx.color_primaries = ctx.color_trc = _BT601
    ctx.color_range = _LIMITED
    if name == "h264_nvenc":
        ctx.options = {"preset": "p2", "tune": "ull", "rc-lookahead": "0", "delay": "0", "zerolatency": "1",
                       "forced-idr": "1", "rc": "constqp", "gpu": str(device), "qp": str(qp)}
    else:
        ctx.options = {"preset": "ultrafast", "tune": "zerolatency", "forced-idr": "1", "qp": str(qp),
                       "x264-params": "repeat-headers=1:scenecut=0"}
    return ctx


class H264(StreamCodec):
    kind = "image"
    device_input = mosaic = True

    def available(self):
        av = _av()
        return av is not None and bool({"libx264", "h264_nvenc"} & av.codecs_available) and "h264" in av.codecs_available

    def supports(self, dtype, shape, options):
        layout = options.get("layout")
        return (dtype == np.uint8 and len(shape) == 3 and layout in ("HWC", "CHW")
                and shape[0 if layout == "CHW" else -1] == 3
                and options.get("format") in ("rgb", "bgr") and all(0 < dim <= 4096 for dim in shape))

    def encode(self, value, previous, options):
        av = _av()
        geometry = _geometry(value.shape, options["layout"], options.get("canvas_rows"))
        if max(geometry[-2:]) > 4096:
            return None
        source = _cuda_source(value) if options["encoder"] == "auto" and hasattr(av.VideoFrame, "from_dlpack") else None
        pool = options.get("video_sessions")
        unavailable = options.get("video_unavailable", set())
        candidates = ["libx264"] if options["encoder"] == "cpu" else ["h264_nvenc", "libx264"]
        previous_size = previous[5] if previous is not None else None
        if previous_size == geometry[-2:] and previous[0] == "libx264":
            candidates = ["libx264"]
        for name in candidates:
            hardware = name == "h264_nvenc" and source is not None
            device_id = source.device.index if hardware else 0
            fmt = "cuda" if hardware else "yuv420p"
            unavailable_key = (name, fmt, device_id)
            same = (previous_size == geometry[-2:] and previous[0:2] == (name, fmt) and previous[6] == device_id)
            if not same and unavailable_key in unavailable:
                continue
            lease = None
            try:
                if same:
                    ctx, index, cu = previous[2:5]
                    lease = previous[7]
                else:
                    if name == "h264_nvenc" and pool is not None:
                        lease = pool.acquire()
                        if lease is None:
                            warn = options.get("warn_video_cap")
                            if warn is not None:
                                warn()
                            continue
                    ctx, index, cu = _encoder(name, geometry, fmt, options["qp"], device_id), 0, None
                    if lease is not None:
                        lease.ctx = ctx
                if hardware:
                    frame, cu = _cuda_frame(source, options, geometry, cu)
                else:
                    if not isinstance(value, np.ndarray):
                        from unienv_interface.backends import get_backend_from_tensor
                        value_host = np.asarray(get_backend_from_tensor(value).to_numpy(value))
                    else:
                        value_host = value
                    rgb = _rgb_mosaic(value_host, options["layout"], options["format"], geometry)
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
                        format="yuv420p", dst_colorspace="ITU601", threads=1)
                frame.colorspace = frame.color_primaries = frame.color_trc = _BT601
                frame.color_range = _LIMITED
                frame.pts = index
                key = options.get("force_key", False) or not same
                if key:
                    frame.pict_type = av.video.frame.PictureType.I
                packets = ctx.encode(frame)
                if len(packets) != 1 or packets[0].pts != index or packets[0].dts != index or (key and not packets[0].is_keyframe):
                    raise ValueError("H.264 encoder did not produce a single in-order packet")
                state = (name, fmt, ctx, index + 1, cu, geometry[-2:], device_id, lease)
                return bytes(packets[0]), state, packets[0].is_keyframe
            except (av.FFmpegError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
                if not same:
                    if unavailable_key not in unavailable:
                        _log.warning("Cannot open H.264 encoder %s (%s); trying fallback: %s", name, fmt, exc)
                    unavailable.add(unavailable_key)
                else:
                    _log.warning("H.264 encoder %s (%s) failed; trying fallback: %s", name, fmt, exc)
                ctx = lease = None
        return None

    def decode(self, blob, dtype, shape, previous, key, options):
        av = _av()
        canvas_rows = options.get("canvas_rows", shape[0] if len(shape) == 4 else 1)
        if type(canvas_rows) is not int or not (shape[0] if len(shape) == 4 else 1) <= canvas_rows <= 512:
            raise WireError("Invalid H.264 canvas row count")
        geometry = _geometry(shape, options["layout"], canvas_rows)
        n, h, w, cols, height, width = geometry
        if max(height, width) > 4096:
            raise WireError("H.264 mosaic exceeds the supported dimensions")
        ctx = previous
        if key:
            ctx = av.CodecContext.create("h264", "r")
            ctx.thread_count = 1
            ctx.flags |= av.codec.context.Flags.low_delay
            # FFmpeg's size check includes stride/edge alignment, not just
            # visible pixels. Allow that bounded margin, then verify exact size.
            aligned_height = (height + 63) & ~63
            aligned_width = (width + 63) & ~63
            ctx.options = {"max_pixels": str(aligned_height * (aligned_width + 128))}
        frames = ctx.decode(av.Packet(blob))
        if (len(frames) != 1 or (frames[0].height, frames[0].width) != (height, width)
                or frames[0].pict_type != (av.video.frame.PictureType.I if key else av.video.frame.PictureType.P)):
            raise WireError("Invalid H.264 frame dimensions or picture type")
        rgb = frames[0].reformat(format="rgb24", src_colorspace="ITU601", threads=1).to_ndarray()
        if options["format"] == "bgr":
            rgb = rgb[..., ::-1]
        images = np.empty((n, h, w, 3), dtype=np.uint8)
        th, tw = _tile_size(h, w)
        for i, image in enumerate(images):
            y, x = (i // cols) * th, (i % cols) * tw
            image[...] = rgb[y:y+h, x:x+w]
        if options["layout"] == "CHW":
            images = np.moveaxis(images, -1, -3)
        return images.reshape(shape), ctx


register_stream_codec("h264", H264())
