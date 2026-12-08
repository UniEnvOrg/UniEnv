"""Low-latency H.264 for the opt-in ordered stream protocol."""
from __future__ import annotations

import math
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


def _geometry(shape, layout):
    if layout == "CHW":
        h, w = shape[-2:]
    else:
        h, w = shape[-3:-1]
    n = shape[0] if len(shape) == 4 else 1
    columns = math.isqrt(n - 1) + 1
    rows = (n + columns - 1) // columns
    # H.264 NVENC rejects sub-146x128 surfaces on the audited driver.
    return n, h, w, rows, columns, max(128, (h * rows + 1) & ~1), max(160, (w * columns + 1) & ~1)


def _rgb_mosaic(value, layout, fmt, geometry, torch=None):
    n, h, w, rows, cols, height, width = geometry
    if layout == "CHW":
        value = value.movedim(-3, -1) if torch is not None else np.moveaxis(value, -3, -1)
    images = value.reshape(n, h, w, 3)
    if fmt == "bgr":
        images = images.flip((-1,)) if torch is not None else images[..., ::-1]
    if n == rows * cols and h * rows == height and w * cols == width:
        tiled = images.reshape(rows, cols, h, w, 3).swapaxes(1, 2).reshape(height, width, 3)
        return tiled.contiguous() if torch is not None else np.ascontiguousarray(tiled)
    padded = (torch.zeros((height, width, 3), dtype=torch.uint8, device=value.device) if torch is not None
              else np.zeros((height, width, 3), np.uint8))
    for i, image in enumerate(images):
        y, x = (i // cols) * h, (i % cols) * w
        padded[y:y+h, x:x+w] = image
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
        y = (16.0 + .257 * r + .504 * g + .098 * b).round().clamp(16, 235).to(torch.uint8)
        r, g, b = rgb.reshape(height // 2, 2, width // 2, 2, 3).mean((1, 3)).unbind(-1)
        uv = torch.stack((128.0 - .148*r - .291*g + .439*b, 128.0 + .439*r - .368*g - .071*b), -1)
        uv = uv.round().clamp(16, 240).to(torch.uint8).reshape(height // 2, width)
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
        geometry = _geometry(value.shape, options["layout"])
        if max(geometry[-2:]) > 4096:
            return None
        source = _cuda_source(value) if options["encoder"] == "auto" and hasattr(av.VideoFrame, "from_dlpack") else None
        # Persist the selected encoder across periodic keys. An explicit keyframe
        # is requested by the stream layer using a fresh context when necessary.
        candidates = ["libx264"] if options["encoder"] == "cpu" else ["h264_nvenc", "libx264"]
        if previous is not None:
            candidates = [previous[0], *[c for c in candidates if c != previous[0]]]
            if previous[0] == "libx264":
                candidates = ["libx264"]  # no repeated NVENC failures on every keyframe
        for name in candidates:
            hardware = name == "h264_nvenc" and source is not None
            try:
                fmt = "cuda" if hardware else "yuv420p"
                same = previous is not None and previous[0] == name and previous[1] == fmt
                ctx, index, cu = previous[2:] if same else (_encoder(name, geometry, fmt, options["qp"], source.device.index if hardware else 0), 0, None)
                if hardware:
                    frame, cu = _cuda_frame(source, options, geometry, cu)
                else:
                    if not isinstance(value, np.ndarray):
                        from unienv_interface.backends import get_backend_from_tensor
                        value_host = np.asarray(get_backend_from_tensor(value).to_numpy(value))
                    else:
                        value_host = value
                    rgb = _rgb_mosaic(value_host, options["layout"], options["format"], geometry)
                    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p", threads=1)
                frame.pts = index
                key = options.get("force_key", False) or not same
                if key:
                    frame.pict_type = av.video.frame.PictureType.I
                packets = ctx.encode(frame)
                if len(packets) != 1 or packets[0].pts != index or packets[0].dts != index or (key and not packets[0].is_keyframe):
                    raise ValueError("H.264 encoder did not produce a single in-order packet")
                return bytes(packets[0]), (name, fmt, ctx, index + 1, cu), packets[0].is_keyframe
            except (av.FFmpegError, ValueError, RuntimeError, ImportError, AttributeError):
                continue
        return None

    def decode(self, blob, dtype, shape, previous, key, options):
        av = _av()
        geometry = _geometry(shape, options["layout"])
        n, h, w, _, cols, height, width = geometry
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
        rgb = frames[0].reformat(format="rgb24", threads=1).to_ndarray()
        if options["format"] == "bgr":
            rgb = rgb[..., ::-1]
        images = np.empty((n, h, w, 3), dtype=np.uint8)
        for i, image in enumerate(images):
            y, x = (i // cols) * h, (i % cols) * w
            image[...] = rgb[y:y+h, x:x+w]
        if options["layout"] == "CHW":
            images = np.moveaxis(images, -1, -3)
        return images.reshape(shape), ctx


register_stream_codec("h264", H264())
