"""Opt-in JPEG compression of image leaves (server -> client only)."""

from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from unienv_interface.backends.numpy import NumpyComputeBackend as B
from unienv_interface.env_base.env import Env
from unienv_interface.remote import RemoteServer, WireError, compression, wire
from unienv_interface.remote.compression import JpegCodec, parse_spec
from unienv_interface.space import BoxSpace, DictSpace
from unienv_interface.world import WorldEnv
from unienv_interface.world.node import WorldNode

from tests_common.env_worlds import SimWorld
from tests_common.remote_envs import connect


def image_space(shape, dtype=np.uint8, **metadata):
    return BoxSpace(B, 0, 255, dtype, shape=shape, metadata=metadata)


def picture(*shape, channel_axis=-1):
    """A smooth camera-like uint8 image batch (JPEG-friendly)."""
    height, width = (shape[-3], shape[-2]) if channel_axis == -1 else (shape[-2], shape[-1])
    y, x = np.mgrid[0:height, 0:width]
    noise = np.random.default_rng(0).normal(0, 3, shape)
    planes = [x * 255 / width, y * 255 / height, (x + y) * 64 / (height + width), np.full_like(x, 200.0)]
    channels = shape[channel_axis]
    base = np.stack(planes[:channels] if channels > 1 else planes[1:2], channel_axis)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def close_to(decoded, original, tolerance=4.0):
    assert decoded.shape == original.shape and decoded.dtype == np.uint8
    error = np.abs(decoded.astype(np.float32) - original).mean()
    assert error < tolerance, error
    return error


@pytest.fixture(params=["opencv", "pillow"])
def library(request, monkeypatch):
    if request.param == "pillow":
        monkeypatch.setattr(compression, "cv2", None)
    elif compression.cv2 is None:
        pytest.skip("OpenCV is not installed")
    return request.param


@pytest.mark.parametrize("shape,layout,image_format", [
    ((48, 64, 3), "HWC", "rgb"), ((48, 64, 3), "HWC", "bgr"), ((48, 64, 1), "HWC", "gray"),
    ((3, 48, 64), "CHW", "rgb"), ((2, 3, 48, 64, 3), "HWC", "rgb"),
])
def test_jpeg_codec_roundtrip(library, shape, layout, image_format):
    original = picture(*shape, channel_axis=-1 if layout == "HWC" else -3)
    codec = JpegCodec()
    options = {"quality": 90, "layout": layout, "format": image_format}
    blobs = codec.encode(original, options)
    assert len(blobs) == int(np.prod(shape[:-3])) and sum(map(len, blobs)) < original.nbytes / 2
    decoded = codec.decode([memoryview(b) for b in blobs], np.dtype(np.uint8), shape, options)
    close_to(decoded, original)
    if image_format != "gray":  # channel order is preserved, not swapped
        channels = decoded if layout == "HWC" else np.moveaxis(decoded, -3, -1)
        assert channels[..., 0].mean() > channels[..., 2].mean() + 30


def test_jpeg_codecs_interoperate(monkeypatch):
    if compression.cv2 is None:
        pytest.skip("OpenCV is not installed")
    original = picture(32, 40, 3)
    options = {"quality": 90, "layout": "HWC", "format": "rgb"}
    blobs = JpegCodec().encode(original, options)  # OpenCV
    monkeypatch.setattr(compression, "cv2", None)
    close_to(JpegCodec().decode(blobs, np.dtype(np.uint8), original.shape, options), original)  # Pillow


class CameraEnv(Env):
    """Observation with image leaves of every flavour (only ``rgb`` / ``chw`` / ``gray`` compressible)."""

    backend, device, batch_size = B, None, None
    metadata = {"render_modes": []}

    def __init__(self, batch: tuple = ()):
        self.action_space = BoxSpace(B, -1.0, 1.0, np.float32, shape=(1,))
        self.context_space = image_space(batch + (16, 16, 3), kind="image")
        self.observation_space = DictSpace(B, {
            "rgb": image_space(batch + (48, 64, 3), kind="image", format="rgb", layout="HWC"),
            "chw": image_space(batch + (3, 48, 64), kind="image", layout="CHW"),
            "gray": image_space(batch + (48, 64, 1), kind="image", format="gray"),
            "rgba": image_space(batch + (48, 64, 4), kind="image", format="rgba"),
            "depth": image_space(batch + (48, 64, 1), np.float32, kind="depth"),
            "float_image": image_space(batch + (48, 64, 3), np.float32, kind="image"),
            "plain": BoxSpace(B, 0, 255, np.uint8, shape=batch + (48, 64, 3)),  # no metadata
        })
        self.obs = {
            "rgb": picture(*batch, 48, 64, 3), "chw": picture(*batch, 3, 48, 64, channel_axis=-3),
            "gray": picture(*batch, 48, 64, 1), "rgba": picture(*batch, 48, 64, 4),
            "depth": np.random.default_rng(1).random(batch + (48, 64, 1), np.float32),
            "float_image": picture(*batch, 48, 64, 3).astype(np.float32), "plain": picture(*batch, 48, 64, 3),
        }
        self.context = picture(*batch, 16, 16, 3)

    def reset(self, *, mask=None, seed=None, **kwargs):
        return self.context, self.obs, {}

    def step(self, action):
        return self.obs, 0.0, False, False, {"raw": self.obs["rgb"]}

    def render(self):
        return self.obs["rgb"]


COMPRESSED = ("rgb", "chw", "gray")


def check_observation(observation, original, compressed):
    for key, value in original.items():
        if compressed and key in COMPRESSED:
            close_to(observation[key], value)
            assert not np.array_equal(observation[key], value)
        else:
            np.testing.assert_array_equal(observation[key], value)
            assert observation[key].dtype == value.dtype


@pytest.mark.parametrize("batch", [(), (2,)])
def test_server_compresses_only_image_leaves_on_request(transport_name, batch):
    hosted = CameraEnv(batch)
    with RemoteServer() as server:
        server.register("camera", hosted)
        with connect(server, transport_name) as raw, \
                connect(server, transport_name, compress={"image": "jpeg:90"}) as jpeg:
            sizes = {}
            for name, client in (("raw", raw), ("jpeg", jpeg)):
                recv = client.transport.recv

                def measure(recv=recv, name=name):
                    document, buffers = recv()
                    sizes[name] = sum(len(memoryview(b).cast("B")) for b in buffers)
                    return document, buffers

                client.transport.recv = measure
                client.env("camera").render()  # the reader thread picks up the wrapper after this
            assert jpeg.env("camera").observation_space["rgb"].metadata == {"kind": "image", "format": "rgb", "layout": "HWC"}
            context, observation, _ = raw.env("camera").reset()
            check_observation(observation, hosted.obs, compressed=False)
            np.testing.assert_array_equal(context, hosted.context)
            context, observation, _ = jpeg.env("camera").reset()
            check_observation(observation, hosted.obs, compressed=True)
            close_to(context, hosted.context)  # context_space is an image too
            compressible = hosted.context.nbytes + sum(hosted.obs[key].nbytes for key in COMPRESSED)
            assert sizes["raw"] - sizes["jpeg"] > 0.6 * compressible
            observation, *_, info = jpeg.env("camera").step(np.zeros(1, np.float32))
            check_observation(observation, hosted.obs, compressed=True)
            np.testing.assert_array_equal(info["raw"], hosted.obs["rgb"])  # no space: raw
            np.testing.assert_array_equal(jpeg.env("camera").render(), hosted.obs["rgb"])
            if batch:  # the client still sends raw arrays
                mask = np.array([True, False])
                jpeg.env("camera").reset(mask=mask)


@pytest.fixture(params=["memory", "tcp"])
def transport_name(request):
    return request.param


def test_subscribers_get_their_own_compression():
    hosted = CameraEnv()
    with RemoteServer() as server:
        server.register("camera", hosted)
        with server.connect() as controller, server.connect(compress={"image": "jpeg:80"}) as viewer, \
                controller.subscribe("camera") as raw_stream, viewer.subscribe("camera") as jpeg_stream:
            controller.env("camera").step(np.zeros(1, np.float32))
            check_observation(raw_stream.next(timeout=5).value[0], hosted.obs, compressed=False)
            check_observation(jpeg_stream.next(timeout=5).value[0], hosted.obs, compressed=True)


class CameraNode(WorldNode):
    name = "camera"
    after_reset_priorities = {0}

    def __init__(self, world):
        self.world = world
        self.observation_space = image_space((48, 64, 3), kind="image")
        self.image = picture(48, 64, 3)

    def get_observation(self):
        return self.image


def test_components_mode_node_observations_and_backends():
    torch = pytest.importorskip("torch")
    from unienv_interface.backends.pytorch import PyTorchComputeBackend as T
    world = SimWorld()
    node = CameraNode(world)
    with RemoteServer() as server:
        server.register_recursive("sim", WorldEnv(world, node))
        with server.connect(compress={"image": "jpeg"}, backend=T) as client:
            env = WorldEnv(client.world("sim/world"), client.node("sim/node"))
            _, observation, _ = env.reset()
            assert isinstance(observation, torch.Tensor)
            close_to(observation.numpy(), node.image)


@pytest.mark.parametrize("spec,match", [
    ("jpeg", "must be a dict"), ({"depth": "jpeg"}, "Cannot compress"), ({"image": "webp"}, "Unknown codec"),
    ({"image": "jpeg:0"}, "quality"), ({"image": "jpeg:101"}, "quality"),
])
def test_invalid_specs_are_rejected(spec, match):
    with pytest.raises(ValueError, match=match):
        parse_spec(spec)
    with RemoteServer() as server, pytest.raises(ValueError, match=match):
        server.connect(compress=spec)
    assert parse_spec({"image": "jpeg"}) == {"image": ("jpeg", {"quality": 90})}


def jpeg_frame(blobs, shape, **options):
    node = {"__t": "nd", "d": "|u1", "s": list(shape), "c": "jpeg", "o": options, "b": list(range(len(blobs)))}
    document = json.dumps(node).encode()
    return (struct.pack("<II", len(blobs), len(document)) + b"".join(struct.pack("<Q", len(b)) for b in blobs)
            + document + b"".join(blobs))


def test_malformed_jpeg_arrays():
    image = picture(16, 16, 3)
    blob = JpegCodec().encode(image, {"layout": "HWC"})[0]
    good = {"layout": "HWC", "format": "rgb"}
    np.testing.assert_array_less(np.abs(wire.loads(jpeg_frame([blob], (16, 16, 3), **good)).astype(int) - image), 40)
    cases = [
        (jpeg_frame([blob], (16, 16, 3), layout="NHWC"), "Invalid JPEG"),
        (jpeg_frame([blob], (16, 16), **good), "Invalid JPEG"),
        (jpeg_frame([blob, blob], (16, 16, 3), **good), "number of images"),
        (jpeg_frame([blob], (16, 32, 3), **good), "does not match"),
        (jpeg_frame([blob], (16, 16, 1), **good), "does not match"),
        (jpeg_frame([b"not a jpeg"], (16, 16, 3), **good), "Not a JPEG"),
        (jpeg_frame([blob[:2] + b"\x00" * 20], (16, 16, 3), **good), "Corrupt"),
        (jpeg_frame([blob[:2] + b"\xff\xe0\x00\x10" + b"\x00" * 14], (16, 16, 3), **good), "no frame header"),
    ]
    for payload, match in cases:
        with pytest.raises(WireError, match=match):
            wire.loads(payload)


class EchoArrays(CameraEnv):
    def step(self, action):
        return action, 0.0, False, False, {}


def _compressible(repeats=4, seed=11):
    # Around 132 KiB on the wire: above the frame floor, but well below raw.
    tile = np.random.default_rng(seed).integers(0, 256, 132 << 10, dtype=np.uint8)
    return np.tile(tile, repeats)


@pytest.mark.parametrize("transport", ["tcp", "ws", "unix"])
@pytest.mark.parametrize("client_flag, server_flag, negotiated", [
    (None, True, False), (True, True, True), ("always", True, True), (True, False, False), (False, True, False),
])
def test_lossless_negotiation_requests_replies_and_events(transport, client_flag, server_flag, negotiated):
    pytest.importorskip("zstandard")
    if transport == "ws":
        pytest.importorskip("websockets")
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    rng = np.random.default_rng(11)
    # Test bit-exact NaN payloads, endianness and negative strides, not just ==.
    floats = np.tile(np.array([0, 0x80000000, 0x7fc09911, 0x3F800000], dtype=">u4"), 32768).view(">f4")[::-1]
    action = [_compressible().reshape(528, 1024), floats,
              rng.integers(0, 256, 1 << 18, dtype=np.uint8), np.zeros(8192, np.uint8)]
    with RemoteServer(lossless=server_flag) as server:
        server.register("camera", EchoArrays())
        with connect(server, transport, lossless=client_flag) as client, \
                connect(server, transport, lossless=False) as raw, \
                client.subscribe("camera") as viewer, raw.subscribe("camera") as raw_viewer:
            assert (client._lossless == LOSSLESS_CODEC) is negotiated
            assert raw._lossless is None
            request = wire.parse(client._request_frame(1, "camera", "step", [action], {}, 1.5)[0][1])
            assert request[5:] == ([1.5] if negotiated else [])
            payload = request[3][0]
            code = LOSSLESS_CODEC if negotiated else None
            assert [item.get("c") for item in payload] == [code, code, None, None]
            assert payload[1].get("o") == ({"shuffle": True} if negotiated else None)
            responses, events = [], []
            decode = client._restore

            def track(message, buffers, **kwargs):
                # A reply holds [step_result]; an event holds [method, seq, step_result].
                if message[0] == "step":
                    events.append(message[2]["v"][0])
                elif isinstance(message[0], dict) and message[0].get(wire.TAG) == "tuple":
                    responses.append(message[0]["v"][0])
                return decode(message, buffers, **kwargs)

            client._restore = track
            single = client.env("camera").step(action)
            single_event = viewer.next(3).value[0]
            raw_single_event = raw_viewer.next(3).value[0]
            result = client._batch([("camera", "step", [action], {})])[0]
            for observation in (single[0], single_event, raw_single_event,
                                result[0], viewer.next(3).value[0], raw_viewer.next(3).value[0]):
                for actual, expected in zip(observation, action):
                    assert actual.dtype == expected.dtype and actual.shape == expected.shape
                    assert actual.tobytes() == expected.tobytes()
                    assert actual.flags.writeable
            for encoded in [*responses, *events]:
                assert [item.get("c") for item in encoded] == [code, code, None, None]


@pytest.mark.parametrize("scheme", ["tcp", "ws"])
def test_non_loopback_ip_offers_lossless_by_default(monkeypatch, scheme):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import transport
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    class Peer:
        family = transport.socket.AF_INET6

        def __init__(self, address):
            self.address = address

        def getpeername(self):
            return (self.address, 1, 0, 0)

    assert not transport._non_loopback(Peer("::ffff:127.0.0.1"))
    assert not transport._non_loopback(Peer("::1"))
    assert transport._non_loopback(Peer("::ffff:192.168.1.2"))
    if scheme == "ws":
        pytest.importorskip("websockets")
    monkeypatch.setattr(transport, "_non_loopback", lambda sock: True)
    with RemoteServer() as server, connect(server, scheme) as client, connect(server, scheme, lossless=False) as raw:
        assert client._lossless == LOSSLESS_CODEC
        assert client._codec_link is not None
        assert raw._lossless is None


def test_missing_lossless_extra_logs_once(monkeypatch, caplog):
    import builtins
    from unienv_interface.remote import lossless

    original = builtins.__import__

    def without_zstd(name, *args, **kwargs):
        if name == "zstandard":
            raise ImportError("missing optional extra")
        return original(name, *args, **kwargs)

    lossless._load_zstd.cache_clear()
    monkeypatch.setattr(builtins, "__import__", without_zstd)
    try:
        with caplog.at_level("INFO", logger=lossless.__name__), RemoteServer() as server:
            with server.connect(lossless=True) as first, server.connect(lossless=True) as second:
                assert first._lossless is None and second._lossless is None
        assert sum("install unienv[lossless]" in msg for msg in caplog.messages) == 1
    finally:
        lossless._load_zstd.cache_clear()


def test_lossless_decode_limits_and_size_validation():
    pytest.importorskip("zstandard")
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    array = _compressible()
    parts, size = wire.encode([array, array], lossless=LOSSLESS_CODEC)
    node = wire.parse(parts[1])
    assert size < array.nbytes
    with pytest.raises(WireError, match="not negotiated"):
        wire.restore(node, parts[2:])
    with pytest.raises(WireError, match="Frame exceeds the"):
        wire.restore(node, parts[2:], allow_codecs=False, lossless=LOSSLESS_CODEC, max_size=array.nbytes + 100)
    with pytest.raises(ValueError, match="limit"):
        wire.encode([array, array], max_size=array.nbytes + 100, lossless=LOSSLESS_CODEC)
    node[0]["s"] = [array.nbytes + 1]
    with pytest.raises(WireError, match="does not match the Zstandard frame"):
        wire.restore(node, parts[2:], lossless=LOSSLESS_CODEC)
    node[0]["s"] = [array.nbytes]
    with pytest.raises(WireError, match="cannot decode"):
        wire.restore(node, [parts[2] + b"extra", parts[3]], lossless=LOSSLESS_CODEC)


def test_link_hysteresis_prediction_and_expiry(monkeypatch):
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import CODEC_LINK, LOSSLESS_CODEC

    now = 10.0
    monkeypatch.setattr(lossless, "monotonic", lambda: now)
    receive, send = lossless.LinkTuner(None), lossless.LinkTuner(None)
    reports = []

    def report(rate):
        reports.append(rate)
        send.receive([0, CODEC_LINK, rate], [])

    receive._report = report
    assert send.encoding() == (None, None)
    size = lossless.MIN_BYTES

    def sample(rate):
        receive.observe(size, size / (rate * 1e6))

    for rate in (50, 50, 53, 51, 51):
        sample(rate)
    assert reports == []
    sample(50)
    assert send.encoding() == (LOSSLESS_CODEC, 55_000_000)
    for rate in (74, 92, 74, 92):
        sample(rate)
    assert len(reports) == 1  # no flapping around the exit threshold
    sample(92)
    assert reports[-1] == 0 and send.encoding() == (None, None)
    for _ in range(3):
        sample(25)
    assert send.encoding() == (LOSSLESS_CODEC, 25_000_000)
    now += lossless._REPORT_TTL
    assert send.encoding() == (None, None)
    sample(25)
    assert send.encoding() == (None, None)  # stale samples don't re-enable immediately
    for invalid in ([0, CODEC_LINK, True], [0, CODEC_LINK, 25_000_001], [0, CODEC_LINK, -1]):
        with pytest.raises(WireError, match="Invalid codec link report"):
            send.receive(invalid, [])


def test_link_prediction_rejects_unprofitable_candidate(monkeypatch):
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    array = np.zeros(lossless.MIN_BYTES, np.uint8)
    # Savings are 24%, above the always-mode floor. At 50 MB/s that's not
    # enough time saved to pay for the predicted codec cost; at 25 it is.
    monkeypatch.setattr(lossless._codec, "encode", lambda *_: [bytes(array.nbytes * 76 // 100)])
    for rate, compressed in [(None, True), (50_000_000, False), (25_000_000, True)]:
        parts, _ = wire.encode(array, lossless=LOSSLESS_CODEC, lossless_rate=rate)
        assert (wire.parse(parts[1]).get("c") == LOSSLESS_CODEC) is compressed


@pytest.mark.parametrize("transport", ["tcp", "ws"])
def test_adaptive_feedback_controls_only_the_receivers_direction(transport, monkeypatch):
    pytest.importorskip("zstandard")
    if transport == "ws":
        pytest.importorskip("websockets")
    from unienv_interface.remote.lossless import MIN_BYTES
    from unienv_interface.remote.protocol import LOSSLESS_CODEC
    from time import monotonic, sleep

    def until(condition):
        deadline = monotonic() + 3
        while not condition() and monotonic() < deadline:
            sleep(0.001)
        assert condition()

    data = _compressible()
    with RemoteServer() as server:
        server.register("camera", EchoArrays())
        with connect(server, transport, lossless="auto") as client:
            host = server._connections[0]
            peer = client._codec_link
            assert peer is not None and host.codec_link is not None
            actual_link_receive = peer.observe
            server_link_receive = host.codec_link.observe
            # Deterministic delivery speeds; the actual receivers must still
            # supply a size and send reports across the negotiated wire.
            speed = 25e6
            observed = []

            def observe(size, elapsed):
                if size >= MIN_BYTES:
                    observed.append(size)
                actual_link_receive(size, size / speed)

            monkeypatch.setattr(peer, "observe", observe)
            monkeypatch.setattr(host.codec_link, "observe", lambda size, elapsed: server_link_receive(size, size / 250e6))
            results = []
            decode = client._restore

            def track(message, buffers, **kwargs):
                if isinstance(message[0], dict) and message[0].get(wire.TAG) == "tuple":
                    results.append(message[0]["v"][0].get("c"))
                return decode(message, buffers, **kwargs)

            monkeypatch.setattr(client, "_restore", track)
            env = client.env("camera")
            for _ in range(3):
                np.testing.assert_array_equal(env.step(data)[0], data)
            assert results == [None, None, None] and len(observed) == 3
            until(lambda: host.encoding()[0] == LOSSLESS_CODEC)
            assert peer.encoding() == (None, None)
            np.testing.assert_array_equal(env.step(data)[0], data)
            assert results[-1] == LOSSLESS_CODEC
            # Supply two reliable fast samples; the sender must go back to raw.
            speed = 250e6
            for _ in range(2):
                peer.observe(MIN_BYTES, 0)
            until(lambda: host.encoding() == (None, None))
            env.step(data)
            assert results[-1] is None
        for link in (host.codec_link, peer):
            if link._writer is not None:
                link._writer.join(3)
                assert not link._writer.is_alive()


def test_adaptive_hello_does_not_enable_pre_adaptive_peers():
    pytest.importorskip("zstandard")
    from unienv_interface.remote.protocol import ADAPTIVE_CODEC, LOSSLESS_CODEC, PROTOCOL_VERSION
    from unienv_interface.remote import RemoteClient
    from unienv_interface.remote.transport import MemoryTransport
    from threading import Thread

    with RemoteServer() as server:
        side, peer = MemoryTransport.pair()
        server._accept(side)
        try:
            # A capable old client offers only the existing forced codec.
            peer.send(*wire.encode([1, "", "hello", [], {
                "version": PROTOCOL_VERSION, "features": {"codecs": [LOSSLESS_CODEC]},
            }]))
            reply, _ = peer.recv()
            assert wire.parse(reply)[2]["features"]["codecs"] == [LOSSLESS_CODEC]
            assert server._connections[0].codec_link is None
        finally:
            peer.close()

    seen = []
    left, right = MemoryTransport.pair()

    def legacy_server():
        document, _ = right.recv()
        request_id, _, _, _, options = wire.parse(document)
        offer = options["features"]["codecs"]
        seen.extend(offer)
        features = {"codecs": [LOSSLESS_CODEC]} if LOSSLESS_CODEC in offer else {}
        right.send(*wire.encode([request_id, 0, {"resources": {}, "features": features}]))

    thread = Thread(target=legacy_server)
    thread.start()
    try:
        with RemoteClient(left, timeout=2, lossless="auto") as client:
            assert seen == [ADAPTIVE_CODEC]
            assert client._lossless is None and client._codec_link is None
    finally:
        left.close()
        thread.join(3)


def test_lossless_requests_interoperate_without_deadline_feature(monkeypatch):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import client as client_module
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    # An older client still offers the same codec, but not the deadline version.
    monkeypatch.setattr(client_module, "DECODE_QUEUE_VERSION", 0)
    with RemoteServer() as server:
        server.register("env", EchoArrays())
        with connect(server, "tcp", lossless="always", timeout=2) as client:
            item = _compressible()
            assert client._lossless == LOSSLESS_CODEC and not client._decode_queue
            frame, _ = client._request_frame(2, "env", "step", [item], {}, .1)
            request = wire.parse(frame[1])
            assert len(request) == 5 and request[3][0]["c"] == LOSSLESS_CODEC
            np.testing.assert_array_equal(client.env("env").step(item)[0], item)


def test_request_bomb_is_refused_before_decompression(monkeypatch, caplog):
    zstd = pytest.importorskip("zstandard")
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    # Produce a real single 250 MB frame using a bounded, reused input block.
    size = 250_000_000
    compressor = zstd.ZstdCompressor(level=-4).compressobj(size=size)
    block = bytes(1_000_000)
    blob = b"".join(compressor.compress(block) for _ in range(250)) + compressor.flush()
    assert len(blob) < 10_000
    packets = []
    monkeypatch.setattr(lossless._codec, "decode", lambda *args: packets.append(args))
    with RemoteServer() as server:
        server.register("env", EchoArrays())
        with connect(server, "tcp", lossless="always") as client:
            node = {wire.TAG: "nd", "d": "|u1", "s": [size], "c": LOSSLESS_CODEC, "b": [0]}
            body = json.dumps([7, "env", "step", [node], {}], separators=(",", ":")).encode()
            header = struct.pack("<IIQ", 1, len(body), len(blob))
            client.transport.send([header, body, blob], len(header) + len(body) + len(blob))
            client._reader.join(3)
            assert client.closed
            assert not packets
            assert "expansion limit" in caplog.text


def test_process_decode_budget_backpressures_three_connections(monkeypatch):
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack
    from threading import Event
    from unienv_interface.remote import lossless, set_lossless_decode_budget

    limit = 16 << 20
    item = _compressible(85)  # approximately 11 MiB
    entered, unblock = Event(), Event()
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(limit)
    with RemoteServer(max_frame_size=limit) as server, ExitStack() as stack, ThreadPoolExecutor(3) as pool:
        for i in range(3):
            server.register(f"env{i}", EchoArrays())
        clients = [stack.enter_context(connect(server, "tcp", lossless="always", timeout=10, max_frame_size=limit))
                   for _ in range(3)]
        decode = lossless._codec.decode
        admitted = []

        def record(*args):
            admitted.append(wire._decode_used)
            entered.set()
            assert unblock.wait(5)
            return decode(*args)

        monkeypatch.setattr(lossless._codec, "decode", record)
        try:
            futures = [pool.submit(client.env(f"env{i}").step, item) for i, client in enumerate(clients)]
            assert entered.wait(3)
            _wait_until(lambda: len(wire._decode_tickets) >= 2)
            assert admitted == [item.nbytes] and wire._decode_used == item.nbytes
            assert not any(client.closed for client in clients)
        finally:
            unblock.set()
        for future in futures:
            np.testing.assert_array_equal(future.result(5)[0], item)
    assert wire._decode_used == 0 and not wire._decode_tickets


@pytest.mark.parametrize("transport", ["tcp", "ws"])
def test_slow_link_refreshes_without_raw_probes(transport, monkeypatch):
    pytest.importorskip("zstandard")
    if transport == "ws":
        pytest.importorskip("websockets")
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import LOSSLESS_CODEC
    from time import monotonic, sleep

    clock = 10.0
    monkeypatch.setattr(lossless, "monotonic", lambda: clock)
    data = np.zeros((480, 640, 3), np.uint8)
    with RemoteServer() as server:
        server.register("env", EchoArrays())
        with connect(server, transport, lossless="auto") as client:
            connection = server._connections[0]
            receive = client._codec_link.observe
            sizes = []

            def paced(size, elapsed):
                sizes.append(size)
                receive(size, size / 20_000_000)

            monkeypatch.setattr(client._codec_link, "observe", paced)
            env = client.env("env")
            for _ in range(3):
                env.step(data)
            deadline = monotonic() + 3

            def wait_for_report():
                while connection.codec_link._peer_report[1] != clock and monotonic() < deadline:
                    sleep(0.001)
                assert connection.codec_link._peer_report == (20_000_000, clock)
                assert connection.encoding()[0] == LOSSLESS_CODEC

            wait_for_report()
            sizes.clear()
            # Refresh right at 0.75 seconds, then keep walking across multiple
            # old TTLs. Compressed frames are measured by their real wire size.
            for _ in range(8):
                clock += 0.75
                result = env.step(data)[0]
                assert result.tobytes() == data.tobytes()
                wait_for_report()
            assert len(sizes) == 8 and max(sizes) < 8192


def test_adaptive_rate_reaches_requests_replies_and_events(monkeypatch):
    pytest.importorskip("zstandard")
    from unienv_interface.remote.protocol import CODEC_LINK, LOSSLESS_CODEC
    from unienv_interface.remote.lossless import MIN_BYTES

    with RemoteServer() as server:
        server.register("env", EchoArrays())
        with connect(server, "tcp", lossless="auto") as client, client.subscribe("env") as stream:
            host = server._connections[0]
            for link in (client._codec_link, host.codec_link):
                link.receive([0, CODEC_LINK, 50_000_000], [])
            seen = []
            encode = wire.encode

            def record(value, **kwargs):
                if kwargs.get("lossless") == LOSSLESS_CODEC:
                    seen.append((value[1], kwargs.get("lossless_rate")))
                return encode(value, **kwargs)

            monkeypatch.setattr(wire, "encode", record)
            client.env("env").step(np.zeros(MIN_BYTES, np.uint8))
            stream.next(3)
            assert set(seen) == {("env", 50_000_000), (0, 50_000_000), (2, 50_000_000)}


def test_adaptive_incompressible_backoff_is_per_connection(monkeypatch):
    from unienv_interface.remote import lossless

    clock = 10.0
    monkeypatch.setattr(lossless, "monotonic", lambda: clock)
    array = np.zeros(lossless.MIN_BYTES, np.uint8)
    attempts = []

    def encode(*args):
        attempts.append(clock)
        return [bytes(array.nbytes)]

    monkeypatch.setattr(lossless._codec, "encode", encode)
    a, b = lossless.CompressionBackoff(), lossless.CompressionBackoff()
    for backoff in [a, a, b, b]:
        assert lossless.try_encode(array, 20_000_000, backoff) is None
    assert attempts == [10.0, 10.0]
    clock += 0.5
    for _ in range(2):
        lossless.try_encode(array, 20_000_000, a)
    clock += 0.5
    lossless.try_encode(array, 20_000_000, a)
    clock += 0.5
    lossless.try_encode(array, 20_000_000, a)
    assert attempts == [10.0, 10.0, 10.5, 11.5]


def test_aggregate_expansion_is_rejected_before_any_decode(monkeypatch):
    zstd = pytest.importorskip("zstandard")
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    n = 4 << 20
    blob = zstd.ZstdCompressor(level=-4).compress(bytes(n))
    assert len(blob) < 256
    arrays = [{wire.TAG: "nd", "d": "|u1", "s": [n], "c": LOSSLESS_CODEC, "b": [i]} for i in range(63)]
    calls = []
    monkeypatch.setattr(lossless._codec, "decode", lambda *args: calls.append(args))
    # The unrelated raw attachment must not buy extra expansion credit.
    raw = bytes(250_000)
    header = {wire.TAG: "bytes", "b": len(arrays)}
    with pytest.raises(WireError, match="Lossless frame exceeds .* expansion limit"):
        wire.restore({"obs": {"frames": arrays, "raw": header}}, [blob] * len(arrays) + [raw],
                     lossless=LOSSLESS_CODEC)
    assert calls == []
    # An honest encoder falls back to a raw frame if the total exceeds the ratio.
    array = np.zeros(n, np.uint8)
    parts, _ = wire.encode([None, array, array], lossless=LOSSLESS_CODEC)
    assert all("c" not in item for item in wire.parse(parts[1])[1:])


def test_lossless_window_check_precedes_decompression(monkeypatch):
    zstd = pytest.importorskip("zstandard")
    from types import SimpleNamespace
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    item = _compressible()
    parts, _ = wire.encode(item, lossless=LOSSLESS_CODEC)
    monkeypatch.setattr(zstd, "get_frame_parameters", lambda _: SimpleNamespace(
        content_size=item.nbytes, window_size=item.nbytes + 1))
    with pytest.raises(WireError, match="does not match the Zstandard frame"):
        wire.restore(wire.parse(parts[1]), parts[2:], lossless=LOSSLESS_CODEC)


def test_lossless_minimum_savings_and_small_frames(monkeypatch):
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    size = lossless.MIN_BYTES
    attempts = []
    saved = size // 8 - 1

    def encode(array, options):
        attempts.append(array.nbytes)
        return [bytes(size - saved)]

    monkeypatch.setattr(lossless._codec, "encode", encode)
    for rate in (None, 20_000_000):
        parts, _ = wire.encode(np.zeros((128 << 10) - 1024, np.uint8), lossless=LOSSLESS_CODEC, lossless_rate=rate)
        assert "c" not in wire.parse(parts[1])
    assert attempts == []  # not even a compression attempt on small frames
    parts, _ = wire.encode(np.zeros(size, np.uint8), lossless=LOSSLESS_CODEC)
    assert "c" not in wire.parse(parts[1])
    saved += 1
    parts, _ = wire.encode(np.zeros(size, np.uint8), lossless=LOSSLESS_CODEC)
    assert wire.parse(parts[1])["c"] == LOSSLESS_CODEC


def test_link_sampling_floor_and_jitter_do_not_switch_modes(monkeypatch):
    from unienv_interface.remote import lossless

    clock = 10.0
    monkeypatch.setattr(lossless, "monotonic", lambda: clock)
    tuner = lossless.LinkTuner(None)
    reports = []
    monkeypatch.setattr(tuner, "_report", reports.append)
    for _ in range(3):
        tuner.observe(lossless.MIN_BYTES, lossless.MIN_BYTES / 20e6)
    assert reports == [20_000_000]
    too_small = lossless.MIN_BYTES // 2 - 1
    for _ in range(10):
        clock += 0.1
        tuner.observe(too_small, too_small / 250e6)
    assert reports == [20_000_000, 20_000_000]  # refresh, but no speed change
    for _ in range(2):
        tuner.observe(lossless.MIN_BYTES // 2, lossless.MIN_BYTES // 2 / 250e6)
    assert reports[-1] == 0
    for center, variation in [(70, .25), (75, .30)]:
        for factor in (1 - variation, 1 + variation) * 50:
            clock += 0.1
            tuner.observe(lossless.MIN_BYTES, lossless.MIN_BYTES / (center * factor * 1e6))
    assert reports == [20_000_000, 20_000_000, 0]


def test_backoff_is_wired_per_peer_and_only_in_auto(monkeypatch):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import lossless
    from unienv_interface.remote.protocol import CODEC_LINK

    item = np.zeros(lossless.MIN_BYTES, np.uint8)
    with RemoteServer() as server:
        server.register("env", EchoArrays())
        with connect(server, "tcp", lossless="auto") as first, \
                connect(server, "tcp", lossless="auto") as second, \
                connect(server, "tcp", lossless="always") as always:
            hosts = server._connections[:]
            for link in (first._codec_link, second._codec_link, hosts[0].codec_link, hosts[1].codec_link):
                link.receive([0, CODEC_LINK, 20_000_000], [])
            attempts = []

            def encode(array, options):
                attempts.append(array.nbytes)
                return [bytes(array.nbytes)]

            monkeypatch.setattr(lossless._codec, "encode", encode)
            for n, client in enumerate((first, first, second, second, always, always)):
                client.env("env").step(item)
                assert len(attempts) == [2, 2, 4, 4, 6, 8][n]


def test_six_threads_fetch_lossless_replies_without_failures():
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    a = _compressible(85, seed=2)
    start = Barrier(6)

    class Images(EchoArrays):
        def step(self, action):
            return a

    with RemoteServer(max_frame_size=16 << 20) as server:
        server.register("env", Images())
        with connect(server, "tcp", lossless="always", timeout=10) as client, ThreadPoolExecutor(6) as pool:
            env = client.env("env")

            def calls(_):
                start.wait(timeout=4)
                for _ in range(30):
                    reply = env.step(None)
                    assert reply.shape == a.shape and reply[-1] == a[-1]
                return 30

            assert sum(pool.map(calls, range(6))) == 180
            assert not client.closed and client._decode_budget.used == 0


def test_lossless_reservations_release_after_cancel_and_timeout():
    pytest.importorskip("zstandard")
    from threading import Event
    from time import monotonic, sleep

    entered, release = Event(), Event()
    item = _compressible(8)
    calls = []

    class Slow(EchoArrays):
        def step(self, action):
            calls.append(len(action))
            if len(action) > 1:
                entered.set()
                assert release.wait(5)
            return len(action)

    with RemoteServer(max_frame_size=16 << 20) as server:
        server.register("env", Slow())
        with connect(server, "tcp", lossless="always", timeout=0.5) as client:
            connection = server._connections[0]
            env = client.env("env")
            try:
                with pytest.raises(TimeoutError) as exc:
                    client._batch([("env", "step", [item], {}), ("env", "step", [item], {})])
                assert exc.value.batch_index == 0 and entered.is_set()
                assert connection.decode_budget.used == 0
                deadline = monotonic() + 3
                while 0 not in connection.batch_limits.values() and monotonic() < deadline:
                    sleep(.001)
                assert 0 in connection.batch_limits.values()
            finally:
                release.set()
            assert env.step(item[:1]) == 1 and calls == [item.nbytes, 1]
            assert connection.decode_budget.used == 0


def _wait_until(predicate, timeout=3):
    from time import monotonic, sleep

    deadline = monotonic() + timeout
    while not predicate() and monotonic() < deadline:
        sleep(.001)
    assert predicate()


def test_decode_budget_configuration_and_fifo(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from unienv_interface.remote import set_lossless_decode_budget

    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    with pytest.raises(ValueError, match="positive"):
        set_lossless_decode_budget(0)
    set_lossless_decode_budget(8)
    peer = wire.DecodeBudget()
    with pytest.raises(ValueError, match="cannot cover"):
        peer.configure(9)
    peer.configure(8)
    with pytest.raises(ValueError, match="every negotiated"):
        set_lossless_decode_budget(7)
    hold, big, small = (peer.reservation() for _ in range(3))
    hold.reserve(1)
    release = Event()

    def acquire(reservation, size):
        try:
            reservation.reserve(size)
            assert release.wait(3)
        finally:
            reservation.close()

    with ThreadPoolExecutor(2) as pool:
        try:
            a = pool.submit(acquire, big, 8)
            _wait_until(lambda: list(wire._decode_tickets) == [big])
            b = pool.submit(acquire, small, 1)
            _wait_until(lambda: list(wire._decode_tickets) == [big, small])
            assert not (big.size or small.size)
            hold.close()
            _wait_until(lambda: big.size == 8)
            assert not small.size
            set_lossless_decode_budget(9)  # must wake the next FIFO ticket
            _wait_until(lambda: small.size == 1)
        finally:
            release.set()
            hold.close()
        a.result(3)
        b.result(3)
        peer.close()
    assert wire._decode_used == 0 and not wire._decode_tickets


def test_parked_requests_do_not_block_batch_cancel_or_control():
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    item = _compressible(111)  # ~14 MiB per individual request at a 16 MiB limit
    batch_item = _compressible(14)
    entered, release = Event(), Event()
    calls = []

    class Gate(EchoArrays):
        def step(self, action):
            calls.append(action.nbytes)
            entered.set()
            assert release.wait(5)
            return action.nbytes

    class Control(EchoArrays):
        def step(self, action):
            release.set()
            return action

    with RemoteServer(max_frame_size=16 << 20) as server:
        server.register("gate", Gate())
        server.register("ctl", Control())
        with connect(server, "tcp", lossless="always", timeout=1) as client, ThreadPoolExecutor(3) as pool:
            host = server._connections[0]
            batch = pool.submit(client._batch, [("gate", "step", [batch_item], {})] * 5)
            try:
                assert entered.wait(2)
                parked = [pool.submit(client._request, "gate", "step", [item], {}, 4) for _ in range(2)]
                _wait_until(lambda: len(host._parked) == 2)
                with pytest.raises(TimeoutError) as exc:
                    batch.result(2)
                assert exc.value.batch_index == 0
                _wait_until(lambda: list(host.batch_limits.values()) == [0])
                assert client._request("ctl", "step", ["released"], {}, .25) == "released"
                assert [job.result(2) for job in parked] == [item.nbytes] * 2
            finally:
                release.set()
            assert calls == [batch_item.nbytes, item.nbytes, item.nbytes]
            assert not host._parked and not host.batch_limits and host.decode_budget.used == 0


def test_parked_deadline_uses_call_override_and_expires_queued_batch():
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from unienv_interface.remote.protocol import DECODE_QUEUE_TIMEOUT

    item = _compressible()
    entered, release, expired = Event(), Event(), Event()
    hosted = []

    class Gate(EchoArrays):
        def step(self, action):
            hosted.append(action)
            entered.set()
            assert release.wait(5)
            return True

    with RemoteServer(max_frame_size=4 << 20) as server:
        server.register("gate", Gate())
        with connect(server, "tcp", lossless="always", timeout=.35) as client, ThreadPoolExecutor(2) as pool:
            host = server._connections[0]
            holder = pool.submit(client._request, "gate", "step", [None], {}, 4)
            send = host.send

            def record(frame):
                if wire.parse(frame[0][1])[1] == DECODE_QUEUE_TIMEOUT:
                    expired.set()
                send(frame)

            host.send = record
            try:
                assert entered.wait(2)
                with pytest.raises(TimeoutError, match="within 0.03 s"):
                    client._request("gate", "step", [item], {}, .03)
                assert expired.wait(.22) and not host._parked
                expired.clear()
                with pytest.raises(TimeoutError) as exc:
                    client._batch([("gate", "step", [item], {})] * 2)
                assert exc.value.batch_index == 0
                assert expired.wait(.5) and not host._parked and not host.batch_limits
                assert not client.closed
            finally:
                release.set()
            assert holder.result(2) and client.env("gate").step("still open")
            assert hosted == [None, "still open"]


def test_gateway_decodes_nested_reply_with_tight_process_budget(monkeypatch):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import set_lossless_decode_budget

    limit = 4 << 20
    item = _compressible(27)  # one fits; two do not
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(limit)

    class Gateway(EchoArrays):
        def step(self, action):
            assert wire._decode_used == 0
            return source.env("source").step(None)[0] + action

    class Source(EchoArrays):
        def step(self, action):
            return item, 0.0, False, False, {}

    with RemoteServer(max_frame_size=limit) as upstream, RemoteServer(max_frame_size=limit) as server:
        upstream.register("source", Source())
        with connect(upstream, "tcp", lossless="always", timeout=2, max_frame_size=limit) as source:
            server.register("gateway", Gateway())
            with connect(server, "tcp", lossless="always", timeout=3, max_frame_size=limit) as client:
                np.testing.assert_array_equal(client.env("gateway").step(item), item + item)
    assert wire._decode_used == 0


@pytest.mark.parametrize("server_closes", [False, True], ids=["disconnect", "server-close"])
def test_parked_decode_waiters_wake_on_disconnect_and_close(monkeypatch, server_closes):
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from unienv_interface.remote import set_lossless_decode_budget

    limit = 2 << 20
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(limit)
    blocker = wire.DecodeBudget()
    blocker.configure(limit)
    hold = blocker.reservation()
    hold.reserve(limit)
    item = _compressible()
    hosted = []

    class Recorder(EchoArrays):
        def step(self, action):
            hosted.append(action)

    with RemoteServer(max_frame_size=limit) as server:
        for i in range(3):
            server.register(f"env{i}", Recorder())
        with connect(server, "tcp", lossless="always", timeout=None, max_frame_size=limit) as client, ThreadPoolExecutor(4) as pool:
            host = server._connections[0]
            waiting = [pool.submit(client.env(f"env{i}").step, item) for i in range(3)]
            try:
                _wait_until(lambda: len(wire._decode_tickets) == 3)
                (pool.submit(server.close) if server_closes else pool.submit(client.close)).result(2)
                _wait_until(lambda: not wire._decode_tickets and not host._parked)
                if host._decode_timer is not None:
                    host._decode_timer.join(1)
                    assert not host._decode_timer.is_alive()
                assert host._parked_bytes == 0
                assert not hosted and wire._decode_used == limit
                for future in waiting:
                    with pytest.raises(ConnectionError):
                        future.result(1)
            finally:
                hold.close()
                blocker.close()
    assert wire._decode_used == 0


@pytest.mark.parametrize("operation", ["call", "batch", "subscription", "client-close"])
def test_client_decode_wait_honours_deadline_and_close(monkeypatch, operation):
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from unienv_interface.remote import set_lossless_decode_budget

    limit = 2 << 20
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(limit)
    blocker = wire.DecodeBudget()
    blocker.configure(limit)
    hold = blocker.reservation()
    hold.reserve(limit)
    item = _compressible()

    class Camera(EchoArrays):
        def step(self, action):
            return item, 0, False, False, {}

    with RemoteServer(max_frame_size=limit) as server:
        server.register("env", Camera())
        with connect(server, "tcp", lossless="always", timeout=.25, max_frame_size=limit) as client, ThreadPoolExecutor(1) as pool:
            event = client.subscribe("env") if operation == "subscription" else None
            try:
                if operation == "subscription":
                    server.publish("env", "step", item)
                    _wait_until(lambda: event._latest is not None)
                    work = pool.submit(event.next, .25)
                elif operation == "batch":
                    work = pool.submit(client._batch, [("env", "step", [None], {})])
                else:
                    wait = None if operation == "client-close" else .25
                    work = pool.submit(client._request, "env", "step", [None], {}, wait)
                _wait_until(lambda: len(wire._decode_tickets) == 1)
                if operation == "client-close":
                    client.close()
                    with pytest.raises(ConnectionError):
                        work.result(1)
                else:
                    expected = "No new result" if event is not None else "env.step did not answer"
                    with pytest.raises(TimeoutError, match=expected) as exc:
                        work.result(1)
                    if operation == "batch":
                        assert exc.value.batch_index == 0
                    assert not client.closed
                assert not wire._decode_tickets and client._decode_budget.used == 0
            finally:
                hold.close()
                blocker.close()
                if event is not None:
                    event.close()
            if not client.closed:
                np.testing.assert_array_equal(client.env("env").step(None)[0], item)
    assert wire._decode_used == 0


def test_unlimited_compressed_call_outlives_legacy_deadline(monkeypatch):
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor, wait
    from unienv_interface.remote import server as server_module, set_lossless_decode_budget

    limit = 2 << 20
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(limit)
    monkeypatch.setattr(server_module, "DEFAULT_DECODE_WAIT", .025)
    blocker = wire.DecodeBudget()
    blocker.configure(limit)
    hold = blocker.reservation()
    hold.reserve(limit)
    with RemoteServer(max_frame_size=limit) as server:
        server.register("env", EchoArrays())
        with connect(server, "tcp", lossless="always", timeout=None, max_frame_size=limit) as client, ThreadPoolExecutor(1) as pool:
            item = _compressible()
            future = pool.submit(client.env("env").step, item)
            try:
                _wait_until(lambda: len(wire._decode_tickets) == 1)
                assert not wait([future], timeout=.12).done
                host = server._connections[0]
                assert next(iter(host._parked.values())).reservation.deadline is None
            finally:
                hold.close()
                blocker.close()
            np.testing.assert_array_equal(future.result(2)[0], item)


@pytest.mark.parametrize("mode", ["auto", "always"])
def test_blank_four_mib_frame_is_sent_compressed(mode):
    pytest.importorskip("zstandard")
    from unienv_interface.remote.protocol import CODEC_LINK, LOSSLESS_CODEC

    data = np.zeros(4 << 20, np.uint8)
    with RemoteServer() as server:
        server.register("env", EchoArrays())
        with connect(server, "tcp", lossless=mode) as client:
            host = server._connections[0]
            if mode == "auto":
                for link in (host.codec_link, client._codec_link):
                    link.receive([0, CODEC_LINK, 20_000_000], [])
            parts, size = client._request_frame(2, "env", "step", [data], {})
            assert size < 1024 and wire.parse(parts[1])[3][0]["c"] == LOSSLESS_CODEC
            decoded = []
            restore = client._restore

            def record(message, buffers, **kwargs):
                decoded.append(sum(map(len, buffers)))
                return restore(message, buffers, **kwargs)

            client._restore = record
            np.testing.assert_array_equal(client.env("env").step(data)[0], data)
            assert 0 < decoded[-1] < 1024


def _send_lossless_request(client, request_id, args, *, wait=None):
    from unienv_interface.remote.protocol import LOSSLESS_CODEC

    frame = wire.encode([request_id, "gate", "step", args, {}], lossless=LOSSLESS_CODEC, lossless_wait=wait)
    assert wire.parse(frame[0][1])[3][0]["c"] == LOSSLESS_CODEC
    client.transport.send(*frame)
    return frame[1]


@pytest.fixture
def parked_gate():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from contextlib import ExitStack, contextmanager

    @contextmanager
    def start(frame_limit, peer_count=1):
        entered, release = Event(), Event()

        class Gate(EchoArrays):
            def step(self, action, *extra):
                if action is None:
                    entered.set()
                    assert release.wait(10)
                return True

        with RemoteServer(max_frame_size=frame_limit) as server, ExitStack() as stack, ThreadPoolExecutor(1) as pool:
            server.register("gate", Gate())
            server.register("ctl", EchoArrays())
            peers = [stack.enter_context(connect(server, "tcp", lossless="always", timeout=4,
                                                 max_frame_size=frame_limit)) for _ in range(peer_count)]
            occupied = pool.submit(peers[0].env("gate").step, None)
            try:
                assert entered.wait(2)
                yield server, peers
            finally:
                release.set()
            assert occupied.result(2)

    return start


def test_parked_count_cap_and_expired_slots_are_reusable(parked_gate, monkeypatch):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import RemoteError
    from unienv_interface.remote.protocol import DECODE_QUEUE_TIMEOUT, ERROR
    from unienv_interface.remote import server as server_module
    from threading import Condition

    item = np.zeros(512 << 10, np.uint8)
    clock = server_module.monotonic()
    monkeypatch.setattr(server_module, "monotonic", lambda: clock)
    with parked_gate(2 << 20) as (server, (client,)):
        host = server._connections[0]
        replies = []
        received = Condition()
        send = host.send

        def observe(frame):
            response = wire.parse(frame[0][1])
            with received:
                replies.append(response[:2])
                received.notify_all()
            send(frame)

        host.send = observe
        for request_id in range(100, 164):
            _send_lossless_request(client, request_id, [item], wait=10)
        _wait_until(lambda: len(host._parked) == 64)
        with pytest.raises(RemoteError, match="Pending lossless request queue is full") as err:
            client.env("gate").step(item)
        assert err.value.type == "RuntimeError"
        assert client.env("ctl").step("open")[0] == "open"
        group = server._resources["gate"].group
        assert group.queue.qsize() == 64
        slots = [job.slot for job in host._parked.values()]
        clock += 11
        with host._decode_condition:
            host._decode_condition.notify()
        with received:
            assert received.wait_for(lambda: sum(code == DECODE_QUEUE_TIMEOUT for _, code in replies) == 64, 3)
        assert any(code == ERROR for _, code in replies)
        assert not host._parked and host._parked_bytes == wire._parked_used == 0
        assert all(slot.item is None for slot in slots)
        _send_lossless_request(client, 200, [item])
        _wait_until(lambda: 200 in host._parked)
        assert not client.closed
    assert wire._parked_used == 0


def test_expired_decode_slots_are_bounded_while_the_worker_is_busy(parked_gate, monkeypatch):
    pytest.importorskip("zstandard")
    from threading import Event

    from unienv_interface.remote import RemoteError
    from unienv_interface.remote import server as server_module
    from unienv_interface.remote.protocol import DECODE_QUEUE_TIMEOUT

    clock = server_module.monotonic()
    monkeypatch.setattr(server_module, "monotonic", lambda: clock)
    monkeypatch.setattr(server_module, "_MAX_QUEUED_DECODES", 1)
    item = np.zeros(512 << 10, np.uint8)
    with parked_gate(2 << 20) as (server, (client,)):
        host = server._connections[0]
        expired = Event()
        send = host.send

        def observe(frame):
            if wire.parse(frame[0][1])[:2] == [100, DECODE_QUEUE_TIMEOUT]:
                expired.set()
            send(frame)

        host.send = observe
        _send_lossless_request(client, 100, [item], wait=10)
        _wait_until(lambda: 100 in host._parked)
        clock += 11
        with host._decode_condition:
            host._decode_condition.notify()
        assert expired.wait(2)
        group = server._resources["gate"].group
        assert group.queue.qsize() == 1  # an empty slot, not the compressed payload
        calls = [("gate", "step", [item], {})] * 2
        with pytest.raises(RemoteError, match="Pending lossless request queue is full"):
            client._batch(calls)
        assert not host._parked and not host.batch_limits and host._parked_bytes == wire._parked_used == 0
        assert client.env("ctl").step("still open")[0] == "still open"
    # Closing the fixture drains the tombstone and terminates the worker.
    assert group.queue.empty()


@pytest.mark.parametrize("process_cap", [False, True], ids=["connection-cap", "process-cap"])
def test_parked_byte_caps_include_parsed_json(parked_gate, monkeypatch, process_cap):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import RemoteError, set_lossless_decode_budget

    limit = 1 << 20
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(2 * limit if process_cap else 8 * limit)
    item = np.zeros(512 << 10, np.uint8)
    # A small document retains tens of thousands of actual lists after parsing.
    repeated = [[] for _ in range(26000)]
    with parked_gate(limit, 2) as (server, (first, second)):
        a, b = server._connections
        frame_size = _send_lossless_request(first, 100, [item, repeated])
        _wait_until(lambda: 100 in a._parked)
        charge = a._parked_bytes
        assert charge > 10 * frame_size
        if process_cap:
            assert charge < 2 * limit < 2 * charge
            with pytest.raises(RemoteError, match="Pending lossless request queue is full"):
                second._request("gate", "step", [item, repeated], {})
            assert not b._parked and wire._parked_used == charge
        else:
            assert 2 * charge < 4 * limit < 3 * charge
            _send_lossless_request(first, 101, [item, repeated])
            _wait_until(lambda: len(a._parked) == 2)
            with pytest.raises(RemoteError, match="Pending lossless request queue is full"):
                first._request("gate", "step", [item, repeated], {})
            _send_lossless_request(second, 102, [item, repeated])  # per-connection limit did not fill the process pool
            _wait_until(lambda: 102 in b._parked)
            assert wire._parked_used == a._parked_bytes + b._parked_bytes
        assert second.env("ctl").step("open")[0] == "open"
    assert wire._parked_used == 0


@pytest.mark.parametrize("wait, feature, compressed", [
    (-1, True, True), (True, True, True), ("unlimited", True, True),
    (10 ** 30, True, True), (None, False, True), (1, True, False),
])
def test_invalid_parked_request_wait_is_rejected(wait, feature, compressed, caplog):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import client as client_module
    from contextlib import nullcontext
    from unittest.mock import patch

    with RemoteServer() as server:
        server.register("gate", EchoArrays())
        # Offer the codec but no matching queue version for this case.
        with nullcontext() if feature else patch.object(client_module, "DECODE_QUEUE_VERSION", 0):
            with connect(server, "tcp", lossless="always", timeout=2) as client:
                if compressed:
                    _send_lossless_request(client, 100, [np.zeros(512 << 10, np.uint8)], wait=wait)
                else:
                    client.transport.send(*wire.encode([100, "gate", "step", [1], {}, wait]))
                _wait_until(lambda: client.closed)
                assert "Invalid lossless request admission timeout" in caplog.text
    assert wire._parked_used == 0


def test_duplicate_live_parked_id_is_rejected(parked_gate, caplog):
    pytest.importorskip("zstandard")
    item = np.zeros(512 << 10, np.uint8)
    with parked_gate(2 << 20, 2) as (server, (holder, duplicate)):
        host = server._connections[1]
        _send_lossless_request(duplicate, 100, [item])
        _wait_until(lambda: 100 in host._parked)
        _send_lossless_request(duplicate, 100, [item])
        _wait_until(lambda: duplicate.closed and not host._parked)
        assert "Request ID already in use" in caplog.text
        assert holder.env("ctl").step("open")[0] == "open"
    assert wire._parked_used == 0


def test_client_declines_codec_when_local_budget_cannot_cover_receive_limit(monkeypatch, caplog):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import set_lossless_decode_budget

    limit = 1 << 20
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(limit)
    with RemoteServer(max_frame_size=2 * limit) as server:
        server.register("env", EchoArrays())
        with connect(server, "tcp", lossless="auto", max_frame_size=2 * limit) as client:
            assert client._lossless is None and server._connections[0].lossless is None
            assert any("Declining lossless compression" in record.message and record.name.endswith(".client")
                       for record in caplog.records)
            assert client.max_frame_size == 2 * limit
            assert client.env("env").step("raw")[0] == "raw"


def test_server_declines_codec_when_local_budget_cannot_cover_negotiated_limit(monkeypatch, caplog):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import set_lossless_decode_budget
    from unienv_interface.remote.protocol import ADAPTIVE_CODEC, DECODE_QUEUE_VERSION, OK, PROTOCOL_VERSION
    from unienv_interface.remote.transport import MemoryTransport

    limit = 1 << 20
    monkeypatch.setattr(wire, "_decode_limit", wire._decode_limit)
    set_lossless_decode_budget(limit)
    with RemoteServer(max_frame_size=2 * limit) as server:
        server.register("env", EchoArrays())
        host, peer = MemoryTransport.pair(2 * limit)
        server._accept(host)
        try:
            peer.send(*wire.encode([1, "", "hello", [], {"version": PROTOCOL_VERSION, "max_frame_size": 2 * limit,
                "features": {"codecs": [ADAPTIVE_CODEC], "decode_queue": [DECODE_QUEUE_VERSION]},
            }]))
            document, _ = peer.recv()
            request_id, status, result = wire.parse(document)
            assert (request_id, status, result["max_frame_size"]) == (1, OK, 2 * limit)
            assert "codecs" not in result.get("features", {})
            assert any("Declining lossless compression" in record.message and record.name.endswith(".server")
                       for record in caplog.records)
            peer.send(*wire.encode([2, "env", "step", ["raw"], {}]))
            document, buffers = peer.recv()
            result = wire.restore(wire.parse(document), buffers)
            assert result[:2] == [2, OK] and result[2][0] == "raw"
        finally:
            peer.close()


class OrderedCamera(CameraEnv):
    def __init__(self, rows=None):
        super().__init__(() if rows is None else (rows,))
        self.batch_size = rows
        self.actions = []
        self.obs["depth"] = self.obs["depth"].astype(">f4")
        self.obs["depth"].reshape(-1).view(">u4")[:3] = [0x80000000, 0x7fc08811, 0x7f800000]

    def reset(self, *, mask=None, **kwargs):
        if mask is None:
            return self.context, self.obs, {}
        return self.context[mask], {k: v[mask] for k, v in self.obs.items()}, {}

    def step(self, action):
        self.actions.append(action)
        if action == "error":
            raise RuntimeError("camera stopped")
        self.obs["rgb"].reshape(-1)[-1] += np.uint8(1)
        self.obs["depth"].reshape(-1).view(">u4")[-1] ^= np.uint32(1)
        return self.obs, 0.0, False, False, {}


def observe_stream(client, monkeypatch):
    frames = []
    restore = client._restore

    def inspect(message, buffers, **kwargs):
        leaves = []

        def visit(node):
            if isinstance(node, dict):
                if node.get(wire.TAG) == "nd" and "t" in node:
                    leaves.append((node["t"], node["o"], len(node["b"])))
                else:
                    for child in node.values():
                        visit(child)
            elif isinstance(node, list):
                for child in node:
                    visit(child)

        visit(message)
        frames.append(leaves)
        return restore(message, buffers, **kwargs)

    monkeypatch.setattr(client, "_restore", inspect)
    return frames


@pytest.mark.parametrize("transport", ["tcp", "ws"])
def test_ordered_stream_bits_keyframes_and_masks(transport, monkeypatch):
    pytest.importorskip("zstandard")
    if transport == "ws":
        pytest.importorskip("websockets")
    hosted = OrderedCamera(3)
    with RemoteServer() as server:
        server.register("camera", hosted)
        with connect(server, transport, stream_codecs={"image": {"codec": "rgb-delta", "key_interval": 3},
                                                      "depth": "depth-xor"}, lossless=False) as client:
            frames = observe_stream(client, monkeypatch)
            env = client.env("camera")

            def check(obs, selected=None):
                for key, original in hosted.obs.items():
                    original = original if selected is None else original[selected]
                    assert obs[key].dtype == original.dtype and obs[key].tobytes() == original.tobytes()

            check(env.reset()[1])
            assert {name for name, _, _ in frames[-1]} == {"rgb-delta", "depth-xor"}
            assert frames[-1] and all(all(meta["keys"]) for _, meta, _ in frames[-1])
            held = env.step(None)[0]
            check(held)
            assert any(not all(meta["keys"]) for _, meta, _ in frames[-1])
            # User writes to a decoded frame must not change the next delta's
            # reference, and later decodes must not overwrite retained arrays.
            held["rgb"].fill(0)
            held["depth"].fill(0)
            check(env.step(None)[0])
            assert not held["rgb"].any() and not held["depth"].any()
            check(env.step(None)[0])
            rgb_keys = [meta["keys"] for name, meta, _ in frames[-1] if name == "rgb-delta"]
            assert rgb_keys and all(map(all, rgb_keys))
            check(env.step(None)[0])
            check(env.reset()[1])  # at a non-periodic sequence with the same rows
            assert frames[-1] and all(all(meta["keys"]) for _, meta, _ in frames[-1])
            mask = np.array([True, False, True])
            check(env.reset(mask=mask)[1], mask)
            assert frames[-1] and all(meta["rows"] == [0, 2] and all(meta["keys"]) for _, meta, _ in frames[-1])
            check(env.step(None)[0])
            assert frames[-1] and all(meta["rows"] == [0, 1, 2] and all(meta["keys"]) for _, meta, _ in frames[-1])
            with client.subscribe("camera") as watcher:
                env.step(None)
                check(watcher.next(2).value[0])
                assert not frames[-1]  # not even when the controller is also a subscriber


@pytest.mark.parametrize("interval", [1, 60])  # a missing keyframe still reports a gap
def test_stream_gap_error_and_next_request_resync(monkeypatch, interval):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import StreamSyncError, RemoteError

    hosted = OrderedCamera()
    with RemoteServer() as server:
        server.register("camera", hosted)
        with connect(server, "tcp", stream_codecs={"image": {"codec": "rgb-delta", "key_interval": interval}}, timeout=2) as client:
            env = client.env("camera")
            frames = observe_stream(client, monkeypatch)
            env.reset()
            host = server._connections[0]
            # Simulate an unseen response by advancing the host one reply without
            # touching the caller's reference or performing a reconnect.
            server._entry_reply(host, server._resources["camera"], -1, "step", [None], {})
            with pytest.raises(StreamSyncError, match="Missing reference"):
                env.step(None)
            np.testing.assert_array_equal(env.step(None)[0]["rgb"], hosted.obs["rgb"])
            assert frames[-1] and all(all(meta["keys"]) for _, meta, _ in frames[-1])
            if interval > 1:
                np.testing.assert_array_equal(env.step(None)[0]["rgb"], hosted.obs["rgb"])
                assert frames[-1] and all(meta["keys"] == [False] for _, meta, _ in frames[-1])
            with pytest.raises(RemoteError, match="camera stopped"):
                env.step("error")
            env.step(None)
            assert frames[-1] and all(all(meta["keys"]) for _, meta, _ in frames[-1])


def test_temporal_batch_timeout_cancels_and_rekeys(monkeypatch):
    pytest.importorskip("zstandard")
    from threading import Event
    from concurrent.futures import ThreadPoolExecutor

    entered, release = Event(), Event()

    class Slow(OrderedCamera):
        def step(self, action):
            if action == "slow":
                entered.set()
                assert release.wait(4)
            return super().step(action)

    hosted = Slow()
    with RemoteServer() as server:
        server.register("camera", hosted)
        with connect(server, "tcp", stream_codecs={"image": "rgb-delta"}, timeout=.25) as client, ThreadPoolExecutor(1) as pool:
            env = client.env("camera")
            frames = observe_stream(client, monkeypatch)
            env.reset()
            future = pool.submit(client._batch, [("camera", "step", ["slow"], {}), ("camera", "step", ["skip"], {})])
            try:
                assert entered.wait(2)
                with pytest.raises(TimeoutError) as exc:
                    future.result(2)
                assert exc.value.batch_index == 0
                host = server._connections[0]
                _wait_until(lambda: 0 in host.batch_limits.values())
            finally:
                release.set()
            np.testing.assert_array_equal(env.step(None)[0]["rgb"], hosted.obs["rgb"])
            assert hosted.actions == ["slow", None]
            assert frames[-1] and all(all(meta["keys"]) for _, meta, _ in frames[-1])


@pytest.mark.parametrize("mode", ["depth-mm", "depth-mm-delta"])
def test_quantized_depth_absolute_error_infinity_and_raw_invalid_fallback(mode, monkeypatch):
    pytest.importorskip("zstandard")
    hosted = OrderedCamera()
    depth = hosted.obs["depth"]
    depth.flat[1] = .20  # keep infinity, replace the invalid NaN
    with RemoteServer() as server:
        server.register("camera", hosted)
        with connect(server, "tcp", stream_codecs={"depth": {"codec": mode, "scale": .001}}) as client:
            frames = observe_stream(client, monkeypatch)
            env = client.env("camera")
            for _ in range(8):
                obs = env.step(None)[0]["depth"]
                valid = np.isfinite(depth)
                assert np.max(np.abs(obs[valid] - depth[valid])) < .000501
                assert np.isposinf(obs.flat[2])
                assert frames[-1][0][0] == mode
            depth.flat[1] = -1
            assert env.step(None)[0]["depth"].tobytes() == depth.tobytes()
            assert not frames[-1]


def test_h264_mosaic_and_masked_reset(monkeypatch):
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("libx264 unavailable")
    hosted = OrderedCamera(4)
    # Identical scene content is useful, but rows must not get interchanged.
    for i in range(4):
        hosted.obs["rgb"][i] //= i + 1
    with RemoteServer() as server:
        server.register("camera", hosted)
        with connect(server, "tcp", stream_codecs={"image": {"codec": "h264", "encoder": "cpu", "qp": 16}}) as client:
            frames = observe_stream(client, monkeypatch)
            env = client.env("camera")
            env.reset()
            close_to(env.step(None)[0]["rgb"], hosted.obs["rgb"], 10)
            assert frames[-1] and all(count == 1 and meta["keys"] == [False] for _, meta, count in frames[-1])
            mask = np.array([False, True, True, False])
            close_to(env.reset(mask=mask)[1]["rgb"], hosted.obs["rgb"][mask], 10)
            leaves = [meta for _, meta, _ in frames[-1] if meta["path"][0] == "observation"]
            assert leaves and all(meta["rows"] == [1, 2] and meta["keys"] == [True] for meta in leaves)
            env.step(None)
            assert frames[-1] and all(meta["rows"] == [0, 1, 2, 3] and meta["keys"] == [True] for _, meta, _ in frames[-1])


def test_old_peer_falls_back_to_jpeg_and_reconnect_starts_with_keys(monkeypatch):
    pytest.importorskip("zstandard")
    hosted = OrderedCamera()
    with RemoteServer() as server:
        server.register("camera", hosted)
        protocol = server._protocol_call

        def legacy(connection, method, args, kwargs):
            if method == "hello":
                kwargs = dict(kwargs, features={k: v for k, v in kwargs["features"].items() if k != "stream_codecs"})
            return protocol(connection, method, args, kwargs)

        address = server.listen("tcp://127.0.0.1:0")
        from unienv_interface.remote import RemoteClient
        monkeypatch.setattr(server, "_protocol_call", legacy)
        with RemoteClient.connect(address, compress={"image": "jpeg:90"}, stream_codecs={"image": "rgb-delta"}) as client:
            assert not client._stream_spec
            rgb = client.env("camera").step(None)[0]["rgb"]
            assert not np.array_equal(rgb, hosted.obs["rgb"])
            close_to(rgb, hosted.obs["rgb"])
        monkeypatch.setattr(server, "_protocol_call", protocol)
        for _ in range(2):
            with RemoteClient.connect(address, stream_codecs={"image": "rgb-delta"}) as client:
                frames = observe_stream(client, monkeypatch)
                np.testing.assert_array_equal(client.env("camera").step(None)[0]["rgb"], hosted.obs["rgb"])
                assert frames[-1] and all(meta["seq"] == 0 and all(meta["keys"]) for _, meta, _ in frames[-1])


def test_stream_codecs_select_exact_leaf_sources(monkeypatch):
    pytest.importorskip("zstandard")
    hosted = OrderedCamera()
    picture = hosted.obs["rgb"]
    depth = hosted.obs["depth"]
    names = {"rgb": "wrist", "prefix": "wrist_2", "suffix": "my_wrist", "joined": "wristband",
             "case": "Wrist", "space": "wrist ", "no_source": None}
    hosted.obs.update({key: picture.copy() for key in names if key != "rgb"})
    hosted.obs["depth_wide"] = depth.copy()
    hosted.obs["nested"] = {"no_source": picture.copy()}
    hosted.observation_space = DictSpace(B, {
        **{key: image_space(picture.shape, kind="image", **({"source": source} if source else {}))
           for key, source in names.items()},
        "depth": image_space(depth.shape, np.float32, kind="depth", source="wrist"),
        "depth_wide": image_space(depth.shape, np.float32, kind="depth", source="wide"),
        "nested": DictSpace(B, {"no_source": image_space(picture.shape, kind="image")}, metadata={"source": "wrist"}),
    })
    with RemoteServer() as server:
        server.register("camera", hosted)
        offer = {"image": {"codec": "rgb-delta", "sources": ["wrist"]},
                 "depth": {"codec": "depth-xor", "sources": ["wide"]}}
        with server.connect(stream_codecs=offer) as client:
            env = client.env("camera")
            frames = observe_stream(client, monkeypatch)
            for _ in range(3):
                out = env.step(None)[0]
                for name in names:
                    np.testing.assert_array_equal(out[name], hosted.obs[name])
                np.testing.assert_array_equal(out["nested"]["no_source"], hosted.obs["nested"]["no_source"])
                for name in ("depth", "depth_wide"):
                    np.testing.assert_array_equal(out[name].view(">u4"), hosted.obs[name].view(">u4"))
                assert {(codec, tuple(meta["path"])) for codec, meta, _ in frames[-1]} == {
                    ("rgb-delta", ("observation", "rgb")), ("depth-xor", ("observation", "depth_wide")),
                }
            expected = {kind: dict(options, key_interval=60) for kind, options in offer.items()}
            assert client.negotiated_stream_codecs == expected
            client.negotiated_stream_codecs["image"]["sources"].append("wide")
            assert client.negotiated_stream_codecs == expected


@pytest.mark.parametrize("scoped", [False, True])
def test_stream_offers_against_version_one_hello(monkeypatch, caplog, scoped):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import server as server_module
    from unienv_interface.remote.protocol import STREAM_VERSION

    # Restrict both the hello handler and its reply builder to v1. The real
    # server sends v1 with empty leaves for a v2 offer, not a missing feature.
    monkeypatch.setattr(server_module, "STREAM_SOURCE_VERSION", STREAM_VERSION)
    with RemoteServer() as server:
        server.register("camera", OrderedCamera())
        offers, replies = [], []
        protocol_call, encode = server._protocol_call, wire.encode

        def track_offer(connection, method, args, kwargs):
            if method == "hello":
                offers.append(kwargs["features"]["stream_codecs"])
            return protocol_call(connection, method, args, kwargs)

        def track_reply(value, *args, **kwargs):
            if isinstance(value, list) and len(value) == 3 and isinstance(value[2], dict) and "resources" in value[2]:
                replies.append(value[2]["features"]["stream_codecs"])
            return encode(value, *args, **kwargs)

        monkeypatch.setattr(server, "_protocol_call", track_offer)
        monkeypatch.setattr(wire, "encode", track_reply)
        spec = {"image": {"codec": "rgb-delta", "sources": ["wrist"]} if scoped else "rgb-delta",
                "depth": "depth-xor"}
        with connect(server, "tcp", stream_codecs=spec) as client:
            assert len(offers) == len(replies) == 1
            assert offers[0]["version"] == (2 if scoped else 1)
            assert replies[0] == {"version": 1, "leaves": {} if scoped else offers[0]["leaves"],
                                  "max_nvenc_sessions": 2}
            assert client.negotiated_stream_codecs == replies[0]["leaves"]
            frames = observe_stream(client, monkeypatch)
            client.env("camera").step(None)
            assert {codec for codec, _, _ in frames[-1]} == (set() if scoped else {"rgb-delta", "depth-xor"})
            assert ("whole stream offer" in caplog.text) == scoped


def test_server_rejects_sources_in_version_one_offer():
    pytest.importorskip("zstandard")
    from unienv_interface.remote.protocol import ERROR, PROTOCOL_VERSION, STREAM_VERSION
    from unienv_interface.remote.transport import MemoryTransport

    with RemoteServer() as server:
        hosted = OrderedCamera()
        hosted.observation_space = image_space(hosted.obs["rgb"].shape, kind="image", source="wrist")
        server.register("camera", hosted)
        host, peer = MemoryTransport.pair()
        server._accept(host)
        try:
            peer.send(*wire.encode([1, "", "hello", [], {
                "version": PROTOCOL_VERSION, "features": {"stream_codecs": {
                    "version": STREAM_VERSION, "leaves": {"image": {"codec": "rgb-delta", "sources": ["wrist"]}},
                }},
            }]))
            document, _ = peer.recv()
            request, status, error = wire.parse(document)
            assert (request, status) == (1, ERROR)
            assert error[:2] == ["ValueError", "Unknown options for rgb-delta"]
        finally:
            peer.close()


@pytest.mark.parametrize("sources, diagnostic", [
    (["wirst"], "No image stream leaves match sources"),
    (["wrist", "wirst"], "Unmatched image stream sources"),
])
def test_unmatched_stream_sources_reject_hello_and_list_available_sources(sources, diagnostic):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import RemoteError

    hosted = OrderedCamera()
    hosted.observation_space = DictSpace(B, {
        "rgb": image_space(hosted.obs["rgb"].shape, kind="image", source="wrist"),
        "chw": image_space(hosted.obs["chw"].shape, kind="image", source="wide", layout="CHW"),
    })
    hosted.action_space = image_space((1,), kind="image", source="wirst")
    with RemoteServer() as server:
        server.register("camera", hosted)
        spec = {"image": {"codec": "rgb-delta", "sources": sources}}
        with pytest.raises(RemoteError, match=diagnostic) as exc:
            server.connect(stream_codecs=spec)
        assert exc.value.type == "ValueError"
        assert "['wirst']; available image sources: ['wide', 'wrist']" in exc.value.message


def test_hello_does_not_match_an_image_source_on_a_depth_leaf():
    pytest.importorskip("zstandard")
    from unienv_interface.remote import RemoteError

    hosted = OrderedCamera()
    hosted.observation_space = DictSpace(B, {
        "rgb": image_space(hosted.obs["rgb"].shape, kind="image", source="wide"),
        "depth": image_space(hosted.obs["depth"].shape, np.float32, kind="depth", source="wrist"),
    })
    with RemoteServer() as server:
        server.register("camera", hosted)
        with pytest.raises(RemoteError, match=r"No image stream leaves.*wrist.*available image sources: \[.wide.\]"):
            server.connect(stream_codecs={"image": {"codec": "rgb-delta", "sources": ["wrist"]}})


@pytest.mark.parametrize("partial", [False, True])
def test_stream_sources_warn_on_client_and_report_factory_matches(monkeypatch, partial):
    pytest.importorskip("zstandard")
    from warnings import catch_warnings
    from unienv_interface.remote import stream_codecs

    # A remote server's log need not be visible to the client.
    monkeypatch.setattr(stream_codecs._log, "warning", lambda *args: None)

    def camera(source):
        hosted = OrderedCamera()
        hosted.context_space = None
        hosted.observation_space = DictSpace(B, {"rgb": image_space(hosted.obs["rgb"].shape, kind="image", source=source)})
        return hosted

    with RemoteServer() as server:
        server.register_factory("near", lambda: camera("wide"))
        server.register_factory("far", lambda: camera("wrist"))
        sources = ["wrist", "wirst"] if partial else ["wirst"]
        spec = {"image": {"codec": "rgb-delta", "sources": sources}}
        with connect(server, "tcp", stream_codecs=spec) as client:
            assert client.negotiated_stream_codecs == {}
            with pytest.warns(UserWarning, match=r"near.*wirst.*available image sources: \[.wide.\]") as near_warnings:
                near = client.env("near")
            assert len(near_warnings) == 1 and client.negotiated_stream_codecs == {}
            frames = observe_stream(client, monkeypatch)
            with catch_warnings(record=True) as seen:
                for _ in range(3):
                    near.reset()
                    assert frames[-1] == []
                client.env("near")
            assert not seen
            match = "Unmatched" if partial else "No image stream leaves match"
            with pytest.warns(UserWarning, match=rf"far.*{match}.*wirst.*available image sources: \[.wrist.\]"):
                far = client.env("far")
            assert client.negotiated_stream_codecs == (
                {"image": {"codec": "rgb-delta", "sources": ["wrist"], "key_interval": 60}} if partial else {})
            far.step(None)
            assert [meta["path"] for _, meta, _ in frames[-1]] == ([["observation", "rgb"]] if partial else [])
            far.close()
            assert client.negotiated_stream_codecs == {}


def test_hello_scoped_sources_may_match_across_multiple_known_envs():
    pytest.importorskip("zstandard")
    from warnings import catch_warnings

    with RemoteServer() as server:
        for source in ("wrist", "wide"):
            camera = OrderedCamera()
            camera.observation_space = DictSpace(B, {
                "rgb": image_space(camera.obs["rgb"].shape, kind="image", source=source),
            })
            server.register(source, camera)
        spec = {"image": {"codec": "rgb-delta", "sources": ["wide", "wrist"]}}
        with catch_warnings(record=True) as seen, server.connect(stream_codecs=spec) as client:
            assert client.negotiated_stream_codecs["image"]["sources"] == ["wide", "wrist"]
        assert not seen


def test_hello_resources_warn_only_for_present_scoped_kinds():
    pytest.importorskip("zstandard")

    def camera(kind, source):
        hosted = OrderedCamera()
        hosted.context_space = None
        hosted.observation_space = DictSpace(B, {"rgb": image_space(hosted.obs["rgb"].shape, kind=kind, source=source)})
        return hosted

    with RemoteServer() as server:
        server.register("near", camera("image", "wide"))
        server.register("depth-only", camera("depth", "wide"))
        server.register_factory("state-only", lambda: camera("state", "wrist"))
        server.register_factory("far", lambda: camera("image", "wrist"))
        spec = {"image": {"codec": "rgb-delta", "sources": ["wrist"]}}
        with pytest.warns(UserWarning, match=r"near.*wrist.*available image sources: \[.wide.\]") as seen:
            with server.connect(stream_codecs=spec) as client:
                client.env("state-only")
                assert client.negotiated_stream_codecs == {}
                client.env("far")
                assert client.negotiated_stream_codecs["image"]["sources"] == ["wrist"]
        assert len(seen) == 1


def test_stream_source_validation_waits_for_initial_reset():
    pytest.importorskip("zstandard")
    from warnings import catch_warnings

    class LazyCamera(OrderedCamera):
        def __init__(self):
            super().__init__()
            self.observation_space = None
            self.context_space = BoxSpace(B, 0, 255, np.uint8, shape=self.context.shape)

        def reset(self, **kwargs):
            self.observation_space = DictSpace(B, {"rgb": image_space(self.obs["rgb"].shape, kind="image", source="wide")})
            return super().reset(**kwargs)

    with RemoteServer() as server:
        server.register("lazy", LazyCamera())
        spec = {"image": {"codec": "rgb-delta", "sources": ["wide", "wirst"]}}
        with catch_warnings(record=True) as before_reset:
            client = server.connect(stream_codecs=spec)
            env = client.env("lazy")
        with client:
            assert not before_reset and client.negotiated_stream_codecs == {}
            with pytest.warns(UserWarning, match=r"Unmatched image stream sources.*wirst.*available image sources: \[.wide.\]"):
                env.reset()
            with catch_warnings(record=True) as after_reset:
                env.reset()
            assert not after_reset
            assert client.negotiated_stream_codecs["image"]["sources"] == ["wide"]


def test_parse_stream_spec_copies_caller_sources():
    pytest.importorskip("zstandard")
    from unienv_interface.remote.stream_codecs import parse_spec

    names = ["wrist"]
    parsed = parse_spec({"image": {"codec": "rgb-delta", "sources": names}})
    names.append("wide")
    assert parsed["image"]["sources"] == ["wrist"]


@pytest.mark.parametrize("sources", [[], "wrist", [""], ["wrist", "wrist"], [0], list(map(str, range(513)))])
def test_stream_codec_source_validation(sources):
    from unienv_interface.remote.stream_codecs import parse_spec

    with pytest.raises(ValueError, match="sources must be"):
        parse_spec({"image": {"codec": "rgb-delta", "sources": sources}})


def test_stream_feature_off_leaves_request_and_response_bytes_identical(monkeypatch):
    with RemoteServer() as server:
        server.register("camera", OrderedCamera())
        host_observed = []
        dispatch = server._dispatch

        def capture(connection, message, buffers):
            if message[2] == "hello":
                host_observed.append(message[4])
            dispatch(connection, message, buffers)

        monkeypatch.setattr(server, "_dispatch", capture)
        with server.connect(lossless=False) as client:
            assert "stream_codecs" not in host_observed[0]["features"]
            message = [5, "camera", "step", [np.arange(7, dtype=np.float32)], {}]
            assert b"".join(client._request_frame(*message)[0]) == wire.dumps(message)
            env = server._resources["camera"]
            _, size_before = wire.encode([5, 0, (env.obj.obs, 0.0, False, False, {})])
            frame, error = server._entry_reply(server._connections[0], env, 5, "step", [None], {})
            expected = wire.dumps([5, 0, (env.obj.obs, 0.0, False, False, {})])
            assert error is None and len(expected) == size_before and b"".join(frame[0]) == expected


def test_stream_leaf_requires_negotiation_in_wire_restore():
    value = wire.StreamArray(np.dtype("u1"), (1,), "rgb-delta", {}, [b"x"])
    parts, _ = wire.encode(value)
    with pytest.raises(WireError, match="not negotiated"):
        wire.restore(wire.parse(parts[1]), parts[2:])


def test_h264_auto_uses_cpu_after_nvenc_is_unavailable(monkeypatch):
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("libx264 unavailable")
    from unienv_interface.remote import stream_video

    create = stream_video._encoder
    calls = []

    def simulate(name, *args):
        calls.append(name)
        if name == "h264_nvenc":
            raise RuntimeError("NVENC unavailable")
        return create(name, *args)

    monkeypatch.setattr(stream_video, "_encoder", simulate)
    hosted = OrderedCamera()
    with RemoteServer() as server:
        server.register("camera", hosted)
        with server.connect(stream_codecs={"image": {"codec": "h264", "key_interval": 2}}) as client:
            env = client.env("camera")
            frames = observe_stream(client, monkeypatch)
            for i in range(5):
                close_to(env.step(None)[0]["rgb"], hosted.obs["rgb"], 10)
                assert frames[-1] and all(name == "h264" and meta["keys"] == [i % 2 == 0] for name, meta, _ in frames[-1])
            # Two RGB layouts, one successful encoder each; periodic keys
            # must not close and reopen hardware or software sessions.
            assert calls == ["h264_nvenc", "libx264", "libx264"]


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(1, 480, 640, 3), (4, 65, 65, 3)])
def test_h264_nvenc_cuda_colours_and_masked_session_reuse(shape, monkeypatch):
    av = pytest.importorskip("av")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or not hasattr(av.VideoFrame, "from_dlpack") or "h264_nvenc" not in av.codecs_available:
        pytest.skip("NVENC CUDA input unavailable")
    from unienv_interface.remote import stream_video

    class VideoFixture(OrderedCamera):
        def __init__(self, tensor):
            super().__init__(shape[0])
            self.observation_space = image_space(shape, kind="image")
            self.context_space = None
            self.tensor = tensor

        def reset(self, *, mask=None, **kwargs):
            return None, self.tensor if mask is None else self.tensor[mask.tolist()], {}

        def step(self, action):
            return self.tensor, 0., False, False, {}

    n, h, w, _ = shape
    src = np.empty(shape, dtype=np.uint8)
    colors = [(225, 35, 50), (35, 220, 60), (50, 40, 230), (220, 190, 75)]
    for i in range(n):
        for quadrant, (ys, xs) in enumerate(((slice(None, h//2), slice(None, w//2)),
                (slice(None, h//2), slice(w//2, None)), (slice(h//2, None), slice(None, w//2)),
                (slice(h//2, None), slice(w//2, None)))):
            src[i, ys, xs] = colors[(quadrant + i) % 4]
    host = VideoFixture(torch.as_tensor(src, device="cuda:0"))
    # Distinguish a genuinely unavailable encoder from a silent regression in
    # the CUDA frame path: probe NVENC independently using host input first.
    geometry = stream_video._geometry(shape, "HWC")
    probe = stream_video._encoder("h264_nvenc", geometry, "yuv420p", 16, 0)
    try:
        probe.open()
    except av.FFmpegError:
        pytest.skip("NVENC could not open on GPU 0")
    finally:
        del probe
    with RemoteServer(max_nvenc_sessions=1) as server:
        server.register("video", host)
        with server.connect(stream_codecs={"image": {"codec": "h264", "encoder": "cpu", "qp": 16}}) as cpu:
            ref = cpu.env("video").step(None)[0]
        with server.connect(stream_codecs={"image": {"codec": "h264", "qp": 16}}) as client:
            frames = observe_stream(client, monkeypatch)
            env = client.env("video")
            decoded = env.step(None)[0]
            connection = server._connections[-1]

            def state():
                return connection.stream._resources["video"][0][("observation",)][1][0]

            first = state()
            assert first[:2] == ("h264_nvenc", "cuda") and server._video_sessions.active == 1
            assert frames[-1] and frames[-1][0][2] == 1
            diff = decoded.astype(np.float32) - ref
            assert np.abs(diff).mean() < 3 and (diff ** 2).mean() < 55
            assert np.abs(decoded.astype(np.int16) - src).mean() < 4
            mask = np.arange(n) % 2 == 0
            for _ in range(3):
                result = env.reset(mask=mask)[1]
                assert result.shape == src[mask].shape
                assert frames[-1] and frames[-1][0][1]["keys"] == [True]
                assert state()[2] is first[2]
                env.step(None)
                assert state()[2] is first[2] and server._video_sessions.active == 1
            del first
        _wait_until(lambda: server._video_sessions.active == 0)


def test_h264_odd_tile_edges_do_not_bleed(monkeypatch):
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("libx264 unavailable")
    hosted = OrderedCamera(2)
    colors = np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8)
    source = np.broadcast_to(colors[:, None, None, :], (2, 33, 33, 3)).copy()
    hosted.obs = {"rgb": source}
    hosted.observation_space = DictSpace(B, {"rgb": image_space(source.shape, kind="image")})
    with RemoteServer() as server:
        server.register("video", hosted)
        with server.connect(stream_codecs={"image": {"codec": "h264", "encoder": "cpu", "qp": 12}}) as client:
            frames = observe_stream(client, monkeypatch)
            out = client.env("video").reset()[1]["rgb"]
            assert frames[-1] and np.abs(out.astype(np.int16) - source).max() < 10


def test_decoding_streams_does_not_serialize_different_envs():
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2, timeout=2)

    class Parallel(OrderedCamera):
        def step(self, action):
            barrier.wait()
            return super().step(action)

    with RemoteServer() as server:
        server.register("one", Parallel())
        server.register("two", Parallel())
        with server.connect(stream_codecs={"image": "rgb-delta"}) as client, ThreadPoolExecutor(2) as pool:
            a = pool.submit(client.env("one").step, None)
            b = pool.submit(client.env("two").step, None)
            assert a.result(3)[0]["rgb"].shape == b.result(3)[0]["rgb"].shape
            assert set(client._streams) == {"one", "two"}


@pytest.mark.parametrize("batch", [False, True])
def test_same_env_keeps_lock_until_previous_reply_is_decoded(monkeypatch, batch):
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    decoding, resume, second_started, second_sent = (Event() for _ in range(4))
    with RemoteServer() as server:
        server.register("camera", OrderedCamera())
        with server.connect(stream_codecs={"image": "rgb-delta"}) as client, ThreadPoolExecutor(2) as pool:
            env = client.env("camera")
            env.reset()
            restore, send = client._restore, client.transport.send

            def wait_for_resume(*args, **kwargs):
                if not decoding.is_set():
                    decoding.set()
                    assert resume.wait(5)
                return restore(*args, **kwargs)

            def record_send(*args):
                if decoding.is_set() and not resume.is_set():
                    second_sent.set()
                return send(*args)

            def second():
                second_started.set()
                if batch:
                    return client._request("", "batch", [[["camera", "step", [None], {}]]], {})[0]
                return env.step(None)

            monkeypatch.setattr(client, "_restore", wait_for_resume)
            monkeypatch.setattr(client.transport, "send", record_send)
            one = pool.submit(env.step, None)
            assert decoding.wait(3)
            two = pool.submit(second)
            try:
                assert second_started.wait(3)
                assert not second_sent.wait(.25), "same-env request sent before the first decode completed"
            finally:
                resume.set()
            assert one.result(3)[0]["rgb"].shape == two.result(3)[0]["rgb"].shape


def test_h264_reuses_context_session_without_taking_camera_slots(monkeypatch, caplog):
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("libx264 unavailable")
    from unienv_interface.remote import stream_video

    create = stream_video._encoder
    calls = []

    def encoder(name, *args):
        calls.append(name)
        return create("libx264", *args)  # simulate NVENC but use the real admission pool

    def camera(has_context):
        fixture = OrderedCamera(4)
        fixture.obs = {k: fixture.obs[k] for k in ("rgb", "depth")}
        fixture.observation_space = DictSpace(B, {"rgb": image_space(fixture.obs["rgb"].shape, kind="image")})
        fixture.context_space = image_space(fixture.context.shape, kind="image") if has_context else None
        return fixture

    monkeypatch.setattr(stream_video, "_encoder", encoder)
    first, second = camera(True), camera(False)
    with RemoteServer() as server:  # two slots, for two step cameras
        server.register("first", first)
        server.register("second", second)
        with server.connect(stream_codecs={"image": "h264"}) as client:
            frames = observe_stream(client, monkeypatch)
            a, b = client.env("first"), client.env("second")
            mask = np.array([True, False, True, False])
            for _ in range(4):
                context, *_ = a.reset(mask=mask)
                close_to(context, first.context[mask], 10)
                keys = [meta["keys"] for _, meta, _ in frames[-1] if meta["path"] == ["context"]]
                assert keys == [[True]]
                close_to(a.step(None)[0]["rgb"], first.obs["rgb"], 10)
                close_to(b.step(None)[0]["rgb"], second.obs["rgb"], 10)
                stream = server._connections[0].stream
                assert server._video_sessions.active == 2
                for name in ("first", "second"):
                    assert stream._resources[name][0][("observation", "rgb")][1][0][0] == "h264_nvenc"
                assert stream._resources["first"][0][("context",)][1][0][0] == "libx264"
            assert calls == ["libx264", "h264_nvenc", "h264_nvenc"]
            assert "NVENC session cap reached" not in caplog.text
        _wait_until(lambda: server._video_sessions.active == 0)


def test_h264_does_not_retain_missing_observation_encoder():
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("libx264 unavailable")

    class OptionalCamera(OrderedCamera):
        def step(self, action):
            obs, *rest = super().step(action)
            if action == "omit":
                obs = {k: v for k, v in obs.items() if k != "rgb"}
            return obs, *rest

    with RemoteServer() as server:
        server.register("camera", OptionalCamera())
        with server.connect(stream_codecs={"image": {"codec": "h264", "encoder": "cpu"}}) as client:
            env = client.env("camera")
            env.reset()
            env.step(None)
            stream = server._connections[0].stream
            assert ("observation", "rgb") in stream._resources["camera"][0]
            env.step("omit")
            assert ("observation", "rgb") not in stream._resources["camera"][0]
            assert ("context",) in stream._resources["camera"][0]
            env.step(None)  # reappearing observation starts with a key


def test_server_stream_allowlist_and_nvenc_limit(monkeypatch, caplog):
    pytest.importorskip("zstandard")
    av = pytest.importorskip("av")
    if "libx264" not in av.codecs_available:
        pytest.skip("libx264 unavailable")
    from unienv_interface.remote import stream_video

    create = stream_video._encoder
    calls = []

    def encoder(name, *args):
        calls.append(name)
        return create("libx264", *args)  # make the NVENC lease test CPU-only

    monkeypatch.setattr(stream_video, "_encoder", encoder)
    specs = {"image": "h264", "depth": "depth-xor"}
    for allow in (False, {"h264"}):
        with RemoteServer(stream_codecs=allow, max_nvenc_sessions=1) as server:
            server.register("camera", OrderedCamera())
            with server.connect(stream_codecs=specs) as first, server.connect(stream_codecs=specs) as second:
                assert set(first.negotiated_stream_codecs) == ({"image"} if allow else set())
                first.env("camera").step(None)
                second.env("camera").step(None)
                if allow:
                    assert server._video_sessions.active == 1
                    assert calls.count("h264_nvenc") == 1 and calls.count("libx264") == 3
                    warnings = [r.message for r in caplog.records if "NVENC session cap reached" in r.message]
                    assert len(warnings) == 3 and all("Using libx264 for camera" in m for m in warnings)
                else:
                    assert not calls
            if allow:
                _wait_until(lambda: server._video_sessions.active == 0)


def test_stream_resync_cutoff_does_not_apply_to_older_queued_reply(monkeypatch):
    pytest.importorskip("zstandard")
    from threading import Event

    second_entered, unblock, resync = Event(), Event(), Event()
    host_actions = []

    class Late(OrderedCamera):
        def step(self, action):
            host_actions.append(action)
            if action == "late":
                second_entered.set()
                assert unblock.wait(4)
            return super().step(action)

    with RemoteServer() as server:
        server.register("camera", Late())
        with server.connect(stream_codecs={"image": "rgb-delta"}, timeout=.1) as client:
            host = server._connections[0]
            original = host.stream.resync

            def observed(*args):
                original(*args)
                resync.set()
                unblock.set()

            monkeypatch.setattr(host.stream, "resync", observed)
            env = client.env("camera")
            frames = observe_stream(client, monkeypatch)
            env.step(None)
            try:
                with pytest.raises(TimeoutError):
                    env.step("late")
                assert second_entered.is_set()
                client.timeout = 2
                env.step(None)
                assert resync.is_set() and frames[-1] and all(all(m["keys"]) for _, m, _ in frames[-1])
                assert host_actions == [None, "late", None]
            finally:
                unblock.set()


@pytest.mark.parametrize("changed", ["rows", "shape", "path", "base-sequence"])
def test_stream_decoder_rejects_deltas_against_incompatible_base(changed):
    pytest.importorskip("zstandard")
    from unienv_interface.remote import StreamSyncError
    from unienv_interface.remote.stream_codecs import StreamDecoder, _zstd

    codec = "rgb-delta"
    decoder = StreamDecoder({"image": {"codec": codec}})
    shape = (1, 2, 3, 3)
    dtype = np.dtype("u1")
    blob = _zstd(np.zeros(shape, dtype))
    header = {"seq": 1, "rows": [1], "path": ["a"], "keys": [True]}
    decoder(codec, dtype, shape, header, [blob])
    decoder.finish()
    header.update(seq=2, keys=[False])
    if changed == "rows":
        header["rows"] = [2]
    elif changed == "shape":
        shape = (1, 3, 2, 3)
    elif changed == "path":
        header["path"] = ["b"]
    else:
        ident, seq, ref = decoder.previous[("a",)]
        decoder.previous[("a",)] = ident, seq - 1, ref
    with pytest.raises(StreamSyncError):
        decoder(codec, dtype, shape, header, [blob])


def test_stream_decoder_rejects_duplicate_leaf_path_and_rows():
    pytest.importorskip("zstandard")
    from unienv_interface.remote.stream_codecs import StreamDecoder, _zstd

    decoder = StreamDecoder({"image": {"codec": "rgb-delta"}})
    shape, dtype = (2, 2, 2, 3), np.dtype("u1")
    blob = _zstd(np.zeros(shape[1:], dtype))
    header = {"seq": 1, "rows": [0, 1], "path": ["a"], "keys": [True, True]}
    decoder("rgb-delta", dtype, shape, header, [blob, blob])
    with pytest.raises(wire.WireError, match="Inconsistent stream leaf"):
        decoder("rgb-delta", dtype, shape, header, [blob, blob])
    with pytest.raises(wire.WireError, match="Invalid stream leaf"):
        decoder("rgb-delta", dtype, shape, dict(header, path=["b"], rows=[0, 0]), [blob, blob])


def test_stream_decoder_rejects_h264_delta_after_canvas_change(monkeypatch):
    from unienv_interface.remote import StreamSyncError
    from unienv_interface.remote.stream_codecs import StreamDecoder
    from unienv_interface.remote.stream_video import H264

    monkeypatch.setattr(H264, "decode", lambda self, blob, dtype, shape, base, key, options:
                        (np.zeros(shape, dtype), object()))
    decoder = StreamDecoder({"image": {"codec": "h264"}})
    shape, dtype = (1, 8, 8, 3), np.dtype("u1")
    header = {"seq": 0, "rows": [0], "path": ["observation"], "keys": [True],
              "format": "rgb", "layout": "HWC", "canvas_rows": 1}
    decoder("h264", dtype, shape, header, [b"unused"])
    decoder.finish()
    # Both sizes pad to the same coded dimensions. The decoder still cannot
    # silently treat a changed canvas layout as the same reference.
    with pytest.raises(StreamSyncError, match="Missing reference"):
        decoder("h264", dtype, shape, dict(header, seq=1, keys=[False], canvas_rows=2), [b"unused"])


def test_stream_decoder_rejects_mixed_sequences_in_one_reply():
    pytest.importorskip("zstandard")
    from unienv_interface.remote.stream_codecs import StreamDecoder, _zstd

    decoder = StreamDecoder({"image": {"codec": "rgb-delta"}})
    shape, dtype = (2, 2, 3), np.dtype("u1")
    blobs = [_zstd(np.zeros(shape, dtype))]
    header = {"seq": 3, "rows": None, "path": ["a"], "keys": [True]}
    decoder("rgb-delta", dtype, shape, header, blobs)
    with pytest.raises(wire.WireError, match="Inconsistent stream leaf sequence"):
        decoder("rgb-delta", dtype, shape, dict(header, seq=4, path=["b"]), blobs)


def test_stream_host_invalidates_after_error_and_cancel_without_client_resync(monkeypatch):
    pytest.importorskip("zstandard")
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from unienv_interface.remote import RemoteError

    entered, unblock = Event(), Event()

    class Slow(OrderedCamera):
        def step(self, action):
            if action == "hold":
                entered.set()
                assert unblock.wait(4)
            return super().step(action)

    with RemoteServer() as server:
        server.register("camera", Slow())
        with server.connect(stream_codecs={"image": "rgb-delta"}, timeout=.15) as client, ThreadPoolExecutor(1) as pool:
            env = client.env("camera")
            host = server._connections[0]
            monkeypatch.setattr(client, "_resync_streams", lambda _: None)
            frames = observe_stream(client, monkeypatch)
            env.step(None)
            with pytest.raises(RemoteError, match="camera stopped"):
                env.step("error")
            env.step(None)
            assert frames[-1] and all(all(m["keys"]) for _, m, _ in frames[-1])
            batch = pool.submit(client._batch, [("camera", "step", [a], {}) for a in ("hold", "skip")])
            try:
                assert entered.wait(2)
                with pytest.raises(TimeoutError):
                    batch.result(2)
                _wait_until(lambda: 0 in host.batch_limits.values())
            finally:
                unblock.set()
            client.timeout = 2
            env.step(None)
            assert frames[-1] and all(all(m["keys"]) for _, m, _ in frames[-1])


def test_stream_factory_release_and_disconnect_clean_up_references(monkeypatch):
    pytest.importorskip("zstandard")
    with RemoteServer() as server:
        server.register_factory("camera", OrderedCamera, release_after=0)
        with server.connect(stream_codecs={"image": "rgb-delta"}) as client:
            frames = observe_stream(client, monkeypatch)
            host = server._connections[0]
            client.env("camera").step(None)
            assert "camera" in host.stream._resources and "camera" in client._streams
            client.release("camera")
            assert "camera" not in host.stream._resources and "camera" not in client._streams
            client.env("camera").step(None)
            assert frames[-1] and all(m["seq"] == 0 and all(m["keys"]) for _, m, _ in frames[-1])
        _wait_until(lambda: host.stream.closed and not host.stream._resources)
        assert not client._streams


def test_registered_stream_codec_negotiates_without_overwriting_builtins(monkeypatch):
    from unienv_interface.remote import StreamCodec, register_stream_codec

    class RawKeyCodec(StreamCodec):
        kind = "image"
        temporal = False

        def supports(self, dtype, shape, options):
            return dtype == np.uint8

        def encode(self, array, previous, options):
            return array.tobytes(), None, True

        def decode(self, blob, dtype, shape, previous, key, options):
            return np.frombuffer(blob, dtype).reshape(shape).copy(), None

    with pytest.raises(ValueError, match="already registered"):
        from unienv_interface.remote import stream_codecs
        register_stream_codec("rgb-delta", RawKeyCodec())
    monkeypatch.setattr(wire, "_STREAM_CODECS", wire._STREAM_CODECS.copy())
    monkeypatch.setattr(stream_codecs, "_STREAM_CODECS", wire._STREAM_CODECS)
    name = "test-raw-key"
    register_stream_codec(name, RawKeyCodec())
    hosted = OrderedCamera()
    with RemoteServer(stream_codecs={name}) as server:
        server.register("camera", hosted)
        with server.connect(stream_codecs={"image": name}) as client:
            frames = observe_stream(client, monkeypatch)
            out = client.env("camera").step(None)[0]["rgb"]
            np.testing.assert_array_equal(out, hosted.obs["rgb"])
            assert frames[-1] and all(codec == name for codec, _, _ in frames[-1])


def test_local_encoding_error_does_not_resync_stream(monkeypatch):
    pytest.importorskip("zstandard")
    with RemoteServer() as server:
        server.register("camera", OrderedCamera())
        with server.connect(stream_codecs={"image": "rgb-delta"}) as client:
            frames = observe_stream(client, monkeypatch)
            env = client.env("camera")
            env.step(None)
            with pytest.raises(TypeError):
                env.step(object())
            assert not client._stream_resync
            env.step(None)
            assert frames[-1] and any(not all(meta["keys"]) for _, meta, _ in frames[-1])
