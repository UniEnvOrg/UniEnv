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
    action = [np.zeros((512, 512), np.uint8), floats,
              rng.integers(0, 256, 1 << 18, dtype=np.uint8), np.zeros(8192, np.uint8)]
    with RemoteServer(lossless=server_flag) as server:
        server.register("camera", EchoArrays())
        with connect(server, transport, lossless=client_flag) as client, \
                connect(server, transport, lossless=False) as raw, \
                client.subscribe("camera") as viewer, raw.subscribe("camera") as raw_viewer:
            assert (client._lossless == LOSSLESS_CODEC) is negotiated
            assert raw._lossless is None
            payload = wire.parse(client._request_frame(1, "camera", "step", [action], {})[0][1])[3][0]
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


def test_non_loopback_ip_offers_lossless_by_default(monkeypatch):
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
    monkeypatch.setattr(transport, "_non_loopback", lambda sock: True)
    with RemoteServer() as server, connect(server, "tcp") as client, connect(server, "tcp", lossless=False) as raw:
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

    array = np.zeros(1 << 18, np.uint8)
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

    for rate in (50, 50, 61, 51, 51):
        sample(rate)
    assert reports == []
    sample(50)
    assert send.encoding() == (LOSSLESS_CODEC, 55_000_000)
    for rate in (74, 83, 74, 83):
        sample(rate)
    assert len(reports) == 1  # no flapping around the exit threshold
    sample(83)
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

    data = np.zeros(512 * 1024, np.uint8)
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
            # Supply two reliable fast samples (the zero-filled compressed
            # reply is now too small); the sender must go back to raw.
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


def test_connection_decoded_budget_bounds_queued_requests(monkeypatch, caplog):
    pytest.importorskip("zstandard")
    from threading import Event
    from unienv_interface.remote import lossless

    limit = 700_000
    item = np.zeros(510_000, np.uint8)
    entered, unblock = Event(), Event()

    class Slow(EchoArrays):
        def step(self, action):
            entered.set()
            assert unblock.wait(5)
            return None

    with RemoteServer(max_frame_size=limit) as server:
        server.register("env", Slow())
        with connect(server, "tcp", lossless="always") as client:
            connection = server._connections[0]
            decode = lossless._codec.decode
            admitted = []

            def record(*args):
                admitted.append(connection.decode_budget.used)
                return decode(*args)

            monkeypatch.setattr(lossless._codec, "decode", record)
            frame = client._request_frame(20, "env", "step", [item], {})
            try:
                client.transport.send(*frame)
                assert entered.wait(3)
                # Queue a compressed batch behind a blocked single call, then
                # send one more single. Only two fit in the 2-frame budget.
                batch = client._request_frame(21, "", "batch", [[["env", "step", [item], {}]]], {})
                client.transport.send(*batch)
                client.transport.send(*frame)
                client._reader.join(3)
                assert client.closed and admitted == [item.nbytes, 2 * item.nbytes]
                assert connection.decode_budget.used == 2 * item.nbytes
                assert "In-flight lossless arrays exceed" in caplog.text
            finally:
                unblock.set()
        # The worker has drained its queue when the server closes below.
    assert connection.decode_budget.used == 0


@pytest.mark.parametrize("transport", ["tcp", "ws"])
def test_slow_flat_images_refresh_from_small_wire_frames(transport, monkeypatch):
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
            # old TTLs. Tiny attachments are measured by their wire size.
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
