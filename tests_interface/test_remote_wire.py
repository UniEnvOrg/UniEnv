"""Wire format: round trips, backend conversion, strict JSON and malformed-frame rejection."""

from __future__ import annotations

import json
import math
import socket
import struct

import numpy as np
import pytest

from unienv_interface.backends.numpy import NumpyComputeBackend as B
from unienv_interface.remote import wire
from unienv_interface.remote.transport import MemoryTransport, StreamTransport, WebSocketTransport, _NONBLOCKING_SEND, parse_address
from unienv_interface.remote.wire import WireError
from unienv_interface.space import BoxSpace, DictSpace, TupleSpace
from unienv_interface.space.spaces.graph import GraphInstance

from tests_common.backends import backend_params


def roundtrip(value, **kwargs):
    return wire.loads(wire.dumps(value), **kwargs)


def frame(document, buffers=()):
    """A frame with an arbitrary (possibly invalid) JSON document and buffers."""
    body = document if isinstance(document, bytes) else json.dumps(document).encode()
    header = struct.pack("<II", len(buffers), len(body)) + b"".join(struct.pack("<Q", len(b)) for b in buffers)
    return header + body + b"".join(buffers)


def same(a, b):
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return type(b) is dict and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


VALUES = [
    None, True, False, 0, -2 ** 70, 1.5, -0.0, math.nan, math.inf, -math.inf, "", "ünïcødé", b"", b"\x00\xff",
    [], [1, [2, [3]]], (), (1, "a", None), {}, {"a": 1, "b": [1.0, (2,)]}, {1: "a", (1, 2): "b", None: 3},
    {"__t": "nd", "x": 1}, {"nested": {"__t": 5}},
    np.arange(6, dtype=np.float32).reshape(2, 3), np.array([True, False]), np.array(3.5), np.zeros((0, 4), np.int16),
    np.array([1 + 2j], np.complex64), np.array([1, 2], ">i4"), np.array([np.nan, np.inf], np.float64),
    np.arange(10000, dtype=np.uint8), np.zeros((2, 3), np.float16), np.array([2 ** 63 - 1], np.int64),
]


@pytest.mark.parametrize("value", VALUES, ids=[f"v{i}" for i in range(len(VALUES))])
def test_roundtrip(value):
    assert same(value, roundtrip(value))


def test_conversions_and_writable_arrays():
    data = {"scalar": np.float32(2.5), "int": np.int64(3), "non_contiguous": np.arange(12).reshape(3, 4)[:, ::2],
            "fortran": np.asfortranarray(np.arange(6.0).reshape(2, 3)), "bytearray": bytearray(b"ab"),
            "memoryview": memoryview(b"cd"), "subclass": type("S", (str,), {})("s"), "flag": np.bool_(True)}
    result = roundtrip(data)
    assert result["scalar"].shape == () and result["scalar"].dtype == np.float32 and result["scalar"] == 2.5
    assert result["int"].dtype == np.int64
    np.testing.assert_array_equal(result["non_contiguous"], data["non_contiguous"])
    np.testing.assert_array_equal(result["fortran"], data["fortran"])
    assert result["bytearray"] == b"ab" and result["memoryview"] == b"cd" and type(result["subclass"]) is str
    assert result["flag"].dtype == np.bool_
    result["non_contiguous"][0, 0] = 99  # decoded arrays own writable memory


def test_spaces_and_graphs_roundtrip():
    space = DictSpace(B, {"box": BoxSpace(B, -np.inf, 1.0, np.float32, shape=(2,)),
                          "tuple": TupleSpace(B, [BoxSpace(B, 0, 255, np.uint8, shape=(4, 4, 3), metadata={"kind": "image"})])},
                      metadata={"source": "camera"})
    decoded = roundtrip(space)
    assert type(decoded) is DictSpace and decoded["box"].shape == (2,)
    assert np.isneginf(decoded["box"].low).all() and decoded["tuple"][0].dtype == np.uint8
    assert decoded.metadata == {"source": "camera"} and decoded["tuple"][0].metadata == {"kind": "image"}
    graph = GraphInstance(n_nodes=np.array([2]), n_edges=None, nodes_features=np.ones((1, 2, 3)),
                          edges_features=None, edges=np.zeros((1, 0, 2), np.int64))
    decoded = roundtrip(graph)
    assert isinstance(decoded, GraphInstance) and decoded.n_edges is None
    np.testing.assert_array_equal(decoded.nodes_features, graph.nodes_features)


def test_strict_json_and_zero_copy_parts():
    image = np.arange(4096, dtype=np.uint8)
    parts, size = wire.encode({"x": [math.nan, math.inf], "image": image})
    assert size == sum(memoryview(p).nbytes for p in parts) and len(parts) == 3
    count, length = struct.unpack("<II", parts[0][:8])
    assert count == 1 and length == len(parts[1])
    json.loads(parts[1], parse_constant=lambda name: pytest.fail(f"non-standard constant {name}"))
    assert np.shares_memory(parts[2], image)  # large arrays are attached without a copy
    copied = wire.encode({"image": image}, copy=True)[0]
    assert isinstance(copied[2], bytes)


@pytest.mark.parametrize("backend,device", backend_params())
def test_backend_conversion(backend, device):
    array = backend.from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3), device=device)
    payload = wire.dumps({"a": array, "flag": backend.from_numpy(np.array([True, False]), device=device),
                          "big_endian": np.array([1, 2], ">i4")})
    decoded = wire.loads(payload, backend=backend, device=device)
    assert backend.is_backendarray(decoded["a"])
    np.testing.assert_array_equal(backend.to_numpy(decoded["a"]), np.arange(6).reshape(2, 3))
    np.testing.assert_array_equal(backend.to_numpy(decoded["big_endian"]), [1, 2])
    assert backend.to_numpy(decoded["flag"]).dtype == np.bool_
    if device is not None:
        assert str(device) in str(backend.device(decoded["a"]))
    space = wire.loads(wire.dumps(BoxSpace(B, 0.0, 1.0, np.float32, shape=(2,))), backend=backend, device=device)
    assert space.backend is backend


@pytest.mark.parametrize("value", [object(), {1, 2}, np.array([object()]), np.zeros(2, [("a", "i4")]),
                                   np.array(["text"]), np.array(["2020-01-01"], "datetime64[D]"), print],
                         ids=["object", "set", "object-array", "structured", "unicode", "datetime", "function"])
def test_unsupported_values_raise_type_error(value):
    with pytest.raises(TypeError, match="Cannot send"):
        wire.encode({"value": value})


def test_depth_limits_and_size_limit():
    deep = []
    for _ in range(wire.MAX_DEPTH):
        deep = [deep]
    with pytest.raises(ValueError, match="nested"):
        wire.encode(deep)
    with pytest.raises(WireError, match="nesting"):
        wire.loads(frame(json.dumps(deep).encode()))
    with pytest.raises(WireError, match="JSON"):
        wire.loads(frame(b"[" * 100000 + b"]" * 100000))
    with pytest.raises(ValueError, match="limit"):
        wire.encode(np.zeros(100, np.uint8), max_size=50)
    with pytest.raises(WireError, match="limit"):
        wire.loads(wire.dumps(np.zeros(100, np.uint8)), max_size=50)


ARRAY = {"__t": "nd", "d": "<f4", "s": [2], "b": 0}


@pytest.mark.parametrize("payload,match", [
    (b"\x01\x00", "Truncated"),
    (struct.pack("<II", 5, 0), "Truncated"),
    (struct.pack("<II", 0, 10) + b"[]", "length"),
    (frame([1]) + b"x", "length"),
    (struct.pack("<II", 1 << 20, 0), "limits"),
    (frame(b"[NaN]"), "constant"),
    (frame(b"[Infinity]"), "constant"),
    (frame(b"{not json"), "JSON"),
    (frame(b"\xff\xfe"), "JSON"),
    (frame(ARRAY), "buffer reference"),
    (frame(dict(ARRAY, b=1), [b"\x00" * 8]), "buffer reference"),
    (frame(dict(ARRAY, b="0"), [b"\x00" * 8]), "buffer reference"),
    (frame([ARRAY, ARRAY], [b"\x00" * 8]), "buffer reference"),
    (frame(1, [b"\x00"]), "unreferenced"),
    (frame(dict(ARRAY, d="|O"), [b"\x00" * 8]), "dtype"),
    (frame(dict(ARRAY, d="<U1"), [b"\x00" * 8]), "dtype"),
    (frame(dict(ARRAY, d="V8"), [b"\x00" * 8]), "dtype"),
    (frame(dict(ARRAY, d=4), [b"\x00" * 8]), "dtype"),
    (frame(dict(ARRAY, d="float32"), [b"\x00" * 8]), "dtype"),
    (frame(dict(ARRAY, s=[3]), [b"\x00" * 8]), "buffer length"),
    (frame(dict(ARRAY, s=[-2]), [b"\x00" * 8]), "shape"),
    (frame(dict(ARRAY, s=[2.0]), [b"\x00" * 8]), "shape"),
    (frame(dict(ARRAY, s=[True, 2]), [b"\x00" * 8]), "shape"),
    (frame(dict(ARRAY, s=[0, 2**62]), [b""]), "shape.*too large"),
    (frame(dict(ARRAY, s=[1] * 33), [b"\x00" * 4]), "shape"),
    (frame(dict(ARRAY, s=2), [b"\x00" * 8]), "shape"),
    (frame({"__t": "nd", "d": "|u1", "s": [1], "c": "nope", "b": [0]}, [b"\x00"]), "codec"),
    (frame({"__t": "nd", "d": "|u1", "s": [1], "c": "jpeg", "b": 0}, [b"\x00"]), "codec array"),
    (frame({"__t": "what"}), "Unknown tag"),
    (frame({"__t": "float", "v": "huge"}), "non-finite"),
    (frame({"__t": "tuple", "v": 3}), "container"),
    (frame({"__t": "dict", "v": [[1]]}), "dict entry"),
    (frame({"__t": "dict", "v": [[[1], 2]]}), "dict key"),
    (frame({"__t": "graph", "v": {"n_nodes": 1}}), "graph"),
    (frame({"__t": "space", "v": {"type": "NoSuchSpace"}}), "space"),
    (frame({"__t": "bytes", "b": 0}), "buffer reference"),
], ids=lambda value: value if isinstance(value, str) else "")
def test_malformed_frames(payload, match):
    with pytest.raises(WireError, match=match):
        wire.loads(payload)


def test_codec_registry_and_parse_errors():
    with pytest.raises(WireError, match="codec"):
        wire.get_codec(3)
    with pytest.raises(NotImplementedError):
        wire.ArrayCodec().encode(np.zeros(1), {})
    with pytest.raises(NotImplementedError):
        wire.ArrayCodec().decode([], np.dtype("u1"), (1,), {})


def test_stream_transport_partial_sends_many_parts_and_limits():
    left, right = socket.socketpair()
    sender, receiver = StreamTransport(left), StreamTransport(right, max_frame_size=1 << 20)

    class Trickle:  # a socket whose sendmsg writes only a few bytes
        def __init__(self, sock):
            self.sock = sock

        def sendmsg(self, parts):
            return self.sock.send(bytes(memoryview(parts[0]).cast("B")[:3]))

        def __getattr__(self, name):
            return getattr(self.sock, name)

    sender.sock = Trickle(left)
    value = {"image": np.arange(5000, dtype=np.uint8), "chunks": [b"x%d" % i for i in range(600)]}
    sender.send(*wire.encode(value))
    document, buffers = receiver.recv()
    decoded = wire.restore(wire.parse(document), buffers)
    np.testing.assert_array_equal(decoded["image"], value["image"])
    assert decoded["chunks"] == value["chunks"]
    sender.sock = left
    left.sendall(struct.pack("<IIQ", 1, 0, 1 << 30))
    with pytest.raises(WireError, match="limit"):
        receiver.recv()
    left.sendall(struct.pack("<II", 0, 10) + b"[")
    sender.close()
    with pytest.raises(ConnectionError):
        receiver.recv()
    with pytest.raises(ConnectionError):
        sender.send(*wire.encode(1))
    receiver.close()
    receiver.close()


def test_stream_frame_limit_includes_the_header():
    left, right = socket.socketpair()
    parts, size = wire.encode(b"abcdefgh")
    sender, receiver = StreamTransport(left), StreamTransport(right, max_frame_size=size)
    try:
        sender.send(parts, size)
        document, buffers = receiver.recv()
        assert wire.restore(wire.parse(document), buffers) == b"abcdefgh"
        receiver.max_frame_size -= 1
        sender.send(parts, size)
        with pytest.raises(WireError, match="limit"):
            receiver.recv()
    finally:
        sender.close()
        receiver.close()


def test_memory_transport_close():
    left, right = MemoryTransport.pair()
    left.send(*wire.encode([1]))
    assert wire.parse(right.recv()[0]) == [1]
    left.close()
    with pytest.raises(ConnectionError):
        right.recv()
    with pytest.raises(ConnectionError):
        right.send(*wire.encode([1]))


@pytest.mark.parametrize("address,expected", [
    ("tcp://127.0.0.1:80", ("tcp", "127.0.0.1", 80)),
    ("tcp://[::1]:9", ("tcp", "::1", 9)),
    ("ws://localhost:0", ("ws", "localhost", 0)),
    ("unix:///tmp/x.sock", ("unix", "/tmp/x.sock", None)),
    ("unix://relative.sock", ("unix", "relative.sock", None)),
])
def test_parse_address(address, expected):
    assert parse_address(address) == expected


@pytest.mark.parametrize("address", ["http://x:1", "tcp://host", "unix://", "localhost:80"])
def test_parse_address_rejects(address):
    with pytest.raises(ValueError):
        parse_address(address)


@pytest.mark.skipif(not _NONBLOCKING_SEND, reason="requires nonblocking socket writes")
def test_stream_timeout_closes_the_socket_and_prevents_sending_another_frame():
    left, right = socket.socketpair()
    transport = StreamTransport(left)
    try:
        transport.send_timeout = 0.05
        left.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
        right.settimeout(1)
        data = b"x" * (1024 * 1024)
        with pytest.raises(TimeoutError, match="read nothing") as exc:
            transport.send([data], len(data))
        assert type(exc.value) is TimeoutError
        with pytest.raises(ConnectionError, match="Connection closed"):
            transport.send(*wire.encode("no more frames"))
        partial = bytearray()
        while chunk := right.recv(4096):
            partial += chunk
        assert partial and len(partial) < len(data) and data.startswith(partial)
    finally:
        transport.close()
        right.close()


def test_websocket_close_is_idempotent_and_guards_subsequent_sends():
    pytest.importorskip("websockets")

    class Connection:
        socket = None  # Only exercise the transport's state; don't rely on websockets' own closed flag.
        closes = 0

        def close(self):
            self.closes += 1

        def send(self, message):
            pytest.fail("transport called the underlying send after close")

    connection = Connection()
    transport = WebSocketTransport(connection)
    transport.close()
    transport.close()
    assert connection.closes == 1
    with pytest.raises(ConnectionError, match="Connection closed"):
        transport.send(*wire.encode("no more frames"))


@pytest.mark.parametrize("source", ["server", "stream", "websocket"])
def test_unsupported_send_timeout_warns_once(monkeypatch, caplog, source):
    from unienv_interface.remote import RemoteServer, transport as transports

    monkeypatch.setattr(transports, "_NONBLOCKING_SEND", False)
    monkeypatch.setattr(transports, "_warned_unsupported_send_timeout", False)
    left, right = socket.socketpair()
    with left, right, RemoteServer(send_timeout=None) as server:
        stream = StreamTransport(left)
        websocket = WebSocketTransport(type("Connection", (), {"socket": left})())
        target = {"server": server, "stream": stream, "websocket": websocket}[source]
        try:
            target.send_timeout = None
            target.send_timeout = float("inf")
            assert not caplog.records
            target.send_timeout = 1
            assert len(caplog.records) == 1
            server.send_timeout = stream.send_timeout = websocket.send_timeout = 2
            assert [record.message for record in caplog.records] == [
                "send_timeout is set but cannot be enforced on this platform or socket"
            ]
        finally:
            stream.close()


def test_fast_json_keeps_v2_bytes_and_errors(monkeypatch):
    library = pytest.importorskip("orjson")
    values = [
        ["only ASCII DEL: \x7f"],
        [1e-5],
        ["ascii\n\x00", 0, -42, True, None, np.arange(15, dtype=np.float32)],
        {"snowman ☃": "\x7f\ud800", "float": [-0.0, 1e-7, 1e-5, 1e17, 1e22]},
        [2**64, -(2**63) - 1, 2**64 - 1, float("inf"), float("nan"), {2.0: "float key"}],
        ["escape \\/ ", "\x1f", "💡"],
    ]
    documents = [b"[NaN]", b"[-Infinity]", b"[Infinity]", b"{", b'"\xff"', b'{"a": 01}',
                 b'[1e400,-0.0,18446744073709551616]', b'[18446744073709551617,-9223372036854775809]', b'[1.25,1e-13,-1e-400,-0.0]', b'{"a": 1, "a": 2}', b'"\\ud800"']

    def parse_outcome(document):
        try:
            return repr(wire.parse(document))
        except WireError as exc:
            return type(exc), str(exc)

    monkeypatch.setattr(wire, "_orjson", None)
    expected = [wire.dumps(value) for value in values]
    outcomes = [parse_outcome(doc) for doc in documents]
    monkeypatch.setattr(wire, "_orjson", library)
    assert [wire.dumps(value) for value in values] == expected
    for original, raw in zip(values, expected):
        assert same(roundtrip(original), wire.loads(raw))
    assert [parse_outcome(doc) for doc in documents] == outcomes


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("dtype", [np.uint8, np.dtype(">f4")])
def test_planar_wire_keeps_c_order_and_snapshot(copy, dtype):
    data = np.arange(4 * 192 * 192).astype(dtype).reshape(4, 192, 192)
    view = data.transpose(1, 2, 0)
    for array in (view, view[::-1, ::2, :], np.asfortranarray(view)):
        parts, _ = wire.encode(array, copy=copy)
        assert bytes(parts[-1]) == array.tobytes(order="C")
    parts, _ = wire.encode(view, copy=copy)
    expected = view.tobytes()
    data[:] = 0
    assert bytes(parts[-1]) == expected


def test_small_stream_frame_decodes_aligned_arrays_without_copies():
    left, right = socket.socketpair()
    receiver = StreamTransport(right)
    try:
        value = [np.zeros(12, np.uint8), b"x", np.ones(24, np.float64), b"", b"abc"]
        parts, _ = wire.encode(value)
        left.sendall(b"".join(parts))
        document, buffers = receiver.recv()
        # Packed body slices would put the float64 attachment at an odd offset.
        assert (len(document) + value[0].nbytes + len(value[1])) % 8 != 0
        decoded = wire.restore(wire.parse(document), buffers)
        assert same(decoded, value)
        for i in (0, 2):
            assert decoded[i].flags.aligned and decoded[i].flags.writeable
            assert np.shares_memory(decoded[i], np.frombuffer(buffers[i], np.uint8))
        decoded[0][:] = 9
        assert same(decoded[1:], value[1:])
    finally:
        left.close()
        receiver.close()


def test_stream_frame_truncated_inside_attachment():
    left, right = socket.socketpair()
    with left:
        receiver = StreamTransport(right)
        try:
            frame = wire.dumps([np.arange(4, dtype=np.float32), np.arange(4, dtype=np.float64)])
            left.sendall(frame[:-1])
            left.shutdown(socket.SHUT_WR)
            with pytest.raises(ConnectionError, match="Connection closed by peer"):
                receiver.recv()
        finally:
            receiver.close()


def test_wire_dtype_cache_respects_jax_x64_context():
    jax = pytest.importorskip("jax")
    from unienv_interface.backends.jax import JaxComputeBackend
    from unienv_interface.backends.serialization import deserialize_dtype

    packed = wire.dumps(np.array([1.0], np.float64))
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = jax.experimental.enable_x64
    for enabled in (False, True, False):
        with enable_x64(enabled):
            want = np.dtype("float64" if enabled else "float32")
            assert wire.loads(packed, backend=JaxComputeBackend).dtype == want
            assert deserialize_dtype(JaxComputeBackend, "float64") == want



def test_unaligned_websocket_array_copy_is_dtype_specific():
    # WebSocketTransport splits its mutable bytearray the same way.
    payload = [b"x", np.arange(8, dtype=np.uint8), np.arange(8, dtype=np.float64)]
    data = bytearray(wire.dumps(payload))
    document, buffers = wire.split(data)
    assert not np.frombuffer(buffers[2], np.float64).flags.aligned
    decoded = wire.restore(wire.parse(document), buffers)
    assert same(decoded, payload)
    assert decoded[2].flags.aligned and decoded[2].flags.writeable
    assert np.shares_memory(decoded[1], np.frombuffer(buffers[1], np.uint8))
