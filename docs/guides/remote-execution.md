# Remote execution

`unienv_interface.remote` is a small RPC layer: a `RemoteServer` hosts existing
`Env`, `World`, `WorldNode`, `DataTransformation` and `Policy` objects, and a `RemoteClient` returns proxies that
implement the same interfaces. Each proxy method is one remote call.

Transports: TCP and Unix domain sockets (standard library), WebSocket
(`pip install 'unienv[network]'`), and an in-memory pair for tests.

## Hosting an environment

Prefer hosting the whole env as a `RemoteEnv` whenever it can live on the
host. Each `step`, `reset`, `reload` (if supported) and `render` is already one
RPC, with the hosted env's wrappers and lifecycle intact. Use components mode
when some world/node composition needs to stay local or span hosts.

```python
from unienv_interface.remote import RemoteServer

with RemoteServer() as server:
    server.register("robot", make_env())     # an Env, World or WorldNode
    server.serve("tcp://0.0.0.0:7000")      # blocks until Ctrl-C
```

`listen(address)` starts the same listener in the background and returns the bound
address (use port `0` for a free port). Addresses are `tcp://host:port`,
`unix:///path/to.sock` or `ws://host:port`; a server can listen on several.

```python
from unienv_interface.remote import RemoteClient

with RemoteClient.connect("tcp://robot-pc:7000") as client:
    env = client.env("robot")
    context, observation, info = env.reset(seed=42)
    observation, reward, terminated, truncated, info = env.step(env.sample_action())
```

`RemoteEnv` has the hosted env's spaces, `batch_size`, `render_mode`, `render_fps`,
`metadata` and timings. Results are converted to the client's backend and device
(`RemoteClient.connect(address, backend=PyTorchComputeBackend, device="cuda")`);
arguments are converted to the hosted object's backend and device on the server.
Arrays returned by `step()` are independent of the caller's action buffer and
are not overwritten by later replies.
`server.connect()` returns an in-process client (same wire format, no sockets).

The protocol has no authentication. Bind to loopback or a trusted network, or
tunnel it (SSH, VPN).

## Hosting a data transformation

A `DataTransformation` can be served too, e.g. one whose dependencies live in
another Python environment. It has no backend of its own: register it with the
backend and device its calls should run on, and the source space and data of
each call are rebuilt there.

```python
from unienv_interface.backends.pytorch import PyTorchComputeBackend

server.register("grasps", make_transformation(), backend=PyTorchComputeBackend, device="cuda")
```

```python
transformation = client.transformation("grasps")   # a RemoteDataTransformation
target_space = transformation.get_target_space_from_source(source_space)
result = transformation.transform(source_space, data)
```

Only `transform` and `get_target_space_from_source` are remote. The proxy has
no inverse and cannot be serialized (it is bound to its connection): a storage
that serializes its transformations needs the hosted one.

## Hosting a policy

A `Policy` is hosted like an env. Its state lives on the server, and the client
drives it with the usual `reset` / `get_action` / `observe_transition` protocol,
e.g. a GPU machine runs the policy while the robot computer runs the env:

```python
server.register("pi", make_policy())       # any Policy, e.g. PyTorch on cuda
server.serve("tcp://0.0.0.0:7001")
```

```python
with RemoteClient.connect("tcp://gpu-box:7001") as client:
    policy = client.policy("pi")           # a RemotePolicy: a regular Policy
    context, obs, info = env.reset(seed=0)
    policy.reset(context, obs)
    for _ in range(1000):
        action = policy.get_action()
        obs, reward, terminated, truncated, info = env.step(action)
        policy.observe_transition(action, obs, dt)   # dt: the step's duration in seconds
```

Only `reset`, `observe_transition`, `get_action` and `visualize_action` are
remote. The contexts and observations the client sends are rebuilt on the
hosted policy's backend and device (torch tensors on the GPU for a PyTorch
policy), and actions come back on the client's. The proxy has the hosted
policy's spaces, `batch_size` and `metadata`.

A `FuncPolicy` passes its state through every call, so host it as
`FuncPolicyBasedPolicy(func_policy)`; the server rejects a bare `FuncPolicy`.

Each control step is two round trips (`observe_transition`, then `get_action`).
Observations travel to the server uncompressed: the `compress` option below
applies only to results the server sends back.

## Building objects on demand

`server.register_factory(name, factory)` hosts an object that exists only while
clients use it. `factory()` runs on the object's own worker thread when a client
first opens `name`, and the server closes the object there once the last client
that opened it is gone:

```python
server.register_factory("sim", lambda: make_env(), release_after=60)
```

```python
with RemoteClient.connect("tcp://sim-box:7000") as client:
    env = client.env("sim")        # builds the env on the server (if not built yet)
    env.reset(seed=0)              # a newly built env starts unreset, like a local one
    ...
    env.close()                    # releases it (so does closing the client or losing the connection)
```

- Clients open a factory-hosted object by getting its proxy (`client.env(name)`,
  `client.resource(name)`, ...), calling it (`client.call`) or subscribing to it;
  its spaces and attributes are read then. Until a client opens it, `client.resources`
  lists it as `{"kind": None, "factory": True}`.
- Every client that opened it uses the same object. It is released by
  `client.release(name)`, `close()` on its proxy (a `with env:` block, a wrapper's
  `close()`), closing the client or losing the connection.
- Once no client uses it, the object is closed after `release_after` seconds
  (default 60; `0`: at once; `None`: never, which only makes building lazy).
  Opening it again within that time gets the same object, state included;
  afterwards, a newly built one.
- A released proxy stops working (`RemoteError` wrapping `PermissionError`);
  get the proxy again to reopen. Releasing also ends this client's subscriptions
  to it (their `next()` raises `StopIteration`).
- `backend` / `device` are passed for a factory of `DataTransformation`s, as in
  `register`. There is no recursive variant: only the built object is hosted.
- Clients of earlier versions do not see factory-hosted objects; everything
  else works between versions as before.

## Threads and concurrency

Every registered root object gets one worker thread. All calls on it, and on the
world and nodes it exposes, run on that thread one at a time, in arrival order.
Simulators that need thread affinity therefore always see the same thread. Any
number of clients may connect and call; their calls simply queue. A client is
thread-safe and may be shared by several threads. Different roots run in parallel.

When the server closes, it drops all connections and closes the objects registered
with `close=True` (the default), and every object a factory built, on their worker
threads. Proxies' `close()` does nothing for objects hosted with `register`: clients
never close those; it releases objects hosted with `register_factory`.

## Errors, timeouts and disconnects

- An exception raised by the hosted object is re-raised as `RemoteError`, with the
  remote exception's class name (`err.type`), message and traceback
  (`err.remote_traceback`, also included in `str(err)`). The connection stays usable.
- Only the methods of the standard interfaces can be called (`reset`, `step`,
  `render`, ... see `unienv_interface.remote.protocol.METHODS`); anything else is
  rejected. There is no generic attribute access.
- If the connection is lost, every pending and later call raises
  `ConnectionError`. **A call interrupted by a disconnect may or may not have run on
  the server**: nothing is retried, so check the state (or reset) after reconnecting.
- `RemoteClient.connect(address, timeout=5.0)` bounds the wait for each call. A
  timed-out single call raises `TimeoutError` but may keep running on the server;
  see Components mode below for what happens on a batch timeout.
- A client that stops reading its replies would block the worker it shares with
  others. `RemoteServer(send_timeout=60.0)` closes only the affected connection
  (`None` or positive infinity: wait forever). The timeout bounds time without
  write progress, not the total duration of a send, on TCP, Unix and plain
  WebSocket sockets on platforms with `MSG_DONTWAIT`, `sendmsg` and `poll`.
  This includes WebSocket control writes, such as automatic pong replies. An
  unsupported socket or platform logs a warning once if a timeout is set.
  Clients can set `client.transport.send_timeout` too; if their send times out it
  raises `TimeoutError` and the connection cannot be reused. A timed-out send
  may or may not have been delivered, so don't blindly retry the call.
- A malformed or hostile request closes only its own connection; the server and its
  other clients keep running. Hosted code that raises anything, even `SystemExit`,
  is reported to the caller and the worker keeps serving.

## Spaces that change on reset

Spaces are sent once, in the `hello` handshake. After each `reset` / `reload` /
`reload_stage2` / `after_reset` / `after_reload`, the server checks whether any space of that root
(including its world's nodes) changed and, if so, attaches the new spaces to the
next response for every client. Proxies update their `observation_space`,
`action_space` and `context_space` in place.

## Components mode

`server.register(name, obj)` hosts only `obj` itself. To also host what an env is
built from, use `server.register_recursive(name, env)`: for an env built on a
`WorldEnv` it exposes its world as `<name>/world`, its root node as `<name>/node`
and every child node as `<node name>/<child name>` (for example
`robot/node/camera`). You can also register individual worlds and nodes yourself
with `register`; objects that share a world always run on the same worker.
Compose them with a local `WorldEnv`. This mode is useful if, for example, the
physics world and an action node are remote but a task node lives on the client.
Step calls to eligible components are batched by default:

```python
from unienv_interface.world import WorldEnv

server.register_recursive("robot", make_env())   # on the server

world = client.world("robot/world")
env = WorldEnv(world, client.node("robot/node"))   # the whole node tree
env = WorldEnv(world, [client.node("robot/node/arm"), client.node("robot/node/camera")])
# LocalTaskNode is defined in your application; its hooks still run here.
env = WorldEnv(world, [client.node("robot/node/arm"), LocalTaskNode(world)])
```

`WorldEnv` groups adjacent step calls on the same
connection and server worker. Priority and tie order are unchanged: any local
hook, different worker/connection, or value dependency ends the pending batch.
For example, an asynchronous post-step hook needs the tick's actual elapsed
time. A wholly remote world/root in components mode can fit in one batch; mixed
steps may take several RPCs. Reset, reload and render are not batched. Older
peers and local-only environments use the usual per-call path. Set
`remote_batching=False` to keep each remote call separate on a newer peer.

The client's response timeout applies to the wait for each entry, not to the
whole batch. Each result is a separate frame with the usual frame limit and
send timeout. Calls run in order without another request on that worker
interleaving. Use the opt-out if another client needs to interleave work on that
worker (for example, between physics ticks), or if the composition depends on
concurrent changes to spaces or client-side rejection of intermediate values.
On a host error the batch stops; `RemoteError.batch_index` and
`RemoteError.batch_results` give the failing entry and its completed prefix.
On a timeout, interrupt or reply-decoding error, the client drops the batch's
late replies and asks the server to skip entries after the one it was waiting
for. The connection, unrelated calls and subscriptions stay open. Cancellation
is best effort: the entry the client was waiting for may still run, and later
entries can start before the server receives the cancel. An actual disconnect
still stops the batch between entries. Check the host state before taking another
action; never retry an unacknowledged mutation automatically.

`client.resources` lists every hosted resource with its descriptor (kind, callable
methods, and links to its world, root node and children when those are hosted too;
a node proxy's `world`, `nodes` and `get_node` only see hosted objects). A node whose `world` is `None` runs on its own
worker; it must declare `backend` / `device` for argument conversion.

## Observers

```python
with observer.subscribe("robot") as stream:
    for event in stream:                    # or stream.next(timeout=1.0)
        print(event.kind, event.sequence, event.value)
```

A subscription yields the result of every `reset`, `reload` and `step` of a hosted
env, whichever client called it, as `SubscriptionEvent(kind, sequence, value)`.
Delivery is latest-wins: a slow subscriber skips results (visible as gaps in
`sequence`) and never slows the server or other clients down. Closing the
subscription unsubscribes; a lost connection ends it with `ConnectionError`.

Results the server does not produce itself can be published too: an env driven on the server's side, with remote
viewers attached, calls `server.publish(name, "step", result)` (or `"reset"`) after each step. Register such an
object with `register(name, env, publish_results=False)` when it publishes every event itself, including those of
remote clients' calls, so those are not published twice and all events keep the order the steps happened in (this
is how `unienv_mcp` hosts its instances).

## Frame size limits

`unienv_interface.remote.DEFAULT_MAX_FRAME_SIZE` is 256 MiB. Override the local
limit with `RemoteServer(max_frame_size=...)` or
`RemoteClient.connect(address, max_frame_size=...)`. Once connected,
`client.max_frame_size` is the negotiated ceiling in bytes including headers,
or the local limit if an older server does not advertise its limit.

Size bulk operations against this ceiling, leaving room for frame headers and
other fields. The transport preserves one message per frame and does not
fragment oversized RPC results across frames. Split requests at the application
level when the operation supports it (e.g. render selected environments in
batches). An oversized reply is an error for that call; an oversized event is
skipped for that subscriber.

## Image compression

Over a slow network, a client can ask for lossy compression of camera images:

```python
client = RemoteClient.connect(address, compress={"image": "jpeg:90"})  # quality 1-100
```

The server then JPEG-encodes every uint8 leaf of a `reset` / `step` result (and of
node `get_observation` / `get_context`) whose space has `metadata["kind"] ==
"image"`, laid out `HWC` or `CHW` (`metadata["layout"]`, default `HWC`) with 1 or 3
channels (`metadata["format"]`: `rgb`, `bgr` or `gray`); leading dimensions are
batch dimensions. Everything else (depth maps, float images, RGBA, arrays without
image metadata) and everything the client sends stays raw. Each client chooses for
itself; the default is raw. Encoding uses OpenCV when installed, otherwise Pillow.

An 84x84 RGB image shrinks about 11x and costs ~20 µs to encode plus ~20 µs to
decode, so it pays off once the link is slower than a few hundred Mbit/s; on
loopback raw is faster. Other codecs can be added with
`unienv_interface.remote.wire.register_codec` (on both sides).

### Lossless compression

Install `unienv[lossless]` on both peers to enable adaptive lossless Zstandard for
large binary array attachments in either direction. A client offers it by
default on non-loopback TCP and WebSocket connections. Loopback, Unix sockets,
and in-process connections skip it by default.

- `lossless="auto"` explicitly enables adaptive mode, including on loopback or
  Unix sockets. The connection starts raw. Each peer estimates the speed at
  which it receives large frames and reports sustained slow delivery to the
  sender. Three consecutive samples at or below 52 MB/s turn compression on;
  two at or above 90 MB/s turn it off. Samples use transmitted bytes, not the
  original array size. Tiny frames cannot classify the link, but keep an
  active estimate fresh without sending full raw probes. Feedback expires
  after two seconds without updates. A sender keeps an attachment raw if its
  estimated transfer savings do not cover the codec cost, and backs off for
  incompressible data. This is a heuristic, not a guarantee on noisy links.
- `lossless="always"` (also `True`) always attempts compression on eligible
  attachments, without link estimation or incompressibility backoff. Use it to opt in on a known slow link
  or when traffic is too sparse to estimate speed. `lossless=False` disables it;
  `RemoteServer(lossless=False)` declines it for every client.

Attachments below 256 KiB stay raw in either mode; larger ones use Zstandard
fast mode with byte-shuffling for floats (including depth), but stay raw if the
codec saves less than 12.5%. The raw attachment size determines eligibility:
a large blank frame can still compress to a few hundred bytes. Frames below
128 KiB on the wire do not provide reliable speed samples. Negotiation is
separate from the opt-in JPEG
`compress` option. Peers without the matching hello feature or the extra use
uncompressed frames. Decoded lossless frames must also fit the negotiated
frame limit. The compressed attachments in one frame can expand in total to
at most 256× their combined wire size (with a 4 MiB allowance for flat images).
Outstanding lossless decodes are limited to twice the negotiated frame size
per connection and four times `DEFAULT_MAX_FRAME_SIZE` across the process.
Use `unienv_interface.remote.set_lossless_decode_budget(max_bytes)` to tune the
process-wide cap for each pool: active decodes and parked requests. The cap
must cover the client's configured receive limit before it offers lossless
compression and the negotiated frame limit before the server accepts it. If
it cannot, UniEnv logs a warning and negotiates an uncompressed connection.
Decode-ready work waits for capacity in FIFO order;
reservations end before the hosted method runs, so the method can make its own
remote calls. Arrays already handed to application code are not counted.

While a compressed request waits for its resource group or decode capacity, the
server keeps it compressed and continues reading control traffic. A parked
request that misses its admission deadline fails with `TimeoutError` without
running the hosted method. The deadline uses the client's call timeout;
`timeout=None` waits indefinitely with peers that support it. For legacy
peers without deadline negotiation the server uses a 30-second default.
The server caps each connection's parked queue at 64 requests and four times
its negotiated frame limit, counting compressed wire bytes and the parsed
JSON object sizes. The process-wide parked pool counts those same bytes
across servers and connections. A full queue rejects further compressed
requests with a remote error; it does not close the connection.

`unienv[fast-json]` optionally speeds up compatible JSON envelopes. UniEnv falls
back to the standard library to preserve v2 bytes and strict parsing.

## Ordered sensor stream codecs (opt-in)

Use `stream_codecs` for `RemoteEnv.step()`, `reset()`, and `reload()` replies.
The mapping selects leaves by their space's `metadata["kind"]`, like JPEG:

```python
from unienv_interface.remote import RemoteClient

with RemoteClient.connect(
    address,
    compress={"image": "jpeg:90"},  # fallback and latest-wins subscriptions
    stream_codecs={
        "image": {"codec": "rgb-delta", "key_interval": 60},
        "depth": "depth-xor",
    },
) as client:
    env = client.env("camera")
    context, observation, info = env.reset()
```

| Codec | Leaf | Precision and requirements |
| --- | --- | --- |
| `rgb-delta` | `image` (`uint8`) | Bit-exact modulo-256 differences + Zstandard. |
| `depth-xor` | `depth` (`float32`) | Bit-exact float-bit XOR + byte-shuffled Zstandard, including endianness and NaN payloads. |
| `depth-mm` | `depth` (`float32`, metres) | Stateless Zstandard on absolute `uint16` distances; lossy. |
| `depth-mm-delta` | `depth` (`float32`, metres) | Same quantisation, then modulo-65536 differences + Zstandard; error does not accumulate. |
| `h264` | `image` (three-channel `uint8` RGB/BGR, HWC or CHW) | Lossy low-latency I/P frames using PyAV 19 (`unienv[stream-video]` on Python 3.12+). |

The Zstandard codecs use `unienv[lossless]` on both peers. Lossless predictors
skip full-frame compression for deltas much smaller than the last measured
key size. Otherwise they compare both and use the smaller payload. For depth quantisation, set `scale` to metres per
code (default `0.001`). Rounding introduces at most **half a code** (0.5 mm at
the default), plus the rounding needed to represent the result as float32.
Codes 0–65534 cover 0–65.534 m at the default, and code 65535 means positive
infinity. A leaf containing a NaN, negative depth or out-of-range finite value
falls back to ordinary encoding rather than clipping or changing the invalid
mask. Segmentation stays stateless.

Set `{"codec": "h264", "encoder": "auto", "qp": 20}` for NVENC with libx264
fallback, or `encoder="cpu"` to use libx264 without probing the GPU. An ordered
reply uses one mosaic per video leaf, not one encoder per environment. A
masked reset returns only the selected rows but uses the same full-batch
canvas, so switching back does not reopen the encoder. Reset-context video
uses libx264 even in `auto` mode: it keeps a CPU encoder between resets, emits
only keys, and leaves NVENC slots available for step observations. The encoder
replicates tile edges into padding to avoid chroma bleed, and the decoder crops
each tile. Canvases are at least 160×128. All H.264 encoders tag BT.601 limited
range. With PyAV CUDA support and PyTorch, CUDA
DLPack tensors can stay on the source device for NV12 conversion and NVENC;
otherwise input is converted on the host. A CPU decoder reconstructs the
mosaic and the normal backend conversion still applies. H.264 uses chroma
subsampling, so even a low QP is not bit-exact.

To select cameras, use an options mapping (not the string shorthand) and
include a `sources` list for each kind to restrict:

```python
with RemoteClient.connect(
    address,
    stream_codecs={
        "image": {"codec": "rgb-delta", "sources": ["wrist"]},
        "depth": {"codec": "depth-xor", "sources": ["wide"]},
    },
) as client:
    context, observation, info = client.env("camera").reset()
```

Each entry matches the leaf's own `metadata["source"]` exactly and
case-sensitively. A leaf without `source` never matches. Each kind selects at
most one codec, so cameras of the same kind share the selected codec options.
When all spaces are known, hello rejects any unmatched name of that kind,
including a partial match such as `["wrist", "wirst"]`. The error lists the
available sources. If any spaces are deferred, the client checks the spaces it
receives at hello, when opening a factory, and when spaces are updated (for
example at the first reset). It warns once per env and kind if the env has
leaves of that kind but none match, or if it has a match and part of the offer
is still unmatched across all known envs. An env with no leaves of that kind
does not warn. `client.negotiated_stream_codecs` reports only the scoped names
matched by known spaces, omitting a scoped kind until at least one name matches.
Unselected leaves can still use the usual JPEG `compress` option or stateless
lossless compression. Older servers that only know kind-wide selection
decline the **whole** ordered stream offer, including any unscoped kinds in
that offer, and fall back to stateless encoding.

The `stream_codecs` hello feature is separate from `compress`: old peers and
peers missing an optional dependency use the established raw, JPEG or lossless
frame path. No temporal encoding applies to actions, component proxies,
`render()`, or latest-wins subscriptions. Ordered calls and their decodes are
serialised **per hosted env** on a connection. Other resources can run in
parallel. References are kept on both peers for each resource, leaf and
active row. Leaves with unsupported shapes, inputs, or more than 512 rows
fall back to stateless encoding with a warning.

`RemoteServer(stream_codecs=False)` declines all ordered codecs; pass a set
of codec names to allow only those codecs. `max_nvenc_sessions` caps live
hardware encoders across all connections to that server (default 2, 0 for
CPU-only). The audited driver used about 556 MiB per session, even for small
frames, and creating a session adds first-frame latency. At the cap, H.264
falls back to libx264 and logs a warning per affected resource and leaf on that
connection. Check `client.negotiated_stream_codecs` for the accepted
options. To extend the protocol, register a `StreamCodec` under the same
unique name on both peers before connecting. The name identifies its wire
format; duplicate registrations are rejected.

Keys are sent on start, reset/reload, row membership or shape change, reconnect,
resync, and every `key_interval` frames (default 60). Each stream leaf carries
its sequence and key status. A missing reference raises `StreamSyncError`
instead of returning a corrupt observation; the next call asks for a key.
A timeout, cancelled batch or error drops the affected references. Resync
never retries a mutating call: whether to step again or reset is the caller's
choice. On a slow link, budget separately for larger reset/key frames.

### Choosing a codec by link and sensor

These are modeled p50 milliseconds for one leaf per `RemoteEnv` step, from
loopback TCP RPC measurements plus the actual reply bytes at the indicated
link rate. They cover 300-frame MuJoCo FR3 static/wrist traces, one 640×480
camera or sixteen 128×128 cameras. The ranges are across those four cases;
real links add RTT, jitter, and contention. The replay driver is
[`benchmarks/remote_stream_codecs.py`](https://github.com/UniEnvOrg/UniEnv/blob/main/benchmarks/remote_stream_codecs.py).

| Sensor and codec | KiB/reply (mean range) | 1 GbE p50 ms | 100 Mbit/s p50 ms | 20 Mbit/s Wi-Fi p50 ms |
| --- | ---: | ---: | ---: | ---: |
| RGB, stateless zstd | 22.6–50.7 | 1.4–4.0 | 3.2–7.5 | 11.3–23.9 |
| RGB, `rgb-delta` | 10.8–33.9 | 3.2–7.1 | 5.0–7.9 | 11.6–18.3 |
| RGB, JPEG 90 | 12.3–39.4 | 2.9–8.5 | 4.2–10.6 | 10.1–21.1 |
| RGB, H.264 NVENC (host input) | 1.3–3.5 | 6.2–6.5 | 6.3–6.7 | 6.8–7.8 |
| RGB, H.264 libx264 | 1.7–4.4 | 2.8–6.0 | 3.1–6.2 | 3.9–7.1 |
| RGB, H.264 NVENC (CUDA RGB input) | 1.3–3.5 | 2.2–5.7 | 2.3–5.9 | 2.7–7.0 |
| Depth, stateless zstd | 57.3–569.7 | 3.6–17.5 | 8.1–58.8 | 27.6–245.2 |
| Depth, `depth-xor` | 30.3–460.8 | 6.3–25.4 | 8.5–56.5 | 18.5–203.9 |
| Depth, `depth-mm` | 15.8–61.6 | 12.4–17.5 | 13.5–21.7 | 18.7–40.8 |
| Depth, `depth-mm-delta` | 7.3–33.5 | 9.5–13.6 | 12.1–15.1 | 16.2–25.9 |
| Segmentation, stateless zstd | 3.5–8.5 | 1.0–2.5 | 1.6–2.9 | 3.7–4.9 |

- **1 GbE:** Start stateless (raw or zstd) for exact results. Use JPEG when
  stateless lossy RGB fits your workload. Temporal exact RGB did not win here.
- **100 Mbit/s:** Try H.264 if RGB can be lossy. For depth, benchmark both
  exact modes against your camera motion; choose the stateless millimetre
  option if the error is acceptable and independent frames matter.
- **Wi-Fi:** H.264 helps bandwidth-heavy RGB. Exact temporal RGB and static
  depth can pay off; moving exact depth may still dominate the control period.
  For example, single static depth went from 75.1 ms (zstd) to 18.5 ms
  (XOR) or 16.2 ms (millimetre delta). Keep segmentation frame-local.

## Performance

Arrays travel as raw attachments next to a small JSON header, with no pickling and
no copies on the sending side; stream sockets send each frame with one `sendmsg`.
In a two-process loopback benchmark, a tiny state-only step took 165 µs over TCP
and 153 µs over Unix sockets with warm CPUs (392 / 335 µs at default idle clocks).
A 480×640 RGB step took 382–462 µs with warm CPUs and a step returning 64
84×84 RGB images took 533–672 µs. WebSocket added about 135–360 µs to the tiny
TCP call, depending on CPU clocks. These are local measurements, not latency
estimates for a network link. Run
`python benchmarks/envs/bench_remote.py` to measure your setup.

## Runnable examples

```bash
python examples/remote/environment.py
python examples/remote/components.py
```

See the [protocol reference](../reference/remote-protocol.md) for the wire format.
