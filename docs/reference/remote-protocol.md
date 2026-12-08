# UniEnv remote protocol (version 2)

The wire contract of `unienv_interface.remote`, for writing clients or servers in
other languages. The Python implementation is in `wire.py` (frames and values),
`protocol.py` (message layout and the method allowlist) and `server.py`.

## Frames

A transport carries ordered, reliable frames. TCP and Unix sockets send frames
back to back; WebSocket sends one frame per binary message.

```
u32 buffer count N | u32 JSON length L | N x u64 buffer length | L bytes UTF-8 JSON | N buffers
```

All integers are little-endian. The JSON is strict (no `NaN` / `Infinity`
literals). Receivers reject frames over their size limit (256 MiB by default),
with more than 65536 buffers, with lengths that do not add up, or whose buffers
are not each referenced exactly once.

## Values

`null`, booleans, integers, strings, lists and objects with string keys are plain
JSON. Other values are objects with the reserved key `"__t"`:

| `__t` | Fields | Value |
| --- | --- | --- |
| `tuple` | `v`: list | tuple |
| `dict` | `v`: list of `[key, value]` | dict with non-string keys, or with a `"__t"` key |
| `float` | `v`: `"nan"`, `"inf"`, `"-inf"` | non-finite float |
| `bytes` | `b`: buffer index | bytes |
| `nd` | `d`: dtype, `s`: shape, `b`: buffer index | array, C order |
| `nd` | `d`, `s`, `c`: codec, `o`: codec options, `b`: list of buffer indices | compressed array (see below) |
| `space` | `v`: `space_to_json` document | UniEnv space |
| `graph` | `v`: `n_nodes`, `n_edges`, `nodes_features`, `edges_features`, `edges` | `GraphInstance` |

Dtypes are NumPy type strings with an optional byte-order prefix: `b1`, `i1`-`i8`,
`u1`-`u8`, `f2`, `f4`, `f8`, `c8`, `c16` (e.g. `<f4`, `|u1`). A shape is a list of
at most 32 non-negative integers; `product(shape) * itemsize` must equal the buffer
length. Scalars of a dtype are 0-d arrays. Nesting is limited to 64 levels. Other
values (objects, strings arrays, structured dtypes, ...) cannot be sent.

In a `space_to_json` document, space metadata remains a `metadata` object if
all keys are strings. If any key is an integer, the space instead has a
`metadata_entries` list of `[key, value]` pairs. Nested maps in that list are
`{"entries": [...]}` objects; lists remain lists. Keys must be strings or
integers (not booleans). Older peers ignore the optional `metadata_entries`
field and can still use the space without those annotations.

## Messages

| Message | Layout |
| --- | --- |
| Request | `[id, target, method, args, kwargs]` |
| Success | `[id, 0, value]` or `[id, 0, value, updates]` |
| Error | `[id, 1, [exception type name, message, formatted traceback]]` |
| Event | `[resource name, 2, [kind, sequence, value]]` |

`id` is a client-chosen integer; responses may arrive in any order. `target` is a
resource name, or `""` for the protocol methods below. `args` is a list, `kwargs`
an object. Only the methods in `protocol.METHODS` can be called:

| Kind | Methods |
| --- | --- |
| `env` | `reset`, `reload` (if defined), `step`, `render` |
| `world` | `step`, `reset`, `reload`, `reload_stage2`, `after_reset`, `after_reload` |
| `node` | `reset`, `reload`, `reload_stage2`, `after_reset`, `after_reload`, `pre_environment_step`, `post_environment_step`, `set_next_action`, `get_context`, `get_observation`, `get_reward`, `get_termination`, `get_truncation`, `get_info`, `render` |

Calls on one registered root (and on every hosted object that shares its world)
execute one at a time, in arrival order. A descriptor's `world`, `node` and
`children` links name only objects that are hosted.

## Protocol methods

- `hello(version=2, compress=null, factories=false, max_frame_size=null, features={})` must be the first request.
  `factories=true` lists objects hosted with `register_factory` as `{"kind": null, "factory": true}`
  stubs, opened with `open([name])` and released with `release([name])`; older clients omit it and don't
  see them. `max_frame_size` is the largest frame the client accepts: a reply that would exceed it
  becomes an error for that call, and larger events are skipped for that client (servers use their own
  limit when it is absent). It returns
  `{"version": 2, "resources": {name: descriptor}, "max_frame_size": limit}`, where `limit`
  is the minimum of the server's and the advertised client's ceilings, in bytes including
  frame headers. Older servers omit the optional response field, and older clients can ignore
  it; the framing and protocol version are unchanged. A descriptor has `kind`
  (`env`, `world`, `node`), `methods`, `attributes` (`name`, `batch_size`, timings,
  `render_mode`, `render_fps`, `supported_render_modes`, `has_*` signals,
  `metadata`; only those present), `spaces` (`[version, {observation_space,
  action_space, context_space}]`), node `priorities`, and links: `world` and `node`
  (resource names) and node `children` (`{child name: resource name}`). A client whose backend cannot
  represent a resource's spaces marks it `unavailable` (with the reason) instead of failing the
  handshake; getting its proxy raises `TypeError`.
- `subscribe([env name])` / `unsubscribe([env name])`: start or stop events for
  that env. After every `reset`, `reload` and `step`, whoever called it, the server
  sends `[name, 2, [method, sequence, result]]`. Unsent events are replaced by newer
  ones (latest wins).

`updates` (`{name: [version, spaces]}`) carries spaces that changed since the
client last saw them; the server checks after `reset`, `reload`, `reload_stage2`,
`after_reset` and `after_reload` calls. Clients ignore updates with a version not newer than theirs.

### Optional batch feature (version 1)

A client can offer `features={"batch": [1]}` in the version-2 `hello` kwargs.
A supporting server selects it with `features={"batch": 1}` and includes an
opaque integer `group` in the hosted resource descriptors (and later factory
`open` descriptors). No selection means no batching. Group IDs only identify
shared workers within a server; clients batch only on the same connection.

`[id, "", "batch", [calls], {}]` contains 1–1024 calls of the form
`[target, method, args, kwargs]`. A `World.step` entry may append `true` to
require a non-null elapsed time. All targets must share one group and be
accessible to the connection. Each method must already be advertised on its
target; no protocol methods are allowed inside a batch. The server validates
the calls before executing them in order as one job and stops at the first
error or when it detects a closed connection between entries.

Completed calls stream their normal success frames (`[id, 0, value, ...]`),
in order, with the batch request ID. Each has the ordinary frame budget,
compression, space updates and event behavior. The terminal status is
`[id, 3, null]` on success or `[id, 3, [index, type, message, traceback]]`
on failure. A marked tick returning null ends with
`[id, 3, [index, "missing_elapsed_time"]]`. Indices are zero-based;
validation errors run no prefix, and execution errors can leave a completed
prefix. A client that has received all the entry results need not wait for the
success status. A batch is not a transaction.

A client that stops waiting retires the batch request ID, then sends
`[id, "", "batch_cancel", [batch_request_id, last_index], {}]`, using a separate
request ID for the cancel. The server handles it on the reader thread, returns
`[id, 0, null]`, and skips any unstarted entry whose index is greater than
`last_index`. The entry at `last_index` may still run, even if it is queued. The
cancel is a no-op for an unknown or completed batch on that connection. The
client does not wait for the acknowledgement and discards late batch replies.
Cancellation does not close the connection and cannot stop work that started
before the cancel reached the server. `batch_cancel` requires the batch feature.

## Compression

`hello(compress={"image": "jpeg:90"})` asks the server to JPEG-encode (quality 90)
the uint8 array leaves of results whose space has `metadata["kind"] == "image"`, an
`HWC` or `CHW` `metadata["layout"]` (default `HWC`) and 1 or 3 channels. Such a leaf
is sent as `{"__t": "nd", "d": "|u1", "s": shape, "c": "jpeg", "o": {"quality": 90, "layout": ...,
"format": ...}, "b": [one buffer per image]}` (leading dimensions are batch
dimensions). Clients never compress what they send, and servers reject compressed arrays in requests.

### Ordered sensor stream codecs

A client opts in with `features.stream_codecs = {"version": 1, "leaves": {...}}`
in `hello`. `leaves` maps a sensor kind (`image` or `depth`) to its codec
options (including `codec` and `key_interval`). Version 1 selects by kind only
and rejects a `sources` option. For any offer with `sources`, the client uses
**version 2** for the whole offer; each `sources` value is a nonempty list of
at most 512 distinct, nonempty strings matched exactly and case-sensitively
against that kind's individual observation or context leaf sources. When all
applicable spaces are known, the server rejects hello if any requested name
is unmatched, listing the available sources for its kind. With unknown spaces,
the server leaves validation to the client as descriptors become available.
Kind-only clients continue to use version 1.

A supporting server replies with `features.stream_codecs = {"version": ...,
"leaves": {...}, "max_nvenc_sessions": ...}`. `leaves` is the accepted subset of
options, unchanged from the client's offer. A client uses ordered codecs only
if the version matches and the options agree. A peer that only supports v1
declines the whole v2 offer, including unscoped kinds. The separate `compress`
option still applies to leaves not encoded by a stream codec.

In a negotiated `RemoteEnv` step, reset, or reload reply, an encoded array
uses `{"__t": "nd", "d": dtype, "s": shape, "t": codec, "o": options, "b": [...]}`.
`b` holds attachment indexes; `o` carries the leaf path, reply sequence, key
flags, and participating rows (or null), plus codec-specific options. Deltas
require the immediately preceding matching reference. After a gap or error,
the client can request fresh references with the server-level
`stream_resync` call (args: the target-name list; no kwargs). Events,
requests, and standalone render replies never use ordered codecs.

Arrays and spaces with a dtype the receiving backend lacks are converted to the closest one it has:
lossless widening first (`float16` to `float32` on backends without `float16`), else narrowing the way
JAX without `jax_enable_x64` does (`float64` to `float32`, `int64` to `int32`).
