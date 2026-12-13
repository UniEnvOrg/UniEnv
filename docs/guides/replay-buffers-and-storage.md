# Replay Buffers And Storage

`unienv_data` brings the same typed-space approach to stored data.

## `BatchBase`

`BatchBase` is the common interface for dataset-like collections of structured samples.

It gives you a uniform API for:

- indexed reads
- structured or flattened access
- metadata-aware retrieval
- column views and sliced views
- extension from other batches

Because a batch knows the `Space` of one sample, UniEnv can keep structured data and flattened tensor views in sync.

## `ReplayBuffer`

`ReplayBuffer` is the main mutable buffer abstraction.

Key properties:

- ring-buffer overwrite semantics
- persistence metadata
- pluggable backing storage
- optional multiprocessing-safe counters and locking
- step-wise `append(value)` with implicit segment starts
- `mark_segment_end()` to finalize the current segment
- `get_segments()` for ReplayBuffer-owned segment metadata, with a legacy fallback for old metadata

Typical creation pattern:

```python
import numpy as np

from unienv_interface.backends.numpy import NumpyComputeBackend
from unienv_interface.space.spaces import BoxSpace, DictSpace
from unienv_data.replay_buffer import ReplayBuffer
from unienv_data.storages.parquet import ParquetStorage

space = DictSpace(
    NumpyComputeBackend,
    {
        "obs": BoxSpace(NumpyComputeBackend, 0.0, 1.0, np.float32, shape=(4,)),
        "action": BoxSpace(NumpyComputeBackend, -1.0, 1.0, np.float32, shape=(2,)),
    },
)

buffer = ReplayBuffer.create(
    ParquetStorage,
    space,
    cache_path="cache/replay",
    capacity=100_000,
)
```

Load a persisted buffer with:

```python
restored = ReplayBuffer.load_from(
    "cache/replay",
    backend=NumpyComputeBackend,
)
```

Use `append(value)` for one unbatched step/sample at a time. The first append after creation, `clear()`, or the previous `mark_segment_end()` opens a segment implicitly.

```python
import torch

from unienv_interface.backends.pytorch import PyTorchComputeBackend
from unienv_interface.space.spaces import BoxSpace
from unienv_data.replay_buffer import ReplayBuffer
from unienv_data.storages.pytorch import PytorchTensorStorage

space = BoxSpace(PyTorchComputeBackend, -10, 10, torch.int64, shape=(2,))
buffer = ReplayBuffer.create(
    PytorchTensorStorage,
    space,
    capacity=4,
    is_memmap=False,
)

buffer.append(torch.tensor([1, 2], dtype=torch.int64))
buffer.append(torch.tensor([3, 4], dtype=torch.int64))
buffer.mark_segment_end()

assert buffer.get_segments() == [(0, 2)]
```

For segment-aware storages, `ReplayBuffer.get_segments()` returns logical chronological half-open ranges derived from ReplayBuffer-owned physical metadata. `segments_known` is the flag that says whether ReplayBuffer is tracking segment boundaries itself; `physical_segments` stores those boundaries as inclusive physical index ranges. With fixed capacity, round-robin overwrite is supported and the ranges stay in logical buffer order.

> Visibility note: the base storage append path writes through the active index and may make values visible immediately, but some implementations (notably `VideoStorage`) buffer data until `mark_segment_end()`.

### Episode Records

A buffer created with an `episode_space` stores one record per segment (episode): task, language instruction, success, return, goal, seed and so on, kept once in a second storage instead of repeated on every step. Every segment needs exactly one record, passed with its first step or when it closes:

```python
import numpy as np

from unienv_interface.backends.numpy import NumpyComputeBackend as B
from unienv_interface.space.spaces import BoxSpace, DictSpace, TextSpace
from unienv_data.replay_buffer import ReplayBuffer
from unienv_data.samplers import StepSampler
from unienv_data.storages.hdf5 import HDF5Storage

steps = DictSpace(B, {"obs": BoxSpace(B, -1.0, 1.0, np.float32, shape=(4,)), "action": BoxSpace(B, -1.0, 1.0, np.float32, shape=(2,))})
episode = DictSpace(B, {"instruction": TextSpace(B, max_length=128), "success": BoxSpace(B, 0, 1, np.int64, shape=())})

buffer = ReplayBuffer.create(
    HDF5Storage, steps, cache_path="cache/episodes_demo", capacity=10_000,
    episode_space=episode, episode_storage_cls=HDF5Storage,
)

def step(i):
    return {"obs": np.full(4, i / 10, np.float32), "action": np.zeros(2, np.float32)}

for t in range(3):                      # an episode built step by step
    buffer.append(step(t))
buffer.mark_segment_end(episode_data={"instruction": "open the drawer", "success": 1})

buffer.append(step(0), episode_data={"instruction": "wipe the table", "success": 0})   # record known up front
buffer.append(step(1))
assert buffer.get_episode_data(buffer.get_episode_ids(4))["instruction"] == "wipe the table"   # already readable
buffer.mark_segment_end()               # no second record

batch = {"obs": np.zeros((5, 4), np.float32), "action": np.zeros((5, 2), np.float32)}
buffer.extend(batch, episode_data={"instruction": "close the drawer", "success": 0})   # one call, one episode

assert buffer.get_episode_segments() == [(0, 3, 0), (3, 5, 1), (5, 10, 2)]   # (start, end, episode_id)
assert buffer.get_episode_ids(6) == 2
assert buffer.get_episode_data(2)["instruction"] == "close the drawer"

# Steps carry their episode only on request, through a view (e.g. for a sampler)
sampler = StepSampler(buffer.with_episode_data(), batch_size=4, seed=0)
batch, metadata = sampler.sample_with_metadata()
metadata["episode_id"], metadata["episode"]["instruction"], metadata["episode"]["success"]
```

- A segment built with `append` takes its record either with its first step (`append(value, episode_data=...)`; the record is readable at once, and the segment then closes with a bare `mark_segment_end()`) or when it closes (`mark_segment_end(episode_data=...)`), never both. `extend(value, episode_data=...)` (one call is one segment) and `commit_segment(writer, episode_data=...)` (segment writers, e.g. one per environment) take it with the data. A missing or second record raises `ValueError`, and nothing is written.
- `get_episode_ids(idx)` maps steps to episode ids (`-1` for steps of an open segment whose record comes at its end); `get_episode_data(ids)` returns the records; `get_episode_segments()` lists `(start, end, episode_id)`. Ids increase in the order records are written and are never reused (not even after `clear()`).
- A record is available for as long as any step of its episode is in the buffer; with a fixed capacity, overwriting the last step of an episode makes its record unavailable. `episode_capacity` (default: the buffer's `capacity`, which always suffices) bounds the stored records.
- Reading the buffer itself is unchanged. `with_episode_data()` is a read-only view whose samples' metadata holds `episode_id` and `episode` (the record, converted to the buffer's backend and device); reading a step of an open segment without its record yet raises `ValueError`. Samplers and stacked batches built on the view carry episodes too.
- `dumps()` / `load_from()` keep the records (under `episodes/`) and the step-to-episode mapping (`episode_ids-<uuid>.npy`, named in `metadata.json`); a reloaded writable buffer continues the ids. The records can use another storage, and another backend, than the steps (e.g. HDF5 records with text for a PyTorch buffer).
- `ReplayBufferCollectionWrapper` writes the records itself: by default from the episode's context, return, length, `terminated` / `truncated`, `info["success"]` and env slot (the keys of a `DictSpace` episode space), or the context alone for any other space (`episode_space=env.context_space`); `episode_builder(summary)` builds custom ones from an `EpisodeSummary`. For plain buffers, `episode_data_at="start"` writes each record with the episode's first step, so the wrapper holds no context while the episode runs (only `context` / `env_index` are known then); `"end"` writes it when the episode ends or is cut by a reset or a buffer swap (`truncated`); the default `"auto"` picks start whenever the default record needs nothing more.
- Like other maintained segment metadata, episode records are not supported with `multiprocessing=True` on a writable buffer (read-only loads are fine).

## Recording Vector Environments

Use one `BatchedReplayBuffer` when a step produces rows for multiple environment slots. It is an append-only writer. `ReplayBuffer.load_from` opens its last dump as an ordinary read-only `ReplayBuffer`, with each ended episode contiguous. You don't have to split the batch into separate datasets or reorder it after recording.

```python
import numpy as np

from unienv_data.replay_buffer import BatchedReplayBuffer, ReplayBuffer
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_interface.backends.numpy import NumpyComputeBackend as NP
from unienv_interface.space import BoxSpace

step_space = BoxSpace(NP, 0, 100, np.int64, shape=())  # one slot, not the batch
writer = BatchedReplayBuffer.create(
    HDF5Storage, step_space, lanes=2, cache_path="cache/vector",
    episode_space=step_space, episode_storage_cls=HDF5Storage,
)
writer.append(np.array([10, 20], np.int64))
writer.append(np.array([11, 0], np.int64), active=[True, False])
assert writer.end_episodes([0], np.array([21], np.int64)) == [0]
writer.dumps()  # readers see only lane 0's episode; lane 1 stays open
writer.append(np.array([12, 22], np.int64))
writer.end_episodes([1], np.array([42], np.int64))
writer.discard_episodes([0])  # drop the unfinished episode containing 12
writer.dumps()
writer.close()

rb = ReplayBuffer.load_from("cache/vector", backend=NP)
assert rb[:].tolist() == [10, 11, 20, 22]
assert rb.get_episode_segments() == [(0, 2, 0), (2, 4, 1)]
assert int(rb.get_episode_data(1)) == 42
rb.close()
```

- `append(rows, active=None)` writes one vector step. The leading dimension of each leaf is `lanes`; shapes and dtypes must match the step space. The optional boolean mask has shape `(lanes,)`. A lane opens on its first active step. Inactive steps leave zero-filled holes (empty strings for text) without ending that lane's episode.
- `end_episodes(lanes, records)` takes distinct open lanes and one batch of records in the same order. The returned episode IDs follow that order, not start time. To record segments without episode data, omit both `episode_space` and `episode_storage_cls` and call `end_episodes(lanes)` without records. `discard_episodes(lanes)` drops unfinished episodes; it doesn't compact the stored rows.
- Call `dumps()` to publish at the writer's cache path. It never ends open episodes: they become visible only after `end_episodes` and another dump. Check `writer.open_lanes` and end or discard them before `close()`. Closing does **not** dump.
- A loaded batched dataset cannot be modified or dumped again. Copy the dataset directory, or call `writer.dumps(path)` on the writer to copy it when the storages support that. As with plain replay, `NPZStorage`, `ImageStorage` and `EpisodeStorageBase` (including `VideoStorage`) only support dumping to their own paths, including when used as children of `DictStorage`.
- Use an unbounded, single-writer storage. Fixed-capacity `PytorchTensorStorage` doesn't support the required `extend_length`. To collect PyTorch rows into a NumPy-backed storage, use `ToBackendOrDeviceStorage` around that storage.

### Collection Wrapper Migration

For `env.batch_size` of `None` or `1`, use `ReplayBufferCollectionWrapper(env, plain_buffer)`. The wrapper appends one unbatched step, and a reset closes its open segment. For `B = env.batch_size >= 2`, pass **one** `BatchedReplayBuffer` with `lanes=B`:

```python
from unienv_data.replay_buffer import BatchedReplayBuffer, ReplayBufferCollectionWrapper
from unienv_data.storages.hdf5 import HDF5Storage

# transition_space describes one slot, e.g. a DictSpace with obs, action and reward.
writer = BatchedReplayBuffer.create(
    HDF5Storage, transition_space, lanes=env.batch_size, cache_path="cache/run",
)
wrapped = ReplayBufferCollectionWrapper(
    env, writer, dump_on_episode_end=True, dump_path=writer.cache_path,
)
```

Remove `replay_mode` from the constructor and `set_replay_buffers`; replace `.shared()` and `.per_env()` with the constructor. Neither a flat interleaved plain buffer nor a list of buffers is supported for `B >= 2`.

The wrapper appends once per vector step. `env_index` is available as a batched field. Each done slot ends separately; if there's an episode space, `episode_builder` receives an `EpisodeSummary` for that slot with `env_index` set to its lane. `episode_data_at="auto"` means `"end"` for vector writers; `"start"` raises. Full or masked resets truncate only the open episodes being reset. `set_replay_buffers(new_writer, finalize_old_segments=True)` also truncates the old writer's open episodes; by default a vector swap discards them. With `dump_path` set, `dump_on_episode_end` dumps once for a step with any done slot and `dump_on_reset_boundary` once per reset boundary, not once per slot.

### Layout And Recovery

Physical step `t` occupies `lanes` consecutive rows starting at `t * lanes`. The parent `metadata.json` lists ended episodes in ID order under `episodes_index`, with a lane and `[first_step, length]` runs for each episode. A gap in activity starts another run. `MappedStorage` uses memory proportional to the number of runs and gathers physical rows in sorted order, restoring requested order and duplicates for the caller. Indexing, `get_column`, samplers and `get_segments()` use logical episode order. When episode records are enabled, the flat reader also builds a dense step-to-episode ID array (8 bytes per logical row).

For both plain and batched replay, `dumps` writes storage and episode records before replacing the parent `metadata.json` atomically. The parent determines which records are published; a later, unpublished append-only tail is ignored. If a fixed-capacity ring's records have already been overwritten, an interrupted dump can leave inconsistent records and loading can fail. This is not a transaction over the data files: there is no `fsync`, and later writes can still damage earlier rows.

### Lane-Aware Storage

The `SpaceStorage` default `append_lanes(step, rows, active)` extends by `len(active)` and writes one slice. `end_lane_segments(lanes)` and `discard_lane_segments(lanes)` do nothing for ordinary row storage. `DictStorage`, `FlattenedStorage`, `TransformedStorage` and `ToBackendOrDeviceStorage` forward these operations, so a camera can use video alongside HDF5 numbers. A storage that depends on row order must set `row_order_sensitive = True`, accept `lanes` on create/load and implement all three operations; otherwise the batched writer rejects it.

`VideoStorage` encodes each active lane separately. A gap starts a new clip on the next active step. Ended clips use `{lane}_{first_step}_{last_step}.{ext}` names and an `episode_index.json` file; inactive rows have no video frame. Compressed output for unfinished episodes stays in memory. `max_open_bytes` (default 1 GiB across lanes) limits this output: when exceeded, the largest buffered clip spills to a temporary file. Encoders don't each hold a file descriptor open. Encoder CPU and working memory still scale with the number of active lanes and are **not** covered by `max_open_bytes`.

## Storage Backends

UniEnv includes multiple storage implementations, each useful for a different tradeoff.

- `ParquetStorage`: columnar storage for NumPy-friendly structured data
- `HDF5Storage`: HDF5-backed persistence
- `FlattenedStorage`: storage built around flattened samples, often paired with another inner storage
- `PytorchTensorStorage`: tensor or memmap-backed PyTorch storage
- `NPZStorage`: `.npz`-based storage, compressed by default. Set
  `compressed=False` to trade larger files for less CPU spent compressing writes.
- `ImageStorage` and `VideoStorage`: media-oriented storage
- `DictStorage`: structured composition over multiple sub-storages

The storage layer is intentionally separate from the replay-buffer semantics, so you can swap persistence formats without changing higher-level code.

With a plain buffer, `VideoStorage` streams frames into a temporary file for the active segment and only registers the final file on `mark_segment_end()`. Do not read from the active segment before finalizing it.

```python
from unienv_data.replay_buffer import ReplayBuffer
from unienv_data.storages.video_storage import VideoStorage

rb = ReplayBuffer.create(
    VideoStorage,
    space,  # e.g. BoxSpace(..., shape=(H, W, 3))
    cache_path="cache/video",
    capacity=None,
    codec="libx264rgb",          # RGB video
    file_pixel_format="rgb24",
    buffer_pixel_format="rgb24",
    file_ext="mkv",
)

for frame in frames:
    rb.append(frame)
rb.mark_segment_end()

print(rb.storage.get_segments())  # backend-specific physical file ranges
print(rb.get_segments())          # logical half-open ranges, e.g. [(0, 3)]
```

For depth or other single-channel videos, prefer `ffv1` with a 2D `(H, W)` space and a grayscale pixel format such as `gray16le`. For RGB video, use an RGB-capable codec such as `libx264rgb` (or `h264`/`libx264` with a matching YUV pixel format like `yuv420p`). Set pixel formats explicitly; there is no automatic RGB fallback.

### Routing Leaves By Metadata

When the observation space describes its leaves with [space metadata](../concepts/spaces-and-backends.md#space-metadata), `dict_storage_kwargs_from_space` builds the `DictStorage` layout for you: every `kind == "image"` `(H, W, 3)` uint8 leaf goes to an `ImageStorage` (JPEG files by default) and all other leaves to one `HDF5Storage`.

```python
from unienv_data.storages import DictStorage, dict_storage_kwargs_from_space

rb = ReplayBuffer.create(
    DictStorage,
    obs_space,
    cache_path="cache/rb",
    capacity=None,
    **dict_storage_kwargs_from_space(
        obs_space,
        kind_kwargs={"image": {"format": "PNG"}},     # lossless image files
        key_storage_cls={"cameras/debug": None},      # keep this camera in the default storage
    ),
)
```

Storages per kind (`kind_storage_cls`, e.g. `{"image": VideoStorage}`, which then also receives the leaf's declared `fps`), per key (`key_storage_cls`) and the default storage (`default_storage_cls`) are all configurable, as are their keyword arguments. Channel-first or non-uint8 images stay in the default storage. `create_dict_storage_from_space` creates the `DictStorage` directly.

Storages keep the metadata of the space they are given, and `ReplayBuffer.dumps` / `load_from` persist it with the rest of the space. When `HDF5Storage.create` writes a file, it also stores nonempty space metadata in the `unienv_space_metadata` attribute of the corresponding groups and datasets, encoded as JSON with key types preserved. The raw HDF5 loader restores these annotations when present and still reads older files without them.

## Publishing Already-Written Storage

If a recorder writes directly to a `SpaceStorage` in blocks, it can publish those rows without reading them back or appending them again:

```python
# storage already contains count rows starting at index zero.
rb = ReplayBuffer.from_written_storage(storage, count, cache_path=staging_directory)
rb.dumps(staging_directory)
```

If the storage tracks its own segments (for example, `VideoStorage`), they must cover exactly the adopted rows and are used by default. Otherwise, the default is one closed segment for all rows (none for an empty storage). To specify boundaries, pass `segment_lengths=[...]` in order; they must match the storage’s own segments, if present. Adopt each storage into only one buffer. To attach episode records, pass `episodes=records`, where `records` is a separate replay buffer with one row per segment in the same order. The step-to-episode IDs are assigned for you. `dumps()` uses the ordinary replay format; e.g. an HDF5 file already staged as `storage.hdf5` is flushed in place.

## Trajectories And Samplers

Beyond single-transition replay:

- `StepSampler` samples fixed-size batches from stored data
- `MultiprocessingSampler` supports higher-throughput sampling workflows

Use these when the consumer of data is a learner or evaluation process rather than interactive environment code. Episode-level grouping now comes from `ReplayBuffer` segment APIs.

## Practical Advice

Use `ReplayBuffer` when you need mutation and online accumulation.

Use read-only `BatchBase` wrappers and integrations when the data already exists elsewhere.

Pick the storage backend based on the data you need to persist:

- mostly numeric tabular data: `ParquetStorage`
- existing HDF5 workflows: `HDF5Storage`
- PyTorch-heavy pipelines or memmap tensors: `PytorchTensorStorage`
- image or video artifacts: `ImageStorage` and `VideoStorage`

### HDF5 Write Performance

- `HDF5Storage.create(..., text="vlen")` stores `TextSpace` leaves as variable-length UTF-8 instead of reserving four bytes per allowed character per row. Fixed width remains the default. You can pass `text="vlen"` through `BatchedReplayBuffer.create` for short strings with a large maximum length.
- With a batched writer, the default chunks span at least `lanes` rows to accommodate one whole vector step. If most reads are single episodes, try `chunks=1` to avoid decoding other lanes' rows. Expect more metadata, larger files and slower random sampling.
- With a plain buffer, set `capacity` when you know the maximum number of rows: fixed-capacity storage avoids extending every dataset on every write. Unbounded datasets still grow to the exact logical length, with no reserved rows visible to other readers.
- Use contiguous arrays and match the chunk’s row count to your usual `extend` batch (e.g. `chunks=(16,)` for 16 rows, or a per-leaf mapping). New compressed files target about 16 KiB per chunk per leaf, rounding down to a whole number of rows (at least one). This puts even mid-size rows over 8 KiB in their own chunks. Per-step recorders that flush after each step can explicitly use `chunks=(1,)` to avoid recompressing other rows. Smaller chunks reduce recompression on partial writes, but add metadata and can slow contiguous reads and `dumps()` to a new path. `chunks=True` retains the approximately 64 KiB whole-row layout. Existing files keep the chunks they were created with.
- Compression is a size/speed trade-off. On a synthetic row with two RGB cameras and float32 depth (about 3 MB total), LZF took about 31 ms per row versus a few ms uncompressed. The default compression selection is unchanged.
- For faster lossless image compression, install `unienv[hdf5-fast]` and pass `compression="blosc2-lz4"`. This uses Blosc2 with LZ4; `compression_level` selects a level from 0 to 9 (default 1), with bit shuffle on numeric leaves. Blosc2/LZ4 still uses more CPU than uncompressed storage. Prefer no compression or larger chunks for small vector leaves: filter overhead can make small-chunk reads and writes slower and files larger. More chunks also increase the work to copy a file in `dumps()`. The same setting can be applied to individual leaves, e.g. `compression={"camera": "blosc2-lz4"}`. Every reader of those files needs Blosc2 support. This UniEnv version loads the optional plugin automatically. With older UniEnv versions or raw h5py, install and `import hdf5plugin` before reading the data.
