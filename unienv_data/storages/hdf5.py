from typing import Generic, TypeVar, Generic, Optional, Any, Dict, Tuple, Sequence, Union, List, Iterable, Type, Literal, Mapping, Callable

from unienv_interface.space import Space, BoxSpace, DictSpace, TextSpace, BinarySpace, SpaceMetadata
from unienv_interface.space.space_utils import batch_utils as sbu, flatten_utils as sfu
from unienv_interface.backends import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.backends.numpy import NumpyComputeBackend, NumpyArrayType, NumpyDeviceType, NumpyDtypeType, NumpyRNGType
from unienv_interface.utils.symbol_util import *
from unienv_interface.utils.dict_util import nested_get

from unienv_data.base import SpaceStorage, BatchT
from unienv_data.replay_buffer import ReplayBuffer

import h5py
import numpy as np
import os
import json
import copy
import functools
from threading import RLock

_SPACE_METADATA_ATTR = "unienv_space_metadata"
_BLOSC2_FILTER = 32026  # HDF5 registered Blosc2 filter ID (inspect file before importing the plugin).


@functools.lru_cache(maxsize=1)
def _blosc2_plugin():
    try:
        import hdf5plugin
    except ImportError as exc:
        raise ImportError("Blosc2 HDF5 compression requires hdf5plugin; install 'unienv[hdf5-fast]'") from exc
    if not h5py.h5z.filter_avail(_BLOSC2_FILTER):
        raise ImportError("The HDF5 library could not register Blosc2; install a compatible 'unienv[hdf5-fast]'")
    return hdf5plugin


def _check_hdf5_filters(dataset: h5py.Dataset) -> None:
    plist = dataset.id.get_create_plist()
    try:
        for i in range(plist.get_nfilters()):
            if plist.get_filter(i)[0] == _BLOSC2_FILTER and not h5py.h5z.filter_avail(_BLOSC2_FILTER):
                _blosc2_plugin()
    finally:
        plist.close()


def is_fancy_index(
    index : Any
) -> bool:
    """
    Check if the given index is fancy indexing.
    Args:
        index (Any): Index to check
    Returns:
        bool: True if fancy indexing, False otherwise
    """
    if not isinstance(index, np.ndarray):
        return False
    if index.dtype.kind not in {'i', 'u'} or index.shape == (1,):
        return False
    return True

def fancy_indexing_to_supported_indexing(
    index : np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert fancy indexing to limited fancy indexing that h5py supports.
    Args:
        index (np.ndarray): Fancy indexing array of shape (N,)
    Returns:
        np.ndarray: Limited fancy indexing array of shape (M,)
        np.ndarray: Indices to reconstruct the resulting data to original order from the fetched data, shape (N,)
    """
    unique_indices, unique_reverse_index = np.unique(index, return_inverse=True)
    unique_indices_sorted_ids = np.argsort(unique_indices)
    # Construct reverse mapping from index `unique_indices[unique_indices_sorted_ids]` to original index
    # Create inverse mapping: for each original unique index position, find its new sorted position
    inverse_mapping = np.empty_like(unique_indices_sorted_ids)
    inverse_mapping[unique_indices_sorted_ids] = np.arange(len(unique_indices_sorted_ids))
    # Apply the inverse mapping to the reverse index to get sorted reverse index
    sorted_unique_reverse_index = inverse_mapping[unique_reverse_index]
    return unique_indices[unique_indices_sorted_ids], sorted_unique_reverse_index

def fancy_indexing_to_supported_set_indexing(
    index : np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert fancy indexing to limited fancy indexing that h5py supports for setting values.
    Args:
        index (np.ndarray): Fancy indexing array of shape (N,)
    Returns:
        np.ndarray: Limited fancy indexing array of shape (M,)
        np.ndarray: Indices to read data required to construct the limited set data, shape (M,)
            (the last occurrence of every duplicated index)
    """
    # For a duplicated index the last value wins, as with numpy assignment (or a serial loop of writes)
    unique_indices, last_from_end = np.unique(index[::-1], return_index=True)
    return unique_indices, index.shape[0] - 1 - last_from_end

def io_reduced_indexing(
    original_index : np.ndarray,
    max_gap_size : int = 8
) -> List[Union[slice, np.ndarray, int]]:
    """
    Convert a supported fancy-index array (sorted, unique values) to a list of slices and fancy indices to reduce IO operations.
    Args:
        original_index (np.ndarray): Original indexing array of shape (N,)
    Returns:
        List[Union[slice, np.ndarray, int]]: List of slices and fancy indices
    """
    if original_index.ndim != 1:
        raise ValueError("Only 1D indexing is supported")
    
    if original_index.size == 0:
        return []
    
    result: List[Union[slice, np.ndarray, int]] = []
    pending: List[int] = []
    dtype = original_index.dtype
    n = original_index.size

    def flush_pending() -> None:
        if not pending:
            return
        if len(pending) == 1:
            result.append(pending[0])
        else:
            result.append(np.array(pending, dtype=dtype))
        pending.clear()

    pos = 0
    while pos < n:
        if pos == n - 1:
            pending.append(int(original_index[pos]))
            break

        stride = int(original_index[pos + 1] - original_index[pos])
        if stride <= 0:
            raise ValueError("Indices must be strictly increasing")
        if stride > max_gap_size:
            pending.append(int(original_index[pos]))
            pos += 1
            continue

        end = pos + 1
        while end + 1 < n:
            next_gap = int(original_index[end + 1] - original_index[end])
            if next_gap != stride or next_gap > max_gap_size:
                break
            end += 1

        run_length = end - pos + 1
        if run_length >= 2:
            flush_pending()
            start_val = int(original_index[pos])
            stop_val = int(original_index[end] + stride)
            result.append(slice(start_val, stop_val, stride))
        else:
            pending.append(int(original_index[pos]))
        pos = end + 1

    flush_pending()
    return result

def _consecutive_runs(sorted_unique : np.ndarray) -> List[Tuple[int, int]]:
    """Split a sorted, duplicate-free index array into `[start_pos, end_pos)` runs of consecutive values."""
    n = int(sorted_unique.shape[0])
    if n == 0:
        return []
    breaks = np.flatnonzero(np.diff(sorted_unique) != 1) + 1
    starts = [0, *breaks.tolist()]
    ends = [*breaks.tolist(), n]
    return list(zip(starts, ends))

#: A sparse read fetches the whole `[min, max]` row range instead of one slice per run of consecutive rows when the
#: extra bytes it reads are at most this many per saved read call (~20us of h5py overhead per call ~ 64 KiB of memcpy) ...
_BBOX_EXTRA_BYTES_PER_SAVED_CALL = 64 * 1024
#: ... or at most this many extra bytes in total.
_BBOX_READ_MIN_BYTES = 1 << 20
#: Limit speculative bounding reads to this many row chunks per useful contiguous run.
_BBOX_CHUNKS_PER_RUN = 4

def read_sorted_unique_rows(dataset : h5py.Dataset, index : np.ndarray) -> np.ndarray:
    """
    `dataset[index]` for a sorted, duplicate-free integer array, without h5py point / fancy selections
    (which build one hyperslab per element and are 10-100x slower than plain slices).
    Use one bounding slice when it avoids calls without reading too many extra bytes or chunks; otherwise read
    each run of consecutive rows separately.
    """
    n = int(index.shape[0])
    row_shape = dataset.shape[1:]
    if n == 0:
        return dataset[0:0]
    lo, hi = int(index[0]), int(index[-1]) + 1
    if hi - lo == n:
        return dataset[lo:hi]
    runs = _consecutive_runs(index)
    row_bytes = max(1, int(np.prod(row_shape, dtype=np.int64)) * dataset.dtype.itemsize)
    extra_bytes = (hi - lo - n) * row_bytes
    if extra_bytes <= max(_BBOX_READ_MIN_BYTES, (len(runs) - 1) * _BBOX_EXTRA_BYTES_PER_SAVED_CALL):
        chunks = dataset.chunks
        # Filter/metadata overhead also scales with the number of chunks, even
        # when reading every row between lo and hi would copy very few bytes.
        if chunks is None or (hi - 1) // chunks[0] - lo // chunks[0] + 1 <= _BBOX_CHUNKS_PER_RUN * len(runs):
            return dataset[lo:hi][index - lo]
    out = np.empty((n, *row_shape), dtype=dataset.dtype)
    for start, end in runs:
        first = int(index[start])
        if end - start == 1:
            out[start] = dataset[first]
        else:
            out[start:end] = dataset[first:first + (end - start)]
    return out

class _RowWritePlan:
    """Reusable native h5py objects for writes to one leaf of an open storage."""

    def __init__(self, dataset: h5py.Dataset):
        self.dtype = dataset.dtype
        self.dataset_id = dataset.id
        self.file_space = self.dataset_id.get_space()
        self.shape = self.file_space.shape
        self.row_shape = self.shape[1:]
        self.zero = (0,) * len(self.shape)
        self.offset = self.zero[1:]
        self.block_count = (1,) * len(self.shape)
        self.write = self.dataset_id.write
        self.input_shape = self.input_dtype = None
        self.memory_space = self.memory_type = None
        self.start = 0

    def reset_selection(self, shape: Tuple[int, ...], dtype: np.dtype) -> None:
        self.input_shape, self.input_dtype = shape, dtype
        self.memory_space = self.memory_type = None

    def write_selection(self, start: int, array: np.ndarray) -> None:
        if self.memory_space is None:
            # Use one whole block, then move it by an absolute row offset.
            self.file_space.select_hyperslab(self.zero, self.block_count, block=array.shape)
            self.start = None
            self.memory_space = _memory_space(array.shape)
            if self.dtype.metadata is None and array.dtype.metadata is None:
                self.memory_type = _memory_type(array.dtype)
        if start != self.start:
            self.file_space.offset_simple((start,) + self.offset)
            self.start = start
        try:
            self.write(self.memory_space, self.file_space, array, mtype=self.memory_type)
        except ValueError:
            # The file can be closed externally or by a signal handler or
            # array conversion. Preserve the uncached path's h5py error.
            if not self.dataset_id.valid:
                self.dataset_id.get_space()
            raise


def write_rows(dataset : h5py.Dataset, start : int, value : Any, num_rows : Optional[int] = None,
               *, plan : Optional[_RowWritePlan] = None) -> bool:
    """
    `dataset[start:start + num_rows] = value` through the low-level h5py API when `value` is a plain array of exactly
    `num_rows` whole rows: skips h5py's selection / broadcasting machinery (~30us of Python per call, 3-4x the cost of
    the write itself). Returns False (writing nothing) when the fast path does not apply.
    """
    dtype = dataset.dtype if plan is None else plan.dtype
    if dtype.kind in ('O', 'S', 'U', 'V'):
        return False
    if plan is None:
        file_space = dataset.id.get_space()
        shape = file_space.shape
        row_shape = shape[1:]
    else:
        shape = plan.shape
        row_shape = plan.row_shape
    arr = np.asarray(value)
    if plan is not None and (arr.shape != plan.input_shape or arr.dtype != plan.input_dtype):
        plan.reset_selection(arr.shape, arr.dtype)
    if arr.ndim != len(row_shape) + 1 or arr.shape[1:] != row_shape or arr.shape[0] == 0 \
            or (num_rows is not None and arr.shape[0] != num_rows) \
            or start < 0 or start + arr.shape[0] > shape[0]:
        return False
    if arr.dtype != dtype:
        # Only lossless casts: anything else goes through h5py so overflow / rounding follow HDF5 conversion rules
        if not np.can_cast(arr.dtype, dtype, casting="safe"):
            return False
        arr = arr.astype(dtype)
    arr = np.ascontiguousarray(arr)
    if plan is not None and arr.size:
        plan.write_selection(start, arr)
    else:
        # Preserve the old empty-dimension selection and uncached sparse path.
        if plan is not None:
            file_space = dataset.id.get_space()
        file_space.select_hyperslab((int(start),) + (0,) * len(row_shape), arr.shape)
        dataset.id.write(_memory_space(arr.shape), file_space, arr)
    return True

@functools.lru_cache(maxsize=256)
def _memory_space(shape : Tuple[int, ...]) -> h5py.h5s.SpaceID:
    """A simple dataspace of `shape` (never selected on, so it can be shared between writes)."""
    return h5py.h5s.create_simple(shape)

@functools.lru_cache(maxsize=256)
def _memory_type(dtype: np.dtype) -> h5py.h5t.TypeID:
    """An immutable-in-use native NumPy memory type (no special dtype metadata)."""
    return h5py.h5t.py_create(dtype)


def write_sorted_unique_rows(dataset : h5py.Dataset, index : np.ndarray, value : np.ndarray) -> None:
    """`dataset[index] = value` for a sorted, duplicate-free integer array, as one slice write per consecutive run."""
    for start, end in _consecutive_runs(index):
        first = int(index[start])
        if not write_rows(dataset, first, value[start:end], end - start):
            dataset[first:first + (end - start)] = value[start:end]

def _decode_utf8(raw : bytes) -> str:
    """
    Decode a stored text field. Files written before text fields were sized for UTF-8 may hold a string cut
    inside a multi-byte character; drop that incomplete tail instead of failing the whole read.
    """
    try:
        return raw.decode('utf-8')
    except UnicodeDecodeError:
        return raw.decode('utf-8', errors='ignore')

HDF5BatchType = Union[Dict[str, Any], NumpyArrayType, str]
HDF5SpaceType = Union[DictSpace, BoxSpace, TextSpace]
class HDF5Storage(SpaceStorage[
    HDF5BatchType,
    NumpyArrayType,
    NumpyDeviceType,
    NumpyDtypeType,
    NumpyRNGType,
]):
    """
    Stores samples of a (nested) `DictSpace` / `BoxSpace` / `BinarySpace` / `TextSpace` in one HDF5 file,
    one dataset per leaf, numpy backend only.

    Dataset layout, chosen by `create()` from `chunks` / `compression` (a mapping sets them per key, `"*"` for
    the remaining keys):

    - Fixed capacity, no compression, `chunks=None` (the default): contiguous datasets, the fastest layout for
      per-step appends and random reads.
    - With compression, `chunks=None` targets about 16 KiB per chunk of whole rows in new files (or one row when
      the row itself exceeds 16 KiB). Smaller chunks reduce the work to update part of a chunk at the cost of more
      chunk metadata, and can increase file size.
    - Unbounded uncompressed storage and `chunks=True` use the whole-row, approximately 64 KiB layout
      (`CHUNK_TARGET_BYTES`). A tuple is padded with the row shape: `chunks=(16,)` groups 16 rows,
      for example. Existing files retain their layout when opened for reading or appending.

    `text="vlen"` stores `TextSpace` leaves as variable-length UTF-8 instead of reserving
    four bytes per character per row (`text="fixed"`, the default).

    Compression (`"gzip"`, `"lzf"`) trades write and random-read speed for size. For camera images prefer
    `VideoStorage` (or `ImageStorage` with JPEG / PNG) over gzip-compressed HDF5; keep low-dim keys uncompressed.
    `compression="blosc2-lz4"` is an opt-in lossless alternative for high-throughput writes. It uses bit shuffle
    on numeric leaves and `compression_level=1` by default; the `unienv[hdf5-fast]` extra enables writing and
    reading this filter.
    """
    # ========== Class Attributes ==========
    single_file_ext : Optional[str] = ".hdf5"
    DEFAULT_KEY : str = "data"
    #: Bytes reserved per character of a `TextSpace` (the longest UTF-8 encoding of a character).
    TEXT_BYTES_PER_CHAR : int = 4

    @staticmethod
    def build_space_from_hdf5_file(
        root : Union[h5py.Group, h5py.Dataset],
    ) -> Tuple[int, Optional[int], HDF5SpaceType]:
        if isinstance(root, h5py.Dataset):
            _check_hdf5_filters(root)
            capacity = root.maxshape[0]
            count = root.shape[0]
            if root.dtype.kind == 'O' or root.dtype.kind == 'S':
                space = TextSpace(
                    NumpyComputeBackend,
                    # Fixed-length strings ('S') bound the length; variable-length ones ('O') do not.
                    max_length=root.dtype.itemsize if root.dtype.kind == 'S' else 4096,
                    device=None,
                )
            elif NumpyComputeBackend.dtype_is_boolean(root.dtype):
                space = BinarySpace(
                    NumpyComputeBackend,
                    shape=root.shape[1:],
                    dtype=root.dtype,
                    device=None,
                )
            elif NumpyComputeBackend.dtype_is_real_floating(root.dtype) or NumpyComputeBackend.dtype_is_real_integer(root.dtype):
                space = BoxSpace(
                    NumpyComputeBackend,
                    low=-np.inf,
                    high=np.inf,
                    shape=root.shape[1:],
                    dtype=root.dtype,
                    device=None,
                )
            else:
                raise ValueError(f"Unsupported dataset dtype: {root.dtype}")
        elif isinstance(root, h5py.Group):
            if __class__.DEFAULT_KEY in root and _SPACE_METADATA_ATTR not in root.attrs:
                assert len(root) == 1, \
                    f"If key '{__class__.DEFAULT_KEY}' is present in a group, it must be the only key. Found keys: {list(root.keys())}"
                return __class__.build_space_from_hdf5_file(root[__class__.DEFAULT_KEY])
            
            capacity = None
            count = 0
            capacity_determined = False
            spaces = {}
            for key, item in root.items():
                if key.startswith('.') or key.startswith('_'):
                    continue
                sub_count, sub_capacity, sub_space = __class__.build_space_from_hdf5_file(item)
                if not capacity_determined:
                    capacity = sub_capacity
                    count = sub_count
                    capacity_determined = True
                else:
                    assert capacity == sub_capacity, \
                        f"All datasets in a group must have the same capacity. Expected {capacity}, got {sub_capacity} in key '{key}'"
                    assert count == sub_count, \
                        f"All datasets in a group must have the same count. Expected {count}, got {sub_count} in key '{key}'"
                spaces[key] = sub_space
            space = DictSpace(
                NumpyComputeBackend,
                spaces,
                device=None,
            )
        else:
            raise ValueError(f"Unsupported HDF5 item type: {type(root)}")
        metadata = root.attrs.get(_SPACE_METADATA_ATTR)
        if metadata is not None:
            space = space.with_metadata(SpaceMetadata.from_json(json.loads(metadata)))
        return count, capacity, space

    @staticmethod
    def load_replay_buffer_from_raw_hdf5(
        path : Union[str, os.PathLike],
    ) -> ReplayBuffer[HDF5BatchType, NumpyArrayType, NumpyDeviceType, NumpyDtypeType, NumpyRNGType]:
        assert os.path.exists(path), \
            f"Path {path} does not exist"
        assert os.access(path, os.R_OK), \
            f"Path {path} is not readable"
        root = h5py.File(
            path,
            "r",
            locking=False
        )
        try:
            count, capacity, single_instance_space = __class__.build_space_from_hdf5_file(root)
            storage = __class__(single_instance_space, root, capacity=capacity)
        except Exception:
            root.close()
            raise
        return ReplayBuffer(
            storage,
            storage_path_relative="storage" + (__class__.single_file_ext or ""),
            count=count,
            offset=0,
            cache_path=None,
            maintain_segment_metadata=False,
        )

    @staticmethod
    def _check_hdf5_file(
        root : Union[h5py.Group, h5py.Dataset],
        single_instance_space : HDF5SpaceType,
        capacity : Optional[int],
    ):
        assert single_instance_space.backend == NumpyComputeBackend, \
            f"Expected NumpyComputeBackend, got {single_instance_space.backend}"

        if not isinstance(single_instance_space, DictSpace) and isinstance(root, h5py.Group):
            assert __class__.DEFAULT_KEY in root, \
                f"Expected key '{__class__.DEFAULT_KEY}' in group, got keys {list(root.keys())}"
            root = root[__class__.DEFAULT_KEY]

        if isinstance(root, h5py.Dataset):
            _check_hdf5_filters(root)
        if isinstance(single_instance_space, BoxSpace) or isinstance(single_instance_space, BinarySpace):
            assert isinstance(root, h5py.Dataset), \
                f"Expected h5py.Dataset for BoxSpace / BinarySpace, got {type(root)}"
            assert root.maxshape[0] == capacity, \
                f"Expected maxshape[0] to be {capacity}, got {root.maxshape[0]}"
            assert root.shape[1:] == single_instance_space.shape, \
                f"Expected shape[1:] to be {single_instance_space.shape}, got {root.shape[1:]}"
            assert root.dtype == (single_instance_space.dtype or NumpyComputeBackend.default_boolean_dtype), \
                f"Expected dtype {(single_instance_space.dtype or NumpyComputeBackend.default_boolean_dtype)}, got {root.dtype}"
        elif isinstance(single_instance_space, TextSpace):
            assert isinstance(root, h5py.Dataset), \
                f"Expected h5py.Dataset for TextSpace, got {type(root)}"
            assert root.maxshape[0] == capacity, \
                f"Expected maxshape[0] to be {capacity}, got {root.maxshape[0]}"
            
            assert root.dtype.kind == "O" or root.dtype.kind == "S", \
                f"Expected dtype 'O' or 'S' for TextSpace, got {root.dtype}"
            if root.dtype.kind == "S":
                assert root.dtype.itemsize >= single_instance_space.max_length, \
                    f"Expected itemsize to be {single_instance_space.max_length}, got {root.dtype.itemsize}"
        elif isinstance(single_instance_space, DictSpace):
            assert isinstance(root, h5py.Group), \
                f"Expected h5py.Group for DictSpace, got {type(root)}"
            
            for key, space in single_instance_space.spaces.items():
                assert key in root, f"Key '{key}' not found in group"
                sub_root = root[key]
                __class__._check_hdf5_file(
                    sub_root,
                    space,
                    capacity
                )
    
    @staticmethod
    def _construct_hdf5_file(
        root : h5py.Group,
        single_instance_space : HDF5SpaceType,
        capacity : Optional[int] = None,
        initial_capacity : Optional[int] = None,
        compression : Union[
            Dict[str, Any],
            Optional[str]
        ] = None, # 'gzip', 'lzf', 'blosc2-lz4', etc.
        compression_level : Union[
            Dict[str, Any],
            Optional[int]
        ] = None, # 0-9 for gzip and Blosc2/LZ4
        text : Literal["fixed", "vlen"] = "fixed",
        lanes : Optional[int] = None,
        chunks : Union[
            Dict[str, Any],
            Optional[Union[bool, int, Tuple[int, ...]]]
        ] = None,
    ) -> None:
        assert not (initial_capacity is None and capacity is None), \
            "If `capacity` is None, `initial_capacity` must be provided"
        assert capacity is None or initial_capacity is None or initial_capacity == capacity, \
            "If `capacity` is provided, `initial_capacity` must be equal to `capacity`"

        if not isinstance(single_instance_space, DictSpace):
            return __class__._construct_hdf5_file(
                root,
                DictSpace(
                    single_instance_space.backend,
                    {
                        __class__.DEFAULT_KEY: single_instance_space
                    },
                    device=single_instance_space.device,
                ),
                capacity=capacity,
                initial_capacity=initial_capacity,
                compression=compression,
                compression_level=compression_level,
                chunks=chunks, lanes=lanes, text=text,
            )

        # `initial_capacity=0` is valid (an empty, growable dataset), so only fall back when it is None.
        initial_capacity = capacity if initial_capacity is None else initial_capacity
        if single_instance_space.metadata:
            root.attrs[_SPACE_METADATA_ATTR] = json.dumps(single_instance_space.metadata.to_json())
        for key, space in single_instance_space.spaces.items():
            assert key not in root, f"Key '{key}' already exists in group"
            if not isinstance(space, DictSpace):
                if isinstance(space, BoxSpace) or isinstance(space, BinarySpace):
                    shape = (initial_capacity, *space.shape)
                    maxshape = (capacity, *space.shape)
                    dtype = space.dtype or NumpyComputeBackend.default_boolean_dtype
                elif isinstance(space, TextSpace):
                    shape = (initial_capacity,)
                    maxshape = (capacity,) if capacity is not None else (None,)
                    # `max_length` counts characters, the fixed-length dataset bytes: UTF-8 takes up to 4 bytes
                    # per character, so a `max_length`-byte field cut valid multi-byte strings short
                    width = None if text == 'vlen' else __class__.TEXT_BYTES_PER_CHAR * space.max_length
                    dtype = h5py.string_dtype(encoding='utf-8', length=width)
                else:
                    raise ValueError(f"Unsupported space type: {type(space)}")

                current_chunks = chunks if not isinstance(chunks, Mapping) else chunks.get(key, chunks.get("*", None))
                if type(current_chunks) is int:
                    current_chunks = (current_chunks,)
                if current_chunks is not None and isinstance(current_chunks, Sequence) and len(current_chunks) < len(shape):
                    next_chunks = list(shape).copy()
                    for i, c_size in enumerate(current_chunks):
                        next_chunks[i] = c_size
                    current_chunks = tuple(next_chunks)
                current_compression = compression if not isinstance(compression, Mapping) else compression.get(key, compression.get("*", None))
                current_compression_level = compression_level if not isinstance(compression_level, Mapping) \
                    else compression_level.get(key, compression_level.get("*", None))
                if current_compression is None and isinstance(compression_level, Mapping):
                    # A level only applies to a compressed key (h5py rejects options without a filter)
                    current_compression_level = None
                if current_chunks is None and capacity is not None and initial_capacity == capacity \
                        and current_compression is None:
                    # Fixed capacity, no filters: a contiguous dataset (no `maxshape`, which would make h5py
                    # auto-chunk it) gives the cheapest per-row reads / writes. `maxshape[0]` still equals the capacity.
                    maxshape = None
                elif current_chunks is None or current_chunks is True:
                    # Honor the legacy layout for chunks=True and unfiltered data.
                    target = (__class__._COMPRESSED_CHUNK_TARGET_BYTES
                              if current_chunks is None and current_compression is not None
                              else __class__.CHUNK_TARGET_BYTES)
                    current_chunks = __class__._row_aligned_chunks(shape, dtype, capacity, target)
                    if lanes is not None and current_chunks is not True:
                        current_chunks = (max(lanes, current_chunks[0]), *current_chunks[1:])

                if isinstance(current_compression, str) and current_compression == "blosc2-lz4":
                    level = 1 if current_compression_level is None else current_compression_level
                    if (isinstance(level, (bool, np.bool_)) or not isinstance(level, (int, np.integer))
                            or not 0 <= level <= 9):
                        raise ValueError("blosc2-lz4 compression_level must be an integer from 0 to 9")
                    plugin = _blosc2_plugin()
                    blosc = plugin.Blosc2(
                        cname="lz4", clevel=int(level),
                        filters=plugin.Blosc2.BITSHUFFLE if np.dtype(dtype).kind in "biufc" else plugin.Blosc2.NOFILTER,
                    )
                    current_compression, current_compression_level = blosc.filter_id, blosc.filter_options
                dataset = root.create_dataset(
                    key,
                    shape=shape,
                    maxshape=maxshape,
                    dtype=dtype,
                    compression=current_compression,
                    compression_opts=current_compression_level,
                    chunks=current_chunks,
                )
                if space.metadata:
                    dataset.attrs[_SPACE_METADATA_ATTR] = json.dumps(space.metadata.to_json())
            else:
                sub_group = root.create_group(key)
                __class__._construct_hdf5_file(
                    sub_group,
                    space,
                    capacity=capacity,
                    initial_capacity=initial_capacity,
                    compression=compression if not isinstance(compression, Mapping) else compression.get(
                        key, compression.get("*", None)
                    ),
                    compression_level=compression_level if not isinstance(compression_level, Mapping) else compression_level.get(
                        key, compression_level.get("*", None)
                    ),
                    lanes=lanes, text=text,
                    chunks=chunks if not isinstance(chunks, Mapping) else chunks.get(key, chunks.get("*", None)),
                )

    #: Target size of one chunk with `chunks=True` or unbounded uncompressed storage.
    CHUNK_TARGET_BYTES : int = 64 * 1024
    _COMPRESSED_CHUNK_TARGET_BYTES = 16 * 1024

    @staticmethod
    def _row_aligned_chunks(
        shape : Tuple[int, ...],
        dtype : Any,
        capacity : Optional[int],
        target_bytes : int,
    ) -> Union[bool, Tuple[int, ...]]:
        """Chunks that hold whole rows, sized by the uncompressed byte target."""
        row_shape = tuple(int(s) for s in shape[1:])
        if any(s == 0 for s in row_shape):
            return True
        try:
            itemsize = np.dtype(dtype).itemsize
        except TypeError:
            itemsize = 8
        row_bytes = max(1, int(np.prod(row_shape, dtype=np.int64)) * max(1, itemsize))
        rows = max(1, target_bytes // row_bytes)
        if capacity is not None:
            rows = min(rows, max(1, int(capacity)))
        return (int(rows), *row_shape)

    @staticmethod
    def call_function_on_first_dataset(
        root : h5py.Group,
        function : Callable[[h5py.Dataset], Any],
    ) -> Any:
        if isinstance(root, h5py.Dataset):
            return function(root)
        groups = []
        for key, item in root.items():
            if isinstance(item, h5py.Dataset):
                return function(item)
            elif isinstance(item, h5py.Group):
                groups.append(item)
        for group in groups:
            try:
                return __class__.call_function_on_first_dataset(group, function)
            except ValueError:
                continue
        raise ValueError("No dataset found in the HDF5 group")

    @staticmethod
    def call_function_on_every_dataset(
        root : h5py.Group,
        function : Callable[[h5py.Dataset], None],
    ) -> None:
        if isinstance(root, h5py.Dataset):
            function(root)
            return
        for key, item in root.items():
            if isinstance(item, h5py.Dataset):
                function(item)
            elif isinstance(item, h5py.Group):
                __class__.call_function_on_every_dataset(item, function)

    @staticmethod
    def get_from(
        root : Union[h5py.Group, h5py.Dataset],
        single_instance_space : HDF5SpaceType,
        index : Union[int, slice, Sequence[int], BArrayType],
        reduce_io : bool = True,
    ) -> Any:
        if not isinstance(single_instance_space, DictSpace) and isinstance(root, h5py.Group):
            assert __class__.DEFAULT_KEY in root, \
                f"Expected key '{__class__.DEFAULT_KEY}' in group, got keys {list(root.keys())}"
            root = root[__class__.DEFAULT_KEY]
        
        if isinstance(single_instance_space, DictSpace):
            result = {}
            for key, space in single_instance_space.spaces.items():
                sub_root = root[key]
                result[key] = __class__.get_from(sub_root, space, index, reduce_io=reduce_io)
        else:
            result = __class__._read_leaf(root, single_instance_space, index, reduce_io)
        return result

    @staticmethod
    def _read_leaf(
        dataset : h5py.Dataset,
        space : HDF5SpaceType,
        index : Any,
        reduce_io : bool = True,
    ) -> Any:
        if reduce_io and is_fancy_index(index):
            # `index` is sorted and duplicate-free here (see `get`)
            result = read_sorted_unique_rows(dataset, index)
        else:
            result = dataset[index]
        # Convert to numpy array if it's a scalar
        if isinstance(result, (int, float)):
            result = np.array(result)
        if isinstance(space, TextSpace):
            if isinstance(result, bytes):
                result = _decode_utf8(result)
            elif isinstance(result, np.ndarray):
                result = np.array([_decode_utf8(r) if isinstance(r, bytes) else r for r in result], dtype=object)
        return result

    @staticmethod
    def set_to(
        root : Union[h5py.Group, h5py.Dataset],
        single_instance_space : HDF5SpaceType,
        index : Union[int, slice, Sequence[int], BArrayType],
        value : HDF5BatchType,
    ) -> None:
        if not isinstance(single_instance_space, DictSpace) and isinstance(root, h5py.Group):
            assert __class__.DEFAULT_KEY in root, \
                f"Expected key '{__class__.DEFAULT_KEY}' in group, got keys {list(root.keys())}"
            root = root[__class__.DEFAULT_KEY]
        
        if isinstance(single_instance_space, DictSpace):
            for key, space in single_instance_space.spaces.items():
                sub_root = root[key]
                __class__.set_to(sub_root, space, index, value[key])
        else:
            root[index] = value

    _accepts_lanes = True

    @classmethod
    def create(
        cls, 
        single_instance_space, 
        capacity, 
        cache_path = None, 
        multiprocessing : bool = False,
        initial_capacity : Optional[int] = None,
        compression : Union[
            Dict[str, Any],
            Optional[str]
        ] = None, # 'gzip', 'lzf', 'blosc2-lz4', etc.
        compression_level : Union[
            Dict[str, Any],
            Optional[int]
        ] = None, # 0-9 for gzip and Blosc2/LZ4
        chunks : Union[
            Dict[str, Any],
            Optional[Union[bool, int, Tuple[int, ...]]]
        ] = None,
        reduce_io : bool = True,
        text : Literal["fixed", "vlen"] = "fixed",
        lanes : Optional[int] = None,
        **kwargs
    ) -> "HDF5Storage":
        assert cache_path is not None, \
            "cache_path must be provided for HDF5Storage"
        assert not multiprocessing, \
            "HDF5Storage does not support multiprocessing safe creation. Please create the storage in the main process and then load it in child processes."
        if text not in ("fixed", "vlen"):
            raise ValueError("text must be 'fixed' or 'vlen'")
        if capacity is None and initial_capacity is None:
            # Unbounded storages start empty and grow through `extend_length`.
            initial_capacity = 0
        root = h5py.File(
            cache_path,
            "w",
            **kwargs
        )
        try:
            __class__._construct_hdf5_file(
                root,
                single_instance_space,
                capacity=capacity,
                initial_capacity=initial_capacity,
                compression=compression,
                compression_level=compression_level,
                chunks=chunks, lanes=lanes, text=text,
            )
            return cls(single_instance_space, root, capacity=capacity, reduce_io=reduce_io, is_mutable=True)
        except Exception:
            root.close()
            raise

    @classmethod
    def load_from(
        cls, 
        path, 
        single_instance_space, 
        *, 
        capacity = None, 
        read_only = True,
        multiprocessing : bool = False,
        reduce_io : bool = True,
        lanes : Optional[int] = None,
        **kwargs
    ) -> "HDF5Storage":
        assert read_only or not multiprocessing, \
            "HDF5Storage does not support multiprocessing safe loading when not `read_only`. Please load the storage in the main process and then share it with child processes."
        assert os.path.exists(path), \
            f"Path {path} does not exist"
        
        assert os.access(path, os.R_OK), \
            f"Path {path} is not readable"
    
        # Check file permissions
        can_write = os.access(path, os.W_OK)

        root = h5py.File(
            path,
            "r+" if can_write and not read_only else "r",
            locking=False if (read_only and multiprocessing) else None,
        )
        try:
            return cls(single_instance_space, root, capacity=capacity, reduce_io=reduce_io,
                       is_mutable=can_write and not read_only, multiprocessing=multiprocessing)
        except Exception:
            root.close()
            raise

    # ========== Instance Methods ==========

    def __init__(
        self,
        single_instance_space : HDF5SpaceType,
        root : h5py.Group,
        capacity : Optional[int] = None,
        reduce_io : bool = True,
        check_file : bool = True,
        is_mutable : Optional[bool] = None,
        multiprocessing : bool = False,
        filename : Optional[Union[str, os.PathLike]] = None,
        mode : Optional[str] = None,
        full_name : Optional[str] = None,
        h5py_kwargs : Optional[Dict[str, Any]] = None,
        length : Optional[int] = None,
        owns_root : bool = True,
        length_source : Optional["HDF5Storage"] = None,
    ):
        assert root is not None or filename is not None, \
            "Either root or filename must be provided"
        if check_file:
            assert root is not None, \
                "Cannot check HDF5 file without an open root"
            __class__._check_hdf5_file(
                root,
                single_instance_space,
                capacity
            )
        super().__init__(
            single_instance_space
        )
        self._batched_instance_space = sbu.batch_space(
            self.single_instance_space,
            1
        )
        self.root = root
        self._leaves = None
        self._resize_layout = None
        # Column views share their parent's open file and must not close it;
        # a handle this instance opens itself (see `_ensure_root`) is always owned.
        self._owns_root = owns_root
        # A column view (`get_column`) reads its length from the storage it views, which may grow / shrink later
        self._length_source = length_source
        # Column views share a lock with their parent. GC finalizers and signal
        # handlers may close a handle while this same thread is writing.
        self._write_lock = length_source._write_lock if length_source is not None else RLock()
        self._row_writes = {}
        self.capacity = capacity
        self._multiprocessing = multiprocessing
        self._h5py_kwargs = dict(h5py_kwargs or {})
        if root is not None:
            root_file = root if isinstance(root, h5py.File) else root.file
            self._filename = filename or root_file.filename
            self._mode = mode or ('r+' if (root_file.mode != 'r' if is_mutable is None else is_mutable) else 'r')
            self._full_name = full_name if full_name is not None else (None if isinstance(root, h5py.File) else root.name)
            self._is_mutable = root_file.mode != 'r' if is_mutable is None else is_mutable
            self._len = self.call_function_on_first_dataset(
                root,
                lambda dataset: dataset.shape[0]
            )
        else:
            self._filename = filename
            self._mode = mode or 'r'
            self._full_name = full_name
            self._is_mutable = False if is_mutable is None else is_mutable
            self._len = length if length is not None else (capacity if capacity is not None else 0)
        self.reduce_io = reduce_io
        assert self.capacity is None or self._len == self.capacity, \
            f"If the storage has a fixed capacity, the length must match the capacity. Expected {self.capacity}, got {self._len}"
        if self._multiprocessing and self.root is not None:
            self.close()
    
    @property
    def _len(self) -> int:
        source = self.__dict__.get("_length_source")
        return source._len if source is not None else self._own_len

    @_len.setter
    def _len(self, value : int) -> None:
        self._own_len = value

    @property
    def is_mutable(self) -> bool:
        return self._is_mutable

    @property
    def is_multiprocessing_safe(self) -> bool:
        return self._multiprocessing or not self.is_mutable

    @property
    def cache_filename(self) -> Optional[Union[str, os.PathLike]]:
        if self.root is None:
            return self._filename
        if isinstance(self.root, h5py.File):
            return self.root.filename
        return None

    def _ensure_root(self) -> Union[h5py.File, h5py.Group, h5py.Dataset]:
        if self.root is None:
            assert self._filename is not None, \
                "Cannot lazily open HDF5 storage without a filename"
            root = h5py.File(
                self._filename,
                mode=self._mode,
                locking=False if (not self._is_mutable and self._multiprocessing) else None,
                **self._h5py_kwargs
            )
            file = root
            try:
                if self._full_name is not None:
                    root = root[self._full_name]
                __class__.call_function_on_every_dataset(root, _check_hdf5_filters)
            except Exception:
                file.close()
                raise
            self.root = root
            self._leaves = None
            self._resize_layout = None
            self._owns_root = True
        return self.root

    def extend_length(self, length):
        assert self.capacity is None, \
            "Cannot extend length of a storage with fixed capacity"
        assert length > 0, "Length must be greater than 0"
        with self._write_lock:
            new_length = self._len + length
            self._resize_datasets(new_length)
            self._len = new_length
    
    def shrink_length(self, length):
        assert self.capacity is None, \
            "Cannot shrink length of a storage with fixed capacity"
        assert length > 0, "Length must be greater than 0"
        with self._write_lock:
            new_length = self._len - length
            assert new_length >= 0, "New length must be non-negative"
            self._resize_datasets(new_length)
            self._len = new_length

    def _resize_datasets(self, new_length : int) -> None:
        # Unbounded datasets are chunked and only axis 0 changes. Cache the
        # fixed part of each extent; the public low-level call still checks HDF5 limits.
        layout = self._resize_layout
        if layout is None:
            layout = self._resize_layout = [
                (dataset.id.set_extent, dataset.id.get_space().shape[1:]) for _, _, dataset in self._get_leaves()
            ]
        for set_extent, row_shape in layout:
            set_extent((new_length,) + row_shape)
    
    def __len__(self):
        return self._len
    
    def _normalize_array_index(self, index):
        """Map negative entries of an integer index array to their positive positions.

        The IO-reduction path turns sorted indices into slices, which silently
        selects nothing when negative entries are mixed with positive ones.
        """
        if isinstance(index, np.ndarray) and index.dtype.kind == 'i' and index.size > 0 and np.any(index < 0):
            index = np.where(index < 0, index + self._len, index)
        return index

    def _get_leaves(self) -> List[Tuple[Tuple[str, ...], HDF5SpaceType, h5py.Dataset]]:
        """(key path, space, dataset) of every leaf, resolved once per open file (h5py group lookups cost ~20-50us each)."""
        leaves = getattr(self, "_leaves", None)
        if leaves is None:
            leaves = []

            def walk(node, space, path):
                if not isinstance(space, DictSpace) and isinstance(node, h5py.Group):
                    node = node[__class__.DEFAULT_KEY]
                if isinstance(space, DictSpace):
                    for key, sub_space in space.spaces.items():
                        walk(node[key], sub_space, path + (key,))
                else:
                    leaves.append((path, space, node))

            walk(self._ensure_root(), self.single_instance_space, ())
            self._leaves = leaves
        return leaves

    @staticmethod
    def _assemble(leaf_values : List[Tuple[Tuple[str, ...], Any]]) -> Any:
        if len(leaf_values) == 1 and leaf_values[0][0] == ():
            return leaf_values[0][1]
        result : Dict[str, Any] = {}
        for path, value in leaf_values:
            node = result
            for key in path[:-1]:
                node = node.setdefault(key, {})
            node[path[-1]] = value
        return result

    def get(self, index):
        index = self._normalize_array_index(index)
        if isinstance(index, np.ndarray) and index.dtype.kind in {'i', 'u'} and index.size == 0:
            index = slice(0, 0)
        leaves = self._get_leaves()
        if not is_fancy_index(index):
            return self._assemble([
                (path, __class__._read_leaf(dataset, space, index, self.reduce_io))
                for path, space, dataset in leaves
            ])
        unique_indices, reverse_mapping = fancy_indexing_to_supported_indexing(index)
        identity = unique_indices.shape[0] == index.shape[0] and np.array_equal(unique_indices, index)
        values = []
        for path, space, dataset in leaves:
            value = __class__._read_leaf(dataset, space, unique_indices, self.reduce_io)
            values.append((path, value if identity else value[reverse_mapping]))
        return self._assemble(values)

    def _contiguous_rows(self, index) -> Tuple[Optional[int], Optional[int]]:
        """First row and row count for a contiguous write (count is None for a scalar index)."""
        if isinstance(index, slice) and index.step in (None, 1):
            start, stop, _ = index.indices(self._len)
            return start, max(0, stop - start)
        if isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_)):
            index = int(index)
            length = self._len
            if -length <= index < length:
                return index if index >= 0 else index + length, None
        return None, None

    def append(self, value) -> None:
        # Write the sample straight into its row (the generic `SpaceStorage.append` stacks it into a batch first)
        if not self.has_open_segment or self._active_segment_index is None:
            raise RuntimeError(f"Cannot append to {type(self).__name__} without an open segment")
        current_index = self._active_segment_index
        self.set(current_index, value)
        if self.capacity is None:
            self._active_segment_index = current_index + 1
        else:
            self._active_segment_index = (current_index + 1) % self.capacity

    def _set_rows(self, index, value, leaves, start: int, count: Optional[int]) -> None:
        for path, space, dataset in leaves:
            leaf_value = nested_get(value, path) if path else value
            if not isinstance(space, TextSpace):
                plan = None
                # Each unbounded write needs the current file extent: a different
                # handle (including raw h5py) can resize this dataset.
                if self.capacity is not None:
                    plan = self._row_writes.get(path)
                    if plan is None:
                        plan = self._row_writes[path] = _RowWritePlan(dataset)
                if count is not None:
                    written = write_rows(dataset, start, leaf_value, count, plan=plan)
                else:
                    written = write_rows(dataset, start, np.asarray(leaf_value)[None], 1, plan=plan)
                if written:
                    continue
            dataset[index] = leaf_value

    def set(self, index, value):
        if self._multiprocessing:
            raise RuntimeError("HDF5Storage does not support set in multiprocessing mode")
        with self._write_lock:
            self._set(index, value)

    def _set(self, index, value):
        index = self._normalize_array_index(index)
        leaves = self._get_leaves()
        fancy = is_fancy_index(index)
        if not fancy:
            start, num_rows = self._contiguous_rows(index)
            if start is not None:
                self._set_rows(index, value, leaves, start, num_rows)
                return
        if not fancy:
            for path, _, dataset in leaves:
                dataset[index] = nested_get(value, path) if path else value
            return
        unique_indices, unique_idx = fancy_indexing_to_supported_set_indexing(index)
        identity = unique_idx.shape[0] == index.shape[0] and np.array_equal(unique_idx, np.arange(index.shape[0]))
        for path, space, dataset in leaves:
            leaf_value = nested_get(value, path) if len(path) > 0 else value
            if isinstance(space, TextSpace):
                if not identity:
                    leaf_value = sbu.get_at(sbu.batch_space(space, 1), leaf_value, unique_idx)
            else:
                leaf_value = np.asarray(leaf_value)
                if not identity:
                    leaf_value = leaf_value[unique_idx]
            if self.reduce_io and not isinstance(space, TextSpace):
                write_sorted_unique_rows(dataset, unique_indices, leaf_value)
            else:
                dataset[unique_indices] = leaf_value

    def get_column(self, nested_keys : Sequence[str]) -> "HDF5Storage":
        sub_space = nested_get(self.single_instance_space, nested_keys)
        if self.root is None:
            sub_root = None
            base_name = self._full_name or ""
            sub_full_name = "/".join([base_name.rstrip("/"), *nested_keys])
            if not sub_full_name.startswith("/"):
                sub_full_name = "/" + sub_full_name
        else:
            sub_root = nested_get(self.root, nested_keys)
            sub_full_name = sub_root.name if not isinstance(sub_root, h5py.File) else None
        return __class__(
            sub_space,
            sub_root,
            capacity=self.capacity,
            reduce_io=self.reduce_io,
            check_file=False,
            is_mutable=self.is_mutable,
            multiprocessing=self._multiprocessing,
            filename=self._filename,
            mode=self._mode,
            full_name=sub_full_name,
            h5py_kwargs=self._h5py_kwargs,
            length=self._len,
            owns_root=sub_root is None,
            length_source=self,
        )

    def dumps(self, path):
        root = self._ensure_root()
        if os.path.exists(path) and os.path.samefile(root.file.filename, path):
            if not isinstance(root, h5py.File):
                raise ValueError(
                    f"Cannot dump a column view of {root.file.filename} onto the file it is a view of"
                )
            root.flush()
            return

        parent_dir = os.path.dirname(os.path.abspath(path))
        os.makedirs(parent_dir, exist_ok=True)
        with h5py.File(path, 'w') as target_file:
            # Copy the members (not the root object itself) so that the dumped
            # file has the same layout that `load_from` expects for this space.
            if isinstance(root, h5py.Dataset):
                root.file.copy(root, target_file, name=__class__.DEFAULT_KEY)
            else:
                for key in root.keys():
                    root.copy(root[key], target_file, name=key)
                if _SPACE_METADATA_ATTR in root.attrs:
                    target_file.attrs[_SPACE_METADATA_ATTR] = root.attrs[_SPACE_METADATA_ATTR]
            target_file.flush()

    def close(self):
        lock = getattr(self, "_write_lock", None)
        if lock is None:
            return
        with lock:
            root, self.root = self.root, None
            self._leaves = None
            self._resize_layout = None
            self._row_writes.clear()
            if root is None or not self._owns_root:
                return
            try:
                if isinstance(root, h5py.File):
                    root.close()
                else:
                    root.file.close()
            except Exception:
                pass

    def __getstate__(self):
        state = self.__dict__.copy()
        for attr in ('_leaves', '_resize_layout', '_row_writes', '_write_lock'):
            state.pop(attr, None)
        root = state.pop('root', None)
        if isinstance(root, h5py.File):
            state['_filename'] = root.filename
            state['_mode'] = 'r+' if self.is_mutable else 'r'
            state['_full_name'] = None
        elif isinstance(root, (h5py.Group, h5py.Dataset)):
            state['_filename'] = root.file.filename
            state['_mode'] = 'r+' if self.is_mutable else 'r'
            state['_full_name'] = root.name
        return state
    
    def __setstate__(self, state):
        state['root'] = None
        state['_leaves'] = None
        state['_resize_layout'] = None
        self.__dict__.update(state)
        source = self._length_source
        self._write_lock = source._write_lock if source is not None else RLock()
        self._row_writes = {}
