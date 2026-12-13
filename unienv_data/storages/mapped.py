"""Read a time-major storage in logical episode order."""
from __future__ import annotations

import numpy as np

from unienv_data.base import SpaceStorage
from unienv_interface.space import DictSpace
from unienv_interface.space.space_utils import batch_utils as sbu
from unienv_interface.utils.dict_util import nested_get


def _restore_order(space, rows, index):
    # HDF5 returns only groups with stored leaves. Preserve the same tree as
    # its scalar reads, even if the declared space includes empty DictSpaces.
    if isinstance(space, DictSpace):
        return {key: _restore_order(space[key], child, index) for key, child in rows.items()}
    return sbu.get_at(space, rows, index)


class MappedStorage(SpaceStorage):
    """Read-only view of a lane storage. Each run costs two integers, not a row map."""

    is_mutable = False

    def __init__(self, storage: SpaceStorage, lanes: int, episodes_index, *, steps=None, _column=()):
        space = storage.single_instance_space
        super().__init__(nested_get(space, _column) if _column else space)
        self.storage = storage
        self._column = _column
        self._lanes = lanes
        if isinstance(episodes_index, MappedStorage):
            # A projected column shares the immutable mapping.
            self._starts = episodes_index._starts
            self._bases = episodes_index._bases
            self._length = len(episodes_index)
            return

        if not isinstance(lanes, int) or lanes <= 0:
            raise ValueError("Invalid lane count")
        if steps is None:
            steps = len(storage) // lanes
        if steps < 0 or steps * lanes > len(storage):
            raise ValueError("Batched step count exceeds written storage")
        starts, bases = [], []
        lane_ends = {}
        count = 0
        for episode_id, episode in enumerate(episodes_index):
            lane = episode["lane"]
            if episode["id"] != episode_id or not 0 <= lane < lanes or not episode["runs"]:
                raise ValueError("Invalid batched episode index")
            for first, length in episode["runs"]:
                if (not isinstance(first, int) or not isinstance(length, int)
                        or first < lane_ends.get(lane, 0) or length <= 0 or first + length > steps):
                    raise ValueError("Overlapping or invalid batched episode run")
                lane_ends[lane] = first + length
                starts.append(count)
                bases.append(first * lanes + lane)
                count += length
        self._starts = np.asarray(starts, dtype=np.int64)
        self._bases = np.asarray(bases, dtype=np.int64)
        self._length = count

    def __len__(self):
        return self._length

    def _physical(self, index):
        run = np.searchsorted(self._starts, index, side="right") - 1
        return self._bases[run] + (index - self._starts[run]) * self._lanes

    def _read(self, index):
        rows = self.storage.get(index)
        return nested_get(rows, self._column) if self._column else rows

    def _backend_index(self, indices):
        return self.backend.from_numpy(indices, dtype=self.backend.default_integer_dtype, device=self.device)

    def get(self, index):
        if isinstance(index, (int, np.integer)):
            if not -len(self) <= index < len(self):
                raise IndexError(index)
            return self._read(int(self._physical(index % len(self))))
        if index is Ellipsis:
            index = slice(None)
        if isinstance(index, slice):
            index = np.arange(*index.indices(len(self)), dtype=np.int64)
        else:
            index = self.backend.to_numpy(index)
            if index.dtype.kind == "b":
                if index.shape != (len(self),):
                    raise IndexError("Invalid row mask")
                index = np.flatnonzero(index)
            if np.any(index < -len(self)) or np.any(index >= len(self)):
                raise IndexError("Invalid row index")
            index = index.astype(np.int64, copy=False)
            if np.any(index < 0):
                index = np.where(index < 0, index + len(self), index)
        # h5py requires strictly increasing indices; duplicates must be gathered once.
        physical, inverse = np.unique(self._physical(index), return_inverse=True)
        rows = self._read(self._backend_index(physical))
        return _restore_order(self._single_sample_batched_space, rows, self._backend_index(inverse))

    def get_column(self, nested_keys):
        keys = (*self._column, *nested_keys)
        if hasattr(self.storage, "get_column"):
            try:
                child = self.storage.get_column(keys)
            except KeyError:
                # E.g. a DictStorage residual key, not a direct child storage.
                pass
            else:
                return MappedStorage(child, self._lanes, self)
        return MappedStorage(self.storage, self._lanes, self, _column=keys)

    def _read_only(self, *args, **kwargs):
        raise RuntimeError("Batched replay datasets are read-only")

    set = extend_length = shrink_length = clear = mark_segment_start = _read_only

    def dumps(self, path):
        raise RuntimeError("batched datasets are read-only; copy the dataset directory, "
                           "or call BatchedReplayBuffer.dumps(path) on the writer")

    def close(self):
        # Other columns can still own the same storage.
        self.storage = None
