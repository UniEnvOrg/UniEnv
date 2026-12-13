"""One append per vector step, one contiguous logical segment per ended episode."""
from __future__ import annotations

import json
import operator
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from unienv_data._atomic import atomic_write
from unienv_data.base import SpaceStorage
from unienv_data.storages.mapped import MappedStorage
from unienv_interface.space import DictSpace, Space, TextSpace, TupleSpace
from unienv_interface.space.space_utils import serialization_utils as bsu
from unienv_interface.utils.symbol_util import get_class_from_full_name, get_full_class_name

from .replay_buffer import ReplayBuffer, _EPISODES_DIR, _load_episode_records


def _integer(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Expected an integer lane, not a boolean")
    return operator.index(value)


def _batch(space, rows, n, inactive=None, path="rows"):
    """Validate once by leaf. Never overwrite a caller-owned array to fill holes."""
    if isinstance(space, DictSpace):
        if not isinstance(rows, Mapping) or rows.keys() != space.spaces.keys():
            raise ValueError(f"{path} must have keys {list(space.spaces)}")
        return {key: _batch(sub, rows[key], n, inactive, f"{path}.{key}")
                for key, sub in space.spaces.items()}
    if isinstance(space, TupleSpace):
        if len(rows) != len(space.spaces):
            raise ValueError(f"Incorrect tuple length for {path}")
        return tuple(_batch(sub, rows[i], n, inactive, f"{path}[{i}]")
                     for i, sub in enumerate(space.spaces))
    if isinstance(space, TextSpace):
        rows = np.asarray(rows, dtype=object)
        if rows.shape != (n,):
            raise ValueError(f"{path} must have shape ({n},)")
        if inactive is not None:
            rows = rows.copy()
            rows[inactive] = ""
        if not all(isinstance(item, str) for item in rows):
            raise TypeError(f"{path} must contain strings")
        return rows
    expected = (n, *space.shape)
    if getattr(rows, "shape", None) != expected:
        raise ValueError(f"{path} must have shape {expected}")
    if not space.backend.is_backendarray(rows) or rows.dtype != space.dtype:
        raise TypeError(f"{path} must have dtype {space.dtype} on {space.backend}")
    if inactive is None:
        return rows
    if isinstance(rows, np.ndarray):
        rows = rows.copy()
        rows[inactive] = 0
        return rows
    mask = space.backend.from_numpy(inactive.reshape(n, *([1] * len(space.shape))), device=space.device)
    return space.backend.where(mask, space.backend.zeros_like(rows), rows)


class BatchedReplayBuffer:
    """Append-only time-major writer. Use :meth:`ReplayBuffer.load_from` to read a dump."""

    @classmethod
    def create(cls, storage_cls: type[SpaceStorage], single_instance_space: Space, *args,
               lanes: int, cache_path, episode_space: Space | None = None,
               episode_storage_cls: type[SpaceStorage] | None = None,
               episode_storage_kwargs=None, **storage_kwargs) -> BatchedReplayBuffer:
        """Create an unbounded writer, optionally with one record per ended episode."""
        lanes = _integer(lanes)
        if lanes <= 0:
            raise ValueError("lanes must be positive")
        if storage_kwargs.pop("capacity", None) is not None or storage_kwargs.pop("multiprocessing", False):
            raise ValueError("BatchedReplayBuffer requires unbounded single-writer storage")
        if (episode_space is None) != (episode_storage_cls is None) or (episode_space is None and episode_storage_kwargs):
            raise ValueError("Supply episode_space and episode_storage_cls together")
        if (episode_storage_kwargs or {}).get("capacity") is not None:
            raise ValueError("BatchedReplayBuffer requires unbounded episode storage")
        kwargs = storage_cls._lane_kwargs(dict(storage_kwargs, lanes=lanes))
        path = Path(cache_path)
        path.mkdir(parents=True, exist_ok=True)
        relative = "storage" + (storage_cls.single_file_ext or "")
        storage = storage_cls.create(single_instance_space, *args, capacity=None,
                                     cache_path=path / relative, multiprocessing=False, **kwargs)
        episodes = None
        if episode_space is not None:
            episodes = ReplayBuffer.create(episode_storage_cls, episode_space, cache_path=path / _EPISODES_DIR,
                                           **(episode_storage_kwargs or {}))
        return cls(storage, path, relative, lanes, episodes)

    def __init__(self, storage, path, relative, lanes, episodes):
        self.storage = storage
        self.single_space = storage.single_instance_space
        self.cache_path = path
        self._relative = relative
        self.lanes = lanes
        self._episodes = episodes
        self.episode_space = None if episodes is None else episodes.single_space
        self._steps = 0
        self._open: dict[int, list[list[int]]] = {}
        self._index = []
        self._count = 0
        self._all = np.ones(lanes, dtype=bool)

    @property
    def open_lanes(self) -> tuple[int, ...]:
        """Lanes with at least one step since their last end or discard."""
        return tuple(sorted(self._open))

    def _require_open(self):
        if self.storage is None:
            raise RuntimeError("BatchedReplayBuffer is closed")

    def append(self, rows, active=None) -> None:
        """Write one step. Inactive lanes leave holes and resume in a new run."""
        self._require_open()
        if active is None:
            active = self._all
        else:
            active = np.asarray(active)
            if active.dtype != np.bool_ or active.shape != (self.lanes,):
                raise ValueError(f"active must be a boolean mask of shape ({self.lanes},)")
        all_active = active is self._all or active.all()
        rows = _batch(self.single_space, rows, self.lanes, None if all_active else ~active)
        step = self._steps
        self.storage.append_lanes(step, rows, active)
        for lane in range(self.lanes) if all_active else np.flatnonzero(active).tolist():
            runs = self._open.setdefault(lane, [])
            if runs and runs[-1][0] + runs[-1][1] == step:
                runs[-1][1] += 1
            else:
                runs.append([step, 1])
        self._steps += 1

    def _selected(self, lanes):
        self._require_open()
        lanes = [_integer(lane) for lane in lanes]
        if len(set(lanes)) != len(lanes) or any(not 0 <= lane < self.lanes for lane in lanes):
            raise ValueError("Expected distinct, in-range lanes")
        return lanes

    def end_episodes(self, lanes, records=None) -> list[int]:
        """Publish nonempty episodes in the given lane order at the next dump."""
        lanes = self._selected(lanes)
        if any(lane not in self._open for lane in lanes):
            raise ValueError("Cannot end a lane with no open episode")
        if self._episodes is None:
            if records is not None:
                raise ValueError("Cannot store records without an episode_space")
        elif lanes or records is not None:
            if records is None:
                raise ValueError("This buffer requires episode records")
            records = _batch(self.episode_space, records, len(lanes), path="records")
        if not lanes:
            return []
        self.storage.end_lane_segments(lanes)
        if self._episodes is not None:
            self._episodes.extend(records)
        ids = list(range(len(self._index), len(self._index) + len(lanes)))
        for lane, episode_id in zip(lanes, ids):
            runs = self._open.pop(lane)
            self._index.append({"id": episode_id, "lane": lane, "runs": runs})
            self._count += sum(length for _, length in runs)
        return ids

    def discard_episodes(self, lanes) -> None:
        """Forget the selected lanes' open episodes without publishing them."""
        lanes = self._selected(lanes)
        self.storage.discard_lane_segments(lanes)
        for lane in lanes:
            self._open.pop(lane, None)

    def dumps(self, path=None) -> None:
        """Flush storage and records, then atomically publish only ended episodes."""
        self._require_open()
        path = self.cache_path if path is None else Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.storage.dumps(path / self._relative)
        metadata = {
            "type": "BatchedReplayBuffer", "format_version": 1,
            "lanes": self.lanes, "steps": self._steps, "count": self._count,
            "single_instance_space": bsu.space_to_json(self.single_space),
            "storage_cls": get_full_class_name(type(self.storage)), "storage_path_relative": self._relative,
            "episodes_index": self._index,
        }
        if self._episodes is not None:
            self._episodes.dumps(path / _EPISODES_DIR)
            metadata["episodes"] = {"path_relative": _EPISODES_DIR, "count": len(self._index),
                                    "backend": get_full_class_name(self._episodes.backend)}
        with atomic_write(path / "metadata.json") as f:
            json.dump(metadata, f)

    def close(self) -> None:
        """Release resources without dumping. End or discard all episodes first."""
        if self._open:
            raise RuntimeError("End or discard open episodes before closing")
        if self.storage is not None:
            self.storage.close()
            self.storage = None
            if self._episodes is not None:
                self._episodes.close()


def load_batched(path, metadata, space, *, backend, device, multiprocessing, storage_kwargs):
    """Adopt the published logical prefix, not unindexed physical rows or records."""
    if metadata["format_version"] != 1:
        raise ValueError("Unsupported BatchedReplayBuffer format version")
    lanes = metadata["lanes"]
    index = metadata["episodes_index"]
    storage_cls = get_class_from_full_name(metadata["storage_cls"])
    kwargs = storage_cls._lane_kwargs(dict(storage_kwargs, lanes=lanes, _published_rows=metadata["steps"] * lanes))
    storage = storage_cls.load_from(Path(path) / metadata["storage_path_relative"], space,
                                    capacity=None, read_only=True, multiprocessing=multiprocessing, **kwargs)
    mapped = MappedStorage(storage, lanes, index, steps=metadata["steps"])
    lengths = [sum(length for _, length in episode["runs"]) for episode in index]
    episodes = None
    if "episodes" in metadata:
        if metadata["episodes"]["count"] != len(index):
            raise ValueError("Inconsistent batched episode record count")
        episodes = _load_episode_records(path, metadata["episodes"], backend, device, True)
    return ReplayBuffer.from_written_storage(mapped, metadata["count"], segment_lengths=lengths,
                                             episodes=episodes, cache_path=path, multiprocessing=multiprocessing)
