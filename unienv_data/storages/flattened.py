from importlib import metadata
from typing import Generic, TypeVar, Generic, Optional, Any, Dict, Tuple, Sequence, Union, List, Iterable, Type

from unienv_interface.space import Space, BoxSpace
from unienv_interface.space.space_utils import batch_utils as sbu, flatten_utils as sfu
from unienv_interface.backends import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.utils.symbol_util import *

from unienv_data.base import SpaceStorage, SegmentWriter, MappedSegmentWriter, BatchT

import numpy as np
import os
import json

class FlattenedStorage(SpaceStorage[
    BatchT,
    BArrayType,
    BDeviceType,
    BDtypeType,
    BRNGType,
]):
    """
    Stores every sample flattened into one 1D `BoxSpace` row of an inner storage (e.g. `PytorchTensorStorage`),
    so a read or write is one row operation on a single array.

    The flat row has one common dtype, promoted from all leaves: mixing uint8 camera images with float32 keys
    stores the images as float32 (4x the memory / disk of uint8, e.g. 1.97 GB instead of 0.49 GB for 10k
    128x128x3 frames) and converts every image on every read and write. Keep images in their own storage
    instead, e.g. a `DictStorage` with a `PytorchTensorStorage` (or `VideoStorage`) per image key, and flatten
    only the low-dimensional keys.
    """
    # ========== Class Attributes ==========
    @classmethod
    def create(
        cls,
        single_instance_space: Space[BatchT, BDeviceType, BDtypeType, BRNGType],
        inner_storage_cls : Type[SpaceStorage[BArrayType, BArrayType, BDeviceType, BDtypeType, BRNGType]],
        *args,
        capacity : Optional[int] = None,
        cache_path : Optional[str] = None,
        multiprocessing : bool = False,
        inner_storage_kwargs : Dict[str, Any] = {},
        **kwargs
    ) -> "FlattenedStorage[BatchT, BArrayType, BDeviceType, BDtypeType, BRNGType]":
        flattened_space = sfu.flatten_space(single_instance_space)
        inner_storage_path = "inner_storage" + (inner_storage_cls.single_file_ext or "")

        if cache_path is not None:
            os.makedirs(cache_path, exist_ok=True)

        _inner_storage_kwargs = kwargs.copy()
        _inner_storage_kwargs.update(inner_storage_kwargs)
        inner_storage = inner_storage_cls.create(
            flattened_space,
            *args,
            cache_path=None if cache_path is None else os.path.join(cache_path, inner_storage_path),
            capacity=capacity,
            multiprocessing=multiprocessing,
            **inner_storage_cls._lane_kwargs(_inner_storage_kwargs)
        )
        return cls(
            single_instance_space,
            inner_storage,
            inner_storage_path,
            cache_filename=cache_path,
        )

    @classmethod
    def load_from(
        cls,
        path : Union[str, os.PathLike],
        single_instance_space : Space[BatchT, BDeviceType, BDtypeType, BRNGType],
        *,
        capacity : Optional[int] = None,
        read_only : bool = True,
        multiprocessing : bool = False,
        **kwargs
    ) -> "FlattenedStorage[BatchT, BArrayType, BDeviceType, BDtypeType, BRNGType]":
        metadata_path = os.path.join(path, "flattened_metadata.json")
        assert os.path.exists(metadata_path), f"Metadata file {metadata_path} does not exist"
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        assert metadata["storage_type"] == __class__.__name__, \
            f"Expected storage type {__class__.__name__}, but found {metadata['storage_type']}"
        inner_storage_cls : Type[SpaceStorage] = get_class_from_full_name(metadata["inner_storage_type"])
        inner_storage_path = metadata["inner_storage_path"]
        flattened_space = sfu.flatten_space(single_instance_space)
        inner_storage = inner_storage_cls.load_from(
            os.path.join(path, inner_storage_path),
            flattened_space,
            capacity=capacity,
            read_only=read_only,
            multiprocessing=multiprocessing,
            **inner_storage_cls._lane_kwargs(kwargs)
        )
        return cls(
            single_instance_space,
            inner_storage,
            inner_storage_path,
            cache_filename=path,
        )

    # ========== Instance Implementations ==========
    single_file_ext = None

    def __init__(
        self,
        single_instance_space: Space[BatchT, BDeviceType, BDtypeType, BRNGType],
        inner_storage : SpaceStorage[
            BArrayType,
            BArrayType,
            BDeviceType,
            BDtypeType,
            BRNGType,
        ],
        inner_storage_path : Union[str, os.PathLike],
        cache_filename : Optional[Union[str, os.PathLike]] = None,
    ):
        super().__init__(single_instance_space)
        assert inner_storage.backend == single_instance_space.backend, \
            f"Inner storage backend {inner_storage.backend} does not match single instance space backend {single_instance_space.backend}"
        assert inner_storage.device == single_instance_space.device, \
            f"Inner storage device {inner_storage.device} does not match single instance space device {single_instance_space.device}"
        assert sfu.flatten_space(single_instance_space) == inner_storage.single_instance_space, \
            f"Inner storage single instance space {inner_storage.single_instance_space} does not match flattened space of single instance space {sfu.flatten_space(single_instance_space)}"

        self._batched_instance_space = sbu.batch_space(single_instance_space, 1)
        self.inner_storage = inner_storage
        self.inner_storage_path = inner_storage_path
        self._cache_filename = cache_filename

    @property
    def cache_filename(self) -> Optional[Union[str, os.PathLike]]:
        return self._cache_filename if self.inner_storage.cache_filename is not None else None

    @property
    def is_mutable(self) -> bool:
        return self.inner_storage.is_mutable

    @property
    def is_multiprocessing_safe(self) -> bool:
        return self.inner_storage.is_multiprocessing_safe

    @property
    def capacity(self) -> Optional[int]:
        return self.inner_storage.capacity
    
    def extend_length(self, length):
        self.inner_storage.extend_length(length)

    def shrink_length(self, length):
        self.inner_storage.shrink_length(length)

    @property
    def has_open_segment(self) -> bool:
        return self.inner_storage.has_open_segment

    @property
    def pending_segment_length(self) -> int:
        return self.inner_storage.pending_segment_length

    _forwards_lanes = True

    def append_lanes(self, step, rows, active):
        converted = sfu.flatten_data(self._batched_instance_space, rows, start_dim=1)
        self.inner_storage.append_lanes(step, converted, active)

    def end_lane_segments(self, lanes):
        self.inner_storage.end_lane_segments(lanes)

    def discard_lane_segments(self, lanes):
        self.inner_storage.discard_lane_segments(lanes)

    def mark_segment_start(self, start_index: int) -> None:
        self.inner_storage.mark_segment_start(start_index)

    def append(self, value) -> None:
        self.inner_storage.append(sfu.flatten_data(self.single_instance_space, value))

    def open_segment_writer(self) -> SegmentWriter:
        return MappedSegmentWriter(
            self,
            self.inner_storage.open_segment_writer(),
            lambda value: sfu.flatten_data(self.single_instance_space, value),
        )

    def mark_segment_end(self) -> None:
        self.inner_storage.mark_segment_end()

    @property
    def _append_rewindable(self) -> bool:
        return self.inner_storage._append_rewindable

    def _rewind_append(self) -> bool:
        return self.inner_storage._rewind_append()

    def abort_segment(self) -> None:
        self.inner_storage.abort_segment()

    def get_segments(self):
        return self.inner_storage.get_segments()
    
    def __len__(self):
        return len(self.inner_storage)
    
    def get_flattened(self, index):
        return self.inner_storage.get(index)

    def get(self, index):
        result = self.inner_storage.get(index)
        if isinstance(index, int):
            result = sfu.unflatten_data(self.single_instance_space, result)
        else:
            result = sfu.unflatten_data(self._batched_instance_space, result, start_dim=1)
        return result
    
    def set_flattened(self, index, value):
        self.inner_storage.set(index, value)

    def set(self, index, value):
        if isinstance(index, int):
            value = sfu.flatten_data(self.single_instance_space, value)
        else:
            value = sfu.flatten_data(self._batched_instance_space, value, start_dim=1)
        self.inner_storage.set(index, value)

    def clear(self):
        self.inner_storage.clear()

    def dumps(self, path):
        metadata = {
            "storage_type": __class__.__name__,
            "inner_storage_type": get_full_class_name(type(self.inner_storage)),
            "inner_storage_path": self.inner_storage_path,
        }
        self.inner_storage.dumps(os.path.join(path, self.inner_storage_path))
        with open(os.path.join(path, "flattened_metadata.json"), "w") as f:
            json.dump(metadata, f)

    def close(self):
        self.inner_storage.close()
