from importlib import metadata
from typing import Generic, TypeVar, Generic, Optional, Any, Dict, Tuple, Sequence, Union, List, Iterable, Type

from unienv_interface.space import Space, BoxSpace
from unienv_interface.space.space_utils import batch_utils as sbu, flatten_utils as sfu
from unienv_interface.backends import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.utils.symbol_util import *
from unienv_interface.transformations import DataTransformation, transformation_to_json, json_to_transformation

from unienv_data.base import SpaceStorage, SegmentWriter, MappedSegmentWriter, BatchT

import numpy as np
import os
import json
import pickle

class TransformedStorage(SpaceStorage[
    BatchT,
    BArrayType,
    BDeviceType,
    BDtypeType,
    BRNGType,
]):
    # ========== Class Attributes ==========
    @classmethod
    def create(
        cls,
        single_instance_space: Space[Any, BDeviceType, BDtypeType, BRNGType],
        inner_storage_cls : Type[SpaceStorage[BArrayType, BArrayType, BDeviceType, BDtypeType, BRNGType]],
        *args,
        data_transformation : DataTransformation,
        capacity : Optional[int] = None,
        cache_path : Optional[str] = None,
        multiprocessing : bool = False,
        inner_storage_kwargs : Dict[str, Any] = {},
        **kwargs
    ) -> "TransformedStorage[BArrayType, BDeviceType, BDtypeType, BRNGType]":
        assert data_transformation.has_inverse, "To transform storages (potentially to save space), you need to use inversible data transformations"
        transformed_space = data_transformation.get_target_space_from_source(single_instance_space)
        inner_storage_path = "transformed_inner_storage" + (inner_storage_cls.single_file_ext or "")

        if cache_path is not None:
            os.makedirs(cache_path, exist_ok=True)

        _inner_storage_kwargs = kwargs.copy()
        _inner_storage_kwargs.update(inner_storage_kwargs)
        inner_storage = inner_storage_cls.create(
            transformed_space,
            *args,
            cache_path=None if cache_path is None else os.path.join(cache_path, inner_storage_path),
            capacity=capacity,
            multiprocessing=multiprocessing,
            **inner_storage_cls._lane_kwargs(_inner_storage_kwargs)
        )
        return cls(
            single_instance_space,
            data_transformation,
            inner_storage,
            inner_storage_path,
            cache_filename=cache_path,
        )

    @classmethod
    def load_from(
        cls,
        path : Union[str, os.PathLike],
        single_instance_space : Space[Any, BDeviceType, BDtypeType, BRNGType],
        *,
        capacity : Optional[int] = None,
        read_only : bool = True,
        multiprocessing : bool = False,
        **kwargs
    ) -> "TransformedStorage[BArrayType, BDeviceType, BDtypeType, BRNGType]":
        metadata_path = os.path.join(path, "transformed_metadata.json")
        assert os.path.exists(metadata_path), f"Metadata file {metadata_path} does not exist"
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        assert metadata["storage_type"] == __class__.__name__, \
            f"Expected storage type {__class__.__name__}, but found {metadata['storage_type']}"
        
        # Try to load transformation from JSON (new format), fall back to pickle (legacy format)
        if "data_transformation" in metadata:
            # New JSON-based serialization - pass source space context
            data_transform = json_to_transformation(
                metadata["data_transformation"],
                source_space=single_instance_space,
            )
        else:
            # Legacy pickle-based format for backward compatibility
            data_transform_path = os.path.join(path, "data_transformation.pkl")
            assert os.path.exists(data_transform_path), \
                f"Transformation file not found: neither JSON in metadata nor pickle at {data_transform_path}"
            with open(data_transform_path, "rb") as f:
                data_transform = pickle.load(f)
        
        assert isinstance(data_transform, DataTransformation)
        transformed_space = data_transform.get_target_space_from_source(single_instance_space)

        inner_storage_cls : Type[SpaceStorage] = get_class_from_full_name(metadata["inner_storage_type"])
        inner_storage_path = metadata["inner_storage_path"]
        inner_storage = inner_storage_cls.load_from(
            os.path.join(path, inner_storage_path),
            transformed_space,
            capacity=capacity,
            read_only=read_only,
            multiprocessing=multiprocessing,
            **inner_storage_cls._lane_kwargs(kwargs)
        )
        return cls(
            single_instance_space,
            data_transform,
            inner_storage,
            inner_storage_path,
            cache_filename=path,
        )

    # ========== Instance Implementations ==========
    single_file_ext = None

    def __init__(
        self,
        single_instance_space: Space[Any, BDeviceType, BDtypeType, BRNGType],
        data_transformation : DataTransformation,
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
        transformed_space = data_transformation.get_target_space_from_source(single_instance_space)

        assert inner_storage.backend == transformed_space.backend, \
            f"Inner storage backend {inner_storage.backend} does not match single instance space backend {single_instance_space.backend}"
        assert inner_storage.device == transformed_space.device, \
            f"Inner storage device {inner_storage.device} does not match single instance space device {single_instance_space.device}"
        assert inner_storage.single_instance_space == transformed_space

        self._transformed_space = transformed_space
        self._batched_transformed_space = sbu.batch_space(transformed_space, 1)
        self._batched_instance_space = sbu.batch_space(single_instance_space, 1)
        self.inner_storage = inner_storage
        self.inner_storage_path = inner_storage_path
        self.data_transformation = data_transformation
        self.inv_data_transformation = data_transformation.direction_inverse(single_instance_space)
        self._cache_filename = cache_filename

    @property
    def cache_filename(self) -> Optional[Union[str, os.PathLike]]:
        return self._cache_filename if self.inner_storage.cache_filename is not None else None
        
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
        converted = self.data_transformation.transform(self._batched_instance_space, rows)
        self.inner_storage.append_lanes(step, converted, active)

    def end_lane_segments(self, lanes):
        self.inner_storage.end_lane_segments(lanes)

    def discard_lane_segments(self, lanes):
        self.inner_storage.discard_lane_segments(lanes)

    def mark_segment_start(self, start_index: int) -> None:
        self.inner_storage.mark_segment_start(start_index)

    def append(self, value) -> None:
        transformed_value = self.data_transformation.transform(self.single_instance_space, value)
        self.inner_storage.append(transformed_value)

    def open_segment_writer(self) -> SegmentWriter:
        return MappedSegmentWriter(
            self,
            self.inner_storage.open_segment_writer(),
            lambda value: self.data_transformation.transform(self.single_instance_space, value),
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
    
    @property
    def is_mutable(self) -> bool:
        return self.inner_storage.is_mutable

    @property
    def is_multiprocessing_safe(self) -> bool:
        return self.inner_storage.is_multiprocessing_safe

    def get_flattened(self, index):
        dat = self.get(index)
        if isinstance(index, int):
            return sfu.flatten_data(self.single_instance_space, dat)
        else:
            return sfu.flatten_data(self._batched_instance_space, dat, start_dim=1)

    def get(self, index):
        result = self.inner_storage.get(index)
        result = self.inv_data_transformation.transform(
            self._transformed_space if isinstance(index, int) else self._batched_transformed_space,
            result
        )
        return result
    
    def set_flattened(self, index, value):
        if isinstance(index, int):
            set_value = sfu.unflatten_data(self.single_instance_space, value)
        else:
            set_value = sfu.unflatten_data(self._batched_instance_space, value, start_dim=1)
        self.set(index, set_value)

    def set(self, index, value):
        transformed_value = self.data_transformation.transform(
            self.single_instance_space if isinstance(index, int) else self._batched_instance_space,
            value
        )
        self.inner_storage.set(index, transformed_value)

    def clear(self):
        self.inner_storage.clear()

    def dumps(self, path):
        metadata = {
            "storage_type": __class__.__name__,
            "inner_storage_type": get_full_class_name(type(self.inner_storage)),
            "inner_storage_path": self.inner_storage_path,
            "data_transformation": transformation_to_json(
                self.data_transformation,
                source_space=self.single_instance_space,
            ),
        }
        self.inner_storage.dumps(os.path.join(path, self.inner_storage_path))
        with open(os.path.join(path, "transformed_metadata.json"), "w") as f:
            json.dump(metadata, f)

    def close(self):
        inner_storage = getattr(self, "inner_storage", None)
        self.inner_storage = None
        if inner_storage is not None:
            inner_storage.close()

    def __del__(self):
        # Only drop the reference on garbage collection; the inner storage
        # closes itself once it is no longer referenced anywhere else.
        self.inner_storage = None
