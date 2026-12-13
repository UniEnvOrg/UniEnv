from importlib import metadata
from typing import Generic, TypeVar, Generic, Optional, Any, Dict, Tuple, Sequence, Union, List, Iterable, Type, Callable, Mapping

from unienv_interface.space import Space, DictSpace
from unienv_interface.space.space_utils import batch_utils as sbu, flatten_utils as sfu
from unienv_interface.backends import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.utils.symbol_util import *

from unienv_data._atomic import atomic_write
from unienv_data.base import SpaceStorage, SegmentWriter, BatchT

import numpy as np
import os
import json


def _merge_nested_mappings(
    primary: Mapping[str, Any],
    secondary: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Merge secondary into primary without clobbering explicitly matched keys."""
    merged: Dict[str, Any] = dict(primary)
    for merge_key, merge_value in secondary.items():
        if (
            merge_key in merged
            and isinstance(merged[merge_key], Mapping)
            and isinstance(merge_value, Mapping)
        ):
            merged[merge_key] = _merge_nested_mappings(merged[merge_key], merge_value)
        elif merge_key not in merged:
            merged[merge_key] = merge_value
    return merged

def map_transform(
    data : Dict[str, Any],
    value_map : Dict[str, Any],
    fn : Callable[[str, Any, Any], Any], # (str, data, value_map) -> transformed data
    prefix : str = "",
    nested_separator : str = '/',
) -> Tuple[
    Dict[str, Any], # Transformed data
    Dict[str, Any], # Residual data
]:
    transformed_data = {}
    residual_data = {}
    for key, value in data.items() if isinstance(data, Mapping) else data.spaces.items():
        full_key = prefix + key
        if full_key in value_map:
            transformed_data[key] = fn(full_key, value, value_map[full_key])
        elif isinstance(value, Mapping) or isinstance(value, DictSpace):
            sub_transformed, sub_residual = map_transform(
                value,
                value_map,
                fn,
                prefix=full_key + nested_separator,
                nested_separator=nested_separator,
            )
            if len(sub_transformed) > 0:
                transformed_data[key] = sub_transformed
            if len(sub_residual) > 0:
                residual_data[key] = sub_residual
        else:
            residual_data[key] = value
    if len(residual_data) > 0 and (prefix + "*") in value_map:
        residual_transformed = fn(prefix + "*", residual_data, value_map[prefix + "*"])
        if isinstance(residual_transformed, Mapping) or isinstance(residual_transformed, DictSpace):
            for key, value in residual_transformed.items():
                if key in transformed_data and isinstance(transformed_data[key], Mapping) and isinstance(value, Mapping):
                    transformed_data[key] = _merge_nested_mappings(transformed_data[key], value)
                elif key not in transformed_data:
                    transformed_data[key] = value
        residual_data = {}
    return transformed_data, residual_data

def get_chained_residual_space(
    space : DictSpace[BDeviceType, BDtypeType, BRNGType],
    all_keys : List[str],
    prefix : str = "",
    nested_separator : str = '/',
) -> Optional[DictSpace[BDeviceType, BDtypeType, BRNGType]]:
    residual_spaces = {}

    # A nested residual key (e.g. "obs/*") owns everything left over below its
    # prefix, so an outer residual key must not claim that subtree as well.
    if (prefix + "*") in all_keys:
        return DictSpace(
            space.backend,
            {},
            device=space.device,
            metadata=space.metadata,
        )

    for key, subspace in space.spaces.items():
        full_key = prefix + key
        if full_key in all_keys:
            continue
        elif isinstance(subspace, DictSpace):
            sub_residual = get_chained_residual_space(
                subspace,
                all_keys,
                prefix=full_key + nested_separator,
                nested_separator=nested_separator,
            )
            if sub_residual is not None and len(sub_residual.spaces) > 0:
                residual_spaces[key] = sub_residual
        else:
            residual_spaces[key] = subspace
    
    if len(residual_spaces) == 0:
        return None

    return DictSpace(
        space.backend,
        residual_spaces,
        device=space.device,
        metadata=space.metadata,
    )

def get_chained_space(
    space : DictSpace[BDeviceType, BDtypeType, BRNGType],
    key_chain : str,
    all_keys : List[str],
    nested_separator : str = '/',
) -> Optional[Space[Any, BDeviceType, BDtypeType, BRNGType]]:
    if key_chain.endswith("*"):
        prefix = key_chain[:-1]
        subspace = get_chained_residual_space(
            get_chained_space(
                space,
                prefix,
                all_keys,
                nested_separator=nested_separator,
            ) if len(prefix) > 0 else space,
            [key for key in all_keys if key != key_chain],
            prefix=prefix,
            nested_separator=nested_separator,
        )
        return subspace
    key_chain = key_chain.split(nested_separator)
    current_space : Space[Any, BDeviceType, BDtypeType, BRNGType]
    current_space = space
    for key in key_chain:
        if len(key) == 0:
            continue
        if not isinstance(current_space, DictSpace) or key not in current_space.spaces:
            return None
        current_space = current_space.spaces[key]
    return current_space

class DictStorage(SpaceStorage[
    Dict[str, Any],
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
        storage_cls_map : Dict[
            str,
            Type[SpaceStorage],
        ],
        *args,
        capacity : Optional[int] = None,
        cache_path : Optional[str] = None,
        multiprocessing : bool = False,
        key_kwargs : Dict[str, Any] = {},
        type_kwargs : Dict[Type[SpaceStorage[Any, BArrayType, BDeviceType, BDtypeType, BRNGType]], Dict[str, Any]] = {},
        nested_separator : str = '/',
        **kwargs
    ) -> "DictStorage[BArrayType, BDeviceType, BDtypeType, BRNGType]":
        if cache_path is not None:
            os.makedirs(cache_path, exist_ok=True)

        storage_map = {}
        all_keys = list(storage_cls_map.keys())
        for key, sub_storage_cls in storage_cls_map.items():
            sub_storage_path = key.replace(nested_separator, ".").replace("*", "_default") + (sub_storage_cls.single_file_ext or "")
            subspace = get_chained_space(single_instance_space, key, all_keys, nested_separator=nested_separator)
            if subspace is None:
                continue
            sub_kwargs = kwargs.copy()
            if sub_storage_cls in type_kwargs:
                sub_kwargs.update(type_kwargs[sub_storage_cls])
            if key in key_kwargs:
                sub_kwargs.update(key_kwargs[key])
            storage_map[key] = sub_storage_cls.create(
                subspace,
                *args,
                cache_path=None if cache_path is None else os.path.join(cache_path, sub_storage_path),
                capacity=capacity,
                multiprocessing=multiprocessing,
                **sub_storage_cls._lane_kwargs(sub_kwargs)
            )

        return cls(
            single_instance_space,
            storage_map,
            cache_filename=cache_path,
            nested_separator=nested_separator,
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
        key_kwargs : Dict[str, Any] = {},
        type_kwargs : Dict[Type[SpaceStorage[Any, BArrayType, BDeviceType, BDtypeType, BRNGType]], Dict[str, Any]] = {},
        **kwargs
    ) -> "DictStorage[BArrayType, BDeviceType, BDtypeType, BRNGType]":
        metadata_path = os.path.join(path, "dict_storage_metadata.json")
        assert os.path.exists(metadata_path), f"Metadata file {metadata_path} does not exist"
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        assert metadata["storage_type"] == __class__.__name__, \
            f"Expected storage type {__class__.__name__}, but found {metadata['storage_type']}"
        
        nested_separator = metadata.get("nested_separator", '/')
        storage_map_metadata = metadata["storage_map"]
        storage_map = {}

        all_keys = list(storage_map_metadata.keys())
        for key, storage_meta in storage_map_metadata.items():
            storage_cls : Type[SpaceStorage] = get_class_from_full_name(storage_meta["type"])
            storage_path = storage_meta["path"]
            
            subspace = get_chained_space(single_instance_space, key, all_keys, nested_separator=nested_separator)
            if subspace is None:
                continue

            sub_kwargs = kwargs.copy()
            if storage_cls in type_kwargs:
                sub_kwargs.update(type_kwargs[storage_cls])
            if key in key_kwargs:
                sub_kwargs.update(key_kwargs[key])
            storage_map[key] = storage_cls.load_from(
                os.path.join(path, storage_path),
                subspace,
                capacity=capacity,
                read_only=read_only,
                multiprocessing=multiprocessing,
                **storage_cls._lane_kwargs(sub_kwargs)
            )

        return cls(
            single_instance_space,
            storage_map,
            _published_rows=kwargs.get("_published_rows") if read_only and kwargs.get("lanes") else None,
            cache_filename=path,
            nested_separator=nested_separator,
        )

    # ========== Instance Implementations ==========
    single_file_ext = None

    def __init__(
        self,
        single_instance_space: DictSpace[BDeviceType, BDtypeType, BRNGType],
        storage_map : Dict[
            str,
            SpaceStorage[
                BArrayType,
                BArrayType,
                BDeviceType,
                BDtypeType,
                BRNGType,
            ],
        ],
        cache_filename: Optional[Union[str, os.PathLike]] = None,
        nested_separator : str = '/',
        *,
        _published_rows: Optional[int] = None,
    ):
        assert len(storage_map) > 0, "Storage map cannot be empty"
        first_storage = next(iter(storage_map.values()))
        init_capacity = first_storage.capacity
        init_len = len(first_storage)
        for key, storage in storage_map.items():
            assert storage.capacity == init_capacity, \
                f"All storages must have the same capacity, but storage {key} has capacity {storage.capacity} while first storage has capacity {init_capacity}"
            if _published_rows is None:
                assert len(storage) == init_len, \
                    f"All storages must have the same length, but storage {key} has length {len(storage)} while first storage has length {init_len}"
            elif len(storage) < _published_rows:
                raise ValueError(f"Storage {key} is shorter than the published batched replay")
        # A later, interrupted dump can leave a longer physical tail in some
        # children. A read-only batched view needs only the last published prefix.
        self._published_rows = _published_rows

        super().__init__(single_instance_space)
        self._batched_instance_space = sbu.batch_space(single_instance_space, 1)
        self.storage_map = storage_map
        self.nested_separator = nested_separator
        self._cache_filename = cache_filename if all(
            storage.cache_filename is not None for storage in storage_map.values()
        ) else None

    @property
    def cache_filename(self) -> Optional[Union[str, os.PathLike]]:
        return self._cache_filename

    @property
    def is_mutable(self) -> bool:
        return all(storage.is_mutable for storage in self.storage_map.values())

    @property
    def is_multiprocessing_safe(self) -> bool:
        return all(storage.is_multiprocessing_safe for storage in self.storage_map.values())

    @property
    def capacity(self) -> Optional[int]:
        return next(iter(self.storage_map.values())).capacity
    
    def extend_length(self, length):
        for storage in self.storage_map.values():
            storage.extend_length(length)

    def shrink_length(self, length):
        for storage in self.storage_map.values():
            storage.shrink_length(length)

    @property
    def has_open_segment(self) -> bool:
        open_states = {storage.has_open_segment for storage in self.storage_map.values()}
        assert len(open_states) <= 1, f"DictStorage children have inconsistent open-segment states: {open_states}"
        return next(iter(open_states)) if open_states else False

    @property
    def pending_segment_length(self) -> int:
        # Children that write appended samples through report 0, while buffering children (e.g. VideoStorage)
        # report the samples they still hold back, so a mixed map legitimately disagrees. The largest value is
        # what callers need: it is the number of appended samples not yet committed by every child (the
        # ReplayBuffer compares it with the capacity to decide when an over-long segment must be closed).
        return max((storage.pending_segment_length for storage in self.storage_map.values()), default=0)

    _forwards_lanes = True

    def append_lanes(self, step, rows, active):
        _, residual = map_transform(
            rows, self.storage_map,
            lambda key, data, storage: storage.append_lanes(step, data, active),
            nested_separator=self.nested_separator,
        )
        assert not residual, f"Some spaces do not have corresponding storage: {residual}"

    def end_lane_segments(self, lanes):
        for storage in self.storage_map.values():
            storage.end_lane_segments(lanes)

    def discard_lane_segments(self, lanes):
        for storage in self.storage_map.values():
            storage.discard_lane_segments(lanes)

    def mark_segment_start(self, start_index: int) -> None:
        for storage in self.storage_map.values():
            storage.mark_segment_start(start_index)

    @property
    def _append_rewindable(self) -> bool:
        return all(storage._append_rewindable for storage in self.storage_map.values())

    def _rewind_append(self) -> bool:
        return all([storage._rewind_append() for storage in self.storage_map.values()])

    def append(self, value) -> None:
        jobs = []
        _, residual = map_transform(
            value,
            self.storage_map,
            lambda key, data, storage: jobs.append((storage, data)),
            nested_separator=self.nested_separator,
        )
        assert len(residual) == 0, f"Some spaces do not have corresponding storage: {residual}"
        # The children must stay in step: if one rejects the sample, the children that already took it are
        # rewound. Children whose appends cannot be undone (e.g. video encoders) go last, so a sample they
        # reject is taken back from every other child and the open segment survives.
        jobs.sort(key=lambda job: not job[0]._append_rewindable)
        appended = []
        for storage, data in jobs:
            try:
                storage.append(data)
            except Exception as e:
                rewound = all([child._rewind_append() for child in reversed(appended)])
                try:
                    consistent = len({child.has_open_segment for child in self.storage_map.values()}) <= 1
                except Exception:
                    consistent = False
                if rewound and consistent:
                    raise
                # Some child kept (or lost) part of the segment: drop it everywhere rather than leave the
                # children out of step with each other
                self.abort_segment()
                raise RuntimeError(
                    "DictStorage.append failed in one child after other children took the sample; "
                    "the open segment was aborted in every child"
                ) from e
            appended.append(storage)

    def mark_segment_end(self) -> None:
        for storage in self.storage_map.values():
            storage.mark_segment_end()

    def open_segment_writer(self) -> SegmentWriter:
        return _DictSegmentWriter(self)

    def abort_segment(self) -> None:
        for storage in self.storage_map.values():
            storage.abort_segment()

    def get_segments(self):
        reference_segments = None
        for storage in self.storage_map.values():
            child_segments = storage.get_segments()
            if child_segments is None:
                continue
            child_segments = list(child_segments)
            if reference_segments is None:
                reference_segments = child_segments
            else:
                assert reference_segments == child_segments, (
                    f"DictStorage children returned mismatched segment lists: {reference_segments} vs {child_segments}"
                )
        return reference_segments

    def __len__(self):
        if self._published_rows is not None:
            return self._published_rows
        return len(next(iter(self.storage_map.values())))

    def get_flattened(self, index):
        unflat_data = self.get(index)
        if isinstance(index, int):
            flat_data = sfu.flatten_data(self.single_instance_space, unflat_data)
        else:
            flat_data = sfu.flatten_data(self._batched_instance_space, unflat_data, start_dim=1)
        return flat_data

    def get(self, index):
        result, residual = map_transform(
            self.single_instance_space,
            self.storage_map,
            lambda key, space, storage: storage.get(index),
            nested_separator=self.nested_separator,
        )
        assert len(residual) == 0, f"Some spaces do not have corresponding storage: {residual}"
        return result
    
    def set_flattened(self, index, value):
        if isinstance(index, int):
            unflat_data = sfu.unflatten_data(self.single_instance_space, value)
        else:
            unflat_data = sfu.unflatten_data(self._batched_instance_space, value, start_dim=1)
        self.set(index, unflat_data)

    def set(self, index, value):
        _, residual = map_transform(
            value,
            self.storage_map,
            lambda key, data, storage: storage.set(index, data),
            nested_separator=self.nested_separator,
        )
        assert len(residual) == 0, f"Some spaces do not have corresponding storage: {residual}"

    def get_subspace_by_key(
        self,
        key: str,
    ) -> Space[Any, BDeviceType, BDtypeType, BRNGType]:
        return get_chained_space(
            self.single_instance_space,
            key,
            list(self.storage_map.keys()),
            nested_separator=self.nested_separator,
        )

    def get_column(self, nested_keys : Sequence[str]) -> "SpaceStorage[Any, BDeviceType, BDtypeType, BRNGType]":
        direct_key = self.nested_separator.join(nested_keys)
        if direct_key in self.storage_map:
            return self.storage_map[direct_key]
        else:
            raise KeyError(f"Sub-storage with key '{direct_key}' not found in DictStorage, and nested access is not supported yet for get_column in DictStorage")

    def clear(self):
        for storage in self.storage_map.values():
            storage.clear()

    def dumps(self, path):
        os.makedirs(path, exist_ok=True)

        storage_map_metadata = {}
        for key, storage in self.storage_map.items():
            sub_storage_path = key.replace(self.nested_separator, ".").replace("*", "_default") + (storage.single_file_ext or "")
            storage_map_metadata[key] = {
                "type": get_full_class_name(type(storage)),
                "path": sub_storage_path,
            }
            storage.dumps(os.path.join(path, sub_storage_path))
        
        metadata = {
            "storage_type": __class__.__name__,
            "storage_map": storage_map_metadata,
            "nested_separator": self.nested_separator,
        }
        with atomic_write(os.path.join(path, "dict_storage_metadata.json")) as f:
            json.dump(metadata, f)

    def close(self):
        storage_map = getattr(self, "storage_map", {})
        self.storage_map = {}
        for storage in storage_map.values():
            storage.close()

    def __del__(self):
        # Only drop the references on garbage collection: children may still be
        # in use through `get_column` views and close themselves once collected.
        self.storage_map = {}


class _DictSegmentWriter(SegmentWriter):
    """One segment writer per child storage; appended samples are split by key like `DictStorage.append()`."""

    def __init__(self, storage : DictStorage):
        super().__init__(storage)
        self.writers = {key: child.open_segment_writer() for key, child in storage.storage_map.items()}

    def _append(self, value) -> None:
        _, residual = map_transform(
            value,
            self.writers,
            lambda key, data, writer: writer.append(data),
            nested_separator=self.storage.nested_separator,
        )
        assert len(residual) == 0, f"Some spaces do not have corresponding storage: {residual}"

    def _finish(self) -> None:
        for writer in self.writers.values():
            writer.finish()

    def commit(self, start_index : int) -> None:
        self.finish()
        for writer in self.writers.values():
            writer.commit(start_index)

    def abort(self) -> None:
        for writer in self.writers.values():
            writer.abort()
