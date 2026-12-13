"""The lane protocol reaches row and sequence leaves through storage composites."""
from unittest.mock import Mock

import numpy as np
import pytest

from unienv_data.storages.dict_storage import DictStorage
from unienv_data.storages.flattened import FlattenedStorage
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_data.storages.transformation import TransformedStorage
from unienv_interface.backends.numpy import NumpyComputeBackend as NP
from unienv_interface.space import BoxSpace, DictSpace
from unienv_interface.transformations import IdentityTransformation

SPACE = BoxSpace(NP, -10., 10., np.float32, shape=(2,))


class NoLanes(HDF5Storage):
    row_order_sensitive = True


def test_reject_sensitive_child_without_lane_protocol(tmp_path):
    with pytest.raises(TypeError, match="NoLanes.*lane support"):
        FlattenedStorage.create(SPACE, NoLanes, cache_path=tmp_path, lanes=2)


def test_composite_lane_routing(tmp_path):
    storage = DictStorage.create(
        DictSpace(NP, {"x": SPACE, "y": SPACE}),
        {"x": FlattenedStorage, "*": TransformedStorage}, lanes=2, cache_path=tmp_path,
        key_kwargs={"x": {"inner_storage_cls": HDF5Storage},
                    "*": {"inner_storage_cls": HDF5Storage, "data_transformation": IdentityTransformation()}},
    )
    children = [s.inner_storage for s in storage.storage_map.values()]
    for child in children:
        child.set = Mock(wraps=child.set)
        child.end_lane_segments = Mock()
        child.discard_lane_segments = Mock()
    for step in range(2):
        x = np.full((2, 2), step, np.float32)
        storage.append_lanes(step, {"x": x, "y": -x}, np.ones(2, bool))
    storage.end_lane_segments([1])
    storage.discard_lane_segments([0])
    for child in children:
        assert len(child) == 4 and child.set.call_count == 2
        assert child.set.call_args.args[0] == slice(2, 4)
        child.end_lane_segments.assert_called_once_with([1])
        child.discard_lane_segments.assert_called_once_with([0])
    np.testing.assert_array_equal(storage.get(slice(2, 4))["y"], -x)
    storage.close()
