"""Builtin space serialization coverage, independent of remote execution."""

from __future__ import annotations

import json
from typing import Dict, Optional, Sequence, Tuple, TYPE_CHECKING

import numpy as np
import pytest

from unienv_interface.backends import NumpyComputeBackend as B
from unienv_interface.space import spaces
from unienv_interface.space.spaces import (
    BatchedSpace, BinarySpace, BoxSpace, DictSpace, DynamicBoxSpace, GraphSpace,
    TextSpace, TupleSpace, UnionSpace,
)
from unienv_interface.space.space_utils.serialization_utils import (
    SPACE_TYPES, json_to_space, space_to_json,
)

if TYPE_CHECKING:
    from unienv_interface.backends import ComputeBackend


@pytest.fixture(params=["numpy", "pytorch", "jax"])
def backend_device(request: pytest.FixtureRequest) -> Tuple[ComputeBackend, Optional[object]]:
    if request.param == "pytorch":
        pytest.importorskip("torch")
        from unienv_interface.backends.pytorch import PyTorchComputeBackend
        return PyTorchComputeBackend, "cpu"
    if request.param == "jax":
        jax = pytest.importorskip("jax")
        from unienv_interface.backends.jax import JaxComputeBackend
        return JaxComputeBackend, jax.devices("cpu")[0]
    return B, None


def builtin_spaces(backend: ComputeBackend, device: Optional[object]) -> Dict[str, spaces.Space]:
    def box(shape: Sequence[int]) -> BoxSpace:
        return BoxSpace(backend, -np.inf, np.inf, backend.float32, shape=shape, device=device)

    return {
        "BoxSpace": box((2,)),
        "BinarySpace": BinarySpace(backend, (2,), device=device),
        "TextSpace": TextSpace(backend, 16, min_length=2, charset="abc", device=device),
        "DynamicBoxSpace": DynamicBoxSpace(
            backend, -2, backend.from_numpy(np.array([[3, 4]], np.float32), device=device),
            (1, 2), (4, 2), backend.float32, device=device, fill_value=-1),
        "TupleSpace": TupleSpace(backend, [box((1,)), TextSpace(backend, 4, device=device)], device=device),
        "DictSpace": DictSpace(backend, {"value": box((2,))}, device=device),
        "UnionSpace": UnionSpace(backend, [box((2,)), TextSpace(backend, 4, device=device)], device=device),
        "BatchedSpace": BatchedSpace(DictSpace(backend, {"value": box((2,))}, device=device), (3,)),
        "GraphSpace": GraphSpace(backend, box((2,)), edge_feature_space=box((1,)), is_edge=True,
                                 min_nodes=1, max_nodes=4, min_edges=1, max_edges=6,
                                 batch_shape=(2,), device=device),
    }


def test_serialization_registries_cover_all_builtin_spaces() -> None:
    builtin_types = {value for name in spaces.__all__ if isinstance(value := getattr(spaces, name), type)
                     and issubclass(value, spaces.Space) and value is not spaces.Space}
    assert set(space_to_json.registry) - {object} == builtin_types
    assert set(json_to_space.registry) - {object} == builtin_types
    assert set(SPACE_TYPES.values()) == builtin_types
    examples = builtin_spaces(B, None)
    assert set(examples) == set(SPACE_TYPES)
    for name, cls in SPACE_TYPES.items():
        assert type(examples[name]) is cls
        assert space_to_json(examples[name])["type"] == name


@pytest.mark.parametrize("space_name", list(SPACE_TYPES))
def test_builtin_space_roundtrip(backend_device: Tuple[ComputeBackend, Optional[object]], space_name: str) -> None:
    backend, device = backend_device
    source = builtin_spaces(backend, device)[space_name]
    descriptor = space_to_json(source)
    numpy_descriptor = space_to_json(builtin_spaces(B, None)[space_name])
    assert descriptor == numpy_descriptor
    if isinstance(source, TextSpace):
        assert descriptor["charset"] == "abc"
    for payload in (descriptor, json.loads(json.dumps(descriptor))):
        restored = json_to_space(payload, backend, device)
        assert type(restored) is type(source)
        assert restored.backend is backend
        assert restored.device == source.device
        assert space_to_json(restored) == descriptor
        if isinstance(restored, DynamicBoxSpace):
            assert restored.shape_low == (1, 2)
            assert restored.shape_high == (4, 2)
            assert backend.to_numpy(restored._high).dtype == np.float32
            np.testing.assert_array_equal(backend.to_numpy(restored._high), [[3, 4]])
        if isinstance(restored, BatchedSpace):
            assert restored.batch_shape == (3,)
            assert restored.single_space["value"].shape == (2,)


@pytest.mark.parametrize("backend_name", ["numpy", "pytorch"])  # jax: see the strict xfail below
def test_default_dtype_spaces_roundtrip(backend_name: str) -> None:
    if backend_name == "pytorch":
        from unienv_interface.backends.pytorch import PyTorchComputeBackend as backend
    else:
        backend = B
    space = DictSpace(backend, {
        "f": BoxSpace(backend, 0.0, 1.0, backend.default_floating_dtype, shape=(2,)),
        "i": BoxSpace(backend, 0, 3, backend.default_integer_dtype, shape=(1,)),
    })
    assert json_to_space(json.loads(json.dumps(space_to_json(space))), backend, None) == space


def test_jax_default_float_dtype_serializes() -> None:
    pytest.importorskip("jax")
    from unienv_interface.backends.jax import JaxComputeBackend as J
    for dtype in (J.default_floating_dtype, J.default_integer_dtype):
        space = BoxSpace(J, 0, 1, dtype, shape=(2,))
        assert json_to_space(space_to_json(space), J, None) == space
        assert space == BoxSpace(J, 0, 1, space.dtype, shape=(2,))


@pytest.mark.parametrize("shape", [(), (3, 2), (0, 3)])
@pytest.mark.parametrize("dtype, low, high", [
    ("uint8", 0, 255), ("int32", -2**31, 2**31 - 1),
    ("float32", -0.0, 0.1), ("float64", -float("inf"), float("inf")),
    ("int64", -2**63, 2**63 - 1),
])
def test_scalar_box_rebuild_matches_array_path(backend_device, shape, dtype, low, high, monkeypatch):
    from unienv_interface.space.space_utils import serialization_utils as serialization

    backend, device = backend_device
    original = BoxSpace(B, low, high, np.dtype(dtype), shape=shape, metadata={1: {"unit": "m"}})
    doc = space_to_json(original)
    actual = json_to_space(doc, backend, device)
    monkeypatch.setattr(serialization, "_scalar_box_bounds", lambda *_: None)
    reference = json_to_space(doc, backend, device)
    assert actual == reference
    for attr in ("_low", "_high"):
        result = backend.to_numpy(getattr(actual, attr))
        expected = backend.to_numpy(getattr(reference, attr))
        assert result.dtype == expected.dtype and result.shape == expected.shape
        assert result.tobytes() == expected.tobytes()


def test_invalid_singleton_bounds_still_use_array_validation():
    doc = dict(type="BoxSpace", shape=[2], dtype="float32", low=[[1.0]], high=[[2.0]])
    with pytest.raises(AssertionError, match="not broadcastable"):
        json_to_space(doc, B, None)
