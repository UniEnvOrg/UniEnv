import typing
from copy import deepcopy
from functools import singledispatch
from typing import Optional, Any, Iterable, Iterator
import numpy as np
from unienv_interface.backends import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.backends.numpy import NumpyComputeBackend
from unienv_interface.backends import serialization as bsu
from unienv_interface.space.metadata import SpaceMetadata
from unienv_interface.space.spaces import *
from unienv_interface.space.spaces.box import _bounds_to_numpy, _fit_integer_bounds

__all__ = [
    "space_to_json",
    "json_to_space",
]

SPACE_TYPES: typing.Dict[str, typing.Type[Space]] = {
    "BoxSpace": BoxSpace,
    "BinarySpace": BinarySpace,
    "DynamicBoxSpace": DynamicBoxSpace,
    "TupleSpace": TupleSpace,
    "DictSpace": DictSpace,
    "TextSpace": TextSpace,
    "GraphSpace": GraphSpace,
    "UnionSpace": UnionSpace,
    "BatchedSpace": BatchedSpace,
}

def _with_metadata(space : Space, json_data : typing.Dict[str, Any]) -> typing.Dict[str, Any]:
    """Add the metadata, preserving the legacy object format for string-only maps."""
    if space.metadata:
        metadata = space.metadata.to_json()
        json_data["metadata_entries" if isinstance(metadata, list) else "metadata"] = metadata
    return json_data

def _bounds_from_json(
    values : Any,
    dtype_str : str,
    map_backend : ComputeBackend,
    new_dtype : Any,
    map_device : Optional[BDeviceType],
) -> Any:
    """Box bounds stored by ``space_to_json`` as an array of ``map_backend`` with dtype ``new_dtype``.

    Integer bounds are clipped into the range of the dtype ``map_backend`` stores them
    as (JAX without x64 keeps int64 as int32); floating bounds go through a numpy
    dtype that holds them exactly (numpy has no bfloat16).
    """
    try:
        np_dtype = bsu.deserialize_dtype(NumpyComputeBackend, dtype_str)
    except ValueError:
        np_dtype = None
    if np_dtype is not None and np.issubdtype(np_dtype, np.integer):
        array = _fit_integer_bounds(map_backend, np.array(values, dtype=np_dtype))
    else:
        if np_dtype is None or np_dtype.name not in ("float16", "float32", "float64"):
            np_dtype = np.float32 if dtype_str in ("bfloat16", "float16") else np.float64
        array = np.array(values, dtype=np_dtype)
    bound = map_backend.from_numpy(array, dtype=new_dtype, device=map_device)
    return map_backend.astype(bound, new_dtype)  # ``from_numpy`` may ignore ``dtype`` (numpy backend)

def _metadata_from_json(json_data : typing.Dict[str, Any]) -> Optional[SpaceMetadata]:
    """The metadata stored by ``space_to_json`` (``None`` if absent)."""
    if "metadata_entries" in json_data:
        entries = json_data["metadata_entries"]
        if "metadata" in json_data or not isinstance(entries, list):
            raise ValueError("Invalid space metadata_entries field")
        return SpaceMetadata.from_json(entries)
    metadata = json_data.get("metadata")
    return SpaceMetadata(metadata) if metadata is not None else None

@singledispatch
def space_to_json(space : Space) -> typing.Dict[str, Any]:
    """
    Serialize a Space to a JSON-compatible dictionary.

    Metadata is omitted when empty. String-only metadata uses the legacy
    ``"metadata"`` object; metadata with integer keys uses ``"metadata_entries"``
    (see :meth:`SpaceMetadata.to_json`). This applies to nested spaces too.
    
    Args:
        space (Space): The space to serialize.
    
    Returns:
        dict: A JSON-compatible representation of the space.
    """
    raise NotImplementedError(f"Serialization for {type(space)} is not implemented.")

@singledispatch
def json_to_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> Space:
    """
    Deserialize a JSON-compatible dictionary into a ``Space`` instance.

    Args:
        json_data (dict): JSON-compatible space payload produced by
            :func:`space_to_json`.
        map_backend (ComputeBackend): Backend used to reconstruct backend-owned
            arrays and dtypes in the returned space.
        map_device (Optional[BDeviceType]): Optional device on which to place
            backend arrays created during deserialization.

    Returns:
        Space: The deserialized space.
    """
    type = json_data.get("type")
    if type not in SPACE_TYPES:
        raise ValueError(f"Unknown space type: {type}")
    space_class = SPACE_TYPES[type]
    if space_class not in json_to_space.registry:
        raise NotImplementedError(f"Deserialization for {space_class} is not implemented.")
    return json_to_space.dispatch(space_class)(json_data, map_backend, map_device)

@space_to_json.register(BoxSpace)
def _box_space_to_json(space: BoxSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "BoxSpace",
        "shape": space.shape,
        "low": _bounds_to_numpy(space.backend, space._low).tolist(),
        "high": _bounds_to_numpy(space.backend, space._high).tolist(),
        "dtype": bsu.serialize_dtype(space.backend, space.dtype),
        "shape": space.shape,
    })

_SMALL_INTEGER_LIMITS = {
    "int8": (-128, 127), "uint8": (0, 255),
    "int16": (-32768, 32767), "int32": (-2**31, 2**31 - 1),
}
_FLOAT32_MAX = float(np.finfo(np.float32).max)


def _singleton_bound(value: Any, ndim: int) -> Any:
    while type(value) is list and len(value) == 1 and ndim:
        value = value[0]
        ndim -= 1
    return value


def _scalar_box_bounds(low: Any, high: Any, dtype: str, shape: Any, backend: ComputeBackend):
    # Only bypass conversion for singleton bounds that cast as before on all
    # built-in backends. Other documents retain the array path (incl. clipping
    # narrowed ints and validation of malformed/NaN/non-broadcastable bounds).
    limits = _SMALL_INTEGER_LIMITS.get(dtype)
    if (limits is None and dtype not in ("float32", "float64")) or type(shape) not in (list, tuple):
        return None
    if bsu._dtype_context(backend) is None:
        return None
    low, high = _singleton_bound(low, len(shape)), _singleton_bound(high, len(shape))
    if limits is not None:
        if type(low) is int and type(high) is int and limits[0] <= low <= high <= limits[1]:
            return low, high
    elif type(low) is float and type(high) is float and low <= high:
        # Avoid changing overflow handling; literal infinities are exact.
        if all(abs(x) <= _FLOAT32_MAX or abs(x) == np.inf for x in (low, high)):
            return low, high
    return None


@json_to_space.register(BoxSpace)
def _json_to_box_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> BoxSpace:
    name = json_data["dtype"]
    new_dtype = bsu.deserialize_dtype(map_backend, name)
    low = json_data["low"]
    bounds = _scalar_box_bounds(low, json_data.get("high"), name, json_data.get("shape"), map_backend)
    if bounds is None:
        low = _bounds_from_json(low, name, map_backend, new_dtype, map_device)
        high = _bounds_from_json(json_data["high"], name, map_backend, new_dtype, map_device)
    else:
        low, high = bounds
    return BoxSpace(
        map_backend,
        low=low,
        high=high,
        shape=json_data["shape"],
        dtype=new_dtype,
        device=map_device,
        metadata=_metadata_from_json(json_data),
    )

@space_to_json.register(BinarySpace)
def _binary_space_to_json(space: BinarySpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "BinarySpace",
        "shape": space.shape,
        "dtype": bsu.serialize_dtype(space.backend, space.dtype),
    })

@json_to_space.register(BinarySpace)
def _json_to_binary_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> BinarySpace:
    return BinarySpace(
        map_backend,
        shape=json_data["shape"],
        dtype=bsu.deserialize_dtype(map_backend, json_data["dtype"]),
        device=map_device,
        metadata=_metadata_from_json(json_data),
    )

@space_to_json.register(DynamicBoxSpace)
def _dynamic_box_space_to_json(space: DynamicBoxSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "DynamicBoxSpace",
        "low": _bounds_to_numpy(space.backend, space._low).tolist(),
        "high": _bounds_to_numpy(space.backend, space._high).tolist(),
        "shape_low": space.shape_low,
        "shape_high": space.shape_high,
        "dtype": bsu.serialize_dtype(space.backend, space.dtype),
        "fill_value": space.fill_value
    })

@json_to_space.register(DynamicBoxSpace)
def _json_to_dynamic_box_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> DynamicBoxSpace:
    new_dtype = bsu.deserialize_dtype(map_backend, json_data["dtype"])

    low = _bounds_from_json(json_data["low"], json_data["dtype"], map_backend, new_dtype, map_device)
    high = _bounds_from_json(json_data["high"], json_data["dtype"], map_backend, new_dtype, map_device)
    return DynamicBoxSpace(
        map_backend,
        low=low,
        high=high,
        shape_low=json_data["shape_low"],
        shape_high=json_data["shape_high"],
        dtype=new_dtype,
        device=map_device,
        fill_value=json_data["fill_value"],
        metadata=_metadata_from_json(json_data),
    )

@space_to_json.register(TupleSpace)
def _tuple_space_to_json(space: TupleSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "TupleSpace",
        "spaces": [space_to_json(s) for s in space.spaces],
    })

@json_to_space.register(TupleSpace)
def _json_to_tuple_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> TupleSpace:
    spaces = [json_to_space(s, map_backend, map_device) for s in json_data["spaces"]]
    return TupleSpace(map_backend, spaces, device=map_device, metadata=_metadata_from_json(json_data))

@space_to_json.register(DictSpace)
def _dict_space_to_json(space: DictSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "DictSpace",
        "spaces": {k: space_to_json(v) for k, v in space.spaces.items()},
    })

@json_to_space.register(DictSpace)
def _json_to_dict_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> DictSpace:
    spaces = {k: json_to_space(v, map_backend, map_device) for k, v in json_data["spaces"].items()}
    return DictSpace(map_backend, spaces, device=map_device, metadata=_metadata_from_json(json_data))

@space_to_json.register(TextSpace)
def _text_space_to_json(space: TextSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "TextSpace",
        "min_length": space.min_length,
        "max_length": space.max_length,
        "charset": "".join(sorted(space.charset)) if space.charset is not None else None,
    })

@json_to_space.register(TextSpace)
def _json_to_text_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> TextSpace:
    return TextSpace(
        map_backend,
        max_length=json_data['max_length'],
        min_length=json_data['min_length'],
        charset=json_data.get("charset", None),
        device=map_device,
        metadata=_metadata_from_json(json_data),
    )

@space_to_json.register(GraphSpace)
def _graph_space_to_json(space: GraphSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "GraphSpace",
        "max_nodes": space.max_nodes,
        "min_nodes": space.min_nodes,
        "max_edges": space.max_edges,
        "min_edges": space.min_edges,
        "is_edge": space.is_edge,
        "node_feature_space": space_to_json(space.node_feature_space),
        "edge_feature_space": space_to_json(space.edge_feature_space) if space.edge_feature_space is not None else None,
        "batch_shape": space.batch_shape,
    })

@json_to_space.register(GraphSpace)
def _json_to_graph_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> GraphSpace:
    node_feature_space = json_to_space(json_data["node_feature_space"], map_backend, map_device)
    edge_feature_space = None
    if json_data["edge_feature_space"] is not None:
        edge_feature_space = json_to_space(json_data["edge_feature_space"], map_backend, map_device)

    return GraphSpace(
        map_backend,
        node_feature_space=node_feature_space,
        edge_feature_space=edge_feature_space,
        is_edge=json_data['is_edge'],
        min_nodes=json_data['min_nodes'],
        max_nodes=json_data.get('max_nodes', None),
        min_edges=json_data['min_edges'],
        max_edges=json_data.get('max_edges', None),
        batch_shape=json_data.get("batch_shape", ()),
        device=map_device,
        metadata=_metadata_from_json(json_data),
    )

@space_to_json.register(UnionSpace)
def _union_space_to_json(space: UnionSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "UnionSpace",
        "spaces": [space_to_json(s) for s in space.spaces],
    })

@json_to_space.register(UnionSpace)
def _json_to_union_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> UnionSpace:
    spaces = [json_to_space(s, map_backend, map_device) for s in json_data["spaces"]]
    return UnionSpace(map_backend, spaces, device=map_device, metadata=_metadata_from_json(json_data))

@space_to_json.register(BatchedSpace)
def _batched_space_to_json(space: BatchedSpace) -> typing.Dict[str, Any]:
    return _with_metadata(space, {
        "type": "BatchedSpace",
        "single_space": space_to_json(space.single_space),
        "batch_shape": space.batch_shape,
    })

@json_to_space.register(BatchedSpace)
def _json_to_batched_space(json_data: typing.Dict[str, Any], map_backend: ComputeBackend, map_device: Optional[BDeviceType]) -> BatchedSpace:
    single_space = json_to_space(json_data["single_space"], map_backend, map_device)
    return BatchedSpace(
        single_space,
        batch_shape=json_data["batch_shape"],
        metadata=_metadata_from_json(json_data),
    )
