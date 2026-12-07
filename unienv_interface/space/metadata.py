"""Read-only metadata attached to spaces (see ``Space.metadata``)."""
from collections.abc import Mapping
from typing import Any, Dict, Iterator, List, Optional, Union

import numpy as np

__all__ = [
    "SpaceMetadata",
    "EMPTY_METADATA",
]

_MetadataKey = Union[str, int]

def _freeze(value : Any, path : str) -> Any:
    """Validate ``value`` as JSON data and return an immutable copy of it.

    Mappings become ``SpaceMetadata``, lists / tuples become tuples and numpy scalars
    become the equivalent Python scalars.
    """
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, np.generic) and isinstance(value, (np.bool_, np.integer, np.floating)):
        return value.item()
    if isinstance(value, Mapping):
        return SpaceMetadata._from_items(value, path)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item, f"{path}[{i}]") for i, item in enumerate(value))
    raise TypeError(
        f"Space metadata must be JSON-serializable (None, bool, int, float, str, lists and "
        f"str- or int-keyed mappings of those), but {path} is a {type(value).__name__}: {value!r}"
    )

def _thaw(value : Any) -> Any:
    if isinstance(value, SpaceMetadata):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value

def _has_int_keys(value : Any) -> bool:
    if isinstance(value, dict):
        return any(type(key) is int or _has_int_keys(item) for key, item in value.items())
    if isinstance(value, list):
        return any(_has_int_keys(item) for item in value)
    return False

def _encode_entries(data : Dict[_MetadataKey, Any]) -> List[List[Any]]:
    def encode(value):
        if isinstance(value, dict):
            return {"entries": _encode_entries(value)}
        if isinstance(value, list):
            return [encode(item) for item in value]
        return value

    return [[key, encode(value)] for key, value in data.items()]

def _decode_entries(entries : Any) -> Dict[_MetadataKey, Any]:
    def decode(value):
        if isinstance(value, dict):
            if value.keys() != {"entries"}:
                raise ValueError("Invalid nested space metadata map")
            return _decode_entries(value["entries"])
        if isinstance(value, list):
            return [decode(item) for item in value]
        return value

    if not isinstance(entries, list):
        raise ValueError("Space metadata entries must be a list")
    data = {}
    for pair in entries:
        if not isinstance(pair, list) or len(pair) != 2 or type(pair[0]) not in (str, int):
            raise ValueError("Invalid space metadata [key, value] entry")
        key, value = pair
        if key in data:
            raise ValueError(f"Duplicate space metadata key: {key!r}")
        data[key] = decode(value)
    return data

class SpaceMetadata(Mapping):
    """Immutable mapping describing a space, with string or integer keys at any depth.

    Nested mappings become ``SpaceMetadata`` and lists become tuples. NumPy
    string and integer scalar keys normalize to ``str`` and ``int``; boolean
    keys are not allowed. Compares equal to plain mappings with the same
    content (lists and tuples are interchangeable). ``to_dict()`` returns a
    mutable copy with key types intact; use ``to_json()`` for serialization.
    """
    __slots__ = ("_data",)

    def __init__(self, data : Optional[Mapping[Any, Any]] = None):
        if data is None:
            data = {}
        elif not isinstance(data, Mapping):
            raise TypeError(f"Space metadata must be a mapping, got {type(data).__name__}: {data!r}")
        object.__setattr__(self, "_data", self._freeze_items(data, "metadata"))

    @staticmethod
    def _freeze_items(data : Mapping[Any, Any], path : str) -> Dict[_MetadataKey, Any]:
        frozen = {}
        for key, value in data.items():
            if isinstance(key, str):
                key = str(key)
            elif isinstance(key, (int, np.integer)) and not isinstance(key, bool):
                key = int(key)
            else:
                raise TypeError(
                    f"Space metadata keys must be strings or integers (not bool), "
                    f"but {path} has key {key!r} ({type(key).__name__})"
                )
            frozen[key] = _freeze(value, f"{path}[{key!r}]")
        return frozen

    @classmethod
    def _from_items(cls, data : Mapping[Any, Any], path : str) -> "SpaceMetadata":
        self = object.__new__(cls)
        object.__setattr__(self, "_data", cls._freeze_items(data, path))
        return self

    def __setattr__(self, name, value):
        raise AttributeError("SpaceMetadata is read-only; use `Space.with_metadata` to get a space with other metadata")

    def __delattr__(self, name):
        raise AttributeError("SpaceMetadata is read-only")

    def __getitem__(self, key : _MetadataKey) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[_MetadataKey]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key : object) -> bool:
        return key in self._data

    def get(self, key : _MetadataKey, default : Any = None) -> Any:
        return self._data.get(key, default)

    def __eq__(self, other : object) -> bool:
        if isinstance(other, SpaceMetadata):
            return self._data == other._data
        if isinstance(other, Mapping):
            try:
                return self._data == SpaceMetadata(other)._data
            except TypeError:
                return False
        return NotImplemented

    def __ne__(self, other : object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return hash(frozenset(self._data.items()))

    def __repr__(self) -> str:
        return f"SpaceMetadata({self.to_dict()!r})"

    def __bool__(self) -> bool:
        return len(self._data) > 0

    def to_dict(self) -> Dict[_MetadataKey, Any]:
        """Return a mutable ``dict`` / ``list`` copy, preserving integer keys."""
        return {key: _thaw(value) for key, value in self._data.items()}

    def to_json(self) -> Union[Dict[str, Any], List[List[Any]]]:
        """Return a JSON representation preserving key types.

        String-only maps retain the plain object format. If any key is an
        integer, the outer map is a list of ``[key, value]`` pairs and nested
        maps are ``{"entries": [...]}`` objects. Lists remain lists, so no
        string key is reserved in the metadata itself.
        """
        data = self.to_dict()
        return _encode_entries(data) if _has_int_keys(data) else data

    @classmethod
    def from_json(cls, data : Union[Dict[str, Any], List[List[Any]]]) -> "SpaceMetadata":
        """Decode the output of :meth:`to_json`, including ordinary string-keyed objects."""
        return cls(_decode_entries(data) if isinstance(data, list) else data)

    # Immutable: copies can share the instance
    def __copy__(self) -> "SpaceMetadata":
        return self

    def __deepcopy__(self, memo) -> "SpaceMetadata":
        return self

    def __reduce__(self):
        return (SpaceMetadata, (self.to_dict(),))

EMPTY_METADATA = SpaceMetadata()

def coerce_metadata(metadata : Optional[Mapping[Any, Any]]) -> SpaceMetadata:
    """``metadata`` as a ``SpaceMetadata`` (validated and copied unless it already is one)."""
    if metadata is None:
        return EMPTY_METADATA
    if type(metadata) is not SpaceMetadata:
        metadata = SpaceMetadata(metadata)
    return metadata if len(metadata) > 0 else EMPTY_METADATA
