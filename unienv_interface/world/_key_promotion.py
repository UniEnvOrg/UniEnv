"""Key promotion shared by the stateful and functional combined nodes."""
from typing import Any, Collection, Mapping, Optional, Sequence

from unienv_interface.space import DictSpace


def normalize_promote_keys(
    name: str,
    child_names: Collection[str],
    promote_keys: Optional[Mapping[str, Sequence[str]]],
) -> dict[str, tuple[str, ...]]:
    normalized = {}
    for channel, keys in (promote_keys or {}).items():
        if channel not in ('context', 'observation', 'info'):
            raise ValueError(f"Combined node {name!r}: unknown promote_keys channel {channel!r}.")
        normalized[channel] = tuple(keys)
        for key in normalized[channel]:
            if key in child_names:
                raise ValueError(
                    f"Combined node {name!r}: promoted {channel} key {key!r} "
                    f"collides with child node name {key!r}."
                )
    return normalized


def _find_promotions(
    name: str,
    channel: str,
    keys: Sequence[str],
    children: Mapping[str, Mapping[str, Any]],
    root_name: Optional[str],
    root_keys: Collection[str],
) -> dict[str, set[str]]:
    """Find the keys to move from each child, rejecting ambiguous providers."""
    promotions: dict[str, set[str]] = {}
    for key in keys:
        owners = [child for child, fields in children.items() if key in fields]
        if not owners:
            continue
        if len(owners) > 1:
            raise ValueError(
                f"Combined node {name!r}: promoted {channel} key {key!r} is provided "
                f"by multiple child nodes: {', '.join(map(repr, owners))}."
            )
        child = owners[0]
        if key in root_keys:
            raise ValueError(
                f"Combined node {name!r}: promoted {channel} key {key!r} from child node "
                f"{child!r} collides with a top-level key of root_node {root_name!r}."
            )
        promotions.setdefault(child, set()).add(key)
    return promotions


def find_space_promotions(
    name: str,
    channel: str,
    keys: Sequence[str],
    children: Mapping[str, Any],
    root_name: Optional[str],
    root_space: Any,
) -> dict[str, set[str]]:
    return _find_promotions(
        name, channel, keys,
        {child: space.spaces for child, space in children.items() if isinstance(space, DictSpace)},
        root_name, root_space.spaces.keys() if isinstance(root_space, DictSpace) else (),
    )


def apply_promotions(
    children: Mapping[str, Any], promotions: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Move the selected fields without modifying child mappings or spaces."""
    nested = {}
    promoted = {}
    for child, value in children.items():
        keys = promotions.get(child)
        if keys is None:
            nested[child] = value
            continue
        fields = value.spaces if isinstance(value, DictSpace) else value
        if not isinstance(fields, Mapping) or not keys <= fields.keys():
            raise ValueError(f"Child node {child!r} must return a mapping with promoted keys {sorted(keys)!r}.")
        remaining = {key: field for key, field in fields.items() if key not in keys}
        if remaining:
            nested[child] = (DictSpace(value.backend, remaining, device=value.device, metadata=value.metadata)
                             if isinstance(value, DictSpace) else remaining)
        promoted.update((key, field) for key, field in fields.items() if key in keys)
    return {**nested, **promoted}


def promote_info(
    name: str, keys: Sequence[str], infos: dict[str, Any], root_name: Optional[str],
) -> dict[str, Any]:
    # Unlike context and observation, the root's info is nested under its name.
    promotions = _find_promotions(
        name, 'info', keys,
        {child: info for child, info in infos.items() if child != root_name and isinstance(info, Mapping)},
        root_name, (root_name,) if root_name in infos else (),
    )
    return apply_promotions(infos, promotions) if promotions else infos
