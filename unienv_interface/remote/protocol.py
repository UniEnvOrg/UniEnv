"""Protocol constants shared by client and server.

Request:   ``[id, target, method, args, kwargs]`` (``target == ""`` for protocol calls)
Response:  ``[id, OK, value]`` or ``[id, OK, value, updates]``; ``[id, ERROR, [type, message, traceback]]``
Event:     ``[subscription, EVENT, [kind, sequence, value]]``
"""

from typing import Dict, FrozenSet, Tuple

PROTOCOL_VERSION: int = 2
LOSSLESS_CODEC = "zstd-shuffle-v1"
# This hello token opts into link reports. Both modes use LOSSLESS_CODEC on
# array tags, but a pre-adaptive peer must not mistake an auto offer for always.
ADAPTIVE_CODEC = "zstd-shuffle-adaptive-v1"
DECODE_QUEUE_VERSION = 2  # accepts null for unlimited admission waits
DEFAULT_DECODE_WAIT = 30.0  # legacy peers without a negotiated admission timeout
CODEC_LINK = 4  # [0, CODEC_LINK, effective receive bytes/sec (0 = raw)]
DECODE_QUEUE_TIMEOUT = 5  # [request_id, DECODE_QUEUE_TIMEOUT, null]
STREAM_VERSION: int = 1
STREAM_SOURCE_VERSION: int = 2
BATCH_VERSION: int = 1
MAX_BATCH_CALLS: int = 1024

OK, ERROR, EVENT, BATCH_END = 0, 1, 2, 3
MISSING_ELAPSED_TIME = "missing_elapsed_time"
ELAPSED_TIME_ERROR = "World.step() must return the elapsed time, not None."

#: The only methods a client may call, per resource kind. Never generic attribute access.
METHODS: Dict[str, FrozenSet[str]] = {
    "env": frozenset({"reset", "reload", "step", "render"}),
    "world": frozenset({"step", "reset", "reload", "reload_stage2", "after_reset", "after_reload"}),
    "node": frozenset({
        "reset", "reload", "reload_stage2", "after_reset", "after_reload", "pre_environment_step",
        "post_environment_step", "set_next_action", "get_context", "get_observation", "get_reward", "get_termination",
        "get_truncation", "get_info", "render",
    }),
    "transformation": frozenset({"transform", "get_target_space_from_source"}),
    "policy": frozenset({"reset", "observe_transition", "get_action", "visualize_action"}),
}
#: Exposed only when the hosted object actually defines them.
OPTIONAL_METHODS: FrozenSet[str] = frozenset({"reload"})
#: Calls after which the server checks whether any space of the resource group changed.
RESET_METHODS: FrozenSet[str] = frozenset({"reset", "reload", "reload_stage2", "after_reset", "after_reload"})
#: Env calls whose result is published to subscribers.
PUBLISHED_METHODS: FrozenSet[str] = frozenset({"reset", "reload", "step"})

SPACES: Tuple[str, ...] = ("observation_space", "action_space", "context_space")
ATTRIBUTES: Tuple[str, ...] = (
    "name", "batch_size", "world_timestep", "world_subtimestep", "control_timestep", "update_timestep",
    "render_mode", "render_fps", "supported_render_modes", "has_reward", "has_termination_signal",
    "has_truncation_signal", "metadata",
)
PRIORITIES: Tuple[str, ...] = tuple(f"{phase}_priorities" for phase in (
    "reset", "reload", "reload_stage2", "after_reset", "after_reload", "pre_environment_step",
    "post_environment_step"))
