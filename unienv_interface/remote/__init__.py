"""Lightweight RPC for UniEnv environments, worlds, nodes, data transformations and policies.

Host objects with :class:`RemoteServer` and use them through
:class:`RemoteClient` proxies that implement the normal ``Env`` / ``World`` /
``WorldNode`` / ``DataTransformation`` / ``Policy`` interfaces. Transports: TCP, Unix sockets, WebSocket (optional
``websockets`` dependency) and in-memory. See ``docs/guides/remote-execution.md``.
"""

from typing import List

from .client import RemoteClient, Subscription, SubscriptionEvent
from .errors import RemoteError
from .protocol import PROTOCOL_VERSION
from .proxies import RemoteDataTransformation, RemoteEnv, RemotePolicy, RemoteWorld, RemoteWorldNode
from .server import RemoteServer
from .transport import MemoryTransport, StreamTransport, Transport, WebSocketTransport
from .wire import DEFAULT_MAX_FRAME_SIZE, WireError, set_lossless_decode_budget

__all__: List[str] = [
    "RemoteServer", "RemoteClient", "RemoteEnv", "RemoteWorld", "RemoteWorldNode", "RemoteDataTransformation",
    "RemotePolicy", "Subscription",
    "SubscriptionEvent", "RemoteError", "WireError", "PROTOCOL_VERSION", "Transport", "StreamTransport",
    "MemoryTransport", "WebSocketTransport", "DEFAULT_MAX_FRAME_SIZE", "set_lossless_decode_budget",
]
