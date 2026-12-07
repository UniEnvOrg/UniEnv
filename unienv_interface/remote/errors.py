"""Errors raised by the remote client."""

from typing import Any, Optional, Sequence


class RemoteError(RuntimeError):
    """An exception raised by the hosted object (or the server) while handling a call.

    ``type`` is the remote exception's class name and ``remote_traceback`` its
    formatted traceback; exception objects themselves never cross the wire. On a
    failed batch, ``batch_index`` is the zero-based entry index and
    ``batch_results`` contains the results completed before it.
    """

    def __init__(self, type: str, message: str, remote_traceback: Optional[str] = None, *,
                 batch_index: Optional[int] = None, batch_results: Sequence[Any] = ()) -> None:
        super().__init__(f"{type}: {message}")
        self.type, self.message, self.remote_traceback = type, message, remote_traceback or ""
        self.batch_index, self.batch_results = batch_index, tuple(batch_results)

    def __str__(self) -> str:
        text = super().__str__()
        if self.batch_index is not None:
            text = f"Batch entry {self.batch_index}: {text}"
        return f"{text}\n\nRemote traceback:\n{self.remote_traceback}" if self.remote_traceback else text
