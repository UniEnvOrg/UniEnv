"""The composed-step executor: batch adjacent stock proxy calls, nothing else."""

from typing import Any

from unienv_interface.world._step import _StepCalls

from .errors import RemoteError
from .protocol import MAX_BATCH_CALLS
from .proxies import RemoteWorld, RemoteWorldNode


class _BatchStepCalls(_StepCalls):
    def __init__(self) -> None:
        self._key = None
        self._pending = []

    def key(self, target: Any, method: str) -> Any:
        if (type(target) not in (RemoteWorld, RemoteWorldNode)
                or method in vars(target) or "_call" in vars(target)
                or not target.client._supports_batch or method not in target.remote_methods):
            return None
        group = target.client.resources.get(target.remote_name, {}).get("group")
        return None if group is None else (target.client, group)

    def call(self, target, method, *args, _save=None, **kwargs):
        key = self.key(target, method)
        if key != self._key or len(self._pending) >= MAX_BATCH_CALLS:
            self.flush()
        if key is None:
            super().call(target, method, *args, _save=_save, **kwargs)
        else:
            self._key = key
            self._pending.append((target, method, args, kwargs, _save))

    def flush(self) -> None:
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        client, _ = self._key
        self._key = None
        if len(pending) == 1:
            target, method, args, kwargs, save = pending[0]
            super().call(target, method, *args, _save=save, **kwargs)
            return
        try:
            results = client._batch([
                (target.remote_name, method, list(args), kwargs, True)
                if type(target) is RemoteWorld and method == "step"
                else (target.remote_name, method, list(args), kwargs)
                for target, method, args, kwargs, _ in pending
            ])
        except RemoteError as exc:
            self._save_results(pending, exc.batch_results)
            raise
        self._save_results(pending, results)

    @staticmethod
    def _save_results(pending, results):
        for (*_, save), result in zip(pending, results):
            if save is not None:
                save(result)
