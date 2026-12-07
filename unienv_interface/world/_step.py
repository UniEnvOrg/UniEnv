"""Private call scheduling helpers for composed world steps."""

from typing import Any, Callable, Optional


STEP_HOOKS = {
    "pre_step": "pre_environment_step",
    "post_step": "post_environment_step",
}


class _StepCalls:
    """Execute a composed step's calls immediately (the default)."""

    def key(self, target: Any, method: str) -> Any:
        return None

    def call(self, target: Any, method: str, *args: Any,
             _save: Optional[Callable[[Any], None]] = None, **kwargs: Any) -> None:
        result = getattr(target, method)(*args, **kwargs)
        if _save is not None:
            _save(result)

    def flush(self) -> None:
        pass
