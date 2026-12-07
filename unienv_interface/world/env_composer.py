import sys
from typing import Optional, Dict, Any, Tuple, Union, SupportsFloat, Sequence, Iterable, Callable, Type, List

from unienv_interface.env_base.env import Env, ContextType, ObsType, ActType, RenderFrame
from unienv_interface.backends import BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.space.space_utils import batch_utils as sbu

from ._step import STEP_HOOKS, _StepCalls
from .world import World
from unienv_interface.utils.control_util import is_integer_multiple
from .node import WorldNode
from .nodes.combined_node import CombinedWorldNode

# Maps short phase names (used by CombinedWorldNode.get_priority_order) to the
# corresponding priority-set attribute on a plain WorldNode.
_PLAIN_NODE_PHASE_ATTR: Dict[str, str] = {
    'reload': 'reload_priorities',
    'reload_stage2': 'reload_stage2_priorities',
    'after_reload': 'after_reload_priorities',
    'reset': 'reset_priorities',
    'after_reset': 'after_reset_priorities',
    'pre_step': 'pre_environment_step_priorities',
    'post_step': 'post_environment_step_priorities',
}


class WorldEnv(Env[BArrayType, ContextType, ObsType, ActType, RenderFrame, BDeviceType, BDtypeType, BRNGType]):
    """Composes an ``Env`` from a ``World`` and one or more ``WorldNode`` instances.

    If multiple nodes are passed, they are automatically wrapped in a
    ``CombinedWorldNode``.
    """

    def __init__(
        self,
        world: World[BArrayType, BDeviceType, BDtypeType, BRNGType],
        node_or_nodes: Union[
            WorldNode[ContextType, ObsType, ActType, BArrayType, BDeviceType, BDtypeType, BRNGType],
            Iterable[WorldNode[Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]],
        ],
        *,
        render_mode: Optional[str] = 'auto',
        remote_batching: bool = True,
    ):
        """Bind a world and node tree into one stateful environment facade.

        ``remote_batching`` groups adjacent same-worker proxy calls during a
        step when the peer supports it. Local hooks and value dependencies
        still run in order, and reset/reload use the normal path.
        """
        if isinstance(node_or_nodes, WorldNode):
            self.node = node_or_nodes
        else:
            self.node = CombinedWorldNode("combined", node_or_nodes, render_mode=render_mode)

        self.world = world
        self._batch_calls = self._batch_executor() if remote_batching else None

        assert world.is_control_timestep_compatible(self.node.control_timestep), \
            f"Control timestep {self.node.control_timestep} is not compatible " \
            f"with world timestep {world.world_timestep}."

        # Two-level sub-stepping: update_timestep sits between world and control
        update_ts = self.node.effective_update_timestep
        control_ts = self.node.control_timestep
        world_ts = world.world_timestep

        assert world.is_control_timestep_compatible(update_ts), \
            f"Update timestep {update_ts} is not compatible with world timestep {world_ts}."

        # One control step runs round(control / update) update sub-steps, so the
        # control timestep must be a (tolerance-checked) integer multiple k >= 1 of
        # the update timestep.
        assert control_ts is None or update_ts is None or is_integer_multiple(control_ts, update_ts), \
            f"Control timestep {control_ts} is not an integer multiple of update timestep {update_ts}."

        if control_ts is not None and update_ts is not None:
            self._n_update_substeps = round(control_ts / update_ts)
        else:
            self._n_update_substeps = 1

        if update_ts is not None and world_ts is not None:
            self._n_world_substeps = round(update_ts / world_ts)
        else:
            self._n_world_substeps = 1

        self._update_dt = update_ts or world_ts
        self._control_dt = control_ts or update_ts or world_ts

        self.rng = self.backend.random.random_number_generator(device=self.device)

        self._first_reset = True

    def _batch_executor(self):
        # If stock proxies exist, their module is already loaded. Do not import
        # remote at all (even on the first step) for local compositions.
        proxies = sys.modules.get("unienv_interface.remote.proxies")
        if proxies is not None:
            participants = self.node._all_nodes if type(self.node) is CombinedWorldNode else (self.node,)
            if any(type(obj) in (proxies.RemoteWorld, proxies.RemoteWorldNode) and obj.client._supports_batch
                   for obj in (self.world, *participants)):
                from unienv_interface.remote._batch import _BatchStepCalls
                return _BatchStepCalls
        return None

    @property
    def observation_space(self):
        return self.node.observation_space

    @property
    def action_space(self):
        return self.node.action_space

    @property
    def context_space(self):
        return self.node.context_space

    @property
    def backend(self):
        return self.world.backend

    @property
    def device(self):
        return self.world.device

    @property
    def batch_size(self):
        return self.world.batch_size

    @property
    def render_mode(self) -> Optional[str]:
        return self.node.render_mode

    @property
    def control_timestep(self) -> Optional[float]:
        """Simulation time represented by one environment control step.

        This is the resolved control timestep: the explicit node
        ``control_timestep`` when configured, otherwise the effective
        update timestep, otherwise the world timestep.  It is ``None``
        when none of these are defined (e.g. an asynchronous real-time
        world).
        """
        return self._control_dt

    @property
    def render_fps(self) -> Optional[int]:
        if self.control_timestep is not None:
            return int(round(1 / self.control_timestep))
        return None

    # ========== Node query methods ==========
    def get_node(
        self,
        nested_keys: Union[str, Sequence[str]],
    ) -> Optional[WorldNode[Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]]:
        """Look up a node by name or nested path."""
        return self.node.get_node(nested_keys)

    def get_nodes_by_fn(
        self,
        fn: Callable[[WorldNode[Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]], bool],
    ) -> list[WorldNode[Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]]:
        """Collect nodes in the tree that satisfy ``fn``."""
        return self.node.get_nodes_by_fn(fn)

    def get_nodes_by_type(
        self,
        node_type: Type[WorldNode[Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]],
    ) -> list[WorldNode[Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]]:
        """Collect nodes in the tree that are instances of ``node_type``."""
        return self.node.get_nodes_by_type(node_type)

    # ========== Env interface ==========

    def _get_priority_order(self, phase: str) -> List[int]:
        """Return the descending priority order for a lifecycle phase.

        When the root node is a :class:`CombinedWorldNode`, the pre-computed
        cached order is returned directly.  For a plain :class:`WorldNode` the
        order is computed on the fly from the node's priority-set attribute.
        """
        if isinstance(self.node, CombinedWorldNode):
            return self.node.get_priority_order(phase)
        return sorted(getattr(self.node, _PLAIN_NODE_PHASE_ATTR[phase]), reverse=True)

    def reload(
        self,
        *,
        mask: Optional[BArrayType] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> Tuple[ContextType, ObsType, Dict[str, Any]]:
        """Reload the environment - reload scene with entities from nodes.

        Flow:
            1. world.reload()        - World prepares (clear, load assets)
            2. node.reload()         - Nodes add entities to scene
            3. world.reload_stage2() - World builds what it can before compiling
            4. node.reload_stage2()  - Nodes edit the built, not yet compiled scene
            5. world.after_reload()  - World compiles scene with all entities
            6. node.after_reload()   - Nodes cache entity references
        """
        # 1. World prepares (clear old state, load assets)
        self.world.reload(seed=seed, mask=mask, **kwargs)

        # 2. Nodes add entities to the scene
        for p in self._get_priority_order('reload'):
            self.node.reload(priority=p, seed=seed, mask=mask, **kwargs)

        # 3. World builds what it can before compiling (e.g. spawns the scene)
        self.world.reload_stage2(seed=seed, mask=mask, **kwargs)

        # 4. Nodes edit the scene before it is compiled
        for p in self._get_priority_order('reload_stage2'):
            self.node.reload_stage2(priority=p, seed=seed, mask=mask, **kwargs)

        # 5. World compiles scene with all entities added by nodes
        self.world.after_reload(seed=seed, mask=mask, **kwargs)

        # 6. Nodes cache references to entities (now that scene is compiled)
        for p in self._get_priority_order('after_reload'):
            self.node.after_reload(priority=p, mask=mask)

        context, obs, info = self._read_reset_result(mask)
        self._first_reset = False
        return context, obs, info

    def _read_reset_result(
        self,
        mask: Optional[BArrayType] = None,
    ) -> Tuple[ContextType, ObsType, Dict[str, Any]]:
        """Read context / observation / info after a reset; with ``mask`` only the
        selected rows of the context and observation are returned (``Env.reset`` contract)."""
        context = self.node.get_context() if self.node.context_space is not None else None
        obs = self.node.get_observation() if self.node.observation_space is not None else None
        info = self.node.get_info() or {}
        if mask is not None:
            if context is not None:
                context = sbu.get_at(self.node.context_space, context, mask)
            if obs is not None:
                obs = sbu.get_at(self.node.observation_space, obs, mask)
        return context, obs, info

    def reset(
        self,
        *,
        mask: Optional[BArrayType] = None,
        seed: Optional[int] = None,
        reload: bool = False,
        **kwargs,
    ) -> Tuple[ContextType, ObsType, Dict[str, Any]]:
        """Reset the composed environment, optionally forcing a full reload."""
        if self._first_reset or reload:
            return self.reload(seed=seed, mask=mask, **kwargs)

        # 1. World reset
        self.world.reset(seed=seed, mask=mask, **kwargs)
        
        # 2. Nodes reset
        for p in self._get_priority_order('reset'):
            self.node.reset(priority=p, seed=seed, mask=mask, **kwargs)

        # 3. World post-reset hook
        self.world.after_reset(seed=seed, mask=mask, **kwargs)
        
        # 4. Nodes post-reset hook
        for p in self._get_priority_order('after_reset'):
            self.node.after_reset(priority=p, mask=mask)

        # 5. Read final state
        return self._read_reset_result(mask)

    def _step_phase(self, calls: _StepCalls, phase: str, dt: Any) -> None:
        method = STEP_HOOKS[phase]
        split_combined = (type(self.node) is CombinedWorldNode and method not in vars(self.node)
                          and any(calls.key(node, method) is not None for node in self.node._all_nodes))
        for priority in self._get_priority_order(phase):
            if split_combined:
                # Advancing the local counter must happen only after earlier calls succeed.
                if self.node._advances_update_counter(phase, priority):
                    calls.flush()
                for node, node_dt in self.node._step_calls(phase, dt, priority):
                    calls.call(node, method, node_dt, priority=priority)
            else:
                calls.call(self.node, method, dt, priority=priority)

    def step(
        self, action: ActType
    ) -> Tuple[
        ObsType,
        Union[SupportsFloat, BArrayType],
        Union[bool, BArrayType],
        Union[bool, BArrayType],
        Dict[str, Any],
    ]:
        """Run one control step through the node/world composition."""
        if self._batch_calls is not None:
            return self._step_batched(action)

        # 1. Set action
        if self.node.action_space is not None:
            self.node.set_next_action(action)

        # 2. Update-level substep loop
        actual_dt = None
        control_step_elapsed_time = None
        for _ in range(self._n_update_substeps):
            for p in self._get_priority_order('pre_step'):
                self.node.pre_environment_step(self._update_dt, priority=p)
            for _ in range(self._n_world_substeps):
                actual_dt = self.world.step()
                assert actual_dt is not None, \
                    "World.step() must return the elapsed time, not None."
                if control_step_elapsed_time is None:
                    control_step_elapsed_time = actual_dt
                else:
                    control_step_elapsed_time = control_step_elapsed_time + actual_dt
            post_dt = self._update_dt if self._update_dt is not None else actual_dt
            for p in self._get_priority_order('post_step'):
                self.node.post_environment_step(post_dt, priority=p)

        # 3. Read results
        obs = self.node.get_observation() if self.node.observation_space is not None else None

        if self.node.has_reward:
            reward = self.node.get_reward()
        elif self.batch_size is not None:
            reward = self.backend.zeros(
                (self.batch_size,), dtype=self.backend.default_floating_dtype, device=self.device
            )
        else:
            reward = 0.0

        if self.node.has_termination_signal:
            terminated = self.node.get_termination()
        elif self.batch_size is not None:
            terminated = self.backend.zeros(
                (self.batch_size,), dtype=self.backend.default_boolean_dtype, device=self.device
            )
        else:
            terminated = False

        if self.node.has_truncation_signal:
            truncated = self.node.get_truncation()
        elif self.batch_size is not None:
            truncated = self.backend.zeros(
                (self.batch_size,), dtype=self.backend.default_boolean_dtype, device=self.device
            )
        else:
            truncated = False

        info = dict(self.node.get_info() or {})
        info['control_step_elapsed_time'] = control_step_elapsed_time
        return obs, reward, terminated, truncated, info

    def _step_batched(self, action: ActType):
        calls = self._batch_calls()

        if self.node.action_space is not None:
            calls.call(self.node, 'set_next_action', action)

        actual_dt = None
        control_step_elapsed_time = None

        def record_tick(dt):
            nonlocal actual_dt, control_step_elapsed_time
            assert dt is not None, "World.step() must return the elapsed time, not None."
            actual_dt = dt
            if control_step_elapsed_time is None:
                control_step_elapsed_time = dt
            else:
                control_step_elapsed_time = control_step_elapsed_time + dt

        for _ in range(self._n_update_substeps):
            self._step_phase(calls, 'pre_step', self._update_dt)
            for _ in range(self._n_world_substeps):
                calls.call(self.world, 'step', _save=record_tick)
            if self._update_dt is None:
                calls.flush()  # post-step needs the last actual dt on the client
            post_dt = self._update_dt if self._update_dt is not None else actual_dt
            self._step_phase(calls, 'post_step', post_dt)

        values: Dict[str, Any] = {}
        # A local observation gate must see pending proxy updates, if any. The
        # remote root's step metadata/spaces are otherwise stable during a step.
        if calls.key(self.node, 'get_observation') is None:
            calls.flush()
        if self.node.observation_space is not None:
            calls.call(self.node, 'get_observation', _save=lambda value: values.__setitem__('get_observation', value))
        for method, gate, default, dtype in (
            ('get_reward', 'has_reward', 0.0, 'default_floating_dtype'),
            ('get_termination', 'has_termination_signal', False, 'default_boolean_dtype'),
            ('get_truncation', 'has_truncation_signal', False, 'default_boolean_dtype'),
        ):
            if getattr(self.node, gate):
                calls.call(self.node, method, _save=lambda value, m=method: values.__setitem__(m, value))
            elif self.batch_size is not None:
                values[method] = self.backend.zeros(
                    (self.batch_size,), dtype=getattr(self.backend, dtype), device=self.device
                )
            else:
                values[method] = default
        calls.call(self.node, 'get_info', _save=lambda value: values.__setitem__('get_info', value))
        calls.flush()

        info = dict(values['get_info'] or {})
        info['control_step_elapsed_time'] = control_step_elapsed_time
        return (values.get('get_observation'), values['get_reward'], values['get_termination'],
                values['get_truncation'], info)

    def render(self) -> RenderFrame | Sequence[RenderFrame] | None:
        """Render via the root node when rendering is enabled."""
        if self.node.can_render:
            return self.node.render()
        return None

    def close(self):
        """Close the node tree and the underlying world."""
        self.node.close()
        self.world.close()
