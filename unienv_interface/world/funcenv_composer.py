from typing import Optional, Dict, Any, Tuple, Union, SupportsFloat, Sequence, Iterable, Callable, Type
from dataclasses import dataclass

from unienv_interface.env_base.funcenv import FuncEnv, FuncEnvCommonRenderInfo
from unienv_interface.env_base.env import ContextType, ObsType, ActType, RenderFrame
from unienv_interface.backends import BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.space.space_utils import batch_utils as sbu

from ._step import STEP_HOOKS
from .funcworld import FuncWorld, WorldStateT
from unienv_interface.utils.control_util import is_integer_multiple
from .funcnode import FuncWorldNode, NodeStateT
from .funcnodes.combined_funcnode import CombinedFuncWorldNode


@dataclass
class WorldFuncEnvState:
	"""State object used by ``FuncWorldEnv``, bundling world and node states."""
	world_state: Any
	node_state: Any


class FuncWorldEnv(FuncEnv[
	WorldFuncEnvState,
	None,  # RenderStateType — rendering not supported
	BArrayType, ContextType, ObsType, ActType, RenderFrame, BDeviceType, BDtypeType, BRNGType
]):
	"""Composes a ``FuncEnv`` from a ``FuncWorld`` and one or more ``FuncWorldNode`` instances.

	If multiple nodes are passed, they are automatically wrapped in a
	``CombinedFuncWorldNode``.
	"""

	def __init__(
		self,
		world: FuncWorld[WorldStateT, BArrayType, BDeviceType, BDtypeType, BRNGType],
		node_or_nodes: Union[
			FuncWorldNode[WorldStateT, NodeStateT, ContextType, ObsType, ActType, BArrayType, BDeviceType, BDtypeType, BRNGType],
			Iterable[FuncWorldNode[WorldStateT, Any, Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]],
		],
		*,
		render_mode: Optional[str] = 'auto',
	):
		"""Bind a functional world and node tree into one ``FuncEnv`` facade."""
		if isinstance(node_or_nodes, FuncWorldNode):
			self.node = node_or_nodes
		else:
			self.node = CombinedFuncWorldNode("combined", node_or_nodes, render_mode=render_mode)

		self.world = world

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
	) -> Optional[FuncWorldNode[WorldStateT, Any, Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]]:
		"""Look up a node by name or nested path."""
		return self.node.get_node(nested_keys)

	def get_nodes_by_fn(
		self,
		fn: Callable[[FuncWorldNode[WorldStateT, Any, Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]], bool],
	) -> list[FuncWorldNode[WorldStateT, Any, Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]]:
		"""Collect nodes in the tree that satisfy ``fn``."""
		return self.node.get_nodes_by_fn(fn)

	def get_nodes_by_type(
		self,
		node_type: Type[FuncWorldNode[WorldStateT, Any, Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]],
	) -> list[FuncWorldNode[WorldStateT, Any, Any, Any, Any, BArrayType, BDeviceType, BDtypeType, BRNGType]]:
		"""Collect nodes in the tree that are instances of ``node_type``."""
		return self.node.get_nodes_by_type(node_type)

	# ========== FuncEnv interface ==========

	def _merge_priority_states(self, node_state: Any, ns_p: Any) -> Any:
		"""Merge the node state produced at one ``initial`` / ``reload`` priority into
		the state accumulated over the previous priorities."""
		if isinstance(ns_p, dict) and isinstance(node_state, dict):
			if isinstance(self.node, CombinedFuncWorldNode):
				# Recursive merge: nested combined nodes return partial states too.
				return self.node.merge_partial_states(node_state, ns_p)
			return {**node_state, **ns_p}
		return ns_p

	def reload(
		self,
		state: WorldFuncEnvState,
		*,
		seed: Optional[int] = None,
		mask: Optional[BArrayType] = None,
		**kwargs,
	) -> Tuple[WorldFuncEnvState, ContextType, ObsType, Dict[str, Any]]:
		"""Rebuild the world and recreate node state through the reload lifecycle.

		``mask`` selects the environments to reload (None: all of them); for a masked
		reload the nodes get their current state and keep the other environments',
		and the context and observation returned are the selected rows. The mask (and
		the nodes' current state) is passed on only for a masked reload, so worlds and
		nodes that don't support one are called as before.
		"""
		masked = {} if mask is None else {"mask": mask}
		# 1. World prepares (clear old state, load assets)
		world_state = self.world.reload(
			state.world_state,
			seed=seed, **masked, **kwargs
		)

		# 2. Nodes add entities to the scene (a masked reload starts from the current node state)
		node_state = None if mask is None else state.node_state
		for p in sorted(self.node.reload_priorities, reverse=True):
			node_masked = {} if mask is None else {"node_state": node_state, "mask": mask}
			world_state, ns_p = self.node.reload(world_state, priority=p, seed=seed, **node_masked, **kwargs)
			node_state = self._merge_priority_states(node_state, ns_p)

		# 3. World builds what it can before compiling (e.g. spawns the scene)
		world_state = self.world.reload_stage2(
			world_state,
			seed=seed, **masked, **kwargs
		)

		# 4. Nodes edit the scene before it is compiled
		for p in sorted(self.node.reload_stage2_priorities, reverse=True):
			world_state, node_state = self.node.reload_stage2(
				world_state, node_state, priority=p, seed=seed, **masked, **kwargs
			)

		# 5. World compiles scene with all entities
		world_state = self.world.after_reload(
			world_state,
			seed=seed, **masked, **kwargs
		)

		# 6. Nodes cache references to entities (now that scene is compiled)
		for p in sorted(self.node.after_reload_priorities, reverse=True):
			world_state, node_state = self.node.after_reload(
				world_state, node_state, priority=p, **masked
			)

		context = self.node.get_context(world_state, node_state) if self.node.context_space is not None else None
		obs = self.node.get_observation(world_state, node_state) if self.node.observation_space is not None else None
		info = self.node.get_info(world_state, node_state) or {}
		context, obs = self._select_reset_rows(context, obs, mask)
		return WorldFuncEnvState(world_state, node_state), context, obs, info

	def initial(
		self,
		*,
		seed: Optional[int] = None,
		**kwargs,
	) -> Tuple[WorldFuncEnvState, ContextType, ObsType, Dict[str, Any]]:
		"""Create the initial world state and root node state."""
		world_state = self.world.initial(seed=seed, **kwargs)

		# Create node state across priorities
		node_state = None
		for p in sorted(self.node.initial_priorities, reverse=True):
			world_state, ns_p = self.node.initial(world_state, priority=p, seed=seed, **kwargs)
			node_state = self._merge_priority_states(node_state, ns_p)

		# after_reset — call at each priority for side effects
		for p in sorted(self.node.after_reset_priorities, reverse=True):
			world_state, node_state = self.node.after_reset(
				world_state, node_state, priority=p
			)

		# Read final state
		context = self.node.get_context(world_state, node_state) if self.node.context_space is not None else None
		obs = self.node.get_observation(world_state, node_state) if self.node.observation_space is not None else None
		info = self.node.get_info(world_state, node_state) or {}
		return WorldFuncEnvState(world_state, node_state), context, obs, info

	def reset(
		self,
		state: WorldFuncEnvState,
		*,
		seed: Optional[int] = None,
		mask: Optional[BArrayType] = None,
		reload: bool = False,
		**kwargs,
	) -> Tuple[WorldFuncEnvState, ContextType, ObsType, Dict[str, Any]]:
		"""Reset the composed functional environment, optionally forcing reload."""
		if reload:
			return self.reload(state, seed=seed, mask=mask, **kwargs)
		# 1. World reset
		world_state = self.world.reset(state.world_state, seed=seed, mask=mask, **kwargs)
		node_state = state.node_state

		# 2. Nodes reset
		for p in sorted(self.node.reset_priorities, reverse=True):
			world_state, node_state = self.node.reset(
				world_state, node_state, priority=p, seed=seed, mask=mask, **kwargs
			)

		# 3. World post-reset hook
		world_state = self.world.after_reset(
			world_state, seed=seed, mask=mask, **kwargs
		)

		# 4. Nodes post-reset hook
		for p in sorted(self.node.after_reset_priorities, reverse=True):
			world_state, node_state = self.node.after_reset(
				world_state, node_state, priority=p, mask=mask
			)

		# 5. Read final state
		context = self.node.get_context(world_state, node_state) if self.node.context_space is not None else None
		obs = self.node.get_observation(world_state, node_state) if self.node.observation_space is not None else None
		info = self.node.get_info(world_state, node_state) or {}
		context, obs = self._select_reset_rows(context, obs, mask)
		return WorldFuncEnvState(world_state, node_state), context, obs, info

	def _select_reset_rows(
		self,
		context: Optional[ContextType],
		obs: Optional[ObsType],
		mask: Optional[BArrayType],
	) -> Tuple[Optional[ContextType], Optional[ObsType]]:
		"""With ``mask``, keep only the selected rows (``FuncEnv.reset`` contract)."""
		if mask is None:
			return context, obs
		if context is not None:
			context = sbu.get_at(self.node.context_space, context, mask)
		if obs is not None:
			obs = sbu.get_at(self.node.observation_space, obs, mask)
		return context, obs

	def _step_phase(self, world_state, node_state, phase, dt):
		method = STEP_HOOKS[phase]
		for priority in sorted(getattr(self.node, f"{method}_priorities"), reverse=True):
			world_state, node_state = getattr(self.node, method)(world_state, node_state, dt, priority=priority)
		return world_state, node_state

	def step(
		self, state: WorldFuncEnvState, action: ActType
	) -> Tuple[
		WorldFuncEnvState,
		ObsType,
		Union[SupportsFloat, BArrayType],
		Union[bool, BArrayType],
		Union[bool, BArrayType],
		Dict[str, Any],
	]:
		"""Run one control step through the functional node/world composition."""
		world_state = state.world_state
		node_state = state.node_state

		# 1. Set action
		if self.node.action_space is not None:
			world_state, node_state = self.node.set_next_action(world_state, node_state, action)

		# 2. Update-level substep loop
		actual_dt = None
		control_step_elapsed_time = None
		for _ in range(self._n_update_substeps):
			world_state, node_state = self._step_phase(world_state, node_state, 'pre_step', self._update_dt)
			for _ in range(self._n_world_substeps):
				world_state, actual_dt = self.world.step(world_state)
				assert actual_dt is not None, \
					"FuncWorld.step() must return the elapsed time, not None."
				if control_step_elapsed_time is None:
					control_step_elapsed_time = actual_dt
				else:
					control_step_elapsed_time = control_step_elapsed_time + actual_dt
			post_dt = self._update_dt if self._update_dt is not None else actual_dt
			world_state, node_state = self._step_phase(world_state, node_state, 'post_step', post_dt)

		# 3. Read results
		obs = self.node.get_observation(world_state, node_state) if self.node.observation_space is not None else None

		if self.node.has_reward:
			reward = self.node.get_reward(world_state, node_state)
		elif self.batch_size is not None:
			reward = self.backend.zeros(
				(self.batch_size,), dtype=self.backend.default_floating_dtype, device=self.device
			)
		else:
			reward = 0.0

		if self.node.has_termination_signal:
			terminated = self.node.get_termination(world_state, node_state)
		elif self.batch_size is not None:
			terminated = self.backend.zeros(
				(self.batch_size,), dtype=self.backend.default_boolean_dtype, device=self.device
			)
		else:
			terminated = False

		if self.node.has_truncation_signal:
			truncated = self.node.get_truncation(world_state, node_state)
		elif self.batch_size is not None:
			truncated = self.backend.zeros(
				(self.batch_size,), dtype=self.backend.default_boolean_dtype, device=self.device
			)
		else:
			truncated = False

		info = dict(self.node.get_info(world_state, node_state) or {})
		info['control_step_elapsed_time'] = control_step_elapsed_time
		return WorldFuncEnvState(world_state, node_state), obs, reward, terminated, truncated, info

	def close(self, state: WorldFuncEnvState) -> None:
		"""Close the node tree first, then the underlying world."""
		if state is None:
			# Never initialized (e.g. FuncEnvBasedEnv closed before its first reset).
			return
		world_state = self.node.close(state.world_state, state.node_state)
		self.world.close(world_state)

	# ========== Render interface ==========

	def render_init(self, state, *, seed=None, render_mode=None, **kwargs):
		"""Return a no-op render state for node-based functional environments."""
		return state, None, FuncEnvCommonRenderInfo(render_mode=render_mode)

	def render_image(self, state, render_state):
		"""Render through the root node when rendering is enabled."""
		if self.node.can_render:
			image = self.node.render(state.world_state, state.node_state)
		else:
			image = None
		return image, state, render_state

	def render_close(self, state, render_state):
		"""Return the unchanged state because no extra render state is held."""
		return state
