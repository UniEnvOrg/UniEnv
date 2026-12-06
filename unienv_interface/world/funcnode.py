from typing import Generic, Any, TypeVar, Optional, Dict, Tuple, Sequence, List, Set, Type, Union, Callable
from abc import ABC, abstractmethod
import numpy as np
from unienv_interface.backends import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType
from unienv_interface.space import Space
from unienv_interface.env_base.env import ContextType, ObsType, ActType

from .funcworld import FuncWorld, FuncWorldBasedWorld, WorldStateT
from .node import WorldNode

NodeStateT = TypeVar("NodeStateT")

class FuncWorldNode(ABC, Generic[
    WorldStateT, NodeStateT,
    ContextType, ObsType, ActType, BArrayType, BDeviceType, BDtypeType, BRNGType
]):
    """A functional (stateless) node that manages one aspect of a world.

    Unlike ``WorldNode``, every method receives and returns explicit state objects
    (``world_state``, ``node_state``) instead of mutating internal attributes.

    ``initial`` creates the node state for the first time (the environment has not
    been set up yet).  ``reset`` is called on subsequent episode boundaries when the
    node state already exists.

    Lifecycle — initial flow (environment not yet created)::

        FuncWorldNode.initial(world_state, priority=...)
          -> returns (world_state, node_state)

    Lifecycle — reset flow::

        FuncWorld.reset()
          -> FuncWorldNode.reset(world_state, node_state, priority=...)
          -> FuncWorldNode.after_reset(world_state, node_state, priority=...)
          -> FuncWorldNode.get_context(...) / get_observation(...) / get_info(...) / render(...)

    Lifecycle — reload flow::

        FuncWorld.reload()          # World prepares (clear, load assets)
          -> FuncWorldNode.reload(world_state, priority=...)     # Nodes add entities
        FuncWorld.reload_stage2()   # World builds what it can before compiling
          -> FuncWorldNode.reload_stage2(world_state, node_state, priority=...)  # Nodes edit the scene
        FuncWorld.after_reload()    # World compiles scene
          -> FuncWorldNode.after_reload(world_state, node_state, priority=...)  # Nodes cache refs
          -> FuncWorldNode.get_context(...) / get_observation(...) / get_info(...) / render(...)

    ``reload`` re-generates the simulation environment (e.g. re-reading assets,
    rebuilding the scene).  This is typically much more expensive than ``reset``
    and should only be called when the environment configuration has changed.
    By default ``reload`` delegates to ``initial``.

    Lifecycle — step flow::

        FuncWorldNode.set_next_action(world_state, node_state, action)
          -> FuncWorldNode.pre_environment_step(world_state, node_state, dt, priority=...)
          -> FuncWorld.step()
          -> FuncWorldNode.post_environment_step(world_state, node_state, dt, priority=...)
          -> FuncWorldNode.get_observation(world_state, node_state)
          -> FuncWorldNode.get_reward(...) / get_termination(...) / get_truncation(...) / get_info(...) / render(...)

    Implementing a node
    -------------------
    Subclasses should:

    1. Set ``name``, ``world``, and any relevant spaces / signal flags / render
       attributes (``render_mode``, ``supported_render_modes``) in ``__init__``
       (or as class-level attributes).
    2. Implement ``initial`` and ``reset`` (both abstract), plus any other lifecycle
       methods the node needs (``pre_environment_step``, ``post_environment_step``, etc.).
    3. **Populate the corresponding priority sets** for every lifecycle method they
       implement.  Callers check these sets before dispatching a method call — a node
       will only have a given method called for priorities present in its corresponding
       set.  A node with an empty priority set for a given method will never have that
       method called.

       Example::

           class MySensor(FuncWorldNode[...]):
               initial_priorities = {0}
               reset_priorities = {0}
               after_reset_priorities = {0}
               post_environment_step_priorities = {0}

               def initial(self, world_state, *, priority=0, seed=None, **kwargs):
                   ...
               def reset(self, world_state, node_state, *, priority=0, seed=None, mask=None, **kwargs):
                   ...

       Multiple priorities (e.g. ``{0, 1}``) allow the same method to be invoked at
       different stages; the caller iterates priorities in the desired order.

    Space contract
    --------------
    ``action_space``, ``observation_space``, and ``context_space`` are **static
    interface metadata**.  They must be fully declared in ``__init__`` and must
    not change after construction.  ``CombinedFuncWorldNode`` reads them once at
    construction time; there is no refresh mechanism.

    Unlike stateful ``WorldNode`` subclasses (which may need to build a simulation
    scene before knowing DOF counts), functional nodes are expected to derive their
    spaces purely from their configuration parameters.
    """

    name : str
    control_timestep : Optional[float] = None
    update_timestep : Optional[float] = None
    context_space : Optional[Space[ContextType, BDeviceType, BDtypeType, BRNGType]] = None
    observation_space : Optional[Space[ObsType, BDeviceType, BDtypeType, BRNGType]] = None
    action_space : Optional[Space[ActType, BDeviceType, BDtypeType, BRNGType]] = None
    has_reward : bool = False
    has_termination_signal : bool = False
    has_truncation_signal : bool = False
    supported_render_modes : Sequence[str] = ()
    render_mode : Optional[str] = None
    world : Optional[FuncWorld[WorldStateT, BArrayType, BDeviceType, BDtypeType, BRNGType]] = None

    initial_priorities : Set[int] = set()
    reset_priorities : Set[int] = set()
    reload_priorities : Set[int] = set()
    reload_stage2_priorities : Set[int] = set()
    after_reset_priorities : Set[int] = set()
    after_reload_priorities : Set[int] = set()
    pre_environment_step_priorities : Set[int] = set()
    post_environment_step_priorities : Set[int] = set()

    @property
    def backend(self) -> ComputeBackend[BArrayType, BDeviceType, BDtypeType, BRNGType]:
        """Backend provided by the attached world."""
        return self.world.backend

    @property
    def device(self) -> Optional[BDeviceType]:
        """Device provided by the attached world."""
        return self.world.device

    @property
    def can_render(self) -> bool:
        """Whether the node currently exposes a render mode."""
        return self.render_mode is not None

    @property
    def effective_update_timestep(self) -> Optional[float]:
        """Resolved update period, defaulting to ``control_timestep`` when unset."""
        return self.update_timestep if self.update_timestep is not None else self.control_timestep

    @abstractmethod
    def initial(
        self,
        world_state : WorldStateT,
        *,
        priority : int = 0,
        seed : Optional[int] = None,
        **kwargs
    ) -> Tuple[WorldStateT, NodeStateT]:
        """Create the node state for a freshly initialized world."""
        raise NotImplementedError

    def reload(
        self,
        world_state : WorldStateT,
        *,
        node_state : Optional[NodeStateT] = None,
        priority : int = 0,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        Reload the node and return its new state.

        ``mask`` selects the environments to reload (None: all of them). For a
        masked reload the node also gets its current ``node_state``, so it can keep
        the state of the other environments. The composers pass ``node_state`` and
        ``mask`` only for a masked reload, so an override that does not support one
        can leave them out of its signature.

        By default, a full reload calls `initial`, and a masked one calls `reset`
        on the selected environments (as the stateful ``WorldNode.reload`` default does).
        Simulation environments can override this to completely re-read assets and reload the node.
        """
        if mask is None or node_state is None:
            return self.initial(world_state, priority=priority, seed=seed, **kwargs)
        return self.reset(world_state, node_state, priority=priority, seed=seed, mask=mask, **kwargs)

    def reload_stage2(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
        *,
        priority : int = 0,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        Second stage of a reload, called after ``FuncWorld.reload_stage2(...)``: every node
        has added its entities, and the scene is not compiled yet. Returns the states
        unchanged by default.
        """
        return world_state, node_state

    @abstractmethod
    def reset(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
        *,
        priority : int = 0,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        This method is called after `FuncWorld.reset(...)` has been called.
        """
        return world_state, node_state

    def after_reset(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
        *,
        priority : int = 0,
        mask : Optional[BArrayType] = None
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        This method is called after all ``FuncWorldNode``s has been called with ``reset`` (e.g. the environment reset is effectively done).
        Use ``get_context``, ``get_observation``, and ``get_info`` to read the post-reset state.
        """
        return world_state, node_state

    def after_reload(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
        *,
        priority : int = 0,
        mask : Optional[BArrayType] = None
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        This method is called after the world has been rebuilt following a reload.
        
        At this point:
        - All nodes have added their entities during the reload phase
        - The world scene has been built (simulation is ready)
        - Nodes can now cache references to entities, geoms, etc.
        
        By default, this calls ``after_reset()``. Override if you need specific
        post-reload initialization that differs from post-reset.
        
        Use ``get_context``, ``get_observation``, and ``get_info`` to read the state.
        """
        return self.after_reset(world_state, node_state, priority=priority, mask=mask)

    def pre_environment_step(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
        dt : Union[float, BArrayType],
        *,
        priority : int = 0
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        This method is called before each environment step.
        Args:
            world_state (WorldStateT): The current state of the world.
            node_state (NodeStateT): The current state of the node.
            dt (Union[float, BArrayType]): The time delta since the last step.
        """
        return world_state, node_state

    def get_context(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT
    ) -> Optional[ContextType]:
        """
        Get the current context from the node.
        If the context space is None, this method should not be called.
        """
        return None

    def get_observation(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT
    ) -> ObsType:
        """
        Get the current observation from the sensor.
        If the observation space is None, this method should not be called.
        """
        raise NotImplementedError

    def get_reward(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT
    ) -> Union[float, BArrayType]:
        """
        Get the current reward from the environment.
        If the reward space is None, this method should not be called.
        """
        raise NotImplementedError
    
    def get_termination(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT
    ) -> Union[bool, BArrayType]:
        """
        Get the current termination status from the environment.
        If the termination space is None, this method should not be called.
        """
        raise NotImplementedError
    
    def get_truncation(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT
    ) -> Union[bool, BArrayType]:
        """
        Get the current truncation status from the environment.
        If the truncation space is None, this method should not be called.
        """
        raise NotImplementedError
    
    def get_info(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT
    ) -> Optional[Dict[str, Any]]:
        """
        Get the current info from the environment.
        """
        return None

    def render(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
    ) -> Union[
        np.ndarray, BArrayType,
        Sequence[Union[np.ndarray, BArrayType]],
        Dict[str, Union[np.ndarray, BArrayType, Sequence[Union[np.ndarray, BArrayType]]]],
        None
    ]:
        """Render the current state of the node.

        If ``can_render`` is ``False``, this method should not be called.
        """
        return None
    
    def set_next_action(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
        action : ActType,
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        Update the next action to be taken by the node.
        This method should be called before `pre_environment_step` call.
        If this method is not called after a world step or an action of None is given in the call, the node will compute a dummy action to try retain the same state of the robot.
        Note that if the action space is None, this method should not be called.
        """
        raise NotImplementedError
    
    def post_environment_step(
        self,
        world_state : WorldStateT,
        node_state : NodeStateT,
        dt : Union[float, BArrayType],
        *,
        priority : int = 0
    ) -> Tuple[WorldStateT, NodeStateT]:
        """
        This method is called after the environment step to update the sensor's internal state.
        Args:
            world_state (WorldStateT): The current state of the world.
            node_state (NodeStateT): The current state of the node.
            dt (Union[float, BArrayType]): The time delta since the last step.
        """
        return world_state, node_state

    def close(self, world_state : WorldStateT, node_state : NodeStateT) -> WorldStateT:
        """Release node-owned resources and return the final world state."""
        return world_state

    # ========== Node query methods ==========
    def get_node(self, nested_keys: Union[str, Sequence[str]]) -> Optional["FuncWorldNode"]:
        """Return a node by key path.

        - ``str`` keys are treated as a single direct-child key.
        - Empty key sequence returns ``self``.
        - Vanilla nodes have no children and return ``None`` for non-empty lookup.
        """
        if isinstance(nested_keys, str):
            keys = [nested_keys]
        else:
            keys = list(nested_keys)

        if len(keys) == 0:
            return self
        return None

    def get_nodes_by_fn(self, fn: Callable[["FuncWorldNode"], bool]) -> list["FuncWorldNode"]:
        """Return nodes in this subtree matching ``fn``.

        Vanilla nodes only evaluate ``self``.
        """
        return [self] if fn(self) else []

    def get_nodes_by_type(self, node_type: Type["FuncWorldNode"]) -> list["FuncWorldNode"]:
        """Return nodes in this subtree that are instances of ``node_type``."""
        return self.get_nodes_by_fn(lambda node: isinstance(node, node_type))
    
    # ========== Wrapper methods ==========
    @property
    def unwrapped(self) -> "FuncWorldNode":
        return self
    
    @property
    def prev_wrapper_layer(self) -> Optional["FuncWorldNode"]:
        return None
    
    def has_wrapper_attr(self, name: str) -> bool:
        """Checks if the attribute `name` exists in the environment."""
        return hasattr(self, name)
    
    def get_wrapper_attr(self, name: str) -> Any:
        """Gets the attribute `name` from the environment."""
        return getattr(self, name)
    
    def set_wrapper_attr(self, name: str, value: Any):
        """Sets the attribute `name` on the environment with `value`."""
        setattr(self, name, value)


class FuncWorldNodeBasedNode(WorldNode[ContextType, ObsType, ActType, BArrayType, BDeviceType, BDtypeType, BRNGType], Generic[
    WorldStateT, NodeStateT,
    ContextType, ObsType, ActType, BArrayType, BDeviceType, BDtypeType, BRNGType
]):
    """Adapter that exposes a stateful ``WorldNode`` view over a ``FuncWorldNode``.

    The node keeps its own state in ``node_state`` and shares the world state
    with the ``FuncWorldBasedWorld`` it runs on: every lifecycle call passes the
    current ``world.world_state`` and ``node_state`` to the functional method and
    stores both states it returns. Composed in a ``WorldEnv`` (alone or with other
    nodes, stateful or adapted), the world state is threaded through the nodes in
    the composer's priority order, as ``FuncWorldEnv`` does.

    Name, spaces, timesteps, signal flags, render attributes and priority sets
    are read from the functional node, so spaces it finalizes in
    ``after_reload`` show through. A full reload starts the node's state afresh;
    a masked one passes the current state and the mask to ``FuncWorldNode.reload``.
    The states returned at the successive reload priorities are merged the way
    ``FuncWorldEnv`` merges them.
    """

    def __init__(
        self,
        func_node: FuncWorldNode[WorldStateT, NodeStateT, ContextType, ObsType, ActType, BArrayType, BDeviceType, BDtypeType, BRNGType],
        world: "FuncWorldBasedWorld[WorldStateT, BArrayType, BDeviceType, BDtypeType, BRNGType]",
    ):
        if not isinstance(world, FuncWorldBasedWorld):
            raise TypeError(f"FuncWorldNodeBasedNode needs a FuncWorldBasedWorld, got {type(world).__name__}.")
        self.func_node = func_node
        self.world = world
        self.node_state: Optional[NodeStateT] = None
        self._reload_generation: Optional[int] = None

    # ========== Attributes read from the functional node ==========
    @property
    def name(self) -> str:
        return self.func_node.name

    @property
    def control_timestep(self) -> Optional[float]:
        return self.func_node.control_timestep

    @property
    def update_timestep(self) -> Optional[float]:
        return self.func_node.update_timestep

    @property
    def context_space(self) -> Optional[Space[ContextType, BDeviceType, BDtypeType, BRNGType]]:
        return self.func_node.context_space

    @property
    def observation_space(self) -> Optional[Space[ObsType, BDeviceType, BDtypeType, BRNGType]]:
        return self.func_node.observation_space

    @property
    def action_space(self) -> Optional[Space[ActType, BDeviceType, BDtypeType, BRNGType]]:
        return self.func_node.action_space

    @property
    def has_reward(self) -> bool:
        return self.func_node.has_reward

    @property
    def has_termination_signal(self) -> bool:
        return self.func_node.has_termination_signal

    @property
    def has_truncation_signal(self) -> bool:
        return self.func_node.has_truncation_signal

    @property
    def supported_render_modes(self) -> Sequence[str]:
        return self.func_node.supported_render_modes

    @property
    def render_mode(self) -> Optional[str]:
        return self.func_node.render_mode

    @render_mode.setter
    def render_mode(self, value: Optional[str]) -> None:
        self.func_node.render_mode = value

    @property
    def reset_priorities(self) -> Set[int]:
        return self.func_node.reset_priorities

    @property
    def reload_priorities(self) -> Set[int]:
        return self.func_node.reload_priorities

    @property
    def reload_stage2_priorities(self) -> Set[int]:
        return self.func_node.reload_stage2_priorities

    @property
    def after_reset_priorities(self) -> Set[int]:
        return self.func_node.after_reset_priorities

    @property
    def after_reload_priorities(self) -> Set[int]:
        return self.func_node.after_reload_priorities

    @property
    def pre_environment_step_priorities(self) -> Set[int]:
        return self.func_node.pre_environment_step_priorities

    @property
    def post_environment_step_priorities(self) -> Set[int]:
        return self.func_node.post_environment_step_priorities

    # ========== Lifecycle ==========
    def _merge_reload_state(self, partial: NodeStateT) -> None:
        """Merge the state returned at one reload priority into the state of the
        previous priorities (as ``FuncWorldEnv._merge_priority_states``)."""
        accumulated = self.node_state
        if isinstance(partial, dict) and isinstance(accumulated, dict):
            merge = getattr(self.func_node, "merge_partial_states", None)
            self.node_state = merge(accumulated, partial) if merge is not None else {**accumulated, **partial}
        else:
            self.node_state = partial

    def reload(
        self,
        *,
        priority : int = 0,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        if self._reload_generation != self.world.reload_generation:
            # First reload priority of a new reload: a full reload starts from scratch, a masked one keeps the state.
            self._reload_generation = self.world.reload_generation
            if self.world.reload_mask is None:
                self.node_state = None
        # node_state and mask go to the functional node only for a masked reload (see FuncWorldNode.reload).
        masked = {} if mask is None else {"node_state": self.node_state, "mask": mask}
        self.world.world_state, partial = self.func_node.reload(
            self.world.world_state, priority=priority, seed=seed, **masked, **kwargs
        )
        self._merge_reload_state(partial)

    def reload_stage2(
        self,
        *,
        priority : int = 0,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        self.world.world_state, self.node_state = self.func_node.reload_stage2(
            self.world.world_state, self.node_state, priority=priority, seed=seed, mask=mask, **kwargs
        )

    def reset(
        self,
        *,
        priority : int = 0,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        self.world.world_state, self.node_state = self.func_node.reset(
            self.world.world_state, self.node_state, priority=priority, seed=seed, mask=mask, **kwargs
        )

    def after_reset(
        self,
        *,
        priority : int = 0,
        mask : Optional[BArrayType] = None,
    ) -> None:
        self.world.world_state, self.node_state = self.func_node.after_reset(
            self.world.world_state, self.node_state, priority=priority, mask=mask
        )

    def after_reload(
        self,
        *,
        priority : int = 0,
        mask : Optional[BArrayType] = None,
    ) -> None:
        self.world.world_state, self.node_state = self.func_node.after_reload(
            self.world.world_state, self.node_state, priority=priority, mask=mask
        )

    def pre_environment_step(self, dt : Union[float, BArrayType], *, priority : int = 0) -> None:
        self.world.world_state, self.node_state = self.func_node.pre_environment_step(
            self.world.world_state, self.node_state, dt, priority=priority
        )

    def set_next_action(self, action: ActType) -> None:
        self.world.world_state, self.node_state = self.func_node.set_next_action(
            self.world.world_state, self.node_state, action
        )

    def post_environment_step(self, dt : Union[float, BArrayType], *, priority : int = 0) -> None:
        self.world.world_state, self.node_state = self.func_node.post_environment_step(
            self.world.world_state, self.node_state, dt, priority=priority
        )

    # ========== Reads ==========
    def get_context(self) -> Optional[ContextType]:
        return self.func_node.get_context(self.world.world_state, self.node_state)

    def get_observation(self) -> ObsType:
        return self.func_node.get_observation(self.world.world_state, self.node_state)

    def get_reward(self) -> Union[float, BArrayType]:
        return self.func_node.get_reward(self.world.world_state, self.node_state)

    def get_termination(self) -> Union[bool, BArrayType]:
        return self.func_node.get_termination(self.world.world_state, self.node_state)

    def get_truncation(self) -> Union[bool, BArrayType]:
        return self.func_node.get_truncation(self.world.world_state, self.node_state)

    def get_info(self) -> Optional[Dict[str, Any]]:
        return self.func_node.get_info(self.world.world_state, self.node_state)

    def render(self):
        return self.func_node.render(self.world.world_state, self.node_state)

    def close(self) -> None:
        # Also reached from WorldNode.__del__, possibly on a partly constructed adapter.
        node_state = getattr(self, "node_state", None)
        world = getattr(self, "world", None)
        if node_state is None or world is None or world.world_state is None:
            return
        world.world_state = self.func_node.close(world.world_state, node_state)
        self.node_state = None
