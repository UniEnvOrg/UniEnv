from typing import Optional, Any, Dict, Generic, TypeVar, Type, Tuple, Union
from unienv_interface.backends import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType
from abc import ABC, abstractmethod
from unienv_interface.utils.control_util import is_integer_multiple
from .world import World
import time

WorldStateT = TypeVar("WorldStateT")

class FuncWorld(ABC, Generic[WorldStateT, BArrayType, BDeviceType, BDtypeType, BRNGType]):
    """Functional counterpart to :class:`World` with explicit state passing."""
    backend : ComputeBackend[BArrayType, BDeviceType, BDtypeType, BRNGType]
    device : Optional[BDeviceType]

    """The world timestep in seconds. If None, the world is asynchronous (real-time)"""
    world_timestep : Optional[float]

    """The world's physical timestep in seconds. There might be multiple world sub-steps inside a world step. If none this means it is not known"""
    world_subtimestep : Optional[float] = None

    """The number of parallel environments in this world"""
    batch_size : Optional[int] = None

    @abstractmethod
    def initial(
        self,
        *,
        seed : Optional[int] = None,
        **kwargs
    ) -> WorldStateT:
        """Construct the initial world state."""
        raise NotImplementedError
    
    @abstractmethod
    def step(
        self,
        state : WorldStateT
    ) -> Tuple[WorldStateT, Union[float, BArrayType]]:
        """Advance ``state`` by one world step."""
        raise NotImplementedError

    @abstractmethod
    def reset(
        self,
        state : WorldStateT,
        *,
        seed: Optional[int] = None,
        mask: Optional[BArrayType] = None,
        **kwargs
    ) -> WorldStateT:
        """
        Perform reset on the selected environments with the given mask
        Note that the state input and output should be with the full batch size
        """
        raise NotImplementedError

    def reload(
        self,
        state : WorldStateT,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> WorldStateT:
        """
        Prepare the world for reloading. This is called BEFORE nodes add entities.

        ``mask`` selects the environments to reload (None: all of them). The
        composers pass it only for a masked reload, so an override that does not
        support one can leave it out of its signature.
        
        Use this hook to:
        - Clear old scene data
        - Load asset definitions
        - Prepare for entities to be added by nodes
        
        DO NOT compile the scene here. Compilation happens in `after_reload()` after
        all nodes have had a chance to add their entities.
        
        By default, a full reload calls `initial`, and a masked one calls `reset`
        on the selected environments (as the stateful ``World.reload`` default does).
        Simulation environments should override this to prepare for entity addition.
        
        The reload flow is:
            1. world.reload()         # World prepares (clear, load assets)
            2. node.reload()          # Nodes add entities to scene
            3. world.reload_stage2()  # World builds what it can before compiling
            4. node.reload_stage2()   # Nodes edit the built, not yet compiled scene
            5. world.after_reload()   # World compiles scene with all entities
            6. node.after_reload()    # Nodes cache references
        """
        if mask is None or state is None:
            return self.initial(seed=seed, **kwargs)
        return self.reset(state, seed=seed, mask=mask, **kwargs)

    def reload_stage2(
        self,
        state : WorldStateT,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> WorldStateT:
        """
        Second stage of a reload: called after every node's ``reload()`` and before
        ``after_reload()`` compiles the scene. Returns the state unchanged by default.

        Use this hook to build whatever can exist before compilation, so that the
        nodes' ``reload_stage2()`` can edit it.
        """
        return state

    def after_reset(
        self,
        state : WorldStateT,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> WorldStateT:
        """
        Called after `reset()` completes.
        
        Use this hook to perform post-reset initialization.
        Returns the (possibly modified) world state.
        """
        return state

    def after_reload(
        self,
        state : WorldStateT,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> WorldStateT:
        """
        Compile the world scene AFTER all nodes have added their entities.
        
        This is where the actual scene compilation should happen, since nodes
        have already added their entities during the `reload()` phase.
        
        Use this hook to:
        - Compile the simulation scene
        - Cache references to entities
        - Perform validation that requires the compiled scene
        - Initialize state that depends on the final scene configuration
        
        Returns the (possibly modified) world state.
        """
        return state

    def close(
        self,
        state : WorldStateT
    ) -> None:
        """Release any resources referenced by ``state``."""
        pass

    # ========== Helper Methods ==========
    def is_control_timestep_compatible(self, control_timestep : Optional[float]) -> bool:
        """Check whether a node control period aligns with ``world_timestep``."""
        if control_timestep is None or self.world_timestep is None:
            return True
        return is_integer_multiple(control_timestep, self.world_timestep)


class FuncWorldBasedWorld(World[BArrayType, BDeviceType, BDtypeType, BRNGType], Generic[WorldStateT, BArrayType, BDeviceType, BDtypeType, BRNGType]):
    """Adapter that exposes a stateful ``World`` view over a ``FuncWorld``.

    The world state lives in ``world_state``: every lifecycle call runs the
    functional method on it and stores the state it returns. Wrap functional
    nodes with ``FuncWorldNodeBasedNode`` to use them on this world; they read
    and write ``world_state`` in the order the composer calls them, which is the
    order ``FuncWorldEnv`` threads the world state through its nodes. Stateful
    nodes written for this world can use ``world_state`` directly.

    A masked ``reload`` is passed on to ``FuncWorld.reload`` with its mask, and
    the node adapters then reload only those environments, keeping the others'
    node state.
    """

    def __init__(self, func_world: FuncWorld[WorldStateT, BArrayType, BDeviceType, BDtypeType, BRNGType]):
        self.func_world = func_world
        self.world_state: Optional[WorldStateT] = None
        # Incremented by every reload, so the node adapters know a new reload started,
        # and the mask of that reload (None: all environments), so they know whether to keep their old state.
        self.reload_generation = 0
        self.reload_mask: Optional[BArrayType] = None

    @property
    def backend(self) -> ComputeBackend[BArrayType, BDeviceType, BDtypeType, BRNGType]:
        return self.func_world.backend

    @property
    def device(self) -> Optional[BDeviceType]:
        return self.func_world.device

    @property
    def world_timestep(self) -> Optional[float]:
        return self.func_world.world_timestep

    @property
    def world_subtimestep(self) -> Optional[float]:
        return self.func_world.world_subtimestep

    @property
    def batch_size(self) -> Optional[int]:
        return self.func_world.batch_size

    def _require_state(self) -> WorldStateT:
        if self.world_state is None:
            raise RuntimeError("The world has no state yet: reload it first (WorldEnv's first reset does).")
        return self.world_state

    def step(self) -> Union[float, BArrayType]:
        self.world_state, dt = self.func_world.step(self._require_state())
        return dt

    def reset(
        self,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        self.world_state = self.func_world.reset(self._require_state(), seed=seed, mask=mask, **kwargs)

    def reload(
        self,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        masked = {} if mask is None else {"mask": mask}
        self.world_state = self.func_world.reload(self.world_state, seed=seed, **masked, **kwargs)
        self.reload_generation += 1
        self.reload_mask = mask

    def reload_stage2(
        self,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        self.world_state = self.func_world.reload_stage2(self._require_state(), seed=seed, mask=mask, **kwargs)

    def after_reset(
        self,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        self.world_state = self.func_world.after_reset(self._require_state(), seed=seed, mask=mask, **kwargs)

    def after_reload(
        self,
        *,
        seed : Optional[int] = None,
        mask : Optional[BArrayType] = None,
        **kwargs
    ) -> None:
        self.world_state = self.func_world.after_reload(self._require_state(), seed=seed, mask=mask, **kwargs)

    def close(self) -> None:
        if self.world_state is not None:
            self.func_world.close(self.world_state)
            self.world_state = None

    def is_control_timestep_compatible(self, control_timestep : Optional[float]) -> bool:
        return self.func_world.is_control_timestep_compatible(control_timestep)
