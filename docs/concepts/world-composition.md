# World Composition

UniEnv can build an environment from smaller pieces instead of forcing everything into one monolithic class.

The relevant abstractions are:

- `World`: the shared simulator or runtime
- `WorldNode`: one subsystem layered on top of that world
- `WorldEnv`: an `Env` that composes a world and one or more nodes

## `World`

`World` owns the underlying runtime state.

Typical responsibilities:

- stepping the simulator or real-time clock
- resetting or reloading the runtime
- exposing a backend, device, and optional batch size
- coordinating timestep information

UniEnv includes `RealWorld`, which measures wall-clock elapsed time and is useful for real-time control loops.

## `WorldNode`

A `WorldNode` represents one logical concern inside the world, such as:

- a robot controller
- a sensor
- a reward model
- a termination rule
- an object or scene component

Nodes expose some combination of:

- `action_space`
- `observation_space`
- `context_space`
- reward, termination, and truncation signals
- rendering output

## Lifecycle

`WorldEnv` drives a staged lifecycle around the world and its nodes.

Reset flow:

1. `World.reset()`
2. node `reset(...)`
3. `World.after_reset()`
4. node `after_reset(...)`
5. read context, observation, and info

Reload flow:

1. `World.reload()`
2. node `reload(...)`: nodes add their entities
3. `World.reload_stage2()`
4. node `reload_stage2(...)`: nodes edit the scene before it is compiled
5. `World.after_reload()`: the world compiles the scene
6. node `after_reload(...)`
7. read context, observation, and info

The second stage is for edits that need every node's entities but must happen before compilation, such as per-environment changes to an Isaac Lab stage after its environments are cloned and before the simulation starts, or changes to entities another node added. Both `reload_stage2` methods do nothing by default.

Step flow:

1. node receives the next action
2. node `pre_environment_step(...)`
3. `World.step()`
4. node `post_environment_step(...)`
5. read observation, reward, done flags, and info

## Priorities

Nodes opt into lifecycle callbacks through priority sets such as:

- `reset_priorities`
- `reload_priorities`
- `reload_stage2_priorities`
- `after_reset_priorities`
- `after_reload_priorities`
- `pre_environment_step_priorities`
- `post_environment_step_priorities`

Higher priorities run earlier.

This lets you coordinate scene setup order, controller updates, reward computation, and sensor refreshes without hard-coding everything into one call site.

## Combined Nodes

If you pass multiple nodes to `WorldEnv`, UniEnv wraps them in a `CombinedWorldNode`.

That gives you:

- one environment surface
- aggregated spaces and signals
- nested node lookup helpers such as `get_node(...)`

Use `promote_keys` to move selected child keys to the top level of `context`, `observation`, or `info`. For example, `CombinedWorldNode("env", nodes, promote_keys={"info": ["success"]})` moves `info["task"]["success"]` to `info["success"]`. The `task` entry is removed if no keys remain. Context and observation spaces reflect the same moves as their values. `CombinedFuncWorldNode` supports the same option; actions are unchanged.

A key must come from at most one child and cannot collide with a child node name or a top-level root entry. A key no child provides is ignored; stateful spaces are checked again after `after_reload`, when their final keys are known. A channel with an actual promotion stays a dictionary even with `direct_return=True`.

## Functional Worlds And Nodes As Stateful Ones

`FuncWorld` and `FuncWorldNode` are the functional twins of `World` and `WorldNode`: their state is passed in and returned rather than kept, which suits JAX (`jit`, `vmap`, `lax.scan`, `grad`). `FuncWorldEnv` composes them into a `FuncEnv`, and `FuncEnvBasedEnv` turns that into a stateful `Env`.

Like the stateful `reload`, the functional one can reload only some environments: `FuncWorldEnv.reload(state, mask=...)` passes the mask to `FuncWorld.reload` and, with each node's current state, to `FuncWorldNode.reload(world_state, node_state=..., mask=...)`, so the nodes keep the other environments' state; the context and observation returned are the selected rows. By default a masked reload resets the selected environments, as the stateful defaults do. The mask and node state are passed only for a masked reload, so worlds and nodes written without them keep working for full reloads.

To use a functional world or node where a stateful one is expected, for example to compose functional nodes with stateful ones in one `WorldEnv`, wrap them:

```python
from unienv_interface.world import FuncWorldBasedWorld, FuncWorldNodeBasedNode, WorldEnv

world = FuncWorldBasedWorld(func_world)                 # keeps the world state in world.world_state
nodes = [FuncWorldNodeBasedNode(node, world) for node in func_nodes]
env = WorldEnv(world, nodes)                            # the first reset reloads, as usual
```

- `FuncWorldBasedWorld` runs each lifecycle call (`step`, `reset`, `reload`, `reload_stage2`, `after_reset`, `after_reload`, `close`) on its `world_state` and stores the state returned. A masked `reload` is passed on with its mask, and the nodes then reload only those environments.
- `FuncWorldNodeBasedNode` keeps the node's state in `node_state` and passes the shared `world.world_state` to each functional call, storing both states returned. The world state is threaded through the nodes in the composer's priority order, as `FuncWorldEnv` does, so both compositions give the same results.
- The adapter reads the node's name, spaces, timesteps, signal flags, render attributes and priority sets from the functional node, so spaces it finalizes in `after_reload` show through. A full reload starts the node's state afresh; a masked one passes the node's current state and the mask to `FuncWorldNode.reload`. The states returned at successive reload priorities are merged as in `FuncWorldEnv` (a wrapped `CombinedFuncWorldNode` merges its children's partial states).

## When To Use World Composition

Use the world/node stack when:

- your environment is naturally composed from reusable subsystems
- you need clear ordering around scene construction and runtime updates
- you want one simulator world to power multiple observation or control components

If your environment is simple and self-contained, a direct `Env` or `FuncEnv` can still be the better fit.
