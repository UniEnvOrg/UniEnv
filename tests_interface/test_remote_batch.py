"""Batch negotiation, same-worker execution, and composed-step order."""

import signal
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from threading import Event, get_ident
from time import sleep

import numpy as np
import pytest

from tests_common.env_worlds import CounterNode, SimWorld
from tests_common.remote_envs import ProbeEnv, connect
from unienv_interface.remote import PROTOCOL_VERSION, RemoteError, RemoteServer, wire
from unienv_interface.remote.transport import MemoryTransport
from unienv_interface.world import WorldEnv
from unienv_interface.world.node import WorldNode
from unienv_interface.world.nodes.combined_node import CombinedWorldNode


class _TraceWorld(SimWorld):
    def __init__(self, *, asynchronous=False):
        super().__init__(None if asynchronous else .01, batch_size=2)
        self.trace = []
        self.dt = np.zeros(2, np.float32)
        self.fail = None

    def step(self):
        self.steps += 1
        self.trace.append(('tick', self.steps))
        if self.steps == self.fail:
            raise ValueError('tick failed')
        self.dt[:] = (.0625 * self.steps, .125 * self.steps)
        return self.dt  # same buffer each tick


class _TraceNode(CounterNode):
    def __init__(self, world, *, asynchronous=False):
        super().__init__(world, control_timestep=None if asynchronous else .04,
                         update_timestep=None if asynchronous else .02, with_signals=True)
        self.pre_environment_step_priorities = {20, 0}
        self.post_environment_step_priorities = {10, -5}

    def set_next_action(self, action):
        self.world.trace.append(('action', str(action.dtype), action.tolist()))
        super().set_next_action(action)

    def pre_environment_step(self, dt, *, priority=0):
        self.world.trace.append(('pre', priority, dt))

    def post_environment_step(self, dt, *, priority=0):
        self.world.trace.append(('post', priority, dt.tolist() if isinstance(dt, np.ndarray) else dt))
        super().post_environment_step(dt, priority=priority)

    def get_observation(self):
        self.world.trace.append(('observation',))
        return self.value  # the next getter deliberately mutates it

    def get_reward(self):
        self.world.trace.append(('reward',))
        self.value[:, 0] += 2
        return super().get_reward()

    def get_termination(self):
        self.world.trace.append(('termination',))
        return super().get_termination()

    def get_truncation(self):
        self.world.trace.append(('truncation',))
        return super().get_truncation()

    def get_info(self):
        self.world.trace.append(('info',))
        return {'control_step_elapsed_time': -1}


class _LegacyServer(RemoteServer):
    def _protocol_call(self, connection, method, args, kwargs):
        if method == 'hello':
            kwargs = {k: v for k, v in kwargs.items() if k != 'features'}
        return super()._protocol_call(connection, method, args, kwargs)


def _requests(client, monkeypatch):
    requests = []
    request = client._request

    def counted(target, method, args, kwargs, **options):
        requests.append((target, method, args))
        return request(target, method, args, kwargs, **options)

    monkeypatch.setattr(client, '_request', counted)
    return requests


def _same_results(a, b):
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same_results(a[k], b[k])
    elif isinstance(a, tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same_results(x, y)
    else:
        assert type(a) is type(b) and a == b


def _remote_root(monkeypatch, *, batching=False, old_peer=False, asynchronous=False,
                 transport='memory', fail=None):
    world = _TraceWorld(asynchronous=asynchronous)
    world.fail = fail
    node = _TraceNode(world, asynchronous=asynchronous)
    with (_LegacyServer if old_peer else RemoteServer)() as server:
        server.register('sim/world', world)
        server.register('sim/node', node)
        with connect(server, transport) as client:
            options = {} if batching is None else {'remote_batching': batching}
            env = WorldEnv(client.world('sim/world'), client.node('sim/node'), **options)
            if old_peer:
                # A composer that builds the executor and then falls back per entry
                # would still have the same request count, but miss the fast path.
                assert env._batch_calls is None
            requests = _requests(client, monkeypatch)
            env.reset()
            assert all(method != 'batch' for _, method, _ in requests)
            requests.clear()
            world.trace.clear()
            action = np.array([[.25], [.5]], np.float32)
            if fail is None:
                value = env.step(action)
            else:
                with pytest.raises(RemoteError) as error:
                    env.step(action)
                value = (error.value.type, error.value.message, error.value.batch_index)
            return value, world.trace.copy(), requests.copy()


@pytest.mark.parametrize('transport', ['memory', 'tcp', 'websocket'])
def test_wholly_remote_step_trace_dtypes_and_count(monkeypatch, transport):
    if transport == 'websocket':
        pytest.importorskip('websockets')
    legacy, trace, calls = _remote_root(monkeypatch, transport=transport)
    fused, fused_trace, fused_calls = _remote_root(monkeypatch, batching=None, transport=transport)
    _same_results(legacy, fused)
    assert trace == fused_trace
    assert trace[:7] == [('action', 'float32', [[.25], [.5]]), ('pre', 20, .02), ('pre', 0, .02),
                         ('tick', 1), ('tick', 2), ('post', 10, .02), ('post', -5, .02)]
    assert trace[-5:] == [(x,) for x in ('observation', 'reward', 'termination', 'truncation', 'info')]
    np.testing.assert_array_equal(fused[4]['control_step_elapsed_time'], np.array([.625, 1.25], np.float32))
    np.testing.assert_array_equal(fused[0], np.array([[1], [2]], np.float32))
    assert len(calls) == 18
    assert [m for _, m, _ in fused_calls] == ['batch']
    assert [(target, method) for target, method, *_ in fused_calls[0][2][0]] == [x[:2] for x in calls]


def test_dynamic_dt_barrier_and_old_peer(monkeypatch):
    legacy, trace, calls = _remote_root(monkeypatch, asynchronous=True)
    fallback, fallback_trace, fallback_calls = _remote_root(monkeypatch, batching=None, old_peer=True,
                                                            asynchronous=True)
    fused, fused_trace, fused_calls = _remote_root(monkeypatch, batching=True, asynchronous=True)
    _same_results(legacy, fallback)
    _same_results(legacy, fused)
    assert trace == fallback_trace == fused_trace
    assert ('pre', 20, None) in trace and ('post', 10, [.0625, .125]) in trace
    assert [x[:2] for x in calls] == [x[:2] for x in fallback_calls]
    assert len(calls) == 11
    assert [m for _, m, _ in fused_calls] == ['batch', 'batch']
    assert fused_calls[0][2][0][-1][:2] == ['sim/world', 'step']


def test_composed_step_stops_at_host_error(monkeypatch):
    legacy, trace, _ = _remote_root(monkeypatch, fail=2)
    fused, fused_trace, requests = _remote_root(monkeypatch, batching=True, fail=2)
    assert fused[:2] == legacy[:2] == ('ValueError', 'tick failed')
    assert fused[2] == 4
    assert fused_trace == trace and trace[-1] == ('tick', 2)
    assert [m for _, m, _ in requests] == ['batch']


class _HookNode(WorldNode):
    def __init__(self, world, trace, name, ratio):
        self.world, self.trace, self.name = world, trace, name
        self.control_timestep, self.update_timestep = .04, .02 * ratio
        self.pre_environment_step_priorities = {20}
        self.post_environment_step_priorities = {0}

    def pre_environment_step(self, dt, *, priority=0):
        self.trace.append(('pre', self.name, priority, dt))

    def post_environment_step(self, dt, *, priority=0):
        self.trace.append(('post', self.name, priority, dt))


def _mixed_step(batching, monkeypatch):
    world = _TraceWorld()
    with RemoteServer() as server:
        server.register('world', world)
        for name, ratio in [('a', 1), ('c', 1), ('d', 2), ('e', 1)]:
            server.register(name, _HookNode(world, world.trace, name, ratio))
        with server.connect() as client, server.connect() as other:
            rw = client.world('world')
            nodes = [client.node('a'), _HookNode(rw, world.trace, 'b', 1), client.node('c'), client.node('d')]
            other_root = other.node('e')
            # The same hosted world, viewed through a second connection for the root's callbacks.
            other_root.world = rw
            root = CombinedWorldNode('root', nodes, root_node=other_root)
            env = WorldEnv(rw, root, remote_batching=batching)
            requests = _requests(client, monkeypatch)
            other_requests = _requests(other, monkeypatch)
            env.reset()
            requests.clear()
            other_requests.clear()
            output = env.step(None)
            return output, list(world.trace), requests, other_requests


def test_mixed_ties_ratios_local_and_connection_barriers(monkeypatch):
    legacy, trace, calls, other = _mixed_step(False, monkeypatch)
    fused, fused_trace, fused_calls, fused_other = _mixed_step(True, monkeypatch)
    _same_results(legacy, fused)
    assert trace == fused_trace
    assert trace[:7] == [('pre', 'a', 20, .02), ('pre', 'b', 20, .02), ('pre', 'c', 20, .02),
                         ('pre', 'd', 20, .04), ('pre', 'e', 20, .02), ('tick', 1), ('tick', 2)]
    assert [call[:2] for call in other] == [call[:2] for call in fused_other]
    assert all(method != 'batch' for _, method, _ in fused_other)
    batches = [args[0] for _, method, args in fused_calls if method == 'batch']
    assert batches[0] == [['c', 'pre_environment_step', [.02], {'priority': 20}],
                          ['d', 'pre_environment_step', [.04], {'priority': 20}]]
    assert (len(calls) + len(other), len(fused_calls) + len(fused_other)) == (22, 16)


def _step(name='probe', action=None):
    return name, 'step', [action], {}


@pytest.mark.parametrize('index', [0, 1, 2])
def test_error_position_prefix_and_no_later_calls(index):
    host = ProbeEnv()
    with RemoteServer() as server:
        server.register('probe', host)
        with server.connect() as client:
            calls = [_step(action='fail' if i == index else None) for i in range(3)]
            with pytest.raises(RemoteError) as error:
                client._batch(calls)
            exc = error.value
            assert (exc.type, exc.message, exc.batch_index) == ('ValueError', 'step failed on purpose', index)
            assert 'Traceback' in exc.remote_traceback
            assert str(exc).startswith('ValueError: step failed on purpose\n')
            assert len(exc.batch_results) == host.count == index
            for i, result in enumerate(exc.batch_results, 1):
                np.testing.assert_array_equal(result[0], np.full(2, i, np.float32))


def test_batch_preflight_checks_all_groups_allowlist_and_lease():
    with RemoteServer() as server:
        first, second = ProbeEnv(), ProbeEnv()
        server.register('probe', first)
        server.register('second', second)
        server.register_factory('factory', ProbeEnv)
        with server.connect() as client:
            for wrong, kind in [(_step('second'), 'ValueError'), (_step('factory'), 'PermissionError'),
                                (('probe', 'close', [], {}), 'AttributeError')]:
                with pytest.raises(RemoteError) as error:
                    client._batch([_step(), wrong])
                assert (error.value.type, error.value.batch_index, error.value.batch_results) == (kind, 1, ())
                assert first.count == second.count == 0


def test_batch_applies_earlier_space_updates_on_error(monkeypatch):
    with RemoteServer() as server:
        server.register('probe', ProbeEnv())
        with server.connect() as client:
            env = client.env('probe')
            updates = []
            apply = client._apply_updates

            def track(update):
                updates.append(update)
                apply(update)

            monkeypatch.setattr(client, '_apply_updates', track)
            with pytest.raises(RemoteError) as error:
                client._batch([('probe', 'reset', [], {'size': 4}), ('probe', 'render', [], {}),
                               _step(action='fail')])
            assert env.observation_space.shape == (4,)
            assert error.value.batch_results[0][1].shape == (4,)
            assert len(updates) == 1 and 'probe' in updates[0]


def test_timeout_names_the_pending_entry_and_does_not_replay():
    class Delayed(ProbeEnv):
        def step(self, action):
            if action == 'slow':
                sleep(.10)
            return super().step(action)

    host = Delayed()
    with RemoteServer() as server:
        server.register('probe', host)
        with server.connect() as client:
            client.timeout = .05
            with pytest.raises(TimeoutError) as single:
                client.env('probe').step('slow')
            # Drain the timed-out call, then test a slow *second* batch entry.
            client.timeout = None
            client.env('probe').render()
            client.timeout = .05
            with pytest.raises(TimeoutError) as batch:
                client._batch([_step(), _step(action='slow')])
            assert str(batch.value) == str(single.value)
            assert batch.value.batch_index == 1
            assert not client.closed
            client.timeout = 2
            client.env('probe').render()  # fence the old worker queue on the same connection
            assert host.count == 3


def test_slow_control_step_gets_a_fresh_timeout_for_each_entry(monkeypatch):
    class SlowWorld(_TraceWorld):
        def step(self):
            sleep(.15)
            return super().step()

    def run(batching):
        world = SlowWorld()
        node = _TraceNode(world)
        with RemoteServer() as server:
            server.register('world', world)
            server.register('node', node)
            with server.connect(timeout=.4) as client:
                env = WorldEnv(client.world('world'), client.node('node'), remote_batching=batching)
                calls = _requests(client, monkeypatch)
                value = env.step(np.ones((2, 1), np.float32))
                assert world.steps == 4
                assert len(calls) == (1 if batching else 18)
                return value, world.trace

    single, trace = run(False)
    batch, batch_trace = run(True)
    _same_results(single, batch)
    assert trace == batch_trace


def test_two_32kb_step_results_fit_individual_40kb_frames(monkeypatch):
    class LargerNode(_TraceNode):
        def get_observation(self):
            return np.full(8000, self.world.steps, np.float32)

        def get_info(self):
            return {'large': np.full(8000, -self.world.steps, np.float32)}

    def run(batching):
        world = _TraceWorld()
        with RemoteServer() as server:
            server.register('world', world)
            server.register('node', LargerNode(world))
            with connect(server, 'tcp', max_frame_size=40000) as client:
                env = WorldEnv(client.world('world'), client.node('node'), remote_batching=batching)
                calls = _requests(client, monkeypatch)
                result = env.step(np.ones((2, 1), np.float32))
                assert len(calls) == (1 if batching else 18)
                assert result[0].nbytes == result[4]['large'].nbytes == 32000
                return result

    _same_results(run(False), run(True))


def test_oversize_single_entry_errors_before_running_the_suffix():
    host = ProbeEnv(size=1800)
    with RemoteServer(max_frame_size=12000) as server:
        server.register('probe', host)
        with server.connect() as client:
            before, after = client._batch([_step(), _step()])
            assert before[0].nbytes + after[0].nbytes > 12000
            with pytest.raises(RemoteError, match='Frame .* exceeds') as error:
                client._batch([_step(), ('probe', 'reset', [], {'size': 4000}), _step()])
            assert error.value.batch_index == 1 and len(error.value.batch_results) == 1
            assert host.count == 3


def test_batch_snapshots_large_live_values_before_later_calls():
    from tests_common.remote_envs import LiveImageEnv

    host = LiveImageEnv(image_shape=(64, 64, 3))
    with RemoteServer() as server:
        server.register('probe', host)
        with server.connect() as client:
            calls = [_step(action=np.ones(3, np.float32))] * 2
            first, second = client._batch(calls)
            assert first[0]['image'].dtype == second[0]['image'].dtype == np.uint8
            assert np.all(first[0]['image'] == 1) and np.all(second[0]['image'] == 2)
            # The client can receive the last result before the worker cleans up.
            client.env('probe').render()  # fence the same worker
            assert server._connections and not any(c.batch_limits for c in server._connections)


def test_legacy_client_sees_no_batch_descriptors_or_permissions():
    with RemoteServer() as server:
        server.register('probe', ProbeEnv())
        client, transport = MemoryTransport.pair()
        try:
            server._accept(transport)
            client.send(*wire.encode([1, '', 'hello', [], {'version': PROTOCOL_VERSION}]))
            document, buffers = client.recv()
            _, status, hello = wire.restore(wire.parse(document), buffers)
            assert status == 0
            assert 'features' not in hello and 'group' not in hello['resources']['probe']
            for command in ([2, '', 'batch', [[list(_step())]], {}], [3, '', 'batch_cancel', [2, 0], {}]):
                client.send(*wire.encode(command))
                document, buffers = client.recv()
                _, status, error = wire.restore(wire.parse(document), buffers)
                assert status == 1 and 'not negotiated' in error[1]
        finally:
            client.close()


def test_same_group_worker_does_not_interleave_another_request(monkeypatch):
    class TracedEnv(ProbeEnv):
        def step(self, action):
            trace.append(action)
            return super().step(action)

    host, trace, queued = TracedEnv(), [], Event()
    with RemoteServer() as server:
        server.register('probe', host)
        dispatch = server._dispatch

        def observed(connection, message, buffers):
            dispatch(connection, message, buffers)
            if message[1:] == ['probe', 'step', ['other'], {}]:
                queued.set()

        monkeypatch.setattr(server, '_dispatch', observed)
        with server.connect() as first, server.connect() as second, ThreadPoolExecutor() as pool:
            batch = pool.submit(first._batch, [_step(action='block'), _step(action='inside')])
            try:
                assert host.entered.wait(2)
                single = pool.submit(second.env('probe').step, 'other')
                assert queued.wait(2)
            finally:
                host.release.set()
            batch.result(timeout=2)
            single.result(timeout=2)
            assert trace == ['block', 'inside', 'other']


def test_host_error_has_identical_traceback_and_text_in_a_batch():
    with RemoteServer() as server:
        server.register('probe', ProbeEnv())
        with server.connect() as client:
            with pytest.raises(RemoteError) as single:
                client.env('probe').step('fail')
            with pytest.raises(RemoteError) as batch:
                client._batch([_step(), _step(action='fail')])
            assert str(batch.value) == str(single.value)
            assert batch.value.batch_index == 1 and single.value.batch_index is None
            assert not client.closed  # the host already stopped the batch


def test_disconnect_stops_the_batch_at_the_inflight_entry(monkeypatch):
    from unienv_interface.remote.server import _Connection

    host, disconnected = ProbeEnv(), Event()
    close = _Connection.close

    def observed(connection):
        close(connection)
        disconnected.set()

    monkeypatch.setattr(_Connection, 'close', observed)
    with RemoteServer() as server:
        server.register('probe', host)
        with server.connect() as client, ThreadPoolExecutor() as pool:
            future = pool.submit(client._batch, [_step(action='block'), _step(), _step()])
            try:
                assert host.entered.wait(2)
                client.close()
                assert disconnected.wait(2)
            finally:
                host.release.set()
            with pytest.raises(ConnectionError):
                future.result(timeout=2)
        with server.connect() as verifier:
            verifier.env('probe').render()
            assert host.count == 1


def test_missing_elapsed_time_stops_before_next_tick_and_hooks(monkeypatch):
    class BadWorld(_TraceWorld):
        def step(self):
            dt = super().step()
            return None if self.steps == 3 else dt

    def run(batching):
        world = BadWorld()
        with RemoteServer() as server:
            server.register('world', world)
            server.register('node', _TraceNode(world))
            with server.connect() as client:
                env = WorldEnv(client.world('world'), client.node('node'), remote_batching=batching)
                requests = _requests(client, monkeypatch)
                with pytest.raises(AssertionError, match=r'World.step\(\) must return the elapsed time, not None.'):
                    env.step(np.ones((2, 1), np.float32))
                assert world.steps == 3
                assert world.trace[-1] == ('tick', 3)
                if batching:
                    assert [method for _, method, _ in requests] == ['batch']
                return world.trace

    assert run(True) == run(False)


def test_failed_pending_call_does_not_advance_the_next_local_counter(monkeypatch):
    for batching in (False, True):
        world = _TraceWorld()
        world.fail = 1
        with RemoteServer() as server:
            server.register('world', world)
            for name, ratio in [('a', 1), ('b', 2)]:
                server.register(name, _HookNode(world, world.trace, name, ratio))
            with server.connect() as client:
                env = WorldEnv(client.world('world'), [client.node('a'), client.node('b')], remote_batching=batching)
                requests = _requests(client, monkeypatch)
                with pytest.raises(RemoteError, match='tick failed'):
                    env.step(None)
                assert env.node._update_substeps == 1
                if batching:
                    assert [method for _, method, _ in requests] == ['batch']


def test_elapsed_results_are_saved_in_tick_order():
    class NonAssociativeWorld(_TraceWorld):
        def step(self):
            dt = super().step()
            dt[:] = 2**24 if self.steps == 1 else 1
            return dt

    for batching in (False, True):
        world = NonAssociativeWorld()
        with RemoteServer() as server:
            server.register('world', world)
            server.register('node', _TraceNode(world))
            with server.connect() as client:
                env = WorldEnv(client.world('world'), client.node('node'), remote_batching=batching)
                info = env.step(np.ones((2, 1), np.float32))[-1]
                np.testing.assert_array_equal(info['control_step_elapsed_time'], np.full(2, 2**24, np.float32))


def test_composer_splits_two_workers_on_one_connection(monkeypatch):
    traces = []
    for batching in (False, True):
        physical, node_world = _TraceWorld(), _TraceWorld()
        node_world.trace = physical.trace
        with RemoteServer() as server:
            server.register('physical', physical)
            server.register('other', node_world)
            server.register('node', _TraceNode(node_world))
            with server.connect() as client:
                env = WorldEnv(client.world('physical'), client.node('node'), remote_batching=batching)
                requests = _requests(client, monkeypatch)
                value = env.step(np.ones((2, 1), np.float32))
                traces.append((physical.trace, value))
                assert len(requests) == (5 if batching else 18)
                if batching:
                    assert all(method == 'batch' and len({call[0] for call in args[0]}) == 1
                               for _, method, args in requests)
    assert traces[0][0] == traces[1][0]
    _same_results(traces[0][1], traces[1][1])


def test_aggregate_request_too_large_falls_back_before_sending(monkeypatch):
    host, seen = ProbeEnv(), []
    with RemoteServer(max_frame_size=40000) as server:
        server.register('probe', host)
        original = server._dispatch

        def dispatch(connection, message, buffers):
            seen.append(message[2])
            original(connection, message, buffers)

        monkeypatch.setattr(server, '_dispatch', dispatch)
        with server.connect() as client:
            action = np.zeros(8000, np.float32)
            results = client._batch([_step(action=action), _step(action=action)])
            assert [result[1] for result in results] == [1., 2.]
            assert seen == ['hello', 'step', 'step']


def test_remote_world_alone_enables_tick_batching(monkeypatch):
    world = _TraceWorld()
    with RemoteServer() as server:
        server.register('world', world)
        with server.connect() as client:
            proxy = client.world('world')
            local = _HookNode(proxy, world.trace, 'local', 1)
            requests = _requests(client, monkeypatch)
            WorldEnv(proxy, local).step(None)
            assert [method for _, method, _ in requests] == ['batch', 'batch']
            assert all([entry[1] for entry in args[0]] == ['step', 'step'] for _, _, args in requests)
            requests.clear()
            WorldEnv(proxy, local, remote_batching=False).step(None)
            assert [method for _, method, _ in requests] == ['step'] * 4


@pytest.mark.parametrize('position', ['child', 'root'])
def test_combined_proxy_alone_enables_batching_with_a_local_world(monkeypatch, position):
    local_world, hosted_world = _TraceWorld(), _TraceWorld()
    hosted = _HookNode(hosted_world, hosted_world.trace, 'hosted', 1)
    hosted.pre_environment_step_priorities = {20, 10}
    hosted.post_environment_step_priorities = {0, -5}
    passive = WorldNode()
    passive.name, passive.world = 'passive', local_world
    with RemoteServer() as server:
        server.register('node', hosted)
        with server.connect() as client:
            node = client.node('node')
            node.world = local_world
            if position == 'root':
                combined = CombinedWorldNode('combined', [passive], root_node=node)
            else:
                combined = CombinedWorldNode('combined', [passive, node])
            requests = _requests(client, monkeypatch)
            WorldEnv(local_world, combined).step(None)
            assert [method for _, method, _ in requests] == ['batch'] * 4 + ['get_info']
            requests.clear()
            WorldEnv(local_world, combined, remote_batching=False).step(None)
            assert [method for _, method, _ in requests] == (
                ['pre_environment_step'] * 2 + ['post_environment_step'] * 2
            ) * 2 + ['get_info']


def _observe_cancels(server, monkeypatch):
    handled, cancels = Event(), []
    protocol_call = server._protocol_call

    def observe(connection, method, args, kwargs):
        result = protocol_call(connection, method, args, kwargs)
        if method == 'batch_cancel':
            cancels.append(args)
            handled.set()
        return result

    monkeypatch.setattr(server, '_protocol_call', observe)
    return handled, cancels


def _aborted_step_trace(monkeypatch, transport, *, batching, interrupt=False):
    class SlowWorld(_TraceWorld):
        def __init__(self):
            super().__init__()
            self.entered, self.resume = Event(), Event()

        def step(self):
            dt = super().step()
            if self.steps == 3:
                self.entered.set()
                assert self.resume.wait(5)
            return dt

    world, other, waiting = SlowWorld(), ProbeEnv(), Event()
    if interrupt and batching:
        # The worker can already be on tick three while earlier entry frames
        # are still in transit. Deliver SIGINT when the client waits for it.
        from unienv_interface.remote import client as client_module

        class ObserveReplies(SimpleQueue):
            waits = 0

            def get(self, *args, **kwargs):
                self.waits += 1
                if self.waits == 10:  # zero-based entry 9: the third tick
                    waiting.set()
                return super().get(*args, **kwargs)

        monkeypatch.setattr(client_module, 'SimpleQueue', ObserveReplies)

    with RemoteServer() as server:
        server.register_recursive('sim', WorldEnv(world, _TraceNode(world)))
        server.register('other', other)
        handled, cancels = _observe_cancels(server, monkeypatch)
        with connect(server, transport) as client, client.subscribe('other') as events, ThreadPoolExecutor() as pool:
            env = WorldEnv(client.world('sim/world'), client.node('sim/node'), remote_batching=batching)
            client.timeout = 3 if interrupt else .15
            action = np.ones((2, 1), np.float32)
            unrelated = pool.submit(client._request, 'other', 'step', ['block'], {}, timeout=4)
            try:
                assert other.entered.wait(2)
                if interrupt:
                    caller = get_ident()

                    def interrupt_wait():
                        assert world.entered.wait(2)
                        if batching:
                            assert waiting.wait(2)
                        signal.pthread_kill(caller, signal.SIGINT)

                    signal_fut = pool.submit(interrupt_wait)
                with pytest.raises(KeyboardInterrupt if interrupt else TimeoutError) as error:
                    env.step(action)
                if interrupt:
                    signal_fut.result(timeout=2)
                assert world.entered.is_set() and not client.closed
                if batching:
                    assert handled.wait(2)  # let the reader record the cancel before releasing the tick
                    assert len(cancels) == 1 and cancels[0][1] == 9
                    assert cancels[0][0] not in client._pending
                    if not interrupt:
                        assert error.value.batch_index == 9
                else:
                    assert not cancels
            finally:
                world.resume.set()
                other.release.set()

            client.timeout = 2
            assert unrelated.result(timeout=2)[1] == 1.0
            assert events.next(timeout=2).value[1] == 1.0
            client.env('sim').render()  # fence the cancelled worker on the same connection
            assert world.steps == 3 and world.trace[-1] == ('tick', 3)
            result = env.step(action)
            assert world.steps == 7
            client.env('other').step(None)
            assert events.next(timeout=2).value[1] == 2.0
            return str(error.value), world.trace, result


@pytest.mark.parametrize('transport', ['memory', 'tcp', 'websocket'])
def test_timeout_during_third_tick_stops_before_tick_four_and_its_hooks(monkeypatch, transport):
    if transport == 'websocket':
        pytest.importorskip('websockets')
    single = _aborted_step_trace(monkeypatch, transport, batching=False)
    batch = _aborted_step_trace(monkeypatch, transport, batching=True)
    assert single[:2] == batch[:2]
    _same_results(single[2], batch[2])


@pytest.mark.skipif(not hasattr(signal, 'pthread_kill'), reason='needs a signal sent to the calling thread')
def test_ctrl_c_during_third_tick_matches_per_call_and_leaves_client_usable(monkeypatch):
    single = _aborted_step_trace(monkeypatch, 'memory', batching=False, interrupt=True)
    batch = _aborted_step_trace(monkeypatch, 'memory', batching=True, interrupt=True)
    assert single[:2] == batch[:2]
    _same_results(single[2], batch[2])


def test_local_reply_decode_failure_abandons_unstarted_entries(monkeypatch):
    host = ProbeEnv()
    with RemoteServer() as server:
        server.register('probe', host)
        handled, cancels = _observe_cancels(server, monkeypatch)
        with server.connect() as client:
            def refuse(*args):
                # Let the worker enter the second call before rejecting the first result.
                assert host.entered.wait(2)
                raise TypeError('client could not decode the result')

            with monkeypatch.context() as patch:
                patch.setattr(client, '_decode_response', refuse)
                try:
                    with pytest.raises(TypeError, match='client could not decode'):
                        client._batch([_step(), _step(action='block'), _step()])
                    assert not client.closed and handled.wait(2)
                    assert cancels[0][1] == 0
                finally:
                    host.release.set()
            client.env('probe').render()
            assert host.count == 2


def test_cancel_keeps_the_timed_out_entry_even_if_it_is_queued(monkeypatch):
    host = ProbeEnv()
    with RemoteServer() as server:
        server.register('probe', host)
        handled, cancels = _observe_cancels(server, monkeypatch)
        with server.connect(timeout=.15) as client, ThreadPoolExecutor() as pool:
            blocked = pool.submit(client._request, 'probe', 'step', ['block'], {}, timeout=4)
            try:
                assert host.entered.wait(2)
                with pytest.raises(TimeoutError) as error:
                    client._batch([_step(), _step(), _step()])
                assert error.value.batch_index == 0 and handled.wait(2)
                assert cancels[0][1] == 0 and host.count == 0
            finally:
                host.release.set()
            assert blocked.result(timeout=2)[1] == 1.0
            client.timeout = 2
            client.env('probe').render()
            assert host.count == 2  # original call plus the late entry, no suffix
            assert server._connections and not any(c.batch_limits for c in server._connections)
            assert client._request('', 'batch_cancel', cancels[0], {}) is None  # completed: no-op
