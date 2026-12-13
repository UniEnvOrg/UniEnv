"""Time-major writes and contiguous logical playback across masked lanes."""
import json
import os
from unittest.mock import Mock

import numpy as np
import pytest

from tests_common.trees import assert_tree_equal
from unienv_data.replay_buffer import BatchedReplayBuffer, ReplayBuffer
from unienv_data.samplers import StepSampler
from unienv_data.storages import MappedStorage
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_data.storages.pytorch import PytorchTensorStorage
from unienv_interface.backends.numpy import NumpyComputeBackend as NP
from unienv_interface.space import BoxSpace, DictSpace, TextSpace

NUMBER = BoxSpace(NP, -100, 100, np.int64, shape=())
SPACE = DictSpace(NP, {"x": NUMBER, "s": TextSpace(NP, max_length=8)})
EPISODES = dict(episode_space=NUMBER, episode_storage_cls=HDF5Storage)


def _rows(values):
    return {"x": np.array(values, np.int64), "s": np.array([str(v) for v in values], object)}


def test_equivalent_to_plain(tmp_path):
    path = tmp_path / "batched"
    writer = BatchedReplayBuffer.create(HDF5Storage, SPACE, lanes=3, cache_path=path, **EPISODES)
    writer.append(_rows([1, 2, 3]))
    assert writer.end_episodes([2], np.array([30])) == [0]
    rows = _rows([4, 5, 6])
    writer.append(rows, active=[True, False, True])
    assert_tree_equal(rows, _rows([4, 5, 6]))
    assert_tree_equal(writer.storage.get(4), {"x": np.int64(0), "s": ""})
    writer.append(_rows([7, 8, 9]))
    assert writer.end_episodes([1, 0], np.array([20, 10])) == [1, 2]
    assert writer.open_lanes == (2,)
    writer.dumps()
    assert json.loads((path / "metadata.json").read_text())["episodes_index"] == [
        {"id": 0, "lane": 2, "runs": [[0, 1]]},
        {"id": 1, "lane": 1, "runs": [[0, 1], [2, 1]]},
        {"id": 2, "lane": 0, "runs": [[0, 3]]},
    ]
    with pytest.raises(RuntimeError, match="open episodes"):
        writer.close()
    assert writer.end_episodes([2], np.array([60])) == [3]
    writer.dumps(tmp_path / "copy")
    writer.close()
    assert ReplayBuffer.is_loadable_from(path)
    assert ReplayBuffer.get_space_from_path(path, backend=NP) == SPACE
    assert ReplayBuffer.get_length_from_path(path) == 6
    assert ReplayBuffer.get_capacity_from_path(path) is None
    rb = ReplayBuffer.load_from(path, backend=NP, single_instance_space=SPACE)
    assert type(rb) is ReplayBuffer and rb.single_space is SPACE and not rb.is_mutable
    assert isinstance(rb.storage, MappedStorage)
    assert len(rb.storage._starts) == 4
    with pytest.raises(ValueError, match="read-only"):
        ReplayBuffer.load_from(path, backend=NP, read_only=False)
    with pytest.raises(RuntimeError, match="read-only"):
        rb.append({"x": 4, "s": "4"})
    with pytest.raises(RuntimeError, match="read-only"):
        rb.clear()
    plain = ReplayBuffer.create(HDF5Storage, SPACE, cache_path=tmp_path / "plain", **EPISODES)
    for values, record in [([3], 30), ([2, 8], 20), ([1, 4, 7], 10)]:
        plain.extend(_rows(values), episode_data=record)
    assert rb.get_segments() == plain.get_segments()
    assert rb.get_episode_segments() == plain.get_episode_segments()
    assert_tree_equal(rb.get_episode_data([1, 2, 1, 0]), plain.get_episode_data([1, 2, 1, 0]))
    column = rb.get_column(["x"])
    assert column.get_episode_segments() == plain.get_episode_segments()
    for idx in (0, -2, slice(None), slice(None, None, -1), np.array([1, -1, 2, 2, 1]),
                np.array([], int), np.array([True, False] * 3)):
        assert_tree_equal(rb[idx], plain[idx])
        assert_tree_equal(column[idx], plain[idx]["x"])
    assert_tree_equal(StepSampler(rb, 32, seed=42).sample(), StepSampler(plain, 32, seed=42).sample())
    rb.storage.storage.get = Mock(wraps=rb.storage.storage.get)
    assert_tree_equal(rb[np.array([0, 1, 0, 3, 1])], _rows([3, 2, 3, 1, 2]))
    assert rb.storage.storage.get.call_count == 1
    np.testing.assert_array_equal(rb.storage.storage.get.call_args.args[0], [0, 1, 2])
    sample = np.random.default_rng(42).integers(0, len(rb), size=100)
    assert_tree_equal(rb[sample], plain[sample])
    with pytest.raises(RuntimeError, match="copy the dataset directory"):
        rb.dumps(tmp_path / "reader-copy")
    copy = ReplayBuffer.load_from(tmp_path / "copy", backend=NP)
    assert_tree_equal(copy[:], _rows([3, 2, 8, 1, 4, 7, 6, 9]))
    copy.close()
    rb.close()
    plain.close()


def test_zero_step_lanes_discard_and_reuse(tmp_path):
    writer = BatchedReplayBuffer.create(HDF5Storage, NUMBER, lanes=3, cache_path=tmp_path)
    writer.append(np.arange(3), [False] * 3)
    writer.append(np.arange(3), [False, True, False])
    with pytest.raises(ValueError, match="no open episode"):
        writer.end_episodes([1, 2])
    assert writer.open_lanes == (1,)
    writer.discard_episodes([1])
    writer.dumps()
    empty = ReplayBuffer.load_from(tmp_path, backend=NP)
    assert len(empty) == 0 and empty.get_segments() == [] and empty[:].size == 0
    empty.close()
    writer.append(np.arange(3) + 10, [False, True, False])
    assert writer.end_episodes([1]) == [0]
    writer.dumps()
    writer.close()
    rb = ReplayBuffer.load_from(tmp_path, backend=NP)
    assert rb.episode_space is None and rb.get_segments() == [(0, 1)] and rb[0] == 11
    rb.close()


def test_validation_before_storage_write(tmp_path):
    writer = BatchedReplayBuffer.create(HDF5Storage, SPACE, lanes=2, cache_path=tmp_path, **EPISODES)
    rows = _rows([1, 2])
    for bad in [[True], [0, 1], [[True, False]]]:
        with pytest.raises(ValueError, match="active"):
            writer.append(rows, active=bad)
    with pytest.raises(ValueError, match="shape"):
        writer.append(_rows([1]))
    with pytest.raises(TypeError, match="dtype"):
        writer.append(dict(rows, x=np.ones(2)))
    with pytest.raises(ValueError, match="keys"):
        writer.append({"x": rows["x"]})
    with pytest.raises(TypeError, match="strings"):
        writer.append(dict(rows, s=[3, 4]))
    assert not writer.open_lanes and len(writer.storage) == 0
    writer.append(rows)
    for invalid in ([0, 0], [-1], [2]):
        with pytest.raises(ValueError, match="lanes"):
            writer.end_episodes(invalid)
    with pytest.raises(ValueError, match="requires episode records"):
        writer.end_episodes([0])
    with pytest.raises(ValueError, match="shape"):
        writer.end_episodes([1], np.arange(2))
    writer.discard_episodes(writer.open_lanes)
    writer.close()
    with pytest.raises(RuntimeError, match="closed"):
        writer.append(rows)


def test_interrupted_batched_dump(tmp_path, monkeypatch):
    writer = BatchedReplayBuffer.create(HDF5Storage, NUMBER, lanes=2, cache_path=tmp_path, **EPISODES)
    writer.append(np.arange(2))
    writer.end_episodes([0], np.array([100]))
    writer.dumps()
    writer.end_episodes([1], np.array([200]))
    replace = os.replace

    def interrupt(src, dest):
        if dest == tmp_path / "metadata.json":
            raise OSError("interrupted")
        replace(src, dest)

    monkeypatch.setattr(os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        writer.dumps()
    writer.close()
    old = ReplayBuffer.load_from(tmp_path, backend=NP)
    assert len(old) == 1 and old[0] == 0 and old.get_episode_data(0) == 100
    old.close()


@pytest.mark.parametrize("kwargs", [{}, {"chunks": 1}])
def test_batched_chunks(tmp_path, kwargs):
    space = BoxSpace(NP, 0, 1, np.float64, shape=(128,))
    writer = BatchedReplayBuffer.create(HDF5Storage, space, cache_path=tmp_path, lanes=1024, **kwargs)
    assert writer.storage.root[HDF5Storage.DEFAULT_KEY].chunks == (kwargs.get("chunks", 1024), 128)
    writer.close()


def test_reject_fixed_capacity_storage(tmp_path):
    with pytest.raises(TypeError, match="unbounded storage with extend_length"):
        BatchedReplayBuffer.create(PytorchTensorStorage, NUMBER, cache_path=tmp_path, lanes=2)


@pytest.mark.parametrize("backend", ["parquet", "image", "npz"])
def test_other_row_storages(tmp_path, backend):
    from unienv_data.storages.image_storage import ImageStorage
    from unienv_data.storages.npz_storage import NPZStorage
    from unienv_data.storages.parquet import ParquetStorage

    cls, shape, options = {
        "image": (ImageStorage, (6, 5, 3), dict(format="PNG")),
        "npz": (NPZStorage, (3,), {}),
        "parquet": (ParquetStorage, (3,), dict(piece_size=3)),
    }[backend]
    space = BoxSpace(NP, 0, 255, np.uint8, shape=shape)
    writer = BatchedReplayBuffer.create(cls, space, lanes=2, cache_path=tmp_path, **options)
    rows = np.arange(4 * np.prod(shape), dtype=np.uint8).reshape(4, *shape)
    writer.append(rows[:2], active=[True, False])
    writer.append(rows[2:])
    writer.end_episodes([1, 0])
    writer.dumps()
    writer.close()
    rb = ReplayBuffer.load_from(tmp_path, backend=NP)
    np.testing.assert_array_equal(rb[:], rows[[3, 0, 2]])
    rb.close()


def test_torch_to_hdf5_lanes(tmp_path):
    import torch
    from unienv_data.storages.backend_compat import ToBackendOrDeviceStorage
    from unienv_interface.backends.pytorch import PyTorchComputeBackend as TB

    writer = BatchedReplayBuffer.create(ToBackendOrDeviceStorage, NUMBER.to(backend=TB), HDF5Storage,
                                        backend=NP, lanes=3, cache_path=tmp_path)
    writer.append(torch.arange(3), active=[True, False, True])
    writer.end_episodes([2, 0])
    writer.dumps()
    writer.close()
    rb = ReplayBuffer.load_from(tmp_path, backend=TB)
    torch.testing.assert_close(rb[torch.tensor([0, 1, 0])], torch.tensor([2, 0, 2]))
    rb.close()


def test_abrupt_exit_between_dumps(tmp_path):
    import subprocess
    import sys

    # Bypass Python and HDF5 finalizers in an isolated process.
    script = """
import os, sys
import numpy as np
from unienv_data.replay_buffer import BatchedReplayBuffer
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_interface.backends.numpy import NumpyComputeBackend as NP
from unienv_interface.space import BoxSpace
number = BoxSpace(NP, -100, 100, np.int64, shape=())
w = BatchedReplayBuffer.create(HDF5Storage, number, lanes=2, cache_path=sys.argv[1],
                               episode_space=number, episode_storage_cls=HDF5Storage)
w.append(np.array([1, 2]))
w.end_episodes([1], np.array([20]))
w.dumps()
w.append(np.array([3, 4]))
w.end_episodes([1, 0], np.array([40, 10]))
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True)
    rb = ReplayBuffer.load_from(tmp_path, backend=NP)
    assert rb.get_episode_segments() == [(0, 1, 0)]
    assert rb[0] == 2 and rb.get_episode_data(0) == 20
    rb.close()


def test_nested_empty_groups_match_plain_hdf5(tmp_path):
    space = DictSpace(NP, {"state": DictSpace(NP, {"x": NUMBER, "choices": DictSpace(NP, {})})})
    path = tmp_path / "batched"
    writer = BatchedReplayBuffer.create(HDF5Storage, space, lanes=2, cache_path=path)
    plain = ReplayBuffer.create(HDF5Storage, space, cache_path=tmp_path / "plain")

    def rows(values):
        return {"state": {"x": np.asarray(values), "choices": {}}}

    writer.append(rows([1, 2]))
    writer.append(rows([3, 4]))
    writer.end_episodes([1, 0])
    writer.dumps()
    writer.close()
    plain.extend(rows([2, 4, 1, 3]))
    rb = ReplayBuffer.load_from(path, backend=NP)
    for index in (0, slice(1, 3), np.array([0, 2, 3]), slice(None)):
        assert_tree_equal(rb[index], plain[index])
    rb.close()
    plain.close()
