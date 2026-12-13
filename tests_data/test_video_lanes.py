"""Lane-local encoders, bounded file descriptors, and mixed time-major storage."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("av")
from tests_common.storage_video import LOSSLESS_RGB_KWARGS
from unienv_data.replay_buffer import BatchedReplayBuffer, ReplayBuffer
from unienv_data.storages import DictStorage
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_data.storages.video_storage import VideoStorage
from unienv_interface.backends.numpy import NumpyComputeBackend as NP
from unienv_interface.space import BoxSpace, DictSpace

RGB = BoxSpace(NP, 0, 255, np.uint8, shape=(8, 8, 3))
SPACE = DictSpace(NP, {"rgb": RGB, "x": BoxSpace(NP, 0, 255, np.int64, shape=())})


def _mixed(path, limit):
    return BatchedReplayBuffer.create(
        DictStorage, SPACE, {"x": HDF5Storage, "rgb": VideoStorage}, lanes=3, cache_path=path,
        key_kwargs={"rgb": dict(LOSSLESS_RGB_KWARGS, max_open_bytes=limit)},
    )


def _rows(step):
    return {"rgb": np.random.default_rng(step).integers(0, 256, (3, 8, 8, 3), dtype=np.uint8),
            "x": np.arange(3) + 3 * step}


@pytest.mark.parametrize("limit", [0, 1 << 30])
def test_mixed_video_and_numeric(tmp_path, limit):
    w = _mixed(tmp_path, limit)
    video = w.storage.storage_map["rgb"]
    path = tmp_path / "storage" / "rgb"
    w.append(_rows(0))
    assert video._open_bytes <= limit
    assert len(list(path.glob(".active-*"))) == (3 if not limit else 0)
    w.append(_rows(1), [False, True, False])
    w.end_episodes([1])
    w.dumps()
    assert sorted(p.name for p in path.glob("[0-9]*.mkv")) == ["1_0_1.mkv"]
    snapshot = ReplayBuffer.load_from(tmp_path, backend=NP)
    np.testing.assert_array_equal(snapshot[0]["rgb"], _rows(0)["rgb"][1])
    snapshot.close()
    w.append(_rows(2))
    w.append(_rows(3), [True, False, True])
    w.discard_episodes([2])  # drop both sides of a gap
    w.end_episodes([0, 1])
    assert len(video) == 12 and not video._open_bytes and not list(path.glob(".active-*"))
    assert sorted(p.name for p in path.glob("*.mkv")) == ["0_0_0.mkv", "0_2_3.mkv", "1_0_1.mkv", "1_2_2.mkv"]
    w.dumps()
    w.close()
    rb = ReplayBuffer.load_from(tmp_path, backend=NP)
    expected = [1, 4, 0, 6, 9, 7]
    np.testing.assert_array_equal(rb[:]["x"], expected)
    source = np.concatenate([_rows(i)["rgb"] for i in range(4)])
    np.testing.assert_array_equal(rb[:]["rgb"], source[expected])
    idx = np.array([5, 3, 1, 2, 1])
    np.testing.assert_array_equal(rb.get_column(["rgb"])[idx], source[expected][idx])
    assert rb.get_segments() == [(0, 2), (2, 5), (5, 6)]
    rb.close()


def test_mixed_interruption(tmp_path):
    w = _mixed(tmp_path, 1 << 30)
    w.append(_rows(0))
    w.end_episodes([0])
    w.dumps()
    w.append(_rows(1))
    w.discard_episodes(w.open_lanes)
    w.close()  # HDF5 is now longer than the saved video storage
    rb = ReplayBuffer.load_from(tmp_path, backend=NP)
    assert len(rb) == 1
    np.testing.assert_array_equal(rb[0]["rgb"], _rows(0)["rgb"][0])
    rb.close()
    with pytest.raises(AssertionError, match="same length"):
        DictStorage.load_from(tmp_path / "storage", SPACE, lanes=3)
    meta = tmp_path / "metadata.json"
    meta.write_text(json.dumps(dict(json.loads(meta.read_text()), steps=2)))
    with pytest.raises(ValueError, match="shorter than the published"):
        ReplayBuffer.load_from(tmp_path, backend=NP)


@pytest.mark.parametrize("limit", [0, 1 << 30])
def test_lossy_mp4_lanes(tmp_path, limit):
    w = BatchedReplayBuffer.create(VideoStorage, RGB, lanes=2, cache_path=tmp_path, codec="mpeg4",
                                    max_open_bytes=limit, hardware_acceleration=None)
    for i in range(4):
        w.append(np.stack([np.full(RGB.shape, 40 * i + offset, np.uint8) for offset in (10, 110)]))
    w.end_episodes([1, 0])
    w.dumps()
    w.close()
    rb = ReplayBuffer.load_from(tmp_path, backend=NP, hardware_acceleration=None)
    expected = np.array([110, 150, 190, 230, 10, 50, 90, 130])
    np.testing.assert_allclose(rb[:], np.broadcast_to(expected[:, None, None, None], (8, *RGB.shape)), atol=6)
    rb.close()


@pytest.mark.slow
@pytest.mark.skipif(not os.path.isdir("/proc/self/fd"), reason="needs /proc")
def test_constant_open_files_1024_live_encoders(tmp_path):
    n = 1024
    before = len(os.listdir("/proc/self/fd"))
    w = BatchedReplayBuffer.create(VideoStorage, RGB, lanes=n, cache_path=tmp_path,
                                    encoder_options={"threads": "1"}, **LOSSLESS_RGB_KWARGS)
    frames = np.zeros((n, *RGB.shape), np.uint8)
    w.append(frames)
    assert len(w.storage._lane_outputs) == n
    assert len(os.listdir("/proc/self/fd")) <= before + 2
    w.discard_episodes(range(n))
    w.close()
