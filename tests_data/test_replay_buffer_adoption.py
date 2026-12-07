"""Adopt HDF5 rows already written in blocks and publish standard replay files."""
from contextlib import closing

import numpy as np
import pytest

from unienv_data.replay_buffer import ReplayBuffer
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_interface.backends.numpy import NumpyComputeBackend as NB
from unienv_interface.space import BoxSpace, TextSpace

STEP = BoxSpace(NB, -100, 100, np.int32, shape=(2,))
EPISODE = TextSpace(NB, max_length=16)
ROWS = np.arange(12, dtype=np.int32).reshape(6, 2)


@pytest.mark.parametrize('capacity', [None, 8])
def test_adopt_staged_storage_and_episode_records(tmp_path, capacity):
    records = tmp_path / 'episodes'
    records.mkdir()
    with closing(HDF5Storage.create(STEP, cache_path=tmp_path / 'storage.hdf5', capacity=capacity)) as storage, \
            closing(HDF5Storage.create(EPISODE, cache_path=records / 'storage.hdf5', capacity=3)) as episode_storage:
        for start in (0, 3):
            if capacity is None:
                storage.extend_length(3)
            storage.set(slice(start, start + 3), ROWS[start:start + 3])
        episode_storage.set(slice(0, 2), ['first', 'second'])
        episodes = ReplayBuffer.from_written_storage(episode_storage, 2, cache_path=records)
        rb = ReplayBuffer.from_written_storage(storage, np.int64(6), segment_lengths=[2, 4],
                                               episodes=episodes, cache_path=tmp_path)
        assert rb.storage is storage and rb.cache_path == tmp_path
        rb.dumps(tmp_path)

    loaded = ReplayBuffer.load_from(tmp_path, backend=NB, read_only=False)
    try:
        assert loaded.capacity == capacity and loaded.single_space == STEP
        np.testing.assert_array_equal(loaded[:], ROWS)
        assert loaded.get_segments() == [(0, 2), (2, 6)]
        assert loaded.get_episode_segments() == [(0, 2, 0), (2, 6, 1)]
        np.testing.assert_array_equal(loaded.get_episode_ids(slice(None)), [0, 0, 1, 1, 1, 1])
        assert loaded.get_episode_data(1) == 'second'
        loaded.extend(ROWS[:3], episode_data='third')  # exercises wrap in the bounded case
        assert loaded.get_episode_ids(-1) == 2
        assert loaded.get_episode_data(2) == 'third'
        np.testing.assert_array_equal(loaded[:], np.concatenate((ROWS, ROWS[:3]))[-len(loaded):])
    finally:
        loaded.close()


def test_adopt_default_empty_and_nonempty_segments(tmp_path):
    with closing(HDF5Storage.create(STEP, cache_path=tmp_path / 'storage.hdf5', capacity=6)) as storage:
        assert ReplayBuffer.from_written_storage(storage, 0).get_segments() == []
        storage.set(slice(0, 2), ROWS[:2])
        rb = ReplayBuffer.from_written_storage(storage, 2)
        assert rb.get_segments() == [(0, 2)]
        assert rb.episode_space is None


def test_cannot_adopt_inconsistent_counts_partitions_or_records(tmp_path):
    with closing(HDF5Storage.create(STEP, cache_path=tmp_path / 'storage.hdf5', capacity=6)) as storage, \
            closing(HDF5Storage.create(EPISODE, cache_path=tmp_path / 'records.hdf5', capacity=1)) as episode_storage:
        for count in (-1, 7):
            with pytest.raises(ValueError, match='count'):
                ReplayBuffer.from_written_storage(storage, count)
        for count in (1.0, True, np.bool_(False)):
            with pytest.raises(TypeError, match='count'):
                ReplayBuffer.from_written_storage(storage, count)
        for lengths in ([1], [0, 2], [3, -1]):
            with pytest.raises(ValueError, match='segment_lengths'):
                ReplayBuffer.from_written_storage(storage, 2, segment_lengths=lengths)
        with pytest.raises(TypeError, match='segment length'):
            ReplayBuffer.from_written_storage(storage, 2, segment_lengths=[2.0])
        episode_storage.set(0, 'first')
        episodes = ReplayBuffer.from_written_storage(episode_storage, 1)
        with pytest.raises(ValueError, match='one record per segment'):
            ReplayBuffer.from_written_storage(storage, 2, segment_lengths=[1, 1], episodes=episodes)
        storage.mark_segment_start(0)
        with pytest.raises(ValueError, match='open segment'):
            ReplayBuffer.from_written_storage(storage, 0)
    with closing(HDF5Storage.create(STEP, cache_path=tmp_path / 'unbounded.hdf5', capacity=None)) as storage:
        storage.extend_length(2)
        with pytest.raises(ValueError, match='unbounded storage'):
            ReplayBuffer.from_written_storage(storage, 1)


@pytest.mark.parametrize('problem', ['same storage', 'open storage segment', 'open replay segment', 'column view'])
def test_adoption_requires_a_separate_closed_episode_buffer(tmp_path, problem):
    from unienv_interface.space import DictSpace

    space = DictSpace(NB, {'step': STEP})
    with closing(HDF5Storage.create(space, cache_path=tmp_path / 'rows.hdf5', capacity=2)) as rows, \
            closing(HDF5Storage.create(space, cache_path=tmp_path / 'records.hdf5', capacity=2)) as records:
        rows.set(0, {'step': ROWS[0]})
        records.set(0, {'step': ROWS[0]})
        if problem == 'same storage':
            episodes = ReplayBuffer.from_written_storage(rows, 1)
            message = 'separate backing storage'
        elif problem == 'open storage segment':
            episodes = ReplayBuffer.from_written_storage(records, 1)
            records.mark_segment_start(1)
            message = 'episodes has an open segment'
        elif problem == 'open replay segment':
            episodes = ReplayBuffer.from_written_storage(records, 0)
            episodes.append({'step': ROWS[0]})
            records.mark_segment_end()  # closed at the storage level only
            message = 'episodes has an open segment'
        else:
            episodes = ReplayBuffer.from_written_storage(records, 1).get_column(['step'])
            message = 'cannot adopt a column view'
        with pytest.raises((ValueError, RuntimeError), match=f'(?i){message}'):
            ReplayBuffer.from_written_storage(rows, 1, episodes=episodes)
