"""
HDF5Storage dataset layouts and its sparse-read / run-write fast paths: randomized equivalence with a numpy
model for every layout (incl. files in the layout older versions wrote), and on-disk compatibility.
"""

import h5py
import numpy as np
import pytest

from unienv_data.replay_buffer import ReplayBuffer
from unienv_data.storages.hdf5 import HDF5Storage, read_sorted_unique_rows
from unienv_interface.backends.numpy import NumpyComputeBackend
from unienv_interface.space import BinarySpace, BoxSpace, DictSpace, TextSpace

from tests_common.storage_hdf5_legacy import legacy_layout_is_loadable, write_legacy_layout

B = NumpyComputeBackend
CAPACITY = 40


def _space() -> DictSpace:
    return DictSpace(B, {
        "image": BoxSpace(B, 0, 255, np.uint8, shape=(6, 5, 3)),
        "obs": DictSpace(B, {
            "pos": BoxSpace(B, -100.0, 100.0, np.float32, shape=(3,)),
            "flag": BinarySpace(B, shape=(), dtype=np.bool_),
        }),
        "reward": BoxSpace(B, -100.0, 100.0, np.float64, shape=()),
    })


def _batch(rng, n: int) -> dict:
    return {
        "image": rng.integers(0, 256, (n, 6, 5, 3), dtype=np.uint8),
        "obs": {
            "pos": rng.normal(size=(n, 3)).astype(np.float32),
            "flag": rng.random(n) < 0.5,
        },
        "reward": rng.normal(size=n),
    }


def _take(tree, index):
    if isinstance(tree, dict):
        return {key: _take(value, index) for key, value in tree.items()}
    return tree[index]


def _put(tree, index, value):
    if isinstance(tree, dict):
        for key in tree:
            _put(tree[key], index, value[key])
        return
    tree[index] = value


def _assert_tree_equal(actual, expected):
    if isinstance(expected, dict):
        assert set(actual) == set(expected)
        for key in expected:
            _assert_tree_equal(actual[key], expected[key])
        return
    actual = np.asarray(actual)
    assert actual.shape == np.shape(expected)
    assert actual.dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(actual, expected)


def _random_read_index(rng, n):
    kind = rng.integers(0, 9)
    if kind == 0:
        return int(rng.integers(-n, n))
    if kind == 1:
        start, stop = sorted(rng.integers(0, n + 1, 2).tolist())
        return slice(start, stop)
    if kind == 2:
        return slice(int(rng.integers(0, n)), None, int(rng.integers(2, 5)))
    if kind == 3:
        return rng.random(n) < 0.3  # boolean mask
    if kind == 4:  # dense run
        start = int(rng.integers(0, n - 8))
        return np.arange(start, start + 8)
    if kind == 5:  # sparse, unsorted, with duplicates and negative entries
        index = rng.integers(-n, n, int(rng.integers(2, 20)))
        return index
    if kind == 6:  # a few runs
        starts = rng.choice(n - 3, 3, replace=False)
        return np.concatenate([np.arange(s, s + 3) for s in starts])
    if kind == 7:
        return Ellipsis
    return np.array([int(rng.integers(0, n))])


def _random_write(rng, n):
    """(index, numpy-model index, batch size or None for a single sample)."""
    kind = rng.integers(0, 6)
    if kind == 0:
        i = int(rng.integers(-n, n))
        return i, i, None
    if kind == 1:
        start = int(rng.integers(0, n - 1))
        stop = int(rng.integers(start + 1, n + 1))
        return slice(start, stop), slice(start, stop), stop - start
    if kind == 2:  # unique, unsorted, possibly negative
        index = rng.choice(np.arange(-n, 0), int(rng.integers(2, 12)), replace=False)
        return index, index, index.shape[0]
    if kind == 3:  # runs
        start = int(rng.integers(0, n - 10))
        index = np.concatenate([np.arange(start, start + 4), np.arange(start + 6, start + 10)])
        return index, index, index.shape[0]
    if kind == 4:  # wrap-around style
        index = (np.arange(7) + n - 3) % n
        return index, index, 7
    mask = rng.random(n) < 0.25
    return mask, mask, int(mask.sum())


LAYOUTS = {
    "contiguous": dict(),
    "gzip": dict(compression="gzip"),
    "chunks-true-lzf": dict(chunks=True, compression="lzf"),
    "chunks-per-step": dict(chunks={"image": (1,), "*": (8,)}),
    "legacy-auto-chunks": dict(legacy=True),
    "legacy-gzip": dict(legacy=True, compression="gzip"),
}


def _create(tmp_path, layout, capacity=CAPACITY, reduce_io=True):
    kwargs = dict(LAYOUTS[layout])
    path = str(tmp_path / f"{layout}.hdf5")
    if kwargs.pop("legacy", False):
        with h5py.File(path, "w") as root:
            write_legacy_layout(root, _space(), capacity, **kwargs)
        return HDF5Storage.load_from(path, _space(), capacity=capacity, read_only=False, reduce_io=reduce_io)
    return HDF5Storage.create(_space(), capacity=capacity, cache_path=path, reduce_io=reduce_io, **kwargs)


@pytest.mark.parametrize("reduce_io", [True, False])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_random_reads_and_writes_match_numpy_model(tmp_path, layout, reduce_io):
    rng = np.random.default_rng(abs(hash((layout, reduce_io))) % 2**32)
    storage = _create(tmp_path, layout, reduce_io=reduce_io)
    model = _batch(rng, CAPACITY)
    storage.set(slice(None), model)
    for step in range(150):
        if rng.random() < 0.4:
            index, model_index, size = _random_write(rng, CAPACITY)
            value = _batch(rng, 1 if size is None else size)
            if size is None:
                value = _take(value, 0)
            elif rng.random() < 0.3:
                # Writes with other (castable) dtypes go through the same paths
                value["reward"] = value["reward"].astype(np.float32)
                value["image"] = value["image"].astype(np.int64)
            storage.set(index, value)
            if isinstance(model_index, np.ndarray) and model_index.dtype != np.bool_:
                model_index = np.where(model_index < 0, model_index + CAPACITY, model_index)
            _put(model, model_index, value)
        index = _random_read_index(rng, CAPACITY)
        _assert_tree_equal(storage.get(index), _take(model, index))
    storage.close()
    reopened = HDF5Storage.load_from(str(tmp_path / f"{layout}.hdf5"), _space(), capacity=CAPACITY)
    _assert_tree_equal(reopened.get(slice(None)), model)
    reopened.close()


def test_append_writes_single_rows(tmp_path):
    rng = np.random.default_rng(0)
    storage = _create(tmp_path, "contiguous", capacity=5)
    batch = _batch(rng, 7)
    storage.mark_segment_start(3)
    for i in range(7):
        storage.append(_take(batch, i))
    storage.mark_segment_end()
    expected_rows = [2, 3, 4, 5, 6]  # rows 3, 4, 0, 1, 2, 3, 4 got samples 0..6
    _assert_tree_equal(storage.get(slice(None)), _take(batch, np.array(expected_rows)))
    storage.close()


def _leaves(root):
    out = {}
    root.visititems(lambda name, item: out.__setitem__(name, item) if isinstance(item, h5py.Dataset) else None)
    return out


def test_default_layouts(tmp_path):
    fixed = HDF5Storage.create(_space(), capacity=CAPACITY, cache_path=str(tmp_path / "fixed.hdf5"))
    for name, dataset in _leaves(fixed.root).items():
        assert dataset.chunks is None, name  # contiguous
        assert dataset.maxshape == dataset.shape and dataset.maxshape[0] == CAPACITY
    fixed.close()

    images = DictSpace(B, {"image": BoxSpace(B, 0, 255, np.uint8, shape=(128, 128, 3)),
                           "pos": BoxSpace(B, -1.0, 1.0, np.float32, shape=(7,))})
    for kwargs in (dict(compression="gzip"), dict(chunks=True), dict(chunks=True, compression="lzf"),
                   dict(chunks=None, compression="lzf")):
        storage = HDF5Storage.create(images, capacity=1000, cache_path=str(tmp_path / "c.hdf5"), **kwargs)
        datasets = _leaves(storage.root)
        assert datasets["image"].chunks == (1, 128, 128, 3)
        assert datasets["pos"].chunks == ((1000 if kwargs.get("chunks") is True else (16 * 1024) // 28), 7)
        assert datasets["image"].maxshape[0] == 1000
        storage.close()

    explicit = HDF5Storage.create(images, capacity=1000, cache_path=str(tmp_path / "e.hdf5"),
                                  chunks={"image": (4, 64, 64, 3), "*": (1,)}, compression="gzip")
    datasets = _leaves(explicit.root)
    assert datasets["image"].chunks == (4, 64, 64, 3)
    assert datasets["pos"].chunks == (1, 7)
    explicit.close()

    unbounded = HDF5Storage.create(images, capacity=None, cache_path=str(tmp_path / "u.hdf5"))
    datasets = _leaves(unbounded.root)
    assert datasets["image"].chunks == (1, 128, 128, 3) and datasets["image"].maxshape[0] is None
    assert datasets["pos"].chunks == (65536 // 28, 7)
    unbounded.extend_length(3)
    assert len(unbounded) == 3
    unbounded.close()


@pytest.mark.parametrize("layout", ["contiguous", "gzip", "chunks-per-step"])
def test_new_files_pass_previous_load_checks(tmp_path, layout):
    """Files written now keep `maxshape[0] == capacity`, so earlier versions of HDF5Storage still load them."""
    storage = _create(tmp_path, layout)
    storage.set(slice(None), _batch(np.random.default_rng(0), CAPACITY))
    storage.close()
    with h5py.File(str(tmp_path / f"{layout}.hdf5"), "r") as root:
        legacy_layout_is_loadable(root, _space(), CAPACITY)
        assert HDF5Storage.build_space_from_hdf5_file(root)[:2] == (CAPACITY, CAPACITY)


def test_legacy_replay_buffer_directory_loads(tmp_path):
    """A replay buffer directory whose storage file has the previous chunked layout loads and extends."""
    rng = np.random.default_rng(3)
    rb = ReplayBuffer.create(HDF5Storage, _space(), cache_path=str(tmp_path / "rb"), capacity=CAPACITY)
    rb.extend(_batch(rng, 10))
    rb.dumps(rb.cache_path)
    storage_path = rb.storage.cache_filename
    rb.storage.close()
    # Rewrite the storage file in the previous layout, with the same contents
    data = HDF5Storage.load_from(storage_path, _space(), capacity=CAPACITY).get(slice(None))
    with h5py.File(storage_path, "w") as root:
        write_legacy_layout(root, _space(), CAPACITY)
    legacy = HDF5Storage.load_from(storage_path, _space(), capacity=CAPACITY, read_only=False)
    legacy.set(slice(None), data)
    legacy.close()

    loaded = ReplayBuffer.load_from(str(tmp_path / "rb"), backend=B, read_only=False)
    assert all(d.chunks is not None for d in _leaves(loaded.storage.root).values())
    more = _batch(rng, 35)
    loaded.extend(more)
    first = _take(data, slice(0, 10))
    full = {
        "image": np.concatenate([first["image"], more["image"]])[-CAPACITY:],
        "obs": {key: np.concatenate([first["obs"][key], more["obs"][key]])[-CAPACITY:] for key in ("pos", "flag")},
        "reward": np.concatenate([first["reward"], more["reward"]])[-CAPACITY:],
    }
    _assert_tree_equal(loaded.get_at(slice(None)), full)
    loaded.storage.close()


def test_text_fields_with_fast_paths(tmp_path):
    space = DictSpace(B, {"text": TextSpace(B, max_length=16), "x": BoxSpace(B, -1.0, 1.0, np.float32, shape=(2,))})
    storage = HDF5Storage.create(space, capacity=6, cache_path=str(tmp_path / "t.hdf5"))
    storage.set(slice(None), {"text": np.array([f"s{i}" for i in range(6)], dtype=object),
                              "x": np.arange(12, dtype=np.float32).reshape(6, 2)})
    storage.set(np.array([4, 1]), {"text": np.array(["four", "one"], dtype=object),
                                   "x": np.full((2, 2), -1, np.float32)})
    storage.set(2, {"text": "two", "x": np.zeros(2, np.float32)})
    result = storage.get(np.array([4, 4, 1, 2, 0]))
    assert list(result["text"]) == ["four", "four", "one", "two", "s0"]
    np.testing.assert_array_equal(result["x"][:3], -np.ones((3, 2), np.float32))
    assert storage.get(2)["text"] == "two"
    storage.close()


@pytest.mark.parametrize("n_rows, row_shape", [(5000, ()), (300, (32, 32, 3))])
def test_read_sorted_unique_rows_matches_fancy_indexing(tmp_path, n_rows, row_shape):
    rng = np.random.default_rng(1)
    with h5py.File(str(tmp_path / "r.hdf5"), "w") as root:
        data = rng.integers(0, 255, (n_rows, *row_shape)).astype(np.uint8)
        dataset = root.create_dataset("d", data=data)
        for size in (1, 2, 5, 50, 200):
            index = np.unique(rng.integers(0, n_rows, size))
            np.testing.assert_array_equal(read_sorted_unique_rows(dataset, index), data[index])
        np.testing.assert_array_equal(read_sorted_unique_rows(dataset, np.arange(10, 30)), data[10:30])
        assert read_sorted_unique_rows(dataset, np.zeros(0, np.int64)).shape == (0, *row_shape)


@pytest.mark.parametrize('index, start, stop', [(slice(1, 3), 1, 3), (slice(-3, 99), 2, 5)])
def test_hdf5_contiguous_write_stays_on_low_level_path(tmp_path, monkeypatch, index, start, stop):
    from contextlib import closing

    from unienv_data.storages import hdf5

    space = BoxSpace(B, -10.0, 10.0, np.float32, shape=(2,))
    rows = np.ones((stop - start, 2), dtype=np.float32)
    write_rows = hdf5.write_rows
    seen = []

    def check_write(dataset, first, value, num_rows=None, *, plan=None):
        seen.append((first, num_rows))
        assert plan is not None
        assert write_rows(dataset, first, value, num_rows, plan=plan), 'ordinary numeric slice fell back to h5py indexing'
        return True

    monkeypatch.setattr(hdf5, 'write_rows', check_write)
    with closing(HDF5Storage.create(space, capacity=5, cache_path=tmp_path / 'rows.hdf5')) as storage:
        storage.set(index, rows)
        assert seen == [(start, stop - start)]
        np.testing.assert_array_equal(storage.get(index), rows)


def test_hdf5_resize_updates_column_writes(tmp_path):
    from contextlib import closing

    space = DictSpace(B, {"x": BoxSpace(B, -100, 100, np.float32, shape=(2,))})
    with closing(HDF5Storage.create(space, capacity=None, initial_capacity=3, cache_path=tmp_path / 'rows.hdf5')) as storage:
        with closing(storage.get_column(('x',))) as column:
            column.set(slice(0, 1), [[1, 2]])
            storage.extend_length(2)
            storage.shrink_length(2)
            column.set(slice(1, 2), [[3, 4]])
            storage.extend_length(1)
            column.set(slice(3, 4), [[5, 6]])
            np.testing.assert_array_equal(storage.get(slice(None))['x'], [[1, 2], [3, 4], [0, 0], [5, 6]])
            assert storage.root['x'].shape == (4, 2)



@pytest.mark.parametrize('column', [False, True])
def test_hdf5_write_rejects_rows_shrunk_by_another_handle(tmp_path, column):
    from contextlib import ExitStack, closing

    path = tmp_path / 'rows.hdf5'
    space = DictSpace(B, {'x': BoxSpace(B, -10, 10, np.float32, shape=(3,))})
    with ExitStack() as stack:
        storage = stack.enter_context(closing(HDF5Storage.create(space, capacity=None, initial_capacity=10,
                                                                 cache_path=path)))
        writer = stack.enter_context(closing(storage.get_column(('x',)))) if column else storage
        first = np.ones((2, 3), np.float32)
        writer.set(slice(0, 2), first if column else {'x': first})
        storage.root.flush()
        other = stack.enter_context(closing(HDF5Storage.load_from(path, space, read_only=False)))
        other.shrink_length(6)
        beyond = np.full((2, 3), 7, np.float32)
        with pytest.raises(TypeError, match='broadcast'):
            writer.set(slice(6, 8), beyond if column else {'x': beyond})
        other.extend_length(6)
        np.testing.assert_array_equal(other.get(slice(6, 8))['x'], np.zeros((2, 3), np.float32))


@pytest.mark.parametrize('via', ['external', 'column'])
def test_hdf5_cached_writer_keeps_error_after_file_is_closed(tmp_path, via):
    from contextlib import closing

    space = DictSpace(B, {'x': BoxSpace(B, -10, 10, np.float32, shape=(3,))})
    with closing(HDF5Storage.create(space, capacity=4, cache_path=tmp_path / 'rows.hdf5')) as storage:
        rows = np.ones((2, 3), np.float32)
        if via == 'external':
            storage.set(slice(0, 2), {'x': rows})
            storage.root.close()
            with pytest.raises(RuntimeError, match='dataspace'):
                storage.set(slice(2, 4), {'x': rows})
        else:
            with closing(storage.get_column(('x',))) as view:
                view.set(slice(0, 2), rows)
                storage.close()
                with pytest.raises(RuntimeError, match='dataspace'):
                    view.set(slice(2, 4), rows)

def test_hdf5_writes_across_ring_wrap(tmp_path):
    from contextlib import closing

    space = BoxSpace(B, -100, 100, np.int32, shape=())
    with closing(HDF5Storage.create(space, capacity=4, cache_path=tmp_path / 'rows.hdf5')) as storage:
        storage.set(slice(2, 4), np.array([2, 3], np.int32))
        storage.set(slice(0, 2), np.array([4, 5], np.int32))
        storage.set(np.array([3, 0]), np.array([8, 9], np.int32))
        storage.set(slice(1, 3), np.array([10, 11], np.int32))
        np.testing.assert_array_equal(storage.get(slice(None)), [9, 10, 11, 8])


def test_hdf5_write_cache_schema_change_keeps_fallback_validation(tmp_path, monkeypatch):
    from contextlib import closing

    from unienv_data.storages import hdf5

    space = BoxSpace(B, -100, 100, np.float32, shape=(2,))
    changes = []
    reset = hdf5._RowWritePlan.reset_selection

    def record(plan, shape, dtype):
        changes.append((shape, dtype))
        reset(plan, shape, dtype)

    monkeypatch.setattr(hdf5._RowWritePlan, 'reset_selection', record)
    with closing(HDF5Storage.create(space, capacity=5, cache_path=tmp_path / 'rows.hdf5')) as storage:
        storage.set(slice(0, 1), np.array([[1, 2]], np.float32))
        original = storage._row_writes[()]
        selection = original.memory_space
        storage.set(slice(1, 2), np.array([[3, 4]], np.float32))
        assert storage._row_writes[()] is original and original.memory_space is selection
        storage.set(slice(2, 3), np.array([[5, 6]], np.int16))  # safe cast
        storage.set(slice(3, 4), np.array([[7, 8]], np.float64))  # h5py conversion
        assert original.memory_space is None
        storage.set(slice(4, 5), np.array([9, 10], np.float64))  # h5py broadcasts
        with pytest.raises(TypeError, match='broadcast'):
            storage.set(slice(3, 4), np.zeros((1, 3), dtype=np.float64))
        assert changes == [((1, 2), np.dtype(d)) for d in ('f4', 'i2', 'f8')] + [
            ((2,), np.dtype('f8')), ((1, 3), np.dtype('f8'))]
        np.testing.assert_array_equal(storage.get(slice(None)), np.arange(1, 11).reshape(5, 2))


def test_hdf5_write_cache_reopen(tmp_path):
    import pickle
    from contextlib import closing

    space = BoxSpace(B, -100, 100, np.int32, shape=(2,))
    with closing(HDF5Storage.create(space, capacity=3, cache_path=tmp_path / 'rows.hdf5')) as storage:
        storage.set(slice(0, 1), np.array([[1, 2]], np.int32))
        storage.close()
        storage.set(slice(1, 2), np.array([[3, 4]], np.int32))
        storage.root.flush()
        with closing(pickle.loads(pickle.dumps(storage))) as reopened:
            reopened.set(slice(2, 3), np.array([[5, 6]], np.int32))
            np.testing.assert_array_equal(reopened.get(slice(None)), [[1, 2], [3, 4], [5, 6]])


def test_hdf5_blosc2_lz4_is_opt_in_and_roundtrips(tmp_path):
    from contextlib import closing

    plugin = pytest.importorskip('hdf5plugin')
    space = DictSpace(B, {
        'float': BoxSpace(B, -100, 100, np.float32, shape=(16,)),
        'int': BoxSpace(B, -100, 100, np.int16, shape=(2,)),
        'flag': BinarySpace(B, shape=(), dtype=np.bool_),
        'text': TextSpace(B, max_length=16),
        'raw': BoxSpace(B, 0, 100, np.uint8, shape=()),
    })
    path = tmp_path / 'test.hdf5'
    data = {'float': np.arange(32, dtype=np.float32).reshape(2, 16),
            'int': np.array([[-1, 2], [3, -4]], np.int16),
            'flag': np.array([False, True]), 'text': np.array(['箱', 'floor'], dtype=object),
            'raw': np.array([3, 4], np.uint8)}
    with closing(HDF5Storage.create(space, capacity=None, cache_path=path, chunks=(2,),
                                   compression={'*': 'blosc2-lz4', 'raw': None},
                                   compression_level={'float': np.int64(3)})) as storage:
        storage.extend_length(2)
        storage.set(slice(None), data)
        for key, expected in [('float', plugin.Blosc2.BITSHUFFLE), ('int', plugin.Blosc2.BITSHUFFLE),
                              ('flag', plugin.Blosc2.BITSHUFFLE), ('text', plugin.Blosc2.NOFILTER)]:
            filter_id, _, options, _ = storage.root[key].id.get_create_plist().get_filter(0)
            assert filter_id == plugin.Blosc2.filter_id
            assert options[4:7] == (3 if key == 'float' else 1, expected, 1)
        assert storage.root['raw'].id.get_create_plist().get_nfilters() == 0
    with closing(HDF5Storage.load_from(path, space, read_only=False)) as storage:
        storage.extend_length(1)
        storage.set(2, {k: v[1] for k, v in data.items()})
        actual = storage.get(slice(None))
        for key, expected in data.items():
            np.testing.assert_array_equal(actual[key], expected[[0, 1, 1]])


@pytest.mark.parametrize('level', [1.5, '3', True, np.bool_(True), -1, 10])
def test_hdf5_blosc2_level_requires_an_integer_from_0_to_9(tmp_path, level):
    space = BoxSpace(B, -10, 10, np.float32, shape=(16,))
    with pytest.raises(ValueError, match='compression_level must be an integer from 0 to 9'):
        HDF5Storage.create(space, capacity=1, cache_path=tmp_path / 'bad.hdf5', compression='blosc2-lz4',
                           compression_level=level)


def test_hdf5_missing_blosc2_on_create_explains_how_to_install(tmp_path, monkeypatch):
    import builtins
    from contextlib import closing

    from unienv_data.storages import hdf5

    original_import = builtins.__import__

    def without_plugin(name, *args, **kwargs):
        if name == 'hdf5plugin':
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    space = BoxSpace(B, -10, 10, np.float32, shape=(16,))
    hdf5._blosc2_plugin.cache_clear()
    monkeypatch.setattr(builtins, '__import__', without_plugin)
    ordinary = tmp_path / 'ordinary.hdf5'
    with closing(HDF5Storage.create(space, capacity=2, cache_path=ordinary, compression='lzf')):
        pass  # ordinary filters must not try to load the optional plugin
    with closing(HDF5Storage.load_from(ordinary, space, capacity=2)):
        pass
    with pytest.raises(ImportError, match=r"unienv\[hdf5-fast\]"):
        HDF5Storage.create(space, capacity=2, cache_path=tmp_path / 'missing.hdf5', compression='blosc2-lz4')


def test_hdf5_blosc2_read_loads_plugin_in_a_fresh_process(tmp_path):
    import os
    import subprocess
    import sys
    from contextlib import closing

    pytest.importorskip('hdf5plugin')
    space = BoxSpace(B, -10, 10, np.float32, shape=(16,))
    buffer = ReplayBuffer.create(HDF5Storage, space, capacity=None, cache_path=tmp_path, compression='blosc2-lz4')
    with closing(buffer.storage):
        buffer.extend(np.ones((1, 16), np.float32))
        buffer.dumps(tmp_path)
    probe = """
import builtins
import sys
import numpy as np
from pathlib import Path
import h5py
from unienv_data.replay_buffer import ReplayBuffer
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_interface.backends.numpy import NumpyComputeBackend
from unienv_interface.space import BoxSpace

path, mode, via = sys.argv[1:]
backing = Path(path) / 'storage.hdf5'
assert 'hdf5plugin' not in sys.modules
if mode == 'missing':
    original_import = builtins.__import__
    def without_plugin(name, *args, **kwargs):
        if name == 'hdf5plugin':
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)
    builtins.__import__ = without_plugin
try:
    if via == 'infer':
        with h5py.File(backing, 'r') as root:
            count, _, _ = HDF5Storage.build_space_from_hdf5_file(root)
        assert count == 1
        actual = np.ones(16, np.float32)
    elif via == 'lazy':
        space = BoxSpace(NumpyComputeBackend, -10, 10, np.float32, shape=(16,))
        storage = HDF5Storage(space, None, filename=backing, length=1, check_file=False)
        try:
            actual = storage.get(0)
        finally:
            storage.close()
    else:
        rb = (HDF5Storage.load_replay_buffer_from_raw_hdf5(backing) if via == 'raw'
              else ReplayBuffer.load_from(path, backend=NumpyComputeBackend))
        try:
            assert mode == 'available' and 'hdf5plugin' in sys.modules, 'filter was not loaded at open'
            actual = rb.get_at(0)
        finally:
            rb.storage.close()
except ImportError as exc:
    assert mode == 'missing' and 'unienv[hdf5-fast]' in str(exc), exc
else:
    assert mode == 'available' and 'hdf5plugin' in sys.modules
    np.testing.assert_array_equal(actual, np.ones(16, np.float32))
"""
    env = {**os.environ, 'HDF5_PLUGIN_PATH': ''}  # exercise Python plugin loading, not system discovery
    for via in ('replay', 'raw', 'infer', 'lazy'):
        for mode in ('available', 'missing'):
            subprocess.run([sys.executable, '-c', probe, str(tmp_path), mode, via], env=env, check=True, timeout=30)


@pytest.mark.parametrize('reentry', ['signal', 'gc'])
def test_hdf5_set_allows_reentrant_close(tmp_path, reentry):
    import signal
    import subprocess
    import sys

    if reentry == 'signal' and not hasattr(signal, 'SIGALRM'):
        pytest.skip('requires SIGALRM')
    # Isolate the deadlock regression so a failed write cannot hang pytest. Trigger
    # the signal/collection from normal array conversion while set holds its lock.
    probe = """
import faulthandler
import gc
import signal
import sys
from weakref import ref

import numpy as np
from unienv_data.storages.hdf5 import HDF5Storage
from unienv_interface.backends.numpy import NumpyComputeBackend as B
from unienv_interface.space import BoxSpace, DictSpace

faulthandler.dump_traceback_later(5, exit=True)
path, how = sys.argv[1:]
leaf = BoxSpace(B, -10, 10, np.float32, shape=(2,))
space = DictSpace(B, {'x': leaf})
storage = HDF5Storage.create(space, capacity=4, cache_path=path)
rows = np.array([[1, 2]], np.float32)
# Warm the native write plan so the signal also closes a cached dataset.
storage.set(slice(0, 1), {'x': rows})
if how == 'signal':
    signal.signal(signal.SIGALRM, lambda *_: storage.close())
else:
    gc.disable()
    view = storage.get_column(('x',))
    view.cycle = view
    dead_view = ref(view)
    del view

class Reenter:
    def __array__(self, dtype=None, copy=None):
        if how == 'signal':
            signal.raise_signal(signal.SIGALRM)
        else:
            gc.collect()
        return rows

try:
    storage.set(slice(1, 2), {'x': Reenter()})
except RuntimeError:
    assert how == 'signal'
else:
    assert how == 'gc' and dead_view() is None
    np.testing.assert_array_equal(storage.get(slice(1, 2))['x'], rows)
finally:
    storage.close()
    faulthandler.cancel_dump_traceback_later()
"""
    subprocess.run([sys.executable, '-c', probe, str(tmp_path / 'rows.hdf5'), reentry], check=True, timeout=15)


@pytest.mark.parametrize('pickled', [False, True], ids=['direct', 'pickled'])
def test_hdf5_parent_and_column_serialize_writers(tmp_path, pickled):
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import ExitStack, closing
    from threading import Event

    space = DictSpace(B, {'x': BoxSpace(B, -10, 10, np.float32, shape=(2,))})
    first_entered, second_started, second_entered, release = (Event() for _ in range(4))
    first_rows, second_rows = (np.full((1, 2), value, np.float32) for value in (1, 2))

    class First:
        def __array__(self, dtype=None, copy=None):
            first_entered.set()
            assert release.wait(5)
            return first_rows

    class Second:
        def __array__(self, dtype=None, copy=None):
            second_entered.set()
            return second_rows

    with ExitStack() as stack:
        storage = stack.enter_context(closing(HDF5Storage.create(space, capacity=2,
                                                                 cache_path=tmp_path / 'rows.hdf5')))
        column = stack.enter_context(closing(storage.get_column(('x',))))
        if pickled:
            # Serialize both in the same object graph so the restored view
            # refers to the same restored parent, not a separate file owner.
            restored = pickle.dumps((storage, column))
            column.close()
            storage.close()
            storage, column = pickle.loads(restored)
            stack.enter_context(closing(storage))
            stack.enter_context(closing(column))
        pool = stack.enter_context(ThreadPoolExecutor(2))

        def write_column():
            second_started.set()
            column.set(slice(1, 2), Second())

        first = pool.submit(storage.set, slice(0, 1), {'x': First()})
        try:
            assert first_entered.wait(5)
            second = pool.submit(write_column)
            assert second_started.wait(5)
            assert not second_entered.wait(0.2), 'column writer entered while parent held the writer lock'
        finally:
            release.set()
        first.result(timeout=5)
        second.result(timeout=5)
        np.testing.assert_array_equal(storage.get(slice(None))['x'], np.concatenate((first_rows, second_rows)))


def test_hdf5_default_lzf_small_leaves_do_not_bloat_or_scan_all_chunks(tmp_path):
    from contextlib import closing
    from time import perf_counter

    from unienv_data.samplers import StepSampler

    n = 10_000
    space = DictSpace(B, {f'x{i}': BoxSpace(B, -10, 10, np.float32, shape=(16,)) for i in range(12)})
    path = tmp_path / 'replay'
    rb = ReplayBuffer.create(HDF5Storage, space, capacity=n, cache_path=path, compression='lzf')
    with closing(rb.storage):
        data = np.zeros((n, 16), np.float32)
        data[::50] = 1
        rb.extend({k: data for k in space.spaces})
        rb.dumps(path)
    assert (path / 'storage.hdf5').stat().st_size < 1_000_000
    rb = ReplayBuffer.load_from(path, backend=B)
    with closing(rb.storage):
        sampler = StepSampler(rb, 64, seed=19)
        started = perf_counter()
        for _ in range(3):
            sampler.sample()
        # Several orders above a healthy ~5 ms sample; not a microbenchmark.
        assert perf_counter() - started < 0.8


@pytest.mark.parametrize('chunk_rows, rows, expected_reads', [
    (1, [9, 1001, 1700], [9, 1001, 1700]),
    (10, [9, 79], [slice(9, 80)]),  # Eight chunks fit the budget for two runs.
    (10, [9, 80], [9, 80]),  # Nine chunks: both partially covered endpoints count.
])
def test_hdf5_sparse_reads_do_not_scan_tiny_chunks(tmp_path, monkeypatch, chunk_rows, rows, expected_reads):
    indices = np.array(rows, dtype=np.int64)
    reads = []
    getitem = h5py.Dataset.__getitem__

    def trace(dataset, index, *args, **kwargs):
        reads.append(index)
        return getitem(dataset, index, *args, **kwargs)

    with h5py.File(tmp_path / 'tiny-chunks.hdf5', 'w') as f:
        data = np.arange(2000, dtype=np.int32)
        dataset = f.create_dataset('x', data=data, chunks=(chunk_rows,), compression='lzf')
        monkeypatch.setattr(h5py.Dataset, '__getitem__', trace)
        np.testing.assert_array_equal(read_sorted_unique_rows(dataset, indices), data[indices])
        assert reads == expected_reads
