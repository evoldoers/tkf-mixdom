"""The one place that decides padded sizes, and the rules that keep it useful."""

import importlib
import pkgutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import tkfmixdom
from tkfmixdom.jax.util import padding as pad

pytestmark = pytest.mark.fast


def test_bins_are_geometric_and_cover():
    bins = pad.GEOM_BINS
    assert bins[:5] == [0, 1, 2, 3, 4]
    assert all(a < b for a, b in zip(bins, bins[1:]))
    ratios = np.array(bins[6:]) / np.array(bins[5:-1])
    assert ratios.max() < 1.3
    for n in range(1, 5000):
        size = pad.pad_to_bin(n)
        assert size >= n
        assert size in bins or size == 2 ** round(np.log2(size))
        assert pad.pad_to_bin(size) == size


@pytest.mark.parametrize('stride', [2, 3, 4])
def test_a_coarse_bin_is_a_fine_bin(stride):
    """So a DP that pads again inside leaves a coarsely padded input alone."""
    for n in range(1, 4097):
        size = pad.pad_to_bin(n, stride=stride)
        assert size >= n and pad.pad_to_bin(size) == size


def test_training_bins_do_not_grow():
    """Training runs are sized to fit in GPU memory at these lengths."""
    want = {1: 4, 100: 128, 500: 512, 512: 512, 700: 768, 1000: 1024,
            3000: 3072, 5000: 6144, 9000: 9000}
    assert {n: pad.pad_to_training_bin(n) for n in want} == want


def test_the_memory_cap_is_for_2d_axes_only(monkeypatch):
    monkeypatch.setenv('TKFMIXDOM_MAX_PAD', '64')
    assert pad.pad_to_bin(33) == 64
    with pytest.raises(ValueError):
        pad.pad_to_bin(65)
    table, L = pad.pad_rows(np.zeros((100, 3)))      # a 1D alignment path
    assert table.shape == (106, 3) and int(L) == 100


def test_length_zero_is_padded_to_one():
    assert pad.pad_to_bin(0) == 1
    pair = pad.pad_pair(np.zeros(0, int), np.array([3, 1]))
    assert pair.x.shape == (1,) and int(pair.Lx) == 0 and int(pair.Ly) == 2


def test_pad_pair_keeps_the_sequences():
    x, y = np.arange(9), np.arange(11) + 1
    pair = pad.pad_pair(x, y)
    assert (len(pair.x), len(pair.y)) == (pad.pad_to_bin(9), pad.pad_to_bin(11))
    np.testing.assert_array_equal(pair.x[:9], x)
    assert not np.any(pair.x[9:])
    assert (int(pair.Lx), int(pair.Ly)) == (9, 11)


def test_masks():
    np.testing.assert_array_equal(pad.length_mask(5, 3), [1, 1, 1, 0, 0])
    mask = np.asarray(pad.mask_grid(jnp.zeros((5, 6, 2)), 3, 2))
    assert np.all(mask[:4, :3] == 0)
    assert np.all(mask[4:] == pad.NEG_INF) and np.all(mask[:, 3:] == pad.NEG_INF)


def test_crop_cuts_concrete_and_traced_tables_alike():
    table = np.arange(60.0).reshape(5, 4, 3)
    want = table[:3, :2]
    np.testing.assert_array_equal(pad.crop(jnp.asarray(table), 3, 2), want)
    np.testing.assert_array_equal(
        jax.jit(lambda t: pad.crop(t, 3, 2))(table), want)


def test_batch_rows_covers_every_table_once():
    rng = np.random.default_rng(0)
    tables = [rng.random((L, 3)) for L in (4, 9, 10, 9, 30, 1, 10, 9)]
    seen = []
    for members, padded, lengths in pad.batch_rows(tables, max_batch=2):
        assert len(padded) == len(lengths) and len(members) <= len(padded) <= 2
        for k, n in enumerate(members):
            L = int(lengths[k])
            np.testing.assert_array_equal(padded[k, :L], tables[n])
            assert np.all(padded[k, L:] == pad.NEG_INF)
            seen.append(n)
    assert sorted(seen) == list(range(len(tables)))


def test_batch_pairs_covers_every_pair_once():
    rng = np.random.default_rng(1)
    pairs = [(rng.integers(0, 20, a), rng.integers(0, 20, b))
             for a, b in [(4, 9), (9, 11), (10, 12), (10, 11), (30, 2), (4, 8)]]
    seen = []
    for members, batch in pad.batch_pairs(pairs, max_batch=2):
        for k, n in enumerate(members):
            x, y = pairs[n]
            np.testing.assert_array_equal(batch.x[k, :len(x)], x)
            np.testing.assert_array_equal(batch.y[k, :len(y)], y)
            assert (int(batch.Lx[k]), int(batch.Ly[k])) == (len(x), len(y))
            seen.append(n)
    assert sorted(seen) == list(range(len(pairs)))


def test_no_module_holds_a_jax_array():
    """A jax array made at import time is a tracer if the first import happens
    inside a jit, and then every later use raises UnexpectedTracerError.
    Module constants are NumPy arrays."""
    found = []
    for info in pkgutil.walk_packages(tkfmixdom.__path__, 'tkfmixdom.'):
        if info.name.endswith('__main__'):
            continue
        module = importlib.import_module(info.name)
        found += [f'{info.name}.{name}' for name, value in vars(module).items()
                  if isinstance(value, jax.Array)]
    assert not found
