import numpy as np
import pytest

from mllib.data import DataLoader, KFold


def _xy(n):
    y = np.arange(n)
    return np.stack([2.0 * y, 2.0 * y + 1], axis=1), y


# AC6 DataLoader

def test_ac6_dataloader_example_in_order():
    X, y = _xy(10)
    loader = DataLoader(X, y, batch_size=4, shuffle=False)
    batches = list(loader)
    assert [len(xb) for xb, _ in batches] == [4, 4, 2]
    assert [len(yb) for _, yb in batches] == [4, 4, 2]
    assert len(loader) == 3
    np.testing.assert_array_equal(np.concatenate([xb for xb, _ in batches]), X)
    np.testing.assert_array_equal(np.concatenate([yb for _, yb in batches]), y)


def test_ac6_dataloader_default_is_unshuffled():
    X, y = _xy(10)
    np.testing.assert_array_equal(np.concatenate([yb for _, yb in DataLoader(X, y, 4)]), y)


def test_ac6_dataloader_shuffle_covers_once_and_aligned():
    X, y = _xy(10)
    loader = DataLoader(X, y, batch_size=4, shuffle=True, rng=np.random.default_rng(0))
    for _ in range(3):
        batches = list(loader)
        assert [len(yb) for _, yb in batches] == [4, 4, 2]
        ys = np.concatenate([yb for _, yb in batches])
        xs = np.concatenate([xb for xb, _ in batches])
        np.testing.assert_array_equal(np.sort(ys), y)
        np.testing.assert_array_equal(xs[:, 0], 2.0 * ys)
        np.testing.assert_array_equal(xs[:, 1], 2.0 * ys + 1)


def test_ac6_dataloader_shuffle_new_permutation_each_pass():
    X, y = _xy(50)
    loader = DataLoader(X, y, batch_size=7, shuffle=True, rng=np.random.default_rng(0))
    first = np.concatenate([yb for _, yb in loader])
    second = np.concatenate([yb for _, yb in loader])
    assert not np.array_equal(first, y)
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("n", [1, 7, 10, 33])
@pytest.mark.parametrize("batch_size", [1, 3, 4, 10, 64])
@pytest.mark.parametrize("shuffle", [False, True])
def test_ac6_dataloader_property_coverage(n, batch_size, shuffle):
    X, y = _xy(n)
    loader = DataLoader(X, y, batch_size, shuffle=shuffle, rng=np.random.default_rng(n))
    batches = list(loader)
    sizes = [len(yb) for _, yb in batches]
    assert len(loader) == len(batches) == -(-n // batch_size)
    assert all(s == batch_size for s in sizes[:-1]) and 0 < sizes[-1] <= batch_size
    ys = np.concatenate([yb for _, yb in batches])
    np.testing.assert_array_equal(np.sort(ys), y)
    np.testing.assert_array_equal(np.concatenate([xb for xb, _ in batches])[:, 0], 2.0 * ys)
    if not shuffle:
        np.testing.assert_array_equal(ys, y)


# AC7 KFold

def _check_partition(folds, n, k):
    assert len(folds) == k
    vals = [np.asarray(v) for _, v in folds]
    assert all(np.issubdtype(v.dtype, np.integer) for v in vals)
    sizes = [len(v) for v in vals]
    assert max(sizes) - min(sizes) <= 1
    allval = np.concatenate(vals)
    assert len(allval) == n
    np.testing.assert_array_equal(np.sort(allval), np.arange(n))
    for tr, v in folds:
        tr = np.asarray(tr)
        assert np.issubdtype(tr.dtype, np.integer)
        assert len(np.intersect1d(tr, v)) == 0
        assert len(tr) + len(v) == n
        np.testing.assert_array_equal(np.sort(np.concatenate([tr, v])), np.arange(n))
    return sizes


def test_ac7_kfold_example():
    folds = list(KFold(3).split(10))
    sizes = _check_partition(folds, 10, 3)
    assert sorted(sizes) == [3, 3, 4]


@pytest.mark.parametrize("n,k", [(2, 2), (5, 5), (10, 3), (17, 4), (100, 7), (50, 10)])
@pytest.mark.parametrize("shuffle", [True, False])
def test_ac7_kfold_property_partition(n, k, shuffle):
    folds = list(KFold(k, shuffle=shuffle, rng=np.random.default_rng(0)).split(n))
    _check_partition(folds, n, k)


def test_ac7_kfold_seeded_is_reproducible():
    a = list(KFold(4, rng=np.random.default_rng(7)).split(20))
    b = list(KFold(4, rng=np.random.default_rng(7)).split(20))
    for (ta, va), (tb, vb) in zip(a, b):
        np.testing.assert_array_equal(va, vb)
        np.testing.assert_array_equal(ta, tb)


def test_ac7_kfold_too_few_splits_raises():
    with pytest.raises(ValueError):
        list(KFold(1).split(10))


def test_ac7_kfold_too_many_splits_raises():
    with pytest.raises(ValueError):
        list(KFold(11).split(10))


def test_ac7_kfold_too_many_splits_raises_at_call():
    with pytest.raises(ValueError):
        KFold(11).split(10)


@pytest.mark.parametrize("noise", ["uniform", "normal"])
def test_sample_regression_has_requested_scale_and_is_reproducible(noise):
    from mllib.data import sample_regression

    def sample(seed):
        return sample_regression(np.square, 10_000, (-2, 2), 0.5, np.random.default_rng(seed), noise=noise)

    x, y = sample(3)
    assert np.all((-2 <= x) & (x < 2))
    assert (y - x**2).std() == pytest.approx(0.5, abs=0.02)
    np.testing.assert_array_equal(sample(3), (x, y))
