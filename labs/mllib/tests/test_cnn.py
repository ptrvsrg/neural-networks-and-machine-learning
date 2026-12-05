import numpy as np
import pytest

from mllib import cnn, nn
from mllib.cnn import CNNClassifier


def _bars(n, seed=0, size=8):
    # Класс "v" — вертикальная полоса, класс "h" — горизонтальная, плюс шум
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.1, (n, 1, size, size))
    y = np.where(rng.random(n) < 0.5, "v", "h")
    pos = rng.integers(1, size - 1, n)
    for i in range(n):
        if y[i] == "v":
            X[i, 0, :, pos[i]] += 1.0
        else:
            X[i, 0, pos[i], :] += 1.0
    return X, y


def _small(**kwargs):
    params = {"blocks": ("a",), "channels": 3, "max_iter": 3, "batch_size": 16, "random_state": 0}
    params.update(kwargs)
    return CNNClassifier(**params)


# AC4 Architecture

def test_ac4_network_module_order_for_blocks_a_b():
    X, y = _bars(40)
    model = _small(blocks=("a", "b"), channels=4, max_iter=1).fit(X, y)
    assert isinstance(model.network_, nn.Sequential)
    kinds = [type(m) for m in model.network_]
    assert kinds == [cnn.Conv2d, nn.ReLU, cnn.MaxPool2d,
                     cnn.Conv2d, nn.ReLU, cnn.Conv2d, nn.ReLU, cnn.MaxPool2d,
                     cnn.Flatten, nn.Linear]
    convs = [m for m in model.network_ if isinstance(m, cnn.Conv2d)]
    assert [(c.in_channels, c.out_channels) for c in convs] == [(1, 4), (4, 4), (4, 4)]
    # 8 → пулинг 2 → 4 → пулинг 2 → 2: на входе линейного слоя 4·2·2 признаков, на выходе 2 класса
    assert model.network_[-1].weight.data.shape == (16, 2)


def test_ac4_default_padding_and_pool_stride():
    X, y = _bars(20)
    model = _small(conv_kernel_size=5, pool_kernel_size=3, max_iter=1).fit(X, y)
    conv, pool = model.network_[0], model.network_[2]
    assert (conv.kernel_size, conv.stride, conv.padding) == (5, 1, 2)
    assert (pool.kernel_size, pool.stride) == (3, 3)


def test_ac4_explicit_geometry_is_used():
    X, y = _bars(20, size=12)
    model = _small(conv_kernel_size=3, conv_stride=2, conv_padding=0, pool_kernel_size=2, pool_stride=1,
                   max_iter=1).fit(X, y)
    conv, pool = model.network_[0], model.network_[2]
    assert (conv.kernel_size, conv.stride, conv.padding) == (3, 2, 0)
    assert (pool.kernel_size, pool.stride) == (2, 1)
    # 12 → свёртка (12 − 3) // 2 + 1 = 5 → пулинг (5 − 2) // 1 + 1 = 4
    assert model.network_[-1].weight.data.shape == (3 * 4 * 4, 2)


def test_ac4_impossible_geometry_names_block():
    X, y = _bars(20)
    with pytest.raises(ValueError, match="блок 4"):
        _small(blocks=("a", "a", "a", "a")).fit(X, y)


# AC4 Fit, predict, attributes

def test_ac4_learns_bars():
    X, y = _bars(300, seed=0)
    Xt, yt = _bars(200, seed=1)
    model = CNNClassifier(blocks=("a",), channels=4, learning_rate_init=0.1, max_iter=5, batch_size=16,
                          random_state=0).fit(X, y)
    assert model.score(Xt, yt) >= 0.95


def test_ac4_attributes_and_eval_set():
    X, y = _bars(64)
    Xv, yv = _bars(32, seed=5)
    model = _small(max_iter=4)
    assert model.fit(X, y, eval_set=(Xv, yv)) is model
    assert list(model.classes_) == ["h", "v"]
    assert model.n_iter_ == 4
    assert len(model.loss_curve_) == len(model.train_accuracy_curve_) == len(model.validation_scores_) == 4
    assert all(np.isfinite(model.loss_curve_))
    assert all(0.0 <= a <= 1.0 for a in model.train_accuracy_curve_ + model.validation_scores_)
    assert model.validation_scores_[-1] == model.score(Xv, yv)


def test_ac4_no_eval_set_gives_empty_validation_scores():
    X, y = _bars(32)
    assert _small(max_iter=2).fit(X, y).validation_scores_ == []


def test_ac4_predict_and_predict_proba():
    X, y = _bars(64)
    model = _small().fit(X, y)
    proba = model.predict_proba(X)
    assert proba.shape == (64, 2)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    pred = model.predict(X)
    assert pred.shape == (64,)
    np.testing.assert_array_equal(pred, model.classes_[proba.argmax(axis=1)])
    assert model.score(X, y) == np.mean(pred == y)


def test_ac4_integer_labels_ten_classes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 1, 8, 8))
    y = np.arange(50) % 10
    model = _small(max_iter=1).fit(X, y)
    np.testing.assert_array_equal(model.classes_, np.arange(10))
    assert model.predict_proba(X).shape == (50, 10)
    assert set(model.predict(X)) <= set(range(10))


def test_ac4_three_dimensional_x_is_one_channel():
    X, y = _bars(32)
    a = _small().fit(X, y)
    b = _small().fit(X[:, 0], y)
    assert a.loss_curve_ == b.loss_curve_
    np.testing.assert_array_equal(a.predict(X), b.predict(X[:, 0]))


def test_ac4_multichannel_input():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3, 8, 8))
    y = np.arange(20) % 2
    model = _small(max_iter=1).fit(X, y)
    assert model.network_[0].in_channels == 3


def test_ac4_same_seed_same_curves_different_seed_differs():
    X, y = _bars(64)
    a = _small(random_state=3).fit(X, y)
    b = _small(random_state=3).fit(X, y)
    c = _small(random_state=4).fit(X, y)
    assert a.loss_curve_ == b.loss_curve_
    assert a.loss_curve_ != c.loss_curve_


@pytest.mark.parametrize("solver", ["sgd", "momentum", "adam"])
def test_ac4_solvers_reduce_loss(solver):
    X, y = _bars(128)
    lr = {"sgd": 0.1, "momentum": 0.01, "adam": 0.003}[solver]
    model = _small(solver=solver, learning_rate_init=lr, max_iter=4).fit(X, y)
    assert model.loss_curve_[-1] < model.loss_curve_[0]


def test_ac4_verbose_prints_one_line_per_epoch(capsys):
    X, y = _bars(32)
    capsys.readouterr()
    _small(max_iter=3, verbose=True).fit(X, y)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 3


def test_ac4_not_verbose_prints_nothing(capsys):
    X, y = _bars(32)
    capsys.readouterr()
    _small(max_iter=2).fit(X, y)
    assert capsys.readouterr().out == ""


# AC4 Errors

@pytest.mark.parametrize(
    "kwargs",
    [
        {"blocks": ()},
        {"blocks": ("c",)},
        {"channels": 0},
        {"conv_kernel_size": 0},
        {"conv_stride": 0},
        {"conv_padding": -1},
        {"pool_kernel_size": 0},
        {"pool_stride": 0},
        {"solver": "rmsprop"},
        {"learning_rate_init": 0},
        {"max_iter": 0},
        {"batch_size": 0},
        {"momentum": 1.0},
    ],
    ids=lambda kw: next(iter(kw)),
)
def test_ac4_invalid_parameters_raise_at_fit(kwargs):
    X, y = _bars(20)
    with pytest.raises(ValueError):
        _small(**kwargs).fit(X, y)


def test_ac4_bad_shapes_raise():
    X, y = _bars(20)
    with pytest.raises(ValueError):
        _small().fit(X.reshape(20, -1), y)
    with pytest.raises(ValueError):
        _small().fit(X, y[:10])


def test_ac4_predict_before_fit_raises():
    X, _ = _bars(4)
    with pytest.raises(RuntimeError):
        CNNClassifier().predict(X)
