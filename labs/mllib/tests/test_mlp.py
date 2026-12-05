import itertools
import math
import re
from decimal import Decimal

import numpy as np
import pytest

from mllib import nn
from mllib.metrics import R2Score
from mllib.nn import MLPRegressor

NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _data(n=20, k=None, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (n, 1))
    y = np.sin(2 * np.pi * x[:, 0])
    if k is not None:
        y = np.column_stack([y * (j + 1) for j in range(k)])
    return x, y


def _layers(net):
    mods = list(net)
    lin = [i for i, m in enumerate(mods) if isinstance(m, nn.Linear)]
    hidden = [mods[a + 1:b] for a, b in itertools.pairwise(lin)]
    return mods, lin, hidden


def _assert_hidden_activation(net, cls, n_hidden):
    mods, lin, hidden = _layers(net)
    assert len(lin) == n_hidden + 1
    for between in hidden:
        assert len(between) == 1 and isinstance(between[0], cls)
    assert all(isinstance(m, nn.Identity) for m in mods[lin[-1] + 1:])


# AC1 Architecture and attributes

def test_ac1_shapes_and_attributes_example():
    x, y = _data()
    model = MLPRegressor((3, 2), random_state=0)
    assert model.fit(x, y) is model
    assert [c.shape for c in model.coefs_] == [(1, 3), (3, 2), (2, 1)]
    assert [b.shape for b in model.intercepts_] == [(3,), (2,), (1,)]
    assert model.n_features_in_ == 1
    assert model.n_outputs_ == 1
    assert model.predict(x).shape == (20,)
    assert len(model.loss_curve_) == model.n_iter_ == 5000
    assert model.loss_ == model.loss_curve_[-1]


def test_ac1_network_is_sequential_with_tanh_hidden():
    x, y = _data()
    model = MLPRegressor((3, 2), max_iter=300, random_state=0).fit(x, y)
    assert isinstance(model.network_, nn.Sequential)
    _assert_hidden_activation(model.network_, nn.Tanh, 2)


def test_ac1_int_hidden_layer_sizes_behaves_as_tuple():
    x, y = _data()
    a = MLPRegressor(4, max_iter=300, random_state=0).fit(x, y)
    b = MLPRegressor((4,), max_iter=300, random_state=0).fit(x, y)
    assert [c.shape for c in a.coefs_] == [(1, 4), (4, 1)]
    assert [i.shape for i in a.intercepts_] == [(4,), (1,)]
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


def test_ac1_multi_output_y():
    x, y = _data(k=2)
    assert y.shape == (20, 2)
    model = MLPRegressor(max_iter=300, random_state=0).fit(x, y)
    assert model.predict(x).shape == (20, 2)
    assert model.n_outputs_ == 2
    assert [c.shape for c in model.coefs_] == [(1, 3), (3, 2)]
    assert [i.shape for i in model.intercepts_] == [(3,), (2,)]


@pytest.mark.parametrize(
    "activation, cls",
    [("identity", nn.Identity), ("logistic", nn.Sigmoid), ("tanh", nn.Tanh), ("relu", nn.ReLU)],
)
def test_ac1_activation_mapping(activation, cls):
    x, y = _data()
    model = MLPRegressor((3, 2), activation=activation, max_iter=300, random_state=0).fit(x, y)
    _assert_hidden_activation(model.network_, cls, 2)


def test_ac1_repr_shows_class_and_parameters():
    text = repr(MLPRegressor((5,), n_init=2))
    assert text.startswith("MLPRegressor(")
    assert "n_init" in text and "2" in text


# AC2 Learning

def _uniform50():
    return np.random.default_rng(0).uniform(0, 1, (50, 1))


def test_ac2_learns_cosine():
    x = _uniform50()
    y = np.cos(2 * np.pi * x[:, 0])
    model = MLPRegressor(3, n_init=3, random_state=0).fit(x, y)
    pred = model.predict(x)
    assert math.sqrt(float(np.mean((pred - y) ** 2))) < 0.1
    assert model.score(x, y) > 0.95
    assert model.loss_curve_[-1] < model.loss_curve_[0]


def test_ac2_scaled_y_fits_cubic():
    x = _uniform50()
    y = 5 * x[:, 0] ** 3 + x[:, 0] ** 2 + 5
    model = MLPRegressor(3, n_init=3, scale_y=True, random_state=0).fit(x, y)
    assert model.score(x, y) > 0.95


def test_ac2_score_is_r2_of_predict():
    x, y = _data()
    model = MLPRegressor(max_iter=300, random_state=0).fit(x, y)
    assert math.isclose(model.score(x, y), R2Score()(y, model.predict(x)), rel_tol=1e-9, abs_tol=1e-12)


# AC3 Training stages, tol, batches, reproducibility

def _tolerance(token):
    exp = Decimal(token).as_tuple().exponent
    assert isinstance(exp, int)
    return 0.5 * 10.0 ** exp


def test_ac3_kept_loss_is_minimum_over_stages(capsys):
    x, y = _data()
    capsys.readouterr()
    model = MLPRegressor(n_init=3, max_iter=500, random_state=0, verbose=True).fit(x, y)
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) == 3
    finals = []
    for line in lines:
        tokens = NUMBER.findall(line)
        assert len(tokens) >= 3
        assert "500" in tokens
        finals.append(tokens[-1])
    best = min(finals, key=float)
    tol = max(_tolerance(best), 1e-6 * abs(float(best)))
    assert abs(model.loss_ - float(best)) <= tol
    assert all(model.loss_ <= float(t) + max(_tolerance(t), 1e-6 * abs(float(t))) for t in finals)


def test_ac3_not_verbose_prints_nothing(capsys):
    x, y = _data()
    capsys.readouterr()
    MLPRegressor(n_init=2, max_iter=50, random_state=0).fit(x, y)
    assert capsys.readouterr().out == ""


def test_ac3_huge_tol_stops_after_first_epoch():
    x, y = _data()
    model = MLPRegressor(n_init=3, tol=1e9, random_state=0).fit(x, y)
    assert model.n_iter_ == 1
    assert len(model.loss_curve_) == 1


def test_ac3_same_seed_same_predictions():
    x, y = _data()
    a = MLPRegressor(n_init=2, max_iter=300, random_state=7).fit(x, y)
    b = MLPRegressor(n_init=2, max_iter=300, random_state=7).fit(x, y)
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


def test_ac3_generator_random_state_reproducible():
    x, y = _data()
    a = MLPRegressor(max_iter=300, random_state=np.random.default_rng(3)).fit(x, y)
    b = MLPRegressor(max_iter=300, random_state=np.random.default_rng(3)).fit(x, y)
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


def test_ac3_different_seeds_different_weights():
    x, y = _data()
    a = MLPRegressor(max_iter=300, random_state=0).fit(x, y)
    b = MLPRegressor(max_iter=300, random_state=1).fit(x, y)
    assert any(not np.allclose(ca, cb) for ca, cb in zip(a.coefs_, b.coefs_))


def test_ac3_mini_batches_train_and_loss_decreases():
    x, y = _data()
    model = MLPRegressor(batch_size=5, max_iter=500, random_state=0).fit(x, y)
    assert len(model.loss_curve_) == model.n_iter_ == 500
    assert all(np.isfinite(model.loss_curve_))
    assert model.loss_curve_[-1] < model.loss_curve_[0]
    assert model.predict(x).shape == (20,)


def test_ac3_mini_batches_reproducible():
    x, y = _data()
    a = MLPRegressor(batch_size=5, max_iter=200, random_state=4).fit(x, y)
    b = MLPRegressor(batch_size=5, max_iter=200, random_state=4).fit(x, y)
    np.testing.assert_array_equal(a.predict(x), b.predict(x))


# AC4 Validation and errors

@pytest.mark.parametrize(
    "kwargs",
    [
        {"activation": "softsign"},
        {"hidden_layer_sizes": (0,)},
        {"max_iter": 0},
        {"n_init": 0},
        {"learning_rate_init": 0},
        {"batch_size": 0},
    ],
    ids=["activation", "hidden_layer_sizes", "max_iter", "n_init", "learning_rate_init", "batch_size"],
)
def test_ac4_invalid_parameters_raise_at_fit(kwargs):
    x, y = _data()
    model = MLPRegressor(**kwargs)
    with pytest.raises(ValueError):
        model.fit(x, y)


def test_ac4_one_dimensional_x_raises():
    x, y = _data()
    with pytest.raises(ValueError):
        MLPRegressor(max_iter=10).fit(x[:, 0], y)


def test_ac4_predict_before_fit_raises():
    x, _ = _data()
    with pytest.raises(RuntimeError):
        MLPRegressor().predict(x)


def test_ac4_constant_y_no_nan():
    x, _ = _data()
    y = np.full(20, 3.0)
    model = MLPRegressor(max_iter=200, scale_y=True, random_state=0).fit(x, y)
    pred = model.predict(x)
    assert pred.shape == (20,)
    assert not np.isnan(pred).any()
