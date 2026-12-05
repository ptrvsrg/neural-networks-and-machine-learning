import math

import numpy as np
from _numgrad import loss_fd_error

from mllib.nn import CrossEntropyLoss, MSELoss


def _softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_ac3_mse_example_value_and_backward():
    pred = np.array([[1.0], [2.0]])
    target = np.array([[0.0], [0.0]])
    loss = MSELoss()
    value = loss(pred, target)
    assert isinstance(value, float)
    assert math.isclose(value, 2.5)
    grad = loss.backward()
    assert grad.shape == pred.shape
    np.testing.assert_allclose(grad, 2 * (pred - target) / pred.size)


def test_ac3_mse_random_matches_formula():
    rng = np.random.default_rng(0)
    pred, target = rng.standard_normal((6, 3)), rng.standard_normal((6, 3))
    loss = MSELoss()
    assert math.isclose(loss(pred, target), float(np.mean((pred - target) ** 2)))
    np.testing.assert_allclose(loss.backward(), 2 * (pred - target) / pred.size)


def test_ac3_cross_entropy_uniform_logits_is_ln3():
    pred = np.array([[0.0, 0.0, 0.0]])
    loss = CrossEntropyLoss()
    value = loss(pred, np.array([0]))
    assert isinstance(value, float)
    assert math.isclose(value, math.log(3))
    np.testing.assert_allclose(loss.backward(), [[1 / 3 - 1, 1 / 3, 1 / 3]])


def test_ac3_cross_entropy_random_matches_formula():
    rng = np.random.default_rng(0)
    pred = rng.standard_normal((5, 4)) * 3
    target = rng.integers(0, 4, 5)
    loss = CrossEntropyLoss()
    p = _softmax(pred)
    assert math.isclose(loss(pred, target), float(-np.mean(np.log(p[np.arange(5), target]))))
    onehot = np.eye(4)[target]
    grad = loss.backward()
    assert grad.shape == pred.shape
    np.testing.assert_allclose(grad, (p - onehot) / 5)


def test_ac3_cross_entropy_large_logits_stable():
    loss = CrossEntropyLoss()
    value = loss(np.array([[1000.0, 0.0]]), np.array([0]))
    assert math.isfinite(value) and abs(value) < 1e-10
    assert np.all(np.isfinite(loss.backward()))
    wrong = loss(np.array([[0.0, 1000.0]]), np.array([0]))
    assert math.isclose(wrong, 1000.0)
    assert np.all(np.isfinite(loss.backward()))


def test_ac3_mse_backward_finite_differences():
    rng = np.random.default_rng(1)
    pred, target = rng.standard_normal((4, 3)), rng.standard_normal((4, 3))
    assert loss_fd_error(MSELoss(), pred, target) < 1e-6


def test_ac3_cross_entropy_backward_finite_differences():
    rng = np.random.default_rng(2)
    pred = rng.standard_normal((6, 4))
    target = rng.integers(0, 4, 6)
    assert loss_fd_error(CrossEntropyLoss(), pred, target) < 1e-6
