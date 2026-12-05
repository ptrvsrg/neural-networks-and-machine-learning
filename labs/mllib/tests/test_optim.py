import numpy as np
import pytest

from mllib.nn import Parameter
from mllib.optim import SGD, Adam


def _param(value, grad):
    p = Parameter(np.array(value, dtype=float))
    p.grad[...] = grad
    return p


# AC3 SGD

def test_ac3_sgd_without_momentum_is_plain_gradient_step():
    p = _param([1.0, -2.0], [0.5, 1.0])
    opt = SGD([p], lr=0.1)
    opt.step()
    opt.step()
    np.testing.assert_allclose(p.data, [0.9, -2.2])


def test_ac3_sgd_momentum_hand_computed():
    p = _param([1.0], [1.0])
    opt = SGD([p], lr=0.1, momentum=0.9)
    opt.step()  # v = 1,    w = 1 − 0.1
    np.testing.assert_allclose(p.data, [0.9])
    p.grad[...] = 2.0
    opt.step()  # v = 0.9 + 2 = 2.9,  w = 0.9 − 0.29
    np.testing.assert_allclose(p.data, [0.61])
    p.grad[...] = 0.0
    opt.step()  # v = 2.61,  w = 0.61 − 0.261
    np.testing.assert_allclose(p.data, [0.349])


def test_ac3_sgd_momentum_keeps_separate_velocity_per_parameter():
    a, b = _param([0.0], [1.0]), _param([0.0, 0.0], [0.0, -1.0])
    opt = SGD([a, b], lr=1.0, momentum=0.5)
    opt.step()
    opt.step()
    np.testing.assert_allclose(a.data, [-2.5])
    np.testing.assert_allclose(b.data, [0.0, 2.5])


@pytest.mark.parametrize("kwargs", [{"lr": 0.0}, {"lr": -0.1}, {"lr": 0.1, "momentum": -0.1},
                                    {"lr": 0.1, "momentum": 1.0}])
def test_ac3_sgd_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        SGD([_param([0.0], [0.0])], **kwargs)


# AC3 Adam

def _adam_reference(w, grads, lr, b1, b2, eps):
    m = v = 0.0
    out = []
    for t, g in enumerate(grads, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        w = w - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
        out.append(w)
    return out


def test_ac3_adam_first_step_is_lr_times_sign():
    p = _param([1.0, 1.0], [2.0, -0.001])
    Adam([p], lr=0.1).step()
    np.testing.assert_allclose(p.data, [0.9, 1.1], atol=1e-5)


def test_ac3_adam_matches_hand_computed_steps():
    grads = [0.3, -1.2, 0.7, 0.05]
    expected = _adam_reference(0.5, grads, lr=0.01, b1=0.8, b2=0.99, eps=1e-6)
    p = _param([0.5], [0.0])
    opt = Adam([p], lr=0.01, betas=(0.8, 0.99), eps=1e-6)
    for g, w in zip(grads, expected):
        p.grad[...] = g
        opt.step()
        np.testing.assert_allclose(p.data, [w], rtol=1e-12)


def test_ac3_adam_defaults():
    opt = Adam([_param([0.0], [0.0])])
    assert opt.lr == 1e-3
    assert tuple(opt.betas) == (0.9, 0.999)
    assert opt.eps == 1e-8


def test_ac3_adam_minimizes_quadratic():
    target = np.array([3.0, -1.0, 0.5])
    p = Parameter(np.zeros(3))
    opt = Adam([p], lr=0.05)
    for _ in range(2000):
        opt.zero_grad()
        p.grad += 2 * (p.data - target)
        opt.step()
    np.testing.assert_allclose(p.data, target, atol=1e-3)


@pytest.mark.parametrize("kwargs", [{"lr": 0.0}, {"betas": (1.0, 0.999)}, {"betas": (0.9, -0.1)},
                                    {"eps": -1.0}])
def test_ac3_adam_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        Adam([_param([0.0], [0.0])], **kwargs)
