import math

import numpy as np
from _numgrad import module_fd_error

from mllib.nn import Linear, MSELoss, Parameter, Sequential, Tanh, gradcheck
from mllib.optim import SGD


def _net(rng):
    return Sequential(Linear(1, 3, rng=rng), Tanh(), Linear(3, 2, rng=rng), Tanh(), Linear(2, 1, rng=rng))


def test_ac5_sequential_container_protocol():
    mods = [Linear(1, 3), Tanh(), Linear(3, 2), Tanh(), Linear(2, 1)]
    seq = Sequential(*mods)
    assert len(seq) == 5
    assert all(seq[i] is m for i, m in enumerate(mods))
    assert all(a is b for a, b in zip(seq, mods))
    assert len(list(seq)) == 5


def test_ac5_sequential_parameters_six_in_order():
    seq = _net(np.random.default_rng(0))
    params = seq.parameters()
    assert len(params) == 6
    assert all(isinstance(p, Parameter) for p in params)
    ids = [id(p) for p in params]
    for k, i in enumerate([0, 2, 4]):
        assert set(ids[2 * k:2 * k + 2]) == {id(seq[i].weight), id(seq[i].bias)}


def test_ac5_parameters_no_duplicates():
    lin = Linear(2, 2)
    seq = Sequential(lin, Tanh(), lin)
    assert len(seq.parameters()) == 2


def test_ac5_sequential_forward_order():
    rng = np.random.default_rng(0)
    lin1, lin2 = Linear(2, 3, rng=rng), Linear(3, 1, rng=rng)
    x = rng.standard_normal((4, 2))
    expected = np.tanh(x @ lin1.weight.data + lin1.bias.data) @ lin2.weight.data + lin2.bias.data
    np.testing.assert_allclose(Sequential(lin1, Tanh(), lin2)(x), expected)


def test_ac5_sequential_gradcheck():
    rng = np.random.default_rng(0)
    seq = _net(rng)
    assert gradcheck(seq, rng.standard_normal((7, 1))) < 1e-6


def test_ac5_sequential_independent_finite_differences():
    rng = np.random.default_rng(1)
    seq = _net(rng)
    assert module_fd_error(seq, rng.standard_normal((7, 1))) < 1e-6


def test_ac5_zero_grad_zeroes_all():
    rng = np.random.default_rng(0)
    seq = _net(rng)
    out = seq(rng.standard_normal((7, 1)))
    seq.backward(np.ones_like(out))
    assert any(np.any(p.grad != 0) for p in seq.parameters())
    seq.zero_grad()
    assert all(np.all(p.grad == 0) for p in seq.parameters())


def test_ac5_sgd_step_example():
    p = Parameter(np.array(1.0))
    p.grad = np.array(0.5)
    SGD([p], lr=0.1).step()
    assert math.isclose(float(p.data), 0.95)


def test_ac5_sgd_step_arrays_and_zero_grad():
    rng = np.random.default_rng(0)
    a, b = Parameter(rng.standard_normal((2, 3))), Parameter(rng.standard_normal(4))
    a0, b0 = a.data.copy(), b.data.copy()
    a.grad = rng.standard_normal((2, 3))
    b.grad = rng.standard_normal(4)
    opt = SGD([a, b], lr=0.05)
    opt.step()
    np.testing.assert_allclose(a.data, a0 - 0.05 * a.grad)
    np.testing.assert_allclose(b.data, b0 - 0.05 * b.grad)
    opt.zero_grad()
    assert np.all(a.grad == 0) and np.all(b.grad == 0)


def test_ac5_training_reduces_mse_tenfold():
    rng = np.random.default_rng(0)
    x = np.linspace(-1.0, 1.0, 64).reshape(-1, 1)
    y = x**2
    model = Sequential(Linear(1, 8, rng=rng), Tanh(), Linear(8, 1, rng=rng))
    loss_fn = MSELoss()
    opt = SGD(model.parameters(), lr=0.1)
    initial = loss_fn(model(x), y)
    for _ in range(2000):
        opt.zero_grad()
        loss_fn(model(x), y)
        model.backward(loss_fn.backward())
        opt.step()
    final = loss_fn(model(x), y)
    assert final <= 0.1 * initial
