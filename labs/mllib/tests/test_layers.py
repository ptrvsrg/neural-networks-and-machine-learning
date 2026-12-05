import numpy as np
import pytest
from _numgrad import module_fd_error

from mllib.nn import Identity, LeakyReLU, Linear, Module, Parameter, ReLU, Sigmoid, Softmax, Tanh, gradcheck

X_EXAMPLE = np.array([[-1.0, 0.0, 2.0]])


def _away_from_kink(rng, shape):
    return rng.uniform(0.2, 2.0, shape) * rng.choice([-1.0, 1.0], shape)


class _WrongBackward(Module):
    def forward(self, x):
        return 3.0 * x

    def backward(self, grad_output):
        return 2.0 * grad_output


# AC1 Linear

def test_ac1_parameter_grad_zeros_same_shape():
    p = Parameter(np.ones((2, 3)))
    assert p.data.shape == (2, 3)
    assert p.grad.shape == (2, 3)
    assert np.all(p.grad == 0)


def test_ac1_linear_forward_example():
    lin = Linear(2, 1)
    lin.weight.data = np.array([[1.0], [2.0]])
    lin.bias.data = np.array([3.0])
    out = lin(np.array([[1.0, 1.0]]))
    np.testing.assert_allclose(out, [[6.0]])


def test_ac1_linear_shapes_and_default_init():
    lin = Linear(4, 5, rng=np.random.default_rng(0))
    assert isinstance(lin.weight, Parameter) and isinstance(lin.bias, Parameter)
    assert lin.weight.data.shape == (4, 5)
    assert lin.bias.data.shape == (5,)
    assert np.all(np.abs(lin.weight.data) <= 0.5) and np.all(np.abs(lin.bias.data) <= 0.5)
    assert np.all(lin.weight.grad == 0) and np.all(lin.bias.grad == 0)
    big = Linear(1, 2000, rng=np.random.default_rng(1))
    assert big.weight.data.min() < -0.9 and big.weight.data.max() > 0.9


def test_ac1_linear_rng_is_deterministic():
    a = Linear(3, 4, rng=np.random.default_rng(42))
    b = Linear(3, 4, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(a.weight.data, b.weight.data)
    np.testing.assert_array_equal(a.bias.data, b.bias.data)
    assert Linear(3, 4).weight.data.shape == (3, 4)


def test_ac1_linear_call_equals_forward():
    rng = np.random.default_rng(0)
    lin = Linear(3, 2, rng=rng)
    x = rng.standard_normal((4, 3))
    np.testing.assert_allclose(lin(x), lin.forward(x))
    np.testing.assert_allclose(lin(x), x @ lin.weight.data + lin.bias.data)


def test_ac1_linear_backward_formulas_and_accumulation():
    rng = np.random.default_rng(0)
    lin = Linear(3, 4, rng=rng)
    x = rng.standard_normal((5, 3))
    g = rng.standard_normal((5, 4))
    lin(x)
    gx = lin.backward(g)
    w = lin.weight.data
    np.testing.assert_allclose(gx, g @ w.T)
    np.testing.assert_allclose(lin.weight.grad, x.T @ g)
    np.testing.assert_allclose(lin.bias.grad, g.sum(0))
    lin(x)
    lin.backward(g)
    np.testing.assert_allclose(lin.weight.grad, 2 * x.T @ g)
    np.testing.assert_allclose(lin.bias.grad, 2 * g.sum(0))
    lin.zero_grad()
    assert np.all(lin.weight.grad == 0) and np.all(lin.bias.grad == 0)


def test_ac1_linear_parameters():
    lin = Linear(3, 4)
    params = lin.parameters()
    assert len(params) == 2
    assert {id(p) for p in params} == {id(lin.weight), id(lin.bias)}


def test_ac1_linear_gradcheck():
    rng = np.random.default_rng(0)
    lin = Linear(3, 4, rng=rng)
    x = rng.standard_normal((5, 3))
    assert gradcheck(lin, x) < 1e-6


def test_ac1_linear_independent_finite_differences():
    rng = np.random.default_rng(1)
    lin = Linear(3, 4, rng=rng)
    assert module_fd_error(lin, rng.standard_normal((5, 3))) < 1e-6


def test_ac1_gradcheck_detects_wrong_backward():
    x = np.random.default_rng(0).standard_normal((4, 3))
    assert gradcheck(_WrongBackward(), x) > 1e-2


# AC2 Activations

def test_ac2_relu_example():
    np.testing.assert_allclose(ReLU()(X_EXAMPLE), [[0.0, 0.0, 2.0]])


def test_ac2_leaky_relu_example_and_default_slope():
    np.testing.assert_allclose(LeakyReLU(0.1)(X_EXAMPLE), [[-0.1, 0.0, 2.0]])
    np.testing.assert_allclose(LeakyReLU()(X_EXAMPLE), [[-0.01, 0.0, 2.0]])
    np.testing.assert_allclose(LeakyReLU(negative_slope=0.2)(X_EXAMPLE), [[-0.2, 0.0, 2.0]])


def test_ac2_sigmoid_tanh_identity_values():
    zero = np.array([[0.0]])
    np.testing.assert_allclose(Sigmoid()(zero), [[0.5]])
    np.testing.assert_allclose(Tanh()(zero), [[0.0]], atol=1e-15)
    np.testing.assert_allclose(Identity()(X_EXAMPLE), X_EXAMPLE)
    x = np.random.default_rng(0).standard_normal((3, 4))
    np.testing.assert_allclose(Sigmoid()(x), 1 / (1 + np.exp(-x)))
    np.testing.assert_allclose(Tanh()(x), np.tanh(x))


def test_ac2_softmax_values():
    np.testing.assert_allclose(Softmax()(np.array([[0.0, 0.0]])), [[0.5, 0.5]])
    x = np.random.default_rng(0).standard_normal((4, 5))
    out = Softmax()(x)
    np.testing.assert_allclose(out.sum(axis=-1), np.ones(4))
    expected = np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(out, expected)


def test_ac2_softmax_large_logits_no_nan():
    out = Softmax()(np.array([[1000.0, 1000.0]]))
    assert not np.any(np.isnan(out))
    np.testing.assert_allclose(out, [[0.5, 0.5]])


def test_ac2_relu_backward_at_zero_is_zero():
    relu = ReLU()
    relu(np.array([[0.0]]))
    np.testing.assert_array_equal(relu.backward(np.array([[1.0]])), [[0.0]])
    relu(X_EXAMPLE)
    np.testing.assert_array_equal(relu.backward(np.ones((1, 3))), [[0.0, 0.0, 1.0]])


ACTIVATIONS = [Identity, ReLU, lambda: LeakyReLU(0.1), LeakyReLU, Sigmoid, Tanh, Softmax]
ACTIVATION_IDS = ["Identity", "ReLU", "LeakyReLU0.1", "LeakyReLU", "Sigmoid", "Tanh", "Softmax"]


@pytest.mark.parametrize("make", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_ac2_activation_has_no_parameters(make):
    assert make().parameters() == []


@pytest.mark.parametrize("make", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_ac2_activation_gradcheck(make):
    x = _away_from_kink(np.random.default_rng(0), (4, 5))
    assert gradcheck(make(), x) < 1e-6


@pytest.mark.parametrize("make", ACTIVATIONS, ids=ACTIVATION_IDS)
def test_ac2_activation_independent_finite_differences(make):
    x = _away_from_kink(np.random.default_rng(1), (4, 5))
    assert module_fd_error(make(), x) < 1e-6
