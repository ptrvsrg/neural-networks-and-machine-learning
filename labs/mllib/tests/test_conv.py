import numpy as np
import pytest
from _numgrad import module_fd_error

from mllib.nn import Conv2d, Flatten, MaxPool2d

CONV_CASES = [
    # (N, C, H, W, F, k, s, p)
    (2, 1, 5, 5, 3, 3, 1, 0),
    (2, 2, 6, 5, 3, 3, 1, 1),
    (1, 3, 7, 6, 2, 2, 2, 0),
    (2, 2, 7, 7, 2, 3, 2, 1),
    (1, 2, 8, 6, 3, 5, 3, 2),
    (2, 3, 4, 5, 4, 1, 1, 0),
    (1, 1, 6, 6, 2, 3, 3, 2),
]


def naive_conv(x, w, b, s, p):
    n, c, h, wd = x.shape
    f, _, k, _ = w.shape
    xp = np.zeros((n, c, h + 2 * p, wd + 2 * p))
    xp[:, :, p:p + h, p:p + wd] = x
    ho, wo = (h + 2 * p - k) // s + 1, (wd + 2 * p - k) // s + 1
    out = np.zeros((n, f, ho, wo))
    for i in range(n):
        for o in range(f):
            for r in range(ho):
                for q in range(wo):
                    total = b[o]
                    for ch in range(c):
                        for u in range(k):
                            for v in range(k):
                                total += xp[i, ch, r * s + u, q * s + v] * w[o, ch, u, v]
                    out[i, o, r, q] = total
    return out


def naive_pool(x, k, s):
    n, c, h, w = x.shape
    ho, wo = (h - k) // s + 1, (w - k) // s + 1
    out = np.zeros((n, c, ho, wo))
    grad_mask = []
    for i in range(n):
        for ch in range(c):
            for r in range(ho):
                for q in range(wo):
                    win = x[i, ch, r * s:r * s + k, q * s:q * s + k]
                    out[i, ch, r, q] = win.max()
                    u, v = np.unravel_index(np.argmax(win), win.shape)
                    grad_mask.append((i, ch, r, q, r * s + u, q * s + v))
    return out, grad_mask


def naive_pool_backward(x, k, s, g):
    _, mask = naive_pool(x, k, s)
    dx = np.zeros_like(x)
    for i, ch, r, q, hr, hq in mask:
        dx[i, ch, hr, hq] += g[i, ch, r, q]
    return dx


# AC1 Conv2d

@pytest.mark.parametrize("n,c,h,w,f,k,s,p", CONV_CASES)
def test_ac1_conv_forward_matches_naive(n, c, h, w, f, k, s, p):
    rng = np.random.default_rng(0)
    conv = Conv2d(c, f, k, stride=s, padding=p, rng=rng)
    x = rng.standard_normal((n, c, h, w))
    out = conv(x)
    expected = naive_conv(x, conv.weight.data, conv.bias.data, s, p)
    assert out.shape == (n, f, (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1)
    np.testing.assert_allclose(out, expected, atol=1e-10)


@pytest.mark.parametrize("n,c,h,w,f,k,s,p", CONV_CASES)
def test_ac1_conv_backward_matches_finite_differences(n, c, h, w, f, k, s, p):
    rng = np.random.default_rng(1)
    conv = Conv2d(c, f, k, stride=s, padding=p, rng=rng)
    assert module_fd_error(conv, rng.standard_normal((n, c, h, w))) < 1e-6


def test_ac1_conv_parameter_shapes_and_init():
    conv = Conv2d(3, 4, 5, rng=np.random.default_rng(0))
    assert conv.weight.data.shape == (4, 3, 5, 5)
    assert conv.bias.data.shape == (4,)
    bound = 1 / np.sqrt(3 * 5 * 5)
    assert np.all(np.abs(conv.weight.data) <= bound)
    assert np.all(np.abs(conv.bias.data) <= bound)
    big = Conv2d(1, 4000, 1, rng=np.random.default_rng(1))
    assert big.weight.data.min() < -0.9 and big.weight.data.max() > 0.9
    assert len(conv.parameters()) == 2


def test_ac1_conv_rng_is_deterministic():
    a = Conv2d(2, 3, 3, rng=np.random.default_rng(7))
    b = Conv2d(2, 3, 3, rng=np.random.default_rng(7))
    np.testing.assert_array_equal(a.weight.data, b.weight.data)
    np.testing.assert_array_equal(a.bias.data, b.bias.data)


def test_ac1_conv_backward_accumulates():
    rng = np.random.default_rng(2)
    conv = Conv2d(2, 3, 3, stride=2, padding=1, rng=rng)
    x = rng.standard_normal((2, 2, 6, 6))
    g = rng.standard_normal(conv(x).shape)
    conv.backward(g)
    gw, gb = conv.weight.grad.copy(), conv.bias.grad.copy()
    conv(x)
    conv.backward(g)
    np.testing.assert_allclose(conv.weight.grad, 2 * gw)
    np.testing.assert_allclose(conv.bias.grad, 2 * gb)


def test_ac1_conv_bias_grad_is_sum_of_output_grad():
    rng = np.random.default_rng(3)
    conv = Conv2d(1, 2, 3, rng=rng)
    x = rng.standard_normal((3, 1, 5, 5))
    g = rng.standard_normal(conv(x).shape)
    conv.backward(g)
    np.testing.assert_allclose(conv.bias.grad, g.sum(axis=(0, 2, 3)))


def test_ac1_conv_backward_before_forward_raises():
    with pytest.raises(RuntimeError):
        Conv2d(1, 1, 3).backward(np.zeros((1, 1, 1, 1)))


def test_ac1_conv_too_small_input_raises():
    with pytest.raises(ValueError):
        Conv2d(1, 1, 5)(np.zeros((1, 1, 4, 4)))


@pytest.mark.parametrize("shape", [(1, 2, 5, 5), (2, 5, 5), (5, 5)])
def test_ac1_conv_bad_input_shape_raises(shape):
    with pytest.raises(ValueError):
        Conv2d(1, 1, 3)(np.zeros(shape))


# AC2 MaxPool2d

POOL_CASES = [
    # (N, C, H, W, k, s)
    (2, 2, 6, 6, 2, None),
    (1, 3, 7, 5, 2, 2),
    (2, 1, 7, 7, 3, 2),
    (1, 2, 6, 7, 3, 1),
    (2, 2, 9, 8, 3, 3),
    (1, 1, 5, 5, 2, 1),
]


@pytest.mark.parametrize("n,c,h,w,k,s", POOL_CASES)
def test_ac2_pool_forward_matches_naive(n, c, h, w, k, s):
    x = np.random.default_rng(0).standard_normal((n, c, h, w))
    stride = k if s is None else s
    out = MaxPool2d(k, s)(x) if s is not None else MaxPool2d(k)(x)
    expected, _ = naive_pool(x, k, stride)
    assert out.shape == (n, c, (h - k) // stride + 1, (w - k) // stride + 1)
    np.testing.assert_allclose(out, expected)


@pytest.mark.parametrize("n,c,h,w,k,s", POOL_CASES)
def test_ac2_pool_backward_matches_naive(n, c, h, w, k, s):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((n, c, h, w))
    stride = k if s is None else s
    pool = MaxPool2d(k, stride)
    g = rng.standard_normal(pool(x).shape)
    np.testing.assert_allclose(pool.backward(g), naive_pool_backward(x, k, stride, g))


@pytest.mark.parametrize("n,c,h,w,k,s", POOL_CASES)
def test_ac2_pool_backward_matches_finite_differences(n, c, h, w, k, s):
    # Непрерывные случайные значения: совпадений максимумов нет
    x = np.random.default_rng(2).standard_normal((n, c, h, w))
    assert module_fd_error(MaxPool2d(k, s), x) < 1e-6


def test_ac2_pool_overlapping_windows_accumulate():
    x = np.zeros((1, 1, 3, 4))
    x[0, 0, 1, 1] = 5.0
    pool = MaxPool2d(2, 1)
    out = pool(x)
    assert out.shape == (1, 1, 2, 3)
    dx = pool.backward(np.ones_like(out))
    # Максимум (1, 1) попадает в четыре окна 2×2 с шагом 1
    assert dx[0, 0, 1, 1] == 4.0
    assert dx.sum() == 6.0


def test_ac2_pool_ties_go_to_first_max():
    pool = MaxPool2d(2)
    pool(np.ones((1, 1, 2, 2)))
    dx = pool.backward(np.ones((1, 1, 1, 1)))
    np.testing.assert_array_equal(dx[0, 0], [[1.0, 0.0], [0.0, 0.0]])


def test_ac2_pool_default_stride_is_kernel():
    assert MaxPool2d(3)(np.zeros((1, 1, 9, 9))).shape == (1, 1, 3, 3)


def test_ac2_pool_too_small_input_raises():
    with pytest.raises(ValueError):
        MaxPool2d(3)(np.zeros((1, 1, 2, 2)))


def test_ac2_pool_has_no_parameters_and_backward_before_forward_raises():
    assert MaxPool2d(2).parameters() == []
    with pytest.raises(RuntimeError):
        MaxPool2d(2).backward(np.zeros((1, 1, 1, 1)))


# AC2 Flatten

def test_ac2_flatten_forward_and_backward():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 2, 4, 5))
    flat = Flatten()
    out = flat(x)
    assert out.shape == (3, 40)
    np.testing.assert_array_equal(out[1], x[1].ravel())
    g = rng.standard_normal(out.shape)
    back = flat.backward(g)
    assert back.shape == x.shape
    np.testing.assert_array_equal(back, g.reshape(x.shape))
    assert flat.parameters() == []


# AC1 + AC2: свёрточный блок целиком

def test_ac1_ac2_block_b_gradients():
    from mllib.nn import ReLU, Sequential

    rng = np.random.default_rng(4)
    block = Sequential(Conv2d(1, 2, 3, padding=1, rng=rng), ReLU(), Conv2d(2, 2, 3, padding=1, rng=rng), ReLU(),
                       MaxPool2d(2), Flatten())
    assert module_fd_error(block, rng.standard_normal((2, 1, 6, 6))) < 1e-6


def test_conv_bias_spans_symmetric_interval():
    bias = Conv2d(1, 4000, 1, rng=np.random.default_rng(1)).bias.data
    assert bias.min() < -0.9 and bias.max() > 0.9
