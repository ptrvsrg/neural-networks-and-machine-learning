"""Independent central-difference gradient helpers for the tests."""

import numpy as np


def rel_error(a, b):
    a, b = np.ravel(a), np.ravel(b)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a) + np.linalg.norm(b), 1e-12))


def num_grad(f, arr, eps=1e-5):
    grad = np.zeros_like(arr, dtype=np.float64)
    for idx in np.ndindex(arr.shape):
        old = arr[idx]
        arr[idx] = old + eps
        fp = f()
        arr[idx] = old - eps
        fm = f()
        arr[idx] = old
        grad[idx] = (fp - fm) / (2 * eps)
    return grad


def module_fd_error(module, x, seed=0, eps=1e-5):
    x = np.array(x, dtype=np.float64)
    r = np.random.default_rng(seed).standard_normal(module(x).shape)
    module.zero_grad()
    module(x)
    analytic = [module.backward(r)] + [p.grad.copy() for p in module.parameters()]

    def scalar():
        return float(np.sum(module(x) * r))

    numeric = [num_grad(scalar, a, eps) for a in [x] + [p.data for p in module.parameters()]]
    return max(rel_error(a, n) for a, n in zip(analytic, numeric))


def loss_fd_error(loss, pred, target, eps=1e-5):
    pred = np.array(pred, dtype=np.float64)
    loss(pred, target)
    analytic = loss.backward().copy()
    numeric = num_grad(lambda: float(loss(pred, target)), pred, eps)
    return rel_error(analytic, numeric)
