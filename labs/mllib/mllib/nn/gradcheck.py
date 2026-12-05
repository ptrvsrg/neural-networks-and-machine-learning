"""Проверка обратного распространения центральной разностной схемой (п. 5.5.1)."""

from __future__ import annotations

import numpy as np

from .module import Module


def _rel_error(analytic: np.ndarray, numeric: np.ndarray) -> float:
    scale = max(np.abs(analytic).max(), np.abs(numeric).max(), 1e-12)
    return float(np.abs(analytic - numeric).max() / scale)


def gradcheck(module: Module, x: np.ndarray, eps: float = 1e-6) -> float:
    """Наибольшая относительная ошибка backward по входу и параметрам для E = sum(module(x) · R)."""
    x = np.array(x, dtype=np.float64)
    R = np.random.default_rng(0).standard_normal(module(x).shape)

    def E() -> float:
        return float(np.sum(module(x) * R))

    module.zero_grad()
    module(x)
    targets = [(x, module.backward(R))] + [(p.data, p.grad.copy()) for p in module.parameters()]
    errors = []
    for array, analytic in targets:
        numeric = np.zeros_like(array)
        for idx in np.ndindex(array.shape):
            orig = array[idx]
            array[idx] = orig + eps
            plus = E()
            array[idx] = orig - eps
            minus = E()
            array[idx] = orig
            numeric[idx] = (plus - minus) / (2 * eps)
        errors.append(_rel_error(analytic, numeric))
    module.zero_grad()
    return max(errors)
