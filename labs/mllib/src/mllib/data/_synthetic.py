"""Синтетические выборки для одномерной регрессии."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def sample_regression(
    function: Callable[[np.ndarray], np.ndarray],
    n: int,
    bounds: tuple[float, float],
    sigma: float,
    rng: np.random.Generator,
    *,
    noise: str = "normal",
) -> tuple[np.ndarray, np.ndarray]:
    """Генерирует X из равномерного распределения и Y с шумом со стандартным отклонением sigma."""
    if n < 1 or not np.isfinite(sigma) or sigma < 0 or not all(np.isfinite(bounds)) or bounds[0] >= bounds[1]:
        raise ValueError("нужны n > 0, sigma >= 0 и возрастающие границы")
    if noise not in ("normal", "uniform"):
        raise ValueError(f"неизвестный тип шума: {noise}")
    x = rng.uniform(*bounds, size=n)
    if noise == "normal":
        eps = rng.normal(0, sigma, n)
    else:
        a = sigma * np.sqrt(3)
        eps = rng.uniform(-a, a, n)
    target = np.asarray(function(x), dtype=float)
    if target.shape != x.shape:
        raise ValueError("функция должна возвращать одномерное значение для каждого x")
    return x, target + eps
