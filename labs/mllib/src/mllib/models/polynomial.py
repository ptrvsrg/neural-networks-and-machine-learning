"""Полиномиальная регрессия по нормальным уравнениям с необязательной L2-регуляризацией."""

from __future__ import annotations

import numpy as np

from ..metrics import R2Score


def _feature(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 2 and x.shape[1] == 1:
        return x[:, 0]
    if x.ndim != 1:
        raise ValueError("ожидается один признак: x формы (n,) или (n, 1)")
    return x


def polynomial_design(x: np.ndarray, degree: int) -> np.ndarray:
    """Матрица признаков со степенями x от нулевой до degree включительно."""
    if not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError("degree должна быть целой неотрицательной степенью")
    return _feature(x)[:, None] ** np.arange(degree + 1)


def normal_system(P: np.ndarray, y: np.ndarray, alpha: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает A, b для (PᵀP + α·diag(0, 1, …, 1)) w = Pᵀy."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha должна быть конечным неотрицательным числом")
    P, y = np.asarray(P, dtype=float), np.asarray(y, dtype=float)
    if P.ndim != 2 or not P.shape[1] or y.ndim not in (1, 2) or len(y) != len(P):
        raise ValueError("нужны матрица признаков и согласованный с ней массив целей")
    A = P.T @ P
    idx = np.arange(1, P.shape[1])
    A[idx, idx] += alpha
    return A, P.T @ y


class PolynomialRegressor:
    """Полином одного признака; свободный член не штрафуется."""

    def __init__(self, degree: int, alpha: float = 0.0, *, scaling: str = "standard") -> None:
        self.degree = degree
        self.alpha = alpha
        self.scaling = scaling

    def fit(self, x: np.ndarray, y: np.ndarray) -> PolynomialRegressor:
        x = _feature(x)
        y = _feature(y)
        if x.shape != y.shape or not x.size:
            raise ValueError("x и y должны быть непустыми выборками одинаковой длины")
        if self.scaling == "standard":
            offset, scale = x.mean(), x.std()
        elif self.scaling == "minmax":
            offset, scale = x.min(), np.ptp(x)
        elif self.scaling == "none":
            offset, scale = 0.0, 1.0
        else:
            raise ValueError(f"неизвестный тип нормализации: {self.scaling}")
        scale = scale or 1.0
        design = polynomial_design((x - offset) / scale, self.degree)
        self.coef_ = np.linalg.lstsq(*normal_system(design, y, self.alpha), rcond=None)[0]
        self.offset_, self.scale_ = offset, scale
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not hasattr(self, "coef_"):
            raise RuntimeError("модель не обучена: сначала вызовите fit")
        scaled = (_feature(x) - self.offset_) / self.scale_
        return polynomial_design(scaled, len(self.coef_) - 1) @ self.coef_

    def score(self, x: np.ndarray, y: np.ndarray) -> float:
        return R2Score()(y, self.predict(x))
