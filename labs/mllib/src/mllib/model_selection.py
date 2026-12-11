"""Оценки качества по отложенным частям выборки."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol

import numpy as np


class KFold:
    """K-кратная кросс-валидация (п. 4.6): выборка делится на K почти равных частей."""

    def __init__(self, n_splits: int, shuffle: bool = True, rng: np.random.Generator | None = None) -> None:
        if n_splits < 2:
            raise ValueError("n_splits должно быть не меньше 2")
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.rng = rng if rng is not None else np.random.default_rng()

    def split(self, n_samples: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Пары (индексы обучающей части, индексы контрольной части), по одной на каждую часть."""
        if self.n_splits > n_samples:
            raise ValueError(f"n_splits = {self.n_splits} больше числа объектов {n_samples}")
        order = self.rng.permutation(n_samples) if self.shuffle else np.arange(n_samples)
        folds = []
        for val in np.array_split(order, self.n_splits):
            mask = np.ones(n_samples, dtype=bool)
            mask[val] = False
            folds.append((np.flatnonzero(mask), np.sort(val)))
        return folds


class _Regressor(Protocol):
    def fit(self, x: np.ndarray, y: np.ndarray, /) -> _Regressor: ...
    def predict(self, x: np.ndarray, /) -> np.ndarray: ...


def cross_val_rmse(make_model: Callable[[], _Regressor], X: np.ndarray, y: np.ndarray,
                   folds: Iterable[tuple[np.ndarray, np.ndarray]]) -> float:
    """Обучает свежую модель на каждой части и считает RMSE по всем контрольным предсказаниям."""
    X, y = np.asarray(X), np.asarray(y)
    squared, count = 0.0, 0
    for train, val in folds:
        prediction = np.asarray(make_model().fit(X[train], y[train]).predict(X[val]), dtype=float).reshape(-1)
        target = y[val].reshape(-1)
        if prediction.shape != target.shape:
            raise ValueError("размеры предсказания и контрольной части не совпадают")
        squared += float(np.sum((target - prediction) ** 2))
        count += target.size
    if not count:
        raise ValueError("кросс-валидация требует хотя бы одного контрольного объекта")
    return float(np.sqrt(squared / count))
