"""Разбиение выборки на батчи и на части для кросс-валидации."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np


class DataLoader:
    """Итератор по батчам (X_batch, y_batch); каждый объект выборки попадает ровно в один батч."""

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool = False,
                 rng: np.random.Generator | None = None) -> None:
        if len(X) != len(y):
            raise ValueError(f"разное число объектов: {len(X)} и {len(y)}")
        if batch_size < 1:
            raise ValueError("batch_size должен быть положительным")
        self.X, self.y = X, y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = rng if rng is not None else np.random.default_rng()

    def __len__(self) -> int:
        return math.ceil(len(self.X) / self.batch_size)

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(self.X)
        order = self.rng.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.X[idx], self.y[idx]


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
