"""Обход выборки мини-батчами."""

from __future__ import annotations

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
        return (len(self.X) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(self.X)
        order = self.rng.permutation(n) if self.shuffle else np.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.X[idx], self.y[idx]
