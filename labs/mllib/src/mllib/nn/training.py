"""Одна эпоха обучения модели с явным обратным проходом."""

from collections.abc import Iterable

import numpy as np

from ..optim import Optimizer
from .loss import Loss
from .module import Module


def train_epoch(model: Module, batches: Iterable[tuple[np.ndarray, np.ndarray]],
                optimizer: Optimizer, loss_fn: Loss) -> float:
    """Обновляет параметры на батчах (x, target) и возвращает среднюю потерю по объектам."""
    total, n = 0.0, 0
    for x, target in batches:
        optimizer.zero_grad()
        total += loss_fn(model(x), target) * len(x)
        model.backward(loss_fn.backward())
        optimizer.step()
        n += len(x)
    if not n:
        raise ValueError("эпоха не содержит батчей")
    return total / n
