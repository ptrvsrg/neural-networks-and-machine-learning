"""Функции потерь: значение по батчу и градиент по выходу сети."""

from __future__ import annotations

import numpy as np

from .activation import softmax


class Loss:
    """loss(pred, target) возвращает число и запоминает всё нужное для backward()."""

    def __call__(self, pred: np.ndarray, target: np.ndarray) -> float:
        return self.forward(np.asarray(pred, dtype=np.float64), np.asarray(target))

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        raise NotImplementedError

    def backward(self) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class MSELoss(Loss):
    """Среднее (pred − target)²; отличается от E(w) (10) постоянным множителем 2/N."""

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        self._diff = pred - target.astype(np.float64)
        return float(np.mean(self._diff**2))

    def backward(self) -> np.ndarray:
        return 2.0 * self._diff / self._diff.size


class CrossEntropyLoss(Loss):
    """Мягкий максимум и среднее −log вероятности верного класса; pred — логиты (n, C)."""

    def forward(self, pred: np.ndarray, target: np.ndarray) -> float:
        labels = target.astype(np.int64)
        shifted = pred - pred.max(axis=1, keepdims=True)
        log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        self._probs = softmax(pred)
        self._labels = labels
        return float(-log_probs[np.arange(len(labels)), labels].mean())

    def backward(self) -> np.ndarray:
        grad = self._probs.copy()
        grad[np.arange(len(self._labels)), self._labels] -= 1.0
        return grad / len(self._labels)
