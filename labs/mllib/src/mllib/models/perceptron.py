"""Обучение элементарного перцептрона и ансамбль «один против остальных»."""

from __future__ import annotations

import numpy as np


def _with_bias(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X должен иметь форму (n, m)")
    return np.column_stack((np.ones(len(X)), X))


class Perceptron:
    """Бинарный классификатор с метками ±1 и циклическим перебором объектов."""

    def __init__(self, eta: float = 1.0, max_epochs: int = 1000) -> None:
        self.eta = eta
        self.max_epochs = max_epochs

    def fit(self, X: np.ndarray, y: np.ndarray) -> Perceptron:
        Xa, y = _with_bias(X), np.asarray(y)
        if not len(Xa) or y.shape != (len(Xa),) or not np.all(np.isin(y, [-1, 1])):
            raise ValueError("нужна непустая выборка с одной меткой ±1 на объект")
        if not np.isfinite(self.eta) or self.eta <= 0 or self.max_epochs < 1:
            raise ValueError("eta и max_epochs должны быть положительными")
        w = np.zeros(Xa.shape[1])
        self.n_updates_ = 0
        for epoch in range(1, self.max_epochs + 1):
            previous = self.n_updates_
            for x, t in zip(Xa, y):
                if (x @ w > 0) != (t == 1):
                    w += (self.eta * t) * x
                    self.n_updates_ += 1
            self.converged_ = previous == self.n_updates_
            if self.converged_:
                break
        self.weights_ = w
        self.n_iter_ = epoch
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "weights_"):
            raise RuntimeError("модель не обучена: сначала вызовите fit")
        return _with_bias(X) @ self.weights_

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.decision_function(X) > 0, 1, -1)


class PerceptronEnsemble:
    """По одному бинарному перцептрону на класс; выбор по расстоянию со знаком до гиперплоскости."""

    def __init__(self, eta: float = 1.0, max_epochs: int = 1000) -> None:
        self.eta = eta
        self.max_epochs = max_epochs

    def fit(self, X: np.ndarray, y: np.ndarray) -> PerceptronEnsemble:
        y = np.asarray(y)
        classes = np.unique(y)
        if y.shape != (len(X),) or len(classes) < 2:
            raise ValueError("нужна одна метка на объект и не менее двух классов")
        self.estimators_ = [
            Perceptron(self.eta, self.max_epochs).fit(X, np.where(y == c, 1, -1)) for c in classes
        ]
        self.classes_ = classes
        self.weights_ = np.stack([model.weights_ for model in self.estimators_])
        return self

    def decision_function(self, X: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        if not hasattr(self, "weights_"):
            raise RuntimeError("модель не обучена: сначала вызовите fit")
        scores = _with_bias(X) @ self.weights_.T
        if normalize:
            norms = np.linalg.norm(self.weights_[:, 1:], axis=1)
            scores /= np.where(norms == 0, 1.0, norms)
        return scores

    def binary_outputs(self, X: np.ndarray) -> np.ndarray:
        """Отдельные ответы ±1 в столбцах, соответствующих classes_."""
        return np.where(self.decision_function(X, normalize=False) > 0, 1, -1)

    def predict(self, X: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        scores = self.decision_function(X, normalize=normalize)
        return self.classes_[scores.argmax(axis=1)]
