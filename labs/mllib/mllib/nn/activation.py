"""Функции активации (п. 5.3): поэлементные модули без параметров."""

from __future__ import annotations

import numpy as np

from .module import Module


class Activation(Module):
    """Поэлементная активация z = h(a); обратный проход: δ = h'(a) · grad, формула (17)."""

    def __init__(self) -> None:
        self._a: np.ndarray | None = None
        self._z: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._a = x
        self._z = self.function(x)
        return self._z

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._a is None or self._z is None:
            raise RuntimeError("backward вызван до forward")
        return grad_output * self.derivative(self._a, self._z)

    def function(self, a: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def derivative(self, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class Identity(Activation):
    """h(a) = a — выход сети в задаче регрессии (стр. 99)."""

    def function(self, a: np.ndarray) -> np.ndarray:
        return a

    def derivative(self, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.ones_like(a)


class ReLU(Activation):
    """φ(a) = max{0, a}, φ'(0) = 0 (стр. 102)."""

    def function(self, a: np.ndarray) -> np.ndarray:
        return np.maximum(a, 0.0)

    def derivative(self, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        return (a > 0).astype(np.float64)


class LeakyReLU(Activation):
    """φ(a) = a при a > 0 и α·a иначе (стр. 103)."""

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = negative_slope

    def function(self, a: np.ndarray) -> np.ndarray:
        return np.where(a > 0, a, self.negative_slope * a)

    def derivative(self, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        return np.where(a > 0, 1.0, self.negative_slope)

    def extra_repr(self) -> str:
        return f"negative_slope={self.negative_slope}"


class Sigmoid(Activation):
    """σ(a) = 1 / (1 + e^(−a)), σ' = σ(1 − σ)."""

    def function(self, a: np.ndarray) -> np.ndarray:
        # Тождество σ(a) = (1 + th(a/2)) / 2 не переполняется при больших |a|
        return 0.5 * (1.0 + np.tanh(0.5 * a))

    def derivative(self, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        return z * (1.0 - z)


class Tanh(Activation):
    """th(a), th' = 1 − th²."""

    def function(self, a: np.ndarray) -> np.ndarray:
        return np.tanh(a)

    def derivative(self, a: np.ndarray, z: np.ndarray) -> np.ndarray:
        return 1.0 - z**2


def softmax(t: np.ndarray) -> np.ndarray:
    """Мягкий максимум по последней оси (стр. 99), со сдвигом на максимум против переполнения."""
    e = np.exp(t - t.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Softmax(Module):
    """Функция мягкого максимума: в отличие от остальных, не поэлементная."""

    def __init__(self) -> None:
        self._s: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._s = softmax(x)
        return self._s

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._s is None:
            raise RuntimeError("backward вызван до forward")
        s = self._s
        # Якобиан ∂σ_i/∂t_j = σ_i (δ_ij − σ_j), умноженный на grad_output
        return s * (grad_output - (grad_output * s).sum(axis=-1, keepdims=True))
