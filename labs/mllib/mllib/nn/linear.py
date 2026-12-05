"""Линейный (полносвязный) слой."""

from __future__ import annotations

import numpy as np

from .module import Module, Parameter


class Linear(Module):
    """a = x W + b — линейные комбинации входов слоя, формулы (4) и (6)."""

    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator | None = None) -> None:
        rng = rng if rng is not None else np.random.default_rng()
        bound = 1.0 / np.sqrt(in_features)
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(rng.uniform(-bound, bound, (in_features, out_features)))
        self.bias = Parameter(rng.uniform(-bound, bound, out_features))
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.weight.data + self.bias.data

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("backward вызван до forward")
        # dE/dw_ij = δ_j z_i (стр. 109)
        self.weight.grad += self._x.T @ grad_output
        self.bias.grad += grad_output.sum(axis=0)
        return grad_output @ self.weight.data.T

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"
