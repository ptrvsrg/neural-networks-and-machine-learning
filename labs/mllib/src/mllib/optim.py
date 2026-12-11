"""Оптимизаторы."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .nn.module import Parameter


class Optimizer:
    """Обновляет параметры по накопленным в них градиентам."""

    def __init__(self, params: Iterable[Parameter], lr: float) -> None:
        if not lr > 0:
            raise ValueError("lr должен быть положительным")
        self.params = list(params)
        self.lr = lr

    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad.fill(0.0)


class SGD(Optimizer):
    """Градиентный спуск w ← w − η ∇E(w), формула (11); с инерцией: v ← μv + ∇E(w), w ← w − ηv."""

    def __init__(self, params: Iterable[Parameter], lr: float, momentum: float = 0.0) -> None:
        super().__init__(params, lr)
        if not 0 <= momentum < 1:
            raise ValueError("momentum должен лежать в [0, 1)")
        self.momentum = momentum
        self._velocity = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        for p, v in zip(self.params, self._velocity):
            if self.momentum:
                v *= self.momentum
                v += p.grad
                p.data -= self.lr * v
            else:
                p.data -= self.lr * p.grad


class Adam(Optimizer):
    """Adam: шаг по сглаженному градиенту m, делённому на корень из сглаженного квадрата градиента v."""

    def __init__(self, params: Iterable[Parameter], lr: float = 1e-3, betas: tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8) -> None:
        super().__init__(params, lr)
        if not all(0 <= b < 1 for b in betas):
            raise ValueError("betas должны лежать в [0, 1)")
        if eps < 0:
            raise ValueError("eps должен быть неотрицательным")
        self.betas = betas
        self.eps = eps
        self._t = 0
        self._m = [np.zeros_like(p.data) for p in self.params]
        self._v = [np.zeros_like(p.data) for p in self.params]

    def step(self) -> None:
        b1, b2 = self.betas
        self._t += 1
        # Поправка на смещение: в начале m и v занижены, так как стартуют с нуля
        c1, c2 = 1 - b1**self._t, 1 - b2**self._t
        for p, m, v in zip(self.params, self._m, self._v):
            m *= b1
            m += (1 - b1) * p.grad
            v *= b2
            v += (1 - b2) * p.grad**2
            p.data -= self.lr * (m / c1) / (np.sqrt(v / c2) + self.eps)
