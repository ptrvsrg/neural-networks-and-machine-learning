"""Оптимизаторы."""

from __future__ import annotations

from collections.abc import Iterable

from .nn.module import Parameter


class Optimizer:
    """Обновляет параметры по накопленным в них градиентам."""

    def __init__(self, params: Iterable[Parameter]) -> None:
        self.params = list(params)

    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        for p in self.params:
            p.grad.fill(0.0)


class SGD(Optimizer):
    """Градиентный спуск: w ← w − η ∇E(w), формула (11)."""

    def __init__(self, params: Iterable[Parameter], lr: float) -> None:
        super().__init__(params)
        self.lr = lr

    def step(self) -> None:
        for p in self.params:
            p.data -= self.lr * p.grad
