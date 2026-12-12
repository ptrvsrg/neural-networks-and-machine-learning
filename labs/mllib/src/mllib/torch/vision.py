"""Композиция остаточной ветви и прямого пути."""

from torch import Tensor, nn


class ResidualBlock(nn.Module):
    """Складывает выходы двух ветвей и применяет заданную активацию."""

    def __init__(self, branch: nn.Module, *, shortcut: nn.Module | None = None,
                 activation: nn.Module | None = None):
        super().__init__()
        self.branch = branch
        self.shortcut = shortcut if shortcut is not None else nn.Identity()
        self.activation = activation if activation is not None else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.branch(x) + self.shortcut(x))
