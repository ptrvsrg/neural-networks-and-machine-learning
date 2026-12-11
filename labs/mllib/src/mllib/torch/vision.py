"""Свёрточные блоки для классификатора на PyTorch."""

from torch import Tensor, nn


def _conv(in_channels, out_channels, kernel, stride, padding, batch_norm):
    layers = [nn.Conv2d(in_channels, out_channels, kernel, stride, padding, bias=not batch_norm)]
    if batch_norm:
        layers.append(nn.BatchNorm2d(out_channels))
    return layers


class PlainConvBlock(nn.Sequential):
    """Одна или две свёртки 3×3; пулинг выполняется между группами блоков."""

    def __init__(self, in_channels: int, channels: int, *, convolutions: int = 2, batch_norm: bool = True):
        if convolutions not in (1, 2):
            raise ValueError("ожидается одна или две свёртки")
        layers = []
        for _ in range(convolutions):
            layers.extend([*_conv(in_channels, channels, 3, 1, 1, batch_norm), nn.ReLU(inplace=True)])
            in_channels = channels
        super().__init__(*layers)


class ResidualBlock(nn.Module):
    """Блок ResNet: ReLU(F(x) + S(x)), где F — две свёртки, S — прямой путь."""

    def __init__(self, in_channels: int, channels: int, *, batch_norm: bool = True):
        super().__init__()
        self.branch = nn.Sequential(
            *_conv(in_channels, channels, 3, 1, 1, batch_norm), nn.ReLU(inplace=True),
            *_conv(channels, channels, 3, 1, 1, batch_norm),
        )
        self.shortcut = (nn.Identity() if in_channels == channels else
                         nn.Sequential(*_conv(in_channels, channels, 1, 1, 0, batch_norm)))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.activation(self.branch(x) + self.shortcut(x))


class BottleneckBlock(ResidualBlock):
    """Остаточный блок 1×1 → 3×3 → 1×1 с узким средним представлением."""

    def __init__(self, in_channels: int, channels: int, *, batch_norm: bool = True):
        nn.Module.__init__(self)
        width = max(channels // 4, 1)
        self.branch = nn.Sequential(
            *_conv(in_channels, width, 1, 1, 0, batch_norm), nn.ReLU(inplace=True),
            *_conv(width, width, 3, 1, 1, batch_norm), nn.ReLU(inplace=True),
            *_conv(width, channels, 1, 1, 0, batch_norm),
        )
        self.shortcut = (nn.Identity() if in_channels == channels else
                         nn.Sequential(*_conv(in_channels, channels, 1, 1, 0, batch_norm)))
        self.activation = nn.ReLU(inplace=True)


class ConvClassifier(nn.Module):
    """Группы блоков, MaxPool после каждой группы и MLP после глобального среднего.

    ``stem`` и ``pool`` задают (kernel, stride, padding). ``depth`` считает
    свёртки и Linear на основном пути, не считая проекции в shortcut.
    На выходе — логиты, без softmax.
    """

    def __init__(
        self, *, in_channels: int = 3, num_classes: int = 10, block: str = "residual",
        stage_blocks: tuple[int, ...] = (2, 2, 2), widths: tuple[int, ...] = (16, 32, 64),
        stem: tuple[int, int, int] = (3, 1, 1), pool: tuple[int, int, int] = (2, 2, 0),
        head: tuple[int, ...] = (), batch_norm: bool = True, dropout: float = 0.0,
    ):
        super().__init__()
        if not widths or len(widths) != len(stage_blocks) or min(*widths, *stage_blocks) < 1:
            raise ValueError("widths и stage_blocks должны быть непустыми и положительными, одинаковой длины")
        blocks = {"plain": (PlainConvBlock, 2), "residual": (ResidualBlock, 2), "bottleneck": (BottleneckBlock, 3)}
        if block not in blocks:
            raise ValueError(f"неизвестный блок: {block}")
        if any(width < 1 for width in head):
            raise ValueError("ширины слоёв head должны быть положительными")
        block_cls, n_convs = blocks[block]
        self.stem = nn.Sequential(*_conv(in_channels, widths[0], *stem, batch_norm), nn.ReLU(inplace=True))
        channels = widths[0]
        stages = []
        for out, count in zip(widths, stage_blocks):
            stages.append(nn.Sequential(
                block_cls(channels, out, batch_norm=batch_norm),
                *(block_cls(out, out, batch_norm=batch_norm) for _ in range(count - 1)),
                nn.MaxPool2d(*pool),
            ))
            channels = out
        self.stages = nn.Sequential(*stages)
        layers = [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout)]
        for width in head:
            layers.extend((nn.Linear(channels, width), nn.ReLU(inplace=True), nn.Dropout(dropout)))
            channels = width
        self.head = nn.Sequential(*layers, nn.Linear(channels, num_classes))
        self.depth = 1 + n_convs * sum(stage_blocks) + len(head) + 1

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.stages(self.stem(x)))
