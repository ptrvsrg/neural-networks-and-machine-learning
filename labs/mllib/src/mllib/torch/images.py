"""Искажения изображений, работающие на том же устройстве, что и тензор."""

import torch
from torch import Generator, Tensor


def add_noise(
    x: Tensor, kind: str, *, sigma: float = 0.3, spot_size: int = 10, generator: Generator | None = None,
) -> Tensor:
    """Пакет (N,C,H,W) в [0,1]; sigma задаёт СКО аддитивного шума до обрезки.

    ``spot`` заменяет квадрат случайным уровнем яркости независимо для каждого изображения.
    """
    if x.ndim != 4 or not x.is_floating_point():
        raise ValueError("нужен вещественный тензор (N,C,H,W)")
    kwargs = {"dtype": x.dtype, "device": x.device, "generator": generator}
    if kind == "clean":
        return x
    if kind in ("gaussian", "uniform"):
        if sigma < 0:
            raise ValueError("sigma не может быть отрицательным")
        if kind == "gaussian":
            noise = torch.randn(x.shape, **kwargs)
        else:
            noise = (2 * torch.rand(x.shape, **kwargs) - 1) * 3 ** 0.5
        return (x + sigma * noise).clamp(0, 1)
    if kind == "spot":
        n, _, h, w = x.shape
        if not 1 <= spot_size <= min(h, w):
            raise ValueError("пятно не помещается на изображении")
        top = torch.randint(h - spot_size + 1, (n, 1, 1, 1), device=x.device, generator=generator)
        left = torch.randint(w - spot_size + 1, (n, 1, 1, 1), device=x.device, generator=generator)
        y = torch.arange(h, device=x.device).view(1, 1, h, 1) - top
        z = torch.arange(w, device=x.device).view(1, 1, 1, w) - left
        mask = (0 <= y) & (y < spot_size) & (0 <= z) & (z < spot_size)
        return torch.where(mask, torch.rand((n, 1, 1, 1), **kwargs), x)
    raise ValueError(f"неизвестный шум: {kind}")
