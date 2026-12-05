"""Свёрточный слой, max-пулинг и выпрямление карт признаков; тензоры в формате (N, C, H, W)."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..nn.module import Module, Parameter


def _windows(x: np.ndarray, k: int, s: int) -> np.ndarray:
    """Окна k × k с шагом s без копирования: форма (N, C, H_out, W_out, k, k)."""
    if x.shape[2] < k or x.shape[3] < k:
        raise ValueError(f"карта признаков {x.shape[2]}×{x.shape[3]} меньше окна {k}×{k}")
    return sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::s, ::s]


def _check_4d(x: np.ndarray, channels: int | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 4:
        raise ValueError(f"ожидался тензор (N, C, H, W), получена форма {x.shape}")
    if channels is not None and x.shape[1] != channels:
        raise ValueError(f"ожидалось каналов: {channels}, получено: {x.shape[1]}")
    return x


class Conv2d(Module):
    """a_kl = Σ x_{k+i, l+j} w_ij + w0 по всем входным каналам — один выходной канал на фильтр (лекция 12)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0,
                 rng: np.random.Generator | None = None) -> None:
        rng = rng if rng is not None else np.random.default_rng()
        bound = 1.0 / np.sqrt(in_channels * kernel_size * kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = Parameter(rng.uniform(-bound, bound, (out_channels, in_channels, kernel_size, kernel_size)))
        self.bias = Parameter(rng.uniform(-bound, bound, out_channels))
        self._cols: np.ndarray | None = None
        self._x_shape: tuple[int, ...] = ()

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _check_4d(x, self.in_channels)
        p, k = self.padding, self.kernel_size
        xp = np.pad(x, ((0, 0), (0, 0), (p, p), (p, p)))
        win = _windows(xp, k, self.stride)
        n, c, ho, wo = win.shape[:4]
        # Столбец на каждое положение окна: (C·k·k, N·H_out·W_out), свёртка — одно матричное умножение
        self._cols = win.transpose(1, 4, 5, 0, 2, 3).reshape(c * k * k, n * ho * wo)
        self._x_shape = xp.shape
        out = self.weight.data.reshape(self.out_channels, -1) @ self._cols + self.bias.data[:, None]
        return out.reshape(self.out_channels, n, ho, wo).transpose(1, 0, 2, 3)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._cols is None:
            raise RuntimeError("backward вызван до forward")
        n, f, ho, wo = grad_output.shape
        c, k, s, p = self.in_channels, self.kernel_size, self.stride, self.padding
        g = grad_output.transpose(1, 0, 2, 3).reshape(f, -1)
        self.weight.grad += (g @ self._cols.T).reshape(self.weight.shape)
        self.bias.grad += g.sum(axis=1)
        # Градиент по столбцам раскладывается обратно по окнам; перекрытия окон суммируются
        dcols = (self.weight.data.reshape(f, -1).T @ g).reshape(c, k, k, n, ho, wo)
        dxp = np.zeros((c, n) + self._x_shape[2:])
        for i in range(k):
            for j in range(k):
                dxp[:, :, i:i + s * ho:s, j:j + s * wo:s] += dcols[:, i, j]
        h, w = self._x_shape[2] - 2 * p, self._x_shape[3] - 2 * p
        return dxp[:, :, p:p + h, p:p + w].transpose(1, 0, 2, 3)

    def extra_repr(self) -> str:
        return (f"{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, stride={self.stride}, "
                f"padding={self.padding}")


class MaxPool2d(Module):
    """Max-пулинг: максимум в каждом окне kernel_size × kernel_size с шагом stride (лекция 12)."""

    def __init__(self, kernel_size: int, stride: int | None = None) -> None:
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self._argmax: np.ndarray | None = None
        self._x_shape: tuple[int, ...] = ()

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _check_4d(x)
        k = self.kernel_size
        win = _windows(x, k, self.stride)
        flat = win.reshape(win.shape[:4] + (k * k,))
        # argmax берёт первый из равных максимумов, как PyTorch
        self._argmax = flat.argmax(axis=-1)
        self._x_shape = x.shape
        return np.take_along_axis(flat, self._argmax[..., None], axis=-1)[..., 0]

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._argmax is None:
            raise RuntimeError("backward вызван до forward")
        k, s = self.kernel_size, self.stride
        ho, wo = grad_output.shape[2:]
        dx = np.zeros(self._x_shape)
        # Градиент идёт в позицию максимума; перекрывающиеся окна (stride < kernel_size) суммируют вклады
        for i in range(k):
            for j in range(k):
                dx[:, :, i:i + s * ho:s, j:j + s * wo:s] += grad_output * (self._argmax == i * k + j)
        return dx

    def extra_repr(self) -> str:
        return f"kernel_size={self.kernel_size}, stride={self.stride}"


class Flatten(Module):
    """(N, C, H, W) → (N, C·H·W): переход от карт признаков к линейному слою."""

    def __init__(self) -> None:
        self._x_shape: tuple[int, ...] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        if self._x_shape is None:
            raise RuntimeError("backward вызван до forward")
        return grad_output.reshape(self._x_shape)
