"""Свёрточная сеть для классификации изображений с интерфейсом по образцу sklearn."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from ..data import DataLoader
from ..metrics import Accuracy
from ..nn import CrossEntropyLoss, Linear, Module, ReLU, Sequential
from ..nn.activation import softmax
from ..nn.spatial import Conv2d, Flatten, MaxPool2d
from ..optim import SGD, Adam, Optimizer

# Число свёрток в блоке: а) Conv2d-ReLU-MaxPool2d, б) Conv2d-ReLU-Conv2d-ReLU-MaxPool2d
BLOCKS = {"a": 1, "b": 2}
SOLVERS = ("sgd", "momentum", "adam")


class CNNClassifier:
    """Свёрточные блоки, затем Flatten и линейный слой на классы; обучение минибатчами по CrossEntropyLoss."""

    _PARAMS = ("blocks", "channels", "conv_kernel_size", "conv_stride", "conv_padding", "pool_kernel_size",
               "pool_stride", "solver", "learning_rate_init", "momentum", "max_iter", "batch_size", "random_state",
               "verbose")

    def __init__(self, blocks: Sequence[str] = ("b",), channels: int = 10, conv_kernel_size: int = 3,
                 conv_stride: int = 1, conv_padding: int | None = None, pool_kernel_size: int = 2,
                 pool_stride: int | None = None, solver: str = "sgd", learning_rate_init: float = 0.1,
                 momentum: float = 0.9, max_iter: int = 10, batch_size: int = 32,
                 random_state: int | np.random.Generator | None = None, verbose: bool = False) -> None:
        self.blocks = blocks
        self.channels = channels
        self.conv_kernel_size = conv_kernel_size
        self.conv_stride = conv_stride
        self.conv_padding = conv_padding
        self.pool_kernel_size = pool_kernel_size
        self.pool_stride = pool_stride
        self.solver = solver
        self.learning_rate_init = learning_rate_init
        self.momentum = momentum
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: np.ndarray, y: np.ndarray,
            eval_set: tuple[np.ndarray, np.ndarray] | None = None) -> CNNClassifier:
        """Обучает сеть на изображениях X (n, C, H, W) или (n, H, W) с метками y; eval_set — для validation_scores_."""
        X, y = _check_X(X), np.asarray(y)
        if y.shape == (len(X), 1):
            y = y[:, 0]
        if y.shape != (len(X),) or not len(X):
            raise ValueError("нужна непустая выборка с одной меткой на изображение")
        if eval_set is not None:
            eval_set = (_check_X(eval_set[0]), np.asarray(eval_set[1]))
        self._check_params()
        self.classes_, t = np.unique(y, return_inverse=True)

        rng = np.random.default_rng(self.random_state)
        self.network_ = self._build(X.shape[1:], len(self.classes_), rng)
        loss_fn, optimizer = CrossEntropyLoss(), self._optimizer()
        loader = DataLoader(X, t, batch_size=self.batch_size, shuffle=True, rng=rng)
        self.loss_curve_: list[float] = []
        self.train_accuracy_curve_: list[float] = []
        self.validation_scores_: list[float] = []
        for epoch in range(1, self.max_iter + 1):
            start, total, correct = time.perf_counter(), 0.0, 0
            for xb, tb in loader:
                optimizer.zero_grad()
                logits = self.network_(xb)
                total += loss_fn(logits, tb) * len(xb)
                correct += int(np.sum(logits.argmax(axis=1) == tb))
                self.network_.backward(loss_fn.backward())
                optimizer.step()
            # Ошибка и точность эпохи — средние по батчам, посчитанные по ходу обучения
            self.loss_curve_.append(total / len(X))
            self.train_accuracy_curve_.append(correct / len(X))
            if eval_set is not None:
                self.validation_scores_.append(self.score(*eval_set))
            if self.verbose:
                val = f", validation = {self.validation_scores_[-1]:.4f}" if eval_set is not None else ""
                print(f"эпоха {epoch}/{self.max_iter}: loss = {self.loss_curve_[-1]:.4f}, "
                      f"accuracy = {self.train_accuracy_curve_[-1]:.4f}{val}, {time.perf_counter() - start:.0f} с",
                      flush=True)
        self.n_iter_ = self.max_iter
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Вероятности классов — мягкий максимум выходов сети, столбцы в порядке classes_."""
        if not hasattr(self, "network_"):
            raise RuntimeError("модель не обучена: сначала вызовите fit")
        X = _check_X(X)
        logits = [self.network_(X[i:i + self.batch_size]) for i in range(0, len(X), self.batch_size)]
        return softmax(np.concatenate(logits)) if logits else np.empty((0, len(self.classes_)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Метки классов с наибольшей вероятностью."""
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Доля верно классифицированных изображений (accuracy)."""
        return Accuracy()(y, self.predict(X))

    def _check_params(self) -> None:
        if len(self.blocks) == 0 or any(b not in BLOCKS for b in self.blocks):
            raise ValueError(f"blocks = {self.blocks!r}: нужна непустая последовательность из 'a' и 'b'")
        positive = {"channels": self.channels, "conv_kernel_size": self.conv_kernel_size,
                    "conv_stride": self.conv_stride, "pool_kernel_size": self.pool_kernel_size,
                    "pool_stride": 1 if self.pool_stride is None else self.pool_stride,
                    "max_iter": self.max_iter, "batch_size": self.batch_size}
        for name, value in positive.items():
            if value < 1:
                raise ValueError(f"{name} должен быть положительным целым")
        if self.conv_padding is not None and self.conv_padding < 0:
            raise ValueError("conv_padding должен быть None или неотрицательным")
        if self.solver not in SOLVERS:
            raise ValueError(f"solver = {self.solver!r}, допустимы: {', '.join(SOLVERS)}")
        if not self.learning_rate_init > 0:
            raise ValueError("learning_rate_init должен быть положительным")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum должен лежать в [0, 1)")

    def _build(self, shape: tuple[int, ...], n_classes: int, rng: np.random.Generator) -> Sequential:
        c, h, w = shape
        k, s = self.conv_kernel_size, self.conv_stride
        p = k // 2 if self.conv_padding is None else self.conv_padding
        pk = self.pool_kernel_size
        ps = pk if self.pool_stride is None else self.pool_stride
        layers: list[Module] = []
        for number, kind in enumerate(self.blocks, 1):
            for _ in range(BLOCKS[kind]):
                h, w = (h + 2 * p - k) // s + 1, (w + 2 * p - k) // s + 1
                if h < 1 or w < 1:
                    raise ValueError(f"блок {number}: свёртка {k}×{k} с шагом {s} не помещается в карту признаков")
                layers += [Conv2d(c, self.channels, k, stride=s, padding=p, rng=rng), ReLU()]
                c = self.channels
            if h < pk or w < pk:
                raise ValueError(f"блок {number}: карта признаков {h}×{w} меньше окна пулинга {pk}×{pk}")
            h, w = (h - pk) // ps + 1, (w - pk) // ps + 1
            layers.append(MaxPool2d(pk, ps))
        return Sequential(*layers, Flatten(), Linear(c * h * w, n_classes, rng))

    def _optimizer(self) -> Optimizer:
        params = self.network_.parameters()
        if self.solver == "adam":
            return Adam(params, lr=self.learning_rate_init)
        momentum = self.momentum if self.solver == "momentum" else 0.0
        return SGD(params, lr=self.learning_rate_init, momentum=momentum)

    def __repr__(self) -> str:
        params = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._PARAMS)
        return f"CNNClassifier({params})"


def _check_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 3:
        X = X[:, None]
    if X.ndim != 4:
        raise ValueError(f"X должен иметь форму (n, C, H, W) или (n, H, W), получена {X.shape}")
    return X
