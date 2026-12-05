"""Многослойный перцептрон для регрессии с интерфейсом по образцу sklearn.neural_network.MLPRegressor."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from ..data import DataLoader
from ..metrics import R2Score
from ..optim import SGD, Optimizer
from .activation import Activation, Identity, ReLU, Sigmoid, Tanh
from .linear import Linear
from .loss import Loss, MSELoss
from .module import Sequential

ACTIVATIONS: dict[str, type[Activation]] = {"identity": Identity, "logistic": Sigmoid, "tanh": Tanh, "relu": ReLU}


class MLPRegressor:
    """МСП: скрытые слои с активацией, линейный выход (стр. 99), обучение градиентным спуском (11)."""

    _PARAMS = ("hidden_layer_sizes", "activation", "learning_rate_init", "max_iter", "batch_size", "n_init", "tol",
               "scale_y", "random_state", "verbose", "loss_fn", "optimizer")

    def __init__(self, hidden_layer_sizes: int | tuple[int, ...] = (3,), activation: str = "tanh",
                 learning_rate_init: float = 0.1, max_iter: int = 5000, batch_size: int | None = None,
                 n_init: int = 1, tol: float = 0.0, scale_y: bool = True,
                 random_state: int | np.random.Generator | None = None, verbose: bool = False,
                 loss_fn: Loss | None = None, optimizer: Callable[..., Optimizer] = SGD) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.activation = activation
        self.learning_rate_init = learning_rate_init
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.n_init = n_init
        self.tol = tol
        self.scale_y = scale_y
        self.random_state = random_state
        self.verbose = verbose
        self.loss_fn = loss_fn
        self.optimizer = optimizer

    def fit(self, X: np.ndarray, y: np.ndarray) -> MLPRegressor:
        """Обучает перцептрон на выборке X (n, d), y (n,) или (n, k)."""
        X = _check_X(X)
        y = np.asarray(y, dtype=np.float64)
        if len(y) != len(X):
            raise ValueError(f"разное число объектов: X — {len(X)}, y — {len(y)}")
        hidden = self._check_params()
        Y = y.reshape(len(y), -1)
        self._y_1d = y.ndim == 1
        self._y_mean, self._y_std = np.zeros(Y.shape[1]), np.ones(Y.shape[1])
        if self.scale_y:
            std = Y.std(axis=0)
            self._y_mean, self._y_std = Y.mean(axis=0), np.where(std > 0, std, 1.0)
        T = (Y - self._y_mean) / self._y_std

        rng = np.random.default_rng(self.random_state)
        best: tuple[Sequential, list[float]] | None = None
        for stage in range(1, self.n_init + 1):
            network = self._build(hidden, X.shape[1], T.shape[1], rng)
            curve = self._train(network, X, T, rng)
            if self.verbose:
                print(f"этап {stage}/{self.n_init}: эпох {len(curve)}, loss = {curve[-1]:.10g}", flush=True)
            if best is None or curve[-1] < best[1][-1]:
                best = (network, curve)
        assert best is not None

        self.network_, self.loss_curve_ = best
        self.loss_ = self.loss_curve_[-1]
        self.n_iter_ = len(self.loss_curve_)
        linears = [m for m in self.network_ if isinstance(m, Linear)]
        self.coefs_ = [layer.weight.data for layer in linears]
        self.intercepts_ = [layer.bias.data for layer in linears]
        self.n_features_in_ = X.shape[1]
        self.n_outputs_ = T.shape[1]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Значения восстановленной зависимости в точках X."""
        if not hasattr(self, "network_"):
            raise RuntimeError("модель не обучена: сначала вызовите fit")
        X = _check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"ожидалось признаков: {self.n_features_in_}, получено: {X.shape[1]}")
        out = self.network_(X) * self._y_std + self._y_mean
        return out.ravel() if self._y_1d else out

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Коэффициент детерминации R² на выборке (X, y)."""
        return R2Score()(y, self.predict(X))

    def _check_params(self) -> tuple[int, ...]:
        sizes = self.hidden_layer_sizes
        hidden = (sizes,) if isinstance(sizes, int) else tuple(sizes)
        if any(not isinstance(m, (int, np.integer)) or m < 1 for m in hidden):
            raise ValueError(f"hidden_layer_sizes должны быть положительными целыми: {sizes}")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation = {self.activation!r}, допустимы: {', '.join(ACTIVATIONS)}")
        if not self.learning_rate_init > 0:
            raise ValueError("learning_rate_init должен быть положительным")
        if self.max_iter < 1 or self.n_init < 1:
            raise ValueError("max_iter и n_init должны быть не меньше 1")
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError("batch_size должен быть None или положительным целым")
        if self.tol < 0:
            raise ValueError("tol должен быть неотрицательным")
        if self.loss_fn is not None and not isinstance(self.loss_fn, Loss):
            raise TypeError(f"loss_fn должен быть экземпляром Loss, получено {self.loss_fn!r}")
        if not callable(self.optimizer):
            raise TypeError(f"optimizer должен строить оптимизатор как optimizer(params, lr=...), получено "
                            f"{self.optimizer!r}")
        return hidden

    def _build(self, hidden: tuple[int, ...], n_in: int, n_out: int, rng: np.random.Generator) -> Sequential:
        layers = []
        for m in hidden:
            layers += [Linear(n_in, m, rng), ACTIVATIONS[self.activation]()]
            n_in = m
        return Sequential(*layers, Linear(n_in, n_out, rng))

    def _train(self, network: Sequential, X: np.ndarray, T: np.ndarray, rng: np.random.Generator) -> list[float]:
        # Один этап обучения: max_iter эпох градиентного спуска, ошибка эпохи — средняя по батчам
        # Оптимизатор строится заново на каждом этапе: у сети этапа свои параметры
        loss_fn = self.loss_fn if self.loss_fn is not None else MSELoss()
        optimizer = self.optimizer(network.parameters(), lr=self.learning_rate_init)
        # По всей выборке — один батч без копирования, иначе перемешанные батчи DataLoader
        loader: Iterable[tuple[np.ndarray, np.ndarray]] = (
            [(X, T)] if self.batch_size is None
            else DataLoader(X, T, batch_size=self.batch_size, shuffle=True, rng=rng)
        )
        curve = []
        for _ in range(self.max_iter):
            total = 0.0
            for xb, tb in loader:
                optimizer.zero_grad()
                total += loss_fn(network(xb), tb) * len(xb)
                network.backward(loss_fn.backward())
                optimizer.step()
            curve.append(total / len(X))
            if self.tol > 0 and curve[-1] <= self.tol:
                break
        return curve

    def __repr__(self) -> str:
        params = ", ".join(f"{name}={getattr(self, name)!r}" for name in self._PARAMS)
        return f"MLPRegressor({params})"


def _check_X(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X должен быть двумерным (n, d), получена форма {X.shape}")
    return X
