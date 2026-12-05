"""Метрики качества: регрессия и классификация."""

from __future__ import annotations

import numpy as np


class Metric:
    """Метрика вызывается как metric(y_true, y_pred) и возвращает число."""

    name = ""

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        # Столбец (n, 1) и вектор (n,) считаются одинаково
        t = np.asarray(y_true, dtype=np.float64).reshape(-1)
        p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        if t.shape != p.shape:
            raise ValueError(f"разные размеры: {t.shape} и {p.shape}")
        return float(self.compute(t, p))

    def compute(self, t: np.ndarray, p: np.ndarray) -> float:
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


class MSE(Metric):
    """Среднеквадратичная ошибка."""

    name = "MSE"

    def compute(self, t: np.ndarray, p: np.ndarray) -> float:
        return float(np.mean((t - p) ** 2))


class RMSE(Metric):
    """Корень из MSE, равен E_RMS = sqrt(2E(w)/N) — в единицах y."""

    name = "RMSE"

    def compute(self, t: np.ndarray, p: np.ndarray) -> float:
        return float(np.sqrt(np.mean((t - p) ** 2)))


class MAE(Metric):
    """Средняя абсолютная ошибка."""

    name = "MAE"

    def compute(self, t: np.ndarray, p: np.ndarray) -> float:
        return float(np.mean(np.abs(t - p)))


class R2Score(Metric):
    """Коэффициент детерминации 1 − SS_res / SS_tot."""

    name = "R²"

    def compute(self, t: np.ndarray, p: np.ndarray) -> float:
        return float(1.0 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))


class Accuracy(Metric):
    """Доля совпавших меток классов."""

    name = "accuracy"

    def compute(self, t: np.ndarray, p: np.ndarray) -> float:
        return float(np.mean(t == p))
