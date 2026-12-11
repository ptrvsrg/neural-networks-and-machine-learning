"""Расстояния, голосование kNN и поиск выбросов по графу соседей."""

from __future__ import annotations

import numpy as np

METRICS = ("euclidean", "sqeuclidean", "manhattan", "weighted", "chebyshev")


def feature_weights(reference: np.ndarray) -> np.ndarray:
    """Дисперсии признаков эталонов, нормированные на среднюю дисперсию."""
    reference = np.asarray(reference, dtype=float)
    if reference.ndim != 2 or not reference.size:
        raise ValueError("эталоны должны образовывать непустую матрицу признаков")
    var = np.var(reference, axis=0)
    mean = var.mean()
    if not np.isfinite(mean) or mean == 0:
        raise ValueError("у эталонов нет варьирующихся признаков")
    return var / mean


def pairwise_distances(A: np.ndarray, B: np.ndarray, metric: str = "euclidean",
                       weights: np.ndarray | None = None, *, block: int = 128) -> np.ndarray:
    """Возвращает D[i, j] = ρ(A[i], B[j]); промежуточный массив строится блоками строк A."""
    A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[1] or not A.shape[1]:
        raise ValueError("A и B должны быть матрицами с одинаковым ненулевым числом признаков")
    if metric not in METRICS or block < 1:
        raise ValueError("нужны известная мера близости и положительный размер блока")
    if metric == "weighted":
        weights = np.asarray(weights, dtype=float)
        if weights.shape != (A.shape[1],) or not np.all(np.isfinite(weights) & (weights >= 0)):
            raise ValueError("для взвешенной меры нужен неотрицательный конечный вес каждого признака")

    D = np.empty((len(A), len(B)))
    for start in range(0, len(A), block):
        diff = A[start:start + block, None, :] - B[None, :, :]
        if metric == "manhattan":
            d = np.abs(diff).sum(axis=2)
        elif metric == "chebyshev":
            d = np.abs(diff).max(axis=2)
        else:
            np.square(diff, out=diff)
            if metric == "weighted":
                diff *= weights
            d = diff.sum(axis=2)
            if metric != "sqeuclidean":
                np.sqrt(d, out=d)
        D[start:start + block] = d
    return D


def sort_neighbors(D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Упорядочивает соседей по расстоянию; при равенстве первым идёт меньший индекс."""
    order = np.argsort(D, axis=1, kind="stable")
    return order, np.take_along_axis(D, order, axis=1)


def vote(order: np.ndarray, distances: np.ndarray, y_train: np.ndarray, k: int, *,
         weighted: bool = False) -> np.ndarray:
    """Голосование по k ближайшим соседям с весом 1 или 1/(d + 1e-12); ничья в пользу меньшей метки."""
    order, distances = np.asarray(order), np.asarray(distances, dtype=float)
    if order.ndim != 2 or distances.shape != order.shape:
        raise ValueError("индексы и расстояния должны быть матрицами одинаковой формы")
    y_train = np.asarray(y_train)
    if y_train.ndim != 1 or len(y_train) != order.shape[1] or not 1 <= k <= len(y_train):
        raise ValueError("нужны метки для всех соседей и 1 <= k <= число объектов")
    labels = y_train[order[:, :k]]
    d = distances[:, :k]
    weights = 1.0 / (d + 1e-12) if weighted else np.ones_like(d)
    classes = np.unique(y_train)
    votes = np.column_stack([np.sum(weights * (labels == c), axis=1) for c in classes])
    return classes[votes.argmax(axis=1)]


def knn_predict(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 1,
                metric: str = "euclidean", weights: np.ndarray | None = None, *,
                weighted: bool = False) -> np.ndarray:
    """Классифицирует X_test по k ближайшим размеченным объектам из X_train."""
    order, distances = sort_neighbors(pairwise_distances(X_test, X_train, metric, weights))
    return vote(order, distances, y_train, k, weighted=weighted)


def self_neighbor_indices(D: np.ndarray, k: int) -> np.ndarray:
    """Первые k соседей в каждой строке квадратной матрицы; сам объект исключается."""
    D = np.asarray(D, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or not 1 <= k < len(D):
        raise ValueError("нужны квадратная матрица расстояний и 1 <= k < число объектов")
    order = np.argsort(D, axis=1, kind="stable")
    return order[order != np.arange(len(D))[:, None]].reshape(len(D), len(D) - 1)[:, :k]


def nearest_neighbor_outliers(D: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Помечает объекты, ближайший сосед которых имеет другую метку."""
    y = np.asarray(y)
    neighbors = self_neighbor_indices(D, 1)
    if y.shape != (len(neighbors),):
        raise ValueError("нужна одна метка на каждый объект")
    return y[neighbors[:, 0]] != y


def knn_degrees(D: np.ndarray, k: int, *, directed: bool = True) -> np.ndarray:
    """Степени kNN-графа: число входящих дуг или число смежных вершин."""
    neighbors = self_neighbor_indices(D, k)
    n = len(neighbors)
    if directed:
        return np.bincount(neighbors.ravel(), minlength=n)
    edges = np.zeros((n, n), dtype=bool)
    edges[np.arange(n)[:, None], neighbors] = True
    return (edges | edges.T).sum(axis=1)


def odin_outliers(D: np.ndarray, k: int, threshold: int, *, directed: bool = True) -> np.ndarray:
    """Помечает объекты со степенью вершины строго ниже порога."""
    return knn_degrees(D, k, directed=directed) < threshold
