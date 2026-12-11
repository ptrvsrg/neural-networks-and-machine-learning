import numpy as np
import pytest

from mllib.neighbors import (
    feature_weights,
    knn_degrees,
    knn_predict,
    nearest_neighbor_outliers,
    odin_outliers,
    pairwise_distances,
    self_neighbor_indices,
    sort_neighbors,
)


@pytest.mark.parametrize(("metric", "weights", "expected"), [
    ("euclidean", None, [5, 4]),
    ("sqeuclidean", None, [25, 16]),
    ("manhattan", None, [7, 4]),
    ("chebyshev", None, [4, 4]),
    ("weighted", [4, 1], [np.sqrt(52), 4]),
])
def test_pairwise_distances(metric, weights, expected):
    A = np.array([[0, 0], [3, 0]])
    B = np.array([[3, 4], [0, 4]])
    np.testing.assert_allclose(pairwise_distances(A, B, metric, weights, block=1), [expected, expected[::-1]])


def test_feature_weights_and_invalid_weighted_distance():
    X = np.array([[0, 0], [4, 0]])
    np.testing.assert_allclose(feature_weights(X), [2, 0])
    with pytest.raises(ValueError, match="вес"):
        pairwise_distances(X, X, metric="weighted")


def test_knn_weighting_and_noncontiguous_labels():
    X = np.array([[0], [1], [10]])
    y = np.array([8, 8, 3])
    test = np.array([[10]])
    np.testing.assert_array_equal(knn_predict(X, y, test, k=3), [8])
    np.testing.assert_array_equal(knn_predict(X, y, test, k=3, weighted=True), [3])
    with pytest.raises(ValueError, match="k"):
        knn_predict(X, y, test, k=4)


def test_stable_neighbors_and_class_tie():
    X = np.array([[0], [2]])
    test = np.array([[1]])
    order, distances = sort_neighbors(pairwise_distances(test, X))
    np.testing.assert_array_equal(order, [[0, 1]])
    np.testing.assert_array_equal(distances, [[1, 1]])
    np.testing.assert_array_equal(knn_predict(X, ["B", "A"], test, k=2), ["A"])


def test_nn_and_odin_exclude_the_object_itself():
    X = np.array([[0], [1], [3], [10]])
    D = pairwise_distances(X, X)
    np.testing.assert_array_equal(self_neighbor_indices(D, 1).ravel(), [1, 0, 1, 2])
    np.testing.assert_array_equal(nearest_neighbor_outliers(D, [0, 0, 1, 1]), [False, False, True, False])
    np.testing.assert_array_equal(knn_degrees(D, 1), [1, 2, 1, 0])
    np.testing.assert_array_equal(knn_degrees(D, 1, directed=False), [1, 2, 2, 1])
    np.testing.assert_array_equal(odin_outliers(D, 1, 1), [False, False, False, True])
    with pytest.raises(ValueError, match="k"):
        self_neighbor_indices(D, len(X))
