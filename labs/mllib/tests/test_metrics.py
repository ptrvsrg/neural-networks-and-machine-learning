import math

import numpy as np
import pytest

from mllib.metrics import MAE, MSE, RMSE, Accuracy, Metric, R2Score

mse, rmse, mae, r2_score, accuracy = MSE(), RMSE(), MAE(), R2Score(), Accuracy()

Y_TRUE = np.array([1.0, 2.0, 3.0])
Y_PRED = np.array([1.0, 2.0, 4.0])
EXPECTED = {mse: 1 / 3, rmse: math.sqrt(1 / 3), mae: 1 / 3, r2_score: 0.5}
REGRESSION = [mse, rmse, mae, r2_score]
REGRESSION_IDS = ["mse", "rmse", "mae", "r2_score"]


@pytest.mark.parametrize("metric", REGRESSION, ids=REGRESSION_IDS)
def test_ac4_regression_metric_example(metric):
    value = metric(Y_TRUE, Y_PRED)
    assert isinstance(value, float)
    assert math.isclose(value, EXPECTED[metric])


@pytest.mark.parametrize("metric", REGRESSION, ids=REGRESSION_IDS)
def test_ac4_regression_metric_column_shapes(metric):
    col_true, col_pred = Y_TRUE.reshape(-1, 1), Y_PRED.reshape(-1, 1)
    assert math.isclose(metric(col_true, col_pred), EXPECTED[metric])
    assert math.isclose(metric(col_true, Y_PRED), EXPECTED[metric])
    assert math.isclose(metric(Y_TRUE, col_pred), EXPECTED[metric])


def test_ac4_accuracy_example():
    value = accuracy(np.array([0, 1, 2]), np.array([0, 1, 1]))
    assert isinstance(value, float)
    assert math.isclose(value, 2 / 3)


def test_ac4_accuracy_column_shapes():
    t, p = np.array([0, 1, 2]), np.array([0, 1, 1])
    assert math.isclose(accuracy(t.reshape(-1, 1), p.reshape(-1, 1)), 2 / 3)
    assert math.isclose(accuracy(t.reshape(-1, 1), p), 2 / 3)
    assert math.isclose(accuracy(t, p.reshape(-1, 1)), 2 / 3)


def test_ac4_random_metrics_match_formulas():
    rng = np.random.default_rng(0)
    t, p = rng.standard_normal(20), rng.standard_normal(20)
    err = t - p
    assert math.isclose(mse(t, p), float(np.mean(err**2)))
    assert math.isclose(rmse(t, p), float(np.sqrt(np.mean(err**2))))
    assert math.isclose(mae(t, p), float(np.mean(np.abs(err))))
    assert math.isclose(r2_score(t, p), float(1 - np.sum(err**2) / np.sum((t - t.mean()) ** 2)))


@pytest.mark.parametrize("cls", [MSE, RMSE, MAE, R2Score, Accuracy])
def test_ac4_metrics_are_metric_classes_with_name(cls):
    metric = cls()
    assert isinstance(metric, Metric)
    assert isinstance(metric.name, str) and metric.name


def test_accuracy_compares_class_labels_without_numeric_conversion():
    assert accuracy(["cat", "dog"], ["cat", "other"]) == 0.5
    assert accuracy([2**53, 2**53 + 1], [2**53, 2**53]) == 0.5


def test_confusion_matrix_includes_missing_classes_in_requested_order():
    from mllib.metrics import confusion_matrix

    matrix = confusion_matrix(["A", "A", "B"], ["A", "B", "A"], labels=["B", "C", "A"])
    np.testing.assert_array_equal(matrix, [[0, 0, 1], [0, 0, 0], [1, 0, 1]])
    with pytest.raises(ValueError, match="labels"):
        confusion_matrix(["A"], ["B"], labels=["A"])
