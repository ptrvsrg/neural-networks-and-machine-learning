import numpy as np
import pytest

from mllib.models import Perceptron, PerceptronEnsemble


def test_binary_perceptron_converges_on_and_gate():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([-1, -1, -1, 1])
    model = Perceptron().fit(X, y)
    assert model.converged_ and model.n_updates_ > 0
    np.testing.assert_array_equal(model.predict(X), y)


def test_zero_score_is_negative_and_epoch_limit_applies():
    X = np.zeros((2, 1))
    assert Perceptron().fit(X, [-1, -1]).predict(X).tolist() == [-1, -1]
    model = Perceptron(max_epochs=3).fit(X, [1, -1])
    assert not model.converged_ and model.n_iter_ == 3 and model.n_updates_ == 6


def test_ensemble_normalizes_without_the_bias_and_preserves_labels():
    X = np.eye(3)
    y = np.array([10, 5, 99])
    model = PerceptronEnsemble().fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    np.testing.assert_array_equal(model.binary_outputs(X) == 1, y[:, None] == model.classes_)
    weights = model.weights_
    scores = (X @ weights[:, 1:].T + weights[:, 0]) / np.linalg.norm(weights[:, 1:], axis=1)
    np.testing.assert_allclose(model.decision_function(X), scores)
    with pytest.raises(RuntimeError, match="fit"):
        PerceptronEnsemble().predict(X)
