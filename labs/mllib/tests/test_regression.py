import numpy as np
import pytest

from mllib.data import KFold
from mllib.model_selection import cross_val_rmse
from mllib.models.polynomial import PolynomialRegressor, normal_system, polynomial_design


@pytest.mark.parametrize("scaling", ["none", "standard", "minmax"])
def test_recovers_polynomial(scaling):
    x = np.linspace(-2, 3, 31)
    y = 5 * x ** 3 + x ** 2 + 5
    model = PolynomialRegressor(3, scaling=scaling).fit(x[:, None], y)
    np.testing.assert_allclose(model.predict(x), y, atol=1e-10)
    assert model.score(x, y) == pytest.approx(1.0)


def test_l2_leaves_intercept_unpenalized():
    x = np.array([-1, 0, 1])
    y = 2 + 3 * x
    P = polynomial_design(x, 1)
    A, b = normal_system(P, y, alpha=4)
    np.testing.assert_allclose(A, [[3, 0], [0, 6]])
    np.testing.assert_allclose(b, [6, 6])
    model = PolynomialRegressor(1, alpha=4, scaling="none").fit(x, y)
    np.testing.assert_allclose(model.coef_, [2, 1])


def test_constant_feature_and_invalid_degree():
    x, y = np.ones(3), np.array([1.0, 2.0, 3.0])
    model = PolynomialRegressor(3).fit(x, y)
    np.testing.assert_allclose(model.predict(x), [2, 2, 2])
    with pytest.raises(ValueError, match="degree"):
        PolynomialRegressor(-1).fit(x, y)


def test_cross_val_rmse_weights_every_held_out_object_equally():
    x = np.arange(3)
    y = np.array([[1.0], [2.0], [10.0]])
    folds = KFold(2, shuffle=False).split(len(x))
    score = cross_val_rmse(lambda: PolynomialRegressor(0), x, y, folds)
    assert score == pytest.approx(np.sqrt((9 ** 2 + 8 ** 2 + 8.5 ** 2) / 3))
