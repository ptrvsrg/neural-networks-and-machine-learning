from mllib import data, metrics, model_selection, models, neighbors, nn, optim
from mllib.nn.mlp import MLPRegressor


def test_public_api():
    for obj in (
        data.DataLoader, data.read_idx, data.sample_regression, data.raster.make_digit_sample,
        model_selection.KFold, model_selection.cross_val_rmse,
        models.PolynomialRegressor, models.PerceptronEnsemble, models.MLPRegressor,
        neighbors.knn_predict, neighbors.odin_outliers, nn.Linear, nn.Conv2d, nn.train_epoch, optim.SGD, metrics.Accuracy,
    ):
        assert callable(obj)


def test_legacy_imports_resolve_to_same_objects():
    assert data.KFold is model_selection.KFold
    assert nn.MLPRegressor is MLPRegressor is models.MLPRegressor
