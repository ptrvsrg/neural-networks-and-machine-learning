from mllib import cnn, data, metrics, model_selection, models, neighbors, nn, optim
from mllib.cnn.classifier import CNNClassifier
from mllib.cnn.layers import Conv2d
from mllib.nn.mlp import MLPRegressor


def test_public_api():
    for obj in (
        data.DataLoader, data.read_idx, data.sample_regression, data.raster.make_digit_sample,
        model_selection.KFold, model_selection.cross_val_rmse,
        models.PolynomialRegressor, models.PerceptronEnsemble, models.MLPRegressor, models.CNNClassifier,
        neighbors.knn_predict, neighbors.odin_outliers, nn.Linear, nn.Conv2d, optim.SGD, metrics.Accuracy,
    ):
        assert callable(obj)


def test_legacy_imports_resolve_to_same_objects():
    assert data.KFold is model_selection.KFold
    assert cnn.Conv2d is Conv2d is nn.Conv2d
    assert cnn.CNNClassifier is CNNClassifier is models.CNNClassifier
    assert nn.MLPRegressor is MLPRegressor is models.MLPRegressor
