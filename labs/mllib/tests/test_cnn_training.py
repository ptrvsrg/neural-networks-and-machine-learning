import re

import numpy as np
from test_cnn import _bars, _small

from mllib.models import CNNClassifier
from mllib.models import cnn as classifier
from mllib.nn import Conv2d

# AC1 Инициализация смещений свёртки

def test_ac1_conv_bias_spans_symmetric_interval():
    bias = Conv2d(1, 4000, 1, rng=np.random.default_rng(1)).bias.data
    assert bias.min() < -0.9 and bias.max() > 0.9


# AC4 Обучение: перемешивание, точность по ходу эпохи, оптимизаторы, геометрия

def test_ac4_loader_shuffles_batches(monkeypatch):
    calls = []
    real = classifier.DataLoader

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(classifier, "DataLoader", spy)
    X, y = _bars(32)
    _small(max_iter=1).fit(X, y)
    assert calls and all(kw.get("shuffle") is True for kw in calls)


def test_ac4_train_accuracy_tracks_correct_predictions():
    X, y = _bars(300)
    model = CNNClassifier(blocks="a", channels=4, max_iter=5, batch_size=16, random_state=0).fit(X, y)
    assert model.train_accuracy_curve_[-1] >= 0.9
    assert model.train_accuracy_curve_[-1] > model.train_accuracy_curve_[0] - 0.05


def test_ac4_verbose_with_eval_set_prints_validation(capsys):
    X, y = _bars(32)
    Xv, yv = _bars(16, seed=3)
    capsys.readouterr()
    model = _small(max_iter=2, verbose=True).fit(X, y, eval_set=(Xv, yv))
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    printed = [float(re.search(r"validation = ([\d.]+)", line).group(1)) for line in lines]
    np.testing.assert_allclose(printed, model.validation_scores_, atol=5e-5)


def test_ac4_momentum_zero_equals_plain_sgd():
    X, y = _bars(64)
    a = _small(solver="sgd").fit(X, y)
    b = _small(solver="momentum", momentum=0.0).fit(X, y)
    assert a.loss_curve_ == b.loss_curve_


def test_ac4_adam_first_step_moves_each_weight_by_lr():
    X, y = _bars(32)
    # Шаг SGD с η = 1e-300 не меняет весов: так получаем начальные веса той же сети
    init = _small(solver="sgd", learning_rate_init=1e-300, max_iter=1, batch_size=32).fit(X, y)
    adam = _small(solver="adam", learning_rate_init=0.01, max_iter=1, batch_size=32).fit(X, y)
    delta = np.concatenate([np.abs(p.data - q.data).ravel()
                            for p, q in zip(adam.network_.parameters(), init.network_.parameters())])
    assert np.all(delta <= 0.01 + 1e-9)
    assert np.mean((delta > 0.0099) & (delta <= 0.01 + 1e-9)) >= 0.9


def test_ac4_one_by_one_feature_map_is_allowed():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 1, 3, 3))
    y = np.arange(20) % 2
    model = _small(conv_kernel_size=3, conv_padding=0, pool_kernel_size=1, max_iter=1).fit(X, y)
    assert model.network_[-1].weight.data.shape == (3, 2)


def test_accepts_column_labels_without_broadcasting_in_score():
    X, y = _bars(32)
    model = _small(max_iter=1).fit(X, y[:, None])
    assert model.score(X, y[:, None]) == model.score(X, y)
    assert model.predict(X[:0]).shape == (0,)
