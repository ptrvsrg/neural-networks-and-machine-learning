import numpy as np
import pytest

from mllib import nn, optim
from mllib.data import DataLoader


@pytest.mark.parametrize("optimizer", [optim.SGD, optim.Adam])
def test_train_epoch_accepts_custom_cnn(optimizer):
    rng = np.random.default_rng(0)
    x = rng.uniform(size=(65, 1, 8, 8))
    y = (x[:, 0, 3, 3] > 0.5).astype(int)
    x[np.arange(len(x)), 0, :, 2] += y[:, None] * 3
    model = nn.Sequential(
        nn.Conv2d(1, 3, 3, padding=1, rng=rng), nn.Tanh(),
        nn.Conv2d(3, 5, 1, rng=rng), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(80, 2, rng),
    )
    batches = DataLoader(x, y, batch_size=8, shuffle=True, rng=rng)
    opt, loss = optimizer(model.parameters(), lr=0.05), nn.CrossEntropyLoss()
    before = loss(model(x), y)
    for _ in range(6):
        nn.train_epoch(model, batches, opt, loss)
    assert loss(model(x), y) < before
    assert np.mean(model(x).argmax(axis=1) == y) >= 0.9


def test_train_epoch_weights_short_final_batch():
    model = nn.Linear(1, 1, np.random.default_rng(0))
    model.weight.data.fill(0)
    model.bias.data.fill(0)
    x, y = np.ones((3, 1)), np.array([[1.], [1.], [4.]])
    opt = optim.SGD(model.parameters(), lr=1e-300)
    assert nn.train_epoch(model, DataLoader(x, y, batch_size=2), opt, nn.MSELoss()) == 6


def test_train_epoch_rejects_empty_input():
    model = nn.Linear(1, 1)
    with pytest.raises(ValueError, match="эпоха не содержит батчей"):
        nn.train_epoch(model, [], optim.SGD(model.parameters(), lr=0.1), nn.MSELoss())
