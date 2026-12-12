"""Тесты опционального backend; NumPy-сборка не требует PyTorch."""

import pytest

pytest.importorskip("torch")

import torch
from torch import nn

from mllib.torch import (
    Autoencoder,
    ResidualBlock,
    VariationalAutoencoder,
    add_noise,
    classification_accuracy,
    tensor_batches,
    train_epoch,
)


@pytest.fixture(scope="module", autouse=True)
def small_thread_pool():
    before = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(before)


def test_residual_composes_given_modules():
    branch = nn.Conv2d(3, 5, 3, padding=1)
    shortcut = nn.Conv2d(3, 5, 1)
    activation = nn.Tanh()
    model = ResidualBlock(branch, shortcut=shortcut, activation=activation)
    x = torch.randn(4, 3, 6, 7, requires_grad=True)
    torch.testing.assert_close(model(x), activation(branch(x) + shortcut(x)))
    model(x).sum().backward()
    assert x.grad is not None
    assert all(p.grad is not None for p in model.parameters())
    torch.testing.assert_close(ResidualBlock(nn.Identity())(x), 2 * x)


def test_training_arbitrary_classifier_with_residual_block():
    x = torch.randn(5, 3, 8, 8)
    y = torch.arange(5)
    model = nn.Sequential(
        ResidualBlock(nn.Conv2d(3, 3, 3, padding=1)),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 5),
    )
    opt = torch.optim.Adam(model.parameters())
    loss = train_epoch(model, tensor_batches(x, y, batch_size=4), opt,
                       lambda net, v, t: nn.functional.cross_entropy(net(v), t))
    assert 0 < loss < 10
    assert 0 <= classification_accuracy(model, x, y, batch_size=3) <= 1


def test_autoencoder_accepts_convolutional_modules_and_external_loss():
    x = torch.rand(7, 2, 5, 6)
    encoder, decoder = nn.Conv2d(2, 3, 3, padding=1), nn.Conv2d(3, 2, 1)
    model = Autoencoder(encoder, decoder)
    torch.testing.assert_close(model(x), decoder(encoder(x)))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss = train_epoch(model, tensor_batches(x, x, batch_size=4), opt,
                       lambda net, v, t: nn.functional.mse_loss(net(v), t))
    assert 0 < loss < 10
    assert all(p.grad is not None for p in model.parameters())


def test_variational_autoencoder_accepts_custom_latent_shape():
    class GaussianEncoder(nn.Module):
        def forward(self, x):
            return x + 1, torch.zeros_like(x)

    x = torch.rand(5, 3, 4, 6)
    model = VariationalAutoencoder(GaussianEncoder(), nn.Identity())
    mu, log_var = model.encode(x)
    torch.testing.assert_close(model.eval()(x), mu)
    assert log_var.shape == x.shape
    model.train()
    assert model(x).shape == x.shape
    assert not torch.equal(model(x), model(x))


@pytest.mark.parametrize("kind", ["clean", "uniform", "gaussian", "spot"])
def test_noise(kind):
    x = torch.zeros(5, 2, 12, 13)
    a = add_noise(x, kind, sigma=0.3, spot_size=5, generator=torch.Generator().manual_seed(5))
    b = add_noise(x, kind, sigma=0.3, spot_size=5, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(a, b)
    assert not x.any()
    assert a.shape == x.shape and a.dtype == x.dtype and a.min() >= 0 and a.max() <= 1
    if kind == "spot":
        assert (a.count_nonzero(dim=(-2, -1)) == 25).all()
        torch.testing.assert_close(a[:, 0], a[:, 1])


def test_batches_shuffle_pairing():
    x = torch.arange(11)
    batches = list(tensor_batches(x, 2 * x, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(1)))
    assert [len(a) for a, _ in batches] == [4, 4, 3]
    assert all(torch.equal(b, 2 * a) for a, b in batches)
    assert sorted(torch.cat([a for a, _ in batches]).tolist()) == x.tolist()
    with pytest.raises(ValueError):
        list(tensor_batches(x, x[1:], batch_size=2))


@pytest.mark.parametrize("kind, parameter", [("gaussian", "sigma"), ("uniform", "sigma"), ("spot", "spot_size")])
def test_noise_requires_experiment_parameters(kind, parameter):
    with pytest.raises(ValueError, match=parameter):
        add_noise(torch.zeros(2, 1, 12, 12), kind)
