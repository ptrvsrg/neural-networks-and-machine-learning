"""Тесты опционального backend; NumPy-сборка не требует PyTorch."""

import pytest

pytest.importorskip("torch")

import torch
from torch import nn

from mllib.torch import (
    Autoencoder,
    BottleneckBlock,
    ConvClassifier,
    PlainConvBlock,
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


@pytest.mark.parametrize("kind", [ResidualBlock, BottleneckBlock])
def test_shortcut_and_projection(kind):
    block = kind(8, 8, batch_norm=False)
    x = torch.randn(3, 8, 6, 5, requires_grad=True)
    with torch.no_grad():
        for p in block.branch.parameters():
            p.zero_()
    torch.testing.assert_close(block(x), x.relu())
    block(x).sum().backward()
    torch.testing.assert_close(x.grad, (x > 0).float())
    assert kind(8, 16)(x).shape == (3, 16, 6, 5)


def test_block_convolutions():
    assert len([m for m in PlainConvBlock(1, 4, convolutions=1).modules() if isinstance(m, nn.Conv2d)]) == 1
    convs = [m for m in BottleneckBlock(16, 16).branch.modules() if isinstance(m, nn.Conv2d)]
    assert [(m.kernel_size[0], m.out_channels) for m in convs] == [(1, 4), (3, 4), (1, 16)]


@pytest.mark.parametrize("kind,n_convs", [("plain", 2), ("residual", 2), ("bottleneck", 3)])
def test_conv_classifier_train(kind, n_convs):
    x = torch.randn(5, 3, 16, 16)
    y = torch.arange(5)
    model = ConvClassifier(block=kind, stage_blocks=(1, 2), widths=(8, 16),
                           stem=(5, 2, 2), pool=(3, 2, 1), head=(12,), dropout=0.2)
    assert model.depth == 3 * n_convs + 3
    assert model(x).shape == (5, 10)
    opt = torch.optim.Adam(model.parameters())
    loss = train_epoch(model, tensor_batches(x, y, batch_size=4), opt,
                       lambda net, v, t: nn.functional.cross_entropy(net(v), t))
    assert 0 < loss < 10
    accuracy = classification_accuracy(model, x, y, batch_size=3)
    assert 0 <= accuracy <= 1
    model.eval()
    torch.testing.assert_close(model(x), model(x))
    assert any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    assert not any(isinstance(m, nn.BatchNorm2d) for m in ConvClassifier(batch_norm=False).modules())


@pytest.mark.parametrize("kind", [Autoencoder, VariationalAutoencoder])
def test_autoencoders(kind):
    x = torch.rand(7, 1, 8, 9)
    model = kind((1, 8, 9), latent_dim=3, hidden=(10, 5), decoder_hidden=(6,))
    loss = model.loss(x, x)
    assert torch.isfinite(loss) and loss.ndim == 0
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    y = model.eval()(x)
    torch.testing.assert_close(y, model(x))
    assert y.shape == x.shape and torch.all((y >= 0) & (y <= 1))
    assert model.decode(torch.randn(4, 3)).shape == (4, 1, 8, 9)
    code = model.encode(x)
    if isinstance(model, VariationalAutoencoder):
        mu, log_var = code
        assert mu.shape == log_var.shape == (7, 3)
        torch.testing.assert_close(y, model.decode(mu))
        assert not torch.equal(model.reparameterize(mu, log_var), model.reparameterize(mu, log_var))
    else:
        assert code.shape == (7, 3)


@pytest.mark.parametrize("kind", ["clean", "uniform", "gaussian", "spot"])
def test_noise(kind):
    x = torch.zeros(5, 2, 12, 13)
    a = add_noise(x, kind, spot_size=5, generator=torch.Generator().manual_seed(5))
    b = add_noise(x, kind, spot_size=5, generator=torch.Generator().manual_seed(5))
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
