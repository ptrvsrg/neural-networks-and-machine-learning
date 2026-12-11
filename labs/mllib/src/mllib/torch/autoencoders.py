"""Полносвязный AE и VAE для изображений с яркостью в [0, 1]."""

from math import prod

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _mlp(inputs: int, hidden: tuple[int, ...], outputs: int) -> nn.Sequential:
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class _ImageAutoencoder(nn.Module):
    def __init__(self, image_shape, latent_dim, hidden, decoder_hidden):
        super().__init__()
        decoder_hidden = hidden[::-1] if decoder_hidden is None else decoder_hidden
        if latent_dim < 1 or any(n < 1 for n in (*image_shape, *hidden, *decoder_hidden)) or not image_shape:
            raise ValueError("размерности должны быть положительными")
        self.image_shape = tuple(image_shape)
        self.latent_dim = latent_dim
        self.n_pixels = prod(self.image_shape)
        self.decoder = _mlp(latent_dim, decoder_hidden, self.n_pixels)

    def _decode_logits(self, z: Tensor) -> Tensor:
        return self.decoder(z).unflatten(-1, self.image_shape)

    def decode(self, z: Tensor) -> Tensor:
        return self._decode_logits(z).sigmoid()


class Autoencoder(_ImageAutoencoder):
    """Детерминированный кодер; отдельные конфигурации ширин кодера и декодера."""

    def __init__(self, image_shape=(1, 28, 28), *, latent_dim=16, hidden=(256, 128), decoder_hidden=None):
        super().__init__(image_shape, latent_dim, hidden, decoder_hidden)
        self.encoder = _mlp(self.n_pixels, hidden, latent_dim)

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x.flatten(1))

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))

    def loss(self, x: Tensor, target: Tensor) -> Tensor:
        return F.binary_cross_entropy_with_logits(self._decode_logits(self.encode(x)), target)


class VariationalAutoencoder(_ImageAutoencoder):
    """Диагональный q(z|x) и нормальный prior; при eval() код — среднее q."""

    def __init__(self, image_shape=(1, 28, 28), *, latent_dim=16, hidden=(256, 128), decoder_hidden=None):
        super().__init__(image_shape, latent_dim, hidden, decoder_hidden)
        self.encoder = _mlp(self.n_pixels, hidden, 2 * latent_dim)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        mu, log_var = self.encoder(x.flatten(1)).chunk(2, dim=-1)
        return mu, log_var.clamp(-16, 12)

    @staticmethod
    def reparameterize(mu: Tensor, log_var: Tensor) -> Tensor:
        return mu + torch.randn_like(mu) * (0.5 * log_var).exp()

    def forward(self, x: Tensor) -> Tensor:
        mu, log_var = self.encode(x)
        return self.decode(self.reparameterize(mu, log_var) if self.training else mu)

    def loss(self, x: Tensor, target: Tensor, *, beta: float = 1.0) -> Tensor:
        mu, log_var = self.encode(x)
        logits = self._decode_logits(self.reparameterize(mu, log_var))
        reconstruction = F.binary_cross_entropy_with_logits(logits, target)
        mu, log_var = mu.float(), log_var.float()
        kl = 0.5 * (mu.square() + log_var.exp() - log_var - 1).sum(dim=1).mean()
        return reconstruction + beta * kl / self.n_pixels
