"""Автоэнкодеры из переданных модулей PyTorch."""

import torch
from torch import Tensor, nn


class Autoencoder(nn.Module):
    """Связывает произвольные кодер и декодер без привязки к форме данных и потере."""

    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def encode(self, x: Tensor):
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def forward(self, x: Tensor) -> Tensor:
        return self.decode(self.encode(x))


class VariationalAutoencoder(Autoencoder):
    """Кодер возвращает (mu, log_var); при eval() декодируется mu."""

    @staticmethod
    def reparameterize(mu: Tensor, log_var: Tensor) -> Tensor:
        return mu + torch.randn_like(mu) * (0.5 * log_var).exp()

    def forward(self, x: Tensor) -> Tensor:
        mu, log_var = self.encode(x)
        return self.decode(self.reparameterize(mu, log_var) if self.training else mu)
