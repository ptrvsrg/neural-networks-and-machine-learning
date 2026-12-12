"""Модели и функции на PyTorch (опциональная зависимость ``mllib[torch]``)."""

from .autoencoders import Autoencoder, VariationalAutoencoder
from .images import add_noise
from .training import classification_accuracy, tensor_batches, train_epoch
from .vision import ResidualBlock

__all__ = [
    "Autoencoder", "VariationalAutoencoder", "ResidualBlock",
    "add_noise", "classification_accuracy", "tensor_batches", "train_epoch",
]
