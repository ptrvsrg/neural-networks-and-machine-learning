"""Слои и функции потерь с явными forward и backward."""

from typing import TYPE_CHECKING

from .activation import Identity, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh
from .gradcheck import gradcheck
from .loss import CrossEntropyLoss, Loss, MSELoss
from .module import Linear, Module, Parameter, Sequential
from .spatial import Conv2d, Flatten, MaxPool2d
from .training import train_epoch

if TYPE_CHECKING:
    from ..models import MLPRegressor as MLPRegressor

__all__ = [
    "Conv2d", "CrossEntropyLoss", "Flatten", "Identity", "LeakyReLU", "Linear", "Loss", "MLPRegressor", "MSELoss",
    "MaxPool2d", "Module", "Parameter", "ReLU", "Sequential", "Sigmoid", "Softmax", "Tanh", "gradcheck", "train_epoch",
]


def __getattr__(name: str) -> object:
    # Старый импорт работает, но слои не зависят от моделей при загрузке пакета.
    if name == "MLPRegressor":
        from ..models import MLPRegressor

        return MLPRegressor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
