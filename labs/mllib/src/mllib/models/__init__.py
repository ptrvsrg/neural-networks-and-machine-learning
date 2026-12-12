"""Готовые модели с интерфейсом fit/predict."""

from .mlp import MLPRegressor
from .perceptron import Perceptron, PerceptronEnsemble
from .polynomial import PolynomialRegressor

__all__ = ["MLPRegressor", "Perceptron", "PerceptronEnsemble", "PolynomialRegressor"]
