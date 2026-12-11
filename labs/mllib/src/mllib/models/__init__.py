"""Готовые модели с интерфейсом fit/predict."""

from .cnn import CNNClassifier
from .mlp import MLPRegressor
from .perceptron import Perceptron, PerceptronEnsemble
from .polynomial import PolynomialRegressor

__all__ = ["CNNClassifier", "MLPRegressor", "Perceptron", "PerceptronEnsemble", "PolynomialRegressor"]
