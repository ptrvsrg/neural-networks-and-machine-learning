"""Совместимость: для новых импортов используйте mllib.models и mllib.nn."""

from ..models import CNNClassifier
from ..nn import Conv2d, Flatten, MaxPool2d

__all__ = ["CNNClassifier", "Conv2d", "Flatten", "MaxPool2d"]
