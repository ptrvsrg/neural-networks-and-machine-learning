"""Чтение и генерация выборок, обход данных мини-батчами."""

from ..model_selection import KFold  # Сохранён прежний путь импорта.
from . import raster
from ._batching import DataLoader
from ._idx import read_idx
from ._synthetic import sample_regression

__all__ = ["DataLoader", "KFold", "raster", "read_idx", "sample_regression"]
