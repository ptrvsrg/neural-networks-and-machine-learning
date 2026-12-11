"""Чтение массивов uint8 в формате IDX."""

from __future__ import annotations

import gzip
import math
import struct
from pathlib import Path

import numpy as np


def read_idx(path: str | Path) -> np.ndarray:
    """Читает массив uint8 из файла IDX, в том числе сжатого gzip."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        magic = f.read(4)
        if len(magic) != 4 or magic[:3] != b"\x00\x00\x08" or magic[3] == 0:
            raise ValueError(f"неверный заголовок uint8 IDX: {path}")
        dims = f.read(4 * magic[3])
        if len(dims) != 4 * magic[3]:
            raise ValueError(f"неполный заголовок IDX: {path}")
        shape = struct.unpack(f">{magic[3]}I", dims)
        data = f.read()
    if len(data) != math.prod(shape):
        raise ValueError(f"размер данных IDX не совпадает с заголовком: {path}")
    return np.frombuffer(data, dtype=np.uint8).reshape(shape)
