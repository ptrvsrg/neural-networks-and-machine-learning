"""Синтетические растровые цифры и модели зашумления для работ 1 и 3."""

from __future__ import annotations

import numpy as np

_DIGIT_ART = (
    ("..####..", ".#....#.", "#......#", "#......#", "#......#", "#......#", ".#....#.", "..####.."),
    ("...##...", "..###...", ".####...", "#..##...", "...##...", "...##...", "...##...", "########"),
    (".######.", "#......#", ".......#", "......#.", "....##..", "..##....", ".#......", "########"),
    (".######.", "#......#", ".......#", "..#####.", ".......#", ".......#", "#......#", ".######."),
    ("....##..", "...#.#..", "..#..#..", ".#...#..", "#....#..", "########", ".....#..", ".....#.."),
    ("########", "#.......", "#.......", "#######.", ".......#", ".......#", "#......#", ".######."),
    (".######.", "#.......", "#.......", "#######.", "#......#", "#......#", "#......#", ".######."),
    ("########", ".......#", "......#.", ".....#..", "....#...", "...#....", "..#.....", "..#....."),
    (".######.", "#......#", "#......#", ".######.", "#......#", "#......#", "#......#", ".######."),
    (".######.", "#......#", "#......#", "#......#", ".#######", ".......#", "......#.", ".#####.."),
)

_BINARY = np.array([[[ch == "#" for ch in row] for row in digit] for digit in _DIGIT_ART], dtype=float)


def digit_prototypes(image_type: str, *, gray_max: float = 1.0) -> np.ndarray:
    """Десять эталонов (0–9) формы (10, 8, 8); серый штрих смешан со средним по окну 3 × 3."""
    if image_type == "binary":
        return _BINARY.copy()
    if image_type != "gray" or not gray_max > 0:
        raise ValueError("нужен тип 'binary' или 'gray' и положительный предел яркости")
    h, w = _BINARY.shape[1:]
    padded = np.pad(_BINARY, ((0, 0), (1, 1), (1, 1)))
    smoothed = sum(padded[:, i:i + h, j:j + w] for i in range(3) for j in range(3)) / 9
    gray = (_BINARY + smoothed) / 2
    return gray / gray.max() * gray_max


def add_noise(images: np.ndarray, level: float, image_type: str, rng: np.random.Generator, *,
              noise_type: str = "uniform", gray_max: float = 1.0) -> np.ndarray:
    """Инвертирует бинарные пиксели или добавляет ограниченный шум к серым изображениям (n, H, W)."""
    images = np.asarray(images, dtype=float)
    if images.ndim != 3 or level < 0 or not gray_max > 0:
        raise ValueError("нужны изображения (n, H, W), level >= 0 и gray_max > 0")
    if noise_type == "uniform":
        scale = 1.0
    elif noise_type == "nonuniform":
        width = images.shape[-1]
        scale = np.linspace(0.1, 1.9, width) if width > 1 else 1.0
    else:
        raise ValueError(f"неизвестный тип шума: {noise_type}")
    if image_type == "gray":
        eps = rng.uniform(-1, 1, images.shape) * (level * gray_max * scale)
        return np.clip(images + eps, 0, gray_max)
    if image_type == "binary":
        q = np.minimum(level / 2 * scale, 0.5)
        return np.where(rng.random(images.shape) < q, 1.0 - images, images)
    raise ValueError(f"неизвестный тип изображения: {image_type}")


def flatten_images(images: np.ndarray) -> np.ndarray:
    """Преобразует (n, H, W) в (n, H * W), не смешивая изображения."""
    images = np.asarray(images)
    n, h, w = images.shape
    return images.reshape(n, h * w)


def make_digit_sample(n_per_class: int, level: float, image_type: str, rng: np.random.Generator, *,
                      noise_type: str = "uniform", gray_max: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Возвращает плоские растры и их метки: n_per_class зашумлённых копий каждого эталона."""
    proto = digit_prototypes(image_type, gray_max=gray_max)
    base = np.repeat(proto, n_per_class, axis=0)
    y = np.repeat(np.arange(len(proto)), n_per_class)
    noisy = add_noise(base, level, image_type, rng, noise_type=noise_type, gray_max=gray_max)
    return flatten_images(noisy), y
