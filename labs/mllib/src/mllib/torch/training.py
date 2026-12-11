"""Мини-батчи на устройстве и один проход обучения, общий для моделей."""

from collections.abc import Iterator
from contextlib import nullcontext

import torch
from torch import Generator, Tensor, nn


def tensor_batches(
    *tensors: Tensor, batch_size: int, shuffle: bool = False, generator: Generator | None = None,
) -> Iterator[tuple[Tensor, ...]]:
    if not tensors or not len(tensors[0]) or batch_size < 1:
        raise ValueError("нужны непустые тензоры и положительный batch_size")
    n, device = len(tensors[0]), tensors[0].device
    if any(len(t) != n or t.device != device for t in tensors):
        raise ValueError("тензоры должны иметь одинаковый размер выборки и устройство")
    if shuffle:
        indices = torch.randperm(n, device=device, generator=generator)
        for idx in indices.split(batch_size):
            yield tuple(t[idx] for t in tensors)
    else:
        for i in range(0, n, batch_size):
            yield tuple(t[i:i + batch_size] for t in tensors)


def train_epoch(model: nn.Module, batches, optimizer, loss_fn, *, scaler=None, amp_dtype=None) -> float:
    """``loss_fn(model, *batch)`` возвращает скалярную потерю, усреднённую по батчу."""
    model.train()
    device = next(model.parameters()).device
    total = torch.zeros((), device=device)
    n = 0
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext():
            loss = loss_fn(model, *batch)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        size = len(batch[0])
        total += loss.detach().float() * size
        n += size
    if not n:
        raise ValueError("эпоха не содержит батчей")
    return total.item() / n


@torch.inference_mode()
def classification_accuracy(model: nn.Module, x: Tensor, y: Tensor, *, batch_size: int = 512) -> float:
    model.eval()
    correct = torch.zeros((), dtype=torch.int64, device=y.device)
    for xb, yb in tensor_batches(x, y, batch_size=batch_size):
        correct += (model(xb).argmax(1) == yb).sum()
    return correct.item() / len(y)
