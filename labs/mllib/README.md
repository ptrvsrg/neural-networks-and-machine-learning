# mllib

Мини-библиотека машинного обучения на NumPy для лабораторной работы 4. Интерфейс повторяет PyTorch: модули с
`forward`/`backward`, контейнер `Sequential`, функции потерь, оптимизатор и разбиение данных. Автоматического
дифференцирования нет: каждый модуль сам считает градиент методом обратного распространения ошибки.

## Состав

| Модуль | Содержимое |
|---|---|
| `nn/module.py` | `Parameter`, `Module`, `Sequential` |
| `nn/linear.py` | `Linear` |
| `nn/activation.py` | `Identity`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax` |
| `nn/loss.py` | `MSELoss`, `CrossEntropyLoss` |
| `nn/gradcheck.py` | `gradcheck` — сравнение `backward` с разностной схемой |
| `optim.py` | `SGD` |
| `metrics.py` | `MSE`, `RMSE`, `MAE`, `R2Score`, `Accuracy` |
| `data.py` | `DataLoader`, `KFold` |

## Пример

```python
import numpy as np
from mllib import metrics, nn, optim

rng = np.random.default_rng(0)
x = rng.uniform(0, 1, (50, 1))
y = np.cos(2 * np.pi * x)

model = nn.Sequential(nn.Linear(1, 3, rng), nn.Tanh(), nn.Linear(3, 1, rng))
loss_fn = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(5000):
    optimizer.zero_grad()
    loss = loss_fn(model(x), y)
    model.backward(loss_fn.backward())
    optimizer.step()

print(metrics.RMSE()(y, model(x)))
```

## Тесты

```bash
cd labs/mllib
python -m pytest -q
```
