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
| `nn/mlp.py` | `MLPRegressor` — многослойный перцептрон для регрессии |
| `optim.py` | `SGD` |
| `metrics.py` | `MSE`, `RMSE`, `MAE`, `R2Score`, `Accuracy` |
| `data.py` | `DataLoader`, `KFold` |

## MLPRegressor

Интерфейс оформлен по образцу `sklearn.neural_network.MLPRegressor` (`fit`, `predict`, `score`, атрибуты с `_` на
конце) и приспособлен к лабораторной работе 4. Под капотом — `nn.Sequential` из `Linear` и функций активации,
`nn.MSELoss` и `optim.SGD`.

```python
import numpy as np
from mllib.nn import MLPRegressor

x = np.random.default_rng(0).uniform(0, 1, (50, 1))
y = np.cos(2 * np.pi * x).ravel()

reg = MLPRegressor(hidden_layer_sizes=(3,), n_init=3, random_state=0).fit(x, y)
print(reg.score(x, y), reg.n_iter_, reg.loss_)
```

| Параметр | По умолчанию | Смысл |
|---|---|---|
| `hidden_layer_sizes` | `(3,)` | число узлов в каждом скрытом слое |
| `activation` | `"tanh"` | активация скрытых слоёв: `"identity"`, `"logistic"`, `"tanh"`, `"relu"`; выход линейный |
| `learning_rate_init` | `0.1` | коэффициент обучения η градиентного спуска |
| `max_iter` | `5000` | число эпох одного этапа обучения |
| `batch_size` | `None` | размер батча; `None` — вся выборка |
| `n_init` | `1` | число этапов обучения со случайными начальными весами; остаётся этап с наименьшей ошибкой |
| `tol` | `0.0` | этап завершается, как только ошибка эпохи не больше `tol` |
| `scale_y` | `True` | Z-нормализация `y` на время обучения |
| `random_state` | `None` | `int`, `numpy.random.Generator` или `None` |
| `verbose` | `False` | печатать итог каждого этапа |

После `fit` доступны `network_`, `loss_`, `loss_curve_`, `n_iter_`, `coefs_`, `intercepts_`, `n_features_in_`,
`n_outputs_`.

## Цикл обучения на `nn`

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
