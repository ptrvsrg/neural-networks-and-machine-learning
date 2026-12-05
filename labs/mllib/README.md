# mllib

Мини-библиотека машинного обучения на NumPy для лабораторных работ 4 и 5. Интерфейс повторяет PyTorch: модули с
`forward`/`backward`, контейнер `Sequential`, свёрточные слои, функции потерь, оптимизаторы и разбиение данных. Автоматического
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
| `cnn/layers.py` | `Conv2d`, `MaxPool2d`, `Flatten` — слои для тензоров `(N, C, H, W)` |
| `cnn/classifier.py` | `CNNClassifier` — свёрточная сеть для классификации изображений |
| `optim.py` | `SGD` (в том числе с инерцией), `Adam` |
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
| `loss_fn` | `None` | функция потерь — экземпляр `nn.Loss`; `None` — `nn.MSELoss()` |
| `optimizer` | `optim.SGD` | класс или фабрика оптимизатора, вызывается как `optimizer(params, lr=learning_rate_init)` на каждом этапе |

После `fit` доступны `network_`, `loss_`, `loss_curve_`, `n_iter_`, `coefs_`, `intercepts_`, `n_features_in_`,
`n_outputs_`.

Оптимизатор передаётся классом или фабрикой, а не экземпляром: у сети каждого этапа свои параметры.

```python
from functools import partial

from mllib import nn, optim

adam = MLPRegressor(hidden_layer_sizes=(3,), learning_rate_init=0.01, optimizer=optim.Adam, random_state=0).fit(x, y)
momentum = MLPRegressor(learning_rate_init=0.01, optimizer=partial(optim.SGD, momentum=0.9), loss_fn=nn.MSELoss(),
                        random_state=0).fit(x, y)
print(adam.score(x, y), momentum.score(x, y))
```

## CNNClassifier

Свёрточная сеть из блоков двух видов: `"a"` — Conv2d–ReLU–MaxPool2d, `"b"` — Conv2d–ReLU–Conv2d–ReLU–MaxPool2d. За
блоками идут `Flatten` и `Linear` на число классов, ошибка — `CrossEntropyLoss`, обучение — минибатчами с
перемешиванием в каждой эпохе. Интерфейс тот же, что у `MLPRegressor`: `fit`, `predict`, `predict_proba`, `score`.

```python
import numpy as np
from mllib.cnn import CNNClassifier

rng = np.random.default_rng(0)
X = rng.normal(0, 0.1, (200, 1, 8, 8))
y = rng.integers(0, 2, 200)
X[y == 0, 0, :, 3] += 1  # класс 0 — вертикальная полоса
X[y == 1, 0, 3, :] += 1  # класс 1 — горизонтальная полоса

clf = CNNClassifier(blocks="ab", channels=4, max_iter=5, random_state=0).fit(X, y, eval_set=(X, y))
print(clf.score(X, y), clf.validation_scores_)
```

| Параметр | По умолчанию | Смысл |
|---|---|---|
| `blocks` | `("b",)` | последовательность блоков `"a"` и `"b"`, например `"ab"` |
| `channels` | `10` | число каналов (фильтров) в каждой свёртке |
| `conv_kernel_size`, `conv_stride` | `3`, `1` | размер и шаг фильтра свёртки |
| `conv_padding` | `None` | дополнение нулями; `None` — `conv_kernel_size // 2` |
| `pool_kernel_size`, `pool_stride` | `2`, `None` | окно и шаг пулинга; `None` — равен окну |
| `solver` | `"sgd"` | `"sgd"`, `"momentum"` (SGD с инерцией) или `"adam"` |
| `learning_rate_init` | `0.1` | коэффициент обучения |
| `momentum` | `0.9` | коэффициент инерции для `"momentum"` |
| `max_iter` | `10` | число эпох |
| `batch_size` | `32` | размер батча |
| `random_state` | `None` | `int`, `numpy.random.Generator` или `None` |
| `verbose` | `False` | печатать итог каждой эпохи |

`X` имеет форму `(n, C, H, W)` или `(n, H, W)`. После `fit` доступны `network_`, `classes_`, `loss_curve_`,
`train_accuracy_curve_` (точность по ходу эпохи), `validation_scores_` (точность на `eval_set` после каждой эпохи)
и `n_iter_`. Если карта признаков становится меньше окна свёртки или пулинга, `fit` выдаёт `ValueError` с номером
блока.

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
