# mllib

Учебная библиотека для лабораторных работ. Базовая зависимость — NumPy; слои `mllib.nn` реализуют явные `forward` и `backward` без автоматического дифференцирования. Опциональный модуль `mllib.torch` использует автоматическое дифференцирование PyTorch. Загрузка датасетов из сети, сборка сетей для экспериментов, подбор параметров и графики остаются в ноутбуках.

## Установка и структура

Из корня репозитория:

```bash
python -m pip install -e ./labs/mllib
# Для разработки и тестов:
python -m pip install -e './labs/mllib[test]'
python -m pytest -q labs/mllib/tests
```

Исходники находятся в `src/mllib/`, тесты — отдельно в `tests/`. Тесты импортируют установленный пакет, не добавляя исходники в `sys.path`. Установку Jupyter см. в [README проекта](../../README.md).

| Публичный модуль | Содержимое |
|---|---|
| `mllib.models` | `PolynomialRegressor`, `Perceptron`, `PerceptronEnsemble`, `MLPRegressor` |
| `mllib.models.polynomial` | `polynomial_design`, `normal_system` для изучения нормальных уравнений |
| `mllib.nn` | `Module`, `Parameter`, `Sequential`, `Linear`, `Conv2d`, `MaxPool2d`, `Flatten`, активации, потери, `gradcheck`, `train_epoch` |
| `mllib.optim` | `SGD` (в том числе с инерцией), `Adam` |
| `mllib.data` | `DataLoader`, `read_idx` для `uint8` IDX и `.gz`, `sample_regression` |
| `mllib.data.raster` | Эталоны цифр, генерация шума и растровых выборок |
| `mllib.model_selection` | `KFold`, `cross_val_rmse` для оценки по всем отложенным объектам |
| `mllib.neighbors` | kNN, матрицы расстояний и поиск выбросов по графу соседей |
| `mllib.metrics` | `MSE`, `RMSE`, `MAE`, `R2Score`, `Accuracy`, `confusion_matrix` |
| `mllib.torch` | `ResidualBlock`, `Autoencoder`, `VariationalAutoencoder`, шум и обучение на тензорах |

Модели используют данные, метрики и, где нужно, слои и оптимизаторы; слой ничего не знает о модели, которая его использует. Прежние импорты `mllib.nn.MLPRegressor` и `mllib.data.KFold` сохранены для совместимости; новый код использует пути из таблицы.

## Полиномиальная регрессия

```python
import numpy as np
from mllib.model_selection import KFold, cross_val_rmse
from mllib.models import PolynomialRegressor

x = np.linspace(-1, 1, 20)
y = 1 + 2 * x**2
folds = KFold(5, rng=np.random.default_rng(0)).split(len(x))
print(cross_val_rmse(lambda: PolynomialRegressor(degree=2), x, y, folds))
```

`PolynomialRegressor` реализует нормальные уравнения с необязательным L2-штрафом `alpha`, который не затрагивает свободный член. `scaling` (`"standard"`, `"minmax"` или `"none"`) настраивается по данным `fit`; `coef_` содержит коэффициенты в нормализованных координатах в порядке возрастания степени.

## MLPRegressor

Интерфейс оформлен по образцу `sklearn.neural_network.MLPRegressor` (`fit`, `predict`, `score`, атрибуты с `_` на
конце) и приспособлен к лабораторной работе 4. Под капотом — `nn.Sequential` из `Linear` и функций активации,
`nn.MSELoss` и `optim.SGD`.

```python
import numpy as np
from mllib.models import MLPRegressor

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

## Сборка и обучение сети на NumPy

`nn.Sequential` принимает слои в порядке вызова. `nn.train_epoch(model, batches, optimizer, loss_fn)` работает с любым `nn.Module`: обновляет веса по батчам `(x, target)` и возвращает среднюю потерю по объектам. Архитектуру, потерю, оптимизатор и число эпох определяет вызывающий код.

```python
import numpy as np
from mllib import nn, optim
from mllib.data import DataLoader

rng = np.random.default_rng(0)
x = rng.normal(size=(32, 1, 8, 8))
y = (x.mean(axis=(1, 2, 3)) > 0).astype(int)

model = nn.Sequential(
    nn.Conv2d(1, 4, 3, padding=1, rng=rng), nn.Tanh(),
    nn.Conv2d(4, 8, 1, rng=rng), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(8 * 4 * 4, 2, rng),
)
batches = DataLoader(x, y, batch_size=8, shuffle=True, rng=rng)
optimizer = optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()
for _ in range(5):
    loss = nn.train_epoch(model, batches, optimizer, loss_fn)
print(loss)
```

## Модели PyTorch

```bash
python -m pip install -e './labs/mllib[torch,test]'
python -m pytest -q labs/mllib/tests
```

Без дополнения `[torch]` тесты PyTorch пропускаются. Для GPU выбирайте сборки `torch` и `torchvision`, совместимые с CUDA на машине, либо используйте предустановленные сборки в Kaggle.

* `ResidualBlock(branch, shortcut=None, activation=None)` складывает результаты переданных ветвей, затем применяет активацию. По умолчанию прямой путь и активация тождественные. Для разных размеров входа и выхода можно передать проекцию как `shortcut`.
* `Autoencoder(encoder, decoder)` передаёт выход кодера декодеру. У `VariationalAutoencoder(encoder, decoder)` кодер возвращает `(mu, log_var)`; при обучении используется случайная точка, в `eval()` — `mu`. Обе модели возвращают выход декодера без дополнительной активации; форма данных, функция потерь и правила генерации задаются вне моделей.
* `add_noise` принимает батч `(N, C, H, W)` с яркостью в `[0, 1]`. Для `uniform` и `gaussian` передайте `sigma`, для `spot` — `spot_size`.
* `tensor_batches` формирует батчи на устройстве данных. `train_epoch` принимает модель, батчи, оптимизатор и `loss_fn(model, *batch)`, а также опциональные `scaler` и `amp_dtype` для AMP.
