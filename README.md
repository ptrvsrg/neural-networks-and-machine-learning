# Нейронные сети и машинное обучение

Лабораторные работы курса НГУ (магистратура). [Учебное пособие](materials/study-guide.pdf) · [Задание № 5](materials/task-5.pdf) · [Задание № 6](materials/task-6.pdf) · [Задание № 7](materials/task-7.pdf) · [Документация `mllib`](labs/mllib/README.md).

| Работа | Ноутбук | Что использует из `mllib` |
|---|---|---|
| 1 | [Растры, kNN и выбросы](labs/lab1-knn-raster-images-outliers.ipynb) | Генератор растров и шума, расстояния, голосование, ODIN |
| 2 | [Полиномиальная регрессия](labs/lab2-polynomial-regression.ipynb) | `PolynomialRegressor`, `KFold`, оценка RMSE |
| 3 | [Ансамбль перцептронов](labs/lab3-perceptron-ensemble.ipynb) | `PerceptronEnsemble`, те же растры и kNN, что в работе 1 |
| 4 | [Многослойный перцептрон](labs/lab4-mlp-regression.ipynb) | `MLPRegressor`, `KFold`, оценка RMSE |
| 5 | [Свёрточная сеть на FashionMNIST](labs/lab5-cnn-classification.ipynb) | `mllib.nn`: слои и обучение на NumPy; чтение IDX |
| 6 | [Остаточные сети на CIFAR-10](labs/lab6-residual-networks.ipynb) | `mllib.torch.ResidualBlock`, обучение на GPU |
| 7 | [Автоэнкодеры на MNIST и FashionMNIST](labs/lab7-autoencoders.ipynb) | `mllib.torch.Autoencoder`, `VariationalAutoencoder`, шумы и чтение IDX |

В работах 5–7 архитектуры и настройки экспериментов задаются в ноутбуках; `mllib` предоставляет слои, компоненты и обучение для переданных моделей.

## Сохранённые результаты

Работы 1–4 содержат результаты прогонов на Kaggle с wheel из коммита `abffa0b`. Работы 5–7 выполнены с обновлённой `mllib` на Kaggle (работы 5 и 7 — на CPU, работа 6 — на Tesla T4). Имя и версия запуска записаны в метаданных `kaggle_run`; у работ 5–7 там также указан SHA-256 wheel. Таблицы и графики сохранены в ячейках ноутбуков, журналы запусков — в [`labs/output`](labs/output).

В работе 5 итоговая accuracy на официальном тесте FashionMNIST — 90,26 % после шести эпох. В работе 6 лучшая остаточная сеть набрала **77,51 %** на официальном тесте CIFAR-10. В отдельном эксперименте средняя accuracy на валидации составила **75,09 %** для 20 слоёв и **75,12 %** для 26 слоёв; по всем четырём глубинам размах средних — 2,11 п. п. В работе 7 и AE, и VAE уменьшили ошибку зашумлённых изображений на обоих тестах, а VAE генерировал узнаваемые образцы напрямую из стандартного нормального распределения.

## Как запустить

Из корня репозитория, с Python 3.10 или новее:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e './labs/mllib[notebooks,test]'
python -m ipykernel install --sys-prefix --name nnml --display-name 'Python (nnml)'
jupyter lab labs
```

Выберите ядро **Python (nnml)** и запустите ячейки по порядку (*Run All*). Ноутбуки используют установленный пакет из текущей копии репозитория и не переустанавливают его. Для тестов: `python -m pytest -q labs/mllib/tests`.

Работы 2, 4 и 5 запускают независимые расчёты параллельно. На машине с небольшим объёмом памяти можно запустить Jupyter с `NNML_N_JOBS=1`; по умолчанию используются четыре процесса. Полные прогоны могут занять несколько минут.

Работа 5 хранит скачанные IDX-файлы в `labs/data/FashionMNIST/raw/`. Можно задать `FASHION_MNIST_DIR` — абсолютный путь к каталогу с файлами [FashionMNIST на Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist). Поддерживаются распакованные файлы и оригинальные `.gz`; тестовая выборка читается только после финального обучения.

Для работ 6 и 7 нужны PyTorch и torchvision: установите `python -m pip install -e './labs/mllib[torch,notebooks,test]'` в то же окружение. Для работы 6 обязательна совместимая с CUDA сборка PyTorch и доступный GPU; работу 7 можно запустить и на CPU. При первом запуске выборки загружаются в `labs/data` (или в каталог `NNML_DATA_DIR`). `NNML_SMOKE=1` сокращает объём данных и число эпох только для проверки кода; для воспроизведения таблиц эту переменную не задавайте.
