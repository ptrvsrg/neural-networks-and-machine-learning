# Нейронные сети и машинное обучение

Лабораторные работы курса НГУ (магистратура). [Учебное пособие](materials/study-guide.pdf) · [Задание № 5](materials/task-5.pdf) · [Документация `mllib`](labs/mllib/README.md).

| Работа | Ноутбук | Что использует из `mllib` |
|---|---|---|
| 1 | [Растры, kNN и выбросы](labs/lab1-knn-raster-images-outliers.ipynb) | Генератор растров и шума, расстояния, голосование, ODIN |
| 2 | [Полиномиальная регрессия](labs/lab2-polynomial-regression.ipynb) | `PolynomialRegressor`, `KFold`, оценка RMSE |
| 3 | [Ансамбль перцептронов](labs/lab3-perceptron-ensemble.ipynb) | `PerceptronEnsemble`, те же растры и kNN, что в работе 1 |
| 4 | [Многослойный перцептрон](labs/lab4-mlp-regression.ipynb) | `MLPRegressor`, `KFold`, оценка RMSE |
| 5 | [Свёрточная сеть на FashionMNIST](labs/lab5-cnn-classification.ipynb) | `CNNClassifier`, чтение IDX |

## Сохранённые результаты

Все пять ноутбуков содержат результаты прогонов на Kaggle. Для прогона использовался wheel, собранный из исходников `mllib` коммита `abffa0b`; имя и версия запуска записаны в метаданных `kaggle_run` каждого ноутбука. В работе 5 итоговая accuracy на официальном тесте FashionMNIST — 90,26 % после шести эпох.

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
