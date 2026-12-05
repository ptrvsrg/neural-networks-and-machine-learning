from pathlib import Path

import mllib

ROOT = Path(__file__).resolve().parent.parent


def test_ac8_subpackages_exposed():
    for obj in (mllib.nn.Linear, mllib.optim.SGD, mllib.metrics.MSE, mllib.data.KFold):
        assert callable(obj)


def test_ac8_nn_is_subpackage():
    assert (ROOT / "mllib" / "nn" / "__init__.py").is_file()


def test_ac8_no_mnist():
    assert not (ROOT / "mllib" / "datasets.py").exists()
    for module in (mllib, mllib.nn, mllib.data):
        assert not hasattr(module, "MNIST")
    assert not (ROOT.parent / "nnlib").exists()


def test_layout_mlp_lives_in_nn():
    assert (ROOT / "mllib" / "nn" / "mlp.py").is_file()
    assert not (ROOT / "mllib" / "neural_network.py").exists()
    top = sorted(p.name for p in (ROOT / "mllib").iterdir() if p.name != "__pycache__")
    assert top == ["__init__.py", "cnn", "data.py", "metrics.py", "nn", "optim.py"]
    assert mllib.nn.MLPRegressor.__module__ == "mllib.nn.mlp"
