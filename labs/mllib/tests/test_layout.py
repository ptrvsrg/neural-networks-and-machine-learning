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
