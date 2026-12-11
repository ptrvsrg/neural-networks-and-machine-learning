import numpy as np
import pytest

from mllib.data.raster import add_noise, digit_prototypes, make_digit_sample


def test_shared_digit_prototypes_have_the_correct_brightness():
    binary = digit_prototypes("binary")
    gray = digit_prototypes("gray")
    assert binary.shape == gray.shape == (10, 8, 8)
    assert set(np.unique(binary)) == {0.0, 1.0}
    assert np.any((0 < gray) & (gray < 1))
    np.testing.assert_allclose(digit_prototypes("gray", gray_max=255), gray * 255)


@pytest.mark.parametrize("image_type", ["binary", "gray"])
@pytest.mark.parametrize("noise_type", ["uniform", "nonuniform"])
def test_noiseless_sample_repeats_templates_in_label_order(image_type, noise_type):
    X, y = make_digit_sample(2, 0, image_type, np.random.default_rng(0), noise_type=noise_type)
    np.testing.assert_array_equal(X, digit_prototypes(image_type)[y].reshape(20, 64))
    np.testing.assert_array_equal(y, np.repeat(np.arange(10), 2))


def test_binary_nonuniform_noise_is_stronger_on_the_right():
    X = np.zeros((2000, 8, 8))
    noisy = add_noise(X, 0.5, "binary", np.random.default_rng(0), noise_type="nonuniform")
    assert noisy[..., 0].mean() < 0.05
    assert noisy[..., -1].mean() > 0.4
    assert set(np.unique(noisy)) == {0.0, 1.0}


def test_gray_noise_clips_to_brightness_range():
    X = digit_prototypes("gray", gray_max=255)
    noisy = add_noise(X, 100, "gray", np.random.default_rng(0), gray_max=255)
    assert noisy.min() == 0 and noisy.max() == 255
