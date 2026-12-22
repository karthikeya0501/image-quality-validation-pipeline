import numpy as np
import pytest

from image_quality_pipeline.processing import (
    denoise,
    enhance_contrast,
    normalize,
    resize,
    to_grayscale,
)


@pytest.fixture
def colour_image():
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)


def test_to_grayscale(colour_image):
    assert to_grayscale(colour_image).shape == (64, 64)


def test_denoise_methods(colour_image):
    gray = to_grayscale(colour_image)
    assert denoise(gray, method="median").shape == gray.shape
    assert denoise(gray, method="gaussian").shape == gray.shape
    with pytest.raises(ValueError):
        denoise(gray, method="magic")


def test_enhance_and_normalize(colour_image):
    result = normalize(enhance_contrast(colour_image))
    assert result.shape == (64, 64)
    assert result.min() == 0 and result.max() == 255


def test_resize(colour_image):
    assert resize(colour_image, width=32, height=48).shape[:2] == (48, 32)
    with pytest.raises(ValueError):
        resize(colour_image, width=0, height=32)
