"""One test case for each image-quality failure mode."""
import cv2
import numpy as np
import pytest

from image_quality_pipeline.exceptions import (
    CorruptedImageError,
    ImageNotFoundError,
    QualityRejectedError,
    UnsupportedImageFormatError,
)
from image_quality_pipeline.pipeline import process_image
from image_quality_pipeline.validation import QualityThresholds, evaluate_quality


def good_image():
    rng = np.random.default_rng(42)
    image = np.full((256, 256), 30, dtype=np.uint8)
    cv2.circle(image, (128, 128), 95, 90, -1)
    cv2.circle(image, (105, 110), 42, 140, -1)
    cv2.circle(image, (128, 128), 14, 210, -1)
    image = cv2.GaussianBlur(image, (9, 9), 0)
    noise = rng.normal(0, 12, image.shape)
    return np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)


def save(tmp_path, name, image):
    path = tmp_path / name
    cv2.imwrite(str(path), image)
    return path


def test_good_image_is_accepted():
    assert evaluate_quality(good_image()) == []


def test_missing_file_rejected(tmp_path):
    with pytest.raises(ImageNotFoundError):
        process_image(tmp_path / "nope.png", tmp_path / "out.png")


def test_unsupported_format_rejected(tmp_path):
    path = tmp_path / "scan.txt"
    path.write_text("not an image")
    with pytest.raises(UnsupportedImageFormatError):
        process_image(path, tmp_path / "out.png")


def test_corrupted_image_rejected(tmp_path):
    path = tmp_path / "corrupted.png"
    path.write_bytes(b"this is not a real png file")
    with pytest.raises(CorruptedImageError):
        process_image(path, tmp_path / "out.png")


def test_wrong_size_rejected_with_reason(tmp_path):
    path = save(tmp_path, "small.png", cv2.resize(good_image(), (64, 64)))
    with pytest.raises(QualityRejectedError) as excinfo:
        process_image(path, tmp_path / "out.png",
                      thresholds=QualityThresholds(expected_size=(256, 256)))
    assert any("wrong size" in r for r in excinfo.value.reasons)


def test_blurred_image_rejected_with_reason(tmp_path):
    blurred = cv2.GaussianBlur(good_image(), (51, 51), 0)
    path = save(tmp_path, "blurred.png", blurred)
    with pytest.raises(QualityRejectedError) as excinfo:
        process_image(path, tmp_path / "out.png")
    assert any("blurred" in r for r in excinfo.value.reasons)


def test_too_dark_image_rejected_with_reason(tmp_path):
    dark = np.clip(good_image().astype(float) * 0.15, 0, 255).astype(np.uint8)
    path = save(tmp_path, "dark.png", dark)
    with pytest.raises(QualityRejectedError) as excinfo:
        process_image(path, tmp_path / "out.png")
    assert any("too dark" in r for r in excinfo.value.reasons)


def test_overexposed_image_rejected_with_reason(tmp_path):
    bright = np.clip(good_image().astype(int) + 210, 0, 255).astype(np.uint8)
    path = save(tmp_path, "bright.png", bright)
    with pytest.raises(QualityRejectedError) as excinfo:
        process_image(path, tmp_path / "out.png")
    assert any("overexposed" in r for r in excinfo.value.reasons)


def test_blank_image_rejected_with_reason(tmp_path):
    path = save(tmp_path, "blank.png", np.full((256, 256), 128, dtype=np.uint8))
    with pytest.raises(QualityRejectedError) as excinfo:
        process_image(path, tmp_path / "out.png")
    assert any("blank" in r for r in excinfo.value.reasons)
