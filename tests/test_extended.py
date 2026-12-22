"""Extended tests: thresholds, formats, CLI exit codes, batch edges."""
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from image_quality_pipeline.cli import main as cli_main
from image_quality_pipeline.exceptions import InvalidDimensionsError
from image_quality_pipeline.pipeline import process_batch
from image_quality_pipeline.processing import (
    denoise,
    enhance_contrast,
    normalize,
    resize,
    to_grayscale,
)
from image_quality_pipeline.validation import (
    QualityThresholds,
    assess_quality,
    evaluate_quality,
    load_image,
    validate_dimensions,
)
from test_quality_gate import good_image, save

ROOT = Path(__file__).resolve().parent.parent


# --- quality-gate thresholds -------------------------------------------

def test_custom_dark_threshold():
    image = good_image()
    reasons = evaluate_quality(image, QualityThresholds(min_mean_intensity=200))
    assert any("too dark" in r for r in reasons)


def test_custom_bright_threshold():
    image = good_image()
    reasons = evaluate_quality(image, QualityThresholds(max_mean_intensity=10))
    assert any("overexposed" in r for r in reasons)


def test_custom_sharpness_threshold():
    image = good_image()
    reasons = evaluate_quality(image, QualityThresholds(min_sharpness=1e9))
    assert any("blurred" in r for r in reasons)


def test_expected_size_match_accepted():
    thresholds = QualityThresholds(expected_size=(256, 256))
    assert evaluate_quality(good_image(), thresholds) == []


def test_multiple_reasons_reported_together():
    dark_small = cv2.resize(
        np.clip(good_image().astype(float) * 0.15, 0, 255).astype(np.uint8),
        (64, 64))
    reasons = evaluate_quality(
        dark_small, QualityThresholds(expected_size=(256, 256)))
    assert any("wrong size" in r for r in reasons)
    assert any("too dark" in r for r in reasons)


def test_blank_image_reports_only_blank():
    reasons = evaluate_quality(np.full((256, 256), 128, dtype=np.uint8))
    assert len(reasons) == 1 and "blank" in reasons[0]


# --- quality metrics -----------------------------------------------------

def test_colour_image_channels_counted():
    colour = cv2.cvtColor(good_image(), cv2.COLOR_GRAY2BGR)
    report = assess_quality(colour)
    assert report.channels == 3
    assert report.is_usable is True


def test_dark_image_flagged_in_report():
    dark = np.clip(good_image().astype(float) * 0.15, 0, 255).astype(np.uint8)
    report = assess_quality(dark)
    assert any("very_dark" in issue for issue in report.issues)


def test_quality_report_is_json_ready():
    data = assess_quality(good_image()).to_dict()
    assert data["width"] == 256 and data["is_usable"] is True


# --- file formats and dimensions -----------------------------------------

@pytest.mark.parametrize("extension", [".jpg", ".bmp", ".tiff"])
def test_supported_formats_load(tmp_path, extension):
    path = save(tmp_path, f"scan{extension}", good_image())
    assert load_image(path).shape[:2] == (256, 256)


def test_uppercase_extension_loads(tmp_path):
    path = save(tmp_path, "SCAN.PNG", good_image())
    assert load_image(path).shape[:2] == (256, 256)


def test_too_small_dimensions_rejected():
    with pytest.raises(InvalidDimensionsError):
        validate_dimensions(np.zeros((8, 8), dtype=np.uint8))


def test_expected_shape_match_passes():
    validate_dimensions(good_image(), expected_shape=(256, 256))


# --- processing variants ---------------------------------------------------

def test_grayscale_passthrough():
    gray = good_image()
    result = to_grayscale(gray)
    assert result.shape == gray.shape
    assert result is not gray


def test_denoise_kernel_five():
    assert denoise(good_image(), kernel_size=5).shape == (256, 256)


def test_denoise_even_kernel_rejected():
    with pytest.raises(ValueError):
        denoise(good_image(), kernel_size=4)


def test_clahe_clip_limit_variant():
    result = enhance_contrast(good_image(), clip_limit=4.0)
    assert result.dtype == np.uint8


def test_resize_upscale():
    assert resize(good_image(), width=512, height=512).shape == (512, 512)


def test_normalize_constant_image():
    result = normalize(np.full((64, 64), 77, dtype=np.uint8))
    assert result.shape == (64, 64)


# --- CLI and batch behaviour ----------------------------------------------

def test_cli_good_image_exit_zero(tmp_path):
    path = save(tmp_path, "good.png", good_image())
    assert cli_main([str(path), str(tmp_path / "out.png")]) == 0


def test_cli_corrupted_image_exit_two(tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"not a png")
    assert cli_main([str(path), str(tmp_path / "out.png")]) == 2


def test_cli_batch_exit_zero(tmp_path):
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    save(input_dir, "good.png", good_image())
    assert cli_main(["--batch", str(input_dir), str(tmp_path / "out")]) == 0


def test_batch_empty_folder(tmp_path):
    input_dir = tmp_path / "empty"
    input_dir.mkdir()
    batch = process_batch(input_dir, tmp_path / "out")
    assert batch["total"] == 0
    assert "No failed cases." in (tmp_path / "out" / "failed_cases.md").read_text()


def test_batch_skips_non_image_files(tmp_path):
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    save(input_dir, "good.png", good_image())
    (input_dir / "notes.txt").write_text("ignore me")
    batch = process_batch(input_dir, tmp_path / "out")
    assert batch["total"] == 1


def test_benchmark_script_small_run(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "benchmark_batch.py"),
         "--good", "20", "--per-failure", "2",
         "--output-dir", str(tmp_path)],
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "benchmark_results.json").is_file()
    assert "32" in result.stdout  # 20 good + 12 invalid
