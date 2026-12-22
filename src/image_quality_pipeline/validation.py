"""Input validation and image-quality checks.

This module answers one question before any processing happens:
"Is this a usable image, and how good is it?"
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .exceptions import (
    CorruptedImageError,
    ImageNotFoundError,
    InvalidDimensionsError,
    UnsupportedImageFormatError,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MIN_WIDTH = 16
MIN_HEIGHT = 16
MAX_WIDTH = 8192
MAX_HEIGHT = 8192


@dataclass
class QualityReport:
    """Measured quality properties of one image."""

    width: int
    height: int
    channels: int
    mean_intensity: float
    std_intensity: float
    contrast: float
    sharpness_laplacian_variance: float
    is_blank: bool
    issues: list[str] = field(default_factory=list)

    @property
    def is_usable(self) -> bool:
        return not self.is_blank

    def to_dict(self) -> dict:
        data = asdict(self)
        data["is_usable"] = self.is_usable
        return data


def validate_file(path: str | Path) -> Path:
    """Check that *path* exists and has a supported image extension."""
    path = Path(path)
    if not path.is_file():
        raise ImageNotFoundError(f"Image file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise UnsupportedImageFormatError(
            f"Unsupported image format '{path.suffix}'. "
            f"Supported formats: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    if path.stat().st_size == 0:
        raise CorruptedImageError(f"Image file is empty: {path}")
    return path


def load_image(path: str | Path) -> np.ndarray:
    """Validate and load an image, raising a clear error if corrupted."""
    path = validate_file(path)
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise CorruptedImageError(
            f"Could not decode image (file may be corrupted): {path}"
        )
    validate_dimensions(image)
    return image


def validate_dimensions(
    image: np.ndarray,
    expected_shape: tuple[int, int] | None = None,
) -> None:
    """Check image size, optionally against an expected (height, width)."""
    if image is None or image.size == 0:
        raise InvalidDimensionsError("Image is empty.")
    height, width = image.shape[:2]
    if not (MIN_WIDTH <= width <= MAX_WIDTH and MIN_HEIGHT <= height <= MAX_HEIGHT):
        raise InvalidDimensionsError(
            f"Image dimensions {width}x{height} are outside the accepted "
            f"range {MIN_WIDTH}x{MIN_HEIGHT} to {MAX_WIDTH}x{MAX_HEIGHT}."
        )
    if expected_shape is not None and (height, width) != tuple(expected_shape):
        raise InvalidDimensionsError(
            f"Inconsistent dimensions: expected height x width "
            f"{tuple(expected_shape)}, got {(height, width)}."
        )


def assess_quality(image: np.ndarray) -> QualityReport:
    """Measure brightness, contrast, sharpness and blankness.

    Sharpness uses the variance of the Laplacian: a low value means
    few edges, which usually means a blurred image.
    """
    validate_dimensions(image)
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    channels = 1 if image.ndim == 2 else image.shape[2]

    mean = float(np.mean(gray))
    std = float(np.std(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_blank = std < 1.0

    issues: list[str] = []
    if is_blank:
        issues.append("blank_image: almost no intensity variation")
    if mean < 20:
        issues.append("very_dark: mean intensity below 20")
    if mean > 235:
        issues.append("very_bright: mean intensity above 235")
    if not is_blank and sharpness < 20:
        issues.append("possibly_blurred: low Laplacian variance")

    return QualityReport(
        width=int(image.shape[1]),
        height=int(image.shape[0]),
        channels=int(channels),
        mean_intensity=round(mean, 3),
        std_intensity=round(std, 3),
        contrast=round(std, 3),
        sharpness_laplacian_variance=round(sharpness, 3),
        is_blank=bool(is_blank),
        issues=issues,
    )


@dataclass
class QualityThresholds:
    """Limits for the quality gate. Images outside them are rejected."""

    min_mean_intensity: float = 20.0    # below: too dark / underexposed
    max_mean_intensity: float = 235.0   # above: overexposed
    min_sharpness: float = 20.0         # Laplacian variance below: blurred
    expected_size: tuple[int, int] | None = None  # (width, height)


def evaluate_quality(
    image,
    thresholds: QualityThresholds | None = None,
) -> list[str]:
    """Return rejection reasons for *image*; empty list means accepted.

    Every failure mode gets its own clear reason: blank, too dark,
    overexposed, blurred, or wrong size.
    """
    thresholds = thresholds or QualityThresholds()
    report = assess_quality(image)
    reasons: list[str] = []
    if thresholds.expected_size is not None:
        expected_w, expected_h = thresholds.expected_size
        if (report.width, report.height) != (expected_w, expected_h):
            reasons.append(
                f"wrong size: expected {expected_w}x{expected_h}, "
                f"got {report.width}x{report.height}"
            )
    if report.is_blank:
        reasons.append("blank image: almost no intensity variation")
        return reasons  # other metrics are meaningless on a blank image
    if report.mean_intensity < thresholds.min_mean_intensity:
        reasons.append(
            f"too dark (underexposed): mean intensity "
            f"{report.mean_intensity} < {thresholds.min_mean_intensity}"
        )
    if report.mean_intensity > thresholds.max_mean_intensity:
        reasons.append(
            f"overexposed: mean intensity "
            f"{report.mean_intensity} > {thresholds.max_mean_intensity}"
        )
    if report.sharpness_laplacian_variance < thresholds.min_sharpness:
        reasons.append(
            f"blurred: sharpness (Laplacian variance) "
            f"{report.sharpness_laplacian_variance} < {thresholds.min_sharpness}"
        )
    return reasons
