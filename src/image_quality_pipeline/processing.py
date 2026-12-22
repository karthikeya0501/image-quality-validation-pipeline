"""Image enhancement, noise reduction and preprocessing steps."""
from __future__ import annotations

import cv2
import numpy as np

from .validation import validate_dimensions


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a colour image to grayscale; pass grayscale through."""
    validate_dimensions(image)
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(image: np.ndarray, method: str = "median", kernel_size: int = 3) -> np.ndarray:
    """Reduce noise with a median or Gaussian filter.

    Median filtering is the default because it removes salt-and-pepper
    noise while keeping edges sharper than a Gaussian blur.
    """
    validate_dimensions(image)
    if kernel_size % 2 == 0 or kernel_size < 1:
        raise ValueError("kernel_size must be a positive odd number.")
    if method == "median":
        return cv2.medianBlur(image, kernel_size)
    if method == "gaussian":
        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
    raise ValueError(f"Unknown denoise method: {method!r} (use 'median' or 'gaussian')")


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance local contrast with CLAHE (grayscale input)."""
    gray = to_grayscale(image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    return clahe.apply(gray)


def normalize(image: np.ndarray) -> np.ndarray:
    """Scale intensities to the full 0-255 range as uint8."""
    validate_dimensions(image)
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def resize(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize to an exact width x height."""
    validate_dimensions(image)
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive.")
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
