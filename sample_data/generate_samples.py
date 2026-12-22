"""Generate synthetic sample images: one good, one per failure mode.

No patient data: every image is drawn programmatically. The batch
demo uses these to show each rejection reason.

Run:  python sample_data/generate_samples.py
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent


def good_image() -> np.ndarray:
    rng = np.random.default_rng(42)
    image = np.full((256, 256), 30, dtype=np.uint8)
    cv2.circle(image, (128, 128), 95, 90, -1)
    cv2.circle(image, (105, 110), 42, 140, -1)
    cv2.circle(image, (158, 145), 30, 175, -1)
    cv2.circle(image, (128, 128), 14, 210, -1)
    image = cv2.GaussianBlur(image, (9, 9), 0)
    noise = rng.normal(0, 12, image.shape)
    return np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)


def main() -> None:
    good = good_image()
    samples = {
        "good_scan.png": good,
        "blurred_scan.png": cv2.GaussianBlur(good, (51, 51), 0),
        "dark_scan.png": np.clip(good.astype(float) * 0.15, 0, 255).astype(np.uint8),
        "overexposed_scan.png": np.clip(good.astype(int) + 210, 0, 255).astype(np.uint8),
        "blank_scan.png": np.full((256, 256), 128, dtype=np.uint8),
        "wrong_size_scan.png": cv2.resize(good, (64, 64)),
    }
    for name, image in samples.items():
        cv2.imwrite(str(HERE / name), image)
        print(f"Wrote {name}")
    (HERE / "corrupted_scan.png").write_bytes(b"this is not a real png file")
    print("Wrote corrupted_scan.png")


if __name__ == "__main__":
    main()
