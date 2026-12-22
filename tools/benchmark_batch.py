"""Benchmark the pipeline on 1,000+ synthetic anonymised-style images.

Generates deterministic synthetic images (no patient data): good
images plus predefined invalid images for every failure mode, runs
them through the quality gate (and full enhancement for accepted
images), and reports acceptance / invalid-detection rates and timing.

Run:
    PYTHONPATH=src python tools/benchmark_batch.py
Writes reports/benchmark_results.json and reports/benchmark_results.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from image_quality_pipeline.exceptions import ImageValidationError  # noqa: E402
from image_quality_pipeline.processing import (  # noqa: E402
    denoise,
    enhance_contrast,
    normalize,
    to_grayscale,
)
from image_quality_pipeline.validation import (  # noqa: E402
    QualityThresholds,
    evaluate_quality,
    load_image,
)

ROOT = Path(__file__).resolve().parent.parent
FAILURE_MODES = ["blurred", "dark", "overexposed", "blank", "wrong_size", "corrupted"]


def good_image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.full((256, 256), 30, dtype=np.uint8)
    cx, cy = int(rng.integers(110, 146)), int(rng.integers(110, 146))
    cv2.circle(image, (cx, cy), 95, 90, -1)
    cv2.circle(image, (cx - 23, cy - 18), 42, 140, -1)
    cv2.circle(image, (cx + 30, cy + 17), 30, 175, -1)
    cv2.circle(image, (cx, cy), 14, 210, -1)
    image = cv2.GaussianBlur(image, (9, 9), 0)
    noise = rng.normal(0, 12, image.shape)
    return np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)


def invalid_image(mode: str, seed: int) -> np.ndarray | None:
    image = good_image(seed)
    if mode == "blurred":
        return cv2.GaussianBlur(image, (51, 51), 0)
    if mode == "dark":
        return np.clip(image.astype(float) * 0.15, 0, 255).astype(np.uint8)
    if mode == "overexposed":
        return np.clip(image.astype(int) + 210, 0, 255).astype(np.uint8)
    if mode == "blank":
        return np.full((256, 256), 100 + seed % 60, dtype=np.uint8)
    if mode == "wrong_size":
        return cv2.resize(image, (64, 64))
    return None  # corrupted: handled as raw bytes


def run_benchmark(good_count: int = 800, per_failure: int = 40) -> dict:
    thresholds = QualityThresholds(expected_size=(256, 256))
    start = time.perf_counter()

    accepted = 0
    for seed in range(good_count):
        image = good_image(seed)
        if evaluate_quality(image, thresholds) == []:
            normalize(enhance_contrast(denoise(to_grayscale(image))))
            accepted += 1

    detected: dict[str, int] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in FAILURE_MODES:
            count = 0
            for i in range(per_failure):
                seed = 10_000 + i
                if mode == "corrupted":
                    path = Path(tmp) / f"corrupted_{i}.png"
                    path.write_bytes(b"not a real png file")
                    try:
                        load_image(path)
                    except ImageValidationError:
                        count += 1
                elif evaluate_quality(invalid_image(mode, seed), thresholds):
                    count += 1
            detected[mode] = count

    elapsed = time.perf_counter() - start
    invalid_total = per_failure * len(FAILURE_MODES)
    invalid_detected = sum(detected.values())
    return {
        "total_images": good_count + invalid_total,
        "good_images": good_count,
        "good_accepted": accepted,
        "good_acceptance_rate_percent": round(accepted / good_count * 100, 2),
        "invalid_images": invalid_total,
        "invalid_detected": invalid_detected,
        "invalid_detection_rate_percent": round(
            invalid_detected / invalid_total * 100, 2),
        "detected_by_mode": detected,
        "per_failure_mode": per_failure,
        "elapsed_seconds": round(elapsed, 2),
        "images_per_second": round((good_count + invalid_total) / elapsed, 1),
        "note": "Synthetic anonymised-style images generated programmatically; "
                "no patient data.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--good", type=int, default=800)
    parser.add_argument("--per-failure", type=int, default=40)
    parser.add_argument("--output-dir", default=str(ROOT / "reports"))
    args = parser.parse_args()

    result = run_benchmark(args.good, args.per_failure)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    lines = [
        "# Batch Benchmark Results",
        "",
        f"- Total synthetic images: **{result['total_images']}**",
        f"- Good images accepted: **{result['good_accepted']}/{result['good_images']}** "
        f"({result['good_acceptance_rate_percent']}%)",
        f"- Invalid images detected: **{result['invalid_detected']}/"
        f"{result['invalid_images']}** "
        f"({result['invalid_detection_rate_percent']}%)",
        f"- Time: {result['elapsed_seconds']} s "
        f"({result['images_per_second']} images/second)",
        "",
        "| Failure mode | Detected |",
        "|--------------|----------|",
    ]
    lines += [f"| {mode} | {count}/{result['per_failure_mode']} |"
              for mode, count in result["detected_by_mode"].items()]
    lines += ["", result["note"], ""]
    (output_dir / "benchmark_results.md").write_text(
        "\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
