"""Pipeline: validate -> quality gate -> enhance/denoise -> report.

Single-image mode raises a specific exception for every failure.
Batch mode never crashes on a bad file: it records each rejected
image with its reason in a failed-cases report.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import cv2

from .exceptions import ImageValidationError, QualityRejectedError
from .processing import denoise, enhance_contrast, normalize, to_grayscale
from .validation import (
    SUPPORTED_EXTENSIONS,
    QualityThresholds,
    assess_quality,
    evaluate_quality,
    load_image,
)

logger = logging.getLogger(__name__)


def process_image(
    input_path: str | Path,
    output_path: str | Path,
    *,
    thresholds: QualityThresholds | None = None,
) -> dict:
    """Validate, quality-check and enhance one image.

    Raises ImageValidationError subclasses for missing, unsupported,
    corrupted or wrongly sized files, and QualityRejectedError (with
    reasons) for blank, blurred, too dark or overexposed images.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    image = load_image(input_path)
    reasons = evaluate_quality(image, thresholds)
    if reasons:
        raise QualityRejectedError(reasons)

    before = assess_quality(image)
    result = normalize(enhance_contrast(denoise(to_grayscale(image))))
    after = assess_quality(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result):
        raise OSError(f"Could not write output image: {output_path}")

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "accepted": True,
        "steps": ["grayscale", "denoise:median", "clahe", "normalize"],
        "quality_before": before.to_dict(),
        "quality_after": after.to_dict(),
    }
    report_path = output_path.with_name(output_path.stem + "_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Accepted and processed %s -> %s", input_path, output_path)
    return report


def process_batch(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    thresholds: QualityThresholds | None = None,
) -> dict:
    """Process every image in a folder; report accepted and failed cases.

    Writes processed images plus ``batch_report.json``,
    ``failed_cases.json`` and ``failed_cases.md`` into *output_dir*.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    accepted: list[dict] = []
    failed: list[dict] = []
    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue  # not an image file (e.g. a script or README): skip
        try:
            report = process_image(path, output_dir / path.name, thresholds=thresholds)
        except QualityRejectedError as exc:
            failed.append({"file": path.name, "reasons": exc.reasons})
            logger.warning("Rejected %s: %s", path.name, exc.reasons)
        except ImageValidationError as exc:
            failed.append({"file": path.name, "reasons": [str(exc)]})
            logger.warning("Rejected %s: %s", path.name, exc)
        else:
            accepted.append({"file": path.name, "output": report["output"]})

    batch = {
        "input_dir": str(input_dir),
        "total": len(accepted) + len(failed),
        "accepted": accepted,
        "failed": failed,
    }
    (output_dir / "batch_report.json").write_text(
        json.dumps(batch, indent=2), encoding="utf-8")
    (output_dir / "failed_cases.json").write_text(
        json.dumps(failed, indent=2), encoding="utf-8")

    lines = ["# Failed Cases Report", "",
             f"Total: {batch['total']}  |  Accepted: {len(accepted)}  |  "
             f"Failed: {len(failed)}", ""]
    if not failed:
        lines.append("No failed cases.")
    for case in failed:
        lines.append(f"## {case['file']}")
        lines += [f"- {reason}" for reason in case["reasons"]]
        lines.append("")
    (output_dir / "failed_cases.md").write_text(
        "\n".join(lines), encoding="utf-8")
    return batch
