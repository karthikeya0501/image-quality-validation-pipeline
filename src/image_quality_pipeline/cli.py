"""Command-line interface.

Single image:
    python -m image_quality_pipeline.cli sample_data/good_scan.png reports/processed.png
Batch (writes a failed-cases report):
    python -m image_quality_pipeline.cli --batch sample_data reports/batch --expected-size 256 256
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .exceptions import ImageValidationError
from .pipeline import process_batch, process_image
from .validation import QualityThresholds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, quality-check and enhance medical-style images.")
    parser.add_argument("input", help="Input image, or input folder with --batch")
    parser.add_argument("output", help="Output image, or output folder with --batch")
    parser.add_argument("--batch", action="store_true",
                        help="Process a whole folder and report failed cases")
    parser.add_argument("--expected-size", nargs=2, type=int,
                        metavar=("WIDTH", "HEIGHT"),
                        help="Reject images that are not exactly this size")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    thresholds = QualityThresholds(
        expected_size=tuple(args.expected_size) if args.expected_size else None)

    if args.batch:
        batch = process_batch(args.input, args.output, thresholds=thresholds)
        print(json.dumps(
            {"total": batch["total"], "accepted": len(batch["accepted"]),
             "failed": len(batch["failed"])}, indent=2))
        return 0

    try:
        report = process_image(args.input, args.output, thresholds=thresholds)
    except ImageValidationError as exc:
        print(f"Rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
