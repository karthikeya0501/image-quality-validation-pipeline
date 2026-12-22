import json

import cv2
import numpy as np

from image_quality_pipeline.pipeline import process_batch, process_image
from image_quality_pipeline.validation import QualityThresholds
from test_quality_gate import good_image, save


def test_pipeline_accepts_and_enhances_good_image(tmp_path):
    path = save(tmp_path, "good.png", good_image())
    output = tmp_path / "out" / "processed.png"
    report = process_image(path, output)
    assert report["accepted"] is True
    assert output.is_file()
    assert (tmp_path / "out" / "processed_report.json").is_file()
    # Contrast does not get worse after enhancement.
    assert (report["quality_after"]["contrast"]
            >= report["quality_before"]["contrast"])


def test_batch_reports_each_failed_case_with_reason(tmp_path):
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    save(input_dir, "good.png", good_image())
    save(input_dir, "blurred.png", cv2.GaussianBlur(good_image(), (51, 51), 0))
    save(input_dir, "blank.png", np.full((256, 256), 128, dtype=np.uint8))
    (input_dir / "corrupted.png").write_bytes(b"not a png")

    batch = process_batch(input_dir, tmp_path / "out",
                          thresholds=QualityThresholds(expected_size=(256, 256)))
    assert batch["total"] == 4
    assert [a["file"] for a in batch["accepted"]] == ["good.png"]
    failed = {f["file"]: f["reasons"] for f in batch["failed"]}
    assert any("blurred" in r for r in failed["blurred.png"])
    assert any("blank" in r for r in failed["blank.png"])
    assert failed["corrupted.png"]

    failed_json = json.loads((tmp_path / "out" / "failed_cases.json").read_text())
    assert len(failed_json) == 3
    assert "blurred.png" in (tmp_path / "out" / "failed_cases.md").read_text()
