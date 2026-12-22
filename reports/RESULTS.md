# Results

Verified run on 22 December 2026 (Python 3.12, OpenCV, NumPy, pytest).

## Automated tests

**42 passed, 0 failed** — full output in
[`pytest_results.txt`](pytest_results.txt), screenshot:
[`images/test_results.png`](images/test_results.png).

![pytest results](images/test_results.png)

There is a dedicated test case for each image-quality failure:
missing file, unsupported format, corrupted file, wrong size,
blurred, too dark, overexposed and blank — plus pipeline, batch
reporting and processing tests. Extended tests cover custom
quality thresholds, supported file formats, CLI exit codes, batch
edge cases and the benchmark script.

## Batch benchmark (1,000+ images)

[`benchmark_results.md`](benchmark_results.md): **1,040 synthetic
anonymised-style images** processed in 6.09 s (170.6 images/second).
800/800 good images accepted; **240/240 predefined invalid images
detected (100%)** — 40 each of blurred, dark, overexposed, blank,
wrong-size and corrupted.

## Sample input / output

![Sample input and processed output](images/input_output.png)

| Metric | Before | After |
|--------|--------|-------|
| Size | 256 x 256 | 256 x 256 |
| Mean intensity | 63.745 | 81.515 |
| Contrast (intensity std) | 45.524 | 49.378 |
| Sharpness (Laplacian variance) | 2868.321 | 1093.098 |

Contrast increased after enhancement. Laplacian variance decreased
because the median filter removed high-frequency noise, which is the
expected effect of denoising. Full report:
[`processed_scan_report.json`](processed_scan_report.json).

## Batch run on sample data

**7 images: 1 accepted, 6 rejected**, each with a clear reason
([`batch/failed_cases.md`](batch/failed_cases.md)):

![Quality-gate failure examples](images/failure_examples.png)

- `blank_scan.png` — blank image
- `blurred_scan.png` — blurred (sharpness 1.119 < 20.0)
- `corrupted_scan.png` — could not decode (corrupted)
- `dark_scan.png` — too dark (mean intensity 9.091 < 20.0)
- `overexposed_scan.png` — overexposed (mean intensity 246.166 > 235.0)
- `wrong_size_scan.png` — wrong size (expected 256x256, got 64x64)

## Docker and GitHub Actions

The `Dockerfile` and `.github/workflows/tests.yml` are included.
GitHub Actions runs pytest, the batch demo, and a Docker build/run
on every push; the workflow badge in the README becomes live after
the first push. The Docker build was not run in this environment
(no Docker available here), so its first verification is the
GitHub Actions `docker` job or a local `docker build`.

## Reproduce

```bash
pip install -r requirements.txt
python sample_data/generate_samples.py
PYTHONPATH=src python -m image_quality_pipeline.cli \
    sample_data/good_scan.png reports/processed_scan.png
PYTHONPATH=src python -m image_quality_pipeline.cli \
    --batch sample_data reports/batch --expected-size 256 256
python -m pytest -v
```
