"""Generate the README/report images from the real sample data.

Run after generating samples and running the pipeline/tests:
    python tools/generate_images.py
Requires matplotlib (only for image generation, not for the pipeline).
"""
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "reports" / "images"


def load_gray(path: Path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def before_after() -> None:
    report = json.loads((ROOT / "reports" / "processed_scan_report.json").read_text())
    before = report["quality_before"]
    after = report["quality_after"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, path, title, metrics in [
        (axes[0], ROOT / "sample_data" / "good_scan.png",
         "Sample input (synthetic)", before),
        (axes[1], ROOT / "reports" / "processed_scan.png",
         "Processed output: denoise + CLAHE + normalise", after),
    ]:
        ax.imshow(load_gray(path), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(
            f"mean {metrics['mean_intensity']}   "
            f"contrast {metrics['contrast']}   "
            f"sharpness {metrics['sharpness_laplacian_variance']}",
            fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Image Quality Validation Pipeline — Input / Output",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(IMAGES / "input_output.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def failure_examples() -> None:
    cases = [
        ("blurred_scan.png", "REJECTED: blurred"),
        ("dark_scan.png", "REJECTED: too dark"),
        ("overexposed_scan.png", "REJECTED: overexposed"),
        ("blank_scan.png", "REJECTED: blank"),
        ("wrong_size_scan.png", "REJECTED: wrong size (64x64)"),
        (None, "REJECTED: corrupted file"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
    for ax, (name, title) in zip(axes.flat, cases):
        if name is None:
            ax.imshow(np.full((256, 256), 40, dtype=np.uint8),
                      cmap="gray", vmin=0, vmax=255)
            ax.text(128, 128, "X", ha="center", va="center",
                    fontsize=72, color="#ef4444", fontweight="bold")
            ax.text(128, 205, "cannot decode", ha="center",
                    fontsize=11, color="white")
        else:
            image = load_gray(ROOT / "sample_data" / name)
            if image.shape != (256, 256):
                image = cv2.resize(image, (256, 256),
                                   interpolation=cv2.INTER_NEAREST)
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#b91c1c")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Quality-gate failure examples — each rejected with a clear reason",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(IMAGES / "failure_examples.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def terminal_screenshot(text: str, title: str, filename: str) -> None:
    lines = text.rstrip("\n").split("\n")
    height = 0.42 * len(lines) + 1.1
    fig, ax = plt.subplots(figsize=(11.5, height))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, height)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.05, 0.05), 11.4, height - 0.1,
        boxstyle="round,pad=0.05,rounding_size=0.15",
        facecolor="#0f172a", edgecolor="#334155", linewidth=1.5))
    for i, colour in enumerate(["#ef4444", "#f59e0b", "#22c55e"]):
        ax.add_patch(plt.Circle((0.45 + i * 0.42, height - 0.42), 0.13,
                                color=colour))
    ax.text(5.75, height - 0.42, title, ha="center", va="center",
            color="#e2e8f0", fontsize=11, fontweight="bold")
    for i, line in enumerate(lines):
        colour = "#86efac" if "PASSED" in line or "passed" in line else "#e2e8f0"
        ax.text(0.4, height - 1.0 - i * 0.42, line, ha="left", va="center",
                color=colour, fontsize=10, family="monospace")
    fig.savefig(IMAGES / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    before_after()
    failure_examples()
    pytest_text = (ROOT / "reports" / "pytest_results.txt").read_text()
    lines = [line for line in pytest_text.splitlines()
             if "PASSED" in line or "passed" in line]
    terminal_screenshot("$ python -m pytest -v\n" + "\n".join(lines),
                        "pytest results", "test_results.png")
    print(f"Images written to {IMAGES}")


if __name__ == "__main__":
    main()
