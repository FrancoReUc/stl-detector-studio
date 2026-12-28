"""Plot docs/training_curves.png from a finished job: python scripts/make_figures.py [JOB_DIR]."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

# Okabe-Ito colours; marker and line style repeat the identity for colour-blind readers.
METRICS = [("metrics/precision(M)", "Precision", "#0072B2", "o", "-"),
           ("metrics/recall(M)", "Recall", "#E69F00", "s", "--"),
           ("metrics/mAP50(M)", "mAP50", "#56B4E9", "^", ":"),
           ("metrics/mAP50-95(M)", "mAP50-95", "#CC79A7", "D", "-")]
LOSSES = [("train/box_loss", "Box", "#0072B2", "o", "-"),
          ("train/seg_loss", "Segmentation", "#D55E00", "s", "--"),
          ("train/cls_loss", "Classification", "#CC79A7", "^", "-.")]


def panel(axis, rows, series, title):
    epochs = [int(row["epoch"]) for row in rows]
    for column, label, color, marker, style in series:
        axis.plot(epochs, [float(row[column]) for row in rows], label=label, color=color, marker=marker,
                  linestyle=style, linewidth=2, markersize=5)
    axis.set_title(title, loc="left")
    axis.set_xlabel("Epoch")
    axis.set_xticks([1, *range(5, epochs[-1] + 1, 5)])
    axis.grid(color="#e4e4e4", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def main():
    job = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "example"
    status = json.loads((job / "status.json").read_text())
    results = job / "results.csv" if (job / "results.csv").is_file() else job / "runs" / "train" / "results.csv"
    with results.open() as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != status["epochs"]:
        raise SystemExit(f"results.csv has {len(rows)} epochs, status.json says {status['epochs']}")
    plt.rcParams.update({"font.size": 13, "axes.titlesize": 15})
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="white")
    panel(left, rows, METRICS, "Validation mask metrics")
    panel(right, rows, LOSSES, "Training loss")
    left.set_ylim(0.6, 1.01)
    right.set_ylim(bottom=0)
    left.legend(loc="lower right", frameon=False)
    right.legend(loc="upper right", frameon=False)
    figure.tight_layout(w_pad=3)
    figure.savefig(ROOT / "docs" / "training_curves.png", dpi=130)


if __name__ == "__main__":
    main()
