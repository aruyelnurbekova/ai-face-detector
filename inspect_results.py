"""Generate plots from a completed training run, optionally testing JPEG quality 75."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_curve

from model import FaceCNN
from train import cnn_scores, labels, load_images, score_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--data", type=Path, help="Data root for the optional JPEG check.")
    args = parser.parse_args()
    metrics = json.loads((args.results / "metrics.json").read_text())
    with (args.results / "predictions.csv").open(newline="") as handle:
        predictions = list(csv.DictReader(handle))

    settings = [
        ("seen_flux", "Seen generators (FLUX)"),
        ("unseen_sdxl", "Unseen generator (SDXL)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharex=True, sharey=True, layout="constrained")
    for ax, (key, title) in zip(axes, settings):
        rows = [row for row in predictions if row["evaluation"] == key]
        for name, label, color in [("pca_logistic", "PCA + logistic", "#516a84"), ("cnn", "CNN", "#13745a")]:
            fpr, tpr, _ = roc_curve(labels(rows), [float(row[name]) for row in rows])
            auc = metrics["evaluations"][key][name]["roc_auc"]
            ax.plot(fpr, tpr, color=color, lw=2, label=f"{label} ({auc:.3f})")
        ax.plot([0, 1], [0, 1], color="#aaaaaa", linestyle="--", linewidth=1)
        ax.set(title=title, xlabel="Real-photo false positive rate", xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.17)
    axes[0].set_ylabel("Synthetic-face recall")
    fig.savefig(args.results / "roc.png", dpi=180)
    plt.close(fig)

    history = metrics["history"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained")
    for ax, metric, title in zip(
        axes, ("train_loss", "validation_auc"), ("Training loss", "Validation ROC AUC")
    ):
        ax.plot([row["epoch"] for row in history], [row[metric] for row in history],
                marker="o", color="#13745a")
        ax.axvline(metrics["best_epoch"], color="#516a84", linestyle="--", linewidth=1)
        ax.set(xlabel="Epoch", ylabel=title, xticks=[row["epoch"] for row in history])
        ax.grid(alpha=0.17)
    fig.savefig(args.results / "training.png", dpi=180)
    plt.close(fig)

    if args.data:
        torch.set_num_threads(4)
        model = FaceCNN()
        model.load_state_dict(torch.load(args.results / "face_cnn.pt", weights_only=True, map_location="cpu"))
        checks = {}
        for key, _ in settings:
            rows = [row for row in predictions if row["evaluation"] == key]
            images = load_images(rows, args.data, quality=75)
            checks[key] = score_report(labels(rows), cnn_scores(model, images, torch.device("cpu")))
        (args.results / "jpeg_quality_75.json").write_text(json.dumps(checks, indent=2) + "\n")
        print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
