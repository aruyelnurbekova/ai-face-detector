"""Evaluate every trained model on the two test sets: clean, heavily JPEG-compressed and blurred.

    uv run python evaluate.py

Writes results/metrics.csv, results/metrics.md, results/predictions.csv and the figures in results/.
"""
import csv
import json
import pickle
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, roc_curve

from baseline import pixel_matrix
from common import (DATA, DISTORTIONS, FaceDataset, get_device, grad_cam, load_model, predict, test_sets,
                    to_model_input)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = Path("results")
MODELS = {  # run folder: (name in tables, line color)
    "baseline": ("PCA + logistic regression", "#666666"),
    "cnn": ("Small CNN", "#257de0"),
    "cnn_aug": ("Small CNN + augmentation", "#f47230"),
    "resnet18": ("ResNet-18", "#00b894"),
    "resnet18_aug": ("ResNet-18 + augmentation", "#f2a600"),
}
DEMO_MODEL = "resnet18_aug"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def score_images(run, rows, distortion):
    if run == "baseline":
        with open(RESULTS / "baseline/model.pkl", "rb") as f:
            return pickle.load(f).predict_proba(pixel_matrix(rows, distortion))[:, 1]
    model = load_model(RESULTS / run / "model.pt")
    return predict(model, FaceDataset(rows, to_model_input, distortion), get_device())


def metrics(labels, scores):
    decisions = scores >= 0.5
    return {"accuracy": (decisions == labels).mean(),
            "auc": roc_auc_score(labels, scores),
            "fake_caught": decisions[labels == 1].mean(),  # share of AI faces flagged
            "real_flagged": decisions[labels == 0].mean()}  # share of real photos wrongly flagged


def main():
    # history.json is written when a training run finishes, so unfinished runs are skipped
    runs = [r for r in MODELS if (RESULTS / r / ("model.pkl" if r == "baseline" else "history.json")).exists()]
    table, predictions, roc_data = [], [], {}
    for test_name, rows in test_sets().items():
        labels = np.array([int(r["label"]) for r in rows])
        for condition, distortion in DISTORTIONS.items():
            for run in runs:
                scores = score_images(run, rows, distortion)
                table.append({"test_set": test_name, "condition": condition, "model": MODELS[run][0],
                              **{k: round(float(v), 4) for k, v in metrics(labels, scores).items()}})
                print(table[-1], flush=True)
                if condition == "clean":
                    roc_data[test_name, run] = roc_curve(labels, scores)[:2]
                    for row, score in zip(rows, scores):
                        predictions.append({"test_set": test_name, "path": row["path"], "source": row["source"],
                                            "label": row["label"], "model": run, "score": round(float(score), 4)})

    with open(RESULTS / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with open(RESULTS / "predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    columns = [(t, c) for t in test_sets() for c in DISTORTIONS]
    lines = []
    for metric, title in [("accuracy", "Accuracy at threshold 0.5"), ("auc", "ROC AUC"),
                          ("fake_caught", "AI faces caught"), ("real_flagged", "Real photos wrongly flagged")]:
        lines += [f"**{title}**", "", "| Model | " + " | ".join(f"{t}, {c}" for t, c in columns) + " |",
                  "|---|" + "---:|" * len(columns)]
        for run in runs:
            values = [next(r[metric] for r in table if (r["test_set"], r["condition"], r["model"]) ==
                           (t, c, MODELS[run][0])) for t, c in columns]
            lines.append(f"| {MODELS[run][0]} | " +
                         " | ".join(f"{v:.3f}" if metric == "auc" else f"{v:.1%}" for v in values) + " |")
        lines.append("")
    (RESULTS / "metrics.md").write_text("\n".join(lines) + "\n")

    plot_roc(runs, roc_data)
    plot_accuracy(runs, table)
    plot_training(runs)
    if DEMO_MODEL in runs:
        plot_grad_cam(load_model(RESULTS / DEMO_MODEL / "model.pt"))
    print("Saved tables and figures in results/")


def plot_roc(runs, roc_data):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True, layout="constrained")
    for ax, test_name in zip(axes, test_sets()):
        for run in runs:
            fpr, tpr = roc_data[test_name, run]
            ax.plot(fpr, tpr, lw=2, color=MODELS[run][1], label=MODELS[run][0],
                    linestyle="--" if run == "baseline" else "-")
        ax.set(title=test_name, xlabel="Real photos wrongly flagged (false positive rate)",
               xlim=(0, 0.2), ylim=(0.6, 1.005))  # zoomed in: all curves are near the top-left corner
        ax.grid(color="#e7e7e7", lw=0.8)
    axes[0].set_ylabel("AI faces caught (true positive rate)")
    axes[1].legend(loc="lower right", frameon=False)
    fig.savefig(RESULTS / "roc.png", dpi=200)
    plt.close(fig)


def plot_accuracy(runs, table):
    groups = [(t, c) for t in test_sets() for c in DISTORTIONS]
    width = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    for i, run in enumerate(runs):
        values = [next(r["accuracy"] for r in table if (r["test_set"], r["condition"], r["model"]) ==
                       (t, c, MODELS[run][0])) for t, c in groups]
        x = np.arange(len(groups)) + (i - (len(runs) - 1) / 2) * width
        ax.bar(x, values, width * 0.9, color=MODELS[run][1], label=MODELS[run][0])
    ax.set_xticks(np.arange(len(groups)), [f"{t}\n{c}" for t, c in groups])
    ax.set(ylabel="Accuracy (threshold 0.5)", ylim=(0.4, 1.0))
    ax.axhline(0.5, color="#c2c2c2", lw=1, linestyle=":")
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(RESULTS / "accuracy.png", dpi=200)
    plt.close(fig)


def plot_training(runs):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    for run in runs:
        if run == "baseline":
            continue
        history = json.loads((RESULTS / run / "history.json").read_text())["history"]
        epochs = [h["epoch"] for h in history]
        axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", ms=4, lw=2, color=MODELS[run][1])
        axes[1].plot(epochs, [h["val_auc"] for h in history], marker="o", ms=4, lw=2, color=MODELS[run][1],
                     label=MODELS[run][0])
    axes[0].set(xlabel="Epoch", ylabel="Training loss")
    axes[1].set(xlabel="Epoch", ylabel="Validation ROC AUC (real vs FLUX)")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(color="#e7e7e7", lw=0.8)
    fig.savefig(RESULTS / "training_curves.png", dpi=200)
    plt.close(fig)


def plot_grad_cam(model):
    """Two test images per source with the regions that pushed the model towards 'AI-generated'."""
    rows = test_sets()["FLUX (seen)"] + test_sets()["SDXL (unseen)"]
    picks = [r for source in ("real", "flux_dev", "flux_pro", "sdxl")
             for r in [x for x in rows if x["source"] == source][::200][:2]]
    fig, axes = plt.subplots(2, len(picks), figsize=(2 * len(picks), 4.3), layout="constrained")
    for i, row in enumerate(picks):
        image = Image.open(DATA / row["path"]).convert("RGB")
        score, cam = grad_cam(model, image)
        axes[0, i].imshow(image)
        axes[0, i].set_title(f"{row['source']}\nP(AI) = {score:.2f}", fontsize=8)
        axes[1, i].imshow(image)
        axes[1, i].imshow(cam, cmap="inferno", alpha=0.5)
        for ax in axes[:, i]:
            ax.axis("off")
    fig.savefig(RESULTS / "grad_cam.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main()
