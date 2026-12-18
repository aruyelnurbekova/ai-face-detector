"""Fit and compare PCA + logistic regression and a supervised PyTorch CNN."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import FaceCNN, as_tensor, pixels

SEED = 617


def load_images(rows, root, quality=None):
    images = []
    for row in rows:
        with Image.open(root / row["path"]) as image:
            images.append(pixels(image, quality=quality))
    return np.stack(images)


def pixel_vectors(images):
    return images.reshape(len(images), -1).astype(np.float32) / 255


def labels(rows):
    return np.array([int(row["label"]) for row in rows], dtype=np.int64)


@torch.inference_mode()
def cnn_scores(model, images, device):
    model.eval()
    batches = as_tensor(images).split(64)
    return torch.cat([model(batch.to(device)).flatten().sigmoid().cpu() for batch in batches]).numpy()


def score_report(y, scores):
    prediction = scores >= 0.5
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "n": len(y), "roc_auc": float(roc_auc_score(y, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "accuracy": float(accuracy_score(y, prediction)),
        "f1_synthetic": float(f1_score(y, prediction, zero_division=0)),
        "synthetic_recall": float(tp / (tp + fn)), "real_false_positive_rate": float(fp / (fp + tn)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def fit_cnn(train_images, y_train, val_images, y_val, epochs, device):
    torch.manual_seed(SEED)
    model = FaceCNN().to(device)
    loader = DataLoader(
        TensorDataset(as_tensor(train_images), torch.tensor(y_train, dtype=torch.float32)),
        batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(SEED),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        [sum(y_train == 0) / sum(y_train == 1)], device=device
    ))
    best_auc = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images).flatten(), targets)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(targets)
        validation = cnn_scores(model, val_images, device)
        auc = float(roc_auc_score(y_val, validation))
        history.append({"epoch": epoch, "train_loss": loss_sum / len(y_train), "validation_auc": auc})
        print(f"epoch {epoch:02d}: loss={history[-1]['train_loss']:.4f}, validation AUC={auc:.4f}", flush=True)
        if auc > best_auc:
            best_auc = auc
            best_epoch = epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_state, best_epoch, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs/reproduction"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")
    args.output.mkdir(parents=True, exist_ok=True)
    with Path("manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    train = [row for row in rows if row["split"] == "train"]
    val = [row for row in rows if row["split"] == "val"]
    seen = [row for row in rows if row["split"] == "seen"]
    unseen = [row for row in seen if row["label"] == "0"] + [row for row in rows if row["split"] == "unseen"]

    x_train, y_train = load_images(train, args.data), labels(train)
    x_val, y_val = load_images(val, args.data), labels(val)
    baseline = make_pipeline(
        StandardScaler(), PCA(n_components=50, svd_solver="randomized", random_state=SEED),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED),
    )
    baseline.fit(pixel_vectors(x_train), y_train)
    model, state, best_epoch, history = fit_cnn(x_train, y_train, x_val, y_val, args.epochs, device)
    torch.save(state, args.output / "face_cnn.pt")
    results = {
        "seed": SEED, "train_n": len(train), "validation_n": len(val),
        "best_epoch": best_epoch, "history": history, "evaluations": {},
    }
    predictions = []
    for test_name, test_rows in [("seen_flux", seen), ("unseen_sdxl", unseen)]:
        images, y = load_images(test_rows, args.data), labels(test_rows)
        scores = {
            "pca_logistic": baseline.predict_proba(pixel_vectors(images))[:, 1],
            "cnn": cnn_scores(model, images, device),
        }
        results["evaluations"][test_name] = {name: score_report(y, values) for name, values in scores.items()}
        for i, row in enumerate(test_rows):
            predictions.append({"evaluation": test_name, "path": row["path"], "source": row["source"],
                                "label": row["label"], **{name: float(values[i]) for name, values in scores.items()}})

    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    with (args.output / "predictions.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    print(json.dumps(results["evaluations"], indent=2), flush=True)


if __name__ == "__main__":
    main()
