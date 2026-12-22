"""Train a real-vs-AI face classifier on real photos and FLUX faces (SDXL is never used here).

Examples:
    uv run python train.py --model cnn                 # small CNN trained from scratch
    uv run python train.py --model resnet18 --augment  # fine-tune a pretrained ResNet-18 with augmentation

The model with the best validation ROC AUC is saved to results/<run name>/model.pt.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from common import FaceDataset, get_device, load_split, make_model, predict, to_model_input, train_transform

SETTINGS = {"cnn": {"lr": 1e-3, "epochs": 15}, "resnet18": {"lr": 1e-4, "epochs": 6}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=SETTINGS, default="resnet18")
    parser.add_argument("--augment", action="store_true", help="random crops, blur and JPEG compression")
    parser.add_argument("--epochs", type=int, help="default: 15 for cnn, 6 for resnet18")
    parser.add_argument("--seed", type=int, default=617)
    args = parser.parse_args()
    epochs = args.epochs or SETTINGS[args.model]["epochs"]
    run = args.model + ("_aug" if args.augment else "")
    out = Path("results") / run
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    train_data = FaceDataset(load_split("train"), train_transform(args.augment))
    val_data = FaceDataset(load_split("val"), to_model_input)
    val_labels = np.array([float(r["label"]) for r in val_data.rows])
    loader = torch.utils.data.DataLoader(train_data, batch_size=32, shuffle=True)
    print(f"Run {run}: {len(train_data)} training and {len(val_data)} validation images on {device}")

    model = make_model(args.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS[args.model]["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()  # the classes are balanced (2,000 real and 2,000 fake)

    history, best_auc = [], 0.0
    for epoch in range(1, epochs + 1):
        start = time.time()
        model.train()
        total_loss = 0.0
        for images, labels in loader:
            images, labels = images.to(device), labels.float().to(device)
            loss = loss_fn(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(labels)
        scheduler.step()

        scores = predict(model, val_data, device)
        val_auc = roc_auc_score(val_labels, scores)
        val_acc = ((scores >= 0.5) == val_labels).mean()
        history.append({"epoch": epoch, "train_loss": total_loss / len(train_data),
                        "val_auc": val_auc, "val_accuracy": val_acc})
        print(f"epoch {epoch:2d}  loss {history[-1]['train_loss']:.4f}  val AUC {val_auc:.4f}  "
              f"val acc {val_acc:.3f}  ({time.time() - start:.0f}s)", flush=True)
        if val_auc > best_auc:
            best_auc = val_auc
            weights = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save({"model": args.model, "weights": weights}, out / "model.pt")

    best = max(history, key=lambda h: h["val_auc"])
    (out / "history.json").write_text(json.dumps(
        {"run": run, "model": args.model, "augment": args.augment, "seed": args.seed,
         "best_epoch": best["epoch"], "history": history}, indent=2))
    print(f"Best epoch {best['epoch']} (val AUC {best['val_auc']:.4f}); saved {out / 'model.pt'}")


if __name__ == "__main__":
    main()
