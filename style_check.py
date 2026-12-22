"""Sanity check: how far do ten simple photo statistics get?

    uv run python style_check.py

Fits logistic regression on colour averages, colour spread, sharpness and background
variation. If this already separates real from AI faces, part of what the other models
learn is the overall "look" of each dataset rather than generator artefacts.
"""
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import DATA, load_split, test_sets


def statistics(rows):
    features = []
    for row in rows:
        a = np.asarray(Image.open(DATA / row["path"]).convert("RGB").resize((64, 64)), dtype=np.float32) / 255
        gray = a.mean(axis=2)
        sharpness = np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()
        top_and_bottom = np.concatenate([a[:8], a[-8:]]).reshape(-1, 3)  # mostly background
        features.append([*a.mean(axis=(0, 1)), *a.std(axis=(0, 1)), sharpness, *top_and_bottom.std(axis=0)])
    return np.array(features)


def main():
    train = load_split("train")
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    model.fit(statistics(train), [int(r["label"]) for r in train])
    for name, rows in test_sets().items():
        labels = np.array([int(r["label"]) for r in rows])
        scores = model.predict_proba(statistics(rows))[:, 1]
        print(f"{name}: ROC AUC {roc_auc_score(labels, scores):.3f}, "
              f"accuracy {((scores >= 0.5) == labels).mean():.1%}")


if __name__ == "__main__":
    main()
