"""Non-deep-learning baseline: PCA on raw pixels followed by logistic regression.

    uv run python baseline.py

Uses the same training images as the neural networks; saves results/baseline/model.pkl.
"""
import pickle
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import load_split, open_image

PIXELS = 64  # 64 x 64 x 3 = 12,288 numbers per image


def pixel_vector(image):
    """Flattened pixel values (0-1) of one PIL image."""
    return np.asarray(image.resize((PIXELS, PIXELS)), dtype=np.float32).ravel() / 255


def pixel_matrix(rows, distortion=None):
    return np.stack([pixel_vector(open_image(row, distortion)) for row in rows])


def main():
    train, val = load_split("train"), load_split("val")
    model = make_pipeline(StandardScaler(), PCA(n_components=100, random_state=617),
                          LogisticRegression(max_iter=2000))
    model.fit(pixel_matrix(train), [int(r["label"]) for r in train])
    scores = model.predict_proba(pixel_matrix(val))[:, 1]
    labels = np.array([int(r["label"]) for r in val])
    print(f"Validation AUC {roc_auc_score(labels, scores):.4f}, "
          f"accuracy {((scores >= 0.5) == labels).mean():.3f}")
    out = Path("results/baseline")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as f:
        pickle.dump(model, f)


if __name__ == "__main__":
    main()
