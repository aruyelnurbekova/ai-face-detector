"""Run the trained CNN on a local face image."""
import argparse
from pathlib import Path

from PIL import Image
import torch
from model import FaceCNN, as_tensor, pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("results/face_cnn.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = FaceCNN()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
    model.eval()
    with Image.open(args.image) as image, torch.inference_mode():
        score = float(model(as_tensor(pixels(image)[None])).sigmoid().item())
    decision = "synthetic" if score >= 0.5 else "real"
    print(f"Model score for synthetic: {score:.3f}")
    print(f"Decision at threshold 0.50: {decision}")


if __name__ == "__main__":
    main()
