"""Web demo: upload a face photo and see how likely each model thinks it is AI-generated.

    uv run python app.py        # then open http://127.0.0.1:7860 in a browser

Works with the trained models in results/; the dataset is not needed.
"""
import pickle
from pathlib import Path

import gradio as gr
import matplotlib
import numpy as np
from PIL import Image, ImageOps

from baseline import pixel_vector
from common import grad_cam, load_model
from evaluate import DEMO_MODEL, MODELS

RESULTS = Path("results")
networks = {run: load_model(RESULTS / run / "model.pt") for run in MODELS
            if (RESULTS / run / "model.pt").exists()}
with open(RESULTS / "baseline/model.pkl", "rb") as f:
    baseline = pickle.load(f)


def square(image):
    """Center-crop to a square and resize to 256 x 256, like the training images."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.fit(image, (256, 256), Image.Resampling.LANCZOS)


def analyse(image):
    if image is None:
        return "Upload a photo first.", None
    image = square(image)
    scores = {MODELS["baseline"][0]: float(baseline.predict_proba(pixel_vector(image)[None])[0, 1])}
    heat_map = None
    for run, model in networks.items():
        score, cam = grad_cam(model, image)
        scores[MODELS[run][0]] = score
        if run == DEMO_MODEL:
            colored = (matplotlib.colormaps["inferno"](cam)[..., :3] * 255).astype(np.uint8)
            heat_map = Image.blend(image, Image.fromarray(colored), alpha=0.5)
    table = ["| Model | P(AI-generated) | Verdict |", "|---|---:|---|"]
    table += [f"| {name} | {p:.1%} | {'AI-generated' if p >= 0.5 else 'real'} |" for name, p in scores.items()]
    return "\n".join(table), heat_map


with gr.Blocks(title="AI face detector", analytics_enabled=False) as demo:
    gr.Markdown("# Is this face real or AI-generated?\n"
                "Each model gives the probability that the face was made by an image generator "
                "(trained on real FFHQ photos vs FLUX faces). Works best on square, face-centred portraits.")
    with gr.Tab("Try a photo"):
        with gr.Row():
            with gr.Column():
                image_in = gr.Image(type="pil", label="Face photo")
                button = gr.Button("Analyse", variant="primary")
                examples = sorted(str(p) for p in Path("examples").glob("*.jpg"))
                gr.Examples(examples, inputs=image_in, label="Test images (file name = true source)")
            with gr.Column():
                scores_out = gr.Markdown("Upload a photo or click a test image, then press Analyse.")
                cam_out = gr.Image(label=f"Grad-CAM of {MODELS[DEMO_MODEL][0]}: regions that raised the AI score")
        button.click(analyse, image_in, [scores_out, cam_out])
        image_in.upload(analyse, image_in, [scores_out, cam_out])
    with gr.Tab("Results"):
        gr.Markdown((RESULTS / "metrics.md").read_text())
        for name in ["accuracy.png", "roc.png", "training_curves.png", "grad_cam.png"]:
            if (RESULTS / name).exists():
                gr.Image(str(RESULTS / name), label=name)

if __name__ == "__main__":
    demo.launch()
