# Detecting AI-generated faces, and testing on a generator the model never saw

Deep learning final project (individual), Fall 2026 — Aruyel Nurbekova.

**Question.** Can a neural network trained to tell real face photos from faces made by one image generator (FLUX) still spot faces from a different generator (Stable Diffusion XL) that it never saw? Do the results survive heavy JPEG compression and blur? And does deep learning beat a simple non-deep baseline?

**Models** (all trained on the same 4,000 images: 2,000 real, 2,000 FLUX):

| Model | What it is |
|---|---|
| PCA + logistic regression | Non-deep-learning baseline on raw 64×64 pixels |
| Small CNN | 4 convolution blocks (0.4 M parameters), trained from scratch in PyTorch |
| ResNet-18 | ImageNet-pretrained ResNet-18 (11 M parameters), fully fine-tuned |
| … + augmentation | Same models trained with random crops, blur and JPEG compression |

![Demo](results/demo_screenshot.png)

## Main results

Accuracy at threshold 0.5. Each test set has 500 real and 500 AI faces. Full tables are in [`results/metrics.md`](results/metrics.md).

| Model | FLUX (seen generator) | SDXL (unseen generator) | SDXL, JPEG quality 20 | SDXL, blurred |
|---|---:|---:|---:|---:|
| PCA + logistic regression | 96.9% | 96.6% | 96.7% | 96.8% |
| Small CNN | 99.2% | 88.4% | 89.2% | 80.8% |
| Small CNN + augmentation | 98.8% | 87.6% | 88.6% | 81.7% |
| ResNet-18 | **100.0%** | **98.4%** | **97.4%** | **98.5%** |
| ResNet-18 + augmentation | **100.0%** | 98.0% | 95.9% | 97.8% |

* The pretrained ResNet-18 is the only model that is both near-perfect on FLUX and stays at about 98% on the unseen generator.
* The small CNN trained from scratch is excellent on FLUX but misses about a quarter of SDXL faces: it learned FLUX-specific cues.
* The pixel baseline is surprisingly strong (97%) and transfers well. [`style_check.py`](style_check.py) shows that just 10 simple colour and sharpness statistics reach 0.93 ROC AUC on FLUX and 0.87 on SDXL. Part of the signal is the overall "look" of the datasets (lighting, background blur), not only generator artefacts.
* Augmentation did not improve accuracy. It reduced false alarms on blurred real photos for ResNet-18 (2.6% → 0.4%).

Figures: [`accuracy.png`](results/accuracy.png), [`roc.png`](results/roc.png), [`training_curves.png`](results/training_curves.png), [`grad_cam.png`](results/grad_cam.png).

## Quick start: run the demo (no dataset needed)

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. In a terminal, inside this folder:

```bash
uv sync
```

```bash
uv run python app.py
```

3. Open http://127.0.0.1:7860. Upload a face photo or click one of the eight test images (the file name gives the true source). The table shows each model's probability that the face is AI-generated. The heat map (Grad-CAM) shows the regions that raised the ResNet-18 score. The *Results* tab shows the tables and figures.

## Reproduce everything

```bash
uv run python download_data.py
```
Downloads the 6,500 sampled images (about 0.7 GB read from the 13 GB Kaggle archive, about 3 minutes) into `data/`. No Kaggle account is needed. If the download fails, download the archive from the Kaggle link below and run `uv run python download_data.py --archive path/to/archive.zip`.

```bash
uv run python baseline.py
uv run python train.py --model cnn
uv run python train.py --model cnn --augment
uv run python train.py --model resnet18
uv run python train.py --model resnet18 --augment
uv run python evaluate.py
uv run python style_check.py
```

Training uses a GPU (CUDA or Apple MPS) when one is available. On a 4-core CPU each epoch takes about 1 minute: about 15 minutes per small CNN run and 6 minutes per ResNet-18 run. `evaluate.py` rewrites the tables and figures in `results/`. Numbers can differ slightly between computers.

## Data and splits

| Split | Real (FFHQ) | FLUX.1-dev | FLUX.1-pro | SDXL |
|---|---:|---:|---:|---:|
| train | 2,000 | 1,000 | 1,000 | – |
| validation | 500 | 250 | 250 | – |
| test | 500 | 250 | 250 | 500 |

* Images are sampled in runs of 50 consecutive files (seed 617), and a run never crosses splits. This keeps near-identical neighbouring images out of different splits.
* The real photos are 256×256 and the AI images 1024×1024, so every image is resized to 256×256 before anything else. Otherwise image size alone would give the answer away. Models see 128×128 inputs (the baseline 64×64).
* SDXL images are used **only** for testing. Model selection uses the validation AUC on real vs FLUX.
* `splits.csv` lists every image, its split and its path in the Kaggle archive.

## Files

| File | Purpose |
|---|---|
| `download_data.py` | Downloads and resizes the fixed sample and writes `splits.csv` |
| `common.py` | Dataset, transforms, distortions, the two networks, Grad-CAM |
| `baseline.py` | PCA + logistic regression baseline |
| `train.py` | Trains one network (`--model cnn/resnet18`, `--augment`) |
| `evaluate.py` | Scores all models on both test sets under 3 conditions; writes tables and figures |
| `style_check.py` | 10-feature sanity check for dataset "look" differences |
| `app.py` | Gradio web demo |
| `results/` | Trained models, metrics, predictions, figures and the training log |
| `examples/` | Eight test images for the demo |

## Limitations

* Only one real-photo source (FFHQ) and three generators. Results for other generators (Midjourney, DALL·E, Gemini, …) or for real social-media photos are unknown.
* The datasets differ in style (lighting, framing, background), so part of what all models detect is dataset style.
* One random seed and 500 AI faces per test set. Differences of about 1 percentage point are within noise.
* The score is not calibrated, and the model expects a square, face-centred portrait.

## Data sources and references

* Patel, S. *130K Real vs Fake Face* (version 1). Kaggle. https://www.kaggle.com/datasets/shreyanshpatel1/130k-real-vs-fake-face
* Karras, T., Laine, S., Aila, T. *A Style-Based Generator Architecture for Generative Adversarial Networks* (FFHQ dataset). CVPR 2019. https://github.com/NVlabs/ffhq-dataset
* Black Forest Labs. *FLUX.1* [dev] and [pro]. https://github.com/black-forest-labs/flux
* Podell, D. et al. *SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis*. arXiv:2307.01952, 2023.
* He, K. et al. *Deep Residual Learning for Image Recognition*. CVPR 2016.
* Selvaraju, R. R. et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV 2017.

Code was written with the help of coding agents (OpenAI Codex for a first prototype, Claude Code for the final version). The git history shows the iterations.
