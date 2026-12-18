# Detecting AI-generated faces across image generators

Individual APANPS5910 Deep Learning project for Aruyel Nurbekova. A four-block PyTorch CNN and a PCA + logistic regression baseline are trained on FFHQ photos and FLUX faces. Both are evaluated on held-out FLUX images and on SDXL, which is excluded from training and validation. The prior Applied Machine Learning II group project is credited below.

## Run a prediction

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a terminal in this folder. The checked-in checkpoint was trained on CPU. Python 3.12 was used for the reference run.

```bash
uv sync --locked
uv run --locked python predict.py path/to/face.jpg
```

Use a local face image. The output is a model score and a decision at threshold 0.50. The score is uncalibrated and covers only the binary task used for training. The PNG files in `results/` show the validation history and the test ROC curves.

## Reproduce the experiment

Run the selective download first. It uses the manifest to fetch about 190 MB of archive ranges for 1,440 selected files and checks each image's ZIP CRC. A second run skips completed blocks.

```bash
uv run --locked python prepare_data.py --download
uv run --locked python train.py --output runs/reproduction
uv run --locked python inspect_results.py --results runs/reproduction --data data
```

If the server does not support range downloads, download the version 1 archive from the Kaggle link below, leave it zipped, and run:

```bash
uv run --locked python prepare_data.py --archive path/to/130k-real-vs-fake-face.zip
```

The default 10 epochs use a CPU, seed 617 and 4 Torch threads. Exact scores can vary with platform and numeric libraries. Training records the selected checkpoint, per-image test scores, metrics and the validation history. The optional JPEG check resizes then recompresses the two test sets at quality 75 without refitting. Use `--checkpoint runs/reproduction/face_cnn.pt` to predict from the reproduced model.

| Split | Real | FLUX Dev | FLUX Pro | SDXL |
|---|---:|---:|---:|---:|
| Training | 288 | 288 | 288 | 0 |
| Validation | 96 | 96 | 96 | 0 |
| Seen test | 96 | 48 | 48 | 0 |
| Unseen test | 96 (shared with seen test) | 0 | 0 | 96 |

The manifest fixes the file-level sample and split. Consecutive filename blocks stay together. Exact matches among decoded 96 × 96 RGB images were screened using SHA-256. Near-duplicates and shared prompts were not audited.

| Test set | PCA + logistic accuracy | CNN accuracy |
|---|---:|---:|
| Held-out FLUX | 93.75% | 95.31% |
| Unseen SDXL | 93.23% | 88.02% |

The real photos in both tests are the same 96 files. At a threshold of 0.50, the CNN flagged 5 of those photos in both comparisons. Both tests are balanced, so accuracy equals balanced accuracy. See `results/metrics.json` for AUROC, synthetic recall and confusion matrices, and `results/jpeg_quality_75.json` for the compression check.

## Sources

- Patel, S. *130K Real vs Fake Face*, version 1. Kaggle. The archive contains 70,000 real face images and 63,569 synthetic images from FLUX.1 [dev], FLUX.1 [pro] and SDXL. [Dataset](https://www.kaggle.com/datasets/shreyanshpatel1/130k-real-vs-fake-face)
- NVIDIA. *Flickr-Faces-HQ Dataset*. Original real image source. [FFHQ](https://github.com/NVlabs/ffhq-dataset)
- Trusov, A. S., Nurbekova, A., Herrera, B., and Rassi, C. (2026). *An Unsupervised Machine Learning Model to Flag Potential AI-Generated Images of Faces on Meta’s Social Media Platforms*. Columbia University, Applied Machine Learning II, unpublished group report. The individual project builds on the topic, dataset and pixel/PCA comparison. Its CNN, generator holdout, JPEG check and runnable scripts are new work.
