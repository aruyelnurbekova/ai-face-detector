**Accuracy at threshold 0.5**

| Model | FLUX (seen), clean | FLUX (seen), JPEG q20 | FLUX (seen), blurred | SDXL (unseen), clean | SDXL (unseen), JPEG q20 | SDXL (unseen), blurred |
|---|---:|---:|---:|---:|---:|---:|
| PCA + logistic regression | 96.9% | 96.9% | 96.8% | 96.6% | 96.7% | 96.8% |
| Small CNN | 99.2% | 99.1% | 97.7% | 88.4% | 89.2% | 80.8% |
| Small CNN + augmentation | 98.8% | 98.5% | 98.2% | 87.6% | 88.6% | 81.7% |
| ResNet-18 | 100.0% | 99.9% | 98.7% | 98.4% | 97.4% | 98.5% |
| ResNet-18 + augmentation | 100.0% | 99.9% | 99.7% | 98.0% | 95.9% | 97.8% |

**ROC AUC**

| Model | FLUX (seen), clean | FLUX (seen), JPEG q20 | FLUX (seen), blurred | SDXL (unseen), clean | SDXL (unseen), JPEG q20 | SDXL (unseen), blurred |
|---|---:|---:|---:|---:|---:|---:|
| PCA + logistic regression | 0.996 | 0.996 | 0.995 | 0.994 | 0.994 | 0.994 |
| Small CNN | 1.000 | 1.000 | 0.998 | 0.988 | 0.989 | 0.961 |
| Small CNN + augmentation | 1.000 | 0.999 | 0.999 | 0.975 | 0.976 | 0.962 |
| ResNet-18 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 |
| ResNet-18 + augmentation | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.999 |

**AI faces caught**

| Model | FLUX (seen), clean | FLUX (seen), JPEG q20 | FLUX (seen), blurred | SDXL (unseen), clean | SDXL (unseen), JPEG q20 | SDXL (unseen), blurred |
|---|---:|---:|---:|---:|---:|---:|
| PCA + logistic regression | 96.6% | 96.6% | 96.6% | 96.0% | 96.2% | 96.6% |
| Small CNN | 99.2% | 99.2% | 96.0% | 77.6% | 79.4% | 62.2% |
| Small CNN + augmentation | 99.6% | 99.0% | 98.0% | 77.2% | 79.2% | 65.0% |
| ResNet-18 | 100.0% | 99.8% | 100.0% | 96.8% | 94.8% | 99.6% |
| ResNet-18 + augmentation | 100.0% | 99.8% | 99.8% | 96.0% | 91.8% | 96.0% |

**Real photos wrongly flagged**

| Model | FLUX (seen), clean | FLUX (seen), JPEG q20 | FLUX (seen), blurred | SDXL (unseen), clean | SDXL (unseen), JPEG q20 | SDXL (unseen), blurred |
|---|---:|---:|---:|---:|---:|---:|
| PCA + logistic regression | 2.8% | 2.8% | 3.0% | 2.8% | 2.8% | 3.0% |
| Small CNN | 0.8% | 1.0% | 0.6% | 0.8% | 1.0% | 0.6% |
| Small CNN + augmentation | 2.0% | 2.0% | 1.6% | 2.0% | 2.0% | 1.6% |
| ResNet-18 | 0.0% | 0.0% | 2.6% | 0.0% | 0.0% | 2.6% |
| ResNet-18 + augmentation | 0.0% | 0.0% | 0.4% | 0.0% | 0.0% | 0.4% |

