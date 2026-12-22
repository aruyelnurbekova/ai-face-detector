"""Code shared by the training, evaluation and demo scripts: data, image transforms and models."""
import csv
import io
import random
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageFilter
from torch import nn
from torchvision import transforms

DATA = Path("data")
SIZE = 128  # models see 128 x 128 images
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics


# ---------- data ----------

def load_split(split, sources=None):
    """Rows of splits.csv for one split, optionally only some sources."""
    with open("splits.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    return [r for r in rows if sources is None or r["source"] in sources]


def test_sets():
    """The two test sets. Both use the same 500 real photos."""
    return {
        "FLUX (seen)": load_split("test", {"real", "flux_dev", "flux_pro"}),
        "SDXL (unseen)": load_split("test", {"real", "sdxl"}),
    }


def jpeg(image, quality):
    """Re-save an image as JPEG, as social media sites do."""
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return Image.open(buffer).convert("RGB")


# Test conditions: each test image is used as is, heavily compressed, or blurred.
DISTORTIONS = {
    "clean": None,
    "JPEG q20": lambda image: jpeg(image, 20),
    "blurred": lambda image: image.filter(ImageFilter.GaussianBlur(2)),
}


def open_image(row, distortion=None):
    image = Image.open(DATA / row["path"]).convert("RGB")
    return distortion(image) if distortion else image


class FaceDataset(torch.utils.data.Dataset):
    def __init__(self, rows, transform, distortion=None):
        self.rows, self.transform, self.distortion = rows, transform, distortion

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.transform(open_image(self.rows[i], self.distortion)), float(self.rows[i]["label"])


def random_jpeg(image):
    return jpeg(image, random.randint(30, 95)) if random.random() < 0.5 else image


to_model_input = transforms.Compose([
    transforms.Resize((SIZE, SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

augmentations = transforms.Compose([
    transforms.RandomResizedCrop(256, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomApply([transforms.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.3),
    transforms.Lambda(random_jpeg),
])


def train_transform(augment):
    if augment:
        return transforms.Compose([augmentations, to_model_input])
    return transforms.Compose([transforms.RandomHorizontalFlip(), to_model_input])


# ---------- models ----------
# Both models have `features` (convolutions) and `head` (pooling + one output),
# which keeps training and the Grad-CAM heat maps the same for both.

class SmallCNN(nn.Module):
    """Four convolution blocks trained from scratch (about 0.4 M parameters)."""

    def __init__(self):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


class ResNet18(nn.Module):
    """ResNet-18 pretrained on ImageNet, with a new one-output layer; every layer is fine-tuned."""

    def __init__(self, pretrained=True):
        super().__init__()
        net = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.features = nn.Sequential(*list(net.children())[:-2])
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, 1))

    def forward(self, x):
        return self.head(self.features(x)).flatten()


def make_model(name, pretrained=True):
    return SmallCNN() if name == "cnn" else ResNet18(pretrained)


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = make_model(checkpoint["model"], pretrained=False)
    model.load_state_dict(checkpoint["weights"])
    return model.eval()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, dataset, device, batch_size=64):
    """Probability that each image is AI-generated."""
    model.to(device).eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size)
    return torch.cat([model(x.to(device)).sigmoid().cpu() for x, _ in loader]).numpy()


def grad_cam(model, image):
    """Score for one PIL image and a heat map (values 0-1) of the regions that raised the score."""
    model.eval()
    features = model.features(to_model_input(image)[None])
    features.retain_grad()
    logit = model.head(features).flatten()
    logit.backward()
    weights = features.grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * features).sum(dim=1, keepdim=True))
    cam = nn.functional.interpolate(cam, size=image.size[::-1], mode="bilinear")[0, 0]
    cam = cam / (cam.max() + 1e-8)
    return logit.sigmoid().item(), cam.detach().numpy()
