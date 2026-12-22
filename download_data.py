"""Download a fixed sample of the Kaggle "130K Real vs Fake Face" dataset.

The full archive is 13 GB. This script reads only the images it needs (about 0.7 GB)
straight out of the remote zip file, resizes every image to 256 x 256, and saves them as

    data/<split>/<source>/<file name>.jpg

It also writes splits.csv, the list of every image and its split.

Usage:
    uv run python download_data.py                      # download from Kaggle (no login needed)
    uv run python download_data.py --archive file.zip   # use a zip you already downloaded
"""
import argparse
import csv
import io
import random
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "shreyanshpatel1/130k-real-vs-fake-face?datasetVersionNumber=1")
SEED = 617
BLOCK = 50  # images are sampled in runs of 50 consecutive files; a run never crosses splits
SIZE = 256  # real photos are 256 x 256; the 1024 x 1024 fakes are resized to match

# source: (folder inside the zip, number of images per split)
PLAN = {
    "real":     ("images/real/",          {"train": 2000, "val": 500, "test": 500}),
    "flux_dev": ("images/fake/FLUX_DEV/", {"train": 1000, "val": 250, "test": 250}),
    "flux_pro": ("images/fake/FLUX_PRO/", {"train": 1000, "val": 250, "test": 250}),
    "sdxl":     ("images/fake/SDXL/",     {"test": 500}),  # unseen generator: test only
}


class RemoteFile(io.RawIOBase):
    """A read-only file over HTTP range requests, so `zipfile` can open a remote zip."""

    CHUNK = 4 * 1024 * 1024

    def __init__(self, url):
        with urlopen(Request(url, headers={"Range": "bytes=0-0"})) as response:
            self.url = response.url  # Kaggle redirects to a signed storage link
            self.size = int(response.headers["Content-Range"].split("/")[1])
        self.pos, self.cache_start, self.cache = 0, 0, b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.pos)
        cached = self.cache_start <= self.pos and self.pos + n <= self.cache_start + len(self.cache)
        if not cached:  # fetch at least 4 MB so that neighbouring images come in one request
            last = min(self.size, self.pos + max(n, self.CHUNK)) - 1
            with urlopen(Request(self.url, headers={"Range": f"bytes={self.pos}-{last}"})) as response:
                self.cache_start, self.cache = self.pos, response.read()
        start = self.pos - self.cache_start
        buffer[:n] = self.cache[start:start + n]
        self.pos += n
        return n


def choose_files(all_names):
    """Pick random runs of consecutive files for every source and split."""
    rng = random.Random(SEED)
    rows = []
    for source, (folder, counts) in PLAN.items():
        names = sorted(n for n in all_names if n.startswith(folder) and n.endswith(".jpg"))
        blocks = [names[i:i + BLOCK] for i in range(0, len(names) - BLOCK + 1, BLOCK)]
        chosen = rng.sample(blocks, sum(counts.values()) // BLOCK)
        for split, count in counts.items():
            for block in chosen[:count // BLOCK]:
                rows += [{"zip_path": n, "source": source, "split": split,
                          "label": int(source != "real")} for n in block]
            chosen = chosen[count // BLOCK:]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, help="local copy of the Kaggle zip (optional)")
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()

    archive = zipfile.ZipFile(args.archive if args.archive else RemoteFile(URL))
    rows = choose_files(archive.namelist())
    for i, row in enumerate(sorted(rows, key=lambda r: r["zip_path"]), 1):
        row["path"] = f"{row['split']}/{row['source']}/{Path(row['zip_path']).name}"
        target = args.output / row["path"]
        if not target.exists():
            image = Image.open(io.BytesIO(archive.read(row["zip_path"]))).convert("RGB")
            target.parent.mkdir(parents=True, exist_ok=True)
            image.resize((SIZE, SIZE), Image.Resampling.LANCZOS).save(target, quality=95)
        if i % 500 == 0 or i == len(rows):
            print(f"{i}/{len(rows)} images ready", flush=True)

    with open("splits.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "source", "split", "label", "zip_path"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["path"]))
    print(f"Saved {len(rows)} images in {args.output}/ and the list in splits.csv")


if __name__ == "__main__":
    main()
