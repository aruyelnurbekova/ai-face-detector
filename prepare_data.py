"""Extract the fixed experiment subset from the Kaggle version 1 ZIP."""
import argparse
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile
import csv

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", type=Path, required=True)
parser.add_argument("--output", type=Path, default=Path("data"))
args = parser.parse_args()

with Path("manifest.csv").open(newline="") as handle:
    paths = [row["path"] for row in csv.DictReader(handle)]

with ZipFile(args.archive) as archive:
    missing = set(paths).difference(archive.namelist())
    if missing:
        raise SystemExit(f"Archive is missing {len(missing)} expected paths. Use Kaggle dataset version 1.")
    for name in paths:
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(name) as source, dest.open("wb") as target:
            copyfileobj(source, target)
print(f"Extracted {len(paths)} images to {args.output}")
