"""Prepare the fixed subset of the Kaggle version 1 face archive."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
from struct import unpack_from
from urllib.request import Request, urlopen
from zipfile import ZipFile
from zlib import crc32, decompress

DATA_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "shreyanshpatel1/130k-real-vs-fake-face?datasetVersionNumber=1"
)


def save_image(path, image_bytes, expected_crc):
    if crc32(image_bytes) != int(expected_crc):
        raise ValueError(f"Checksum mismatch for {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(image_bytes)


def download_blocks(rows, output):
    blocks = defaultdict(list)
    for row in rows:
        blocks[row["source"], row["block"]].append(row)
    for (source, block), members in blocks.items():
        if all((output / row["path"]).is_file() and
               crc32((output / row["path"]).read_bytes()) == int(row["zip_crc"])
               for row in members):
            continue
        start = min(int(row["zip_offset"]) for row in members)
        end = max(int(row["zip_offset"]) + int(row["zip_size"]) + 512 for row in members)
        request = Request(DATA_URL, headers={"Range": f"bytes={start}-{end}"})
        with urlopen(request, timeout=60) as response:
            if response.status != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {start}-{end}/"):
                raise ValueError("Kaggle did not return the expected range. Use --archive with version 1.")
            chunk = response.read()
        for row in members:
            offset = int(row["zip_offset"]) - start
            if chunk[offset:offset + 4] != b"PK\x03\x04":
                raise ValueError(f"ZIP header mismatch for {row['path']}")
            name_length, extra_length = unpack_from("<HH", chunk, offset + 26)
            data_start = offset + 30 + name_length + extra_length
            compressed = chunk[data_start:data_start + int(row["zip_size"])]
            save_image(output / row["path"], decompress(compressed, -15), row["zip_crc"])
        print(f"Extracted {source} block {block} ({len(members)} images)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    with Path("manifest.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if args.download:
        download_blocks(rows, args.output)
    else:
        with ZipFile(args.archive) as archive:
            for row in rows:
                name = row["path"]
                save_image(args.output / name, archive.read(name), row["zip_crc"])
    print(f"Prepared {len(rows)} images in {args.output}")


if __name__ == "__main__":
    main()
