"""Fetch an unmodified hourly ETT CSV and verify its pinned bytes."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


MANIFEST = Path(__file__).with_name("manifest.json")
TRANSFER_MANIFEST = MANIFEST.parents[1] / "etth2" / "manifest.json"


def install(path: Path, data: bytes) -> None:
    """Atomically publish complete files, accepting an identical concurrent build."""
    with NamedTemporaryFile(dir=path.parent) as staged:
        staged.write(data)
        staged.flush()
        try:
            path.hardlink_to(staged.name)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Existing file differs from the pinned version: {path}")


def build(destination: Path, station: str = "etth1") -> None:
    manifest = {"etth1": MANIFEST, "etth2": TRANSFER_MANIFEST}[station].read_bytes()
    source = json.loads(manifest)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / source["file"]
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(source["url"], timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != source["sha256"]:
        raise ValueError(f"ETT checksum mismatch for {path}")
    install(path, data)
    install(destination / MANIFEST.name, manifest)
    print(f"{path}  SHA256 {source['sha256']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--station", choices=("etth1", "etth2"), default="etth1")
    args = parser.parse_args()
    build(args.destination, args.station)
