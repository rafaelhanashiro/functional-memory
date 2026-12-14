"""Fetch and verify the Monash hourly electricity archive, preserving original bytes."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

MANIFEST = Path(__file__).with_name("manifest.json")
SOURCE = json.loads(MANIFEST.read_text())


def verified_member(raw):
    if hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]:
        raise ValueError("Electricity ZIP checksum mismatch")
    with ZipFile(BytesIO(raw)) as archive:
        payload = archive.read(SOURCE["member"])
    if hashlib.sha256(payload).hexdigest() != SOURCE["member_sha256"]:
        raise ValueError("Electricity TSF checksum mismatch")
    return payload


def load(path):
    import numpy as np
    lines = verified_member(Path(path).read_bytes()).splitlines()
    values = np.empty((SOURCE["customers"], SOURCE["hours"]), np.float32)
    rows = lines[lines.index(b"@data") + 1:]
    if len(rows) != len(values):
        raise ValueError("Unexpected customer count")
    for i, line in enumerate(rows):
        name, start, obs = line.decode("ascii").split(":")
        if name != f"T{i + 1}" or start != SOURCE["start"]:
            raise ValueError(f"Unexpected series identity or start at {i}")
        numbers = np.fromstring(obs, dtype=np.float32, sep=",")
        if len(numbers) != SOURCE["hours"] or not np.isfinite(numbers).all():
            raise ValueError(f"Invalid series {name}")
        values[i] = numbers
    return values


def install(path, content):
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(content)
        tmp.flush()
        try:
            path.hardlink_to(tmp.name)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Existing file differs at {path}")


def build(directory, archive=None):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / SOURCE["file"]
    if archive or target.exists():
        raw = (archive or target).read_bytes()
    else:
        with urlopen(SOURCE["url"], timeout=90) as stream:
            raw = stream.read()
    verified_member(raw)
    install(target, raw)
    install(directory / "manifest.json", MANIFEST.read_bytes())
    print(target, SOURCE["sha256"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--archive", type=Path)
    opts = cli.parse_args()
    build(opts.directory, opts.archive)
