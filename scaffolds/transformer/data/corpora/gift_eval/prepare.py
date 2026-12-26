"""Rebuild or download the checked GIFT-Eval benchmark outside the checkout."""
from __future__ import annotations

import csv
import hashlib
from http.client import IncompleteRead
import io
import json
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

SOURCE = "Salesforce/GiftEval"
REVISION = "30841734ac5cfddbd0c3bad6d09d2b6b32becbb0"
GIFT_REVISION = "a02eb18a8bd499d8005b72db42d0ccc8929d776f"
BASELINE = "results/Seasonal_Naive/all_results.csv"
MANIFEST = Path(__file__).with_name("manifest.json")


def arrow_path(config: str) -> str:
    name, freq, _ = config.split("/")
    directory = {
        "kdd_cup_2018": "kdd_cup_2018_with_missing",
        "temperature_rain": "temperature_rain_with_missing",
        "car_parts": "car_parts_with_missing",
        "saugeen": "saugeenday",
        "m_dense": "M_DENSE",
        "loop_seattle": "LOOP_SEATTLE",
        "sz_taxi": "SZ_TAXI",
    }.get(name, name)
    if (name.startswith("m4_") or name in {
        "hospital", "covid_deaths", "car_parts", "restaurant", "temperature_rain",
        "bizitobs_application", "bizitobs_service",
    }):
        return f"{directory}/data-00000-of-00001.arrow"
    return f"{directory}/{freq}/data-00000-of-00001.arrow"


def url(path: str) -> str:
    if path == BASELINE:
        return f"https://raw.githubusercontent.com/SalesforceAIResearch/gift-eval/{GIFT_REVISION}/{path}"
    return f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/{path}"


def build_manifest() -> str:
    """Pin benchmark inputs using the 97 published Seasonal Naive config IDs."""
    with urllib.request.urlopen(url(BASELINE), timeout=60) as response:
        baseline = response.read()
    ids = [row["dataset"] for row in csv.DictReader(io.StringIO(baseline.decode()))]
    paths = {arrow_path(config) for config in ids}
    if len(set(ids)) != 97 or len(paths) != 55:
        raise ValueError("unexpected GIFT-Eval configuration list")
    tree = f"https://huggingface.co/api/datasets/{SOURCE}/tree/{REVISION}?recursive=true"
    with urllib.request.urlopen(tree, timeout=60) as response:
        files = {row["path"]: row["lfs"]["oid"] for row in json.load(response)
                 if row["path"] in paths}
    if set(files) != paths:
        raise ValueError(f"missing Arrow files {paths - set(files)}")
    files[BASELINE] = hashlib.sha256(baseline).hexdigest()
    return json.dumps({"source": SOURCE, "revision": REVISION, "gift_revision": GIFT_REVISION,
                       "sha256": files}, indent=2, sort_keys=True) + "\n"


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _fetch(root: Path, filename: str, digest: str) -> None:
    path = root / filename
    if path.is_file() and sha256(path) == digest:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(5):
        scratch = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                scratch = Path(tmp.name)
                with urllib.request.urlopen(url(filename), timeout=120) as response:
                    shutil.copyfileobj(response, tmp, length=1024 * 1024)
            if sha256(scratch) != digest:
                raise OSError(f"SHA256 mismatch downloading {filename}")
            scratch.replace(path)
            return
        except (OSError, IncompleteRead):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
        finally:
            if scratch is not None:
                scratch.unlink(missing_ok=True)


def prepare(root: Path | str) -> None:
    root = Path(root)
    manifest = MANIFEST.read_bytes()
    files = json.loads(manifest)["sha256"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: _fetch(root, *item), files.items()))
    (root / "manifest.json").write_bytes(manifest)


if __name__ == "__main__":
    print(build_manifest(), end="")
