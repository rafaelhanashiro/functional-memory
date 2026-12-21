"""Plan one-GPU arrays in cross-model comparison order, retaining the original indices."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import groupby
from pathlib import Path
import re
import sys


def stage(label):
    """Return the earliest panel that needs this new run and its seed."""
    seed = int(re.search(r"-s(\d+)-", label)[1])
    if label.startswith("electricity-horizon-"):
        if "-residual-" in label:
            return 4, seed
        return (2 if "-softmax_base-" in label else 3), seed
    if (seed in (11, 23, 37) and "-all-" in label
            and "-n241-c336-p8-" in label and label.endswith("-lr0.0001-t10000-constant-split-variance")
            and ("-l12d384-" in label or "-l16d320-" in label)):
        return 1, seed
    return 5, seed


def compact(ids):
    pieces = []
    for _, group in groupby(enumerate(ids), lambda pair: pair[1] - pair[0]):
        seq = [x for _, x in group]
        pieces.append(str(seq[0]) if len(seq) == 1 else f"{seq[0]}-{seq[-1]}")
    return ",".join(pieces)


def arrays(plan):
    """Stage 5 covers the remaining training, customer, patch and budget controls."""
    groups = defaultdict(list)
    with plan.open() as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    indices = [int(r["index"]) for r in rows]
    if (len({r["run_id"] for r in rows}) != 1714
            or indices != list(range(min(indices), min(indices) + 1714))
            or Counter(stage(r["label"])[0] for r in rows) != {1: 12, 2: 39, 3: 135, 4: 180, 5: 1348}):
        raise ValueError("Expected the complete supplementary comparison")
    for row in rows:
        panel, seed = stage(row["label"])
        # Start one matched seed early within each primary panel.
        nice = (0, 5, 10, 15, 21)[panel-1] + int(panel < 5 and seed != 11)
        native = row["label"].startswith("electricity-gdn-")
        groups[nice, panel, native, int(row["keep"])].append(int(row["index"]))
    for (nice, panel, native, keep), ids in sorted(groups.items()):
        while ids:
            offset = ids[0]
            tasks = [i-offset for i in ids if i-offset < 1000]
            ids = ids[len(tasks):]
            cap = 3 if native else (4 if panel < 5 else 3)
            yield dict(panel=panel, native=native, keep=keep, nice=nice, offset=offset,
                       indices=compact(tasks), throttle=f"%{cap}" if len(tasks) > cap else "",
                       count=len(tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    writer = csv.DictWriter(sys.stdout, fieldnames=(
        "panel", "native", "keep", "nice", "offset", "indices", "throttle", "count"), delimiter="|", lineterminator="\n")
    writer.writeheader()
    writer.writerows(arrays(args.plan))
