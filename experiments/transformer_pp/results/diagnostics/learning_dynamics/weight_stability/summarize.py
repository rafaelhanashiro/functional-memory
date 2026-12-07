"""Reproduce the weight-stability comparison from the exact runs in selection.yaml."""
import argparse
import csv
import json
import math
from pathlib import Path

import yaml

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
COLUMNS = (
    "role", "run_id", "best_validation_ppl", "best_step",
    "terminal_ppl", "terminal_step", "max_preclip_gradient_norm",
)


def source_run(roots, entry):
    """Read only a full copy of the selected scientific inputs, never mix roots within a run."""
    relative = Path("experiments") / entry["study"] / "runs" / entry["run_id"]
    errors = []
    for root in roots:
        if (root / relative / "config.yaml").is_file():
            try:
                verify_pinned_runs(root, [entry])
            except ValueError as exc:
                errors.append(f"{root}: {exc}")
                continue
            return root / relative
    raise ValueError(f"No verified source for {relative}. Supply its checkout with --source-root. "
                     + " ".join(errors))


def peak_gradient(rows, first, last):
    """A validation row records the maximum over its preceding training interval."""
    next_step = first
    peaks = []
    for row in rows:
        stop = row["step"]
        if stop < first:
            continue
        count = row["train_gradient_norm_count"]
        start = stop - count + 1
        peak = row["train_gradient_norm_max"]
        if start != next_step or stop > last or count <= 0 or not math.isfinite(peak) or peak < 0:
            raise ValueError(f"Incomplete or invalid gradient window at {start}–{stop}; expected {next_step}")
        peaks.append(peak)
        next_step = stop + 1
    if next_step != last + 1:
        raise ValueError(f"Gradient windows end at {next_step-1}, expected {last}")
    return max(peaks)


def summarize_run(run, role, first, last):
    def read(name):
        return json.loads((run / name).read_text())
    if read("record.json")["status"] != "complete":
        raise ValueError(f"{run.name} is not complete")
    best = read("best_validation.json")
    terminal = read("completion.json")
    with (run / "metrics.jsonl").open() as inp:
        rows = [{k: row[k] for k in ("step", "validation_perplexity", "train_gradient_norm_count",
                                      "train_gradient_norm_max")}
                for line in inp if (row := json.loads(line)).get("event") == "validation"]
    logged = [(r["validation_perplexity"], r["step"]) for r in rows]
    best_result = (best["validation_perplexity"], best["step"])
    final_result = (terminal["validation_perplexity"], terminal["end_step"])
    if not logged or min(logged)[0] != best_result[0] or best_result not in logged:
        raise ValueError(f"{run.name}: validation-best record disagrees with the validation measurements")
    if logged[-1] != final_result or final_result[1] != last:
        raise ValueError(f"{run.name}: terminal record disagrees with the final validation measurement")
    return (role, run.name, *best_result, *final_result, peak_gradient(rows, first, last))


def generate(selection, roots, output):
    settings = selection["settings"]
    rows = [summarize_run(source_run(roots, entry), entry["role"],
                          settings["first_gradient_update"], settings["last_gradient_update"])
            for entry in selection["runs"]]
    with output.open("w", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, action="append", default=[],
                        help="another checkout or artifact root with experiments/transformer_pp/runs (repeatable)")
    parser.add_argument("--output", type=Path, default=HERE / "summary.csv")
    args = parser.parse_args()
    generate(yaml.safe_load((HERE / "selection.yaml").read_text()), [ROOT, *args.source_root], args.output)
