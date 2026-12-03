"""Compare frozen-coefficient interventions on identical validation rows."""
import csv
import hashlib
import json
import math
import statistics
import subprocess
from pathlib import Path

import yaml

from scaffolds.records.selections import verify_pinned_runs

TOPIC = Path(__file__).resolve().parent
ROOT = next(p for p in TOPIC.parents if (p / "AGENTS.md").exists())


def paired_summary(label, native, modified):
    differences = [b - a for a, b in zip(native, modified, strict=True)]
    delta = statistics.fmean(differences)
    radius = 1.96 * statistics.stdev(differences) / math.sqrt(len(differences))
    a = math.exp(statistics.fmean(native))
    b = math.exp(statistics.fmean(modified))
    return dict(model=label, sequences=len(native), native_ppl=a, modified_ppl=b, delta_ppl=b - a,
                change_percent=100 * math.expm1(delta), delta_nll=delta, nll_ci_low=delta - radius,
                nll_ci_high=delta + radius)


def sequence_losses(rows, measurements, expected):
    if sorted(rows) != list(expected):
        raise ValueError("Evaluation did not score each matched validation row exactly once")
    result = {}
    for row in measurements:
        by_position = dict(zip(rows, row["sequence_nll"], strict=True))
        result[row["condition"]] = [by_position[i] for i in expected]
    return result


def collect():
    selection = yaml.safe_load((TOPIC / "selection.yaml").read_text())
    verify_pinned_runs(ROOT, selection["runs"])
    expected = range(*selection["validation_rows"])
    result = []
    for entry in selection["runs"]:
        p = ROOT / "experiments" / entry["study"] / "runs" / entry["run_id"]
        recipe = yaml.safe_load((p / "config.yaml").read_text())["evaluation"]
        metadata = json.loads((p / "metadata.json").read_text())
        if (recipe["parent_run_id"] != entry["parent_run_id"] or recipe["checkpoint_step"] != 7500
                or recipe["eval_manifest_sha256"] != selection["eval_manifest_sha256"]
                or metadata["calibration_row_range"] != [0, expected.start]
                or metadata["context_length"] != 2048):
            raise ValueError(f"Unexpected checkpoint or evaluation data for {p.name}")
        rows = metadata["recipient_rows"]
        losses = sequence_losses(rows, map(json.loads, (p / "metrics.jsonl").read_text().splitlines()), expected)
        result.append(dict(run_id=entry["run_id"], intervention="Calibration mean",
                           **paired_summary(entry["label"], losses["native"], losses["calibration_mean"])))

    archive = selection["static_reset"]
    path = f"experiments/transformer_pp/runs/{archive['run_id']}"
    content = subprocess.check_output(["git", "show", f"{archive['commit']}:{path}/metrics.jsonl"], cwd=ROOT)
    if hashlib.sha256(content).hexdigest() != archive["metrics_sha256"]:
        raise ValueError("Archived static-reset measurements differ from the selected input")
    losses = {row["condition"]: row["sequence_nll"] for row in map(json.loads, content.splitlines())}
    for values in losses.values():
        if len(values) != expected.stop:
            raise ValueError("Unexpected size for the archived validation prefix")
    static = paired_summary("Static", losses["static_native"][expected.start:], losses["static_reset"][expected.start:])
    return [*result, dict(run_id=archive["run_id"], intervention="Taylor", **static)]


def write_summary(path):
    rows = collect()
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    write_summary(TOPIC / "summary.csv")
