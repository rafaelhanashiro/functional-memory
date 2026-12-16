"""Generate the Coefficient optimization diagnostic from the substep sweep and spike replays.

    python3 site/data/coefficient_substeps.py

Until both topics are merged, pass --study and --replay-study pointing at the respective
experiments/transformer_pp directories. Refresh only on request.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

import yaml

from cells import bold_lowest, number, text
from polynomial import ROOT

STUDY = ROOT / "experiments/transformer_pp"
# One joint update, four disjoint groups, four passes on the same batch.
MODELS = (
    ("Static", "r9c69dd7cfc8d", "rf642ac2eb783", "r5d3d4361db55"),
    ("Query", "r25fffc16c2f3", "r28dc68b54473", "r58ffd9f90a58"),
    ("SoS", "r39d0469cc122", "r1bbabd7803fa", "rb54578b6b74c"),
)


def schedule_tables(study):
    partial, full = [], []
    for label, *runs in MODELS:
        early, final = [], []
        for run_id in runs:
            run = study / "runs" / run_id
            status = json.loads((run / "record.json").read_text())["status"]
            with (run / "metrics.jsonl").open() as stream:
                # The repeat runs may still be writing later evaluations.
                prefix = []
                for line in stream:
                    row = json.loads(line)
                    prefix.append(row["validation_nll"])
                    if row["step"] >= 4000:
                        break
            if not prefix or row["step"] != 4000:
                raise ValueError(f"Missing validation at update 4000 for {run_id}")
            early.append(number(math.exp(min(prefix)), 4, run_id))
            if status == "complete":
                best = json.loads((run / "best_validation.json").read_text())
                final.append(number(best["validation_perplexity"], 4, run_id))
            else:
                final.append(dict(text(status.replace("_", " ").capitalize(), muted=True), run_id=run_id))
        for body, cells in [(partial, early), (full, final)]:
            bold_lowest(cells)
            body.append([text(label), *cells])
    return [{"title": title, "head": ["Model", "Standard", "Split", "Repeat"], "rows": rows}
            for title, rows in [("Best PPL through update 4,000", partial),
                                ("Best PPL over all 7,570 updates", full)]]


def spike_table(study, replay_study, topic):
    selection = yaml.safe_load((topic / "selection.yaml").read_text())
    settings = selection["settings"]
    query = study / "runs" / settings["parent_run_id"] / "metrics.jsonl"
    if hashlib.sha256(query.read_bytes()).hexdigest() != settings["parent_metrics_sha256"]:
        raise ValueError("The split query measurements differ from the replay selection")
    probes = [r["coefficient_substeps"]["probe"]["heldout_nll"] for r in
              map(json.loads, query.read_text().splitlines()) if r["step"] >= 500]
    if len(probes) != 24 or not all(loss[4] < loss[1] for loss in probes):
        raise ValueError("Recheck the observation about the 24 held-out probes")

    def measurements(role):
        entry = next(r for r in selection["runs"] if r["role"] == role)
        data = (replay_study / "runs" / entry["run_id"] / "metrics.jsonl").read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sources"]["metrics.jsonl"]["sha256"]:
            raise ValueError(f"Unpinned measurements for {role}")
        return entry["run_id"], [json.loads(line) for line in data.splitlines()]

    replay_id, replay = measurements("split_spike_replay")
    head_id, masked = measurements("head_removal")
    losses = {r["update"]: r["factorial_nll"] for r in replay if r["event"] == "attribution"}
    ablations = {r["target"]["update"]: r for r in masked if r["event"] == "head_removal"}
    steps = settings["independent_attribution_updates"]
    labels = ["Before update", "Coefficients only", "Backbone only", "Full update", "Block one head"]
    body = [[text(label)] for label in labels]
    for step in steps:
        nll, ablation = losses[step], ablations[step]
        if abs(ablation["control"]["validation_loss"] - nll["full"]) > 1e-6:
            raise ValueError(f"Control failed to reproduce update {step}")
        cells = [number(math.exp(nll[k]), 3, replay_id) for k in
                 ("before", "coefficients_only", "backbone_only", "full")]
        cells.append(number(math.exp(ablation["without_row"]["validation_loss"]), 3, head_id))
        for row, cell in zip(body, cells, strict=True):
            row.append(cell)
    return {"head": ["Validation PPL", *(f"Step {step}" for step in steps)], "rows": body, "compact": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--replay-study", type=Path, default=STUDY)
    args = parser.parse_args()
    topic = args.replay_study / "staging/query_split_spikes"
    data = {
        "schedules": [{"key": "schedules", "title": "Do four coefficient updates help?",
                       "layout": "pair", "tables": schedule_tables(args.study)}],
        "spikes": [{"key": "spikes", "title": "Why did query lose its early lead?",
                    "tables": [spike_table(args.study, args.replay_study, topic)]}],
    }
    shutil.copyfile(topic / "query_split_spikes.png", ROOT / "site/figures/learning-dynamics/query-split-spikes.png")
    Path(__file__).with_suffix(".json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
