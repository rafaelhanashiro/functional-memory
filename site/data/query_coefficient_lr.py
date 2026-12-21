"""Generate the degree-eight LR tables on Coefficient sweeps.

    python3 site/data/query_coefficient_lr.py

Until the runs are merged, pass --standard-study and --split-study for Query,
--static-sos-study for the new Split runs and --original-split-study for the
untuned runs. Each path points to experiments/transformer_pp. Refresh only on request.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from cells import bold_lowest, number, text
from polynomial import ROOT

STUDY = ROOT / "experiments/transformer_pp"
REFERENCE = "r25fffc16c2f3"
STANDARD = ("r0b2baa0e3efe", "r5bc3f0ec26e2", "r9c369e5657d9", "re5ef443eb902",
            "r6191c7e4c03a", "r4efadaa55c05")
ORIGINAL_SPLIT = "r28dc68b54473"
SPLIT = {"B": "rec86efab512a", "C": "re28074119f7e", "D": "r5fc7943c175b", "E": "r86a664aa80f9"}

STATIC_SPLIT = {"B/C": "r003b246411ba", "D": "r8ca3d155e2bb", "E": "r02dd54779ebf"}
SOS_SPLIT = {"B": "r13a8f9f3a674", "C": "rfed49c7c190d", "D": "r31b5db91afcc", "E": "rdf78b58d63a2"}


def clip_count(run: Path) -> int:
    """Count batches with any clipping, excluding the first 500 updates."""
    previous = 500
    clips = 0
    with (run / "metrics.jsonl").open() as metrics:
        for line in metrics:
            window = json.loads(line)
            if window["step"] <= 500:
                continue
            count = window["train_gradient_norm_count"]
            if (window["training_window_start_step"] != previous or window["step"] - previous != count
                    or window["gradient_clip_norm"] != 1.0):
                raise ValueError(f"Unexpected clipping window after update {previous} in {run.name}")
            clips += round(count * window["train_gradient_clipped_fraction"])
            previous = window["step"]
    if previous != 7570:
        raise ValueError(f"Incomplete clipping history in {run.name}")
    return clips


def row(study, run_id, label=None, *, family="Query"):
    run = study / "runs" / run_id
    record = json.loads((run / "record.json").read_text())
    config = yaml.safe_load((run / "config.yaml").read_text())
    model, optim = config["model"], config["optim"]
    split = label not in (None, "Standard")
    static = family == "Static"
    sos = family == "SoS"
    if (record["run_id"] != run_id or model["attention_degree"] != 8
            or model["attention_coefficient_conditioning"] != ("static" if static else "query")
            or model["attention_coefficient_activation"] != ("identity" if static else "tanh")
            or model["attention_coefficient_parameterization"] != ("sum_of_squares" if sos else "direct")
            or model.get("attention_score_prefactor", "none") != ("exp" if sos else "none")
            or model.get("attention_score_transform", "identity") != ("softplus" if sos else "identity")
            or optim.get("coefficient_substeps", 1) != (4 if split else 1)
            or optim.get("coefficient_batch_mode", "split") != "split"
            or (split and not static and label != "Original" and optim["coefficient_substep_decay"] != "per_backbone")):
        raise ValueError(f"Unexpected {family} recipe for {run_id}")
    status = record["status"]
    if status == "complete":
        best = json.loads((run / "best_validation.json").read_text())
        clips = number(clip_count(run), 0, run_id)
        result = number(best["validation_perplexity"], 4, run_id)
    else:
        clips = text("—", muted=True)
        state = "In progress" if status in {"acceptance", "running"} else status.replace("_", " ").capitalize()
        result = dict(text(state, muted=True), run_id=run_id)
    if static:
        rates = [optim.get("static_coefficient_learning_rate_scale", 1)]
    else:
        rates = [optim.get(f"query_{part}_learning_rate_scale", 1) for part in ("coefficient", "projection")]
    return ([text(label)] if label else []) + [text(f"{rate:g}×") for rate in rates] + [clips, result]


def table(title, rows, *, split=False, static=False):
    head = ["Coeff. LR"] if static else ["<var>a, b</var> LR", "<var>W</var> LR"]
    head.extend(["Clips", "Best PPL"])
    if split:
        head.insert(0, "Run")
    # A lone completed reference in a pending sweep is not a winner.
    if sum("value" in r[-1] for r in rows) > 1:
        bold_lowest([r[-1] for r in rows])
    return {"title": title, "head": head, "rows": rows}


def split_table(args, family, reference, original, runs):
    rows = [row(STUDY, reference, "Standard", family=family),
            row(args.original_split_study, original, "Original", family=family),
            *(row(args.static_sos_study, rid, label, family=family) for label, rid in runs.items())]
    return table(family, rows, split=True, static=family == "Static")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("standard", "original-split", "split", "static-sos"):
        parser.add_argument(f"--{name}-study", type=Path, default=STUDY)
    args = parser.parse_args()
    standard = [row(STUDY, REFERENCE), *(row(args.standard_study, rid) for rid in STANDARD)]
    split = [row(args.original_split_study, ORIGINAL_SPLIT, "Original"),
             *(row(args.split_study, rid, key) for key, rid in SPLIT.items())]
    section = {"key": "query-coefficient-lr", "title": "Degree 8 · Query learning rates", "layout": "pair",
               "tables": [table("Standard · 1 update", standard), table("Split · 4 updates", split, split=True)]}
    other = {"key": "static-sos-lr", "title": "Degree 8 · Static and SoS learning rates", "layout": "pair",
             "tables": [split_table(args, "Static", "r9c69dd7cfc8d", "rf642ac2eb783", STATIC_SPLIT),
                        split_table(args, "SoS", "r39d0469cc122", "r1bbabd7803fa", SOS_SPLIT)]}
    data = {"rates": [section, other]}
    Path(__file__).with_suffix(".json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
