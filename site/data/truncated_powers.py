"""Build the Truncated powers page and the softmax comparison on Learning-rate sweeps.

Run python3 site/data/truncated_powers.py only when asked to refresh the results.
Report validation-best and final perplexity separately. Keep unfinished runs visible.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from cells import bold_lowest, number, text
from polynomial import ROOT

STUDY = Path("experiments/transformer_pp/runs")
STEPS = 7570
# Select each run explicitly, including the two completed reference models.
SELECTED = {
    "learned": "re7c7490c2f7d", "r8": "r7f4297012a73", "base": "r8ce4d75dd495",
    "l1": "r8a6b77ca5bd0", "l1_r4": "r1ff77fb7a8da", "l1_r3": "r8f9d4e9a3682", "l1_r2": "rb6f04a966852",
    "query": "r25fffc16c2f3",
    "sm1": "r9040f12f3d80", "sm2": "r2a732460bb4f", "sm3": "r0c8ff0604fc6",
    "sm4": "rb419927015bc", "sm5": "r0b49a68c245c", "sm6": "rd2e360c25bd4",
    "r2": "r40be3b2983f7", "r4": "r74775f35e644",
    "r6": "rb1f5a5c6168a", "degree8": "ra4cd853c76ed", "gated": "r72b0a52d95c0",
}
LR_RUNS = ("sm1", "sm2", "sm3", "sm4", "sm5", "sm6",
           "base", "learned", "r4", "r2", "l1", "l1_r4", "l1_r3", "l1_r2")
MODEL_HEAD = ["Attention", "Cutoff <var>R</var>"]
HEAD = MODEL_HEAD + ["LR"]


@dataclass
class Run:
    run_id: str
    model: str
    cutoff: str
    rate: int
    status: str
    updated: datetime
    scores: dict[int, float]

    def model_cells(self):
        return [text(self.model), text(self.cutoff, muted=self.cutoff == "—")]

    def label(self):
        return self.model_cells() + [text(f"{self.rate}×")]

    def best(self, through=STEPS):
        value, step = min((v, s) for s, v in self.scores.items() if s <= through)
        return dict(number(value, 4, self.run_id), step=step)


def load(run: Path, *, paused: bool = False, queued: bool = False) -> Run:
    record = json.loads((run / "record.json").read_bytes())
    raw = (run / "config.yaml").read_bytes()
    cfg = yaml.safe_load(raw)
    model, optim = cfg["model"], cfg["optim"]
    if (record["run_id"] != run.name or hashlib.sha256(raw).hexdigest() != record["config"]["sha256"]
            or model["initialization"] != "transformer_truncated_reference" or not model["qk_norm_head_scale"]
            or (model["num_layers"], model["hidden_size"], model["qk_head_dim"]) != (15, 896, 64)
            or (cfg["train"]["seed"], cfg["data"]["batch_size"], cfg["data"]["sequence_length"]) != (42, 256, 2049)
            or (optim["total_steps"], optim["warmup_steps"]) != (STEPS, 455)):
        raise ValueError(f"Unexpected recipe for {run.name}")

    mode = model.get("attention_b1", "none")
    cutoff = "—"
    if mode in ("full", "degree8"):
        label = "TPA (L2)" if mode == "full" else "TPA (8 only)"
        normalization = model.get("attention_b1_normalization", "l2")
        if normalization == "l1" and mode == "full":
            label = "TPA (L1)"
        elif normalization != "l2":
            raise ValueError(f"Unexpected TPA normalization for {run.name}")
        prefix = "Learned from" if model["attention_b1_learn_cutoff"] else "Fixed at"
        cutoff = f"{prefix} {model['attention_b1_cutoff']:g}"
    elif mode == "gated_softmax":
        label = "Gated softmax"
    elif (model["attention_backend"] == "cudnn" and model["attention_normalization"]
          and model["attention_degree"] is None):
        label = "Softmax"
    elif model["attention_degree"] == 8 and model["attention_coefficient_conditioning"] == "query":
        label = "Query polynomial (8)"
    else:
        raise ValueError(f"Unknown attention for {run.name}")

    rate = optim["learning_rate"] * 1000
    if rate not in (1, 2, 3, 4, 5, 6) or not math.isclose(optim["min_learning_rate"], rate / 10000):
        raise ValueError(f"Unexpected LR for {run.name}")
    status = record["status"]
    if paused or queued:
        # A requeued job can still have the previous attempt's status.
        if (paused and queued) or status not in ("submitted", "acceptance", "running", "paused"):
            raise ValueError(f"Invalid queue status for {run.name} with record status {status}")
        status = "paused" if paused else "queued"
    updated = (record.get("updated_utc") or (record.get("attempts") or [{}])[-1].get("started_utc")
               or record.get("submission", {}).get("submitted_utc"))
    if not updated:
        raise ValueError(f"Missing run timestamp for {run.name}")
    scores = {}
    metrics = run / "metrics.jsonl"
    if metrics.exists():
        with metrics.open() as source:
            for line in source:
                row = json.loads(line)
                step, ppl = row["step"], row["validation_perplexity"]
                if step <= max(scores, default=0) or not math.isfinite(ppl) or ppl < 1:
                    raise ValueError(f"Invalid validation at {run.name} step {step}")
                scores[step] = ppl
    result = Run(run.name, label, cutoff, int(rate), status, datetime.fromisoformat(updated), scores)
    if not scores:
        # An allocation or pilot is not a production evaluation.
        if status == "complete" or record.get("step") or (run / "best_validation.json").exists():
            raise ValueError(f"Missing validation metrics for {run.name}")
        return result
    best = json.loads((run / "best_validation.json").read_bytes())
    if (max(scores) != record["step"] or (status == "complete" and max(scores) != STEPS)
            or result.best()["step"] != best["step"] or result.best()["value"] != best["validation_perplexity"]):
        raise ValueError(f"Validation files disagree for {run.name}. Check for a save in progress.")
    if status == "complete":
        completion = json.loads((run / "completion.json").read_bytes())
        if completion["final_step"] != STEPS or completion["validation_perplexity"] != scores[STEPS]:
            raise ValueError(f"Terminal evaluation disagrees for {run.name}")
    return result


def learning_rate_table(runs: list[Run]) -> dict:
    # Use only shared evaluations. In particular, do not carry an unfinished
    # run's last score forward to a later step reached by another run.
    shared = sorted(set.intersection(*(set(run.scores) for run in runs)))
    milestones = [s for s in shared if s % 500 == 0 or s == shared[-1]]
    steps = milestones[-4:]
    rows = [run.label() + [run.best(s) for s in steps] for run in runs]
    for column in range(len(HEAD), len(HEAD) + len(steps)):
        bold_lowest([row[column] for row in rows])
    caption = "Best validation PPL through each step. The lowest value in each column is bold."
    return {"head": HEAD + [f"Step {s:,}" for s in steps], "rows": rows,
            "caption": caption}


def progress_table(runs: list[Run]) -> dict:
    # Keep the best step visible if validation worsens at the latest evaluation.
    unfinished = [run for run in runs if run.status != "complete" and run.scores]
    steps = sorted({step for run in unfinished for step in (run.best()["step"], max(run.scores))})
    rows = [run.label() + [number(run.scores[s], 4, run.run_id) if s in run.scores
                           else text("—", muted=True) for s in steps] for run in runs]
    for column in range(len(HEAD), len(HEAD) + len(steps)):
        bold_lowest([row[column] for row in rows])
    return {"head": HEAD + [f"Step {s:,}" for s in steps], "rows": rows,
            "title": "Matched evaluations",
            "caption": "Validation PPL at the best and latest steps of each unfinished run. "
                       "A dash marks a step the run has yet to reach."}


def best_completed(runs: dict[str, Run]) -> list[Run]:
    """Keep one rate per model and cutoff, breaking exact ties by selection order."""
    winners = {}
    for run in runs.values():
        if run.status != "complete":
            continue
        key = run.model, run.cutoff
        if key not in winners or min(run.scores.values()) < min(winners[key].scores.values()):
            winners[key] = run
    return list(winners.values())


def tables(runs: dict[str, Run]) -> dict:
    completed, rates, pending = [], [], []
    for run in best_completed(runs):
        best = run.best()
        completed.append(run.model_cells() + [best, text(f"{best['step']:,}"), number(run.scores[STEPS], 4, run.run_id)])
        rates.append(run.model_cells() + [dict(text(f"{run.rate}×"), run_id=run.run_id)])
    for run in runs.values():
        if run.status == "complete":
            continue
        if run.scores:
            best = run.best()
            row = run.model_cells() + [best, text(f"{best['step']:,}")]
        else:
            row = run.model_cells() + [dict(text("—", muted=True), run_id=run.run_id), text("—", muted=True)]
        last = text(f"{max(run.scores):,}") if run.scores else text("—", muted=True)
        status = "Preflight" if run.status == "acceptance" else run.status.replace("_", " ").capitalize()
        pending.append(row + [last, text(status)])
    bold_lowest([row[len(MODEL_HEAD)] for row in completed])
    bold_lowest([row[-1] for row in completed])
    header = MODEL_HEAD + ["Best PPL", "Best step"]
    sections = [{"key": "completed", "title": "Completed runs", "tables": [
        {"head": header + ["Final PPL"], "rows": completed,
         "caption": "Transformer++ · 15 layers · width 896 · 7,570 steps · seed 42."},
        {"summary": "Best learning rates", "head": MODEL_HEAD + ["Best LR"], "rows": rates,
         "caption": "The 1× learning rate peaks at 0.001 and decays to 0.0001."}]}]
    stamp = max(run.updated for run in runs.values()).astimezone(ZoneInfo("America/New_York"))
    snapshot = f"Latest run update on {stamp:%d %B %Y at %H:%M %Z}."
    if pending:
        sections.append({"key": "progress", "title": "Unfinished runs", "tables": [
            {"head": header + ["Last eval", "Status"], "rows": pending,
             "caption": snapshot}]})
    lr = [runs[key] for key in LR_RUNS]
    finished = learning_rate_table([run for run in lr if run.status == "complete"])
    comparisons = [dict(finished, title="Completed runs")]
    if any(run.status != "complete" and run.scores for run in lr):
        progress = progress_table(lr)
        comparisons.append(dict(progress, caption=f"{snapshot} {progress['caption']}"))
    return {"truncated_powers": sections,
            "softmax_tpa": [{"key": "softmax-tpa", "title": "Softmax and truncated powers",
                             "tables": comparisons}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=[ROOT / STUDY],
                        help="Transformer++ runs directories containing the selected IDs")
    parser.add_argument("--paused", nargs="+", choices=SELECTED.values(), default=[],
                        help="run IDs verified to be on hold in Slurm")
    parser.add_argument("--queued", nargs="+", choices=SELECTED.values(), default=[],
                        help="run IDs waiting for resources in Slurm")
    args = parser.parse_args()
    runs = {}
    for key, run_id in SELECTED.items():
        path = next((root / run_id for root in args.runs if (root / run_id / "record.json").is_file()), None)
        if path is None:
            parser.error(f"Missing {run_id}. Supply the study's active runs directories with --runs.")
        runs[key] = load(path, paused=run_id in args.paused, queued=run_id in args.queued)
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(tables(runs), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
