"""Build the Truncated powers page and the softmax comparison on Learning-rate sweeps.

Run python3 site/data/truncated_powers.py only when asked to refresh the results.
The snapshot reports the best validation perplexity through each stated budget.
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
    "query": "r25fffc16c2f3", "sm1": "r9040f12f3d80", "sm2": "r2a732460bb4f",
    "sm3": "r0c8ff0604fc6", "r2": "r40be3b2983f7", "r4": "r74775f35e644",
    "r6": "rb1f5a5c6168a", "degree8": "ra4cd853c76ed", "gated": "r72b0a52d95c0",
}
CHOICES = {
    "Cutoff": ("r2", "r4", "r6", "r8", "learned", "sm2"),
    "Learning rate": ("sm1", "sm2", "sm3", "base", "learned"),
    "Linear term": ("degree8", "learned"),
    "Learning R": ("r6", "learned"),
    "Gated softmax": ("sm1", "gated", "base"),
    "Reference models": ("sm1", "query", "base", "learned"),
}
HEAD = ["Attention", "Cutoff <var>R</var>", "LR"]


@dataclass
class Run:
    run_id: str
    model: str
    cutoff: str
    rate: int
    status: str
    updated: datetime
    scores: dict[int, float]

    def label(self):
        return [text(self.model), text(self.cutoff, muted=self.cutoff == "—"), text(f"{self.rate}×")]

    def best(self, through=STEPS):
        value, step = min((v, s) for s, v in self.scores.items() if s <= through)
        return dict(number(value, 4, self.run_id), step=step)


def load(run: Path, paused: bool = False) -> Run:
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
        label = "TPA" if mode == "full" else "TPA (8 only)"
        prefix = "Learned from" if model["attention_b1_learn_cutoff"] else "Fixed at"
        cutoff = f"{prefix} {model['attention_b1_cutoff']:g}"
    elif mode == "gated_softmax":
        label = "Gated softmax"
    elif model["attention_backend"] == "cudnn" and model["attention_normalization"]:
        label = "Softmax"
    elif model["attention_degree"] == 8 and model["attention_coefficient_conditioning"] == "query":
        label = "Query polynomial (8)"
    else:
        raise ValueError(f"Unknown attention for {run.name}")

    rate = optim["learning_rate"] * 1000
    if rate not in (1, 2, 3) or not math.isclose(optim["min_learning_rate"], rate / 10000):
        raise ValueError(f"Unexpected LR for {run.name}")
    scores = {}
    with (run / "metrics.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            step, ppl = row["step"], row["validation_perplexity"]
            if step <= max(scores, default=0) or not math.isfinite(ppl) or ppl < 1:
                raise ValueError(f"Invalid validation at {run.name} step {step}")
            scores[step] = ppl
    status = record["status"]
    if paused:
        # Slurm can hold a requeued job whose record still says submitted.
        if status != "submitted":
            raise ValueError(f"Cannot mark {run.name} paused with status {status}")
        status = "paused"
    result = Run(run.name, label, cutoff, int(rate),
                 status, datetime.fromisoformat(record["updated_utc"]), scores)
    best = json.loads((run / "best_validation.json").read_bytes())
    if (max(scores) != record["step"] or (status == "complete" and max(scores) != STEPS)
            or result.best()["step"] != best["step"] or result.best()["value"] != best["validation_perplexity"]):
        raise ValueError(f"Validation files disagree for {run.name}. Check for a save in progress.")
    return result


def matched(choice: str, runs: list[Run]) -> dict:
    # Use only shared evaluations. In particular, do not carry an unfinished
    # run's last score forward to a later step reached by another run.
    shared = sorted(set.intersection(*(set(run.scores) for run in runs)))
    milestones = [s for s in shared if s % 500 == 0 or s == shared[-1]]
    steps = milestones[-4:]
    rows = [run.label() + [run.best(s) for s in steps] for run in runs]
    for column in range(len(HEAD), len(HEAD) + len(steps)):
        bold_lowest([row[column] for row in rows])
    caption = "Best validation PPL through each step. The lowest value in each column is bold."
    if choice == "Cutoff":
        caption += " Fixed cutoffs 2, 4 and 8 use fused Triton. Both runs starting at 6 use blocked attention."
    return {"choice": choice, "head": HEAD + [f"Step {s:,}" for s in steps], "rows": rows,
            "caption": caption}


def tables(runs: dict[str, Run]) -> dict:
    completed, pending = [], []
    for run in runs.values():
        best = run.best()
        row = run.label() + [best, text(f"{best['step']:,}")]
        if run.status == "complete":
            completed.append(row)
        else:
            pending.append(row + [text(f"{max(run.scores):,}"), text(run.status.replace("_", " ").capitalize())])
    bold_lowest([row[len(HEAD)] for row in completed])
    header = HEAD + ["Best PPL", "Best step"]
    sections = [{"key": "completed", "title": "Completed runs", "tables": [
        {"head": header, "rows": completed,
         "caption": "Transformer++ · 15 layers · width 896 · 7,570 steps · seed 42. "
                    "The 1× learning rate peaks at 0.001 and decays to 0.0001."}]}]
    comparisons = [matched(name, [runs[key] for key in keys]) for name, keys in CHOICES.items()]
    sections.append({"key": "comparisons", "title": "Equal training budgets",
                     "selector": "Compare runs by", "tables": comparisons})
    stamp = max(run.updated for run in runs.values()).astimezone(ZoneInfo("America/New_York"))
    snapshot = f"Measurements through {stamp:%d %B %Y, %H:%M %Z}."
    if pending:
        sections.append({"key": "progress", "title": "Unfinished runs", "tables": [
            {"head": header + ["Last evaluation", "Status"], "rows": pending,
             "caption": f"{snapshot} These runs have trained for different lengths. Compare them at equal steps above."}]})
    lr = next(t for t in comparisons if t["choice"] == "Learning rate")
    return {"truncated_powers": sections,
            "softmax_tpa": [{"key": "softmax-tpa", "title": "Softmax and truncated powers",
                             "tables": [dict(lr, caption=f"{snapshot} {lr['caption']}")]}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, default=[ROOT / STUDY],
                        help="Transformer++ runs directories containing the selected IDs")
    parser.add_argument("--paused", nargs="+", choices=SELECTED.values(), default=[],
                        help="run IDs verified to be on hold in Slurm")
    args = parser.parse_args()
    runs = {}
    for key, run_id in SELECTED.items():
        path = next((root / run_id for root in args.runs if (root / run_id / "record.json").is_file()), None)
        if path is None:
            parser.error(f"Missing {run_id}. Supply the study's active runs directories with --runs.")
        runs[key] = load(path, run_id in args.paused)
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(tables(runs), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
