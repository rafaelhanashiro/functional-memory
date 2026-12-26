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
    "l1_r4_lr5": "r4ead87192347", "l1_separate": "r007c51bf6328",
    "mixture": "r30614466ffc2", "mixture_separate": "rbb9c9587520b",
    "query": "r25fffc16c2f3",
    "sm1": "r9040f12f3d80", "sm2": "r2a732460bb4f", "sm3": "r0c8ff0604fc6",
    "sm4": "rb419927015bc", "sm5": "r0b49a68c245c", "sm6": "rd2e360c25bd4",
    "r2": "r40be3b2983f7", "r4": "r74775f35e644",
    "r6": "rb1f5a5c6168a", "degree8": "ra4cd853c76ed", "gated": "r72b0a52d95c0",
}
LR_RUNS = ("sm1", "sm2", "sm3", "sm4", "sm5", "sm6",
           "base", "learned", "r8", "r6", "r4", "r2",
           "l1", "l1_r4", "l1_r3", "l1_r2", "l1_r4_lr5", "l1_separate", "mixture", "mixture_separate")
MODEL_HEAD = ["Attention", "Initial <var>γ</var>"]
HEAD = MODEL_HEAD + ["LR"]
GAINS = ("The softmax mixture applies TPA’s signed coefficients to two softmax distributions. "
         "In models with two gains, each head learns a separate QK scale for each term.")
GAMMA = ("The initial score multiplier is exp(<var>γ</var>), so −ln 4 gives ¼. "
         "† These runs learned both a QK scale and a divisor for one effective gain per head.")
MIXTURE = ("The softmax branches use 8 and 1 times the scaled scores, "
           "so their initial multipliers are 2 and 0.25.")


def initial_gamma(model: dict) -> str:
    """Combine the recorded QK gain and any TPA divisor before taking the logarithm."""
    gain = model.get("qk_norm_head_scale_initial", 1.0)
    tpa = model.get("attention_b1") in ("full", "degree8")
    learned = tpa and model.get("attention_b1_learn_cutoff", False)
    divisor = model.get("attention_b1_cutoff") if tpa else None
    if divisor is None and not learned:
        divisor = 1.0
    if divisor is None or not math.isfinite(divisor) or divisor <= 0:
        raise ValueError("Expected a finite positive initial TPA divisor")
    gain /= divisor
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("Expected a finite positive initial score multiplier")
    if gain == 1:
        label = "0"
    elif gain < 1 and (1 / gain).is_integer():
        label = f"−ln {1 / gain:g}"
    else:
        label = f"ln {gain:g}"
    return label + ("†" if learned else "")


@dataclass
class Run:
    run_id: str
    model: str
    gamma: str
    rate: int
    status: str
    updated: datetime
    scores: dict[int, float]

    def model_cells(self):
        return [text(self.model), text(self.gamma)]

    def label(self):
        return self.model_cells() + [text(f"{self.rate}×")]

    def best(self, through=STEPS):
        value, step = min((v, s) for s, v in self.scores.items() if s <= through)
        return dict(number(value, 4, self.run_id), step=step)


def load(run: Path, *, paused: bool = False, queued: bool = False, interrupted: bool = False) -> Run:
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
    separate = model.get("attention_b1_per_degree_scale", False)
    if separate or mode == "softmax_mixture":
        expected_divisor = 1.0 if mode == "full" else None
        if (mode not in ("full", "softmax_mixture") or model["attention_b1_normalization"] != "l1"
                or model["attention_b1_learn_cutoff"] or model["attention_b1_cutoff"] != expected_divisor
                or model["qk_norm_head_scale_initial"] != 0.25):
            raise ValueError(f"Unexpected gain comparison for {run.name}")
    if mode in ("full", "degree8"):
        label = "TPA (L2)" if mode == "full" else "TPA (8 only)"
        normalization = model.get("attention_b1_normalization", "l2")
        if normalization == "l1" and mode == "full":
            label = "TPA (L1, two gains)" if separate else "TPA (L1)"
        elif normalization != "l2":
            raise ValueError(f"Unexpected TPA normalization for {run.name}")
    elif mode == "softmax_mixture":
        label = "Softmax mixture (two gains)" if separate else "Softmax mixture"
    elif mode == "gated_softmax":
        label = "Gated softmax"
    elif (model["attention_backend"] == "cudnn" and model["attention_normalization"]
          and model["attention_degree"] is None):
        label = "Softmax"
    elif model["attention_degree"] == 8 and model["attention_coefficient_conditioning"] == "query":
        label = "Query (<var>m</var> = 8)"
    else:
        raise ValueError(f"Unknown attention for {run.name}")

    rate = optim["learning_rate"] * 1000
    if rate not in (1, 2, 3, 4, 5, 6) or not math.isclose(optim["min_learning_rate"], rate / 10000):
        raise ValueError(f"Unexpected LR for {run.name}")
    status = record["status"]
    if paused or queued or interrupted:
        # A requeue or interruption may leave the previous attempt's live status on disk.
        if sum((paused, queued, interrupted)) != 1 or status not in ("submitted", "acceptance", "running", "paused"):
            raise ValueError(f"Invalid queue status for {run.name} with record status {status}")
        status = "interrupted" if interrupted else "paused" if paused else "queued"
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
    result = Run(run.name, label, initial_gamma(model), int(rate), status, datetime.fromisoformat(updated), scores)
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
    caption = "Best validation PPL through each step. The lowest value in each column is bold. " + GAMMA + " " + MIXTURE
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
    """Select initial log gain and LR together per model, breaking exact ties by selection order."""
    winners = {}
    for run in runs.values():
        if run.status != "complete":
            continue
        key = run.model
        if key not in winners or min(run.scores.values()) < min(winners[key].scores.values()):
            winners[key] = run
    return list(winners.values())


def tables(runs: dict[str, Run]) -> dict:
    completed, configs, all_results, pending = [], [], [], []
    for run in best_completed(runs):
        best = run.best()
        completed.append([text(run.model), best, text(f"{best['step']:,}"), number(run.scores[STEPS], 4, run.run_id)])
        configs.append(run.model_cells() + [dict(text(f"{run.rate}×"), run_id=run.run_id)])
    for run in runs.values():
        if run.status == "complete":
            all_results.append(run.label() + [run.best(), number(run.scores[STEPS], 4, run.run_id)])
            continue
        if run.scores:
            best = run.best()
            row = run.model_cells() + [best, text(f"{best['step']:,}")]
        else:
            row = run.model_cells() + [dict(text("—", muted=True), run_id=run.run_id), text("—", muted=True)]
        last = text(f"{max(run.scores):,}") if run.scores else text("—", muted=True)
        status = "Preflight" if run.status == "acceptance" else run.status.replace("_", " ").capitalize()
        pending.append(row + [last, text(status)])
    bold_lowest([row[1] for row in completed])
    bold_lowest([row[-1] for row in completed])
    all_results.sort(key=lambda row: row[-2]["value"])
    metrics = ["Best PPL", "Best step"]
    sections = [{"key": "completed", "title": "Completed runs", "tables": [
        {"head": ["Attention", *metrics, "Final PPL"], "rows": completed,
         "caption": "Transformer++ · 15 layers · width 896 · 7,570 steps · seed 42. " + GAINS},
        {"summary": "Best configurations", "head": HEAD, "rows": configs,
         "caption": "The 1× learning rate peaks at 0.001 and decays to 0.0001. " + GAMMA + " " + MIXTURE},
        {"summary": f"All {len(all_results)} completed runs", "head": HEAD + ["Best PPL", "Final PPL"],
         "rows": all_results, "caption": "Sorted by best validation PPL. Final PPL is measured at step 7,570. " + GAMMA}]}]
    stamp = max(run.updated for run in runs.values()).astimezone(ZoneInfo("America/New_York"))
    snapshot = f"Latest run update on {stamp:%d %B %Y at %H:%M %Z}."
    if pending:
        sections.append({"key": "progress", "title": "Unfinished runs", "tables": [
            {"head": MODEL_HEAD + metrics + ["Last eval", "Status"], "rows": pending,
             "caption": snapshot + " " + GAMMA}]})
    lr = [runs[key] for key in LR_RUNS]
    finished = learning_rate_table([run for run in lr if run.status == "complete"])
    comparisons = [dict(finished, title="Completed runs")]
    if any(run.status != "complete" and run.scores for run in lr):
        progress = progress_table(lr)
        comparisons.append(dict(progress, caption=f"{snapshot} {progress['caption']} {GAMMA}"))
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
    parser.add_argument("--interrupted", nargs="+", choices=SELECTED.values(), default=[],
                        help="unfinished IDs whose Slurm jobs ended while the record still showed a live run")
    args = parser.parse_args()
    runs = {}
    for key, run_id in SELECTED.items():
        path = next((root / run_id for root in args.runs if (root / run_id / "record.json").is_file()), None)
        if path is None:
            parser.error(f"Missing {run_id}. Supply the study's active runs directories with --runs.")
        runs[key] = load(path, paused=run_id in args.paused, queued=run_id in args.queued,
                         interrupted=run_id in args.interrupted)
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(tables(runs), indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
