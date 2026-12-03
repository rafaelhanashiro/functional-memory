"""Compare learned color distributions on seen and unseen four-bit query–key pairs."""
import csv
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs


DIRECTORY = Path(__file__).resolve().parent
MODELS = {"exp": ("Exponential", "#236b8c"), "poly4": ("Polynomial", "#b04c23")}
RULES = {"extremes": "Both extremes", "monotone": "Monotone"}
SPLITS = ("train_support", "heldout")
SEEDS = (0, 1, 2)
METRICS = ("answer_kl", "uniform_answer_kl", "answer_nll", "validation_nll",
           "max_probability_error", "mean_noncolor_mass")


MOTIF_FIELDS = ("opposite_half_exact_prompts", "p_opposite", "p_half", "p_exact")


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_outcomes(directory):
    root = directory.parents[2]
    selection = yaml.safe_load((directory / "selection.yaml").read_bytes())
    entries = selection["runs"]
    expected = set(product(RULES, MODELS, SEEDS))
    if (selection["study"] != "experiments/bottom_up" or len(entries) != len(expected)
            or {(e["rule"], e["model"], e["seed"]) for e in entries} != expected
            or len({e["run_id"] for e in entries}) != len(expected)):
        raise ValueError("Expected a distinct run for every rule, model and seed")
    verify_pinned_runs(root, [dict(e, study="bottom_up") for e in entries])
    rows = []
    for e in entries:
        run = root / selection["study"] / "runs" / e["run_id"]
        cfg = yaml.safe_load((run / "config.yaml").read_bytes())
        if (cfg["train"]["seed"] != e["seed"] or cfg["data"]["dataset_config"] != e["rule"]
                or cfg["model"]["attention_degree"] != (None if e["model"] == "exp" else 4)):
            raise ValueError(f"Selected coordinates disagree with recipe for {run.name}")
        record = json.loads((run / "record.json").read_bytes())
        identity = {key: e[key] for key in ("rule", "model", "seed", "run_id")}
        identity["status"] = record["status"]
        if record["status"] != "complete":
            rows.append(identity)
            continue
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        steps = [m["step"] for m in metrics]
        if not steps or steps != sorted(set(steps)) or steps[-1] != cfg["optim"]["total_steps"]:
            raise ValueError(f"Missing fixed-budget endpoint or unordered evaluations in {run.name}")
        best = min(metrics, key=lambda m: (m["by_split"]["train_support"]["answer_kl"], -m["step"]))
        completion = json.loads((run / "completion.json").read_bytes())
        retained = json.loads((run / "best_validation.json").read_bytes())
        if (metrics[-1]["step"] != completion["step"] or best["step"] != retained["step"]
                or best["step"] != record["selected_checkpoint"]["step"]):
            raise ValueError(f"Terminal or training-support-best checkpoint disagrees for {run.name}")
        for checkpoint, observation in (("terminal", metrics[-1]), ("best", best)):
            for split in SPLITS:
                values = observation["by_split"][split]
                fields = {k: values[k] for k in METRICS}
                if not all(np.isfinite(list(fields.values()))) or values["uniform_answer_kl"] <= 0:
                    raise ValueError(f"Invalid distribution measurements in {run.name}")
                entropy = values["answer_nll"] - values["answer_kl"]
                if not np.isclose(values["uniform_answer_kl"], np.log(3) - entropy, atol=2e-6, rtol=1e-5):
                    raise ValueError(f"Uniform-color KL disagrees with teacher entropy in {run.name}")
                motif = values["zero_two_four"]
                fields["opposite_half_exact_prompts"] = motif["prompts"]
                if motif["prompts"]:
                    weights = [9, 1, 9] if e["rule"] == "extremes" else [1, 3, 9]
                    if (motif["match_counts"] != [0, 2, 4]
                            or not np.allclose(motif["target"], np.asarray(weights)/sum(weights))):
                        raise ValueError(f"Unexpected opposite, half and exact targets in {run.name}")
                    fields.update(zip(MOTIF_FIELDS[1:], motif["predicted"], strict=True))
                rows.append(dict(identity, checkpoint=checkpoint, step=observation["step"], split=split,
                                 **fields, uniform_gap_closed=1-values["answer_kl"]/values["uniform_answer_kl"]))
    return rows


def pair_seeds(rows):
    indexed = {(r["rule"], r["seed"], r["model"], r.get("checkpoint"), r.get("split")): r for r in rows}
    pairs = []
    for rule, seed, which, split in product(RULES, SEEDS, ("terminal", "best"), SPLITS):
        pair = dict(rule=rule, seed=seed, checkpoint=which, split=split)
        selected = [indexed.get((rule, seed, model, which, split)) for model in MODELS]
        for model, row in zip(MODELS, selected, strict=True):
            if row is not None:
                pair[model + "_run_id"] = row["run_id"]
                pair[model + "_answer_kl"] = row["answer_kl"]
        if all(selected):
            exp, poly = selected
            if not np.isclose(exp["uniform_answer_kl"], poly["uniform_answer_kl"], rtol=1e-9, atol=1e-10):
                raise ValueError("Model pair refers to different uniform-color baselines")
            pair["exp_minus_poly_kl"] = exp["answer_kl"] - poly["answer_kl"]
        pairs.append(pair)
    return pairs


def plot(path, rows):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.7, 3.5), layout="constrained")
    for axis, (rule, title) in zip(axes, RULES.items(), strict=True):
        for x, split in enumerate(SPLITS):
            subset = [r for r in rows if r["rule"] == rule and r.get("split") == split
                      and r.get("checkpoint") == "terminal"]
            if subset:
                reference = subset[0]["uniform_answer_kl"]
                axis.hlines(reference, x-.33, x+.33, color="#555555", ls="--", lw=1.1)
            for seed in SEEDS:
                pair = {r["model"]: r for r in subset if r["seed"] == seed}
                offset = .04 * (seed - 1)
                points = [(x+shift+offset, pair[model]["answer_kl"], color)
                          for (model, (_, color)), shift in zip(MODELS.items(), (-.14, .14), strict=True)
                          if model in pair]
                if len(points) == 2:
                    axis.plot([p[0] for p in points], [p[1] for p in points], color="#bebebe", lw=.9)
                for px, py, color in points:
                    axis.scatter(px, py, color=color, s=25, zorder=3)
        axis.set_xticks([0, 1], ["Seen pairs", "Held-out pairs"])
        axis.set_xlim(-.46, 1.46)
        axis.set_title(title)
        axis.set_yscale("symlog", linthresh=.001)
        axis.grid(axis="y", alpha=.18)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Answer KL (nats)")
    handles = [plt.Line2D([], [], marker="o", color=color, ls="", label=label)
               for label, color in MODELS.values()]
    handles.append(plt.Line2D([], [], color="#555555", ls="--", label="Uniform colors"))
    fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
    fig.savefig(path, dpi=170, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def summarize(directory=DIRECTORY):
    rows = read_outcomes(directory)
    write_csv(directory/"summary.csv", ("rule", "model", "seed", "run_id", "status", "checkpoint", "step",
                                        "split", *METRICS, "uniform_gap_closed", *MOTIF_FIELDS), rows)
    write_csv(directory/"paired.csv", ("rule", "seed", "checkpoint", "split", "exp_run_id", "poly4_run_id",
                                       "exp_answer_kl", "poly4_answer_kl", "exp_minus_poly_kl"), pair_seeds(rows))
    plot(directory/"answer_kl.png", rows)


if __name__ == "__main__":
    summarize()
