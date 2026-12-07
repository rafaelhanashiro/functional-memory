"""Evaluate changes in answer probabilities and head weights under a one-token switch."""
import argparse
import csv
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs


DIRECTORY = Path(__file__).resolve().parent
RULES = {"redundant": 3, "independent": 4}
TARGET = {"redundant": np.array([1., 9., 9., 0., 0.]) / 19,
          "independent": np.array([1., 3., 9., 0., 0.]) / 13}
POSITIONS = ("first", "second", "third", "draw_a", "draw_b")
KEYS = ("first", "second", "third", "query")
ORDERS = list(permutations(range(3)))
MODELS = {"exp": ("Exponential", "#216b8a"), "poly4": ("Polynomial", "#ac4a23")}
IDENTITY = ("model", "seed", "run_id", "checkpoint", "step")
BASE = ("model", "seed", "run_id", "status", "stop_reason", "checkpoint", "step")
AGGREGATE = ("answer_kl", "max_probability_error", "validation_nll", "max_switch_error",
             "mean_head_share_tv_between_cues")
BY_RULE = ("rule", "answer_kl", "max_probability_error", *(f"p_{p}" for p in POSITIONS),
           *(f"head_share_{k}" for k in KEYS))
SWITCH = ("order", *(f"delta_{p}" for p in POSITIONS), "max_switch_error",
          *(f"delta_head_share_{k}" for k in KEYS))


def write_csv(path, fields, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def measure_snapshot(snapshot, metric, identity):
    """Reconstruct each conditional prediction and pair both markers on the same order."""
    if snapshot["step"] != metric["step"]:
        raise ValueError("Probe and evaluation steps differ")
    cases = {(c["rule"], tuple(c["colors"])): c for c in snapshot["permutations"]}
    expected_prompts = {(rule, order) for rule in RULES for order in ORDERS}
    if set(cases) != expected_prompts or len(snapshot["permutations"]) != len(expected_prompts):
        raise ValueError("Expected both cues on all six color orderings")

    probs, shares, rule_rows = {}, {}, []
    for rule, token in RULES.items():
        group = [cases[rule, order] for order in ORDERS]
        if any(case["query_token"] != token for case in group):
            raise ValueError("Query token disagrees with assigned rule")
        pred = np.array([c["answer_probs"] for c in group], dtype=float)
        weights = np.array([c["weights"] for c in group], dtype=float)
        if (pred.shape != (6, 5) or not np.isfinite(pred).all() or (pred < 0).any() or (pred[:, :3] == 0).any()
                or not np.allclose(pred.sum(axis=1), 1, atol=2e-6, rtol=0)):
            raise ValueError("Invalid answer distributions")
        if (weights.shape != (6, 4) or not np.isfinite(weights).all() or (weights < 0).any()
                or (weights.sum(axis=1) <= 0).any()):
            raise ValueError("Invalid kernel weights")
        probs[rule] = pred
        shares[rule] = weights / weights.sum(axis=1, keepdims=True)
        target = TARGET[rule]
        kl = np.mean(np.sum(target[:3] * np.log(target[:3] / pred[:, :3]), axis=1))
        worst = np.max(np.abs(target - pred))
        values = metric["by_rule"][rule]
        if not (np.allclose(pred.mean(axis=0), values["mean_answer_probs"], atol=2e-6)
                and np.isclose(kl, values["answer_kl"], atol=2e-6)
                and np.isclose(worst, values["max_probability_error"], atol=2e-6)):
            raise ValueError("Per-cue probe disagrees with recorded evaluation")
        row = dict(identity, rule=rule, answer_kl=kl, max_probability_error=worst)
        row.update(zip((f"p_{p}" for p in POSITIONS), pred.mean(axis=0), strict=True))
        row.update(zip((f"head_share_{k}" for k in KEYS), shares[rule].mean(axis=0), strict=True))
        rule_rows.append(row)

    if not (np.isclose(metric["answer_kl"], np.mean([r["answer_kl"] for r in rule_rows]), atol=2e-6)
            and np.isclose(metric["max_probability_error"], max(r["max_probability_error"] for r in rule_rows), atol=2e-6)):
        raise ValueError("Aggregate evaluation disagrees with the two rules")
    delta = probs["independent"] - probs["redundant"]
    target_delta = TARGET["independent"] - TARGET["redundant"]
    head_delta = shares["independent"] - shares["redundant"]
    errors = np.abs(delta - target_delta).max(axis=1)
    switch_rows = []
    for i, order in enumerate(ORDERS):
        row = dict(identity, order=" ".join(map(str, order)), max_switch_error=errors[i])
        row.update(zip((f"delta_{p}" for p in POSITIONS), delta[i], strict=True))
        row.update(zip((f"delta_head_share_{k}" for k in KEYS), head_delta[i], strict=True))
        switch_rows.append(row)
    changes = dict(max_switch_error=errors.max(),
                   mean_head_share_tv_between_cues=np.abs(head_delta).sum(axis=1).mean() / 2)
    return changes, rule_rows, switch_rows


def plot_switch(rows, path):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.3, 3.5), layout="constrained")
    target = 100 * (TARGET["independent"] - TARGET["redundant"])[:3]
    for ax, (model, (label, color)) in zip(axes, MODELS.items(), strict=True):
        ax.axhline(0, color="#929aa3", lw=.7)
        for i, position in enumerate(POSITIONS[:3]):
            for seed, marker in enumerate(("o", "s", "^")):
                points = [r for r in rows if r["model"] == model and r["seed"] == seed and r["checkpoint"] == "terminal"]
                ax.scatter(i + (seed - 1) * .13 + np.linspace(-.04, .04, len(points)),
                           [100 * r[f"delta_{position}"] for r in points], s=15, marker=marker, c=color, alpha=.70)
            ax.plot([i - .25, i + .25], [target[i]] * 2, color="#20262d", lw=1.8,
                    label="Target change" if i == 0 else None)
        ax.set_title(label)
        ax.set_xticks(range(3), labels=["First color", "Second color", "Third color"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.16)
    axes[0].set_ylabel("Change in answer probability\nDRAW_B minus DRAW_A (percentage points)")
    axes[1].legend(frameon=False, loc="lower right")
    fig.savefig(path, dpi=170, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def read_phase(directory, filename, expected, pin_probes):
    path = directory / filename
    selection = yaml.safe_load(path.read_bytes())
    entries = selection["runs"]
    if (selection["study"] != "experiments/bottom_up" or len(entries) != len(expected)
            or len({e["run_id"] for e in entries}) != len(expected)
            or {(e["model"], e["seed"]) for e in entries} != expected):
        raise ValueError("Expected one selected run per model and seed from the bottom-up study")
    root = directory.parents[2]
    verify_pinned_runs(root, [dict(e, study="bottom_up") for e in entries])
    summary, rules, switches, traces = [], [], [], {}
    for e in entries:
        run = root / selection["study"] / "runs" / e["run_id"]
        identity = {field: e[field] for field in ("model", "seed", "run_id")}
        record = json.loads((run / "record.json").read_bytes())
        config = yaml.safe_load((run / "config.yaml").read_bytes())
        if (config["train"]["seed"] != e["seed"]
                or config["model"]["attention_degree"] != (4 if e["model"] == "poly4" else None)):
            raise ValueError("Model or seed differs from selected recipe")
        status = record["status"]
        if status != "complete":
            summary.append(dict(identity, status=status))
            continue
        metrics = [json.loads(s) for s in (run / "metrics.jsonl").read_text().splitlines()]
        if not metrics or [r["step"] for r in metrics] != sorted({r["step"] for r in metrics}):
            raise ValueError("Missing or unordered evaluations")
        best = min(metrics, key=lambda r: (r["answer_kl"], -r["step"]))
        terminal = metrics[-1]
        traces[e["model"], e["seed"]] = (e["run_id"], metrics, e.get("original_run_id"))
        best_record = json.loads((run / "best_validation.json").read_bytes())
        completion = json.loads((run / "completion.json").read_bytes())
        if (best["step"] != best_record["step"] or best["step"] != record["selected_checkpoint"]["step"]
                or terminal["step"] != completion["step"]):
            raise ValueError("Terminal or validation-best step differs from its record")
        raw = (run / "head_probe.json").read_bytes()
        digest = sha256(raw).hexdigest()
        if pin_probes:
            e["probe_sha256"] = digest
        elif e.get("probe_sha256") != digest:
            raise ValueError(f"Missing or stale head probe pin for {run.name}")
        probe = json.loads(raw)
        for which, metric in (("terminal", terminal), ("best", best)):
            key = dict(identity, checkpoint=which, step=metric["step"])
            extra, rule_rows, pairs = measure_snapshot(probe[which], metric, key)
            summary.append(dict(key, status=status, stop_reason=completion["stop_reason"], **extra,
                                **{k: metric[k] for k in ("answer_kl", "max_probability_error", "validation_nll")}))
            rules.extend(rule_rows)
            switches.extend(pairs)
    if pin_probes:
        path.write_text(yaml.safe_dump(selection, sort_keys=False, allow_unicode=True))
    return summary, rules, switches, traces


def compare_prefixes(original, repeat):
    count = min(len(original), len(repeat))
    before, after = original[:count], repeat[:count]
    # The records contain only ordinary JSON scalars, lists and per-rule dicts.
    for a, b in zip(before, after, strict=True):
        if any(a[field] != b[field] for field in ("step", "examples", "learning_rate")):
            raise ValueError("Repeated steps, example counts or learning rates differ in the original prefix")
    first_change = next((a["step"] for a, b in zip(before, after) if a != b), None)
    kl_diff = max(abs(a["by_rule"][rule]["answer_kl"] - b["by_rule"][rule]["answer_kl"])
                  for a, b in zip(before, after) for rule in RULES)
    prob_diff = max(np.max(np.abs(np.array(a["by_rule"][rule]["mean_answer_probs"])
                                  - b["by_rule"][rule]["mean_answer_probs"]))
                    for a, b in zip(before, after) for rule in RULES)
    return dict(shared_evaluations=count, shared_last_step=before[-1]["step"], initial_eval_exact=before[0] == after[0],
                prefix_exact=first_change is None, first_different_step=first_change,
                max_per_rule_answer_kl_difference=kl_diff, max_mean_probability_difference=prob_diff)


def write_phase(directory, result, prefix):
    summary, rules, switches, _ = result
    write_csv(directory / f"{prefix}summary.csv", (*BASE, *AGGREGATE), summary)
    write_csv(directory / f"{prefix}by_rule.csv", (*IDENTITY, *BY_RULE), rules)
    write_csv(directory / f"{prefix}cue_switch.csv", (*IDENTITY, *SWITCH), switches)


def summarize(directory=DIRECTORY, pin_probes=False):
    expected = {(m, s) for m in MODELS for s in range(3)}
    base = read_phase(directory, "selection.yaml", expected, pin_probes)
    write_phase(directory, base, "")
    plot_switch(base[2], directory / "cue_switch.png")
    if (directory / "extension_selection.yaml").is_file():
        repeat = read_phase(directory, "extension_selection.yaml", {("exp", 2), ("poly4", 1)}, pin_probes)
        write_phase(directory, repeat, "extended_")
        pairs = []
        for coordinate, (rid, repeat_metrics, selected_original) in repeat[3].items():
            original_id, original_metrics, _ = base[3][coordinate]
            if rid == original_id or selected_original != original_id:
                raise ValueError("Matched repeat must reference its selected original and have a fresh run ID")
            pairs.append(dict(model=coordinate[0], seed=coordinate[1], original_run_id=original_id, run_id=rid,
                              **compare_prefixes(original_metrics, repeat_metrics)))
        fields = ("model", "seed", "original_run_id", "run_id", "shared_evaluations", "shared_last_step",
                  "initial_eval_exact", "prefix_exact", "first_different_step", "max_per_rule_answer_kl_difference",
                  "max_mean_probability_difference")
        write_csv(directory / "extension_prefixes.csv", fields, pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin-probes", action="store_true")
    summarize(pin_probes=parser.parse_args().pin_probes)
