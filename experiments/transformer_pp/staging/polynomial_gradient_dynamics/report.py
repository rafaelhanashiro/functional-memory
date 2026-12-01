"""Regenerate polynomial gradient-dynamics results from pinned compact run measurements."""
from __future__ import annotations

import json
import math
import statistics
from collections.abc import Sequence
from pathlib import Path

import yaml

from scaffolds.records.selections import verify_pinned_runs


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BEGIN = "<!-- BEGIN GENERATED RESULTS -->"
END = "<!-- END GENERATED RESULTS -->"
ARMS = {
    "static_native": "Learned static, trained coefficients",
    "static_reset": "Learned static, Taylor coefficients",
    "taylor_native": "Fixed Taylor, trained with Taylor coefficients",
}


def paired_loss(first: list[float], second: list[float]) -> tuple[float, float, float]:
    differences = [a - b for a, b in zip(first, second, strict=True)]
    mean = statistics.mean(differences)
    sem = statistics.stdev(differences) / math.sqrt(len(differences))
    half_width = statistics.NormalDist().inv_cdf(.975) * sem
    return mean, mean - half_width, mean + half_width


def reset_tables(rows: list[dict], expected_sequences: int) -> str:
    arms = {row["condition"]: row for row in rows}
    if set(arms) != set(ARMS) or len(arms) != len(rows):
        raise ValueError("Expected one measurement per evaluation condition")
    lines = ["| Frozen checkpoint and coefficients | NLL (nats/token) | PPL |", "| --- | ---: | ---: |"]
    for arm, label in ARMS.items():
        row = arms[arm]
        losses = row["sequence_nll"]
        if len(losses) != expected_sequences or not all(math.isfinite(value) for value in losses):
            raise ValueError(f"Incomplete or nonfinite sequence losses in {arm}")
        if not math.isclose(statistics.mean(losses), row["nll"], abs_tol=2e-6):
            raise ValueError(f"Sequence losses disagree with the full-set loss in {arm}")
        lines.append(f"| {label} | {row['nll']:.6f} | {row['perplexity']:.4f} |")

    lines.extend(["", "| Difference | Δ NLL (nats/token) | Paired 95% interval | Δ PPL | Packed rows with higher loss |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    contrasts = [
        ("Reset minus trained coefficients on the static backbone", "static_reset", "static_native"),
        ("Static-trained minus Taylor-trained backbone, both using Taylor", "static_reset", "taylor_native"),
    ]
    for label, first, second in contrasts:
        delta, lo, hi = paired_loss(arms[first]["sequence_nll"], arms[second]["sequence_nll"])
        delta_ppl = arms[first]["perplexity"] - arms[second]["perplexity"]
        worse = sum(a > b for a, b in zip(arms[first]["sequence_nll"], arms[second]["sequence_nll"], strict=True))
        lines.append(f"| {label} | {delta:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {delta_ppl:+.4f} "
                     f"| {worse:,}/{expected_sequences:,} |")
    return "\n".join(lines)


def training_table(runs: dict, root: Path) -> str:
    lines = ["| Completed training run | Run ID | Validation-best PPL (step) | Terminal PPL (step) |",
             "| --- | --- | ---: | ---: |"]
    for role, label in (
        ("learned_static_parent", "Static, original"),
        ("static_dynamics", "Static, gradient diagnostic"),
        ("query_parent", "Query-conditioned, original"),
        ("query_dynamics", "Query-conditioned, gradient diagnostic"),
        ("fixed_taylor_parent", "Fixed Taylor control"),
        ("sos_parent", "Exp-prefactored query SoS, original"),
    ):
        run = runs[role]
        best, last = (json.loads((root / run["sources"][name]["path"]).read_text())
                      for name in ("best_validation.json", "completion.json"))
        run_id = run["run_id"]
        lines.append(f"| {label} | [{run_id}](../../runs/{run_id}/) "
                     f"| {best['validation_perplexity']:.4f} ({best['step']:,}) "
                     f"| {last['validation_perplexity']:.4f} ({last['final_step']:,}) |")
    return "\n".join(lines)


def historical_floor_table(runs: dict, root: Path, settings: dict) -> str:
    threshold, cutoff = settings["rms_threshold"], settings["clip_after_update"]
    table = ["| Historical model | Windows below the RMS floor | Minimum pre-RMSNorm head output RMS "
             f"| Clipped updates after step {cutoff:,} |", "| --- | ---: | ---: | ---: |"]
    for role, name in (("raw_sos_parent", "Raw query SoS"), ("query_dynamics", "Direct query polynomial")):
        run = runs[role]
        sources = run["sources"]
        model = yaml.safe_load((root / sources["config.yaml"]["path"]).read_text())["model"]
        if not math.isclose(math.sqrt(model["rms_norm_eps"]), threshold):
            raise ValueError(f"RMS threshold differs from the head RMSNorm floor for {role}")
        previous, clipped, updates = 0, 0, 0
        minima = []
        with (root / sources["metrics.jsonl"]["path"]).open() as stream:
            for line in stream:
                row = json.loads(line)
                step, start = row["step"], row["training_window_start_step"]
                count = step - start
                if (start != previous or count <= 0 or start < cutoff < step
                        or row["train_telemetry_update_count"] != count or row["train_gradient_norm_count"] != count):
                    raise ValueError(f"Incomplete reporting window or clip cutoff inside a window for {role} at {step}")
                previous = step
                head_minima = [row["train_telemetry"][f"layer_{layer:02d}/attention_output_head_rms_min"]["min"]
                               for layer in range(model["num_layers"])]
                if not all(math.isfinite(v) and v >= 0 for v in head_minima):
                    raise ValueError(f"Invalid head-output minimum for {role} at {step}")
                minima.append(min(head_minima))
                if start >= cutoff:
                    n_clipped = row["train_gradient_clipped_fraction"] * count
                    if not 0 <= n_clipped <= count or not math.isclose(n_clipped, round(n_clipped), abs_tol=1e-7):
                        raise ValueError(f"Invalid clipped update count for {role} at {step}")
                    clipped += round(n_clipped)
                    updates += count
        completion = json.loads((root / sources["completion.json"]["path"]).read_text())
        if previous != completion["final_step"] or not updates:
            raise ValueError(f"Missing final reporting window or late updates for {role}")
        run_id = run["run_id"]
        table.append(f"| {name} ([{run_id}](../../runs/{run_id}/)) "
                     f"| {sum(value < threshold for value in minima)}/{len(minima)} | {min(minima):.6g} "
                     f"| {clipped}/{updates:,} |")
    return "\n".join(table)


def coefficient_snapshots(run: dict, root: Path, steps: list[int]) -> dict[int, dict]:
    snapshots = {}
    with (root / run["sources"]["metrics.jsonl"]["path"]).open() as stream:
        for line in stream:
            row = json.loads(line)
            step = row["step"]
            if step in steps:
                if step in snapshots:
                    raise ValueError(f"Duplicate coefficient measurement at step {step}")
                snapshots[step] = row["attention_diagnostics"]["coefficients"]
    if set(snapshots) != set(steps):
        raise ValueError(f"Missing coefficient measurements for {run['run_id']}")
    return snapshots


def dynamics_table(runs: dict, root: Path, steps: list[int], orders: list[int]) -> str:
    static = [coefficient_snapshots(runs[role], root, steps)
              for role in ("learned_static_parent", "static_dynamics")]
    query = coefficient_snapshots(runs["query_dynamics"], root, steps)
    header = ["Update", *(f"Static $u_{r}$, original / repeat" for r in orders),
              "Query median mean shift", "Query median within-sequence SD"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---:"] * len(header)) + " |"]
    for step in steps:
        cells = [f"{step:,}"]
        for r in orders:
            means = [statistics.mean(head[r] for layer in run[step]["raw"] for head in layer) for run in static]
            cells.append(" / ".join(f"{mean:.3f}" for mean in means))
        summary = query[step]["effective_summary"]
        for statistic in ("mean", "std"):
            values = [value * math.factorial(r) for layer in summary[statistic] for head in layer
                      for r, value in enumerate(head)]
            if statistic == "mean":
                values = [abs(value - 1) for value in values]
            cells.append(f"{statistics.median(values):.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def signed_value_table(rows: list[dict], evaluation: dict) -> str:
    from experiments.transformer_pp.signed_value_measures import summarize_signed_values

    models = evaluation["models"]
    indices = evaluation["sequence_indices"]
    labels = {"prefix": "Shared checkpoint", "trainable": "Trainable coefficients", "frozen": "Frozen coefficients"}
    if set(models) != set(labels) or len(rows) != len(models) * len(indices):
        raise ValueError("Expected all three checkpoints on the selected held-out sequences")
    lines = [
        "| Checkpoint | Negative entries | Pooled negative mass share | Mean row mass share | Negative/full vector RMS "
        "| Mean post-RMSNorm change | Queries with change >10% |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sequence_hashes = None
    for role, label in labels.items():
        measurements = sorted((r for r in rows if r["condition"] == role), key=lambda r: r["sequence_index"])
        model = models[role]
        step = model["checkpoint_step"]
        if ([r["sequence_index"] for r in measurements] != sorted(indices)
                or any(r["parent_run_id"] != model["parent_run_id"] or r["checkpoint_step"] != step
                       for r in measurements)):
            raise ValueError(f"Incorrect checkpoint or sequence selection for {role}")
        hashes = [r["sequence_sha256"] for r in measurements]
        if sequence_hashes is not None and hashes != sequence_hashes:
            raise ValueError("Checkpoint measurements used different held-out sequences")
        sequence_hashes = hashes
        stats = {key: [r["sufficient_statistics"][key] for r in measurements]
                 for key in measurements[0]["sufficient_statistics"]}
        summary = summarize_signed_values(stats)
        fields = ("negative_entry_fraction", "negative_mass_fraction", "mean_row_negative_mass_fraction",
                  "negative_to_native_rms",
                  "mean_post_rms_relative_change", "post_rms_change_over_10pct_fraction")
        cells = [f"{label} (step {step:,})",
                 *(f"{100 * summary[key]:.4g}%" if summary[key] is not None else "undefined" for key in fields)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sign_crossing_counts(row: dict) -> tuple[int, int, int, int]:
    total, flips = row["total"], row["flips"]
    saturated, saturated_flips = row["saturated_both"], row["saturated_flips"]
    example = row["saturated_example"]
    if (not 0 <= saturated_flips <= saturated <= total or not 0 <= flips - saturated_flips <= total - saturated
            or (example is None) != (saturated_flips == 0)):
        raise ValueError("Inconsistent counts or example in the sign-crossing replay")
    return total, flips, saturated, saturated_flips


def query_spike_sign_crossings(row: dict) -> str:
    total, flips, saturated, saturated_flips = sign_crossing_counts(row)
    example = row["saturated_example"]
    observations = [("Spike row", row["event_row"])]
    if example is not None:
        label = f"Saturated crossing (sequence {example['sequence']}, layer {example['layer']}, head {example['head']})"
        observations.append((label, example))
    table = ["| First-token observation | Weight before | Weight after | Pre-RMSNorm RMS before "
             "| Pre-RMSNorm RMS after | Output cosine, before vs. after |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for label, value in observations:
        table.append(f"| {label} | {value['weight_before']:+.6g} | {value['weight_after']:+.6g} "
                     f"| {value['rms_before']:.6g} | {value['rms_after']:.6g} | {value['output_cosine']:.6f} |")
    return "\n\n".join([
        f"The replay evaluates the same 256 packed sequences immediately before and after optimizer update "
        f"{row['update']:,}. Counts include each sequence, layer and head at the first token. "
        "Repeated first-token IDs contribute once per occurrence.",
        f"Across the batch, **{flips:,} of {total:,}** first-token observations changed weight sign. "
        f"At both endpoints, **{saturated:,}** observations had pre-RMSNorm head output "
        f"RMS $\\ge {row['saturation_floor_multiple']:g}\\sqrt{{\\epsilon}}$. "
        f"Among those saturated observations, **{saturated_flips:,}** changed weight sign.",
        "\n".join(table),
    ])


def static_spike_sign_crossings(rows: list[dict], targets: Sequence[dict] = ()) -> str:
    rows = sorted(rows, key=lambda row: row["update"])
    if (not rows or len({row["update"] for row in rows}) != len(rows)
            or any(row["kind"] not in ("spike", "ordinary") for row in rows)):
        raise ValueError("Expected distinct static updates labelled spike or ordinary")
    floor, multiple = rows[0]["floor_rms"], rows[0]["saturation_floor_multiple"]
    batch = ["| Update | Type | Pre-clip gradient norm | Clip scale | Sign flips / all observations "
             "| Sign flips / saturated at both endpoints |", "| ---: | --- | ---: | ---: | ---: | ---: |"]
    events = ["| Update | Sequence, layer, head | Capture | Weight before → after | Output RMS before → after "
              "| Started below floor? | Output cosine |", "| ---: | --- | --- | ---: | ---: | --- | ---: |"]
    by_update = {target["update"]: target for target in targets}
    if len(by_update) != len(targets) or by_update.keys() - {row["update"] for row in rows if row.get("event_row")}:
        raise ValueError("Expected one targeted measurement per selected static spike row")
    matches = []
    for row in rows:
        if (row["floor_rms"], row["saturation_floor_multiple"]) != (floor, multiple):
            raise ValueError("Static replays use different head RMS thresholds")
        total, flips, saturated, saturated_flips = sign_crossing_counts(row)
        batch.append(f"| {row['update']:,} | {row['kind'].capitalize()} | {row['global_gradient_norm']:.4g} "
                     f"| {row['clip_scale']:.4g} | {flips:,} / {total:,} | {saturated_flips:,} / {saturated:,} |")
        obs = row.get("event_row")
        if obs is None:
            continue
        coord = f"{obs['sequence']}, {obs['layer']}, {obs['head']}"
        captures = [("Batch-wide forward", obs, obs["output_cosine"])]
        if row["update"] in by_update:
            target = by_update[row["update"]]
            if any(target[key] != obs[key] for key in ("sequence", "layer", "head")):
                raise ValueError("Targeted measurement and batch-wide capture identify different static rows")
            for kind, label in (("forward", "Targeted forward"), ("attribution", "Gradient attribution")):
                captures.append((label, target[kind], target[kind]["normalized_cosine"]))
            winner = target["winner_before"]
            matched = (winner["sequence"] == obs["sequence"] and winner["head"] == obs["head"]
                       and winner["position"] == 0 and all(math.isclose(rms, target["reference_rms"], rel_tol=1e-4)
                           for rms in (winner["native_rms"], target["attribution"]["rms_before"])))
            matches.append(f"At {row['update']:,} the attribution probe "
                           f"{'reproduced' if matched else 'did not reproduce'} the archived winning row "
                           f"and its starting RMS of {target['reference_rms']:.6g}.")
        for label, value, cosine in captures:
            below = "Yes" if value["rms_before"] < floor else "No"
            events.append(f"| {row['update']:,} | {coord} | {label} | {value['weight_before']:+.6g} → {value['weight_after']:+.6g} "
                          f"| {value['rms_before']:.6g} → {value['rms_after']:.6g} | {below} | {cosine:.6f} |")
    return "\n\n".join([
        "Each replay measures the same first token and head in every sequence of the original batch before and "
        "after one optimizer update. Each occurrence counts separately. Gradient norms and clip scales come from "
        "the original training updates. An output is saturated here when its "
        f"pre-RMSNorm RMS is at least {multiple:g} times the floor of {floor:g}.",
        "\n".join(batch),
        "Earlier gradient replays identified the first-token coordinates below. The batch-wide forward pass "
        "used 16 sequences per microbatch. "
        + ("The targeted forward and gradient-attribution probes use four, matching the original attribution "
           "microbatch. " if targets else "")
        + "Each probe compares the archived pre-update state with the state after replaying that optimizer step. "
        "Cosine compares the head outputs after RMSNorm.",
        "\n".join(events),
        *matches,
    ])


def ordinary_query_sign_crossings(rows: list[dict]) -> str:
    ordinary, control = rows
    if (ordinary["same_state"] or not control["same_state"] or ordinary["update"] != 7500
            or control["update"] != 6376 or ordinary["sequences"] != control["sequences"]
            or ordinary["total"] != control["total"] or control["sign_disagreements"]):
        raise ValueError("Ordinary sign result requires sign agreement in the matched unchanged-state control")
    threshold = ordinary["saturation_floor_multiple"]
    summary = (
        f"On ordinary optimizer update {ordinary['update']:,}, the pre-clip gradient norm was "
        f"{ordinary['gradient_norm_pre_clip']:.4f} and the clipping multiplier was {ordinary['gradient_clip_scale']:g}. "
        f"Among {ordinary['total']:,} first-token outputs across {ordinary['sequences']} sequences "
        f"({ordinary['distinct_first_tokens']} distinct first-token IDs), {ordinary['flips']:,} changed weight sign. "
        f"Of {ordinary['saturated_both']:,} outputs with pre-RMSNorm RMS at least "
        f"${threshold:g}\\sqrt{{\\epsilon}}$ at both endpoints, {ordinary['saturated_flips']:,} changed sign."
    )
    sections = [summary]
    example = ordinary["strongest_flip"]
    if example is not None:
        sections.append(f"For sequence {example['sequence']} (token ID {example['token_id']}), layer "
                        f"{example['layer']}, head {example['head']}, the projected weight changed from "
                        f"{example['weight_before']:+.6g} to {example['weight_after']:+.6g}. "
                        f"The native output RMS changed from {example['rms_before']:.6g} to {example['rms_after']:.6g}.")
    sections.append(f"The unchanged-state control at update {control['update']:,} re-evaluated the archived "
                    f"pre-update checkpoint on its original batch. All {control['total']:,} projected signs agreed. "
                    f"{control['equal_weights']:,} weights were bit-identical across the two forward evaluations.")
    return "\n\n".join(sections)


def generated_tables() -> str:
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    verify_pinned_runs(ROOT, selection["runs"])
    settings = selection["settings"]
    runs = {entry["role"]: entry for entry in selection["runs"]}
    metrics = ROOT / runs["paired_evaluation"]["sources"]["metrics.jsonl"]["path"]
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    sections = [
        "### Training perplexity", training_table(runs, ROOT),
        "### How the coefficients moved",
        "For each static checkpoint, $u_r=r!c_r$ initially equals one. The table averages each selected "
        "order over all 210 layer/head pairs. For the query diagnostic, each layer, head and order "
        "has a mean and standard deviation of $r!c_r(x)$ across the 2,048 positions in the same "
        "held-out sequence. The last two columns are the median absolute departure of those means "
        "from one and the median of those standard deviations.",
        dynamics_table(runs, ROOT, settings["training_steps"], settings["static_orders"]),
        "### Frozen Taylor reset", reset_tables(rows, settings["packed_sequences"]),
    ]
    if "signed_value_evaluation" in runs:
        sources = runs["signed_value_evaluation"]["sources"]
        evaluation = yaml.safe_load((ROOT / sources["config.yaml"]["path"]).read_text())["evaluation"]
        with (ROOT / sources["metrics.jsonl"]["path"]).open() as stream:
            signed_rows = [json.loads(line) for line in stream]
        n = len(evaluation["sequence_indices"])
        sections.extend([
            "### Contributions from negative attention weights",
            f"Each checkpoint uses the same {n} packed validation sequences with "
            f"{evaluation['context_length']:,} query positions each. Negative absolute mass share is the sum "
            "of absolute negative weights divided by the sum of all absolute weights. Pooled mass share uses one "
            "ratio across all entries. Mean row mass share gives equal weight to each head/query row with "
            "positive absolute mass. For each head and "
            "query, $z=z_++z_-$ is the ordinary attention output, split into contributions from positive "
            "and negative weights. The vector RMS column pools squared norms before taking their ratio "
            r"$\sqrt{\sum\|z_-\|^2/\sum\|z\|^2}$. "
            "We remove negative weights locally while keeping the remaining weights, values and incoming "
            "activations fixed. With the checkpoint’s head RMSNorm $R$, the final two columns give the mean "
            r"relative displacement $\|R(z_+)-R(z)\|/\|R(z)\|$ and the fraction above 10%, each over "
            "head/query outputs with nonzero denominator.",
            signed_value_table(signed_rows, evaluation),
        ])
    if "static_spike_rows" in runs:
        sources = runs["static_spike_rows"]["sources"]
        recipe = yaml.safe_load((ROOT / sources["config.yaml"]["path"]).read_text())["evaluation"]
        measured = [json.loads(line) for line in (ROOT / sources["metrics.jsonl"]["path"]).read_text().splitlines()]
        table = [
            "| Update | Layer / head / degree | Sequence in batch | Query position | Visible keys | Score at largest gradient contribution | Pre-RMSNorm output RMS | Query share of absolute coefficient gradient |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for spec, row in zip(recipe["events"], measured, strict=True):
            if (any(row[k] != spec[k] for k in ("update", "layer", "head", "order", "batch_sha256"))
                    or row["visible_keys"] != row["position"] + 1):
                raise ValueError("Replayed query does not match its selected spike or causal context")
            fraction = abs(row["bias_gradient"]) / row["full_coordinate_abs_sum"]
            table.append(f"| {row['update']:,} | {row['layer']} / {row['head']} / {row['order']} "
                         f"| {row['sequence']} | {row['position']} | {row['visible_keys']} | {row['score']:.5f} "
                         f"| {row['raw_output_rms']:.3g} | {fraction:.2%} |")
        sections.extend([
            "### Queries at the two largest static gradient spikes",
            "Each replay uses the frozen pre-update checkpoint and all 256 original packed sequences. "
            "For the selected coefficient, the table reports the query with the largest absolute gradient contribution. "
            "Sequence, layer, head and query indices start at zero. The final column divides that query’s "
            "absolute contribution by the sum of absolute contributions from all queries for the same coefficient.",
            "\n".join(table),
        ])
    floor = settings["historical_output_floor"]
    sections.extend([
        "### Historical output minima and gradient clipping",
        f"A window counts once if any native head output had RMS below "
        f"$\\sqrt{{\\epsilon}}={floor['rms_threshold']:g}$ before head RMSNorm. The minimum spans "
        "all training windows. Clipping refers to the full-model gradient on individual optimizer updates.",
        historical_floor_table(runs, ROOT, floor),
        "Both models reached the RMSNorm floor. Historical training telemetry pools positions, heads and updates. "
        "First-token incidence and gradient sensitivity conditional on entering the floor require measurements "
        "on individual head outputs.",
    ])
    if "query_spike_sign_crossing" in runs:
        source = runs["query_spike_sign_crossing"]["sources"]["metrics.jsonl"]["path"]
        (row,) = (json.loads(line) for line in (ROOT / source).read_text().splitlines())
        sections.extend(["### First-token weight signs across the query spike update",
                         query_spike_sign_crossings(row)])
    if "query_ordinary_sign_crossing" in runs:
        source = runs["query_ordinary_sign_crossing"]["sources"]["metrics.jsonl"]["path"]
        observations = [json.loads(line) for line in (ROOT / source).read_text().splitlines()]
        sections.extend(["### First-token weight signs on an ordinary query update",
                         ordinary_query_sign_crossings(observations)])
    if "static_spike_sign_crossings" in runs:
        source = runs["static_spike_sign_crossings"]["sources"]["metrics.jsonl"]["path"]
        observations = [json.loads(line) for line in (ROOT / source).read_text().splitlines()]
        targets = []
        if "static_first_token_targets" in runs:
            source = runs["static_first_token_targets"]["sources"]["metrics.jsonl"]["path"]
            targets = [json.loads(line) for line in (ROOT / source).read_text().splitlines()]
        sections.extend(["### First-token weight signs across static optimizer updates",
                         static_spike_sign_crossings(observations, targets)])
    return "\n\n".join(sections)


def main() -> None:
    report = HERE / "README.md"
    before, after = report.read_text().split(BEGIN)
    _, after = after.split(END)
    report.write_text(f"{before}{BEGIN}\n\n{generated_tables()}\n\n{END}{after}")


if __name__ == "__main__":
    main()
