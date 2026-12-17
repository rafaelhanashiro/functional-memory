"""Select, check and compare the Electricity linear attention and native FLA GDN runs."""
import argparse
from collections import Counter
import csv
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import yaml

from scaffolds.records.selections import run_sources, verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "experiments/electricity"
SELECTION = HERE / "selection.yaml"
SCALES = {"0.87M": (4, 128), "6.9M": (8, 256), "23M": (12, 384)}
FLA_COMMIT = "516143e31fce09925e6c39ac37148444bad176c4"
# Depth, width, feedforward dimension and total key dimension at each parameter budget.
GDN = {"0.87M": (4, 128, 296, 96), "6.9M": (8, 256, 600, 192), "23M": (16, 320, 848, 240)}
SEEDS = [11, 23, 37, 53, 71]
HEADS = [1, 2, 4]
MODES = ["direct", "residual"]
CONTROLS = ("exp_base", "poly_base")
VARIANTS = ["exp_base", "linear", "affine", "query1", "query2", "poly_base", "gdn"]
LEADS = ("overall", "day1", "day2", "day3", "day4")
PLAN = dict(panel="unseen_336", metric="mse", checkpoint="minimum val_mse, earliest tie",
            reference_shapes={k: list(v) for k, v in SCALES.items()},
            fla_commit=FLA_COMMIT, gdn_shapes={k: list(v) for k, v in GDN.items()},
            heads=HEADS, modes=MODES, seeds=SEEDS,
            variants=VARIANTS, contrasts="each later variant minus each earlier variant, residual minus direct",
            resamples=10000, bootstrap_seed=20261214)
CELLS = list(product(SCALES, MODES, HEADS, VARIANTS))


def read(path):
    return json.loads(path.read_text())


def recipe(path):
    cfg = yaml.safe_load((path / "config.yaml").read_text())
    data, model, train = cfg["data"], cfg["model"], cfg["train"]
    settings, seed = data["dataset_config"], train["seed"]
    variant = settings.get("linear_variant", settings.get("horizon_variant"))
    mode, heads = settings["forecast_mode"], model["num_heads"]
    layers, width = model["num_layers"], model["hidden_size"]
    rate = cfg["optim"]["learning_rate"]
    common = dict(customers=241, context=336, patch=8, horizon=96, objective="all",
                  constant_feature=True, selection_context=336, scale="causal_prefix")
    if (not common.items() <= settings.items() or settings.get("customer_offset", 0) != 0
            or data["batch_size"] != 64 or data["shuffle_seed"] != seed or cfg["optim"]["total_steps"] != 10000
            or (mode == "residual") != ("ridge" in settings) or variant not in VARIANTS
            or ("horizon_variant" in settings) != (variant in CONTROLS)
            or ("linear_variant" in settings) != (variant not in CONTROLS)):
        raise ValueError(f"Unexpected comparison settings in {path.name}")
    if variant == "gdn":
        comparison = (settings["comparison_layers"], settings["comparison_width"])
        scale, = [k for k, shape in SCALES.items() if shape == comparison]
        depth, dim, ff, key_dim = GDN[scale]
        expected = dict(num_hidden_layers=depth, num_layers=depth, hidden_size=dim, intermediate_size=ff,
                        head_dim=key_dim // heads, expand_v=2.0, use_gate=True, use_short_conv=True,
                        conv_size=4, attn_mode="chunk", allow_neg_eigval=False,
                        attention_mechanism="gated_deltanet", initialization="native_fla")
        if (cfg.get("implementation") != "native_fla" or cfg["reference"]["fla_commit"] != FLA_COMMIT
                or not expected.items() <= model.items()):
            raise ValueError(f"Expected native FLA GDN in {path.name}")
    else:
        scale, = [k for k, shape in SCALES.items() if shape == (layers, width)]
        degree = dict(exp_base=None, linear=1, affine=1, query1=1, query2=2, poly_base=4)[variant]
        query = variant in ("query1", "query2", "poly_base")
        expected = dict(initialization="transformer_reference", attention_mechanism="dot_product",
                        attention_degree=degree, attention_normalization=False, attention_output_scaling="head_rms_norm",
                        attention_coefficients="fixed" if variant in ("exp_base", "linear") else "learned",
                        attention_coefficient_conditioning="query" if query else "static",
                        attention_coefficient_activation="tanh" if query else "identity")
        if (not expected.items() <= model.items() or model["num_kv_heads"] != heads
                or heads * model["qk_head_dim"] != width or heads * model["value_head_dim"] != width
                or variant == "linear" and model["attention_fixed_coefficients"] != [0., 1.]):
            raise ValueError(f"Unexpected attention in {path.name}")
    if rate != (.001 if scale == "0.87M" else .0001):
        raise ValueError(f"Unexpected learning rate in {path.name}")
    return dict(study="electricity", run_id=path.name, label=train["wandb_run_name"], scale=scale,
                layers=layers, width=width, heads=heads, forecast_mode=mode, variant=variant, seed=seed,
                rate=rate, dtype=train["dtype"])


def key(entry):
    return entry["scale"], entry["forecast_mode"], entry["heads"], entry["variant"]


def check_grid(entries):
    expected = {(*k, seed) for k in CELLS for seed in SEEDS}
    if (len(entries) != len(expected) or len({e["run_id"] for e in entries}) != len(expected)
            or {(*key(e), e["seed"]) for e in entries} != expected
            or {e["study"] for e in entries} != {"electricity"}):
        raise ValueError("Expected 630 unique runs with every paired seed present once per setting")


def select(path):
    ids = [line.split()[0] for line in path.read_text().splitlines() if line.strip()]
    if len(set(ids)) != 450 or len(ids) != 450:
        raise ValueError("Supply exactly the 450 new run IDs")
    entries = []
    for rid in ids:
        entry = recipe(STUDY / "runs" / rid)
        if entry["variant"] in CONTROLS:
            raise ValueError(f"Expected a new run, got control {rid}")
        entries.append(dict(entry, sources=run_sources(ROOT, "electricity", rid)))
    for filename in ("selection.yaml", "selection_scaled.yaml"):
        original = yaml.safe_load((HERE.parent / "electricity_horizon" / filename).read_text())
        controls = [e for e in original["runs"] if e["variant"] in CONTROLS]
        verify_pinned_runs(ROOT, controls)
        for e in controls:
            entry = recipe(STUDY / "runs" / e["run_id"])
            if not {k: v for k, v in e.items() if k != "sources"}.items() <= entry.items():
                raise ValueError(f"Control disagrees with previous selection: {entry['run_id']}")
            entries.append(dict(entry, sources=e["sources"]))
    check_grid(entries)
    entries.sort(key=lambda e: (CELLS.index(key(e)), e["seed"]))
    with SELECTION.open("x") as f:
        yaml.safe_dump(dict(study="experiments/electricity", analysis=PLAN, runs=entries), f, sort_keys=False)
    print(f"Pinned {len(entries)} runs including {len(entries) - len(ids)} base controls in {SELECTION}")


def score(path, entry, customers):
    result = read(path / "completion.json")
    rows = [json.loads(s) for s in (path / "metrics.jsonl").read_text().splitlines()]
    best = min(rows, key=lambda r: r["val_mse"])
    chosen = read(path / "best_validation.json")
    variant_key = "horizon_variant" if entry["variant"] in CONTROLS else "linear_variant"
    if ([r["step"] for r in rows] != list(range(500, 10001, 500))
            or (best["step"], best["val_mse"]) != (chosen["step"], chosen["val_mse"])
            or (best["step"], best["val_mse"]) != (result["best_step"], result["best_val_mse"])
            or (result["step"], result["val_mse"]) != (10000, rows[-1]["val_mse"])
            or result[variant_key] != entry["variant"] or result["peak_rate"] != entry["rate"]
            or any(result[k] != entry[k] for k in ("forecast_mode", "heads", "seed", "layers", "width"))):
        raise ValueError(f"Invalid checkpoint or completion settings in {path.name}")
    panel = result["scores"][PLAN["panel"]]
    days = np.array([panel["mse_by_customer_day"][i] for i in customers])
    if (days.shape != (40, 4) or not np.isfinite(days).all() or days.min() < 0
            or panel["windows"] != 3600 or set(panel["mse_by_customer_day"]) != set(customers)):
        raise ValueError(f"Unexpected test panel in {path.name}")
    np.testing.assert_allclose(days.mean(1), [panel["mse_by_customer"][i] for i in customers])
    np.testing.assert_allclose(days.mean(0), np.reshape(panel["mse_by_lead"], (4, 24)).mean(1))
    np.testing.assert_allclose(days.mean(), [panel["mse"], result["test_mse"]])
    result["block_seconds"] = sum(r["seconds"] for r in rows)
    runtime = read(path / "metadata.json")["runtime"]
    if entry["variant"] == "gdn" and runtime["fla_commit"] != FLA_COMMIT:
        raise ValueError(f"Native FLA runtime differs from the pinned revision in {path.name}")
    result["gpu"] = runtime["gpu_type"]
    return result, np.column_stack((days.mean(1), days))


def summaries(entries, outcomes):
    customers = sorted(yaml.safe_load((STUDY / "sweep.yaml").read_text())["dataset"]["unseen"])
    rows, cells = [], {}
    for k in CELLS:
        group = sorted((e for e in entries if key(e) == k), key=lambda e: e["seed"])
        ids = [e["run_id"] for e in group]
        failed = [rid for rid in ids if outcomes[rid] == "numerical_failure"]
        (layers, width, rate, dtype), = {(e["layers"], e["width"], e["rate"], e["dtype"]) for e in group}
        row = dict(scale=k[0], mode=k[1], heads=k[2], variant=k[3], layers=layers, width=width,
                   peak_rate=rate, dtype=dtype, complete=len(ids) - len(failed), failed_ids=" ".join(failed),
                   run_ids=" ".join(ids))
        rows.append(row)
        if failed:
            continue
        results, scores = zip(*(score(STUDY / "runs" / e["run_id"], e, customers) for e in group))
        cells[k] = x = np.stack(scores)
        parameters, = {r["parameter_count"] for r in results}
        row.update(parameters=parameters, mse=x[:, :, 0].mean(), seed_sd=x[:, :, 0].mean(1).std(ddof=1))
        for j, lead in enumerate(LEADS[1:], 1):
            row[lead] = x[:, :, j].mean()
        for field in ("best_step", "best_val_mse", "val_mse", "block_seconds"):
            row["mean_" + ("terminal_val_mse" if field == "val_mse" else field)] = np.mean([r[field] for r in results])
        row["gpu_types"] = " | ".join(r["gpu"] for r in results)
        if k[1] == "residual":
            row["ridge_hashes"] = " ".join(sorted({r["ridge_fit"]["weights_sha256"] for r in results}))
    return rows, cells


def bootstrap_weights():
    # Cartesian product of independent samples of paired seeds and test customers.
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    ns, nc = len(SEEDS), 40
    a, b = (rng.multinomial(n, np.full(n, 1/n), PLAN["resamples"]) for n in (ns, nc))
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1) / (ns * nc)


def estimate(weights, left, right, *, interaction=False, **fields):
    if left is None or right is None:
        yield dict(fields, status="incomplete")
        return
    delta = left - right
    lo, hi = np.quantile(weights @ delta.reshape(len(SEEDS) * 40, len(LEADS)), [.025, .975], axis=0)
    for j, lead in enumerate(LEADS):
        d = delta[:, :, j]
        a, b = (scores[:, :, j].mean() for scores in (left, right))
        row = dict(fields, status="complete", lead=lead, mean_A=a, mean_B=b, delta_mse=d.mean(),
                   lo=lo[j], hi=hi[j], wins_seeds=int((d.mean(1) < 0).sum()),
                   wins_customers=int((d.mean(0) < 0).sum()))
        if not interaction and b > 0:
            row["percent"] = 100 * (a/b - 1)
        yield row


def comparisons(cells):
    weights = bootstrap_weights()
    paired, pooled, interactions = [], [], []

    def average(scale, mode, heads, variant):
        keys = [(scale, m, h, variant) for m in (MODES if mode == "all" else [mode])
                for h in (HEADS if heads == "all" else [heads])]
        if any(k not in cells for k in keys):
            return None
        return np.mean([cells[k] for k in keys], axis=0)

    for scale, heads in product(SCALES, [*HEADS, "all"]):
        rows = pooled if heads == "all" else paired
        means = {(m, v): average(scale, m, heads, v) for m in [*MODES, "all"] for v in VARIANTS}
        ridge = {}
        for variant in VARIANTS:
            a, b = means["residual", variant], means["direct", variant]
            ridge[variant] = None if a is None or b is None else a - b
            rows.extend(estimate(weights, a, b, scale=scale, heads=heads, mode="residual-direct",
                                 A=f"residual/{variant}", B=f"direct/{variant}"))
        for b, a in combinations(VARIANTS, 2):
            for mode in [*MODES, "all"] if heads == "all" else MODES:
                rows.extend(estimate(weights, means[mode, a], means[mode, b], scale=scale, heads=heads,
                                     mode=mode, A=a, B=b))
            interactions.extend(estimate(weights, ridge[a], ridge[b], scale=scale, heads=heads, A=a, B=b,
                                         interaction=True))
    return paired, pooled, interactions


def write(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for r in rows for k in r), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, (float, np.floating)) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select", type=Path, help="Create the selection from the 450 new run IDs, one per line")
    mode.add_argument("--status", action="store_true", help="Inspect live outcomes without generating results")
    args = parser.parse_args()
    if args.select:
        return select(args.select)
    selection = yaml.safe_load(SELECTION.read_text())
    entries = selection["runs"]
    if selection["analysis"] != PLAN or selection["study"] != "experiments/electricity":
        raise ValueError("Unexpected selection or analysis plan")
    check_grid(entries)
    outcomes = {}
    for e in entries:
        rid = e["run_id"]
        run = STUDY / "runs" / rid
        record = read(run / "record.json")
        if record["run_id"] != rid or record["config"]["sha256"] != e["sources"]["config.yaml"]["sha256"]:
            raise ValueError(f"Unexpected record for {rid}")
        outcomes[rid] = record["status"]
        if record["status"] == "numerical_failure":
            path, = run.glob("numerical_failure_step_*.json")
            failure = read(path)
            print(rid, e["label"], record["status"], failure["step"], failure["reason"])
    for scale, group in product(SCALES, ("new", "controls")):
        print(scale, group, dict(Counter(outcomes[e["run_id"]] for e in entries
                                        if e["scale"] == scale and (e["variant"] in CONTROLS) == (group == "controls"))))
    if args.status:
        return
    if set(outcomes.values()) - {"complete", "numerical_failure"}:
        parser.error("The grid has unfinished runs. Inspect --status before generating tables.")
    verify_pinned_runs(ROOT, entries)
    for e in entries:
        if not recipe(STUDY / "runs" / e["run_id"]).items() <= e.items():
            raise ValueError(f"Recipe disagrees with selection for {e['run_id']}")
    summary, cells = summaries(entries, outcomes)
    paired, pooled, interactions = comparisons(cells)
    write("summary.csv", summary)
    write("paired.csv", paired)
    write("pooled.csv", pooled)
    write("interactions.csv", interactions)
    for row in pooled:
        if (row.get("lead") == "overall" and row["mode"] == "all"
                and (row["A"], row["B"]) in (("poly_base", "linear"), ("gdn", "poly_base"), ("gdn", "exp_base"))):
            print(f"{row['scale']} {row['A']} minus {row['B']} {row['delta_mse']:+.6f} "
                  f"[{row['lo']:+.6f}, {row['hi']:+.6f}]")


if __name__ == "__main__":
    main()
