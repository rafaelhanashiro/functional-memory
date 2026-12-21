"""Check and summarize the Electricity split-variance pilot from pinned records."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

import yaml

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STUDY = ROOT / "experiments/electricity"
PLAN = dict(protocol="split_variance", metric="mse", context=336, seed=11, steps=1000,
            selection="minimum val_mse, earliest tie")


def scores(run_id, model, panels, step=None, validation=None):
    row = dict(run_id=run_id, model=model, best_step=step, validation_smse=validation)
    for group, n in [("unseen", 40), ("known", 240)]:
        panel = panels[f"{group}_336"]
        errors = panel["mse_by_customer"]
        excluded = panel["zero_variance_raw_mse"]
        if (len(errors) != n or panel["standardized_customers"] != n
                or panel["standardized_windows"] != n * 90
                or set(excluded) != ({"T183"} if group == "known" else set())
                or set(excluded) & set(errors)
                or not all(math.isfinite(x) and x >= 0 for x in (*errors.values(), *excluded.values()))
                or not math.isclose(mean(errors.values()), panel["mse"], rel_tol=1e-12)):
            raise ValueError(f"Unexpected test set or aggregation for {run_id}: {group}")
        row[f"{group}_smse"] = panel["mse"]
    row["T183_raw_mse"] = panels["known_336"]["zero_variance_raw_mse"]["T183"]
    return row


def rows():
    selection = yaml.safe_load((HERE / "selection_split_variance.yaml").read_bytes())
    entries = selection["runs"]
    roles = {"baselines", "exp_direct", "sos4_direct", "sos8_day_coeff_residual", "native_gdn_residual"}
    if (selection["analysis"] != PLAN or len(entries) != len(roles)
            or len({e["run_id"] for e in entries}) != len(roles) or {e["role"] for e in entries} != roles
            or any(e["study"] != "electricity" for e in entries)):
        raise ValueError("Unexpected pilot selection")
    verify_pinned_runs(ROOT, entries)
    for e in entries:
        uid = e["run_id"]
        run = STUDY / "runs" / uid
        record = json.loads((run / "record.json").read_bytes())
        if record["status"] != "complete":
            raise ValueError(f"{uid} is {record['status']}")
        done = json.loads((run / "completion.json").read_bytes())
        if done["protocol"] != PLAN["protocol"]:
            raise ValueError(f"Mixed scoring protocols for {uid}")
        if e["role"] == "baselines":
            for method in ("repeat1", "repeat24", "repeat168", "ridge"):
                yield scores(uid, method, done["baselines"][method])
            continue
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        best = min(metrics, key=lambda r: r["val_mse"])
        chosen = json.loads((run / "best_validation.json").read_bytes())
        if ([r["step"] for r in metrics] != [500, 1000] or chosen["selection_rule"] != PLAN["selection"]
                or done["step"] != PLAN["steps"] or done["seed"] != PLAN["seed"]
                or best["step"] != done["best_step"] or best["step"] != chosen["step"]
                or best["val_mse"] != done["best_val_mse"] or best["val_mse"] != chosen["val_mse"]
                or done["test_mse"] != done["scores"]["unseen_336"]["mse"]):
            raise ValueError(f"Invalid checkpoint selection for {uid}")
        yield scores(uid, e["role"], done["scores"], best["step"], best["val_mse"])


if __name__ == "__main__":
    results = list(rows())
    with (HERE / "split_variance.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        for row in results:
            writer.writerow({k: f"{v:.10g}" if isinstance(v, float) else v for k, v in row.items()})
