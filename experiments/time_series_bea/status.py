"""Show matched terminal outcomes and paired improvements over softmax."""
import argparse
import json

import yaml

from experiments.time_series_bea.prepare import PANELS, STUDY, panel_tokens
from scaffolds.records import load_run, validate_record


def progress(patch=8, *, tokens=None):
    tokens = panel_tokens(patch, tokens)
    sweep = yaml.safe_load((STUDY / "sweep.yaml").read_text())
    rows = {}
    for rid in sweep["run_ids"]:
        folder = STUDY / "runs" / rid
        record = load_run(folder)
        config = yaml.safe_load((folder / "config.yaml").read_text())
        data = config["data"]
        if (data["dataset_config"]["patch"], data["sequence_length"]) != (patch, tokens):
            continue
        name = config["model"]["attention_kernel"]
        if name in rows or name not in PANELS[patch]:
            raise ValueError("Expected exactly one recipe per attention variant")
        status = record["status"]
        metrics = folder / "metrics.jsonl"
        cursor = json.loads(metrics.read_text().splitlines()[-1])["step"] if metrics.exists() else 0
        scores = None
        if status == "complete":
            validate_record(folder, verify_hashes=True, checkpoint_hashes=False)
            done = json.loads((folder / "completion.json").read_text())
            scores = done["scores"]
            if len(scores["configs"]) != 97 or done["step"] != config["optim"]["total_steps"]:
                raise ValueError("Incomplete terminal benchmark")
        elif status == "numerical_failure":
            cursor = record["numerical_failure"]["step"]
        rows[name] = (rid, status, cursor, scores)
    return rows


def compare(scores, base):
    if scores["configs"].keys() != base["configs"].keys():
        raise ValueError("Cannot compare different evaluation panels")
    name = "point_mase_ratio"
    delta = 100 * (scores["aggregate"][name] / base["aggregate"][name] - 1.)
    wins = sum(row[name] < base["configs"][key][name] for key, row in scores["configs"].items())
    return f"{delta:+.2f}%  {wins}/97"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", type=int, choices=PANELS, default=8)
    parser.add_argument("--tokens", type=int, help="Patches per series, default 16384 / patch")
    args = parser.parse_args()
    rows = progress(args.patch, tokens=args.tokens)
    base = rows["softmax"][-1] if "softmax" in rows else None
    print("Model       Run            Status             Saved step   Point   Median   WQL      vs softmax")
    for name, (rid, status, step, scores) in rows.items():
        values = ""
        if scores:
            agg = scores["aggregate"]
            values = " ".join(f"{agg[k]:.5f}" for k in ("point_mase_ratio", "median_mase_ratio", "wql"))
            if base and name != "softmax":
                values += "  " + compare(scores, base)
        print(f"{name:11} {rid}  {status:18} {step:>9}    {values}")
