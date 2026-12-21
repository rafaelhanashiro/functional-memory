"""Allocate the complete ETTh1 B1 grid and its fixed later and cross-station evaluation."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import yaml

from experiments.etth1 import holdout
from experiments.etth1.prepare import MANIFEST, ROOT, STUDY, neural_config, read_recipe, record_receipts
from scaffolds.records import create_run, load_study, regenerate_index, update_record
from scaffolds.transformer.configs import config_to_dict
from scaffolds.transformer.configs.forecast import forecast_model


def pinned_config(entry):
    path = STUDY / "runs" / entry["run_id"] / "config.yaml"
    if holdout.checksum(path) != entry["sources"]["config.yaml"]["sha256"]:
        raise ValueError(f"Changed ETTh1 recipe in {path}")
    return path


def matched_recipe(path):
    original, settings = read_recipe(path)
    result = neural_config("b1", original.train.seed, **settings, learning_rate=original.optim.learning_rate)
    train = replace(result.train, workdir=original.train.workdir, checkpoint_dir=original.train.checkpoint_dir,
                    wandb_run_name=original.train.wandb_run_name)
    if replace(result, model=forecast_model("query", result.data.sequence_length), train=train) != original:
        raise ValueError(f"Unmatched query recipe in {path}")
    model = result.model
    if (model.attention_backend, model.attention_b1, model.attention_b1_learn_cutoff,
            model.attention_b1_cutoff) != ("fused", "full", True, 6.0):
        raise ValueError("Expected fused full B1 with a learned cutoff starting at six")
    return config_to_dict(result)


def plan():
    """Use only the explicitly selected query grid, preserving every seed and parent role."""
    selection = yaml.safe_load((STUDY / "results/selection.yaml").read_bytes())
    holdout_entry, = (r for r in selection["runs"] if r["role"] == "temporal_holdout")
    old = yaml.safe_load(pinned_config(holdout_entry).read_bytes())
    parents = {p["run_id"] for p in old["parents"] if p["mechanism"] == "query"}
    recipes = {}
    for entry in selection["runs"]:
        if entry.get("mechanism") != "query":
            continue
        recipes[entry["run_id"]] = matched_recipe(pinned_config(entry))
    if (len(recipes) != 152 or len({r["train"]["wandb_run_name"] for r in recipes.values()}) != 152
            or len(parents) != 30 or not parents <= recipes.keys()):
        raise ValueError("Expected 152 unique query matches including 30 holdout parents")
    ordered = sorted(recipes, key=lambda rid: rid not in parents)
    return [(rid, rid in parents, recipes[rid]) for rid in ordered], holdout_entry["run_id"], old


def allocate(path, grid, holdout_id, old):
    study = load_study(STUDY)
    dataset = study["dataset"]
    if (study["home_cluster"] != "kennel" or holdout.checksum(MANIFEST) != dataset["manifest_sha256"]
            or holdout.checksum(ROOT / "scaffolds/transformer/uv.lock") != study["dependency_lock_sha256"]
            or holdout.checksum(holdout.TRANSFER_MANIFEST) != old["transfer"]["manifest_sha256"]):
        raise ValueError("ETTh1 cluster, manifest or lock mismatch")
    original_ids = study["run_ids"]
    reference = old["reference"]
    holdout.completed(reference)
    if (not {holdout_id, reference["run_id"], *(rid for rid, _, _ in grid)} <= set(original_ids)
            or holdout.checksum(Path(dataset["path"])) != dataset["sha256"]
            or holdout.checksum(Path(dataset["path"]).parents[1] / "etth2" / old["transfer"]["file"])
            != old["transfer"]["sha256"]):
        raise ValueError("Unregistered source or dataset checksum mismatch")
    runs = {}
    parents = []
    with path.open("x", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("index", "old_id", "run_id", "keep", "label"))

        def append(original, keep, recipe, label, **facts):
            run = create_run(STUDY, recipe, label, defer_index=True)
            update_record(run, {"home_cluster": study["home_cluster"], "dataset": dataset, **facts})
            writer.writerow((len(original_ids) + len(runs), original, run.name, int(keep), label))
            handle.flush()
            runs[run] = recipe
            if keep:
                parents.append(run.name)

        for rid, keep, recipe in grid:
            train = recipe["train"]
            append(rid, keep, recipe, train["wandb_run_name"], seed=train["seed"])
        replay = holdout.panel_recipe(parents, reference["run_id"], variants=("b1",))
        if {k: v for k, v in replay.items() if k != "parents"} != {k: v for k, v in old.items() if k != "parents"}:
            raise ValueError("Changed holdout protocol")
        append(holdout_id, False, replay, "etth1-336x96-temporal-holdout-b1", transfer=replay["transfer"])
    if load_study(STUDY)["run_ids"] != original_ids + [run.name for run in runs]:
        raise ValueError("ETTh1 indices changed during allocation")
    record_receipts(runs)
    regenerate_index(STUDY)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--plan", type=Path, help="New TSV path outside the study")
    args = parser.parse_args()
    grid, holdout_id, old = plan()
    if args.plan:
        allocate(args.plan, grid, holdout_id, old)
    print(f"{len(grid)} ETTh1 models, {sum(int(keep) for _, keep, _ in grid)} retained for one paired holdout")


if __name__ == "__main__":
    main()
