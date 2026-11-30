"""Regenerate token probability and head measurements from the four selected runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from scaffolds.records.selections import verify_pinned_runs


DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[2]
TAGS = ("neither", "A", "B", "both")
LOSSES = ("kl_nats", "cross_entropy_nats", "oracle_entropy_nats", "uniform_kl_nats", "in_record_mass")


def write_table(filename, rows):
    if not rows:
        raise ValueError(f"No measurements for {filename}")
    with (DIRECTORY / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(pin_probes=False):
    path = DIRECTORY / "selection.yaml"
    selection = yaml.safe_load(path.read_text())
    study = Path(selection["study"]).name
    runs = [dict(entry, study=study) for entry in selection["runs"]]
    verify_pinned_runs(ROOT, runs)
    outcomes, probabilities, heads = [], [], []
    prefix_hashes = set()
    for stored, entry in zip(selection["runs"], runs, strict=True):
        run = ROOT / "experiments" / study / "runs" / entry["run_id"]
        record = json.loads((run / "record.json").read_text())
        identity = dict(run_id=run.name, rule=entry["rule"], model=entry["model"], status=record["status"])
        row = dict(identity, best_step=None, **{field: None for field in LOSSES},
                   query_blind_kl_nats=None, both_to_single_ratio=None, single_to_none_ratio=None,
                   query_sensitivity=None,
                   taylor_reset_kl_nats=None, taylor_reset_both_to_single_ratio=None)
        outcomes.append(row)
        if record["status"] != "complete":
            continue
        raw = (run / "tag_probe.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if pin_probes:
            stored["probe_sha256"] = digest
        elif digest != stored.get("probe_sha256"):
            raise ValueError(f"Unpinned probe measurements for {run.name}")
        probe = json.loads(raw)
        best = json.loads((run / "best_validation.json").read_text())
        if (probe["run_id"] != run.name or probe["rule"] != entry["rule"]
                or probe["config_sha256"] != entry["sources"]["config.yaml"]["sha256"]
                or probe["checkpoint_sha256"] != record["selected_checkpoint"]["sha256"]
                or probe["checkpoint_step"] != best["step"]):
            raise ValueError(f"Probe identity differs from the selection for {run.name}")
        if (probe["seed"], probe["examples"]) != (selection["probe_seed"], selection["contexts"]):
            raise ValueError(f"Probe settings differ for {run.name}")
        prefix_hashes.add(probe["prefix_sha256"])
        both_query = probe["queries"]["AB"]
        truth = np.array([probe["queries"][name]["target_by_tag"] for name in ("A", "B", "AB")])
        # The best predictor with access to the stored records and no query uses
        # the marginal over the three equally likely queries.
        blind = truth.mean(axis=0)
        row.update(best_step=best["step"], **{f: probe["overall"][f] for f in LOSSES},
                   query_blind_kl_nats=np.sum(truth * np.log(truth / blind), axis=1).mean(),
                   both_to_single_ratio=both_query["both_to_single_ratio"],
                   single_to_none_ratio=both_query["single_to_none_ratio"],
                   query_sensitivity=probe["query_sensitivity"]["predicted"])
        if entry["model"] == "poly4":
            reset = probe["taylor_reset"]
            row.update(taylor_reset_kl_nats=reset["overall"]["kl_nats"],
                       taylor_reset_both_to_single_ratio=reset["queries"]["AB"]["both_to_single_ratio"])
        for query, values in probe["queries"].items():
            for tag, target, predicted in zip(TAGS, values["target_by_tag"], values["predicted_by_tag"], strict=True):
                probabilities.append(dict(identity, query=query, record=tag, target=target, predicted=predicted,
                                          query_kl_nats=values["kl_nats"]))
        for head in probe["heads"]:
            coordinates = dict(layer=head["layer"], head=head["head"])
            for kind in ("tag", "value"):
                stats = head[kind]
                for i, tag in enumerate(TAGS):
                    heads.append(dict(identity, **coordinates, position=kind, record=tag,
                                      mean_score=stats["score_by_tag"][i],
                                      mean_weight=stats["weight_by_tag"][i],
                                      mean_full_row_share=stats["full_row_share_by_tag"][i]))
    if len(prefix_hashes) > 1:
        raise ValueError("Run comparisons require identical held-out record sets")
    if pin_probes:
        path.write_text(yaml.safe_dump(selection, sort_keys=False, allow_unicode=True))
    write_table("summary.csv", outcomes)
    if probabilities:
        write_table("probabilities.csv", probabilities)
        write_table("heads.csv", heads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pin-probes", action="store_true")
    summarize(parser.parse_args().pin_probes)
