"""Write other.json, the Other runs page's data, from the runs' records and result summaries.

    python3 site/data/other.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from polynomial import RESULTS, ROOT, RUNS, best, rows

EVEN = RESULTS / "pretraining/other/even_powers/summary.csv"
# Selected powers: columns (label, degree) and each row's summary role per column (None: not run).
POWER_COLUMNS = (("Full", 4), ("Even-only", 8), ("Odd + constant", 7), ("Full", 8))
POWER_ROWS = (
    ("Static", ("static_full_m4", "static_even_m8", None, "static_full_m8")),
    ("Query + W decay", ("query_full_m4_w_decay", "query_even_m8_w_decay", "query_odd_m7_w_decay", "query_full_m8_w_decay")),
)
GATES = ("r1a5d217f030d", "r77698776d82c", "r8c4a6ecdf4d2")
GATE_LABELS = {"gdn": "GDN-style", "sigmoid": "Sigmoid"}
# Zero constant at degree 8: (variant, run on the softplus of the score, run on the raw score).
ZERO_CONSTANT = (
    ("Query", "rb5b604ae829a", "r81b5ebb23a51"),
    ("Query SoS", "r7d5baf55104e", "rc379a8f30f5b"),
    ("Static", "rc28ef4dbe26d", "r37fb1c7bb6db"),
)


def cell(run_id: str | None) -> dict | None:
    return {"run_id": run_id, "perplexity": best(run_id)} if run_id else None


def powers() -> dict:
    summary = {row["role"]: row for row in rows(EVEN)}
    return {
        "title": "Selected powers",
        "columns": [{"label": label, "degree": degree} for label, degree in POWER_COLUMNS],
        "rows": [{"label": label, "cells": [
            {"run_id": summary[role]["run_id"], "perplexity": float(summary[role]["best_validation_perplexity"])}
            if role else None for role in roles]} for label, roles in POWER_ROWS],
    }


def gates() -> dict:
    entries = []
    for run_id in GATES:
        model = json.loads((RUNS / run_id / "config.json").read_text())["model"]
        entries.append({"degree": model["attention_degree"], "gate": GATE_LABELS[model["attention_coefficient_gate"]],
                        "run_id": run_id, "perplexity": best(run_id)})
    return {
        "title": "Per-degree coefficient gates",
        "rows": entries,
    }


def zero_constant() -> dict:
    return {
        "title": "Zero constant",
        "columns": ["Softplus input", "Raw score"],
        "rows": [{"label": label, "cells": [cell(run_id) for run_id in runs]} for label, *runs in ZERO_CONSTANT],
    }


def main() -> None:
    data = {"powers": powers(), "gates": gates(), "zero_constant": zero_constant()}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
