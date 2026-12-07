"""Write qk_norm.json, the table of the QK Norm page (under Reference Polynomial): kernels at d_K = 64 with and without
QK normalization, from the runs' records.

    python3 site/data/qk_norm.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from cells import number, text
from dk_scaling import rate, versus
from polynomial import ROOT, RUNS, best

# plain_qk: per kernel, {multiple of the recipe's learning rate: (run with QK normalization, run on plain scores)}
# (None: not run).
KERNELS = (
    ("Exp", {1: ("r6a76e7fbde45", "re79937fe4773"), 2: ("r19dfa87cb7ed", "rb2291a64bd75")}),
    ("Static, <var>m</var> = 8", {1: ("r9c69dd7cfc8d", "r31455b1aff9b"), 2: (None, "r5c251173cc80")}),
    ("Query + <var>W</var> decay, <var>m</var> = 8",
     {1: ("r25fffc16c2f3", "r95245f5f58ce"), 2: ("r90776a5d4175", "rd177a4600b08")}),
    ("<var>e</var><sup><var>s</var></sup> <var>h</var>(sp(<var>s</var>)), core 8",
     {1: ("raeaa47865867", "rb5bb8108531a"), 2: ("r39d0469cc122", "re3780dce6dd6")}),
)


def cell(run_id: str | None) -> dict:
    """A run's validation-best perplexity, or how it ended without one."""
    if run_id is None:
        return text("Not run", muted=True)
    record = json.loads((RUNS / run_id / "record.json").read_text())
    if record["status"] == "numerical_failure":
        return {**text(f"Numerical failure at update {record['step']:,}"), "run_id": run_id}
    return number(best(run_id), 4, run_id)


def qk_norm() -> dict:
    """Every plain-score value shows its change from the same kernel with QK normalization at that rate."""
    rows = []
    for index, (label, rates) in enumerate(KERNELS):
        for position, (multiple, (normalized, plain)) in enumerate(rates.items()):
            cells = [text(rate(multiple)), cell(normalized), cell(plain)]
            if "value" in cells[1] and "value" in cells[2]:
                versus(cells[2], cells[1]["value"])
            if not position:
                cells.insert(0, {**text(label), "rowspan": len(rates), "label": True})
            rows.append({"cells": cells, "className": "shade" if index % 2 else ""})
    return {"key": "qk-norm",
            "tables": [{"head": ["Attention", "Rate", "QK norm", "Plain scores"], "grouped": True, "rows": rows,
                        "caption": "PPL (% vs QK norm at the same rate) at <var>d</var><sub>K</sub> = 64. QK norm: the "
                                   "recipe's RMSNorm on queries and keys, with learned Q/K gains and a learned per-head "
                                   "score scale; plain scores: ⟨RoPE(<var>q</var>), RoPE(<var>k</var>)⟩ / "
                                   "√<var>d</var><sub>K</sub>. Rate: multiple of the recipe's learning rate. Without QK "
                                   "norm, <var>e</var><sup><var>s</var></sup> <var>h</var>(sp(<var>s</var>)) overflows FP32 "
                                   "in warmup: its kernel evaluates <var>e</var><sup><var>s</var></sup> unshifted."}]}


def main() -> None:
    data = {"qk_norm": [qk_norm()]}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
