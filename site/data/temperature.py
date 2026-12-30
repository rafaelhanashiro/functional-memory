"""Write temperature.json, the tables of the Temperature page (under Reference Polynomial): QK RMSNorm's learned per-head
score scale started above 1, and its per-token query scale, at d_K = 64, from the runs' records.

    python3 site/data/temperature.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from cells import temperature_label, text
from dk_scaling import rate, versus
from polynomial import ROOT
from qk_norm import cell

EXP_SP = "<var>e</var><sup><var>s</var></sup> <var>h</var>(sp(<var>s</var>))"
SP = "<var>h</var>(sp(<var>s</var>))"

# head_scale: per kernel at twice the recipe's rate, {starting head scale c, temperature 1/c: run} (None: not run).
HEAD_SCALE = (
    ("Exp", {1: "r19dfa87cb7ed", 2: "r3359e56ed601", 3: "r311e26680a92", 4: "r31326de52dca"}),
    (f"{EXP_SP}, static, core 8", {1: "r5373bdd75d07", 1.5: "rd9519424237f"}),
    (f"{EXP_SP}, core 8", {1: "r39d0469cc122", 1.5: "r9e7aaab7ea25", 2: "r8a8bcbf9b0bf"}),
    ("<var>e</var><sup><var>s</var></sup> <var>h</var>(<var>s</var>), core 8", {1: "r76b9aa49fe23", 1.5: "r665f01cb4b89"}),
    ("sp(<var>s</var>) <var>h</var>(<var>s</var>), core 8", {1: "rf93d2b71f731", 2: "rad6cb202a983"}),
    (f"sp(<var>s</var>) {SP}, core 8", {1: "r752878a0a030", 2: "r9862822c2e13"}),
    (f"{SP}, static, core 8", {1: None, 2: "r95e8d1e6374f"}),
    (f"{SP}, core 8", {1: None, 2: "r6de407844e3a"}),
)
# query_temperature: kernel, multiple of the recipe's rate, starting head scale, run without the token scale, run with it.
TOKEN_SCALE = (
    (f"{EXP_SP}, static, core 8", 2, 1, "r5373bdd75d07", "r414a5cec9cef"),
    (f"{EXP_SP}, core 8", 2, 1, "r39d0469cc122", "r863e2d890568"),
    (f"{SP}, static, core 8", 2, 2, "r95e8d1e6374f", "r22f47442a482"),
    (f"{SP}, core 8", 2, 2, "r6de407844e3a", "r429be5b94855"),
    ("Static, <var>m</var> = 8", 1, 1, "r9c69dd7cfc8d", "r79751bcd40fb"),
    ("Query + <var>W</var> decay, <var>m</var> = 8", 1, 1, "r25fffc16c2f3", "rf9362e573e4f"),
    ("Exp", 2, 2, "r3359e56ed601", "rf9b0c45bdc99"),
    ("Exp, tanh readout", 2, 2, "r3359e56ed601", "r9c999660e1c1"),
)


def head_scale() -> dict:
    """Every value shows its change from the same kernel started at temperature 1."""
    rows = []
    for index, (label, starts) in enumerate(HEAD_SCALE):
        reference = cell(starts[1])
        for position, (start, run_id) in enumerate(starts.items()):
            cells = [text(temperature_label(start)), reference if start == 1 else cell(run_id)]
            if start != 1 and "value" in reference and "value" in cells[1]:
                versus(cells[1], reference["value"])
            if not position:
                cells.insert(0, {**text(label), "rowspan": len(starts), "label": True})
            rows.append({"cells": cells, "className": "shade" if index % 2 else ""})
    return {"title": "Starting temperature", "head": ["Attention", "Starting temperature", "PPL"], "grouped": True,
            "rows": rows,
            "caption": "PPL (% vs the same kernel started at temperature 1) at <var>d</var><sub>K</sub> = 64 and twice "
                       "the recipe's learning rate. Starting temperature: 1/<var>c</var> for QK RMSNorm's learned "
                       "per-head score scale started at <var>c</var>, which multiplies every score in its head (1 in "
                       "the recipe); the scale still trains."}


def token_scale() -> dict:
    """Every value with the token scale shows its change from the same run without it."""
    rows = []
    for index, (label, multiple, start, without, scaled) in enumerate(TOKEN_SCALE):
        cells = [{**text(label), "label": True}, text(rate(multiple)), text(temperature_label(start)), cell(without), cell(scaled)]
        if "value" in cells[3] and "value" in cells[4]:
            versus(cells[4], cells[3]["value"])
        rows.append({"cells": cells, "className": "shade" if index % 2 else ""})
    return {"title": "Per-token temperature",
            "head": ["Attention", "Rate", "Starting temperature", "Without the token scale", "With it"], "rows": rows,
            "caption": "PPL (% vs the same run without the token scale) at <var>d</var><sub>K</sub> = 64. Token scale: "
                       "each query is also multiplied by <var>e</var><sup><var>a</var><sub><var>h</var></sub> "
                       "cos(<var>w</var><sub><var>h</var></sub>, <var>x</var><sub><var>t</var></sub>)</sup>, a "
                       "per-token, per-head temperature set by the attention input <var>x</var><sub><var>t</var></sub>, "
                       "with <var>a</var><sub><var>h</var></sub> starting at 0; the tanh readout uses "
                       "tanh(<var>w</var><sub><var>h</var></sub><sup>⊤</sup><var>x</var><sub><var>t</var></sub>) "
                       "instead. Rate: multiple of the recipe's learning rate."}


def temperature() -> dict:
    return {"key": "temperature", "tables": [head_scale(), token_scale()]}


def main() -> None:
    data = {"temperature": [temperature()]}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
