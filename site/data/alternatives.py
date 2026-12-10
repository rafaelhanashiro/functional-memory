"""Write alternatives.json, the tables of the Alternative attention mechanisms pages, from the runs' records.

    python3 site/data/alternatives.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from cells import number, text
from polynomial import ROOT, RUNS, best
from scaling import change

EXP = "r6a76e7fbde45"
SCORE = "<var>s</var>"
EXP_SCORE = f"<var>e</var><sup>{SCORE}</sup>"
# Standalone alternatives to exp: (attention, its score weight, run).
ALTERNATIVES = (
    ("Linear", SCORE, "rd434701f3492"),
    ("GDN", "Native FLA Gated DeltaNet", "r6b38709ed8d3"),
    ("Sigmoid", f"<var>σ</var>({SCORE})", "r88d8654a8a1d"),
    ("Softplus", f"log(1 + {EXP_SCORE})", "r266c5dd1f935"),
    ("Swish", f"{SCORE}&#8239;<var>σ</var>({SCORE})", "r8a9fd53dacfd"),
)
# Exp of softplus(s), neither an alternative to exp nor a prefactor (the Inputs and prefactors page holds those).
MISC = ((f"<var>e</var><sup>softplus({SCORE})</sup> = 1 + {EXP_SCORE}", "r0dd96f88d9f8"),)
# The score MLP, a learned SiLU MLP of the score and the query token in place of exp: (width J, run).
SCORE_MLP = (("<var>J</var> = 4", "rea8b942672f4"), ("<var>J</var> = 8", "rfc68c6d26f40"))
# Degree-4 splines of the score z: (initial function, static run, query + W decay run), against the
# degree-4 polynomial controls in the same two columns.
Z = "<var>z</var>"
SPLINES = (
    (f"Taylor: <var>T</var><sub>4</sub>({Z})", "r7e4193fcafbd", "rf303a5f94487"),
    (f"Affine: 1 + {Z}/4", "r325f7d64b940", "r2de7f1f4c9ce"),
    (f"Quadratic: 1 + {Z} + {Z}<sup>2</sup>/2", "r3ba9a42b7abd", "r2c5883395415"),
    (f"Binomial: (1/2 + {Z}/8)<sup>4</sup>", "ra4c3ada624af", "r78fa0d682f44"),
)
SPLINE_CONTROLS = ("r4339a245820e", "rca97cc9db8f2")
# Negative-score branches (split_score): each degree-8 query kernel k keeps itself for s >= 0 and takes the row's
# branch for s < 0, with u = -s: per branch, (label, run with the direct query polynomial p, run with the query SoS h;
# None: not run); the control, the branches, then exp of every score as the reference.
K, U = "<var>k</var>", "<var>u</var>"
BRANCHES = (
    (("None (control)", "r25fffc16c2f3", "reeefbcc19abf"),),
    ((f"{EXP_SCORE} {K}({SCORE})", "r0d95b6ee7e66", "r2772a578f438"),
     (f"{EXP_SCORE} {K}(0)", "r19c58fc28b21", "r1c5a4f7eec48"),
     (f"{K}(0) / <var>D</var>({U}), positive quartic", "rdd7def8722ca", "r09a659e750af"),
     (f"{K}(0) / <var>D</var>({U}), SoS quartic", None, "r8232fb2003bf"),
     (f"{K}(0) / <var>D</var>({U}), unrestricted quartic", None, "r789a0220b8d8")),
    ((f"{EXP_SCORE} {K}({SCORE}) on every score", "rdb8deaab4c91", "r6525664e6696"),),
)


def shape(run_id: str) -> str:
    """Layers × width, from the run's recipe (GDN names its layers num_hidden_layers)."""
    model = json.loads((RUNS / run_id / "config.json").read_text())["model"]
    return f"{model.get('num_layers') or model['num_hidden_layers']} × {model['hidden_size']}"


def versus_exp(rows: tuple) -> list[list[dict]]:
    table = []
    for weight, run_id in rows:
        cell = number(best(run_id), 4, run_id)
        cell["text"] += f' <span class="change">({change(cell["value"], best(EXP))})</span>'
        table.append([text(weight), cell])
    return table


def fixed_kernels() -> list[dict]:
    head = ["Score weight", "PPL (% vs exp)"]
    return [
        {"key": "alternatives", "title": "Alternatives to exp",
         "tables": [{"head": ["Attention", "Score weight", "Layers × width", "PPL"],
                     "rows": [[text(name), text(weight), text(shape(run_id)), number(best(run_id), 4, run_id)]
                              for name, weight, run_id in ALTERNATIVES],
                     "caption": f"{SCORE} is the attention score. Linear, sigmoid, softplus and swish use per-head "
                                "output RMSNorm."}]},
        {"key": "misc", "title": "Misc", "tables": [{"head": head, "compact": True, "rows": versus_exp(MISC)}]},
    ]


def mlp() -> list[dict]:
    return [{"key": "score-mlp", "title": "Score MLP",
             "tables": [{"head": ["Width", "PPL (% vs exp)"], "compact": True, "rows": versus_exp(SCORE_MLP)}]}]


def splines() -> list[dict]:
    controls = [best(run_id) for run_id in SPLINE_CONTROLS]
    rows = []
    for label, *runs in SPLINES:
        cells = [number(best(run_id), 4, run_id) for run_id in runs]
        for cell, control in zip(cells, controls):
            cell["text"] += f' <span class="change">({change(cell["value"], control)})</span>'
        rows.append([text(label), *cells])
    rows.append({"className": "divider",
                 "cells": [text("Polynomial baseline"), *(number(best(run_id), 4, run_id) for run_id in SPLINE_CONTROLS)]})
    return [{"key": "splines", "title": "Degree-4 splines",
             "tables": [{"head": ["Initialization", "Static", "Query + <var>W</var> decay"], "rows": rows,
                         "caption": "PPL (% vs polynomial baseline)."}]}]


def branch_cell(run_id: str | None) -> dict:
    """A run's validation-best perplexity against exp's, how it ended without one, or not run."""
    if run_id is None:
        return text("—")
    record = json.loads((RUNS / run_id / "record.json").read_text())
    if record["status"] == "numerical_failure":
        return {**text(f"Numerical failure at update {record['step']:,}"), "run_id": run_id}
    cell = number(best(run_id), 4, run_id)
    cell["text"] += f' <span class="change">({change(cell["value"], best(EXP))})</span>'
    return cell


def negative_branches() -> list[dict]:
    """Bold marks each column's lowest perplexity among the control and the branches; rules set off the control and
    the whole-range reference."""
    groups = [[[text(label), branch_cell(p), branch_cell(h)] for label, p, h in group] for group in BRANCHES]
    for column in (1, 2):
        cells = [row[column] for group in groups[:2] for row in group if "value" in row[column]]
        lowest = min(cell["value"] for cell in cells)
        for cell in cells:
            cell["best"] = cell["value"] == lowest
    rows = [{"cells": row, "className": "divider" if index and not position else ""}
            for index, group in enumerate(groups) for position, row in enumerate(group)]
    d = "<var>D</var>"
    return [{"key": "negative-branches",
             "tables": [{"head": [f"Branch for {SCORE} &lt; 0", "Query polynomial <var>p</var>",
                                  "Query SoS <var>h</var>"],
                         "rows": rows,
                         "caption": f"PPL (% vs exp) at <var>d</var><sub>K</sub> = 64, degree 8 and the recipe's "
                                    f"learning rate. Each kernel {K} (<var>p</var> or <var>h</var>, query coefficients "
                                    f"on the raw score) is kept for {SCORE} ≥ 0, its value at 0 included, and takes "
                                    f"the branch for {SCORE} &lt; 0, with {U} = −{SCORE}. {d}({U}) = 1 + "
                                    f"Σ<sub><var>r</var>≤4</sub> <var>c</var><sub><var>r</var></sub> "
                                    f"{U}<sup><var>r</var></sup>/<var>r</var>!, its coefficients generated per query "
                                    f"and head (positive: through softplus), or an SoS of two quadratics, each "
                                    f"starting at the Taylor polynomial of <var>e</var><sup>{U}</sup>. The last row "
                                    f"applies {EXP_SCORE} to every score (Inputs and prefactors page). —: not run."}]}]


def main() -> None:
    data = {"fixed-kernels": fixed_kernels(), "mlp": mlp(), "splines": splines(),
            "negative-branches": negative_branches()}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
