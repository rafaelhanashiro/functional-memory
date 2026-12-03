"""Write dk_scaling.json, the tables of the d_K scaling page (under Reference Polynomial), from the
query_width_degree summary and the runs' records.

    python3 site/data/dk_scaling.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from cells import bold_lowest, number, text
from polynomial import RESULTS, ROOT, best, rows
from scaling import change

WIDTH = RESULTS / "pretraining/polynomial/dk_scaling/query_width_degree/summary.csv"
DK = "<var>d</var><sub><var>K</var></sub>"
QUERY = "Query + <var>W</var> decay"
SOS = "SoS + softplus prefactor"
# narrow_keys: per attention, its runs at key width 4, 8, 16 and 64; the baselines, exp first, follow a rule.
WIDTHS = (4, 8, 16, 64)
NARROW_KEYS = (
    ("Fixed Taylor", ("r1eaa4a4c3c77", "r5e540d8620b1", "rcc9e0b03e692", "ra7ee8a4b2544")),
    ("Static", ("r99b1eebb5254", "r161f07127f20", "r576bb8758634", "r9c69dd7cfc8d")),
    (QUERY, ("rd5e3ec5a4f02", "r16b23893884d", "rd10c2ebe1181", "r25fffc16c2f3")),
    (SOS, ("rabfbab32a594", "r8d6683db38a8", "r79abb4d7292c", "r841f35a24241")),
)
BASELINES = (
    ("Exp (baseline)", ("r2739c80cc032", "r2a45c9e3d452", "rfdc104924c7c", "r6a76e7fbde45")),
    ("Softmax", ("reaca8ac9420c", "r6f65dc73550a", "r328466965c2b", "r9040f12f3d80")),
)
# learning_rate: per key width, (attention, {multiple of the recipe's peak learning rate: run}), exp first.
LEARNING_RATE = (
    (4, (("Exp", {0.5: "r03217591054b", 1: "r2739c80cc032", 2: "rcc51ed9dbca8", 3: "r57fa34df51d2",
                  4: "r1ff405fe0926", 5: "r73c86839450f", 6: "r9bb10a10547d"}),
         (f"{SOS}, <var>m</var> = 8", {1: "rabfbab32a594", 2: "rfc577a90377d", 4: "r9814496cc661",
                                       8: "r7cbb2c7ca07d"}),
         (f"{SOS}, <var>m</var> = 16", {0.5: "r1934bca84bd4", 1: "r2e7f5617fdf2", 2: "rd5cc0aec9712",
                                        3: "r533793a0833f", 4: "rdc43b5c9d2d0", 5: "r24629147e7fe",
                                        6: "r60b2eb520c6b", 8: "rda43ee639e0a"}))),
    (8, (("Exp", {1: "r2a45c9e3d452", 2: "r6cea37aad81e", 4: "rfd92f4be46ec", 6: "re276eca43961"}),
         (f"{QUERY}, <var>m</var> = 8", {1: "r16b23893884d", 2: "r9d99690af357", 4: "rbc9944155b5b"}),
         (f"{SOS}, <var>m</var> = 8", {1: "r8d6683db38a8", 2: "r1cd3b7e43ef2", 4: "r2b15a152d0d6",
                                       6: "r5f604687cef1"}),
         (f"{SOS}, <var>m</var> = 16", {4: "rdffb062813dc", 6: "r4456122bbec0"}))),
    (64, (("Exp", {0.5: "rc44dc19a9972", 1: "r6a76e7fbde45", 2: "r19dfa87cb7ed", 4: "r530a1bce3597"}),
          (f"{QUERY}, <var>m</var> = 8", {1: "r25fffc16c2f3", 2: "r90776a5d4175", 4: "r9e36ee87aa7e"}),
          (f"{SOS}, <var>m</var> = 8", {0.5: "rd1baa331563c", 1: "r841f35a24241", 2: "r752878a0a030",
                                        4: "r7924001c42f1"}))),
)


def perplexity(run_id: str | None) -> dict:
    return number(best(run_id), 4, run_id) if run_id else text("—", muted=True)


def versus(cell: dict, reference: float) -> None:
    """Add a cell's difference from the reference, once bold_lowest has read its value."""
    if "value" in cell:
        cell["text"] += f' <span class="change">({change(cell["value"], reference)})</span>'


def width_degree() -> dict:
    """Bold marks the lowest perplexity in the grid."""
    runs = [row for row in rows(WIDTH) if row["status"] == "complete"]
    widths = sorted({int(row["qk_head_dim"]) for row in runs})
    degrees = sorted({int(row["attention_degree"]) for row in runs})
    cells = {(int(row["qk_head_dim"]), int(row["attention_degree"])): row for row in runs}
    body = [[text(str(width)), *(number(float(cells[width, degree]["best_validation_perplexity"]), 4,
                                        cells[width, degree]["run_id"])
                                 if (width, degree) in cells else text("—") for degree in degrees)]
            for width in widths]
    bold_lowest([cell for row in body for cell in row[1:]])
    return {"key": "width-degree", "title": "Scaling Query Attention",
            "tables": [{"head": [f"Key width {DK}", *(f"<var>m</var> = {degree}" for degree in degrees)],
                        "rows": body}]}


def kernels() -> dict:
    """Bold marks each width's lowest perplexity; every value but exp's shows its change from exp."""
    body = [[text(label), *(perplexity(run_id) for run_id in runs)] for label, runs in NARROW_KEYS + BASELINES]
    exp = body[len(NARROW_KEYS)]
    for column in range(1, len(WIDTHS) + 1):
        bold_lowest([row[column] for row in body])
        for row in body:
            if row is not exp:
                versus(row[column], exp[column]["value"])
    body[len(NARROW_KEYS)] = {"cells": exp, "className": "divider"}
    return {"key": "kernels", "title": f"Kernels across {DK}",
            "tables": [{"head": ["Attention", *(f"{DK} = {width}" for width in WIDTHS)], "rows": body,
                        "caption": "PPL (% vs exp). Fixed Taylor, static and query: degree <var>m</var> = 8 in the "
                                   "score <var>s</var>. SoS + softplus prefactor: <var>z</var> <var>h</var>(<var>z</var>), "
                                   "<var>z</var> = softplus(<var>s</var>), with a degree-8 query SoS core <var>h</var>. "
                                   "Only the query and key width changes; values stay 64 wide."}]}


def rate(value: float) -> str:
    return "½×" if value == 0.5 else f"{value:g}×"


def multiple(value: float, tried: dict, key: str) -> dict:
    """The best multiple, starred at the edge of those tried, where it lists them on hover (definitions.js)."""
    if value not in (min(tried), max(tried)):
        return text(rate(value))
    return text(f'<button type="button" class="definition-term" popovertarget="{key}" aria-describedby="{key}">'
                f'{rate(value)}*</button><div id="{key}" class="definition-popup fit" popover role="tooltip">'
                f'Rates tried: {", ".join(map(rate, sorted(tried)))}</div>')


def learning_rate() -> dict:
    """Per width, bold marks each column's lowest perplexity; the alternate widths are shaded."""
    body = []
    for index, (width, attentions) in enumerate(LEARNING_RATE):
        group = []
        for position, (label, runs) in enumerate(attentions):
            top = min(runs, key=lambda value: best(runs[value]))
            group.append([text(label), perplexity(runs.get(1)), perplexity(runs[top]),
                          multiple(top, runs, f"rates-tried-{width}-{position}")])
        for column in (1, 2):
            bold_lowest([row[column] for row in group])
        for row in group[1:]:
            for column in (1, 2):
                versus(row[column], group[0][column]["value"])
        group[0].insert(0, {**text(str(width)), "rowspan": len(group), "label": True})
        body += [{"cells": row, "className": "shade" if index % 2 else ""} for row in group]
    return {"key": "learning-rate", "title": f"Learning rate across {DK}",
            "tables": [{"head": [DK, "Attention", "Recipe's rate", "Best rate", "Multiple"], "grouped": True,
                        "rows": body,
                        "caption": "PPL (% vs exp at the same width and learning rate; under Best rate, vs exp at its "
                                   "best). Multiple: the best rate over the recipe's (peak 10<sup>−3</sup>). * The "
                                   "smallest or largest multiple tried. —: not run."}]}


def main() -> None:
    data = {"dk_scaling": [width_degree(), kernels(), learning_rate()]}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
