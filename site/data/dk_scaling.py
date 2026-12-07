"""Write dk_scaling.json, the tables of the d_K scaling page (under Reference Polynomial), its d_K = 4 page and that
page's Gated powers subpage, from the query_width_degree summary and the runs' records.

    python3 site/data/dk_scaling.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from cells import bold_lowest, number, text
from parametrizations import FEATURE, indexed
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
EXP_DK4 = {0.5: "r03217591054b", 1: "r2739c80cc032", 2: "rcc51ed9dbca8", 3: "r57fa34df51d2", 4: "r1ff405fe0926",
           5: "r73c86839450f", 6: "r9bb10a10547d"}
SOS16_DK4 = {0.5: "r1934bca84bd4", 1: "r2e7f5617fdf2", 2: "rd5cc0aec9712", 3: "r533793a0833f", 4: "rdc43b5c9d2d0",
             5: "r24629147e7fe", 6: "r60b2eb520c6b", 8: "rda43ee639e0a"}
LEARNING_RATE = (
    (4, (("Exp", EXP_DK4),
         (f"{SOS}, <var>m</var> = 8", {1: "rabfbab32a594", 2: "rfc577a90377d", 4: "r9814496cc661",
                                       8: "r7cbb2c7ca07d"}),
         (f"{SOS}, <var>m</var> = 16", SOS16_DK4))),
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
# The d_K = 4 page (pure tanh adds its runs at 64). sos_variants: per SoS kernel, its core degree in its label,
# its runs at 1×, 2× and 4× the recipe's rate (None: not run); the cores on the raw score first (SOS_ON_S of
# them), then those on z = softplus(s).
SOS_VARIANTS = (
    ("<var>h</var>(<var>s</var>), core 8", ("reea3d6436271", None, None)),
    ("softplus(<var>s</var>) <var>h</var>(<var>s</var>), core 8", ("r382ea631f6f4", "r0df2e1783a49", "rbb13b7964401")),
    ("<var>h</var>(<var>z</var>), core 8", ("r8dca728e7c99", None, None)),
    ("<var>z</var> <var>h</var>(<var>z</var>), core 8", ("rabfbab32a594", "rfc577a90377d", "r9814496cc661")),
    ("<var>z</var> <var>h</var>(<var>z</var>), core 16", ("r2e7f5617fdf2", "rd5cc0aec9712", "rdc43b5c9d2d0")),
    ("<var>e</var><sup><var>s</var></sup> <var>h</var>(<var>z</var>), core 16",
     ("r84d89a108626", "r7dc85aaf9bda", "r8609e3605f85")),
    ("<var>z</var> <var>h</var>(<var>z</var>), static, core 8", ("r6a0b400f4c68", None, None)),
)
SOS_ON_S = 2
SOS_RATES = (1, 2, 4)
# narrow_exp_prefactors: exp under a fixed prefactor, at the recipe's rate.
PREFACTORS = (
    ("softplus(<var>s</var>) <var>e</var><sup><var>s</var></sup>", "r8aead78ffa55"),
    ("sigmoid(<var>s</var>) <var>e</var><sup><var>s</var></sup>", "r7530874e8610"),
)
# pure_tanh_prefactors: per key width, exp, then per attention its runs at degree 8 and 16.
P_T = "<var>p</var><sub><var>t</var></sub>(<var>s</var>)"
PURE_TANH = (
    (4, "r2739c80cc032", ((f"Query {P_T}, pure tanh", ("rfd18b16513a0", "rfd16ec25202a")),
                          (f"Query {P_T}, affine", ("rd5e3ec5a4f02", "raec1c513a51b")),
                          (f"<var>e</var><sup><var>s</var></sup> {P_T}, pure tanh", ("r6621b4589a3b", "rf51ad9acc005")),
                          (f"softplus(<var>s</var>) {P_T}, pure tanh", ("rfa8c0b2f748f", "r1a0e7b80c588")),
                          (f"{SOS}, pure tanh", (None, "r70e98e1944d5")),
                          (f"{SOS}, affine", ("rabfbab32a594", "r2e7f5617fdf2")),
                          ("Fixed Taylor", ("r1eaa4a4c3c77", "rca649583af62")))),
    (64, "r6a76e7fbde45", ((f"Query {P_T}, pure tanh", ("re0af7abe427b", "rcb74ec29ab5f")),
                           (f"Query {P_T}, affine", ("r25fffc16c2f3", "rbb09d696a5b0")))),
)
# pure_tanh_sos_rates: degree-16 SoS cores at d_K = 4, per row (attention, runs at SOS_RATES; None: not run); pure tanh
# factors on the L2 input or the post-RMSNorm one, then their affine counterparts.
ZH, EXP_H = "<var>z</var> <var>h</var>(<var>z</var>)", "<var>e</var><sup><var>s</var></sup> <var>h</var>(<var>z</var>)"
PURE_TANH_RATES = (
    ((f"{ZH}, pure tanh", ("r70e98e1944d5", "r772cbbc3a0d9", "rab2bd658a26f")),
     (f"{ZH}, pure tanh, post-RMSNorm input", (None, None, "re92a9fc818e5")),
     (f"{EXP_H}, pure tanh", (None, None, "r7d5720ce44c8")),
     (f"{EXP_H}, pure tanh, post-RMSNorm input", (None, None, "rdd3a1dfc453f"))),
    ((f"{ZH}, affine", ("r2e7f5617fdf2", "rd5cc0aec9712", "rdc43b5c9d2d0")),
     (f"{EXP_H}, affine", ("r84d89a108626", "r7dc85aaf9bda", "r8609e3605f85"))),
)
# unscaled_cosine: per kernel at d_K = 4, (attention, its run with the learned score scale, its run on unscaled cosine
# scores).
COSINE = (
    ("Exp", "r2739c80cc032", "r15f803273258"),
    (f"Query {P_T}, <var>m</var> = 8", "rd5e3ec5a4f02", "r46c9b99d3338"),
    (f"{ZH}, core 8", "rabfbab32a594", "r1571399b4f27"),
)
# even_power_gates: per weight, its runs on the QK score with gates from 1/2 and from Taylor, and on the cosine score
# with gates from 1/2 (None: not run); the QK-score grid, then the variants run on the cosine score alone.
EXP_GATE = "gated <var>e</var><sup><var>s</var></sup>"
GATES = (
    (("Even powers 2–8", ("r4ec7b748d430", "r2bb06d5ee682", "rf1185ae8a89c")),
     (f"Even powers 2–8 + {EXP_GATE}", ("rc766a892ce73", "r6490cdf696da", "r0404d6d81446")),
     (f"Even powers 2–16 + {EXP_GATE}", ("r9047be7f01c3", "r2572a21e0362", "rd77e8919453a"))),
    (("All powers 1–8", (None, None, "ra2bc8265713e")),
     ("All powers 1–16", (None, None, "r1bf9c0ad2046")),
     ("Even powers 2–8, gate rates 2/<var>r</var>", (None, None, "r4546c6fbc1a8")),
     ("Even powers 2–8, gate rates <var>r</var>/2", (None, None, "ra3e8edca7d94"))),
)
# narrow_key_budget: per budget, exp and the SoS kernel at each multiple of the recipe's rate tried; 1× is the
# learning-rate sweep's.
BUDGET = (
    ("1×", (("Exp", EXP_DK4), (f"{SOS}, <var>m</var> = 16", SOS16_DK4))),
    ("2×", (("Exp", {1: "r0303c5fcd9b6", 2: "r41562d2eac42"}),
            (f"{SOS}, <var>m</var> = 16", {2: "r0ee4e14367df", 4: "rc81683587538"}))),
)
RATE_HEAD = ["Recipe's rate", "Best rate", "Multiple"]
EDGE = "* The smallest or largest multiple tried. —: not run."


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


def by_rate(groups: tuple, key: str) -> list[dict]:
    """Per group, each attention at the recipe's rate and at its best multiple of it, against exp (the group's first)
    at the same rate and at its best; bold marks each column's lowest in the group, and alternate groups are shaded."""
    body = []
    for index, (label, attentions) in enumerate(groups):
        group = []
        for position, (attention, runs) in enumerate(attentions):
            top = min(runs, key=lambda value: best(runs[value]))
            group.append([text(attention), perplexity(runs.get(1)), perplexity(runs[top]),
                          multiple(top, runs, f"{key}-{index}-{position}")])
        for column in (1, 2):
            bold_lowest([row[column] for row in group])
        for row in group[1:]:
            for column in (1, 2):
                versus(row[column], group[0][column]["value"])
        group[0].insert(0, {**text(label), "rowspan": len(group), "label": True})
        body += [{"cells": row, "className": "shade" if index % 2 else ""} for row in group]
    return body


def learning_rate() -> dict:
    groups = tuple((str(width), attentions) for width, attentions in LEARNING_RATE)
    return {"key": "learning-rate", "title": f"Learning rate across {DK}",
            "tables": [{"head": [DK, "Attention", *RATE_HEAD], "grouped": True, "rows": by_rate(groups, "rates-tried"),
                        "caption": "PPL (% vs exp at the same width and learning rate; under Best rate, vs exp at its "
                                   "best). Multiple: the best rate over the recipe's (peak 10<sup>−3</sup>). " + EDGE}]}


def best_polynomial_dk4() -> tuple[str, dict]:
    """The polynomial at d_K = 4 and 1× tokens, on this page or in the learning-rate sweeps, with the lowest perplexity
    at any rate tried: (attention, {multiple of the recipe's rate: run})."""
    degree = lambda label, m: f"{label}, <var>m</var> = {m}"
    candidates = list(LEARNING_RATE[0][1][1:])
    candidates += [(degree(label, 8), {1: runs[0]}) for label, runs in NARROW_KEYS]
    candidates += [(degree(label, m), {1: run_id}) for label, runs in PURE_TANH[0][2]
                   for m, run_id in zip((8, 16), runs) if run_id]
    candidates += [(label, {value: run_id for value, run_id in zip(SOS_RATES, runs) if run_id})
                   for label, runs in SOS_VARIANTS]
    return min(candidates, key=lambda candidate: min(best(run_id) for run_id in candidate[1].values()))


def reference() -> dict:
    """The best polynomial at d_K = 4 against exp, each at its best rate."""
    rows = []
    for label, runs, key in (*best_polynomial_dk4(), "best-polynomial"), ("Exp (baseline)", EXP_DK4, "best-exp"):
        top = min(runs, key=lambda value: best(runs[value]))
        rows.append([text(label), multiple(top, runs, key), perplexity(runs[top])])
    bold_lowest([row[2] for row in rows])
    versus(rows[0][2], rows[1][2]["value"])
    return {"key": "best", "title": "Best polynomial and exp",
            "tables": [{"head": ["Attention", "Learning rate", "PPL"], "compact": True, "rows": rows,
                        "caption": f"PPL (% vs exp) of the best polynomial and exp runs at {DK} = 4 and 1× tokens, "
                                   f"on this page and {DK} scaling. Learning rate: multiple of the recipe's (peak "
                                   "10<sup>−3</sup>)."}]}


def sos_variants() -> dict:
    """Per rate run by more than one kernel, bold marks the lowest perplexity; every value but exp's shows its change
    from exp at that rate. A rule separates the cores on the raw score from those on z."""
    body = [[text(label), *(perplexity(run_id) for run_id in runs)] for label, runs in SOS_VARIANTS]
    exp = [text("Exp (baseline)"), *(perplexity(EXP_DK4[value]) for value in SOS_RATES)]
    for column in range(1, len(SOS_RATES) + 1):
        cells = [row[column] for row in body + [exp]]
        if sum("value" in cell for cell in cells) > 1:
            bold_lowest(cells)
        for row in body:
            versus(row[column], exp[column]["value"])
    top = min(EXP_DK4, key=lambda value: best(EXP_DK4[value]))
    rows = [{"cells": row, "className": "divider" if index == SOS_ON_S else ""} for index, row in enumerate(body)]
    return {"key": "sos-variants", "title": "SoS variants",
            "tables": [{"head": ["Attention", *(rate(value) for value in SOS_RATES)],
                        "rows": rows + [{"cells": exp, "className": "divider"}],
                        "caption": "PPL (% vs exp at the same rate) at multiples of the recipe's learning rate. "
                                   "<var>h</var>: query SoS core of the degree given, on the raw score <var>s</var> or "
                                   "on <var>z</var> = softplus(<var>s</var>), so <var>z</var> <var>h</var>(<var>z</var>) "
                                   "is softplus(<var>s</var>) <var>h</var>(<var>z</var>); static: static SoS factors. "
                                   f"Exp's best is {best(EXP_DK4[top]):.4f}, at {rate(top)}. —: not run."}]}


def prefactors() -> dict:
    """Bold marks the lowest perplexity; every value but exp's shows its change from exp."""
    body = [[text(label), perplexity(run_id)] for label, run_id in PREFACTORS]
    exp = [text("Exp (baseline)"), perplexity(EXP_DK4[1])]
    bold_lowest([row[1] for row in body + [exp]])
    for row in body:
        versus(row[1], exp[1]["value"])
    top = min(EXP_DK4, key=lambda value: best(EXP_DK4[value]))
    return {"key": "prefactors", "title": "Prefactors",
            "tables": [{"head": ["Attention", "PPL"], "compact": True,
                        "rows": body + [{"cells": exp, "className": "divider"}],
                        "caption": "PPL (% vs exp) of exp under a fixed prefactor, at the recipe's learning rate. "
                                   f"Exp's best is {best(EXP_DK4[top]):.4f}, at {rate(top)}."}]}


def pure_tanh() -> dict:
    """Per width, bold marks the lowest perplexity; every value but exp's shows its change from exp."""
    body = []
    for index, (width, exp_run, attentions) in enumerate(PURE_TANH):
        group = [[text("Exp"), {**perplexity(exp_run), "colspan": 2}]]
        group += [[text(label), *(perplexity(run_id) for run_id in runs)] for label, runs in attentions]
        bold_lowest([cell for row in group for cell in row[1:]])
        for row in group[1:]:
            for cell in row[1:]:
                versus(cell, group[0][1]["value"])
        group[0].insert(0, {**text(str(width)), "rowspan": len(group), "label": True})
        body += [{"cells": row, "className": "shade" if index % 2 else ""} for row in group]
    hat = "<var>x&#770;</var><sub><var>t</var></sub>"
    return {"key": "pure-tanh", "title": "Pure tanh coefficients",
            "tables": [{"head": [DK, "Attention", "<var>m</var> = 8", "<var>m</var> = 16"], "grouped": True,
                        "rows": body,
                        "caption": f"PPL (% vs exp at the same width) at degree <var>m</var> (SoS: core degree). Pure "
                                   f"tanh: {indexed('c', 'r')} = tanh({indexed('w', 'r')}<sup>⊤</sup>{hat} + "
                                   f"{indexed('β', 'r')}) / <var>r</var>!, with {hat} the layer's raw input at unit L2 "
                                   f"norm; affine: ({indexed('b', 'r')} + {indexed('a', 'r')} tanh({FEATURE})) / "
                                   "<var>r</var>!. —: not run."}, pure_tanh_rates()]}


def pure_tanh_rates() -> dict:
    """Per rate run by more than one kernel, bold marks the lowest perplexity; every value but exp's shows its change
    from exp at that rate. Rules separate the pure tanh cores, the affine ones and exp."""
    groups = [[[text(label), *(perplexity(run_id) for run_id in runs)] for label, runs in group]
              for group in PURE_TANH_RATES]
    exp = [text("Exp (baseline)"), *(perplexity(EXP_DK4[value]) for value in SOS_RATES)]
    body = [row for group in groups for row in group]
    for column in range(1, len(SOS_RATES) + 1):
        cells = [row[column] for row in body + [exp]]
        if sum("value" in cell for cell in cells) > 1:
            bold_lowest(cells)
        for row in body:
            versus(row[column], exp[column]["value"])
    rows = [{"cells": row, "className": "divider" if index and not position else ""}
            for index, group in enumerate(groups) for position, row in enumerate(group)]
    top = min(EXP_DK4, key=lambda value: best(EXP_DK4[value]))
    return {"title": "Degree-16 SoS cores by learning rate, <var>d</var><sub>K</sub> = 4",
            "head": ["Attention", *(rate(value) for value in SOS_RATES)],
            "rows": rows + [{"cells": exp, "className": "divider"}],
            "caption": "PPL (% vs exp at the same rate) at multiples of the recipe's learning rate. Pure tanh as "
                       "above, on the L2 input unless marked post-RMSNorm, the affine runs' input. "
                       f"Exp's best is {best(EXP_DK4[top]):.4f}, at {rate(top)}. —: not run."}


def cosine() -> dict:
    """Bold marks each column's lowest perplexity; every cosine value shows its change from the same kernel with the
    learned score scale."""
    rows = [[text(label), perplexity(scaled), perplexity(unscaled)] for label, scaled, unscaled in COSINE]
    for column in (1, 2):
        bold_lowest([row[column] for row in rows])
    for row in rows:
        versus(row[2], row[1]["value"])
    return {"key": "unscaled-cosine", "title": "Unscaled cosine scores",
            "tables": [{"head": ["Attention", "Learned score scale", "Unscaled cosine"], "compact": True, "rows": rows,
                        "caption": "PPL (% vs the same kernel with the learned scale) at the recipe's learning rate. "
                                   "Unscaled cosine: the rotated queries and keys unit-normalized and no learned head "
                                   "multiplier, so every score lies in [−1, 1]."}]}


def gated_powers() -> dict:
    """Bold marks the lowest perplexity; every value shows its change from exp. Rules separate the QK-score grid, the
    variants on the cosine score alone and exp."""
    groups = [[[text(label), *(perplexity(run_id) for run_id in runs)] for label, runs in group] for group in GATES]
    bold_lowest([cell for group in groups for row in group for cell in row[1:]])
    for group in groups:
        for row in group:
            for cell in row[1:]:
                versus(cell, best(EXP_DK4[1]))
    rows = [{"cells": row, "className": "divider" if index and not position else ""}
            for index, group in enumerate(groups) for position, row in enumerate(group)]
    rows.append({"cells": [text("Exp (baseline)"), {**perplexity(EXP_DK4[1]), "colspan": 3}], "className": "divider"})
    gate, hat = "<var>g</var><sub><var>r</var></sub>", "<var>x&#770;</var><sub><var>t</var></sub>"
    return {"key": "gated-powers",
            "tables": [{"head": ["Weight", "QK, gates from ½", "QK, gates from Taylor", "Cosine, gates from ½"],
                        "rows": rows,
                        "caption": f"PPL (% vs exp) at <var>d</var><sub>K</sub> = 4 and the recipe's learning "
                                   f"rate. Weight: Σ<sub><var>r</var></sub> {gate} "
                                   f"<var>s</var><sup><var>r</var></sup> over the powers listed, each gate {gate} = "
                                   f"sigmoid({indexed('u', 'r')}<sup>⊤</sup>{hat} + {indexed('β', 'r')}) of the "
                                   f"block's residual {hat} at unit L2 norm, starting at ½ or at 1/<var>r</var>! "
                                   "(Taylor); "
                                   "the gated exponential adds its own gate times <var>e</var><sup><var>s</var></sup>. "
                                   "QK: the usual score, with its learned scale; cosine: unit-normalized queries and "
                                   "keys, no learned scale. Gate rates: each "
                                   "gate's learning rate scaled by its order. —: not run."}]}


def budget() -> dict:
    return {"key": "budget", "title": "Twice the tokens",
            "tables": [{"head": ["Tokens", "Attention", *RATE_HEAD], "grouped": True, "rows": by_rate(BUDGET, "budget"),
                        "caption": "PPL (% vs exp at the same budget and learning rate; under Best rate, vs exp at its "
                                   "best). Tokens: multiple of 1× Chinchilla (7,570 updates). " + EDGE}]}


def main() -> None:
    data = {"dk_scaling": [width_degree(), kernels(), learning_rate()],
            "dk4": [reference(), sos_variants(), prefactors(), pure_tanh(), budget(), cosine()],
            "dk4_gated_powers": [gated_powers()]}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
