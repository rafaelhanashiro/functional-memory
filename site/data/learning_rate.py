"""Write learning_rate.json, the tables of the Learning-rate sweeps page (under Reference Polynomial): the d_K = 64
models at the reference shape trained at more than one multiple of the recipe's learning rate, from the runs' records.

    python3 site/data/learning_rate.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
from pathlib import Path

from cells import bold_lowest, text
from dk_scaling import perplexity, rate, versus
from polynomial import ROOT

RATES = (0.5, 1, 2, 4)
S, Z, H = "<var>s</var>", "<var>z</var>", "<var>h</var>"
EXP = "<var>e</var><sup><var>s</var></sup>"
# Per table, (attention, {multiple of the recipe's peak learning rate: run}); exp is every table's reference.
EXP_RUNS = {0.5: "rc44dc19a9972", 1: "r6a76e7fbde45", 2: "r19dfa87cb7ed", 4: "r530a1bce3597"}
BASELINES = (
    ("Exp", EXP_RUNS),
    ("Query + <var>W</var> decay, <var>m</var> = 8", {1: "r25fffc16c2f3", 2: "r90776a5d4175", 4: "r9e36ee87aa7e"}),
)
FIXED_KERNELS = (
    (f"softplus({S}) {EXP}", {1: "rbd24b948a240", 2: "r2118e3531d89", 4: "re7d0d4e6a5b7"}),
)
# The SoS prefactors, grouped by the core's input: z = softplus(s), then the raw score.
SOS_PREFACTORS = (
    (f"{Z} = softplus({S})", (
        (f"softplus({S}) {H}({Z})", {0.5: "rd1baa331563c", 1: "r841f35a24241", 2: "r752878a0a030", 4: "r7924001c42f1"}),
        (f"{EXP} {H}({Z})", {1: "raeaa47865867", 2: "r39d0469cc122", 4: "r365f0c30f632"}),
        (f"{EXP} {H}({Z}), raw-input L2", {1: "rd5daec72b8e7", 2: "r2c608f03d08c", 4: "rdd827b2c2b7d"}),
        (f"sigmoid({S}) {H}({Z})", {1: "r5d578a29f080", 2: "rf0053d2b3b45", 4: "r101b6c157a6b"}),
        (f"{EXP} {H}({Z}), core 12", {1: "r99fe75016666", 2: "rafbba8d1794f"}),
        (f"{EXP} {H}({Z}), static", {1: "ra27313ba785a", 2: "r5373bdd75d07"}),
        (f"{EXP} {H}({Z}), static, core 12", {1: "r7d2dd27b3efb", 2: "r78b0c2ad4a69"}),
    )),
    (f"Raw score {S}", (
        (f"softplus({S}) {H}({S})", {1: "r41662adb22fa", 2: "rf93d2b71f731", 4: "rb418110c763c"}),
        (f"{EXP} {H}({S})", {1: "r6525664e6696", 2: "r76b9aa49fe23", 4: "rbf850552cbba"}),
        (f"sigmoid({S}) {H}({S})", {1: "r8f56a5b7e525", 2: "r7d7504df667b", 4: "rb6eeed222062"}),
    )),
)
HEAD = ["Attention", *(rate(value) for value in RATES)]
CAPTION = ("PPL (% vs exp at the same rate) at multiples of the recipe's learning rate (peak 10<sup>−3</sup>, floor "
           "scaled with it). Bold: the lowest at each rate. —: not run.")


def sweep(attentions: tuple) -> list[list[dict]]:
    return [[text(label), *(perplexity(runs.get(value)) for value in RATES)] for label, runs in attentions]


def against_exp(rows: list[list[dict]], exp: list[dict]) -> None:
    """Per rate run by more than one model, bold marks the lowest perplexity, exp's included; every other value shows
    its change from exp's."""
    for column in range(1, len(RATES) + 1):
        cells = [row[column] for row in rows + [exp]]
        if sum("value" in cell for cell in cells) > 1:
            bold_lowest(cells)
        for row in rows:
            versus(row[column], exp[column]["value"])


def reference() -> list[dict]:
    exp = sweep(BASELINES[:1])[0]
    exp[0] = text("Exp (baseline)")
    return exp


def baselines() -> dict:
    exp, *others = sweep(BASELINES)
    against_exp(others, exp)
    return {"key": "baselines", "title": "Baselines",
            "tables": [{"head": HEAD, "rows": [exp, *others], "caption": CAPTION}]}


def fixed_kernels() -> dict:
    rows, exp = sweep(FIXED_KERNELS), reference()
    against_exp(rows, exp)
    return {"key": "fixed-kernels", "title": "Prefactors on fixed kernels",
            "tables": [{"head": HEAD, "rows": rows + [{"cells": exp, "className": "divider"}], "caption": CAPTION}]}


def sos() -> dict:
    groups, exp = [(label, sweep(attentions)) for label, attentions in SOS_PREFACTORS], reference()
    against_exp([row for _, rows in groups for row in rows], exp)
    # The labels name each core's input; a rule separates the raw-score group.
    body = [{"cells": row, "className": "divider" if index and not position else ""}
            for index, (_, rows) in enumerate(groups) for position, row in enumerate(rows)]
    return {"key": "sos", "title": "Prefactors on SoS",
            "tables": [{"head": HEAD, "rows": body + [{"cells": exp, "className": "divider"}],
                        "caption": f"{CAPTION} {H}: query SoS core of degree 8 unless noted, on {Z} = softplus({S}) "
                                   f"or the raw score {S}; softplus({S}) {H}({Z}) is {Z} {H}({Z}); static: static SoS "
                                   "factors."}]}


def main() -> None:
    data = {"learning_rate": [baselines(), fixed_kernels(), sos()]}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
