"""Write parametrizations.json, the tables of the Activations, Dense, and Inputs and prefactors pages, from the
runs' records, and copy the Activations page's saturation figure from the collection that generates it.

    python3 site/data/parametrizations.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from cells import bold_lowest, number, text
from polynomial import RESULTS, ROOT, best
from scaling import change


def indexed(name: str, index: str) -> str:
    return f"<var>{name}</var><sub><var>{index}</var></sub>"


FEATURE = f"{indexed('w', 'r')}<sup>⊤</sup>{indexed('x', 't')}"
# Degree-four coefficient generators: (generator, its coefficients c_r, run). The last two, without a
# generator, follow a rule.
FORMS = (
    ("Affine tanh (query)", f"({indexed('b', 'r')} + {indexed('a', 'r')} tanh({FEATURE})) / <var>r</var>!",
     "r2b22f2ff6461"),
    ("Affine sigmoid", f"({indexed('b', 'r')} + {indexed('a', 'r')} σ({FEATURE})) / <var>r</var>!", "r917f3650296e"),
    ("Pure tanh", f"tanh({FEATURE})", "r1d578d107115"),
    ("Learned static", f"{indexed('c', 'r')} learned", "r4339a245820e"),
    ("Fixed Taylor", "1 / <var>r</var>!", "r816ab0fbe119"),
)
# Per-degree pure sigmoid, c_r = σ(w_r^T x_t) or that over r!: (scaling, run without W decay, run with).
PURE_SIGMOID = (("None", "rd5550f8db5e4", "re6d4c820a132"), ("1 / <var>r</var>!", "r8b4e2a0603aa", "r343fff99fa9e"))
# Dense tanh query coefficients with RoPE: (K, degree, readout scale, run without W decay, run with; None:
# not run).
DENSE = (
    (5, 4, "1", "r0c0f3634685c", None),
    (5, 4, "1 / √5", "rcaff0dfb095f", "rdacb58b7981c"),
    (9, 4, "1 / 3", "r04a5b2a3e8dd", "r753a7e8d3212"),
    (9, 8, "1 / 3", "rfccffdd239dd", None),
)
# Dense sigmoid coefficients at degree 4: (scaling, run without W decay, run with); the per-degree ones
# are the pure sigmoid runs above.
DENSE_SIGMOID = (("None", "ra6ae537a5e37", "r331b5fd5bebc"),
                 ("1 / <var>r</var>! and 1 / √<var>K</var>", "r239ea241c978", "rf7e1a83e2e23"))


def forms() -> dict:
    rows = [{"cells": [text(label), text(coefficients), number(best(run_id), 4, run_id)],
             "className": "divider" if label == "Learned static" else ""} for label, coefficients, run_id in FORMS]
    bold_lowest([row["cells"][2] for row in rows])
    return {"key": "forms", "title": "Affine and pure generators",
            "tables": [{"head": ["Generator", f"Coefficients {indexed('c', 'r')}", "PPL"], "compact": True,
                        "rows": rows,
                        "caption": "Degree <var>m</var> = 4. The affine forms start "
                                   "at fixed Taylor (<var>a</var> = 0); pure tanh starts from a random polynomial, "
                                   "<var>W</var> ∼ N(0, 1/<var>d</var>)."}]}


def pure_sigmoid() -> dict:
    rows = [[text(label), number(best(plain), 4, plain), number(best(decayed), 4, decayed)]
            for label, plain, decayed in PURE_SIGMOID]
    bold_lowest([cell for row in rows for cell in row[1:]])
    return {"key": "pure-sigmoid", "title": "Pure sigmoid, per degree",
            "tables": [{"head": ["Order scaling", "No <var>W</var> decay", "<var>W</var> decay 0.1"], "compact": True,
                        "rows": rows,
                        "caption": f"Degree <var>m</var> = 4, with {indexed('c', 'r')} "
                                   f"= σ({FEATURE}), divided by <var>r</var>! or not, from <var>W</var> = 0."}]}


# Coefficient-input L2: per variant, (total degree, (run after RMSNorm, run on the raw input)).
L2_COLUMNS = ("L2 after RMSNorm", "L2 on raw input")
L2_GROUPS = (
    ("Query", ((8, ("r25a5f78841b2", None)), (12, ("r7e34dec9dbd5", "r1f30febd7de5")))),
    ("SoS", ((8, ("r717267afcb78", None)), (12, ("r6b17c3463a60", "r2bf71d7b4831")))),
    ("SoS + softplus input + exp prefactor", ((8, (None, "rd5daec72b8e7")),)),
    ("SoS + softplus input + prefactor", ((9, (None, "r35805940a380")), (13, (None, "r5198d688e9d4")))),
)
# The saturation figure under the coefficient-input L2 table, as its collection generates it.
SATURATION = RESULTS / "pretraining/parametrizations/activations/coefficient_input_norm/saturation_by_coordinate.png"


# Prefactors. Every row is (input, prefactor, core, runs at core degree m; None: not run): the weight is the prefactor
# times the core (p a polynomial, h an SoS) of the input, the raw score s, sp(s) = softplus(s) or e^s; the prefactor is
# sp(s), e^s, sigmoid(s) or swish(s) (None: none). Rows group by input in that order. The prefactor sp(s) on an sp(s)
# input (*) raises the total degree to m + 1.
S, SP, P, H = "<var>s</var>", "sp(<var>s</var>)", "<var>p</var>", "<var>h</var>"
EXP_S = "<var>e</var><sup><var>s</var></sup>"
INPUTS = {"s": S, "sp": SP, "exp": EXP_S}
PREFACTOR_NAMES = {"sp": SP, "exp": EXP_S, "sigmoid": f"sigmoid({S})", "swish": f"swish({S})"}
CORES = {"p": P, "h": H}
QUERY_KERNELS = (
    ("s", None, "p", ("rca97cc9db8f2", "r25fffc16c2f3", "r0fceea0627c8", None)),
    ("s", "sp", "p", (None, "r7aa6c853dafd", None, None)),
    ("s", "exp", "p", (None, "rdb8deaab4c91", None, None)),
    ("s", None, "h", ("r016b914d927a", "reeefbcc19abf", "r3d52b7ab43d1", "rdfc61c988309")),
    ("s", "sp", "h", (None, "r41662adb22fa", None, None)),
    ("s", "exp", "h", (None, "r6525664e6696", None, None)),
    ("s", "sigmoid", "h", (None, "r8f56a5b7e525", None, None)),
    ("s", "swish", "h", (None, "re6846615ffe2", None, None)),
    ("sp", None, "p", (None, "ra3b54e2489f8", "r9eb845aae5bb", None)),
    ("sp", "sp", "p", (None, "r7f80334aafbd", None, None)),
    ("sp", None, "h", (None, "r41a4c74c5f58", "rc5aac8f37a2e", None)),
    ("sp", "sp", "h", (None, "r841f35a24241", "rf637de9b65b1", None)),
    ("sp", "exp", "h", ("r3729a38fe9bf", "raeaa47865867", "r99fe75016666", None)),
    ("sp", "sigmoid", "h", (None, "r5d578a29f080", None, None)),
    ("sp", "swish", "h", (None, "r50c893fe159c", None, None)),
    ("exp", None, "h", (None, "r241d84b3b149", None, None)),
    ("exp", "sp", "h", (None, "r56617bc95cc7", None, None)),
)
STATIC_KERNELS = (
    ("s", None, "p", ("r4339a245820e", "r9c69dd7cfc8d", "r8d0354aec3c8")),
    ("s", None, "h", (None, "r0e32dd2bd3f7", "rdc8b04b223af")),
    ("sp", None, "p", (None, "r2026eaa99f9a", None)),
    ("sp", "sp", "p", (None, "rd00848e00f1d", None)),
    ("sp", None, "h", ("r6d4217061453", "r54f771e54722", "r1b9e2e69f7f0")),
    ("sp", "sp", "h", ("r91e0c1bb8458", "ra3bffee9a528", "r28a991faed4f")),
    ("sp", "exp", "h", (None, "ra27313ba785a", "r7d2dd27b3efb")),
)
EXP = "r6a76e7fbde45"
# Exp under a prefactor or on another input, as (input, prefactor, run): e^sp(s) = 1 + e^s is exp of the softplus input.
EXP_KERNELS = (("s", "sp", "rbd24b948a240"), ("s", "sigmoid", "rd7c9f610e9dc"), ("sp", None, "r0dd96f88d9f8"))
# Fixed kernels: exp and the pointwise score functions, then exp's own variants.
POINTWISE = (("Exp (baseline)", EXP), ("Sigmoid", "r88d8654a8a1d"), ("Softplus", "r266c5dd1f935"))


def weight(input_: str, prefactor: str | None, core: str | None) -> str:
    """The attention weight: the prefactor times the core of the input, or for exp (no core) e to the input."""
    function = f"<var>e</var><sup>{INPUTS[input_]}</sup>" if core is None else f"{CORES[core]}({INPUTS[input_]})"
    if core is None and input_ == "s":
        function = EXP_S
    if prefactor:
        function = f"{PREFACTOR_NAMES[prefactor]} {function}"
    if core is None and input_ == "sp":
        function += f" = 1 + {EXP_S}"
    return function + ("*" if prefactor == input_ == "sp" else "")


def plain(formula: str) -> str:
    """A formula's text for a tooltip: superscripts as ^, no markup."""
    return re.sub(r"<[^>]+>", "", formula.replace("<sup>", "^").replace("</sup>", ""))


def perplexity(run_id: str | None) -> dict:
    return number(best(run_id), 4, run_id) if run_id else text("—")


def input_norm() -> dict:
    rows = [{"className": "shade" if index % 2 else "",
             "cells": [*([] if position else [{**text(label), "rowspan": len(entries), "label": True}]),
                       text(f"<var>m</var> = {degree}"), *(perplexity(run_id) for run_id in runs)]}
            for index, (label, entries) in enumerate(L2_GROUPS) for position, (degree, runs) in enumerate(entries)]
    return {"key": "input-norm", "title": "Coefficient input L2",
            "tables": [{"head": ["Variant", "Total degree", *L2_COLUMNS], "rows": rows, "grouped": True}]}


def dense() -> list[dict]:
    decay = ["Without <var>W</var> decay", "With <var>W</var> decay (0.1)"]
    sigmoid = [("Dense (<var>K</var> = 5)", *row) for row in DENSE_SIGMOID] + [("Per degree", *row) for row in PURE_SIGMOID]
    return [
        {"key": "dense", "title": "Dense polynomial parametrizations · query coefficients",
         "tables": [{"head": ["Parametrization", "Degree", "Readout scale", *decay], "caption": "— Not run.",
                     "rows": [[text(f"Dense (<var>K</var> = {features})"), text(f"<var>m</var> = {degree}"), text(scale),
                               perplexity(plain), perplexity(decayed)]
                              for features, degree, scale, plain, decayed in DENSE]}]},
        {"key": "sigmoid", "title": "Sigmoid coefficients · <var>m</var> = 4",
         "tables": [{"head": ["Readout", "Scaling", *decay],
                     "caption": "Per degree: fixed <var>V</var> = <var>I</var>. Dense: learned <var>V</var>.",
                     "rows": [[text(readout), text(scaling), perplexity(plain), perplexity(decayed)]
                              for readout, scaling, plain, decayed in sigmoid]}]},
    ]


def versus_exp(cell: dict) -> dict:
    if "value" in cell:
        cell["text"] += f' <span class="change">({change(cell["value"], best(EXP))})</span>'
    return cell


def polynomial_table(kernels: tuple, degrees: tuple, caption: str) -> dict:
    """Bold marks the table's lowest perplexity; a rule separates the inputs."""
    rows = [{"cells": [text(weight(input_, prefactor, core)), *(perplexity(run_id) for run_id in runs)],
             "className": "divider" if index and input_ != kernels[index - 1][0] else ""}
            for index, (input_, prefactor, core, runs) in enumerate(kernels)]
    bold_lowest([cell for row in rows for cell in row["cells"][1:]])
    for row in rows:
        for cell in row["cells"][1:]:
            versus_exp(cell)
    return {"head": ["Attention weight", *(f"<var>m</var> = {degree}" for degree in degrees)],
            "rows": rows, "caption": caption}


def prefactors() -> list[dict]:
    """The query and static polynomials, then the fixed kernels; every value shows its change from exp."""
    total = "* Total degree <var>m</var> + 1."
    query, static, fixed = [
        polynomial_table(QUERY_KERNELS, (4, 8, 12, 16),
                         f"PPL (% vs exp) at core degree <var>m</var>: {P} a polynomial, {H} an SoS; sp = softplus; "
                         f"swish({S}) = {S} sigmoid({S}). The {H}({EXP_S}) cores start at {H} = "
                         f"({EXP_S})<sup>2</sup> + 10<sup>−4</sup>. {total} <var>m</var> = 16 ran on the blocked "
                         "kernel."),
        polynomial_table(STATIC_KERNELS, (4, 8, 12), f"PPL (% vs exp) at core degree <var>m</var>. {total}"),
        {"head": ["Kernel", "PPL"], "compact": True, "caption": "PPL (% vs exp).",
         "rows": [*([text(label), versus_exp(perplexity(run_id))] for label, run_id in POINTWISE),
                  *({"cells": [text(weight(input_, prefactor, None)), versus_exp(perplexity(run_id))],
                     "className": "divider" if not index else ""}
                    for index, (input_, prefactor, run_id) in enumerate(EXP_KERNELS))]},
    ]
    return [{"key": "query", "title": "Query coefficients · <var>W</var> decay", "tables": [query]},
            {"key": "static", "title": "Static coefficients", "tables": [static]},
            {"key": "fixed-kernels", "title": "Fixed kernels", "tables": [fixed]}]


def prefactor_grid() -> dict:
    """Every run of the Prefactors tables by kernel, core, degree, input and prefactor, for the page's grid; each
    value against exp's."""
    def entry(kernel: str, core: str | None, degree: int | None, input_: str, prefactor: str | None,
              run_id: str) -> dict:
        value = best(run_id)
        return {"kernel": kernel, "core": core, "degree": degree, "input": input_, "prefactor": prefactor or "none",
                "run_id": run_id, "text": f"{value:.4f}", "change": change(value, best(EXP)),
                "percent": round((value / best(EXP) - 1) * 100, 4), "weight": plain(weight(input_, prefactor, core))}
    polynomial = (("query", QUERY_KERNELS, (4, 8, 12, 16)), ("static", STATIC_KERNELS, (4, 8, 12)))
    cells = [entry(kernel, core, degree, input_, prefactor, run_id)
             for kernel, kernels, degrees in polynomial
             for input_, prefactor, core, runs in kernels for degree, run_id in zip(degrees, runs) if run_id]
    cells += [entry("exp", None, None, input_, prefactor, run_id)
              for input_, prefactor, run_id in (("s", None, EXP), *EXP_KERNELS)]
    option = lambda key, label: {"key": key, "label": label}
    return {"kernels": [option("query", "Query"), option("static", "Static"), option("exp", "Exp")],
            "cores": [option("p", f"Polynomial {P}"), option("h", f"SoS {H}")],
            "degrees": [4, 8, 12, 16],
            "inputs": [option(key, label) for key, label in INPUTS.items()],
            "prefactors": [option("none", "None"), *(option(key, label) for key, label in PREFACTOR_NAMES.items())],
            "exp": f"{best(EXP):.4f}", "cells": cells}


def main() -> None:
    data = {"activations": [forms(), pure_sigmoid(), input_norm()], "dense": dense(), "prefactors": prefactors(),
            "prefactor_grid": prefactor_grid()}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    figures = Path(__file__).resolve().parents[1] / "figures" / "activations"
    figures.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SATURATION, figures / "saturation-layer8-head1.png")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
