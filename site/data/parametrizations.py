"""Write parametrizations.json, the tables of the Activations and Dense pages and the Inputs and prefactors page's
grid, from the runs' records, and copy the Activations page's saturation figure from the collection that generates
it.

    python3 site/data/parametrizations.py

Every value is a run's validation-best perplexity. Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path

import yaml

from cells import bold_lowest, number, temperature_label, text
from polynomial import RESULTS, ROOT, RUNS, best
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


# Inputs and prefactors. Every row is (input, prefactor, core, runs at core degree m; None: not run): the weight is
# the prefactor times the core (p a polynomial, h an SoS) of the input, the raw score s, sp(s) = softplus(s) or e^s;
# the prefactor is sp(s), e^s, sigmoid(s) or swish(s) (None: none). Rows group by input in that order. The prefactor
# sp(s) on an sp(s) input (*) raises the total degree to m + 1.
S, SP, P, H = "<var>s</var>", "sp(<var>s</var>)", "<var>p</var>", "<var>h</var>"
EXP_S = "<var>e</var><sup><var>s</var></sup>"
INPUTS = {"s": S, "sp": SP, "exp": EXP_S}
PREFACTOR_NAMES = {"sp": SP, "exp": EXP_S, "sigmoid": f"sigmoid({S})", "swish": f"swish({S})"}
CORES = {"p": P, "h": H}
CORE_NAMES = {"p": f"polynomial {P}", "h": f"sum of squares {H}"}
INPUT_NAMES = {"s": f"raw score {S}", "sp": f"{SP} = softplus({S})", "exp": EXP_S}
INITIALIZATIONS = {"taylor": "Taylor", "hermite": "Hermite", "square": f"{H} = ({EXP_S})<sup>2</sup> + 10<sup>−4</sup>"}
QUERY_KERNELS = (
    ("s", None, "p", (None, "rca97cc9db8f2", "r25fffc16c2f3", "r0fceea0627c8", None)),
    ("s", "sp", "p", (None, None, "r7aa6c853dafd", None, None)),
    ("s", "exp", "p", (None, None, "rdb8deaab4c91", None, None)),
    ("s", None, "h", (None, "r016b914d927a", "reeefbcc19abf", "r3d52b7ab43d1", "rdfc61c988309")),
    ("s", "sp", "h", (None, None, "r41662adb22fa", None, None)),
    ("s", "exp", "h", (None, None, "r6525664e6696", None, None)),
    ("s", "sigmoid", "h", (None, None, "r8f56a5b7e525", None, None)),
    ("s", "swish", "h", (None, None, "re6846615ffe2", None, None)),
    ("sp", None, "p", (None, None, "ra3b54e2489f8", "r9eb845aae5bb", None)),
    ("sp", "sp", "p", (None, None, "r7f80334aafbd", None, None)),
    ("sp", None, "h", (None, None, "r41a4c74c5f58", "rc5aac8f37a2e", None)),
    ("sp", "sp", "h", ("r255df3970f9e", "ra89458f69790", "r841f35a24241", "rf637de9b65b1", None)),
    ("sp", "exp", "h", (None, "r3729a38fe9bf", "raeaa47865867", "r99fe75016666", None)),
    ("sp", "sigmoid", "h", (None, None, "r5d578a29f080", None, None)),
    ("sp", "swish", "h", (None, None, "r50c893fe159c", None, None)),
    ("exp", None, "h", (None, None, "r241d84b3b149", None, None)),
    ("exp", "sp", "h", (None, None, "r56617bc95cc7", None, None)),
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
# The fixed Taylor polynomial T_m, coefficients 1/r! and nothing learned, as (input, prefactor, core, runs at m = 4,
# 8, 12). e^s T_8(sp(s)) trained only at twice the rate (DOUBLE_RATE), so it is set against exp there.
TAYLOR_KERNELS = (
    ("s", None, "p", ("r816ab0fbe119", "ra7ee8a4b2544", "rb2b70dae4d21")),
    ("sp", "exp", "p", (None, "rce7dc15d62e0", None)),
)
DOUBLE_RATE = {"rce7dc15d62e0"}
EXP_DOUBLE = "r19dfa87cb7ed"
# The run panel's names for the grid's settings and for recorded ones.
RECIPE = ROOT / "experiments/transformer_pp/recipe.yaml"
CLUSTERS = {"kennel": "Kennel", "orcd": "ORCD"}
BACKENDS = {"mosaic": "Mosaic", "fused": "fused Triton", "blocked": "blocked"}
COEFFICIENTS = {"query": "learned, set per query", "static": "learned, one set per head",
                "taylor": "fixed at the Taylor values 1/<var>r</var>!"}
EXP = "r6a76e7fbde45"
# Exp under a prefactor or on another input, as (input, prefactor, run): e^sp(s) = 1 + e^s is exp of the softplus input.
EXP_KERNELS = (("s", "sp", "rbd24b948a240"), ("s", "sigmoid", "rd7c9f610e9dc"), ("sp", None, "r0dd96f88d9f8"))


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


def scientific(value: float) -> str:
    """0.002 as 2 × 10<sup>−3</sup>."""
    exponent = math.floor(math.log10(value) + 1e-9)
    mantissa = round(value / 10.0 ** exponent, 6)
    power = f"10<sup>{'−' if exponent < 0 else ''}{abs(exponent)}</sup>"
    return power if mantissa == 1 else f"{mantissa:g} × {power}"


def outcome(run_id: str) -> dict:
    """A run's validation-best perplexity as a sweep value, or how it ended without one."""
    record = json.loads((RUNS / run_id / "record.json").read_text())
    if record["status"] == "numerical_failure":
        return {"text": f"Numerical failure at update {record['step']:,}", "failed": True}
    return {"text": f"{best(run_id):.4f}"}


def sweep_table(key: str, title: str, head: list[str], entries) -> dict:
    """One swept setting's runs, as (label, run, reference run or None): each value against its reference."""
    rows = []
    for label, run, reference in entries:
        row = {"label": label, "run_id": run, **outcome(run)}
        if reference not in (None, run) and not row.get("failed"):
            row["change"] = change(best(run), best(reference))
        rows.append(row)
    return {"key": key, "title": title, "head": head, "rows": rows}


def run_sweeps(cell: dict, cells: list[dict]) -> list[dict]:
    """The cell's sweeps, one table per swept setting, from the site's own run lists: the learning rate (the
    Learning-rate sweeps page), the core degree (this grid), the key width (the d_K scaling page's narrow keys) and,
    at twice the rate, the starting temperature and the per-token temperature (the Temperature page). Imported here:
    those modules import this one through dk_scaling."""
    from dk_scaling import BASELINES as WIDTH_BASELINES, NARROW_KEYS, WIDTHS, rate
    from learning_rate import BASELINES, EXP_RUNS, FIXED_KERNELS, SOS_PREFACTORS
    from temperature import HEAD_SCALE, TOKEN_SCALE
    run, tables = cell["run_id"], []
    rows = (*BASELINES, *FIXED_KERNELS, *(row for _, group in SOS_PREFACTORS for row in group))
    rates = next((rates for _, rates in rows if rates.get(1) == run and len(rates) > 1), {})
    if rates:
        tables.append(sweep_table("learning_rate", "Learning-rate sweep", ["Learning rate", "PPL", "vs exp at that rate"],
                                  [(rate(multiple), other, EXP_RUNS.get(multiple)) for multiple, other in sorted(rates.items())]))
    siblings = sorted((other for other in cells if other["kernel"] == cell["kernel"] != "exp"
                       and all(other[key] == cell[key] for key in ("core", "input", "prefactor"))), key=lambda c: c["degree"])
    if len(siblings) > 1:
        tables.append(sweep_table("degree", "Core-degree sweep", ["Core degree", "PPL", "vs exp"],
                                  [(f"<var>m</var> = {other['degree']}", other["run_id"],
                                    EXP_DOUBLE if other.get("rate") else EXP) for other in siblings]))
    widths = next((runs for _, runs in (WIDTH_BASELINES[0], *NARROW_KEYS) if runs[-1] == run), None)
    if widths:
        tables.append(sweep_table("key_width", "Key-width sweep", ["Key width", "PPL", "vs exp at that width"],
                                  [(f"<var>d</var><sub>K</sub> = {width}", other, exp)
                                   for width, other, exp in zip(WIDTHS, widths, WIDTH_BASELINES[0][1]) if other]))
    double = rates.get(2)
    for _, starts in HEAD_SCALE:
        if double and starts.get(1) == double:
            tables.append(sweep_table("head_scale", "Starting temperature, at twice the rate",
                                      ["Starting temperature", "PPL", "vs temperature 1"],
                                      [(temperature_label(start), other, starts[1]) for start, other in sorted(starts.items()) if other]))
    tokens = [(label, scaled, without) for label, _, start, without, scaled in TOKEN_SCALE
              if without == run or (double and without == double and start == 1)]
    if tokens:
        at = "" if tokens[0][2] == run else ", at twice the rate"
        tables.append(sweep_table("token_scale", f"Per-token temperature{at}", ["Token scale", "PPL", "vs none"],
                                  [("none", tokens[0][2], None),
                                   *(("tanh" if "tanh" in label else "cosine", scaled, without) for label, scaled, without in tokens)]))
    return tables


def run_settings(cell: dict, swept: set[str], recipe: dict) -> list[dict]:
    """The settings of the cell's run, in the home page's groups; a setting with a sweep names it."""
    run = RUNS / cell["run_id"]
    config = yaml.safe_load((run / "config.yaml").read_text())
    model, optim, data = config["model"], config["optim"], config["data"]
    record = json.loads((run / "record.json").read_text())
    selected = json.loads((run / "best_validation.json").read_text())
    completion = json.loads((run / "completion.json").read_text())
    terminal = completion.get("validation_perplexity") or math.exp(completion["validation_nll"])
    gpus = sorted({attempt["gpu_type"] for attempt in record.get("attempts", []) if attempt.get("gpu_type")})
    cluster = record.get("home_cluster")
    row = lambda label, value, key=None: {"label": label, "value": value, **({"sweep": key} if key in swept else {})}
    multiple = optim["learning_rate"] / recipe["optim"]["learning_rate"]
    scale = "the recipe's" if multiple == 1 else f"{multiple:g}× the recipe's"
    attention = []
    if cell["kernel"] != "exp":
        total = f", total degree {cell['degree'] + 1}" if cell["prefactor"] == cell["input"] == "sp" else ""
        attention += [row("Coefficients", COEFFICIENTS[cell["kernel"]]),
                      row("Core", f"{CORE_NAMES[cell['core']]}, degree {cell['degree']}{total}", "degree")]
        if cell["kernel"] != "taylor":
            initialization = model.get("attention_coefficient_initialization")
            attention += [row("Initialization", INITIALIZATIONS.get(initialization, str(initialization))),
                          row("<var>W</var> decay", "on" if model.get("attention_coefficient_kernel_weight_decay") else "off")]
    output = model.get("attention_output_scaling")
    attention += [
        row("Input", INPUT_NAMES[cell["input"]]),
        row("Prefactor", PREFACTOR_NAMES.get(cell["prefactor"], "none")),
        row("Key width", f"<var>d</var><sub>K</sub> = {model['qk_head_dim']}", "key_width"),
        row("Temperature", f"learned per head, starts at {temperature_label(model.get('qk_norm_head_scale_initial') or 1)}",
            "head_scale"),
        row("Token scale", model.get("qk_norm_token_scale") or "none", "token_scale"),
        row("Output", ("per-head RMSNorm" + (", max-abs prescale" if model.get("attention_head_rms_prescale") == "max_abs" else ""))
            if output == "head_rms_norm" else str(output or "none")),
        row("Kernel", BACKENDS.get(model.get("attention_backend"), str(model.get("attention_backend")))),
    ]
    tokens = optim["total_steps"] * data["batch_size"] * (data["sequence_length"] - 1)
    return [
        {"title": "Run", "rows": [
            row("Run", cell["run_id"]),
            row("Best PPL", f"{selected['validation_perplexity']:.4f} at update {selected['step']:,}, "
                            f"{cell['change']} vs exp at the same rate"),
            row("Terminal PPL", f"{terminal:.4f} at update {completion['final_step']:,}"),
            row("Trained on", ", ".join([CLUSTERS.get(cluster, str(cluster)), *gpus]))]},
        {"title": "Attention", "rows": attention},
        {"title": "Optimizer", "rows": [
            row("Learning rate", f"{scientific(optim['learning_rate'])} ({scale}), {optim['warmup_steps']} warmup updates, "
                                 f"cosine to {scientific(optim['min_learning_rate'])}", "learning_rate"),
            row("Weight decay", f"{optim['weight_decay']:g}")]},
        {"title": "Model and data", "rows": [
            row("Layers × width", f"{model['num_layers']} × {model['hidden_size']}"),
            row("Heads", f"{model['num_heads']}"),
            row("Budget", f"{optim['total_steps']:,} updates, {tokens / 1e9:.2f}B tokens"),
            row("Seed", str((config.get("train") or {}).get("seed")))]},
    ]


def plain(formula: str) -> str:
    """A formula's text for a tooltip: superscripts as ^, no markup."""
    return re.sub(r"<[^>]+>", "", formula.replace("<sup>", "^").replace("</sup>", "")
                  .replace("<sub>", "_").replace("</sub>", ""))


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


def prefactor_grid() -> dict:
    """Every input and prefactor run by kernel, core, degree, input and prefactor, for the Inputs and prefactors
    page's grid; each value against exp's."""
    def entry(kernel: str, core: str | None, degree: int | None, input_: str, prefactor: str | None,
              run_id: str) -> dict:
        value, double = best(run_id), run_id in DOUBLE_RATE
        reference = best(EXP_DOUBLE if double else EXP)
        formula = weight(input_, prefactor, core)
        if kernel == "taylor":
            formula = formula.replace(f"{P}(", f"<var>T</var><sub>{degree}</sub>(")
        return {"kernel": kernel, "core": core, "degree": degree, "input": input_, "prefactor": prefactor or "none",
                "run_id": run_id, "text": f"{value:.4f}", "change": change(value, reference),
                "percent": round((value / reference - 1) * 100, 4), "weight": plain(formula), "formula": formula,
                **({"rate": 2} if double else {})}
    polynomial = (("query", QUERY_KERNELS, (2, 4, 8, 12, 16)), ("static", STATIC_KERNELS, (4, 8, 12)),
                  ("taylor", TAYLOR_KERNELS, (4, 8, 12)))
    cells = [entry(kernel, core, degree, input_, prefactor, run_id)
             for kernel, kernels, degrees in polynomial
             for input_, prefactor, core, runs in kernels for degree, run_id in zip(degrees, runs) if run_id]
    cells += [entry("exp", None, None, input_, prefactor, run_id)
              for input_, prefactor, run_id in (("s", None, EXP), *EXP_KERNELS)]
    recipe = yaml.safe_load(RECIPE.read_text())
    for cell in cells:
        cell["sweeps"] = run_sweeps(cell, cells)
        cell["settings"] = run_settings(cell, {table["key"] for table in cell["sweeps"]}, recipe)
    option = lambda key, label: {"key": key, "label": label}
    return {"kernels": [option("query", "Query"), option("static", "Static"), option("taylor", "Taylor"),
                        option("exp", "Exp")],
            "cores": [option("p", f"Polynomial {P}"), option("h", f"SoS {H}")],
            "degrees": [2, 4, 8, 12, 16],
            "inputs": [option(key, label) for key, label in INPUTS.items()],
            "prefactors": [option("none", "None"), *(option(key, label) for key, label in PREFACTOR_NAMES.items())],
            "exp": f"{best(EXP):.4f}", "exp_double": f"{best(EXP_DOUBLE):.4f}", "cells": cells}


def main() -> None:
    data = {"activations": [forms(), pure_sigmoid(), input_norm()], "dense": dense(),
            "prefactor_grid": prefactor_grid()}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    figures = Path(__file__).resolve().parents[1] / "figures" / "activations"
    figures.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SATURATION, figures / "saturation-layer8-head1.png")
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
