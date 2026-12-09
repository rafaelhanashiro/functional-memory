"""Write diagnostics.json from the run records and the Input dependence result table, and copy the figures the
Diagnostics pages show from the result collections that generate them into figures/. The Learned polynomials page
has its own generator, learned_polynomials.py.

    python3 site/data/diagnostics.py

Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
import yaml

from cells import bold_lowest, number, text
from polynomial import RESULTS, ROOT, RUNS, best, rows as read_rows

# (fit, batch size, start checkpoint, run)
FITS = (
    ("Free", 256, "Taylor", "rda6029c3286f"),
    ("Query-key", 256, "Query-key", "r043b150cde03"),
    ("Query-only", 256, "Query-only", "rc95f2055e96d"),
    ("Query-only", 1024, "Query-only", "r84e37a39e2a0"),
    ("Static", 256, "Static", "rceea84f19f6b"),
)
DENSE, QUERY_KEY = "rec777591a61b", "r594b3706ecd7"  # generators regressed onto free coefficients
# (fit, run): the same three fits on one frozen backbone, the fixed Taylor model, from Taylor's coefficients.
SHARED_BACKBONE = (
    ("Free per-token table", "rda6029c3286f"),
    ("Query generator", "r1eef696f4e4a"),
    ("Static table", "rc4a01e9b78d7"),
)
# Continued pretraining: (attention, Taylor start, exp start, same-model start); None: not run,
# "" for models without a 1× checkpoint of their own.
CONTINUATIONS = (
    ("Static", "r2e081e09c19a", "r7e6a68545d4f", "r1522cd56901a"),
    ("Query + W decay", "rae91f24b06b4", "r673e14eab803", "rdfc42659424f"),
    ("Fixed Taylor", "r82203a85ef8e", "rddcbe6dfb1eb", "r82203a85ef8e"),
    ("Query temperature + W decay", "re563830cf150", None, ""),
    ("FoX, without W decay", "rd5ea49c1fde6", None, ""),
    ("FoX NoPE, with W decay", "r554ce7da6a8a", None, ""),
)
# Figures the pages show, copied byte for byte from the result collections that generate them:
# {folder in figures/: ((source, name), ...)}.
EXTRAPOLATION = RESULTS / "diagnostics/length_extrapolation/extrapolation_ablation"
LEARNING = RESULTS / "diagnostics/learning_dynamics"
RANDOM_TEACHER = ROOT / "results/bottom_up/random_teacher"
CONTINUOUS_ICL_LDS_2D = ROOT / "results/bottom_up/continuous_icl_lds_2d"
LDS_T512 = ROOT / "results/bottom_up/lds_t512"
MIXED_POLY_DS_T512 = ROOT / "results/bottom_up/mixed_poly_ds_t512"
BOTTOM_UP_RUNS = ROOT / "experiments/bottom_up/runs"
FIGURES = {
    "length-extrapolation": tuple((EXTRAPOLATION / name, name) for name in (
        "long_documents_16k.png", "long_documents_16k_zoom.png", "long_documents_16k_ablations.png",
        "position_weights_long_documents.png")),
    "learning-dynamics": (
        (LEARNING / "static_coefficient_dynamics/static_coefficient_dynamics.png", "static-coefficient-dynamics.png"),
        (LEARNING / "query_residual_dynamics/residual_dynamics.png", "query-residual-dynamics.png"),
        (RESULTS.parent / "staging/polynomial_gradient_dynamics/static_quiet_update.png", "sign-flips-predictions.png"),
        (LEARNING / "query_parameter_dynamics/head_parameters_combined.png", "query.png"),
        (LEARNING / "sos_training_dynamics/head_parameters_combined.png", "sos.png"),
        (RESULTS / "pretraining/parametrizations/prefactors/softplus_sos/head_parameters_combined.png", "sos-softplus-prefactor.png"),
    ),
    "fixed-poly-teachers": (
        (RANDOM_TEACHER / "narrow_l2_fixed_poly_teacher_kl.png", "learning-curves.png"),
    ),
    "dynamical-systems": (
        (LDS_T512 / "lds_t512.png", "lds.png"),
        (LDS_T512 / "lds_horizon_scaling.png", "lds-horizon.png"),
        (MIXED_POLY_DS_T512 / "mixed_poly_ds_t512.png", "mixed-poly-ds.png"),
        (MIXED_POLY_DS_T512 / "mixed_poly_ds_horizon_scaling.png", "mixed-poly-ds-horizon.png"),
    ),
    "in-context-regression": (
        (CONTINUOUS_ICL_LDS_2D / "icl_linear.png", "linear.png"),
        (CONTINUOUS_ICL_LDS_2D / "icl_quadratic.png", "quadratic.png"),
        (CONTINUOUS_ICL_LDS_2D / "icl_rbf.png", "rbf.png"),
        (CONTINUOUS_ICL_LDS_2D / "icl_mixed.png", "mixed.png"),
    ),
}


# exp_query_fork: the trained exp run (twice the recipe's rate) forked at its last update, (branch, run).
FORKS = (("Exp → exp", "rda011906861b"), ("Exp → query, <var>m</var> = 8", "r68f1cbfed2ef"))


def record(run_id: str, name: str) -> dict:
    return json.loads((RUNS / run_id / name).read_text())


def overfitting() -> list[dict]:
    rows = []
    for fit, batch, start, run_id in FITS:
        completion = record(run_id, "completion.json")
        rows.append([text(f"{fit} (<var>B</var> = {batch:,})"), text(start),
                     number(math.exp(completion["initial_nll"]), 3, run_id),
                     number(math.exp(completion["best_nll"]), 3, run_id)])
    bold_lowest([row[3] for row in rows])

    query_key = record(QUERY_KEY, "completion.json")
    dense_mse = record(DENSE, "completion.json")
    dense = next(entry for line in (RUNS / DENSE / "metrics.jsonl").read_text().splitlines()
                 if (entry := json.loads(line)).get("event") == "evaluation"
                 and entry["step"] == dense_mse["best_regression_step"])

    def mse(run_id: str, selected: float) -> dict:
        return text(f"{record(run_id, 'initial_metrics.json')['regression']['factorial_mse']:.3f} → {selected:.3f}")

    regression = [
        [text("Taylor (no fitting)"), text("—"), number(query_key["baseline"]["fit"]["perplexity"], 3),
         number(query_key["baseline"]["heldout"]["perplexity"], 3)],
        [text("Free (teacher)"), text("—"), number(math.exp(record(FITS[0][3], "completion.json")["best_nll"]), 3),
         text("—")],
        [text("Dense (<var>K</var> = 9)"), mse(DENSE, dense_mse["best_regression_mse"]),
         number(dense["fit"]["perplexity"], 3, DENSE), number(dense["validation"]["perplexity"], 3, DENSE)],
        [text("Query-key"), mse(QUERY_KEY, query_key["best_regression_mse"]),
         number(query_key["selected_fit"]["perplexity"], 3, QUERY_KEY),
         number(query_key["selected_heldout"]["perplexity"], 3, QUERY_KEY)],
    ]
    shared = []
    for fit, run_id in SHARED_BACKBONE:
        completion = record(run_id, "completion.json")
        count = record(run_id, "metadata.json")["oracle_runtime"]["trainable_parameter_count"]
        shared.append([text(fit), text(f"{count:,}"), number(math.exp(completion["initial_nll"]), 3, run_id),
                       number(math.exp(completion["best_nll"]), 3, run_id)])
    bold_lowest([row[3] for row in shared])
    return [
        {"key": "fits",
         "tables": [{"head": ["Fit", "Start checkpoint", "Start PPL", "Best fitted PPL"], "rows": rows}]},
        {"key": "shared_backbone", "title": "Shared Taylor backbone",
         "tables": [{"head": ["Fit", "Trainable parameters", "Start PPL", "Best fitted PPL"], "rows": shared}]},
        {"key": "regression", "title": "Regression",
         "tables": [{"head": ["Model", "MSE", "Fitted-batch PPL", "Held-out PPL"], "rows": regression}]},
    ]


def continued_pretraining() -> list[dict]:
    def cell(run_id: str | None) -> dict:
        if run_id is None:
            return text("Not run", muted=True)
        return number(best(run_id), 4, run_id) if run_id else text("—")

    return [{
        "key": "cpt",
        "title": "2k additional steps",
        "tables": [{"head": ["Attention during CPT", "Taylor start", "Exp start", "Same-model start"],
                    "rows": [[text(label), *(cell(run_id) for run_id in runs)] for label, *runs in CONTINUATIONS]}],
    }, forks()]


def first_validation(run_id: str) -> float:
    """A run's validation perplexity before its first update."""
    for line in (RUNS / run_id / "metrics.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry.get("step") == 0 and "validation_perplexity" in entry:
            return entry["validation_perplexity"]
    raise ValueError(f"{run_id} has no update-0 validation")


def forks() -> dict:
    """The query branch's best shows its change from the exp branch's."""
    rows = [[text(label), number(first_validation(run_id), 4, run_id), number(best(run_id), 4, run_id)]
            for label, run_id in FORKS]
    exp, query = rows[0][2]["value"], rows[1][2]["value"]
    rows[1][2]["text"] += f' <span class="change">({"+" if query >= exp else "−"}{abs(query / exp - 1):.2%})</span>'
    return {"key": "forks", "title": "Forks of a trained exp model",
            "tables": [{"head": ["Branch", "Update 0", "Best, update 7,570"], "compact": True, "rows": rows,
                        "caption": "Both branches fork the trained exp run (<var>d</var><sub>K</sub> = 64, twice the "
                                   "recipe's rate) at its last update and train 7,570 more updates on the same fresh "
                                   "batches, with a fresh AdamW and the parent's schedule. The query branch keeps "
                                   "every shared parameter and starts at Taylor, "
                                   "<var>T</var><sub>8</sub>(<var>s</var>). Update 0: before the first update; % vs "
                                   "the exp branch."}]}


def input_dependence() -> list[dict]:
    rows = []
    summary = RESULTS / "diagnostics/input_dependence/matched_calibration_mean/summary.csv"
    for row in read_rows(summary):
        # Paired bounds are in nats per token. Convert them to relative PPL change.
        low = math.expm1(float(row["nll_ci_low"]))
        high = math.expm1(float(row["nll_ci_high"]))
        rows.append([text(row["model"]), text(row["intervention"]),
                     number(float(row["native_ppl"]), 3, row["run_id"]),
                     number(float(row["modified_ppl"]), 3, row["run_id"]),
                     text(f'{float(row["change_percent"]):+.2f}%'),
                     text(f'{low:+.2%} to {high:+.2%}')])
    return [{"key": "calibration-means",
             "tables": [{"head": ["Model", "Replacement", "Native PPL", "Modified PPL", "PPL change", "Paired 95% CI"],
                         "rows": rows,
                         "caption": "Each model uses its validation-best checkpoint at step 7,500 and a degree-8 "
                                    "polynomial core. Intervals show uncertainty in the relative PPL change across "
                                    "the 4,800 paired sequences at each fixed checkpoint."}]}]


def learning_dynamics() -> list[dict]:
    diagnostic = "r2b0b5f27937c"
    models = record(diagnostic, "metadata.json")["models"]
    completion = record(diagnostic, "completion.json")
    rows = []
    ppl = {}
    for role, label in (("prefix", "Shared checkpoint"), ("trainable", "Train all parameters"),
                        ("frozen", "Freeze coefficients")):
        model = models[role]
        ppl[role] = number(math.exp(model["validation_nll"]), 3, model["parent_run_id"])
        output_change = completion["summaries"][role]["overall"]["mean_post_rms_relative_change"]
        rows.append([text(label), text(f'{model["checkpoint_step"]:,}'), ppl[role], text(f"{output_change:.2%}")])
    bold_lowest([ppl["trainable"], ppl["frozen"]])
    difference = ppl["frozen"]["value"] - ppl["trainable"]["value"]
    ppl["frozen"]["text"] += f' <span class="change">({difference:+.3f} vs train all)</span>'
    return [{"key": "freeze-or-continue", "tables": [{
        "compact": True, "head": ["Checkpoint", "Step", "Validation PPL", "Mean head output change"],
        "rows": rows, "caption": f'Mean relative change in head output over {completion["evaluation_sequences"]} '
                                 'validation sequences.',
    }]}]


def fixed_poly_teachers() -> list[dict]:
    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    def fmt_coeffs(values: list[float]) -> str:
        scale = max(abs(v) for v in values) or 1.0
        parts = [f"{(0.0 if abs(v / scale) < 0.005 else v / scale):.2f}" for v in values]
        return "[" + ", ".join(parts) + "]"

    setups = (
        ("Fixed linear <var>p</var>(<var>s</var>) = <var>s</var>", "narrow_l2_linear", "poly"),
        ("Fixed concave <var>p</var>(<var>s</var>) = 1 + <var>s</var> − <var>s</var><sup>2</sup>", "narrow_l2_concave", "poly"),
        ("Exponential control <var>e</var><sup><var>s</var></sup>", "narrow_l2_linear", "exp"),
    )
    summary_rows = []
    for label, sel_name, teacher_family in setups:
        paired = [r for r in read_rows(RANDOM_TEACHER / f"{sel_name}_paired_terminal.csv")
                  if r["teacher"] == teacher_family]
        unif = mean([float(r["uniform_kl"]) for r in paired])
        poly_kl = mean([float(r["poly_terminal_kl"]) for r in paired])
        exp_kl = mean([float(r["exp_terminal_kl"]) for r in paired])
        poly_gap = 1.0 - poly_kl / unif
        exp_gap = 1.0 - exp_kl / unif
        wins = sum(float(r["poly_terminal_kl"]) < float(r["exp_terminal_kl"]) for r in paired)
        poly_cell = number(poly_kl, 4)
        exp_cell = number(exp_kl, 4)
        bold_lowest([poly_cell, exp_cell])
        if teacher_family == "poly":
            rel = (poly_kl - exp_kl) / exp_kl * 100.0
            poly_cell["text"] += f' <span class="change">({rel:+.1f}% vs exp)</span>'
        summary_rows.append([
            text(label),
            number(unif, 4),
            poly_cell,
            exp_cell,
            text(f"{poly_gap:.1%} / {exp_gap:.1%}"),
            text(f"{wins} / {len(paired)}"),
        ])

    coeff_rows = []
    for group_index, (label, sel_name, teacher_family) in enumerate(setups):
        selection = yaml.safe_load((RANDOM_TEACHER / f"{sel_name}.yaml").read_text())
        entries = [e for e in selection["runs"] if e["teacher"] == teacher_family and e["student"] == "poly"]
        for index, entry in enumerate(entries):
            run_id = entry["run_id"]
            last = json.loads((BOTTOM_UP_RUNS / run_id / "metrics.jsonl").read_text().splitlines()[-1])
            eff = last["attention_diagnostics"]["coefficients"]["effective"]
            kl = json.loads((BOTTOM_UP_RUNS / run_id / "teacher_kl.json").read_text())["evaluations"]["8192"]["kl_nats"]
            cells = [
                text(str(entry["teacher_seed"])),
                text(f"<code>{fmt_coeffs(eff[0][0])}</code>"),
                text(f"<code>{fmt_coeffs(eff[1][0])}</code>"),
                number(kl, 4, run_id),
            ]
            if index == 0:
                cells.insert(0, {**text(label), "rowspan": len(entries), "label": True})
            coeff_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)

    return [
        {"key": "terminal-kl", "title": "Held-out KL at 16.78M tokens",
         "tables": [{"head": ["Teacher", "Uniform KL", "Poly student", "Exp student", "Gap closed (poly / exp)", "Poly wins"],
                     "rows": summary_rows,
                     "caption": "Mean held-out KL in nats per token across seeds 11, 23 and 37 at update 8,192 "
                                "(lower is better). Gap closed is 1 − KL / KL(teacher ‖ uniform)."}]},
        {"key": "learned-coefficients", "title": "Learned polynomial coefficients",
         "tables": [{"compact": True, "grouped": True,
                     "head": ["Teacher", "Seed", "Layer 0", "Layer 1", "Terminal KL"],
                     "rows": coeff_rows,
                     "caption": "Normalized coefficients c / max|c| for (c₀, c₁, c₂, c₃, c₄) at update 8,192. "
                                "All polynomial students start from Taylor [1.00, 1.00, 0.50, 0.17, 0.04]."}]},
    ]


def continuous_task_sections(task_name: str, slug: str) -> tuple[list[dict], list[dict]]:
    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    all_rows = [r for r in read_rows(CONTINUOUS_ICL_LDS_2D / "summary.csv") if r["task"] == task_name]
    mechs = (
        ("static", "Static poly (<var>m</var> = 4)"),
        ("query", "Query poly (<var>m</var> = 4)"),
        ("exp", "Exp (unnorm)"),
        ("softmax", "Softmax"),
    )
    widths = (64, 128, 256)
    heads_list = (1, 2, 4)

    def grid_table(metric_col: str, caption: str, title: str | None = None) -> dict:
        table_rows = []
        for group_index, d in enumerate(widths):
            cols_by_h: dict[int, list[dict]] = {h: [] for h in heads_list}
            entries = []
            for mech_key, mech_label in mechs:
                row_cells = []
                for h in heads_list:
                    matched = [
                        r for r in all_rows
                        if int(r["hidden_size"]) == d and int(r["num_heads"]) == h and r["mechanism"] == mech_key
                    ]
                    cell = number(mean([float(r[metric_col]) for r in matched]), 4)
                    cols_by_h[h].append(cell)
                    row_cells.append(cell)
                entries.append((mech_label, row_cells))
            for h in heads_list:
                bold_lowest(cols_by_h[h])
            for idx, (mech_label, row_cells) in enumerate(entries):
                cells = [text(mech_label), *row_cells]
                if idx == 0:
                    cells.insert(0, {**text(f"<var>d</var> = {d}"), "rowspan": len(mechs), "label": True})
                table_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)
        spec: dict = {
            "compact": True,
            "grouped": True,
            "head": ["Width", "Mechanism", "<var>H</var> = 1", "<var>H</var> = 2", "<var>H</var> = 4"],
            "rows": table_rows,
            "caption": caption,
        }
        if title:
            spec["title"] = title
        return spec

    id_sections = [
        {"key": f"{slug}-mse", "title": "Held-out ID late MSE (<var>d</var> × <var>H</var>)",
         "tables": [grid_table(
             "best_val_mse_late",
             "Mean best-validation ID late MSE across seeds 11 and 23 (lower is better; zero predictor = 1.000; "
             "fixed SwiGLU = 384, <var>d</var><sub>K</sub> = <var>d</var><sub>V</sub> = <var>d</var> / <var>H</var>). "
             "Lowest mechanism bolded in each (<var>d</var>, <var>H</var>) cell.",
         )]},
    ]

    ood_sections: list[dict] = []
    if task_name == "icl_mixed":
        ood_sections.append(
            {"key": f"{slug}-subtasks", "title": "Per-subtask ID late MSE (<var>d</var> × <var>H</var>)",
             "tables": [
                 grid_table("val_mse_late_linear", "Linear prompts inside the mixed test split.", title="Linear"),
                 grid_table("val_mse_late_quadratic", "Quadratic prompts inside the mixed test split.", title="Quadratic"),
                 grid_table("val_mse_late_rbf", "Spherical-RBF prompts inside the mixed test split.", title="RBF"),
             ]},
        )
    ood_sections.append(
        {"key": f"{slug}-ood", "title": "OOD length (<var>T</var> = 128)",
         "tables": [
             grid_table(
                 "ood_length_mse_late",
                 "Held-out late MSE at 2× length (<var>T</var> = 128), evaluated at the ID validation-best checkpoint.",
             ),
         ]},
    )
    return id_sections, ood_sections


def lds_t512_sections(
    summary_dir: Path,
    *,
    slug: str,
    switching: bool = False,
) -> tuple[list[dict], list[dict], list[dict]]:
    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    all_rows = read_rows(summary_dir / "summary.csv")
    t512_rows = [r for r in all_rows if int(r["sequence_length"]) == 512]
    mechs = (
        ("static", "Static poly (<var>m</var> = 4)"),
        ("query", "Query poly (<var>m</var> = 4)"),
        ("exp", "Exp (unnorm)"),
        ("softmax", "Softmax"),
    )
    widths = (64, 128, 256)
    heads_list = (1, 2, 4)

    def grid_table(metric_col: str, caption: str, *, title: str | None = None,
                   digits: int = 4, pct: bool = False, higher_best: bool = False) -> dict:
        table_rows = []
        for group_index, d in enumerate(widths):
            cols_by_h: dict[int, list[dict]] = {h: [] for h in heads_list}
            entries = []
            for mech_key, mech_label in mechs:
                row_cells = []
                for h in heads_list:
                    matched = [
                        r for r in t512_rows
                        if int(r["hidden_size"]) == d and int(r["num_heads"]) == h and r["mechanism"] == mech_key
                    ]
                    val = mean([float(r[metric_col]) for r in matched])
                    if pct:
                        cell = {"value": val, "text": f"{val * 100:.2f}%"}
                    else:
                        cell = number(val, digits)
                    cols_by_h[h].append(cell)
                    row_cells.append(cell)
                entries.append((mech_label, row_cells))
            for h in heads_list:
                cells_h = cols_by_h[h]
                if higher_best:
                    best_val = max(c["value"] for c in cells_h)
                    for c in cells_h:
                        if round(c["value"], digits) == round(best_val, digits):
                            c["best"] = True
                else:
                    best_val = min(c["value"] for c in cells_h)
                    for c in cells_h:
                        if (round(c["value"] * 100, 2) == round(best_val * 100, 2) if pct
                                else round(c["value"], digits) == round(best_val, digits)):
                            c["best"] = True
            for idx, (mech_label, row_cells) in enumerate(entries):
                cells = [text(mech_label), *row_cells]
                if idx == 0:
                    cells.insert(0, {**text(f"<var>d</var> = {d}"), "rowspan": len(mechs), "label": True})
                table_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)
        spec: dict = {
            "compact": True,
            "grouped": True,
            "head": ["Width", "Mechanism", "<var>H</var> = 1", "<var>H</var> = 2", "<var>H</var> = 4"],
            "rows": table_rows,
            "caption": caption,
        }
        if title:
            spec["title"] = title
        return spec

    id_sections = [
        {"key": f"{slug}-mse", "title": "Held-out late MSE at <var>T</var> = 512 (<var>d</var> × <var>H</var>)",
         "tables": [grid_table(
             "best_val_mse_late",
             "Mean best-validation late MSE over the last 256 steps across seeds 11 and 23 (noise floor ≈ 0.0444; "
             "fixed SwiGLU = 384, <var>d</var><sub>K</sub> = <var>d</var><sub>V</sub> = <var>d</var> / <var>H</var>).",
         )]},
    ]

    if switching:
        r2_caption = (
            "Per-regime linearity <var>R</var><sup>2</sup> of separate unregularized OLS fits "
            "<var>Â</var><sub>+</sub>, <var>Â</var><sub>−</sub> (no intercept) on up to the last 32 late predicted "
            "pairs (<var>x</var><sub><var>t</var></sub>, <var>x̂</var><sub><var>t</var>+1</sub>) in each half-space "
            "(<var>u</var><sup>⊤</sup><var>x</var><sub><var>t</var></sub> ≥ 0 vs. &lt; 0), averaged across 256 "
            "held-out sequences (2-seed mean; higher is better)."
        )
        frob_title = "Relative Frobenius error vs. rQ±"
        frob_caption = (
            "Per-regime relative Frobenius error ‖<var>Â</var><sub>±</sub> − <var>rQ</var><sub>±</sub>‖<sub>F</sub> / "
            "‖<var>rQ</var><sub>±</sub>‖<sub>F</sub> from the same half-space OLS fits (2-seed mean; lower is better)."
        )
        horizon_caption = (
            "Excess late MSE above the true noiseless switching dynamics "
            "<var>rQ</var><sub>±</sub><var>x</var><sub><var>t</var></sub> (last <var>T</var>/2 steps, 256 held-out "
            "sequences, 2-seed mean)."
        )
    else:
        r2_caption = (
            "Linearity <var>R</var><sup>2</sup> of an unregularized OLS fit <var>Â</var> (no intercept) on the "
            "last 32 predicted pairs (<var>x</var><sub><var>t</var></sub>, <var>x̂</var><sub><var>t</var>+1</sub>) "
            "across 256 held-out sequences (2-seed mean; higher is better)."
        )
        frob_title = "Relative Frobenius error vs. rQ"
        frob_caption = (
            "Relative Frobenius error ‖<var>Â</var> − <var>A</var>‖<sub>F</sub> / ‖<var>A</var>‖<sub>F</sub> "
            "against the true dynamics <var>A</var> = <var>rQ</var> from the same OLS fit (2-seed mean; lower is better)."
        )
        horizon_caption = (
            "Excess late MSE above the true noiseless dynamics <var>rQx</var><sub><var>t</var></sub> "
            "(last <var>T</var>/2 steps, 256 held-out sequences, 2-seed mean; approaches 0 as <var>T</var> grows)."
        )

    operator_sections = [
        {"key": f"{slug}-operator", "title": "Operator recovery at <var>T</var> = 512 (<var>d</var> × <var>H</var>)",
         "tables": [
             grid_table(
                 "linearity_r2",
                 r2_caption,
                 title="Linearity R²",
                 digits=4,
                 higher_best=True,
             ),
             grid_table(
                 "rel_frob_error",
                 frob_caption,
                 title=frob_title,
                 pct=True,
             ),
         ]},
    ]

    # Collapsible horizon-scaling table: Excess MSE across T in {64, 256, 512}
    horizon_rows = []
    horizons = (64, 256, 512)
    shapes = ((64, 1, "<var>d</var> = 64, <var>H</var> = 1"), (256, 4, "<var>d</var> = 256, <var>H</var> = 4"))
    for group_index, (d, h, shape_label) in enumerate(shapes):
        cols_by_t: dict[int, list[dict]] = {t: [] for t in horizons}
        entries = []
        for mech_key, mech_label in mechs:
            row_cells = []
            for t in horizons:
                matched = [
                    r for r in all_rows
                    if int(r["sequence_length"]) == t and int(r["hidden_size"]) == d
                    and int(r["num_heads"]) == h and r["mechanism"] == mech_key
                ]
                cell = number(mean([float(r["excess_mse_late"]) for r in matched]), 4)
                cols_by_t[t].append(cell)
                row_cells.append(cell)
            entries.append((mech_label, row_cells))
        for t in horizons:
            best_val = min(c["value"] for c in cols_by_t[t])
            for c in cols_by_t[t]:
                if round(c["value"], 4) == round(best_val, 4):
                    c["best"] = True
        for idx, (mech_label, row_cells) in enumerate(entries):
            cells = [text(mech_label), *row_cells]
            if idx == 0:
                cells.insert(0, {**text(shape_label), "rowspan": len(mechs), "label": True})
            horizon_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)

    horizon_sections = [
        {"key": f"{slug}-horizon-mse",
         "tables": [{"compact": True, "grouped": True,
                     "head": ["Shape", "Mechanism", "<var>T</var> = 64", "<var>T</var> = 256", "<var>T</var> = 512"],
                     "rows": horizon_rows,
                     "caption": horizon_caption}]},
    ]
    return id_sections, operator_sections, horizon_sections


def mixed_poly_ds_t512_sections(result_dir: Path, *, slug: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Build T=512 (d x H) MSE, per-degree breakdown (deg 1/2/3), and horizon-scaling tables for mixed_poly_ds."""
    all_rows = read_rows(result_dir / "summary.csv")
    rows_512 = [r for r in all_rows if int(r["sequence_length"]) == 512]
    mechs = (
        ("static", "Static poly (<var>m</var> = 4)"),
        ("query", "Query poly (<var>m</var> = 4)"),
        ("exp", "Exp (unnorm)"),
        ("softmax", "Softmax"),
    )
    widths = (64, 128, 256)
    heads = (1, 2, 4)

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs)

    def grid_table(metric: str, caption: str, *, title: str | None = None, digits: int = 4) -> dict:
        table_rows = []
        for group_index, d in enumerate(widths):
            cols_by_h: dict[int, list[dict]] = {h: [] for h in heads}
            entries = []
            for mech_key, mech_label in mechs:
                row_cells = []
                for h in heads:
                    matched = [
                        r for r in rows_512
                        if int(r["hidden_size"]) == d and int(r["num_heads"]) == h and r["mechanism"] == mech_key
                    ]
                    cell = number(mean([float(r[metric]) for r in matched]), digits)
                    cols_by_h[h].append(cell)
                    row_cells.append(cell)
                entries.append((mech_label, row_cells))
            for h in heads:
                best_val = min(c["value"] for c in cols_by_h[h])
                for c in cols_by_h[h]:
                    if round(c["value"], digits) == round(best_val, digits):
                        c["best"] = True
            for idx, (mech_label, row_cells) in enumerate(entries):
                cells = [text(mech_label), *row_cells]
                if idx == 0:
                    cells.insert(0, {**text(f"<var>d</var> = {d}"), "rowspan": len(mechs), "label": True})
                table_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)
        spec: dict = {
            "compact": True,
            "grouped": True,
            "head": ["Width", "Mechanism", "<var>H</var> = 1", "<var>H</var> = 2", "<var>H</var> = 4"],
            "rows": table_rows,
            "caption": caption,
        }
        if title:
            spec["title"] = title
        return spec

    id_sections = [
        {"key": f"{slug}-mse", "title": "Held-out late MSE at <var>T</var> = 512 (<var>d</var> × <var>H</var>)",
         "tables": [grid_table(
             "best_val_mse_late",
             "Mean best-validation late MSE over the last 256 steps across seeds 11 and 23 (noise floor ≈ 0.0444; "
             "fixed SwiGLU = 384, <var>d</var><sub>K</sub> = <var>d</var><sub>V</sub> = <var>d</var> / <var>H</var>).",
         )]},
    ]

    degree_sections = [
        {"key": f"{slug}-degrees", "title": "Per-degree late MSE at <var>T</var> = 512 (<var>d</var> × <var>H</var>)",
         "tables": [
             grid_table(
                 "best_val_mse_late_deg1",
                 "Held-out late MSE on degree-1 sequences (<var>U</var><sub>1</sub>(<var>z</var>) = 2<var>z</var>; "
                 "2-seed mean, noise floor ≈ 0.0444).",
                 title="Degree 1 (U₁)",
             ),
             grid_table(
                 "best_val_mse_late_deg2",
                 "Held-out late MSE on degree-2 sequences (<var>U</var><sub>2</sub>(<var>z</var>) = 4<var>z</var><sup>2</sup> − 1; "
                 "2-seed mean, noise floor ≈ 0.0444).",
                 title="Degree 2 (U₂)",
             ),
             grid_table(
                 "best_val_mse_late_deg3",
                 "Held-out late MSE on degree-3 sequences (<var>U</var><sub>3</sub>(<var>z</var>) = 8<var>z</var><sup>3</sup> − 4<var>z</var>; "
                 "2-seed mean, noise floor ≈ 0.0444).",
                 title="Degree 3 (U₃)",
             ),
         ]},
    ]

    horizon_rows = []
    horizons = (64, 256, 512)
    shapes = ((64, 1, "<var>d</var> = 64, <var>H</var> = 1"), (256, 4, "<var>d</var> = 256, <var>H</var> = 4"))
    for group_index, (d, h, shape_label) in enumerate(shapes):
        cols_by_t: dict[int, list[dict]] = {t: [] for t in horizons}
        entries = []
        for mech_key, mech_label in mechs:
            row_cells = []
            for t in horizons:
                matched = [
                    r for r in all_rows
                    if int(r["sequence_length"]) == t and int(r["hidden_size"]) == d
                    and int(r["num_heads"]) == h and r["mechanism"] == mech_key
                ]
                cell = number(mean([float(r["excess_mse_late"]) for r in matched]), 4)
                cols_by_t[t].append(cell)
                row_cells.append(cell)
            entries.append((mech_label, row_cells))
        for t in horizons:
            best_val = min(c["value"] for c in cols_by_t[t])
            for c in cols_by_t[t]:
                if round(c["value"], 4) == round(best_val, 4):
                    c["best"] = True
        for idx, (mech_label, row_cells) in enumerate(entries):
            cells = [text(mech_label), *row_cells]
            if idx == 0:
                cells.insert(0, {**text(shape_label), "rowspan": len(mechs), "label": True})
            horizon_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)

    horizon_sections = [
        {"key": f"{slug}-horizon-mse",
         "tables": [{"compact": True, "grouped": True,
                     "head": ["Shape", "Mechanism", "<var>T</var> = 64", "<var>T</var> = 256", "<var>T</var> = 512"],
                     "rows": horizon_rows,
                     "caption": "Excess late MSE above the true noiseless dynamics "
                                "<var>rU</var><sub><var>k</var></sub>(<var>W</var><var>x̂</var><sub><var>t</var></sub>) "
                                "(last <var>T</var>/2 steps, 256 held-out sequences, 2-seed mean; approaches 0 as <var>T</var> grows)."}]},
    ]
    return id_sections, degree_sections, horizon_sections


def copy_figures() -> None:
    for page, figures in FIGURES.items():
        target = Path(__file__).resolve().parents[1] / "figures" / page
        target.mkdir(parents=True, exist_ok=True)
        for source, name in figures:
            shutil.copyfile(source, target / name)


def main() -> None:
    continuous: dict[str, list[dict]] = {}
    lds_id, lds_op, lds_hor = lds_t512_sections(LDS_T512, slug="lds", switching=False)
    continuous["continuous_lds_id"] = lds_id
    continuous["continuous_lds_operator"] = lds_op
    continuous["continuous_lds_horizon"] = lds_hor
    mp_id, mp_deg, mp_hor = mixed_poly_ds_t512_sections(MIXED_POLY_DS_T512, slug="mixed-poly-ds")
    continuous["continuous_mixed_poly_ds_id"] = mp_id
    continuous["continuous_mixed_poly_ds_degrees"] = mp_deg
    continuous["continuous_mixed_poly_ds_horizon"] = mp_hor
    for task_name, key_base, slug in (
        ("icl_linear", "continuous_icl_linear", "linear"),
        ("icl_quadratic", "continuous_icl_quadratic", "quadratic"),
        ("icl_rbf", "continuous_icl_rbf", "rbf"),
        ("icl_mixed", "continuous_icl_mixed", "mixed"),
    ):
        id_sec, ood_sec = continuous_task_sections(task_name, slug)
        continuous[f"{key_base}_id"] = id_sec
        continuous[f"{key_base}_ood"] = ood_sec

    data = {"overfitting": overfitting(), "continued_pretraining": continued_pretraining(),
            "input_dependence": input_dependence(), "learning_dynamics": learning_dynamics(),
            "fixed_poly_teachers": fixed_poly_teachers(),
            **continuous}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    copy_figures()
    print(f"wrote {output.relative_to(ROOT)} and copied the figures")


if __name__ == "__main__":
    main()
