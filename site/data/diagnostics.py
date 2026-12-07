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
CONTINUOUS_ICL_LDS = ROOT / "results/bottom_up/continuous_icl_lds"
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
        (CONTINUOUS_ICL_LDS / "lds.png", "lds.png"),
        (CONTINUOUS_ICL_LDS / "switching_lds.png", "switching-lds.png"),
    ),
    "in-context-regression": (
        (CONTINUOUS_ICL_LDS / "icl_linear.png", "linear.png"),
        (CONTINUOUS_ICL_LDS / "icl_quadratic.png", "quadratic.png"),
        (CONTINUOUS_ICL_LDS / "icl_rbf.png", "rbf.png"),
        (CONTINUOUS_ICL_LDS / "icl_mixed.png", "mixed.png"),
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
    return [
        {"key": "fits",
         "tables": [{"head": ["Fit", "Start checkpoint", "Start PPL", "Best fitted PPL"], "rows": rows}]},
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


def continuous_task_sections(task_name: str, slug: str) -> list[dict]:
    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    def fmt_coeffs(values: list[float]) -> str:
        scale = max(abs(v) for v in values) or 1.0
        parts = [f"{(0.0 if abs(v / scale) < 0.005 else v / scale):+.2f}" for v in values]
        return "[" + ", ".join(parts) + "]"

    all_rows = [r for r in read_rows(CONTINUOUS_ICL_LDS / "summary.csv") if r["task"] == task_name]
    mechs = (
        ("static", "Static poly (<var>m</var> = 4)"),
        ("query", "Query poly (<var>m</var> = 4)"),
        ("exp", "Exp (unnorm)"),
        ("softmax", "Softmax"),
    )
    main_rows = []
    sub_rows = []
    for group_index, heads in enumerate((1, 2, 4)):
        h_label = f"<var>H</var> = {heads} (<var>d</var> = {64 * heads})"
        id_cells, ood_len_cells, ood_scl_cells = [], [], []
        group_entries = []
        for mech_key, mech_label in mechs:
            matched = [r for r in all_rows if int(r["num_heads"]) == heads and r["mechanism"] == mech_key]
            id_c = number(mean([float(r["best_val_mse_late"]) for r in matched]), 4)
            len_c = number(mean([float(r["ood_length_mse_late"]) for r in matched]), 4)
            scl_c = number(mean([float(r["ood_scale_norm_mse_late"]) for r in matched]), 4)
            id_cells.append(id_c)
            ood_len_cells.append(len_c)
            ood_scl_cells.append(scl_c)
            group_entries.append((mech_label, id_c, len_c, scl_c))
        bold_lowest(id_cells)
        bold_lowest(ood_len_cells)
        bold_lowest(ood_scl_cells)
        for idx, (mech_label, id_c, len_c, scl_c) in enumerate(group_entries):
            cells = [text(mech_label), id_c, len_c, scl_c]
            if idx == 0:
                cells.insert(0, {**text(h_label), "rowspan": len(mechs), "label": True})
            main_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)

        if task_name == "icl_mixed":
            lin_cells, quad_cells, rbf_cells = [], [], []
            sub_entries = []
            for mech_key, mech_label in mechs:
                matched = [r for r in all_rows if int(r["num_heads"]) == heads and r["mechanism"] == mech_key]
                lc = number(mean([float(r["val_mse_late_linear"]) for r in matched]), 4)
                qc = number(mean([float(r["val_mse_late_quadratic"]) for r in matched]), 4)
                rc = number(mean([float(r["val_mse_late_rbf"]) for r in matched]), 4)
                lin_cells.append(lc)
                quad_cells.append(qc)
                rbf_cells.append(rc)
                sub_entries.append((mech_label, lc, qc, rc))
            bold_lowest(lin_cells)
            bold_lowest(quad_cells)
            bold_lowest(rbf_cells)
            for idx, (mech_label, lc, qc, rc) in enumerate(sub_entries):
                cells = [text(mech_label), lc, qc, rc]
                if idx == 0:
                    cells.insert(0, {**text(h_label), "rowspan": len(mechs), "label": True})
                sub_rows.append({"cells": cells, "className": "shade"} if group_index % 2 else cells)

    coeff_rows = []
    for mech_key, mech_label in (("static", "Static poly"), ("query", "Query poly")):
        entry = next(r for r in all_rows if int(r["num_heads"]) == 1 and r["mechanism"] == mech_key and int(r["seed"]) == 11)
        best = json.loads((BOTTOM_UP_RUNS / entry["run_id"] / "best_validation.json").read_text())
        cm = best["attention_summary"]["coefficients_mean"]
        coeff_rows.append([
            text(mech_label),
            *(text(f"<code>{fmt_coeffs(cm[layer][0])}</code>") for layer in range(4)),
        ])

    sections = [
        {"key": f"{slug}-mse", "title": "Held-out late MSE",
         "tables": [{"compact": True, "grouped": True,
                     "head": ["Heads", "Mechanism", "ID late MSE", "OOD length (T = 128)", "OOD 2× scale"],
                     "rows": main_rows,
                     "caption": "Mean best-validation late MSE across seeds 11 and 23 (lower is better; zero predictor = 1.000)."}]},
    ]
    if task_name == "icl_mixed":
        sections.append(
            {"key": f"{slug}-subtasks", "title": "Per-subtask breakdown (ID late MSE)",
             "tables": [{"compact": True, "grouped": True,
                         "head": ["Heads", "Mechanism", "Linear", "Quadratic", "RBF"],
                         "rows": sub_rows,
                         "caption": "Mean ID late MSE on each prompt type inside the mixed test split (seeds 11 and 23)."}]},
        )
    sections.append(
        {"key": f"{slug}-coefficients", "title": "Learned coefficients (H = 1, seed 11)",
         "tables": [{"compact": True,
                     "head": ["Mechanism", "Layer 0", "Layer 1", "Layer 2", "Layer 3"],
                     "rows": coeff_rows,
                     "caption": "Normalized mean coefficients c / max|c| for (c₀, c₁, c₂, c₃, c₄) at the best checkpoint. "
                                "Initialized at Taylor [+1.00, +1.00, +0.50, +0.17, +0.04]."}]},
    )
    return sections


def copy_figures() -> None:
    for page, figures in FIGURES.items():
        target = Path(__file__).resolve().parents[1] / "figures" / page
        target.mkdir(parents=True, exist_ok=True)
        for source, name in figures:
            shutil.copyfile(source, target / name)


def main() -> None:
    data = {"overfitting": overfitting(), "continued_pretraining": continued_pretraining(),
            "input_dependence": input_dependence(), "learning_dynamics": learning_dynamics(),
            "fixed_poly_teachers": fixed_poly_teachers(),
            "continuous_lds": continuous_task_sections("lds", "lds"),
            "continuous_switching_lds": continuous_task_sections("switching_lds", "switching-lds"),
            "continuous_icl_linear": continuous_task_sections("icl_linear", "linear"),
            "continuous_icl_quadratic": continuous_task_sections("icl_quadratic", "quadratic"),
            "continuous_icl_rbf": continuous_task_sections("icl_rbf", "rbf"),
            "continuous_icl_mixed": continuous_task_sections("icl_mixed", "mixed")}
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    copy_figures()
    print(f"wrote {output.relative_to(ROOT)} and copied the figures")


if __name__ == "__main__":
    main()
