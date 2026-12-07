"""Generate the spike, sign-flip and query residual tables with python3 site/data/weight_dynamics.py."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from cells import number, text
from polynomial import RESULTS, RUNS, rows

LEARNING = RESULTS / "diagnostics/learning_dynamics"
REPLAYS = RESULTS.parent / "staging/polynomial_gradient_dynamics/selection.yaml"


def part(key, head, body, title=None):
    section = {"key": key, "tables": [{"compact": True, "head": head, "rows": body}]}
    if title:
        section["title"] = title
    return [section]


def measurements(run_id, name):
    return [json.loads(line) for line in (RUNS / run_id / name).read_text().splitlines()]


def first_token_spikes():
    selected = {row["role"]: row["run_id"] for row in yaml.safe_load(REPLAYS.read_text())["runs"]}
    static_id = selected["static_spike_rows"]
    query_id = selected["query_spike_sign_crossing"]
    events = []
    for row in measurements(static_id, "metrics.jsonl"):
        if row["position"] != 0 or row["visible_keys"] != 1:
            raise ValueError(f"Expected a first-token replay at static update {row['update']}")
        events.append((row["parent_global_gradient_norm"], "Static", row["update"],
                       row["raw_output_rms"], selected["static_dynamics"], static_id))
    query_norm = {row["update"]: row["gradient_norm_pre_clip"]
                  for row in measurements(selected["query_dynamics"], "gradient_events.jsonl")}
    for row in measurements(query_id, "metrics.jsonl"):
        events.append((query_norm[row["update"]], "Query", row["update"],
                       row["event_row"]["rms_before"], selected["query_dynamics"], query_id))
    return part("first-token", ["Model and update", "Pre-clip gradient norm", "Head output RMS"],
                [[text(f"{label} · {step:,}"), number(norm, 3, train), number(rms, 7, replay)]
                 for norm, label, step, rms, train, replay in sorted(events, reverse=True)],
                "Why can one first-token weight cause a spike?")


def generate():
    stability = {row["role"]: row for row in rows(LEARNING / "weight_stability/summary.csv")}
    residuals = {(row["form"], row["constant"]): row
                 for row in rows(LEARNING / "query_residual_dynamics/perplexity.csv")}

    def metric(row, key, digits):
        return number(float(row[key]), digits, row["run_id"])

    def comparison(key, title, head, arms):
        body = [[text(label), metric(stability[role], "best_validation_ppl", 3),
                 metric(stability[role], "max_preclip_gradient_norm", 2)] for role, label in arms]
        return part(key, [head, "Best PPL", "Peak norm"], body, title)

    sign = []
    for model in ("static", "query"):
        signed, absolute = [metric(stability[f"{model}_{arm}"], "best_validation_ppl", 3)
                            for arm in ("signed", "first_abs")]
        difference = absolute["value"] - signed["value"]
        sign.append([text(model.capitalize()), signed, absolute, text(f"{difference:+.3f}".replace("-", "−"))])

    residual_rows = []
    for form, label in (("taylor_add", "<var>T</var><sub>8</sub>(<var>s</var>) + <var>R</var><sub>t</sub>(<var>s</var>)"),
                        ("exp_add", "exp(<var>s</var>) + <var>R</var><sub>t</sub>(<var>s</var>)"),
                        ("exp_product", "exp(<var>s</var>) (1 + <var>R</var><sub>t</sub>(<var>s</var>))")):
        residual_rows.append([text(label), *[metric(residuals[form, c], "best_ppl", 3) for c in ("fixed", "learned")]])

    return {
        "first_token_spikes": first_token_spikes(),
        "squaring": comparison("squaring", "Does squaring help, or is a second polynomial enough?", "Learned weight", (
            ("query_matched_direct", "One signed polynomial"), ("query_matched_add", "Sum of two signed polynomials"),
            ("query_matched_square", "One squared polynomial"), ("query_matched_sos", "Sum of two squares"))),
        "near_zero_penalty": comparison("near-zero-penalty", "Does penalizing near-zero signed weights help?", "Model", (
            ("static_signed", "Static"), ("static_penalty", "Static + penalty"),
            ("query_signed", "Query"), ("query_penalty", "Query + penalty"))),
        "first_token_absolute": part("absolute-weight", ["Model", "Signed PPL", "First-token absolute PPL", "Change"],
                                     sign, "Does preventing first-token sign flips help?"),
        "residual_ppl": part("residual-ppl", ["Attention weight", "Fixed constant", "Learned constant"], residual_rows),
    }


if __name__ == "__main__":
    Path(__file__).with_suffix(".json").write_text(json.dumps(generate(), indent=2, ensure_ascii=False) + "\n")
