"""Regenerate the matched model-size comparison from the selected Electricity runs."""

import sys
from pathlib import Path

import yaml

from scaffolds.records.selections import verify_pinned_runs

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SITE_DATA = ROOT / "site/data"

# Reuse the same run checks, seed pairing and interval calculation as the web tables.
sys.path.insert(0, str(SITE_DATA))
try:
    from electricity_runs import RATES, SIZE_SEEDS, read_run
    from time_series import MODELS, size_results
finally:
    sys.path.pop(0)


def comparison():
    entries = yaml.safe_load((HERE / "selection.yaml").read_text())["runs"]
    verify_pinned_runs(ROOT, entries)
    ids = {(e["role"], e["layers_budget"], e["seed"]): e["run_id"] for e in entries}
    if len(ids) != len(entries) or len(set(ids.values())) != len(entries):
        raise ValueError("Duplicate model-size setting or run")
    roots = [ROOT / "experiments/electricity/runs"]

    def runs(model, layers, heads, *, n):
        key = (model, layers, heads, "base", "all", RATES[layers], True)
        scores = []
        for seed in SIZE_SEEDS[layers]:
            run = ids.pop((model, layers, seed))
            score, _ = read_run(roots, run, key, seed)
            scores.append(score)
        if len(scores) != n or None in scores:
            raise ValueError(f"Incomplete paired scores for {model} at budget {layers}")
        return scores

    ridge, _ = read_run(roots, ids.pop(("ridge", 0, 11)), ("ridge", 0, 0, "base", "fit", 0, False), 11)
    # The web tables can include additional models from an active sweep.
    roles = {entry["role"] for entry in entries}
    models = {key: label for key, label in MODELS.items() if key in roles}
    data = size_results(runs, ridge, models=models)
    if ids:
        raise ValueError(f"Unused model-size runs: {ids}")
    return data, ridge[336]


def table(data, ridge):
    rows = data["scaling"][0]["tables"][0]["rows"]
    errors = {row[0]["text"]: row[1:] for row in rows}
    lines = [
        "| Budget | Best polynomial | sMSE | Best baseline | sMSE | Reduction | 95% interval | Seeds won |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for i, item in enumerate(data["reductions"]["sizes"]):
        model, baseline = item["polynomial"], item["baseline"]
        pair = item["pairs"][model][baseline]
        a, b = MODELS[model], MODELS[baseline]
        lines.append(
            f"| {item['size']} | {a} | {errors[a][i]['text']} | {b} | {errors[b][i]['text']} "
            f"| {pair['gain']:+.2f}% | [{pair['low']:+.2f}%, {pair['high']:+.2f}%] "
            f"| {pair['wins']}/{item['seeds']} |"
        )
    return "\n".join(lines) + f"\n\nStandalone Ridge scores {ridge:.6f} with the same 336 hours of history."


def render(document):
    start, end = "<!-- comparison -->", "<!-- /comparison -->"
    before, section = document.split(start)
    _, after = section.split(end)
    return f"{before}{start}\n{table(*comparison())}\n{end}{after}"


if __name__ == "__main__":
    readme = HERE / "README.md"
    readme.write_text(render(readme.read_text()))
