"""Write data/learned-polynomials/: the Learned polynomials page's index of models and one file per layer, from the
capture run's measurement that results/diagnostics/learning_dynamics/learned_polynomials pins.

    python3 site/data/learned_polynomials.py

Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import yaml

from polynomial import RESULTS, ROOT, best

COLLECTION = RESULTS / "diagnostics/learning_dynamics/learned_polynomials"
OUTPUT = Path(__file__).resolve().parent / "learned-polynomials"


def measurement() -> dict:
    selection = yaml.safe_load((COLLECTION / "selection.yaml").read_text())
    (entry,) = [entry for entry in selection["runs"] if entry.get("role") == "learned_weight_operands"]
    pinned = entry["diagnostics"]["learned_weights"]
    path = ROOT / pinned["path"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != pinned["sha256"]:
        raise ValueError("The learned-weight measurement differs from its pinned checksum")
    return json.loads(path.read_text())


def main() -> None:
    data = measurement()
    models = []
    for model in data["models"]:
        # Trained runs quote their validation-best perplexity; fits name the frozen model they replay on and quote
        # their perplexity on the batch they were fitted to.
        run = ROOT / "experiments/transformer_pp/runs" / model["run_id"]
        extra = ({"perplexity": round(best(model["run_id"]), 3)} if model["source"] == "trained" else
                 {"parent_run_id": json.loads((run / "record.json").read_text())["parent_run_id"],
                  "fit_perplexity": round(math.exp(json.loads((run / "completion.json").read_text())["best_fit_nll"]), 3)})
        models.append({key: model[key] for key in ("role", "run_id", "source", "degree", "score_transform",
                                                   "score_prefactor", "coefficients")} | extra)
    OUTPUT.mkdir(exist_ok=True)
    index = {"layers": data["layers"], "heads": data["heads"], "positions": data["positions"],
             "causal_pairs": data["causal_pairs"], "range_quantiles": data["settings"]["range_quantiles"],
             "band_quantiles": data["settings"]["band_quantiles_over_query_positions"], "models": models}
    (OUTPUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    # Layers and heads count from 1 on the page.
    for layer in range(data["layers"]):
        content = {"layer": layer + 1, "models": {role: curves[layer] for role, curves in data["curves"].items()}}
        (OUTPUT / f"layer-{layer + 1:02d}.json").write_text(json.dumps(content, separators=(",", ":")) + "\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}/index.json and {data['layers']} layer files")


if __name__ == "__main__":
    main()
