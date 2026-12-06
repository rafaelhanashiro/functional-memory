"""Write data/learned-polynomials/: the Learned polynomials page's index of models and one file per layer, from the
capture runs' measurements that results/diagnostics/learning_dynamics/learned_polynomials pins. The page draws fully
trained models only.

    python3 site/data/learned_polynomials.py

Rerun only when the user asks for newer results.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

from polynomial import RESULTS, ROOT, best

COLLECTION = RESULTS / "diagnostics/learning_dynamics/learned_polynomials"
OUTPUT = Path(__file__).resolve().parent / "learned-polynomials"


def measurements() -> list[dict]:
    """Every pinned capture's measurement, checked against its checksum."""
    selection = yaml.safe_load((COLLECTION / "selection.yaml").read_text())
    measured = []
    for entry in selection["runs"]:
        if not entry.get("role", "").startswith("learned_weight_operands"):
            continue
        pinned = entry["diagnostics"]["learned_weights"]
        path = ROOT / pinned["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != pinned["sha256"]:
            raise ValueError(f"The learned-weight measurement {pinned['path']} differs from its pinned checksum")
        measured.append(json.loads(path.read_text()))
    return measured


def main() -> None:
    captures = measurements()
    shapes = {(data["layers"], data["heads"], data["positions"], data["causal_pairs"], json.dumps(data["settings"]))
              for data in captures}
    if len(shapes) != 1:
        raise ValueError(f"The captures differ in shape or measurement settings: {shapes}")
    models, curves = [], {}
    for data in captures:
        for model in data["models"]:
            if model["source"] != "trained":
                continue
            if model["role"] in curves:
                raise ValueError(f"Two captures hold {model['role']}")
            models.append({key: model[key] for key in ("role", "run_id", "source", "degree", "score_transform",
                                                       "score_prefactor", "coefficients")}
                          | {"perplexity": round(best(model["run_id"]), 3)})
            curves[model["role"]] = data["curves"][model["role"]]
    first = captures[0]
    OUTPUT.mkdir(exist_ok=True)
    index = {"layers": first["layers"], "heads": first["heads"], "positions": first["positions"],
             "causal_pairs": first["causal_pairs"], "range_quantiles": first["settings"]["range_quantiles"],
             "band_quantiles": first["settings"]["band_quantiles_over_query_positions"], "models": models}
    (OUTPUT / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    # Layers and heads count from 1 on the page.
    for layer in range(first["layers"]):
        content = {"layer": layer + 1, "models": {role: layers[layer] for role, layers in curves.items()}}
        (OUTPUT / f"layer-{layer + 1:02d}.json").write_text(json.dumps(content, separators=(",", ":")) + "\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)}/index.json and {first['layers']} layer files ({len(models)} models)")


if __name__ == "__main__":
    main()
