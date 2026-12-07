import csv
import io
import json
from pathlib import Path

import pytest
import yaml

from experiments.transformer_pp.results.diagnostics.learning_dynamics.weight_stability.summarize import (
    HERE, ROOT, generate, peak_gradient, source_run,
)
from scaffolds.records.selections import run_sources


def window(step, count, norm, ppl=1.):
    return dict(event="validation", step=step, train_gradient_norm_count=count,
                train_gradient_norm_max=norm, validation_perplexity=ppl)


def test_uses_every_update_and_excludes_the_earlier_window():
    rows = [window(500, 100, 100.), window(600, 100, 4.), window(670, 70, 3.)]
    assert peak_gradient(rows, 501, 670) == 4.
    for invalid in ([rows[0], rows[2]], rows[:-1], [*rows[:2], rows[1], rows[2]],
                    [*rows[:2], window(670, 80, 3.)], [*rows[:2], window(670, 70, float("nan"))]):
        with pytest.raises(ValueError, match="[Gg]radient window"):
            peak_gradient(invalid, 501, 670)


def test_regenerates_from_verifiable_inputs_across_roots(tmp_path):
    settings = dict(first_gradient_update=2, last_gradient_update=4)
    records = []
    roots = [tmp_path / "a", tmp_path / "b"]
    measurements = [window(1, 1, 90., 5.), window(3, 2, 2.5, 2.), window(4, 1, 1., 3.)]
    for index, root in enumerate(roots):
        entry = dict(run_id=f"r{index}", study="transformer_pp", role=f"role_{index}")
        relative = Path("experiments/transformer_pp/runs") / entry["run_id"]
        run = root / relative
        run.mkdir(parents=True)
        for name, data in [("config.yaml", {}), ("best_validation.json", dict(validation_perplexity=2., step=3)),
                           ("completion.json", dict(validation_perplexity=3., end_step=4)),
                           ("record.json", dict(status="complete"))]:
            (run / name).write_text(json.dumps(data))
        (run / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in measurements))
        entry["sources"] = run_sources(root, entry["study"], entry["run_id"])
        records.append(entry)
    # A recipe-only checkout can precede the complete source for the same run.
    partial = roots[0] / relative
    partial.mkdir()
    (partial / "config.yaml").write_text("{}")
    out = tmp_path / "result"
    generate(dict(settings=settings, runs=records), roots, out)
    assert out.read_text().splitlines()[1:] == ["role_0,r0,2.0,3,3.0,4,2.5", "role_1,r1,2.0,3,3.0,4,2.5"]
    with (run / "metrics.jsonl").open("a") as changed:
        changed.write("\n")
    with pytest.raises(ValueError, match="No verified source"):
        source_run(roots, records[1])


def test_control_rows_reproduce_from_committed_inputs(tmp_path):
    selection = yaml.safe_load((HERE / "selection.yaml").read_text())
    entries = selection["runs"]
    all_rows = list(csv.DictReader(io.StringIO((HERE / "summary.csv").read_text())))
    assert [(e["role"], e["run_id"]) for e in entries] == [(r["role"], r["run_id"]) for r in all_rows]
    assert len({e["run_id"] for e in entries}) == 10
    controls = [e for e in entries if e["role"] in ("static_signed", "query_signed")]
    out = tmp_path / "control.csv"
    generate(dict(selection, runs=controls), [ROOT], out)
    expected = (HERE / "summary.csv").read_bytes().splitlines(keepends=True)
    assert out.read_bytes() == b"".join([expected[0], *[line for line in expected[1:]
                                                         if line.split(b",", 1)[0].endswith(b"_signed")]])
