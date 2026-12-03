import csv
from hashlib import sha256
from itertools import permutations
import json
from shutil import copytree

import numpy as np
import pytest
import yaml

from results.bottom_up.one_head_games import summarize as results
from scaffolds.records.selections import refresh_selection


def population(rule):
    target = np.array([*results.WEIGHTS[rule], 0.]) / sum(results.WEIGHTS[rule])
    predictions = target.copy()
    predictions[0] -= .01
    predictions[-1] += .01
    metrics = dict(step=2, examples=128, answer_kl=float(np.sum(target[:3] * np.log(target[:3] / predictions[:3]))),
                   mean_answer_probs=predictions.tolist(), max_probability_error=.01, validation_nll=1.47)
    cases = [dict(colors=list(colors), answer_probs=predictions.tolist(), scores=[.1, 1., 2., 3.],
                  weights=[1., 1., 3., 1.]) for colors in permutations(range(3))]
    return metrics, dict(step=2, permutations=cases)


def test_position_statistics_compare_kernel_with_vocab_and_include_draw():
    m, probe = population("redundant")
    rows = results.summarize_head(probe, m, "redundant", {"run_id": "test"})
    assert rows[0]["mean_kernel_share"] == pytest.approx(1 / 6)
    assert rows[0]["mean_prediction"] == pytest.approx(1 / 19 - .01)
    assert rows[3]["mean_prediction"] == pytest.approx(.01)
    assert rows[3]["target"] == 0
    probe["permutations"][0]["colors"] = probe["permutations"][1]["colors"]
    with pytest.raises(ValueError, match="six color orderings"):
        results.summarize_head(probe, m, "redundant", {"run_id": "test"})


def test_probe_and_metrics_must_agree():
    m, probe = population("independent")
    m["answer_kl"] = 0
    with pytest.raises(ValueError, match="disagrees"):
        results.summarize_head(probe, m, "independent", {"run_id": "test"})


def test_pins_incomplete_cells_and_repeatability(tmp_path):
    directory = tmp_path / "results/bottom_up/one_head_games"
    directory.mkdir(parents=True)
    study = "experiments/bottom_up"
    selection = dict(study=study, convergence=dict(max_probability_error=.01), runs=[])
    for rule in results.WEIGHTS:
        metric, probe = population(rule)
        for model in results.MODELS:
            for seed in range(3):
                rid = f"{rule}-{model}-{seed}"
                entry = dict(run_id=rid, rule=rule, model=model, seed=seed)
                selection["runs"].append(entry)
                run = tmp_path / study / "runs" / rid
                run.mkdir(parents=True)
                recipe = {"model": {"attention_degree": 4 if model == "poly4" else None}, "train": {"seed": seed}}
                (run / "config.yaml").write_text(yaml.safe_dump(recipe))
                failed = model == "poly4" and seed == 2
                (run / "record.json").write_text(json.dumps(dict(status="numerical_failure" if failed else "complete",
                                                                selected_checkpoint={"step": 2})))
                if failed:
                    continue
                (run / "best_validation.json").write_text(json.dumps(dict(step=2)))
                (run / "completion.json").write_text(json.dumps(dict(step=2, stop_reason="test")))
                (run / "metrics.jsonl").write_text(json.dumps(dict(metric, step=0, examples=0)) + "\n"
                                                   + json.dumps(metric) + "\n")
                (run / "head_probe.json").write_text(json.dumps(dict(terminal=probe, best=probe)))
    extra = {"study": study, "runs": []}
    for e in selection["runs"]:
        if e["rule"] != "independent" or e["seed"] != 1:
            continue
        rid = "long-" + e["run_id"]
        extra["runs"].append(dict(e, run_id=rid))
        original_run = tmp_path / study / "runs" / e["run_id"]
        run = original_run.with_name(rid)
        copytree(original_run, run)
        metric, probe = population("independent")
        metric.update(step=4, examples=256)
        with (run / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(metric) + "\n")
        probe["step"] = 4
        (run / "head_probe.json").write_text(json.dumps(dict(terminal=probe, best=probe)))
        (run / "record.json").write_text(json.dumps(dict(status="complete", selected_checkpoint=dict(step=4))))
        (run / "best_validation.json").write_text(json.dumps(dict(step=4)))
        (run / "completion.json").write_text(json.dumps(dict(step=4, stop_reason="test")))
    (directory / "extension_selection.yaml").write_text(yaml.safe_dump(extra))
    (directory / "selection.yaml").write_text(yaml.safe_dump(selection))
    refresh_selection(directory)
    with pytest.raises(ValueError, match="probe pin"):
        results.summarize(directory)
    results.summarize(directory, pin_probes=True)
    with (directory / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert len([r for r in rows if r["status"] == "complete" and r["terminal_step"] == "2"]) == 10
    assert all(r["best_answer_kl"] == "" for r in rows if r["status"] == "numerical_failure")
    with (directory / "extensions.csv").open() as stream:
        extended = list(csv.DictReader(stream))
    assert len(extended) == 2
    assert all(r["prefix_exact"] == "True" and r["prefix_last_step"] == "2" and r["terminal_step"] == "4"
               for r in extended)
    outputs = [directory / name for name in ("summary.csv", "by_model.csv", "head_weights.csv", "answer_error.png",
                                               "extensions.csv", "extension_head_weights.csv")]
    original = [sha256(p.read_bytes()).digest() for p in outputs]
    results.summarize(directory)
    assert [sha256(p.read_bytes()).digest() for p in outputs] == original
    first = tmp_path / study / "runs" / selection["runs"][0]["run_id"] / "head_probe.json"
    first.write_text(first.read_text() + "\n")
    with pytest.raises(ValueError, match="probe pin"):
        results.summarize(directory)


def test_extended_metrics_prefix_is_checked_at_every_step():
    original = [dict(step=s, examples=64*s, learning_rate=1e-3, train_nll=0.1, mean_answer_probs=[.1, .4, .5])
                for s in (0, 2, 4)]
    repeat = [*original, dict(original[-1], step=6)]
    exact = results.compare_prefix(original, repeat)
    assert exact["prefix_exact"] and exact["prefix_close"]
    assert exact["prefix_evaluations"] == 3 and exact["prefix_max_abs_difference"] == 0
    repeat[1] = dict(repeat[1], mean_answer_probs=[.10001, .39999, .5])
    close = results.compare_prefix(original, repeat)
    assert close["prefix_close"] and not close["prefix_exact"]
    repeat[1] = dict(repeat[1], train_nll=.12)
    assert not results.compare_prefix(original, repeat)["prefix_close"]
    repeat[1] = dict(repeat[1], learning_rate=.02)
    with pytest.raises(ValueError, match="learning_rate"):
        results.compare_prefix(original, repeat)
