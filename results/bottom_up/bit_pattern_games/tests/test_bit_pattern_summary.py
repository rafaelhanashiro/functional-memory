import csv
from hashlib import sha256
import json
from itertools import product

import numpy as np
import pytest
import yaml

from results.bottom_up.bit_pattern_games import summary
from scaffolds.records.selections import refresh_selection


def make_study(root):
    directory = root / "results/bottom_up/bit_pattern_games"
    directory.mkdir(parents=True)
    study = "experiments/bottom_up"
    entries = []
    for rule, model, seed in product(summary.RULES, summary.MODELS, summary.SEEDS):
        rid = f"{rule}-{model}-{seed}"
        entries.append(dict(run_id=rid, model=model, rule=rule, seed=seed))
        run = root / study / "runs" / rid
        run.mkdir(parents=True)
        cfg = dict(model=dict(attention_degree=None if model == "exp" else 4),
                   data=dict(dataset_config=rule), train=dict(seed=seed), optim=dict(total_steps=4))
        (run/"config.yaml").write_text(yaml.safe_dump(cfg))
        if (rule, model, seed) == ("monotone", "exp", 2):
            (run/"record.json").write_text(json.dumps(dict(status="numerical_failure")))
            continue
        (run/"record.json").write_text(json.dumps(dict(status="complete", selected_checkpoint=dict(step=2))))
        (run/"best_validation.json").write_text(json.dumps(dict(step=2)))
        (run/"completion.json").write_text(json.dumps(dict(step=4)))
        # Held-out prefers step four, whereas seen ties at step zero and two.
        steps = []
        for step, seen, heldout in [(0, .004, .08), (2, .004, .07), (4, .005, .02)]:
            splits = {}
            for split, kl in zip(summary.SPLITS, (seen, heldout), strict=True):
                kl += .001 if model == "exp" else 0
                splits[split] = dict(answer_kl=kl, uniform_answer_kl=.12, validation_nll=1.8,
                                     answer_nll=np.log(3)-.12+kl, max_probability_error=.04, mean_noncolor_mass=.01)
                weights = [9, 1, 9] if rule == "extremes" else [1, 3, 9]
                target = (np.array(weights)/sum(weights)).tolist()
                splits[split]["zero_two_four"] = dict(prompts=12, match_counts=[0, 2, 4],
                                                       target=target, predicted=target)
            steps.append(dict(step=step, by_split=splits))
        (run/"metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in steps))
    (directory/"selection.yaml").write_text(yaml.safe_dump(dict(study=study, runs=entries)))
    refresh_selection(directory)
    return directory


def test_paired_comparison_uses_training_support_best_and_reproduces(tmp_path):
    directory = make_study(tmp_path)
    summary.summarize(directory)
    with (directory/"summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert {r["step"] for r in rows if r["checkpoint"] == "best"} == {"2"}
    assert {r["step"] for r in rows if r["checkpoint"] == "terminal"} == {"4"}
    assert any(r["status"] == "numerical_failure" and not r["answer_kl"] for r in rows)
    assert float(next(r["uniform_gap_closed"] for r in rows if r["split"] == "heldout" and
                      r["model"] == "poly4" and r["checkpoint"] == "terminal")) == pytest.approx(1-.02/.12)
    with (directory/"paired.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 24
    assert all(float(r["exp_minus_poly_kl"]) == pytest.approx(.001) for r in pairs if r["exp_answer_kl"])
    assert sum(r["exp_minus_poly_kl"] == "" for r in pairs) == 4
    files = [directory/file for file in ("paired.csv", "answer_kl.png", "summary.csv")]
    digests = [sha256(f.read_bytes()).digest() for f in files]
    summary.summarize(directory)
    assert digests == [sha256(f.read_bytes()).digest() for f in files]
    run = tmp_path/"experiments/bottom_up/runs/extremes-exp-0"
    (run/"metrics.jsonl").write_text((run/"metrics.jsonl").read_text() + "\n")
    with pytest.raises(ValueError):
        summary.read_outcomes(directory)


def test_wrong_baseline_and_wrong_best_are_rejected(tmp_path):
    directory = make_study(tmp_path)
    run = tmp_path/"experiments/bottom_up/runs/extremes-exp-0"
    path = run/"metrics.jsonl"
    original = path.read_text()
    metrics = [json.loads(line) for line in original.splitlines()]
    metrics[-1]["by_split"]["heldout"]["uniform_answer_kl"] = .2
    path.write_text("".join(json.dumps(r)+"\n" for r in metrics))
    refresh_selection(directory)
    with pytest.raises(ValueError, match="teacher entropy"):
        summary.read_outcomes(directory)
    path.write_text(original)
    (run/"best_validation.json").write_text(json.dumps(dict(step=4)))
    refresh_selection(directory)
    with pytest.raises(ValueError, match="checkpoint disagrees"):
        summary.read_outcomes(directory)
