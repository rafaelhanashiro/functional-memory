import json
from pathlib import Path

import jax
import numpy as np
import pytest

from experiments.bottom_up.one_head_fit import fit, reached_target
from experiments.bottom_up.two_query_fit import ANSWER_IDS, GAME, PREFIXES, evaluate_logits, evaluation_counts
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.training.checkpointing import restore_state
from scaffolds.transformer.training.state import create_state
from scaffolds.transformer.data.corpora.two_query_games.build import (
    DRAW_TOKENS, RULES, population_rows, training_rows, write_split,
)


def test_each_query_and_full_sequence_match_explicit_next_token_losses():
    rows = population_rows()
    counts = evaluation_counts(rows, "two_query_games")
    logits = np.random.default_rng(25).normal(size=(12, 4, 5))
    metrics, position_probs = evaluate_logits(logits, counts)
    prob = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    prefixes = {tuple(row): index for index, row in enumerate(PREFIXES)}
    linear = np.stack([-np.log(prob[prefixes[tuple(row[:4])], np.arange(4), row[1:]]) for row in rows])
    np.testing.assert_allclose(metrics["validation_nll"], linear.mean())
    for i, rule in enumerate(RULES):
        mask = rows[:, 3] == DRAW_TOKENS[rule]
        per_rule = metrics["by_rule"][rule]
        np.testing.assert_allclose(per_rule["validation_nll"], linear[mask].mean())
        np.testing.assert_allclose(per_rule["answer_nll"], linear[mask, -1].mean())
        target = counts[i] / counts[i].sum(axis=1, keepdims=True)
        np.testing.assert_allclose(per_rule["answer_kl"],
                                   linear[mask, -1].mean() + (target * np.log(target)).sum(axis=1).mean())
        relative = np.take_along_axis(prob[6*i:6*(i+1), -1], ANSWER_IDS, axis=1)
        np.testing.assert_allclose(relative, position_probs[6*i:6*(i+1)])
        np.testing.assert_allclose(per_rule["max_probability_error"],
                                   np.abs(np.pad(target, ((0, 0), (0, 2))) - relative).max())
    assert metrics["max_probability_error"] == max(m["max_probability_error"] for m in metrics["by_rule"].values())
    with pytest.raises(ValueError):
        evaluation_counts(rows[:-1], "two_query_games")
    with pytest.raises(ValueError):
        evaluation_counts(rows[rows[:, 3] == 3], "two_query_games")


def test_joint_stop_requires_both_rules_for_each_check():
    settings = dict(patience_evals=5, decay_steps=8000, min_stop_step=9000,
                    answer_kl_tolerance=0.001, max_probability_error=0.01)
    rows = [dict(step=step, answer_kl=.0006, max_probability_error=.008,
                 by_rule={rule: {"answer_kl": .0006} for rule in RULES})
            for step in range(8200, 9001, 200)]
    assert reached_target(rows, settings)
    rows[0]["by_rule"]["independent"]["answer_kl"] = .0012
    assert not reached_target(rows, settings)


@pytest.mark.parametrize("source,coefficient_count,extended", [
    ("r91a7eda822db", 0, False), ("r336a937c56d6", 5, False), ("r91a7eda822db", 0, True),
])
def test_real_joint_training_checkpoint_resumption_and_head_replay(tmp_path, source, coefficient_count, extended):
    study = Path(__file__).resolve().parents[1]
    cfg = load_config(study / "runs" / source / "config.yaml")
    cfg.model.vocab_size = cfg.data.synthetic_vocab_size = 5
    condition = cfg.data.dataset_config = "two_query_extended" if extended else "two_query_games"
    cfg.optim.total_steps = 10 if extended else 6
    cfg.optim.warmup_steps = 1
    cfg.train.eval_every = 2
    cfg.data.batch_size = cfg.train.micro_batch_size = 4
    cfg.data.train_manifest = str(write_split(tmp_path / "train", training_rows(0, cfg.optim.total_steps * cfg.data.batch_size), "train", 0))
    cfg.data.eval_manifest = str(write_split(tmp_path / "eval", population_rows(), "eval", None))
    settings = dict(decay_steps=2, low_lr_step=4, final_lr=1e-5, min_stop_step=6,
                    patience_evals=1, answer_kl_tolerance=0, max_probability_error=0)
    if extended:
        settings.update(late_lr_step=6, late_lr=2e-6)
    run = tmp_path / "trial"

    def interrupt(row):
        if row["step"] == (8 if extended else 4):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        fit(cfg, condition, game=GAME, run_dir=run, convergence=settings, on_eval=interrupt)
    result = fit(cfg, condition, game=GAME, run_dir=run, convergence=settings)
    assert result["terminal"]["step"] == cfg.optim.total_steps and result["stop_reason"] == "budget_reached"
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == list(range(0, cfg.optim.total_steps + 1, 2))
    assert rows[3]["learning_rate"] == settings["final_lr"]
    if extended:
        assert [row["learning_rate"] for row in rows[4:]] == [settings["late_lr"]] * 2
        restored = restore_state(run / "checkpoints" / str(cfg.optim.total_steps),
                                 create_state(cfg, jax.random.PRNGKey(cfg.train.seed)))
        counters = [int(x) for x in jax.tree.leaves(restored.opt_state)
                    if x.shape == () and np.issubdtype(x.dtype, np.integer)]
        assert counters and all(c == cfg.optim.total_steps for c in counters)
    assert (run / "checkpoints" / str(result["best"]["step"]) / "default").is_dir()
    for role, probe in json.loads((run / "head_probe.json").read_text()).items():
        assert probe["step"] == result[role]["step"]
        assert probe["head_replay_relative_error"] < .012
        assert len(probe["polynomial_coefficients"]) == coefficient_count
        for prefix, sample in zip(PREFIXES, probe["permutations"], strict=True):
            assert sample["query_token"] == DRAW_TOKENS[sample["rule"]] == prefix[3]
            assert sample["colors"] == prefix[:3].tolist()
            assert len(sample["weights"]) == len(sample["scores"]) == 4 and len(sample["answer_probs"]) == 5
            np.testing.assert_allclose(sum(sample["answer_probs"]), 1)
