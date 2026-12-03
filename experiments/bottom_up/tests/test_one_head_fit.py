import json
from pathlib import Path

import numpy as np
import pytest

from experiments.bottom_up.one_head_fit import PREFIXES, evaluate_logits, evaluation_counts, fit, reached_target
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.corpora.one_head_games.build import population_rows, training_rows, write_split


@pytest.mark.parametrize("rule", ["independent", "redundant"])
def test_population_metrics_match_every_individual_next_token(rule):
    rows = population_rows(rule)
    counts = evaluation_counts(rows, rule)
    logits = np.random.default_rng(5).normal(size=(6, 4, 4))
    metrics, position_probs = evaluate_logits(logits, counts)
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    order_index = {tuple(prefix): i for i, prefix in enumerate(PREFIXES)}
    linear = [-np.log(probabilities[order_index[tuple(row[:-1])], np.arange(4), row[1:]]) for row in rows]
    np.testing.assert_allclose(metrics["validation_nll"], np.mean(linear))
    np.testing.assert_allclose(metrics["answer_nll"], np.mean(linear, axis=0)[-1])
    target = counts / counts.sum(axis=1)[:, None]
    np.testing.assert_allclose(metrics["answer_kl"], metrics["answer_nll"] + (target * np.log(target)).sum(axis=1).mean())
    np.testing.assert_allclose(position_probs, np.take_along_axis(probabilities[:, -1], PREFIXES, axis=1))
    with pytest.raises(ValueError):
        evaluation_counts(rows[1:], rule)


def test_five_evaluations_after_the_first_decay_required():
    criteria = dict(decay_steps=8000, min_stop_step=9000, patience_evals=5, answer_kl_tolerance=.001,
                    max_probability_error=.01)
    rows = [dict(step=step, answer_kl=.0005, max_probability_error=.009) for step in range(8000, 9001, 200)]
    assert reached_target(rows, criteria)
    assert not reached_target(rows[:-1], criteria)
    rows[-2]["max_probability_error"] = .02
    assert not reached_target(rows, criteria)


@pytest.mark.parametrize("model", ["exp", "poly4"])
def test_actual_one_head_trainer_resume_and_value_replay(tmp_path, model):
    study = Path(__file__).resolve().parents[1]
    reference = "r5e8be3fba12f" if model == "exp" else "rc4020a5b63c6"
    cfg = load_config(study / "runs" / reference / "config.yaml")
    cfg.model.num_layers = cfg.model.num_heads = cfg.model.num_kv_heads = 1
    cfg.model.qk_head_dim = cfg.model.value_head_dim = cfg.model.hidden_size = 64
    cfg.model.vocab_size = cfg.model.max_seq_len = 4
    cfg.model.rms_norm_fp32 = True
    cfg.model.initialization = "transformer_truncated_reference"
    cfg.train.dtype = "bfloat16"
    cfg.train.eval_every = 2
    cfg.data.synthetic_vocab_size = 4
    cfg.data.sequence_length = 5
    cfg.data.batch_size = cfg.train.micro_batch_size = 4
    cfg.optim.total_steps = 6
    cfg.optim.warmup_steps = 1
    cfg.data.train_manifest = str(tmp_path / "train" / "manifest.json")
    cfg.data.eval_manifest = str(tmp_path / "eval" / "manifest.json")
    write_split(tmp_path / "train", training_rows("independent", 0, 24))
    write_split(tmp_path / "eval", population_rows("independent"))
    criteria = dict(decay_steps=2, low_lr_step=4, final_lr=1e-5, min_stop_step=6, patience_evals=1,
                    answer_kl_tolerance=0, max_probability_error=0)
    # The allocation's preflight exercises the real shared model and the late, lower-LR branch.
    run = tmp_path / "trial"
    def interrupt(row):
        if row["step"] == 4:
            raise InterruptedError("simulated preemption at evaluation")
    with pytest.raises(InterruptedError):
        fit(cfg, "independent", run_dir=run, convergence=criteria, on_eval=interrupt)
    result = fit(cfg, "independent", run_dir=run, convergence=criteria)
    assert result["terminal"]["step"] == 6 and result["stop_reason"] == "budget_reached"
    metrics = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in metrics] == [0,2,4,6]
    assert metrics[-1]["learning_rate"] == criteria["final_lr"]
    assert (run/"checkpoints"/str(result["best"]["step"])/"default").is_dir()
    probe = json.loads((run / "head_probe.json").read_text())["terminal"]
    assert probe["head_replay_relative_error"] < .012
    assert len(probe["polynomial_coefficients"]) == (5 if model == "poly4" else 0)
    for prompt, prefix in zip(probe["permutations"], PREFIXES, strict=True):
        assert prompt["colors"] == list(prefix[:3])
        assert len(prompt["weights"]) == len(prompt["scores"]) == len(prompt["answer_probs"]) == 4
        np.testing.assert_allclose(sum(prompt["answer_probs"]), 1.0)
