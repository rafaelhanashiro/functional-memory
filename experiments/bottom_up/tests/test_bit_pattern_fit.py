import json
from pathlib import Path

from flax import nnx
import jax
import numpy as np
import pytest

from experiments.bottom_up.bit_pattern_fit import bit_state, evaluate_split, fit
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.corpora.bit_pattern_games.build import (
    answer_probabilities, evaluation_rows, training_rows,
)
from scaffolds.transformer.data.corpora.fineweb_12b.ofm.data.packed import PackedSequenceWriter


def test_metrics_use_unconditional_color_probabilities_and_exact_next_token_targets():
    prefixes = evaluation_rows("monotone")[:7, :4]
    target = answer_probabilities(prefixes, "monotone")
    logits = np.random.default_rng(1).normal(size=(len(prefixes), 4, 67))
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    metrics = evaluate_split(lambda _, ids: logits, None, prefixes, target)
    predicted = probabilities[:, 3, 64:]
    nll = -(target * np.log(predicted)).sum(axis=1)
    expected = np.mean(nll + (target * np.log(target)).sum(axis=1))
    assert metrics["answer_kl"] == pytest.approx(expected)
    assert metrics["answer_nll"] == pytest.approx(nll.mean())
    assert sum(e["records"] for e in metrics["by_matches"].values()) == 3 * len(prefixes)
    assert sum(e["records"] * e["predicted"] for e in metrics["by_matches"].values()) == pytest.approx(predicted.sum())
    assert metrics["max_probability_error"] == pytest.approx(abs(predicted - target).max())
    assert metrics["mean_noncolor_mass"] == pytest.approx(1-predicted.sum(axis=1).mean())
    prefix_losses = -np.log(np.take_along_axis(probabilities[:, :3], prefixes[:, 1:, None], axis=-1))
    assert metrics["validation_nll"] == pytest.approx((nll.sum() + prefix_losses.sum()) / (4*len(nll)))


@pytest.mark.parametrize("rule,rid", [("extremes","rf93103b99550"), ("monotone","r176b63d0532e")])
def test_composed_model_and_full_optimizer_checkpoint_roundtrip(tmp_path, rule, rid):
    study = Path(__file__).resolve().parents[1]
    cfg = load_config(study / "runs" / rid / "config.yaml")
    cfg.model.vocab_size = cfg.data.synthetic_vocab_size = 67
    cfg.data.dataset_config = rule
    cfg.optim.total_steps = 4
    cfg.optim.warmup_steps = 1
    cfg.data.batch_size = cfg.train.micro_batch_size = 4
    cfg.train.eval_every = 2
    state = bit_state(cfg, jax.random.PRNGKey(cfg.train.seed))
    model = nnx.merge(state.graphdef, state.params)
    assert model.token_embedding.embedding.shape == (8,64)
    assert model.lm_head.kernel.shape == (64,67)
    # The same bit flip must produce the same displacement for every color and the query.
    emb = np.array(model.token_embedding(np.array([0,1,16,17,32,33,48,49])), dtype=float)
    np.testing.assert_allclose(emb[1::2] - emb[::2], np.repeat((emb[1]-emb[0])[None,:],4,axis=0), atol=6e-4)

    for key, rows in (("train", training_rows(2,16,rule)), ("eval", evaluation_rows(rule))):
        writer = PackedSequenceWriter(tmp_path/key, sequence_length=5,
                                      num_sequences=len(rows), shard_sequences=len(rows))
        writer.write(rows)
        setattr(cfg.data, f"{key}_manifest", str(writer.finish()))
    run = tmp_path / "run"

    def interrupt(row):
        if row["step"] == 2:
            raise InterruptedError("preempt")

    with pytest.raises(InterruptedError):
        fit(cfg,rule,run_dir=run,convergence={},on_eval=interrupt)
    result = fit(cfg,rule,run_dir=run,convergence={})
    rows = [json.loads(line) for line in (run/"metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0,2,4]
    best = min(rows,key=lambda r:(r["by_split"]["train_support"]["answer_kl"],-r["step"]))
    assert result["stop_reason"] == "budget_reached" and result["best"] == best
    assert result["terminal"]["examples"] == 16
    assert result["terminal"]["by_split"]["heldout"]["answer_kl"] > 0
    assert (run/"checkpoints"/str(best["step"])/"default").is_dir()
