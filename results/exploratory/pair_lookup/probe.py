"""Probe retrieved values and score reversal on matched, unseen token sequences."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.records import load_run, validate_record
from scaffolds.transformer.attention import multihead
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.corpora.pair_lookup import task
from scaffolds.transformer.data.loaders import make_eval_iterator
from scaffolds.transformer.data.packed import load_packed_manifest, manifest_fingerprint
from scaffolds.transformer.training.coefficient_fit import restore_parent
from scaffolds.transformer.training.metrics import write_json_atomic


def make_forward(graph, layers):
    """Run the original model; recover each layer's exact mixing weights with basis values."""
    core = multihead.attention_core

    @jax.jit
    def forward(params, tokens):
        captures = []

        def observe(q, k, v, **kwargs):
            out = core(q, k, v, **kwargs)
            batch, time, heads, _ = v.shape
            indicators = jnp.broadcast_to(jnp.eye(time, dtype=v.dtype)[None, :, None, :],
                                          (batch, time, heads, time))
            weights = core(q, k, indicators, **kwargs)
            scores = jnp.einsum("bqhd,bkhd->bqhk", q, k, preferred_element_type=jnp.float32)
            scores *= 1.0 / math.sqrt(q.shape[-1])
            replay = jnp.einsum("bqhk,bkhd->bqhd", weights, v, preferred_element_type=jnp.float32)
            relative_error = jnp.max(jnp.abs(out - replay)) / jnp.maximum(jnp.max(jnp.abs(out)), 1e-8)
            captures.append((
                scores[:, task.QUERY_SECOND, :, task.QUERY_FIRST],
                jnp.take(scores[:, task.READOUT], jnp.asarray(task.VALUE_POSITIONS), axis=-1),
                jnp.take(weights[:, task.READOUT], jnp.asarray(task.VALUE_POSITIONS), axis=-1),
                relative_error, jnp.max(jnp.abs(weights.sum(axis=-1) - 1)), jnp.min(weights),
            ))
            return out

        # Intercept complete calls during tracing, so the replay sees the same coefficients,
        # dtypes, implementation, and post-RoPE queries and keys as the untouched forward.
        with patch.object(multihead, "attention_core", observe):
            logits = nnx.merge(graph, params)(tokens[:, :-1], deterministic=True)
        if len(captures) != layers:
            raise ValueError(f"Expected {layers} attention calls, saw {len(captures)}")
        within, scores, weights, replay, row_sum, minimum = zip(*captures, strict=True)
        logp = jax.nn.log_softmax(logits[:, task.READOUT].astype(jnp.float32), axis=-1)
        answers = tokens[:, -1]
        prediction = logp.argmax(axis=-1)
        return dict(prediction=prediction, correct=prediction == answers, nll=-logp[jnp.arange(len(tokens)), answers],
                    within=jnp.stack(within, axis=1), scores=jnp.stack(scores, axis=1),
                    weights=jnp.stack(weights, axis=1),
                    checks=jnp.stack([jnp.max(jnp.stack(replay)), jnp.max(jnp.stack(row_sum)),
                                      jnp.min(jnp.stack(minimum))]))
    return forward


def score_statistics(ordered, reversed_):
    """Alignment is -1 for equal and opposite scores, +1 for identical scores."""
    a, b = np.asarray(ordered, dtype=np.float64), np.asarray(reversed_, dtype=np.float64)
    power = np.mean(a**2 + b**2)
    return dict(ordered_mean=float(a.mean()), reversed_mean=float(b.mean()),
                ordered_rms=float(np.sqrt(np.mean(a**2))), reversed_rms=float(np.sqrt(np.mean(b**2))),
                signed_alignment=float(2 * np.mean(a * b) / power) if power else None,
                flip_fraction=float(np.mean(a * b < 0)))


def value_interactions(example, layer, head, target):
    scores = example["scores"][:, layer, head, :]
    weights = example["weights"][:, layer, head, :]
    indices = np.arange(len(target))
    target_weight = weights[indices, target]
    distractor_max = np.max(np.where(np.arange(weights.shape[-1]) == target[:, None], -np.inf, weights),
                            axis=-1)
    return scores[indices, target], target_weight, target_weight > distractor_max


def summarize(ordered, reversed_, target):
    report = {}
    for name, view in (("ordered", ordered), ("reversed", reversed_)):
        report[name] = dict(prediction_counts=np.bincount(view["prediction"], minlength=task.VOCAB_SIZE).tolist(),
                            answers_correct=int(view["correct"].sum()),
                            answer_accuracy=float(view["correct"].mean()),
                            answer_nll=float(view["nll"].mean(dtype=np.float64)))
    report["both_correct_fraction"] = float((ordered["correct"] & reversed_["correct"]).mean())
    report["heads"] = []
    _, layers, heads = ordered["within"].shape
    for layer in range(layers):
        for head in range(heads):
            a, wa, pa = value_interactions(ordered, layer, head, target)
            b, wb, pb = value_interactions(reversed_, layer, head, target)
            report["heads"].append(dict(
                layer=layer, head=head,
                within_pair=score_statistics(ordered["within"][:, layer, head], reversed_["within"][:, layer, head]),
                target_value=score_statistics(a, b), ordered_target_weight=float(wa.mean(dtype=np.float64)),
                reversed_target_weight=float(wb.mean(dtype=np.float64)), ordered_target_preference=float(pa.mean()),
                reversed_target_preference=float(pb.mean()), both_target_preference=float((pa & pb).mean()),
                flip_and_both_target_preference=float(((a * b < 0) & pa & pb).mean()),
            ))
    return report


def make_plain_forward(graph):
    """An untouched forward over all positions, independent of attention tracing."""
    @jax.jit
    def forward(params, tokens):
        logits = nnx.merge(graph, params)(tokens[:, :-1], deterministic=True)
        logp = jax.nn.log_softmax(logits.astype(jnp.float32), axis=-1)
        loss = -jnp.take_along_axis(logp, tokens[:, 1:, None], axis=-1)[..., 0]
        return loss, logits[:, task.READOUT].argmax(axis=-1)
    return forward


def check_validation(run, config, params, plain_forward, expected_nll):
    manifest_path = config.data.eval_manifest
    fingerprint = manifest_fingerprint(manifest_path)
    identity = json.loads((run / "data_identity.json").read_text())
    if fingerprint != identity["eval_manifest_sha256"]:
        raise ValueError("Validation manifest differs from training")
    manifest = load_packed_manifest(manifest_path)  # Also verifies each data shard.
    batches = make_eval_iterator(config.data, validated_manifest=manifest)
    examples = config.train.eval_batches * config.data.batch_size
    if examples != manifest[1]["num_sequences"]:
        raise ValueError("The probe expects the trainer to evaluate the entire validation split")
    total_nll = answer_nll = 0.0
    correct = 0
    for _ in range(config.train.eval_batches):
        tokens = next(batches)
        loss, prediction = jax.device_get(plain_forward(params, jnp.asarray(tokens)))
        total_nll += loss.sum(dtype=np.float64)
        answer_nll += loss[:, task.READOUT].sum(dtype=np.float64)
        correct += np.count_nonzero(prediction == tokens[:, -1])
    tokens_scored = examples * (config.data.sequence_length - 1)
    measured_nll = float(total_nll / tokens_scored)
    # Training and this replay can use different devices; the scientific loss is in FP32.
    if not math.isclose(measured_nll, expected_nll, rel_tol=0.0, abs_tol=1e-3):
        raise ValueError(f"Validation NLL mismatch: measured {measured_nll}, recorded {expected_nll}")
    return dict(examples=examples, tokens=tokens_scored, eval_manifest_sha256=fingerprint,
                recorded_nll=expected_nll, replayed_nll=measured_nll, absolute_error=abs(measured_nll - expected_nll),
                answer_nll=float(answer_nll / examples), answer_accuracy=correct / examples)


def measure(graph, params, layers, seed, examples, batch_size, plain_forward=None):
    episodes = task.batch(np.random.default_rng(seed), examples, 0.5)
    paired = task.counterfactual_views(episodes)
    forward = make_forward(graph, layers)
    outputs, checks = [], []
    for view in paired:
        pieces = []
        for start in range(0, examples, batch_size):
            batch = view["tokens"][start:start + batch_size]
            result = jax.device_get(forward(params, jnp.asarray(batch)))
            if plain_forward is not None:
                loss, predictions = jax.device_get(plain_forward(params, jnp.asarray(batch)))
                np.testing.assert_array_equal(result["prediction"], predictions)
                np.testing.assert_allclose(result["nll"], loss[:, task.READOUT], rtol=2e-5, atol=2e-5)
            if any(not np.isfinite(value).all() for value in result.values()):
                raise ValueError("Nonfinite probe output")
            checks.append(result.pop("checks"))
            pieces.append(result)
        outputs.append({key: np.concatenate([part[key] for part in pieces]) for key in pieces[0]})
    # Before any layer mixes tokens, the readout cue and all stored value keys are identical in both views.
    np.testing.assert_array_equal(outputs[0]["scores"][:, 0], outputs[1]["scores"][:, 0])
    replay, row_sum = np.max(checks, axis=0)[:2]
    minimum = min(check[2] for check in checks)
    if replay > 0.003 or row_sum > 0.0005 or minimum < -1e-7:
        raise ValueError(f"Attention replay failed: relative error={replay}, row-sum error={row_sum}, min={minimum}")
    return dict(**summarize(*outputs, episodes["target"]),
                episode_tokens_sha256=hashlib.sha256(paired[0]["tokens"].astype("<i4").tobytes()).hexdigest(),
                max_relative_replay_error=float(replay), max_row_sum_error=float(row_sum), min_weight=float(minimum))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", default=871203, type=int)
    parser.add_argument("--examples", default=4096, type=int)
    parser.add_argument("--batch-size", default=64, type=int)
    args = parser.parse_args()
    if args.examples <= 0 or args.batch_size <= 0:
        parser.error("Examples and batch size must be positive")
    run = args.run.resolve()
    record = load_run(run)
    selected = record["selected_checkpoint"]
    best = json.loads((run / "best_validation.json").read_text())
    step = best["step"]
    if record["status"] != "complete" or selected["step"] != step:
        raise ValueError("Expected the completed run's validation-best checkpoint")
    validated = validate_record(run, checkpoint_hashes=True)
    if selected["path"] not in validated["verified"]:
        raise ValueError("Selected checkpoint unavailable")
    checkpoint = Path(selected["path"])
    if not checkpoint.is_absolute():
        checkpoint = run / "checkpoints" / str(step)
    config = load_config(run / "config.yaml")
    if not config.model.attention_normalization or config.train.dtype != "float32":
        raise ValueError("This probe expects normalized float32 models")
    graph, params = restore_parent(config, checkpoint)
    plain_forward = make_plain_forward(graph)
    validation = check_validation(run, config, params, plain_forward, best["validation_nll"])
    result = measure(graph, params, config.model.num_layers, args.seed, args.examples, args.batch_size, plain_forward)
    result["checkpoint_validation"] = validation
    result.update(run_id=record["run_id"], seed=args.seed, examples=args.examples, checkpoint_step=step,
                  checkpoint_sha256=selected["sha256"], config_sha256=record["config"]["sha256"])
    write_json_atomic(run / "pair_probe.json", result)
    print(f"{run.name} (step {step}): ordered {result['ordered']}, reversed {result['reversed']}", flush=True)


if __name__ == "__main__":
    main()
