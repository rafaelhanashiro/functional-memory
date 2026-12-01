"""Measure next-token calibration and head mixing on matched, unseen tag/color assignments."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.records import load_run, validate_record
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.attention.nonnegative_polynomial import square_sum_polynomial, static_square_coefficients, taylor_square_factors
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.corpora.tag_evidence import task
from scaffolds.transformer.data.loaders import make_eval_iterator
from scaffolds.transformer.data.packed import load_packed_manifest, manifest_fingerprint
from scaffolds.transformer.training.coefficient_fit import restore_parent
from scaffolds.transformer.training.metrics import write_json_atomic


SEED = 641027
EXAMPLES = 4096
QUERY_NAMES = ("A", "B", "AB")


class AnswerHeadTrace:
    """Recover the nine pre-head-RMS weights for the query predicting the color."""

    def __init__(self, degree):
        self.degree = degree
        self.rows = []
        self.coefficients = []
        self.errors = []

    def before_norm(self, q, k, v, native, parameters, output_norm_scale, x):
        scores = jnp.einsum("bhd,bthd->bht", q[:, -1], k, preferred_element_type=jnp.float32)
        scores = scores * (1.0 / math.sqrt(q.shape[-1]))
        if self.degree is None:
            if parameters.get("exp_shift") != "row_max":
                raise ValueError("Expected the shifted exponential")
            weights = jnp.exp(scores - scores.max(axis=-1, keepdims=True))
        else:
            factors = parameters["polynomial_square_factors"]
            weights = square_sum_polynomial(scores[:, :, None, :], factors, self.degree)[:, :, 0]
            coefficients = static_square_coefficients(factors, self.degree)
            self.coefficients.append(jnp.broadcast_to(coefficients, (q.shape[2], self.degree + 1)))
        replay = jnp.einsum("bht,bthd->bhd", weights, v, preferred_element_type=jnp.float32)
        scale = jnp.maximum(jnp.max(jnp.abs(native[:, -1]), axis=-1), 1e-7)
        self.errors.append(jnp.max(jnp.max(jnp.abs(replay - native[:, -1]), axis=-1) / scale))
        self.rows.append((scores, weights))
        return native

    def after_norm(self, outputs):
        return outputs


def make_forward(graph, model):
    @jax.jit
    def plain(params, tokens):
        return jax.nn.log_softmax(nnx.merge(graph, params)(tokens, deterministic=True), axis=-1)

    @jax.jit
    def observed(params, tokens):
        trace = AnswerHeadTrace(model.attention_degree)
        handle = head_output_probe.set(trace)
        try:
            logits = nnx.merge(graph, params)(tokens, deterministic=True)
        finally:
            head_output_probe.reset(handle)
        if len(trace.rows) != model.num_layers:
            raise ValueError("Expected every model layer to visit the head-output hook")
        scores, weights = zip(*trace.rows, strict=True)
        coefficients = jnp.stack(trace.coefficients) if trace.coefficients else jnp.empty(0)
        return (jax.nn.log_softmax(logits[:, -1], axis=-1), jnp.stack(scores, axis=1),
                jnp.stack(weights, axis=1), coefficients, jnp.max(jnp.stack(trace.errors)))

    return plain, observed


def validation_replay(run, config, params, plain, expected):
    manifest_path = config.data.eval_manifest
    fingerprint = manifest_fingerprint(manifest_path)
    identity = json.loads((run / "data_identity.json").read_text())
    if fingerprint != identity["eval_manifest_sha256"]:
        raise ValueError("Checkpoint-selection corpus differs from training")
    manifest = load_packed_manifest(manifest_path)
    rule = manifest[1]["metadata"]["rule"]
    count = config.train.eval_batches * config.data.batch_size
    if count != manifest[1]["num_sequences"]:
        raise ValueError("Expected full-split checkpoint selection")
    iterator = make_eval_iterator(config.data, validated_manifest=manifest)
    total = 0.
    for _ in range(config.train.eval_batches):
        tokens = next(iterator)
        logp = np.asarray(plain(params, tokens[:, :-1]))
        total -= np.take_along_axis(logp, tokens[:, 1:, None], axis=-1).sum(dtype=np.float64)
    nll = total / (count * (config.data.sequence_length - 1))
    if not math.isclose(expected, nll, rel_tol=0, abs_tol=.001):
        raise ValueError(f"Restored validation loss {nll} differs from recorded loss {expected}")
    return rule, dict(examples=count, recorded_nll=expected, replayed_nll=nll, eval_manifest_sha256=fingerprint)


def summarize_answers(logp, prefixes, rule):
    color_ids = prefixes[:, task.VALUE_POSITIONS]
    tags = prefixes[:, :8:2]
    order = np.argsort(tags, axis=1)
    np.testing.assert_array_equal(np.take_along_axis(tags, order, axis=1), np.broadcast_to(np.arange(4), tags.shape))
    target = np.take_along_axis(task.record_probabilities(prefixes, rule), order, axis=1)
    answers = np.take_along_axis(color_ids, order, axis=1)
    logp_by_tag = np.take_along_axis(logp.astype(np.float64), answers, axis=1)
    p = np.exp(logp_by_tag)
    if not np.isfinite(logp).all() or not np.allclose(np.exp(logp).sum(axis=1), 1, atol=2e-6):
        raise ValueError("Invalid full-vocabulary probability distribution")
    entropy = -np.sum(target * np.log(target), axis=1)
    cross_entropy = -np.sum(target * logp_by_tag, axis=1)

    def metrics(take):
        ce, oracle = float(cross_entropy[take].mean()), float(entropy[take].mean())
        return dict(kl_nats=ce - oracle, cross_entropy_nats=ce, oracle_entropy_nats=oracle,
                    uniform_kl_nats=math.log(4) - oracle, in_record_mass=float(p[take].sum(axis=1).mean()),
                    predicted_by_tag=p[take].mean(axis=0).tolist(), target_by_tag=target[take].mean(axis=0).tolist())

    views = [np.arange(i, len(prefixes), 3) for i in range(3)]
    first, second, both = views
    np.testing.assert_array_equal(prefixes[first, :-1], prefixes[second, :-1])
    np.testing.assert_array_equal(prefixes[first, :-1], prefixes[both, :-1])
    np.testing.assert_array_equal(prefixes[:, -1].reshape(-1, 3), np.broadcast_to([16, 17, 18], (len(first), 3)))
    queries = {name: metrics(take) for name, take in zip(QUERY_NAMES, views, strict=True)}
    def sensitivity(probs):
        # The tag-A-only color should lose probability and the B-only color gain it when A is replaced with B.
        return float(((probs[first, 1] - probs[second, 1]) + (probs[second, 2] - probs[first, 2])).mean() / 2)
    ab = queries["AB"]["predicted_by_tag"]
    single = (ab[1] + ab[2]) / 2
    queries["AB"].update(both_to_single_ratio=ab[3] / single, single_to_none_ratio=single / ab[0])
    return dict(overall=metrics(slice(None)), queries=queries,
                query_sensitivity=dict(predicted=sensitivity(p), target=sensitivity(target)))


def summarize_heads(scores, weights, ordered_tags, coefficients):
    """Summarize AB-query records by tag set, including relative mass over the full nine-key row."""
    if not np.isfinite(scores).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Invalid scores or nonnegative weights")
    denom = weights.sum(axis=-1, keepdims=True, dtype=np.float64)
    if np.any(denom == 0):
        raise ValueError("Kernel gave an empty weight row")
    shares = weights / denom
    role = np.argsort(ordered_tags, axis=1)[:, None, None, :]
    # Pool the four value-key scores over all AB prefixes while retaining layer and head.
    value_p05, value_p95 = np.percentile(scores[..., list(task.VALUE_POSITIONS)],
                                         [5, 95], axis=(0, 3), method="linear")
    by_kind = {}
    for name, positions in (("value", task.VALUE_POSITIONS), ("tag", (0, 2, 4, 6))):
        by_kind[name] = {key: np.take_along_axis(array[..., list(positions)], role, axis=-1).mean(axis=0, dtype=np.float64)
                         for key, array in (("score_by_tag", scores), ("weight_by_tag", weights),
                                            ("full_row_share_by_tag", shares))}
    rows = []
    for layer in range(weights.shape[1]):
        for head in range(weights.shape[2]):
            row = dict(layer=layer, head=head)
            for name, results in by_kind.items():
                row[name] = {key: value[layer, head].tolist() for key, value in results.items()}
            row["value"].update(score_p05=float(value_p05[layer, head]), score_p95=float(value_p95[layer, head]))
            if coefficients.size:
                row["polynomial_coefficients_ascending"] = coefficients[layer, head].tolist()
            rows.append(row)
    return rows


def reset_factors(params, model):
    """Return a new state with precisely the static per-head factors at their reference initialization."""
    if (model.attention_coefficient_parameterization != "sum_of_squares"
            or model.attention_static_sos_parameterization != "direct"
            or model.attention_coefficient_initialization != "taylor"
            or model.attention_coefficient_sharing != "per_head"):
        raise ValueError("Expected per-head static SoS in direct Taylor factor coordinates")
    name = ("polynomial_square_factors",)
    leaves = list(nnx.to_flat_state(params))
    matching = [value for path, value in leaves if path == name]
    if len(matching) != 1 or matching[0].shape != (model.num_layers, model.num_heads, model.attention_degree + 1):
        raise ValueError("Expected a single layer-by-head polynomial_square_factors tensor")
    trained = matching[0][...]
    reference = jnp.broadcast_to(jnp.asarray(taylor_square_factors(model.attention_degree), trained.dtype), trained.shape)
    reset = nnx.from_flat_state([(path, value.replace(reference) if path == name else value) for path, value in leaves])
    return reset, float(jnp.max(jnp.abs(reference - trained)))


def evaluate_reset(model, params, plain, prefixes, rule, batch_size):
    reset, max_change = reset_factors(params, model)
    answers = [np.asarray(plain(reset, prefixes[start:start + batch_size]))[:, -1]
               for start in range(0, len(prefixes), batch_size)]
    report = summarize_answers(np.concatenate(answers), prefixes, rule)
    return dict(leaf="polynomial_square_factors", max_absolute_factor_change=max_change,
                **report)


def measure(params, plain, observed, prefixes, rule, batch_size):
    answers, score_rows, weight_rows = [], [], []
    max_error = max_logp_error = 0.
    for start in range(0, len(prefixes), batch_size):
        batch = prefixes[start:start + batch_size]
        observed_logp, scores, weights, coefficients, error = jax.device_get(observed(params, batch))
        logp = np.asarray(plain(params, batch))[:, -1]
        # Only the ordinary model determines the reported answer probabilities.
        np.testing.assert_allclose(logp, observed_logp, rtol=0, atol=3e-5)
        max_logp_error = max(max_logp_error, float(np.max(np.abs(logp - observed_logp))))
        if not math.isfinite(error) or error > .003:
            raise ValueError(f"Pre-RMS head-output replay error {error}")
        max_error = max(max_error, float(error))
        answers.append(logp)
        ab = batch[:, -1] == 18
        score_rows.append(scores[ab])
        weight_rows.append(weights[ab])
    result = summarize_answers(np.concatenate(answers), prefixes, rule)
    ab_tags = prefixes[2::3, :8:2]
    result.update(heads=summarize_heads(np.concatenate(score_rows), np.concatenate(weight_rows), ab_tags, coefficients),
                  max_relative_head_replay_error=max_error, max_observed_logp_error=max_logp_error)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--batch-size", type=int, default=96)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    run = args.run.resolve()
    record = load_run(run)
    best = json.loads((run / "best_validation.json").read_text())
    checkpoint = record["selected_checkpoint"]
    if record["status"] != "complete" or best["step"] != checkpoint["step"]:
        raise ValueError("Expected the completed run's validation-best checkpoint")
    if checkpoint["path"] not in validate_record(run, checkpoint_hashes=True)["verified"]:
        raise ValueError("Selected checkpoint unavailable")
    path = Path(checkpoint["path"])
    if not path.is_absolute():
        path = run / "checkpoints" / str(best["step"])
    config = load_config(run / "config.yaml")
    if (config.model.attention_normalization or config.model.attention_output_scaling != "head_rms_norm"
            or config.model.attention_coefficient_conditioning != "static" or config.train.dtype != "float32"):
        raise ValueError("Expected unnormalized static attention with head RMSNorm in float32")
    graph, params = restore_parent(config, path)
    plain, observed = make_forward(graph, config.model)
    rule, validation = validation_replay(run, config, params, plain, best["validation_nll"])
    prefixes = task.heldout_prefixes(seed=SEED, size=EXAMPLES)
    result = measure(params, plain, observed, prefixes, rule, args.batch_size)
    if config.model.attention_degree is not None:
        result["taylor_reset"] = evaluate_reset(config.model, params, plain, prefixes, rule, args.batch_size)
    result.update(run_id=run.name, rule=rule, examples=EXAMPLES, seed=SEED,
                  prefix_sha256=hashlib.sha256(prefixes.astype("<i4").tobytes()).hexdigest(),
                  checkpoint_validation=validation, checkpoint_step=best["step"],
                  checkpoint_sha256=checkpoint["sha256"], config_sha256=record["config"]["sha256"])
    write_json_atomic(run / "tag_probe.json", result)
    print(f"{run.name} {rule} KL={result['overall']['kl_nats']:.6f} "
          f"both/single={result['queries']['AB']['both_to_single_ratio']:.4f}")


if __name__ == "__main__":
    main()
