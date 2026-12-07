"""Train the shared Transformer++ on color-bound keys and evaluate unseen query–key pairs."""
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from experiments.bottom_up.color_game_fit import forward, train_evaluated
from scaffolds.transformer.data.corpora.bit_pattern_games.build import (
    HELDOUT, RULES, answer_probabilities, evaluation_prompts, match_counts,
)
from scaffolds.transformer.data.packed import PackedBatchIterator, load_packed_manifest, manifest_fingerprint
from scaffolds.transformer.training.metrics import write_json_atomic
from scaffolds.transformer.training.optim import make_learning_rate_schedule
from scaffolds.transformer.training.state import TrainState, create_state


class BitColorEmbedding(nnx.Module):
    """Represent a pattern as four shared signed bit vectors plus its color or query role."""

    def __init__(self, native):
        self.embedding = nnx.Param(native.embedding[...][:8])
        self.embedding.set_metadata(weight_decay=False)
        self.dtype = native.dtype

    def __call__(self, tokens):
        table = self.embedding[...]
        sign = 2 * ((tokens[..., None] >> jnp.arange(4)) & 1).astype(jnp.float32) - 1
        bits = jnp.einsum("...i,ih->...h", sign, table[:4], precision=jax.lax.Precision.HIGHEST)
        roles = jnp.minimum(tokens // 16, 3)
        values = (bits + table[4 + roles]) / np.sqrt(5.)
        # Answer IDs are targets in this task. Their input representation, if requested,
        # consists solely of the corresponding color vector.
        result = jnp.where((tokens >= 64)[..., None], table[4 + jnp.clip(tokens - 64, 0, 2)], values)
        return result.astype(self.dtype)


def bit_state(config, seed):
    if config.model.tie_embeddings or config.model.vocab_size != 67 or config.model.max_seq_len != 4:
        raise ValueError("Expected 67 tokens, four input positions, and an untied vocabulary readout")
    original = create_state(config, seed)
    model = nnx.merge(original.graphdef, original.params)
    model.token_embedding = BitColorEmbedding(model.token_embedding)
    graph, params = nnx.split(model, nnx.Param)
    # Only the eight component rows enter checkpoints and AdamW's state.
    return TrainState.create(graph, params=params, tx=original.tx)


def read_rows(path):
    manifest = load_packed_manifest(path)
    count = manifest[1]["num_sequences"]
    return next(PackedBatchIterator(path, sequence_length=5, batch_size=count, validated_manifest=manifest))


def read_inputs(config, rule, run):
    data = read_rows(config.data.train_manifest)
    eval_rows = read_rows(config.data.eval_manifest)
    if len(data) != config.data.batch_size * config.optim.total_steps:
        raise ValueError("Training shard length does not cover the frozen update budget")
    # Validate in chunks to bound the size of temporary arrays.
    for start in range(0, len(data), 16384):
        batch = data[start:start + 16384]
        records, query = batch[:, :3], batch[:, 3] - 48
        if (not np.all(np.sort(records // 16, axis=1) == [0, 1, 2]) or query.min() < 0 or query.max() >= 16
                or batch[:, 4].min() < 64 or batch[:, 4].max() > 66):
            raise ValueError("Invalid bit pattern training row")
        if HELDOUT[query[:, None], records % 16].any():
            raise ValueError("Training row contains a held-out pair")
    seen, heldout = (evaluation_prompts(split) for split in ("seen", "heldout"))
    if not np.array_equal(eval_rows[:, :4], np.concatenate((seen, heldout))):
        raise ValueError("Evaluation manifest differs from the registered prompts")
    identity = dict(train_manifest_sha256=manifest_fingerprint(config.data.train_manifest),
                    eval_manifest_sha256=manifest_fingerprint(config.data.eval_manifest),
                    train_examples=len(data), eval_examples=len(eval_rows),
                    train_support_prompts=len(seen), heldout_prompts=len(heldout))
    write_json_atomic(run / "data_identity.json", identity)
    return data, {split: (prefix, answer_probabilities(prefix, rule))
                  for split, prefix in (("train_support", seen), ("heldout", heldout))}


def evaluate_split(predict, params, prefixes, targets, chunk_size=128):
    """Conditional answer KL uses the original 67-way probabilities, averaged over prompts."""
    loss_sum = kl_sum = uniform_sum = full_sum = noncolor_sum = 0.
    worst = 0.
    tail_prompt_count = 0
    tail_prediction = np.zeros(3)
    tail_target = np.zeros(3)
    record_counts = np.zeros(5, dtype=int)
    predicted_by_matches = np.zeros(5)
    target_by_matches = np.zeros(5)
    for start in range(0, len(prefixes), chunk_size):
        x = prefixes[start:start + chunk_size]
        y = targets[start:start + chunk_size]
        logits = np.asarray(predict(params, x), dtype=np.float64)
        if logits.shape != (len(x), 4, 67) or not np.isfinite(logits).all():
            raise FloatingPointError("Invalid bit-pattern Transformer logits")
        logits = logits - logits.max(axis=-1, keepdims=True)
        log_p = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
        color_log_p = log_p[:, -1, 64:]
        answer_nll = -(y * color_log_p).sum(axis=1)
        entropy = -(y * np.log(y)).sum(axis=1)
        prefix_nll = -np.take_along_axis(log_p[:, :3], x[:, 1:, None], axis=-1).sum()
        loss_sum += answer_nll.sum()
        kl_sum += (answer_nll - entropy).sum()
        uniform_sum += (np.log(3.) - entropy).sum()
        full_sum += (answer_nll.sum() + prefix_nll) / 4.
        noncolor_sum += np.exp(log_p[:, -1, :64]).sum()
        predicted = np.exp(color_log_p)
        worst = max(worst, np.abs(predicted - y).max())
        # match_counts indexes positions; targets and predictions index color IDs.
        positions_by_color = np.argsort(x[:, :3] // 16, axis=1)
        color_matches = np.take_along_axis(match_counts(x), positions_by_color, axis=1)
        matches = color_matches.ravel()
        tail_cases = (np.sort(color_matches, axis=1) == [0, 2, 4]).all(axis=1)
        ordered_colors = np.argsort(color_matches[tail_cases], axis=1)
        tail_prompt_count += int(tail_cases.sum())
        tail_prediction += np.take_along_axis(predicted[tail_cases], ordered_colors, axis=1).sum(axis=0)
        tail_target += np.take_along_axis(y[tail_cases], ordered_colors, axis=1).sum(axis=0)
        record_counts += np.bincount(matches, minlength=5)
        predicted_by_matches += np.bincount(matches, weights=predicted.ravel(), minlength=5)
        target_by_matches += np.bincount(matches, weights=y.ravel(), minlength=5)
    n = len(prefixes)
    by_matches = {str(m): dict(records=int(k), target=float(target_by_matches[m] / k),
                               predicted=float(predicted_by_matches[m] / k))
                  for m, k in enumerate(record_counts) if k}
    tail_cases = dict(prompts=tail_prompt_count, match_counts=[0, 2, 4],
                      predicted=(tail_prediction / tail_prompt_count).tolist() if tail_prompt_count else None,
                      target=(tail_target / tail_prompt_count).tolist() if tail_prompt_count else None)
    return dict(answer_nll=float(loss_sum / n), by_matches=by_matches, zero_two_four=tail_cases, answer_kl=float(kl_sum / n),
                uniform_answer_kl=float(uniform_sum / n), validation_nll=float(full_sum / n),
                mean_noncolor_mass=float(noncolor_sum / n), max_probability_error=float(worst))


def fit(config, rule, *, run_dir, convergence, on_eval=None, game=None):
    if rule not in RULES or config.model.dropout != 0:
        raise ValueError("Unknown bit rule or nonzero dropout")
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    data, splits = read_inputs(config, rule, run)
    state = bit_state(config, jax.random.PRNGKey(config.train.seed))
    graph = state.graphdef
    predict = jax.jit(lambda params, inputs: forward(graph, params, inputs))
    schedule = make_learning_rate_schedule(config)

    def evaluate(current):
        by_split = {split: evaluate_split(predict, current.params, *values) for split, values in splits.items()}
        seen = by_split["train_support"]
        return dict(by_split=by_split, **{k: seen[k] for k in ("answer_kl", "validation_nll", "max_probability_error")})

    optimizer = state.tx
    _, best, terminal, reason = train_evaluated(config, run, state, data, evaluate, lambda _: (None, optimizer),
            schedule, lambda _: False, on_eval, "lowest_seen_answer_kl_latest_on_tie")
    return dict(terminal=terminal, best=best, fit_steps=terminal["step"], stop_reason=reason,
                parameter_count=sum(x.size for x in jax.tree.leaves(state.params)),
                model_metadata=dict(input_embedding="shared_signed_four_bits_plus_color_or_query_role",
                                    input_basis_rows=8, vocabulary_readout=67))
