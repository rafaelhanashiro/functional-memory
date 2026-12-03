"""Sampled full-sequence LM fitting with exact evaluation on the six color prompts."""
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import tempfile

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.transformer.data.corpora.one_head_games.build import DRAW, ORDERS, WEIGHTS
from scaffolds.transformer.attention.backends.reference import _exact_upcast
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.attention.nonnegative_polynomial import static_square_coefficients
from scaffolds.transformer.data.packed import PackedBatchIterator, load_packed_manifest, manifest_fingerprint
from scaffolds.transformer.training.checkpointing import restore_state, save_state_now
from scaffolds.transformer.training.loop import train_step
from scaffolds.transformer.training.metrics import _write_text_atomic, write_json_atomic
from scaffolds.transformer.training.optim import make_learning_rate_schedule, make_optimizer
from scaffolds.transformer.training.state import create_state


PREFIXES = np.column_stack((ORDERS, np.full(6, DRAW))).astype(np.int32)


def read_split(path, query_ids=(DRAW,)):
    validated = load_packed_manifest(path)
    count = validated[1]["num_sequences"]
    rows = next(PackedBatchIterator(path, sequence_length=5, batch_size=count, validated_manifest=validated))
    if (not np.all(np.sort(rows[:, :3], axis=1) == [0, 1, 2]) or not np.isin(rows[:, 3], query_ids).all()
            or np.any(rows[:, 4] < 0) or np.any(rows[:, 4] >= DRAW)):
        raise ValueError(f"Invalid color game in {path}")
    return rows, manifest_fingerprint(path)


def evaluation_counts(rows, rule):
    """Counts indexed by permutation then answer's position; verify the exact population law."""
    index = np.zeros((3, 3, 3), dtype=int)
    index[tuple(ORDERS.T)] = np.arange(6)
    perm = index[tuple(rows[:, :3].T)]
    pos = np.argmax(rows[:, :3] == rows[:, 4, None], axis=1)
    counts = np.bincount(3 * perm + pos, minlength=18).reshape(6, 3)
    law = np.asarray(WEIGHTS[rule])[None, :]
    if not np.array_equal(counts * (6 * law.sum()), np.broadcast_to(len(rows) * law, (6, 3))):
        raise ValueError("Evaluation corpus does not realize the exact target distribution on all six prompts")
    return counts


def evaluate_logits(logits, counts):
    """Full-vocabulary population losses and probabilities in prompt-relative order."""
    return evaluate_prompts(logits, counts, PREFIXES, PREFIXES)


def evaluate_prompts(logits, counts, prefixes, answer_ids):
    """Average equally over these prompts, ordering the vocabulary by answer_ids."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.shape != (*prefixes.shape, answer_ids.shape[1]) or not np.isfinite(logits).all():
        raise FloatingPointError("Invalid evaluation logits")
    logits = logits - logits.max(axis=-1, keepdims=True)
    log_probs = logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    prefix_logp = np.take_along_axis(log_probs[:, :3], prefixes[:, 1:, None], axis=-1)[:, :, 0]
    answer_logp = np.take_along_axis(log_probs[:, -1], answer_ids, axis=1)
    truth = counts / counts.sum(axis=1, keepdims=True)
    answer_probs = np.exp(answer_logp)
    exact_nll = -(truth * answer_logp[:, :3]).sum(axis=1)
    kl = (truth * (np.log(truth) - answer_logp[:, :3])).sum(axis=1)
    errors = np.abs(answer_probs - np.pad(truth, ((0, 0), (0, answer_ids.shape[1] - 3))))
    return dict(answer_kl=float(kl.mean()), answer_nll=float(exact_nll.mean()),
                max_probability_error=float(errors.max()), mean_answer_probs=answer_probs.mean(axis=0).tolist(),
                validation_nll=float((exact_nll - prefix_logp.sum(axis=1)).mean() / 4)), answer_probs


class DrawTrace:
    def before_norm(self, q, k, v, native, parameters, output_norm_scale, x):
        # The reference strips convert projected BF16 operands to FP32 for score and value products.
        q, k, v = (_exact_upcast(item, jnp.float32) for item in (q, k, v))
        scores = jnp.einsum("bd,btd->bt", q[:, -1, 0], k[:, :, 0]) / np.sqrt(q.shape[-1])
        if parameters.get("exp_shift") == "row_max":
            weights = jnp.exp(scores - scores.max(axis=1, keepdims=True))
            coefficients = jnp.empty(0)
        else:
            coefficients = static_square_coefficients(parameters["polynomial_square_factors"], 4).reshape(5)
            weights = jnp.polyval(coefficients[::-1], scores, unroll=5)
        replay = jnp.einsum("bt,btd->bd", weights, v[:, :, 0])
        head = native[:, -1, 0].astype(jnp.float32)
        error = jnp.max(jnp.max(jnp.abs(replay - head), axis=-1)
                        / jnp.maximum(jnp.max(jnp.abs(head), axis=-1), 1e-7))
        self.result = scores, weights, coefficients, error
        return native

    def after_norm(self, outputs):
        return outputs


def forward(graph, params, prefixes=PREFIXES):
    return nnx.merge(graph, params)(jnp.asarray(prefixes), deterministic=True).astype(jnp.float32)


def probe_forward(graph, params, prefixes=PREFIXES):
    trace = DrawTrace()
    handle = head_output_probe.set(trace)
    try:
        logits = forward(graph, params, prefixes)
    finally:
        head_output_probe.reset(handle)
    return logits, trace.result


@dataclass(frozen=True)
class GameEvaluation:
    prefixes: np.ndarray
    counts: Callable
    evaluate: Callable
    query_rules: dict | None = None


SINGLE_RULE = GameEvaluation(PREFIXES, evaluation_counts, evaluate_logits)


def snapshot(state, counts, row, probe, game=SINGLE_RULE):
    logits, (scores, weights, coefficients, error) = jax.device_get(probe(state.params))
    metrics, probs = game.evaluate(logits, counts)
    if not np.isclose(metrics["answer_kl"], row["answer_kl"], atol=2e-7, rtol=2e-5):
        raise ValueError("Instrumented checkpoint answer loss differs from its selected evaluation")
    # Native heads return their sum in V's dtype; the reference replay keeps the unrounded FP32 sum.
    if not np.isfinite(error) or error > .012 or not np.isfinite(weights).all():
        raise ValueError(f"Recovered DRAW weights fail native BF16 value-sum check ({error})")
    permutations = []
    for prefix, prob, score, weight in zip(game.prefixes, probs, scores, weights, strict=True):
        sample = dict(colors=prefix[:3].tolist(), answer_probs=prob.tolist(), scores=score.tolist(),
                      weights=weight.tolist())
        if game.query_rules:
            query = int(prefix[3])
            sample.update(query_token=query, rule=game.query_rules[query])
        permutations.append(sample)
    return dict(step=row["step"], head_replay_relative_error=float(error),
                polynomial_coefficients=coefficients.tolist(), permutations=permutations)


def reached_target(rows, settings):
    tail = rows[-settings["patience_evals"]:]
    return (len(tail) == settings["patience_evals"] and tail[-1]["step"] >= settings["min_stop_step"]
            and all(r["step"] > settings["decay_steps"] and r["answer_kl"] <= settings["answer_kl_tolerance"]
                    and r["max_probability_error"] <= settings["max_probability_error"]
                    and all(rule["answer_kl"] <= settings["answer_kl_tolerance"]
                            for rule in r.get("by_rule", {}).values()) for r in tail))


def _checkpoints(root):
    return sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())


def _save_checkpoint(root, state, row):
    # Publish parameters, AdamW state, RNG/data cursor (the step), and its evaluation atomically.
    scratch = root.parent / ".runtime"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="one-head-state-") as tmp:
        staged = Path(tmp) / "bundle"
        save_state_now(staged, state)
        write_json_atomic(staged/"evaluation.json", row)
        staged.rename(root / str(row["step"]))


def fit(config, rule, *, run_dir, convergence, on_eval=None, game=SINGLE_RULE):
    """Return terminal and validation-best metrics. The launcher prunes the final latest after closeout."""
    run = Path(run_dir)
    root = run / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    max_steps, batch_size = config.optim.total_steps, config.data.batch_size
    cadence = config.train.eval_every
    if (not 0 < convergence["decay_steps"] <= convergence["low_lr_step"] <= max_steps
            or convergence["low_lr_step"] % cadence or config.model.dropout != 0):
        raise ValueError("Invalid one-head convergence schedule or nonzero dropout")
    query_ids = np.unique(game.prefixes[:, 3])
    data, train_hash = read_split(config.data.train_manifest, query_ids)
    evaluation, eval_hash = read_split(config.data.eval_manifest, query_ids)
    if len(data) != batch_size * max_steps:
        raise ValueError("Packed training stream must cover exactly the maximum run length")
    counts = game.counts(evaluation, rule)
    identity = dict(train_manifest_sha256=train_hash, eval_manifest_sha256=eval_hash, train_examples=len(data),
                    eval_examples=len(evaluation), eval_counts_by_permutation_and_answer_position=counts.tolist())
    write_json_atomic(run/"data_identity.json", identity)
    seed = jax.random.PRNGKey(config.train.seed)
    # Optax clamps the warmup/cosine schedule to its floor beyond decay_steps.
    primary = deepcopy(config)
    primary.optim.total_steps = convergence["decay_steps"]
    state = create_state(primary, seed)
    learning_rate = make_learning_rate_schedule(primary)
    # All phases must retain the same AdamW state tree, including the Optax schedule counter.
    floors = [(convergence["low_lr_step"], convergence["final_lr"])]
    if "late_lr_step" in convergence or "late_lr" in convergence:
        late_step, late_lr = convergence["late_lr_step"], convergence["late_lr"]
        if (not convergence["low_lr_step"] < late_step < max_steps or late_step % cadence
                or not 0 < late_lr < convergence["final_lr"]):
            raise ValueError("Invalid late learning-rate change")
        floors.append((late_step, late_lr))
    phases = [(0, None, state.tx)]
    for step, rate in floors:
        lower = deepcopy(primary)
        lower.optim.warmup_steps = 1
        lower.optim.learning_rate = lower.optim.min_learning_rate = rate
        phases.append((step, rate, make_optimizer(lower)))

    def phase_at(step):
        return next((rate, optimizer) for start, rate, optimizer in reversed(phases) if start <= step)

    parameter_count = sum(x.size for x in jax.tree.leaves(state.params))
    graph = state.graphdef
    eval_forward = jax.jit(lambda params: forward(graph, params, game.prefixes))
    probe = jax.jit(lambda params: probe_forward(graph, params, game.prefixes))

    def evaluate(current):
        return game.evaluate(eval_forward(current.params), counts)[0]

    state, best, terminal, reason = train_evaluated(config, run, state, data, evaluate, phase_at, learning_rate,
            lambda rows: reached_target(rows, convergence), on_eval, "lowest_answer_kl_latest_on_tie")
    best_state = state if terminal["step"] == best["step"] else restore_state(root / str(best["step"]), state)
    terminal_probe = snapshot(state, counts, terminal, probe, game)
    best_probe = terminal_probe if terminal["step"] == best["step"] else snapshot(best_state, counts, best, probe, game)
    write_json_atomic(run / "head_probe.json", dict(terminal=terminal_probe, best=best_probe))
    return dict(terminal=terminal, best=best, parameter_count=parameter_count, fit_steps=terminal["step"],
                stop_reason=reason)


def train_evaluated(config, run, state, data, evaluate, phase_at, learning_rate, should_stop, on_eval, selection_rule):
    """Train from sampled rows and keep checkpoints by the supplied validation answer KL."""
    root = run / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    seed = jax.random.PRNGKey(config.train.seed)
    max_steps, batch_size, cadence = config.optim.total_steps, config.data.batch_size, config.train.eval_every
    @jax.jit
    def train_interval(current, batches):
        def one_update(carry, batch):
            return train_step(carry, batch, jax.random.fold_in(seed, carry.step))
        return jax.lax.scan(one_update, current, batches)

    metrics_file = run / "metrics.jsonl"
    saved = _checkpoints(root)
    rows = []
    if saved:
        latest = saved[-1]
        state = restore_state(root / str(latest), state)
        rows = [json.loads(line) for line in metrics_file.read_text().splitlines()] if metrics_file.exists() else []
        rows = [r for r in rows if r["step"] < latest]
        rows.append(json.loads((root / str(latest) / "evaluation.json").read_text()))
        if [r["step"] for r in rows] != [*range(0, latest, cadence), latest]:
            raise ValueError("Canonical evaluation history is missing before the latest checkpoint")
    current = int(state.step)
    if rows and current != rows[-1]["step"]:
        raise ValueError("Restored step differs from saved metrics")
    best = min(rows, key=lambda r: (r["answer_kl"], -r["step"])) if rows else None
    if best and not (root / str(best["step"])).is_dir():
        raise ValueError("Missing validation-best checkpoint")

    interval_loss = None
    while True:
        if not rows or rows[-1]["step"] != current:
            info = evaluate(state)
            previous_step = max(0, current - 1)
            fixed_rate, _ = phase_at(previous_step)
            lr = float(learning_rate(previous_step)) if fixed_rate is None else fixed_rate
            row = dict(step=current, examples=current * batch_size, train_nll=interval_loss, learning_rate=lr, **info)
            _save_checkpoint(root, state, row)
            rows.append(row)
            if best is None or row["answer_kl"] <= best["answer_kl"]:
                best = row
            if on_eval:
                on_eval(row)
        _write_text_atomic(metrics_file, "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in rows))
        write_json_atomic(run/"best_validation.json", dict(**best, selection_rule=selection_rule))
        for step in _checkpoints(root):
            if step not in {current, best["step"]}:
                shutil.rmtree(root / str(step))
        if should_stop(rows) or current == max_steps:
            break
        end = min(current + cadence, max_steps)
        _, optimizer = phase_at(current)
        if state.tx is not optimizer:
            state = state.replace(tx=optimizer)
        batch = data[current * batch_size:end * batch_size].reshape(-1, batch_size, 5)
        state, losses = train_interval(state, jnp.asarray(batch))
        losses = np.asarray(losses)
        failed = np.flatnonzero(~np.isfinite(losses))
        if failed.size:
            failure_step = current + 1 + int(failed[0])
            error = FloatingPointError(f"Nonfinite training loss or update at step {failure_step}")
            error.step = failure_step
            raise error
        interval_loss = float(losses.mean(dtype=np.float64))
        current = end

    return state, best, rows[-1], "target_reached" if should_stop(rows) else "budget_reached"
