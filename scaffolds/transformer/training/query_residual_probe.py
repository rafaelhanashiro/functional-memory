"""Sample native score gradients and the coefficient-only change from one optimizer update."""
import hashlib
import math

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.transformer.attention.input_dependent import project_coefficients, readout_probe
from scaffolds.transformer.attention.multihead import head_output_probe

SCORE_EDGES = np.asarray([-np.inf, -4., -2., -1., 0., 1., 2., 4., np.inf])
PROBE_STEPS = (1, 2, 10, 25, 50, 100, 200, 455, 1000, 1500, 2000, 4000, 6376, 7500)
GENERATOR = ("query_polynomial_kernel", "query_polynomial_bias", "query_polynomial_amplitude")


def make_residual_probe(graph, model):
    from scaffolds.transformer.training.loop import cross_entropy_loss

    layers = sorted({0, min(1, model.num_layers - 1), model.num_layers // 2, model.num_layers - 1})
    orders = tuple(range(int(model.attention_coefficient_zero_constant), model.attention_degree + 1))
    factorials = jnp.asarray([math.factorial(r) for r in orders], jnp.float32)

    @jax.jit
    def replay(params, next_generator, tokens):
        time = tokens.shape[1] - 1
        positions = jnp.asarray(np.linspace(0, time - 1, min(16, time), dtype=int))
        shape = (len(layers), tokens.shape[0], len(positions), model.num_heads)

        def forward(raw_delta, coefficient_delta):
            class Trace:
                def __init__(self):
                    self.layer = 0
                    self.rows = []
                    self.features = []

                def readout(self, c, gates):
                    if self.layer in layers:
                        self.features.append(gates[:, positions])
                        c = c.at[:, positions].add(coefficient_delta[layers.index(self.layer)])
                    return c

                def before_norm(self, q, k, v, raw, operands, gain, x):
                    if self.layer in layers:
                        index = layers.index(self.layer)
                        c = operands["query_polynomial_coefficients"][:, positions]
                        self.rows.append((q[:, positions], k, v, x[:, positions], c))
                        raw = raw.at[:, positions].add(raw_delta[index].astype(raw.dtype))
                    self.layer += 1
                    return raw

                def after_norm(self, y):
                    return y

            trace = Trace()
            handle = head_output_probe.set(trace)
            readout = readout_probe.set(trace.readout)
            try:
                logits = nnx.merge(graph, params)(tokens[:, :-1], deterministic=True)
            finally:
                readout_probe.reset(readout)
                head_output_probe.reset(handle)
            loss = cross_entropy_loss(logits, tokens[:, 1:])
            rows = tuple(jnp.stack(col) for col in zip(*trace.rows, strict=True))
            return loss, (*rows, jnp.stack(trace.features))

        diff = jax.value_and_grad(forward, argnums=(0, 1), has_aux=True)
        (loss, (q, k, v, x, c, gates)), (h, native_dc) = diff(
            jnp.zeros((*shape, model.value_head_dim), jnp.float32),
            jnp.zeros((*shape, len(orders)), jnp.float32))
        w, b, a = (item[jnp.asarray(layers)] for item in next_generator)

        def at_frozen_x(x, kernel, bias, amplitude):
            return project_coefficients(
                x, kernel, bias / factorials, amplitude=amplitude, activation="tanh",
                amplitude_scale="factorial", orders=orders if model.attention_coefficient_zero_constant else None)

        new_c = jax.vmap(at_frozen_x)(x, w, b, a)
        return dict(loss=loss, q=q, k=k, v=v, h=h, native_dc=native_dc, gates=gates,
                    coefficients=c, updated_coefficients=new_c, positions=positions)

    def measure(before, after, batches):
        batch = np.asarray(batches)
        tokens = np.ascontiguousarray(batch.reshape(-1, batch.shape[-1])[:2])
        generator = tuple(after[name][...] for name in GENERATOR)
        raw = jax.device_get(replay(before, generator, jnp.asarray(tokens)))
        return summarize(raw, layers, orders, model.attention_query_fixed_base, tokens)

    return measure


def summarize(raw, layers, orders, base, tokens):
    """FP64 decomposition on sampled rows. Sum over sequences, queries and causal keys per head."""
    data = {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}
    q, k, v, h = (data[k] for k in ("q", "k", "v", "h"))
    score = np.einsum("lbqhd,lbkhd->lbhqk", q, k) / np.sqrt(q.shape[-1])
    hv = np.einsum("lbqhd,lbkhd->lbhqk", h, v)
    valid = np.arange(k.shape[2]) <= raw["positions"][:, None]
    score = np.where(valid, score, 0.)
    basis_factor = np.exp(score) if base == "exp_product" else 1.
    c, new_c = (data[key].transpose(0, 1, 3, 2, 4) for key in ("coefficients", "updated_coefficients"))
    bins = np.searchsorted(SCORE_EDGES[1:-1], score, side="right")
    masks = [(bins == i) & valid for i in range(len(SCORE_EDGES)-1)]
    axes = (1, 3, 4)
    def by_bin(array):
        return np.stack([np.sum(array, where=mask, axis=axes) for mask in masks], axis=-1)

    gradients = {key: [] for key in ("bias_signed", "bias_abs", "amplitude_signed", "amplitude_abs")}
    dc = []
    gates = data["gates"].transpose(0, 1, 3, 2, 4)
    for j, r in enumerate(orders):
        pair = hv * basis_factor * score**r
        dc.append(np.sum(pair, where=valid, axis=-1))
        bias = pair / math.factorial(r)
        for name, gradient in (("bias", bias), ("amplitude", bias * gates[..., j, None])):
            gradients[name + "_signed"].append(by_bin(gradient))
            gradients[name + "_abs"].append(by_bin(np.abs(gradient)))
    def residual(coeff):
        value = np.zeros_like(score)
        for r in reversed(range(coeff.shape[-1])):
            value = value * score + coeff[..., r, None]
        return value
    fixed = (np.polynomial.polynomial.polyval(score, [1 / math.factorial(r) for r in range(c.shape[-1])])
             if base == "taylor" else np.exp(score))
    weight = fixed + basis_factor * residual(c)
    delta = basis_factor * residual(new_c - c)
    reconstructed = np.stack(dc, axis=-1).transpose(0, 1, 3, 2, 4)
    native = data["native_dc"]
    return dict(sample_token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(), sample_loss=data["loss"],
                layers=np.asarray(layers), positions=raw["positions"], orders=np.asarray(orders), bin_edges=SCORE_EDGES,
                pair_count=np.stack([mask.sum(axis=axes) for mask in masks],axis=-1),
                weight_sum=by_bin(weight), negative_count=by_bin((weight < 0).astype(np.int64)),
                weight_delta_sum=by_bin(delta), weight_delta_abs=by_bin(np.abs(delta)),
                coefficients=raw["coefficients"], updated_coefficients=raw["updated_coefficients"],
                native_dc=native, reconstructed_dc=reconstructed,
                reconstruction_relative_error=np.linalg.norm(reconstructed-native)/max(1.e-15,np.linalg.norm(native)),
                **{name: np.stack(values, axis=-2) for name, values in gradients.items()})
