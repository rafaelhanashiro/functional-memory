"""Fix per-head margins and match the auxiliary bias-gradient norm to 10% of NLL on ordinary training inputs."""
import argparse
import hashlib
import json
from pathlib import Path

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.attention.weight_margin import collect
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.packed import PackedBatchIterator
from scaffolds.transformer.training.coefficient_fit import restore_parent
from scaffolds.transformer.training.loop import cross_entropy_loss


STUDY = Path(__file__).resolve().parent
CONTROLS = {"static": "r6f55fe172f41", "query": "r1422e8000207"}
STEPS = (7501, 7502, 7503)


class Values:
    def __init__(self):
        self.samples = []

    def before_norm(self, q, k, v, z, operands, gain, x):
        self.samples.append(jnp.sqrt(jnp.mean(v[:, ::16].astype(jnp.float32)**2, axis=-1)))
        return z

    def after_norm(self, y):
        return y


def calibrate(mode):
    run = STUDY / "runs" / CONTROLS[mode]
    config = load_config(run / "config.yaml")
    record = json.loads((run / "record.json").read_text())
    checkpoint = record["selected_checkpoint"]
    assert Path(checkpoint["path"]).name == "7500"
    graph, params = restore_parent(config, Path(checkpoint["path"]))
    def batches(step):
        return next(PackedBatchIterator(config.data.train_manifest, batch_size=8,
                                        sequence_length=config.data.sequence_length,
                                        start_sequence=(step-1)*config.data.batch_size))

    @jax.jit
    def value_rms(params, tokens):
        probe = Values()
        token = head_output_probe.set(probe)
        try:
            nnx.merge(graph, params)(tokens[:, :-1], deterministic=True)
        finally:
            head_output_probe.reset(token)
        return jnp.stack(probe.samples)
    inputs = [batches(step) for step in STEPS]
    rms = np.concatenate([np.asarray(value_rms(params, b)) for b in inputs], axis=1)
    delta = 2*np.sqrt(config.model.rms_norm_eps)/np.median(rms, axis=(1,2))
    delta = tuple(tuple(map(float, row)) for row in delta)
    coord = "query_polynomial_bias" if mode == "query" else "polynomial_coefficients"

    @jax.jit
    def gradient_norms(params, batch):
        def objectives(params):
            with collect(delta) as margin:
                y = nnx.merge(graph, params)(batch[:, :-1], deterministic=True)
            return cross_entropy_loss(y, batch[:, 1:]), margin.mean()
        (nll, mass), backward = jax.vjp(objectives, params)
        norm = lambda x: jnp.linalg.norm(x[0][coord][...])
        return nll, mass, norm(backward((jnp.ones_like(nll), jnp.zeros_like(mass)))), norm(
            backward((jnp.zeros_like(nll), jnp.ones_like(mass))))
    probes = []
    for step, batch in zip(STEPS, inputs, strict=True):
        loss, mass, lm, aux = map(float, gradient_norms(params, batch))
        if not all(np.isfinite([loss, mass, lm, aux])) or min(lm,aux) <= 0:
            raise ValueError(f"Invalid calibration measurements {loss,mass,lm,aux}")
        probes.append(dict(control_batch=step, sequences=8, batch_sha256=hashlib.sha256(batch.tobytes()).hexdigest(),
                           nll=loss, margin_penalty=mass, nll_bias_gradient_norm=lm,
                           unit_margin_bias_gradient_norm=aux, ratio=aux/lm))
    return dict(control=run.name, checkpoint_sha256=checkpoint["sha256"], checkpoint_step=7500,
                target_bias_gradient_ratio=.1, thresholds=delta,
                strength=.1/float(np.median([p["ratio"] for p in probes])), probes=probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=CONTROLS)
    args = parser.parse_args()
    for mode in ([args.mode] if args.mode else CONTROLS):
        result = calibrate(mode)
        (args.output / f"{mode}_calibration.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(mode, "strength", result["strength"], flush=True)
        jax.clear_caches()
