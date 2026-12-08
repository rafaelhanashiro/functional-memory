"""Qualify plain scaled dot-product attention at Q/K width 64: four kernels without QK normalization.

Each run is a completed QK-norm partner's recipe at one or two times the partner's learning rate, with QK
normalization removed: no RMSNorm on q and k, no learned Q/K channel gains and no learned per-head score scale, so a
score is <RoPE(q), RoPE(k)> / sqrt(d_K) (``model.qk_norm`` and ``model.qk_norm_head_scale`` false; the unused QK fields
keep the partner's values). The partners are each kernel's run at the recipe's rate, 1e-3:

- exp, ``r6a76e7fbde45`` (fused Triton), which takes the row-maximum shift as every new run does;
- static m = 8, ``r9c69dd7cfc8d`` (Mosaic);
- the tanh query polynomial at degree eight with W decay, ``r25fffc16c2f3`` (Mosaic);
- e^s h_t(z), z = softplus(s), with a degree-eight query SoS core, ``raeaa47865867`` (Mosaic).

Without QK normalization the scores grew until the Mosaic kernel's unshifted e^s overflowed FP32 (both e^s h_t(z) runs
stopped in warmup), so e^s h_t(z) also trains on the row-power shifted fused kernel (``model.attention_backend: fused``
and ``model.attention_polynomial_shift: row_power``, attention/shifted_polynomial.py: the same function, finite at any
score), the partner's recipe otherwise. Its acceptance adds the kernel's width-64 cases, e^s h_t(z) among them
(tests/test_shifted_polynomial_key_width.py), on the allocated GPU.

Every partner predates head RMSNorm's max-abs prescale, which the runs take, as every new run does (the same function).
Warmup, horizon, clipping, seed, data order, initialization and every other model setting are the partner's; the
schedule's peak and floor scale together. The partners read Kennel's manifests and these runs read ORCD's byte copies,
which the initialization check hashes on the allocation. Initialization: every initial array of the partner's but the
three QK-norm arrays, bit for bit (they draw no randomness). All train on ORCD's H100s, where the partners' kernels and
the shifted kernel at width 64 are qualified, on one GPU.
"""
import argparse
from dataclasses import replace
from functools import partial
import hashlib
from pathlib import Path
import sys

from experiments.transformer_pp import key_width_acceptance, softplus_sos_acceptance
from experiments.transformer_pp.learning_rate_acceptance import MANIFEST_SHA256, PRESCALE, RATES
from scaffolds.transformer.acceptance import attention_spec, comparison_recipe, main as run_acceptance
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.base import validate_config

RUNS = Path(__file__).resolve().parent / "runs"
# Each kernel's QK-norm partner at the recipe's rate: its run, recipe SHA256, and the backend the runs train on.
PARTNERS = {
    "exponential": ("r6a76e7fbde45", "599dc40917e12a8308ae41fcb39623e1871e43fbd6d35402692d25f02450eee6", "fused"),
    "static": ("r9c69dd7cfc8d", "f17be1f96b471b36d6c0369b4e4e7dc1ac93b0960376c920b8b40972760c9b8f", "mosaic"),
    "query": ("r25fffc16c2f3", "ffa72e4d99f016bedfd07b7b858199734d71596b3af18a325813bd810e3620b2", "mosaic"),
    "exp_prefactor_softplus_sos": ("raeaa47865867",
                                   "6225bc0496c3da72aa51b4be41540cd0f88219f1622364dad16b972058102a9c", "mosaic"),
    # The same partner on the row-power shifted fused kernel.
    "exp_prefactor_softplus_sos_row_power": ("raeaa47865867",
                                             "6225bc0496c3da72aa51b4be41540cd0f88219f1622364dad16b972058102a9c",
                                             "fused"),
}
SCALES = (1.0, 2.0)
# The QK-norm runs at twice the rate, the comparisons at 2x (static m = 8's through learning_rate_acceptance).
TWICE_RATE_COMPARISONS = {"exponential": "r19dfa87cb7ed", "static": "rc6c874325e51", "query": "r90776a5d4175",
                          "exp_prefactor_softplus_sos": "r39d0469cc122"}
PLAIN_QK = {"qk_norm": False, "qk_norm_head_scale": False}
# Settings every new run of the partner's function takes (scaffolds.records create), and the shifted kernel.
PARTNER_CHANGES = {"exponential": {"attention_exp_shift": "row_max"},
                   "exp_prefactor_softplus_sos_row_power": {"attention_backend": "fused",
                                                            "attention_polynomial_shift": "row_power"}}
ORCD_MANIFESTS = {"train_manifest": "/home/rafah/projects/ofm/datasets/fineweb_12b/train/manifest.json",
                  "eval_manifest": "/home/rafah/projects/ofm/datasets/fineweb_12b/eval/manifest.json"}
QK_ARRAYS = ("qk_norm_q_gain", "qk_norm_k_gain", "qk_norm_head_log_scale")
GPU_TYPES = ("H100",)
# The row-power shifted kernel's cases at Q/K width 64.
WIDTH_TESTS = "scaffolds/transformer/tests/test_shifted_polynomial_key_width.py"
EXECUTION_KEYS = ("workdir", "checkpoint_dir", "source_commit", "wandb_run_name", "wandb_group", "wandb_dir",
                  "wandb_mode")


def partner_config(key):
    run, digest, _ = PARTNERS[key]
    path = RUNS / run / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"The partner recipe {run} changed")
    return load_config(path)


def recipe(key, scale):
    """The plain-QK run of a partner at ``scale`` times its learning rate."""
    partner = partner_config(key)
    model = replace(partner.model, **PLAIN_QK, attention_head_rms_prescale=PRESCALE, **PARTNER_CHANGES.get(key, {}))
    optim = replace(partner.optim, **{name: getattr(partner.optim, name) * scale for name in RATES})
    config = replace(partner, model=model, optim=optim, data=replace(partner.data, **ORCD_MANIFESTS))
    config.train.wandb_run_name = None
    validate_config(config)
    return config


def _compared(config):
    entry = comparison_recipe(config)
    for name in EXECUTION_KEYS:
        entry["train"].pop(name, None)
    return entry


def _changed(actual, expected):
    return sorted(f"{section}.{name}" for section in set(actual) | set(expected)
                  for name in set(actual.get(section, {})) | set(expected.get(section, {}))
                  if actual.get(section, {}).get(name) != expected.get(section, {}).get(name))


def match(config):
    """The partner and rate scale the recipe is, or ValueError naming the closest one's differing settings."""
    validate_config(config)
    if config.model.qk_norm is not False or config.model.qk_norm_head_scale:
        raise ValueError("A plain-QK run sets model.qk_norm and model.qk_norm_head_scale false")
    # comparison_recipe holds the prescale at its historical value; every new run takes max_abs.
    if config.model.attention_head_rms_prescale != PRESCALE:
        raise ValueError(f"A plain-QK run evaluates head RMSNorm with the {PRESCALE} prescale")
    actual = _compared(config)
    closest = None
    for key in PARTNERS:
        for scale in SCALES:
            changed = _changed(actual, _compared(recipe(key, scale)))
            if not changed:
                return key, scale
            if closest is None or len(changed) < len(closest[2]):
                closest = (key, scale, changed)
    key, scale, changed = closest
    raise ValueError(f"Settings differ from {PARTNERS[key][0]} without QK normalization at {scale:g} times its "
                     f"rate: {changed}")


def check_recipe(config):
    match(config)


def check_initialization(config):
    """The partner's initial arrays but exactly the QK-norm ones, bit for bit, and ORCD's manifest copies."""
    import numpy as np

    key, scale = match(config)
    for name, digest in MANIFEST_SHA256.items():
        if hashlib.sha256(Path(getattr(config.data, name)).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"data.{name} is not a byte copy of the partner's dataset manifest")
    actual = key_width_acceptance.flat_initial_parameters(config)
    original = key_width_acceptance.flat_initial_parameters(partner_config(key))
    removed, added = set(original) - set(actual), set(actual) - set(original)
    if removed != set(QK_ARRAYS) or added:
        raise RuntimeError(f"Plain QK must remove exactly {QK_ARRAYS}; removed {sorted(removed)}, added {sorted(added)}")
    if any(actual[path].dtype != original[path].dtype or actual[path].shape != original[path].shape
           or not np.array_equal(actual[path], original[path]) for path in actual):
        raise RuntimeError(f"Initial parameters differ from the partner {PARTNERS[key][0]}'s")
    model = config.model
    removed_count = sum(int(original[path].size) for path in removed)
    if removed_count != 2 * model.num_layers * model.qk_head_dim + model.num_layers * model.num_heads:
        raise RuntimeError(f"Removed {removed_count} QK-norm parameters, not the gains and head scales")
    return {"partner_run_id": PARTNERS[key][0], "learning_rate_scale": scale, "shared_arrays": len(actual),
            "removed_qk_norm_parameters": removed_count, "all_shared_arrays_identical": True}


def _unique(paths):
    return tuple(dict.fromkeys(paths))


def experiment_spec(config, *, entry_module):
    key, _ = match(config)
    shared = attention_spec(config, entry_module=entry_module)
    cpu_tests = [*shared.cpu_tests, "experiments/transformer_pp/tests/test_plain_qk_acceptance.py"]
    gpu_tests = list(shared.gpu_tests)
    if key == "exponential":
        gpu_tests.extend(key_width_acceptance.GPU_TESTS["exponential"])
    if key in ("exp_prefactor_softplus_sos", "exp_prefactor_softplus_sos_row_power"):
        # The partner's adapter's suites: the softplus SoS core and the score prefactor.
        cpu_tests.extend((*softplus_sos_acceptance.CPU_TESTS, *softplus_sos_acceptance.PREFACTOR_CPU_TESTS))
    if key == "exp_prefactor_softplus_sos":
        gpu_tests.extend((*softplus_sos_acceptance.GPU_TESTS, *softplus_sos_acceptance.PREFACTOR_GPU_TESTS))
    if key == "exp_prefactor_softplus_sos_row_power":
        # The shifted kernel's width-64 cases beside its own (the shared selection) on the allocated GPU; the Mosaic
        # suites qualify kernels these runs never train on.
        cpu_tests.append(WIDTH_TESTS)
        gpu_tests.append(WIDTH_TESTS)
    return replace(shared, check_config=check_recipe, required_backend=PARTNERS[key][2],
                   check_initialization=check_initialization, cpu_tests=_unique(cpu_tests),
                   gpu_tests=_unique(gpu_tests))


def require_gpu_type(argv) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("--gpu-type", default="H100")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--runtime-env", action="store_true")
    args = parser.parse_known_args(argv)[0]
    if args.runtime_env:
        return
    if args.gpu_type.upper() not in GPU_TYPES or args.gpu_count != 1:
        raise ValueError(f"Plain-QK runs qualify and train on one {' or '.join(GPU_TYPES)}, not "
                         f"{args.gpu_count} {args.gpu_type}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    require_gpu_type(argv)
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
