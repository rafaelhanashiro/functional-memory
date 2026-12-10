"""Qualify a query-dependent temperature at Q/K width 64: QK RMSNorm's per-token query scale on six Mosaic kernels.

Each run is a completed partner's recipe with the per-token query scale (``model.qk_norm_token_scale: cosine``): after
QK RMSNorm and its gains, and before RoPE, each query is multiplied by exp(gamma_h + a_h cos(w_h, x_t)), with x_t the
attention input, so every score in query t's row takes a per-token, per-head temperature. AdamW decays its direction
w_h alone (``model.qk_norm_token_scale_kernel_weight_decay: true``); a_h starts at zero, so a run starts at its cell's
head scale exp(gamma_h). The cells (degree eight, Mosaic):

1. static e^s h(z), z = softplus(s), at twice the recipe's rate (partner ``r5373bdd75d07``);
2. the tanh query e^s h_t(z) with W decay, at twice the rate (``r39d0469cc122``);
3. static h(z) without the prefactor, at twice the rate, gamma_h starting at log 2 (``r5373bdd75d07``);
4. the query h_t(z) without the prefactor, at twice the rate, gamma_h starting at log 2 (``r39d0469cc122``);
5. the static direct polynomial on raw scores at the recipe's rate (``r9c69dd7cfc8d``);
6. the tanh query direct polynomial with W decay at the recipe's rate (``r25fffc16c2f3``).

Every run evaluates head RMSNorm with the max-abs prescale (the same function), as every new run does; two partners
predate it. Every other setting is the partner's, and the recipes read ORCD's byte copies of the dataset manifests,
which the initialization check hashes on the allocation. Initialization: every initial array of the partner's, bit
for bit, but the head log scales where cells 3 and 4 move their start, plus w_h drawn N(0, 1/width) from the mechanism
stream and a_h = 0 (188,370 parameters at width 896). Each trains on one ORCD Hopper GPU, an H100 or an H200.
"""
import argparse
from dataclasses import replace
from functools import partial
import hashlib
import math
from pathlib import Path
import sys

from experiments.transformer_pp import key_width_acceptance, softplus_sos_acceptance
from experiments.transformer_pp.learning_rate_acceptance import EXECUTION_KEYS, MANIFEST_SHA256, PRESCALE
from scaffolds.transformer.acceptance import (
    attention_spec, comparison_recipe, main as run_acceptance, matches_softmax_backbone_initialization,
)
from scaffolds.transformer.attention.qk_norm import TOKEN_SCALE_PARAMETERS
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.configs.base import validate_config

RUNS = Path(__file__).resolve().parent / "runs"
# Partner run: its recipe's SHA256.
PARTNERS = {
    "r5373bdd75d07": "2f9af45c2f64ddf04a4a521d7fde92904f507566733c0772b3a3a533f10a6cec",
    "r39d0469cc122": "71a089a89c67d4157aaeab4ef8f6f0fe25c199e924cf5b95ab44cb64108c27ab",
    "r9c69dd7cfc8d": "f17be1f96b471b36d6c0369b4e4e7dc1ac93b0960376c920b8b40972760c9b8f",
    "r25fffc16c2f3": "ffa72e4d99f016bedfd07b7b858199734d71596b3af18a325813bd810e3620b2",
}
TOKEN_SCALE = {"qk_norm_token_scale": "cosine", "qk_norm_token_scale_kernel_weight_decay": True}
TWICE_RATE, RECIPE_RATE = (0.002, 0.0002), (0.001, 0.0001)  # peak and floor learning rates
NO_PREFACTOR = {"attention_score_prefactor": "none"}
# Cell: (partner run, (peak, floor) learning rate, initial head scale c with gamma_h(0) = log c, other model changes).
CELLS = {
    "static_exp_sos": ("r5373bdd75d07", TWICE_RATE, 1.0, {}),
    "query_exp_sos": ("r39d0469cc122", TWICE_RATE, 1.0, {}),
    "static_sos": ("r5373bdd75d07", TWICE_RATE, 2.0, NO_PREFACTOR),
    "query_sos": ("r39d0469cc122", TWICE_RATE, 2.0, NO_PREFACTOR),
    "static_direct": ("r9c69dd7cfc8d", RECIPE_RATE, 1.0, {}),
    "query_direct": ("r25fffc16c2f3", RECIPE_RATE, 1.0, {}),
}
QUERY_SOS = ("query_exp_sos", "query_sos")
ORCD_MANIFESTS = {"train_manifest": "/home/rafah/projects/ofm/datasets/fineweb_12b/train/manifest.json",
                  "eval_manifest": "/home/rafah/projects/ofm/datasets/fineweb_12b/eval/manifest.json"}
HEAD_LOG_SCALE = "qk_norm_head_log_scale"
GPU_TYPES = ("H200", "H100")
ADAPTER_TESTS = "experiments/transformer_pp/tests/test_query_temperature_acceptance.py"


def partner_config(run):
    path = RUNS / run / "config.yaml"
    if hashlib.sha256(path.read_bytes()).hexdigest() != PARTNERS[run]:
        raise ValueError(f"The partner recipe {run} changed")
    return load_config(path)


def recipe(cell):
    """The cell's run: its partner's recipe with the per-token query scale."""
    run, (peak, floor), head_scale, changes = CELLS[cell]
    partner = partner_config(run)
    model = replace(partner.model, **TOKEN_SCALE, **changes, qk_norm_head_scale_initial=head_scale,
                    attention_head_rms_prescale=PRESCALE)
    config = replace(partner, model=model, optim=replace(partner.optim, learning_rate=peak, min_learning_rate=floor),
                     data=replace(partner.data, **ORCD_MANIFESTS), train=replace(partner.train, wandb_run_name=None))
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
    """The cell the recipe is, or ValueError naming the closest cell's differing settings."""
    validate_config(config)
    # comparison_recipe holds the prescale at its historical value; every new run takes max_abs.
    if config.model.attention_head_rms_prescale != PRESCALE:
        raise ValueError(f"A query-temperature run evaluates head RMSNorm with the {PRESCALE} prescale")
    actual = _compared(config)
    closest = None
    for cell in CELLS:
        changed = _changed(actual, _compared(recipe(cell)))
        if not changed:
            return cell
        if closest is None or len(changed) < len(closest[1]):
            closest = (cell, changed)
    cell, changed = closest
    raise ValueError(f"Settings differ from the {cell} cell, {CELLS[cell][0]} with the per-token query scale: "
                     f"{changed}")


def check_recipe(config):
    match(config)


def check_manifests(config):
    for name, digest in MANIFEST_SHA256.items():
        if hashlib.sha256(Path(getattr(config.data, name)).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"data.{name} is not a byte copy of the partner's dataset manifest")


def compare_initial_parameters(config, partner) -> dict:
    """The partner's initial arrays, bit for bit, but the head log scales where the run moves their start; the
    token scale adds exactly its direction and amplitude arrays."""
    import numpy as np

    actual = key_width_acceptance.flat_initial_parameters(config)
    original = key_width_acceptance.flat_initial_parameters(partner)
    removed, added = set(original) - set(actual), set(actual) - set(original)
    if removed or added != set(TOKEN_SCALE_PARAMETERS):
        raise RuntimeError(f"The per-token query scale must add exactly {TOKEN_SCALE_PARAMETERS}; removed "
                           f"{sorted(removed)}, added {sorted(added)}")
    model = config.model
    added_count = sum(int(actual[path].size) for path in added)
    if added_count != model.num_layers * model.num_heads * (model.hidden_size + 1):
        raise RuntimeError(f"The per-token query scale added {added_count} parameters, not w_h and a_h per head")
    start = model.qk_norm_head_scale_initial
    moved = {HEAD_LOG_SCALE} if start != partner.model.qk_norm_head_scale_initial else set()
    differing = {path for path, value in original.items() if actual[path].dtype != value.dtype
                 or actual[path].shape != value.shape or not np.array_equal(actual[path], value)}
    if differing != moved:
        raise RuntimeError(f"Initial parameters differ from the partner's: {sorted(differing ^ moved)}")
    log_scale = actual[HEAD_LOG_SCALE]
    if not np.array_equal(log_scale, np.full_like(log_scale, math.log(start))):
        raise RuntimeError(f"The head log scales do not start at log({start:g})")
    return {"shared_arrays": len(original), "head_scale_initial": start, "token_scale_parameters": added_count,
            "all_other_partner_arrays_identical": True}


def check_initialization(config):
    """ORCD's manifest copies; the partner's initial arrays; the softmax backbone and every mechanism array at its
    declared start, w_h's draw included."""
    cell = match(config)
    check_manifests(config)
    run = CELLS[cell][0]
    return {"cell": cell, "partner_run_id": run, **compare_initial_parameters(config, partner_config(run)),
            **matches_softmax_backbone_initialization(config)}


def _unique(paths):
    return tuple(dict.fromkeys(paths))


def experiment_spec(config, *, entry_module):
    cell = match(config)
    shared = attention_spec(config, entry_module=entry_module)
    cpu_tests, gpu_tests = [*shared.cpu_tests, ADAPTER_TESTS], list(shared.gpu_tests)
    if cell in QUERY_SOS:
        # The query SoS partner's suites: the softplus SoS core and, where the run keeps it, the score prefactor.
        cpu_tests.extend(softplus_sos_acceptance.CPU_TESTS)
        gpu_tests.extend(softplus_sos_acceptance.GPU_TESTS)
        if config.model.attention_score_prefactor != "none":
            cpu_tests.extend(softplus_sos_acceptance.PREFACTOR_CPU_TESTS)
            gpu_tests.extend(softplus_sos_acceptance.PREFACTOR_GPU_TESTS)
    return replace(shared, check_config=check_recipe, required_backend="mosaic",
                   check_initialization=check_initialization, cpu_tests=_unique(cpu_tests),
                   gpu_tests=_unique(gpu_tests))


def require_gpu_type(argv) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("--gpu-type", default="H200")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--runtime-env", action="store_true")
    args = parser.parse_known_args(argv)[0]
    if args.runtime_env:
        return
    if args.gpu_type.upper() not in GPU_TYPES or args.gpu_count != 1:
        raise ValueError(f"Query-temperature runs qualify and train on one {' or '.join(GPU_TYPES)}, not "
                         f"{args.gpu_count} {args.gpu_type}")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    require_gpu_type(argv)
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
