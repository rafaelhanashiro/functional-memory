"""Train on sampled tokens and evaluate each selected checkpoint against its teacher."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from scaffolds.launch.frozen import frozen_hash
from scaffolds.records import capture_artifacts, load_run, update_record
from scaffolds.transformer.attention.multihead import head_output_probe
from scaffolds.transformer.attention.unnormalized import _learned_polynomial
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.data.corpora.random_teacher_v1.build import DEFAULT_ARCHITECTURE, teacher
from scaffolds.transformer.data.packed import load_packed_manifest, manifest_fingerprint
from scaffolds.transformer.retention import finalize_run
from scaffolds.transformer.training.coefficient_fit import restore_parent
from scaffolds.transformer.training.loop import run_training
from scaffolds.transformer.training.metrics import write_json_atomic
from scaffolds.transformer.training.state import create_state

ROOT = Path(__file__).resolve().parents[2]
STEPS = (0, 128, 512, 1024, 2048)
EXTENDED_STEPS = (2048, 4096, 6144, 8192)


def forward(graph, temperature=1):
    return jax.jit(lambda params, x: jax.nn.log_softmax(nnx.merge(graph, params)(x, deterministic=True) / temperature, axis=-1))


def relative_entropy(log_p, log_q):
    # Normalize the rounded FP32 log probabilities in double precision for comparisons near zero.
    def normalize(x):
        x = np.asarray(x, dtype=np.float64)
        return x - np.logaddexp.reduce(x, axis=-1, keepdims=True)
    p, q = normalize(log_p), normalize(log_q)
    return (np.exp(p) * (p - q)).sum(axis=-1)


class SignedPairs:
    def __init__(self):
        self.fracs = []

    def before_norm(self, q, k, v, native, parameters, scale, x):
        scores = jnp.einsum("bthd,bshd->bhts", q, k) * q.shape[-1]**-.5
        weights = _learned_polynomial(scores, parameters["polynomial_coefficients"])
        mask = jnp.tri(q.shape[1], dtype=jnp.bool_)
        frac = ((weights < 0) & mask).sum(axis=(0,2,3)) / (q.shape[0] * mask.sum())
        self.fracs.append(frac)
        return native

    def after_norm(self, outputs):
        return outputs


def make_reference(cfg, directory):
    manifest_path = directory/"test"/"manifest.json"
    _, manifest = load_packed_manifest(manifest_path)
    meta = manifest["metadata"]["teacher"]
    family, seed = meta["family"], meta["seed"]
    architecture = meta.get("architecture", {"num_layers": 3, "degree": 4})
    full_arch = {**DEFAULT_ARCHITECTURE, **architecture}
    fixed_coefficients = meta.get("fixed_coefficients")
    if (cfg.model.num_layers != full_arch["num_layers"]
            or cfg.model.attention_degree not in (None, full_arch["degree"])
            or cfg.model.hidden_size != full_arch["hidden_size"]
            or cfg.model.num_heads != full_arch["num_heads"]
            or cfg.model.qk_head_dim != full_arch["qk_head_dim"]
            or cfg.model.value_head_dim != full_arch["value_head_dim"]
            or cfg.model.intermediate_size != full_arch["intermediate_size"]
            or cfg.model.vocab_size != full_arch["vocab_size"]):
        raise ValueError("Student shape does not match its teacher comparison")
    graph, params, identity = teacher(family, seed, **architecture, fixed_coefficients=fixed_coefficients)
    if identity != meta:
        raise ValueError("Frozen teacher differs from the sampling manifest")
    other_graph, other_params, other = teacher("poly" if family == "exp" else "exp", seed, **architecture)
    if identity["backbone_sha256"] != other["backbone_sha256"]:
        raise ValueError("Swap must keep the teacher backbone fixed")
    temperature = manifest["metadata"]["temperature"]
    full, swap = forward(graph, temperature), forward(other_graph, temperature)
    tokens = np.concatenate([np.load(manifest_path.parent/s["path"]) for s in manifest["shards"]])
    batches = np.split(tokens[:, :-1], len(tokens)//cfg.data.batch_size)
    teacher_logp = [np.asarray(full(params, x)) for x in batches]
    difference = [relative_entropy(lp, swap(other_params, x)).mean() for x, lp in zip(batches, teacher_logp)]
    uniform = [relative_entropy(lp, np.zeros_like(lp)).mean() for lp in teacher_logp]
    fractions = None
    if family == "poly":
        @jax.jit
        def negative(p, x):
            tracer = SignedPairs()
            t = head_output_probe.set(tracer)
            try:
                nnx.merge(graph, p)(x, deterministic=True)
            finally:
                head_output_probe.reset(t)
            return jnp.stack(tracer.fracs)
        fractions = np.mean([np.asarray(negative(params, x)) for x in batches], axis=0).tolist()
    diagnostics = {}
    if temperature != 1:
        # Fit one context-independent token distribution using only sampled training targets.
        train_path, train = load_packed_manifest(cfg.data.train_manifest)
        counts = np.ones(cfg.model.vocab_size, dtype=np.int64)
        for shard in train["shards"]:
            sequences = np.load(train_path.parent / shard["path"], mmap_mode="r")
            for offset in range(0, len(sequences), 4096):
                targets = sequences[offset:offset+4096, 1:]
                counts += np.bincount(targets.ravel(), minlength=len(counts))
        unigram_logp = np.log(counts / counts.sum())
        diagnostics = dict(temperature=temperature,
            teacher_entropy_nats=float(np.log(cfg.model.vocab_size) - np.mean(uniform)),
            teacher_top1_probability=float(np.mean([np.exp(lp.max(axis=-1)).mean(dtype=np.float64) for lp in teacher_logp])),
            teacher_to_unigram_kl=float(np.mean([relative_entropy(lp, unigram_logp).mean() for lp in teacher_logp])))
    if "architecture" in meta:
        diagnostics["architecture"] = architecture
    if fixed_coefficients is not None:
        diagnostics["fixed_coefficients"] = fixed_coefficients
    return batches, teacher_logp, dict(**diagnostics, teacher=family, teacher_seed=seed, parameters_sha256=identity["parameters_sha256"],
        test_manifest_sha256=manifest_fingerprint(manifest_path), test_sequences=len(tokens),
        predictions=int(tokens[:,1:].size), teacher_to_uniform_kl=float(np.mean(uniform)),
        swapped_attention_kl=float(np.mean(difference)), negative_fractions_by_layer_head=fractions)


def probe(graph, params, batches, teacher_logp):
    f = forward(graph)
    values = np.concatenate([relative_entropy(lp, f(params, x)) for x, lp in zip(batches, teacher_logp)])
    if not np.isfinite(values).all() or values.min() < -1e-10:
        raise FloatingPointError("Invalid conditional KL")
    return dict(kl_nats=float(values.mean()), kl_by_position=values.mean(axis=0).tolist())


def execute(run, commit):
    if jax.devices()[0].platform != "gpu" or jax.local_device_count() != 1:
        raise RuntimeError("Expected one GPU")
    cfg = load_config(run/"config.yaml")
    cfg.train.source_commit = commit
    rec = load_run(run)
    if hashlib.sha256((run/"config.yaml").read_bytes()).hexdigest() != rec["config"]["sha256"]:
        raise RuntimeError("Frozen config mismatch")
    source = Path(cfg.data.train_manifest).parent.parent
    expected = rec["dataset_manifest_sha256"]
    manifests = dict(train=cfg.data.train_manifest, eval=cfg.data.eval_manifest, test=source/"test"/"manifest.json")
    for split, digest in expected.items():
        if manifest_fingerprint(manifests[split]) != digest:
            raise ValueError(f"{split} manifest differs from allocation")
    runtime = dict(slurm_job_id=os.environ["SLURM_JOB_ID"], partition=os.environ["SLURM_JOB_PARTITION"],
        node=socket.gethostname(), gpu_type=jax.devices()[0].device_kind, gpu_count=1,
        start_utc=datetime.now(timezone.utc).isoformat(), launch_commit=commit)
    attempts = [*rec.get("attempts", []), runtime]
    update_record(run, dict(home_cluster="kennel", source_commit=commit, frozen_execution_sha256=frozen_hash(
        ROOT, commit, "bottom_up", "transformer"), attempts=attempts, runtime=runtime))
    batches, truth, description = make_reference(cfg, source)
    path = run/"teacher_kl.json"
    report = json.loads(path.read_text()) if path.exists() else dict(reference=description, evaluations={})
    for field in ("parameters_sha256", "test_manifest_sha256", "predictions"):
        if report["reference"][field] != description[field]:
            raise ValueError(f"Teacher reference changed on resume: {field}")
    continued = bool(cfg.continuation.parent_checkpoint)
    steps = EXTENDED_STEPS if continued else STEPS
    if not continued and cfg.optim.total_steps == EXTENDED_STEPS[-1]:
        steps = STEPS + EXTENDED_STEPS[1:]
    if cfg.optim.total_steps != steps[-1]:
        raise ValueError("Evaluation grid differs from the training budget")
    for step in steps:
        if str(step) in report["evaluations"]:
            continue
        if continued and step == cfg.continuation.parent_step:
            graph, params = restore_parent(cfg, Path(cfg.continuation.parent_checkpoint))
        elif step:
            result = run_training(cfg, stop_after_step=step, audit_checkpoint=step == steps[1])
            if result.get("final_step") != step:
                raise ValueError(f"Expected checkpoint {step}: {result.get('final_step')}")
            if step == steps[1] and "checkpoint_audit" in result:
                audit = result["checkpoint_audit"]
                if audit["final_state_sha256"] != audit["checkpoint_state_sha256"]:
                    raise ValueError("Checkpoint roundtrip failed")
                update_record(run, {"acceptance":{"checkpoint_roundtrip_step":step,"passed":True}})
            graph, params = restore_parent(cfg, run/"checkpoints"/str(step))
        else:
            state = create_state(cfg, jax.random.PRNGKey(cfg.train.seed))
            graph, params = state.graphdef, state.params
        measurement = probe(graph, params, batches, truth)
        if continued and step == cfg.continuation.parent_step:
            parent_probe = Path(cfg.continuation.parent_config).with_name("teacher_kl.json")
            original = json.loads(parent_probe.read_text())
            for field in ("parameters_sha256", "test_manifest_sha256"):
                if description[field] != original["reference"][field]:
                    raise ValueError("Teacher or test prefixes differ from the parent")
            np.testing.assert_allclose(measurement["kl_by_position"],
                                       original["evaluations"][str(step)]["kl_by_position"], rtol=0, atol=1e-6)
        report["evaluations"][str(step)] = dict(step=step, train_tokens=step*cfg.data.batch_size*cfg.model.max_seq_len,
                                                **measurement)
        write_json_atomic(path, report)
        print(f"step={step} teacher_KL={measurement['kl_nats']:.7f}", flush=True)
    chosen = finalize_run(cfg)["best_checkpoint_step"]
    assets = capture_artifacts(run, run/"checkpoints"/str(chosen))
    assets["selected_checkpoint"].update(step=chosen)
    runtime["end_utc"] = datetime.now(timezone.utc).isoformat()
    update_record(run, {**assets, "attempts":attempts, "status":"complete", "teacher_kl_terminal":report["evaluations"][str(steps[-1])]["kl_nats"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("commit")
    args = parser.parse_args()
    execute(args.run.resolve(), args.commit)
