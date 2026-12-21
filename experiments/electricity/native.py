"""Continuous forecasting with the pinned upstream PyTorch FLA backbone."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from experiments.electricity import data, horizon_ridge
from scaffolds.transformer.training.metrics import _write_text_atomic, write_json_atomic


def environment(recipe):
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Native FLA requires exactly one BF16-capable GPU")
    dist = importlib.metadata.distribution("flash-linear-attention")
    commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
    if commit != recipe["reference"]["fla_commit"]:
        raise ValueError("Installed FLA revision differs from the frozen recipe")
    return dict(gpu_type=torch.cuda.get_device_name(), backend="cuda", torch=str(torch.__version__),
                triton=importlib.metadata.version("triton"), fla_commit=commit, fla=dist.version,
                matmul_precision="bf16_autocast_fp32_master", cuda=torch.version.cuda)


def features(x, patch=8, *, constant_feature=True):
    pieces = x.reshape(len(x), -1, patch)
    count = patch * torch.arange(1, pieces.shape[1]+1, device=x.device, dtype=x.dtype)[None, :, None]
    mean = pieces.sum(-1, keepdim=True).cumsum(1) / count
    second = pieces.square().sum(-1, keepdim=True).cumsum(1) / count
    scale = ((second - mean.square()).clamp_min(0) + .01 * second + 1.e-6).sqrt()
    tokens = (pieces - mean) / scale
    if constant_feature:
        tokens = torch.cat((tokens, torch.ones_like(mean)), -1)
    return tokens, mean, scale


def targets(x, y, patch=8):
    return torch.cat((x, y), dim=1)[:, patch:].unfold(1, y.shape[1], patch)


class Forecast(nn.Module):
    def __init__(self, model, ridge, *, patch=8, constant_feature=True):
        super().__init__()
        from fla.models.gated_deltanet import GatedDeltaNetConfig, GatedDeltaNetModel
        labels = {"num_layers", "attention_mechanism", "qk_head_dim", "value_head_dim",
                  "attention_backend", "initialization"}
        cfg = GatedDeltaNetConfig(**{k: v for k, v in model.items() if k not in labels})
        self.backbone = GatedDeltaNetModel(cfg)
        self.backbone.set_input_embeddings(None)
        self.patch_size = patch
        self.constant_feature = constant_feature
        self.patch = nn.Linear(patch + int(constant_feature), cfg.hidden_size)
        self.readout = nn.Linear(cfg.hidden_size, 96)
        self.backbone._init_weights(self.patch)
        self.backbone._init_weights(self.readout)
        self.register_buffer("ridge", None if ridge is None else torch.from_numpy(ridge), persistent=False)

    def forward(self, x, *, last=False):
        tokens, offset, scale = features(x, self.patch_size, constant_feature=self.constant_feature)
        if last:
            offset, scale = offset[:, -1], scale[:, -1]
        if self.ridge is not None:
            hours, positions = x.shape[1], tokens.shape[1]
            offset = (x @ self.ridge[positions-1, :hours] if last else
                      torch.einsum("bt,pth->bph", x, self.ridge[:positions, :hours]))
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hidden = self.backbone(inputs_embeds=self.patch(tokens), use_cache=False,
                                   return_dict=True).last_hidden_state
            output = self.readout(hidden[:, -1] if last else hidden)
        return offset + scale * output.float()


def schedule(o, step):
    peak, floor, warm = o["learning_rate"], o["min_learning_rate"], o["warmup_steps"]
    if step < warm:
        return peak * step / warm
    phase = (step - warm) / (o["cosine_decay_steps"] - warm)
    return floor + (peak - floor) * .5 * (1 + math.cos(math.pi * phase))


# Same AdamW exemptions as the Transformer++ native FLA run.
def optimizer_parameter_groups(model, weight_decay: float) -> list[dict]:
    """Partition trainable parameters by their role, preserving native exceptions.

    Module identity handles embeddings and norm gains independently of shape or
    registration name. An exemption wins if a shared parameter has several roles.
    The forecast head and convolution/projection kernels retain decay.
    """
    from fla.modules import FusedLayerNormGated, FusedRMSNormGated, GroupNorm, LayerNorm, RMSNorm

    norm_types = (torch.nn.LayerNorm, torch.nn.RMSNorm, torch.nn.GroupNorm,
                  LayerNorm, RMSNorm, GroupNorm, FusedLayerNormGated, FusedRMSNormGated)
    exempt = set()
    for module in model.modules():
        exempt_module = isinstance(module, (torch.nn.Embedding, *norm_types))
        for name, parameter in module.named_parameters(recurse=False, remove_duplicate=False):
            if (exempt_module or name == "bias" or name.endswith("_bias")
                    or getattr(parameter, "_no_weight_decay", False)):
                exempt.add(id(parameter))
    decayed, undecayed = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (undecayed if id(parameter) in exempt else decayed).append(parameter)
    return [{"params": decayed, "weight_decay": weight_decay},
            {"params": undecayed, "weight_decay": 0.0}]


class Engine:
    def __init__(self, recipe, ridge):
        seed = recipe["train"]["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        settings = recipe["data"]["dataset_config"]
        self.objective = settings["objective"]
        if self.objective not in ("all", "last", "random"):
            raise ValueError(f"Unexpected native objective {self.objective}")
        self.model = Forecast(recipe["model"], ridge, patch=settings["patch"],
                              constant_feature=settings.get("constant_feature", False)).cuda()
        self.count = sum(p.numel() for p in self.model.parameters())
        if any(p.dtype != torch.float32 for p in self.model.parameters()):
            raise ValueError("Expected FP32 parameters")
        self.o = recipe["optim"]
        self.batch = recipe["data"]["batch_size"]
        self.optimizer = self.new_optimizer()
        self.step = 0

    def new_optimizer(self):
        o = self.o
        return torch.optim.AdamW(optimizer_parameter_groups(self.model, o["weight_decay"]),
                                 lr=o["learning_rate"], betas=(o["beta1"], o["beta2"]),
                                 eps=o["eps"], fused=True)

    def loss(self, x, y, scale, position=None):
        last = self.objective == "last"
        prediction = self.model(x, last=last)
        truth = y if last else targets(x, y, self.model.patch_size)
        if self.objective == "random":
            if position is None or position.shape != (len(x),):
                raise ValueError("Expected one sampled patch per example")
            # The shared sampler draws the position from a separate stream.
            index = torch.arange(len(x), device=x.device), position
            prediction, truth = prediction[index], truth[index]
        error = (prediction - truth).reshape(len(x), -1) / scale[:, None]
        return error.square().mean()

    def backward(self):
        self.model.zero_grad(set_to_none=True)
        loss = self.loss(*self.inputs)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.o["grad_clip_norm"], foreach=True)
        return torch.stack((loss.detach(), norm.detach()))

    def capture(self, batch):
        # Replay the native kernels with static buffers. Keep optimizer state and
        # the changing learning rate outside the graph, including after reload.
        self.model.train()
        self.inputs = tuple(torch.as_tensor(a, device="cuda") for a in batch)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                eager = self.backward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.stats = self.backward()
        self.graph.replay()
        torch.testing.assert_close(self.stats, eager, rtol=1.e-4, atol=1.e-6)

    def update(self, batch):
        for dest, array in zip(self.inputs, batch, strict=True):
            dest.copy_(torch.from_numpy(array), non_blocking=True)
        self.graph.replay()
        for group in self.optimizer.param_groups:
            group["lr"] = schedule(self.o, self.step)
        self.optimizer.step()
        self.step += 1
        return self.stats.clone()

    @torch.no_grad()
    def predict(self, history):
        self.model.eval()
        outputs = []
        for i in range(0, len(history), self.batch):
            x = history[i:i+self.batch]
            if len(x) != self.batch:
                x = np.pad(x, ((0, self.batch-len(x)), (0, 0)), mode="edge")
            outputs.append(self.model(torch.as_tensor(x, device="cuda", dtype=torch.float32), last=True))
        self.model.train()
        return torch.cat(outputs)[:len(history)].cpu().numpy()

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        torch.save(dict(model=self.model.state_dict(), optimizer=self.optimizer.state_dict(), step=self.step,
                        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), path / ".state.tmp")
        os.replace(path / ".state.tmp", path / "state.pt")

    def restore(self, path):
        state = torch.load(path / "state.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.step = state["step"]
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])

    def pilot(self, batch, path):
        initial = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        self.capture(batch)
        if any(p.grad is None for p in self.model.parameters()):
            raise ValueError("Disconnected FLA parameter")
        first = self.update(batch)
        with TemporaryDirectory(dir=path) as tmp:
            self.save(Path(tmp))
            direct = self.update(batch)
            pred = self.predict(batch[0])
            self.restore(Path(tmp))
        repeated = self.update(batch)
        replay = self.predict(batch[0])
        torch.testing.assert_close(direct, repeated, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(pred, replay, atol=1e-5, rtol=1e-4)
        if not torch.isfinite(torch.stack([first, direct])).all() or not np.isfinite(pred).all():
            raise FloatingPointError("Nonfinite native pilot")
        if torch.equal(initial["readout.weight"], self.model.readout.weight):
            raise ValueError("No parameter change on nonzero-rate update")
        # Check changing inputs after weights have changed. Keep grad enabled
        # here to exercise the same chunk forward that is captured for training.
        alternate = tuple(np.roll(a, 1, axis=0) for a in batch)
        alternate[0][:, -self.model.patch_size:] = 0
        reference = self.loss(*(torch.as_tensor(a, device="cuda") for a in alternate)).detach()
        actual = self.update(alternate)[0]
        torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
        self.model.load_state_dict(initial)
        self.optimizer = self.new_optimizer()
        self.step = 0
        torch.set_rng_state(rng)
        torch.cuda.set_rng_state(cuda_rng)
        return dict(status="passed", checkpoint_roundtrip="replayed", cuda_graph="checked_against_eager",
                    resume_prediction_max_abs=float(np.abs(pred - replay).max()), pilot_loss=direct[0].item())

    def block(self, batches):
        return torch.stack([self.update(batch) for batch in batches]).cpu().numpy()

    def rate(self, step):
        return schedule(self.o, step)

    def publish(self, run, rows):
        last = rows[-1]["step"]
        best = min(rows, key=lambda row: row["val_mse"])["step"]
        self.save(run / "checkpoints" / str(last))
        _write_text_atomic(run / "metrics.jsonl", "".join(
            json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows))
        prune(run / "checkpoints", {str(last), str(best)})


def prune(folder, keep):
    for path in folder.iterdir():
        if path.name.isdigit() and path.name not in keep:
            shutil.rmtree(path)


def init_mirror(recipe, hardware):
    import uuid
    t = recipe["train"]
    if t["wandb_mode"] == "disabled":
        return None, None
    root = Path(t["workdir"])
    path = root / "wandb_run.json"
    ident = dict(entity=t["wandb_entity"], project=t["wandb_project"], run_name=t["wandb_run_name"])
    if path.exists():
        saved = json.loads(path.read_text())
        if not ident.items() <= saved.items():
            raise ValueError("Mirror identity changed")
        run_id = saved["run_id"]
    else:
        run_id = uuid.uuid4().hex
        write_json_atomic(path, {**ident, "run_id": run_id})
    try:
        import wandb
        from scaffolds.transformer.training.tracking import METRIC_PREFIXES
        run = wandb.init(entity=ident["entity"], project=ident["project"], name=ident["run_name"],
                         group=t["wandb_group"], tags=["native_fla", "gated_deltanet", hardware["gpu_type"]],
                         id=run_id, resume="allow", mode=t["wandb_mode"], dir=str(root),
                         config={**recipe, "runtime": hardware}, settings=wandb.Settings(init_timeout=30))
        run.define_metric("step")
        for prefix in METRIC_PREFIXES:
            run.define_metric(prefix, step_metric="step")
        return run, run_id
    except Exception as error:
        print(f"W&B unavailable ({type(error).__name__}), keeping local metrics")
        return None, run_id
