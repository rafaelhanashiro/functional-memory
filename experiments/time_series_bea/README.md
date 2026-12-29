# Basis Expansion Attention for zero-shot time series forecasting

Can a signed combination of truncated powers improve on softmax and matched
exponential bands across held-out forecasting tasks? This is the seed 11
comparison at 20 layers and width 640 on **Kennel**. Electricity and ETTh1
have separate datasets, objectives and results.
See the [P = 8 comparison](../../results/time_series_bea/README.md) and the
[interactive results](https://rafaelhanashiro.github.io/functional-memory/time-series-bea.html).

## Protocol

The 107M models use deterministic batches of 32 series for 50,000 updates.
Within each panel, every model sees the same windows. Each panel uses its
training context limit at evaluation. Padding reduces the observed patch count.

| Patch size P | Patches T | Context P × T | Models | Patch slots per model |
|---:|---:|---:|---:|---:|
| 8 | 2,048 | 16,384 | 6 | 3,276,800,000 |
| 4 | 4,096 | 16,384 | 8 | 6,553,600,000 |
| 4 | 2,048 | 8,192 | 8 | 3,276,800,000 |

The two 16,384-observation panels share raw input windows. The 8,192-observation
panel matches the P = 8 token budget and the other P = 4 panel's patch size.
Changing the context changes the sampled windows and history available for
forecasting. This panel also uses the mixed products described below. There is
no learning rate or initial score scale search.

- [LOTSA](../../scaffolds/transformer/data/corpora/lotsa/README.md) supplies
  80% of draws from 78 real corpora. The other 20% are generated on demand.
  The corpus allowlist excludes GIFT-Eval names and known aliases. The
  external run's exact mixture, generated series and individual draws are
  unknown. The pinned reconstruction defines this experiment.
- Each patch contributes its normalized observations, missing indicators
  and observed indicators. Parallel Welford statistics use the observed
  prefix through that patch. Both prefix and loss statistics divide centered
  differences by 2³² before squaring in FP32, including the Welford merge.
  Restoring the original units after the square root keeps large readings
  finite without selecting a scale from later observations.
  The population SD has a floor of 1e-6, the
  normalized observations are clipped to ±100 and missing readings are
  set to zero after normalization. Fully missing patches are masked as keys.
- The decoder predicts 128 steps at every patch with at least two observed
  history points. It produces a point and the nine deciles at each step.
  For each observed target, weight the forecast error by the reciprocal
  of the larger of the prefix SD and the full sampled window SD. The latter
  includes the 128 training targets, is detached and enters only the loss.
  Predictions use only the prefix statistics. The full-window convention
  and the reduction over all valid origin and target pairs are reconstruction
  choices. Longer histories contribute more pairs per sampled window.
  Average the point Huber loss (delta 5) plus twice the average pinball loss.
- Use a pre-norm Transformer++ decoder with 10 heads of width 64, RoPE base
  10,000, SwiGLU intermediate width 1,920, linear input and output projections,
  reference initialization, per-layer QK RMSNorm and learned per-head score
  scales. Models within each panel share initial backbone weights. Use BF16 with
  FP32 score accumulation, norms, residual stream, optimizer and loss. The original panels
  rematerialize each layer during backpropagation. Single-group AdamW has betas (0.9, 0.95),
  epsilon 1e-8, weight decay 0.01, global gradient clipping at 1, 2,500 steps of
  linear warmup to 0.0003, then cosine decay to 0.00003.

| Run label | Attention | Initial QK multiplier |
| --- | --- | ---: |
| softmax | Standard causal softmax | 1 |
| exp_hrms | Unnormalized exponential with output HeadRMSNorm | 1 |
| mos | Signed mixture of softmaxes with inverse temperatures 8 and 1 | 1/6 |
| tpa_l1 | Truncated Power Attention with L1 normalization | 1/6 |
| tpa_l2 | Truncated Power Attention with L2 normalization | 1/6 |
| tpa_geom | Truncated Power Attention with learned geometric L1–L2 normalization | 1/6 |
| exp_l2 | Exponential BEA with L2 normalization (P = 4 only) | 1/6 |
| exp_geom | Exponential BEA with learned geometric L1–L2 normalization (P = 4 only) | 1/6 |

For each BEA head, let Δ be the score minus the maximum over valid causal keys.
TPA uses u = max(0, 1 + Δ). The exponential variants use u = exp(Δ),
with MoS corresponding to L1. Normalize each band
(u⁸ and u) independently over keys. The geometric denominator is
L1^(1−α) L2^α with α = sigmoid(4θ), initially 0.5 per layer, head and band.
The signed affine readout from the pre-normalized residual x is
b + xᵀW / √640, with b = (1, 0) and W = 0 initially. The cutoff is fixed
at one in scaled score units. The maximum participates in the TPA gradient.
Compare each TPA to softmax, MoS and the exponential variant using the
same denominator. Only compare the six shared mechanisms across patch sizes.
The P = 4 labels use `p4_` for 4,096 tokens and `p4_t2048_` for 2,048 tokens.
Omitting `--tokens` selects the original 16,384-observation context.
All production attention uses
the masked Triton kernels, with a hard error on unsupported inputs.

## Evaluation and interpretation

Use the terminal weights once for [GIFT-Eval](../../scaffolds/transformer/data/corpora/gift_eval/README.md).
There is no training or selection on the benchmark. Forecasts longer than 128 steps
feed back the point estimates. The primary outcome is the geometric mean over 97
configurations of point MASE divided by Seasonal Naive MASE. Lower is better.
Also retain median MASE ratios and raw nine-quantile WQL, including both arithmetic
and geometric averages because the reference screenshot does not specify WQL pooling.
Per-configuration scores and seven domain aggregates are in each completion record.
Compare the paired differences to softmax. With one seed, these cannot establish
reproducibility across training seeds. The external L2 row was a partial evaluation
and has no matching full-panel target. The external 18-task monitoring subset and
significance test were unspecified and are excluded.

## Fused products for new panels

A new panel uses `attention_dot_precision: mixed`. The fused kernel keeps a
second BF16 term for the two-band weighted value sums because the FP32 mixing
and normalization gradients reuse them. It uses one BF16 product for the
other weighted sums and for the backward matrix products, accumulating in FP32.
Recipes without this field retain the original three-term products. Completing
a partially allocated panel preserves its precision and checkpointing settings.

Block checkpointing stays on by default. For a new panel on a GPU with
enough memory, pass `--no-gradient-checkpointing` to `prepare` to keep the
activations for the entire batch. This leaves restart checkpoints and tiled
attention recomputation unchanged. See the [B300 memory and throughput
measurements](../../scaffolds/transformer/validation/README.md#fused-bea-products-on-b300)
before choosing an allocation.

## Reproduction on Kennel

From the study worktree root, use the locked environments and verify the external data.

```bash
uv sync --project scaffolds/transformer --locked --link-mode hardlink --extra cuda --extra timeseries
UV_PROJECT_ENVIRONMENT=$PWD/scaffolds/transformer/.venv-cuda13 uv sync --project scaffolds/transformer --locked --link-mode hardlink --extra cuda13 --extra timeseries
py=scaffolds/transformer/.venv/bin/python
data=/data/cl/u/rafah/home/datasets/time_series_bea
study=experiments/time_series_bea
"$py" -m scaffolds.transformer.data.lotsa_prepare --root "$data/lotsa" --profile full
"$py" -m scaffolds.transformer.data.lotsa_prepare --root "$data/lotsa" --profile full --verify
"$py" -m experiments.time_series_bea.gift --root "$data/gift_eval"
GIFT_EVAL="$data/gift_eval" JAX_PLATFORMS=cpu "$py" -m pytest -q "$study/tests" scaffolds/transformer/tests/test_lotsa.py scaffolds/transformer/tests/test_bea_attention.py scaffolds/launch/tests/test_kennel_checkpoints.py
"$py" -m experiments.time_series_bea.prepare --root "$data"
"$py" -m experiments.time_series_bea.prepare --root "$data" --patch 4
"$py" -m experiments.time_series_bea.prepare --root "$data" --patch 4 --tokens 2048
"$py" -m scaffolds.records receipts "$study" --jobs 3
"$py" -m scaffolds.records validate "$study"
```

Preparation fills a new empty sweep or verifies the existing allocation.
Give a fresh execution a new run ID. Keep the committed recipes intact.
After committing the allocation, check [cluster limits](../../CLUSTERS.md)
and use the following for a planned run, selecting the partition and wall
time according to available capacity.

```bash
commit=$(git rev-parse HEAD)
run_id=r3f65d9412c36
partition=standard
walltime=23:50:00
sbatch --partition="$partition" --time="$walltime" --exclude=akita,collie,doodle,mastiff,samoyed,terrier --nodes=1 --gres=gpu:1 --job-name="ts-$run_id" --output="$study/runs/$run_id/training.log" "$study/kennel.sbatch" "$run_id" "$commit" "$data"
"$py" -m experiments.time_series_bea.status
"$py" -m experiments.time_series_bea.status --patch 4
"$py" -m experiments.time_series_bea.status --patch 4 --tokens 2048
```

For long allocations use `--partition=long --time=2-00:00:00`. One GPU per run.
Every allocation checks the launch commit, recipe and dataset identities,
compares fused forward and backward passes against FP32, then verifies a
full-batch update and exact checkpoint reload with replay on the high-magnitude
Bitcoin batch from step 786. The pilot does not advance training. Shared scratch stores the restart state at update 50
and every 500 updates thereafter. Each new checkpoint and its committed
cursor supersede the previous one. A requeue uses the same ID and launch
commit. Each finished benchmark configuration is resumable on the same
checkpoint. The default policy discards weights only after successful
verification of all 97 results. Preserve numerical failures.
