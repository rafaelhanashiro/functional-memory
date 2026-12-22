# Electricity Hourly

How does attention affect a four-day forecast for a customer excluded from training?
The [results](../../results/electricity/README.md) compare models at three parameter
budgets and link all secondary analyses. The [manifest](sweep.yaml) fixes customer
membership and run order. The [run index](runs.csv) identifies each execution on
Kennel. Every neural model predicts demand directly. Ridge and seasonal repetition
are separate baselines.

## Data and score

[Electricity Hourly](../../scaffolds/transformer/data/corpora/electricity/README.md)
contains 26,304 hourly observations for each of 321 customers. We shuffle customers
once with NumPy PCG64 seed 126. The time intervals below use zero-based indices
and exclude their right endpoints.

| Group | Customers | Target interval | Hours per customer used for variance |
| --- | ---: | --- | ---: |
| Training | 241 | [0, 15360) | 15,360 |
| Validation | 40 | [15360, 17544) | 2,112 |
| Unseen test | 40 | [17544, 26304) | 8,640 |

For training we sample customers and valid window starts uniformly with
replacement. Each example contains 336 hours of history and 96 future hours.
We split the history into 42 patches of eight hours. At each patch, we center
by the prefix mean and divide by the square root of the prefix variance plus
0.01 times the prefix second moment plus 10⁻⁶. We append a constant one by
default. A flat first patch can otherwise give the first layer an all-zero
input and produce large RMSNorm gradients. We undo the transformation before
computing the loss. See [forecast.py](forecast.py) and [data.py](data.py).

The split_variance score is the mean over customers of their MSE divided by
their own population variance. Training uses the whole training interval for
that customer's variance and averages over the supervised forecasts. Each
validation or test denominator uses exactly the target observations entering
that score. These variances weight errors and never enter the network. For a
zero-variance target we report raw MSE separately and omit that customer from
the standardized mean.

Evaluation starts at the first hour of the interval and advances by 97 hours
until another 96-hour target would cross its end. This gives 22 validation
and 90 test windows per customer. The model can see preceding history across
the boundary. Each forecast uses only observations available at its origin.
We also evaluate the training customers in the test interval, shorter histories
of 96 and 192 hours, and transfer to the ETTh1 and ETTh2 oil-temperature
series. The [ETTh1 study](../etth1/README.md) trains its own models separately.

## Comparisons

The main comparison uses 64 windows per update, supervision after every patch,
and 10,000 AdamW updates. Each patch predicts the next 96 readings immediately
after that patch. Evaluation uses the final patch alone. Every 500 updates
we score the model on validation with 336 hours of history. The earliest
minimum determines the weights used for the held-out evaluation. We retain
the final measurements separately. The longer ablation runs for 40,000
updates with validation every 1,000 updates.

| Budget | Transformer++ layers × width | Gated DeltaNet layers × width | Heads | Peak rate | Seeds |
| --- | --- | --- | ---: | ---: | ---: |
| 0.87M | 4 × 128 | 4 × 128 | 2 | 0.001 | 5 |
| 6.9M | 8 × 256 | 8 × 256 | 4 | 0.0001 | 5 |
| 23M | 12 × 384 | 16 × 320 | 6 | 0.0001 | 10 |

The transformer models use FP32. Truncated Power Attention (TPA, powers 8
and 1) uses the fused kernel and the internal recipe name b1. Query and
sum-of-squares (SoS) models use degrees 4 and 8. The SoS score uses a softplus
input and an exponential prefactor. Other controls include softmax, unnormalized
exponential attention and fixed linear attention. Gated DeltaNet uses the
[reference FLA implementation](native.py) in its own locked environment.
[Pooled Ridge](baselines.py) fits 640,000 draws and selects its penalty on
validation separately at each context length.

The [main selections](../../site/data/electricity-runs.csv) cover size, head
count, forecast day and the constant coordinate. The [additional selections](../../site/data/electricity-ablations.csv)
cover training customer counts and subsets, patch length, supervision,
learning rates, training duration and other attention variants. The lists
overlap. Together they cover 4,362 distinct runs including the baselines.
Numerical failures retain their stopping step, evidence and log. They leave
the corresponding seed average undefined.

## Reproduction on Kennel

Use a dedicated Git worktree and run commands from its root. See
[cluster setup and checkpoint storage](../../CLUSTERS.md#kennel-checkpoint-storage).
Place the verified archives under /data/cl/u/rafah/home/datasets using the
corpus instructions for [Electricity](../../scaffolds/transformer/data/corpora/electricity/README.md),
[ETTh1](../../scaffolds/transformer/data/corpora/etth1/README.md) and
[ETTh2](../../scaffolds/transformer/data/corpora/etth2/README.md).

~~~
uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink
UV_PROJECT_ENVIRONMENT=$PWD/scaffolds/transformer/.venv-cuda13 uv sync --project scaffolds/transformer --locked --extra cuda13 --link-mode hardlink
uv sync --project scaffolds/transformer/native_fla --locked --link-mode hardlink
py=scaffolds/transformer/.venv/bin/python
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -m pytest -q experiments/electricity/tests --ignore=experiments/electricity/tests/test_native.py -m 'not gpu'
scaffolds/transformer/native_fla/.venv/bin/python -m pytest -q experiments/electricity/tests/test_native.py -m 'not gpu'
"$py" -m scaffolds.records validate experiments/electricity --checkpoint-hashes
"$py" -m results.electricity.report
"$py" site/data/time_series.py
~~~

The immutable recipe, execution record and measurements in each run directory
are the source of truth. The record pins its launch commit and execution hash.
Use the recorded commit for exact historical behavior. To inspect settings for a
new comparison without allocating runs, use the following commands.

~~~
"$py" -m experiments.electricity.prepare --methods softmax exp query sos b1 linear gdn --degrees 4 8 --objectives all --rates .001 --dry-run
"$py" -m experiments.electricity.prepare_horizon --dry-run
"$py" -m experiments.electricity.prepare_horizon --scaled --degree 8 --dry-run
"$py" -m experiments.electricity.sos --dry-run
"$py" -m experiments.electricity.linear --dry-run
~~~

For example, to add a fresh seed for the small Query model, choose an unused
seed, allocate its recipe, then commit the new run and manifest before submission.
Check the live Slurm limits and available hardware first. The launcher checks
the frozen inputs and runs a checkpoint replay on the GPU before training.

~~~
set -eu
offset=$("$py" -c 'import yaml; print(len(yaml.safe_load(open("experiments/electricity/sweep.yaml"))["run_ids"]))')
"$py" -m experiments.electricity.prepare --methods query --degrees 4 --objectives all --rates .001 --seeds 137
rid=$("$py" -c 'import yaml; print(yaml.safe_load(open("experiments/electricity/sweep.yaml"))["run_ids"][-1])')
git add -- "experiments/electricity/runs/$rid" experiments/electricity/sweep.yaml experiments/electricity/runs.csv
git commit -m "Add an Electricity Query seed"
unset JAX_PLATFORMS
sbatch --parsable --partition=standard,long --array=0 --gres=gpu:1 --time=03:00:00 --mem=28G \
  --export=ALL,OPENBLAS_CORETYPE=Haswell,KENNEL_KEEP_CHECKPOINTS=0 \
  experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)" "$offset"
~~~

For TPA add FORECAST_B1=1 to the export list and request a qualified H100.
For native GDN use a qualified A100 with the CUDA 13 FLA environment. The
standalone baseline job runs on CPU. Intermediate state lives on shared
scratch. Request KENNEL_KEEP_CHECKPOINTS=1 at submission for designated
weights. At close-out the 45 retained validation checkpoints and all training
logs reside alongside the runs on Kennel. Other completed jobs keep the
measurements required to regenerate results without retaining weights.
