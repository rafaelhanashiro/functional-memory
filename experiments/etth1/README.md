# Direct forecasting on ETTh1

Does a degree-four polynomial forecast an electrical transformer's hourly oil
temperature more accurately than softmax or unnormalized exponential attention?
The [exploratory comparison](results/README.md) reports
the results. [Run index](runs.csv) · [Sweep and dataset identity](sweep.yaml).

## Forecast protocol

ETTh1 is a single series at a single station. The primary task uses the previous
336 readings to predict the next 96 readings simultaneously. The target is
`OT`. The chronological boundaries and the training-only population mean and
standard deviation follow the [ETT hourly loader](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/data_provider/data_loader.py).
Use rows 0–8639 for training, 8640–11519 for validation, and 11520–14399 for
test, with zero-based indexing. Each hourly forecast uses only observations
before its origin. Every target falls inside its split, while observed history
can cross the previous split boundary. Score every valid window including
the final partial batch. There are 8,209 training and 2,785 validation and
test windows each for the primary task.

The [continuous Transformer](../../scaffolds/transformer/models/architectures/continuous.py)
projects one scalar per position to width 128. Four causal blocks each have
two heads with key and value widths 64, SwiGLU width 384, RoPE with base
10,000, QK RMSNorm and a learned log score scale per head. A single affine
readout on the final hidden state predicts the entire horizon. The four original
mechanisms are normalized softmax, unnormalized exponential, and unnormalized
degree-four polynomials with learned static or tanh query-dependent coefficients.
The original unnormalized variants use per-head RMSNorm with max-abs prescaling.
The exponential also subtracts each row's largest score. We use the
Transformer reference initialization, FP32 and blocked causal strips.

Train from scratch for 50 epochs with AdamW, gradient clipping at 1, weight
decay 0.01, and batch size 64. Shuffle the training origins once per epoch
using the paired seed and epoch number. A masked last batch completes each
pass. The learning rate warms up over 5% of all updates and decays by cosine
from 0.001 to 0.0001. For each run choose the earliest epoch having minimum
validation MSE. Score its forecasts once on the test split. `metrics.jsonl`
has the training and validation history. `best_validation.json` identifies the
selected epoch. In `completion.json`, `val_mse` and `val_mae` are terminal,
while `test_mse` and `test_mae` use the validation-best checkpoint. In the
shared index, `context_length` counts attention positions. The generic
language-model token count is inapplicable here. A training example produces
one vector of horizon-length predictions.

The first sweep crosses the four mechanisms with seeds 11, 23 and 37 in each
of six settings. The primary uses a 336-hour context and 96-hour horizon.
Five paired checks separately subtract the last observation from the input
and add it back to the forecast, group eight consecutive readings into each
non-overlapping patch, change context to 96 or 720 hours, or change the
horizon to 336 hours. Context changes train a new model at each length.
For each context and horizon, fit a direct linear map on the training set
with an unpenalized intercept and choose the ridge penalty by validation MSE.
Persistence and a repeated 24-hour profile use the same test origins.

## Follow-up design

The first three seeds showed a large gap between forecasting levels and
forecasting changes. We used that observation to choose a larger paired
comparison. All subsequent interpretations of the standard test set are
exploratory. We fixed the following panel before running the additional seeds
and evaluating either of the two additional periods.

At 336 → 96 with one reading per token and peak learning rate 0.001, cross
the four attention mechanisms with seeds 11, 23, 37, 41, 53, 67, 79, 83, 97
and 101. For observed history `x` and its last value `a`, compare three
forecasts using the same model family `f`.

| Recipe | Forecast | What changes |
|---|---|---|
| `none` | `f(x)` | Predict the level directly |
| `residual` | `a + f(x)` | Predict changes relative to persistence |
| `last` | `a + f(x − a)` | Also remove the current level from all inputs |

For each representation, compare test MSE of each polynomial with softmax,
unnormalized exponential and the linear baseline. Pair the differences by
seed. The exponential control shares the polynomial's output scaling.
Compute seed averages of errors, with no ensembling of predictions. A
separate evaluation uses all 120 validation-best checkpoints, without
further training or model selection. The record identifies the selected
step and exact checkpoint hash of each model. Replay the benchmark MSE
and MAE before scoring each checkpoint on the following two targets.

* **Later ETTh1.** Use target rows 14400–17419, the 3,020 hours beyond the
  standard test period. This gives 2,925 hourly origins. The first history
  uses the last 336 observed hours of the standard test.
* **Transfer to ETTh2.** Use target rows 11520–14399 at the second station
  in [ETT-small](https://github.com/zhouhaoyi/ETDataset), giving 2,785 origins.
  Inputs are that station's past OT. Keep all weights, linear coefficients,
  ridge penalty and scaling statistics from ETTh1. This is a cross-station
  check with no ETTh2 fitting. Its squared errors use ETTh1 training units.

Report all hourly origins. As a descriptive check also compare the
nonoverlapping 96-hour target blocks starting at the first origin and
stepping forward 96 hours at a time. The latter provide 31 and 30 full
blocks respectively. Temporal dependence can persist across blocks.

Sensitivity checks use the first three seeds. Complete the two-by-two
comparison of input patches (one or eight readings) and centering
(`none` or `last`) at peak learning rates 0.001 and 0.0001. In both cases
decay to one tenth of peak. Also repeat each context and horizon check
with `last` centering at the original peak. None of these sensitivity
checks enter the later or cross-station comparisons.

## Equal validation budgets

After observing that the comparison depended on the input and output
representation, we extended the 336 → 96 check to a complete grid. For
each of four attention methods, use the same twelve recipes and ten
paired seeds. This adds 288 training runs to the previous 264 and gives
480 models at the main context and horizon. The other 72 cover the
different history lengths or forecast horizon.

For each recipe, average the ten validation minima, one per seed.
Choose one recipe per method by the smallest of those means. Break
ties in the order `none`, `residual`, `last`, then patch length 1 before
8, then peak learning rate 0.001 before 0.0001. Report all ten test
errors of that recipe using the original validation-best checkpoints.
Compare these methods at equal tuning budgets and separately at
identical settings. A change in patch size also changes the length
seen by attention and the input projection. The grid is exploratory
because earlier test scores informed the choice to expand it.
The additional 288 runs use only the original benchmark splits.

We also repeated the two settings where a polynomial's MSE beat
the corresponding ridge fit in all three initial seeds with centered
inputs. Use 96 → 96 and 336 → 336, one reading per token, peak 0.001 and
all four methods. Report the seven added seeds separately from the
original three. This adds 56 models, for 608 trained models in all.
These are replications across training seeds on the same benchmark.

## Reproduction on Kennel

Use a dedicated experiment worktree. From its root, set up the environment
and rebuild the [checksummed data](../../scaffolds/transformer/data/corpora/etth1/README.md).

```bash
uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink
UV_PROJECT_ENVIRONMENT=$PWD/scaffolds/transformer/.venv-cuda13 uv sync --project scaffolds/transformer --locked --extra cuda13 --link-mode hardlink
python3 scaffolds/transformer/data/corpora/etth1/build.py /data/cl/u/rafah/home/datasets/etth1
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m pytest -q experiments/etth1/tests
```

The allocation command appends new run IDs. The original allocation started
with empty membership. For another execution, use only the newly appended
zero-based indices in `sweep.yaml` in the Slurm arrays.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare \
  --condition 336 96 1 none --condition 336 96 1 last --condition 336 96 8 none \
  --condition 96 96 1 none --condition 720 96 1 none --condition 336 336 1 none --baselines
```

Commit the execution code and recipes, check the live queue and limits as
described in [CLUSTERS.md](../../CLUSTERS.md), then submit from that worktree.
These are the array indices for the first allocation.

```bash
commit=$(git rev-parse HEAD)
sbatch --parsable --array=12,49,62,75 --time=00:15:00 --partition=standard --exclude=akita,collie,mastiff,dogo,doodle --output=slurm-%A-%a.out experiments/etth1/kennel.sbatch "$commit"
sbatch --parsable --export=ALL,KENNEL_KEEP_CHECKPOINTS=1 --array=0-11,13-48,50-61,63-74%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/etth1/kennel.sbatch "$commit"
```

Each GPU job checks the frozen code, recipe and dataset, runs a full-batch
pilot, reloads its optimizer and parameters, and compares the next update
and predictions before training. It saves the latest and best state every
epoch and resumes from the last committed epoch on requeue. The holdout
panel needs the original weights, so its parent arrays explicitly keep the
best checkpoint on [shared scratch](../../CLUSTERS.md#kennel-checkpoint-storage).
Other new jobs discard weights after verified evaluation. The three classical controls
share a CPU job per context and horizon.

## Matched follow-up on Kennel

After the original array finishes, rebuild [ETTh2](../../scaffolds/transformer/data/corpora/etth2/README.md).
The following commands assume the original membership order, with exactly
76 entries at the start of the follow-up. The training allocations add 192
models. Freeze the 120 model IDs and one reference ID for the additional
evaluation before launching them.

```bash
python3 scaffolds/transformer/data/corpora/etth1/build.py /data/cl/u/rafah/home/datasets/etth2 --station etth2
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 1 residual
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 1 none --condition 336 96 1 last --condition 336 96 1 residual --seeds 41 53 67 79 83 97 101
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 8 last --condition 96 96 1 last --condition 336 336 1 last --condition 720 96 1 last
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 1 none --condition 336 96 1 last --condition 336 96 8 none --condition 336 96 8 last --learning-rate 0.0001
parents=$(scaffolds/transformer/.venv/bin/python -c 'import yaml; ids = yaml.safe_load(open("experiments/etth1/sweep.yaml"))["run_ids"]; print(*ids[:12], *ids[13:25], *ids[76:172])')
reference=$(scaffolds/transformer/.venv/bin/python -c 'import yaml; print(yaml.safe_load(open("experiments/etth1/sweep.yaml"))["run_ids"][12])')
scaffolds/transformer/.venv/bin/python -m experiments.etth1.holdout --parents $parents --reference "$reference"
```

Commit the execution set and recheck the queue and limits. Launch indices
76–267 together. After all the panel's validation-best checkpoints are
available, use the same commit to evaluate them in a single GPU job at
index 268. That job stores its measurements in its own `completion.json`.

```bash
commit=$(git rev-parse HEAD)
sbatch --parsable --export=ALL,KENNEL_KEEP_CHECKPOINTS=1 --array=76-267%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/etth1/kennel.sbatch "$commit"
# After all 120 panel checkpoints are available
sbatch --parsable --array=268 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/etth1/kennel.sbatch "$commit"
```

## Completing the grid on Kennel

Once both arrays have finished, use the same locked environment to
allocate the missing settings. Commit the recipes, recheck the queue
and limits, then launch the new indices.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 8 residual --seeds 11 23 37 41 53 67 79 83 97 101
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 1 residual --condition 336 96 8 residual --seeds 11 23 37 41 53 67 79 83 97 101 --learning-rate 0.0001
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 8 none --condition 336 96 8 last --seeds 41 53 67 79 83 97 101
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 336 96 1 none --condition 336 96 1 last --condition 336 96 8 none --condition 336 96 8 last --seeds 41 53 67 79 83 97 101 --learning-rate 0.0001
scaffolds/transformer/.venv/bin/python -m experiments.etth1.prepare --condition 96 96 1 last --condition 336 336 1 last --seeds 41 53 67 79 83 97 101
commit=$(git rev-parse HEAD)
sbatch --parsable --array=269-612%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/etth1/kennel.sbatch "$commit"
```

## Full B1 on Kennel

Full B1 has a separate learned cutoff per layer and head, initialized to 6.
It combines the eighth and first powers of the clipped score, dividing each
by its causal L2 norm before applying the two signed coefficients. This model
omits head output RMSNorm. Both training and holdout evaluation use the
fused Triton kernel on H100 with FP32 inputs and IEEE dot products.

[Allocate B1](b1.py) against all 152 query recipes in the
[pinned selection](results/selection.yaml). The same seeds, training windows,
patches, centering choices, learning rates and epoch budgets give 120 models
at 336 → 96 and 32 at other context or horizon lengths. Retain the best
checkpoints for the 30 models in the later ETTh1 and ETTh2 comparison.
That evaluation reproduces each test MSE and MAE before scoring the two
holdouts. It checks the original checkpoint hash and fused implementation.

With the same locked CUDA 12 environment, both datasets and a fresh path
outside the checkout, preview and allocate once.

```bash
plan_dir=$(mktemp -d)
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.etth1.b1 --dry-run
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m experiments.etth1.b1 --plan "$plan_dir/etth1.tsv"
```

Commit the code and recipes, qualify the fused implementation, then check
the live queue and limits. The following commands use the first B1 allocation
after 613 existing entries. Fresh allocations must use the indices in their
own TSV. Only replay depends on training. It checks the 30 parents and
their validation-best checkpoints before using them.

```bash
commit=$(git rev-parse HEAD)
gpu=(--partition=standard,long --nodelist=dogo --gres=gpu:h100:1 --mem=28G --time=03:00:00 --output="$plan_dir/slurm-%A-%a.out")
parents=$(sbatch --parsable "${gpu[@]}" --array=613-642%2 --export=ALL,OPENBLAS_CORETYPE=Haswell,FORECAST_B1=1,KENNEL_KEEP_CHECKPOINTS=1 experiments/etth1/kennel.sbatch "$commit")
sbatch --parsable "${gpu[@]}" --array=643-764%2 --export=ALL,OPENBLAS_CORETYPE=Haswell,FORECAST_B1=1,KENNEL_KEEP_CHECKPOINTS=0 experiments/etth1/kennel.sbatch "$commit"
sbatch --parsable "${gpu[@]}" --array=765 --dependency="afterok:${parents%%;*}" --export=ALL,OPENBLAS_CORETYPE=Haswell,FORECAST_B1=1,KENNEL_KEEP_CHECKPOINTS=0 experiments/etth1/kennel.sbatch "$commit"
```
