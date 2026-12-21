# Forecasting across electricity customers

Does supervising every causal patch help polynomial attention forecast
customers it never saw in training? The [exploratory report](../../results/exploratory/electricity/README.md)
covers this comparison and transfer to oil temperature. [Study membership](sweep.yaml)
and [run index](runs.csv) identify the executions on Kennel.

## Default for new Electricity runs

The `split_variance` protocol gives each customer equal weight and measures
error relative to that customer's own fluctuations. It applies to the JAX
models, native FLA Gated DeltaNet, direct ridge, ridge corrections and
seasonal controls. The [pilot](../../results/exploratory/electricity/README.md#split-variance-pilot)
checks the complete path. The model receives history only. The denominators
scale errors and never enter features.

* Sample a training customer and a valid window start uniformly with replacement
  for each of the 64 examples per update. Windows can start at hour zero.
  Divide each squared error by that customer's population variance over
  all 15,360 training hours. This is an offline loss weight. It can use readings
  later than an individual training window, but uses no validation or test hours.
  The default every-patch experiments retain supervision at all 42 positions.
* Validation uses the 40 validation customers in hours [15360, 17544).
  Test uses hours [17544, 26304), reporting the 40 unseen customers and
  training customers separately. A forecast covers 96 hours. The origins
  advance 97 hours, giving 22 validation and 90 test windows per customer.
  Use the earliest minimum validation sMSE to select a checkpoint.
* For each customer, pool the squared errors and the target readings across
  the scored windows and leads. Divide that customer's MSE by the population
  variance of those same targets, then average the ratios over customers.
  This equals the mean of one minus each customer's R². A gap between
  forecasts affects neither sum. The 96, 192 and 336 hour histories share
  targets. Transfer panels count each scored forecast and lead, including
  repeated timestamps. Standardized MAE uses the corresponding standard
  deviation. MASE keeps its historical seasonal reference.
* A zero training variance fails before training. A constant evaluation
  target has undefined standardized error. Report its ID and raw MSE under
  `zero_variance_raw_mse`, exclude it from standardized aggregates, and
  record the eligible customer and window counts. An entirely undefined
  panel fails. The 2014 test includes all 40 unseen customers and 240 of
  241 known customers. T183 has constant demand in 2014.

Fresh neural recipes specify `data.dataset_config.protocol`. Classical
recipes specify `protocol` at the top level. Absence of this field preserves
the original `calibration_rms` behavior. The original comparison sections
below document that protocol and its historical array offsets. Replay their
original recipes at their recorded source commits. Keep results from the two
protocols separate, including for models with the same architecture.

### Pilot on Kennel

The five pilot jobs use membership offset 3331. The four neural models
use the smallest shape, two heads, seed 11 and 1,000 updates with 50 warmup
steps. Test after restoring the best of steps 500 and 1,000. Both residual
models use the same training-weighted ridge fit with fixed penalty 0.0001.
Standalone ridge selects its penalty on validation. Use the locked JAX
and native FLA environments in the new worktree. To prepare a fresh
execution, choose distinct labels and use the new membership offset.

```bash
py=scaffolds/transformer/.venv/bin/python
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -m experiments.electricity.split_pilot
"$py" -m experiments.electricity.split_pilot --allocate
```

Commit the allocated inputs. Check the current [limits](../../CLUSTERS.md)
before submitting. The pilot used the following commands.

```bash
commit=$(git rev-parse HEAD)
outdir=$(mktemp -d "$HOME/electricity-smse-XXXXXXXX")
submit_smse_pilot() {
  sbatch --parsable --nodelist=samoyed --time=00:45:00 --mem=24G \
    --output="$outdir/slurm-%A-%a.out" \
    --export=ALL,OPENBLAS_CORETYPE=Haswell,KENNEL_KEEP_CHECKPOINTS=0 \
    "$@" experiments/electricity/kennel.sbatch "$commit" 3331
}
submit_smse_pilot --array=0 --partition=standard --job-name=smse-classical
submit_smse_pilot --array=1-4 --partition=standard,long --gres=gpu:1 --job-name=smse-pilot
```

## Original comparison with RMS calibration

The [Monash Electricity Hourly archive](../../scaffolds/transformer/data/corpora/electricity/README.md)
has 321 customers, each observed for 26,304 hours. The recorded permutation
(seed 126) assigns 241 to training, 40 to validation and 40 to testing.
Each run trains one shared model with no customer identifiers. For each
update, sample 64 customers uniformly with replacement, then a window
uniformly per customer. Pair these draws across models by seed and block.

* Hours 0–671 determine an RMS weight for the training loss per customer.
  No calibration data enter a prediction. Training histories and targets
  lie entirely in [672, 15360). This gives 3,539,808 hourly values across
  the 241 training customers, excluding calibration.
* Validation forecasts for the 40 validation customers have targets in
  [15360, 17544). The validation criterion is mean customer MSE divided
  by the respective pre-cutoff variance, with 336 hours of history.
  Evaluate every 500 updates for 10,000 updates. Keep the earliest
  minimum for each seed and select one rate per mechanism and objective
  by the mean of those minima. Use the lower rate to break ties.
* Test targets lie in [17544, 26304), the 2014 period. Evaluate the
  training customers and the 40 unseen customers separately. Origins
  start at each evaluation boundary and advance by 97 hours. This makes
  four-day targets disjoint while varying the start hour. Histories
  always end immediately before the origin. The primary endpoint is
  mean standardized MSE at 336 hours on unseen customers.
* Evaluate the same checkpoints and ridge fits without training or
  tuning on ETTh1 and ETTh2 oil temperature. Target hours 11520–14399
  use all 2,785 hourly origins per station and the corresponding station's
  first 8,640 hours for scoring units. At every evaluation, compare
  96, 192 and 336 hours of history at identical target times.
  Electricity scoring uses per-customer statistics on [0, 15360).
  Standardized MSE, standardized MAE and MAE divided by historical
  24-hour seasonal MAE are averaged equally over customers. Reference
  statistics enter only the metrics.

The input is 42 non-overlapping eight-hour patches. Each patch is centered
using the cumulative mean through that patch and divided by the square
root of the prefix variance plus 0.01 times the prefix second moment plus
10⁻⁶. These terms keep flat histories finite. Invert the transformation
at each output using the same prefix statistics. The loss is squared
error divided by the training customer's calibration mean square
(RMS floor 0.001). Average equally over 96 leads, 64 examples and either
the final position or all 42 positions. Each position forecasts the
96 hours immediately after its own patch. At evaluation both objectives
use only the final position. The paired budgets match input positions
and updates. All-patch supervision costs additional readout computation.

Use four layers of width 128, two 64-channel heads, SwiGLU width 384,
RoPE, QK RMSNorm with learned positive head scales, reference initialization
and FP32 blocked causal strips. Compare softmax, unnormalized exponential,
and unnormalized degree-four static and tanh query-dependent polynomial
attention. All unnormalized variants use per-head RMSNorm with max-abs
prescaling. The exponential subtracts the largest score in each row.
Use AdamW with weight decay 0.01, clipping at 1, 5% warmup and cosine
decay to one tenth of peak. Cross peak rates 0.0001 and 0.001 with seeds
11, 23 and 37. The [recipe builder](prepare.py) freezes all settings.

Classical controls repeat the last value, day or week when enough history
is available. Fit mean-centered direct ridge independently at each context
using 640,000 paired history/target draws from the same training pool and
the same customer weights. Choose the penalty from the recorded eight
values by validation MSE, then hold it fixed across all test panels.

## Reproduction on Kennel

Use a separate worktree. Commands below assume an empty initial run list.
New executions append collision-checked IDs and use their new indices.
Each job verifies its commit, data and lock. Neural jobs perform a full
batch pilot, save/reload and update replay before training. The latest
complete validation block is resumable. New [Kennel runs](../../CLUSTERS.md#kennel-checkpoint-storage)
keep the validation best on shared scratch through test evaluation. To keep it
after verification, submit with `--export=ALL,KENNEL_KEEP_CHECKPOINTS=1`.
Terminal validation scores in `completion.json` remain separate from
`best_validation.json` and selected-checkpoint test scores.

```bash
uv sync --project scaffolds/transformer --locked --extra cuda --link-mode hardlink
UV_PROJECT_ENVIRONMENT=$PWD/scaffolds/transformer/.venv-cuda13 uv sync --project scaffolds/transformer --locked --extra cuda13 --link-mode hardlink
python3 scaffolds/transformer/data/corpora/electricity/build.py /data/cl/u/rafah/home/datasets/electricity
python3 scaffolds/transformer/data/corpora/etth1/build.py /data/cl/u/rafah/home/datasets/etth1
python3 scaffolds/transformer/data/corpora/etth1/build.py /data/cl/u/rafah/home/datasets/etth2 --station etth2
JAX_PLATFORMS=cpu scaffolds/transformer/.venv/bin/python -m pytest -q experiments/electricity/tests experiments/etth1/tests
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --baselines
```

Commit recipes and code, then check [cluster limits](../../CLUSTERS.md) before submitting.

```bash
commit=$(git rev-parse HEAD)
sbatch --parsable --partition=standard --nodelist=dogo --array=0 --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$commit"
sbatch --parsable --array=1-48%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$commit"
```

## How much does supervising many positions help?

Repeat the paired comparison on six additional seeds. Include a control
that scores exactly one position per example, chosen uniformly among all
42. Sampling uses a separate random stream, preserving customer and
window draws across objectives. Its expected loss for any window equals
the every-patch loss. Both see the same distribution of history lengths,
but the control uses 1/42 as many supervised positions. Both compute
all outputs before selecting the loss, so this measures supervision
density at fixed updates and inputs, without claiming equal wall time.
Select a rate using only validation scores within these six seeds.

Allocate only after all jobs from the preceding comparison have
finished. Commit the frozen inputs before launching each new array.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --seeds 41 53 67 79 83 97 --objectives last random all
# After committing the new inputs and checking cluster limits
sbatch --parsable --array=49-192%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)"
```

## Customer count, degree and patch length

Each comparison changes one aspect of the primary design. The training
sets use the first 8, 32 or 128 of the original 241 customers, with
unchanged validation and unseen customers. The smaller sets therefore
repeat windows more often at the same update count. Known-customer
scores refer to the respective training subset. Degree 2 and 8 use the
same learned static and query-dependent parameterizations as degree 4.
Patch lengths of 24 and 4 hours yield 14 and 84 positions per example.
These runs use identical hours and update budgets but different numbers
of input patches. Compare each against the primary grid on the same three
seeds, reselecting rates by the same validation rule within each setting.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --customers 8 32 128
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --methods static query --degrees 2 8
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --patch 24
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --patch 4
# After committing the new inputs and checking cluster limits
sbatch --parsable --array=193-480%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)"
```

## Robustness to customer composition and model size

Repeat the 8- and 32-customer comparison for softmax and the query
polynomial in six additional non-overlapping blocks. For each offset
in the training permutation, use the following 32 customers and their
first eight. Keep the 40 validation customers and 40 unseen customers
fixed. Each block has its own validation-based rate selection. Offset
zero comes from the preceding comparison. Offsets 32 through 192 are
the independent check of training-set composition.

Separately increase depth to eight and width to 256 with four heads.
Keep 241 training customers, 8-hour patches, both objectives,
the same three seeds, rates and number of updates.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --methods softmax query --customers 8 32 --offsets 32 64 96 128 160 192
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --depth 8 --width 256
# After committing the new inputs and checking cluster limits
sbatch --parsable --array=481-816%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)"
```

## Scale with a constant input coordinate

A flat first patch gives the original model an all-zero normalized
input. Append one constant 1 to every normalized patch to give its
input projection a learned offset drawn at reference initialization.
The constant carries no time, customer or value information. Use this
same representation for all four attention mechanisms at four layers
and width 128, eight layers and width 256, and twelve layers and width
384. These are fresh runs. Original eight-layer numerical failures stay
in the selection and exclude the affected comparisons from rate selection.
Keep the data and three-seed paired protocol of the primary grid.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature --depth 8 --width 256
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature --depth 12 --width 384
# After committing the new inputs and checking cluster limits
sbatch --parsable --array=817-960%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)"
```

## Confirm the largest model and extend training

At 12 layers and width 384, validation chose a peak rate of 0.0001
for all four every-patch models with a constant coordinate. Hold that
rate fixed. Repeat on seven new seeds and separately train from scratch
on the original three seeds for 40,000 updates. Scale warmup and decay
to the longer budget, and validate every 1,000 updates there. The
confirmation reuses the original customers and target hours. It checks
sensitivity to random seed, with no new validation search over rates.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature --depth 12 --width 384 --objectives all --rates 0.0001 --seeds 101 103 107 109 113 127 131
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature --depth 12 --width 384 --objectives all --rates 0.0001 --steps 40000
# After committing the new inputs and checking cluster limits
sbatch --parsable --array=961-1000%4 --gres=gpu:1 --exclude=akita,collie,dogo,doodle,mastiff,terrier --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)"
```

## Forecast-day conditioning

Does adapting polynomial coefficients to the lead time improve on a
day-dependent exponential temperature? See the [paired comparison](../../results/exploratory/electricity_horizon/README.md).
Use the same customers, splits, sampling, 336-hour context, 8-hour patches,
constant input coordinate and every-patch training. Keep four layers,
width 128 and 10,000 updates. Fix the peak rate at 0.001, which validation
selected for both families at this shape with the constant coordinate.
Cross the six variants with 1, 2 and 4 heads (128, 64 and 32 channels per
head), direct and residual prediction, and seeds 11, 23, 37, 53 and 71.

Every model uses the same 96 output columns, grouped into four consecutive
24-hour forecasts. All polynomial variants are unnormalized degree four
with query-dependent tanh coefficients. In the base models the output columns
read a single final hidden state. Conditioned models compute the final
block for each day using the same parameters and historical states. Given
the normalized input h and a learned day embedding e (initial SD 0.1),
the query projection reads h + e, while keys and values read h. The
query-only controls keep the original kernels. In the full polynomial arm
the coefficient generator also reads h + e. In the full exponential arm
each head multiplies the score by exp(a tanh(wᵀ(h + e))), with a initially
zero and independent Gaussian w entries of variance 1/128. The day enters
neither earlier blocks nor the targets. Matched updates and inputs do
not equalize FLOPs between one and four reads of the final block.

Direct predictions restore the causal prefix mean. Residual predictions
replace that mean with a frozen ridge forecast, retaining the identical
scale on the network output. Fit ridge from 640,000 training windows
(seed 11, block 0), with the penalty 0.0001 selected in the preceding
336-hour baseline. For each prefix length use the corresponding trailing
hours of each fit window, centered at their own mean, and the same target.
At inference each position receives its own prefix alone. The ridge fit
is shared by specification across seeds. Each residual run records the
weight hash. Compare all variants on the held-out forecasts and each
24-hour subset of the 96 leads at the validation-best checkpoint.

Allocate the fresh grid once. Commit the recipes before submission.
The array uses zero-based indices with an explicit membership offset to
fit the scheduler's maximum task index. On the launch revision the first
new run is at index 1001. Check current limits and exclusions before use.

```bash
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare_horizon
sbatch --parsable --array=0-179%4 --partition=standard,long --gres=gpu:1 --exclude=collie,dogo,doodle,mastiff --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)" 1001
```

## Degree eight at the two larger sizes

Does increasing the polynomial degree from four to eight lower unseen-customer
MSE? Pair each new run with its degree-four counterpart by architecture,
coefficient type, objective, peak rate and seed. Keep the constant input
coordinate and 10,000 updates throughout. At each size, select the rate
separately for each degree, coefficient type and objective using the original
three seeds and validation rule (24 runs per size). At 12 layers, repeat
every-patch training on the seven confirmation seeds at 0.0001 (14 runs).
These seeds use the same customers and test period.

Record the membership offset before adding the 62 runs. Slurm indices
0–61 address this block in preparation order. The launch commit
`f76fd1fc1` used offset 1001. When running the commands in this README
in order from an empty study, the offset is 1181.

```bash
offset=$(scaffolds/transformer/.venv/bin/python -c 'import yaml; print(len(yaml.safe_load(open("experiments/electricity/sweep.yaml"))["run_ids"]))')
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature --depth 8 --width 256 --methods static query --degrees 8
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature --depth 12 --width 384 --methods static query --degrees 8
scaffolds/transformer/.venv/bin/python -m experiments.electricity.prepare --constant-feature --depth 12 --width 384 --methods static query --degrees 8 --objectives all --rates 0.0001 --seeds 101 103 107 109 113 127 131
# After committing the new inputs and checking cluster limits
sbatch --parsable --array=0-61%4 --gres=gpu:1 --exclude=collie,dogo,doodle,mastiff,terrier --output=slurm-%A_%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)" "$offset"
```

## Forecast-day conditioning at the two larger sizes

Repeat the six forecast-day variants at eight layers of width 256 and
twelve layers of width 384. Each shape has 180 fresh runs with one, two
or four attention heads, direct or residual forecasting, and the same
five paired seeds. The per-head Q/K and value widths are 256, 128 and
64 for the first shape and 384, 192 and 96 for the second. The earlier
twelve-layer model had six heads. Keep the polynomial degree at four.
The day-conditioned temperature direction has initial variance equal
to the inverse of the hidden width.

Use the same data, 42 patches, 96 leads, 64 windows per update and
10,000 updates as in the four-layer comparison. Fix the peak rate
at 0.0001, selected in the preceding every-patch comparison with a
constant input at both larger sizes. The CPU ridge fit uses one
OpenBLAS thread with Haswell dispatch on both host types to keep its
arithmetic consistent. Each residual run records the fitted weight hash.
The [forecast-day report](../../results/exploratory/electricity_horizon/README.md)
compares each shape separately. The new selection contains only fresh
executions, including six eight-layer direct controls at settings used
previously. The previous controls lack the per-customer daily metrics.

The new runs start at membership index 1243 on the launch revision.
Record the current offset before allocating a fresh comparison. The
allocator interleaves shapes with both fully conditioned variants first.
Commit the inputs and selection and check live scheduler limits before
submission.

```bash
py=scaffolds/transformer/.venv/bin/python
offset=$("$py" -c 'import yaml; print(len(yaml.safe_load(open("experiments/electricity/sweep.yaml"))["run_ids"]))')
"$py" -m experiments.electricity.prepare_horizon --scaled
# Once the frozen inputs are committed
sbatch --parsable --job-name=electricity-horizon --array=0-359%6 --partition=standard,long --gres=gpu:1 --exclude=collie,dogo,doodle,mastiff,terrier --export=ALL,OPENBLAS_CORETYPE=Haswell --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$(git rev-parse HEAD)" "$offset"
```

## Linear attention and native Gated DeltaNet

The [linear attention comparison](../../results/exploratory/electricity_linear/README.md)
asks whether a learned intercept, query dependence, or curvature improves
on the score itself. It also compares with the reference Gated DeltaNet
(GDN) backbone from Flash Linear Attention (FLA). The comparison pairs
all 180 day-independent exponential and degree-four controls above with
450 fresh runs. These cross five new architectures, three sizes, one,
two or four heads, direct or ridge-residual forecasting, and seeds 11,
23, 37, 53 and 71. All use the same customer split, sampled windows,
prefix features, supervision at all 42 patches, validation and test panels.
The four new dot-product models use the same Transformer++ scaffold as
the controls. They use a fixed linear, learned static affine, query-dependent
affine or query-dependent quadratic score.

The GDN path instantiates the upstream PyTorch `GatedDeltaNetModel` at
revision `516143e31fce09925e6c39ac37148444bad176c4`, the Transformer++
native FLA baseline revision. We replace the vocabulary interfaces with
a 9-channel patch projection and a 96-channel readout. Both use the
upstream linear initializer. The normalizations, convolution, gates,
recurrence and feed-forward blocks come from FLA. No calendar inputs or
lead-specific attention parameters are used.

| Transformer++ layers × width | GDN layers × width | GDN feed-forward width | Total key width | GDN trainable parameters |
| --- | --- | ---: | ---: | ---: |
| 4 × 128 | 4 × 128 | 296 | 96 | 870,632–873,152 |
| 8 × 256 | 8 × 256 | 600 | 192 | 6,895,472–6,905,504 |
| 12 × 384 | 16 × 320 | 848 | 240 | 22,979,648–23,004,704 |

The total key width is three quarters of hidden width, divided evenly
across heads. Total value width is twice the total key width. The largest
GDN uses 16 layers because a width of 384 would require a 288-channel
single key head beyond FLA's 256-channel limit. This preserves the
projection ratios across all head counts at each parameter budget.

Every model uses 10,000 AdamW updates on batches of 64, with 500
warmup steps and cosine decay to a tenth of peak. The peak is 0.001
at the smallest size and 0.0001 at both larger sizes. The GDN optimizer
uses PyTorch fused AdamW with the native exemptions for normalization,
biases and parameters flagged to skip decay. It uses FP32 master weights
and BF16 autocast. The JAX models run in FP32. GDN training replays
the FLA forward and backward kernels in a CUDA graph with the optimizer
outside the graph. Every job must pass the full-batch pilot and replay
a nonzero update from a restored checkpoint. GDN also checks graph
execution against eager execution. The common JAX receipt tool records
its expected config rejection for PyTorch recipes. Native execution
checks the dedicated lock and installed FLA source revision directly.

Kennel membership starts at 1603 for this launch. For a fresh allocation
capture the offset before running the allocator. Use the existing Kennel
CUDA environments and sync the separate FLA lock in the same worktree.
The ID file is temporary. The selection records the actual runs.

```bash
py=scaffolds/transformer/.venv/bin/python
uv sync --project scaffolds/transformer/native_fla --locked --link-mode hardlink
scaffolds/transformer/native_fla/.venv/bin/python -m pytest -q experiments/electricity/tests/test_native.py
"$py" -m pytest -q experiments/electricity/tests
offset=$("$py" -c 'import yaml; print(len(yaml.safe_load(open("experiments/electricity/sweep.yaml"))["run_ids"]))')
ids=$(mktemp)
"$py" -m experiments.electricity.linear > "$ids"
"$py" -m results.exploratory.electricity_linear.report --select "$ids"
# Once inputs and selection are committed and live limits checked
commit=$(git rev-parse HEAD)
sbatch --parsable --job-name=elec-gdn --array=360-449%3 --partition=standard,long --gres=gpu:1 --exclude=akita,collie,dogo,doodle,shiba,terrier --time=02:00:00 --mem=28G --export=ALL,OPENBLAS_CORETYPE=Haswell --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$commit" "$offset"
sbatch --parsable --job-name=elec-linear --array=0-359%6 --partition=standard,long --gres=gpu:1 --exclude=collie,dogo,mastiff,samoyed --export=ALL,OPENBLAS_CORETYPE=Haswell --output=slurm-%A-%a.out experiments/electricity/kennel.sbatch "$commit" "$offset"
```

## Complete the degree-eight comparisons

The [degree-eight comparison](../../results/exploratory/electricity_degree_eight/README.md)
pairs every learned polynomial from the first 2,053 Electricity runs with
the same setting at degree eight. The allocator verifies that source list,
loads the recipes with their historical defaults and checks their hashes.
It keeps the data, batching, objective, attention parameterization, model
shape, optimizer schedule and seed fixed. Runs differing only in degree
or inactive naming fields share a target. In particular, the base horizon
variant has no day input, so the same target serves the query-dependent
degree-one, two and four models. The fixed score remains a linear control.

The 738 new runs start at membership index 2,053. The first 354 cover
the head-count and forecast-day experiments, alternating sizes. The
remaining 384 cover the earlier ablations. Each job runs on one GPU.
Use a fresh checkout of the source study with no degree-eight completion
selection to allocate. The dry run also works after allocation.

```bash
py=scaffolds/transformer/.venv/bin/python
"$py" -m experiments.electricity.degree_eight --dry-run
offset=$("$py" -c 'import yaml; print(len(yaml.safe_load(open("experiments/electricity/sweep.yaml"))["run_ids"]))')
ids=$(mktemp)
"$py" -m experiments.electricity.degree_eight --allocate > "$ids"
"$py" -m scaffolds.records index experiments/electricity
JAX_PLATFORMS=cpu "$py" -m pytest -q experiments/electricity/tests
# Commit the inputs and selection, verify the frozen set and check current Kennel limits.
commit=$(git rev-parse HEAD)
python3 scaffolds/launch/frozen.py check --launch-commit "$commit" --experiment electricity --scaffold transformer
outdir=$(mktemp -d "$HOME/electricity-degree-eight-XXXXXXXX")
sbatch --parsable --job-name=elec-degree8 --array=0-737%9 --partition=standard,long --gres=gpu:1 --exclude=collie,dogo,doodle,mastiff --time=02:00:00 --mem=24G --export=ALL,OPENBLAS_CORETYPE=Haswell --output="$outdir/slurm-%A-%a.out" experiments/electricity/kennel.sbatch "$commit" "$offset"
```

## Query-dependent sums of squares on softplus scores

Does the Transformer++ weight with an exponential prefactor improve direct
forecasts or corrections to ridge? See the [comparison and controls](../../results/exploratory/electricity_sos/README.md).
Each setting matches a query-dependent polynomial control from the
forecast-day and degree-eight comparisons. Use the exponential of the raw
score times a degree-four or degree-eight sum of squares in the softplus
of the score. The factors use the [Transformer++ Taylor initialization](../transformer_pp/results/pretraining/parametrizations/prefactors/exp_prefactor_core_degree/README.md)
and per-head tanh conditioning without factorial scaling. Every variant
uses unnormalized attention with per-head RMSNorm.

Cross both degrees with the same three forecast-day inputs, direct or
ridge-residual prediction, three model shapes, one, two or four heads
and seeds 11, 23, 37, 53 and 71. Each job trains on one GPU for 10,000
updates. The peak learning rate stays at 0.001 for four layers and 0.0001
for eight and twelve layers. The 540 Kennel runs begin at membership
index 2,791. The allocator guards against adding the same grid twice.

From the isolated checkout at the end of the degree-eight comparison,
prepare and verify the inputs. The dry run also works after allocation.

```bash
py=scaffolds/transformer/.venv/bin/python
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$py" -m experiments.electricity.sos --dry-run
"$py" -m experiments.electricity.sos --allocate
"$py" -m results.exploratory.electricity_sos.report --select
"$py" -m pytest -q experiments/electricity/tests
```

Commit the inputs and selection. Check live Kennel limits and GPU health
before each submission. The first six tasks exercise both degrees, both
forecast modes and all three shapes. Check their full-batch pilots,
checkpoint replay and training progress before submitting the remainder.

```bash
commit=$(git rev-parse HEAD)
python3 scaffolds/launch/frozen.py check --launch-commit "$commit" --experiment electricity --scaffold transformer
outdir=$(mktemp -d "$HOME/electricity-sos-XXXXXXXX")
submit_electricity_sos() {
  sbatch --parsable --job-name=elec-sos --array="$1" --partition=standard,long --gres=gpu:1 \
    --exclude=collie,dogo,doodle,mastiff --time=02:00:00 --mem=24G \
    --export=ALL,OPENBLAS_CORETYPE=Haswell --output="$outdir/slurm-%A-%a.out" \
    experiments/electricity/kennel.sbatch "$commit" 2791
}
submit_electricity_sos 0-5
# After checking acceptance and progress
submit_electricity_sos 6-539%9
```

## Fused full B1 on Kennel

The [B1 allocator](b1.py) pairs the full model with every distinct split-variance
query setting. It preserves the controls' seeds, batches, patches, supervision,
customer subsets, learning rates, budgets and forecast targets. The learned
cutoff starts at 6 in every layer and head. Both powers are part of one model,
so varying the degree again would repeat a run. The two signed coefficients
start at (1, 0), with no additional head output RMSNorm.

The 310 early query settings and 270 forecast-day settings overlap at six
identical direct forecasts. One model serves both comparisons at each overlap.
This gives 574 runs, including 351 at 4 × 128, 111 at 8 × 256 and 112 at
12 × 384. Earlier runs without the constant patch coordinate stay in the grid.
Keep their numerical failures visible in results.

The day comparison crosses all three sizes, one, two or four heads, direct
or ridge-residual forecasts and five seeds. The base variant has a shared
hidden state for all four readout slices. In the other variants a day embedding
is added to the input of the final query projection. In `b1_coeff` both B1
coefficient projections also read that sum. In `b1_query` their inputs stay
unchanged. Keys, values and cutoff are independent of the requested day.
The final layer batches the four days independently so the fused call retains
the original causal time axis.

To reproduce the allocation, point `controls` to the Electricity study with
the 580 pinned controls in its index, sweep and run directories. The pinned
inputs were registered on the split-variance branch at `6488045d17`.
Run from a fresh worktree at the pre-allocation revision with this source,
the locked CUDA 12 environment and a fresh plan directory.

```bash
plan_dir=$(mktemp -d)
python_cmd=scaffolds/transformer/.venv/bin/python
JAX_PLATFORMS=cpu "$python_cmd" -m experiments.electricity.b1 --controls "$controls" --dry-run
JAX_PLATFORMS=cpu "$python_cmd" -m experiments.electricity.b1 --controls "$controls" --allocate --plan "$plan_dir/electricity.tsv"
```

Commit the paired recipes, run the H100 qualification and check live
resources as described in the [cluster guide](../../CLUSTERS.md). These
are the original array indices. For a new allocation, read the offset and
retention groups from its plan. Only eight seed-11 reference settings keep
their best weights. The other jobs retire their checkpoints after verified
evaluation.

```bash
commit=$(git rev-parse HEAD)
gpu=(--partition=standard,long --nodelist=dogo --gres=gpu:h100:1 --mem=28G --time=03:00:00 --output="$plan_dir/slurm-%A-%a.out")
sbatch --parsable "${gpu[@]}" --array=0-7%2 --export=ALL,OPENBLAS_CORETYPE=Haswell,FORECAST_B1=1,KENNEL_KEEP_CHECKPOINTS=1 experiments/electricity/kennel.sbatch "$commit" 3336
sbatch --parsable "${gpu[@]}" --array=8-573%6 --export=ALL,OPENBLAS_CORETYPE=Haswell,FORECAST_B1=1,KENNEL_KEEP_CHECKPOINTS=0 experiments/electricity/kennel.sbatch "$commit" 3336
```

## Matched Electricity comparisons on Kennel

The [allocator](complete_grid.py) fills gaps against the frozen split-variance
query controls used for B1. It adds 1,714 runs. There are 304 early forecasts
each for native FLA GDN, fixed linear attention and the two SoS degrees, 144
exponential customer-composition runs, 264 normalized softmax and 90 linear
forecast-day runs. The earlier and day comparisons share six base settings.
Numerical outcomes stay in their assigned cells.

The models are normalized softmax, unnormalized exponential, fixed linear,
native GDN, query polynomials and softplus-input SoS with exponential prefactor
(both at degrees four and eight), and full B1. The first comparison uses 241
customers, 336 hours, eight-hour patches with the constant coordinate,
every-patch supervision, 10,000 updates, direct prediction and seeds 11, 23
and 37. Peak learning rates are 0.001, 0.0001 and 0.0001 at the three scales.
The Transformer has 2, 4 and 6 heads of width 64. The native GDN uses the same
counts with its parameter-matched shapes and original FLA projection ratios.

[Array priorities](grid_arrays.py) favor filling each comparison across models.
After scaling, compare one, two and four heads at each size, then condition
direct forecasts on the day, then evaluate ridge corrections. These panels
use five paired seeds. A shared direct base run can contribute to two panels.
The remaining customer, supervision, patch, rate and budget settings follow.
Softmax conditions the final query alone or also its temperature. Fixed linear
conditions its query alone. A positive temperature would cancel under the
head RMSNorm apart from the numerical floor. Native GDN keeps its unmodified
backbone with a shared state and 96 distinct outputs. It has no day-specific
retrieval arm.

Use a fresh worktree with the three locked environments. Set `controls` to the
absolute path of the canonical split-variance Electricity study. Set `out` to
a fresh launcher directory on home. Run the acceptance and checkpoint checks
on each GPU type before production. The nine retained seed-11 weights are
the five additional two-head softmax base settings and four additional
standard six-head forecasts. All other successful runs retire their weights
after verification.

```bash
py=scaffolds/transformer/.venv/bin/python
"$py" -m experiments.electricity.complete_grid --controls "$controls" --dry-run
"$py" -m experiments.electricity.complete_grid --controls "$controls" --allocate --plan "$out/plan.tsv"
# Commit the new recipes, records, sources, membership and generated index.
commit=$(git rev-parse HEAD)
mkdir -p "$out/slurm"
python3 -m experiments.electricity.grid_arrays "$out/plan.tsv" > "$out/arrays.csv"
tail -n +2 "$out/arrays.csv" | while IFS='|' read -r panel native keep nice offset indices throttle count; do
    nodes=(--exclude=akita,collie,dogo,doodle,mastiff)
    if [[ "$native" == True ]]; then nodes=(--nodelist=samoyed); fi
    sbatch --parsable --job-name="elg-$panel" --partition=standard,long --time=03:00:00 \
      --gres=gpu:1 --mem=28G --nice="$nice" "${nodes[@]}" --array="$indices$throttle" \
      --export="ALL,OPENBLAS_CORETYPE=Haswell,KENNEL_KEEP_CHECKPOINTS=$keep" \
      --output="$out/slurm/slurm-%A-%a.out" experiments/electricity/kennel.sbatch "$commit" "$offset"
done
```
