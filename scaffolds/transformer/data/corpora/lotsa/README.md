# LOTSA foundation-model pretraining data

This is an independent reconstruction of the 80% public LOTSA and 20% synthetic
mixture. The external run's exact corpus list, window draws and synthetic generator
are unavailable. The selection and algorithm here define the local comparison.

## Real series

[sources.json](sources.json) pins the source revisions and each Arrow shard's
Hugging Face LFS digest. To reconstruct the 78-corpus allowlist, take directory
names present in both [Salesforce/lotsa_data](https://huggingface.co/datasets/Salesforce/lotsa_data/tree/8191fd29eb5cf906ec55effca44d8059888b615d)
and [Salesforce/GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain/tree/6830b624de7ed2b3d3e5b85bb6959d81dcc5d874),
then exclude the following.

- All 28 [Salesforce/GiftEval](https://huggingface.co/datasets/Salesforce/GiftEval/tree/30841734ac5cfddbd0c3bad6d09d2b6b32becbb0)
  names, including every training split. We also leave out `solar_power` and
  `weather` as a precaution against aliases. The overlap check is at corpus
  level. It does not establish absence of every duplicated individual observation.
- `era5_*`, `cmip6_*`, `buildings_900k`, `azure_vm_traces_2017` and
  `borg_cluster_data_2011` for storage and download cost.
- `lcl`, `nn5_weekly`, `traffic_weekly`, `uber_tlc_daily`,
  `kaggle_web_traffic_weekly` and `wiki-rolling_nips` to limit repeated sampling
  of similar sources at multiple aggregations.

Each source row contributes one series per target channel. Time order is unchanged.
The little-endian float32 values reside in `<corpus>/values.f32` and the little-endian
int64 half-open slices in `<corpus>/index.npy`. A series slot must have at least
three finite observations. Raw covariates are unused. Every series slot in each
selected corpus is eligible, regardless of length.

## Reconstruction on Kennel

From the checkout root, use the locked Transformer environment with PyArrow.

```bash
py=scaffolds/transformer/.venv/bin/python
data=/data/cl/u/rafah/home/datasets/time_series_bea
"$py" -m scaffolds.transformer.data.lotsa_prepare --root "$data/lotsa" --profile full
"$py" -m scaffolds.transformer.data.lotsa_prepare --root "$data/lotsa" --profile full --verify
"$py" -m scaffolds.transformer.data.lotsa_prepare --root "$data/lotsa-smoke" --profile smoke
```

Check the source list directly against the pinned upstream metadata with

```bash
"$py" -m scaffolds.transformer.data.corpora.lotsa.prepare | cmp - scaffolds/transformer/data/corpora/lotsa/sources.json
```

The full download needs 28.2 GiB for raw files in a temporary directory or the
optional `--cache` path. Only packed data and metadata remain by default.
Rerunning preparation checks and reuses completed corpora. `--verify` checks the
packed files offline. The smoke profile includes HZMETRO, M1 monthly and M1
quarterly for a small end-to-end test with all three frequency groups. Never
report smoke results as a full run.

## Sampling

Use `BatchSampler(root, seed=11).batch(step, batch_size, context, horizon)`.
The same seed and step reproduce the same draws independently of prior calls,
model initialization and checkpoint restarts. Each example independently has
probability 0.2 of being synthetic. For real examples, draw a frequency group
with probabilities 70% daily or finer, 20% weekly or monthly and 10% quarterly
or yearly. Within a group use weights proportional to
`min(series_slots, 500000) ** 0.35`, then choose a slot uniformly.

For long series sample a uniform starting offset and take a contiguous window
of context plus horizon. For shorter series, retain the whole sequence with a
uniformly drawn feasible split between history and targets. Right-align the
history against the last context position and mask unavailable targets.
Require two observed history samples and at least one observed future sample.
Return finite float32 values with zeros at missing or padded positions and a
separate boolean observation mask.

Synthetic series combine piecewise linear or polynomial trends, one to three
fundamental frequencies with harmonics, stable autoregressive noise, a random
scale and offset, occasional exponential transforms or zero inflation, and
sparse missingness. Exact local distributions are in [lotsa.py](../../lotsa.py).
