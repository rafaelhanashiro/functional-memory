# Electricity Hourly

Use the [Monash hourly release, version 3](https://zenodo.org/records/4656140).
The [manifest](manifest.json) pins both the archive and its single TSF member.
The loader checks customer order, start, length and finiteness before returning
the original 321 × 26,304 readings in FP32. No interpolation or resampling.

```bash
python3 scaffolds/transformer/data/corpora/electricity/build.py /data/cl/u/rafah/home/datasets/electricity
```

An existing verified archive may be supplied with `--archive PATH`.
The [forecast study](../../../../../experiments/electricity/README.md) defines the
time and customer splits.
