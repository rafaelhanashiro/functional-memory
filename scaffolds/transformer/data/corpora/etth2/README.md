# ETTh2

The [second hourly station](https://github.com/zhouhaoyi/ETDataset/blob/11ab373cf9c9f5be7698e219a5a170e1b1c8a930/ETT-small/ETTh2.csv)
in ETT-small provides 17,420 hourly observations. The [manifest](manifest.json)
pins the original file and the same split boundaries as ETTh1. Use the
shared ETT builder from the repository root on Kennel.

```bash
python3 scaffolds/transformer/data/corpora/etth1/build.py /data/cl/u/rafah/home/datasets/etth2 --station etth2
```

For the [ETTh1 transfer evaluation](../../../../../experiments/etth1/README.md),
only the test target interval and its observed histories enter the predictions
and scores. The ETTh1 training period provides scaling statistics.
