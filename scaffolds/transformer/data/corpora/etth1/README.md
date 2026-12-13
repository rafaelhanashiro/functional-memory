# ETTh1

The [ETT-small source](https://github.com/zhouhaoyi/ETDataset/blob/11ab373cf9c9f5be7698e219a5a170e1b1c8a930/ETT-small/ETTh1.csv) provides 17,420 hourly readings. The builder verifies the raw CSV against [the manifest](manifest.json) and places both files under the requested dataset directory. Rebuild on Kennel from the repository root with

```bash
python3 scaffolds/transformer/data/corpora/etth1/build.py /data/cl/u/rafah/home/datasets/etth1
```

The [hourly ETT benchmark loader](https://github.com/yuqinie98/PatchTST/blob/main/PatchTST_supervised/data_provider/data_loader.py) uses rows 0–8,639 for training, 8,640–11,519 for validation and 11,520–14,399 for test. Later rows fall outside this protocol. The ETTh1 study standardizes the oil temperature field (`OT`) using the training mean and population standard deviation. Every forecast uses only earlier readings for context and keeps all target hours inside one split.
