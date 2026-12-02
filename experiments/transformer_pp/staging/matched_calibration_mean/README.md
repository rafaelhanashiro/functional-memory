# Frozen polynomial interventions on matched validation sequences

Opened 2026-12-02. How much do validation predictions change when each head's query-dependent polynomial is fixed to its calibration mean? How does that compare with restoring the learned static model's Taylor coefficients on the same examples?

All four conditions use the validation-best checkpoint of each original degree-eight-core Transformer++ model at update 7,500. The calibration-mean models average effective monomial coefficients over validation rows 0–63. For SoS these are the coefficients of the expanded polynomial. Native and modified checkpoints score rows 64–4,863, giving 4,800 sequences of 2,048 targets each. For the static model we select those rows from the [archived Taylor reset](https://github.com/rafaelhanashiro/functional-memory/blob/0798c420798a8318a1173b54f9cb7439981721c9/experiments/transformer_pp/staging/static_taylor_reset/README.md).

The matched evaluations use H100 GPUs, as did the archived Taylor reset. The original 256-sequence query and SoS evaluations used B300 or B200 GPUs. Calibration means are recomputed on the original inputs with the original microbatch size. All other model parameters stay fixed. The loss difference is modified minus native NLL, with a paired 95% normal interval from the per-sequence differences. These intervals describe variation across validation sequences at a fixed checkpoint and calibration set.

The [selection](selection.yaml) identifies the three evaluation runs and pins the archived static input by Git revision and checksum. From the repository root, regenerate the [comparison](summary.csv) with `python -m experiments.transformer_pp.staging.matched_calibration_mean.report`.
