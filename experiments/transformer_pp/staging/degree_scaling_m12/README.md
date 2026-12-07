# Degree scaling at m = 12: Hermite and static

Opened 2026-12-07. The [degree-scaling collection](../../results/pretraining/polynomial/degree_scaling/README.md)
lists fixed Hermite and learned static at `m = 12` as not run; these two runs fill those cells. Runs and pins:
[selection.yaml](selection.yaml).

| Coefficients | m = 8 | m = 12 | m = 12 (% vs exp) |
| --- | --- | --- | --- |
| Fixed Hermite | 14.225 | **14.203** | −0.38% |
| Learned static | 14.294 | 14.246 | −0.08% |
| Fixed Taylor | 14.218 | 14.309 | +0.36% |
| Query + W decay | 14.323 | 14.226 | −0.22% |

Validation-best perplexity, every run at update 7,500. Exp 14.257, softmax 14.543.

- Hermite at `m = 12` is the collection's best cell, 0.38% below exp. Static at `m = 12` ties exp (−0.08%).
- Going from `m = 8` to 12, Hermite (−0.16%), static (−0.33%) and query (−0.68%) all improve; Taylor gets worse
  (+0.63%).

**Runs.**
- `rdb9cd149d1ba` (Hermite) and `r8d0354aec3c8` (static) are their `m = 8` partners' recipes, `ra040de24096c` and
  `r9c69dd7cfc8d`, at degree 12.
- Hermite's coefficients are those of `exp(1/2) sum_(r<=12) He_r(s)/r!`.
- Both ran on the Mosaic kernels on a B300.

**Limits.**
- One seed each.
- The two runs evaluate head RMSNorm with the max-abs prescale. It computes the same function as the other cells'
  plain arithmetic, and the collection's analysis treats it as an execution setting.

**Placing.**
- Add the two primary runs to the collection's selection in place of its `not_run` entries, then regenerate.
- Extend `plot.py`'s `ABSENT` defaults with the recipe keys added since its older runs. Its check compares recipe
  files, and `scaffolds.records create` writes every current key: `continuation.skipped_sequences`,
  `train.gradient_event_*`, the score-transform and score-MLP defaults, among others.
