# Learning-rate sweeps at d_K = 64

Opened 2026-12-06. How does each model at the reference shape (15 layers, width 896, `d_K` 64,
1× Chinchilla) respond to the learning rate, from half to four times the recipe's peak of 10⁻³?
The site's Learning-rate sweeps page draws the tables. Sweeps across key widths are in
[dk_scaling/learning_rate](../dk_scaling/learning_rate/README.md).

## Runs

The [selection](selection.yaml) pins 38 runs in three tables:

- **Baselines:** exp and the query polynomial (`m = 8`, W decay).
- **Prefactors on fixed kernels:** softplus(s) e^s.
- **Prefactors on SoS:** f(s) h(z) with z = softplus(s), and f(s) h(s) on the raw score, for f in
  softplus, e^s and sigmoid. h is the query SoS core of degree 8, plus e^s h(z) with a degree-12 core,
  with static factors, and with raw-input L2 on its coefficient generator's input.

Each rate scales the peak and the floor together. The runs at 2× and 4× of exp, query,
softplus(s) e^s, z h(z), e^s h(z) and sigmoid(s) h(z) trained on ORCD; the rest on Kennel.

## Findings

| Attention | ½× | 1× | 2× | 4× |
| --- | ---: | ---: | ---: | ---: |
| Exp | 14.573 | 14.257 | **14.212** | 14.342 |
| Query, `m = 8` | | **14.323** | 14.742 | 14.783 |
| softplus(s) e^s | | 14.132 | **14.118** | 14.359 |
| softplus(s) h(z) | 14.535 | **14.095** | 14.168 | 14.305 |
| e^s h(z) | | 14.067 | **14.001** | 14.179 |
| e^s h(z), raw-input L2 | | 14.088 | **14.050** | 14.188 |
| sigmoid(s) h(z) | | **14.271** | 14.381 | 14.366 |
| e^s h(z), core 12 | | 14.086 | **14.035** | |
| e^s h(z), static | | 14.141 | **14.053** | |
| e^s h(z), static, core 12 | | 14.091 | **14.038** | |
| softplus(s) h(s) | | **14.097** | 14.166 | 14.268 |
| e^s h(s) | | 14.089 | **14.063** | 14.210 |
| sigmoid(s) h(s) | | **14.148** | 14.281 | 14.378 |

Bold: each model's best rate.

- **Kernels with an e^s factor prefer twice the rate; the others prefer the recipe's.** Exp,
  softplus(s) e^s and every e^s h variant are best at 2×. The query polynomial and the softplus and
  sigmoid prefactors on SoS are best at 1×.
- **e^s h(z) is the best model at every rate it ran,** 1.1–1.5% below exp at the same rate. Each
  model at its best rate: 14.001 against 14.212 (−1.48%).
- **The query polynomial is the most sensitive to the rate:** +2.9% from 1× to 2×.
- **At 2× the degree-12 core and the static factors tie e^s h(z),** within 0.4% (14.035–14.053
  against 14.001).
- **Raw-input L2 leaves e^s h(z) where it was:** 0.07–0.35% behind it at every rate.

## Limits

- One seed per cell; margins under about 0.5% are within seed noise.
- Not every model ran at every rate; blank cells were not run.
- Runs come from both clusters, so from several GPU types.

## Regeneration

From the repository root:

```bash
python3 site/data/learning_rate.py
```
