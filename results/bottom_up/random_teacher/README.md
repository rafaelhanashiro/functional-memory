# Can a static signed polynomial student better fit a fixed polynomial teacher?

Opened 2026-12-02. Each of three random two-layer, one-head narrow-key Transformer++ backbones is paired across two fixed signed polynomial kernels (`p(s) = s` and `p(s) = 1 + s - s^2`) and an exponential control. An independently initialized student from each family learns by next-token prediction on the same sampled corpus for a given teacher. [Study method and launch commands](../../../experiments/bottom_up/README.md#fixed-polynomial-teachers)

## Narrow two-layer fixed-polynomial teachers at temperature 0.05

To isolate kernel shape flexibility without multi-head subtraction or high-degree random-coefficient saddles, we paired two fixed signed polynomials against exponential teachers on the same three two-layer, one-head narrow-key Transformer++ backbones (`hidden_size = 32`, `qk_head_dim = 4`, `value_head_dim = 32`, SwiGLU width 96, vocabulary 64, context 64, ~27.4k parameters, sampling temperature `0.05`). Both polynomial setups assign the same fixed curve to both layers of the teacher (`p(s) = s` or `p(s) = 1 + s - s^2`), while the degree-four polynomial student still learns per-head direct coefficients independently from standard Taylor initialization (`[1, 1, 1/2, 1/6, 1/24]`). All 18 students trained on 16,777,216 sampled next tokens each (`lr = 3e-3` cosine-decayed to `3e-4` over 8,192 updates, `weight_decay = 0.01`).

The static polynomial student beat the exponential student on **all three seeds of both fixed-polynomial setups**, while both architectures matched the shared paired exponential teachers to 99.0% of the uniform KL gap. Columns give mean held-out KL in nats per token across seeds 11, 23, and 37; lower is better.

| Teacher (`L=2, H=1, d=32, d_K=4, V=64, T=0.05`) | Student | 4.19M tokens | 8.39M | 12.58M | 16.78M | Uniform gap closed | Unigram gap closed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed linear `p(s) = s` | Static polynomial | 0.2086 | 0.0882 | 0.0577 | **0.0417** | **97.9%** | **97.3%** |
| Fixed linear `p(s) = s` | Exponential | 0.6873 | 0.6280 | 0.5932 | 0.5794 | 70.8% | 62.3% |
| Fixed concave `p(s) = 1 + s - s^2` | Static polynomial | 0.7169 | 0.6301 | 0.5910 | **0.5747** | **70.1%** | **62.9%** |
| Fixed concave `p(s) = 1 + s - s^2` | Exponential | 0.8889 | 0.8328 | 0.7977 | 0.7834 | 59.2% | 49.5% |
| Paired exponential control | Static polynomial | 0.0677 | 0.0397 | 0.0254 | 0.0189 | 99.0% | 98.7% |
| Paired exponential control | Exponential | 0.0683 | 0.0394 | 0.0252 | 0.0187 | 99.0% | 98.7% |

- **Fixed signed linear `p(s) = s` (49.2% negative weights, teacher perplexity 8.80):** the polynomial student achieved **13.9× lower mean KL** (`0.0417` vs `0.5794`; per-seed KL `0.0270` vs `0.5571`, `0.0258` vs `0.4914`, and `0.0722` vs `0.6899`). Starting from Taylor initialization, every layer of all three polynomial students converged to the exact normalized teacher shape `[0.00, 1.00, 0.00, 0.00, 0.00]`. [Per-seed results](narrow_l2_linear_paired_terminal.csv) · [Per-run curves](narrow_l2_linear_learning_curves.csv) · [Run selection](narrow_l2_linear.yaml)
- **Fixed concave signed `p(s) = 1 + s - s^2` (34.9% negative weights, teacher perplexity 9.36):** the polynomial student won on all three seeds with **0.2088 nats lower mean KL** (`0.5747` vs `0.7834`; per-seed advantages `0.2607`, `0.0893`, and `0.2764` nats). On seeds 11 and 37 both layers flipped their quadratic coefficient negative (`c_2` from `+0.50` to `-0.64..-0.89`) while suppressing `c_3, c_4`; on seed 23 layer 0 flipped negative (`-0.87`) while layer 1 remained positive (`+0.44`), corresponding to that seed's smaller margin. [Per-seed results](narrow_l2_concave_paired_terminal.csv) · [Per-run curves](narrow_l2_concave_learning_curves.csv) · [Run selection](narrow_l2_concave.yaml)
- **Paired exponential control (teacher perplexity 10.28):** both students closed 99.0% of the uniform gap (`0.0189` poly vs `0.0187` exp, with exp ahead by `0.00039` and `0.00003` nats on seeds 11 and 37 and poly ahead by `0.00002` nats on seed 23), and the polynomial students stayed near Taylor initialization.

![Held-out KL for narrow two-layer fixed linear p(s) = s, fixed concave p(s) = 1 + s - s^2, and paired exponential teachers](narrow_l2_fixed_poly_teacher_kl.png)

## Evaluation and regeneration

At steps 0, 128, 512, 1,024, 2,048, 4,096, 6,144, and 8,192, both models see the same teacher-sampled test prefixes. We calculate KL(teacher ‖ student) over the complete 64-token vocabulary at each of 64 positions, averaged across 512 held-out sequences. Lower is better. Each run's `teacher_kl.json` records per-position means, teacher checks, and uniform/unigram baselines.

Regenerate with `python -m results.bottom_up.random_teacher.summarize --narrow-l2-linear`, `--narrow-l2-concave`, and `--narrow-l2-fixed-poly` (add `--pin-kl` after refreshing selections).
