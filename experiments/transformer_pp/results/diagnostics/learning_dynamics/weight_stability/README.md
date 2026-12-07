# Polynomial weight stability

Opened 2026-12-02. How do the weight function and its behavior near zero affect gradient spikes and validation perplexity in Transformer++?

[Summary of the ten runs](summary.csv) · [Run selection and input hashes](selection.yaml) · [Spike and sign-flip replays](../../../../staging/polynomial_gradient_dynamics/README.md)

## What the runs show

- **Square or add.** The four matched query runs start with the same function of the raw score, $T_4(s/2)^2$, where $T_4$ is the degree-four Taylor polynomial for exp. The direct model learns an octic, and the additive model learns two octics that each start with half the initial weight. The single square learns a quartic. The sum of squares learns a quartic and a cubic, with both branches initially active. Across those four runs, the peak global gradient norms before clipping were 6.30, 10.76, 1.89 and 1.39, respectively. One square recovered 0.137 of the 0.143 validation-best PPL improvement from the direct model to the sum of squares. The additive run worsened PPL by 0.056 relative to the direct model.
- **Penalize near-zero signed weights.** A soft margin on every causal pair reduced validation-best PPL by 0.028 for static and 0.056 for query, relative to their respective signed controls. The largest gradient norms fell from 21.98 to 3.75 for static and from 5.53 to 1.24 for query. Validation measures language modeling loss alone.
- **Use an absolute weight at the first token.** Every head uses $|w|v$ at query position zero. Every later query uses signed weights for all visible keys. Relative to the same signed controls, validation-best PPL rose by 0.047 for static and fell by 0.024 for query. This intervention gave no consistent gain across the two models.

The matched query runs share an initial weight function and differ in parameter count. The signed static and query controls for the other two comparisons start at the degree-eight Taylor polynomial. The penalty and first-token absolute runs also used max-abs prescaling for head RMSNorm. The signed controls evaluated the same function with plain arithmetic, so rounding can differ. Each comparison uses a single seed. How much of the square's gain comes from gentler gradients near roots, and how much from keeping all weights nonnegative, remains open.

## Measurements and reproduction

Each row identifies one run. Best PPL and its step come from `best_validation.json`. Terminal PPL and its step come from `completion.json`. Both must agree with the validation measurements. For the gradient comparison, each validation row in `metrics.jsonl` reports the maximum pre-clip norm over its training interval. The extractor checks that these intervals cover every update from 501 through 7,570 exactly once before taking their maximum. Warmup ends at 455. Starting at 501 excludes the interval that straddles that boundary.

The selection pins the recipe, metrics, completion, metadata and validation-best files under each run. Extraction verifies their hashes and requires the execution record to say the run completed. The signed control records are in the primary checkout. The eight intervention runs have full output in their experiment checkouts. Their recipes alone are insufficient for regeneration. A checkout or artifact root containing the pinned files under the same study paths can be supplied in its place.

From the repository root, regenerate with the Transformer scaffold's Python environment:

```sh
scaffolds/transformer/.venv/bin/python -m experiments.transformer_pp.results.diagnostics.learning_dynamics.weight_stability.summarize \
  --source-root worktrees/poly-floor-dynamics \
  --source-root worktrees/poly-weight-margin \
  --source-root worktrees/static-query-first-abs \
  --source-root worktrees/first-abs-query-validation
scaffolds/transformer/.venv/bin/python -m pytest experiments/transformer_pp/results/diagnostics/learning_dynamics/weight_stability/tests -q
```

The checkout containing the analysis is searched first. If it contains all selected runs, omit the additional roots. Use `--output PATH` to reproduce the CSV separately for a byte comparison.
