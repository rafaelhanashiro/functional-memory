# Bottom-up attention experiments

This collection asks when the structure of a synthetic next-token task favors a particular attention weighting function. Each comparison has its own directory with findings, run selection, and regeneration code. Recipes, measurements, and execution records live in the [bottom-up study](../../experiments/bottom_up/README.md).

| Question | Finding |
| --- | --- |
| [Does reversing a token pair reverse attention scores during retrieval?](pair_lookup/README.md) | All four models chose the same answer token on every held-out lookup. Some within-pair scores flipped, but retrieval stayed at chance in this pilot. |
