# Bottom-up attention experiments

This collection asks when the structure of a synthetic next-token task favors a particular attention weighting function. Each comparison has its own directory with findings, run selection, and regeneration code. Recipes, measurements, and execution records live in the [bottom-up study](../../experiments/bottom_up/README.md).

| Question | Finding |
| --- | --- |
| [Does reversing a token pair reverse attention scores during retrieval?](pair_lookup/README.md) | All four models chose the same answer token on every held-out lookup. Some within-pair scores flipped, but retrieval stayed at chance in this pilot. |
| [Does a second matching tag change the answer probability?](tag_evidence/README.md) | Exp and static polynomial attention both gave a second match more weight under the independent rule. Exp had lower overall answer KL on both rules. The polynomial fit the redundant two-tag query more closely. |
| [Can a single head learn the weighting rule when its scores are given?](fixed_scores/README.md) | On fixed scores 0, 1 and 2, the polynomial learned weights 1, 9, 9 across three seeds. Exp reached its best possible approximation of 1, 1.97, 3.89. Both heads learned 1, 3, 9. |
| [Do polynomial students fit random signed polynomial teachers better?](random_teacher/README.md) | At temperature 0.1, the polynomial and exponential students closed 41.2% and 41.1% of the uniform KL gap on three-layer degree-four teachers. On two-layer degree-eight teachers they closed 23.1% and 23.4%, with exp slightly ahead on all three seeds. |
| [Can one learned Transformer++ head and layer fit both drawing rules?](one_head_games/README.md) | Exp and static polynomial attention each reached the probability target for both rules in all three seeds, including the two longer seed-1 fits. The final color probabilities differed sharply from the head's attention weights. |
| [Can one model switch drawing rules when the query changes?](two_query_games/README.md) | Changing DRAW_A to DRAW_B lowered the second color’s probability by about 24 points with either mechanism. Both reached sustained calibration for all three seeds across the original and matched longer runs. |
| [Do models generalize when bit patterns reward both extremes of agreement?](bit_pattern_games/README.md) | Every run scored worse than uniform color probabilities on unseen pairs for the both-extremes rule. On the monotone control, exponential attention beat the polynomial in all three seeds and removed 82% of the uniform-color error. |
