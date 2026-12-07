# Bottom-up attention experiments

This collection asks when the structure of a synthetic next-token task favors a particular attention weighting function. Each comparison has its own directory with findings, run selection, and regeneration code. Recipes, measurements, and execution records live in the [bottom-up study](../../experiments/bottom_up/README.md).

| Question | Finding |
| --- | --- |
| [Do polynomial students fit fixed signed polynomial teachers better?](random_teacher/README.md) | On narrow 2-layer 1-head `d_K=4` fixed-polynomial teachers (`T=0.05`), Taylor-initialized poly beat exp on all 3 seeds for `p(s)=s` (`0.0417` vs `0.5794` KL, 13.9× lower) and `p(s)=1+s-s²` (`0.5747` vs `0.7834`), while matching exp on the paired exponential control (`0.0189` vs `0.0187`). |
| [Can one model switch drawing rules when the query changes?](two_query_games/README.md) | Changing DRAW_A to DRAW_B lowered the second color’s probability by about 24 points with either mechanism. Both reached sustained calibration for all three seeds across the original and matched longer runs. |
| [Do models generalize when bit patterns reward both extremes of agreement?](bit_pattern_games/README.md) | Every run scored worse than uniform color probabilities on unseen pairs for the both-extremes rule. On the monotone control, exponential attention beat the polynomial in all three seeds and removed 82% of the uniform-color error. |
| [Do learned polynomials beat exp and softmax on continuous state tracking and in-context regression?](continuous_icl_lds/README.md) | Across 144 runs (6 tasks × 4 mechanisms × `H ∈ {1, 2, 4}` × 2 seeds), learned degree-4 polynomials beat unnormalized `exp` in 32/36 ID and 30/36 OOD 2×-scale runs and beat `softmax` in 26/36 ID runs; `query` wins every task at `H = 1` and achieves the lowest mean MSE on `icl_mixed` at all head counts while adapting coefficients per prompt subtask. |
