# Bottom-up attention experiments

This collection asks when the structure of a synthetic next-token task favors a particular attention weighting function. Each comparison has its own directory with findings, run selection, and regeneration code. Recipes, measurements, and execution records live in the [bottom-up study](../../experiments/bottom_up/README.md).

| Question | Finding |
| --- | --- |
| [Do polynomial students fit random signed polynomial teachers better?](random_teacher/README.md) | On wide multi-head random-coefficient teachers (`T=0.1`), poly and exp tied closely (41.2% vs 41.1% on L3/d4; 23.1% vs 23.4% on L2/d8). On narrow 2-layer 1-head `d_K=4` fixed-polynomial teachers (`T=0.05`), Taylor-initialized poly beat exp on all 3 seeds for `p(s)=s` (`0.0417` vs `0.5794` KL, 13.9× lower) and `p(s)=1+s-s²` (`0.5747` vs `0.7834`), while matching exp on the paired exponential control (`0.0189` vs `0.0187`). |
| [Can one model switch drawing rules when the query changes?](two_query_games/README.md) | Changing DRAW_A to DRAW_B lowered the second color’s probability by about 24 points with either mechanism. Both reached sustained calibration for all three seeds across the original and matched longer runs. |
| [Do models generalize when bit patterns reward both extremes of agreement?](bit_pattern_games/README.md) | Every run scored worse than uniform color probabilities on unseen pairs for the both-extremes rule. On the monotone control, exponential attention beat the polynomial in all three seeds and removed 82% of the uniform-color error. |
