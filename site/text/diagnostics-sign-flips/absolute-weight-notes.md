> [!tip] Smaller peak gradients, mixed PPL results
> Using $\lvert w\rvert$ at the first token reduced the peak pre-clip gradient norm from 21.98 to 2.56 for static and from 5.53 to 1.78 for query over updates 501–7,570. On this seed, validation PPL rose slightly for static and fell slightly for query.

Squaring $w$ prevents sign flips everywhere and also damps coefficient gradients near a root. Either change could contribute to its PPL gain. [Square-and-add comparison](diagnostics-gradient-spikes.html#squaring) · [First-token experiment details](https://github.com/rafaelhanashiro/functional-memory/tree/main/experiments/transformer_pp/results/diagnostics/learning_dynamics/weight_stability)
