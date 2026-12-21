# Exploratory results

Experiments whose place in the canonical results is not yet decided. Each topic is
either promoted into its own canonical result collection or deleted with its runs; see
[AGENTS.md](../../AGENTS.md).

| Topic | Question | Opened |
| --- | --- | --- |
| [electricity_sos](electricity_sos/README.md) | Does an exponential weight times a query-dependent sum of squares on softplus scores improve direct or ridge-residual forecasts? | 2026-12-20 |
| [electricity_degree_eight](electricity_degree_eight/README.md) | Does degree eight improve direct or ridge-residual forecasts across sizes, forecast days and the earlier Electricity ablations? | 2026-12-17 |
| [electricity_linear](electricity_linear/README.md) | How do simple polynomial scores and native FLA Gated DeltaNet compare with exponential and degree-four attention at three scales? | 2026-12-17 |
| [electricity_horizon](electricity_horizon/README.md) | Can polynomial coefficients use the forecast day more effectively than exponential temperature? | 2026-12-14 |
| [electricity](electricity/README.md) | Does predicting after every patch help polynomial attention forecast unseen electricity customers? | 2026-12-14 |
| [etth1](../../experiments/etth1/results/README.md) | Does polynomial attention improve direct oil-temperature forecasts over softmax, unnormalized exponential attention and linear regression? | 2026-12-13 |
| [coefficient_oracle](coefficient_oracle/README.md) | How much can free per-query polynomial coefficients improve a fixed pretrained model on one sequence or a full batch? | 2026-10-23 |
| [path_position_encoding](path_position_encoding/README.md) | Does replacing RoPE with PaTH improve softmax and query-conditioned tanh polynomial attention? | 2026-10-19 |
| [sparse_polynomial_heads](sparse_polynomial_heads/README.md) | Can fixed or query-dependent sparse polynomial features reproduce frozen pretrained softmax heads at a small active-feature budget? | 2026-10-15 |
