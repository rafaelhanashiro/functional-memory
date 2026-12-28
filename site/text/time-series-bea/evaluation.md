[GIFT-Eval](https://github.com/rafaelhanashiro/functional-memory/tree/main/scaffolds/transformer/data/corpora/gift_eval) covers seven domains. Each configuration specifies a dataset, sampling frequency and forecast length. There are 55 short, 21 medium and 21 long configurations, for a total of 371,330 forecasts per model.

We used the weights after 50,000 updates, with no model selection on GIFT-Eval. At each forecast origin the model sees up to 16,384 past values. If the forecast extends beyond 128 steps, we append the point predictions to the history and forecast the next block.
