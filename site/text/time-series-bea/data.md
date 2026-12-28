Each training example had an 80% chance of coming from one of 78 [LOTSA corpora](https://github.com/rafaelhanashiro/functional-memory/tree/main/scaffolds/transformer/data/corpora/lotsa) and a 20% chance of being generated on the fly. The synthetic series combine trends, seasonal patterns, correlated noise and occasional missing observations.

For real series, we sampled daily or finer data 70% of the time, weekly or monthly data 20% and quarterly or yearly data 10%. Within a group, a corpus with $n$ series received weight proportional to $\min(n,500{,}000)^{0.35}$. This limits the influence of the largest corpora.

We excluded the benchmark datasets and known aliases by name. This check cannot rule out every duplicated observation. The mixture reconstructs the earlier experiment, whose exact training draws were unavailable.
