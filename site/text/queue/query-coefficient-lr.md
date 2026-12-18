### Degree-8 query · Coefficient learning rates

Six runs submitted on Kennel, Dec 16. We vary the LR for the amplitudes and offsets $(a,b)$, the projection $W$, or both. The backbone schedule and per-step shrinkage of $W$ stay fixed.

| $(a,b)$ LR | $W$ LR | Run | Best PPL | Final PPL |
| ---: | ---: | --- | ---: | ---: |
| 1× | 1× | `r25fffc16c2f3` | 14.323 | 14.328 |
| 2× | 1× | `r5bc3f0ec26e2` | — | — |
| 0.5× | 1× | `r0b2baa0e3efe` | — | — |
| 1× | 2× | `re5ef443eb902` | — | — |
| 1× | 0.5× | `r9c369e5657d9` | — | — |
| 2× | 2× | `r4efadaa55c05` | — | — |
| 0.5× | 0.5× | `r6191c7e4c03a` | — | — |
