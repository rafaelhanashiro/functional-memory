**TPA (8, 1)** has the lowest mean error at 0.87M, **Exp** at 6.9M and **SoS 4** at 23M. The best polynomial model and the best baseline are within 0.4% of each other at every size. The paired intervals below include zero in all three cases.

We use 2, 4 and 6 heads as the models grow, keeping $d_K=d_V=64$ in Transformer++. All nine models share the same seeds within each size. We select checkpoints by validation sMSE and evaluate on the same 40 unseen customers. Lower sMSE is better.
