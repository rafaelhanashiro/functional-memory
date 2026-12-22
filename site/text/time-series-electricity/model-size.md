On the **three shared seeds** (11, 23 and 37), TPA (8, 1) has the lowest mean at 0.87M and SoS 4 at 6.9M and 23M. At 6.9M, SoS 4 edges out Exp by just 0.000016. Exp takes the lead when we include all five seeds at that size.

We use **2, 4 and 6 heads** as width increases, keeping $d_K=d_V=64$ in Transformer++. The [training objective](#training) supervises every patch. We select each checkpoint by validation sMSE and test on the same 40 unseen customers. Lower sMSE is better.
