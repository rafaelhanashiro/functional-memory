Truncated Power Attention (TPA) with powers 8 and 1 has the lowest mean at 0.87M. SoS 4 has the lowest mean at 6.9M and 23M. At 6.9M, the gap between SoS 4 and Exp is only 0.000016. These rankings alone cannot establish a reliable advantage.

We use **2, 4 and 6 heads** as width increases, keeping $d_K=d_V=64$ in Transformer++. The [training objective](#training) supervises every patch. We select each checkpoint by validation sMSE and test on the same 40 unseen customers. Lower sMSE is better.
