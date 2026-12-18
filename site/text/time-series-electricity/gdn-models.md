We paired **225 runs** (Linear, Static 1, Poly 1, Poly 2 and GDN) with **90 controls** (exp and Poly 4) from [Horizon](#horizon). None use the forecast day. All share the same training windows, 10,000 updates and 40 unseen test customers.

This compares complete [models](#models). GDN uses PyTorch with BF16 autocast. The Transformers use JAX with FP32.
