**Transformer++** uses causal attention, RMSNorm and SwiGLU. We train it in JAX with FP32.

**Gated DeltaNet (GDN)** uses short convolutions and a recurrent state. We train the Flash Linear Attention implementation in PyTorch with BF16 autocast.
