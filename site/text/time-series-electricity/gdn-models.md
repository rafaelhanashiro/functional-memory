We compare 10 models at three sizes, three head counts and five seeds (450 runs). All use the same training windows, 10,000 updates and 40 unseen test customers. None use the forecast day.

GDN uses PyTorch with BF16 autocast. Transformer++ uses JAX with FP32. SoS changes the score input and adds an exp factor as well as enforcing nonnegative weights.
