> [!note] Calibration-mean intervention
> - Compute each head's average coefficients over a calibration set (64 validation sequences).
> - Fix every head's polynomial, in all layers at once, to these coefficients.
> - Evaluate the original and modified checkpoints on the same 4,800 other validation sequences.

For the learned static model, replace every head's polynomial with the degree-eight Taylor polynomial of the exponential and evaluate on those same sequences. The calibration mean preserves each head's learned average polynomial. The Taylor reset gives every head the same polynomial.
