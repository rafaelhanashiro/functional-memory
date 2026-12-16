At both spikes, the coefficients alone helped slightly. The backbone update raised PPL in both cases. Blocking one head’s gradient reversed both increases.

At **598**, the first two coefficient updates pushed one head’s output RMS to 0.00011, below the [RMSNorm floor](diagnostics-gradient-spikes.html#first-token) on the third group. At **603**, the spike occurred on the first group, before any coefficient update that step. The head’s output RMS was 0.0041, above the 0.001 floor.
