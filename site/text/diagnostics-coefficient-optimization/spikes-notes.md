At **598**, two coefficient steps drove one head’s output RMS to 0.00011, below the [0.001 RMSNorm floor](diagnostics-gradient-spikes.html#first-token). At **603**, the spike came before any coefficient step, with RMS above the floor (0.0041).

We changed only update 598, computing all four backbone gradients with the coefficient parameters from the start of that batch. Neither continuation reproduced the spike at 603.
