All six models use a causal Transformer++ with 20 layers, width 640, 10 heads of dimension 64, RoPE and a SwiGLU feedforward width of 1,920.

Each example contains up to 16,384 observations from one series, divided into 2,048 patches of eight values. The input projection receives the normalized values and indicators for missing and observed values. We pad short histories on the left and mask patches with no observations as attention keys.

The model normalizes a patch using the mean and standard deviation of the observed history through that patch. At every patch with at least two observations in its history, the model predicts the next 128 values. Each future step gets a point forecast and nine quantiles from 0.1 to 0.9.
