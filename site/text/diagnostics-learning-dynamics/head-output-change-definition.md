For each head and token, we measure the L2 distance between the post-RMSNorm outputs with and without negative weights. We divide by the original output’s L2 norm, then average.

$$
\frac{\lVert y_{\text{all}}-y_{\text{positive only}}\rVert_2}{\lVert y_{\text{all}}\rVert_2}
$$
