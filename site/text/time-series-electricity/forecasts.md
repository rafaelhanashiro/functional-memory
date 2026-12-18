We replace the history mean $\mu_i\mathbf{1}_H$ with the frozen [ridge forecast](#models) $R_i$. The network learns to predict the remaining error. Write $f_i=f_\theta(z_1,\ldots,z_i)$.

| Forecast | Prediction $\hat y_i$ |
| --- | --- |
| Direct | $\mu_i\mathbf{1}_H+s_i f_i$ |
| Ridge residual | $R_i+s_i f_i$ |

Both use the same [training loss and evaluation](#training). Ridge alone scores **0.11822** test sMSE.
