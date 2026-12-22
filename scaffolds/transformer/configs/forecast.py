"""Reference configurations for causal continuous forecasting."""
from scaffolds.transformer.configs import ModelConfig


def forecast_model(variant, positions, *, layers=4, width=128, degree=4):
    if variant not in ("softmax", "exp", "static", "query", "b1") or width % 64 or min(layers, width, degree) < 1:
        raise ValueError("Invalid forecasting architecture")
    polynomial = variant in ("static", "query")
    query = variant == "query"
    b1 = variant == "b1"
    return ModelConfig(
        max_seq_len=positions, num_layers=layers, hidden_size=width,
        num_heads=width//64, num_kv_heads=width//64,
        qk_head_dim=64, value_head_dim=64, intermediate_size=3 * width, rms_norm_fp32=True,
        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer",
        qk_norm_initial_scale=None, qk_norm_head_scale=True, initialization="transformer_reference",
        attention_backend="fused" if b1 else "blocked", attention_blocked_implementation="strips",
        attention_b1="full" if b1 else "none", attention_b1_cutoff=6.0 if b1 else None,
        attention_b1_learn_cutoff=b1,
        attention_degree=degree if polynomial else None, attention_normalization=variant == "softmax",
        attention_output_scaling="none" if b1 or variant == "softmax" else "head_rms_norm",
        attention_head_rms_prescale="none" if b1 or variant == "softmax" else "max_abs",
        attention_exp_shift="row_max" if variant == "exp" else "none",
        attention_coefficients="learned" if polynomial else "fixed",
        attention_coefficient_sharing="per_head" if polynomial else "global",
        attention_coefficient_scale="factorial" if polynomial else "none",
        attention_coefficient_conditioning="query" if query else "static",
        attention_coefficient_activation="tanh" if query else "identity",
        attention_coefficient_kernel_weight_decay=query,
        attention_coefficient_amplitude_scale="factorial" if query else "none",
        attention_coefficient_amplitude_initial=0.0 if query else 1.0,
        attention_coefficient_projection_initial_std=width ** -0.5 if query else 0.0,
    )
