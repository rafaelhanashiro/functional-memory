"""Negative-weight mass and value removal on native activations of the static-polynomial fork."""

from __future__ import annotations

import math

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from scaffolds.transformer.attention.backends.mosaic.common import polynomial
from scaffolds.transformer.attention.output_scaling import scale_attention_output


def _ratio(numerator, denominator):
    # A sum of defined per-row ratios keeps its own count of eligible rows.
    return jnp.where(denominator > 0, numerator / jnp.where(denominator > 0, denominator, 1), 0)


def signed_value_measures(q, k, v, coefficients, output_norm_scale, *, native_output=None,
                          eps=1e-6, head_rms_prescale="none", weight_precision="bf16",
                          query_block_size=128):
    """Return additive [batch, heads] statistics over all causal queries of each sequence.

    q/k are the actual score operands after projection, QK scaling and RoPE. The per-head
    coefficients have already received the model's factorial scaling. This diagnostic is
    for Mosaic's unnormalized static polynomial, with BF16 operands and weights, FP32
    accumulation, BF16 output, and the checkpoint's gained head RMSNorm. The masked
    intervention removes only weights < 0; the remaining weights keep their magnitudes.
    If provided, native_output is the unchanged kernel's output before head RMSNorm.
    """
    if q.shape != k.shape or v.shape[:3] != q.shape[:3] or q.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected aligned self-attention operands [batch, time, heads, channels]")
    if not (q.dtype == k.dtype == v.dtype == jnp.bfloat16) or weight_precision != "bf16":
        raise ValueError("These static Mosaic checkpoints use BF16 Q/K/V and BF16 weight products")
    if native_output is not None and (native_output.shape != v.shape or native_output.dtype != v.dtype):
        raise ValueError("Native pre-RMS output must match the shape and dtype of v")
    batch, time, heads, channels = q.shape
    if query_block_size < 1 or time < 1:
        raise ValueError("Sequence length and query block size must be positive")
    coeff = jnp.asarray(coefficients, dtype=jnp.float32)
    if coeff.ndim not in (1, 2) or (coeff.ndim == 2 and coeff.shape[0] not in (1, heads)):
        raise ValueError("Expected static coefficients of shape [heads, degree+1] or [degree+1]")
    coeff = jnp.broadcast_to(coeff, (heads, coeff.shape[-1]))
    block = min(query_block_size, time)
    padded = math.ceil(time / block) * block
    offsets = jnp.arange(0, padded, block)
    pad = ((0, 0), (0, padded - time), (0, 0), (0, 0))
    padded_q = jnp.pad(q, pad)
    if native_output is not None:
        padded_native = jnp.pad(native_output, pad)
    orders = [c[None, None, :, None] for c in coeff.T]
    key_positions = jnp.arange(time)
    normalization = dict(output_norm_scale=output_norm_scale, eps=eps, head_rms_prescale=head_rms_prescale)

    def measure_block(start):
        queries = lax.dynamic_slice_in_dim(padded_q, start, block, axis=1)
        positions = start + jnp.arange(block)
        valid = (positions < time)[None, :, None]
        causal = (key_positions[None, :] <= positions[:, None])[None, :, None, :] & valid[..., None]
        scores = jnp.einsum("bqhd,bkhd->bqhk", queries, k, preferred_element_type=jnp.float32)
        scores = scores * (1 / math.sqrt(channels))
        # Mosaic applies Horner in FP32 and rounds each scalar to BF16 before multiplying v.
        weights = jnp.where(causal, polynomial(jnp.where(causal, scores, 0), orders), 0).astype(v.dtype)
        negative = jnp.minimum(weights, 0)
        positive = jnp.maximum(weights, 0)
        neg_out = jnp.einsum("bqhk,bkhd->bqhd", negative, v, preferred_element_type=jnp.float32)
        pos_out = jnp.einsum("bqhk,bkhd->bqhd", positive, v, preferred_element_type=jnp.float32)
        full = pos_out + neg_out
        full_bf16 = full.astype(v.dtype)
        def post(raw):
            return scale_attention_output(raw, "head_rms_norm", **normalization).astype(jnp.float32)

        z = post(full_bf16)
        zp = post(pos_out.astype(v.dtype))
        z_norm = jnp.linalg.norm(z, axis=-1)
        zp_norm = jnp.linalg.norm(zp, axis=-1)
        full_norm = jnp.linalg.norm(full, axis=-1)
        negative_norm = jnp.linalg.norm(neg_out, axis=-1)
        post_difference = jnp.linalg.norm(z - zp, axis=-1)
        post_change = _ratio(post_difference, z_norm)
        direction_defined = (z_norm > 0) & (zp_norm > 0)
        cosine = jnp.clip(_ratio(jnp.sum(z * zp, axis=-1), z_norm * zp_norm), -1, 1)
        mass = -negative.astype(jnp.float32).sum(axis=-1)
        absolute = jnp.abs(weights.astype(jnp.float32)).sum(axis=-1)
        count = jnp.broadcast_to(valid, full_norm.shape)
        visible = jnp.broadcast_to(positions[None, :, None] + 1, full_norm.shape)
        row_stats = {
            "row_count": count.astype(jnp.int32),
            "causal_entry_count": visible,
            "negative_entry_count": (weights < 0).sum(axis=-1),
            "negative_mass": mass,
            "absolute_mass": absolute,
            "mass_row_count": absolute > 0,
            "negative_mass_fraction_sum": _ratio(mass, absolute),
            "negative_sq": negative_norm ** 2,
            "full_sq": full_norm ** 2,
            "full_nonzero_count": full_norm > 0,
            "negative_norm_ratio_sum": _ratio(negative_norm, full_norm),
            "post_nonzero_count": z_norm > 0,
            "post_relative_change_sum": post_change,
            "post_difference_sq": post_difference ** 2,
            "post_full_sq": z_norm ** 2,
            "post_change_over_10pct_count": post_change > 0.1,
            "cosine_row_count": direction_defined,
            "post_cosine_sum": cosine,
        }
        if native_output is not None:
            native = lax.dynamic_slice_in_dim(padded_native, start, block, axis=1).astype(jnp.float32)
            row_stats["native_sq"] = jnp.sum(native ** 2, axis=-1)
            row_stats["reconstruction_error_sq"] = jnp.sum((full_bf16.astype(jnp.float32) - native) ** 2, axis=-1)
            # Measure reconstruction error through the identical learned gain and RMSNorm too:
            # this row-weighted statistic is directly comparable to the sign-removal readout.
            native_z = post(native.astype(v.dtype))
            native_z_norm = jnp.linalg.norm(native_z, axis=-1)
            row_stats["native_post_nonzero_count"] = native_z_norm > 0
            row_stats["post_reconstruction_relative_sum"] = _ratio(jnp.linalg.norm(z - native_z, axis=-1),
                                                                   native_z_norm)
        return {key: jnp.where(valid, value, 0).sum(axis=1) for key, value in row_stats.items()}

    blocks = lax.map(measure_block, offsets)
    return {key: value.sum(axis=0) for key, value in blocks.items()}


def summarize_signed_values(stats):
    """Pool additive arrays across requested sequences/layers/heads using FP64 on the host.

    Undefined ratios are returned as None; their eligible-row counts are exposed. RMS
    negative/full compares absolute vector energies. Row-relative measures weight each
    eligible token/head equally. The cosine excludes rows where either output is zero.
    """
    totals = {k: np.asarray(v).sum(dtype=np.float64) for k, v in stats.items()}
    if not all(np.isfinite(v) for v in totals.values()):
        raise ValueError("Nonfinite sign-decomposition measurement")
    def ratio(num, den):
        return float(totals[num] / totals[den]) if totals[den] > 0 else None
    def rms(num, den):
        squared = ratio(num, den)
        return math.sqrt(squared) if squared is not None else None

    summary = {key: int(totals[key]) for key in totals if key.endswith("_count")}
    summary.update(
        negative_entry_fraction=ratio("negative_entry_count", "causal_entry_count"),
        negative_mass_fraction=ratio("negative_mass", "absolute_mass"),
        mean_row_negative_mass_fraction=ratio("negative_mass_fraction_sum", "mass_row_count"),
        negative_to_native_rms=rms("negative_sq", "full_sq"),
        mean_negative_to_native_norm=ratio("negative_norm_ratio_sum", "full_nonzero_count"),
        mean_post_rms_relative_change=ratio("post_relative_change_sum", "post_nonzero_count"),
        post_rms_relative_rms=rms("post_difference_sq", "post_full_sq"),
        post_rms_change_over_10pct_fraction=ratio("post_change_over_10pct_count", "post_nonzero_count"),
        mean_post_rms_cosine=ratio("post_cosine_sum", "cosine_row_count"),
    )
    if "native_sq" in totals:
        summary["reconstruction_relative_rms"] = rms("reconstruction_error_sq", "native_sq")
        summary["mean_post_rms_reconstruction_relative_change"] = ratio("post_reconstruction_relative_sum",
                                                                        "native_post_nonzero_count")
    return summary
