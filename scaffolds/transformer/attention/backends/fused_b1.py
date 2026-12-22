"""Causal B1 attention for 64-channel heads, with a tiled training VJP.

Inputs are [B, T, H, D] and the two query coefficients are in (u**8, u)
order. Both bands use the same score matrix. A row program finds its causal
maximum and then accumulates both reductions over the same key tiles. No
score or weight matrix crosses the kernel boundary.

For each power p, save z_p = r_p * sum_j u_j**p V_j, where r_p is the
inverse regularized L2 norm. Given an output cotangent G, dA_p = G.z_p,
including for a branch whose current coefficient A_p is zero. Before
differentiating the maximum, a positive u_j contributes

    dDelta_j = sum_p p A_p r_p u_j**(p-1) (G.V_j - r_p u_j**p dA_p) / R.

The query pass also computes the maximum's adjoint, shared equally by tied
keys. This one scalar per row lets a subsequent key pass finish dK and dV
without atomics. All inter-tile sums, powers and normalization are FP32.
"""

from functools import partial

import jax
import jax.numpy as jnp
import triton
import triton.language as tl

from scaffolds.transformer.attention.backends import triton_port as port


@triton.jit
def _parts(x):
    # Round each residual, rather than dropping the low bits of the weight.
    high = x.to(tl.bfloat16)
    residual = x - high.to(tl.float32)
    mid = residual.to(tl.bfloat16)
    low = (residual - mid.to(tl.float32)).to(tl.bfloat16)
    return high, mid, low


@triton.jit
def _product(x, y, SPLIT: tl.constexpr, BOTH: tl.constexpr = False):
    # x is FP32. y is BF16 unless BOTH requests two FP32 operands.
    if SPLIT:
        x0, x1, x2 = _parts(x)
        if BOTH:
            y0, y1, y2 = _parts(y)
            # Six leading products, adding the smallest terms first. Terms
            # with limb indices summing to >=3 are at FP32 roundoff scale.
            out = tl.dot(x2, y0)
            out = tl.dot(x1, y1, out)
            out = tl.dot(x0, y2, out)
            out = tl.dot(x1, y0, out)
            out = tl.dot(x0, y1, out)
            return tl.dot(x0, y0, out)
        else:
            out = tl.dot(x2, y)
            out = tl.dot(x1, y, out)
            return tl.dot(x0, y, out)
    else:
        return tl.dot(x, y.to(tl.float32), input_precision="ieee")


@triton.jit
def _scores(q, k):
    return tl.dot(q, tl.trans(k), input_precision="ieee") * 0.125


@triton.jit
def _powers(gap, radius, causal):
    # Accurate division matters at the support boundary, especially for
    # the linear band. Never use masked -inf as a differentiable gap.
    u = tl.where(causal, tl.maximum(1.0 + tl.div_rn(gap, radius), 0.0), 0.0)
    u2 = u * u
    u4 = u2 * u2
    u8 = u4 * u4
    return u, u2, u4, u8


@triton.jit
def _forward(Q, K, V, A, R, O, M, I8, I1, Z8, Z1,
             T: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, SPLIT: tl.constexpr):
    bh = tl.program_id(1)
    h = bh % H
    base = (bh // H) * (T * H) + h
    lane = tl.arange(0, BLOCK)
    i = tl.program_id(0) * BLOCK + lane
    row = base + i * H
    stat = bh * T + i
    d = tl.arange(0, 64)
    index = row[:, None] * 64 + d[None, :]
    q = tl.load(Q + index)
    end = (tl.program_id(0) + 1) * BLOCK
    # Any nonfinite causal score poisons the row. In particular a visible
    # -inf must not be mistaken for a key outside the polynomial's support.
    maximum = tl.full((BLOCK,), -float("inf"), tl.float32)
    for start in range(0, end, BLOCK):
        j = start + lane
        k = tl.load(K + (base + j[:, None] * H) * 64 + d[None, :])
        score = _scores(q, k)
        finite = tl.abs(score) < float("inf")
        valid = tl.where(finite, score, float("inf"))
        visible = tl.where(j[None, :] <= i[:, None], valid, -float("inf"))
        maximum = tl.maximum(maximum, tl.max(visible, axis=1))

    radius = tl.load(R + h)
    norm8 = tl.full((BLOCK,), 0.0, tl.float32)
    norm1 = tl.full((BLOCK,), 0.0, tl.float32)
    out8 = tl.full((BLOCK, 64), 0.0, tl.float32)
    out1 = tl.full((BLOCK, 64), 0.0, tl.float32)
    for start in range(0, end, BLOCK):
        j = start + lane
        key = (base + j[:, None] * H) * 64 + d[None, :]
        k = tl.load(K + key)
        v = tl.load(V + key)
        gap = _scores(q, k) - maximum[:, None]
        u, u2, _, u8 = _powers(gap, radius, j[None, :] <= i[:, None])
        norm8 += tl.sum(u8 * u8, axis=1)
        norm1 += tl.sum(u2, axis=1)
        out8 += _product(u8, v, SPLIT)
        out1 += _product(u, v, SPLIT)

    inv8 = tl.rsqrt(norm8 + 1e-6)
    inv1 = tl.rsqrt(norm1 + 1e-6)
    a8 = tl.load(A + row * 2)
    a1 = tl.load(A + row * 2 + 1)
    z8 = out8 * inv8[:, None]
    z1 = out1 * inv1[:, None]
    out = a8[:, None] * z8 + a1[:, None] * z1
    # Each positive band peaks at u=1. Finite coefficients of opposite signs
    # cannot overflow in their sum; same-sign sums are largest there.
    row_radius = radius + tl.zeros((BLOCK,), tl.float32)
    valid_row = ((maximum < float("inf")) & (row_radius > 0.0) & (row_radius < float("inf"))
                 & (tl.abs(a8 * inv8 + a1 * inv1) < float("inf")))
    tl.store(O + index, tl.where(valid_row[:, None], out, float("nan")))
    tl.store(M + stat, maximum)
    tl.store(I8 + stat, inv8)
    tl.store(I1 + stat, inv1)
    tl.store(Z8 + index, z8)
    tl.store(Z1 + index, z1)


@triton.jit
def _adjoint(q, k, v, do, i, j, maximum, radius, inv8, inv1, a8, a1, da8, da1,
             SPLIT: tl.constexpr):
    score = _scores(q, k)
    causal = j[None, :] <= i[:, None]
    gap = tl.where(causal, score - maximum[:, None], 0.0)
    u, u2, u4, u8 = _powers(gap, radius, causal)
    # When a BF16 cast precedes the output projection, the cotangent
    # already has BF16 values. Keep the dot product accumulation in FP32.
    if do.dtype == tl.bfloat16:
        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
    else:
        dp = _product(do, tl.trans(v), SPLIT)
    b8 = a8 * inv8
    b1 = a1 * inv1
    du8 = b8[:, None] * (dp - u8 * (inv8 * da8)[:, None])
    du1 = b1[:, None] * (dp - u * (inv1 * da1)[:, None])
    dg = tl.where(u > 0.0, (8.0 * u4 * u2 * u * du8 + du1) / radius, 0.0)
    ties = causal & (score == maximum[:, None])
    w = u8 * b8[:, None] + u * b1[:, None]
    return dg, ties, gap, w


@triton.jit
def _backward_query(Q, K, V, A, R, DO, M, I8, I1, Z8, Z1, DQ, DA, DR, CORRECTION,
                    T: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, SPLIT: tl.constexpr):
    bh = tl.program_id(1)
    h = bh % H
    base = (bh // H) * (T * H) + h
    lane = tl.arange(0, BLOCK)
    i = tl.program_id(0) * BLOCK + lane
    row = base + i * H
    stat = bh * T + i
    d = tl.arange(0, 64)
    index = row[:, None] * 64 + d[None, :]
    q = tl.load(Q + index)
    do = tl.load(DO + index)
    da8 = tl.sum(do.to(tl.float32) * tl.load(Z8 + index), axis=1)
    da1 = tl.sum(do.to(tl.float32) * tl.load(Z1 + index), axis=1)
    tl.store(DA + row * 2, da8)
    tl.store(DA + row * 2 + 1, da1)
    maximum = tl.load(M + stat)
    inv8 = tl.load(I8 + stat)
    inv1 = tl.load(I1 + stat)
    a8 = tl.load(A + row * 2)
    a1 = tl.load(A + row * 2 + 1)
    radius = tl.load(R + h)
    grad = tl.full((BLOCK, 64), 0.0, tl.float32)
    max_keys = tl.full((BLOCK, 64), 0.0, tl.float32)
    dr = tl.full((BLOCK,), 0.0, tl.float32)
    dm = tl.full((BLOCK,), 0.0, tl.float32)
    count = tl.full((BLOCK,), 0.0, tl.float32)
    end = (tl.program_id(0) + 1) * BLOCK
    for start in range(0, end, BLOCK):
        j = start + lane
        key = (base + j[:, None] * H) * 64 + d[None, :]
        k = tl.load(K + key)
        v = tl.load(V + key)
        dg, ties, gap, _ = _adjoint(q, k, v, do, i, j, maximum, radius,
                                    inv8, inv1, a8, a1, da8, da1, SPLIT)
        grad += _product(dg, k, SPLIT)
        max_keys += tl.dot(ties.to(k.dtype), k, input_precision="ieee")
        count += tl.sum(ties.to(tl.float32), axis=1)
        dm -= tl.sum(dg, axis=1)
        dr -= tl.sum(dg * gap, axis=1)

    correction = dm / count
    tl.store(CORRECTION + stat, correction)
    tl.store(DR + stat, dr / radius)
    tl.store(DQ + index, (grad + correction[:, None] * max_keys) * 0.125)


@triton.jit
def _backward_key(Q, K, V, A, R, DO, M, I8, I1, DA, CORRECTION, DK, DV,
                  T: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, SPLIT: tl.constexpr):
    bh = tl.program_id(1)
    h = bh % H
    base = (bh // H) * (T * H) + h
    lane = tl.arange(0, BLOCK)
    start = tl.program_id(0) * BLOCK
    j = start + lane
    d = tl.arange(0, 64)
    key = (base + j[:, None] * H) * 64 + d[None, :]
    k = tl.load(K + key)
    v = tl.load(V + key)
    radius = tl.load(R + h)
    dk = tl.full((BLOCK, 64), 0.0, tl.float32)
    dv = tl.full((BLOCK, 64), 0.0, tl.float32)
    for begin in range(start, T, BLOCK):
        i = begin + lane
        row = base + i * H
        stat = bh * T + i
        index = row[:, None] * 64 + d[None, :]
        q = tl.load(Q + index)
        do = tl.load(DO + index)
        maximum = tl.load(M + stat)
        inv8 = tl.load(I8 + stat)
        inv1 = tl.load(I1 + stat)
        a8 = tl.load(A + row * 2)
        a1 = tl.load(A + row * 2 + 1)
        da8 = tl.load(DA + row * 2)
        da1 = tl.load(DA + row * 2 + 1)
        correction = tl.load(CORRECTION + stat)
        dg, ties, _, w = _adjoint(q, k, v, do, i, j, maximum, radius,
                                  inv8, inv1, a8, a1, da8, da1, SPLIT)
        ds = tl.where(ties, dg + correction[:, None], dg)
        dk += _product(tl.trans(ds), q, SPLIT)
        if do.dtype == tl.bfloat16:
            dv += _product(tl.trans(w), do, SPLIT)
        else:
            dv += _product(tl.trans(w), do, SPLIT, True)
    tl.store(DK + key, dk * 0.125)
    tl.store(DV + key, dv)


def _params(shape, split):
    batch, time, heads, _ = shape
    block = 64 if split else 32
    return dict(T=time, H=heads, BLOCK=block, SPLIT=split, grid=(time // block, batch * heads),
                num_warps=4, num_stages=2)


def _run_forward(q, k, v, a, radius, split):
    batch, time, heads, _ = q.shape
    vector = port.empty(q.shape, jnp.float32)
    stat = port.empty((batch, heads, time), jnp.float32)
    return port.launch(_forward, q, k, v, a, radius, outputs=(vector, stat, stat, stat, vector, vector),
                       name="b1_forward", **_params(q.shape, split))


@partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def _attention(q, k, v, a, radius, split, bf16_cotangent):
    return _run_forward(q, k, v, a, radius, split)[0]


def _attention_fwd(q, k, v, a, radius, split, bf16_cotangent):
    output, *saved = _run_forward(q, k, v, a, radius, split)
    return output, (q, k, v, a, radius, *saved)


def _attention_bwd(split, bf16_cotangent, saved, do):
    if bf16_cotangent:
        do = do.astype(jnp.bfloat16)
    q, k, v, a, radius, maximum, inv8, inv1, z8, z1 = saved
    params = _params(q.shape, split)
    common = q, k, v, a, radius, do, maximum, inv8, inv1
    stat = port.empty(maximum.shape, jnp.float32)
    vector = port.empty(q.shape, q.dtype)
    da_shape = port.empty(a.shape, jnp.float32)
    dq, da, dr, correction = port.launch(
        _backward_query, *common, z8, z1, outputs=(vector, da_shape, stat, stat),
        name="b1_backward_query", **params)
    dk, dv = port.launch(
        _backward_key, *common, da, correction, outputs=(vector, vector),
        name="b1_backward_key", **params)
    return dq, dk, dv, da, jnp.sum(dr, axis=(0, 2))


_attention.defvjp(_attention_fwd, _attention_bwd)


def attention(q, k, v, coefficients, radius, *, precision="ieee", bf16_cotangent=False):
    """Full B1, for Q/K/V [B,T,H,64], coefficients [B,T,H,2] and radii [H].

    For BF16 Q/K, the score dot uses those exact operands with FP32
    accumulation. The default uses IEEE FP32 for all other matrix products.
    With precision="split", the other products use BF16 expansions of their
    FP32 operands with FP32 accumulation. This changes rounding and assumes
    values in the normal BF16 range. No weight is rounded to a single BF16.

    The return value is always FP32. Set bf16_cotangent=True only if the
    differentiable consumer casts that value straight to BF16, so its
    cotangent already consists of BF16 values. This avoids expanding dO
    into three parts for the products in the backward pass. The default
    accepts an arbitrary FP32 cotangent.
    """
    if precision not in ("ieee", "split"):
        raise ValueError("Expected B1 precision 'ieee' or 'split'")
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape or q.shape[-1] != 64:
        raise ValueError("Fused B1 requires matching [B,T,H,64] Q, K and V")
    if min(q.shape) < 1 or q.shape[1] % 128:
        raise ValueError("Fused B1 requires positive dimensions and T divisible by 128")
    if q.dtype != k.dtype or q.dtype != v.dtype or q.dtype not in (jnp.bfloat16, jnp.float32):
        raise ValueError("Fused B1 requires a common BF16 or FP32 Q/K/V dtype")
    if precision == "split" and q.dtype != jnp.bfloat16:
        raise ValueError("Split B1 requires BF16 Q, K and V")
    if coefficients.shape != (*q.shape[:3], 2) or coefficients.dtype != jnp.float32:
        raise ValueError("Full B1 requires FP32 coefficients [B,T,H,2]")
    if radius.shape != (q.shape[2],) or radius.dtype != jnp.float32:
        raise ValueError("Full B1 requires an FP32 radius per head")
    if bf16_cotangent and q.dtype != jnp.bfloat16:
        raise ValueError("B1 BF16 cotangent specialization requires BF16 Q, K and V")
    return _attention(q, k, v, coefficients, radius, precision == "split", bf16_cotangent)
