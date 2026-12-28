"""Masked causal BEA on 64-channel heads, with a tiled training VJP.

The forward finds the row maximum, then accumulates both unnormalized band
outputs and the sums S=sum(phi), U=sum(phi**2). A pointwise JAX epilogue
finishes normalization and mixing. No quadratic arrays cross a tile boundary.

For a band with Z = S**(1-alpha) U**(alpha/2), output a * y/Z and incoming
gradient g, the adjoint with respect to phi_j is

    (a/Z) * g.v_j - a * (g.y/Z) * ((1-alpha)/S + alpha * phi_j/U).

Compute the three coefficients of this affine expression once per row. Two
tiled passes compute dQ and then dK,dV. The first also records the derivative
through the maximum, divided evenly among ties, for the second pass.
"""
from functools import partial

import jax
import jax.numpy as jnp
import triton
import triton.language as tl

from scaffolds.transformer.attention.backends import triton_port as port
from scaffolds.transformer.attention.backends.fused_b1 import _dot_transposed, _product as _split_product


@triton.jit
def _product(x, y, TERMS: tl.constexpr):
    # For BF16 training use one, two or all three terms of the FP32 operand.
    if TERMS == 1:
        return tl.dot(x.to(tl.bfloat16), y)
    elif TERMS == 2:
        high = x.to(tl.bfloat16)
        low = (x - high.to(tl.float32)).to(tl.bfloat16)
        return tl.dot(high, y, tl.dot(low, y))
    else:
        return _split_product(x, y, TERMS == 3)


@triton.jit
def _features(score, maximum, visible, COMPACT: tl.constexpr, TWO: tl.constexpr):
    gap = tl.where(visible, score - maximum[:, None], -float("inf"))
    if COMPACT:
        u = tl.maximum(1.0 + gap, 0.)
        u2 = u * u
        u4 = u2 * u2
        sharp = u4 * u4
    else:
        u = tl.exp(gap)
        sharp = tl.exp(8.0 * gap) if TWO else tl.full(u.shape, 0., tl.float32)
    return sharp, u


@triton.jit
def _forward(Q, K, V, VALID, MAXIMUM, S8, U8, S1, U1, Y8, Y1,
             T: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, COMPACT: tl.constexpr,
             TWO: tl.constexpr, TERMS: tl.constexpr):
    bh = tl.program_id(1)
    base = (bh // H) * T * H + bh % H
    mask_base = (bh // H) * T
    lane = tl.arange(0, BLOCK)
    i = tl.program_id(0) * BLOCK + lane
    d = tl.arange(0, 64)
    index = (base + i * H)[:, None] * 64 + d[None, :]
    q = tl.load(Q + index)
    end = (tl.program_id(0) + 1) * BLOCK
    maximum = tl.full((BLOCK,), -float("inf"), tl.float32)
    for start in range(0, end, BLOCK):
        j = start + lane
        key = (base + j * H)[:, None] * 64 + d[None, :]
        valid = tl.load(VALID + mask_base + j) != 0
        k = tl.load(K + key, valid[:, None], 0.)
        score = _dot_transposed(q, k) * 0.125
        visible = (j[None, :] <= i[:, None]) & valid[None, :]
        checked = tl.where(tl.abs(score) < float("inf"), score, float("inf"))
        maximum = tl.maximum(maximum, tl.max(tl.where(visible, checked, -float("inf")), axis=1))

    # A nonfinite visible score must produce a numerical failure. An empty
    # prefix contributes zero, including to every adjoint.
    maximum = tl.where(maximum == -float("inf"), 0., maximum)
    s8 = tl.full((BLOCK,), 0., tl.float32)
    u8 = tl.full((BLOCK,), 0., tl.float32)
    s1 = tl.full((BLOCK,), 0., tl.float32)
    u1 = tl.full((BLOCK,), 0., tl.float32)
    y8 = tl.full((BLOCK, 64), 0., tl.float32)
    y1 = tl.full((BLOCK, 64), 0., tl.float32)
    for start in range(0, end, BLOCK):
        j = start + lane
        key = (base + j * H)[:, None] * 64 + d[None, :]
        valid = tl.load(VALID + mask_base + j) != 0
        k = tl.load(K + key, valid[:, None], 0.)
        v = tl.load(V + key, valid[:, None], 0.)
        visible = (j[None, :] <= i[:, None]) & valid[None, :]
        score = _dot_transposed(q, k) * 0.125
        a, b = _features(score, maximum, visible, COMPACT, TWO)
        if TWO:
            s8 += tl.sum(a, axis=1)
            u8 += tl.sum(a * a, axis=1)
            y8 += _product(a, v, TERMS)
        s1 += tl.sum(b, axis=1)
        u1 += tl.sum(b * b, axis=1)
        y1 += _product(b, v, TERMS)

    stat = base + i * H
    tl.store(MAXIMUM + stat, maximum)
    tl.store(S8 + stat, s8)
    tl.store(U8 + stat, u8)
    tl.store(S1 + stat, s1)
    tl.store(U1 + stat, u1)
    if TWO:
        tl.store(Y8 + index, y8)
    else:
        tl.store(Y8 + stat, s8)
    tl.store(Y1 + index, y1)


@triton.jit
def _backward(Q, K, V, VALID, G, M, B8, C8, D8, B1, C1, D1, CORRECTION, DX, DY,
              T: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr, COMPACT: tl.constexpr,
              TWO: tl.constexpr, TERMS: tl.constexpr, QUERY: tl.constexpr):
    bh = tl.program_id(1)
    base = (bh // H) * T * H + bh % H
    mask_base = (bh // H) * T
    lane = tl.arange(0, BLOCK)
    d = tl.arange(0, 64)
    tile = tl.program_id(0) * BLOCK
    begin = 0 if QUERY else tile
    end = tile + BLOCK if QUERY else T
    dx = tl.full((BLOCK, 64), 0., tl.float32)
    dy = tl.full((BLOCK, 64), 0., tl.float32)
    adj_max = tl.full((BLOCK,), 0., tl.float32)
    count = tl.full((BLOCK,), 0., tl.float32)
    for other in range(begin, end, BLOCK):
        i = (tile if QUERY else other) + lane
        j = (other if QUERY else tile) + lane
        row = base + i * H
        query = row[:, None] * 64 + d[None, :]
        key = (base + j * H)[:, None] * 64 + d[None, :]
        valid = tl.load(VALID + mask_base + j) != 0
        q = tl.load(Q + query)
        g = tl.load(G + query)
        k = tl.load(K + key, valid[:, None], 0.)
        v = tl.load(V + key, valid[:, None], 0.)
        visible = (j[None, :] <= i[:, None]) & valid[None, :]
        maximum = tl.load(M + row)
        score = _dot_transposed(q, k) * 0.125
        a, b = _features(score, maximum, visible, COMPACT, TWO)
        dp = _dot_transposed(g, v)
        b1 = tl.load(B1 + row)[:, None]
        db = b1 * dp + tl.load(C1 + row)[:, None] + tl.load(D1 + row)[:, None] * b
        weight = b1 * b
        if TWO:
            b8 = tl.load(B8 + row)[:, None]
            da = b8 * dp + tl.load(C8 + row)[:, None] + tl.load(D8 + row)[:, None] * a
            weight += b8 * a
            if COMPACT:
                b2 = b * b
                b4 = b2 * b2
                ds = tl.where(b > 0., db + 8. * (b4 * b2 * b) * da, 0.)
            else:
                ds = b * db + 8. * a * da
        else:
            ds = b * db
        ties = visible & (score == maximum[:, None])
        if QUERY:
            dx += _product(ds, k, TERMS)
            if COMPACT:
                dy += tl.dot(ties.to(k.dtype), k, input_precision="ieee")
                adj_max -= tl.sum(ds, axis=1)
                count += tl.sum(ties.to(tl.float32), axis=1)
        else:
            if COMPACT:
                ds = tl.where(ties, ds + tl.load(CORRECTION + row)[:, None], ds)
            dx += _product(tl.trans(ds), q, TERMS)
            dy += _product(tl.trans(weight), g, TERMS)
    dest = base + (tile + lane) * H
    index = dest[:, None] * 64 + d[None, :]
    if QUERY:
        corr = adj_max / tl.maximum(1., count)
        tl.store(DY + dest, corr)
        if COMPACT:
            dx += corr[:, None] * dy
    else:
        tl.store(DY + index, dy)
    tl.store(DX + index, dx * 0.125)


def _params(q, mode, precision, *, backward=False):
    batch, time, heads, _ = q.shape
    two = mode not in ("softmax", "exp_hrms")
    if precision not in ("split", "mixed"):
        raise ValueError(f"Unknown BEA product precision {precision}")
    if q.dtype != jnp.bfloat16:
        if precision != "split":
            raise ValueError("Mixed BEA products require BF16 tensors")
        terms = 0
    elif precision == "split":
        terms = 3
    else:
        # The FP32 coefficient and normalization gradients reuse the two
        # band outputs. Keep an extra BF16 residual in those products only.
        terms = 2 if two and not backward else 1
    return dict(T=time, H=heads, BLOCK=64, COMPACT=mode.startswith("tpa_"),
                TWO=two, TERMS=terms,
                grid=(time // 64, batch * heads), num_warps=4, num_stages=2)


def _band(mode, theta, index, s, u):
    s, u = jnp.where(s == 0., 1., s), jnp.where(u == 0., 1., u)
    if mode.endswith("_geom"):
        alpha = jax.nn.sigmoid(4. * theta[:, index])
        inv = 1. / (s ** (1. - alpha) * jnp.sqrt(u) ** alpha)
    elif mode.endswith("_l2"):
        inv, alpha = jax.lax.rsqrt(u), 1.
    elif mode == "exp_hrms":
        return jnp.ones_like(s), jnp.zeros_like(s), jnp.zeros_like(s)
    else:
        inv, alpha = 1. / s, 0.
    return inv, (1. - alpha) / s, alpha / u


def _forward_impl(q, k, v, valid, mode, coefficients, theta, precision):
    params = _params(q, mode, precision)
    vector = port.empty(q.shape, jnp.float32)
    stat = port.empty(q.shape[:-1], jnp.float32)
    maximum, s8, u8, s1, u1, y8, y1 = port.launch(
        _forward, q, k, v, valid, outputs=(stat,) * 5 + (vector if params["TWO"] else stat, vector),
        name="bea_forward", **params)
    inv1 = _band(mode, theta, 1, s1, u1)[0]
    z1 = y1 * inv1[..., None]
    if params["TWO"]:
        z8 = y8 * _band(mode, theta, 0, s8, u8)[0][..., None]
        out = z8 * coefficients[..., :1] + z1 * coefficients[..., 1:]
    else:
        z8 = None
        out = z1
    out = jnp.where(jnp.isfinite(maximum)[..., None], out, jnp.nan)
    return out.astype(v.dtype), (q, k, v, valid, coefficients, theta, maximum, s8, u8, s1, u1, z8, z1)


@partial(jax.custom_vjp, nondiff_argnums=(4, 7))
def _attend(q, k, v, valid, mode, coefficients, theta, precision):
    return _forward_impl(q, k, v, valid, mode, coefficients, theta, precision)[0]


def _backward_impl(mode, precision, saved, g):
    q, k, v, valid, coefficients, theta, maximum, s8, u8, s1, u1, z8, z1 = saved
    params = _params(q, mode, precision, backward=True)
    dtheta = da = None

    def terms(index, s, u, z):
        inv, l1, l2 = _band(mode, theta, index, s, u)
        a = coefficients[..., index] if params["TWO"] else 1.
        dz = jnp.sum(g.astype(jnp.float32) * z, axis=-1)
        return dz, (a * inv, -a * dz * l1, -a * dz * l2)

    da1, broad = terms(1, s1, u1, z1)
    sharp = broad  # unused in a single-band kernel
    if params["TWO"]:
        da8, sharp = terms(0, s8, u8, z8)
        da = jnp.stack((da8, da1), axis=-1)
        if mode.endswith("_geom"):
            s = jnp.maximum(1., jnp.stack((s8, s1), axis=-1))
            u = jnp.maximum(1., jnp.stack((u8, u1), axis=-1))
            alpha = jax.nn.sigmoid(4. * theta)
            dtheta = (4. * alpha * (1. - alpha)
                      * jnp.sum(da * coefficients * (jnp.log(s) - 0.5 * jnp.log(u)), axis=(0, 1)))

    common = (q, k, v, valid, g, maximum, *sharp, *broad)
    stat = port.empty(maximum.shape, jnp.float32)
    vector = port.empty(q.shape, q.dtype)
    dq, correction = port.launch(_backward, *common, maximum, outputs=(vector, stat),
                                 QUERY=True, name="bea_backward_query", **params)
    dk, dv = port.launch(_backward, *common, correction, outputs=(vector, vector),
                         QUERY=False, name="bea_backward_key", **params)
    return dq, dk, dv, None, da, dtheta


_attend.defvjp(_forward_impl, _backward_impl)


def attention(q, k, v, valid, mode, coefficients, theta, precision="split"):
    """Inputs have matching shapes and types. FP32 is used for interpreter tests."""
    if (q.shape[-1] != 64 or q.shape[1] % 64 or q.dtype != k.dtype or q.dtype != v.dtype
            or q.dtype not in (jnp.bfloat16, jnp.float32)):
        raise ValueError("Fused BEA needs 64-channel BF16 or FP32 heads, time divisible by 64")
    return _attend(q, k, v, valid.astype(jnp.int32), mode,
                   None if coefficients is None else coefficients.astype(jnp.float32),
                   None if theta is None else theta.astype(jnp.float32), precision)
