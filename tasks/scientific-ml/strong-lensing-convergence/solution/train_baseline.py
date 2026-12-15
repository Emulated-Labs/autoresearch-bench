"""Reference JAX online 2D residual U-Net baseline for strong-lensing-convergence."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import optax

sys.path.insert(0, "/app")
import simulator  # noqa: E402

IMG_N = simulator.IMAGE_SIZE
OVER = simulator.OVERSAMPLE
GRID_N = simulator.GRID_SIZE
PIX = simulator.PIXEL_SCALE
SUB_PIX = simulator.SUB_SCALE
SRC_N = simulator.SOURCE_SIZE
MAX_SUB = simulator.MAX_SUBHALOS

GX = jnp.asarray(simulator._GX, dtype=jnp.float32)
GY = jnp.asarray(simulator._GY, dtype=jnp.float32)
LX = jnp.asarray(simulator._LX, dtype=jnp.float32)
LY = jnp.asarray(simulator._LY, dtype=jnp.float32)
ANN_MASK = jnp.asarray(simulator.ANNULUS_MASK, dtype=jnp.float32)
COMP_C = jnp.asarray(simulator._COMP_COS, dtype=jnp.float32)
COMP_S = jnp.asarray(simulator._COMP_SIN, dtype=jnp.float32)
CDF = jnp.asarray(simulator._CDF, dtype=jnp.float32)
L_CEN = jnp.asarray(simulator._L_CENTERS, dtype=jnp.float32)
BIN_W = float((simulator.LOG10_M_MAX - simulator.LOG10_M_MIN) / simulator.MASS_GRID_BINS)
MEAN_M = float(simulator._MEAN_MASS)
K_G1D = tuple(float(w) for w in simulator._K_G1D)
K_RAD = simulator.KAPPA_SMOOTH_RADIUS
PSF_PAD_N = 144
PSF_C = jnp.asarray(np.arange(-simulator.PSF_RADIUS, simulator.PSF_RADIUS + 1, dtype=np.float32) * PIX)
PSF_KY, PSF_KX = jnp.meshgrid(PSF_C, PSF_C, indexing="ij")


def sep_conv2d(img: jax.Array, weights: tuple[float, ...], rad: int) -> jax.Array:
    """Zero-padded separable 2D smoothing over the trailing two spatial axes."""
    h, w = img.shape[-2], img.shape[-1]
    pad_w = [(0, 0)] * (img.ndim - 1) + [(rad, rad)]
    px = jnp.pad(img, pad_w)
    tmp = sum(wt * px[..., i : i + w] for i, wt in enumerate(weights))
    pad_h = [(0, 0)] * (img.ndim - 2) + [(rad, rad), (0, 0)]
    py = jnp.pad(tmp, pad_h)
    return sum(wt * py[..., i : i + h, :] for i, wt in enumerate(weights))


def fft_psf_conv(img: jax.Array, ker: jax.Array) -> jax.Array:
    """Exact zero-padded SAME 2D convolution via rfft2 (fast for per-example PSFs on TPU)."""
    h, w = img.shape
    kh, kw = ker.shape
    ip = jnp.pad(img, ((0, PSF_PAD_N - h), (0, PSF_PAD_N - w)))
    kp = jnp.pad(ker, ((0, PSF_PAD_N - kh), (0, PSF_PAD_N - kw)))
    kp = jnp.roll(kp, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return jnp.fft.irfft2(jnp.fft.rfft2(ip) * jnp.fft.rfft2(kp), s=(PSF_PAD_N, PSF_PAD_N))[:h, :w]


def nfw_f(x: jax.Array) -> jax.Array:
    x_lo = jnp.clip(x, 1e-4, 0.999)
    x_hi = jnp.clip(x, 1.001, 1e6)
    f_lo = jnp.arccosh(1.0 / x_lo) / jnp.sqrt(1.0 - x_lo * x_lo)
    f_hi = jnp.arccos(1.0 / x_hi) / jnp.sqrt(x_hi * x_hi - 1.0)
    e = x - 1.0
    f_mid = 1.0 - (2.0 / 3.0) * e + (7.0 / 15.0) * e * e
    return jnp.where(x < 0.999, f_lo, jnp.where(x > 1.001, f_hi, f_mid))


def nfw_defl(x: jax.Array, y: jax.Array, hx: jax.Array, hy: jax.Array, amp4: jax.Array, rs: jax.Array, valid: jax.Array):
    def body(acc, item):
        ax, ay = acc
        ix, iy, ia, ir, iv = item
        dx, dy = x - ix, y - iy
        r = jnp.maximum(jnp.hypot(dx, dy), 1e-4)
        xr = r / ir
        g = jnp.log(0.5 * xr) + nfw_f(xr)
        fac = jnp.where(iv, ia * g / (r * r), 0.0)
        return (ax + fac * dx, ay + fac * dy), None

    (ax, ay), _ = jax.lax.scan(body, (jnp.zeros_like(x), jnp.zeros_like(y)), (hx, hy, amp4, rs, valid))
    return ax, ay


def nfw_target(hx: jax.Array, hy: jax.Array, amp4: jax.Array, rs: jax.Array, valid: jax.Array) -> jax.Array:
    def body(kap, item):
        ix, iy, ia, ir, iv = item
        r = jnp.maximum(jnp.hypot(LX - ix, LY - iy), simulator.KAPPA_R_MIN)
        xr = r / ir
        fv = nfw_f(xr)
        e = xr - 1.0
        shape = jnp.where(jnp.abs(e) < 1e-3, (1.0 / 3.0) - 0.4 * e, (1.0 - fv) / (xr * xr - 1.0))
        ks = ia / (4.0 * ir * ir)
        return kap + jnp.where(iv, 2.0 * ks * shape, 0.0), None

    kap, _ = jax.lax.scan(body, jnp.zeros_like(LX), (hx, hy, amp4, rs, valid))
    kap = kap * ANN_MASK
    sm = sep_conv2d(kap, K_G1D, K_RAD)
    return jnp.log1p(jnp.maximum(sm, 0.0) / simulator.KAPPA_NORM)


def sie_defl(x: jax.Array, y: jax.Array, te: jax.Array, q: jax.Array, phi: jax.Array, x0: jax.Array, y0: jax.Array):
    dx, dy = x - x0, y - y0
    c, s = jnp.cos(phi), jnp.sin(phi)
    xp, yp = dx * c + dy * s, -dx * s + dy * c
    rc = simulator.SIE_CORE
    b = te * jnp.sqrt(q)
    f = jnp.sqrt(jnp.maximum(1.0 - q * q, 1e-6))
    psi = jnp.sqrt(q * q * (xp * xp + rc * rc) + yp * yp)
    axp = (b / f) * jnp.arctan((f * xp) / (psi + rc))
    arg = jnp.clip((f * yp) / (psi + q * q * rc), -0.99999, 0.99999)
    ayp = (b / f) * jnp.arctanh(arg)
    return axp * c - ayp * s, axp * s + ayp * c


def mpole_defl(x: jax.Array, y: jax.Array, te: jax.Array, x0: jax.Array, y0: jax.Array, m: float, am: jax.Array, bm: jax.Array):
    dx, dy = x - x0, y - y0
    sr = jnp.maximum(jnp.hypot(dx, dy), 1e-6)
    c, s = dx / sr, dy / sr
    phi = jnp.arctan2(dy, dx)
    cm, sm = jnp.cos(m * phi), jnp.sin(m * phi)
    pref = te / (1.0 - m * m)
    ar = pref * (am * cm + bm * sm)
    ap = pref * m * (-am * sm + bm * cm)
    return ar * c - ap * s, ar * s + ap * c


def bilinear(stamp: jax.Array, u: jax.Array, v: jax.Array) -> jax.Array:
    h, w = stamp.shape
    u0 = jnp.floor(u).astype(jnp.int32)
    v0 = jnp.floor(v).astype(jnp.int32)
    du, dv = u - u0, v - v0
    out = jnp.zeros_like(u)
    for ox, wx in ((0, 1.0 - du), (1, du)):
        uu = u0 + ox
        vu = (uu >= 0) & (uu < w)
        uuc = jnp.clip(uu, 0, w - 1)
        for oy, wy in ((0, 1.0 - dv), (1, dv)):
            vv = v0 + oy
            mk = vu & (vv >= 0) & (vv < h)
            vvc = jnp.clip(vv, 0, h - 1)
            out = out + jnp.where(mk, wx * wy * stamp[vvc, uuc], 0.0)
    return out


def sim_one(key: jax.Array, src_stamp: jax.Array, fg_stamp: jax.Array) -> tuple[jax.Array, jax.Array]:
    ks = jax.random.split(key, 9)
    u = jax.random.uniform(ks[0], (16,))
    n = jax.random.normal(ks[1], (10,))
    up = jax.random.uniform(ks[2], (4,))
    te = 0.80 + 0.60 * u[0]
    q = 0.52 + 0.43 * u[1]
    phi = jnp.pi * u[2]
    x0, y0 = 0.14 * n[0], 0.14 * n[1]
    g1, g2 = 0.08 * n[2], 0.08 * n[3]
    a3, b3 = 0.018 * n[4], 0.018 * n[5]
    a4, b4 = 0.020 * n[6], 0.020 * n[7]

    sr_r = 0.24 * te * u[3]
    sr_a = 2.0 * jnp.pi * u[4]
    sx0, sy0 = x0 + sr_r * jnp.cos(sr_a), y0 + sr_r * jnp.sin(sr_a)
    s_rot = 2.0 * jnp.pi * u[5]
    s_flip = jnp.where(u[6] < 0.5, -1.0, 1.0)
    s_hw = 0.48 + 0.40 * u[7]
    s_amp = jnp.exp(jnp.log(0.85) + (jnp.log(1.65) - jnp.log(0.85)) * u[8])

    fg_rot = 2.0 * jnp.pi * u[9]
    fg_flip = jnp.where(u[10] < 0.5, -1.0, 1.0)
    fg_hw = (0.95 + 0.65 * u[11]) * te
    fg_amp = 0.12 + 0.30 * u[12]
    ser_amp = 0.06 + 0.18 * u[13]
    ser_re = (0.75 + 0.50 * u[14]) * te
    ser_q = jnp.clip(q + 0.08 * n[8], 0.48, 0.98)
    ser_phi = phi + 0.16 * n[9]

    sig_psf = 0.024 + 0.014 * up[0]
    q_psf = 0.80 + 0.20 * up[1]
    th_psf = jnp.pi * up[2]
    sig_bg = 0.005 + 0.004 * up[3]
    ct, st = jnp.cos(th_psf), jnp.sin(th_psf)
    pxp, pyp = PSF_KX * ct + PSF_KY * st, -PSF_KX * st + PSF_KY * ct
    ker = jnp.exp(-0.5 * ((pxp / (sig_psf / jnp.sqrt(q_psf))) ** 2 + (pyp / (sig_psf * jnp.sqrt(q_psf))) ** 2))
    ker = ker / jnp.sum(ker)

    m_e = simulator.REF_M_E * (te / simulator.REF_THETA_E) ** 2
    exp_n = simulator.F_SUB * (simulator.SUB_R_OUTER - simulator.SUB_R_INNER) * m_e / MEAN_M
    n_sub = jnp.minimum(jax.random.poisson(ks[3], exp_n), MAX_SUB)
    valid = jnp.arange(MAX_SUB) < n_sub
    idx = jnp.clip(jnp.searchsorted(CDF, jax.random.uniform(ks[4], (MAX_SUB,)), side="right"), 0, simulator.MASS_GRID_BINS - 1)
    jit = (jax.random.uniform(ks[8], (MAX_SUB,)) - 0.5) * BIN_W
    masses = 10.0 ** jnp.clip(L_CEN[idx] + jit, simulator.LOG10_M_MIN, simulator.LOG10_M_MAX)
    r_sub = (simulator.SUB_R_INNER + (simulator.SUB_R_OUTER - simulator.SUB_R_INNER) * jax.random.uniform(ks[5], (MAX_SUB,))) * te
    p_sub = 2.0 * jnp.pi * jax.random.uniform(ks[6], (MAX_SUB,))
    hx, hy = x0 + r_sub * jnp.cos(p_sub), y0 + r_sub * jnp.sin(p_sub)
    conc = simulator.CONC_1E9 * (masses / 1e9) ** simulator.CONC_SLOPE
    rs = simulator.RS_1E9 * (masses / 1e9) ** (1.0 / 3.0)
    amp4 = (masses / m_e) * (te * te) / (jnp.log1p(conc) - conc / (1.0 + conc))

    cax, cay = nfw_defl(x0 + te * COMP_C, y0 + te * COMP_S, hx, hy, amp4, rs, valid)
    te_s = jnp.maximum(0.5 * te, te - jnp.mean(cax * COMP_C + cay * COMP_S))
    dx, dy = GX - x0, GY - y0
    shx, shy = g1 * dx + g2 * dy, g2 * dx - g1 * dy
    a3x, a3y = mpole_defl(GX, GY, te, x0, y0, 3.0, a3, b3)
    a4x, a4y = mpole_defl(GX, GY, te, x0, y0, 4.0, a4, b4)
    axs, ays = sie_defl(GX, GY, te_s, q, phi, x0, y0)
    asx, asy = nfw_defl(GX, GY, hx, hy, amp4, rs, valid)

    half = 0.5 * (SRC_N - 1)
    cr, sr = jnp.cos(s_rot), jnp.sin(s_rot)
    bx, by = GX - (axs + shx + a3x + a4x + asx) - sx0, GY - (ays + shy + a3y + a4y + asy) - sy0
    arc_hi = s_amp * bilinear(src_stamp.astype(jnp.float32), s_flip * (bx * cr + by * sr) * (half / s_hw) + half, (-bx * sr + by * cr) * (half / s_hw) + half)

    fcr, fsr = jnp.cos(fg_rot), jnp.sin(fg_rot)
    fg_real = fg_amp * bilinear(fg_stamp.astype(jnp.float32), fg_flip * (dx * fcr + dy * fsr) * (half / fg_hw) + half, (-dx * fsr + dy * fcr) * (half / fg_hw) + half)
    cl, sl = jnp.cos(ser_phi), jnp.sin(ser_phi)
    lxp, lyp = dx * cl + dy * sl, -dx * sl + dy * cl
    r_ell = jnp.sqrt(ser_q * lxp * lxp + lyp * lyp / ser_q + 0.0025)
    fg_ser = jnp.minimum(ser_amp * jnp.exp(-simulator.SERSIC_BN * ((r_ell / ser_re) ** simulator.SERSIC_INV_N - 1.0)), 2.5)
    binned = (arc_hi + fg_real + fg_ser).reshape(IMG_N, OVER, IMG_N, OVER).mean(axis=(1, 3))
    clean = fft_psf_conv(binned, ker)
    noise_std = jnp.sqrt(sig_bg * sig_bg + jnp.maximum(clean, 0.0) / simulator.GAIN)
    noisy = clean + noise_std * jax.random.normal(ks[7], clean.shape)
    return noisy, nfw_target(hx, hy, amp4, rs, valid)


_HP_OFF = np.arange(-4, 5, dtype=np.float32)
_HP_G = np.exp(-0.5 * (_HP_OFF / 2.2) ** 2)
_HP_W = tuple(float(w) for w in (_HP_G / _HP_G.sum()))


def highpass(imgs: jax.Array) -> jax.Array:
    return imgs - sep_conv2d(imgs, _HP_W, 4)


class Res2D(nn.Module):
    ch: int

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        h = nn.silu(nn.GroupNorm(num_groups=8)(x))
        h = nn.Conv(self.ch, (3, 3), dtype=jnp.bfloat16, param_dtype=jnp.float32)(h)
        h = nn.silu(nn.GroupNorm(num_groups=8)(h))
        h = nn.Conv(self.ch, (3, 3), dtype=jnp.bfloat16, param_dtype=jnp.float32)(h)
        if x.shape[-1] != self.ch:
            x = nn.Conv(self.ch, (1, 1), dtype=jnp.bfloat16, param_dtype=jnp.float32)(x)
        return x + h


class UNet2D(nn.Module):
    w: int = 40

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        w = self.w
        h = jnp.arcsinh(x / 0.025).astype(jnp.bfloat16)
        e0 = Res2D(w)(nn.Conv(w, (3, 3), dtype=jnp.bfloat16, param_dtype=jnp.float32)(h))
        e1 = Res2D(w * 2)(nn.Conv(w * 2, (3, 3), strides=(2, 2), dtype=jnp.bfloat16, param_dtype=jnp.float32)(e0))
        e2 = Res2D(w * 4)(nn.Conv(w * 4, (3, 3), strides=(2, 2), dtype=jnp.bfloat16, param_dtype=jnp.float32)(e1))
        e3 = Res2D(w * 6)(nn.Conv(w * 6, (3, 3), strides=(2, 2), dtype=jnp.bfloat16, param_dtype=jnp.float32)(e2))
        e4 = Res2D(w * 8)(nn.Conv(w * 8, (3, 3), strides=(2, 2), dtype=jnp.bfloat16, param_dtype=jnp.float32)(e3))
        b = Res2D(w * 8)(Res2D(w * 8)(e4))

        def up(t: jax.Array, skip: jax.Array, ch: int) -> jax.Array:
            t = jnp.repeat(jnp.repeat(t, 2, axis=1), 2, axis=2)
            return Res2D(ch)(jnp.concatenate([t, skip], axis=-1))

        d3 = up(b, e3, w * 6)
        d2 = up(d3, e2, w * 4)
        d1 = up(d2, e1, w * 2)
        d0 = up(d1, e0, w)
        d0 = nn.silu(nn.GroupNorm(num_groups=8)(d0))
        return nn.Conv(1, (1, 1), dtype=jnp.float32, param_dtype=jnp.float32)(d0)[..., 0]


def main() -> None:
    t0 = time.time()
    devs = jax.devices()
    n_dev = len(devs)
    print(f"devices ({n_dev}): {devs}", flush=True)
    mesh = Mesh(np.array(devs), ("data",))
    rep = NamedSharding(mesh, P())
    shd = NamedSharding(mesh, P("data"))

    train_src = jax.device_put(np.load("/app/data/train_sources.npy", allow_pickle=False).astype(np.float32), rep)
    train_fg = jax.device_put(np.load("/app/data/train_foregrounds.npy", allow_pickle=False).astype(np.float32), rep)
    test_imgs = np.load("/app/data/test_images.npy", allow_pickle=False)
    n_s, n_f = int(train_src.shape[0]), int(train_fg.shape[0])

    vsim = jax.vmap(sim_one)
    net = UNet2D(w=40)
    bs = 64
    assert bs % n_dev == 0, f"batch size {bs} must divide device count {n_dev}"
    steps = 6000
    params = jax.device_put(net.init(jax.random.PRNGKey(42), jnp.zeros((1, IMG_N, IMG_N, 2))), rep)
    tx = optax.adamw(optax.warmup_cosine_decay_schedule(1e-4, 1.5e-3, 150, steps, 5e-5), weight_decay=1e-4)
    opt_state = jax.device_put(tx.init(params), rep)
    ann_sum = float(np.sum(simulator.ANNULUS_MASK) * bs)

    @jax.jit(in_shardings=(rep, rep, rep, rep, shd), out_shardings=(rep, rep, rep))
    def step_fn(p, st, src_pool, fg_pool, keys):
        def one(k):
            k1, k2, k3 = jax.random.split(k, 3)
            si = jax.random.randint(k1, (), 0, n_s)
            fi = jax.random.randint(k2, (), 0, n_f)
            return sim_one(k3, src_pool[si], fg_pool[fi])

        imgs, targets = jax.vmap(one)(keys)
        imgs = jax.lax.with_sharding_constraint(imgs, shd)
        targets = jax.lax.with_sharding_constraint(targets, shd)
        x = jnp.stack([imgs, highpass(imgs)], axis=-1)

        def loss_fn(pp):
            pred = net.apply(pp, x)
            return jnp.sum(ANN_MASK[None] * ((pred - targets) ** 2)) / ann_sum

        loss, grads = jax.value_and_grad(loss_fn)(p)
        upd, st = tx.update(grads, st, p)
        return optax.apply_updates(p, upd), st, loss

    @jax.jit(in_shardings=(rep, shd), out_shardings=shd)
    def pred_fn(p, imgs):
        x = jnp.stack([imgs, highpass(imgs)], axis=-1)
        return jnp.clip(net.apply(p, x), 0.0, 10.0) * ANN_MASK[None]

    for s in range(1, steps + 1):
        keys = jax.device_put(jax.random.split(jax.random.PRNGKey(100000 + s), bs), shd)
        params, opt_state, loss = step_fn(params, opt_state, train_src, train_fg, keys)
        if s in (300, 1500, 3000, 4500, 6000):
            print(f"step {s}/{steps} ({s * bs} lenses, {time.time() - t0:.1f}s) loss={float(loss):.5f}", flush=True)

    preds = []
    for i in range(0, len(test_imgs), bs):
        batch = jax.device_put(np.asarray(test_imgs[i : i + bs], dtype=np.float32), shd)
        preds.append(np.asarray(jax.device_put(pred_fn(params, batch), rep), dtype=np.float32))
    out = np.concatenate(preds, axis=0)
    out_path = Path("/app/results/kappa.npy")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, out)
    print(f"wrote {out_path} {out.shape} {out.dtype} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
