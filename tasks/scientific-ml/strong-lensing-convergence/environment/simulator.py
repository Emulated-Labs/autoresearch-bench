"""Reference forward simulator for per-lens spatial dark-matter substructure convergence mapping.

Each observation is a single 128x128 strong galaxy-galaxy gravitational lens at PIXEL_SCALE = 0.03
arcsec/pixel, rendered on a 2x oversampled 256x256 grid and averaged in 2x2 blocks before
convolution with an unknown per-lens elliptical Gaussian PSF and addition of photon shot plus
white sky background noise.

Mass components:
  1. Softened singular isothermal ellipsoid (SIE) macro-lens with wide radius, ellipticity, and
     centroid priors, plus exact 64-angle azimuthal radial mass compensation at r = theta_E so the
     mean Einstein radius is unaffected by realized subhalos.
  2. External gravitational shear (gamma_1, gamma_2).
  3. Curl-free angular multipole deflections of order m = 3 and m = 4.
  4. A rare Poisson realization (mean about 5.1 halos per lens, expected annular mass fraction
     F_SUB = 0.025) of spherical Navarro-Frenk-White (NFW) dark-matter subhalos in
     [0.65, 1.35] * theta_E with masses in [10^8.3, 10^10.0] solar masses drawn from dn/dm
     proportional to m^(-1.9).

Light and detector components:
  1. A real HST/ACS COSMOS galaxy stamp (64x64) placed near the macro-lens caustic and ray-traced
     via bilinear interpolation.
  2. Foreground lens light combining a second independent real HST/ACS COSMOS galaxy stamp and a
     smooth elliptical Sersic bulge aligned near the macro-lens.
  3. Per-lens unobserved elliptical Gaussian PSF (15x15 normalized kernel, zero-padded SAME).
  4. Independent Gaussian pixel noise approximating sky variance plus photon shot noise at fixed
     GAIN = 15000.

Target map:
  Spherical NFW convergence kappa_sub evaluated on the 128x128 observed pixel grid (cusp capped at
  KAPPA_R_MIN = 0.015 arcsec), zeroed outside the fixed scoring annulus ANN_MIN <= r <= ANN_MAX
  (0.50 to 1.65 arcsec from image center), smoothed with a 9-tap separable Gaussian kernel of
  sigma = 1.5 pixels (zero boundary), and compressed as y = log1p(kappa_s / KAPPA_NORM) with
  KAPPA_NORM = 0.015.
"""

from __future__ import annotations

import numpy as np

IMAGE_SIZE = 128
OVERSAMPLE = 2
GRID_SIZE = IMAGE_SIZE * OVERSAMPLE
PIXEL_SCALE = 0.03
SUB_SCALE = PIXEL_SCALE / OVERSAMPLE
SOURCE_SIZE = 64

F_SUB = 0.025
RS_1E9 = 0.060
CONC_1E9 = 28.0
CONC_SLOPE = -0.08
LOG10_M_MIN = 8.3
LOG10_M_MAX = 10.0
BETA = 1.9
MASS_GRID_BINS = 200
MAX_SUBHALOS = 32
REF_THETA_E = 1.1
REF_M_E = 2.5e11
SUB_R_INNER = 0.65
SUB_R_OUTER = 1.35
SIE_CORE = 0.004
COMPENSATION_ANGLES = 64

PSF_RADIUS = 7
GAIN = 15000.0
SERSIC_BN = 4.67
SERSIC_INV_N = 0.4

ANN_MIN = 0.50
ANN_MAX = 1.65
KAPPA_R_MIN = 0.015
KAPPA_SMOOTH_SIGMA = 1.5
KAPPA_SMOOTH_RADIUS = 4
KAPPA_NORM = 0.015

_HI_1D = (np.arange(GRID_SIZE, dtype=np.float64) - 0.5 * (GRID_SIZE - 1)) * SUB_SCALE
_GX, _GY = np.meshgrid(_HI_1D, _HI_1D, indexing="xy")

_LO_1D = (np.arange(IMAGE_SIZE, dtype=np.float64) - 0.5 * (IMAGE_SIZE - 1)) * PIXEL_SCALE
_LX, _LY = np.meshgrid(_LO_1D, _LO_1D, indexing="xy")
_LR = np.hypot(_LX, _LY)
ANNULUS_MASK = (_LR >= ANN_MIN) & (_LR <= ANN_MAX)
ANNULUS_INDICES = np.flatnonzero(ANNULUS_MASK)

_COMP_PHI = np.linspace(0.0, 2.0 * np.pi, COMPENSATION_ANGLES, endpoint=False, dtype=np.float64)
_COMP_COS = np.cos(_COMP_PHI)
_COMP_SIN = np.sin(_COMP_PHI)

_L_EDGES = np.linspace(LOG10_M_MIN, LOG10_M_MAX, MASS_GRID_BINS + 1, dtype=np.float64)
_L_CENTERS = 0.5 * (_L_EDGES[:-1] + _L_EDGES[1:])
_M_CENTERS = 10.0 ** _L_CENTERS
_DM = (10.0 ** _L_EDGES[1:]) - (10.0 ** _L_EDGES[:-1])
_LOG_W = -BETA * np.log(_M_CENTERS) + np.log(_DM)
_LOG_W -= np.max(_LOG_W)
_PROBS = np.exp(_LOG_W)
_PROBS /= _PROBS.sum()
_CDF = np.cumsum(_PROBS)
_CDF[-1] = 1.0
_MEAN_MASS = float(np.sum(_PROBS * _M_CENTERS))

_K_OFF = np.arange(-KAPPA_SMOOTH_RADIUS, KAPPA_SMOOTH_RADIUS + 1, dtype=np.float64)
_K_G1D = np.exp(-0.5 * (_K_OFF / KAPPA_SMOOTH_SIGMA) ** 2)
_K_G1D /= _K_G1D.sum()


def nfw_f(x: np.ndarray) -> np.ndarray:
    """Dimensionless spherical NFW lensing function F(x), smooth across x = 1."""
    x_lo = np.clip(x, 1e-4, 0.999)
    x_hi = np.clip(x, 1.001, 1e6)
    f_lo = np.arccosh(1.0 / x_lo) / np.sqrt(1.0 - x_lo * x_lo)
    f_hi = np.arccos(1.0 / x_hi) / np.sqrt(x_hi * x_hi - 1.0)
    eps = x - 1.0
    f_mid = 1.0 - (2.0 / 3.0) * eps + (7.0 / 15.0) * eps * eps
    return np.where(x < 0.999, f_lo, np.where(x > 1.001, f_hi, f_mid))


def nfw_deflection(
    x: np.ndarray,
    y: np.ndarray,
    hx: np.ndarray,
    hy: np.ndarray,
    amp4: np.ndarray,
    rs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative spherical NFW deflection (ax, ay) in arcsec."""
    ax = np.zeros_like(x, dtype=np.float64)
    ay = np.zeros_like(y, dtype=np.float64)
    for i in range(len(hx)):
        dx = x - hx[i]
        dy = y - hy[i]
        r = np.maximum(np.hypot(dx, dy), 1e-4)
        xr = r / rs[i]
        g = np.log(0.5 * xr) + nfw_f(xr)
        fac = amp4[i] * g / (r * r)
        ax += fac * dx
        ay += fac * dy
    return ax, ay


def _smooth_kappa(kap: np.ndarray) -> np.ndarray:
    rad = KAPPA_SMOOTH_RADIUS
    padded_x = np.pad(kap, ((0, 0), (rad, rad)), mode="constant", constant_values=0.0)
    tmp = np.zeros_like(kap, dtype=np.float64)
    h, w = kap.shape
    for i, weight in enumerate(_K_G1D):
        tmp += weight * padded_x[:, i : i + w]
    padded_y = np.pad(tmp, ((rad, rad), (0, 0)), mode="constant", constant_values=0.0)
    out = np.zeros_like(kap, dtype=np.float64)
    for i, weight in enumerate(_K_G1D):
        out += weight * padded_y[i : i + h, :]
    return out


def render_target_kappa(hx: np.ndarray, hy: np.ndarray, amp4: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Compute smoothed, log-compressed substructure convergence y = log1p(kappa_s / KAPPA_NORM)."""
    kap = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
    for i in range(len(hx)):
        r = np.maximum(np.hypot(_LX - hx[i], _LY - hy[i]), KAPPA_R_MIN)
        xr = r / rs[i]
        fv = nfw_f(xr)
        eps = xr - 1.0
        shape = np.where(np.abs(eps) < 1e-3, (1.0 / 3.0) - 0.4 * eps, (1.0 - fv) / (xr * xr - 1.0))
        ks = amp4[i] / (4.0 * rs[i] * rs[i])
        kap += 2.0 * ks * shape
    kap = np.where(ANNULUS_MASK, kap, 0.0)
    smoothed = _smooth_kappa(kap)
    return np.log1p(np.maximum(smoothed, 0.0) / KAPPA_NORM).astype(np.float32)


def sie_deflection(x: np.ndarray, y: np.ndarray, theta_e: float, q: float, phi: float, x0: float, y0: float) -> tuple[np.ndarray, np.ndarray]:
    """Softened singular isothermal ellipsoid deflection angle."""
    dx = x - x0
    dy = y - y0
    c, s = np.cos(phi), np.sin(phi)
    xp = dx * c + dy * s
    yp = -dx * s + dy * c
    rc = SIE_CORE
    b = theta_e * np.sqrt(q)
    f = np.sqrt(max(1.0 - q * q, 1e-6))
    psi = np.sqrt(q * q * (xp * xp + rc * rc) + yp * yp)
    axp = (b / f) * np.arctan((f * xp) / (psi + rc))
    arg = np.clip((f * yp) / (psi + q * q * rc), -0.99999, 0.99999)
    ayp = (b / f) * np.arctanh(arg)
    return axp * c - ayp * s, axp * s + ayp * c


def multipole_deflection(x: np.ndarray, y: np.ndarray, theta_e: float, x0: float, y0: float, m: int, am: float, bm: float) -> tuple[np.ndarray, np.ndarray]:
    """Curl-free multipole deflection gradient of order m."""
    dx = x - x0
    dy = y - y0
    sr = np.maximum(np.hypot(dx, dy), 1e-6)
    c, s = dx / sr, dy / sr
    phi = np.arctan2(dy, dx)
    cm, sm = np.cos(m * phi), np.sin(m * phi)
    pref = theta_e / (1.0 - m * m)
    ar = pref * (am * cm + bm * sm)
    ap = pref * m * (-am * sm + bm * cm)
    return ar * c - ap * s, ar * s + ap * c


def make_psf_kernel(sigma_psf: float, q_psf: float, theta_psf: float) -> np.ndarray:
    """Normalized 15x15 elliptical Gaussian PSF kernel."""
    c = np.arange(-PSF_RADIUS, PSF_RADIUS + 1, dtype=np.float64) * PIXEL_SCALE
    ky, kx = np.meshgrid(c, c, indexing="ij")
    ct, st = np.cos(theta_psf), np.sin(theta_psf)
    xp = kx * ct + ky * st
    yp = -kx * st + ky * ct
    sig_x = sigma_psf / np.sqrt(q_psf)
    sig_y = sigma_psf * np.sqrt(q_psf)
    ker = np.exp(-0.5 * ((xp / sig_x) ** 2 + (yp / sig_y) ** 2))
    return ker / ker.sum()


def _bilinear_sample(stamp: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = stamp.shape
    u0 = np.floor(u).astype(np.int32)
    v0 = np.floor(v).astype(np.int32)
    du = u - u0
    dv = v - v0
    out = np.zeros_like(u, dtype=np.float64)
    for ox, wx in ((0, 1.0 - du), (1, du)):
        uu = u0 + ox
        vu = (uu >= 0) & (uu < w)
        uuc = np.clip(uu, 0, w - 1)
        for oy, wy in ((0, 1.0 - dv), (1, dv)):
            vv = v0 + oy
            mk = vu & (vv >= 0) & (vv < h)
            vvc = np.clip(vv, 0, h - 1)
            out += np.where(mk, wx * wy * stamp[vvc, uuc], 0.0)
    return out


def draw_lens_and_subhalos(rng: np.random.Generator) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample all macro, pose, foreground, detector, and NFW subhalo parameters for one lens."""
    theta_e = float(rng.uniform(0.80, 1.40))
    q_lens = float(rng.uniform(0.52, 0.95))
    phi_lens = float(rng.uniform(0.0, np.pi))
    x0 = float(rng.normal(0.0, 0.14))
    y0 = float(rng.normal(0.0, 0.14))
    gamma_1 = float(rng.normal(0.0, 0.08))
    gamma_2 = float(rng.normal(0.0, 0.08))
    a3 = float(rng.normal(0.0, 0.018))
    b3 = float(rng.normal(0.0, 0.018))
    a4 = float(rng.normal(0.0, 0.020))
    b4 = float(rng.normal(0.0, 0.020))

    src_r = float(rng.uniform(0.0, 0.24 * theta_e))
    src_ang = float(rng.uniform(0.0, 2.0 * np.pi))
    src_x = x0 + src_r * np.cos(src_ang)
    src_y = y0 + src_r * np.sin(src_ang)
    src_rot = float(rng.uniform(0.0, 2.0 * np.pi))
    src_flip = -1.0 if rng.random() < 0.5 else 1.0
    src_hw = float(rng.uniform(0.48, 0.88))
    src_amp = float(np.exp(rng.uniform(np.log(0.85), np.log(1.65))))

    fg_rot = float(rng.uniform(0.0, 2.0 * np.pi))
    fg_flip = -1.0 if rng.random() < 0.5 else 1.0
    fg_hw = float(rng.uniform(0.95, 1.60) * theta_e)
    fg_amp = float(rng.uniform(0.12, 0.42))
    ser_amp = float(rng.uniform(0.06, 0.24))
    ser_re = float(rng.uniform(0.75, 1.25) * theta_e)
    ser_q = float(np.clip(q_lens + rng.normal(0.0, 0.08), 0.48, 0.98))
    ser_phi = float(phi_lens + rng.normal(0.0, 0.16))

    sigma_psf = float(rng.uniform(0.024, 0.038))
    q_psf = float(rng.uniform(0.80, 1.00))
    theta_psf = float(rng.uniform(0.0, np.pi))
    sigma_bg = float(rng.uniform(0.005, 0.009))

    m_e = REF_M_E * (theta_e / REF_THETA_E) ** 2
    exp_n = F_SUB * (SUB_R_OUTER - SUB_R_INNER) * m_e / _MEAN_MASS
    n_sub = min(int(rng.poisson(exp_n)), MAX_SUBHALOS)
    if n_sub == 0:
        empty = np.zeros(0, dtype=np.float64)
        hx = hy = masses = rs = amp4 = empty
    else:
        idx = np.clip(np.searchsorted(_CDF, rng.random(n_sub), side="right"), 0, MASS_GRID_BINS - 1)
        jitter = rng.uniform(-0.5, 0.5, size=n_sub) * ((LOG10_M_MAX - LOG10_M_MIN) / MASS_GRID_BINS)
        masses = 10.0 ** np.clip(_L_CENTERS[idx] + jitter, LOG10_M_MIN, LOG10_M_MAX)
        r_sub = rng.uniform(SUB_R_INNER * theta_e, SUB_R_OUTER * theta_e, size=n_sub)
        p_sub = rng.uniform(0.0, 2.0 * np.pi, size=n_sub)
        hx = x0 + r_sub * np.cos(p_sub)
        hy = y0 + r_sub * np.sin(p_sub)
        conc = CONC_1E9 * (masses / 1e9) ** CONC_SLOPE
        f_c = np.log1p(conc) - conc / (1.0 + conc)
        rs = RS_1E9 * (masses / 1e9) ** (1.0 / 3.0)
        amp4 = (masses / m_e) * (theta_e * theta_e) / f_c

    params = {
        "theta_e": theta_e,
        "q_lens": q_lens,
        "phi_lens": phi_lens,
        "x0": x0,
        "y0": y0,
        "gamma_1": gamma_1,
        "gamma_2": gamma_2,
        "a3": a3,
        "b3": b3,
        "a4": a4,
        "b4": b4,
        "src_x": src_x,
        "src_y": src_y,
        "src_rot": src_rot,
        "src_flip": src_flip,
        "src_hw": src_hw,
        "src_amp": src_amp,
        "fg_rot": fg_rot,
        "fg_flip": fg_flip,
        "fg_hw": fg_hw,
        "fg_amp": fg_amp,
        "ser_amp": ser_amp,
        "ser_re": ser_re,
        "ser_q": ser_q,
        "ser_phi": ser_phi,
        "sigma_psf": sigma_psf,
        "q_psf": q_psf,
        "theta_psf": theta_psf,
        "sigma_bg": sigma_bg,
    }
    return params, hx, hy, amp4, rs, masses


def simulate_lens(
    rng: np.random.Generator,
    source_stamp: np.ndarray,
    fg_stamp: np.ndarray,
    return_extras: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict]:
    """Render one noisy 128x128 lens image and its compressed convergence target map y."""
    from scipy.ndimage import convolve

    p, hx, hy, amp4, rs, masses = draw_lens_and_subhalos(rng)
    te = p["theta_e"]
    x0, y0 = p["x0"], p["y0"]
    cax, cay = nfw_deflection(x0 + te * _COMP_COS, y0 + te * _COMP_SIN, hx, hy, amp4, rs)
    mean_rad = float(np.mean(cax * _COMP_COS + cay * _COMP_SIN))
    te_smooth = max(0.5 * te, te - mean_rad)

    dx, dy = _GX - x0, _GY - y0
    shx = p["gamma_1"] * dx + p["gamma_2"] * dy
    shy = p["gamma_2"] * dx - p["gamma_1"] * dy
    a3x, a3y = multipole_deflection(_GX, _GY, te, x0, y0, 3, p["a3"], p["b3"])
    a4x, a4y = multipole_deflection(_GX, _GY, te, x0, y0, 4, p["a4"], p["b4"])
    ax_s, ay_s = sie_deflection(_GX, _GY, te_smooth, p["q_lens"], p["phi_lens"], x0, y0)
    asx, asy = nfw_deflection(_GX, _GY, hx, hy, amp4, rs)

    ker = make_psf_kernel(p["sigma_psf"], p["q_psf"], p["theta_psf"])
    half = 0.5 * (SOURCE_SIZE - 1)
    cr, sr = np.cos(p["src_rot"]), np.sin(p["src_rot"])
    s_scale = half / p["src_hw"]
    src_f = np.asarray(source_stamp, dtype=np.float64)

    def render_arc(ax: np.ndarray, ay: np.ndarray) -> np.ndarray:
        bx = _GX - ax - p["src_x"]
        by = _GY - ay - p["src_y"]
        rx = p["src_flip"] * (bx * cr + by * sr)
        ry = -bx * sr + by * cr
        hi = p["src_amp"] * _bilinear_sample(src_f, rx * s_scale + half, ry * s_scale + half)
        binned = hi.reshape(IMAGE_SIZE, OVERSAMPLE, IMAGE_SIZE, OVERSAMPLE).mean(axis=(1, 3))
        return convolve(binned, ker, mode="constant", cval=0.0)

    fcr, fsr = np.cos(p["fg_rot"]), np.sin(p["fg_rot"])
    f_scale = half / p["fg_hw"]
    frx = p["fg_flip"] * (dx * fcr + dy * fsr)
    fry = -dx * fsr + dy * fcr
    fg_real = p["fg_amp"] * _bilinear_sample(np.asarray(fg_stamp, dtype=np.float64), frx * f_scale + half, fry * f_scale + half)
    cl, sl = np.cos(p["ser_phi"]), np.sin(p["ser_phi"])
    lxp = dx * cl + dy * sl
    lyp = -dx * sl + dy * cl
    r_ell = np.sqrt(p["ser_q"] * lxp * lxp + lyp * lyp / p["ser_q"] + 0.0025)
    fg_ser = np.minimum(p["ser_amp"] * np.exp(-SERSIC_BN * ((r_ell / p["ser_re"]) ** SERSIC_INV_N - 1.0)), 2.5)
    fg_bin = (fg_real + fg_ser).reshape(IMAGE_SIZE, OVERSAMPLE, IMAGE_SIZE, OVERSAMPLE).mean(axis=(1, 3))
    fg_img = convolve(fg_bin, ker, mode="constant", cval=0.0)

    arc = render_arc(ax_s + shx + a3x + a4x + asx, ay_s + shy + a3y + a4y + asy)
    clean = arc + fg_img
    noise_std = np.sqrt(p["sigma_bg"] ** 2 + np.maximum(clean, 0.0) / GAIN)
    noisy = (clean + rng.normal(0.0, noise_std)).astype(np.float32)
    target = render_target_kappa(hx, hy, amp4, rs)
    if return_extras:
        ax_r, ay_r = sie_deflection(_GX, _GY, te, p["q_lens"], p["phi_lens"], x0, y0)
        smooth = (render_arc(ax_r + shx + a3x + a4x, ay_r + shy + a3y + a4y) + fg_img).astype(np.float32)
        return noisy, target, {"params": p, "fg": fg_img.astype(np.float32), "smooth": smooth, "hx": hx, "hy": hy, "masses": masses}
    return noisy, target
