"""Math helpers, periodic FFT noise fields, and JIS-normalized crushed stone templates."""

import math
import numpy as np
from scipy import ndimage

TAU = 2.0 * math.pi


def smoothstep(e0, e1, x):
    """Smooth Hermite interpolation in [0, 1]."""
    t = np.clip((x - e0) / np.maximum(e1 - e0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def softplus_np(x, k):
    """Numerically stable k * log(1 + exp(x / k))."""
    return (k * np.logaddexp(0.0, np.clip(x / k, -40.0, 40.0))).astype(np.float32)


def logsumexp_smooth_min(vals, k):
    """Smooth minimum across axis 0 with sharpness k."""
    m = np.min(vals, axis=0)
    scaled = np.clip(-(vals - m[None, ...]) / k, -40.0, 0.0)
    return m - k * np.log(np.sum(np.exp(scaled), axis=0))


def logsumexp_smooth_max(vals, k):
    """Smooth maximum across axis 0 with sharpness k."""
    m = np.max(vals, axis=0)
    scaled = np.clip((vals - m[None, ...]) / k, -40.0, 0.0)
    return m + k * np.log(np.sum(np.exp(scaled), axis=0))


def periodic_powerlaw_noise(res, rng, k_min=1.0, k_max=28.0, beta=2.2):
    """Strictly periodic isotropic 1/f^beta noise; k in cycles per tile."""
    white = rng.standard_normal((res, res)).astype(np.float32)
    spec = np.fft.rfft2(white)
    fx = np.fft.fftfreq(res)[:, None] * res
    fy = np.fft.fftfreq(res)[None, : (res // 2 + 1)] * res
    k = np.sqrt(fx * fx + fy * fy).astype(np.float32)
    weight = np.where(
        (k >= k_min) & (k <= k_max * 1.35),
        np.power(np.maximum(k, k_min), -0.5 * beta),
        0.0,
    ).astype(np.float32)
    weight *= 1.0 - smoothstep(k_max * 0.85, k_max * 1.35, k)
    weight[0, 0] = 0.0
    out = np.fft.irfft2(spec * weight, s=(res, res)).astype(np.float32)
    out -= out.mean()
    out /= max(float(out.std()), 1e-6)
    return out


def periodic_band_noise(res, rng, k_lo, k_hi, sigma=0.45):
    """Strictly periodic isotropic log-Gaussian band-limited noise; k in cycles per tile."""
    white = rng.standard_normal((res, res)).astype(np.float32)
    spec = np.fft.rfft2(white)
    fx = np.fft.fftfreq(res)[:, None] * res
    fy = np.fft.fftfreq(res)[None, : (res // 2 + 1)] * res
    k = np.maximum(np.sqrt(fx * fx + fy * fy), 1e-3).astype(np.float32)
    kc = math.sqrt(k_lo * k_hi)
    band = np.exp(-0.5 * (np.log(k / kc) / sigma) ** 2)
    band *= smoothstep(k_lo * 0.55, k_lo * 1.05, k) * (1.0 - smoothstep(k_hi * 0.95, k_hi * 1.5, k))
    band[0, 0] = 0.0
    out = np.fft.irfft2(spec * band, s=(res, res)).astype(np.float32)
    out -= out.mean()
    out /= max(float(out.std()), 1e-6)
    return out


def sample_bilin_clamp(img, u, v):
    """Bilinear sample with clamp-to-edge addressing."""
    h, w = img.shape[:2]
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    tx = (u - x0).astype(np.float32)
    ty = (v - y0).astype(np.float32)
    x0c = np.clip(x0, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    c00 = img[y0c, x0c]
    c10 = img[y0c, x1c]
    c01 = img[y1c, x0c]
    c11 = img[y1c, x1c]
    if img.ndim == 3:
        tx = tx[..., None]
        ty = ty[..., None]
    return ((c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty).astype(np.float32)


def sample_bilin_zero(img, u, v):
    """Bilinear sample returning 0 outside image bounds (prevents border smear tails)."""
    h, w = img.shape[:2]
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    tx = (u - x0).astype(np.float32)
    ty = (v - y0).astype(np.float32)
    inb = (u >= 0.0) & (u <= w - 1.0) & (v >= 0.0) & (v <= h - 1.0)
    x0c = np.clip(x0, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    x1c = np.clip(x0 + 1, 0, w - 1)
    y1c = np.clip(y0 + 1, 0, h - 1)
    c00 = img[y0c, x0c]
    c10 = img[y0c, x1c]
    c01 = img[y1c, x0c]
    c11 = img[y1c, x1c]
    val = (c00 * (1.0 - tx) + c10 * tx) * (1.0 - ty) + (c01 * (1.0 - tx) + c11 * tx) * ty
    return np.where(inb, val, 0.0).astype(np.float32)


def _local_ridged_noise(xx, rng, octaves=2, base_freq=2.8):
    h, w = xx.shape
    val = np.zeros((h, w), dtype=np.float32)
    amp = 0.65
    norm = 0.0
    sigmas = [max(1.5, h / (base_freq * (1.9 ** o) * 1.4)) for o in range(octaves)]
    for sig in sigmas:
        raw = rng.standard_normal((h, w)).astype(np.float32)
        f = ndimage.gaussian_filter(raw, sigma=sig, mode="nearest")
        f = (f - f.mean()) / max(float(f.std()), 1e-6)
        ridged = 1.0 - np.abs(np.tanh(f * 0.92))
        val += amp * (ridged * 2.0 - 1.0)
        norm += amp
        amp *= 0.50
    return (val / max(norm, 1e-6)).astype(np.float32)


def _local_mineral_grain(h, w, rng, sigma_px=1.6):
    raw = rng.standard_normal((h, w)).astype(np.float32)
    g = ndimage.gaussian_filter(raw, sigma=sigma_px, mode="nearest")
    g = (g - g.mean()) / max(float(g.std()), 1e-6)
    return np.tanh(g * 0.80).astype(np.float32)


def generate_crushed_stone_template(res, rng, tier="coarse", _retry=0):
    """Generate a single worn-angular Japanese crushed quarry stone template.

    Constructed as a 3D half-space cleavage polyhedron with steep flank walls,
    broad gently tilted upper facets, shallow angular V-notch edge chips, and
    crystalline micro-fractures. Normalized so its TRUE JIS A 1102 sieve opening
    width W (minor 2D PCA span) equals ``sieve_width_norm = 1.60``.
    """
    half_ext = 1.65
    sieve_width_norm = 1.60
    lin = np.linspace(-half_ext, half_ext, res, dtype=np.float32)
    xx_raw, yy_raw = np.meshgrid(lin, lin)

    target_elong = float(rng.uniform(1.12, 1.72))
    flatness = float(rng.uniform(0.50, 0.85))
    ax = target_elong
    ay = 1.0

    warp_amp = float(rng.uniform(0.035, 0.062))
    wx = _local_ridged_noise(xx_raw, rng, octaves=3, base_freq=float(rng.uniform(3.0, 4.8)))
    wy = _local_ridged_noise(xx_raw, rng, octaves=3, base_freq=float(rng.uniform(3.0, 4.8)))
    rx = (xx_raw + wx * warp_amp) / ax
    ry = (yy_raw + wy * warp_amp) / ay

    n_lat = int(rng.integers(5, 8))
    n_upper = int(rng.integers(3, 6))
    n_lower = int(rng.integers(1, 3))
    n_shoulder = int(rng.integers(2, 5))

    tilt_ang = math.radians(float(rng.uniform(3.0, 8.0)))
    tilt_az = float(rng.uniform(0.0, TAU))
    tx_dir, ty_dir = math.cos(tilt_az), math.sin(tilt_az)

    def _tilt_normal(n):
        ux, uy = -ty_dir, tx_dir
        c, s = math.cos(tilt_ang), math.sin(tilt_ang)
        dot = ux * n[0] + uy * n[1]
        cx = uy * n[2]
        cy = -ux * n[2]
        cz = ux * n[1] - uy * n[0]
        return np.array([
            n[0] * c + cx * s + ux * dot * (1.0 - c),
            n[1] * c + cy * s + uy * dot * (1.0 - c),
            n[2] * c + cz * s,
        ], dtype=np.float32)

    base_angles = np.linspace(0.0, TAU, n_lat, endpoint=False)
    ang_jitter = rng.uniform(-0.34, 0.34, size=n_lat) * (TAU / n_lat)
    lat_angles = np.sort((base_angles + ang_jitter) % TAU)
    steep_planes = []
    for a in lat_angles:
        nz = float(rng.uniform(-0.15, 0.28))
        xy_len = math.sqrt(max(1.0 - nz * nz, 0.05))
        n = np.array([math.cos(a) * xy_len, math.sin(a) * xy_len, nz], dtype=np.float32)
        steep_planes.append((n, float(rng.uniform(0.76, 0.98))))

    shoulder_planes = []
    for a in rng.uniform(0.0, TAU, size=n_shoulder):
        nz = float(rng.uniform(0.42, 0.78))
        xy_len = math.sqrt(1.0 - nz * nz)
        n = _tilt_normal(np.array([math.cos(a) * xy_len, math.sin(a) * xy_len, nz], dtype=np.float32))
        n /= float(np.linalg.norm(n))
        shoulder_planes.append((n, float(rng.uniform(0.68, 0.88))))

    upper_planes = []
    up_azs = np.linspace(0.0, TAU, n_upper, endpoint=False) + rng.uniform(-0.42, 0.42, size=n_upper)
    for idx_u, a in enumerate(up_azs):
        if idx_u == 0:
            nz = float(rng.uniform(0.92, 0.99))
            d = float(rng.uniform(0.57, 0.64))
        else:
            nz = float(rng.uniform(0.86, 0.96))
            d = float(rng.uniform(0.56, 0.68))
        xy_len = math.sqrt(max(1.0 - nz * nz, 0.005))
        n = _tilt_normal(np.array([math.cos(a) * xy_len, math.sin(a) * xy_len, nz], dtype=np.float32))
        n /= float(np.linalg.norm(n))
        if n[2] >= 0.30:
            upper_planes.append((n, d))
    if not upper_planes:
        upper_planes.append((np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.62))

    lower_planes = []
    for _ in range(n_lower):
        a = float(rng.uniform(0.0, TAU))
        nz = float(rng.uniform(-0.98, -0.55))
        xy_len = math.sqrt(max(1.0 - nz * nz, 0.01))
        n = np.array([math.cos(a) * xy_len, math.sin(a) * xy_len, nz], dtype=np.float32)
        lower_planes.append((n, float(rng.uniform(0.32, 0.56))))

    z_up_list = [
        (d - n[0] * rx - n[1] * ry) / n[2]
        for n, d in (upper_planes + shoulder_planes + steep_planes)
        if n[2] > 0.22
    ]
    ridge_k = float(rng.uniform(0.010, 0.020))
    z_top = logsumexp_smooth_min(np.stack(z_up_list, axis=0).astype(np.float32), ridge_k)

    z_lo_list = [(d - n[0] * rx - n[1] * ry) / n[2] for n, d in lower_planes]
    z_bot = logsumexp_smooth_max(np.stack(z_lo_list, axis=0).astype(np.float32), 0.03)

    lat_sdfs = []
    for n, d in steep_planes:
        hnorm = max(math.hypot(float(n[0]), float(n[1])), 1e-4)
        z_mid = np.clip(0.5 * (z_top + z_bot), -0.4, 0.65)
        lat_sdfs.append((n[0] * rx + n[1] * ry + n[2] * z_mid - d) / hnorm)
    corner_fillet = float(rng.uniform(0.008, 0.016))
    sdf_lat = logsumexp_smooth_max(np.stack(lat_sdfs, axis=0).astype(np.float32), corner_fillet)

    raw_thick = z_top - z_bot
    inside_lat = -sdf_lat

    # Shallow angular V-notch edge chips (broken basalt corners)
    n_chips = int(rng.integers(1, 4))
    chip_sdf = np.full_like(rx, 10.0, dtype=np.float32)
    chip_z_cut = np.full_like(rx, 10.0, dtype=np.float32)
    for ca in rng.uniform(0.0, TAU, size=n_chips):
        dx_r, dy_r = math.cos(ca), math.sin(ca)
        tx_r, ty_r = -dy_r, dx_r
        r_hit = 1.0
        for n, d in steep_planes:
            denom = n[0] * dx_r + n[1] * dy_r
            if denom > 1e-4:
                r_hit = min(r_hit, d / denom)
        r_hit = max(0.55, min(1.02, r_hit))
        depth_cap = float(rng.uniform(0.06, 0.14)) * r_hit
        qx = rx - dx_r * (r_hit - depth_cap)
        qy = ry - dy_r * (r_hit - depth_cap)
        theta = float(rng.uniform(0.55, 0.88))
        ct, st = math.cos(theta), math.sin(theta)
        d1 = qx * (ct * tx_r - st * dx_r) + qy * (ct * ty_r - st * dy_r)
        d2 = qx * (-ct * tx_r - st * dx_r) + qy * (-ct * ty_r - st * dy_r)
        if rng.random() < 0.58:
            chip_sdf = np.minimum(chip_sdf, np.maximum(d1, d2))
        else:
            inward_d = -(qx * dx_r + qy * dy_r)
            scoop_h = 0.24 + 1.15 * np.maximum(0.0, inward_d) + 0.95 * np.maximum(0.0, np.maximum(d1, d2))
            chip_z_cut = np.minimum(chip_z_cut, scoop_h)

    inside_eff = np.minimum(inside_lat, chip_sdf)
    z_top = np.minimum(z_top, np.where(chip_z_cut < z_top, 0.72 * chip_z_cut + 0.28 * z_top, z_top))

    edge_px = 1.1 / max(res, 1) * (2.0 * half_ext)
    edge_w = max(0.024, edge_px * 1.05)
    mask = np.clip(smoothstep(-edge_w * 0.5, edge_w * 0.5, inside_eff) * smoothstep(-0.03, 0.05, raw_thick), 0.0, 1.0).astype(np.float32)

    flank_ramp = smoothstep(0.0, float(rng.uniform(0.040, 0.090)), inside_eff)
    z_stone = np.maximum(z_top - z_bot, 0.0) * (0.64 + 0.36 * np.power(flank_ramp, 0.48))

    valid = mask > 0.20
    if not np.any(valid):
        return generate_crushed_stone_template(res, rng, tier=tier, _retry=_retry + 1)

    # True JIS A 1102 sieve-width normalization (minor 2D PCA span W == 1.60)
    ys_v, xs_v = np.where(valid)
    pts_x, pts_y = xx_raw[ys_v, xs_v], yy_raw[ys_v, xs_v]
    cx_m, cy_m = float(pts_x.mean()), float(pts_y.mean())
    dx_v, dy_v = pts_x - cx_m, pts_y - cy_m
    cov_xx = float(np.mean(dx_v * dx_v))
    cov_yy = float(np.mean(dy_v * dy_v))
    cov_xy = float(np.mean(dx_v * dy_v))
    tr = cov_xx + cov_yy
    det = cov_xx * cov_yy - cov_xy * cov_xy
    eig1 = max(1e-6, 0.5 * (tr + math.sqrt(max(tr * tr - 4.0 * det, 0.0))))
    if abs(cov_xy) > 1e-6:
        vx_maj, vy_maj = eig1 - cov_yy, cov_xy
    else:
        vx_maj, vy_maj = (1.0, 0.0) if cov_xx >= cov_yy else (0.0, 1.0)
    vl = math.hypot(vx_maj, vy_maj)
    vx_maj /= vl
    vy_maj /= vl
    vx_min, vy_min = -vy_maj, vx_maj

    proj_maj = dx_v * vx_maj + dy_v * vy_maj
    proj_min = dx_v * vx_min + dy_v * vy_min
    actual_len = max(0.25, float(proj_maj.max() - proj_maj.min()))
    actual_wid = max(0.25, float(proj_min.max() - proj_min.min()))
    actual_elong = actual_len / actual_wid

    if (actual_elong > 1.78 or actual_elong < 1.10) and _retry < 8:
        return generate_crushed_stone_template(res, rng, tier=tier, _retry=_retry + 1)

    scale_to_w = actual_wid / sieve_width_norm
    su = (cx_m + xx_raw * scale_to_w + half_ext) / (2.0 * half_ext) * (res - 1)
    sv = (cy_m + yy_raw * scale_to_w + half_ext) / (2.0 * half_ext) * (res - 1)
    mask = sample_bilin_zero(mask, su, sv)
    z_stone = sample_bilin_zero(z_stone, su, sv)
    mask[:2, :] = 0.0
    mask[-2:, :] = 0.0
    mask[:, :2] = 0.0
    mask[:, -2:] = 0.0
    valid = mask > 0.25
    if not np.any(valid):
        return generate_crushed_stone_template(res, rng, tier=tier, _retry=_retry + 1)

    z_max = float(np.max(z_stone[valid]))
    z_min_in = float(np.percentile(z_stone[valid], 2))
    z_norm = np.clip((z_stone - max(0.0, z_min_in * 0.12)) / max(z_max - max(0.0, z_min_in * 0.12), 1e-4), 0.0, 1.0)

    # Crisp roller-compacted fractured bearing plateau (no rounded pebble domes)
    z_ceil = float(rng.uniform(0.85, 0.92))
    k_wear = float(rng.uniform(0.012, 0.022))
    z_worn = z_ceil - softplus_np(z_ceil - z_norm, k_wear)
    w_max = float(np.max(z_worn[valid]))
    w_min = float(np.percentile(z_worn[valid], 1))
    z_norm = np.clip((z_worn - w_min) / max(w_max - w_min, 1e-4), 0.0, 1.0)

    micro_ridge = _local_ridged_noise(xx_raw, rng, octaves=3, base_freq=float(rng.uniform(6.5, 10.5)))
    grain_fine = _local_mineral_grain(res, res, rng, sigma_px=max(0.55, res / 110.0))
    grain_mid = _local_mineral_grain(res, res, rng, sigma_px=max(1.05, res / 48.0))
    pit_raw = _local_mineral_grain(res, res, rng, sigma_px=max(0.70, res / 92.0))
    micro_pits = -np.maximum(0.0, pit_raw - 0.35) * 1.45
    speckle = _local_mineral_grain(res, res, rng, sigma_px=max(0.80, res / 74.0))

    frac_amp = float(rng.uniform(0.055, 0.085))
    micro_tex = micro_ridge * 0.48 + grain_fine * 0.32 + grain_mid * 0.20 + micro_pits * 0.38
    z_norm = np.clip(z_norm + micro_tex * frac_amp * (0.45 + 0.55 * mask), 0.0, 1.0)

    if tier == "coarse":
        relief_span_mm = float(rng.uniform(1.55, 2.15))
    elif tier == "medium":
        relief_span_mm = float(rng.uniform(1.20, 1.75))
    else:
        relief_span_mm = float(rng.uniform(0.85, 1.30))

    z_peak = float(np.max(z_norm[valid]))
    height_rel = ((z_norm - z_peak) * relief_span_mm).astype(np.float32)

    base_r = float(rng.uniform(0.54, 0.66))
    rough = base_r + micro_ridge * 0.065 + np.maximum(0.0, pit_raw - 0.30) * 0.14 - np.maximum(0.0, -micro_ridge - 0.2) * 0.05 + grain_fine * 0.045
    rough = np.clip(rough, 0.46, 0.76).astype(np.float32)

    # Overlapping non-binary mineral lithology distribution:
    #   40% basalt, 35% andesite/gabbro, 18% diorite/sandstone, 7% quartz/granite flecks
    u_lith = float(rng.random())
    if u_lith < 0.40:
        lithology = "basalt"
        base_lum = float(rng.uniform(0.128, 0.155))
        tint = np.array([0.96, 0.99, 1.04], dtype=np.float32)
    elif u_lith < 0.75:
        lithology = "andesite_gabbro"
        base_lum = float(rng.uniform(0.158, 0.195))
        tint = np.array([1.00, 1.00, 0.99], dtype=np.float32)
    elif u_lith < 0.93:
        lithology = "diorite_sand"
        base_lum = float(rng.uniform(0.198, 0.238))
        tint = np.array([1.02, 1.01, 0.98], dtype=np.float32)
    else:
        lithology = "quartz_granite"
        base_lum = float(rng.uniform(0.242, 0.285))
        tint = np.array([1.04, 1.02, 0.96], dtype=np.float32)

    lum_var = 1.0 + speckle * (0.14 if lithology == "quartz_granite" else 0.08) + micro_ridge * 0.06
    albedo = np.clip((base_lum * tint[None, None, :]) * lum_var[..., None], 0.085, 0.36).astype(np.float32)

    return {
        "height_rel": height_rel,
        "height_norm": (z_norm * (mask > 0.12)).astype(np.float32),
        "mask": mask,
        "roughness": rough,
        "albedo": albedo,
        "wear_bias": float(rng.uniform(-0.10, 0.10)),
        "half_extent_norm": half_ext,
        "sieve_width_norm": sieve_width_norm,
        "elongation": actual_elong,
        "flatness": flatness,
        "lithology": lithology,
        "n_facets": len(upper_planes),
    }
