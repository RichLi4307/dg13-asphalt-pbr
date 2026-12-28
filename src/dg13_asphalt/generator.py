"""Decoupled Stage A (skeleton packing + periodic EDT) & Stage B (4-parameter Pareto fitter)."""

import math
import time
import numpy as np
from scipy import ndimage, optimize

from .stone import (
    TAU,
    generate_crushed_stone_template,
    periodic_band_noise,
    periodic_powerlaw_noise,
    sample_bilin_clamp,
    sample_bilin_zero,
    smoothstep,
)

VOID_DEPTH_THR_MM = -1.25  # physical open-pocket threshold below roller compaction plane

DEFAULT_BOUNDS = [
    (-0.85, -0.45),  # z_mortar_base (mm)
    (0.55, 1.45),    # pocket_dip_scale
    (0.00, 0.16),    # dz_7go (mm)
    (0.00, 0.16),    # dz_sand (mm)
]

DEFAULT_TARGETS = {
    "coarse": 31.0,    # Delesse 2D >= 4.75 mm area % (MLIT DG-13 benchmark: 25.1-37.6%)
    "med_fine": 16.0,  # 7号 + 粗目砂 exposed area %
    "mpd": 0.56,       # ISO 13473-1 Mean Profile Depth (mm) (in-service: 0.40-0.85 mm)
    "r_sk": -0.72,     # Roller-compacted height skewness (< -0.65)
    "void": 4.20,      # Physical open-pocket air-void area % (3.0-6.0%)
}


def compute_iso13473_mpd(height_mm, mm_per_px, baseline_mm=100.0, step_override=None):
    """Exact ISO 13473-1 Mean Profile Depth (MPD) over 100 mm segments (both X & Y)."""
    seg_px = max(16, int(round(baseline_mm / mm_per_px)))
    half = seg_px // 2
    seg_len = half * 2
    t = np.linspace(-1.0, 1.0, seg_len, dtype=np.float32)
    t_norm = float(np.sum(t * t))

    def _axis_mpd(arr, step_row=4):
        vals = []
        n_rows, n_cols = arr.shape
        n_segs = n_cols // seg_len
        if n_segs < 1:
            return 0.0
        for r in range(0, n_rows, step_row):
            row = arr[r, : n_segs * seg_len].reshape(n_segs, seg_len)
            y0 = row - row.mean(axis=1, keepdims=True)
            slope = np.sum(y0 * t[None, :], axis=1, keepdims=True) / t_norm
            det = y0 - slope * t[None, :]
            vals.append(0.5 * (det[:, :half].max(axis=1) + det[:, half:].max(axis=1)))
        return float(np.mean(np.concatenate(vals)))

    step = step_override if step_override is not None else max(1, min(4, height_mm.shape[0] // 32))
    return 0.5 * (_axis_mpd(height_mm, step_row=step) + _axis_mpd(height_mm.T, step_row=step))


def derive_normal_periodic(height_mm, mm_per_px):
    """Periodic central-difference tangent normal (T=+X, B=+Z, N=+Y)."""
    dh_dx = (np.roll(height_mm, -1, axis=1) - np.roll(height_mm, 1, axis=1)) / (2.0 * mm_per_px)
    dh_dy = (np.roll(height_mm, -1, axis=0) - np.roll(height_mm, 1, axis=0)) / (2.0 * mm_per_px)
    nx, ny = -dh_dx, -dh_dy
    nz = np.ones_like(height_mm, dtype=np.float32)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    return (nx * inv).astype(np.float32), (ny * inv).astype(np.float32), (nz * inv).astype(np.float32)


def _compute_periodic_micro_ao(height_mm, mm_per_px, albedo_rgb=None):
    """8-azimuth horizon AO coupled with low-albedo black-body cavity trapping."""
    res = height_mm.shape[0]
    dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))
    radii_px = (1, 2, 4, 7)
    occ_sum = np.zeros((res, res), dtype=np.float32)
    for dx, dy in dirs:
        step_dist_mm = math.hypot(dx, dy) * mm_per_px
        max_sin = np.zeros((res, res), dtype=np.float32)
        for r in radii_px:
            h_nb = np.roll(np.roll(height_mm, -dy * r, axis=0), -dx * r, axis=1)
            dh = h_nb - height_mm
            dist = step_dist_mm * r
            max_sin = np.maximum(max_sin, np.clip(dh / np.sqrt(dh * dh + dist * dist + 1e-6), 0.0, 1.0))
        occ_sum += max_sin
    ao_geom = np.clip(1.0 - (occ_sum / float(len(dirs))) * 0.80, 0.46, 1.0).astype(np.float32)
    if albedo_rgb is not None:
        lum = albedo_rgb.mean(axis=-1)
        return np.clip(ao_geom / (1.0 + 0.65 * (1.0 - ao_geom) * (1.0 - lum)), 0.36, 1.0).astype(np.float32)
    return ao_geom


def _stamp_stone_periodic(
    h_buf, r_buf, a_buf, wb_buf, m_buf, t_buf, occ_check_buf, occ_write_buf,
    tmpl, cx_px, cy_px, sieve_mm, angle, peak_z_mm, tier_code, mm_per_px,
    max_core_overlap, extra_occ_buf=None, extra_max_overlap=1.0,
    preview_h=None, preview_tier=None,
):
    res_y, res_x = h_buf.shape
    t_res = tmpl["mask"].shape[0]
    half_ext = tmpl["half_extent_norm"]
    px_per_norm = (sieve_mm / mm_per_px) / tmpl["sieve_width_norm"]
    bbox_r = int(math.ceil(half_ext * px_per_norm * 1.02)) + 1
    if bbox_r < 2:
        return False

    ys_loc = np.arange(-bbox_r, bbox_r + 1, dtype=np.float32)
    xs_loc = np.arange(-bbox_r, bbox_r + 1, dtype=np.float32)
    dx, dy = np.meshgrid(xs_loc, ys_loc)
    ca, sa = math.cos(angle), math.sin(angle)
    ux = (dx * ca + dy * sa) / px_per_norm
    vy = (-dx * sa + dy * ca) / px_per_norm
    tu = (ux + half_ext) / (2.0 * half_ext) * (t_res - 1)
    tv = (vy + half_ext) / (2.0 * half_ext) * (t_res - 1)
    if not np.any((tu >= 0.0) & (tu <= t_res - 1.0) & (tv >= 0.0) & (tv <= t_res - 1.0)):
        return False

    s_mask = sample_bilin_zero(tmpl["mask"], tu, tv)
    core_px = s_mask > 0.60
    core_area = int(np.count_nonzero(core_px))
    if core_area == 0:
        return False

    iy = (np.arange(cy_px - bbox_r, cy_px + bbox_r + 1, dtype=np.int32) % res_y)[:, None]
    ix = (np.arange(cx_px - bbox_r, cx_px + bbox_r + 1, dtype=np.int32) % res_x)[None, :]

    if int(np.count_nonzero(occ_check_buf[iy, ix] & core_px)) > core_area * max_core_overlap:
        return False
    if extra_occ_buf is not None:
        if int(np.count_nonzero(extra_occ_buf[iy, ix] & core_px)) > core_area * extra_max_overlap:
            return False

    s_h = sample_bilin_clamp(tmpl["height_rel"], tu, tv) + peak_z_mm
    s_r = sample_bilin_clamp(tmpl["roughness"], tu, tv)
    s_a = sample_bilin_clamp(tmpl["albedo"], tu, tv)

    cur_h = h_buf[iy, ix]
    write_mask = (s_mask > 0.25) & (s_h > cur_h)
    if not np.any(write_mask):
        return False

    edge_w = smoothstep(0.25, 0.72, s_mask)
    h_buf[iy, ix] = np.where(write_mask, np.maximum(cur_h, s_h * edge_w + cur_h * (1.0 - edge_w)), cur_h)

    solid = (s_mask > 0.40) & (s_h > cur_h - 0.02)
    r_buf[iy, ix] = np.where(solid, s_r, r_buf[iy, ix])
    a_buf[iy, ix] = np.where(solid[..., None], s_a, a_buf[iy, ix])
    wb_buf[iy, ix] = np.where(solid, tmpl["wear_bias"], wb_buf[iy, ix])
    m_buf[iy, ix] = np.where(solid, np.maximum(m_buf[iy, ix], s_mask), m_buf[iy, ix])
    t_buf[iy, ix] = np.where(solid, tier_code, t_buf[iy, ix])

    if preview_h is not None and preview_tier is not None:
        cur_ph = preview_h[iy, ix]
        p_write = (s_mask > 0.25) & (s_h > cur_ph)
        preview_h[iy, ix] = np.where(p_write, np.maximum(cur_ph, s_h * edge_w + cur_ph * (1.0 - edge_w)), cur_ph)
        p_solid = (s_mask > 0.40) & (s_h > cur_ph - 0.02)
        preview_tier[iy, ix] = np.where(p_solid, tier_code, preview_tier[iy, ix])

    occ_write_buf[iy, ix] |= core_px
    return True


def _stratified_periodic_coords(grid_n, res, rng, jitter=0.46):
    cell = res / float(grid_n)
    pts = [
        (
            int(((gx + 0.5 + float(rng.uniform(-jitter, jitter))) * cell) % res),
            int(((gy + 0.5 + float(rng.uniform(-jitter, jitter))) * cell) % res),
        )
        for gy in range(grid_n)
        for gx in range(grid_n)
    ]
    order = rng.permutation(len(pts))
    return [pts[int(i)] for i in order]


def _make_empty_layer(res):
    return {
        "h": np.full((res, res), -1.45, dtype=np.float32),
        "r": np.full((res, res), 0.78, dtype=np.float32),
        "a": np.full((res, res, 3), 0.095, dtype=np.float32),
        "wb": np.zeros((res, res), dtype=np.float32),
        "m": np.zeros((res, res), dtype=np.float32),
        "t": np.zeros((res, res), dtype=np.uint8),
    }


def pack_skeleton_stage_a(res=1024, tile_m=1.0, seed=20261228, verbose=True):
    """Stage A (run once): pack independent DG-13 skeleton layers + periodic EDT + noise fields."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    mm_per_px = (tile_m * 1000.0) / res
    scale = float(tile_m)
    area_scale = scale * scale

    if verbose:
        print(f"[stageA] Building 144 DG-13 templates (res={res}, tile_m={tile_m}, {mm_per_px:.4f} mm/px)...", flush=True)
    lib_coarse = [generate_crushed_stone_template(128, rng, tier="coarse") for _ in range(64)]
    lib_med = [generate_crushed_stone_template(64, rng, tier="medium") for _ in range(48)]
    lib_fine = [generate_crushed_stone_template(32, rng, tier="fine") for _ in range(32)]

    layer_c = _make_empty_layer(res)  # 6go_large (4) + 6go_mid (3)
    layer_2 = _make_empty_layer(res)  # 7go_med (2)
    layer_3 = _make_empty_layer(res)  # coarse_sand (1)
    preview_h = np.full((res, res), -1.45, dtype=np.float32)
    preview_tier = np.zeros((res, res), dtype=np.uint8)

    occ_1a = np.zeros((res, res), dtype=bool)
    occ_1b = np.zeros((res, res), dtype=bool)
    occ_2 = np.zeros((res, res), dtype=bool)
    occ_3 = np.zeros((res, res), dtype=bool)

    total_px = res * res
    check_every = max(100, int(200 * area_scale))
    stats = {}

    def pack_tier(name, layer, lib, size_lo, size_hi, peak_off_lo, peak_off_hi, target_cov,
                  tier_code, occ_check, occ_write, max_core_ov, extra_occ=None, extra_max_ov=1.0,
                  strat_grids=None, gap_pool_mask=None, max_attempts=85000, oversize_prob=0.0):
        t_tier = time.time()
        placed = 0
        attempts = 0
        target_px = int(total_px * target_cov)

        coord_queue = []
        if strat_grids:
            for gn in strat_grids:
                coord_queue.extend(_stratified_periodic_coords(max(4, int(round(gn))), res, rng, jitter=0.46))
        gap_ys = gap_xs = None
        if gap_pool_mask is not None:
            gap_ys, gap_xs = np.where(gap_pool_mask)
            if len(gap_ys) == 0:
                gap_ys = gap_xs = None

        q_idx = 0
        while attempts < max_attempts:
            if q_idx < len(coord_queue):
                cx, cy = coord_queue[q_idx]
                q_idx += 1
            elif gap_ys is not None:
                gi = int(rng.integers(0, len(gap_ys)))
                cx, cy = int(gap_xs[gi]), int(gap_ys[gi])
            else:
                cx, cy = int(rng.integers(0, res)), int(rng.integers(0, res))

            attempts += 1
            if occ_check[cy, cx] and rng.random() < 0.88:
                continue

            tmpl = lib[int(rng.integers(0, len(lib)))]
            sieve_mm = (
                float(rng.uniform(13.2, 14.5))
                if (oversize_prob > 0.0 and rng.random() < oversize_prob)
                else float(rng.uniform(size_lo, size_hi))
            )
            angle = float(rng.uniform(0.0, TAU))
            peak_z = -float(rng.uniform(peak_off_lo, peak_off_hi))

            ok = _stamp_stone_periodic(
                layer["h"], layer["r"], layer["a"], layer["wb"], layer["m"], layer["t"],
                occ_check, occ_write,
                tmpl, cx, cy, sieve_mm, angle, peak_z, tier_code, mm_per_px,
                max_core_overlap=max_core_ov, extra_occ_buf=extra_occ, extra_max_overlap=extra_max_ov,
                preview_h=preview_h, preview_tier=preview_tier,
            )
            if ok:
                placed += 1
                if placed % check_every == 0:
                    if int(np.count_nonzero(preview_tier == tier_code)) >= target_px:
                        break

        cov_pct = round(100.0 * int(np.count_nonzero(preview_tier == tier_code)) / total_px, 2)
        dt = round(time.time() - t_tier, 2)
        stats[name] = {"placed": placed, "attempts": attempts, "cov_pct": cov_pct, "sec": dt}
        if verbose:
            print(f"[pack] {name:12s}: placed={placed:6d} / {attempts:6d} tries | visible_cov={cov_pct:5.2f}% | {dt:.2f}s", flush=True)

    g_large = [max(4, int(round(g * scale))) for g in (52, 36, 28)]
    g_mid = [max(4, int(round(g * scale))) for g in (76, 56)]
    g_med = [max(4, int(round(g * scale))) for g in (96,)]

    pack_tier(
        "6go_large", layer_c, lib_coarse, 9.5, 13.2, 0.00, 0.12, target_cov=0.275,
        tier_code=4, occ_check=occ_1a, occ_write=occ_1a, max_core_ov=0.10,
        strat_grids=g_large, max_attempts=int(28000 * area_scale), oversize_prob=0.04,
    )
    pack_tier(
        "6go_mid", layer_c, lib_coarse, 4.75, 9.5, 0.03, 0.20, target_cov=0.230,
        tier_code=3, occ_check=occ_1b, occ_write=occ_1b, max_core_ov=0.12,
        extra_occ=occ_1a, extra_max_ov=0.16,
        strat_grids=g_mid, gap_pool_mask=(~occ_1a), max_attempts=int(55000 * area_scale),
    )
    occ_coarse = occ_1a | occ_1b
    pack_tier(
        "7go_med", layer_2, lib_med, 2.36, 4.75, 0.08, 0.30, target_cov=0.145,
        tier_code=2, occ_check=occ_2, occ_write=occ_2, max_core_ov=0.15,
        extra_occ=occ_coarse, extra_max_ov=0.19,
        strat_grids=g_med, gap_pool_mask=(~occ_coarse), max_attempts=int(85000 * area_scale),
    )
    occ_cm = occ_coarse | occ_2
    pack_tier(
        "coarse_sand", layer_3, lib_fine, 1.2, 2.36, 0.14, 0.40, target_cov=0.100,
        tier_code=1, occ_check=occ_3, occ_write=occ_3, max_core_ov=0.18,
        extra_occ=occ_cm, extra_max_ov=0.22,
        gap_pool_mask=(~occ_cm), max_attempts=int(115000 * area_scale),
    )

    pad = 12
    agg_bool = np.maximum(np.maximum(layer_c["m"], layer_2["m"]), layer_3["m"]) > 0.42
    agg_pad = np.pad(agg_bool, pad, mode="wrap")
    dist_outside_px = ndimage.distance_transform_edt(~agg_pad)[pad:-pad, pad:-pad].astype(np.float32)
    dist_inside_px = ndimage.distance_transform_edt(agg_pad)[pad:-pad, pad:-pad].astype(np.float32)
    dist_outside_mm = dist_outside_px * mm_per_px

    nyq = 0.5 * res
    sand_hi = periodic_band_noise(res, rng, k_lo=min(180.0 * scale, nyq * 0.45), k_hi=min(480.0 * scale, nyq * 0.94), sigma=0.52)
    sand_lo = periodic_powerlaw_noise(res, rng, k_min=min(42.0 * scale, nyq * 0.2), k_max=min(120.0 * scale, nyq * 0.55), beta=1.5)
    crev_var = periodic_band_noise(res, rng, k_lo=min(120.0 * scale, nyq * 0.35), k_hi=min(340.0 * scale, nyq * 0.78), sigma=0.52)

    wide_pocket = smoothstep(0.70, 2.15, dist_outside_mm)
    seam_dip = smoothstep(0.25, 1.60, dist_outside_mm) * 0.24
    pocket_dip_unit = wide_pocket * (1.15 + 0.65 * smoothstep(-0.25, 1.35, crev_var))
    fillet_rise = np.exp(-np.square(dist_outside_mm / 0.50)) * (1.0 - agg_bool.astype(np.float32)) * 0.12

    mf_a = periodic_band_noise(res, rng, k_lo=min(160.0 * scale, nyq * 0.42), k_hi=min(460.0 * scale, nyq * 0.90), sigma=0.52)
    mf_b = periodic_band_noise(res, rng, k_lo=min(340.0 * scale, nyq * 0.68), k_hi=min(510.0 * scale, nyq * 0.99), sigma=0.48)
    mf_ridge = 1.0 - np.abs(np.tanh(mf_a * 0.85))
    mf_ridge = (mf_ridge - float(mf_ridge.mean())) / max(float(mf_ridge.std()), 1e-6)
    crystal_pits = -np.maximum(0.0, mf_b - 0.55) * 0.75

    stage_a_sec = round(time.time() - t0, 2)
    if verbose:
        print(f"[stageA] Locked skeleton + EDT + noise fields in {stage_a_sec:.2f}s", flush=True)

    return {
        "res": res,
        "tile_m": tile_m,
        "mm_per_px": mm_per_px,
        "strat_grids": sorted(set(g_large + g_mid + g_med)),
        "layer_c": layer_c,
        "layer_2": layer_2,
        "layer_3": layer_3,
        "dist_inside_px": dist_inside_px,
        "sand_hi": sand_hi,
        "sand_lo": sand_lo,
        "seam_dip": seam_dip,
        "pocket_dip_unit": pocket_dip_unit,
        "fillet_rise": fillet_rise,
        "mf_a": mf_a,
        "mf_b": mf_b,
        "mf_ridge": mf_ridge,
        "crystal_pits": crystal_pits,
        "lib_coarse": lib_coarse,
        "stats": stats,
        "stage_a_sec": stage_a_sec,
    }


def compose_stage_b(stage_a, params, relief_mm=2.60, full_materials=False):
    """Stage B: lift skeleton tiers, blend mortar/pockets, apply micro-fractures and exposure."""
    z_mortar_base, pocket_dip_scale, dz_7go, dz_sand = [float(v) for v in params]
    lc, l2, l3 = stage_a["layer_c"], stage_a["layer_2"], stage_a["layer_3"]
    mm_per_px = stage_a["mm_per_px"]
    res = stage_a["res"]

    hc = np.where(lc["m"] > 0.25, lc["h"], -10.0)
    h2 = np.where(l2["m"] > 0.25, l2["h"] + dz_7go, -10.0)
    h3 = np.where(l3["m"] > 0.25, l3["h"] + dz_sand, -10.0)
    win_2 = (h2 > hc) & (h2 >= h3)
    win_3 = (h3 > hc) & (h3 > h2)

    stone_h = np.where(win_3, h3, np.where(win_2, h2, hc)).astype(np.float32)
    stone_mask = np.where(win_3, l3["m"], np.where(win_2, l2["m"], lc["m"])).astype(np.float32)
    tier_id_stone = np.where(win_3, l3["t"], np.where(win_2, l2["t"], lc["t"])).astype(np.uint8)

    z_mortar = (
        z_mortar_base
        - stage_a["seam_dip"]
        - pocket_dip_scale * stage_a["pocket_dip_unit"]
        + stage_a["sand_hi"] * 0.08
        + stage_a["sand_lo"] * 0.05
        + stage_a["fillet_rise"]
    )
    stone_wins = (stone_mask > 0.25) & (stone_h >= z_mortar)
    h_buf = np.where(stone_wins, stone_h, z_mortar).astype(np.float32)
    tier_id = np.where(stone_wins, tier_id_stone, np.uint8(0))
    exp_stone = smoothstep(0.25, 0.58, stone_mask) * (tier_id >= 1).astype(np.float32)

    rim_chip_zone = np.exp(-np.square(stage_a["dist_inside_px"] / 1.85)) * exp_stone
    h_buf = h_buf + (stage_a["mf_ridge"] * 0.048 + stage_a["mf_b"] * 0.032 + stage_a["crystal_pits"] * 0.058) * exp_stone
    h_buf = h_buf - np.maximum(0.0, stage_a["mf_a"] + 0.15) * 0.060 * rim_chip_zone

    void_mask = (tier_id == 0) & (h_buf <= VOID_DEPTH_THR_MM)

    # Top-percentile physical anchoring into [0, relief_mm] without clipping stone peaks
    h_top = float(np.percentile(h_buf, 99.95))
    h_floor = h_top - relief_mm * 0.98
    height_mm = np.clip(h_buf - h_floor, 0.0, relief_mm).astype(np.float32)

    if not full_materials:
        c_coarse = 100.0 * float((tier_id >= 3).mean())
        c_med_fine = 100.0 * float(((tier_id == 1) | (tier_id == 2)).mean())
        mpd_step = max(4, res // 128)
        mpd = compute_iso13473_mpd(height_mm, mm_per_px, baseline_mm=100.0, step_override=mpd_step)
        h_mean = float(height_mm.mean())
        h_std = max(float(height_mm.std()), 1e-6)
        r_sk = float(np.mean(((height_mm - h_mean) / h_std) ** 3))
        void_pct = 100.0 * float(void_mask.mean())
        return {
            "c_coarse": c_coarse,
            "c_med_fine": c_med_fine,
            "mpd": mpd,
            "r_sk": r_sk,
            "void_pct": void_pct,
        }

    stone_r = np.where(win_3, l3["r"], np.where(win_2, l2["r"], lc["r"])).astype(np.float32)
    stone_a = np.where(win_3[..., None], l3["a"], np.where(win_2[..., None], l2["a"], lc["a"])).astype(np.float32)
    wear_bias_map = np.where(win_3, l3["wb"], np.where(win_2, l2["wb"], lc["wb"])).astype(np.float32)

    sand_hi, sand_lo = stage_a["sand_hi"], stage_a["sand_lo"]
    mf_ridge, mf_b = stage_a["mf_ridge"], stage_a["mf_b"]

    # Class 3: Continuous non-binary exposure E(z) in [0, 1]
    z_eff = h_buf + wear_bias_map * exp_stone
    exposure = smoothstep(-0.92, -0.06, z_eff)
    bitumen_grime = np.array([0.092, 0.094, 0.100], dtype=np.float32)[None, None, :]
    grime_col = bitumen_grime * np.clip(1.0 + sand_hi * 0.09 + sand_lo * 0.06, 0.80, 1.18)[..., None]

    stone_alb_mix = grime_col * (1.0 - (0.18 + 0.82 * exposure)[..., None]) + stone_a * (0.18 + 0.82 * exposure)[..., None]
    mortar_alb = grime_col * (0.86 + 0.28 * exposure)[..., None]
    albedo = np.clip(mortar_alb * (1.0 - exp_stone[..., None]) + stone_alb_mix * exp_stone[..., None], 0.04, 0.60).astype(np.float32)

    rock_r = np.clip(stone_r + mf_ridge * 0.045 + np.maximum(0.0, mf_b - 0.45) * 0.10, 0.44, 0.68)
    valley_r = np.clip(0.83 + sand_hi * 0.04 - exposure * 0.07, 0.74, 0.91)
    roughness = np.clip(valley_r * (1.0 - exposure * exp_stone) + rock_r * (exposure * exp_stone), 0.42, 0.92).astype(np.float32)

    # Class 4: Physical black-body cavity trapping AO
    ao = _compute_periodic_micro_ao(height_mm, mm_per_px, albedo_rgb=albedo)
    height_01 = np.clip(height_mm / max(relief_mm, 1e-6), 0.0, 1.0).astype(np.float32)

    return {
        "res": res,
        "tile_m": stage_a["tile_m"],
        "mm_per_px": mm_per_px,
        "relief_mm": relief_mm,
        "strat_grids": stage_a["strat_grids"],
        "height_01": height_01,
        "height_mm": height_mm,
        "roughness": roughness,
        "ao": ao,
        "albedo": albedo,
        "stone_mask": stone_mask,
        "tier_id": tier_id,
        "void_mask": void_mask,
        "lib_coarse": stage_a["lib_coarse"],
        "stats": stage_a["stats"],
        "stage_a_sec": stage_a["stage_a_sec"],
        "fit_params": [z_mortar_base, pocket_dip_scale, dz_7go, dz_sand],
    }


def fit_stage_b_parameters(stage_a, targets=None, bounds=None, relief_mm=2.60, maxfev=55, verbose=True):
    """Bounded 4-parameter Powell Pareto fitter locking all 5 engineering targets."""
    tgt = dict(DEFAULT_TARGETS)
    if targets:
        tgt.update(targets)
    bnds = list(bounds) if bounds is not None else list(DEFAULT_BOUNDS)
    x0 = np.array([-0.62, 1.00, 0.08, 0.08], dtype=np.float64)

    def _loss(m):
        c, mf, mpd, r_sk, v = m["c_coarse"], m["c_med_fine"], m["mpd"], m["r_sk"], m["void_pct"]
        loss = (
            1.0 * ((c - tgt["coarse"]) / 2.5) ** 2
            + 1.1 * ((mf - tgt["med_fine"]) / 2.0) ** 2
            + 1.2 * ((mpd - tgt["mpd"]) / 0.06) ** 2
            + 1.4 * ((r_sk - tgt["r_sk"]) / 0.10) ** 2
            + 1.2 * ((v - tgt["void"]) / 0.45) ** 2
        )
        if r_sk > -0.66:
            loss += 20.0 * ((r_sk + 0.66) / 0.10) ** 2
        if v < 3.2:
            loss += 15.0 * ((3.2 - v) / 0.5) ** 2
        elif v > 5.6:
            loss += 15.0 * ((v - 5.6) / 0.5) ** 2
        if mpd < 0.43:
            loss += 15.0 * ((0.43 - mpd) / 0.05) ** 2
        elif mpd > 0.80:
            loss += 15.0 * ((mpd - 0.80) / 0.05) ** 2
        if c < 26.0:
            loss += 15.0 * ((26.0 - c) / 2.0) ** 2
        elif c > 36.5:
            loss += 15.0 * ((c - 36.5) / 2.0) ** 2
        return float(loss)

    t_fit = time.time()
    m0 = compose_stage_b(stage_a, x0, relief_mm=relief_mm, full_materials=False)
    loss0 = _loss(m0)
    best = {"loss": loss0, "x": x0.copy(), "metrics": m0}
    eval_count = 1

    def _obj(x):
        nonlocal eval_count
        xc = np.array([np.clip(x[i], bnds[i][0], bnds[i][1]) for i in range(4)], dtype=np.float64)
        m = compose_stage_b(stage_a, xc, relief_mm=relief_mm, full_materials=False)
        loss = _loss(m)
        eval_count += 1
        if loss < best["loss"]:
            best["loss"] = loss
            best["x"] = xc.copy()
            best["metrics"] = m
        return loss

    res = optimize.minimize(
        _obj, x0, method="Powell", bounds=bnds,
        options={"maxfev": maxfev, "xtol": 2e-3, "ftol": 2e-3},
    )
    method_used = "Powell"
    if not res.success and eval_count < maxfev:
        optimize.minimize(
            _obj, best["x"], method="Nelder-Mead", bounds=bnds,
            options={"maxfev": max(10, maxfev - eval_count), "xatol": 2e-3, "fatol": 2e-3},
        )
        method_used = "Powell+NM"

    fit_sec = round(time.time() - t_fit, 2)
    x_opt, m_opt = best["x"], best["metrics"]
    if verbose:
        print(
            f"[fit] {method_used} | evals={eval_count} | time={fit_sec:.2f}s | loss: {loss0:.3f} -> {best['loss']:.3f}\n"
            f"[fit] xopt = [{x_opt[0]:+.4f}, {x_opt[1]:.4f}, {x_opt[2]:.4f}, {x_opt[3]:.4f}] -> "
            f"C={m_opt['c_coarse']:.2f}% MF={m_opt['c_med_fine']:.2f}% MPD={m_opt['mpd']:.3f} Rsk={m_opt['r_sk']:+.3f} V={m_opt['void_pct']:.2f}%",
            flush=True,
        )
    return {
        "x0": [round(float(v), 4) for v in x0],
        "x_opt": [round(float(v), 4) for v in x_opt],
        "bounds": bnds,
        "targets": tgt,
        "evals": eval_count,
        "fit_sec": fit_sec,
        "loss0": round(loss0, 4),
        "loss_opt": round(best["loss"], 4),
        "method": method_used,
    }


def generate_asphalt_pbr(res=1024, tile_m=1.0, seed=20261228, relief_mm=2.60, targets=None, verbose=True):
    """Run full Stage A skeleton packing + Stage B bounded Pareto fit + full PBR synthesis."""
    stage_a = pack_skeleton_stage_a(res=res, tile_m=tile_m, seed=seed, verbose=verbose)
    fit_info = fit_stage_b_parameters(stage_a, targets=targets, relief_mm=relief_mm, verbose=verbose)
    out = compose_stage_b(stage_a, fit_info["x_opt"], relief_mm=relief_mm, full_materials=True)
    out["fit_info"] = fit_info
    return out
