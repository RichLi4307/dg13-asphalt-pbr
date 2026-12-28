"""Standalone physically-based 4-state wetness & diagnostic preview renderer."""

import math
import os
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .generator import derive_normal_periodic
from .stone import TAU, sample_bilin_zero, smoothstep


def _aces_filmic(rgb):
    x = np.maximum(rgb, 0.0)
    mapped = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * np.power(mapped, 1.0 / 2.4) - 0.055)
    return (np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _ggx_spec(nx, ny, nz, vx, vy, vz, lx, ly, lz, rough, f0=0.04):
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    ndotv = np.clip(nx * vx + ny * vy + nz * vz, 1e-4, 1.0)
    hx, hy, hz = vx + lx, vy + ly, vz + lz
    hl = np.maximum(np.sqrt(hx * hx + hy * hy + hz * hz), 1e-5)
    hx /= hl
    hy /= hl
    hz /= hl
    ndoth = np.clip(nx * hx + ny * hy + nz * hz, 0.0, 1.0)
    vdoth = np.clip(vx * hx + vy * hy + vz * hz, 0.0, 1.0)
    a = np.maximum(rough * rough, 0.0016)
    a2 = a * a
    denom = ndoth * ndoth * (a2 - 1.0) + 1.0
    D = a2 / np.maximum(math.pi * denom * denom, 1e-6)
    k = ((rough + 1.0) ** 2) * 0.125
    gv = ndotv / (ndotv * (1.0 - k) + k)
    gl = ndotl / (ndotl * (1.0 - k) + k)
    F = f0 + (1.0 - f0) * np.power(1.0 - vdoth, 5.0)
    return (D * gv * gl * F / np.maximum(4.0 * ndotv * np.maximum(ndotl, 1e-4), 1e-4)) * ndotl


def _draw_label(img_arr, text, xy=(8, 8), color=(255, 255, 255)):
    im = Image.fromarray(img_arr)
    dr = ImageDraw.Draw(im)
    bbox = dr.textbbox(xy, text)
    dr.rectangle([bbox[0] - 4, bbox[1] - 4, bbox[2] + 4, bbox[3] + 4], fill=(12, 14, 18))
    dr.text(xy, text, fill=color)
    return np.array(im)


def _to_u8_gray(x):
    g = (np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def _oblique_shade(height_mm, mask, mm_per_px):
    nx, ny, nz = derive_normal_periodic(height_mm, mm_per_px)
    lx, ly, lz = 0.62, -0.52, 0.59
    ll = math.sqrt(lx * lx + ly * ly + lz * lz)
    lx /= ll
    ly /= ll
    lz /= ll
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)
    hx, hy, hz = lx, ly, lz + 1.0
    hl = math.sqrt(hx * hx + hy * hy + hz * hz)
    spec = np.power(np.clip(nx * (hx / hl) + ny * (hy / hl) + nz * (hz / hl), 0.0, 1.0), 28.0) * 0.45
    lit = np.clip(0.10 + ndotl * 0.80 + spec, 0.0, 1.0)
    return (np.clip(np.stack([lit, lit, lit], axis=-1) * np.clip(mask, 0.0, 1.0)[..., None], 0.0, 1.0) * 255.0).astype(np.uint8)


def shade_wet_state(height_mm, nx, ny, nz, rough_dry, ao, albedo_dry, state, vx=-0.10, vy=0.78, vz=0.61, tile_offset_px=0):
    """Shade Dry / Damp / Thin Wet Film / Submerged Puddle under nocturnal street lighting."""
    vl = math.sqrt(vx * vx + vy * vy + vz * vz)
    vx /= vl
    vy /= vl
    vz /= vl

    h_lo, h_hi = float(np.percentile(height_mm, 8.0)), float(np.percentile(height_mm, 98.5))
    h01 = np.clip((height_mm - h_lo) / max(h_hi - h_lo, 1e-4), 0.0, 1.0)
    yy, xx = np.mgrid[0 : height_mm.shape[0], 0 : height_mm.shape[1]].astype(np.float32)

    if state == "dry":
        albedo = albedo_dry * ao[..., None]
        n_x, n_y, n_z = nx, ny, nz
        r_base = rough_dry
        coat_w = np.zeros_like(h01)
        coat_r = np.full_like(h01, 0.30)
        cnx, cny, cnz = nx, ny, nz
    elif state == "damp":
        albedo = albedo_dry * 0.45 * np.clip(ao * 1.04, 0.44, 1.0)[..., None]
        n_x, n_y, n_z = nx, ny, nz
        r_base = np.clip(rough_dry * 0.74 + 0.06, 0.36, 0.78)
        slope = np.sqrt(nx * nx + ny * ny)
        low_c = smoothstep(0.76, 0.24, h01)
        men = np.clip(low_c * (0.48 + 0.90 * smoothstep(0.18, 0.54, slope)), 0.0, 1.0)
        peak_tip = smoothstep(0.68, 0.92, h01)
        coat_w = np.clip(men * 0.88 + peak_tip * smoothstep(0.26, 0.62, slope) * 0.42, 0.0, 1.0)
        coat_r = np.clip(0.20 - 0.09 * smoothstep(0.24, 0.62, slope), 0.075, 0.24)
        fltn = low_c * 0.46 * (1.0 - peak_tip * 0.85)
        cnx, cny, cnz = nx * (1.0 - fltn), ny * (1.0 - fltn), nz * (1.0 - fltn) + fltn
    elif state == "film":
        wl = 0.62
        depth = np.maximum(0.0, wl - h01)
        sub = smoothstep(0.0, 0.10, depth)
        m_rim = smoothstep(wl + 0.12, wl - 0.02, h01) * (1.0 - sub)
        p_isl = smoothstep(wl + 0.01, wl + 0.14, h01)
        albedo = albedo_dry * (0.45 - 0.13 * sub)[..., None] * (0.64 * ao + 0.34)[..., None]
        n_x, n_y, n_z = nx, ny, nz
        r_base = np.clip(rough_dry * 0.72 + 0.05, 0.34, 0.74)
        coat_w = np.clip(sub + m_rim * 0.86, 0.0, 1.0)
        coat_r = np.clip(0.052 * sub + 0.115 * (1.0 - sub) + 0.05 * p_isl, 0.048, 0.18)
        flt = sub * (0.85 + 0.13 * smoothstep(0.04, 0.32, depth)) + m_rim * 0.38
        cnx, cny, cnz = nx * (1.0 - flt), ny * (1.0 - flt), nz * (1.0 - flt) + flt
    else:  # puddle
        albedo = albedo_dry * 0.28 * (0.55 * ao + 0.42)[..., None]
        n_x, n_y, n_z = nx * 0.42, ny * 0.42, nz * 0.42 + 0.58
        nl = np.sqrt(n_x * n_x + n_y * n_y + n_z * n_z)
        n_x /= nl
        n_y /= nl
        n_z /= nl
        r_base = np.full_like(h01, 0.45)
        coat_w = np.full_like(h01, 1.0)
        coat_r = np.full_like(h01, 0.022)
        px = (xx + tile_offset_px) * 0.075
        py = (yy + tile_offset_px) * 0.075
        cnx = np.sin(px * 1.7 + py * 0.6) * 0.011 + np.sin(px * 3.1 - py * 2.4 + 1.2) * 0.007
        cny = np.cos(py * 1.9 - px * 0.5) * 0.011 + np.cos(py * 2.9 + px * 2.2 + 0.7) * 0.007
        cnz = np.ones_like(h01)

    cl = np.sqrt(cnx * cnx + cny * cny + cnz * cnz)
    cnx /= cl
    cny /= cl
    cnz /= cl

    lights = (
        (-0.22, -0.78, 0.58, np.array([1.00, 0.84, 0.58], dtype=np.float32), 1.35),
        (-0.74, -0.44, 0.51, np.array([0.66, 0.84, 1.08], dtype=np.float32), 0.48),
    )
    rad = albedo * np.array([0.085, 0.115, 0.205], dtype=np.float32)[None, None, :] * (0.35 + 0.65 * n_z[..., None])

    px_rel = (xx / max(height_mm.shape[1] - 1, 1)) - 0.5
    py_rel = (yy / max(height_mm.shape[0] - 1, 1)) - 0.5
    lvx = vx - px_rel * 0.62
    lvy = vy + py_rel * 0.52
    lvz = np.full_like(px_rel, vz)
    lvl = np.sqrt(lvx * lvx + lvy * lvy + lvz * lvz)
    lvx /= lvl
    lvy /= lvl
    lvz /= lvl

    c_ndotv = np.clip(cnx * lvx + cny * lvy + cnz * lvz, 0.0, 1.0)
    f_env = 0.02 + 0.98 * np.power(1.0 - c_ndotv, 5.0)
    rx_e = 2.0 * c_ndotv * cnx - lvx
    ry_e = 2.0 * c_ndotv * cny - lvy
    rz_e = np.clip(2.0 * c_ndotv * cnz - lvz, -1.0, 1.0)

    lamp_dir = np.array([-0.22, -0.78, 0.58], dtype=np.float32)
    lamp_dir /= np.linalg.norm(lamp_dir)
    lamp_dot = np.clip(rx_e * lamp_dir[0] + ry_e * lamp_dir[1] + rz_e * lamp_dir[2], 0.0, 1.0)
    env_sky = np.array([0.008, 0.015, 0.042], dtype=np.float32)[None, None, :] * (0.3 + 0.7 * np.clip(rz_e, 0.0, 1.0))[..., None]
    env_lamp = np.array([1.00, 0.80, 0.50], dtype=np.float32)[None, None, :] * np.power(lamp_dot, 160.0)[..., None] * 9.5
    store_band = smoothstep(0.84, 0.97, -rx_e * 0.74 - ry_e * 0.44 + rz_e * 0.38) * smoothstep(0.24, 0.42, rz_e) * (1.0 - smoothstep(0.56, 0.74, rz_e))
    env_store = np.array([0.62, 0.84, 1.12], dtype=np.float32)[None, None, :] * store_band[..., None] * 2.2
    blur_mix = smoothstep(0.05, 0.24, coat_r)
    env_blur = (
        np.array([0.016, 0.024, 0.052], dtype=np.float32)[None, None, :]
        + np.array([0.14, 0.11, 0.075], dtype=np.float32)[None, None, :] * np.power(lamp_dot, 8.0)[..., None]
        + env_store * 0.18
    )
    env_col = env_sky + env_lamp * (1.0 - blur_mix[..., None] * 0.85) + env_store * (1.0 - blur_mix[..., None] * 0.62) + env_blur * (blur_mix[..., None] * 0.48)
    rad += env_col * (f_env * coat_w * 0.95)[..., None]

    for lx, ly, lz, lcol, lint in lights:
        ll = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx /= ll
        ly /= ll
        lz /= ll
        ndotl = np.clip(n_x * lx + n_y * ly + n_z * lz, 0.0, 1.0)
        rad += albedo * (ndotl / math.pi * lint * (1.0 - coat_w * 0.32))[..., None] * lcol[None, None, :]
        rad += _ggx_spec(n_x, n_y, n_z, lvx, lvy, lvz, lx, ly, lz, r_base, 0.04)[..., None] * lcol[None, None, :] * (lint * 0.40)
        rad += _ggx_spec(cnx, cny, cnz, lvx, lvy, lvz, lx, ly, lz, coat_r, 0.02)[..., None] * lcol[None, None, :] * (lint * coat_w[..., None] * 0.58)
    return rad


def save_all_previews(data, qc, out_dir, seed=20261228):
    """Render 5 showcase/diagnostic PNGs to ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    res = data["res"]
    tile_m = data["tile_m"]
    mm_per_px = data["mm_per_px"]
    h, r, ao, alb = data["height_mm"], data["roughness"], data["ao"], data["albedo"]
    rng = np.random.default_rng(seed)

    # 1. 18 cm 3-state close-up
    cw = min(res, max(128, int(round(180.0 / mm_per_px))))
    y0 = min(res - cw, res // 3)
    x0 = min(res - cw, res // 3)
    hc, rc, aoc, ac = h[y0 : y0 + cw, x0 : x0 + cw], r[y0 : y0 + cw, x0 : x0 + cw], ao[y0 : y0 + cw, x0 : x0 + cw], alb[y0 : y0 + cw, x0 : x0 + cw]
    nx_c, ny_c, nz_c = derive_normal_periodic(hc, mm_per_px)
    panels = []
    for skey, slbl in (("dry", "18cm Close-up · Dry"), ("damp", "18cm Close-up · Damp (micro-glints)"), ("film", "18cm Close-up · Thin Film (jagged tops)")):
        u8 = _aces_filmic(shade_wet_state(hc, nx_c, ny_c, nz_c, rc, aoc, ac, skey, tile_offset_px=x0) * 1.32)
        up = np.array(Image.fromarray(u8).resize((540, 540), Image.NEAREST))
        panels.append(_draw_label(up, slbl))
    Image.fromarray(np.concatenate(panels, axis=1)).save(os.path.join(out_dir, "closeup_3states.png"))

    # 2. 25 cm 4-state wetness comparison
    mw = min(res, max(160, int(round(250.0 / mm_per_px))))
    my0 = min(res - mw, res // 4)
    mx0 = min(res - mw, res // 4)
    hm, rm, aom, am = h[my0 : my0 + mw, mx0 : mx0 + mw], r[my0 : my0 + mw, mx0 : mx0 + mw], ao[my0 : my0 + mw, mx0 : mx0 + mw], alb[my0 : my0 + mw, mx0 : mx0 + mw]
    nx_m, ny_m, nz_m = derive_normal_periodic(hm, mm_per_px)
    tiles = []
    for skey, slbl in (("dry", "1. Dry"), ("damp", "2. Damp"), ("film", "3. Thin Film"), ("puddle", "4. Submerged Puddle")):
        u8 = _aces_filmic(shade_wet_state(hm, nx_m, ny_m, nz_m, rm, aom, am, skey, tile_offset_px=mx0) * 1.25)
        up = np.array(Image.fromarray(u8).resize((512, 512), Image.NEAREST))
        tiles.append(_draw_label(up, f"DG-13 · {slbl}"))
    Image.fromarray(np.concatenate(tiles, axis=1)).save(os.path.join(out_dir, "wetness_4states.png"))

    # 3. Full tile Dry|Damp + 4x4 MLIT Core Audit
    aud_sz = min(res, 1024)
    hs, rs, aos, als = h[:aud_sz, :aud_sz], r[:aud_sz, :aud_sz], ao[:aud_sz, :aud_sz], alb[:aud_sz, :aud_sz]
    nx_f, ny_f, nz_f = derive_normal_periodic(hs, mm_per_px)
    left_rgb = _aces_filmic(shade_wet_state(hs, nx_f, ny_f, nz_f, rs, aos, als, "dry", vx=-0.06, vy=0.45, vz=0.89) * 1.45)
    damp_rgb = _aces_filmic(shade_wet_state(hs, nx_f, ny_f, nz_f, rs, aos, als, "damp", vx=-0.06, vy=0.45, vz=0.89) * 1.45)
    left_rgb[:, aud_sz // 2 :] = damp_rgb[:, aud_sz // 2 :]
    lim = Image.fromarray(left_rgb)
    ImageDraw.Draw(lim).line([(aud_sz // 2, 0), (aud_sz // 2, aud_sz)], fill=(255, 210, 90), width=2)
    left_arr = _draw_label(np.array(lim), f"{tile_m:.1f}m DG-13 · LEFT: Dry | RIGHT: Damp", xy=(12, 12))

    # Right heightmap with full-tile 4x4 audit overlaid on resized copy
    hn_full = (h - h.min()) / max(float(h.max() - h.min()), 1e-6)
    rim = Image.fromarray(_to_u8_gray(hn_full)).resize((aud_sz, aud_sz), Image.BILINEAR)
    rd = ImageDraw.Draw(rim)
    q_sz = aud_sz // 4
    mean_c = qc["global_coarse_pct"]
    for i in range(1, 4):
        rd.line([(i * q_sz, 0), (i * q_sz, aud_sz)], fill=(65, 210, 255), width=2)
        rd.line([(0, i * q_sz), (aud_sz, i * q_sz)], fill=(65, 210, 255), width=2)
    for cell in qc["cells"]:
        cx0, cy0 = cell["gx"] * q_sz + 10, cell["gy"] * q_sz + 10
        dev = abs(cell["coarse_pct"] - mean_c)
        col = (120, 255, 160) if (dev <= 5.0 and 2.5 <= cell["void_pct"] <= 6.5) else (255, 120, 120)
        rd.rectangle([cx0 - 4, cy0 - 3, cx0 + 132, cy0 + 30], fill=(10, 14, 20))
        rd.text((cx0, cy0), f"C:{cell['coarse_pct']:.1f}% (d{dev:.1f})", fill=col)
        rd.text((cx0, cy0 + 14), f"V:{cell['void_pct']:.2f}% MPD:{cell['mpd']:.2f}", fill=(220, 235, 255))
    right_arr = _draw_label(
        np.array(rim),
        f"4x4 Audit | Agg:{qc['global_agg_pct']:.1f}% Coarse:{qc['global_coarse_pct']:.1f}% Void:{qc['global_void_pct']:.2f}% MPD:{qc['global_mpd']:.2f}mm Rsk:{qc['r_sk']:+.2f}",
        xy=(12, aud_sz - 30),
    )
    Image.fromarray(np.concatenate([left_arr, right_arr], axis=1)).save(os.path.join(out_dir, "mlit_uniformity_1m.png"))

    # 4. Grazing perspective 4x4 SSAA (Damp | Thin Film)
    pw, ph = 640, 360
    cam_y, pitch, fov_y = 1.40, math.radians(17.5), math.radians(42.0)
    tan_y = math.tan(fov_y * 0.5)
    tan_x = tan_y * (pw / float(ph))
    offs = (np.arange(4, dtype=np.float32) + 0.5) / 4.0 - 0.5
    nx_t, ny_t, nz_t = derive_normal_periodic(h, mm_per_px)
    h_lo, h_hi = float(np.percentile(h, 8.0)), float(np.percentile(h, 98.5))
    h01_t = np.clip((h - h_lo) / max(h_hi - h_lo, 1e-4), 0.0, 1.0)
    cp, sp = math.cos(pitch), math.sin(pitch)
    lamp_pos = np.array([0.85, 8.8, 3.6], dtype=np.float32)
    store_pos = np.array([-2.6, 5.2, 2.2], dtype=np.float32)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)

    def _samp(arr, wx_m, wy_m):
        u = (wx_m / tile_m) * res
        v = (wy_m / tile_m) * res
        x0_i, y0_i = np.floor(u).astype(np.int32), np.floor(v).astype(np.int32)
        tx, ty = (u - x0_i).astype(np.float32), (v - y0_i).astype(np.float32)
        x0w, x1w, y0w, y1w = x0_i % res, (x0_i + 1) % res, y0_i % res, (y0_i + 1) % res
        if arr.ndim == 3:
            tx, ty = tx[..., None], ty[..., None]
        return ((arr[y0w, x0w] * (1.0 - tx) + arr[y0w, x1w] * tx) * (1.0 - ty) + (arr[y1w, x0w] * (1.0 - tx) + arr[y1w, x1w] * tx) * ty).astype(np.float32)

    def _render_persp(state, label):
        acc = np.zeros((ph, pw, 3), dtype=np.float32)
        for sy in offs:
            for sx in offs:
                ndc_x = ((xx + sx + 0.5) / pw * 2.0 - 1.0) * tan_x
                ndc_y = (1.0 - (yy + sy + 0.5) / ph * 2.0) * tan_y
                rd_x, rd_y, rd_z = ndc_x, cp + ndc_y * sp, -sp + ndc_y * cp
                rl = np.sqrt(rd_x * rd_x + rd_y * rd_y + rd_z * rd_z)
                t = np.clip(np.where(rd_z / rl < -0.02, -cam_y / np.minimum(rd_z / rl, -0.02), 40.0), 0.5, 18.0)
                wx, wy = (rd_x / rl) * t, (rd_y / rl) * t
                sh01 = _samp(h01_t, wx, wy)
                snx, sny, snz = _samp(nx_t, wx, wy), _samp(ny_t, wx, wy), _samp(nz_t, wx, wy)
                sl = np.maximum(np.sqrt(snx * snx + sny * sny + snz * snz), 1e-4)
                snx /= sl
                sny /= sl
                snz /= sl
                sr, sao, salb = _samp(r, wx, wy), _samp(ao, wx, wy), _samp(alb, wx, wy)
                vx, vy, vz = -wx, -wy, np.full_like(wx, cam_y)
                vl = np.sqrt(vx * vx + vy * vy + vz * vz)
                vx /= vl
                vy /= vl
                vz /= vl
                if state == "damp":
                    alb_p = salb * 0.45 * np.clip(sao * 1.04, 0.44, 1.0)[..., None]
                    r_b = np.clip(sr * 0.74 + 0.06, 0.36, 0.78)
                    slope = np.sqrt(snx * snx + sny * sny)
                    low_c = smoothstep(0.76, 0.24, sh01)
                    men = np.clip(low_c * (0.48 + 0.90 * smoothstep(0.18, 0.54, slope)), 0.0, 1.0)
                    p_tip = smoothstep(0.68, 0.92, sh01)
                    coat_w = np.clip(men * 0.88 + p_tip * smoothstep(0.26, 0.62, slope) * 0.42, 0.0, 1.0)
                    coat_r = np.clip(0.20 - 0.09 * smoothstep(0.24, 0.62, slope), 0.075, 0.24)
                    flt = low_c * 0.46 * (1.0 - p_tip * 0.85)
                else:
                    wl = 0.62
                    depth = np.maximum(0.0, wl - sh01)
                    sub = smoothstep(0.0, 0.10, depth)
                    m_rim = smoothstep(wl + 0.12, wl - 0.02, sh01) * (1.0 - sub)
                    p_isl = smoothstep(wl + 0.01, wl + 0.14, sh01)
                    alb_p = salb * (0.45 - 0.13 * sub)[..., None] * (0.64 * sao + 0.34)[..., None]
                    r_b = np.clip(sr * 0.72 + 0.05, 0.34, 0.74)
                    coat_w = np.clip(sub + m_rim * 0.86, 0.0, 1.0)
                    coat_r = np.clip(0.052 * sub + 0.115 * (1.0 - sub) + 0.05 * p_isl, 0.048, 0.18)
                    flt = sub * (0.85 + 0.13 * smoothstep(0.04, 0.32, depth)) + m_rim * 0.38
                cnx, cny, cnz = snx * (1.0 - flt), sny * (1.0 - flt), snz * (1.0 - flt) + flt
                cl = np.maximum(np.sqrt(cnx * cnx + cny * cny + cnz * cnz), 1e-4)
                cnx /= cl
                cny /= cl
                cnz /= cl
                rad = alb_p * np.array([0.09, 0.13, 0.24], dtype=np.float32)[None, None, :] * (0.35 + 0.65 * snz[..., None])
                for lpos, lpow, lcol in (
                    (lamp_pos, 68.0, np.array([1.00, 0.85, 0.62], dtype=np.float32)),
                    (store_pos, 28.0, np.array([0.74, 0.89, 1.08], dtype=np.float32)),
                ):
                    lx, ly, lz = lpos[0] - wx, lpos[1] - wy, np.full_like(wx, lpos[2])
                    dsq = np.maximum(lx * lx + ly * ly + lz * lz, 1.0)
                    d = np.sqrt(dsq)
                    lx /= d
                    ly /= d
                    lz /= d
                    lint = lpow / dsq
                    ndotl = np.clip(snx * lx + sny * ly + snz * lz, 0.0, 1.0)
                    rad += alb_p * (ndotl / math.pi * lint * (1.0 - coat_w * 0.28))[..., None] * lcol[None, None, :]
                    rad += _ggx_spec(snx, sny, snz, vx, vy, vz, lx, ly, lz, r_b, 0.04)[..., None] * lcol[None, None, :] * (lint * 0.55)[..., None]
                    rad += _ggx_spec(cnx, cny, cnz, vx, vy, vz, lx, ly, lz, coat_r, 0.02)[..., None] * lcol[None, None, :] * (lint * coat_w * 0.90)[..., None]
                fog = smoothstep(10.0, 18.0, wy)
                acc += rad * (1.0 - fog[..., None]) + np.array([0.025, 0.032, 0.055], dtype=np.float32)[None, None, :] * fog[..., None]
        acc /= 16.0
        return _draw_label(_aces_filmic(acc * 1.35), label, xy=(10, 10))

    p_damp = _render_persp("damp", "DG-13 · Damp (grazing 4x4 SSAA)")
    p_film = _render_persp("film", "DG-13 · Thin Wet Film (worn plateaus protrude)")
    Image.fromarray(np.concatenate([p_damp, p_film], axis=1)).save(os.path.join(out_dir, "grazing_perspective.png"))

    # 5. 20 isolated coarse stone templates
    lib_c = data["lib_coarse"]
    picks = rng.choice(len(lib_c), size=20, replace=False)
    sz = 128
    sheet = np.zeros((4 * sz, 5 * sz * 2, 3), dtype=np.uint8)
    for idx, pi in enumerate(picks):
        st = lib_c[int(pi)]
        rr, cc = divmod(idx, 5)
        hn = st["height_norm"]
        m = st["mask"] > 0.35
        h_rgb = _to_u8_gray(hn)
        h_rgb[ndimage.binary_dilation(m, iterations=1) & (~m)] = [70, 170, 255]
        sh_rgb = _oblique_shade(st["height_rel"], m.astype(np.float32), 11.0 / (sz * 0.55))
        panel = _draw_label(np.concatenate([h_rgb, sh_rgb], axis=1), f"{st['lithology'][:3]} {st['elongation']:.2f}x {st['n_facets']}f", xy=(4, 4), color=(210, 230, 255))
        sheet[rr * sz : (rr + 1) * sz, cc * sz * 2 : (cc + 1) * sz * 2] = panel
    Image.fromarray(sheet).save(os.path.join(out_dir, "isolated_stones_20.png"))
