"""Japanese MLIT / 舗装施工便覧 DG-13 & Delesse 2D stereology acceptance audit."""

import math
import numpy as np
from scipy import ndimage, spatial

from .generator import VOID_DEPTH_THR_MM, compute_iso13473_mpd


def check_seamlessness(name, arr2d, verbose=True):
    """Verify periodic wrap continuity across top-bottom and left-right boundaries."""
    row_diff = np.abs(arr2d[0, :] - arr2d[-1, :])
    col_diff = np.abs(arr2d[:, 0] - arr2d[:, -1])
    int_row_grad = np.abs(arr2d[1, :] - arr2d[0, :])
    int_col_grad = np.abs(arr2d[:, 1] - arr2d[:, 0])
    metrics = {
        "rowWrapMaxDiff": round(float(row_diff.max()), 5),
        "rowWrapMeanDiff": round(float(row_diff.mean()), 5),
        "rowInteriorMeanGrad": round(float(int_row_grad.mean()), 5),
        "colWrapMaxDiff": round(float(col_diff.max()), 5),
        "colWrapMeanDiff": round(float(col_diff.mean()), 5),
        "colInteriorMeanGrad": round(float(int_col_grad.mean()), 5),
    }
    ok = (
        metrics["rowWrapMeanDiff"] <= max(0.08, metrics["rowInteriorMeanGrad"] * 1.6)
        and metrics["colWrapMeanDiff"] <= max(0.08, metrics["colInteriorMeanGrad"] * 1.6)
    )
    if verbose:
        print(f"[seamless] {name}: {'OK' if ok else 'FAIL'} {metrics}", flush=True)
    return metrics, ok


def _exposed_clark_evans(coarse_mask, mm_per_px, tile_mm, min_area_px=6):
    """Periodic toroidal Clark-Evans R over exposed coarse stone connected components."""
    labeled, n_feat = ndimage.label(coarse_mask)
    if n_feat < 10:
        return None, None, None, 0
    sizes = ndimage.sum(coarse_mask, labeled, index=np.arange(1, n_feat + 1))
    valid_ids = np.where(sizes >= min_area_px)[0] + 1
    if len(valid_ids) < 10:
        return None, None, None, 0
    centroids_yx = ndimage.center_of_mass(coarse_mask, labeled, index=valid_ids)
    pts_mm = (np.array(centroids_yx, dtype=np.float64) * mm_per_px) % tile_mm
    tree = spatial.cKDTree(pts_mm, boxsize=tile_mm)
    dists, _ = tree.query(pts_mm, k=2)
    nn_mean_mm = float(dists[:, 1].mean())
    density = len(pts_mm) / (tile_mm * tile_mm)
    nn_exp_mm = 0.5 / math.sqrt(density)
    return nn_mean_mm / max(nn_exp_mm, 1e-9), nn_mean_mm, nn_exp_mm, int(len(pts_mm))


def run_mlit_audit(data, verbose=True):
    """Run all 9 MLIT DG-13, Delesse 2D stereology, ISO 13473-1, FFT PSD & Clark-Evans checks."""
    h = data["height_mm"]
    r = data["roughness"]
    ao = data["ao"]
    tier_id = data["tier_id"]
    void_mask = data["void_mask"]
    res = data["res"]
    tile_m = data["tile_m"]
    mm_per_px = data["mm_per_px"]
    tile_mm = tile_m * 1000.0

    h_mean = float(h.mean())
    h_std = float(h.std())
    r_sk = float(np.mean(((h - h_mean) / max(h_std, 1e-6)) ** 3))
    r_ku = float(np.mean(((h - h_mean) / max(h_std, 1e-6)) ** 4))
    global_mpd = compute_iso13473_mpd(h, mm_per_px, baseline_mm=100.0)
    global_void_pct = 100.0 * float(void_mask.mean())

    coarse_mask = tier_id >= 3
    t4_pct = 100.0 * float((tier_id == 4).mean())
    t3_pct = 100.0 * float((tier_id == 3).mean())
    t2_pct = 100.0 * float((tier_id == 2).mean())
    t1_pct = 100.0 * float((tier_id == 1).mean())
    med_fine_pct = t2_pct + t1_pct
    global_coarse_pct = t4_pct + t3_pct
    global_agg_pct = 100.0 * float((tier_id >= 1).mean())
    global_mastic_pct = 100.0 * float((tier_id == 0).mean())

    # 4x4 core inspection grid
    q_sz = res // 4
    cells = []
    for gy in range(4):
        for gx in range(4):
            y0, y1 = gy * q_sz, (gy + 1) * q_sz
            x0, x1 = gx * q_sz, (gx + 1) * q_sz
            c_pct = 100.0 * float(coarse_mask[y0:y1, x0:x1].mean())
            v_pct = 100.0 * float(void_mask[y0:y1, x0:x1].mean())
            mpd_q = compute_iso13473_mpd(h[y0:y1, x0:x1], mm_per_px, baseline_mm=100.0)
            cells.append({"gy": gy, "gx": gx, "coarse_pct": round(c_pct, 2), "void_pct": round(v_pct, 2), "mpd": round(mpd_q, 3)})

    c_vals = np.array([c["coarse_pct"] for c in cells])
    v_vals = np.array([c["void_pct"] for c in cells])
    m_vals = np.array([c["mpd"] for c in cells])
    c_max_dev = float(np.max(np.abs(c_vals - global_coarse_pct)))
    mpd_cv = 100.0 * float(m_vals.std() / max(m_vals.mean(), 1e-6))

    # Multi-scale coarse std
    ms_stats = {}
    for g in (4, 8, 16):
        sz = res // g
        vals = np.array([
            100.0 * float(coarse_mask[iy * sz : (iy + 1) * sz, ix * sz : (ix + 1) * sz].mean())
            for iy in range(g) for ix in range(g)
        ])
        ms_stats[f"{int(round(tile_mm / g))}mm"] = {
            "std_pct": round(float(vals.std()), 2),
            "min_pct": round(float(vals.min()), 2),
            "max_pct": round(float(vals.max()), 2),
        }

    # Exposed-component periodic Clark-Evans R
    ce_r, nn_mean_mm, nn_exp_mm, n_comp = _exposed_clark_evans(coarse_mask, mm_per_px, tile_mm)

    # Radial FFT PSD check
    psd2d = np.abs(np.fft.fft2(h - h_mean)) ** 2
    fy = np.fft.fftfreq(res)[:, None] * res
    fx = np.fft.fftfreq(res)[None, :] * res
    kr = np.rint(np.sqrt(fx * fx + fy * fy)).astype(np.int32)
    k_max_ref = min(res // 2 - 2, max(160, int(round(160 * tile_m))))
    radial = np.zeros(k_max_ref + 1, dtype=np.float64)
    counts = np.zeros(k_max_ref + 1, dtype=np.int64)
    m_ref = kr <= k_max_ref
    np.add.at(radial, kr[m_ref], psd2d[m_ref])
    np.add.at(counts, kr[m_ref], 1)
    radial /= np.maximum(counts, 1)
    bg_lo = min(12 * max(1, int(round(tile_m))), k_max_ref // 4)
    bg_hi = min(120 * max(1, int(round(tile_m))), k_max_ref - 1)
    bg_med = float(np.median(radial[bg_lo:bg_hi]))
    lf_hi = min(11 * max(1, int(round(tile_m))), k_max_ref)
    low_freq_ratio = radial[1:lf_hi] / max(bg_med, 1e-12)
    strat_ks = [k for k in data.get("strat_grids", []) if k <= k_max_ref]
    strat_ratios = {str(k): round(float(radial[k] / max(bg_med, 1e-12)), 2) for k in strat_ks}

    seam_h, ok_h = check_seamlessness("height_mm", h, verbose=verbose)
    seam_r, ok_r = check_seamlessness("roughness", r, verbose=verbose)
    seam_a, ok_a = check_seamlessness("ao", ao, verbose=verbose)

    gates = [
        {"name": "Delesse 2D Coarse >=4.75mm [25.1, 37.6]%", "value": round(global_coarse_pct, 2), "passed": 25.1 <= global_coarse_pct <= 37.6},
        {"name": "Delesse 2D Total Aggregate [40.0, 60.0]%", "value": round(global_agg_pct, 2), "passed": 40.0 <= global_agg_pct <= 60.0},
        {"name": "Physical Air-void ratio global [3.0, 6.0]%", "value": round(global_void_pct, 2), "passed": 3.0 <= global_void_pct <= 6.0},
        {"name": "Air-void 4x4 min/max [2.5, 6.5]%", "value": f"{v_vals.min():.2f}/{v_vals.max():.2f}", "passed": bool(v_vals.min() >= 2.5 and v_vals.max() <= 6.5)},
        {"name": "ISO 13473-1 MPD [0.40, 0.85]mm", "value": round(global_mpd, 3), "passed": 0.40 <= global_mpd <= 0.85},
        {"name": "4x4 MPD CV < 15%", "value": f"{mpd_cv:.2f}%", "passed": mpd_cv < 15.0},
        {"name": "4x4 Coarse >=4.75mm maxDev <= 5.0%", "value": f"{c_max_dev:.2f}%", "passed": c_max_dev <= 5.0},
        {"name": "Skewness R_sk < -0.65", "value": round(r_sk, 3), "passed": r_sk < -0.65},
        {"name": "Seamless wrap (H / R / AO)", "value": "OK" if (ok_h and ok_r and ok_a) else "FAIL", "passed": bool(ok_h and ok_r and ok_a)},
    ]
    n_pass = sum(1 for g in gates if g["passed"])

    if verbose:
        print("\n=== MLIT DG-13 & DELESSE 2D STEREOLOGY AUDIT ===", flush=True)
        print(
            f"Tiers   : 6go_large={t4_pct:.2f}% | 6go_mid={t3_pct:.2f}% | 7go_med={t2_pct:.2f}% | "
            f"coarse_sand={t1_pct:.2f}% | med+fine={med_fine_pct:.2f}% | mortar={global_mastic_pct:.2f}%",
            flush=True,
        )
        print(
            f"Coverage: aggregate={global_agg_pct:.2f}% (coarse>=4.75mm={global_coarse_pct:.2f}%) | "
            f"void(phys h<={VOID_DEPTH_THR_MM:.2f}mm)={global_void_pct:.2f}%",
            flush=True,
        )
        print(f"Height  : Rq={h_std:.3f}mm | max={float(h.max()):.3f}mm | R_sk={r_sk:+.3f} | R_ku={r_ku:.3f}", flush=True)
        print(f"4x4 Core: Coarse=[{c_vals.min():.1f}%, {c_vals.max():.1f}%] (dev={c_max_dev:.2f}%) | Void=[{v_vals.min():.2f}%, {v_vals.max():.2f}%] | MPD=[{m_vals.min():.3f}, {m_vals.max():.3f}]mm (CV={mpd_cv:.2f}%)", flush=True)
        if ce_r is not None:
            print(f"Spatial : Clark-Evans R={ce_r:.3f} (exposed coarse N={n_comp}, meanNN={nn_mean_mm:.2f}mm vs Poisson={nn_exp_mm:.2f}mm)", flush=True)
        print(f"FFT PSD : low-freq ratio=[{low_freq_ratio.min():.2f}, {low_freq_ratio.max():.2f}] | strat_grids={strat_ratios}", flush=True)
        for g in gates:
            tag = "PASS" if g["passed"] else "FAIL"
            print(f"  [{tag}] {g['name']:42s}: {g['value']}", flush=True)
        print(f"Summary : {n_pass}/{len(gates)} gates PASS\n================================================\n", flush=True)

    return {
        "res": res,
        "tile_m": tile_m,
        "mm_per_px": round(mm_per_px, 6),
        "relief_mm": data["relief_mm"],
        "void_depth_threshold_mm": VOID_DEPTH_THR_MM,
        "tiers_pct": {
            "6go_large": round(t4_pct, 2),
            "6go_mid": round(t3_pct, 2),
            "7go_med": round(t2_pct, 2),
            "coarse_sand": round(t1_pct, 2),
            "med_fine": round(med_fine_pct, 2),
            "mortar": round(global_mastic_pct, 2),
        },
        "global_agg_pct": round(global_agg_pct, 2),
        "global_coarse_pct": round(global_coarse_pct, 2),
        "global_void_pct": round(global_void_pct, 2),
        "global_mpd": round(global_mpd, 3),
        "c_max_dev": round(c_max_dev, 2),
        "mpd_cv": round(mpd_cv, 2),
        "r_sk": round(r_sk, 3),
        "r_ku": round(r_ku, 3),
        "rq_mm": round(h_std, 3),
        "h_max_mm": round(float(h.max()), 3),
        "multiscale_coarse": ms_stats,
        "clark_evans": {
            "R": round(ce_r, 3) if ce_r is not None else None,
            "exposed_count": n_comp,
            "mean_nn_mm": round(nn_mean_mm, 2) if nn_mean_mm is not None else None,
            "poisson_nn_mm": round(nn_exp_mm, 2) if nn_exp_mm is not None else None,
        },
        "fft_psd": {
            "low_freq_range": [round(float(low_freq_ratio.min()), 2), round(float(low_freq_ratio.max()), 2)],
            "strat_grid_ratios": strat_ratios,
        },
        "seamless": {"height_mm": seam_h, "roughness": seam_r, "ao": seam_a},
        "cells": cells,
        "gates": gates,
        "gates_passed": n_pass,
        "gates_total": len(gates),
        "fit_info": data.get("fit_info"),
        "pack_stats": data.get("stats"),
        "stage_a_sec": data.get("stage_a_sec"),
    }
