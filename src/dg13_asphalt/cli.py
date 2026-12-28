"""Command-line entry point for dg13-asphalt-pbr."""

import argparse
import json
import os
import numpy as np
from PIL import Image

from .audit import run_mlit_audit
from .generator import DEFAULT_TARGETS, derive_normal_periodic, generate_asphalt_pbr
from .preview import save_all_previews


def _linear_to_srgb_u8(rgb):
    x = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.round(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def _export_pbr_maps(data, out_dir, normal_format="gl", save_npy=False):
    os.makedirs(out_dir, exist_ok=True)
    h01 = data["height_01"]
    h_mm = data["height_mm"]
    rough = data["roughness"]
    ao = data["ao"]
    albedo = data["albedo"]

    # 16-bit unsigned grayscale Height PNG (Pillow 13+ infers I;16 from uint16 automatically)
    h16 = np.round(np.clip(h01, 0.0, 1.0) * 65535.0).astype(np.uint16)
    Image.fromarray(h16).save(os.path.join(out_dir, "asphalt_height_16bit.png"))

    # 8-bit tangent-space Normal PNG (OpenGL +Y or DirectX -Y)
    nx, ny, nz = derive_normal_periodic(h_mm, data["mm_per_px"])
    if normal_format == "dx":
        ny = -ny
    n_rgb = np.round(np.clip(np.stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, nz * 0.5 + 0.5], axis=-1), 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(n_rgb, mode="RGB").save(os.path.join(out_dir, "asphalt_normal.png"))

    # Roughness & AO (linear grayscale)
    Image.fromarray(np.round(np.clip(rough, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").save(
        os.path.join(out_dir, "asphalt_roughness.png")
    )
    Image.fromarray(np.round(np.clip(ao, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").save(
        os.path.join(out_dir, "asphalt_ao.png")
    )

    # Albedo (sRGB)
    Image.fromarray(_linear_to_srgb_u8(albedo), mode="RGB").save(os.path.join(out_dir, "asphalt_albedo.png"))

    if save_npy:
        hrm = np.empty((data["res"], data["res"], 3), dtype=np.float32)
        hrm[:, :, 0] = h01
        hrm[:, :, 1] = rough
        hrm[:, :, 2] = ao
        np.save(os.path.join(out_dir, "asphalt_hrm.npy"), hrm)


def build_parser():
    p = argparse.ArgumentParser(
        prog="dg13-asphalt",
        description="Generate seamless Japanese DG-13 crushed-asphalt PBR textures with MLIT/ISO 13473-1 auto-fitting.",
    )
    p.add_argument("--res", type=int, default=1024, help="Output texture resolution (square pixels, default: 1024).")
    p.add_argument("--tile-m", type=float, default=1.0, help="Physical tile period in meters (default: 1.0).")
    p.add_argument("--seed", type=int, default=20261228, help="Deterministic RNG seed (default: 20261228).")
    p.add_argument("--relief-mm", type=float, default=2.60, help="Physical height span in mm for 16-bit normalization (default: 2.60).")
    p.add_argument("--target-mpd", type=float, default=DEFAULT_TARGETS["mpd"], help="Target ISO 13473-1 MPD in mm (default: 0.56).")
    p.add_argument("--target-coarse", type=float, default=DEFAULT_TARGETS["coarse"], help="Target Delesse 2D coarse >=4.75mm area %% (default: 31.0).")
    p.add_argument("--target-med-fine", type=float, default=DEFAULT_TARGETS["med_fine"], help="Target 7go+sand exposed area %% (default: 16.0).")
    p.add_argument("--target-void", type=float, default=DEFAULT_TARGETS["void"], help="Target physical air-void area %% (default: 4.20).")
    p.add_argument("--target-rsk", type=float, default=DEFAULT_TARGETS["r_sk"], help="Target height skewness R_sk (default: -0.72).")
    p.add_argument("--normal-format", choices=("gl", "dx"), default="gl", help="Tangent normal green-channel convention (default: gl).")
    p.add_argument("--out", type=str, default="out", help="Output directory (default: out).")
    p.add_argument("--previews", action="store_true", help="Render 5 diagnostic / 4-state wetness preview PNGs.")
    p.add_argument("--save-npy", action="store_true", help="Also export packed float32 asphalt_hrm.npy (H, R, AO).")
    p.add_argument("--quiet", action="store_true", help="Suppress verbose stage logs.")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    targets = {
        "coarse": args.target_coarse,
        "med_fine": args.target_med_fine,
        "mpd": args.target_mpd,
        "r_sk": args.target_rsk,
        "void": args.target_void,
    }
    verbose = not args.quiet
    data = generate_asphalt_pbr(
        res=args.res,
        tile_m=args.tile_m,
        seed=args.seed,
        relief_mm=args.relief_mm,
        targets=targets,
        verbose=verbose,
    )
    qc = run_mlit_audit(data, verbose=verbose)
    _export_pbr_maps(data, args.out, normal_format=args.normal_format, save_npy=args.save_npy)
    with open(os.path.join(args.out, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2)
    if args.previews:
        save_all_previews(data, qc, args.out, seed=args.seed)
    if verbose:
        print(f"[done] Exported PBR maps + audit_report.json ({qc['gates_passed']}/{qc['gates_total']} PASS) -> {os.path.abspath(args.out)}", flush=True)
    return 0 if qc["gates_passed"] == qc["gates_total"] else 1
