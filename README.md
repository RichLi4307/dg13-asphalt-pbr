# dg13-asphalt-pbr

**English** | **中文说明见下方**

Physically-based procedural **Japanese DG-13 (密粒度アスファルト混合物 13)** crushed-asphalt PBR texture generator with a decoupled **Stage A / Stage B bounded Pareto auto-fitter** calibrated directly against **MLIT / 日本道路協会『舗装施工便覧』**, **Delesse 2D stereology**, and **ISO 13473-1 Mean Profile Depth (MPD)**.

Zero external assets, zero proprietary dependencies — pure `numpy`, `scipy`, and `Pillow` (MIT License).

![18 cm Close-up: Dry / Damp / Thin Film](docs/images/closeup_3states.png)

## Visual Previews

| 4-State Wetness (Dry / Damp / Thin Film / Submerged Puddle) |
| :---: |
| ![4-state wetness](docs/images/wetness_4states.png) |

| 1.0 m × 1.0 m Uniformity & 4×4 MLIT Core Audit |
| :---: |
| ![1m MLIT uniformity audit](docs/images/mlit_uniformity_1m.png) |

| Grazing Perspective (4×4 SSAA, zero macro tiling) |
| :---: |
| ![Grazing perspective](docs/images/grazing_perspective.png) |

## Physical Model (4-Class Non-Binary Architecture)

1. **Class 1 — Interlocking Crushed Skeleton (`stone.py` + `generator.py`)**:
   - Stones are synthesized as 3D half-space cleavage polyhedra (steep flanks, broad gently tilted upper facets, shallow angular V-notch edge chips, zero Gaussian silhouette blur).
   - Normalized by **true JIS A 1102 sieve opening width `W`** (minor 2D PCA span, not major axis `L`), packed in 4 DG-13 tiers (`6号砕石` large/mid, `7号砕石`, `粗目砂`) via periodic jittered stratified blue-noise seeding.
   - Interstitial mortar & bridging crevices are driven strictly by periodic Euclidean Distance Transform (`EDT`) of the stone skeleton — no artificial circular pinhole noise.
2. **Class 2 — Rock Micro-Fracture (`< 1.5 mm`)**:
   - Multi-scale isotropic crystalline fracture ridges, micro-pits, and rim chipping restore crisp discrete specular micro-glints on damp stone crests.
3. **Class 3 — Continuous Non-Binary Exposure & Overlapping Lithology**:
   - Bitumen coating, tire wear, carbon soot, and rainwater sludge collapse into a single continuous exposure curve `E(z)` blended with realistic rock lithology (`40%` basalt, `35%` andesite/gabbro, `18%` diorite/sandstone, `7%` quartz/granite flecks).
4. **Class 4 — Black-Body Cavity AO & Physical Open-Pocket Voids**:
   - 8-azimuth horizon AO coupled with low-albedo interreflection trapping, plus physical open-pocket void detection (`h <= -1.25 mm`, no percentile forcing).

## Why Decoupled Stage A / Stage B?

Packing ~66,000–265,000 angular stones dominates runtime (~90%). By locking the 3 tier height/attribute buffers and periodic EDT once in **Stage A**, **Stage B** runs a bounded 4-parameter `scipy.optimize.minimize(..., method="Powell")` Pareto fitter (`~0.07 s/eval`, `~4 s` total at `1024²`) over:

- `z_mortar_base ∈ [-0.85, -0.45]` mm
- `pocket_dip_scale ∈ [0.55, 1.45]`
- `dz_7go ∈ [0.00, 0.16]` mm
- `dz_sand ∈ [0.00, 0.16]` mm

Switching resolution/tile scale (`1024 / 1.0 m` → `2048 / 2.0 m`) or targeting a new pavement wear profile (`--target-mpd 0.42` vs `0.72`) automatically recalibrates all metrics without manual parameter tweaking.

## Verified Audit Benchmark (`--res 1024 --tile-m 1.0 --seed 20261228`)

| Check | Result | Target / Spec | Status |
| :--- | :---: | :---: | :---: |
| Delesse 2D Coarse (`≥ 4.75 mm`) | **`31.59%`** | `25.1% – 37.6%` | PASS |
| Delesse 2D Total Aggregate | **`45.02%`** | `40.0% – 60.0%` | PASS |
| Physical Air-Void (`h ≤ -1.25 mm`) | **`4.68%`** | `3.0% – 6.0%` | PASS |
| 4×4 Air-Void Min / Max | **`4.24% / 5.29%`** | `2.5% – 6.5%` | PASS |
| ISO 13473-1 MPD (`100 mm` baseline) | **`0.615 mm`** | `0.40 – 0.85 mm` | PASS |
| 4×4 MPD CV | **`1.07%`** | `< 15%` | PASS |
| 4×4 Coarse Max Deviation | **`1.13%`** | `≤ 5.0%` | PASS |
| Roller Skewness `R_sk` | **`-0.688`** | `< -0.65` | PASS |
| Seamless Wrap (`H / R / AO`) | **`OK`** | Periodic continuity | PASS |
| Clark-Evans `R` (exposed coarse, `N=7554`) | **`1.464`** | Hard-core RSA `[1.20, 1.50]` | — |
| FFT Radial PSD (`k=1..10`) | **`[0.43, 1.31]`** | No macro tiling peak | — |

Runtime: Stage A `25.77 s`, Stage B `3.93 s` (`56` evals, `loss: 73.845 → 4.435`).  
Optimal params: `[-0.7256, 0.7582, 0.0827, 0.1164]`.

## Quick Start

```bash
pip install -e .
dg13-asphalt --res 1024 --tile-m 1.0 --seed 20261228 --out out --previews
```

Or without installing:

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m dg13_asphalt --res 2048 --tile-m 2.0 --seed 42 --out out --previews
```

### CLI Options

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--res` | `1024` | Square texture resolution in pixels |
| `--tile-m` | `1.0` | Physical tile period in meters |
| `--seed` | `20261228` | Deterministic RNG seed |
| `--relief-mm` | `2.60` | Physical height span (mm) mapped to `[0, 65535]` |
| `--target-mpd` | `0.56` | Target ISO 13473-1 MPD (mm) |
| `--target-coarse` | `31.0` | Target Delesse 2D coarse `≥ 4.75 mm` area `%` |
| `--target-med-fine` | `16.0` | Target `7号 + 粗目砂` exposed area `%` |
| `--target-void` | `4.20` | Target physical open-pocket void area `%` |
| `--target-rsk` | `-0.72` | Target roller-compacted skewness `R_sk` |
| `--normal-format` | `gl` | Tangent normal green channel (`gl` `+Y` or `dx` `-Y`) |
| `--previews` | `false` | Render 5 diagnostic & 4-state wetness showcase PNGs |
| `--save-npy` | `false` | Also export packed float32 `asphalt_hrm.npy` (`H, R, AO`) |
| `--out` | `out` | Output directory |

### Exported Maps

- `asphalt_height_16bit.png` — 16-bit unsigned grayscale height (`I;16`)
- `asphalt_normal.png` — 8-bit tangent-space normal (`gl` or `dx`)
- `asphalt_roughness.png` — 8-bit linear roughness
- `asphalt_ao.png` — 8-bit physical black-body cavity AO
- `asphalt_albedo.png` — 8-bit sRGB non-binary mineral albedo
- `audit_report.json` — Full quantitative audit, FFT PSD, Clark-Evans `R`, and fitted parameters

---

## 中文说明

`dg13-asphalt-pbr` 是一个纯 Python（仅依赖 `numpy` / `scipy` / `Pillow`，MIT 协议）的**程序化日本 DG-13 密粒度碎石沥青 PBR 贴图生成器**，内置 **Stage A / Stage B 解耦有界拟合器**，可按 **日本 MLIT『舗装施工便覧』**、**Delesse 体视学 2D 露面率** 与 **ISO 13473-1 平均构造深度（MPD）** 自动校准参数，输出严格无缝的 16-bit 高度图、法线、粗糙度、黑体空腔 AO 与非二元矿物反照率。

- **Stage A（仅跑一次）**：生成 144 个 3D 半空间劈裂碎石模板（按 JIS A 1102 真实筛孔短轴 `W` 归一化），四级分层蓝噪声无缝嵌锁投放，并用周期 EDT 自然涌现骨料间缝隙与架桥空隙（无人工圆孔海绵感）。
- **Stage B（`Powell` 4 参数有界帕累托拟合）**：~4 秒（`1024²`）同时锁住粗骨料露面率、中细骨料露面率、ISO MPD、压路机负偏度 `R_sk` 与物理深度空隙率；更换分辨率（如 `2048² / 2.0 m`）或目标磨损度（如新铺 `MPD=0.42` / 老路 `MPD=0.72`）时零手工二次调参。
- **全绿质检**：默认参数 `9/9` 项验收指标全部 `PASS`，暴露粗骨料 `Clark-Evans R = 1.464`（自然硬核 RSA 随机分布），`FFT PSD` 无宏观重复与网格谐波。

## License

[MIT](LICENSE)
