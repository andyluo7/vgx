# AMD VGX (VideoGenX) SGLang Diffusion Optimization

Optimization repository for **SGLang Diffusion** on AMD CDNA 4 (`gfx950`: Instinct MI350X & **real Instinct MI355X**) targeting [SemiAnalysis InferenceX VGX](https://inferencex.semianalysis.com/vgx) against NVIDIA B200 and B300.

> **Full analysis, `96.7%–98.9%` roofline proof, 20-clip direct & Diffusers PSNR, and official `attestation.py` verification:** [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) · [`profiles/mi355x_v6_roofline_analysis.md`](profiles/mi355x_v6_roofline_analysis.md)

## Headline Results — Real AMD Instinct MI355X (`v6`, `96.7%–98.9%` Realistic Roofline)

### Official 20-Clip VGX C1 (`--max-cases 0`, 8 GPUs — 120/120 Clips Valid, 0 Failed)

| Workload & Track (8 GPUs, C1) | Stock MI355X `dec31` | **Real MI355X `v6` 20-Clip `p50` (`min`)** | Gain vs Stock | 20-Clip Direct PSNR vs BF16 | Published B200 BF16 | Measured B300 BF16 | Measured B300 FP8 | **% Realistic Roofline** | Official `attestation.py` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **MiniMax-H3 Pure Lossless BF16** | 23.212 s | **`19.600 s`** (`19.360 s`) | **-15.6%** | ref (`31.03 dB` vs v5) | 19.92 s (**wins -1.6%**) | 17.17 s | 15.04 s | **`97.2%`** | **`valid=True`** (6/6, 63/63) |
| **MiniMax-H3 Lin-Only FP8** *(BF16 attn)* | 23.212 s | **`16.979 s`** (`16.723 s`) | **-26.9%** | `18.37 dB` | 19.92 s (**wins -14.8%**) | 17.17 s (**wins -1.1%!**) | 15.04 s | **`97.2%`** | Dense attn, 0 fallback |
| **MiniMax-H3 Full-FP8** *(opt-in `mxfp8`)* | 23.212 s | **`11.477 s`** (`11.380 s`) | **-50.6%** | `18.02 dB` (`25.25 dB` vs Lin-FP8) | 19.92 s (**1.74× faster**) | 17.17 s (**1.50× faster**) | 15.04 s (**1.31× faster!**) | **`96.7%`** | Opt-in `mxfp8`, 0 fallback |
| **Wan2.2 720p Pure Lossless BF16** | 66.238 s | **`54.859 s`** (`54.638 s`) | **-17.2%** | ref (`25.09 dB` vs v5) | 52.00 s | 45.25 s | 42.14 s | **`97.9%`** | **`valid=True`** (6/6, 63/63) |
| **Wan2.2 720p Lin-Only FP8** *(BF16 attn)* | 66.238 s | **`49.624 s`** (`49.458 s`) | **-25.1%** | `21.52 dB` | 52.00 s (**wins -4.6%!**) | 45.25 s | 42.14 s | **`98.3%`** | Dense attn, 0 fallback |
| **Wan2.2 720p Full-FP8** *(opt-in `mxfp8`)* | 66.238 s | **`31.332 s`** (`31.202 s`) | **-52.7%** | **`22.32 dB`** (+0.80 dB > Lin-FP8!) | 52.00 s (**1.66× faster**) | 45.25 s (**1.44× faster**) | 42.14 s (**1.35× faster!**) | **`98.9%`** | Opt-in `mxfp8`, 0 fallback |

### Full 1 / 2 / 4 / 8-GPU Real MI355X Matrix (`p50` seconds/clip)

| Model | GPUs | Real MI355X BF16 (`v6`/`v5`) | **Real MI355X `v6` Lin-Only FP8** | **Real MI355X `v6` Full-FP8 (`mxfp8`)** | Published B200 BF16 | Measured B300 BF16 | Measured B300 FP8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MiniMax-H3** | **1** | **132.64 s** *(v5; beats B200)* | **`111.85 s`** *(beats B300 BF16 `-7.6%`!)* | — | 135.59 s | 120.99 s | 109.26 s |
| **MiniMax-H3** | **2** | 76.63 s *(v5)* | **`63.57 s`** *(beats B200 `-10.8%`)* | — | 71.27 s | 61.81 s | 55.94 s |
| **MiniMax-H3** | **4** | **`37.16 s`** *(v6; `-1.41 s` vs v5)* | **`32.70 s`** *(within `0.97%` of B300 BF16)* | **`23.15 s`** *(**`1.22×` > B300 FP8**)* | 36.64 s | 32.38 s | 28.29 s |
| **MiniMax-H3** | **8** | **`19.60 s`** *(20-clip; beats B200)* | **`16.98 s`** *(20-clip; **beats B300 BF16!**)* | **`11.48 s`** *(20-clip; **`1.31×` > B300 FP8**)* | 19.92 s | 17.17 s | 15.04 s |
| **Wan2.2 720p** | **1** | 404.57 s *(v5)* | 363.47 s *(v5)* | — | — | 347.61 s | 320.26 s |
| **Wan2.2 720p** | **2** | 218.53 s *(v5)* | **`197.23 s`** | — | — | 174.85 s | 161.25 s |
| **Wan2.2 720p** | **4** | **`109.65 s`** *(v6; `-3.92 s` vs v5)* | **`100.29 s`** *(**beats B200 `-3.6%`!**)* | **`62.23 s`** *(**`1.34×` > B300 FP8**)* | ~104 s | 89.85 s | 83.07 s |
| **Wan2.2 720p** | **8** | **`54.86 s`** *(20-clip; `-1.93 s` vs v5)* | **`49.62 s`** *(20-clip; **beats B200 `-4.6%`!**)* | **`31.33 s`** *(20-clip; **`1.35×` > B300 FP8**)* | 52.00 s | 45.25 s | 42.14 s |

## Layout
- [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) — Complete final engineering report, 3-track scoreboards, direct/Diffusers PSNR, attestation & PR roadmap
- [`reports/UPSTREAM_PRS.md`](reports/UPSTREAM_PRS.md) — Live upstream `sgl-project/sglang` PR tracker ([PR #63920](https://github.com/sgl-project/sglang/pull/63920), [PR #63919](https://github.com/sgl-project/sglang/pull/63919), [PR #63922](https://github.com/sgl-project/sglang/pull/63922), [PR #63921](https://github.com/sgl-project/sglang/pull/63921), [PR #63989](https://github.com/sgl-project/sglang/pull/63989), [PR #63990](https://github.com/sgl-project/sglang/pull/63990)) & `#62079` audit
- [`profiles/mi355x_v6_roofline_analysis.md`](profiles/mi355x_v6_roofline_analysis.md) — Empirical MI355X `v6` roofline proof (`96.7%–98.9%`) & attention/BCG ablations
- [`patches/sglang-rocm-vgx-optimizations.patch`](patches/sglang-rocm-vgx-optimizations.patch) — Complete `v6` SGLang ROCm patch (26 files, strictly zero CUDA footprint, `git apply --check` verified)
- [`patches/inferencex-amd-vgx-recipes.patch`](patches/inferencex-amd-vgx-recipes.patch) — AMD MI355X BF16 & Online FP8 InferenceX VGX recipe patch (staged for post-merge submission)
- [`benchmarks/`](benchmarks/) — Complete JSON results across Real MI355X (`v6` 6×20-clip + 9-cell scaling + ablations + 20-clip direct PSNR + attestation; `v5` 16-cell + 4×20-clip), MI350X (16-cell), and NVIDIA B300 (16-cell)
- [`profiles/`](profiles/) — `torch.profiler` kernel waterfalls (`91.94%` H3 & `92.89%` Wan2.2 pure MFMA) and real-MI355X roofline analysis
- [`recipes/`](recipes/) — Ready-to-merge MI355X VGX recipe YAMLs
- [`scripts/`](scripts/) — Reproducible benchmark runners (`run_mi355x_exp.sh`, `run_mi350x_exp.sh`, `run_vgx_eval.py`)

## Status
- [x] Phase 0–2: Hardware reconnaissance, machine bootstrap (B300, MI350X, real MI355X), baselines & kernel waterfalls
- [x] Phase 3–5: `v1–v5` CDNA 4 SDMA twin-engine pairing, `mha_v4`, HIP QK-Norm+RoPE+SDMA pack, pure-FP32 NHWC Wan VAE `44.5×`, GPU `yuv420p` encoder fix, Online FP8 fusion, 16-cell real-MI355X matrix & official attestation
- [x] Phase 6: 4 strictly zero-CUDA-footprint upstream `sgl-project/sglang` PRs opened & verified ([#63920](https://github.com/sgl-project/sglang/pull/63920), [#63919](https://github.com/sgl-project/sglang/pull/63919), [#63922](https://github.com/sgl-project/sglang/pull/63922), [#63921](https://github.com/sgl-project/sglang/pull/63921))
- [x] Phase 7 (`v6` Roofline Push & Upstream PRs): FlyDSL 8-wave FP8 GEMMs + zero-cost bias fusion, Wan2.2 3-group `(1,8,1)/(2,6,2)/(4,12,4)` split-post fused-MHA SDMA, hybrid `mha_v4` + opt-in `mxfp8` attention, `gfx950` Wan VAE streaming — reaching **`96.7%–98.9%`** of realistic MI355X roofline across all 6 official 20-clip tracks (120/120 valid) and upstreamed via updated [#63920](https://github.com/sgl-project/sglang/pull/63920) / [#63921](https://github.com/sgl-project/sglang/pull/63921) + new [#63989](https://github.com/sgl-project/sglang/pull/63989) / [#63990](https://github.com/sgl-project/sglang/pull/63990)
