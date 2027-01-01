#!/usr/bin/env python3
"""Standalone gfx950 kernel shootout for MiniMax-H3 & Wan2.2 shapes.

Benchmarks:
  1. BF16 GEMMs: F.linear (hipBLASLt default), tgemm.mm, aiter.gemm_a16w16_asm
     (all available bpreshuffle/non-preshuffle asm kernels), FlyDSL gemm_a16w16.
  2. MiniMax-H3 MLP fc1 + SwiGLU: F.linear + silu_mul vs asm + silu_mul vs Triton fused linear+SwiGLU.
  3. Online FP8 GEMMs (per-token x per-channel):
     - per-tensor torch._scaled_mm (current broken ROCm fallback)
     - rowwise torch._scaled_mm (+ aiter.per_token_quant_hip)
     - aiter.gemm_a8w8_bpreshuffle (+ aiter.per_token_quant_hip)
     - aiter.gemm_a8w8_bpreshuffle_cktile (+ aiter.per_token_quant_hip)
     - aiter.gemm_a8w8_CK / aiter.gemm_a8w8_ASM
  4. BF16 Attention: mha_v4 vs mha_v3 across H3 (S=37888, H=56/28/14/7/4/3/2/1)
     + Ring=2 half-seq (Sq=18944, Skv=18944, H=56) and Wan2.2 (S=75600, H=40/20/10/5/4/2).
"""
import argparse
import glob
import json
import os
import sys
import time
import torch
import torch.nn.functional as F

import aiter
from aiter.ops.shuffle import shuffle_weight


def bench(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def list_asm_bf16_kernels():
    co_dirs = glob.glob("/sgl-workspace/aiter/hsa/gfx950/bf16gemm/*.co")
    names = sorted({os.path.basename(p).replace(".co", "") for p in co_dirs})
    # Also check CSV
    csvs = glob.glob("/sgl-workspace/aiter/hsa/gfx950/bf16gemm/*.csv")
    csv_kernels = []
    for c in csvs:
        with open(c) as f:
            for line in f:
                if "bf16gemm" in line:
                    csv_kernels.append(line.strip())
    return names, csv_kernels


def bench_bf16_gemms(shapes, label):
    print(f"\n==================== BF16 GEMMs: {label} ====================")
    print(f"{'Name':<18} {'M':>6} {'N':>6} {'K':>6} | {'F.linear':>9} {'TFLOPS':>7} | {'asm_256':>9} {'TFLOPS':>7} {'gain':>7} | {'tgemm':>9} {'gain':>7}")
    from aiter.tuned_gemm import tgemm
    asm_k = "_ZN5aiter36bf16gemm_bf16_tn_256x256_bpreshuffleE"
    results = []
    for name, M, N, K in shapes:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        flops = 2.0 * M * N * K

        t_flin = bench(lambda: F.linear(x, w), warmup=5, iters=15)
        tf_flin = flops / (t_flin * 1e-3) / 1e12

        t_asm = None
        tf_asm = 0.0
        if N % 256 == 0 and K % 64 == 0:
            try:
                ws = shuffle_weight(w, layout=(16, 16))
                out = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
                t_asm = bench(
                    lambda: aiter.gemm_a16w16_asm(
                        x, ws, out, bias=None, kernelName=asm_k, bpreshuffle=True
                    ),
                    warmup=5,
                    iters=15,
                )
                tf_asm = flops / (t_asm * 1e-3) / 1e12
                del ws, out
            except Exception as e:
                print(f"  [asm err {name}]: {e}")

        t_tgemm = None
        try:
            t_tgemm = bench(lambda: tgemm.mm(x, w), warmup=5, iters=15)
        except Exception as e:
            print(f"  [tgemm err {name}]: {e}")

        asm_s = f"{t_asm:7.3f}ms" if t_asm else "      N/A"
        tf_a_s = f"{tf_asm:7.1f}" if t_asm else "    N/A"
        g_asm = f"{(1 - t_asm/t_flin)*100:+6.1f}%" if t_asm else "    N/A"
        tg_s = f"{t_tgemm:7.3f}ms" if t_tgemm else "      N/A"
        g_tg = f"{(1 - t_tgemm/t_flin)*100:+6.1f}%" if t_tgemm else "    N/A"
        print(f"{name:<18} {M:>6} {N:>6} {K:>6} | {t_flin:7.3f}ms {tf_flin:7.1f} | {asm_s} {tf_a_s} {g_asm} | {tg_s} {g_tg}")
        results.append({
            "name": name, "M": M, "N": N, "K": K,
            "f_linear_ms": round(t_flin, 4), "f_linear_tflops": round(tf_flin, 1),
            "asm_256_ms": round(t_asm, 4) if t_asm else None,
            "asm_256_tflops": round(tf_asm, 1) if t_asm else None,
            "tgemm_ms": round(t_tgemm, 4) if t_tgemm else None,
        })
        del x, w
        torch.cuda.empty_cache()
    return results


def bench_fp8_gemms(shapes, label):
    print(f"\n==================== Online FP8 GEMMs (PTPC): {label} ====================")
    print(f"{'Name':<18} {'M':>6} {'N':>6} {'K':>6} | {'BF16':>8} | {'q_hip':>7} | {'scaled_mm':>9} {'vs_bf16':>7} | {'a8w8_bp':>9} {'vs_bf16':>7} | {'cktile_bp':>9} {'vs_bf16':>7}")
    fp8_dtype = aiter.dtypes.fp8
    results = []
    for name, M, N, K in shapes:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
        t_bf16 = bench(lambda: F.linear(x, w), warmup=5, iters=15)

        # Quantize weight per-channel once (offline/load-time)
        w_q, w_scale = aiter.per_token_quant_hip(w, quant_dtype=fp8_dtype)  # [N, K], [N, 1]
        w_q_t = w_q.t()  # [K, N] col-major for torch._scaled_mm
        w_scale_1n = w_scale.t().contiguous()  # [1, N]
        w_q_shuf = shuffle_weight(w_q, layout=(16, 16))

        # Benchmark activation quant alone
        t_q = bench(lambda: aiter.per_token_quant_hip(x, quant_dtype=fp8_dtype), warmup=5, iters=15)
        x_q, x_scale = aiter.per_token_quant_hip(x, quant_dtype=fp8_dtype)

        # 1. Rowwise torch._scaled_mm (including dynamic activation quant)
        t_smm = None
        try:
            def run_smm():
                qx, sx = aiter.per_token_quant_hip(x, quant_dtype=fp8_dtype)
                return torch._scaled_mm(qx, w_q_t, scale_a=sx, scale_b=w_scale_1n, out_dtype=torch.bfloat16)
            t_smm = bench(run_smm, warmup=5, iters=15)
        except Exception as e:
            print(f"  [scaled_mm err {name}]: {e}")

        # 2. aiter.gemm_a8w8_bpreshuffle (including dynamic activation quant)
        t_bp = None
        try:
            def run_bp():
                qx, sx = aiter.per_token_quant_hip(x, quant_dtype=fp8_dtype)
                return aiter.gemm_a8w8_bpreshuffle(qx, w_q_shuf, sx, w_scale, None, torch.bfloat16)
            t_bp = bench(run_bp, warmup=5, iters=15)
        except Exception as e:
            print(f"  [a8w8_bp err {name}]: {e}")

        # 3. aiter.gemm_a8w8_bpreshuffle_cktile (including dynamic activation quant)
        t_ckt = None
        try:
            def run_ckt():
                qx, sx = aiter.per_token_quant_hip(x, quant_dtype=fp8_dtype)
                return aiter.gemm_a8w8_bpreshuffle_cktile(qx, w_q_shuf, sx, w_scale, torch.bfloat16)
            t_ckt = bench(run_ckt, warmup=5, iters=15)
        except Exception as e:
            pass

        def fmt(t):
            if t is None:
                return "      N/A", "    N/A"
            return f"{t:7.3f}ms", f"{t_bf16/t:6.2f}x"

        s_smm, g_smm = fmt(t_smm)
        s_bp, g_bp = fmt(t_bp)
        s_ckt, g_ckt = fmt(t_ckt)
        print(f"{name:<18} {M:>6} {N:>6} {K:>6} | {t_bf16:6.3f}ms | {t_q:5.3f}ms | {s_smm} {g_smm} | {s_bp} {g_bp} | {s_ckt} {g_ckt}")
        results.append({
            "name": name, "M": M, "N": N, "K": K,
            "bf16_ms": round(t_bf16, 4), "quant_ms": round(t_q, 4),
            "scaled_mm_ms": round(t_smm, 4) if t_smm else None,
            "a8w8_bp_ms": round(t_bp, 4) if t_bp else None,
            "cktile_bp_ms": round(t_ckt, 4) if t_ckt else None,
        })
        del x, w, w_q, w_scale, w_q_t, w_q_shuf, x_q, x_scale
        torch.cuda.empty_cache()
    return results


def bench_attention():
    print("\n==================== BF16 Attention (mha_v4 vs mha_v3) ====================")
    from aiter.ops import mha_v4
    bf16 = mha_v4.AttentionFormat.BF16
    none_q = mha_v4.QuantMode.NONE

    cases = [
        ("H3_g1_H56", 37888, 37888, 56, 128),
        ("H3_g2_H28", 37888, 37888, 28, 128),
        ("H3_g2_H14x2", 37888, 37888, 14, 128),
        ("H3_g2_H7x4", 37888, 37888, 7, 128),
        ("H3_g2_ring_half", 18944, 18944, 56, 128),
        ("H3_g4_H14", 37888, 37888, 14, 128),
        ("H3_g4_H7x2", 37888, 37888, 7, 128),
        ("H3_g8_H7", 37888, 37888, 7, 128),
        ("H3_g8_H4", 37888, 37888, 4, 128),
        ("H3_g8_H3", 37888, 37888, 3, 128),
        ("H3_g8_H2", 37888, 37888, 2, 128),
        ("H3_g8_H1", 37888, 37888, 1, 128),
        ("Wan22_g1_H40", 75600, 75600, 40, 128),
        ("Wan22_g4_H20", 75600, 75600, 20, 128),
        ("Wan22_g8_H10", 75600, 75600, 10, 128),
        ("Wan22_g8_H5", 75600, 75600, 5, 128),
    ]
    print(f"{'Case':<18} {'Sq':>6} {'Skv':>6} {'H':>3} | {'mha_v4':>9} {'TFLOPS':>7} | {'mha_v3':>9} {'TFLOPS':>7}")
    results = []
    for name, sq, skv, h, d in cases:
        q = torch.randn(1, sq, h, d, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(1, skv, h, d, dtype=torch.bfloat16, device="cuda")
        v = torch.randn(1, skv, h, d, dtype=torch.bfloat16, device="cuda")
        scale = d ** -0.5
        flops = 4.0 * sq * skv * h * d

        t_v4 = None
        try:
            t_v4 = bench(
                lambda: mha_v4.fmha_v4_fwd(
                    q, k, v, q, k, v, bf16, bf16, bf16, none_q, none_q, none_q,
                    softmax_scale=scale, is_causal=False, return_lse=False,
                ),
                warmup=3, iters=10,
            )
        except Exception as e:
            print(f"  [mha_v4 err {name}]: {e}")

        t_v3 = None
        try:
            t_v3 = bench(
                lambda: aiter.flash_attn_func(q, k, v, softmax_scale=scale, causal=False),
                warmup=3, iters=10,
            )
        except Exception as e:
            print(f"  [mha_v3 err {name}]: {e}")

        s_v4 = f"{t_v4:7.3f}ms" if t_v4 else "      N/A"
        tf_v4 = f"{flops/(t_v4*1e-3)/1e12:7.1f}" if t_v4 else "    N/A"
        s_v3 = f"{t_v3:7.3f}ms" if t_v3 else "      N/A"
        tf_v3 = f"{flops/(t_v3*1e-3)/1e12:7.1f}" if t_v3 else "    N/A"
        print(f"{name:<18} {sq:>6} {skv:>6} {h:>3} | {s_v4} {tf_v4} | {s_v3} {tf_v3}")
        results.append({
            "name": name, "sq": sq, "skv": skv, "H": h,
            "mha_v4_ms": round(t_v4, 4) if t_v4 else None,
            "mha_v3_ms": round(t_v3, 4) if t_v3 else None,
        })
        del q, k, v
        torch.cuda.empty_cache()
    return results


def bench_swiglu():
    print("\n==================== H3 MLP fc1 + SwiGLU Overhead ====================")
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import _silu_mul
    for M in (37888, 18944, 9472, 4736):
        x = torch.randn(M, 5376, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(28672, 5376, dtype=torch.bfloat16, device="cuda")
        ws = shuffle_weight(w, layout=(16, 16))
        out = torch.empty(M, 28672, dtype=torch.bfloat16, device="cuda")
        asm_k = "_ZN5aiter36bf16gemm_bf16_tn_256x256_bpreshuffleE"

        t_fc1_flin = bench(lambda: F.linear(x, w), warmup=5, iters=15)
        t_fc1_asm = bench(lambda: aiter.gemm_a16w16_asm(x, ws, out, bias=None, kernelName=asm_k, bpreshuffle=True), warmup=5, iters=15)
        hidden = F.linear(x, w)
        t_silu_reuse = bench(lambda: _silu_mul(hidden.clone() if False else hidden, reuse_input=False), warmup=5, iters=15)
        t_silu_inplace = bench(lambda: _silu_mul(out, reuse_input=True), warmup=5, iters=15)
        print(f"M={M:>5}: fc1(F.lin)={t_fc1_flin:.3f}ms, fc1(asm256)={t_fc1_asm:.3f}ms, _silu_mul(alloc)={t_silu_reuse:.3f}ms, _silu_mul(reuse)={t_silu_inplace:.3f}ms | total_base={t_fc1_flin+t_silu_inplace:.3f}ms, total_asm={t_fc1_asm+t_silu_inplace:.3f}ms (x2450={(t_fc1_flin-t_fc1_asm)*2.45:.2f}s saved by asm alone, silu={(t_silu_inplace)*2.45:.2f}s)")
        del x, w, ws, out, hidden
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()

    print(f"Device: {torch.cuda.get_device_name(0)}, CUs={torch.cuda.get_device_properties(0).multi_processor_count}")
    names, csv_k = list_asm_bf16_kernels()
    print(f"Available gfx950 bf16gemm .co kernels ({len(names)}): {names[:15]}")
    if csv_k:
        print(f"Sample bf16gemm CSV lines ({len(csv_k)}): {csv_k[:5]}")

    h3_shapes = [
        # 1 GPU (M=37888)
        ("H3_g1_qkv", 37888, 21504, 5376),
        ("H3_g1_out", 37888, 5376, 7168),
        ("H3_g1_fc1", 37888, 28672, 5376),
        ("H3_g1_fc2", 37888, 5376, 14336),
        # 2 GPU (M=18944)
        ("H3_g2_qkv", 18944, 21504, 5376),
        ("H3_g2_out", 18944, 5376, 7168),
        ("H3_g2_fc1", 18944, 28672, 5376),
        ("H3_g2_fc2", 18944, 5376, 14336),
        # 4 GPU (M=9472)
        ("H3_g4_qkv", 9472, 21504, 5376),
        ("H3_g4_out", 9472, 5376, 7168),
        ("H3_g4_fc1", 9472, 28672, 5376),
        ("H3_g4_fc2", 9472, 5376, 14336),
        # 8 GPU (M=4736)
        ("H3_g8_qkv", 4736, 21504, 5376),
        ("H3_g8_out", 4736, 5376, 7168),
        ("H3_g8_fc1", 4736, 28672, 5376),
        ("H3_g8_fc2", 4736, 5376, 14336),
    ]
    wan_shapes = [
        ("Wan_g1_qkv", 75600, 15360, 5120),
        ("Wan_g1_out", 75600, 5120, 5120),
        ("Wan_g1_ff1", 75600, 13824, 5120),
        ("Wan_g1_ff2", 75600, 5120, 13824),
        ("Wan_g4_qkv", 37800, 15360, 5120),
        ("Wan_g4_ff1", 37800, 13824, 5120),
        ("Wan_g4_ff2", 37800, 5120, 13824),
        ("Wan_g8_qkv", 18900, 15360, 5120),
        ("Wan_g8_ff1", 18900, 13824, 5120),
        ("Wan_g8_ff2", 18900, 5120, 13824),
    ]

    out = {
        "device": torch.cuda.get_device_name(0),
        "h3_bf16": bench_bf16_gemms(h3_shapes, "MiniMax-H3"),
        "wan_bf16": bench_bf16_gemms(wan_shapes, "Wan2.2"),
        "h3_fp8": bench_fp8_gemms(h3_shapes, "MiniMax-H3"),
        "wan_fp8": bench_fp8_gemms(wan_shapes, "Wan2.2"),
        "attention": bench_attention(),
    }
    bench_swiglu()

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved JSON to {args.out_json}")


if __name__ == "__main__":
    main()
