#!/usr/bin/env python3
"""GB300 Pack 1 (`gb01..gb15`) Competitor Harness: Triton 3.7.1 (Bar A) + PyTorch 2.13 (Bar B).

Runs on NVIDIA GB300 (`sm_103a`) using `python3`.
Uses the exact same deterministic bit-identical inputs, `256 MiB` L2 cache scrub before every launch,
10 warmup + 50 CUDA hardware-event median timing, and numerical accuracy verification as `host_p1.gl`
and `cuda_p1.cu`.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import torch
import torch.nn.functional as F
import triton
import triton.language as tl


# ===========================================================================
# Triton 3.7.1 Kernels (Clean Idiomatic Triton for all 10 unique problems)
# ===========================================================================

@triton.jit
def tr_softmax_kernel(x_ptr, y_ptr, stride, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=-float("inf"))
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    den = tl.sum(num, axis=0)
    tl.store(y_ptr + row * stride + offs, num / den, mask=mask)


@triton.jit
def tr_layernorm_kernel(x_ptr, g_ptr, b_ptr, y_ptr, stride, eps, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=0.0)
    mean = tl.sum(x, axis=0) / N
    dx = tl.where(mask, x - mean, 0.0)
    var = tl.sum(dx * dx, axis=0) / N
    inv_std = tl.rsqrt(var + eps)
    g = tl.load(g_ptr + offs, mask=mask, other=1.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(y_ptr + row * stride + offs, dx * inv_std * g + b, mask=mask)


@triton.jit
def tr_gemv_kernel(a_ptr, x_ptr, y_ptr, M, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rm = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(a_ptr + rm[:, None] * K + rk[None, :])
        xv = tl.load(x_ptr + rk)
        acc += tl.sum(a * xv[None, :], axis=1)
    tl.store(y_ptr + rm, acc, mask=rm < M)


@triton.jit
def tr_transpose_kernel(a_ptr, b_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid_x = tl.program_id(0)
    pid_y = tl.program_id(1)
    r = pid_y * BLOCK + tl.arange(0, BLOCK)
    c = pid_x * BLOCK + tl.arange(0, BLOCK)
    tile = tl.load(a_ptr + r[:, None] * N + c[None, :])
    tl.store(b_ptr + c[:, None] * N + r[None, :], tl.trans(tile))


@triton.jit
def tr_histogram_kernel(x_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    vals = tl.load(x_ptr + offs, mask=offs < N, other=0) & 255
    hist = tl.histogram(vals, 256)
    bins = tl.arange(0, 256)
    tl.atomic_add(out_ptr + bins, hist)


@triton.jit
def tr_stencil2d_kernel(in_ptr, out_ptr, N: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    idx = r[:, None] * N + c[None, :]
    center = tl.load(in_ptr + idx)
    interior = (r[:, None] > 0) & (r[:, None] < N - 1) & (c[None, :] > 0) & (c[None, :] < N - 1)
    up = tl.load(in_ptr + idx - N, mask=interior, other=0.0)
    dn = tl.load(in_ptr + idx + N, mask=interior, other=0.0)
    lt = tl.load(in_ptr + idx - 1, mask=interior, other=0.0)
    rt = tl.load(in_ptr + idx + 1, mask=interior, other=0.0)
    avg = 0.2 * (center + up + dn + lt + rt)
    tl.store(out_ptr + idx, tl.where(interior, avg, center))


@triton.jit
def tr_scan_kernel(in_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(in_ptr + row * N + offs)
    y = tl.cumsum(x, axis=0)
    tl.store(out_ptr + row * N + offs, y)


@triton.jit
def tr_gelu_clamp_kernel(in_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(in_ptr + offs, mask=offs < N, other=0.0)
    z = 0.7978845608 * (x + 0.044715 * x * x * x)
    # exact tanh via exp(-2|z|) or libdevice
    az = tl.abs(z)
    e = tl.exp(-2.0 * az)
    t_abs = (1.0 - e) / (1.0 + e)
    t = tl.where(z < 0.0, -t_abs, t_abs)
    g = 0.5 * x * (1.0 + t)
    g_clamped = tl.minimum(tl.maximum(g, -0.2), 3.0)
    y = tl.where(x <= -3.0, 0.0, tl.where(x >= 3.0, 3.0, g_clamped))
    tl.store(out_ptr + offs, y, mask=offs < N)


@triton.jit
def tr_absmax_int8_kernel(x_ptr, q_ptr, s_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = tl.load(x_ptr + row * N + offs)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.where(amax > 1e-8, amax / 127.0, 1e-8)
    inv_scale = tl.where(amax > 1e-8, 127.0 / amax, 0.0)
    tl.store(s_ptr + row, scale)
    qf = tl.minimum(tl.maximum(x * inv_scale, -127.0), 127.0)
    ub = tl.floor(qf + 127.5).to(tl.uint32)
    qb = (ub - 127) & 255
    # Pack 4 bytes into 512 u32 words
    qb4 = tl.reshape(qb, (BLOCK // 4, 4))
    b0, b1, b2, b3 = tl.split(tl.reshape(qb4, (BLOCK // 4, 2, 2)))  # fallback below


@triton.jit
def tr_absmax_int8_pack_kernel(x_ptr, q_ptr, s_ptr, N: tl.constexpr, G: tl.constexpr):
    row = tl.program_id(0)
    g = tl.arange(0, G)
    base = row * N + g * 4
    x0 = tl.load(x_ptr + base)
    x1 = tl.load(x_ptr + base + 1)
    x2 = tl.load(x_ptr + base + 2)
    x3 = tl.load(x_ptr + base + 3)
    m01 = tl.maximum(tl.abs(x0), tl.abs(x1))
    m23 = tl.maximum(tl.abs(x2), tl.abs(x3))
    amax = tl.max(tl.maximum(m01, m23), axis=0)
    scale = tl.where(amax > 1e-8, amax / 127.0, 1e-8)
    inv_scale = tl.where(amax > 1e-8, 127.0 / amax, 0.0)
    tl.store(s_ptr + row, scale)
    b0 = (tl.floor(tl.minimum(tl.maximum(x0 * inv_scale, -127.0), 127.0) + 127.5).to(tl.uint32) - 127) & 255
    b1 = (tl.floor(tl.minimum(tl.maximum(x1 * inv_scale, -127.0), 127.0) + 127.5).to(tl.uint32) - 127) & 255
    b2 = (tl.floor(tl.minimum(tl.maximum(x2 * inv_scale, -127.0), 127.0) + 127.5).to(tl.uint32) - 127) & 255
    b3 = (tl.floor(tl.minimum(tl.maximum(x3 * inv_scale, -127.0), 127.0) + 127.5).to(tl.uint32) - 127) & 255
    packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    tl.store(q_ptr + row * G + g, packed)


@triton.jit
def tr_bmm32_kernel(a_ptr, b_ptr, c_ptr, M: tl.constexpr):
    batch = tl.program_id(0)
    base = batch * M * M
    r = tl.arange(0, M)
    c = tl.arange(0, M)
    a = tl.load(a_ptr + base + r[:, None] * M + c[None, :])
    b = tl.load(b_ptr + base + r[:, None] * M + c[None, :])
    out = tl.dot(a, b, input_precision="ieee")
    tl.store(c_ptr + base + r[:, None] * M + c[None, :], out)


# ===========================================================================
# Timing & Deterministic Input Helpers
# ===========================================================================

def time_fn(fn, l2_scrub: torch.Tensor) -> float:
    for _ in range(10):
        l2_scrub.zero_()
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(50):
        l2_scrub.zero_()
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        samples.append(ev0.elapsed_time(ev1))
    return statistics.median(samples)


def det_f32_gpu(n: int, mul: int, add: int, mod: int, scale: float, bias: float) -> torch.Tensor:
    idx = torch.arange(n, dtype=torch.int64, device="cuda")
    # Unsigned 64-bit modulo matching C/Godel (idx < 67M, mul < 3.3e9 -> idx*mul fits in signed int64 up to 2.2e17 < 9.2e18!)
    r = ((idx * mul + add) % mod).to(torch.float32)
    return r * scale + bias


def main() -> None:
    torch.cuda.init()
    # Disable TF32 so PyTorch float32 GEMV/BMM matches IEEE FP32 references accurately
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    l2_scrub = torch.empty(67108864, dtype=torch.int32, device="cuda")  # 256 MiB > 129 MiB L2

    x_norm = det_f32_gpu(16384 * 2048, 1315423911, 2654435761, 1024, 0.005859375, -3.0).view(16384, 2048)
    gamma = det_f32_gpu(2048, 7919, 104729, 256, 0.00390625, 0.5)
    beta = det_f32_gpu(2048, 6151, 98317, 256, 0.001953125, -0.25)
    mat_a = det_f32_gpu(67108864, 2654435761, 1013904223, 256, 0.0009765625, -0.125)
    vec_x = det_f32_gpu(8192, 2246822519, 3266489917, 256, 0.0009765625, -0.125)
    mat_b = det_f32_gpu(4194304, 3266489917, 668265263, 256, 0.0009765625, -0.125).view(4096, 32, 32)
    x_gelu = det_f32_gpu(67108864, 1315423911, 2654435761, 1024, 0.0078125, -4.0)

    idx64 = torch.arange(67108864, dtype=torch.int64, device="cuda")
    hist_in = (((idx64 * 2654435761 + 1013904223) >> 16) & 255).to(torch.int32)

    out_f = torch.empty(67108864, dtype=torch.float32, device="cuda")
    out_u = torch.empty(8388608, dtype=torch.int32, device="cuda")
    out_s = torch.empty(16384, dtype=torch.float32, device="cuda")

    results = {}

    def record(problem: str, nbytes: float, tr_ms: float, tr_err: float, pt_ms: float, pt_err: float):
        results[problem] = {
            "bytes": int(nbytes),
            "triton_us": round(tr_ms * 1000.0, 2),
            "triton_bw_gbs": round((nbytes * 1e-6) / tr_ms, 2),
            "triton_max_err": round(tr_err, 6),
            "pytorch_us": round(pt_ms * 1000.0, 2),
            "pytorch_bw_gbs": round((nbytes * 1e-6) / pt_ms, 2),
            "pytorch_max_err": round(pt_err, 6),
        }

    # 1. Softmax [16384, 2048] (gb01 & gb11)
    y_pt_sm = torch.softmax(x_norm, dim=-1)
    pt_ms = time_fn(lambda: torch.softmax(x_norm, dim=-1), l2_scrub)
    y_tr = out_f[:16384 * 2048].view(16384, 2048)
    tr_ms = time_fn(lambda: tr_softmax_kernel[(16384,)](x_norm, y_tr, 2048, N=2048, BLOCK=2048, num_warps=8), l2_scrub)
    tr_err = float((y_tr - y_pt_sm).abs().max().item())
    record("row_softmax", 268435456.0, tr_ms, tr_err, pt_ms, 0.0)

    # 2. LayerNorm + Affine [16384, 2048] (gb02 & gb12)
    y_pt_ln = F.layer_norm(x_norm, (2048,), gamma, beta, 1e-5)
    pt_ms = time_fn(lambda: F.layer_norm(x_norm, (2048,), gamma, beta, 1e-5), l2_scrub)
    tr_ms = time_fn(lambda: tr_layernorm_kernel[(16384,)](x_norm, gamma, beta, y_tr, 2048, 1e-5, N=2048, BLOCK=2048, num_warps=8), l2_scrub)
    tr_err = float((y_tr - y_pt_ln).abs().max().item())
    record("layernorm_affine", 268451840.0, tr_ms, tr_err, pt_ms, 0.0)

    # 3. Dense GEMV [8192, 8192] (gb03 & gb13)
    mat_a2d = mat_a.view(8192, 8192)
    y_pt_mv = torch.mv(mat_a2d, vec_x)
    pt_ms = time_fn(lambda: torch.mv(mat_a2d, vec_x), l2_scrub)
    y_tr_mv = out_f[:8192]
    tr_ms = time_fn(lambda: tr_gemv_kernel[(8192 // 8,)](mat_a2d, vec_x, y_tr_mv, 8192, K=8192, BLOCK_M=8, BLOCK_K=256, num_warps=4), l2_scrub)
    tr_err = float((y_tr_mv - y_pt_mv).abs().max().item())
    record("dense_gemv", 268500992.0, tr_ms, tr_err, pt_ms, 0.0)

    # 4. Matrix Transpose [8192, 8192] (gb04 & gb14)
    y_pt_tr = mat_a2d.T.contiguous()
    pt_ms = time_fn(lambda: mat_a2d.T.contiguous(), l2_scrub)
    y_tr_t = out_f.view(8192, 8192)
    tr_ms = time_fn(lambda: tr_transpose_kernel[(8192 // 64, 8192 // 64)](mat_a2d, y_tr_t, N=8192, BLOCK=64, num_warps=8), l2_scrub)
    tr_err = float((y_tr_t - y_pt_tr).abs().max().item())
    record("matrix_transpose", 536870912.0, tr_ms, tr_err, pt_ms, 0.0)

    # 5. Histogram256 [67108864] -> 256 (gb05 & gb15)
    y_pt_h = torch.bincount(hist_in, minlength=256)
    pt_ms = time_fn(lambda: torch.bincount(hist_in, minlength=256), l2_scrub)
    hist_out = out_u[:256]
    def run_tr_hist():
        hist_out.zero_()
        tr_histogram_kernel[(67108864 // 8192,)](hist_in, hist_out, N=67108864, BLOCK=8192, num_warps=8)
    tr_ms = time_fn(run_tr_hist, l2_scrub)
    tr_err = float((hist_out.to(torch.int64) - y_pt_h).abs().max().item())
    record("histogram256", 268436480.0, tr_ms, tr_err, pt_ms, 0.0)

    # 6. Stencil 2D 5-pt [4096, 4096] (gb06)
    img = mat_a[:4096 * 4096].view(4096, 4096)
    def run_pt_stencil():
        o = img.clone()
        o[1:-1, 1:-1] = 0.2 * (img[1:-1, 1:-1] + img[:-2, 1:-1] + img[2:, 1:-1] + img[1:-1, :-2] + img[1:-1, 2:])
        return o
    y_pt_st = run_pt_stencil()
    pt_ms = time_fn(run_pt_stencil, l2_scrub)
    y_tr_st = out_f[:4096 * 4096].view(4096, 4096)
    tr_ms = time_fn(lambda: tr_stencil2d_kernel[(4096 // 64, 4096 // 16)](img, y_tr_st, N=4096, BLOCK_R=16, BLOCK_C=64, num_warps=4), l2_scrub)
    tr_err = float((y_tr_st - y_pt_st).abs().max().item())
    record("stencil2d_5pt", 134217728.0, tr_ms, tr_err, pt_ms, 0.0)

    # 7. Inclusive Scan [16384, 1024] (gb07)
    scan_in = mat_a[:16384 * 1024].view(16384, 1024)
    y_pt_sc = torch.cumsum(scan_in, dim=-1)
    pt_ms = time_fn(lambda: torch.cumsum(scan_in, dim=-1), l2_scrub)
    y_tr_sc = out_f[:16384 * 1024].view(16384, 1024)
    tr_ms = time_fn(lambda: tr_scan_kernel[(16384,)](scan_in, y_tr_sc, N=1024, BLOCK=1024, num_warps=8), l2_scrub)
    tr_err = float((y_tr_sc - y_pt_sc).abs().max().item())
    record("inclusive_scan", 134217728.0, tr_ms, tr_err, pt_ms, 0.0)

    # 8. Branchy GeLU + Clamp [67108864] (gb08)
    def run_pt_gelu():
        g = F.gelu(x_gelu, approximate="tanh").clamp(-0.2, 3.0)
        return torch.where(x_gelu <= -3.0, torch.zeros_like(x_gelu), torch.where(x_gelu >= 3.0, torch.full_like(x_gelu, 3.0), g))
    y_pt_g = run_pt_gelu()
    pt_ms = time_fn(run_pt_gelu, l2_scrub)
    tr_ms = time_fn(lambda: tr_gelu_clamp_kernel[(67108864 // 1024,)](x_gelu, out_f, N=67108864, BLOCK=1024, num_warps=8), l2_scrub)
    tr_err = float((out_f - y_pt_g).abs().max().item())
    record("branchy_gelu_clamp", 536870912.0, tr_ms, tr_err, pt_ms, 0.0)

    # 9. Absmax INT8x4 Quant [16384, 2048] (gb09)
    def run_pt_quant():
        amax = x_norm.abs().amax(dim=-1)
        scale = torch.where(amax > 1e-8, amax / 127.0, torch.full_like(amax, 1e-8))
        inv = torch.where(amax > 1e-8, 127.0 / amax, torch.zeros_like(amax))
        qf = (x_norm * inv[:, None]).clamp(-127.0, 127.0)
        q8 = (torch.floor(qf + 127.5).to(torch.int32) - 127).to(torch.int8)
        return q8.view(torch.int32), scale
    y_pt_q, y_pt_qs = run_pt_quant()
    pt_ms = time_fn(run_pt_quant, l2_scrub)
    tr_ms = time_fn(lambda: tr_absmax_int8_pack_kernel[(16384,)](x_norm, out_u, out_s, N=2048, G=512, num_warps=8), l2_scrub)
    s_err = float((out_s - y_pt_qs).abs().max().item())
    q_tr_i8 = out_u.view(torch.int8).view(16384, 2048)
    q_pt_i8 = y_pt_q.view(torch.int8).view(16384, 2048)
    q_diff = int((q_tr_i8.to(torch.int32) - q_pt_i8.to(torch.int32)).abs().max().item())
    tr_err = s_err if q_diff <= 1 else float(q_diff)
    record("absmax_int8_quant", 167837696.0, tr_ms, tr_err, pt_ms, 0.0)

    # 10. Batched 32x32 Matmul [4096, 32, 32] (gb10)
    a_bmm = mat_a[:4194304].view(4096, 32, 32)
    y_pt_bmm = torch.bmm(a_bmm, mat_b)
    pt_ms = time_fn(lambda: torch.bmm(a_bmm, mat_b), l2_scrub)
    y_tr_bmm = out_f[:4194304].view(4096, 32, 32)
    tr_ms = time_fn(lambda: tr_bmm32_kernel[(4096,)](a_bmm, mat_b, y_tr_bmm, M=32, num_warps=4), l2_scrub)
    tr_err = float((y_tr_bmm - y_pt_bmm).abs().max().item())
    record("batched_matmul32", 50331648.0, tr_ms, tr_err, pt_ms, 0.0)

    print("COMPETITORS_JSON=" + json.dumps(results))


if __name__ == "__main__":
    main()
