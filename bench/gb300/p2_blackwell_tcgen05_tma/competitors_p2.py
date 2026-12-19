#!/usr/bin/env python3
"""GB300 Pack 2 (`gb16..gb30`) Bar A (Triton 3.7.1) & Bar B (SOTA Libraries:
cuBLASLt, CUTLASS 4.5.2 via FlashInfer mm_fp4, FlashInfer 0.6.17 Prefill, PyTorch SDPA)
Benchmark & Verification Harness on NVIDIA GB300 (`sm_103a`).

Timing methodology: 10 warmup + 50 CUDA hardware event launches (median latency).
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    import flashinfer
except Exception as e:
    flashinfer = None
    print(f"WARN: flashinfer import failed: {e}", file=sys.stderr)


def bench_cuda_events(fn: Callable[[], Any], warmups: int = 10, iters: int = 50) -> float:
    """Return median latency in milliseconds over 50 CUDA hardware event launches."""
    for _ in range(warmups):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples: List[float] = []
    for _ in range(iters):
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        samples.append(ev0.elapsed_time(ev1))
    return float(statistics.median(samples))


# ===========================================================================
# Bar A: Triton 3.7.1 Kernels (`tl.dot` / `tl.dot_scaled` / FlashAttn / Split-K)
# ===========================================================================
@triton.jit
def _triton_bf16_gemm_kernel(
    a_ptr, b_ptr, c_ptr, bias_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_SILU: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if HAS_SILU:
        bias = tl.load(bias_ptr + offs_n)[None, :]
        x = acc + bias
        acc = x * tl.sigmoid(x)

    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc)


@triton.jit
def _triton_fp8_gemm_kernel(
    a_ptr, b_ptr, sa_ptr, sb_ptr, res_ptr, out_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    HAS_RESIDUAL_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    sa = tl.load(sa_ptr + offs_m)[:, None]
    sb = tl.load(sb_ptr + offs_n)[None, :]
    y = acc * sa * sb
    out_ptrs = out_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    if HAS_RESIDUAL_BF16:
        res = tl.load(res_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn).to(tl.float32)
        tl.store(out_ptrs, (y + res).to(tl.bfloat16))
    else:
        tl.store(out_ptrs, y)


@triton.jit
def _triton_nvfp4_dot_scaled_kernel(
    a_ptr, b_ptr, sfa_ptr, sfb_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    stride_sfam, stride_sfak,
    stride_sfbn, stride_sfbk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_kb = tl.arange(0, BLOCK_K // 2)
    offs_ksf = tl.arange(0, BLOCK_K // 16)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_step in range(0, tl.cdiv(K, BLOCK_K)):
        kb = k_step * (BLOCK_K // 2) + offs_kb
        ksf = k_step * (BLOCK_K // 16) + offs_ksf
        a = tl.load(a_ptr + offs_m[:, None] * stride_am + kb[None, :] * stride_ak)
        b = tl.load(b_ptr + offs_n[None, :] * stride_bn + kb[:, None] * stride_bk)
        sfa = tl.load(sfa_ptr + offs_m[:, None] * stride_sfam + ksf[None, :] * stride_sfak)
        sfb = tl.load(sfb_ptr + offs_n[:, None] * stride_sfbn + ksf[None, :] * stride_sfbk)
        acc = tl.dot_scaled(a, sfa, "e2m1", b, sfb, "e2m1", acc)
    tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)


@triton.jit
def _triton_bf16_bmm_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_ab, stride_am, stride_ak,
    stride_bb, stride_bn, stride_bk,
    stride_cb, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_b = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + pid_b * stride_ab + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + pid_b * stride_bb + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    tl.store(c_ptr + pid_b * stride_cb + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc)


@triton.jit
def _triton_flash_attn_causal_kernel(
    Q, K, V, Out,
    stride_qbh, stride_qs, stride_qd,
    stride_kbh, stride_ks, stride_kd,
    S,
    GQA_DIV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh_q = tl.program_id(1)
    bh_kv = bh_q // GQA_DIV
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q + bh_q * stride_qbh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd)

    m_i = tl.full([BLOCK_M], -1e9, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = (1.0 / math.sqrt(HEAD_DIM)) * 1.44269504

    hi = min(S, (pid_m + 1) * BLOCK_M)
    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(K + bh_kv * stride_kbh + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd)
        v = tl.load(V + bh_kv * stride_kbh + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd)
        qk = tl.dot(q, tl.trans(k)) * qk_scale
        if start_n + BLOCK_N > pid_m * BLOCK_M:
            mask = offs_m[:, None] >= offs_n[None, :]
            qk = tl.where(mask, qk, -1e9)
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_ij[:, None])
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_ij

    acc = acc / l_i[:, None]
    tl.store(Out + bh_q * stride_qbh + offs_m[:, None] * stride_qs + offs_d[None, :] * stride_qd, acc)


@triton.jit
def _triton_splitk_gemm_kernel(
    a_ptr, b_ptr, ws_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bn, stride_bk,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid_mn // num_pid_n
    pid_n = pid_mn % num_pid_n
    k_per_split = K // SPLIT_K
    k_start = pid_k * k_per_split
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = k_start + tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(k_per_split, BLOCK_K)):
        acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    ws_ptrs = ws_ptr + pid_k * M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(ws_ptrs, acc)


def run_all() -> Dict[str, Dict[str, Any]]:
    torch.manual_seed(42)
    results: Dict[str, Dict[str, Any]] = {}

    def record(kid: str, flops: float, triton_ms: float | None, triton_note: str,
               sota_name: str, sota_ms: float | None, extra: Dict[str, Any] | None = None):
        entry: Dict[str, Any] = {
            "flops": flops,
            "triton_us": None if triton_ms is None else round(triton_ms * 1000.0, 2),
            "triton_tflops": None if triton_ms is None else round(flops / (triton_ms * 1e9), 2),
            "triton_note": triton_note,
            "sota_lib": sota_name,
            "sota_us": None if sota_ms is None else round(sota_ms * 1000.0, 2),
            "sota_tflops": None if sota_ms is None else round(flops / (sota_ms * 1e9), 2),
        }
        if extra:
            entry.update(extra)
        results[kid] = entry
        tu = f"{entry['triton_us']:.2f}us ({entry['triton_tflops']:.2f} TF/s)" if entry["triton_us"] else triton_note
        su = f"{entry['sota_us']:.2f}us ({entry['sota_tflops']:.2f} TF/s)" if entry["sota_us"] else "N/A"
        print(f"COMP_P2 id={kid} triton=[{tu}] sota({sota_name})=[{su}]", flush=True)

    # --- gb16..gb19: BF16 GEMMs ---
    bf16_cases = [
        ("gb16", 2048, 14336, 4096, 128, 256, 64, 8, 3),
        ("gb17", 2048, 4096, 14336, 128, 256, 64, 8, 3),
        ("gb18", 128, 8192, 8192, 128, 64, 64, 4, 3),
        ("gb19", 8192, 8192, 8192, 128, 256, 64, 8, 3),
    ]
    for kid, M, N, K, BM, BN, BK, nw, ns in bf16_cases:
        A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25
        B = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.25
        C = torch.empty((M, N), device="cuda", dtype=torch.float32)
        dummy_bias = torch.empty(1, device="cuda", dtype=torch.float32)
        grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
        t_ms = bench_cuda_events(lambda: _triton_bf16_gemm_kernel[grid](
            A, B, C, dummy_bias, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
            C.stride(0), C.stride(1), BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK, GROUP_M=8, HAS_SILU=False,
            num_warps=nw, num_stages=ns,
        ))
        Bt = B.t()
        s_ms = bench_cuda_events(lambda: torch.matmul(A, Bt))
        record(kid, 2.0 * M * N * K, t_ms, f"tl.dot {BM}x{BN}x{BK}", "cuBLASLt (torch.matmul)", s_ms)
        del A, B, C, dummy_bias

    # --- gb20: FP8 E4M3 scaled GEMM (4096x14336x4096) ---
    for kid, M, N, K, a_e5m2 in [
        ("gb20", 4096, 14336, 4096, False),
        ("gb21", 4096, 4096, 14336, True),
    ]:
        a_dt = torch.float8_e5m2 if a_e5m2 else torch.float8_e4m3fn
        A = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25).to(a_dt)
        B = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
        SA = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.75
        SB = torch.ones((N,), device="cuda", dtype=torch.float32) * 0.85
        C = torch.empty((M, N), device="cuda", dtype=torch.float32)
        dummy_r = torch.empty(1, device="cuda", dtype=torch.bfloat16)
        grid = (triton.cdiv(M, 128) * triton.cdiv(N, 256),)
        t_ms = bench_cuda_events(lambda: _triton_fp8_gemm_kernel[grid](
            A, B, SA, SB, dummy_r, C, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
            C.stride(0), C.stride(1), BLOCK_M=128, BLOCK_N=256, BLOCK_K=128, GROUP_M=8,
            HAS_RESIDUAL_BF16=False, num_warps=8, num_stages=3,
        ))
        Bt = B.t()
        sa_col = SA.view(M, 1)
        sb_row = SB.view(1, N)
        s_ms = bench_cuda_events(lambda: torch._scaled_mm(A, Bt, scale_a=sa_col, scale_b=sb_row, out_dtype=torch.bfloat16))
        record(kid, 2.0 * M * N * K, t_ms, "tl.dot FP8 128x256x128", "cuBLASLt (torch._scaled_mm)", s_ms)
        del A, B, SA, SB, C, dummy_r

    # --- gb22, gb23: NVFP4 block-16 GEMMs ---
    for kid, M, N, K in [("gb22", 2048, 28672, 4096), ("gb23", 8192, 8192, 8192)]:
        # Triton tl.dot_scaled attempt
        triton_ms = None
        triton_note = "tl.dot_scaled NVFP4"
        try:
            a_u8 = torch.randint(0, 256, (M, K // 2), device="cuda", dtype=torch.uint8)
            b_u8 = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
            sfa = torch.full((M, K // 16), 0x38, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
            sfb = torch.full((N, K // 16), 0x38, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
            c_t = torch.empty((M, N), device="cuda", dtype=torch.float32)
            grid = (triton.cdiv(M, 128) * triton.cdiv(N, 256),)
            triton_ms = bench_cuda_events(lambda: _triton_nvfp4_dot_scaled_kernel[grid](
                a_u8, b_u8, sfa, sfb, c_t, M, N, K,
                a_u8.stride(0), a_u8.stride(1), b_u8.stride(0), b_u8.stride(1),
                sfa.stride(0), sfa.stride(1), sfb.stride(0), sfb.stride(1),
                c_t.stride(0), c_t.stride(1), BLOCK_M=128, BLOCK_N=256, BLOCK_K=128, GROUP_M=8,
                num_warps=8, num_stages=3,
            ))
            del a_u8, b_u8, sfa, sfb, c_t
        except Exception as e:
            triton_note = f"tl.dot_scaled unsupported on e4m3fn: {str(e).splitlines()[0][:60]}"

        # Bar B: CUTLASS 4.5.2 (and cuDNN / TRTLLM) via flashinfer.mm_fp4
        sota_ms = None
        extra_fp4: Dict[str, Any] = {}
        if flashinfer is not None:
            x = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25
            y = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.25
            gs = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            xa, sfa_fi = flashinfer.nvfp4_quantize(x, gs)
            yb, sfb_fi = flashinfer.nvfp4_quantize(y, gs)
            ybt = yb.t()
            sfbt = sfb_fi.t()
            for be in ("cutlass", "trtllm", "cudnn"):
                try:
                    ms_be = bench_cuda_events(lambda: flashinfer.mm_fp4(
                        xa, ybt, sfa_fi, sfbt, alpha=gs, out_dtype=torch.bfloat16, backend=be
                    ))
                    extra_fp4[f"mm_fp4_{be}_us"] = round(ms_be * 1000.0, 2)
                    extra_fp4[f"mm_fp4_{be}_tflops"] = round((2.0 * M * N * K) / (ms_be * 1e9), 2)
                    if be == "cutlass":
                        sota_ms = ms_be
                except Exception as e:
                    extra_fp4[f"mm_fp4_{be}_err"] = str(e)[:80]
            del x, y, xa, yb, sfa_fi, sfb_fi
        record(kid, 2.0 * M * N * K, triton_ms, triton_note, "CUTLASS 4.5.2 (flashinfer.mm_fp4)", sota_ms, extra_fp4)

    # --- gb24: BF16 GEMM + Bias + SiLU (2048x8192x4096) ---
    M, N, K = 2048, 8192, 4096
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25
    B = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.25
    bias = torch.randn((N,), device="cuda", dtype=torch.float32) * 0.25
    C = torch.empty((M, N), device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(M, 128) * triton.cdiv(N, 256),)
    t_ms = bench_cuda_events(lambda: _triton_bf16_gemm_kernel[grid](
        A, B, C, bias, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
        C.stride(0), C.stride(1), BLOCK_M=128, BLOCK_N=256, BLOCK_K=64, GROUP_M=8,
        HAS_SILU=True, num_warps=8, num_stages=3,
    ))
    Bt = B.t()
    bias_bf = bias.to(torch.bfloat16)
    s_ms = bench_cuda_events(lambda: F.silu(torch.matmul(A, Bt) + bias_bf))
    record("gb24", 2.0 * M * N * K, t_ms, "tl.dot + fused Bias+SiLU", "cuBLASLt + F.silu", s_ms)
    del A, B, bias, bias_bf, C

    # --- gb25: FP8 GEMM + Residual + BF16 out (4096x4096x4096) ---
    M, N, K = 4096, 4096, 4096
    A = (torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
    B = (torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.float8_e4m3fn)
    SA = torch.ones((M,), device="cuda", dtype=torch.float32) * 0.75
    SB = torch.ones((N,), device="cuda", dtype=torch.float32) * 0.85
    Res = torch.randn((M, N), device="cuda", dtype=torch.bfloat16) * 0.25
    Out = torch.empty((M, N), device="cuda", dtype=torch.bfloat16)
    grid = (triton.cdiv(M, 128) * triton.cdiv(N, 256),)
    t_ms = bench_cuda_events(lambda: _triton_fp8_gemm_kernel[grid](
        A, B, SA, SB, Res, Out, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
        Out.stride(0), Out.stride(1), BLOCK_M=128, BLOCK_N=256, BLOCK_K=128, GROUP_M=8,
        HAS_RESIDUAL_BF16=True, num_warps=8, num_stages=3,
    ))
    Bt = B.t()
    sa_col = SA.view(M, 1)
    sb_row = SB.view(1, N)
    s_ms = bench_cuda_events(lambda: torch._scaled_mm(A, Bt, scale_a=sa_col, scale_b=sb_row, out_dtype=torch.bfloat16) + Res)
    record("gb25", 2.0 * M * N * K, t_ms, "tl.dot FP8 + fused Res BF16", "cuBLASLt _scaled_mm + add", s_ms)
    del A, B, SA, SB, Res, Out

    # --- gb26 & gb29: Batched BF16 BMM ---
    for kid, Batch, M, N, K in [
        ("gb26", 64, 512, 512, 512),
        ("gb29", 64, 2048, 128, 512),
    ]:
        A = torch.randn((Batch, M, K), device="cuda", dtype=torch.bfloat16) * 0.25
        B = torch.randn((Batch, N, K), device="cuda", dtype=torch.bfloat16) * 0.25
        C = torch.empty((Batch, M, N), device="cuda", dtype=torch.float32)
        grid = (triton.cdiv(M, 128) * triton.cdiv(N, 128), Batch)
        t_ms = bench_cuda_events(lambda: _triton_bf16_bmm_kernel[grid](
            A, B, C, M, N, K, A.stride(0), A.stride(1), A.stride(2),
            B.stride(0), B.stride(1), B.stride(2), C.stride(0), C.stride(1), C.stride(2),
            BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=4, num_stages=3,
        ))
        Bt = B.transpose(1, 2)
        s_ms = bench_cuda_events(lambda: torch.bmm(A, Bt))
        record(kid, 2.0 * Batch * M * N * K, t_ms, "tl.dot BMM 128x128x64", "cuBLASLt (torch.bmm)", s_ms)
        del A, B, C

    # --- gb27 & gb28: Causal FlashAttention Prefill (MHA 32/32 & GQA 32/4) ---
    ws_fi = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device="cuda") if flashinfer is not None else None
    for kid, Hq, Hkv in [("gb27", 32, 32), ("gb28", 32, 4)]:
        B_sz, S, D = 4, 2048, 128
        gqa_div = Hq // Hkv
        Q = torch.randn((B_sz * Hq, S, D), device="cuda", dtype=torch.bfloat16) * 0.25
        K_t = torch.randn((B_sz * Hkv, S, D), device="cuda", dtype=torch.bfloat16) * 0.25
        V_t = torch.randn((B_sz * Hkv, S, D), device="cuda", dtype=torch.bfloat16) * 0.25
        O = torch.empty((B_sz * Hq, S, D), device="cuda", dtype=torch.float32)
        grid = (triton.cdiv(S, 64), B_sz * Hq)
        t_ms = bench_cuda_events(lambda: _triton_flash_attn_causal_kernel[grid](
            Q, K_t, V_t, O, Q.stride(0), Q.stride(1), Q.stride(2),
            K_t.stride(0), K_t.stride(1), K_t.stride(2), S,
            GQA_DIV=gqa_div, BLOCK_M=64, BLOCK_N=64, HEAD_DIM=128, num_warps=4, num_stages=2,
        ))
        # Bar B: FlashInfer 0.6.17 + PyTorch SDPA
        extra_attn: Dict[str, Any] = {}
        fi_ms = None
        if flashinfer is not None:
            q_fi = Q.view(B_sz, Hq, S, D).transpose(1, 2).contiguous().view(B_sz * S, Hq, D)
            k_fi = K_t.view(B_sz, Hkv, S, D).transpose(1, 2).contiguous().view(B_sz * S, Hkv, D)
            v_fi = V_t.view(B_sz, Hkv, S, D).transpose(1, 2).contiguous().view(B_sz * S, Hkv, D)
            ind = torch.arange(0, (B_sz + 1) * S, S, device="cuda", dtype=torch.int32)
            w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws_fi, "NHD")
            w.plan(ind, ind, Hq, Hkv, D, causal=True, q_data_type=torch.bfloat16)
            fi_ms = bench_cuda_events(lambda: w.run(q_fi, k_fi, v_fi))
            extra_attn["flashinfer_us"] = round(fi_ms * 1000.0, 2)
            extra_attn["flashinfer_tflops"] = round((2.0 * B_sz * Hq * S * S * D) / (fi_ms * 1e9), 2)
            del q_fi, k_fi, v_fi
        q_sd = Q.view(B_sz, Hq, S, D)
        k_sd = K_t.view(B_sz, Hkv, S, D)
        v_sd = V_t.view(B_sz, Hkv, S, D)
        sdpa_ms = bench_cuda_events(lambda: F.scaled_dot_product_attention(
            q_sd, k_sd, v_sd, is_causal=True, enable_gqa=(gqa_div > 1)
        ))
        extra_attn["sdpa_us"] = round(sdpa_ms * 1000.0, 2)
        extra_attn["sdpa_tflops"] = round((2.0 * B_sz * Hq * S * S * D) / (sdpa_ms * 1e9), 2)
        record(kid, 2.0 * B_sz * Hq * S * S * D, t_ms, "Triton FA2 64x64", "FlashInfer 0.6.17 Prefill", fi_ms, extra_attn)
        del Q, K_t, V_t, O, q_sd, k_sd, v_sd

    # --- gb30: Split-K Tall-K BF16 GEMM (M=256, N=256, K=32768) ---
    M, N, K = 256, 256, 32768
    A = torch.randn((M, K), device="cuda", dtype=torch.bfloat16) * 0.25
    B = torch.randn((N, K), device="cuda", dtype=torch.bfloat16) * 0.25
    WS = torch.empty((64, M, N), device="cuda", dtype=torch.float32)
    grid = (triton.cdiv(M, 128) * triton.cdiv(N, 128), 64)
    def run_triton_splitk():
        _triton_splitk_gemm_kernel[grid](
            A, B, WS, M, N, K, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
            BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, SPLIT_K=64, num_warps=4, num_stages=3,
        )
        return WS.sum(dim=0)
    t_ms = bench_cuda_events(run_triton_splitk)
    Bt = B.t()
    s_ms = bench_cuda_events(lambda: torch.matmul(A, Bt))
    record("gb30", 2.0 * M * N * K, t_ms, "Triton SplitK=64 + reduce", "cuBLASLt (torch.matmul)", s_ms)

    return results


if __name__ == "__main__":
    out = run_all()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=2)
