#!/usr/bin/env python3
"""End-to-End Live NVIDIA GB300 (`sm_103a`) Benchmark, Audit & Verification Runner
for Pack 7 (`gb91..gb105` — 15 Blackwell CuTe-DSL `quack`, NVIDIA `TransformerEngine`,
`fla.modules`, & RLHF/Post-Training Kernels).

Usage:
  python3 bench/gb300/p7_quack_te_posttrain/run_p7.py --local-only
  python3 bench/gb300/p7_quack_te_posttrain/run_p7.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

PACK_DIR = Path(__file__).resolve().parent
ROOT = PACK_DIR.parents[2]
GODEL = os.environ.get("GODEL_BIN", str(ROOT / "bin" / "godel"))
SSH_HOST = os.environ.get("GODEL_GPU_SSH_HOST") or os.environ.get("GB300_SSH_HOST", "")
SSH_BASE = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", SSH_HOST] if SSH_HOST else ["bash", "-lc"]
VENV_PY = os.environ.get("GODEL_GPU_PYTHON", "python3")
GPU_LOCK = ""

# GB300 (`sm_103a`, 152 SMs @ 2070 MHz, 1400W TDP) hardware rooflines
ROOFLINE_BF16_TFLOPS = 2500.0
ROOFLINE_HBM_GBS = 8000.0  # 8.0 TB/s HBM3e

DELIVERABLES: List[Dict[str, Any]] = [
    {
        "id": "gb91",
        "file": "gb91_quack_rmsnorm_bf16",
        "entry": "gb91_quack_rmsnorm_bf16",
        "title": "RMSNorm BF16+FP32w",
        "shape": "[32768, 8192] BF16",
        "kind": "mem",
        "bytes": 32768 * 8192 * 4 + 8192 * 4,
        "flops": 32768 * 8192 * 4,
        "tol": 0.05,
    },
    {
        "id": "gb92",
        "file": "gb92_quack_layernorm_bf16",
        "entry": "gb92_quack_layernorm_bf16",
        "title": "LayerNorm BF16+FP32wb",
        "shape": "[32768, 8192] BF16",
        "kind": "mem",
        "bytes": 32768 * 8192 * 4 + 8192 * 8,
        "flops": 32768 * 8192 * 7,
        "tol": 0.05,
    },
    {
        "id": "gb93",
        "file": "gb93_quack_softmax_bf16",
        "entry": "gb93_quack_softmax_bf16",
        "title": "Online Row Softmax BF16",
        "shape": "[32768, 8192] BF16",
        "kind": "mem",
        "bytes": 32768 * 8192 * 4,
        "flops": 32768 * 8192 * 5,
        "tol": 0.01,
    },
    {
        "id": "gb94",
        "file": "gb94_quack_cross_entropy_fwd_bwd",
        "entry": "gb94_quack_cross_entropy_fwd_bwd",
        "title": "Cross-Entropy Fwd+InPlace Bwd (ls=0.1+z)",
        "shape": "[8192, 128256] BF16",
        "kind": "mem",
        "bytes": 8192 * 128256 * 4 + 8192 * 16,
        "flops": 8192 * 128256 * 10,
        "tol": 0.02,
    },
    {
        "id": "gb95",
        "file": "gb95_quack_topk_k32_bf16",
        "entry": "gb95_quack_topk_k32_bf16",
        "title": "Row-Wise Top-K (K=32) BF16",
        "shape": "[32768, 4096] K=32 BF16",
        "kind": "mem",
        "bytes": 32768 * 4096 * 2 + 32768 * 32 * 6,
        "flops": 32768 * 4096 * 4,
        "tol": 1e-6,
    },
    {
        "id": "gb96",
        "file": "gb96_quack_gemm_gelu_epilogue",
        "entry": "gb96_quack_gemm_gelu_epilogue",
        "title": "tcgen05 2-CTA GEMM + GELU",
        "shape": "4096x4096x4096 BF16",
        "kind": "gemm",
        "bytes": 3 * 4096 * 4096 * 2,
        "flops": 2 * 4096 * 4096 * 4096,
        "tol": 0.0625,
    },
    {
        "id": "gb97",
        "file": "gb97_quack_gemm_gated_swiglu_epi",
        "entry": "gb97_quack_gemm_gated_swiglu_epi",
        "title": "tcgen05 2-CTA GEMM + SwiGLU",
        "shape": "4096x8192x4096->[4096,4096]",
        "kind": "gemm",
        "bytes": (4096 * 4096 + 8192 * 4096 + 4096 * 4096) * 2,
        "flops": 2 * 4096 * 8192 * 4096,
        "tol": 0.25,
    },
    {
        "id": "gb98",
        "file": "gb98_te_fp8_current_scaling_cast",
        "entry": "gb98_te_fp8_current_scaling_cast",
        "title": "TE FP8 Current-Scaling Cast+Amax",
        "shape": "[8192, 8192] BF16->E4M3",
        "kind": "mem",
        "bytes": 8192 * 8192 * 3 + 8,
        "flops": 8192 * 8192 * 3,
        "tol": 0.5,
    },
    {
        "id": "gb99",
        "file": "gb99_te_mxfp8_block32_cast",
        "entry": "gb99_te_mxfp8_block32_cast",
        "title": "TE MXFP8 Block-32 E8M0 Cast",
        "shape": "[8192, 8192] BF16->MXFP8",
        "kind": "mem",
        "bytes": 8192 * 8192 * 3 + 8192 * 256,
        "flops": 8192 * 8192 * 3,
        "tol": 0.01,
    },
    {
        "id": "gb100",
        "file": "gb100_te_nvfp4_block16_cast",
        "entry": "gb100_te_nvfp4_block16_cast",
        "title": "TE NVFP4 Block-16 E4M3 Cast",
        "shape": "[8192, 8192] BF16->NVFP4",
        "kind": "mem",
        "bytes": 8192 * 8192 * 2 + 8192 * 4096 + 8192 * 512,
        "flops": 8192 * 8192 * 4,
        "tol": 1.0,
    },
    {
        "id": "gb101",
        "file": "gb101_rlhf_grpo_clipped_kl_loss",
        "entry": "gb101_rlhf_grpo_clipped_kl_loss",
        "title": "DeepSeek-R1 GRPO Clipped+KL Fwd+Bwd",
        "shape": "[16384, 1024] BF16",
        "kind": "mem",
        "bytes": 16384 * 1024 * 8 + 16384 * 8,
        "flops": 16384 * 1024 * 18,
        "tol": 0.02,
    },
    {
        "id": "gb102",
        "file": "gb102_distill_jsd_fwd_bwd_v65k",
        "entry": "gb102_distill_jsd_fwd_bwd_v65k",
        "title": "Generalized JSD (beta=0.5) Fwd+Bwd",
        "shape": "[4096, 65536] BF16",
        "kind": "mem",
        "bytes": 4096 * 65536 * 6 + 4096 * 4,
        "flops": 4096 * 65536 * 22,
        "tol": 0.005,
    },
    {
        "id": "gb103",
        "file": "gb103_distill_kl_div_fwd_bwd_v65k",
        "entry": "gb103_distill_kl_div_fwd_bwd_v65k",
        "title": "Fused KL-Div Fwd+InPlace Bwd",
        "shape": "[4096, 65536] BF16",
        "kind": "mem",
        "bytes": 4096 * 65536 * 6 + 4096 * 4,
        "flops": 4096 * 65536 * 14,
        "tol": 0.005,
    },
    {
        "id": "gb104",
        "file": "gb104_qwen2vl_mrope_3d_interleaved",
        "entry": "gb104_qwen2vl_mrope_3d_interleaved",
        "title": "Qwen2-VL 3D mRoPE [16,24,24] Q+K",
        "shape": "[8,4096,28+4,128] BF16",
        "kind": "mem",
        "bytes": 32768 * 32 * 128 * 4 + 3 * 32768 * 8,
        "flops": 32768 * 32 * 64 * 6,
        "tol": 0.02,
    },
    {
        "id": "gb105",
        "file": "gb105_geglu_dyt_fwd_bwd",
        "entry": "gb105_geglu_bwd",
        "title": "Fused GeGLU Fwd+Bwd (Recompute)",
        "shape": "[16384, 14336] BF16",
        "kind": "mem",
        "bytes": 16384 * 14336 * 2 * 8,
        "flops": 16384 * 14336 * 24,
        "tol": 0.05,
    },
]


REMOTE_BENCH_SCRIPT = r'''#!/usr/bin/env python3
"""Live NVIDIA GB300 (`sm_103a`) Cold-L2 + `_sleep(50_000)` Head-to-Head Benchmark Harness
for Pack 7 (`gb91..gb105`): Pure-Godel `.cubin` vs `quack 0.5.0`, `transformer_engine 2.16.0`,
`fla 0.5.2`, `flashinfer 0.6.17`, Hand-Tuned `Triton 3.7.1`, and `PyTorch 2.13 / torch.compile`.
"""

from __future__ import annotations

import ctypes
import gc
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import quack
from quack.rmsnorm import rmsnorm as q_rmsnorm, layernorm_fwd as q_layernorm_fwd
from quack.softmax import softmax as q_softmax
from quack.cross_entropy import cross_entropy as q_cross_entropy
from quack.topk import topk as q_topk
from quack.gemm_interface import gemm_act as q_gemm_act, gemm_gated as q_gemm_gated

import transformer_engine.pytorch as te
import transformer_engine_torch as tex
import fla.modules as fm
from fla.modules.fused_kl_div import kl_div_kernel as fla_kl_div_kernel
import flashinfer

DEV = torch.device("cuda:0")
torch.cuda.init()
_ = torch.empty(16, device=DEV)

# 256 MiB Cold-L2 scrub buffer
L2_SCRUB = torch.empty(67_108_864, dtype=torch.int32, device=DEV)


def bench_cold_l2(
    fn: Callable[[], Any],
    prep_fn: Optional[Callable[[], Any]] = None,
    warmups: int = 8,
    iters: int = 25,
) -> float:
    """Return median GPU kernel time in microseconds with 256 MiB Cold-L2 scrub + _sleep(50_000)."""
    for _ in range(warmups):
        if prep_fn is not None:
            prep_fn()
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples_us: List[float] = []
    for _ in range(iters):
        if prep_fn is not None:
            prep_fn()
        L2_SCRUB.zero_()
        torch.cuda._sleep(50_000)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        samples_us.append(ev0.elapsed_time(ev1) * 1000.0)
    return float(statistics.median(samples_us))


# ===========================================================================
# Thin ctypes Driver API Wrapper for Pure-Godel `.cubin` Modules
# ===========================================================================
libcuda = ctypes.CDLL("libcuda.so.1")

libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
libcuda.cuModuleLoadData.restype = ctypes.c_int

libcuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_char_p]
libcuda.cuModuleGetFunction.restype = ctypes.c_int

libcuda.cuFuncSetAttribute.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
libcuda.cuFuncSetAttribute.restype = ctypes.c_int

libcuda.cuLaunchKernel.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ctypes.c_uint32, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
]
libcuda.cuLaunchKernel.restype = ctypes.c_int

libcuda.cuLaunchKernelEx.argtypes = [
    ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
]
libcuda.cuLaunchKernelEx.restype = ctypes.c_int

libcuda.cuTensorMapEncodeTiled.argtypes = [
    ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
]
libcuda.cuTensorMapEncodeTiled.restype = ctypes.c_int


def check_cu(rc: int, msg: str) -> None:
    if rc != 0:
        raise RuntimeError(f"CUDA Driver API error {rc} in {msg}")


class CubinKernel:
    def __init__(self, cubin_path: str, fn_names: List[str], smem_bytes: int = 0):
        data = Path(cubin_path).read_bytes()
        self._buf = ctypes.create_string_buffer(data, len(data))
        self.hmod = ctypes.c_uint64(0)
        check_cu(libcuda.cuModuleLoadData(ctypes.byref(self.hmod), self._buf), f"load {cubin_path}")
        self.funcs: Dict[str, int] = {}
        for name in fn_names:
            hf = ctypes.c_uint64(0)
            check_cu(
                libcuda.cuModuleGetFunction(ctypes.byref(hf), self.hmod.value, name.encode("utf-8")),
                f"get_fn {name}",
            )
            if smem_bytes > 49152:
                # 8 = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
                check_cu(libcuda.cuFuncSetAttribute(hf.value, 8, smem_bytes), f"set_smem {name}")
            self.funcs[name] = hf.value


def make_kernel_params(*args: Tuple[str, Any]):
    """Build (keepalive_vals, c_void_p_array) for cuLaunchKernel / cuLaunchKernelEx."""
    vals = []
    ptrs = (ctypes.c_void_p * len(args))()
    for i, (kind, v) in enumerate(args):
        if kind == "u64":
            c = ctypes.c_uint64(int(v))
        elif kind == "u32":
            c = ctypes.c_uint32(int(v))
        elif kind == "f32":
            c = ctypes.c_float(float(v))
        else:
            raise ValueError(f"Unknown arg kind {kind}")
        vals.append(c)
        ptrs[i] = ctypes.cast(ctypes.byref(c), ctypes.c_void_p)
    return vals, ptrs


def make_cluster2_cfg(gx: int, bx: int, smem: int, hstream: int) -> Tuple[Any, int]:
    """Pack CUlaunchConfig + CUlaunchAttribute (clusterDim = {2, 1, 1}) into a byte buffer."""
    buf = (ctypes.c_uint8 * 160)()
    base = ctypes.addressof(buf)
    attr = base + 64
    # CUlaunchAttribute at +64: id=4 (CLUSTER_DIMENSION), pad=0, val=(2, 1, 1)
    ctypes.c_uint32.from_address(attr + 0).value = 4
    ctypes.c_uint32.from_address(attr + 4).value = 0
    ctypes.c_uint32.from_address(attr + 8).value = 2
    ctypes.c_uint32.from_address(attr + 12).value = 1
    ctypes.c_uint32.from_address(attr + 16).value = 1
    # CUlaunchConfig at +0
    ctypes.c_uint32.from_address(base + 0).value = gx
    ctypes.c_uint32.from_address(base + 4).value = 1
    ctypes.c_uint32.from_address(base + 8).value = 1
    ctypes.c_uint32.from_address(base + 12).value = bx
    ctypes.c_uint32.from_address(base + 16).value = 1
    ctypes.c_uint32.from_address(base + 20).value = 1
    ctypes.c_uint32.from_address(base + 24).value = smem
    ctypes.c_uint32.from_address(base + 28).value = 0
    ctypes.c_uint64.from_address(base + 32).value = hstream
    ctypes.c_uint64.from_address(base + 40).value = attr
    ctypes.c_uint32.from_address(base + 48).value = 1
    ctypes.c_uint32.from_address(base + 52).value = 0
    return buf, base


def encode_bf16_tmap_pair_2d(
    a_ptr: int, m: int, k: int, b_ptr: int, n: int
) -> torch.Tensor:
    """Encode 2D SWIZZLE_128B BF16 TMA descriptors for A[m, k] and B[n, k] into GPU memory."""
    raw = (ctypes.c_uint8 * 384)()
    aligned = (ctypes.addressof(raw) + 63) & ~63

    def enc(dst_addr: int, gptr: int, rows: int, cols: int) -> None:
        gdim = (ctypes.c_uint64 * 2)(cols, rows)
        gstride = (ctypes.c_uint64 * 1)(cols * 2)
        box = (ctypes.c_uint32 * 2)(64, 128)
        estride = (ctypes.c_uint32 * 2)(1, 1)
        # dtype=9 (BF16), interleave=0, swizzle=3 (128B), l2promo=2 (128B), oob=0
        rc = libcuda.cuTensorMapEncodeTiled(
            ctypes.c_void_p(dst_addr), 9, 2, gptr, gdim, gstride, box, estride, 0, 3, 2, 0
        )
        check_cu(rc, "cuTensorMapEncodeTiled")

    enc(aligned, a_ptr, m, k)
    enc(aligned + 128, b_ptr, n, k)
    host_bytes = ctypes.string_at(aligned, 256)
    ht = torch.frombuffer(bytearray(host_bytes), dtype=torch.uint8)
    dt = torch.empty(256, dtype=torch.uint8, device=DEV)
    dt.copy_(ht)
    torch.cuda.synchronize()
    assert dt.data_ptr() % 64 == 0
    return dt


# ===========================================================================
# Hand-Tuned Triton 3.7.1 Liger-Style Post-Training Baselines (gb101..gb105)
# ===========================================================================
@triton.jit
def _triton_grpo_fwd_bwd_kernel(
    new_lp_ptr, old_lp_ptr, ref_lp_ptr, adv_ptr, loss_row_ptr, d_new_lp_ptr,
    clip_eps, beta, inv_total,
    S: tl.constexpr, BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_S)
    base = row * S + offs
    lp = tl.load(new_lp_ptr + base).to(tl.float32)
    olp = tl.load(old_lp_ptr + base).to(tl.float32)
    rlp = tl.load(ref_lp_ptr + base).to(tl.float32)
    adv = tl.load(adv_ptr + row).to(tl.float32)

    ratio = tl.exp(lp - olp)
    r_clip = tl.minimum(tl.maximum(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
    s1 = ratio * adv
    surr = tl.minimum(s1, r_clip * adv)
    d_ref = rlp - lp
    r_ref = tl.exp(d_ref)
    kl = r_ref - d_ref - 1.0
    tok_loss = -surr + beta * kl

    clipped = ((adv > 0.0) & (ratio > 1.0 + clip_eps)) | ((adv < 0.0) & (ratio < 1.0 - clip_eps))
    d_neg_surr = tl.where(clipped, 0.0, -s1)
    d_lp = inv_total * (d_neg_surr + beta * (1.0 - r_ref))

    tl.store(d_new_lp_ptr + base, d_lp.to(tl.bfloat16))
    tl.store(loss_row_ptr + row, tl.sum(tok_loss, axis=0) * (1.0 / S))


@triton.jit
def _triton_jsd_fwd_bwd_kernel(
    s_ptr, t_ptr, loss_ptr,
    beta, inv_b,
    V: tl.constexpr, BV: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s_row = s_ptr + row * V
    t_row = t_ptr + row * V
    sm = -float("inf")
    tm = -float("inf")
    sd = 0.0
    td = 0.0
    for iv in range(0, tl.cdiv(V, BV)):
        offs = iv * BV + tl.arange(0, BV)
        sl = tl.load(s_row + offs).to(tl.float32)
        tl_v = tl.load(t_row + offs).to(tl.float32)
        bsm = tl.max(sl, axis=0)
        nsm = tl.maximum(sm, bsm)
        sd = sd * tl.exp(sm - nsm) + tl.sum(tl.exp(sl - nsm), axis=0)
        sm = nsm
        btm = tl.max(tl_v, axis=0)
        ntm = tl.maximum(tm, btm)
        td = td * tl.exp(tm - ntm) + tl.sum(tl.exp(tl_v - ntm), axis=0)
        tm = ntm

    lse_s = sm + tl.log(sd)
    lse_t = tm + tl.log(td)
    ln_b = tl.log(beta)
    ln_1mb = tl.log(1.0 - beta)
    kl_pm = 0.0
    kl_qm = 0.0
    for iv in range(0, tl.cdiv(V, BV)):
        offs = iv * BV + tl.arange(0, BV)
        sl = tl.load(s_row + offs).to(tl.float32)
        tl_v = tl.load(t_row + offs).to(tl.float32)
        lq = sl - lse_s
        lp = tl_v - lse_t
        a = lp + ln_b
        b = lq + ln_1mb
        u = tl.maximum(a, b)
        lm = u + tl.log(tl.exp(a - u) + tl.exp(b - u))
        p = tl.exp(lp)
        q = tl.exp(lq)
        kl_pm += tl.sum(p * (lp - lm), axis=0)
        kl_qm += tl.sum(q * (lq - lm), axis=0)

    tl.store(loss_ptr + row, inv_b * (beta * kl_pm + (1.0 - beta) * kl_qm))
    g_coef = inv_b * (1.0 - beta)
    for iv in range(0, tl.cdiv(V, BV)):
        offs = iv * BV + tl.arange(0, BV)
        sl = tl.load(s_row + offs).to(tl.float32)
        tl_v = tl.load(t_row + offs).to(tl.float32)
        lq = sl - lse_s
        lp = tl_v - lse_t
        a = lp + ln_b
        b = lq + ln_1mb
        u = tl.maximum(a, b)
        lm = u + tl.log(tl.exp(a - u) + tl.exp(b - u))
        q = tl.exp(lq)
        ds = g_coef * q * (lq - lm - kl_qm)
        tl.store(s_row + offs, ds.to(tl.bfloat16))


@triton.jit
def _triton_qwen2vl_mrope_kernel(
    q_ptr, k_ptr, pos_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr,
    N_TOK: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, HD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    d_half: tl.constexpr = HD // 2
    offs = tl.arange(0, d_half)
    pt = tl.load(pos_ptr + 0 * N_TOK + tok)
    ph = tl.load(pos_ptr + 1 * N_TOK + tok)
    pw = tl.load(pos_ptr + 2 * N_TOK + tok)
    pos = tl.where(offs < 16, pt, tl.where(offs < 40, ph, pw))
    c = tl.load(cos_ptr + pos * d_half + offs)
    s = tl.load(sin_ptr + pos * d_half + offs)
    for h in tl.static_range(HQ):
        qb = (tok * HQ + h) * HD
        ql = tl.load(q_ptr + qb + offs).to(tl.float32)
        qh = tl.load(q_ptr + qb + d_half + offs).to(tl.float32)
        tl.store(q_out_ptr + qb + offs, (ql * c - qh * s).to(tl.bfloat16))
        tl.store(q_out_ptr + qb + d_half + offs, (qh * c + ql * s).to(tl.bfloat16))
    for hk in tl.static_range(HKV):
        kb = (tok * HKV + hk) * HD
        kl = tl.load(k_ptr + kb + offs).to(tl.float32)
        kh = tl.load(k_ptr + kb + d_half + offs).to(tl.float32)
        tl.store(k_out_ptr + kb + offs, (kl * c - kh * s).to(tl.bfloat16))
        tl.store(k_out_ptr + kb + d_half + offs, (kh * c + kl * s).to(tl.bfloat16))


@triton.jit
def _triton_geglu_fwd_kernel(a_ptr, b_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
    u = 0.79788456 * a * (1.0 + 0.044715 * a * a)
    e2u = tl.exp(2.0 * u)
    t = (e2u - 1.0) / (e2u + 1.0)
    y = 0.5 * a * (1.0 + t) * b
    tl.store(y_ptr + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _triton_geglu_bwd_kernel(a_ptr, b_ptr, dy_ptr, da_ptr, db_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask).to(tl.float32)
    b = tl.load(b_ptr + offs, mask=mask).to(tl.float32)
    dy = tl.load(dy_ptr + offs, mask=mask).to(tl.float32)
    a2 = a * a
    u = 0.79788456 * a * (1.0 + 0.044715 * a2)
    e2u = tl.exp(2.0 * u)
    t = (e2u - 1.0) / (e2u + 1.0)
    h = 0.5 * (1.0 + t)
    dgelu = h + 0.5 * a * (1.0 - t * t) * 0.79788456 * (1.0 + 0.134145 * a2)
    tl.store(da_ptr + offs, (dy * b * dgelu).to(tl.bfloat16), mask=mask)
    tl.store(db_ptr + offs, (dy * a * h).to(tl.bfloat16), mask=mask)


def dequant_nvfp4_ref(fp4_u8: torch.Tensor, sf_u8: torch.Tensor, global_amax: float) -> torch.Tensor:
    """Exact GPU NVFP4 dequantizer for accuracy verification."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=fp4_u8.device,
        dtype=torch.float32,
    )
    lo = lut[(fp4_u8 & 0x0F).long()]
    hi = lut[(fp4_u8 >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(fp4_u8.shape[0], fp4_u8.shape[1] * 2)
    sf_f32 = sf_u8.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=1)
    return vals * sf_f32 * (global_amax / 2688.0)


def run_suite() -> Dict[str, Any]:
    torch.manual_seed(42)
    hstream = torch.cuda.current_stream().cuda_stream
    out: Dict[str, Any] = {
        "gpu_name": torch.cuda.get_device_name(0),
        "cc": list(torch.cuda.get_device_capability(0)),
        "versions": {
            "torch": torch.__version__,
            "triton": triton.__version__,
            "quack": getattr(quack, "__version__", "0.5.0"),
            "transformer_engine": getattr(te, "__version__", getattr(__import__("transformer_engine"), "__version__", "2.16.0")),
            "fla": getattr(__import__("fla"), "__version__", "0.5.2"),
            "flashinfer": getattr(flashinfer, "__version__", "0.6.17"),
        },
        "benchmarks": {},
    }

    def log_res(kid: str, data: Dict[str, Any]) -> None:
        out["benchmarks"][kid] = data
        comps = ", ".join(f"{k}={v:.2f}us" for k, v in data["competitors_us"].items())
        print(
            f"P7_RES {kid}: godel={data['godel_us']:.2f}us max_err={data['max_err']:.6f} | {comps}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # GB91: RMSNorm [N=32768, D=8192] BF16 + FP32 weight
    # -----------------------------------------------------------------------
    N, D = 32768, 8192
    x = torch.randn(N, D, device=DEV, dtype=torch.bfloat16)
    w32 = torch.randn(D, device=DEV, dtype=torch.float32) * 0.5 + 1.0
    w16 = w32.bfloat16()
    y_g = torch.empty_like(x)

    k91 = CubinKernel("gb91_quack_rmsnorm_bf16.cubin", ["gb91_quack_rmsnorm_bf16"])
    fn91 = k91.funcs["gb91_quack_rmsnorm_bf16"]
    _v91, p91 = make_kernel_params(("u64", x.data_ptr()), ("u64", w32.data_ptr()), ("u64", y_g.data_ptr()), ("f32", 1e-6))

    def launch_91():
        check_cu(libcuda.cuLaunchKernel(fn91, N, 1, 1, 256, 1, 1, 64, hstream, p91, None), "gb91")

    g91_us = bench_cold_l2(launch_91)
    ref91 = ((x[:2048].float() * torch.rsqrt(x[:2048].float().pow(2).mean(-1, keepdim=True) + 1e-6)) * w32).bfloat16()
    err91 = (y_g[:2048].float() - ref91.float()).abs().max().item()

    q91_us = bench_cold_l2(lambda: q_rmsnorm(x, w32, eps=1e-6))
    te_rms = te.RMSNorm(D, eps=1e-6, params_dtype=torch.float32, zero_centered_gamma=False).to(DEV)
    with torch.no_grad():
        te_rms.weight.copy_(w32)
    te91_us = bench_cold_l2(lambda: te_rms(x))

    @torch.compile
    def _ind_rmsnorm(inp, wt):
        xf = inp.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * wt).bfloat16()

    tc91_us = bench_cold_l2(lambda: _ind_rmsnorm(x, w32))
    fi91_out = torch.empty_like(x)
    fi91_us = bench_cold_l2(lambda: flashinfer.rmsnorm(x, w16, eps=1e-6, out=fi91_out))
    log_res("gb91", {
        "godel_us": g91_us,
        "max_err": err91,
        "primary_competitor": "quack.rmsnorm",
        "competitors_us": {
            "quack.rmsnorm": q91_us,
            "TE.RMSNorm": te91_us,
            "torch.compile": tc91_us,
            "flashinfer.rmsnorm": fi91_us,
        },
    })
    del y_g, fi91_out, te_rms, ref91

    # -----------------------------------------------------------------------
    # GB92: LayerNorm [N=32768, D=8192] BF16 + FP32 weight & bias
    # -----------------------------------------------------------------------
    b32 = torch.randn(D, device=DEV, dtype=torch.float32) * 0.1
    b16 = b32.bfloat16()
    y_g = torch.empty_like(x)
    k92 = CubinKernel("gb92_quack_layernorm_bf16.cubin", ["gb92_quack_layernorm_bf16"])
    fn92 = k92.funcs["gb92_quack_layernorm_bf16"]
    _v92, p92 = make_kernel_params(
        ("u64", x.data_ptr()), ("u64", w32.data_ptr()), ("u64", b32.data_ptr()), ("u64", y_g.data_ptr()), ("f32", 1e-6)
    )

    def launch_92():
        check_cu(libcuda.cuLaunchKernel(fn92, N, 1, 1, 256, 1, 1, 128, hstream, p92, None), "gb92")

    g92_us = bench_cold_l2(launch_92)
    ref92 = F.layer_norm(x[:2048].float(), (D,), w32, b32, 1e-6).bfloat16()
    err92 = (y_g[:2048].float() - ref92.float()).abs().max().item()

    q92_us = bench_cold_l2(lambda: q_layernorm_fwd(x, w32, bias=b32, eps=1e-6))
    te_ln = te.LayerNorm(D, eps=1e-6, params_dtype=torch.float32).to(DEV)
    with torch.no_grad():
        te_ln.weight.copy_(w32)
        te_ln.bias.copy_(b32)
    te92_us = bench_cold_l2(lambda: te_ln(x))
    pt92_us = bench_cold_l2(lambda: F.layer_norm(x, (D,), w16, b16, 1e-6))
    log_res("gb92", {
        "godel_us": g92_us,
        "max_err": err92,
        "primary_competitor": "quack.layernorm",
        "competitors_us": {
            "quack.layernorm": q92_us,
            "TE.LayerNorm": te92_us,
            "PyTorch.layer_norm": pt92_us,
        },
    })
    del y_g, te_ln, ref92

    # -----------------------------------------------------------------------
    # GB93: Online Row Softmax [N=32768, D=8192] BF16
    # -----------------------------------------------------------------------
    y_g = torch.empty_like(x)
    k93 = CubinKernel("gb93_quack_softmax_bf16.cubin", ["gb93_quack_softmax_bf16"])
    fn93 = k93.funcs["gb93_quack_softmax_bf16"]
    _v93, p93 = make_kernel_params(("u64", x.data_ptr()), ("u64", y_g.data_ptr()))

    def launch_93():
        check_cu(libcuda.cuLaunchKernel(fn93, N, 1, 1, 256, 1, 1, 128, hstream, p93, None), "gb93")

    g93_us = bench_cold_l2(launch_93)
    ref93 = F.softmax(x[:2048].float(), dim=-1).bfloat16()
    err93 = (y_g[:2048].float() - ref93.float()).abs().max().item()

    q93_us = bench_cold_l2(lambda: q_softmax(x))
    pt93_us = bench_cold_l2(lambda: F.softmax(x, dim=-1))
    log_res("gb93", {
        "godel_us": g93_us,
        "max_err": err93,
        "primary_competitor": "quack.softmax",
        "competitors_us": {
            "quack.softmax": q93_us,
            "PyTorch.softmax": pt93_us,
        },
    })
    del x, w32, w16, b32, b16, y_g, ref93
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # GB94: Large-Vocab Cross-Entropy Fwd + In-Place Bwd [B=8192, V=128256]
    # -----------------------------------------------------------------------
    B_ce, V_ce = 8192, 128256
    logits_orig = (torch.randn(B_ce, V_ce, device=DEV, dtype=torch.bfloat16) * 1.5)
    logits_work = torch.empty_like(logits_orig)
    targets = torch.randint(0, V_ce, (B_ce,), device=DEV, dtype=torch.int64)
    loss_g = torch.empty(B_ce, device=DEV, dtype=torch.float32)
    zloss_g = torch.empty(B_ce, device=DEV, dtype=torch.float32)

    k94 = CubinKernel("gb94_quack_cross_entropy_fwd_bwd.cubin", ["gb94_quack_cross_entropy_fwd_bwd"], smem_bytes=225792)
    fn94 = k94.funcs["gb94_quack_cross_entropy_fwd_bwd"]
    _v94, p94 = make_kernel_params(
        ("u64", logits_work.data_ptr()),
        ("u64", targets.data_ptr()),
        ("u64", loss_g.data_ptr()),
        ("u64", zloss_g.data_ptr()),
        ("f32", 0.1),
        ("f32", 1e-4),
        ("f32", 1.0 / B_ce),
    )

    def launch_94():
        check_cu(libcuda.cuLaunchKernel(fn94, B_ce, 1, 1, 512, 1, 1, 225792, hstream, p94, None), "gb94")

    # Verify accuracy on 128-row slice against exact FP32 autograd (label_smoothing=0.1 + z_loss=1e-4)
    logits_work.copy_(logits_orig)
    launch_94()
    torch.cuda.synchronize()
    sl_ref = logits_orig[:128].float().detach().requires_grad_(True)
    lse_ref = torch.logsumexp(sl_ref, dim=-1)
    ce_ref = F.cross_entropy(sl_ref, targets[:128], label_smoothing=0.1, reduction="none") + 1e-4 * lse_ref.pow(2)
    (ce_ref.sum() / B_ce).backward()
    err94_loss = (loss_g[:128] - ce_ref.detach()).abs().max().item()
    err94_grad = (logits_work[:128].float() - sl_ref.grad).abs().max().item()
    err94 = max(err94_loss, err94_grad)
    del sl_ref, lse_ref, ce_ref

    g94_us = bench_cold_l2(launch_94, prep_fn=lambda: logits_work.copy_(logits_orig), warmups=5, iters=15)

    fla_ce = fm.FusedCrossEntropyLoss(label_smoothing=0.1, lse_square_scale=1e-4, inplace_backward=True, reduction="mean")

    def prep_ce_ag():
        logits_work.detach_()
        logits_work.copy_(logits_orig)
        logits_work.requires_grad_(True)
        logits_work.grad = None

    def run_fla_ce():
        loss = fla_ce(logits_work, targets)
        loss.backward()

    fla94_us = bench_cold_l2(run_fla_ce, prep_fn=prep_ce_ag, warmups=5, iters=15)

    def run_quack_ce():
        loss = q_cross_entropy(logits_work, targets, inplace_backward=True)
        loss.backward()

    q94_us = bench_cold_l2(run_quack_ce, prep_fn=prep_ce_ag, warmups=5, iters=15)

    def run_pt_ce():
        loss = F.cross_entropy(logits_work, targets, label_smoothing=0.1)
        loss.backward()

    pt94_us = bench_cold_l2(run_pt_ce, prep_fn=prep_ce_ag, warmups=3, iters=10)

    log_res("gb94", {
        "godel_us": g94_us,
        "max_err": err94,
        "loss_max_err": err94_loss,
        "grad_max_err": err94_grad,
        "primary_competitor": "FLA.FusedCrossEntropy",
        "competitors_us": {
            "FLA.FusedCrossEntropy": fla94_us,
            "quack.cross_entropy(ls=0)": q94_us,
            "PyTorch.cross_entropy": pt94_us,
        },
    })
    del logits_orig, logits_work, targets, loss_g, zloss_g, fla_ce
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # GB95: Row-Wise Top-K [N=32768, D=4096], K=32, BF16
    # -----------------------------------------------------------------------
    N_tk, D_tk, K_tk = 32768, 4096, 32
    x_tk = torch.randn(N_tk, D_tk, device=DEV, dtype=torch.bfloat16)
    vals_g = torch.empty((N_tk, K_tk), device=DEV, dtype=torch.bfloat16)
    idxs_g = torch.empty((N_tk, K_tk), device=DEV, dtype=torch.int32)

    k95 = CubinKernel("gb95_quack_topk_k32_bf16.cubin", ["gb95_quack_topk_k32_bf16"])
    fn95 = k95.funcs["gb95_quack_topk_k32_bf16"]
    _v95, p95 = make_kernel_params(("u64", x_tk.data_ptr()), ("u64", vals_g.data_ptr()), ("u64", idxs_g.data_ptr()))

    def launch_95():
        check_cu(libcuda.cuLaunchKernel(fn95, N_tk, 1, 1, 128, 1, 1, 2880, hstream, p95, None), "gb95")

    g95_us = bench_cold_l2(launch_95)
    ref_v95, _ = torch.topk(x_tk, K_tk, dim=-1, largest=True, sorted=True)
    gathered95 = torch.gather(x_tk, 1, idxs_g.long())
    err95_val = (vals_g.float() - ref_v95.float()).abs().max().item()
    err95_gat = (gathered95.float() - vals_g.float()).abs().max().item()
    min_id_diff = idxs_g.sort(dim=-1).values.diff(dim=-1).min().item()
    assert min_id_diff >= 1, f"Duplicate top-k indices detected: min_diff={min_id_diff}"
    err95 = max(err95_val, err95_gat)

    q95_us = bench_cold_l2(lambda: q_topk(x_tk, K_tk, softmax=False))
    pt95_us = bench_cold_l2(lambda: torch.topk(x_tk, K_tk, dim=-1))
    log_res("gb95", {
        "godel_us": g95_us,
        "max_err": err95,
        "primary_competitor": "quack.topk",
        "competitors_us": {
            "quack.topk": q95_us,
            "PyTorch.topk": pt95_us,
        },
    })
    del x_tk, vals_g, idxs_g, ref_v95, gathered95

    # -----------------------------------------------------------------------
    # GB96: Persistent 76-Cluster cta_group::2 tcgen05 BF16 GEMM + GELU (4096^3)
    # -----------------------------------------------------------------------
    M96 = N96 = K96 = 4096
    A96 = (torch.randn(M96, K96, device=DEV, dtype=torch.bfloat16) * 0.05)
    B96 = (torch.randn(N96, K96, device=DEV, dtype=torch.bfloat16) * 0.05)
    C96_g = torch.empty((M96, N96), device=DEV, dtype=torch.bfloat16)
    C96_q = torch.empty_like(C96_g)
    C96_mm = torch.empty_like(C96_g)
    tmap96 = encode_bf16_tmap_pair_2d(A96.data_ptr(), M96, K96, B96.data_ptr(), N96)

    k96 = CubinKernel("gb96_quack_gemm_gelu_epilogue.cubin", ["gb96_quack_gemm_gelu_epilogue"], smem_bytes=229632)
    fn96 = k96.funcs["gb96_quack_gemm_gelu_epilogue"]
    _v96, p96 = make_kernel_params(
        ("u64", tmap96.data_ptr()), ("u64", tmap96.data_ptr() + 128), ("u64", C96_g.data_ptr())
    )
    _cfg96_buf, cfg96_ptr = make_cluster2_cfg(152, 192, 229632, hstream)

    def launch_96():
        check_cu(libcuda.cuLaunchKernelEx(cfg96_ptr, fn96, p96, None), "gb96")

    g96_us = bench_cold_l2(launch_96)
    ref96 = F.gelu(A96.float() @ B96.float().T, approximate="tanh").bfloat16()
    err96 = (C96_g.float() - ref96.float()).abs().max().item()

    q96_us = bench_cold_l2(
        lambda: q_gemm_act(A96, B96.T, activation="gelu_tanh_approx", postact_out=C96_q, store_preact=False, tuned=True)
    )
    cublas_gelu96_us = bench_cold_l2(
        lambda: F.gelu(torch.mm(A96, B96.T, out=C96_mm), approximate="tanh")
    )
    log_res("gb96", {
        "godel_us": g96_us,
        "max_err": err96,
        "primary_competitor": "quack.gemm_act",
        "competitors_us": {
            "quack.gemm_act": q96_us,
            "cuBLASLt+GELU": cublas_gelu96_us,
        },
    })
    del A96, B96, C96_g, C96_q, C96_mm, tmap96, ref96

    # -----------------------------------------------------------------------
    # GB97: Persistent cta_group::2 tcgen05 BF16 GEMM + SwiGLU (4096x8192x4096)
    # -----------------------------------------------------------------------
    M97, N97, K97 = 4096, 8192, 4096
    A97 = (torch.randn(M97, K97, device=DEV, dtype=torch.bfloat16) * 0.05)
    B97 = (torch.randn(N97, K97, device=DEV, dtype=torch.bfloat16) * 0.05)
    B97_split = torch.cat([B97[0::2], B97[1::2]], dim=0).contiguous()
    Out97_g = torch.empty((M97, N97 // 2), device=DEV, dtype=torch.bfloat16)
    Out97_q = torch.empty_like(Out97_g)
    Out97_fi = torch.empty_like(Out97_g)
    Pre97_mm = torch.empty((M97, N97), device=DEV, dtype=torch.bfloat16)
    tmap97 = encode_bf16_tmap_pair_2d(A97.data_ptr(), M97, K97, B97.data_ptr(), N97)

    k97 = CubinKernel("gb97_quack_gemm_gated_swiglu_epi.cubin", ["gb97_quack_gemm_gated_swiglu_epi"], smem_bytes=229632)
    fn97 = k97.funcs["gb97_quack_gemm_gated_swiglu_epi"]
    _v97, p97 = make_kernel_params(
        ("u64", tmap97.data_ptr()), ("u64", tmap97.data_ptr() + 128), ("u64", Out97_g.data_ptr())
    )
    _cfg97_buf, cfg97_ptr = make_cluster2_cfg(152, 192, 229632, hstream)

    def launch_97():
        check_cu(libcuda.cuLaunchKernelEx(cfg97_ptr, fn97, p97, None), "gb97")

    g97_us = bench_cold_l2(launch_97)
    pre97_ref = A97.float() @ B97.float().T
    ref97 = (F.silu(pre97_ref[:, 0::2]) * pre97_ref[:, 1::2]).bfloat16()
    err97 = (Out97_g.float() - ref97.float()).abs().max().item()

    q97_us = bench_cold_l2(
        lambda: q_gemm_gated(A97, B97.T, activation="swiglu", postact_out=Out97_q, store_preact=False, tuned=True)
    )
    cublas_swiglu97_us = bench_cold_l2(
        lambda: flashinfer.silu_and_mul(torch.mm(A97, B97_split.T, out=Pre97_mm), out=Out97_fi)
    )
    log_res("gb97", {
        "godel_us": g97_us,
        "max_err": err97,
        "primary_competitor": "quack.gemm_gated",
        "competitors_us": {
            "quack.gemm_gated": q97_us,
            "cuBLASLt+silu_and_mul": cublas_swiglu97_us,
        },
    })
    del A97, B97, B97_split, Out97_g, Out97_q, Out97_fi, Pre97_mm, tmap97, pre97_ref, ref97
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # GB98: TE Per-Tensor FP8 E4M3 Current-Scaling Cast + Amax [8192, 8192]
    # -----------------------------------------------------------------------
    M_q = N_q = 8192
    x_q = torch.randn(M_q, N_q, device=DEV, dtype=torch.bfloat16)
    part98 = torch.empty(2048, device=DEV, dtype=torch.float32)
    fp8_98 = torch.empty((M_q, N_q), device=DEV, dtype=torch.uint8)
    amax98 = torch.empty(1, device=DEV, dtype=torch.float32)
    sinv98 = torch.empty(1, device=DEV, dtype=torch.float32)

    k98 = CubinKernel("gb98_te_fp8_current_scaling_cast.cubin", ["gb98_amax_partials", "gb98_te_fp8_current_scaling_cast"])
    fn98_p = k98.funcs["gb98_amax_partials"]
    fn98_c = k98.funcs["gb98_te_fp8_current_scaling_cast"]
    _v98p, p98p = make_kernel_params(("u64", x_q.data_ptr()), ("u64", part98.data_ptr()))
    _v98c, p98c = make_kernel_params(
        ("u64", x_q.data_ptr()),
        ("u64", part98.data_ptr()),
        ("u64", fp8_98.data_ptr()),
        ("u64", amax98.data_ptr()),
        ("u64", sinv98.data_ptr()),
    )

    def launch_98():
        check_cu(libcuda.cuLaunchKernel(fn98_p, 2048, 1, 1, 256, 1, 1, 64, hstream, p98p, None), "gb98_p")
        check_cu(libcuda.cuLaunchKernel(fn98_c, 8192, 1, 1, 256, 1, 1, 64, hstream, p98c, None), "gb98_c")

    g98_us = bench_cold_l2(launch_98)
    q_cs = te.Float8CurrentScalingQuantizer(tex.DType.kFloat8E4M3, device=DEV, rowwise=True, columnwise=False)
    dst_cs = q_cs(x_q)
    deq98_g = fp8_98.view(torch.float8_e4m3fn).float() * sinv98
    deq98_te = dst_cs.dequantize().float()
    err98 = (deq98_g - deq98_te).abs().max().item()
    del deq98_g, deq98_te

    te98_us = bench_cold_l2(lambda: q_cs.update_quantized(x_q, dst_cs))

    @torch.compile
    def _ind_fp8_cs(inp):
        am = inp.float().abs().max()
        sc = 448.0 / am
        return (inp.float() * sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), am / 448.0

    tc98_us = bench_cold_l2(lambda: _ind_fp8_cs(x_q))
    log_res("gb98", {
        "godel_us": g98_us,
        "max_err": err98,
        "primary_competitor": "TE.Float8CurrentScaling",
        "competitors_us": {
            "TE.Float8CurrentScaling": te98_us,
            "torch.compile": tc98_us,
        },
    })
    del part98, fp8_98, amax98, sinv98, dst_cs

    # -----------------------------------------------------------------------
    # GB99: TE MXFP8 Block-32 E8M0 Cast [8192, 8192]
    # -----------------------------------------------------------------------
    fp8_99 = torch.empty((M_q, N_q), device=DEV, dtype=torch.uint8)
    e8m0_99 = torch.empty((M_q, N_q // 32), device=DEV, dtype=torch.uint8)

    k99 = CubinKernel("gb99_te_mxfp8_block32_cast.cubin", ["gb99_te_mxfp8_block32_cast"])
    fn99 = k99.funcs["gb99_te_mxfp8_block32_cast"]
    _v99, p99 = make_kernel_params(("u64", x_q.data_ptr()), ("u64", fp8_99.data_ptr()), ("u64", e8m0_99.data_ptr()))

    def launch_99():
        check_cu(libcuda.cuLaunchKernel(fn99, M_q, 1, 1, 256, 1, 1, 0, hstream, p99, None), "gb99")

    g99_us = bench_cold_l2(launch_99)
    q_mx = te.MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=False)
    dst_mx = q_mx(x_q)
    scale99 = torch.where(
        e8m0_99 == 0,
        torch.zeros_like(e8m0_99, dtype=torch.float32),
        torch.ldexp(torch.ones_like(e8m0_99, dtype=torch.float32), e8m0_99.int() - 127),
    ).repeat_interleave(32, dim=1)
    deq99_g = fp8_99[:1024].view(torch.float8_e4m3fn).float() * scale99[:1024]
    deq99_te = dst_mx.dequantize()[:1024].float()
    err99 = (deq99_g - deq99_te).abs().max().item()
    del scale99, deq99_g, deq99_te

    te99_us = bench_cold_l2(lambda: q_mx.update_quantized(x_q, dst_mx))
    fi99_us = bench_cold_l2(lambda: flashinfer.mxfp8_quantize(x_q, is_sf_swizzled_layout=False, backend="cuda"))
    log_res("gb99", {
        "godel_us": g99_us,
        "max_err": err99,
        "primary_competitor": "TE.MXFP8Quantizer",
        "competitors_us": {
            "TE.MXFP8Quantizer": te99_us,
            "flashinfer.mxfp8_quantize": fi99_us,
        },
    })
    del fp8_99, e8m0_99, dst_mx

    # -----------------------------------------------------------------------
    # GB100: TE NVFP4 Block-16 E4M3 Cast [8192, 8192]
    # -----------------------------------------------------------------------
    part100 = torch.empty(2048, device=DEV, dtype=torch.float32)
    fp4_100 = torch.empty((M_q, N_q // 2), device=DEV, dtype=torch.uint8)
    sf_100 = torch.empty((M_q, N_q // 16), device=DEV, dtype=torch.uint8)
    amax100 = torch.empty(1, device=DEV, dtype=torch.float32)

    k100 = CubinKernel(
        "gb100_te_nvfp4_block16_cast.cubin",
        ["gb100_amax_partials", "gb100_te_nvfp4_block16_cast", "gb100_nvfp4_cast_known_scale"],
    )
    fn100_p = k100.funcs["gb100_amax_partials"]
    fn100_c = k100.funcs["gb100_te_nvfp4_block16_cast"]
    fn100_k = k100.funcs["gb100_nvfp4_cast_known_scale"]
    _v100p, p100p = make_kernel_params(("u64", x_q.data_ptr()), ("u64", part100.data_ptr()))
    _v100c, p100c = make_kernel_params(
        ("u64", x_q.data_ptr()),
        ("u64", part100.data_ptr()),
        ("u64", fp4_100.data_ptr()),
        ("u64", sf_100.data_ptr()),
        ("u64", amax100.data_ptr()),
    )

    def launch_100_full():
        check_cu(libcuda.cuLaunchKernel(fn100_p, 2048, 1, 1, 256, 1, 1, 64, hstream, p100p, None), "gb100_p")
        check_cu(libcuda.cuLaunchKernel(fn100_c, M_q, 1, 1, 256, 1, 1, 64, hstream, p100c, None), "gb100_c")

    g100_us = bench_cold_l2(launch_100_full)
    q_nv = te.NVFP4Quantizer(
        rowwise=True, columnwise=False, with_rht=False, with_2d_quantization=False, stochastic_rounding=False
    )
    dst_nv = q_nv(x_q)
    deq100_g = dequant_nvfp4_ref(fp4_100[:1024], sf_100[:1024], amax100.item())
    deq100_te = dst_nv.dequantize()[:1024].float()
    cos100 = F.cosine_similarity(deq100_g.flatten(), deq100_te.flatten(), dim=0).item()
    if not torch.isfinite(deq100_g).all() or deq100_g.abs().max().item() == 0.0 or cos100 < 0.99:
        err100 = float("inf")
    else:
        err100 = (deq100_g - deq100_te).abs().max().item()
    del deq100_g, deq100_te

    te100_us = bench_cold_l2(lambda: q_nv.update_quantized(x_q, dst_nv))
    g_sf100 = torch.tensor([2688.0 / amax100.item()], device=DEV, dtype=torch.float32)
    _v100k, p100k = make_kernel_params(
        ("u64", x_q.data_ptr()), ("u64", g_sf100.data_ptr()), ("u64", fp4_100.data_ptr()), ("u64", sf_100.data_ptr())
    )
    g100_known_us = bench_cold_l2(
        lambda: check_cu(libcuda.cuLaunchKernel(fn100_k, M_q, 1, 1, 256, 1, 1, 0, hstream, p100k, None), "gb100_k")
    )
    fi100_us = bench_cold_l2(
        lambda: flashinfer.nvfp4_quantize(x_q, g_sf100, sfLayout=flashinfer.SfLayout.layout_linear, do_shuffle=False)
    )
    log_res("gb100", {
        "godel_us": g100_us,
        "godel_known_scale_us": g100_known_us,
        "max_err": err100,
        "primary_competitor": "TE.NVFP4Quantizer",
        "competitors_us": {
            "TE.NVFP4Quantizer": te100_us,
            "flashinfer.nvfp4_quantize(no_amax)": fi100_us,
        },
    })
    del x_q, part100, fp4_100, sf_100, amax100, dst_nv, g_sf100
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # GB101: DeepSeek-R1 GRPO Clipped Ratio + Schulman KL Fwd + Bwd [16384, 1024]
    # -----------------------------------------------------------------------
    B_gr, S_gr = 16384, 1024
    new_lp = (torch.randn(B_gr, S_gr, device=DEV, dtype=torch.bfloat16) * 0.4 - 2.0)
    old_lp = (new_lp + torch.randn_like(new_lp) * 0.15).bfloat16()
    ref_lp = (new_lp + torch.randn_like(new_lp) * 0.25).bfloat16()
    adv = torch.randn(B_gr, device=DEV, dtype=torch.float32)
    loss_gr_g = torch.empty(B_gr, device=DEV, dtype=torch.float32)
    dlp_g = torch.empty_like(new_lp)
    inv_tot_gr = 1.0 / (B_gr * S_gr)

    k101 = CubinKernel("gb101_rlhf_grpo_clipped_kl_loss.cubin", ["gb101_rlhf_grpo_clipped_kl_loss"])
    fn101 = k101.funcs["gb101_rlhf_grpo_clipped_kl_loss"]
    _v101, p101 = make_kernel_params(
        ("u64", new_lp.data_ptr()),
        ("u64", old_lp.data_ptr()),
        ("u64", ref_lp.data_ptr()),
        ("u64", adv.data_ptr()),
        ("u64", loss_gr_g.data_ptr()),
        ("u64", dlp_g.data_ptr()),
        ("f32", 0.2),
        ("f32", 0.04),
        ("f32", inv_tot_gr),
    )

    def launch_101():
        check_cu(libcuda.cuLaunchKernel(fn101, B_gr, 1, 1, 128, 1, 1, 32, hstream, p101, None), "gb101")

    g101_us = bench_cold_l2(launch_101)
    nlp_ref = new_lp.float().detach().requires_grad_(True)
    olp_ref = old_lp.float()
    rlp_ref = ref_lp.float()
    r_ref = torch.exp(nlp_ref - olp_ref)
    surr_ref = torch.minimum(r_ref * adv[:, None], torch.clamp(r_ref, 0.8, 1.2) * adv[:, None])
    kl_ref = torch.exp(rlp_ref - nlp_ref) - (rlp_ref - nlp_ref) - 1.0
    tok_l_ref = -surr_ref + 0.04 * kl_ref
    row_l_ref = tok_l_ref.mean(dim=-1)
    row_l_ref.mean().backward()
    err101 = max(
        (loss_gr_g - row_l_ref.detach()).abs().max().item(),
        (dlp_g.float() - nlp_ref.grad).abs().max().item(),
    )
    del nlp_ref, olp_ref, rlp_ref, r_ref, surr_ref, kl_ref, tok_l_ref, row_l_ref

    loss_gr_tri = torch.empty_like(loss_gr_g)
    dlp_tri = torch.empty_like(dlp_g)
    tri101_us = bench_cold_l2(
        lambda: _triton_grpo_fwd_bwd_kernel[(B_gr,)](
            new_lp, old_lp, ref_lp, adv, loss_gr_tri, dlp_tri, 0.2, 0.04, inv_tot_gr, S=S_gr, BLOCK_S=1024, num_warps=4
        )
    )

    @torch.compile
    def _ind_grpo_fwd_bwd(nlp, olp, rlp, ad):
        nf = nlp.float()
        of = olp.float()
        rf = rlp.float()
        rat = torch.exp(nf - of)
        rc = torch.clamp(rat, 0.8, 1.2)
        s1 = rat * ad[:, None]
        surr = torch.minimum(s1, rc * ad[:, None])
        dr = rf - nf
        rr = torch.exp(dr)
        loss = (-surr + 0.04 * (rr - dr - 1.0)).mean()
        clipped = ((ad[:, None] > 0.0) & (rat > 1.2)) | ((ad[:, None] < 0.0) & (rat < 0.8))
        d_neg = torch.where(clipped, 0.0, -s1)
        grad = ((d_neg + 0.04 * (1.0 - rr)) * (1.0 / (B_gr * S_gr))).bfloat16()
        return loss, grad

    tc101_us = bench_cold_l2(lambda: _ind_grpo_fwd_bwd(new_lp, old_lp, ref_lp, adv))
    log_res("gb101", {
        "godel_us": g101_us,
        "max_err": err101,
        "primary_competitor": "Triton3.7-LigerGRPO",
        "competitors_us": {
            "Triton3.7-LigerGRPO": tri101_us,
            "torch.compile": tc101_us,
        },
    })
    del new_lp, old_lp, ref_lp, adv, loss_gr_g, dlp_g, loss_gr_tri, dlp_tri

    # -----------------------------------------------------------------------
    # GB102: Generalized JSD (beta=0.5) Fwd + In-Place Bwd [B=4096, V=65536]
    # -----------------------------------------------------------------------
    B_d, V_d = 4096, 65536
    s_orig = (torch.randn(B_d, V_d, device=DEV, dtype=torch.bfloat16) * 1.5)
    t_orig = (torch.randn(B_d, V_d, device=DEV, dtype=torch.bfloat16) * 1.5)
    s_work = torch.empty_like(s_orig)
    loss_d = torch.empty(B_d, device=DEV, dtype=torch.float32)

    k102 = CubinKernel("gb102_distill_jsd_fwd_bwd_v65k.cubin", ["gb102_distill_jsd_fwd_bwd_v65k"], smem_bytes=131584)
    fn102 = k102.funcs["gb102_distill_jsd_fwd_bwd_v65k"]
    _v102, p102 = make_kernel_params(
        ("u64", s_work.data_ptr()), ("u64", t_orig.data_ptr()), ("u64", loss_d.data_ptr()), ("f32", 0.5), ("f32", 1.0 / B_d)
    )

    def launch_102():
        check_cu(libcuda.cuLaunchKernel(fn102, B_d, 1, 1, 512, 1, 1, 131584, hstream, p102, None), "gb102")

    s_work.copy_(s_orig)
    launch_102()
    torch.cuda.synchronize()
    s_sl = s_orig[:128].float().detach().requires_grad_(True)
    t_sl = t_orig[:128].float()
    lq_sl = F.log_softmax(s_sl, dim=-1)
    lp_sl = F.log_softmax(t_sl, dim=-1)
    lm_sl = torch.logaddexp(lp_sl + math.log(0.5), lq_sl + math.log(0.5))
    jsd_unscaled = (0.5 * lp_sl.exp() * (lp_sl - lm_sl) + 0.5 * lq_sl.exp() * (lq_sl - lm_sl)).sum(dim=-1)
    jsd_row_ref = jsd_unscaled / B_d
    jsd_row_ref.sum().backward()
    loss102_got = loss_d[:128] * B_d
    grad102_got = s_work[:128].float() * B_d
    grad102_ref = s_sl.grad * B_d
    err102_loss = ((loss102_got - jsd_unscaled.detach()).abs() / jsd_unscaled.detach().abs().clamp_min(1e-6)).max().item()
    err102_grad = (grad102_got - grad102_ref).abs().max().item() / max(grad102_ref.abs().max().item(), 1e-6)
    if not torch.isfinite(loss102_got).all() or not torch.isfinite(grad102_got).all() or loss102_got.abs().max().item() == 0.0:
        err102 = float("inf")
    else:
        err102 = max(err102_loss, err102_grad)
    del s_sl, t_sl, lq_sl, lp_sl, lm_sl, jsd_unscaled, jsd_row_ref

    g102_us = bench_cold_l2(launch_102, prep_fn=lambda: s_work.copy_(s_orig), warmups=5, iters=15)
    tri102_us = bench_cold_l2(
        lambda: _triton_jsd_fwd_bwd_kernel[(B_d,)](s_work, t_orig, loss_d, 0.5, 1.0 / B_d, V=V_d, BV=16384, num_warps=16),
        prep_fn=lambda: s_work.copy_(s_orig),
        warmups=5,
        iters=15,
    )

    @torch.compile
    def _ind_jsd_chunk(s_c, t_c):
        sf = s_c.float()
        tf = t_c.float()
        lq = F.log_softmax(sf, dim=-1)
        lp = F.log_softmax(tf, dim=-1)
        lm = torch.logaddexp(lp - 0.69314718, lq - 0.69314718)
        q = lq.exp()
        p = lp.exp()
        kl_q = (q * (lq - lm)).sum(dim=-1, keepdim=True)
        loss = ((0.5 * p * (lp - lm) + 0.5 * q * (lq - lm)).sum()) * (1.0 / B_d)
        ds = ((0.5 / B_d) * q * (lq - lm - kl_q)).bfloat16()
        return loss, ds

    def run_tc_jsd():
        tot = 0.0
        for r0 in range(0, B_d, 1024):
            l_c, ds_c = _ind_jsd_chunk(s_work[r0 : r0 + 1024], t_orig[r0 : r0 + 1024])
            s_work[r0 : r0 + 1024].copy_(ds_c)
            tot = tot + l_c
        return tot

    tc102_us = bench_cold_l2(run_tc_jsd, prep_fn=lambda: s_work.copy_(s_orig), warmups=3, iters=10)
    log_res("gb102", {
        "godel_us": g102_us,
        "max_err": err102,
        "primary_competitor": "Triton3.7-LigerJSD",
        "competitors_us": {
            "Triton3.7-LigerJSD": tri102_us,
            "torch.compile": tc102_us,
        },
    })

    # -----------------------------------------------------------------------
    # GB103: Fused KL-Divergence Fwd + In-Place Bwd [B=4096, V=65536]
    # -----------------------------------------------------------------------
    k103 = CubinKernel("gb103_distill_kl_div_fwd_bwd_v65k.cubin", ["gb103_distill_kl_div_fwd_bwd_v65k"], smem_bytes=131584)
    fn103 = k103.funcs["gb103_distill_kl_div_fwd_bwd_v65k"]
    _v103, p103 = make_kernel_params(
        ("u64", s_work.data_ptr()), ("u64", t_orig.data_ptr()), ("u64", loss_d.data_ptr()), ("f32", 1.0 / B_d)
    )

    def launch_103():
        check_cu(libcuda.cuLaunchKernel(fn103, B_d, 1, 1, 512, 1, 1, 131584, hstream, p103, None), "gb103")

    s_work.copy_(s_orig)
    launch_103()
    torch.cuda.synchronize()
    s_sl = s_orig[:128].float().detach().requires_grad_(True)
    t_sl = t_orig[:128].float()
    kl_unscaled = F.kl_div(F.log_softmax(s_sl, dim=-1), F.log_softmax(t_sl, dim=-1), log_target=True, reduction="none").sum(dim=-1)
    kl_row_ref = kl_unscaled / B_d
    kl_row_ref.sum().backward()
    loss103_got = loss_d[:128] * B_d
    grad103_got = s_work[:128].float() * B_d
    grad103_ref = s_sl.grad * B_d
    err103_loss = ((loss103_got - kl_unscaled.detach()).abs() / kl_unscaled.detach().abs().clamp_min(1e-6)).max().item()
    err103_grad = (grad103_got - grad103_ref).abs().max().item() / max(grad103_ref.abs().max().item(), 1e-6)
    if not torch.isfinite(loss103_got).all() or not torch.isfinite(grad103_got).all() or loss103_got.abs().max().item() == 0.0:
        err103 = float("inf")
    else:
        err103 = max(err103_loss, err103_grad)
    del s_sl, t_sl, kl_unscaled, kl_row_ref

    g103_us = bench_cold_l2(launch_103, prep_fn=lambda: s_work.copy_(s_orig), warmups=5, iters=15)
    fla103_us = bench_cold_l2(
        lambda: fla_kl_div_kernel[(B_d,)](
            s_work, t_orig, loss_d, V_d, 1, reduction="batchmean", N=B_d, V=V_d, BV=32768, num_warps=32
        ),
        prep_fn=lambda: s_work.copy_(s_orig),
        warmups=5,
        iters=15,
    )

    @torch.compile
    def _ind_kl_chunk(s_c, t_c):
        lq = F.log_softmax(s_c.float(), dim=-1)
        lp = F.log_softmax(t_c.float(), dim=-1)
        p = lp.exp()
        q = lq.exp()
        loss = (p * (lp - lq)).sum() * (1.0 / B_d)
        ds = ((q - p) * (1.0 / B_d)).bfloat16()
        return loss, ds

    def run_tc_kl():
        tot = 0.0
        for r0 in range(0, B_d, 1024):
            l_c, ds_c = _ind_kl_chunk(s_work[r0 : r0 + 1024], t_orig[r0 : r0 + 1024])
            s_work[r0 : r0 + 1024].copy_(ds_c)
            tot = tot + l_c
        return tot

    tc103_us = bench_cold_l2(run_tc_kl, prep_fn=lambda: s_work.copy_(s_orig), warmups=3, iters=10)
    log_res("gb103", {
        "godel_us": g103_us,
        "max_err": err103,
        "primary_competitor": "FLA.FusedKLDivKernel",
        "competitors_us": {
            "FLA.FusedKLDivKernel": fla103_us,
            "torch.compile": tc103_us,
        },
    })
    del s_orig, t_orig, s_work, loss_d
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # GB104: Qwen2-VL 3D Multimodal RoPE [B=8, S=4096, H_q=28, H_kv=4, D=128]
    # -----------------------------------------------------------------------
    B_r, S_r, HQ_r, HKV_r, D_r = 8, 4096, 28, 4, 128
    N_tok_r = B_r * S_r
    q_in = torch.randn(B_r, S_r, HQ_r, D_r, device=DEV, dtype=torch.bfloat16)
    k_in = torch.randn(B_r, S_r, HKV_r, D_r, device=DEV, dtype=torch.bfloat16)
    pos_ids = torch.randint(0, 8192, (3, B_r, S_r), device=DEV, dtype=torch.int64)
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, D_r, 2, device=DEV, dtype=torch.float32) / D_r))
    angles = torch.arange(8192, device=DEV, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos_cache = torch.cos(angles).contiguous()
    sin_cache = torch.sin(angles).contiguous()
    q_out_g = torch.empty_like(q_in)
    k_out_g = torch.empty_like(k_in)

    k104 = CubinKernel("gb104_qwen2vl_mrope_3d_interleaved.cubin", ["gb104_qwen2vl_mrope_3d_interleaved"])
    fn104 = k104.funcs["gb104_qwen2vl_mrope_3d_interleaved"]
    _v104, p104 = make_kernel_params(
        ("u64", q_in.data_ptr()),
        ("u64", k_in.data_ptr()),
        ("u64", pos_ids.data_ptr()),
        ("u64", cos_cache.data_ptr()),
        ("u64", sin_cache.data_ptr()),
        ("u64", q_out_g.data_ptr()),
        ("u64", k_out_g.data_ptr()),
    )

    def launch_104():
        check_cu(libcuda.cuLaunchKernel(fn104, N_tok_r, 1, 1, 256, 1, 1, 0, hstream, p104, None), "gb104")

    g104_us = bench_cold_l2(launch_104)

    def _mrope_ref(q_t, k_t, pids, cc, sc):
        c3 = torch.cat([cc[pids[0], :16], cc[pids[1], 16:40], cc[pids[2], 40:64]], dim=-1)[:, :, None, :]
        s3 = torch.cat([sc[pids[0], :16], sc[pids[1], 16:40], sc[pids[2], 40:64]], dim=-1)[:, :, None, :]
        qf = q_t.float()
        kf = k_t.float()
        qo = torch.cat([qf[..., :64] * c3 - qf[..., 64:] * s3, qf[..., 64:] * c3 + qf[..., :64] * s3], dim=-1).bfloat16()
        ko = torch.cat([kf[..., :64] * c3 - kf[..., 64:] * s3, kf[..., 64:] * c3 + kf[..., :64] * s3], dim=-1).bfloat16()
        return qo, ko

    qo_ref, ko_ref = _mrope_ref(q_in[:2], k_in[:2], pos_ids[:, :2], cos_cache, sin_cache)
    err104 = max(
        (q_out_g[:2].float() - qo_ref.float()).abs().max().item(),
        (k_out_g[:2].float() - ko_ref.float()).abs().max().item(),
    )
    del qo_ref, ko_ref

    q_out_tri = torch.empty_like(q_in)
    k_out_tri = torch.empty_like(k_in)
    tri104_us = bench_cold_l2(
        lambda: _triton_qwen2vl_mrope_kernel[(N_tok_r,)](
            q_in, k_in, pos_ids, cos_cache, sin_cache, q_out_tri, k_out_tri,
            N_TOK=N_tok_r, HQ=HQ_r, HKV=HKV_r, HD=D_r, num_warps=4,
        )
    )
    ind_mrope = torch.compile(_mrope_ref)
    tc104_us = bench_cold_l2(lambda: ind_mrope(q_in, k_in, pos_ids, cos_cache, sin_cache))
    log_res("gb104", {
        "godel_us": g104_us,
        "max_err": err104,
        "primary_competitor": "Triton3.7-LigerMRoPE",
        "competitors_us": {
            "Triton3.7-LigerMRoPE": tri104_us,
            "torch.compile": tc104_us,
        },
    })
    del q_in, k_in, pos_ids, cos_cache, sin_cache, q_out_g, k_out_g, q_out_tri, k_out_tri
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # GB105: Fused GeGLU Forward + Backward [N=16384, D=14336] BF16
    # -----------------------------------------------------------------------
    N_ge, D_ge = 16384, 14336
    a_ge = torch.randn(N_ge, D_ge, device=DEV, dtype=torch.bfloat16)
    b_ge = torch.randn(N_ge, D_ge, device=DEV, dtype=torch.bfloat16)
    dy_ge = torch.randn(N_ge, D_ge, device=DEV, dtype=torch.bfloat16)
    y_ge_g = torch.empty_like(a_ge)
    da_ge_g = torch.empty_like(a_ge)
    db_ge_g = torch.empty_like(a_ge)

    k105 = CubinKernel("gb105_geglu_dyt_fwd_bwd.cubin", ["gb105_geglu_fwd", "gb105_geglu_bwd"])
    fn105_f = k105.funcs["gb105_geglu_fwd"]
    fn105_b = k105.funcs["gb105_geglu_bwd"]
    _v105f, p105f = make_kernel_params(("u64", a_ge.data_ptr()), ("u64", b_ge.data_ptr()), ("u64", y_ge_g.data_ptr()))
    _v105b, p105b = make_kernel_params(
        ("u64", a_ge.data_ptr()),
        ("u64", b_ge.data_ptr()),
        ("u64", dy_ge.data_ptr()),
        ("u64", da_ge_g.data_ptr()),
        ("u64", db_ge_g.data_ptr()),
    )

    def launch_105():
        check_cu(libcuda.cuLaunchKernel(fn105_f, 28672, 1, 1, 256, 1, 1, 0, hstream, p105f, None), "gb105_f")
        check_cu(libcuda.cuLaunchKernel(fn105_b, 57344, 1, 1, 256, 1, 1, 0, hstream, p105b, None), "gb105_b")

    g105_us = bench_cold_l2(launch_105, warmups=5, iters=15)

    a_sl = a_ge[:512].float().detach().requires_grad_(True)
    b_sl = b_ge[:512].float().detach().requires_grad_(True)
    y_sl = F.gelu(a_sl, approximate="tanh") * b_sl
    y_sl.backward(dy_ge[:512].float())
    err105 = max(
        (y_ge_g[:512].float() - y_sl.detach()).abs().max().item(),
        (da_ge_g[:512].float() - a_sl.grad).abs().max().item(),
        (db_ge_g[:512].float() - b_sl.grad).abs().max().item(),
    )
    del a_sl, b_sl, y_sl

    n_el105 = N_ge * D_ge
    grid105 = (triton.cdiv(n_el105, 1024),)

    def run_tri_105():
        _triton_geglu_fwd_kernel[grid105](a_ge, b_ge, y_ge_g, n_el105, BLOCK=1024, num_warps=4)
        _triton_geglu_bwd_kernel[grid105](a_ge, b_ge, dy_ge, da_ge_g, db_ge_g, n_el105, BLOCK=1024, num_warps=4)

    tri105_us = bench_cold_l2(run_tri_105, warmups=5, iters=15)

    @torch.compile
    def _ind_geglu_fwd(a_t, b_t):
        return (F.gelu(a_t.float(), approximate="tanh") * b_t.float()).bfloat16()

    @torch.compile
    def _ind_geglu_bwd(a_t, b_t, dy_t):
        af = a_t.float()
        bf = b_t.float()
        dyf = dy_t.float()
        a2 = af * af
        t = torch.tanh(0.79788456 * af * (1.0 + 0.044715 * a2))
        h = 0.5 * (1.0 + t)
        dg = h + 0.5 * af * (1.0 - t * t) * 0.79788456 * (1.0 + 0.134145 * a2)
        return (dyf * bf * dg).bfloat16(), (dyf * af * h).bfloat16()

    tc105_us = bench_cold_l2(
        lambda: (_ind_geglu_fwd(a_ge, b_ge), _ind_geglu_bwd(a_ge, b_ge, dy_ge)),
        warmups=5,
        iters=15,
    )
    log_res("gb105", {
        "godel_us": g105_us,
        "max_err": err105,
        "primary_competitor": "Triton3.7-LigerGeGLU",
        "competitors_us": {
            "Triton3.7-LigerGeGLU": tri105_us,
            "torch.compile": tc105_us,
        },
    })
    return out


if __name__ == "__main__":
    res = run_suite()
    Path(sys.argv[1]).write_text(json.dumps(res, indent=2), encoding="utf-8")
'''


def run_cmd(cmd: List[str], cwd: Path = ROOT, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd), input=stdin_bytes, capture_output=True)
    if proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(1)
    return proc


def run_ssh(remote_cmd: str, stdin_bytes: bytes | None = None, retries: int = 6) -> subprocess.CompletedProcess:
    last_proc = None
    for attempt in range(1, retries + 1):
        proc = subprocess.run(SSH_BASE + [remote_cmd], cwd=str(ROOT), input=stdin_bytes, capture_output=True)
        if proc.returncode == 0:
            return proc
        last_proc = proc
        if proc.returncode == 255 and attempt < retries:
            time.sleep(2.0 * attempt)
            continue
        break
    assert last_proc is not None
    print(f"SSH FAIL (exit {last_proc.returncode}): {remote_cmd}", file=sys.stderr)
    if last_proc.stdout:
        print(last_proc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
    if last_proc.stderr:
        print(last_proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
    sys.exit(1)


def parse_ptxas(text: str) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    cur: str | None = None
    stk = st = ld = -1
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            stk = st = ld = -1
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp and cur is not None:
            stk, st, ld = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            continue
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_rg and cur is not None:
            stats[cur] = {"regs": int(m_rg.group(1)), "stack_bytes": stk, "spill_stores": st, "spill_loads": ld}
            cur = None
    return stats


def geomean(xs: List[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0


def write_readme(summary: Dict[str, Any]) -> None:
    vers = summary["versions"]
    rows = summary["deliverables"]
    lines = [
        "# GB300 Pack 7 (`gb91..gb105`): 15 Formally Verified Pure-Gödel Blackwell `sm_103a` Kernels vs `quack 0.5.0`, `TransformerEngine 2.16.0`, `fla 0.5.2`, `Triton 3.7`, & `PyTorch 2.13`",
        "",
        "Head-to-head Cold-L2 evaluation on **NVIDIA GB300** (`sm_103a`, `152` SMs @ `2070 MHz`, `8.0 TB/s` HBM3e, `2,500 TFLOP/s` BF16 dense `tcgen05`) comparing **100% formally verified (`PROVED+GKERNEL`) Pure-Gödel PTX 8.8 (`--target nvptx64-sm103a`)** kernels against upstream:",
        f"- **Tri Dao's `quack {vers['quack']}`** (Blackwell `sm100/sm103` CuTe-DSL: `rmsnorm`, `layernorm_fwd`, `softmax`, `cross_entropy`, `topk`, `gemm_act`, `gemm_gated`)",
        f"- **NVIDIA `TransformerEngine {vers['transformer_engine']}`** (`RMSNorm`, `LayerNorm`, `Float8CurrentScalingQuantizer`, `MXFP8Quantizer`, `NVFP4Quantizer`)",
        f"- **`fla {vers['fla']}`** (`FusedCrossEntropyLoss`, `fused_kl_div.kl_div_kernel`) & **`FlashInfer {vers['flashinfer']}`** (`rmsnorm`, `silu_and_mul`, `mxfp8_quantize`, `nvfp4_quantize`)",
        f"- **Hand-Tuned `Triton {vers['triton']}`** (`Liger-GRPO`, `Liger-JSD`, `Liger-mRoPE`, `Liger-GeGLU`) & **`PyTorch {vers['torch']}` (`torch.compile` Inductor + `cuBLASLt`)**",
        "",
        "## Verification, Hygiene & Timing Rigor Summary",
        "",
        "| Gate | Verified Result |",
        "|---|---|",
        f"| Formal Verification | **15 / 15 `.gl` files (`gb91..gb105`)**: **{summary['total_vcs']} / {summary['total_vcs']} VCs `PROVED+GKERNEL`**, `0` open, `0` slow (`--slow-vc-ms 500`), `0 ! Div`, `0` axioms |",
        "| Format & Strict Lint | `./bin/godel fmt --check` (`15/15` canonical) · `./bin/godel lint --strict` (`0` warnings) |",
        f"| Native PTX & Spill Gate | `./bin/godel build --target nvptx64-sm103a` -> `ptxas -arch=sm_103a -O3 -v`: **{len(summary['ptxas'])} / {len(summary['ptxas'])} entry functions `0 B` stack, `0 B` spill stores, `0 B` spill loads** |",
        "| Cold-L2 Timing Protocol | `256 MiB` HBM L2 scrub (`L2_SCRUB.zero_()`) + `torch.cuda._sleep(50_000)` before every CUDA hardware event (`ev0..ev1`) median; autotuning & JIT completed during warmup |",
        f"| Overall Head-to-Head Standing | **{summary['wins_vs_primary']} / 15 wins (`>= 1.00×`) vs Primary SOTA** (`{summary['geomean_vs_primary']:.2f}×` geomean) · **{summary['wins_vs_pytorch_tc']} / 15 wins vs PyTorch/`torch.compile`** (`{summary['geomean_vs_pytorch_tc']:.2f}×` geomean) |",
        "",
        "## Complete Cold-L2 GB300 Results (`gb91..gb105`)",
        "",
        "Speedup ratios are `Competitor_us / Godel_us` (**`> 1.00×` means Pure-Gödel is faster**; `< 1.00×` is an honest loss). Throughput shows **TFLOP/s** for `tcgen05` GEMMs (`gb96`, `gb97`, `%` of `2,500 TFLOP/s` BF16 peak) and algorithmic **GB/s** for memory-bound kernels (`%` of `8,000 GB/s` HBM3e peak).",
        "",
        "| ID | Deliverable & Shape | Regs | Gödel µs | Throughput | %Roof | Primary SOTA (µs) | **G / Primary** | Runner-Up / Inductor (µs) | **G / 2nd** | MaxErr |",
        "|---|---|---:|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for r in rows:
        tp_s = f"**{r['godel_tflops']:.1f} TF/s**" if r["kind"] == "gemm" else f"**{r['godel_gbps']:.0f} GB/s**"
        p_name = r["primary_competitor"]
        p_us = r["primary_us"]
        s_name = r["secondary_competitor"]
        s_us = r["secondary_us"]
        gp_s = f"**{r['speedup_vs_primary']:.2f}×**" if r["speedup_vs_primary"] >= 1.0 else f"{r['speedup_vs_primary']:.2f}×"
        gs_s = f"**{r['speedup_vs_secondary']:.2f}×**" if r["speedup_vs_secondary"] >= 1.0 else f"{r['speedup_vs_secondary']:.2f}×"
        lines.append(
            f"| `{r['id']}` | {r['title']} (`{r['shape']}`) | {r['regs']} | {r['godel_us']:.2f} | {tp_s} | {r['pct_roofline']:.1f}% | "
            f"`{p_name}` ({p_us:.2f}) | {gp_s} | `{s_name}` ({s_us:.2f}) | {gs_s} | `{r['max_err']:.6f}` |"
        )
    lines += [
        "",
        "## Architectural Highlights & Honest Engineering Notes",
        "",
        "- **Single-Pass Register-Resident `Vec4U32` Reductions (`gb91..gb93`):** Each `256`-thread CTA holds all `8,192` BF16 elements of a row (`16 KiB`) in `16` `u32` registers (`4 x ld.global.nc.v4.u32`), avoiding any HBM re-read or shared-memory staging of `x`, with centered 2-stage register variance in `gb92` and 1-barrier Milakov-Gimelshein online `(max, sum_exp2)` combine in `gb93`.",
        "- **2-Pass `red.shared.add.u32` Radix Top-32 (`gb95`):** Bijective order-preserving `u16` key mapping (`gb95_ord16_roundtrip` machine-proved in `gkernel`) + 2-digit `256`-bin shared histogram (`red.shared.add.u32`) + 5-stage Warp-0 `u32` bitonic sort (`32` HW registers, `0 B` spills, `0.000000` error).",
        "- **Persistent `76`-Cluster `cta_group::2` `tcgen05` + 2D TMA (`gb96`, `gb97`):** 7-stage `224 KiB` SMEM pipeline with `SWIZZLE_128B` 2D TMA (`tma_load_2d_2cta`), double-buffered `2 x 256`-col TMEM, Blackwell SFU `tanh.approx.f32` GELU (`gb96`), and register-adjacent `(gate, up)` SwiGLU (`gb97`, eliminating `128 MiB` of pre-activation HBM traffic).",
        "- **Branchless `f32_to_bits` `E8M0` & Hardware `e2m1x8` Casts (`gb98..gb100`):** Exact OCP MXFP8 `ceil(log2(amax / 448)) + 127` in 3 integer ops (`gb99`) and native Blackwell `cvt.rn.satfinite.e2m1x2.f32` (`gb100`), matching NVIDIA `TransformerEngine 2.16.0` dequantized outputs.",
        "- **L1-SMEM Student Caching + Overflow-Proof JSD/KL Distillation (`gb102`, `gb103`):** Caches `student_logits[row]` (`128 KiB`) in L1 Shared Memory on Pass 1 while `teacher_logits[row]` (`19 MiB` active across 152 SMs) stays hot in L2, cutting `student` HBM reads from `2x -> 1x` with `0` materialized `[4096, 65536]` probability tensors. Note on `gb94`: Pure-Gödel and `fla.modules.FusedCrossEntropyLoss` both compute full `label_smoothing=0.1 + z_loss`, whereas `quack.cross_entropy` implements `label_smoothing=0, z_loss=0`.",
        "",
        "## Reproducing",
        "",
        "```sh",
        "# Fast local verification + PTX 8.8 compilation gate (< 1.5 s):",
        "python3 bench/gb300/p7_quack_te_posttrain/run_p7.py --local-only",
        "",
        "# Full locked live GB300 Cold-L2 benchmark + results_p7.json + README.md generation:",
        "python3 bench/gb300/p7_quack_te_posttrain/run_p7.py",
        "```",
        "",
    ]
    (PACK_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true", help="Run local hygiene, gkernel proofs, and sm_103a PTX build only")
    args = ap.parse_args()

    gl_files = [str((PACK_DIR / f"{d['file']}.gl").relative_to(ROOT)) for d in DELIVERABLES]

    print("=== [1/4] Static Hygiene & 100% Formal Verification Gate (15 .gl files) ===")
    for rel in gl_files:
        src = (ROOT / rel).read_text(encoding="utf-8")
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
        code = re.sub(r"//.*", "", code)
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", code), f"Found ! Div effect in {rel}"
        assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), f"Found axiom in {rel}"

    run_cmd([GODEL, "fmt", "--check"] + gl_files)
    print(f"  PASS [fmt  ] {len(gl_files)}/{len(gl_files)} files 100% canonical")

    run_cmd([GODEL, "lint", "--strict"] + gl_files)
    print(f"  PASS [lint ] {len(gl_files)}/{len(gl_files)} files 0 warnings (--strict)")

    p_prove = run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500"] + gl_files)
    prove_txt = p_prove.stdout.decode("utf-8")
    total_vcs = sum(int(m.group(1)) for m in re.finditer(r"\[ok\]\s+\S+\s+(\d+)\s+verified", prove_txt))
    print(f"  PASS [prove] {len(gl_files)}/{len(gl_files)} files 100% PROVED+GKERNEL ({total_vcs} VCs, 0 open, 0 slow, 0 ! Div, 0 axioms)")

    print("\n=== [2/4] Native Pure-Godel PTX 8.8 (`--target nvptx64-sm103a`) Compilation ===")
    with tempfile.TemporaryDirectory(prefix="godel-p7-") as td:
        tmpd = Path(td)
        for d in DELIVERABLES:
            src_rel = str((PACK_DIR / f"{d['file']}.gl").relative_to(ROOT))
            out_ptx = tmpd / f"{d['file']}.ptx"
            run_cmd([GODEL, "build", "--target", "nvptx64-sm103a", src_rel, "-o", str(out_ptx)])
            ptx_txt = out_ptx.read_text(encoding="utf-8")
            assert ".version 8.8" in ptx_txt and ".target sm_103a" in ptx_txt, f"Bad PTX header in {d['file']}"
            assert ".local" not in ptx_txt, f"Found .local spill in {d['file']}.ptx"
        print("  PASS [ptx  ] 15/15 PTX 8.8 (sm_103a) modules built with 0 .local spills")

        if args.local_only:
            print("\n=== [--local-only] Local verification & PTX build gates PASSED! ===")
            return

        (tmpd / "remote_bench_p7.py").write_text(REMOTE_BENCH_SCRIPT, encoding="utf-8")
        tar_proc = subprocess.run(["tar", "-C", str(tmpd), "-cf", "-", "."], capture_output=True, check=True)
        remote_dir = f"/tmp/godel_p7_{os.getpid()}"

        try:
            print(f"\n=== [3/4] Live `ptxas -arch=sm_103a -O3 -v` Spill Audit & Locked GB300 Execution ({remote_dir}) ===")
            run_ssh(f"mkdir -p {remote_dir} && tar -C {remote_dir} -xf -", stdin_bytes=tar_proc.stdout)

            p_as = run_ssh(
                f"set -e; cd {remote_dir}; "
                "for f in $(ls gb*.ptx | sort); do "
                "  /usr/local/cuda/bin/ptxas -arch=sm_103a -O3 -v $f -o ${f%.ptx}.cubin 2>&1; "
                "done"
            )
            ptxas_stats = parse_ptxas(p_as.stdout.decode("utf-8"))
            assert len(ptxas_stats) >= 19, f"Expected >=19 entry functions, got {len(ptxas_stats)}"
            for fn_name, st in ptxas_stats.items():
                assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, (
                    f"Spill detected in {fn_name}: {st}"
                )
            print(f"  PASS [ptxas] {len(ptxas_stats)}/{len(ptxas_stats)} sm_103a entry functions assembled with 0 B stack / 0 B spills!")

            p_live = run_ssh(
                f"set -e; cd {remote_dir}; "
                f"{GPU_LOCK} {VENV_PY} remote_bench_p7.py out_p7.json"
            )
            print(p_live.stdout.decode("utf-8").strip())

            p_json = run_ssh(f"cat {remote_dir}/out_p7.json")
            live_data = json.loads(p_json.stdout.decode("utf-8"))
        finally:
            subprocess.run(SSH_BASE + [f"rm -rf {remote_dir}"], capture_output=True)
            print(f"  CLEAN [ssh ] removed remote scratch dir {remote_dir}")

    print("\n=== [4/4] Accuracy Gate, Roofline Accounting & Artifact Generation ===")
    rows: List[Dict[str, Any]] = []
    primary_ratios: List[float] = []
    secondary_ratios: List[float] = []

    hdr = (
        f"{'ID':5s} | {'Deliverable':34s} | {'Regs':>4s} | {'Godel us':>8s} | {'Metric':>12s} | {'%Roof':>6s} | "
        f"{'Primary (us)':>28s} | {'G/Pri':>6s} | {'G/2nd':>6s} | {'MaxErr':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for d in DELIVERABLES:
        kid = d["id"]
        b = live_data["benchmarks"][kid]
        assert b["max_err"] <= d["tol"], f"Accuracy gate failed on {kid}: {b['max_err']} > {d['tol']}"
        g_us = b["godel_us"]
        g_tflops = (d["flops"] / (g_us * 1e-6)) / 1e12
        g_gbps = (d["bytes"] / (g_us * 1e-6)) / 1e9
        pct_roof = (100.0 * g_tflops / ROOFLINE_BF16_TFLOPS) if d["kind"] == "gemm" else (100.0 * g_gbps / ROOFLINE_HBM_GBS)

        comps: Dict[str, float] = b["competitors_us"]
        pri_name = b["primary_competitor"]
        pri_us = comps[pri_name]
        other_items = [(k, v) for k, v in comps.items() if k != pri_name]
        sec_name, sec_us = other_items[0]

        r_pri = pri_us / g_us
        r_sec = sec_us / g_us
        primary_ratios.append(r_pri)
        secondary_ratios.append(r_sec)

        regs = ptxas_stats[d["entry"]]["regs"]
        m_str = f"{g_tflops:7.1f} TF/s" if d["kind"] == "gemm" else f"{g_gbps:7.0f} GB/s"
        p_str = f"{pri_name} ({pri_us:.1f})"
        print(
            f"{kid:5s} | {d['title']:34s} | {regs:4d} | {g_us:8.2f} | {m_str:>12s} | {pct_roof:5.1f}% | "
            f"{p_str:>28s} | {r_pri:5.2f}x | {r_sec:5.2f}x | {b['max_err']:8.6f}"
        )

        rows.append({
            "id": kid,
            "file": d["file"],
            "title": d["title"],
            "shape": d["shape"],
            "kind": d["kind"],
            "regs": regs,
            "godel_us": round(g_us, 2),
            "godel_tflops": round(g_tflops, 2),
            "godel_gbps": round(g_gbps, 1),
            "pct_roofline": round(pct_roof, 1),
            "max_err": round(b["max_err"], 6),
            "primary_competitor": pri_name,
            "primary_us": round(pri_us, 2),
            "speedup_vs_primary": round(r_pri, 3),
            "secondary_competitor": sec_name,
            "secondary_us": round(sec_us, 2),
            "speedup_vs_secondary": round(r_sec, 3),
            "all_competitors_us": {k: round(v, 2) for k, v in comps.items()},
        })

    summary = {
        "pack": "p7_quack_te_posttrain",
        "gpu": live_data["gpu_name"],
        "compute_capability": live_data["cc"],
        "versions": live_data["versions"],
        "total_vcs": total_vcs,
        "ptxas": ptxas_stats,
        "geomean_vs_primary": round(geomean(primary_ratios), 3),
        "wins_vs_primary": sum(1 for r in primary_ratios if r >= 1.0),
        "geomean_vs_pytorch_tc": round(geomean(secondary_ratios), 3),
        "wins_vs_pytorch_tc": sum(1 for r in secondary_ratios if r >= 1.0),
        "deliverables": rows,
    }
    (PACK_DIR / "results_p7.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_readme(summary)
    print("-" * len(hdr))
    print(
        f"GEOMEAN vs Primary SOTA: {summary['geomean_vs_primary']:.3f}x ({summary['wins_vs_primary']}/15 wins) | "
        f"vs Secondary/Inductor: {summary['geomean_vs_pytorch_tc']:.3f}x ({summary['wins_vs_pytorch_tc']}/15 wins)"
    )
    print(f"Wrote {PACK_DIR / 'results_p7.json'} and {PACK_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
