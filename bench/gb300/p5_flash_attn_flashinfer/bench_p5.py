#!/usr/bin/env python3
"""GB300 Pack 5 (`gb61..gb75`) live harness (runs on a GB300 node under the GPU lock).

Interpreter: the monorepo venv (`torch 2.13`, `flashinfer 0.6.17`, `triton 3.7.1`, FA4
`flash_attn.cute`). Pure-Gödel kernels are `ptxas -O3 -arch=sm_103a` cubins launched through
ctypes `libcuda.so.1` on torch's stream, fed the *same* torch tensors as the upstream library
calls. Every Gödel output is checked against an FP32/FP64 torch reference (`max_err`,
`cos_sim >= 0.9995`) and, where the library computes the identical function, against the
library output as well.

Usage: bench_p5.py <cubin_dir> <out.json> [--only gb61,gb73,...]
"""

from __future__ import annotations

import json
import math
import os
import sys
import traceback
import warnings
from typing import Any, Callable, Dict, List

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p5_common import SM_SCALE, CudaDriver, acc_stats, alibi_slopes, attn_ref_rows, attn_tmaps, bench_cold  # noqa: E402

try:
    import flashinfer
except Exception as e:  # pragma: no cover
    flashinfer = None
    print(f"WARN flashinfer import failed: {e}", file=sys.stderr)

try:
    from flash_attn.cute import interface as fa4
except Exception as e:  # pragma: no cover
    fa4 = None
    print(f"WARN flash_attn.cute import failed: {e}", file=sys.stderr)

REG: Dict[str, Callable[["Ctx"], Dict[str, Any]]] = {}


def bench(kid: str):
    def deco(f):
        REG[kid] = f
        return f
    return deco


class Ctx:
    def __init__(self, cubin_dir: str) -> None:
        self.drv = CudaDriver()
        self.cubin_dir = cubin_dir

    def kernel(self, name: str, grid, block: int, smem: int, args: List[Any], cubin: str | None = None):
        path = os.path.join(self.cubin_dir, (cubin or name) + ".cubin")
        fn = self.drv.load(path, name, smem)
        return self.drv.launcher(fn, grid, block, smem, args)


def lib_entry(name: str, fn: Callable[[], Any], **extra: Any) -> Dict[str, Any]:
    try:
        r = bench_cold(fn)
        r.update(extra)
        r["name"] = name
        return r
    except Exception as e:
        return {"name": name, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def bf16_rand(*shape: int, scale: float = 1.0) -> torch.Tensor:
    return (torch.randn(*shape, device="cuda", dtype=torch.float32) * scale).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# gb73: silu_and_mul
# ---------------------------------------------------------------------------
@bench("gb73")
def b73(cx: Ctx) -> Dict[str, Any]:
    N, D = 16384, 14336
    x = bf16_rand(N, 2 * D, scale=2.0)
    out = torch.empty(N, D, device="cuda", dtype=torch.bfloat16)
    go = cx.kernel("gb73_fi_silu_and_mul_bf16", (7, N), 128, 0, [x, out])
    go()
    torch.cuda.synchronize()
    xf = x.float()
    ref = F.silu(xf[:, :D]) * xf[:, D:]
    acc = acc_stats(out, ref)
    lib_out = flashinfer.activation.silu_and_mul(x)
    acc["max_err_vs_lib"] = float((lib_out.float() - out.float()).abs().max().item())
    acc["lib_max_err_vs_ref"] = float((lib_out.float() - ref).abs().max().item())
    del xf, ref, lib_out
    res = {"godel": bench_cold(go), "acc": acc, "libs": []}
    o2 = torch.empty_like(out)
    res["libs"].append(lib_entry("flashinfer.activation.silu_and_mul", lambda: flashinfer.activation.silu_and_mul(x, out=o2)))
    res["libs"].append(lib_entry("torch (F.silu(x[:, :D]) * x[:, D:])", lambda: F.silu(x[:, :D]) * x[:, D:]))
    cfn = torch.compile(lambda t: F.silu(t[:, :D]) * t[:, D:])
    res["libs"].append(lib_entry("torch.compile (Inductor/Triton 3.7)", lambda: cfn(x)))
    res["bytes"] = N * 2 * D * 2 + N * D * 2
    res["flops"] = None
    return res


# ---------------------------------------------------------------------------
# gb61..gb66: FlashAttention-2 forward family
# ---------------------------------------------------------------------------
_ACFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "attn_cfg_p5.json")))
ATTN_TC = int(_ACFG.get("TC", 0)) == 1  # tcgen05 kernels take [tensor maps (Q, K, V), o, (sched), ...]


def acfg(kid: str) -> Dict[str, int]:
    """Launch config of attention kernel `kid` (per-kernel entries of `attn_cfg_p5.json` override the globals)."""
    c = dict(_ACFG)
    c.update(_ACFG.get("per", {}).get(kid, {}))
    return {"smem": int(c["smem"]), "BR": int(c["BR"]), "threads": int(c["threads"]), "kv_box": int(c.get("kv_box", 64)), "grid": int(c.get("grid", 0))}


GODEL_ONLY = os.environ.get("P5_GODEL_ONLY") == "1"


def flops_causal(B: int, H: int, S: int, D: int = 128) -> float:
    # FA convention: 4 * S^2/2 * D per (b, h)
    return 4.0 * B * H * (S * S / 2.0) * D


def flops_window(B: int, H: int, S: int, W: int, D: int = 128) -> float:
    n = sum(min(q + 1, W) for q in range(S))
    return 4.0 * B * H * n * D


def attn_fwd_common(cx: Ctx, kid: str, name: str, B: int, S: int, H: int, HKV: int, mode: str) -> Dict[str, Any]:
    D = 128
    q = bf16_rand(B, S, H, D)
    k = bf16_rand(B, S, HKV, D)
    v = bf16_rand(B, S, HKV, D)
    o = torch.empty(B, S, H, D, device="cuda", dtype=torch.bfloat16)
    ac = acfg(kid)
    args: List[Any] = [attn_tmaps(cx.drv, q, k, v, ac["kv_box"]), o] if ATTN_TC else [q, k, v, o]
    if ac["grid"]:
        args.append(torch.zeros(2, device="cuda", dtype=torch.int32))  # self-resetting dynamic work counter
    slopes = None
    if mode == "alibi":
        slopes = alibi_slopes(H)
        args.append(slopes)
    nqb = S // ac["BR"]
    go = cx.kernel(name, (ac["grid"] or nqb * B * H,), ac["threads"], ac["smem"], args)
    go()
    torch.cuda.synchronize()
    group = H // HKV
    errs = []
    worst: Dict[str, float] = {"max_err": 0.0, "mean_err": 0.0, "cos_sim": 1.0, "finite": True}
    for b, h in [(0, 0), (B - 1, H - 1), (1 % B, 13 % H)]:
        ref = attn_ref_rows(q[b, :, h], k[b, :, h // group], v[b, :, h // group], mode, float(slopes[h]) if slopes is not None else 0.0)
        st = acc_stats(o[b, :, h], ref)
        errs.append(st)
        worst["max_err"] = max(worst["max_err"], st["max_err"])
        worst["mean_err"] = max(worst["mean_err"], st["mean_err"])
        worst["cos_sim"] = min(worst["cos_sim"], st["cos_sim"])
        worst["finite"] = worst["finite"] and st["finite"]
    worst["finite"] = worst["finite"] and bool(torch.isfinite(o.float()).all().item())
    res: Dict[str, Any] = {"acc": worst, "libs": []}
    if mode == "window":
        res["flops"] = flops_window(B, H, S, 512)
    else:
        res["flops"] = flops_causal(B, H, S)
    res["bytes"] = (2 * B * S * H * D + 2 * B * S * HKV * D) * 2
    res["godel"] = bench_cold(go)
    if GODEL_ONLY:
        return res
    # ---- FA4 (flash_attn.cute, Blackwell tcgen05) ----
    if fa4 is not None:
        kw: Dict[str, Any] = dict(causal=True)
        if mode == "window":
            kw["window_size"] = (511, 0)
        if mode == "softcap":
            kw["softcap"] = 50.0
        if mode != "alibi":
            try:
                o4 = fa4.flash_attn_func(q, k, v, **kw)
                o4 = o4[0] if isinstance(o4, tuple) else o4
                e = float((o4.float() - o.float()).abs().max().item())
                res["libs"].append(lib_entry("flash_attn.cute FA4 flash_attn_func (tcgen05)", lambda: fa4.flash_attn_func(q, k, v, **kw), max_err_vs_godel=e))
            except Exception as ex:
                res["libs"].append({"name": "flash_attn.cute FA4 flash_attn_func (tcgen05)", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    # ---- flashinfer ragged prefill ----
    if flashinfer is not None:
        try:
            ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
            w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
            ind = torch.arange(B + 1, device="cuda", dtype=torch.int32) * S
            pkw: Dict[str, Any] = dict(causal=True, q_data_type=torch.bfloat16, sm_scale=SM_SCALE)
            if mode == "window":
                pkw["window_left"] = 511
            if mode == "softcap":
                pkw["logits_soft_cap"] = 50.0
            if mode == "alibi":
                pkw["pos_encoding_mode"] = "ALIBI"
            w.plan(ind, ind, H, HKV, D, **pkw)
            qf, kf, vf = q.view(B * S, H, D), k.view(B * S, HKV, D), v.view(B * S, HKV, D)
            ofi = w.run(qf, kf, vf)
            e = float((ofi.float().view(B, S, H, D) - o.float()).abs().max().item())
            res["libs"].append(lib_entry("flashinfer BatchPrefillWithRaggedKVCacheWrapper", lambda: w.run(qf, kf, vf), max_err_vs_godel=e))
        except Exception as ex:
            res["libs"].append({"name": "flashinfer BatchPrefillWithRaggedKVCacheWrapper", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    # ---- PyTorch SDPA (cuDNN / flash backend) for plain causal ----
    if mode == "causal":
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        res["libs"].append(lib_entry("torch F.scaled_dot_product_attention (cuDNN SDPA)", lambda: F.scaled_dot_product_attention(qt, kt, vt, is_causal=True, enable_gqa=group > 1)))
    # ---- FlexAttention (torch.compile -> Triton 3.7) ----
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention
        qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if mode == "window":
            def mask_mod(b_, h_, qi, ki):
                return (ki <= qi) & (qi - ki <= 511)
        else:
            def mask_mod(b_, h_, qi, ki):
                return ki <= qi
        bm = create_block_mask(mask_mod, None, None, S, S, device="cuda")
        score_mod = None
        if mode == "softcap":
            def score_mod(sc, b_, h_, qi, ki):
                return 50.0 * torch.tanh(sc / 50.0)
        if mode == "alibi":
            sl = slopes

            def score_mod(sc, b_, h_, qi, ki):
                return sc + sl[h_] * (ki - qi)
        flex = torch.compile(flex_attention)
        fo = flex(qt, kt, vt, score_mod=score_mod, block_mask=bm, enable_gqa=group > 1)
        e = float((fo.transpose(1, 2).float() - o.float()).abs().max().item())
        res["libs"].append(lib_entry("torch FlexAttention (torch.compile/Triton 3.7)", lambda: flex(qt, kt, vt, score_mod=score_mod, block_mask=bm, enable_gqa=group > 1), max_err_vs_godel=e))
    except Exception as ex:
        res["libs"].append({"name": "torch FlexAttention (torch.compile/Triton 3.7)", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    return res


@bench("gb61")
def b61(cx: Ctx) -> Dict[str, Any]:
    return attn_fwd_common(cx, "gb61", "gb61_fa2_mha_fwd_d128", 4, int(_ACFG.get("S", 4096)), 32, 32, "causal")


@bench("gb62")
def b62(cx: Ctx) -> Dict[str, Any]:
    return attn_fwd_common(cx, "gb62", "gb62_fa2_gqa_fwd_h32_kv8", 4, 4096, 32, 8, "causal")


@bench("gb63")
def b63(cx: Ctx) -> Dict[str, Any]:
    return attn_fwd_common(cx, "gb63", "gb63_fa2_sliding_window_w512", 4, 8192, 32, 32, "window")


@bench("gb64")
def b64(cx: Ctx) -> Dict[str, Any]:
    return attn_fwd_common(cx, "gb64", "gb64_fa2_softcap_gemma2_d128", 4, 4096, 32, 32, "softcap")


@bench("gb65")
def b65(cx: Ctx) -> Dict[str, Any]:
    return attn_fwd_common(cx, "gb65", "gb65_fa2_alibi_slopes_d128", 4, 4096, 32, 32, "alibi")


VARLEN_SEQS = [2048, 300, 1492, 777, 1015, 1280, 512, 768, 1024, 640, 1408, 896, 1152, 384, 1664, 1024]


@bench("gb66")
def b66(cx: Ctx) -> Dict[str, Any]:
    H, D = 32, 128
    seqs = VARLEN_SEQS
    total = sum(seqs)
    cu = torch.tensor([0] + list(torch.tensor(seqs).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    q = bf16_rand(total, H, D)
    k = bf16_rand(total, H, D)
    v = bf16_rand(total, H, D)
    o = torch.zeros(total, H, D, device="cuda", dtype=torch.bfloat16)
    ac = acfg("gb66")
    vargs: List[Any] = [attn_tmaps(cx.drv, q, k, v, ac["kv_box"]), o] if ATTN_TC else [q, k, v, o]
    if ac["grid"]:
        vargs.append(torch.zeros(2, device="cuda", dtype=torch.int32))  # self-resetting dynamic work counter
    vargs.append(cu)
    go = cx.kernel("gb66_fa2_varlen_ragged_packed", (ac["grid"],) if ac["grid"] else (2048 // ac["BR"], 16 * H), ac["threads"], ac["smem"], vargs)
    go()
    torch.cuda.synchronize()
    worst: Dict[str, float] = {"max_err": 0.0, "mean_err": 0.0, "cos_sim": 1.0, "finite": bool(torch.isfinite(o.float()).all().item())}
    for si, h in [(0, 0), (1, 5), (3, 31), (13, 7), (15, 20)]:
        a0, a1 = int(cu[si]), int(cu[si + 1])
        ref = attn_ref_rows(q[a0:a1, h], k[a0:a1, h], v[a0:a1, h], "causal")
        st = acc_stats(o[a0:a1, h], ref)
        worst["max_err"] = max(worst["max_err"], st["max_err"])
        worst["mean_err"] = max(worst["mean_err"], st["mean_err"])
        worst["cos_sim"] = min(worst["cos_sim"], st["cos_sim"])
    res: Dict[str, Any] = {"acc": worst, "libs": []}
    res["flops"] = sum(4.0 * H * (s * (s + 1) / 2.0) * D for s in seqs)
    res["bytes"] = 4 * total * H * D * 2
    res["godel"] = bench_cold(go)
    if GODEL_ONLY:
        return res
    maxlen = max(seqs)
    if fa4 is not None:
        try:
            o4 = fa4.flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=maxlen, max_seqlen_k=maxlen, causal=True)
            o4 = o4[0] if isinstance(o4, tuple) else o4
            e = float((o4.float() - o.float()).abs().max().item())
            res["libs"].append(lib_entry("flash_attn.cute FA4 flash_attn_varlen_func (tcgen05)", lambda: fa4.flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=maxlen, max_seqlen_k=maxlen, causal=True), max_err_vs_godel=e))
        except Exception as ex:
            res["libs"].append({"name": "flash_attn.cute FA4 flash_attn_varlen_func (tcgen05)", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    if flashinfer is not None:
        try:
            ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
            w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
            w.plan(cu, cu, H, H, D, causal=True, q_data_type=torch.bfloat16, sm_scale=SM_SCALE)
            ofi = w.run(q, k, v)
            e = float((ofi.float() - o.float()).abs().max().item())
            res["libs"].append(lib_entry("flashinfer BatchPrefillWithRaggedKVCacheWrapper (varlen)", lambda: w.run(q, k, v), max_err_vs_godel=e))
        except Exception as ex:
            res["libs"].append({"name": "flashinfer BatchPrefillWithRaggedKVCacheWrapper (varlen)", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    return res


# ---------------------------------------------------------------------------
# gb67: FlashAttention-2 backward (causal, D = 64)
# ---------------------------------------------------------------------------
@bench("gb67")
def b67(cx: Ctx) -> Dict[str, Any]:
    B, S, H, D = 4, 2048, 32, 64
    sc = 1.0 / math.sqrt(D)
    q = bf16_rand(B, S, H, D)
    k = bf16_rand(B, S, H, D)
    v = bf16_rand(B, S, H, D)
    do = bf16_rand(B, S, H, D)
    o = torch.empty(B, S, H, D, device="cuda", dtype=torch.bfloat16)
    lse = torch.empty(B, H, S, device="cuda", dtype=torch.float32)
    mask = torch.ones(S, S, device="cuda", dtype=torch.bool).tril()
    for b in range(B):  # exact FP32 forward to produce O / LSE inputs
        qf, kf, vf = q[b].transpose(0, 1).float(), k[b].transpose(0, 1).float(), v[b].transpose(0, 1).float()
        s = (qf @ kf.transpose(1, 2)) * sc
        s = s.masked_fill(~mask, float("-inf"))
        lse[b] = torch.logsumexp(s, -1)
        o[b] = (torch.softmax(s, -1) @ vf).transpose(0, 1).to(torch.bfloat16)
        del s
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dlt = torch.empty(B, H, S, device="cuda", dtype=torch.float32)
    cub = "gb67_fa2_bwd_dq_dk_dv_d64"
    k0 = cx.kernel("gb67_fa2_bwd_preprocess", (B * S * H // 32,), 256, 0, [o, do, dlt], cubin=cub)
    k1 = cx.kernel("gb67_fa2_bwd_dkdv", ((S // 64) * B * H,), 128, 56320, [q, k, v, do, lse, dlt, dk, dv], cubin=cub)
    k2 = cx.kernel("gb67_fa2_bwd_dq", ((S // 64) * B * H,), 128, 55296, [q, k, v, do, lse, dlt, dq], cubin=cub)

    def go() -> None:
        k0()
        k1()
        k2()
    go()
    torch.cuda.synchronize()
    worst: Dict[str, Any] = {"max_err": 0.0, "mean_err": 0.0, "cos_sim": 1.0, "finite": bool(torch.isfinite(torch.cat([dq.flatten(), dk.flatten(), dv.flatten()]).float()).all().item())}
    per: Dict[str, float] = {}
    for b, h in [(0, 0), (3, 31), (2, 9)]:
        qf, kf, vf, dof = q[b, :, h].float(), k[b, :, h].float(), v[b, :, h].float(), do[b, :, h].float()
        s = ((qf @ kf.T) * sc).masked_fill(~mask, float("-inf"))
        p = torch.softmax(s, -1)
        of = p @ vf
        dvr = p.T @ dof
        dp = dof @ vf.T
        dsr = p * (dp - (dof * of).sum(-1, keepdim=True))
        dqr = dsr @ kf * sc
        dkr = dsr.T @ qf * sc
        for nm, got, ref in (("dq", dq[b, :, h], dqr), ("dk", dk[b, :, h], dkr), ("dv", dv[b, :, h], dvr)):
            st = acc_stats(got, ref)
            per[f"{nm}_cos"] = min(per.get(f"{nm}_cos", 1.0), st["cos_sim"])
            per[f"{nm}_max_err"] = max(per.get(f"{nm}_max_err", 0.0), st["max_err"])
            worst["max_err"] = max(worst["max_err"], st["max_err"])
            worst["mean_err"] = max(worst["mean_err"], st["mean_err"])
            worst["cos_sim"] = min(worst["cos_sim"], st["cos_sim"])
    worst.update(per)
    res: Dict[str, Any] = {"acc": worst, "libs": []}
    res["flops"] = 2.5 * 4.0 * B * H * (S * S / 2.0) * D
    res["bytes"] = (5 * B * S * H * D + 3 * B * S * H * D) * 2 + 2 * B * H * S * 4
    res["godel"] = bench_cold(go)
    if GODEL_ONLY:
        return res
    qt_, kt_, vt_ = (x.detach().transpose(1, 2).requires_grad_(True) for x in (q, k, v))
    dot_ = do.transpose(1, 2)
    try:
        so = F.scaled_dot_product_attention(qt_, kt_, vt_, is_causal=True)
        gq, gk, gv = torch.autograd.grad(so, (qt_, kt_, vt_), dot_, retain_graph=True)
        e = max(float((gq.transpose(1, 2).float() - dq.float()).abs().max()), float((gk.transpose(1, 2).float() - dk.float()).abs().max()), float((gv.transpose(1, 2).float() - dv.float()).abs().max()))
        res["libs"].append(lib_entry("torch SDPA backward (cuDNN, autograd.grad)", lambda: torch.autograd.grad(so, (qt_, kt_, vt_), dot_, retain_graph=True), max_err_vs_godel=e))
    except Exception as ex:
        res["libs"].append({"name": "torch SDPA backward (cuDNN, autograd.grad)", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    if fa4 is not None:
        try:
            q4, k4, v4 = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
            o4 = fa4.flash_attn_func(q4, k4, v4, causal=True)
            o4 = o4[0] if isinstance(o4, tuple) else o4
            gq, gk, gv = torch.autograd.grad(o4, (q4, k4, v4), do, retain_graph=True)
            e = max(float((gq.float() - dq.float()).abs().max()), float((gk.float() - dk.float()).abs().max()), float((gv.float() - dv.float()).abs().max()))
            res["libs"].append(lib_entry("flash_attn.cute FA4 backward (tcgen05, autograd.grad)", lambda: torch.autograd.grad(o4, (q4, k4, v4), do, retain_graph=True), max_err_vs_godel=e))
        except Exception as ex:
            res["libs"].append({"name": "flash_attn.cute FA4 backward (tcgen05, autograd.grad)", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    return res


# ---------------------------------------------------------------------------
# gb68: paged GQA decode (split-KV)
# ---------------------------------------------------------------------------
@bench("gb68")
def b68(cx: Ctx) -> Dict[str, Any]:
    B, S, HQ, HKV, D, PS = 64, 4096, 32, 4, 128, 16
    ppr = S // PS
    npages = B * ppr
    q = bf16_rand(B, HQ, D)
    cache = bf16_rand(npages, 2, PS, HKV, D)
    indptr = torch.arange(B + 1, device="cuda", dtype=torch.int32) * ppr
    indices = torch.randperm(npages, device="cuda").to(torch.int32)
    last = torch.full((B,), PS, device="cuda", dtype=torch.int32)
    po = torch.empty(B * HQ * 8 * D, device="cuda", dtype=torch.float32)
    plse = torch.empty(B * HQ * 8, device="cuda", dtype=torch.float32)
    out = torch.empty(B, HQ, D, device="cuda", dtype=torch.bfloat16)
    k1 = cx.kernel("gb68_fi_paged_gqa_decode_splitkv", (8, B * HKV), 128, 69632, [q, cache, indptr, indices, po, plse], cubin="gb68_fi_paged_gqa_decode_splitkv")
    k2 = cx.kernel("gb68_fi_decode_lse_combine", (B * HQ,), 128, 0, [po, plse, out], cubin="gb68_fi_paged_gqa_decode_splitkv")

    def go() -> None:
        k1()
        k2()
    go()
    torch.cuda.synchronize()
    # FP32 reference (gather pages)
    pg = indices.long().view(B, ppr)
    kc = cache[pg, 0].reshape(B, S, HKV, D).float()
    vc = cache[pg, 1].reshape(B, S, HKV, D).float()
    qf = q.float().view(B, HKV, 8, D)
    sc = torch.einsum("bgjd,bsgd->bgjs", qf, kc) * SM_SCALE
    ref = torch.einsum("bgjs,bsgd->bgjd", torch.softmax(sc, -1), vc).reshape(B, HQ, D)
    acc = acc_stats(out, ref)
    res: Dict[str, Any] = {"acc": acc, "libs": [], "flops": 4.0 * B * HQ * S * D, "bytes": B * S * HKV * D * 2 * 2 + 2 * B * HQ * D * 2}
    res["godel"] = bench_cold(go)
    if GODEL_ONLY:
        return res
    try:
        ws = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
        w.plan(indptr, indices, last, HQ, HKV, D, PS, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, sm_scale=SM_SCALE)
        of = w.run(q, cache)
        e = float((of.float() - out.float()).abs().max().item())
        res["libs"].append(lib_entry("flashinfer BatchDecodeWithPagedKVCacheWrapper", lambda: w.run(q, cache), max_err_vs_godel=e))
        w2 = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", use_tensor_cores=True)
        w2.plan(indptr, indices, last, HQ, HKV, D, PS, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, sm_scale=SM_SCALE)
        of2 = w2.run(q, cache)
        e2 = float((of2.float() - out.float()).abs().max().item())
        res["libs"].append(lib_entry("flashinfer BatchDecodeWithPagedKVCacheWrapper (use_tensor_cores=True)", lambda: w2.run(q, cache), max_err_vs_godel=e2))
    except Exception as ex:
        res["libs"].append({"name": "flashinfer BatchDecodeWithPagedKVCacheWrapper", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    if fa4 is not None:
        try:
            kcache, vcache = cache[:, 0], cache[:, 1]
            pt = indices.view(B, ppr)
            cuq = torch.arange(B + 1, device="cuda", dtype=torch.int32)
            sk = torch.full((B,), S, device="cuda", dtype=torch.int32)

            def fa4dec():
                return fa4.flash_attn_varlen_func(q, kcache, vcache, cu_seqlens_q=cuq, max_seqlen_q=1, seqused_k=sk, page_table=pt, softmax_scale=SM_SCALE)
            o4 = fa4dec()
            o4 = o4[0] if isinstance(o4, tuple) else o4
            e = float((o4.float().view(B, HQ, D) - out.float()).abs().max().item())
            res["libs"].append(lib_entry("flash_attn.cute FA4 varlen + page_table (page 16)", fa4dec, max_err_vs_godel=e))
        except Exception as ex:
            res["libs"].append({"name": "flash_attn.cute FA4 varlen + page_table (page 16)", "error": f"{type(ex).__name__}: {str(ex)[:300]}"})
    return res


# ---------------------------------------------------------------------------
# gb69: append_paged_kv_cache
# ---------------------------------------------------------------------------
@bench("gb69")
def b69(cx: Ctx) -> Dict[str, Any]:
    Bq, HKV, D, PS = 64, 8, 128, 16
    app = [1024 + ((i * 37) % 17 - 8) * 48 for i in range(Bq)]
    app[-1] += 65536 - sum(app)
    old = [100 + ((i * 53) % 29) * 64 for i in range(Bq)]
    seq = [o + a for o, a in zip(old, app)]
    pages = [(s + PS - 1) // PS for s in seq]
    total_pages = sum(pages)
    assert total_pages < 32768
    nnz = sum(app)
    kv_indptr = torch.tensor([0] + list(torch.tensor(pages).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    kv_indices = torch.randperm(total_pages, device="cuda").to(torch.int32)
    last_len = torch.tensor([(s - 1) % PS + 1 for s in seq], device="cuda", dtype=torch.int32)
    app_indptr = torch.tensor([0] + list(torch.tensor(app).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    seq_t = torch.tensor(seq, device="cuda", dtype=torch.int32)
    bidx, pos = flashinfer.get_batch_indices_positions(app_indptr, seq_t, nnz)
    k_app = bf16_rand(nnz, HKV, D)
    v_app = bf16_rand(nnz, HKV, D)
    cache_g = torch.zeros(total_pages, 2, PS, HKV, D, device="cuda", dtype=torch.bfloat16)
    cache_f = torch.zeros_like(cache_g)
    go = cx.kernel("gb69_fi_append_paged_kv_cache", (nnz // 4,), 256, 0, [k_app, v_app, bidx, pos, cache_g, kv_indices, kv_indptr])
    go()
    flashinfer.page.append_paged_kv_cache(k_app, v_app, bidx, pos, cache_f, kv_indices, kv_indptr, last_len, "NHD")
    torch.cuda.synchronize()
    # independent torch reference of the scatter
    ref = torch.zeros_like(cache_g)
    b_l, p_l = bidx.long(), pos.long()
    pg = kv_indices.long()[kv_indptr.long()[b_l] + p_l // PS]
    ref[pg, 0, p_l % PS] = k_app
    ref[pg, 1, p_l % PS] = v_app
    acc = acc_stats(cache_g, ref)
    acc["bit_exact_vs_lib"] = bool(torch.equal(cache_g, cache_f))
    acc["bit_exact_vs_ref"] = bool(torch.equal(cache_g, ref))
    res: Dict[str, Any] = {"acc": acc, "libs": [], "flops": None, "bytes": 2 * (2 * nnz * HKV * D * 2) + nnz * 8}
    res["godel"] = bench_cold(go)
    res["libs"].append(lib_entry("flashinfer.page.append_paged_kv_cache", lambda: flashinfer.page.append_paged_kv_cache(k_app, v_app, bidx, pos, cache_f, kv_indices, kv_indptr, last_len, "NHD")))

    def torch_scatter() -> None:
        pgi = kv_indices[kv_indptr[bidx] + pos // PS].long()
        sl = (pos % PS).long()
        cache_f[pgi, 0, sl] = k_app
        cache_f[pgi, 1, sl] = v_app
    res["libs"].append(lib_entry("torch index_put scatter", torch_scatter))
    return res


# ---------------------------------------------------------------------------
# gb70: cascade merge_state
# ---------------------------------------------------------------------------
@bench("gb70")
def b70(cx: Ctx) -> Dict[str, Any]:
    N, H, D = 32768, 32, 128
    va = bf16_rand(N, H, D)
    vb = bf16_rand(N, H, D)
    sa = torch.randn(N, H, device="cuda", dtype=torch.float32) * 4.0
    sb = torch.randn(N, H, device="cuda", dtype=torch.float32) * 4.0
    vo = torch.empty_like(va)
    so = torch.empty_like(sa)
    go = cx.kernel("gb70_fi_cascade_merge_states", (N * H // 16,), 256, 0, [va, sa, vb, sb, vo, so])
    go()
    torch.cuda.synchronize()
    m = torch.maximum(sa, sb).double()
    wa = torch.exp2(sa.double() - m)
    wb = torch.exp2(sb.double() - m)
    ref_v = (va.double() * wa[..., None] + vb.double() * wb[..., None]) / (wa + wb)[..., None]
    ref_s = m + torch.log2(wa + wb)
    acc = acc_stats(vo, ref_v)
    acc["lse_max_err"] = float((so.double() - ref_s).abs().max().item())
    fv, fs = flashinfer.cascade.merge_state(va, sa, vb, sb)
    acc["max_err_vs_lib"] = float((fv.float() - vo.float()).abs().max().item())
    acc["lse_max_err_vs_lib"] = float((fs - so).abs().max().item())
    del ref_v, ref_s, wa, wb, m, fv, fs
    res: Dict[str, Any] = {"acc": acc, "libs": [], "flops": None, "bytes": 3 * N * H * D * 2 + 3 * N * H * 4}
    res["godel"] = bench_cold(go)
    res["libs"].append(lib_entry("flashinfer.cascade.merge_state", lambda: flashinfer.cascade.merge_state(va, sa, vb, sb)))

    def torch_merge(va_, sa_, vb_, sb_):
        mm = torch.maximum(sa_, sb_)
        ea = torch.exp2(sa_ - mm)
        eb = torch.exp2(sb_ - mm)
        v_ = (va_.float() * ea[..., None] + vb_.float() * eb[..., None]) / (ea + eb)[..., None]
        return v_.to(torch.bfloat16), mm + torch.log2(ea + eb)
    cm = torch.compile(torch_merge)
    res["libs"].append(lib_entry("torch.compile (Inductor/Triton 3.7)", lambda: cm(va, sa, vb, sb)))
    return res


# ---------------------------------------------------------------------------
# gb71: Llama-3.1 RoPE with position ids
# ---------------------------------------------------------------------------
def llama31_freqs() -> torch.Tensor:
    i = torch.arange(64, device="cuda", dtype=torch.float32)
    f = torch.pow(torch.tensor(1.0 / 500000.0, device="cuda"), 2.0 * i / 128.0)
    smooth = torch.clamp(f * (8192.0 / (2 * math.pi * 4.0 - 2 * math.pi * 1.0)) - 1.0 / 3.0, 0.0, 1.0)
    return (1.0 - smooth) * (f / 8.0) + smooth * f


@bench("gb71")
def b71(cx: Ctx) -> Dict[str, Any]:
    N, HQ, HK, D = 32768, 32, 8, 128
    q = bf16_rand(N, HQ, D)
    k = bf16_rand(N, HK, D)
    pos = torch.randint(0, 65536, (N,), device="cuda", dtype=torch.int32)
    qo = torch.empty_like(q)
    ko = torch.empty_like(k)
    go = cx.kernel("gb71_fi_llama31_rope_pos_ids", (N // 4,), 256, 0, [q, k, pos, qo, ko])
    go()
    torch.cuda.synchronize()
    ang = pos.float()[:, None] * llama31_freqs()[None, :]
    c, s = torch.cos(ang.double()), torch.sin(ang.double())

    def rot(x):
        x = x.double()
        x1, x2 = x[..., :64], x[..., 64:]
        cc, ss = c[:, None, :], s[:, None, :]
        return torch.cat([x1 * cc - x2 * ss, x2 * cc + x1 * ss], dim=-1)
    rq, rk = rot(q), rot(k)
    acc = acc_stats(torch.cat([qo.flatten(), ko.flatten()]), torch.cat([rq.flatten(), rk.flatten()]))
    fq, fk = flashinfer.rope.apply_llama31_rope_pos_ids(q, k, pos)
    acc["max_err_vs_lib"] = max(float((fq.float() - qo.float()).abs().max().item()), float((fk.float() - ko.float()).abs().max().item()))
    acc["lib_max_err_vs_ref"] = max(float((fq.double() - rq).abs().max().item()), float((fk.double() - rk).abs().max().item()))
    del rq, rk, c, s, fq, fk
    res: Dict[str, Any] = {"acc": acc, "libs": [], "flops": None, "bytes": 2 * N * (HQ + HK) * D * 2 + N * 4}
    res["godel"] = bench_cold(go)
    res["libs"].append(lib_entry("flashinfer.rope.apply_llama31_rope_pos_ids", lambda: flashinfer.rope.apply_llama31_rope_pos_ids(q, k, pos)))
    fr = llama31_freqs()

    def torch_rope(q_, k_, p_):
        a_ = p_.float()[:, None] * fr[None, :]
        cc, ss = torch.cos(a_)[:, None, :], torch.sin(a_)[:, None, :]

        def r_(x):
            xf = x.float()
            x1, x2 = xf[..., :64], xf[..., 64:]
            return torch.cat([x1 * cc - x2 * ss, x2 * cc + x1 * ss], dim=-1).to(torch.bfloat16)
        return r_(q_), r_(k_)
    cr = torch.compile(torch_rope)
    res["libs"].append(lib_entry("torch.compile (Inductor/Triton 3.7)", lambda: cr(q, k, pos)))
    return res


# ---------------------------------------------------------------------------
# gb72: gemma_fused_add_rmsnorm
# ---------------------------------------------------------------------------
@bench("gb72")
def b72(cx: Ctx) -> Dict[str, Any]:
    N, D = 32768, 4096
    x0 = bf16_rand(N, D)
    r0 = bf16_rand(N, D)
    w = bf16_rand(D, scale=0.1)
    xg, rg = x0.clone(), r0.clone()
    go = cx.kernel("gb72_fi_gemma_fused_add_rmsnorm", (N,), 256, 0, [xg, rg, w])
    go()
    torch.cuda.synchronize()
    xs = x0.double() + r0.double()
    ref_x = xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.double())
    acc = acc_stats(xg, ref_x)
    acc["residual_max_err"] = float((rg.double() - xs).abs().max().item())
    xf, rf = x0.clone(), r0.clone()
    flashinfer.norm.gemma_fused_add_rmsnorm(xf, rf, w, 1e-6)
    acc["max_err_vs_lib"] = float((xf.float() - xg.float()).abs().max().item())
    acc["residual_bit_exact_vs_lib"] = bool(torch.equal(rf, rg))
    del xs, ref_x
    res: Dict[str, Any] = {"acc": acc, "libs": [], "flops": None, "bytes": 4 * N * D * 2 + D * 2}
    res["godel"] = bench_cold(go)
    res["libs"].append(lib_entry("flashinfer.norm.gemma_fused_add_rmsnorm", lambda: flashinfer.norm.gemma_fused_add_rmsnorm(xf, rf, w, 1e-6)))

    def torch_gemma(x_, r_, w_):
        s_ = x_.float() + r_.float()
        r_.copy_(s_.to(torch.bfloat16))
        x_.copy_((s_ * torch.rsqrt(s_.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w_.float())).to(torch.bfloat16))
    xt, rt = x0.clone(), r0.clone()
    ct = torch.compile(torch_gemma)
    res["libs"].append(lib_entry("torch.compile (Inductor/Triton 3.7)", lambda: ct(xt, rt, w)))
    return res


# ---------------------------------------------------------------------------
# gb74 / gb75: vocabulary sampling kernels
# ---------------------------------------------------------------------------
def vocab_probs(B: int, V: int) -> torch.Tensor:
    logits = torch.randn(B, V, device="cuda", dtype=torch.float32) * 3.0
    return torch.softmax(logits, dim=-1).contiguous()


@bench("gb74")
def b74(cx: Ctx) -> Dict[str, Any]:
    B, V, K = 512, 128256, 50
    probs = vocab_probs(B, V)
    out = torch.empty_like(probs)

    def ref_topk(p):
        kth = torch.topk(p, K, dim=-1).values[:, -1:]
        kept = torch.where(p >= kth, p.double(), torch.zeros((), device="cuda", dtype=torch.float64))
        return kept / kept.sum(-1, keepdim=True)
    # correctness of the exact fallback path: a degenerate all-tie row (uniform 1/V) plus a peaked row
    deg = probs.clone()
    deg[7] = 1.0 / V
    deg[9] = 0.0
    deg[9, :3] = torch.tensor([0.5, 0.3, 0.2], device="cuda")
    out_deg = torch.empty_like(deg)
    cx.kernel("gb74_fi_topk_renorm_probs", (B,), 1024, 0, [deg, out_deg])()
    go = cx.kernel("gb74_fi_topk_renorm_probs", (B,), 1024, 0, [probs, out])
    go()
    torch.cuda.synchronize()
    ref = ref_topk(probs)
    acc = acc_stats(out, ref)
    rd = ref_topk(deg)
    acc["degenerate_rows_max_err"] = float((out_deg.double() - rd).abs().max().item())
    acc["support_mismatch_rows"] = int(((out > 0) != (ref > 0)).any(-1).sum().item())
    fo = flashinfer.sampling.top_k_renorm_probs(probs, K)
    acc["max_err_vs_lib"] = float((fo - out).abs().max().item())
    acc["lib_support_mismatch_rows"] = int(((fo > 0) != (ref > 0)).any(-1).sum().item())
    res: Dict[str, Any] = {"acc": acc, "libs": [], "flops": None, "bytes": 2 * B * V * 4}
    res["godel"] = bench_cold(go)
    res["libs"].append(lib_entry("flashinfer.sampling.top_k_renorm_probs", lambda: flashinfer.sampling.top_k_renorm_probs(probs, K)))

    def torch_topk(p):
        t = torch.topk(p, K, dim=-1).values[:, -1:]
        kp = torch.where(p >= t, p, torch.zeros((), device=p.device, dtype=p.dtype))
        return kp / kp.sum(-1, keepdim=True)
    res["libs"].append(lib_entry("torch (topk + where + renorm)", lambda: torch_topk(probs)))
    return res


@bench("gb75")
def b75(cx: Ctx) -> Dict[str, Any]:
    B, V, MINP = 512, 128256, 0.05
    probs = vocab_probs(B, V)
    u = torch.rand(B, device="cuda", dtype=torch.float32)
    tok = torch.empty(B, device="cuda", dtype=torch.int32)
    go = cx.kernel("gb75_fi_min_p_sampling_from_probs", (B,), 1024, 0, [probs, u, tok])
    go()
    torch.cuda.synchronize()
    pd = probs.double()
    f = torch.where(pd >= MINP * pd.max(-1, keepdim=True).values, pd, torch.zeros((), device="cuda", dtype=torch.float64))
    cdf = f.cumsum(-1)
    tgt = u.double()[:, None] * cdf[:, -1:]
    ref = torch.searchsorted(cdf, tgt, right=True).squeeze(-1)
    match = int((ref.to(torch.int32) == tok).sum().item())
    valid = bool((f.gather(1, tok.long()[:, None]) > 0).all().item())
    acc = {"token_match": f"{match}/{B}", "token_match_frac": match / B, "all_tokens_in_min_p_support": valid, "max_err": float(B - match), "cos_sim": match / B}
    res: Dict[str, Any] = {"acc": acc, "libs": [], "flops": None, "bytes": B * V * 4}
    res["godel"] = bench_cold(go)
    res["libs"].append(lib_entry("flashinfer.sampling.min_p_sampling_from_probs (deterministic)", lambda: flashinfer.sampling.min_p_sampling_from_probs(probs, MINP, deterministic=True)))

    def torch_minp(p, uu):
        ff = torch.where(p >= MINP * p.max(-1, keepdim=True).values, p, torch.zeros((), device=p.device, dtype=p.dtype))
        c = ff.cumsum(-1)
        return torch.searchsorted(c, uu[:, None] * c[:, -1:], right=True)
    res["libs"].append(lib_entry("torch (where + cumsum + searchsorted)", lambda: torch_minp(probs, u)))
    return res


def main() -> None:
    cubin_dir, out_json = sys.argv[1], sys.argv[2]
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].split(",")
    torch.manual_seed(0)
    cx = Ctx(cubin_dir)
    results: Dict[str, Any] = {}
    if os.path.exists(out_json):
        try:
            results = json.load(open(out_json))
        except Exception:
            results = {}
    for kid in sorted(REG):
        if only and kid not in only:
            continue
        print(f"[bench] {kid} ...", flush=True)
        try:
            torch.manual_seed(int(kid[2:]))
            r = REG[kid](cx)
        except Exception as e:
            traceback.print_exc()
            r = {"error": f"{type(e).__name__}: {e}"}
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        results[kid] = r
        g = r.get("godel", {})
        libs = " | ".join(f"{l['name']}={l.get('median_us', float('nan')):.2f}us" if "median_us" in l else f"{l['name']}=ERR" for l in r.get("libs", []))
        print(f"P5 {kid} godel={g.get('median_us', float('nan')):.2f}us acc={r.get('acc')} :: {libs}", flush=True)
        json.dump(results, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
