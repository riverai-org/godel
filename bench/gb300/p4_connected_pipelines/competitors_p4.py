#!/usr/bin/env python3
"""Bar A (Triton 3.7.1) + Bar B (PyTorch 2.13 Eager + torch.compile / CUDA Graphs + NCCL)
Competitor Benchmark Suite for GB300 Pack 4 (`gb46`..`gb60`).

Run on a GB300 node:
  Single-GPU (`gb46..gb56`):
    python3 competitors_p4.py --mode single
  Multi-GPU (`gb57..gb60`):
    python3 competitors_p4.py --mode multi
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
from typing import Callable, Dict, List

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import triton
import triton.language as tl


def bench_cuda_events(fn: Callable[[], None], warmup: int = 10, iters: int = 50) -> float:
    """Return median GPU time in microseconds (10 warmup + 50 CUDA hardware events)."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: List[float] = []
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        times_ms.append(ev0.elapsed_time(ev1))
    return float(statistics.median(times_ms)) * 1000.0


def bench_cuda_graph(fn: Callable[[], None], warmup: int = 10, iters: int = 50) -> float:
    """Capture `fn` in a CUDA Graph and return median replay time in microseconds."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    return bench_cuda_events(lambda: g.replay(), warmup=warmup, iters=iters)


def report(tag: str, kernel: str, us: float, nbytes: float) -> None:
    bw = (nbytes * 1e-3 / us) if us > 0.0 else 0.0
    print(f"{tag} kernel={kernel} us={us:.2f} bw_gbs={bw:.2f}", flush=True)


# ============================================================================
# Triton 3.7.1 Fused Kernels (`gb46..gb56`)
# ============================================================================

@triton.jit
def _tr_gb46_kernel(
    x_ptr, v_ptr, pre_w_ptr, q_w_ptr, k_w_ptr, inv_f_ptr, pos_ptr, pt_ptr,
    q_out_ptr, k_cache_ptr, v_cache_ptr, eps: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, COLS)
    x = tl.load(x_ptr + row * COLS + offs)
    v = tl.load(v_ptr + row * COLS + offs)
    pw = tl.load(pre_w_ptr + offs)
    inv_pre = tl.rsqrt(tl.sum(x * x, axis=0) / COLS + eps)
    h = x * inv_pre * pw
    # Per-head [32, 128] QK-RMSNorm + interleaved RoPE
    h2 = tl.reshape(h, (32, 128))
    h_inv = tl.rsqrt(tl.sum(h2 * h2, axis=1) / 128.0 + eps)[:, None]
    d_offs = tl.arange(0, 128)
    qw = tl.load(q_w_ptr + d_offs)[None, :]
    kw = tl.load(k_w_ptr + d_offs)[None, :]
    q = h2 * h_inv * qw
    k = h2 * h_inv * kw
    # Rotate pairs (even, odd) via reshape [32, 64, 2]
    pos = tl.load(pos_ptr + row).to(tl.float32)
    p_offs = tl.arange(0, 64)
    ang = pos * tl.load(inv_f_ptr + p_offs)[None, :]
    cs = tl.cos(ang)
    sn = tl.sin(ang)
    q_pair = tl.reshape(q, (32, 64, 2))
    k_pair = tl.reshape(k, (32, 64, 2))
    q0, q1 = tl.split(q_pair)
    k0, k1 = tl.split(k_pair)
    qr = tl.reshape(tl.join(q0 * cs - q1 * sn, q0 * sn + q1 * cs), (COLS,))
    kr = tl.reshape(tl.join(k0 * cs - k1 * sn, k0 * sn + k1 * cs), (COLS,))
    pg = tl.load(pt_ptr + (row >> 4)) & 1023
    dst_row = pg * 16 + (row & 15)
    tl.store(q_out_ptr + row * COLS + offs, qr)
    tl.store(k_cache_ptr + dst_row * COLS + offs, kr)
    tl.store(v_cache_ptr + dst_row * COLS + offs, v)


@triton.jit
def _tr_gb47_kernel(
    rl_ptr, x_ptr, gw_ptr, uw_ptr, eb_ptr, y_ptr, ids_ptr, ws_ptr,
    D: tl.constexpr,
):
    tok = tl.program_id(0)
    e_offs = tl.arange(0, 32)
    sc = tl.sigmoid(tl.load(rl_ptr + tok * 32 + e_offs))
    # Top-4 extraction
    m0 = tl.max(sc, axis=0)
    e0 = tl.argmax(sc, axis=0)
    sc = tl.where(e_offs == e0, -2.0, sc)
    m1 = tl.max(sc, axis=0)
    e1 = tl.argmax(sc, axis=0)
    sc = tl.where(e_offs == e1, -2.0, sc)
    m2 = tl.max(sc, axis=0)
    e2 = tl.argmax(sc, axis=0)
    sc = tl.where(e_offs == e2, -2.0, sc)
    m3 = tl.max(sc, axis=0)
    e3 = tl.argmax(sc, axis=0)
    inv_w = 1.0 / (m0 + m1 + m2 + m3 + 1e-6)
    w0, w1, w2, w3 = m0 * inv_w, m1 * inv_w, m2 * inv_w, m3 * inv_w
    tl.store(ids_ptr + tok * 4 + 0, e0)
    tl.store(ids_ptr + tok * 4 + 1, e1)
    tl.store(ids_ptr + tok * 4 + 2, e2)
    tl.store(ids_ptr + tok * 4 + 3, e3)
    tl.store(ws_ptr + tok * 4 + 0, w0)
    tl.store(ws_ptr + tok * 4 + 1, w1)
    tl.store(ws_ptr + tok * 4 + 2, w2)
    tl.store(ws_ptr + tok * 4 + 3, w3)
    d = tl.arange(0, D)
    x = tl.load(x_ptr + tok * D + d)
    g0 = tl.clamp(x * tl.load(gw_ptr + e0 * D + d) + tl.load(eb_ptr + e0 * D + d), -7.0, 7.0)
    u0 = tl.clamp(x * tl.load(uw_ptr + e0 * D + d), -7.0, 7.0)
    g1 = tl.clamp(x * tl.load(gw_ptr + e1 * D + d) + tl.load(eb_ptr + e1 * D + d), -7.0, 7.0)
    u1 = tl.clamp(x * tl.load(uw_ptr + e1 * D + d), -7.0, 7.0)
    g2 = tl.clamp(x * tl.load(gw_ptr + e2 * D + d) + tl.load(eb_ptr + e2 * D + d), -7.0, 7.0)
    u2 = tl.clamp(x * tl.load(uw_ptr + e2 * D + d), -7.0, 7.0)
    g3 = tl.clamp(x * tl.load(gw_ptr + e3 * D + d) + tl.load(eb_ptr + e3 * D + d), -7.0, 7.0)
    u3 = tl.clamp(x * tl.load(uw_ptr + e3 * D + d), -7.0, 7.0)
    acc = (x
           + w0 * (g0 * tl.sigmoid(g0) * u0)
           + w1 * (g1 * tl.sigmoid(g1) * u1)
           + w2 * (g2 * tl.sigmoid(g2) * u2)
           + w3 * (g3 * tl.sigmoid(g3) * u3))
    tl.store(y_ptr + tok * D + d, acc)


@triton.jit
def _tr_gb48_s1(q_ptr, k_ptr, v_ptr, po_ptr, pm_ptr, pl_ptr, scale: tl.constexpr, D: tl.constexpr):
    pid = tl.program_id(0)
    kv_h = pid >> 6
    split = pid & 63
    d = tl.arange(0, D)
    q_h_offs = kv_h * 4 + tl.arange(0, 4)
    q = tl.load(q_ptr + q_h_offs[:, None] * D + d[None, :]) * scale  # [4, 128]
    m_i = tl.full((4,), -1e6, tl.float32)
    l_i = tl.zeros((4,), tl.float32)
    acc = tl.zeros((4, D), tl.float32)
    base = kv_h * 8192 + split * 128
    for t in range(0, 128, 16):
        to = base + t + tl.arange(0, 16)
        k = tl.load(k_ptr + to[:, None] * D + d[None, :])  # [16, 128]
        v = tl.load(v_ptr + to[:, None] * D + d[None, :])  # [16, 128]
        scores = tl.dot(q, tl.trans(k), allow_tf32=False)  # [4, 16]
        m_blk = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_blk)
        al = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * al + tl.sum(p, axis=1)
        acc = acc * al[:, None] + tl.dot(p, v, allow_tf32=False)
        m_i = m_new
    o = acc / l_i[:, None]
    slots = q_h_offs * 64 + split
    tl.store(po_ptr + slots[:, None] * D + d[None, :], o)
    tl.store(pm_ptr + slots, m_i)
    tl.store(pl_ptr + slots, l_i)


@triton.jit
def _tr_gb48_s2(po_ptr, pm_ptr, pl_ptr, pw_ptr, pb_ptr, resid_ptr, out_o_ptr, out_lse_ptr, eps: tl.constexpr, D: tl.constexpr):
    qh = tl.program_id(0)
    sp = tl.arange(0, 64)
    d = tl.arange(0, D)
    pm = tl.load(pm_ptr + qh * 64 + sp)
    pl = tl.load(pl_ptr + qh * 64 + sp)
    mm = tl.max(pm, axis=0)
    w = pl * tl.exp(pm - mm)
    lt = tl.sum(w, axis=0)
    wn = w / lt
    tl.store(out_lse_ptr + qh, mm + tl.log(lt))
    po = tl.load(po_ptr + (qh * 64 + sp)[:, None] * D + d[None, :])
    c = tl.sum(wn[:, None] * po, axis=0)
    ir = tl.rsqrt(tl.sum(c * c, axis=0) / D + eps)
    out = c * ir * tl.load(pw_ptr + d) + tl.load(pb_ptr + d) + tl.load(resid_ptr + qh * D + d)
    tl.store(out_o_ptr + qh * D + d, out)


@triton.jit
def _tr_gb49_kernel(
    ch_ptr, cw_ptr, cb_ptr, s_in_ptr, q_ptr, v_ptr, g_ptr, beta_ptr, zg_ptr, nw_ptr,
    s_out_ptr, y_out_ptr, scale: tl.constexpr, eps: tl.constexpr, D: tl.constexpr,
):
    bh = tl.program_id(0)
    d = tl.arange(0, D)
    hb = bh * 512 + d
    cacc = (tl.load(cb_ptr + d)
            + tl.load(cw_ptr + d) * tl.load(ch_ptr + hb)
            + tl.load(cw_ptr + 128 + d) * tl.load(ch_ptr + hb + 128)
            + tl.load(cw_ptr + 256 + d) * tl.load(ch_ptr + hb + 256)
            + tl.load(cw_ptr + 384 + d) * tl.load(ch_ptr + hb + 384))
    k_raw = cacc * tl.sigmoid(cacc)
    q_raw = tl.load(q_ptr + bh * D + d)
    g_raw = tl.load(g_ptr + bh * D + d)
    qn = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6)
    kn = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)
    dec = tl.exp(-5.0 * tl.sigmoid(g_raw))
    bs = tl.sigmoid(tl.load(beta_ptr + bh))
    vv = tl.load(v_ptr + bh * D + d) * bs
    ro = tl.zeros((D,), tl.float32)
    for r in range(0, D, 16):
        rr = r + tl.arange(0, 16)
        s_tile = tl.load(s_in_ptr + (bh * D + rr)[:, None] * D + d[None, :])
        dec_r = tl.load(g_ptr + bh * D + rr)
        dec_r = tl.exp(-5.0 * tl.sigmoid(dec_r))
        # Use tile-level recurrence
        k_tile = tl.where(tl.arange(0, 16)[:, None] >= 0, 1.0, 0.0)
        # Simpler: load full 128x128 in 16-row strips using mask-indexed qn/kn
        s_new = dec_r[:, None] * s_tile + (tl.sum(tl.where(d[None, :] == rr[:, None], kn[None, :], 0.0), axis=1))[:, None] * vv[None, :]
        tl.store(s_out_ptr + (bh * D + rr)[:, None] * D + d[None, :], s_new)
        q_r = tl.sum(tl.where(d[None, :] == rr[:, None], qn[None, :], 0.0), axis=1)
        ro += tl.sum(q_r[:, None] * s_new, axis=0)
    ro = ro * scale
    ir = tl.rsqrt(tl.sum(ro * ro, axis=0) / D + eps)
    zg = tl.load(zg_ptr + bh * D + d)
    tl.store(y_out_ptr + bh * D + d, ro * ir * tl.load(nw_ptr + d) * (zg * tl.sigmoid(zg)))


@triton.jit
def _tr_gb50_kernel(
    logits_ptr, targets_ptr, lse_out_ptr, loss_out_ptr, dlogits_ptr,
    cap: tl.constexpr, inv_cap: tl.constexpr, grad_scale: tl.constexpr, V: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, V)
    z = tl.load(logits_ptr + row * V + c)
    t = tl.extra.cuda.libdevice.tanh(z * inv_cap)
    s = cap * t
    rmax = tl.max(s, axis=0)
    ex = tl.exp(s - rmax)
    se = tl.sum(ex, axis=0)
    lse = rmax + tl.log(se)
    tgt = tl.load(targets_ptr + row) & 4095
    is_t = (c == tgt).to(tl.float32)
    picked = tl.sum(tl.where(c == tgt, s, 0.0), axis=0)
    tl.store(lse_out_ptr + row, lse)
    tl.store(loss_out_ptr + row, lse - picked)
    prob = ex / se
    dg = (prob - is_t) * (1.0 - t * t) * grad_scale
    tl.store(dlogits_ptr + row * V + c, dg)


@triton.jit
def _tr_gb51_kernel(
    w_in, g_in, m_in, v_in, w_out, m_out, v_out, bf_out, fp8_out, fp8_sc,
    clip_f: tl.constexpr, min_n: tl.constexpr, lr: tl.constexpr, wd_s: tl.constexpr,
    b1: tl.constexpr, b2: tl.constexpr, ib1: tl.constexpr, ib2: tl.constexpr, eps: tl.constexpr,
    COLS: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, COLS)
    off = row * COLS + c
    w = tl.load(w_in + off)
    g = tl.load(g_in + off)
    m = tl.load(m_in + off)
    v = tl.load(v_in + off)
    wn = tl.maximum(tl.sqrt(tl.maximum(tl.sum(w * w, axis=0), 1e-12)), min_n)
    gn = tl.sqrt(tl.maximum(tl.sum(g * g, axis=0), 1e-12))
    agc = tl.minimum(clip_f * wn / gn, 1.0)
    cg = g * agc
    nm = b1 * m + (1.0 - b1) * cg
    nv = b2 * v + (1.0 - b2) * cg * cg
    vh = tl.maximum(nv * ib2, 1e-16)
    nw = w * wd_s - lr * nm * ib1 / (tl.sqrt(vh) + eps)
    tl.store(m_out + off, nm)
    tl.store(v_out + off, nv)
    tl.store(w_out + off, nw)
    tl.store(bf_out + off, nw.to(tl.bfloat16))
    sc = tl.maximum(tl.max(tl.abs(nw), axis=0) / 448.0, 1e-6)
    tl.store(fp8_sc + row, sc)
    tl.store(fp8_out + off, (nw / sc).to(tl.float8e4nv))


@triton.jit
def _tr_gb52_kernel(
    w_in, g_in, buf_in, w_out, buf_out,
    beta: tl.constexpr, ca: tl.constexpr, cb: tl.constexpr, cc: tl.constexpr,
    lr: tl.constexpr, radius: tl.constexpr, eps: tl.constexpr,
):
    b = tl.program_id(0)
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 128)[None, :]
    off = b * 4096 + r * 128 + c
    g = tl.load(g_in + off)
    buf = tl.load(buf_in + off)
    bn = beta * buf + g
    tl.store(buf_out + off, bn)
    x = g + beta * bn
    inv_f = tl.rsqrt(tl.sum(x * x) + eps)
    xn = x * inv_f
    G = tl.dot(xn, tl.trans(xn), allow_tf32=False)
    P = cb * G + cc * tl.dot(G, G, allow_tf32=False)
    U = ca * xn + tl.dot(P, xn, allow_tf32=False)
    w = tl.load(w_in + off)
    wn = w - lr * U
    hsc = radius * tl.rsqrt(tl.maximum(tl.sum(wn * wn), 1e-12))
    tl.store(w_out + off, wn * hsc)


@triton.jit
def _tr_gb53_kernel(
    logits_ptr, dp_ptr, dt_ptr, dep_ptr, ru_ptr, af_ptr, ap_ptr, rt_ptr, rn_ptr, V: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, V)
    node = row & 63
    inv_t = 1.0 / (1.0 + 0.02 * tl.load(dep_ptr + node))
    s = tl.load(logits_ptr + row * V + c) * inv_t
    rmax = tl.max(s, axis=0)
    top1 = tl.argmax(s, axis=0)
    ex = tl.exp(s - rmax)
    se = tl.sum(ex, axis=0)
    dtok = tl.load(dt_ptr + row) & 4095
    dl = tl.sum(tl.where(c == dtok, s, 0.0), axis=0)
    pd = tl.exp(dl - rmax) / se
    qd = tl.maximum(tl.load(dp_ptr + row), 1e-6)
    al = tl.minimum(pd / qd, 1.0)
    ru = tl.load(ru_ptr + row)
    af = ((dtok == top1) | (ru <= al)).to(tl.int32)
    tl.store(af_ptr + row, af)
    tl.store(ap_ptr + row, al)
    tl.store(rt_ptr + row, top1)
    tl.store(rn_ptr + row, tl.maximum(1.0 - pd, 0.0) * inv_t)


@triton.jit
def _tr_gb54_kernel(pk_ptr, pv_ptr, osum_ptr, ocnt_ptr, lo: tl.constexpr, hi: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    kw = tl.load(pk_ptr + offs)
    vw = tl.load(pv_ptr + offs)
    for s in tl.static_range(4):
        sh = s * 8
        k = (kw >> sh) & 255
        v = (vw >> sh) & 255
        m = (v >= lo) & (v <= hi)
        tl.atomic_add(osum_ptr + k, tl.where(m, v, 0), mask=m)
        tl.atomic_add(ocnt_ptr + k, tl.where(m, 1, 0), mask=m)


@triton.jit
def _tr_gb55_kernel(
    img_ptr, mn_ptr, istd_ptr, invf_ptr, out_ptr,
    ys: tl.constexpr, ms: tl.constexpr,
):
    bx = tl.program_id(0)
    tid = tl.arange(0, 256)
    img = bx >> 8
    pid = bx & 255
    py = pid >> 4
    px = pid & 15
    ly = tid >> 4
    lx = tid & 15
    sy = (py * 16 + ly) * 2
    sx = (px * 16 + lx) * 2
    ch = tl.arange(0, 4)
    r0 = ((img * 512 + sy) * 512 + sx)[:, None] * 4 + ch[None, :]
    r1 = r0 + 512 * 4
    p = 0.25 * (tl.load(img_ptr + r0) + tl.load(img_ptr + r0 + 4) + tl.load(img_ptr + r1) + tl.load(img_ptr + r1 + 4))
    mn = tl.load(mn_ptr + ch)[None, :]
    istd = tl.load(istd_ptr + ch)[None, :]
    n = (p - mn) * istd  # [256, 4]
    fp = tid & 127
    pf = tl.where(tid < 128, py, px).to(tl.float32) * ys
    t0 = pf * tl.load(invf_ptr + fp * 2)
    t1 = pf * tl.load(invf_ptr + fp * 2 + 1)
    c0, s0 = tl.cos(t0) * ms, tl.sin(t0) * ms
    c1, s1 = tl.cos(t1) * ms, tl.sin(t1) * ms
    n2 = tl.reshape(n, (256, 2, 2))
    n_lo, n_hi = tl.split(n2)
    cs = tl.join(c0, c1)
    sn = tl.join(s0, s1)
    out = tl.reshape(tl.join(n_lo * cs - n_hi * sn, n_lo * sn + n_hi * cs), (256, 4))
    tl.store(out_ptr + (bx * 256 + tid)[:, None] * 4 + ch[None, :], out)


@triton.jit
def _tr_gb56_kernel(
    x_p, r_p, sp_p, w1_p, aw_p, ab_p, bw_p, cw_p, dw_p, w2_p, mg_p, mu_p, mub_p, md_p,
    so_p, yo_p, eps: tl.constexpr, cap: tl.constexpr, inv_cap: tl.constexpr, COLS: tl.constexpr,
):
    row = tl.program_id(0)
    c = tl.arange(0, COLS)
    off = row * COLS + c
    h = tl.load(x_p + off) + tl.load(r_p + off)
    inv1 = tl.rsqrt(tl.sum(h * h, axis=0) / COLS + eps)
    n1 = h * inv1 * tl.load(w1_p + c)
    g = tl.sigmoid(n1 * tl.load(aw_p + c) + tl.load(ab_p + c))
    s_new = tl.exp(-5.0 * g) * tl.load(sp_p + off) + (n1 * tl.load(bw_p + c)) * tl.sigmoid(n1 * tl.load(bw_p + c))
    tl.store(so_p + off, s_new)
    h2 = h + s_new * tl.load(cw_p + c) + n1 * tl.load(dw_p + c)
    inv2 = tl.rsqrt(tl.sum(h2 * h2, axis=0) / COLS + eps)
    n2 = h2 * inv2 * tl.load(w2_p + c)
    gc = tl.clamp(n2 * tl.load(mg_p + c), -7.0, 7.0)
    uc = tl.clamp(n2 * tl.load(mu_p + c) + tl.load(mub_p + c), -7.0, 7.0)
    m = gc * tl.sigmoid(gc) * uc
    y = cap * tl.extra.cuda.libdevice.tanh((h2 + m * tl.load(md_p + c)) * inv_cap)
    tl.store(yo_p + off, y)


def run_single_gpu() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(0)

    # ---- GB46 ----
    x = torch.randn(16384, 4096, device=dev, dtype=torch.float32)
    v = torch.randn(16384, 4096, device=dev, dtype=torch.float32)
    pw = torch.randn(4096, device=dev, dtype=torch.float32)
    qw = torch.randn(128, device=dev, dtype=torch.float32)
    kw = torch.randn(128, device=dev, dtype=torch.float32)
    invf = torch.linspace(0.002, 0.25, 64, device=dev, dtype=torch.float32)
    pos = torch.arange(16384, device=dev, dtype=torch.int32) % 512
    pt = (torch.arange(1024, device=dev, dtype=torch.int32) * 37 + 19) % 1024
    qo = torch.empty_like(x)
    kc = torch.empty_like(x)
    vc = torch.empty_like(x)
    b46 = 1342276864.0

    def pt_gb46():
        inv_pre = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)
        h = (x * inv_pre * pw).view(16384, 32, 128)
        h_inv = torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-5)
        q = (h * h_inv * qw).view(16384, 32, 64, 2)
        k = (h * h_inv * kw).view(16384, 32, 64, 2)
        ang = pos.float()[:, None] * invf[None, :]
        cs = torch.cos(ang)[:, None, :]
        sn = torch.sin(ang)[:, None, :]
        qr = torch.stack([q[..., 0] * cs - q[..., 1] * sn, q[..., 0] * sn + q[..., 1] * cs], dim=-1).view(16384, 4096)
        kr = torch.stack([k[..., 0] * cs - k[..., 1] * sn, k[..., 0] * sn + k[..., 1] * cs], dim=-1).view(16384, 4096)
        dst = pt[torch.arange(16384, device=dev) >> 4] * 16 + (torch.arange(16384, device=dev) & 15)
        return qr, kr.index_select(0, dst), v.index_select(0, dst)

    pt_gb46_c = torch.compile(pt_gb46, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb46_pipe_qknorm_rope_paged_kv", bench_cuda_events(pt_gb46), b46)
    report("PYTORCH_COMPILE_BENCH", "gb46_pipe_qknorm_rope_paged_kv", bench_cuda_events(pt_gb46_c), b46)
    report("TRITON_BENCH", "gb46_pipe_qknorm_rope_paged_kv",
           bench_cuda_events(lambda: _tr_gb46_kernel[(16384,)](x, v, pw, qw, kw, invf, pos, pt, qo, kc, vc, 1e-5, 4096, num_warps=8)), b46)
    del x, v, qo, kc, vc

    # ---- GB47 ----
    rl = torch.randn(8192, 32, device=dev)
    x47 = torch.randn(8192, 2048, device=dev)
    gw = torch.randn(32, 2048, device=dev)
    uw = torch.randn(32, 2048, device=dev)
    eb = torch.randn(32, 2048, device=dev)
    y47 = torch.empty_like(x47)
    ids47 = torch.empty(8192, 4, device=dev, dtype=torch.int32)
    ws47 = torch.empty(8192, 4, device=dev)
    b47 = 136314880.0

    def pt_gb47():
        sc = torch.sigmoid(rl)
        vals, idx = torch.topk(sc, 4, dim=-1)
        w = vals / (vals.sum(dim=-1, keepdim=True) + 1e-6)
        g_e = gw[idx]
        u_e = uw[idx]
        b_e = eb[idx]
        xe = x47.unsqueeze(1)
        gate = torch.clamp(xe * g_e + b_e, -7.0, 7.0)
        up = torch.clamp(xe * u_e, -7.0, 7.0)
        return x47 + (w.unsqueeze(-1) * (F.silu(gate) * up)).sum(dim=1), idx, w

    pt_gb47_c = torch.compile(pt_gb47, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb47_pipe_moe_dispatch_swiglu_combine", bench_cuda_events(pt_gb47), b47)
    report("PYTORCH_COMPILE_BENCH", "gb47_pipe_moe_dispatch_swiglu_combine", bench_cuda_events(pt_gb47_c), b47)
    report("TRITON_BENCH", "gb47_pipe_moe_dispatch_swiglu_combine",
           bench_cuda_events(lambda: _tr_gb47_kernel[(8192,)](rl, x47, gw, uw, eb, y47, ids47, ws47, 2048, num_warps=8)), b47)
    del rl, x47, gw, uw, eb, y47, ids47, ws47

    # ---- GB48 ----
    q48 = torch.randn(256, 128, device=dev)
    k48 = torch.randn(64, 8192, 128, device=dev)
    v48 = torch.randn(64, 8192, 128, device=dev)
    pw48 = torch.randn(128, device=dev)
    pb48 = torch.randn(128, device=dev)
    res48 = torch.randn(256, 128, device=dev)
    po48 = torch.empty(256, 64, 128, device=dev)
    pm48 = torch.empty(256, 64, device=dev)
    pl48 = torch.empty(256, 64, device=dev)
    oo48 = torch.empty(256, 128, device=dev)
    ol48 = torch.empty(256, device=dev)
    b48 = 554304512.0

    def pt_gb48():
        qg = q48.view(64, 4, 1, 128)
        kg = k48.unsqueeze(1).expand(64, 4, 8192, 128)
        vg = v48.unsqueeze(1).expand(64, 4, 8192, 128)
        o = F.scaled_dot_product_attention(qg, kg, vg).view(256, 128)
        ir = torch.rsqrt(o.square().mean(dim=-1, keepdim=True) + 1e-5)
        return o * ir * pw48 + pb48 + res48

    pt_gb48_c = torch.compile(pt_gb48, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb48_pipe_flash_decode_splitkv_lse", bench_cuda_events(pt_gb48), b48)
    report("PYTORCH_COMPILE_BENCH", "gb48_pipe_flash_decode_splitkv_lse", bench_cuda_events(pt_gb48_c), b48)
    def tr_gb48():
        _tr_gb48_s1[(4096,)](q48, k48, v48, po48, pm48, pl48, 0.0883883476, 128, num_warps=4)
        _tr_gb48_s2[(256,)](po48, pm48, pl48, pw48, pb48, res48, oo48, ol48, 1e-5, 128, num_warps=4)
    report("TRITON_BENCH", "gb48_pipe_flash_decode_splitkv_lse", bench_cuda_events(tr_gb48), b48)
    del q48, k48, v48, po48, pm48, pl48, oo48, ol48

    # ---- GB49 ----
    ch = torch.randn(1024, 4, 128, device=dev)
    cw = torch.randn(4, 128, device=dev)
    cb = torch.randn(128, device=dev)
    s49 = torch.randn(1024, 128, 128, device=dev)
    q49 = torch.randn(1024, 128, device=dev)
    v49 = torch.randn(1024, 128, device=dev)
    g49 = torch.randn(1024, 128, device=dev)
    beta49 = torch.randn(1024, device=dev)
    zg49 = torch.randn(1024, 128, device=dev)
    nw49 = torch.randn(128, device=dev)
    so49 = torch.empty_like(s49)
    yo49 = torch.empty_like(q49)
    b49 = 138943488.0

    def pt_gb49():
        k_raw = F.silu((ch * cw[None, :, :]).sum(dim=1) + cb)
        qn = F.normalize(q49, dim=-1, eps=1e-6)
        kn = F.normalize(k_raw, dim=-1, eps=1e-6)
        dec = torch.exp(-5.0 * torch.sigmoid(g49))
        bs = torch.sigmoid(beta49)[:, None]
        sn = dec.unsqueeze(-1) * s49 + kn.unsqueeze(-1) * (bs * v49).unsqueeze(1)
        ro = (qn.unsqueeze(1) @ sn).squeeze(1) * 0.0883883476
        ir = torch.rsqrt(ro.square().mean(dim=-1, keepdim=True) + 1e-5)
        return sn, ro * ir * nw49 * F.silu(zg49)

    pt_gb49_c = torch.compile(pt_gb49, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb49_pipe_hybrid_conv1d_kda_rmsnorm", bench_cuda_events(pt_gb49), b49)
    report("PYTORCH_COMPILE_BENCH", "gb49_pipe_hybrid_conv1d_kda_rmsnorm", bench_cuda_events(pt_gb49_c), b49)
    report("TRITON_BENCH", "gb49_pipe_hybrid_conv1d_kda_rmsnorm",
           bench_cuda_events(lambda: _tr_gb49_kernel[(1024,)](ch, cw, cb, s49, q49, v49, g49, beta49, zg49, nw49, so49, yo49, 0.0883883476, 1e-5, 128, num_warps=4)), b49)
    del ch, cw, cb, s49, q49, v49, g49, beta49, zg49, nw49, so49, yo49

    # ---- GB50 ----
    lg50 = torch.randn(16384, 4096, device=dev)
    tgt50 = torch.randint(0, 4096, (16384,), device=dev, dtype=torch.int64)
    tgt50_i32 = tgt50.to(torch.int32)
    lse50 = torch.empty(16384, device=dev)
    loss50 = torch.empty(16384, device=dev)
    dlg50 = torch.empty_like(lg50)
    b50 = 537067520.0

    def pt_gb50():
        t = torch.tanh(lg50 * 0.0333333333)
        s = 30.0 * t
        lse = torch.logsumexp(s, dim=-1)
        probs = torch.softmax(s, dim=-1)
        one_hot = F.one_hot(tgt50, num_classes=4096).to(torch.float32)
        return lse, (probs - one_hot) * (1.0 - t * t) * 0.00006103515625

    pt_gb50_c = torch.compile(pt_gb50, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb50_pipe_softcap_ce_fwd_bwd", bench_cuda_events(pt_gb50), b50)
    report("PYTORCH_COMPILE_BENCH", "gb50_pipe_softcap_ce_fwd_bwd", bench_cuda_events(pt_gb50_c), b50)
    report("TRITON_BENCH", "gb50_pipe_softcap_ce_fwd_bwd",
           bench_cuda_events(lambda: _tr_gb50_kernel[(16384,)](lg50, tgt50_i32, lse50, loss50, dlg50, 30.0, 0.0333333333, 0.00006103515625, 4096, num_warps=8)), b50)
    del lg50, tgt50, tgt50_i32, lse50, loss50, dlg50

    # ---- GB51 ----
    w51 = torch.randn(4096, 4096, device=dev)
    g51 = torch.randn(4096, 4096, device=dev)
    m51 = torch.randn(4096, 4096, device=dev)
    v51 = torch.rand(4096, 4096, device=dev) * 0.1 + 0.01
    wo51 = torch.empty_like(w51)
    mo51 = torch.empty_like(m51)
    vo51 = torch.empty_like(v51)
    bf51 = torch.empty(4096, 4096, device=dev, dtype=torch.bfloat16)
    fp851 = torch.empty(4096, 4096, device=dev, dtype=torch.float8_e4m3fn)
    sc51 = torch.empty(4096, device=dev)
    b51 = 520110080.0

    def pt_gb51():
        wn = torch.clamp(w51.norm(dim=-1, keepdim=True), min=0.001)
        gn = torch.clamp(g51.norm(dim=-1, keepdim=True), min=1e-6)
        cg = g51 * torch.clamp(0.5 * wn / gn, max=1.0)
        nm = 0.9 * m51 + 0.1 * cg
        nv = 0.999 * v51 + 0.001 * cg * cg
        nw = w51 * 0.9999 - 0.001 * nm * 1.11111111 / (torch.sqrt(torch.clamp(nv * 1.001001, min=1e-16)) + 1e-8)
        sc = torch.clamp(nw.abs().amax(dim=-1) / 448.0, min=1e-6)
        return nw, nm, nv, nw.to(torch.bfloat16), (nw / sc[:, None]).to(torch.float8_e4m3fn), sc

    pt_gb51_c = torch.compile(pt_gb51, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb51_pipe_agc_adamw_bf16_fp8_emit", bench_cuda_events(pt_gb51), b51)
    report("PYTORCH_COMPILE_BENCH", "gb51_pipe_agc_adamw_bf16_fp8_emit", bench_cuda_events(pt_gb51_c), b51)
    report("TRITON_BENCH", "gb51_pipe_agc_adamw_bf16_fp8_emit",
           bench_cuda_events(lambda: _tr_gb51_kernel[(4096,)](w51, g51, m51, v51, wo51, mo51, vo51, bf51, fp851, sc51, 0.5, 0.001, 0.001, 0.9999, 0.9, 0.999, 1.11111111, 1.001001, 1e-8, 4096, num_warps=8)), b51)
    del w51, g51, m51, v51, wo51, mo51, vo51, bf51, fp851, sc51

    # ---- GB52 ----
    w52 = torch.randn(1024, 32, 128, device=dev)
    g52 = torch.randn(1024, 32, 128, device=dev)
    buf52 = torch.randn(1024, 32, 128, device=dev)
    wo52 = torch.empty_like(w52)
    bo52 = torch.empty_like(buf52)
    b52 = 83886080.0

    def pt_gb52():
        bn = 0.95 * buf52 + g52
        x = g52 + 0.95 * bn
        xn = x * torch.rsqrt((x * x).sum(dim=(-2, -1), keepdim=True) + 1e-6)
        G = torch.bmm(xn, xn.transpose(-2, -1))
        P = -4.775 * G + 2.0315 * torch.bmm(G, G)
        U = 3.4445 * xn + torch.bmm(P, xn)
        wn = w52 - 0.02 * U
        return wn * torch.rsqrt(torch.clamp((wn * wn).sum(dim=(-2, -1), keepdim=True), min=1e-12)), bn

    pt_gb52_c = torch.compile(pt_gb52, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb52_pipe_muon_momentum_ns5_hyperball", bench_cuda_events(pt_gb52), b52)
    report("PYTORCH_COMPILE_BENCH", "gb52_pipe_muon_momentum_ns5_hyperball", bench_cuda_events(pt_gb52_c), b52)
    report("TRITON_BENCH", "gb52_pipe_muon_momentum_ns5_hyperball",
           bench_cuda_events(lambda: _tr_gb52_kernel[(1024,)](w52, g52, buf52, wo52, bo52, 0.95, 3.4445, -4.775, 2.0315, 0.02, 1.0, 1e-6, num_warps=4)), b52)
    del w52, g52, buf52, wo52, bo52

    # ---- GB53 ----
    lg53 = torch.randn(16384, 4096, device=dev)
    dp53 = torch.rand(16384, device=dev) * 0.1 + 0.001
    dt53 = torch.randint(0, 4096, (16384,), device=dev, dtype=torch.int64)
    dt53_i32 = dt53.to(torch.int32)
    dep53 = torch.randint(1, 12, (64,), device=dev, dtype=torch.float32)
    ru53 = torch.rand(16384, device=dev)
    af53 = torch.empty(16384, device=dev, dtype=torch.int32)
    ap53 = torch.empty(16384, device=dev)
    rt53 = torch.empty(16384, device=dev, dtype=torch.int32)
    rn53 = torch.empty(16384, device=dev)
    b53 = 268894720.0

    def pt_gb53():
        inv_t = 1.0 / (1.0 + 0.02 * dep53.repeat(256))
        s = lg53 * inv_t[:, None]
        top1 = s.argmax(dim=-1)
        probs = torch.softmax(s, dim=-1)
        pd = probs.gather(1, dt53[:, None]).squeeze(1)
        al = torch.clamp(pd / torch.clamp(dp53, min=1e-6), max=1.0)
        return ((dt53 == top1) | (ru53 <= al)).to(torch.int32), al, top1.to(torch.int32), torch.clamp(1.0 - pd, min=0.0) * inv_t

    pt_gb53_c = torch.compile(pt_gb53, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb53_pipe_spec_decode_tree_verify", bench_cuda_events(pt_gb53), b53)
    report("PYTORCH_COMPILE_BENCH", "gb53_pipe_spec_decode_tree_verify", bench_cuda_events(pt_gb53_c), b53)
    report("TRITON_BENCH", "gb53_pipe_spec_decode_tree_verify",
           bench_cuda_events(lambda: _tr_gb53_kernel[(16384,)](lg53, dp53, dt53_i32, dep53, ru53, af53, ap53, rt53, rn53, 4096, num_warps=8)), b53)
    del lg53, dp53, dt53, dt53_i32, dep53, ru53, af53, ap53, rt53, rn53

    # ---- GB54 ----
    pk54 = torch.randint(0, 2**31 - 1, (16777216,), device=dev, dtype=torch.int32)
    pv54 = torch.randint(0, 2**31 - 1, (16777216,), device=dev, dtype=torch.int32)
    os54 = torch.zeros(256, device=dev, dtype=torch.int32)
    oc54 = torch.zeros(256, device=dev, dtype=torch.int32)
    b54 = 142608384.0

    def pt_gb54():
        kb = pk54.view(torch.uint8).to(torch.int64)
        vb = pv54.view(torch.uint8).to(torch.int32)
        m = (vb >= 40) & (vb <= 210)
        os54.zero_(); oc54.zero_()
        os54.scatter_add_(0, kb, torch.where(m, vb, 0))
        oc54.scatter_add_(0, kb, m.to(torch.int32))

    pt_gb54_c = torch.compile(pt_gb54, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb54_pipe_analytics_unpack_filter_agg", bench_cuda_events(pt_gb54), b54)
    report("PYTORCH_COMPILE_BENCH", "gb54_pipe_analytics_unpack_filter_agg", bench_cuda_events(pt_gb54_c), b54)
    def tr_gb54():
        os54.zero_(); oc54.zero_()
        _tr_gb54_kernel[(16384,)](pk54, pv54, os54, oc54, 40, 210, 1024, num_warps=4)
    report("TRITON_BENCH", "gb54_pipe_analytics_unpack_filter_agg", bench_cuda_events(tr_gb54), b54)
    del pk54, pv54, os54, oc54

    # ---- GB55 ----
    img55 = torch.randn(64, 512, 512, 4, device=dev)
    img55_nchw = img55.permute(0, 3, 1, 2).contiguous()
    mn55 = torch.tensor([0.485, 0.456, 0.406, 0.5], device=dev)
    is55 = torch.tensor([4.3668, 4.4643, 4.4444, 2.0], device=dev)
    invf55 = torch.linspace(0.001, 0.38, 256, device=dev)
    out55 = torch.empty(16384, 256, 4, device=dev)
    py_grid = torch.arange(16, device=dev).repeat_interleave(16).repeat(64)
    px_grid = torch.arange(16, device=dev).repeat(16 * 64)
    b55 = 335545376.0

    def pt_gb55():
        r = F.interpolate(img55_nchw, size=(256, 256), mode="bilinear", align_corners=False)
        n = (r - mn55[None, :, None, None]) * is55[None, :, None, None]
        p = n.permute(0, 2, 3, 1).view(64, 16, 16, 16, 16, 4).permute(0, 1, 3, 2, 4, 5).reshape(16384, 256, 2, 2)
        ang_y = (py_grid.float()[:, None] * 0.5) * invf55[None, :]
        ang_x = (px_grid.float()[:, None] * 0.5) * invf55[None, :]
        ang = torch.cat([ang_y.view(16384, 128, 2), ang_x.view(16384, 128, 2)], dim=1)
        cs = torch.cos(ang) * 1.07
        sn = torch.sin(ang) * 1.07
        return torch.stack([p[..., 0] * cs - p[..., 1] * sn, p[..., 0] * sn + p[..., 1] * cs], dim=-1).view(16384, 256, 4)

    pt_gb55_c = torch.compile(pt_gb55, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb55_pipe_vision_resize_norm_patch_rope2d", bench_cuda_events(pt_gb55), b55)
    report("PYTORCH_COMPILE_BENCH", "gb55_pipe_vision_resize_norm_patch_rope2d", bench_cuda_events(pt_gb55_c), b55)
    report("TRITON_BENCH", "gb55_pipe_vision_resize_norm_patch_rope2d",
           bench_cuda_events(lambda: _tr_gb55_kernel[(16384,)](img55, mn55, is55, invf55, out55, 0.5, 1.07, num_warps=8)), b55)
    del img55, img55_nchw, out55

    # ---- GB56 ----
    x56 = torch.randn(16384, 4096, device=dev)
    r56 = torch.randn(16384, 4096, device=dev)
    sp56 = torch.randn(16384, 4096, device=dev)
    ws56 = [torch.randn(4096, device=dev) for _ in range(11)]
    so56 = torch.empty_like(x56)
    yo56 = torch.empty_like(x56)
    b56 = 1342357504.0

    def pt_gb56():
        h = x56 + r56
        n1 = h * torch.rsqrt(h.square().mean(dim=-1, keepdim=True) + 1e-5) * ws56[0]
        g = torch.sigmoid(n1 * ws56[1] + ws56[2])
        sn = torch.exp(-5.0 * g) * sp56 + F.silu(n1 * ws56[3])
        h2 = h + sn * ws56[4] + n1 * ws56[5]
        n2 = h2 * torch.rsqrt(h2.square().mean(dim=-1, keepdim=True) + 1e-5) * ws56[6]
        m = F.silu(torch.clamp(n2 * ws56[7], -7.0, 7.0)) * torch.clamp(n2 * ws56[8] + ws56[9], -7.0, 7.0)
        return sn, 30.0 * torch.tanh((h2 + m * ws56[10]) * 0.0333333333)

    pt_gb56_c = torch.compile(pt_gb56, mode="reduce-overhead")
    report("PYTORCH_EAGER_BENCH", "gb56_megakernel_8stage_ssm_mlp", bench_cuda_events(pt_gb56), b56)
    report("PYTORCH_COMPILE_BENCH", "gb56_megakernel_8stage_ssm_mlp", bench_cuda_events(pt_gb56_c), b56)
    report("TRITON_BENCH", "gb56_megakernel_8stage_ssm_mlp",
           bench_cuda_events(lambda: _tr_gb56_kernel[(16384,)](x56, r56, sp56, *ws56, so56, yo56, 1e-5, 30.0, 0.0333333333, 4096, num_warps=8)), b56)


# ============================================================================
# Multi-GPU Bar B (`PyTorch 2.13` + `NCCL` + `Triton`) for `gb57..gb60`
# ============================================================================

def _multi_worker(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world)
    dev = torch.device(f"cuda:{rank}")

    def bench_dist(fn: Callable[[], None]) -> float:
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        times_ms: List[float] = []
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(50):
            ev0.record()
            fn()
            ev1.record()
            ev1.synchronize()
            times_ms.append(ev0.elapsed_time(ev1))
        t_med = torch.tensor([float(statistics.median(times_ms)) * 1000.0], device=dev)
        dist.all_reduce(t_med, op=dist.ReduceOp.MAX)
        return float(t_med.item())

    # GB57: NCCL AllGather + RMSNorm + FP8
    x_loc = torch.randn(4096, 4096, device=dev)
    w_rn = torch.randn(4096, device=dev)
    x_full = torch.empty(world * 4096, 4096, device=dev)
    fp8_full = torch.empty(world * 4096, 4096, device=dev, dtype=torch.float8_e4m3fn)
    sc_full = torch.empty(world * 4096, device=dev)
    b57 = float(world) * (67108864.0 + float(world) * 16777216.0 + 81920.0)

    def nccl_gb57():
        dist.all_gather_into_tensor(x_full, x_loc)
        y = x_full * torch.rsqrt(x_full.square().mean(dim=-1, keepdim=True) + 1e-5) * w_rn
        sc = torch.clamp(y.abs().amax(dim=-1) / 448.0, min=1e-6)
        sc_full.copy_(sc)
        fp8_full.copy_((y / sc[:, None]).to(torch.float8_e4m3fn))

    # Triton local RMSNorm+FP8 then NCCL AllGather (compressed)
    fp8_loc = torch.empty(4096, 4096, device=dev, dtype=torch.uint8)
    fp8_full_u8 = torch.empty(world * 4096, 4096, device=dev, dtype=torch.uint8)
    def nccl_gb57_comp():
        y = x_loc * torch.rsqrt(x_loc.square().mean(dim=-1, keepdim=True) + 1e-5) * w_rn
        sc = torch.clamp(y.abs().amax(dim=-1) / 448.0, min=1e-6)
        fp8_loc.copy_((y / sc[:, None]).to(torch.float8_e4m3fn).view(torch.uint8))
        dist.all_gather_into_tensor(fp8_full_u8, fp8_loc)

    t57_eager = bench_dist(nccl_gb57)
    t57_comp = bench_dist(nccl_gb57_comp)
    if rank == 0:
        report("PYTORCH_NCCL_BENCH", "gb57_nvlink5_p2p_allgather_rmsnorm_fp8", t57_eager, b57)
        report("PYTORCH_COMPILE_BENCH", "gb57_nvlink5_p2p_allgather_rmsnorm_fp8", t57_comp, b57)
    del x_loc, x_full, fp8_full, sc_full, fp8_loc, fp8_full_u8

    # GB58: NCCL ReduceScatter + FP32 Master AdamW + BF16 Emit
    g_full = torch.randn(world * 4096, 4096, device=dev)
    g_sh = torch.empty(4096, 4096, device=dev)
    w_sh = torch.randn(4096, 4096, device=dev)
    m_sh = torch.randn(4096, 4096, device=dev)
    v_sh = torch.rand(4096, 4096, device=dev) * 0.1 + 0.01
    bf_sh = torch.empty(4096, 4096, device=dev, dtype=torch.bfloat16)
    b58 = float(world) * (float(world) * 67108864.0 + 436207616.0)

    def nccl_gb58():
        dist.reduce_scatter_tensor(g_sh, g_full, op=dist.ReduceOp.AVG)
        m_sh.mul_(0.9).add_(g_sh, alpha=0.1)
        v_sh.mul_(0.999).addcmul_(g_sh, g_sh, value=0.001)
        w_sh.mul_(0.9999).add_(m_sh * 1.11111111 / (torch.sqrt(torch.clamp(v_sh * 1.001001, min=1e-16)) + 1e-8), alpha=-0.001)
        bf_sh.copy_(w_sh.to(torch.bfloat16))

    t58 = bench_dist(nccl_gb58)
    if rank == 0:
        report("PYTORCH_NCCL_BENCH", "gb58_nvlink5_p2p_reducescatter_adamw", t58, b58)
    del g_full, g_sh, w_sh, m_sh, v_sh, bf_sh

    # GB59: NCCL All-to-All Dispatch + Expert SwiGLU + All-to-All Combine
    tgpu = world * 2048
    x_ep = torch.randn(tgpu, 2048, device=dev)
    recv_ep = torch.empty_like(x_ep)
    out_ep = torch.empty_like(x_ep)
    gw_ep = torch.randn(2048, device=dev)
    uw_ep = torch.randn(2048, device=dev)
    b_ep = torch.randn(2048, device=dev)
    b59 = float(world) * (float(world) * 33554432.0 + 196608.0)

    def nccl_gb59():
        dist.all_to_all_single(recv_ep, x_ep)
        y = recv_ep + 0.5 * F.silu(torch.clamp(recv_ep * gw_ep + b_ep, -7.0, 7.0)) * torch.clamp(recv_ep * uw_ep, -7.0, 7.0)
        dist.all_to_all_single(out_ep, y)

    t59 = bench_dist(nccl_gb59)
    if rank == 0:
        report("PYTORCH_NCCL_BENCH", "gb59_nvlink5_ep_alltoall_moe_swiglu", t59, b59)
    del x_ep, recv_ep, out_ep

    # GB60: PyTorch BF16 GEMM (cuBLAS) + NCCL AllReduce (Serial vs 2-Stream Overlap)
    a60 = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    b60_m = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    ar60 = torch.randn(world * 4096, 4096, device=dev, dtype=torch.float32)
    b60_bytes = float(world) * (float(world) * 134217728.0 + 33554432.0)

    def nccl_gb60_serial():
        _ = torch.matmul(a60, b60_m)
        dist.all_reduce(ar60, op=dist.ReduceOp.SUM)

    s_comm = torch.cuda.Stream(device=dev)
    def nccl_gb60_overlap():
        with torch.cuda.stream(s_comm):
            work = dist.all_reduce(ar60, op=dist.ReduceOp.SUM, async_op=True)
        _ = torch.matmul(a60, b60_m)
        work.wait()
        torch.cuda.current_stream().wait_stream(s_comm)

    t60_ser = bench_dist(nccl_gb60_serial)
    t60_ov = bench_dist(nccl_gb60_overlap)
    if rank == 0:
        report("PYTORCH_NCCL_SERIAL_BENCH", "gb60_nvlink5_overlap_gemm_allreduce", t60_ser, b60_bytes)
        report("PYTORCH_NCCL_BENCH", "gb60_nvlink5_overlap_gemm_allreduce", t60_ov, b60_bytes)

    dist.destroy_process_group()


def run_multi_gpu() -> None:
    world = torch.cuda.device_count()
    world = 4 if world >= 4 else 3
    port = 29500 + (os.getpid() % 1000)
    mp.spawn(_multi_worker, args=(world, port), nprocs=world, join=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "multi"], required=True)
    args = ap.parse_args()
    if args.mode == "single":
        run_single_gpu()
    else:
        run_multi_gpu()


if __name__ == "__main__":
    main()
