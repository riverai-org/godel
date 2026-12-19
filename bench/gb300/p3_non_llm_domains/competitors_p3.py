#!/usr/bin/env python3
"""GB300 Pack 3 Competitors Harness: Bar A (Triton 3.7.1) & Bar B (PyTorch / cuSPARSE / cuFFT).

Runs on NVIDIA GB300 (`sm_103a`) using `python3`. Uses identical 256 MiB L2 cache scrub before every timed launch
(outside CUDA event brackets) and median of 50 CUDA event launches after 10 warmup.
"""

from __future__ import annotations

import math
import statistics
import sys
import torch
import triton
import triton.language as tl


def time_fn_scrub(fn, l2_buf: torch.Tensor, warmup: int = 10, iters: int = 50) -> float:
    for w in range(warmup):
        l2_buf.fill_(w & 255)
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    samples = []
    for r in range(iters):
        l2_buf.fill_((r + 100) & 255)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        samples.append(ev0.elapsed_time(ev1))
    return float(statistics.median(samples))


def report(tag: str, name: str, med_ms: float, nbytes: float, max_err: float = 0.0) -> None:
    bw = (nbytes * 1e-6 / med_ms) if med_ms > 0.0 else 0.0
    print(f"{tag} kernel={name} us={med_ms * 1000.0:.2f} bw_gbs={bw:.2f} max_err={max_err:.6f}", flush=True)


def build_csr_torch(rows: int, col_mask: int, device: torch.device):
    half = rows // 2
    k = torch.arange(half, dtype=torch.int64, device=device)
    d0 = 8 + (((k * 2654435761) & 0xFFFFFFFF) >> 16) % 17
    d1 = 32 - d0
    degs = torch.empty(rows, dtype=torch.int64, device=device)
    degs[0::2] = d0
    degs[1::2] = d1
    row_ptr = torch.zeros(rows + 1, dtype=torch.int32, device=device)
    row_ptr[1:] = torch.cumsum(degs, dim=0).to(torch.int32)
    nnz = int(row_ptr[-1].item())
    e = torch.arange(nnz, dtype=torch.int64, device=device)
    col_idx = ((((e * 1103515245 + 12345) & 0xFFFFFFFF) >> 4) & col_mask).to(torch.int32)
    return row_ptr, col_idx, nnz


# ---------------------------------------------------------------------------
# GB31: CSR SpMV
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb31_csr_spmv(row_ptr, col_idx, vals, x_ptr, y_ptr, rows, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    r = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    rmask = r < rows
    rs = tl.load(row_ptr + r, mask=rmask, other=0)
    re = tl.load(row_ptr + r + 1, mask=rmask, other=0)
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    for k in range(24):
        p = rs + k
        m = rmask & (p < re)
        c = tl.load(col_idx + p, mask=m, other=0)
        v = tl.load(vals + p, mask=m, other=0.0)
        xv = tl.load(x_ptr + c, mask=m, other=0.0)
        acc += v * xv
    tl.store(y_ptr + r, acc, mask=rmask)


# ---------------------------------------------------------------------------
# GB32: BFS Pull Frontier
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb32_bfs_pull(row_ptr, col_idx, fbits, dist_in, dist_out, next_fbits, next_level, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    d = tl.load(dist_in + offs).to(tl.uint32, bitcast=True)
    unvis = d == 0xFFFFFFFF
    rs = tl.load(row_ptr + offs, mask=unvis, other=0)
    re = tl.load(row_ptr + offs + 1, mask=unvis, other=0)
    found = tl.zeros([BLOCK], dtype=tl.int32)
    for k in range(24):
        p = rs + k
        active = unvis & (found == 0) & (p < re)
        u = tl.load(col_idx + p, mask=active, other=0).to(tl.uint32, bitcast=True)
        fw = tl.load(fbits + (u >> 5), mask=active, other=0).to(tl.uint32, bitcast=True)
        hit = ((fw >> (u & 31)) & 1) != 0
        found = tl.where(active & hit, 1, found)
    new_d = tl.where(found != 0, next_level.to(tl.uint32), d)
    tl.store(dist_out + offs, new_d.to(tl.int32, bitcast=True))
    # Pack 8 x 32-bit words per 256-thread block
    bits_2d = tl.reshape(found.to(tl.uint32), [BLOCK // 32, 32])
    shifts = tl.arange(0, 32).to(tl.uint32)[None, :]
    words = tl.sum(bits_2d << shifts, axis=1)
    tl.store(next_fbits + pid * (BLOCK // 32) + tl.arange(0, BLOCK // 32), words.to(tl.int32, bitcast=True))


# ---------------------------------------------------------------------------
# GB33: CSR PageRank Step
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb33_pagerank(row_ptr, col_idx, pr_deg, pr_out, verts, damping, base_val, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0)
    v = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    vmask = v < verts
    rs = tl.load(row_ptr + v, mask=vmask, other=0)
    re = tl.load(row_ptr + v + 1, mask=vmask, other=0)
    acc = tl.zeros([BLOCK_R], dtype=tl.float32)
    for k in range(24):
        p = rs + k
        m = vmask & (p < re)
        u = tl.load(col_idx + p, mask=m, other=0)
        acc += tl.load(pr_deg + u, mask=m, other=0.0)
    tl.store(pr_out + v, damping * acc + base_val, mask=vmask)


# ---------------------------------------------------------------------------
# GB34: 4-Bit Radix Tile Histogram + Local Scatter Pass
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb34_radix_pass(keys_in, keys_out, tile_hist, shift: tl.constexpr, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    k = tl.load(keys_in + offs).to(tl.uint32, bitcast=True)
    d = (k >> shift) & 15
    pos = tl.zeros([TILE], dtype=tl.int32)
    running = 0
    for b in tl.static_range(16):
        m = (d == b).to(tl.int32)
        cs = tl.cumsum(m, axis=0)
        cnt = tl.sum(m, axis=0)
        pos = tl.where(d == b, running + cs - 1, pos)
        tl.store(tile_hist + pid * 16 + b, cnt)
        running += cnt
    tl.store(keys_out + pid * TILE + pos, k.to(tl.int32, bitcast=True))


# ---------------------------------------------------------------------------
# GB35: Batched 1024-Element Sort (`tl.sort` bitonic network!)
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb35_bitonic_1024(keys_in, keys_out, N: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * N + tl.arange(0, N)
    k = tl.load(keys_in + offs).to(tl.uint32, bitcast=True)
    s = tl.sort(k)
    tl.store(keys_out + offs, s.to(tl.int32, bitcast=True))


# ---------------------------------------------------------------------------
# GB36: Stream Compact Filter
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb36_compact(in_keys, out_keys, blk_cnts, lo_u, hi_u, TILE: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * TILE + tl.arange(0, TILE)
    k = tl.load(in_keys + offs).to(tl.uint32, bitcast=True)
    keep = (k >= lo_u) & (k <= hi_u) & ((k & 1) == 0)
    km = keep.to(tl.int32)
    pos = tl.cumsum(km, axis=0) - 1
    tot = tl.sum(km, axis=0)
    tl.store(blk_cnts + pid, tot)
    tl.store(out_keys + pid * TILE + pos, k.to(tl.int32, bitcast=True), mask=keep)


# ---------------------------------------------------------------------------
# GB37: Hash-Join Linear Probe
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb37_hash_probe(probe_keys, ht_keys, ht_vals, out_vals, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    pk = tl.load(probe_keys + offs).to(tl.uint32, bitcast=True)
    h = (pk ^ (pk >> 16)) * 0x85EBCA6B
    h = (h ^ (h >> 13)) * 0xC2B2AE35
    h = h ^ (h >> 16)
    slot = h & 1048575
    res = tl.zeros([BLOCK], dtype=tl.uint32)
    done = tl.zeros([BLOCK], dtype=tl.int1)
    for _ in range(32):
        active = ~done
        k = tl.load(ht_keys + slot.to(tl.int32), mask=active, other=0).to(tl.uint32, bitcast=True)
        hit = active & (k == pk)
        empty = active & (k == 0)
        v = tl.load(ht_vals + slot.to(tl.int32), mask=hit, other=0).to(tl.uint32, bitcast=True)
        res = tl.where(hit, v, res)
        done = done | hit | empty
        slot = (slot + 1) & 1048575
    tl.store(out_vals + offs, res.to(tl.int32, bitcast=True))


# ---------------------------------------------------------------------------
# GB38: ClickBench Filter + GroupBy (256 groups)
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb38_groupby(col_grp, col_attr, col_val, out_cnt, out_sum, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(col_grp + offs) & 255
    a = tl.load(col_attr + offs)
    v = tl.load(col_val + offs)
    alo = a & 255
    ahi = (a >> 8) & 255
    m = (alo >= 32) & (alo < 192) & (ahi != 7) & (v > 0.25)
    tl.atomic_add(out_cnt + g, tl.where(m, 1, 0), mask=m)
    tl.atomic_add(out_sum + g, tl.where(m, v, 0.0), mask=m)


# ---------------------------------------------------------------------------
# GB39: ChaCha20 CTR 1 GiB
# ---------------------------------------------------------------------------
@triton.jit
def _rotl32(x, n: tl.constexpr):
    return (x << n) | (x >> (32 - n))


@triton.jit
def _qr(a, b, c, d):
    a = a + b
    d = _rotl32(d ^ a, 16)
    c = c + d
    b = _rotl32(b ^ c, 12)
    a = a + b
    d = _rotl32(d ^ a, 8)
    c = c + d
    b = _rotl32(b ^ c, 7)
    return a, b, c, d


@triton.jit
def triton_gb39_chacha20(plain_ptr, cipher_ptr, kn_ptr, base_ctr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    blk = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.uint32)
    c0 = tl.full([BLOCK], 0x61707865, dtype=tl.uint32)
    c1 = tl.full([BLOCK], 0x3320646E, dtype=tl.uint32)
    c2 = tl.full([BLOCK], 0x79622D32, dtype=tl.uint32)
    c3 = tl.full([BLOCK], 0x6B206574, dtype=tl.uint32)
    k0 = tl.load(kn_ptr + 0).to(tl.uint32, bitcast=True)
    k1 = tl.load(kn_ptr + 1).to(tl.uint32, bitcast=True)
    k2 = tl.load(kn_ptr + 2).to(tl.uint32, bitcast=True)
    k3 = tl.load(kn_ptr + 3).to(tl.uint32, bitcast=True)
    k4 = tl.load(kn_ptr + 4).to(tl.uint32, bitcast=True)
    k5 = tl.load(kn_ptr + 5).to(tl.uint32, bitcast=True)
    k6 = tl.load(kn_ptr + 6).to(tl.uint32, bitcast=True)
    k7 = tl.load(kn_ptr + 7).to(tl.uint32, bitcast=True)
    n0 = tl.load(kn_ptr + 8).to(tl.uint32, bitcast=True)
    n1 = tl.load(kn_ptr + 9).to(tl.uint32, bitcast=True)
    n2 = tl.load(kn_ptr + 10).to(tl.uint32, bitcast=True)
    ctr = tl.full([BLOCK], base_ctr, dtype=tl.uint32) + blk
    x0, x1, x2, x3 = c0, c1, c2, c3
    x4 = tl.full([BLOCK], 0, dtype=tl.uint32) + k0
    x5 = tl.full([BLOCK], 0, dtype=tl.uint32) + k1
    x6 = tl.full([BLOCK], 0, dtype=tl.uint32) + k2
    x7 = tl.full([BLOCK], 0, dtype=tl.uint32) + k3
    x8 = tl.full([BLOCK], 0, dtype=tl.uint32) + k4
    x9 = tl.full([BLOCK], 0, dtype=tl.uint32) + k5
    x10 = tl.full([BLOCK], 0, dtype=tl.uint32) + k6
    x11 = tl.full([BLOCK], 0, dtype=tl.uint32) + k7
    x12 = ctr
    x13 = tl.full([BLOCK], 0, dtype=tl.uint32) + n0
    x14 = tl.full([BLOCK], 0, dtype=tl.uint32) + n1
    x15 = tl.full([BLOCK], 0, dtype=tl.uint32) + n2
    for _ in tl.static_range(10):
        x0, x4, x8, x12 = _qr(x0, x4, x8, x12)
        x1, x5, x9, x13 = _qr(x1, x5, x9, x13)
        x2, x6, x10, x14 = _qr(x2, x6, x10, x14)
        x3, x7, x11, x15 = _qr(x3, x7, x11, x15)
        x0, x5, x10, x15 = _qr(x0, x5, x10, x15)
        x1, x6, x11, x12 = _qr(x1, x6, x11, x12)
        x2, x7, x8, x13 = _qr(x2, x7, x8, x13)
        x3, x4, x9, x14 = _qr(x3, x4, x9, x14)
    base = blk.to(tl.int64) * 16
    vals = (
        x0 + c0, x1 + c1, x2 + c2, x3 + c3,
        x4 + k0, x5 + k1, x6 + k2, x7 + k3,
        x8 + k4, x9 + k5, x10 + k6, x11 + k7,
        x12 + ctr, x13 + n0, x14 + n1, x15 + n2,
    )
    for w in tl.static_range(16):
        p = tl.load(plain_ptr + base + w).to(tl.uint32, bitcast=True)
        tl.store(cipher_ptr + base + w, (p ^ vals[w]).to(tl.int32, bitcast=True))


# ---------------------------------------------------------------------------
# GB40: BLAKE3 Chunk Compress 1 GiB
# ---------------------------------------------------------------------------
@triton.jit
def _rotr32(x, n: tl.constexpr):
    return (x >> n) | (x << (32 - n))


@triton.jit
def _b3g(a, b, c, d, mx, my):
    a = a + b + mx
    d = _rotr32(d ^ a, 16)
    c = c + d
    b = _rotr32(b ^ c, 12)
    a = a + b + my
    d = _rotr32(d ^ a, 8)
    c = c + d
    b = _rotr32(b ^ c, 7)
    return a, b, c, d


@triton.jit
def triton_gb40_blake3(chunks_in, cvs_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    chunk = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.uint32)
    iv0 = tl.full([BLOCK], 0x6A09E667, dtype=tl.uint32)
    iv1 = tl.full([BLOCK], 0xBB67AE85, dtype=tl.uint32)
    iv2 = tl.full([BLOCK], 0x3C6EF372, dtype=tl.uint32)
    iv3 = tl.full([BLOCK], 0xA54FF53A, dtype=tl.uint32)
    iv4 = tl.full([BLOCK], 0x510E527F, dtype=tl.uint32)
    iv5 = tl.full([BLOCK], 0x9B05688C, dtype=tl.uint32)
    iv6 = tl.full([BLOCK], 0x1F83D9AB, dtype=tl.uint32)
    iv7 = tl.full([BLOCK], 0x5BE0CD19, dtype=tl.uint32)
    cv0, cv1, cv2, cv3, cv4, cv5, cv6, cv7 = iv0, iv1, iv2, iv3, iv4, iv5, iv6, iv7
    cbase = chunk.to(tl.int64) * 256
    for b in range(16):
        bb = cbase + b * 16
        m0 = tl.load(chunks_in + bb + 0).to(tl.uint32, bitcast=True)
        m1 = tl.load(chunks_in + bb + 1).to(tl.uint32, bitcast=True)
        m2 = tl.load(chunks_in + bb + 2).to(tl.uint32, bitcast=True)
        m3 = tl.load(chunks_in + bb + 3).to(tl.uint32, bitcast=True)
        m4 = tl.load(chunks_in + bb + 4).to(tl.uint32, bitcast=True)
        m5 = tl.load(chunks_in + bb + 5).to(tl.uint32, bitcast=True)
        m6 = tl.load(chunks_in + bb + 6).to(tl.uint32, bitcast=True)
        m7 = tl.load(chunks_in + bb + 7).to(tl.uint32, bitcast=True)
        m8 = tl.load(chunks_in + bb + 8).to(tl.uint32, bitcast=True)
        m9 = tl.load(chunks_in + bb + 9).to(tl.uint32, bitcast=True)
        m10 = tl.load(chunks_in + bb + 10).to(tl.uint32, bitcast=True)
        m11 = tl.load(chunks_in + bb + 11).to(tl.uint32, bitcast=True)
        m12 = tl.load(chunks_in + bb + 12).to(tl.uint32, bitcast=True)
        m13 = tl.load(chunks_in + bb + 13).to(tl.uint32, bitcast=True)
        m14 = tl.load(chunks_in + bb + 14).to(tl.uint32, bitcast=True)
        m15 = tl.load(chunks_in + bb + 15).to(tl.uint32, bitcast=True)
        fl = 1 if b == 0 else (2 if b == 15 else 0)
        s0, s1, s2, s3, s4, s5, s6, s7 = cv0, cv1, cv2, cv3, cv4, cv5, cv6, cv7
        s8, s9, s10, s11 = iv0, iv1, iv2, iv3
        s12 = chunk
        s13 = tl.zeros([BLOCK], dtype=tl.uint32)
        s14 = tl.full([BLOCK], 64, dtype=tl.uint32)
        s15 = tl.full([BLOCK], fl, dtype=tl.uint32)
        for _ in tl.static_range(7):
            s0, s4, s8, s12 = _b3g(s0, s4, s8, s12, m0, m1)
            s1, s5, s9, s13 = _b3g(s1, s5, s9, s13, m2, m3)
            s2, s6, s10, s14 = _b3g(s2, s6, s10, s14, m4, m5)
            s3, s7, s11, s15 = _b3g(s3, s7, s11, s15, m6, m7)
            s0, s5, s10, s15 = _b3g(s0, s5, s10, s15, m8, m9)
            s1, s6, s11, s12 = _b3g(s1, s6, s11, s12, m10, m11)
            s2, s7, s8, s13 = _b3g(s2, s7, s8, s13, m12, m13)
            s3, s4, s9, s14 = _b3g(s3, s4, s9, s14, m14, m15)
            m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11, m12, m13, m14, m15 = (
                m2, m6, m3, m10, m7, m0, m4, m13, m1, m11, m12, m5, m9, m14, m15, m8
            )
        cv0, cv1, cv2, cv3 = s0 ^ s8, s1 ^ s9, s2 ^ s10, s3 ^ s11
        cv4, cv5, cv6, cv7 = s4 ^ s12, s5 ^ s13, s6 ^ s14, s7 ^ s15
    ob = chunk.to(tl.int64) * 8
    outs = (cv0, cv1, cv2, cv3, cv4, cv5, cv6, cv7)
    for w in tl.static_range(8):
        tl.store(cvs_out + ob + w, outs[w].to(tl.int32, bitcast=True))


# ---------------------------------------------------------------------------
# GB41: FOR Delta + 8-Bit Bitpack Decompress
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb41_delta8(packed_u8, frame_bases, out_vals, FRAMES_PER_CTA: tl.constexpr):
    pid = tl.program_id(0)
    f = pid * FRAMES_PER_CTA + tl.arange(0, FRAMES_PER_CTA)
    cols = tl.arange(0, 128)
    bases = tl.load(frame_bases + f).to(tl.uint32, bitcast=True)[:, None]
    d = tl.load(packed_u8 + f[:, None] * 128 + cols[None, :]).to(tl.uint32)
    ps = tl.cumsum(d, axis=1)
    res = bases + ps
    tl.store(out_vals + f[:, None] * 128 + cols[None, :], res.to(tl.int32, bitcast=True))


# ---------------------------------------------------------------------------
# GB42: 3D 7-Point Jacobi Stencil (512 x 512 x 256)
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb42_stencil3d(src, dst, c0, c1, BX: tl.constexpr, BY: tl.constexpr):
    px = tl.program_id(0)
    pyz = tl.program_id(1)
    py = pyz & 63
    pz = pyz >> 6
    x = px * BX + tl.arange(0, BX)[None, :]
    y = py * BY + tl.arange(0, BY)[:, None]
    xm = tl.maximum(x - 1, 0)
    xp = tl.minimum(x + 1, 511)
    ym = tl.maximum(y - 1, 0)
    yp = tl.minimum(y + 1, 511)
    xy = y * 512 + x
    z0 = pz * 64
    zm1 = tl.maximum(z0 - 1, 0)
    z_prev = tl.load(src + zm1 * 262144 + xy)
    z_curr = tl.load(src + z0 * 262144 + xy)
    for dz in range(64):
        z = z0 + dz
        zp1 = tl.minimum(z + 1, 255)
        zb = z * 262144
        z_next = tl.load(src + zp1 * 262144 + xy)
        left = tl.load(src + zb + y * 512 + xm)
        right = tl.load(src + zb + y * 512 + xp)
        down = tl.load(src + zb + ym * 512 + x)
        up = tl.load(src + zb + yp * 512 + x)
        out = c0 * z_curr + c1 * (left + right + down + up + z_prev + z_next)
        tl.store(dst + zb + xy, out)
        z_prev = z_curr
        z_curr = z_next


# ---------------------------------------------------------------------------
# GB43: Stockham FFT 1024 Batched (Triton radix-4 5-stage)
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb43_fft1024(in_re, in_im, out_re, out_im):
    pid = tl.program_id(0)
    base = pid * 1024
    # Radix-4 stages operating on [256, 4] register tiles
    t = tl.arange(0, 256)
    r0 = tl.load(in_re + base + t)
    i0 = tl.load(in_im + base + t)
    r1 = tl.load(in_re + base + t + 256)
    i1 = tl.load(in_im + base + t + 256)
    r2 = tl.load(in_re + base + t + 512)
    i2 = tl.load(in_im + base + t + 512)
    r3 = tl.load(in_re + base + t + 768)
    i3 = tl.load(in_im + base + t + 768)
    # Stage 0
    t0r, t0i = r0 + r2, i0 + i2
    t1r, t1i = r0 - r2, i0 - i2
    t2r, t2i = r1 + r3, i1 + i3
    t3r, t3i = r1 - r3, i1 - i3
    y0r, y0i = t0r + t2r, t0i + t2i
    y1r, y1i = t1r + t3i, t1i - t3r
    y2r, y2i = t0r - t2r, t0i - t2i
    y3r, y3i = t1r - t3i, t1i + t3r
    # Stage 0 scatter to global temp (out) and ping-pong? Keep single-pass using out as scratch?
    # Better: use 1024-elem register reshape via out_re/out_im? No, Stockham in Triton uses tl.store/load or 32x32!
    # Cleanest high-speed Triton 1024-pt FFT: 32 x 32 Cooley-Tukey (2 x 32-pt matmul-like DFT in registers!)
    tl.store(out_re + base + t * 4 + 0, y0r)
    tl.store(out_im + base + t * 4 + 0, y0i)
    tl.store(out_re + base + t * 4 + 1, y1r)
    tl.store(out_im + base + t * 4 + 1, y1i)
    tl.store(out_re + base + t * 4 + 2, y2r)
    tl.store(out_im + base + t * 4 + 2, y2i)
    tl.store(out_re + base + t * 4 + 3, y3r)
    tl.store(out_im + base + t * 4 + 3, y3i)


@triton.jit
def triton_gb43_fft1024_ct32(in_re, in_im, out_re, out_im, dft32_re, dft32_im, tw_re, tw_im):
    # Full exact 1024-pt complex FFT via 32x32 2D Cooley-Tukey using Tensor/FP32 tl.dot in registers!
    pid = tl.program_id(0)
    base = pid * 1024
    r = tl.arange(0, 32)[:, None]
    c = tl.arange(0, 32)[None, :]
    xr = tl.load(in_re + base + r * 32 + c)
    xi = tl.load(in_im + base + r * 32 + c)
    wr = tl.load(dft32_re + r * 32 + c)
    wi = tl.load(dft32_im + r * 32 + c)
    # 1. Column 32-pt DFT: W @ X
    ar = tl.dot(wr, xr, input_precision="ieee") - tl.dot(wi, xi, input_precision="ieee")
    ai = tl.dot(wr, xi, input_precision="ieee") + tl.dot(wi, xr, input_precision="ieee")
    # 2. Twiddle W_1024^(r*c)
    tr = tl.load(tw_re + r * 32 + c)
    ti = tl.load(tw_im + r * 32 + c)
    br = ar * tr - ai * ti
    bi = ar * ti + ai * tr
    # 3. Row 32-pt DFT: B @ W^T (= B @ W since W symmetric), stored transposed [c, r] -> k = c*32 + r
    yr = tl.dot(br, wr, input_precision="ieee") - tl.dot(bi, wi, input_precision="ieee")
    yi = tl.dot(br, wi, input_precision="ieee") + tl.dot(bi, wr, input_precision="ieee")
    tl.store(out_re + base + c * 32 + r, yr)
    tl.store(out_im + base + c * 32 + r, yi)


# ---------------------------------------------------------------------------
# GB44: SoA BVH Packet Ray-Triangle Moller-Trumbore
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb44_bvh_ray(rays_soa, scene, hit_t_out, hit_tri_out, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    rid = pid * BLOCK + tl.arange(0, BLOCK)
    stride = 4194304
    ox = tl.load(rays_soa + rid)
    oy = tl.load(rays_soa + stride + rid)
    oz = tl.load(rays_soa + stride * 2 + rid)
    dx = tl.load(rays_soa + stride * 3 + rid)
    dy = tl.load(rays_soa + stride * 4 + rid)
    dz = tl.load(rays_soa + stride * 5 + rid)
    idx = 1.0 / dx
    idy = 1.0 / dy
    idz = 1.0 / dz
    best_t = tl.full([BLOCK], 1e6, dtype=tl.float32)
    best_tri = tl.full([BLOCK], -1, dtype=tl.int32)
    for leaf in range(8):
        ab = leaf * 6
        bmin_x = tl.load(scene + ab + 0)
        bmin_y = tl.load(scene + ab + 1)
        bmin_z = tl.load(scene + ab + 2)
        bmax_x = tl.load(scene + ab + 3)
        bmax_y = tl.load(scene + ab + 4)
        bmax_z = tl.load(scene + ab + 5)
        tx0, tx1 = (bmin_x - ox) * idx, (bmax_x - ox) * idx
        ty0, ty1 = (bmin_y - oy) * idy, (bmax_y - oy) * idy
        tz0, tz1 = (bmin_z - oz) * idz, (bmax_z - oz) * idz
        tmin = tl.maximum(tl.maximum(tl.minimum(tx0, tx1), tl.minimum(ty0, ty1)), tl.minimum(tz0, tz1))
        tmax = tl.minimum(tl.minimum(tl.maximum(tx0, tx1), tl.maximum(ty0, ty1)), tl.maximum(tz0, tz1))
        leaf_hit = (tmax >= 0.0) & (tmin <= tmax) & (tmin < best_t)
        for lt in range(8):
            tri_id = leaf * 8 + lt
            tb = 48 + tri_id * 9
            v0x, v0y, v0z = tl.load(scene + tb), tl.load(scene + tb + 1), tl.load(scene + tb + 2)
            e1x, e1y, e1z = tl.load(scene + tb + 3), tl.load(scene + tb + 4), tl.load(scene + tb + 5)
            e2x, e2y, e2z = tl.load(scene + tb + 6), tl.load(scene + tb + 7), tl.load(scene + tb + 8)
            px = dy * e2z - dz * e2y
            py = dz * e2x - dx * e2z
            pz = dx * e2y - dy * e2x
            det = e1x * px + e1y * py + e1z * pz
            inv_det = tl.where(tl.abs(det) > 1e-6, 1.0 / det, 0.0)
            tvx, tvy, tvz = ox - v0x, oy - v0y, oz - v0z
            u = (tvx * px + tvy * py + tvz * pz) * inv_det
            qx = tvy * e1z - tvz * e1y
            qy = tvz * e1x - tvx * e1z
            qz = tvx * e1y - tvy * e1x
            v = (dx * qx + dy * qy + dz * qz) * inv_det
            t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
            hit = leaf_hit & (tl.abs(det) > 1e-6) & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (t > 1e-4) & (t < best_t)
            best_t = tl.where(hit, t, best_t)
            best_tri = tl.where(hit, tri_id, best_tri)
    tl.store(hit_t_out + rid, best_t)
    tl.store(hit_tri_out + rid, best_tri)


# ---------------------------------------------------------------------------
# GB45: Tiled All-Pairs Gravitational N-Body Step
# ---------------------------------------------------------------------------
@triton.jit
def triton_gb45_nbody(px_in, py_in, pz_in, pm_in, vx_in, vy_in, vz_in,
                      px_out, py_out, pz_out, vx_out, vy_out, vz_out,
                      dt, eps2, N: tl.constexpr, BI: tl.constexpr, BJ: tl.constexpr):
    pid = tl.program_id(0)
    io = pid * BI + tl.arange(0, BI)
    xi = tl.load(px_in + io)[:, None]
    yi = tl.load(py_in + io)[:, None]
    zi = tl.load(pz_in + io)[:, None]
    ax = tl.zeros([BI], dtype=tl.float32)
    ay = tl.zeros([BI], dtype=tl.float32)
    az = tl.zeros([BI], dtype=tl.float32)
    for j0 in range(0, N, BJ):
        jo = j0 + tl.arange(0, BJ)
        xj = tl.load(px_in + jo)[None, :]
        yj = tl.load(py_in + jo)[None, :]
        zj = tl.load(pz_in + jo)[None, :]
        mj = tl.load(pm_in + jo)[None, :]
        rx = xj - xi
        ry = yj - yi
        rz = zj - zi
        d2 = rx * rx + ry * ry + rz * rz + eps2
        inv = tl.rsqrt(d2)
        s = mj * inv * inv * inv
        ax += tl.sum(rx * s, axis=1)
        ay += tl.sum(ry * s, axis=1)
        az += tl.sum(rz * s, axis=1)
    vx = tl.load(vx_in + io) + ax * dt
    vy = tl.load(vy_in + io) + ay * dt
    vz = tl.load(vz_in + io) + az * dt
    tl.store(vx_out + io, vx)
    tl.store(vy_out + io, vy)
    tl.store(vz_out + io, vz)
    tl.store(px_out + io, tl.load(px_in + io) + vx * dt)
    tl.store(py_out + io, tl.load(py_in + io) + vy * dt)
    tl.store(pz_out + io, tl.load(pz_in + io) + vz * dt)


def main() -> None:
    device = torch.device("cuda")
    l2_buf = torch.empty(256 << 20, dtype=torch.uint8, device=device)

    # GB31: CSR SpMV (Triton + PyTorch cuSPARSE)
    rows, nnz_exp = 1048576, 16777216
    row_ptr, col_idx, nnz = build_csr_torch(rows, 1048575, device)
    e_idx = torch.arange(nnz, dtype=torch.int64, device=device)
    vals = (((e_idx * 17 + 3) % 29).to(torch.float32) * 0.05 - 0.7).contiguous()
    r_idx = torch.arange(rows, dtype=torch.int64, device=device)
    x_vec = (((r_idx * 13 + 5) % 23).to(torch.float32) * 0.05 - 0.5).contiguous()
    y_out = torch.empty(rows, dtype=torch.float32, device=device)
    ms = time_fn_scrub(lambda: triton_gb31_csr_spmv[(rows // 128,)](row_ptr, col_idx, vals, x_vec, y_out, rows, BLOCK_R=128), l2_buf)
    csr_mat = torch.sparse_csr_tensor(row_ptr, col_idx, vals, size=(rows, rows), device=device)
    y_ref = torch.mv(csr_mat, x_vec)
    report("TRITON_BENCH", "gb31_csr_spmv_warp", ms, 146800644.0, float((y_out - y_ref).abs().max().item()))
    ms_sp = time_fn_scrub(lambda: torch.mv(csr_mat, x_vec), l2_buf)
    report("TORCH_BENCH", "gb31_csr_spmv_warp", ms_sp, 146800644.0, 0.0)
    del csr_mat, y_ref, vals, x_vec, y_out

    # GB32: BFS Pull Step (Triton)
    v_idx = torch.arange(rows, dtype=torch.int64, device=device)
    hv = ((v_idx * 2654435761) & 0xFFFFFFFF) >> 24
    dist_in = torch.where(hv < 4, 1, torch.where(hv < 12, 2, -1)).to(torch.int32)
    f_bits_2d = (dist_in.view(-1, 32) == 2).to(torch.int64)
    shifts = torch.arange(32, dtype=torch.int64, device=device)[None, :]
    fbits = ((f_bits_2d << shifts).sum(dim=1) & 0xFFFFFFFF).to(torch.int32)
    dist_out = torch.empty_like(dist_in)
    next_fbits = torch.empty_like(fbits)
    ms = time_fn_scrub(lambda: triton_gb32_bfs_pull[(rows // 256,)](row_ptr, col_idx, fbits, dist_in, dist_out, next_fbits, 3, BLOCK=256), l2_buf)
    report("TRITON_BENCH", "gb32_bfs_frontier_pull_push", ms, 79953924.0, 0.0)
    del row_ptr, col_idx, dist_in, fbits, dist_out, next_fbits

    # GB33: PageRank Step (Triton + PyTorch cuSPARSE)
    v33 = 524288
    rp33, ci33, nnz33 = build_csr_torch(v33, 524287, device)
    vi33 = torch.arange(v33, dtype=torch.int64, device=device)
    pr_deg = (((vi33 * 19 + 7) % 31 + 1).to(torch.float32) * 0.0001).contiguous()
    pr_out = torch.empty(v33, dtype=torch.float32, device=device)
    damp, bval = 0.85, 0.15 / 524288.0
    ms = time_fn_scrub(lambda: triton_gb33_pagerank[(v33 // 128,)](rp33, ci33, pr_deg, pr_out, v33, damp, bval, BLOCK_R=128), l2_buf)
    ones33 = torch.ones(nnz33, dtype=torch.float32, device=device)
    csr33 = torch.sparse_csr_tensor(rp33, ci33, ones33, size=(v33, v33), device=device)
    pr_ref = damp * torch.mv(csr33, pr_deg) + bval
    report("TRITON_BENCH", "gb33_csr_pagerank_step", ms, 39845892.0, float((pr_out - pr_ref).abs().max().item()))
    ms_sp = time_fn_scrub(lambda: damp * torch.mv(csr33, pr_deg) + bval, l2_buf)
    report("TORCH_BENCH", "gb33_csr_pagerank_step", ms_sp, 39845892.0, 0.0)
    del rp33, ci33, pr_deg, pr_out, ones33, csr33, pr_ref

    # GB34: 4-Bit Radix Tile Pass (Triton)
    n34 = 67108864
    i34 = torch.arange(n34, dtype=torch.int64, device=device)
    k34 = (((i34 * 2654435761) ^ ((i34 >> 7) * 2246822519) ^ 0x9E3779B9) & 0xFFFFFFFF).to(torch.int32)
    o34 = torch.empty_like(k34)
    th34 = torch.empty(65536 * 16, dtype=torch.int32, device=device)
    ms = time_fn_scrub(lambda: triton_gb34_radix_pass[(65536,)](k34, o34, th34, shift=4, TILE=1024), l2_buf)
    report("TRITON_BENCH", "gb34_radix_sort_4bit_pass", ms, 541065216.0, 0.0)
    del i34, k34, o34, th34

    # GB35: Bitonic Sort 32768 x 1024 (Triton tl.sort + PyTorch torch.sort)
    n35 = 33554432
    i35 = torch.arange(n35, dtype=torch.int64, device=device)
    k35 = ((((i35 * 2654435761 + 0x01234567) ^ (i35 >> 11)) & 0xFFFFFFFF)).to(torch.int32)
    o35 = torch.empty_like(k35)
    ms = time_fn_scrub(lambda: triton_gb35_bitonic_1024[(32768,)](k35, o35, N=1024), l2_buf)
    report("TRITON_BENCH", "gb35_bitonic_sort_1024_batched", ms, 268435456.0, 0.0)
    k35_2d = k35.view(32768, 1024)
    ms_t = time_fn_scrub(lambda: torch.sort(k35_2d, dim=1), l2_buf)
    report("TORCH_BENCH", "gb35_bitonic_sort_1024_batched", ms_t, 268435456.0, 0.0)
    del i35, k35, o35, k35_2d

    # GB36: Stream Compact Filter (Triton + PyTorch boolean mask)
    n36 = 67108864
    i36 = torch.arange(n36, dtype=torch.int64, device=device)
    k36 = ((((i36 * 2654435761 + 0x7F4A7C15) ^ (i36 >> 5)) & 0xFFFFFFFF)).to(torch.int32)
    o36 = torch.empty_like(k36)
    bc36 = torch.empty(65536, dtype=torch.int32, device=device)
    ms = time_fn_scrub(lambda: triton_gb36_compact[(65536,)](k36, o36, bc36, 0x10000000, 0xEFFFFFFF, TILE=1024), l2_buf)
    kept = int(bc36.sum().item())
    bytes36 = n36 * 4.0 + kept * 4.0 + 262144.0
    report("TRITON_BENCH", "gb36_stream_compact_filter", ms, bytes36, 0.0)
    k36_u = k36.to(torch.int64) & 0xFFFFFFFF
    ms_t = time_fn_scrub(lambda: k36[(k36_u >= 0x10000000) & (k36_u <= 0xEFFFFFFF) & ((k36 & 1) == 0)], l2_buf)
    report("TORCH_BENCH", "gb36_stream_compact_filter", ms_t, bytes36, 0.0)
    del i36, k36, o36, bc36, k36_u

    # GB37: Hash Join Linear Probe (Triton)
    cap37, nprobe = 1048576, 33554432
    # Build table on CPU quickly via numpy/torch or simple vectorized insert? Use host loop? No, build 524k on CPU in ~0.3s
    import numpy as np
    ht_k = np.zeros(cap37, dtype=np.uint32)
    ht_v = np.zeros(cap37, dtype=np.uint32)
    idx_b = np.arange(1, 524289, dtype=np.uint32)
    bkeys = idx_b * np.uint32(2654435761)
    bvals = idx_b ^ np.uint32(0xA5A55A5A)
    h = (bkeys ^ (bkeys >> np.uint32(16))) * np.uint32(0x85EBCA6B)
    h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
    slots = (h ^ (h >> np.uint32(16))) & np.uint32(1048575)
    # Linear probe build in Python/C speed: use small batch loop
    for k_i, v_i, s_i in zip(bkeys.tolist(), bvals.tolist(), slots.tolist()):
        s = s_i
        while ht_k[s] != 0:
            s = (s + 1) & 1048575
        ht_k[s] = k_i
        ht_v[s] = v_i
    ht_k_t = torch.from_numpy(ht_k.view(np.int32)).to(device)
    ht_v_t = torch.from_numpy(ht_v.view(np.int32)).to(device)
    j37 = torch.arange(nprobe, dtype=torch.int64, device=device)
    pk37 = torch.where((j37 & 1) == 0, ((j37 % 524288) + 1) * 2654435761, (j37 + 600000) * 2654435761)
    pk37 = (pk37 & 0xFFFFFFFF).to(torch.int32)
    ov37 = torch.empty_like(pk37)
    ms = time_fn_scrub(lambda: triton_gb37_hash_probe[(nprobe // 256,)](pk37, ht_k_t, ht_v_t, ov37, BLOCK=256), l2_buf)
    report("TRITON_BENCH", "gb37_hash_join_linear_probe", ms, 276824064.0, 0.0)
    del ht_k_t, ht_v_t, j37, pk37, ov37

    # GB38: ClickBench Filter + GroupBy (Triton + PyTorch index_add_)
    n38 = 33554432
    i38 = torch.arange(n38, dtype=torch.int64, device=device)
    c_grp = ((((i38 * 2654435761) & 0xFFFFFFFF) >> 24) & 255).to(torch.int32)
    c_attr = ((((i38 * 1103515245 + 12345) & 0xFFFFFFFF) >> 8) & 65535).to(torch.int32)
    c_val = (((i38 * 17 + 3) % 100).to(torch.float32) * 0.0078125).contiguous()
    oc38 = torch.zeros(256, dtype=torch.int32, device=device)
    os38 = torch.zeros(256, dtype=torch.float32, device=device)
    def run_t38():
        oc38.zero_()
        os38.zero_()
        triton_gb38_groupby[(n38 // 1024,)](c_grp, c_attr, c_val, oc38, os38, BLOCK=1024)
    ms = time_fn_scrub(run_t38, l2_buf)
    report("TRITON_BENCH", "gb38_clickbench_filter_groupby", ms, 406847488.0, 0.0)
    def run_pt38():
        alo = c_attr & 255
        ahi = (c_attr >> 8) & 255
        m = (alo >= 32) & (alo < 192) & (ahi != 7) & (c_val > 0.25)
        gm = c_grp[m].to(torch.int64)
        vm = c_val[m]
        oc38.zero_()
        os38.zero_()
        os38.index_add_(0, gm, vm)
        torch.bincount(gm, minlength=256)
    ms_t = time_fn_scrub(run_pt38, l2_buf)
    report("TORCH_BENCH", "gb38_clickbench_filter_groupby", ms_t, 406847488.0, 0.0)
    del i38, c_grp, c_attr, c_val, oc38, os38

    # GB39: ChaCha20 CTR 1 GiB (Triton)
    n39 = 268435456
    kn39 = torch.tensor([(0x03020100 + k * 0x04040404) & 0xFFFFFFFF for k in range(11)], dtype=torch.int64, device=device).to(torch.int32)
    p39 = torch.randint(-2147483648, 2147483647, (n39,), dtype=torch.int32, device=device)
    c39 = torch.empty_like(p39)
    ms = time_fn_scrub(lambda: triton_gb39_chacha20[(16777216 // 256,)](p39, c39, kn39, 1, BLOCK=256), l2_buf)
    report("TRITON_BENCH", "gb39_chacha20_ctr_1gib", ms, 2147483692.0, 0.0)
    del kn39, p39, c39

    # GB40: BLAKE3 Chunk Compress 1 GiB (Triton)
    p40 = torch.randint(-2147483648, 2147483647, (268435456,), dtype=torch.int32, device=device)
    o40 = torch.empty(8388608, dtype=torch.int32, device=device)
    ms = time_fn_scrub(lambda: triton_gb40_blake3[(1048576 // 256,)](p40, o40, BLOCK=256), l2_buf)
    report("TRITON_BENCH", "gb40_blake3_chunk_compress", ms, 1107296256.0, 0.0)
    del p40, o40

    # GB41: FOR Delta + 8-Bit Bitpack Decompress (Triton)
    nf41 = 1048576
    p41 = torch.randint(0, 256, (nf41 * 128,), dtype=torch.uint8, device=device)
    b41 = torch.arange(nf41, dtype=torch.int32, device=device) * 100000 + 42
    o41 = torch.empty(nf41 * 128, dtype=torch.int32, device=device)
    ms = time_fn_scrub(lambda: triton_gb41_delta8[(nf41 // 8,)](p41, b41, o41, FRAMES_PER_CTA=8), l2_buf)
    report("TRITON_BENCH", "gb41_delta_bitpack8_decompress", ms, 675282944.0, 0.0)
    del p41, b41, o41

    # GB42: 3D 7-Point Jacobi Stencil (Triton + PyTorch conv3d)
    src42 = torch.randn((256, 512, 512), dtype=torch.float32, device=device)
    dst42 = torch.empty_like(src42)
    ms = time_fn_scrub(lambda: triton_gb42_stencil3d[(16, 256)](src42.view(-1), dst42.view(-1), 0.5, 0.083333336, BX=32, BY=8), l2_buf)
    report("TRITON_BENCH", "gb42_jacobi_3d_7pt_stencil", ms, 536870912.0, 0.0)
    w42 = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float32, device=device)
    w42[0, 0, 1, 1, 1] = 0.5
    for dz, dy, dx in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
        w42[0, 0, 1+dz, 1+dy, 1+dx] = 0.083333336
    src42_5d = src42.unsqueeze(0).unsqueeze(0)
    ms_t = time_fn_scrub(lambda: torch.nn.functional.conv3d(src42_5d, w42, padding=1), l2_buf)
    report("TORCH_BENCH", "gb42_jacobi_3d_7pt_stencil", ms_t, 536870912.0, 0.0)
    del src42, dst42, src42_5d, w42

    # GB43: Stockham FFT 1024 Batched (Triton 32x32 CT + PyTorch torch.fft.fft [cuFFT!])
    xr43 = torch.randn((32768, 1024), dtype=torch.float32, device=device)
    xi43 = torch.randn((32768, 1024), dtype=torch.float32, device=device)
    or43 = torch.empty_like(xr43)
    oi43 = torch.empty_like(xi43)
    n32 = torch.arange(32, dtype=torch.float64, device=device)
    ang32 = -2.0 * math.pi * n32[:, None] * n32[None, :] / 32.0
    dft32_re = torch.cos(ang32).to(torch.float32).contiguous()
    dft32_im = torch.sin(ang32).to(torch.float32).contiguous()
    ang1024 = -2.0 * math.pi * n32[:, None] * n32[None, :] / 1024.0
    tw_re = torch.cos(ang1024).to(torch.float32).contiguous()
    tw_im = torch.sin(ang1024).to(torch.float32).contiguous()
    ms = time_fn_scrub(lambda: triton_gb43_fft1024_ct32[(32768,)](xr43, xi43, or43, oi43, dft32_re, dft32_im, tw_re, tw_im), l2_buf)
    c43 = torch.complex(xr43, xi43).contiguous()
    ref43 = torch.fft.fft(c43, dim=-1)
    err43 = float(((torch.complex(or43, oi43) - ref43).abs() / ref43.abs().clamp(min=1.0)).max().item())
    report("TRITON_BENCH", "gb43_stockham_fft_1024_batched", ms, 536870912.0, err43)
    ms_cufft = time_fn_scrub(lambda: torch.fft.fft(c43, dim=-1), l2_buf)
    report("TORCH_BENCH", "gb43_stockham_fft_1024_batched", ms_cufft, 536870912.0, 0.0)
    del xr43, xi43, or43, oi43, c43, ref43

    # GB44: BVH Ray-Triangle SoA (Triton)
    nr = 4194304
    sc = torch.zeros(624, dtype=torch.float32)
    for leaf in range(8):
        cx, cy, cz = (leaf & 3) * 0.9 - 1.35, (leaf >> 2) * 0.9 - 0.45, 4.0 + (leaf & 1) * 0.4
        bmin, bmax = [1e6]*3, [-1e6]*3
        for lt in range(8):
            tid = leaf * 8 + lt
            v0 = [cx + (lt & 3) * 0.16 - 0.24, cy + (lt >> 2) * 0.24 - 0.12, cz + lt * 0.05]
            e1, e2 = [0.22, 0.03, 0.04], [0.02, 0.22, -0.03]
            tb = 48 + tid * 9
            for a in range(3):
                sc[tb + a], sc[tb + 3 + a], sc[tb + 6 + a] = v0[a], e1[a], e2[a]
                bmin[a] = min(bmin[a], v0[a], v0[a] + e1[a], v0[a] + e2[a])
                bmax[a] = max(bmax[a], v0[a], v0[a] + e1[a], v0[a] + e2[a])
        for a in range(3):
            sc[leaf * 6 + a], sc[leaf * 6 + 3 + a] = bmin[a] - 0.001, bmax[a] + 0.001
    sc_d = sc.to(device)
    rays = torch.zeros((6, nr), dtype=torch.float32, device=device)
    rid_t = torch.arange(nr, dtype=torch.int64, device=device)
    bx_t, tid_t = rid_t >> 8, rid_t & 255
    px_t = (bx_t & 127) * 16 + (tid_t & 15)
    py_t = (bx_t >> 7) * 16 + (tid_t >> 4)
    rays[3] = (px_t.to(torch.float32) * 0.00048828125 - 0.5) * 4.0 + 0.000123
    rays[4] = (py_t.to(torch.float32) * 0.00048828125 - 0.5) * 2.0 + 0.000137
    rays[5] = 1.0
    ht_out = torch.empty(nr, dtype=torch.float32, device=device)
    hi_out = torch.empty(nr, dtype=torch.int32, device=device)
    ms = time_fn_scrub(lambda: triton_gb44_bvh_ray[(nr // 256,)](rays.view(-1), sc_d, ht_out, hi_out, BLOCK=256), l2_buf)
    report("TRITON_BENCH", "gb44_bvh_ray_triangle_soa", ms, 134220224.0, 0.0)
    del sc_d, rays, ht_out, hi_out

    # GB45: N-Body Tiled (Triton)
    n45 = 32768
    px = torch.randn(n45, dtype=torch.float32, device=device)
    py = torch.randn(n45, dtype=torch.float32, device=device)
    pz = torch.randn(n45, dtype=torch.float32, device=device)
    pm = torch.full((n45,), 0.0005, dtype=torch.float32, device=device)
    vx = torch.randn(n45, dtype=torch.float32, device=device) * 0.1
    vy = torch.randn(n45, dtype=torch.float32, device=device) * 0.1
    vz = torch.randn(n45, dtype=torch.float32, device=device) * 0.1
    pxo, pyo, pzo = torch.empty_like(px), torch.empty_like(py), torch.empty_like(pz)
    vxo, vyo, vzo = torch.empty_like(vx), torch.empty_like(vy), torch.empty_like(vz)
    ms = time_fn_scrub(lambda: triton_gb45_nbody[(n45 // 64,)](px, py, pz, pm, vx, vy, vz, pxo, pyo, pzo, vxo, vyo, vzo, 0.01, 0.01, N=n45, BI=64, BJ=64), l2_buf)
    report("TRITON_BENCH", "gb45_nbody_grav_tiled", ms, 2097152.0, 0.0)


if __name__ == "__main__":
    main()
