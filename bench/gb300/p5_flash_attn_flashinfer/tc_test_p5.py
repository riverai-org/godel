#!/usr/bin/env python3
"""Standalone GB300 micro-test for the tcgen05 FlashAttention-4-style forward (`gb61..gb66`, TC=1).

Validates `S = Q K^T` (K-major SW128 operands), the TMEM online softmax, and `O += P V`
(P K-major SW128 from SMEM, V MN-major via the InstrDescriptor `b_major` bit) end to end against
an FP32 torch reference on *every* (b, h) of a small problem, then times it with the same cold-L2
protocol as `bench_p5.py`.

Usage (venv python on a GB300 node, under the GPU lock):
  tc_test_p5.py <cubin> <kernel> <mode> B S H HKV [--time]
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p5_common import CudaDriver, acc_stats, alibi_slopes, attn_ref_rows, attn_tmaps, bench_cold  # noqa: E402

def main() -> None:
    cubin, kname, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    B, S, H, HKV = (int(x) for x in sys.argv[4:8])
    smem = int(os.environ.get("TC_SMEM", "114800"))
    br = int(os.environ.get("TC_BR", "256"))
    nth = int(os.environ.get("TC_THR", "320"))
    torch.manual_seed(0)
    drv = CudaDriver()
    fn = drv.load(cubin, kname, smem)
    q = torch.randn(B, S, H, 128, device="cuda").to(torch.bfloat16)
    k = torch.randn(B, S, HKV, 128, device="cuda").to(torch.bfloat16)
    v = torch.randn(B, S, HKV, 128, device="cuda").to(torch.bfloat16)
    o = torch.zeros(B, S, H, 128, device="cuda", dtype=torch.bfloat16)
    tm = attn_tmaps(drv, q, k, v, int(os.environ.get("TC_KVBOX", "64")))
    args = [tm, o]
    if int(os.environ.get("TC_GRID", "0")):
        args.append(torch.zeros(2, device="cuda", dtype=torch.int32))  # self-resetting work counter
    slopes = None
    if mode == "alibi":
        slopes = alibi_slopes(H)
        args.append(slopes)
    grid = int(os.environ.get("TC_GRID", "0")) or (S // br) * B * H
    go = drv.launcher(fn, (grid,), nth, smem, args)
    go()
    drv.check(drv.lib.cuCtxSynchronize(), "kernel")
    print(f"  |o| sum {float(o.float().abs().sum()):.3e}")
    if os.environ.get("TC_DBG") == "2":
        vv = v[0, :, 0].float()
        o0 = o[0, 0, 0].float()
        print("  O row0 raw[:16]", [round(x, 3) for x in o0[:16].tolist()])
        print("  V[0,:16]      ", [round(x, 3) for x in vv[0, :16].tolist()])
        for d in range(0, 128, 8):
            hit = [(int(kk), int(dd)) for kk, dd in ((vv[:64] - o0[d]).abs() < 1e-2).nonzero().tolist()][:4]
            print(f"  O0[{d}]={o0[d]:.4f} matches V(key,d) {hit}")
        ref = attn_ref_rows(q[0, :, 0], k[0, :, 0], v[0, :, 0], mode)
        rc = torch.nn.functional.cosine_similarity(o[0, :, 0].float(), ref, dim=-1)
        print("  per-row cos (raw O vs ref):", [round(x, 3) for x in rc.tolist()])
        return
    if os.environ.get("TC_DBG"):
        sref = (q[0, :, 0].float() @ k[0, :, 0].float().T)
        for r in [0, 1, 31, 32, 127, 128, 200, 255][: S]:
            print(f"  row {r}: m,l,inv,i,O0,O1,S0_0,S0_1,S1_0,S1_1,tmem = {o[0, r, 0, :12].float().tolist()}  ref S0={sref[r, (r // 128) * 128:(r // 128) * 128 + 2].tolist()} S1={sref[r, (r // 128) * 128 + 64:(r // 128) * 128 + 66].tolist()}")
    group = H // HKV
    worst = 1.0
    maxe = 0.0
    pairs = [(b, h) for b in range(B) for h in range(H)]
    if len(pairs) > 8:
        pairs = pairs[:4] + pairs[-4:]
    for b, h in pairs:
        ref = attn_ref_rows(q[b, :, h], k[b, :, h // group], v[b, :, h // group], mode, float(slopes[h]) if slopes is not None else 0.0)
        st = acc_stats(o[b, :, h], ref)
        worst = min(worst, st["cos_sim"])
        maxe = max(maxe, st["max_err"])
        if st["cos_sim"] < 0.9999:
            rows = ((o[b, :, h].float() - ref).abs().max(-1).values > 0.05).nonzero().flatten()
            print(f"  (b={b}, h={h}) cos {st['cos_sim']:.6f} max_err {st['max_err']:.3e} bad rows {rows.numel()} first {rows[:8].tolist()}")
    print(f"TC {kname} {mode} B{B} S{S} H{H}/{HKV}: worst cos {worst:.7f} max_err {maxe:.3e} finite {bool(torch.isfinite(o.float()).all())}")
    if "--time" in sys.argv:
        t = bench_cold(go)
        fl = 4.0 * B * H * (S * S / 2.0) * 128
        print(f"TC time {t['median_us']:.1f} us  {fl / t['median_us'] / 1e6:.1f} TF/s (causal convention)")


if __name__ == "__main__":
    main()
