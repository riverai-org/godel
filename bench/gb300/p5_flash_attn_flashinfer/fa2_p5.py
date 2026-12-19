#!/usr/bin/env python3
"""Upstream `flash_attn` 2.7.4 (FlashAttention-2, NGC build with sm_100 kernels) timings for Pack 5.

Runs under the system interpreter (`/usr/bin/python3`: torch 2.10 NGC + `flash_attn` 2.7.4) because
the monorepo venv only ships the FA4 `flash_attn.cute` namespace. Uses the *same* cold-L2 +
GPU-spin protocol (`p5_common.bench_cold`) and the same shapes / dtypes / semantics as the Pure-Gödel
kernels, and checks each FA2 output against the same FP32 reference rows so semantic parity
(e.g. ALiBi sign convention, window bounds, softcap) is verified, not assumed.

Usage: /usr/bin/python3 fa2_p5.py <out.json>
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from typing import Any, Dict, List

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p5_common import SM_SCALE, acc_stats, alibi_slopes, attn_ref_rows, bench_cold  # noqa: E402

import flash_attn  # noqa: E402
from flash_attn import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache  # noqa: E402
from flash_attn.flash_attn_interface import _flash_attn_backward  # noqa: E402

VARLEN_SEQS = [2048, 300, 1492, 777, 1015, 1280, 512, 768, 1024, 640, 1408, 896, 1152, 384, 1664, 1024]


def bf16_rand(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, device="cuda", dtype=torch.float32).to(torch.bfloat16)


def entry(name: str, fn, **extra: Any) -> Dict[str, Any]:
    try:
        r = bench_cold(fn)
        r.update(extra)
        r["name"] = name
        return r
    except Exception as e:
        return {"name": name, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def check_rows(o: torch.Tensor, q, k, v, mode: str, slopes=None) -> float:
    B, S, H, D = q.shape
    g = H // k.shape[2]
    worst = 1.0
    for b, h in [(0, 0), (B - 1, H - 1)]:
        ref = attn_ref_rows(q[b, :, h], k[b, :, h // g], v[b, :, h // g], mode, float(slopes[h]) if slopes is not None else 0.0)
        worst = min(worst, acc_stats(o[b, :, h], ref)["cos_sim"])
    return worst


def fwd(kid: str, B: int, S: int, H: int, HKV: int, mode: str) -> Dict[str, Any]:
    D = 128
    q, k, v = bf16_rand(B, S, H, D), bf16_rand(B, S, HKV, D), bf16_rand(B, S, HKV, D)
    kw: Dict[str, Any] = dict(causal=True, softmax_scale=SM_SCALE)
    slopes = None
    if mode == "window":
        kw["window_size"] = (511, 0)
    if mode == "softcap":
        kw["softcap"] = 50.0
    if mode == "alibi":
        slopes = alibi_slopes(H)
        kw["alibi_slopes"] = slopes
    o = flash_attn_func(q, k, v, **kw)
    cos = check_rows(o, q, k, v, mode, slopes)
    return {"libs": [entry("flash_attn 2.7.4 flash_attn_func (FA2)", lambda: flash_attn_func(q, k, v, **kw), cos_vs_fp32_ref=cos)]}


def varlen() -> Dict[str, Any]:
    H, D = 32, 128
    total = sum(VARLEN_SEQS)
    cu = torch.tensor([0] + list(torch.tensor(VARLEN_SEQS).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    q, k, v = bf16_rand(total, H, D), bf16_rand(total, H, D), bf16_rand(total, H, D)
    mx = max(VARLEN_SEQS)
    o = flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, causal=True, softmax_scale=SM_SCALE)
    a0, a1 = int(cu[3]), int(cu[4])
    cos = acc_stats(o[a0:a1, 5], attn_ref_rows(q[a0:a1, 5], k[a0:a1, 5], v[a0:a1, 5], "causal"))["cos_sim"]
    return {"libs": [entry("flash_attn 2.7.4 flash_attn_varlen_func (FA2)", lambda: flash_attn_varlen_func(q, k, v, cu, cu, mx, mx, causal=True, softmax_scale=SM_SCALE), cos_vs_fp32_ref=cos)]}


def bwd() -> Dict[str, Any]:
    B, S, H, D = 4, 2048, 32, 64
    sc = 1.0 / math.sqrt(D)
    q, k, v, do = (bf16_rand(B, S, H, D) for _ in range(4))
    out, lse, _ = flash_attn_func(q, k, v, causal=True, softmax_scale=sc, return_attn_probs=True)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def run():
        _flash_attn_backward(do, q, k, v, out, lse, dq, dk, dv, 0.0, sc, True, -1, 0, 0.0, None, False, None)
    libs = [entry("flash_attn 2.7.4 _flash_attn_backward (FA2 dq/dk/dv kernels)", run)]
    q2, k2, v2 = (x.detach().clone().requires_grad_(True) for x in (q, k, v))
    o2 = flash_attn_func(q2, k2, v2, causal=True, softmax_scale=sc)
    libs.append(entry("flash_attn 2.7.4 autograd backward (FA2)", lambda: torch.autograd.grad(o2, (q2, k2, v2), do, retain_graph=True)))
    return {"libs": libs}


def decode() -> Dict[str, Any]:
    B, S, HQ, HKV, D = 64, 4096, 32, 4, 128
    q = bf16_rand(B, 1, HQ, D)
    kc, vc = bf16_rand(B, S, HKV, D), bf16_rand(B, S, HKV, D)
    seqlens = torch.full((B,), S, device="cuda", dtype=torch.int32)
    libs: List[Dict[str, Any]] = [entry("flash_attn 2.7.4 flash_attn_with_kvcache (contiguous cache; FA2 paging needs page % 256 == 0)", lambda: flash_attn_with_kvcache(q, kc, vc, cache_seqlens=seqlens, softmax_scale=SM_SCALE))]
    PS = 256
    npg = B * S // PS
    kp = kc.view(npg, PS, HKV, D)
    vp = vc.view(npg, PS, HKV, D)
    perm = torch.randperm(npg, device="cuda")
    kp2, vp2 = torch.empty_like(kp), torch.empty_like(vp)
    kp2[perm] = kp
    vp2[perm] = vp
    bt = perm.view(B, S // PS).to(torch.int32)
    libs.append(entry("flash_attn 2.7.4 flash_attn_with_kvcache (paged, page_size=256)", lambda: flash_attn_with_kvcache(q, kp2, vp2, cache_seqlens=seqlens, block_table=bt, softmax_scale=SM_SCALE)))
    return {"libs": libs}


def main() -> None:
    out_json = sys.argv[1]
    res: Dict[str, Any] = {"_meta": {"torch": torch.__version__, "flash_attn": flash_attn.__version__}}
    jobs = [
        ("gb61", lambda: fwd("gb61", 4, 4096, 32, 32, "causal")),
        ("gb62", lambda: fwd("gb62", 4, 4096, 32, 8, "causal")),
        ("gb63", lambda: fwd("gb63", 4, 8192, 32, 32, "window")),
        ("gb64", lambda: fwd("gb64", 4, 4096, 32, 32, "softcap")),
        ("gb65", lambda: fwd("gb65", 4, 4096, 32, 32, "alibi")),
        ("gb66", varlen),
        ("gb67", bwd),
        ("gb68", decode),
    ]
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    for kid, fn in jobs:
        if only and kid not in only:
            continue
        torch.manual_seed(int(kid[2:]))
        try:
            res[kid] = fn()
        except Exception as e:
            res[kid] = {"libs": [{"name": "flash_attn 2.7.4", "error": f"{type(e).__name__}: {str(e)[:300]}"}]}
        torch.cuda.empty_cache()
        print(f"FA2 {kid} " + " | ".join(f"{l['name']}={l.get('median_us', float('nan')):.2f}us" if "median_us" in l else f"{l['name']}=ERR {l.get('error')}" for l in res[kid]["libs"]), flush=True)
    json.dump(res, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
