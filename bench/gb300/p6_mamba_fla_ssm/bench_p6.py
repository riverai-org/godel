#!/usr/bin/env python3
"""GB300 Pack 6 (`gb76..gb90`) live device harness: Pure-Gödel cubins vs upstream
`causal_conv1d 1.6.2`, `mamba_ssm 2.3.2`, `fla 0.5.2`, PyTorch eager and `torch.compile`.

Every case builds ONE set of seeded input tensors, feeds the *identical* tensors to every
implementation, checks every output against an FP32 PyTorch reference of the exact upstream
equations, and times every implementation with the identical cold-L2 protocol of `p6_common.py`.

Usage (on a GB300 node,:
    python3 bench_p6.py --meta meta.json --out results.json [--only gb89,gb76] [--iters 50]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from typing import Any, Callable, Dict, List

import torch
import torch.nn.functional as F

from p6_common import CudaDriver, acc_stats, bench_cold

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

CASES: Dict[str, Callable[["Ctx"], Dict[str, Any]]] = {}


def case(cid: str):
    def deco(f):
        CASES[cid] = f
        return f
    return deco


class Ctx:
    def __init__(self, drv: CudaDriver, meta: Dict[str, Any], iters: int, warmup: int) -> None:
        self.drv = drv
        self.meta = meta
        self.iters = iters
        self.warmup = warmup

    def kernel(self, cid: str, entry: str, grid, block: int, args: List[Any]) -> Callable[[], None]:
        m = self.meta[cid]
        smem = int(m["smem"].get(entry, 0))
        smem = smem if smem > 49152 else 0  # <= 48 KiB tiles are static `.shared`; > 48 KiB use the extern dynamic `smem_smem[]`
        fn = self.drv.load(m["cubin"], entry, smem)
        return self.drv.launcher(fn, grid, block, smem, args)


def seeded(seed: int) -> torch.Generator:
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    return g


def randn(shape, dtype=torch.bfloat16, gen=None, scale=1.0) -> torch.Tensor:
    return (torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen) * scale).to(dtype)


def rand(shape, dtype=torch.bfloat16, gen=None, lo=0.0, hi=1.0) -> torch.Tensor:
    return (torch.rand(shape, device="cuda", dtype=torch.float32, generator=gen) * (hi - lo) + lo).to(dtype)


def run_impls(ctx: Ctx, impls: Dict[str, Dict[str, Any]], ref: Any) -> Dict[str, Any]:
    """Each impl: {"fn": zero-arg callable returning output(s), "lib": str, "out": optional post-proc}.

    `ref` is a tensor or a tuple of tensors (FP32 reference); multi-output kernels report the worst output."""
    res: Dict[str, Any] = {}
    for name, spec in impls.items():
        entry: Dict[str, Any] = {"lib": spec.get("lib", name)}
        try:
            if "pre" in spec:
                spec["pre"]()
            out = spec["fn"]()
            torch.cuda.synchronize()
            if "out" in spec:
                out = spec["out"]()
            outs = out if isinstance(out, (tuple, list)) else (out,)
            refs = ref if isinstance(ref, (tuple, list)) else (ref,)
            if len(outs) != len(refs) or len(outs) == 0:
                raise ValueError(f"output count mismatch: got {len(outs)} vs expected {len(refs)}")
            accs = [acc_stats(o, r) for o, r in zip(outs, refs)]
            all_finite = all(
                bool(a.get("finite", False))
                and math.isfinite(a.get("rel_max_err", float("nan")))
                and math.isfinite(a.get("max_err", float("nan")))
                for a in accs
            )
            if not all_finite:
                worst = {"finite": False, "max_err": float("inf"), "rel_max_err": float("inf"), "cos_sim": float("nan")}
            else:
                worst = max(accs, key=lambda a: a["rel_max_err"])
            entry["acc"] = worst
            if len(accs) > 1:
                entry["acc_per_output"] = accs
            del out, outs
            entry["time"] = bench_cold(spec["fn"], warmup=ctx.warmup, iters=ctx.iters)
        except Exception as e:  # noqa: BLE001 - record and continue
            entry["error"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        torch.cuda.synchronize()
        res[name] = entry
        t = entry.get("time", {}).get("median_us")
        a = entry.get("acc", {})
        print(f"  {name:28s} {('%.2f us' % t) if t else 'ERR':>12s}  max_err={a.get('max_err', float('nan')):.3e} rel={a.get('rel_max_err', float('nan')):.2e}", flush=True)
    return res


def compiled(f: Callable) -> Callable:
    return torch.compile(f, dynamic=False, fullgraph=False)


# ---------------------------------------------------------------------------------------------
# GB89: RWKV token-shift channel mix  y = x + mu * (x[t-1] - x[t])
# ---------------------------------------------------------------------------------------------
@case("gb89")
def gb89(ctx: Ctx) -> Dict[str, Any]:
    from fla.modules.token_shift import token_shift

    B, T, D = 16, 4096, 4096
    g = seeded(89)
    x = randn((B, T, D), gen=g)
    mu = rand((D,), gen=g)
    xf = x.float()
    prev = F.pad(xf, (0, 0, 1, -1))
    ref = xf + mu.float() * (prev - xf)
    y = torch.empty_like(x)
    k = ctx.kernel("gb89", "gb89_fla_token_shift_fwd", (2, 4096), 256, [x, mu, y])

    def torch_mix(x, mu):
        return torch.addcmul(x, mu, F.pad(x, (0, 0, 1, -1)) - x)

    tc = compiled(torch_mix)
    impls = {
        "godel": {"fn": lambda: (k(), y)[1], "lib": "Pure-Godel PTX"},
        "fla_token_shift+addcmul": {"fn": lambda: torch.addcmul(x, mu, token_shift(x)), "lib": "fla 0.5.2 token_shift (Triton) + torch.addcmul"},
        "torch_eager": {"fn": lambda: torch_mix(x, mu), "lib": "PyTorch eager"},
        "torch_compile": {"fn": lambda: tc(x, mu), "lib": "torch.compile (Inductor)"},
    }
    return {
        "bytes": 2 * B * T * D * 2 + D * 2,
        "flops": 3 * B * T * D,
        "impls": run_impls(ctx, impls, ref),
    }


# ---------------------------------------------------------------------------------------------
# GB76: causal_conv1d_fn(x, w, b, activation="silu")
# ---------------------------------------------------------------------------------------------
@case("gb76")
def gb76(ctx: Ctx) -> Dict[str, Any]:
    from causal_conv1d import causal_conv1d_fn
    from causal_conv1d.causal_conv1d_interface import causal_conv1d_ref

    B, D, L, W = 16, 4096, 4096, 4
    g = seeded(76)
    x = randn((B, D, L), gen=g)
    w = randn((D, W), gen=g, scale=0.5)
    b = randn((D,), gen=g, scale=0.5)
    ref = F.silu(F.conv1d(x.float(), w.float().unsqueeze(1), b.float(), padding=W - 1, groups=D)[..., :L])
    y = torch.empty_like(x)
    k = ctx.kernel("gb76", "gb76_causal_conv1d_fwd_silu", (B * D // 8,), 256, [x, w, b, y])
    tref = lambda: causal_conv1d_ref(x, w, b, activation="silu")  # noqa: E731
    tc = compiled(lambda x, w, b: causal_conv1d_ref(x, w, b, activation="silu"))
    impls = {
        "godel": {"fn": lambda: (k(), y)[1], "lib": "Pure-Godel PTX"},
        "causal_conv1d": {"fn": lambda: causal_conv1d_fn(x, w, b, activation="silu"), "lib": "causal_conv1d 1.6.2 (Tri Dao CUDA)"},
        "torch_eager": {"fn": tref, "lib": "PyTorch eager (cuDNN F.conv1d)"},
        "torch_compile": {"fn": lambda: tc(x, w, b), "lib": "torch.compile (Inductor)"},
    }
    del_ref = run_impls(ctx, impls, ref)
    return {"bytes": 2 * B * D * L * 2 + D * (W + 1) * 2, "flops": B * D * L * (2 * W + 4), "impls": del_ref}


# ---------------------------------------------------------------------------------------------
# GB88: fla l2norm_fwd + l2norm_bwd (fused)
# ---------------------------------------------------------------------------------------------
@case("gb88")
def gb88(ctx: Ctx) -> Dict[str, Any]:
    from fla.modules.l2norm import l2norm_bwd, l2norm_fwd

    N, D = 65536, 128
    eps = 1e-6
    g = seeded(88)
    x = randn((N, D), gen=g)
    dy = randn((N, D), gen=g)

    def math_ref(x, dy):
        xf, df = x.float(), dy.float()
        rstd = torch.rsqrt((xf * xf).sum(-1, keepdim=True) + eps)
        yf = xf * rstd
        dx = df * rstd - (df * yf).sum(-1, keepdim=True) * yf * rstd
        return yf, dx

    ref = math_ref(x, dy)
    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    k = ctx.kernel("gb88", "gb88_fla_l2norm_fwd_bwd", (N // 16,), 256, [x, dy, y, dx, eps])

    def fla_fb():
        yy, rstd = l2norm_fwd(x, eps)
        return yy, l2norm_bwd(yy, rstd, dy, eps)

    def torch_fb(x, dy):
        yf, dxf = math_ref(x, dy)
        return yf.to(x.dtype), dxf.to(x.dtype)

    tc = compiled(torch_fb)
    impls = {
        "godel": {"fn": lambda: (k(), (y, dx))[1], "lib": "Pure-Godel PTX"},
        "fla_l2norm_fwd+bwd": {"fn": fla_fb, "lib": "fla 0.5.2 l2norm_fwd + l2norm_bwd (Triton)"},
        "torch_eager": {"fn": lambda: torch_fb(x, dy), "lib": "PyTorch eager"},
        "torch_compile": {"fn": lambda: tc(x, dy), "lib": "torch.compile (Inductor)"},
    }
    return {"bytes": 4 * N * D * 2, "flops": 8 * N * D, "impls": run_impls(ctx, impls, ref)}


# ---------------------------------------------------------------------------------------------
# GB77: causal_conv1d_update(x, conv_state, w, b, activation="silu")  (in-place state shift)
# ---------------------------------------------------------------------------------------------
@case("gb77")
def gb77(ctx: Ctx) -> Dict[str, Any]:
    from causal_conv1d import causal_conv1d_update
    from causal_conv1d.causal_conv1d_interface import causal_conv1d_update_ref

    B, D, W = 512, 4096, 4
    g = seeded(77)
    x = randn((B, D), gen=g)
    state0 = randn((B, D, W - 1), gen=g)
    w = randn((D, W), gen=g, scale=0.5)
    b = randn((D,), gen=g, scale=0.5)
    sf = state0.float()
    ref_out = F.silu(b.float() + sf[..., 0] * w.float()[:, 0] + sf[..., 1] * w.float()[:, 1] + sf[..., 2] * w.float()[:, 2] + x.float() * w.float()[:, 3])
    ref_state = torch.cat([sf[..., 1:], x.float().unsqueeze(-1)], dim=-1)
    st = state0.clone()
    out = torch.empty_like(x)
    k = ctx.kernel("gb77", "gb77_causal_conv1d_decode_update", (B * D // 8 // 256,), 256, [x, st, w, b, out])
    reset = lambda: st.copy_(state0)  # noqa: E731
    tc = compiled(lambda x, s, w, b: causal_conv1d_update_ref(x, s, w, b, activation="silu"))
    impls = {
        "godel": {"pre": reset, "fn": lambda: (k(), (out, st))[1], "lib": "Pure-Godel PTX"},
        "causal_conv1d_update": {"pre": reset, "fn": lambda: (causal_conv1d_update(x, st, w, b, activation="silu"), st), "lib": "causal_conv1d 1.6.2 (Tri Dao CUDA)"},
        "torch_eager": {"pre": reset, "fn": lambda: (causal_conv1d_update_ref(x, st, w, b, activation="silu"), st), "lib": "PyTorch eager (causal_conv1d_update_ref)"},
        "torch_compile": {"pre": reset, "fn": lambda: (tc(x, st, w, b), st), "lib": "torch.compile (Inductor)"},
    }
    return {"bytes": B * D * 2 * 2 + 2 * B * D * (W - 1) * 2 + D * (W + 1) * 2, "flops": B * D * 12, "impls": run_impls(ctx, impls, (ref_out, ref_state))}


# ---------------------------------------------------------------------------------------------
# GB82: gated RMSNorm  y = rmsnorm(x) * w * silu(z)
# ---------------------------------------------------------------------------------------------
@case("gb82")
def gb82(ctx: Ctx) -> Dict[str, Any]:
    from fla.modules import FusedRMSNormGated
    from mamba_ssm.ops.triton.layernorm_gated import rms_norm_ref, rmsnorm_fn

    N, D = 32768, 4096
    eps = 1e-5
    g = seeded(82)
    x = randn((N, D), gen=g)
    z = randn((N, D), gen=g)
    w = rand((D,), gen=g, lo=0.5, hi=1.5)
    xf = x.float()
    ref = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float() * F.silu(z.float())
    y = torch.empty_like(x)
    k = ctx.kernel("gb82", "gb82_mamba2_layernorm_gated_rmsnorm", (N,), 256, [x, z, w, y, eps])
    fm = FusedRMSNormGated(D, eps=eps, activation="swish").to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        fm.weight.copy_(w)
    tref = lambda x, z, w: rms_norm_ref(x, w, None, z=z, eps=eps, group_size=None, norm_before_gate=True)  # noqa: E731
    tc = compiled(tref)
    impls = {
        "godel": {"fn": lambda: (k(), y)[1], "lib": "Pure-Godel PTX"},
        "mamba_rmsnorm_fn": {"fn": lambda: rmsnorm_fn(x, w, None, z=z, eps=eps, group_size=None, norm_before_gate=True), "lib": "mamba_ssm 2.3.2 layernorm_gated.rmsnorm_fn (Triton)"},
        "fla_FusedRMSNormGated": {"fn": lambda: fm(x, z), "lib": "fla 0.5.2 FusedRMSNormGated (Triton)"},
        "torch_eager": {"fn": lambda: tref(x, z, w), "lib": "PyTorch eager (rms_norm_ref)"},
        "torch_compile": {"fn": lambda: tc(x, z, w), "lib": "torch.compile (Inductor)"},
    }
    return {"bytes": 3 * N * D * 2 + D * 2, "flops": 10 * N * D, "impls": run_impls(ctx, impls, ref)}


# ---------------------------------------------------------------------------------------------
# GB81: Mamba-2 SSD _state_passing_fwd
# ---------------------------------------------------------------------------------------------
@case("gb81")
def gb81(ctx: Ctx) -> Dict[str, Any]:
    from mamba_ssm.ops.triton.ssd_state_passing import _state_passing_fwd, state_passing_ref

    B, C, H, Dm = 8, 128, 64, 4096
    g = seeded(81)
    states = randn((B, C, H, Dm), dtype=torch.float32, gen=g, scale=0.1)
    dA = -rand((B, H, C), dtype=torch.float32, gen=g, lo=0.0, hi=1.0)
    s = torch.zeros((B, H, Dm), device="cuda", dtype=torch.float64)
    ref_out = torch.empty((B, C, H, Dm), device="cuda", dtype=torch.float32)
    for c in range(C):
        ref_out[:, c] = s.float()
        s = torch.exp(dA[:, :, c].double())[..., None] * s + states[:, c].double()
    ref = (ref_out, s.float())
    out = torch.empty_like(states)
    fin = torch.empty((B, H, Dm), device="cuda", dtype=torch.float32)
    k = ctx.kernel("gb81", "gb81_mamba2_ssd_state_passing", (B * H,), 256, [states, dA, out, fin])
    tc = compiled(lambda s, a: state_passing_ref(s, a))
    impls = {
        "godel": {"fn": lambda: (k(), (out, fin))[1], "lib": "Pure-Godel PTX"},
        "mamba_state_passing_fwd": {"fn": lambda: _state_passing_fwd(states, dA), "lib": "mamba_ssm 2.3.2 _state_passing_fwd (Triton)"},
        "torch_eager": {"fn": lambda: state_passing_ref(states, dA), "lib": "PyTorch eager (state_passing_ref, einsum)"},
        "torch_compile": {"fn": lambda: tc(states, dA), "lib": "torch.compile (Inductor)"},
    }
    return {"bytes": 2 * B * C * H * Dm * 4 + B * H * Dm * 4 + B * H * C * 4, "flops": 2 * B * C * H * Dm, "impls": run_impls(ctx, impls, ref)}


# ---------------------------------------------------------------------------------------------
# GB79: Mamba-2 selective_state_update (decode, TIE_HDIM layout, in-place FP32 state)
# ---------------------------------------------------------------------------------------------
@case("gb79")
def gb79(ctx: Ctx) -> Dict[str, Any]:
    from mamba_ssm.ops.triton.selective_state_update import selective_state_update, selective_state_update_ref

    Bz, H, P, N = 256, 64, 64, 128
    g = seeded(79)
    state0 = randn((Bz, H, P, N), dtype=torch.float32, gen=g, scale=0.5)
    x = randn((Bz, H, P), gen=g)
    dt = randn((Bz, H), gen=g, scale=0.5)
    dtb = torch.log(torch.expm1(rand((H,), dtype=torch.float32, gen=g, lo=0.001, hi=0.1)))
    A = -torch.exp(rand((H,), dtype=torch.float32, gen=g, lo=0.0, hi=math.log(16.0)))
    Bm = randn((Bz, 1, N), gen=g)
    Cm = randn((Bz, 1, N), gen=g)
    Dv = rand((H,), dtype=torch.float32, gen=g, lo=0.5, hi=1.5)
    z = randn((Bz, H, P), gen=g)
    dtp = F.softplus(dt.float() + dtb[None, :])
    dA = torch.exp(A[None, :] * dtp)
    st_ref = state0 * dA[:, :, None, None] + (Bm.float()[:, :, None, :] * dtp[:, :, None, None]) * x.float()[..., None]
    out_ref = ((st_ref * Cm.float()[:, :, None, :]).sum(-1) + Dv[None, :, None] * x.float()) * F.silu(z.float())
    st = state0.clone()
    out = torch.empty_like(x)
    dt_e = dt.unsqueeze(-1).expand(Bz, H, P)
    A_e = A[:, None, None].expand(H, P, N)
    D_e = Dv[:, None].expand(H, P)
    dtb_e = dtb[:, None].expand(H, P)
    k = ctx.kernel("gb79", "gb79_mamba2_selective_state_update", (Bz * H,), 256, [st, x, dt, A, Bm, Cm, Dv, z, dtb, out])
    reset = lambda: st.copy_(state0)  # noqa: E731
    tref = lambda s: selective_state_update_ref(s, x, dt_e, A_e, Bm, Cm, D=D_e, z=z, dt_bias=dtb_e, dt_softplus=True)  # noqa: E731
    tc = compiled(tref)
    impls = {
        "godel": {"pre": reset, "fn": lambda: (k(), (out, st))[1], "lib": "Pure-Godel PTX"},
        "mamba_selective_state_update": {"pre": reset, "fn": lambda: (selective_state_update(st, x, dt_e, A_e, Bm, Cm, D=D_e, z=z, dt_bias=dtb_e, dt_softplus=True), st), "lib": "mamba_ssm 2.3.2 selective_state_update (Triton)"},
        "torch_eager": {"pre": reset, "fn": lambda: (tref(st), st), "lib": "PyTorch eager (selective_state_update_ref)"},
        "torch_compile": {"pre": reset, "fn": lambda: (tc(st), st), "lib": "torch.compile (Inductor)"},
    }
    return {"bytes": 2 * Bz * H * P * N * 4 + 3 * Bz * H * P * 2 + 2 * Bz * N * 2, "flops": 5 * Bz * H * P * N, "impls": run_impls(ctx, impls, (out_ref, st_ref))}


# ---------------------------------------------------------------------------------------------
# GB78: Mamba-1 selective_scan_fn (delta_softplus, z gate, variable B/C)
# ---------------------------------------------------------------------------------------------
@case("gb78")
def gb78(ctx: Ctx) -> Dict[str, Any]:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

    Bz, D, L, N = 8, 2048, 2048, 16
    g = seeded(78)
    u = randn((Bz, D, L), gen=g)
    delta = randn((Bz, D, L), gen=g, scale=0.5)
    A = -(torch.arange(1, N + 1, device="cuda", dtype=torch.float32)[None, :].repeat(D, 1) * rand((D, N), dtype=torch.float32, gen=g, lo=0.8, hi=1.2))
    Bm = randn((Bz, N, L), gen=g)
    Cm = randn((Bz, N, L), gen=g)
    Dv = rand((D,), dtype=torch.float32, gen=g, lo=0.5, hi=1.5)
    z = randn((Bz, D, L), gen=g)
    bias = torch.log(torch.expm1(rand((D,), dtype=torch.float32, gen=g, lo=0.001, hi=0.1)))
    dt = F.softplus(delta.float() + bias[None, :, None])
    uf, Bf, Cf = u.float(), Bm.float(), Cm.float()
    h = torch.zeros((Bz, D, N), device="cuda", dtype=torch.float32)
    ys = torch.empty((Bz, D, L), device="cuda", dtype=torch.float32)
    for t in range(L):
        h = torch.exp(dt[:, :, t, None] * A[None]) * h + (dt[:, :, t] * uf[:, :, t])[..., None] * Bf[:, None, :, t]
        ys[:, :, t] = (h * Cf[:, None, :, t]).sum(-1)
    ref = (ys + Dv[None, :, None] * uf) * F.silu(z.float())
    del h, ys, dt
    out = torch.empty_like(u)
    k = ctx.kernel("gb78", "gb78_mamba1_selective_scan_fwd", (Bz * D // 32,), 32, [u, delta, A, Bm, Cm, Dv, z, bias, out])
    impls = {
        "godel": {"fn": lambda: (k(), out)[1], "lib": "Pure-Godel PTX"},
        "mamba_selective_scan_fn": {"fn": lambda: selective_scan_fn(u, delta, A, Bm, Cm, Dv, z=z, delta_bias=bias, delta_softplus=True), "lib": "mamba_ssm 2.3.2 selective_scan_fn (CUDA selective_scan_cuda)"},
        "torch_eager": {"fn": lambda: selective_scan_ref(u, delta, A, Bm, Cm, Dv, z=z, delta_bias=bias, delta_softplus=True), "lib": "PyTorch eager (selective_scan_ref, L-step loop)"},
    }
    return {"bytes": 4 * Bz * D * L * 2 + 2 * Bz * N * L * 2, "flops": Bz * D * L * N * 6, "sfu_ops": Bz * D * L * (N + 4), "impls": run_impls(ctx, impls, ref), "notes": "torch.compile omitted: selective_scan_ref is a 2048-step Python loop (graph unrolls)"}


# ---------------------------------------------------------------------------------------------
# GB83: fla fused_recurrent_gated_delta_rule (GDN)
# ---------------------------------------------------------------------------------------------
@case("gb83")
def gb83(ctx: Ctx) -> Dict[str, Any]:
    from fla.ops.gated_delta_rule import fused_recurrent_gated_delta_rule
    from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule

    Bz, T, H, K, V = 8, 2048, 32, 128, 128
    scale = K ** -0.5
    g0 = seeded(83)
    q = F.normalize(torch.randn((Bz, T, H, K), device="cuda", generator=g0), dim=-1).to(torch.bfloat16)
    k = F.normalize(torch.randn((Bz, T, H, K), device="cuda", generator=g0), dim=-1).to(torch.bfloat16)
    v = randn((Bz, T, H, V), gen=g0)
    g = F.logsigmoid(torch.randn((Bz, T, H), device="cuda", generator=g0) + 2.0)
    beta = torch.sigmoid(torch.randn((Bz, T, H), device="cuda", generator=g0))
    ref = naive_recurrent_gated_delta_rule(q, k, v, beta, g, scale=scale)[0].float()
    o = torch.empty_like(v)
    kern = ctx.kernel("gb83", "gb83_fla_fused_recurrent_gdn", (Bz * H * 4,), 32, [q, k, v, g, beta, o, scale])
    impls = {
        "godel": {"fn": lambda: (kern(), o)[1], "lib": "Pure-Godel PTX"},
        "fla_fused_recurrent_gdn": {"fn": lambda: fused_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, scale=scale)[0], "lib": "fla 0.5.2 fused_recurrent_gated_delta_rule (Triton)"},
        "torch_eager": {"fn": lambda: naive_recurrent_gated_delta_rule(q, k, v, beta, g, scale=scale)[0], "lib": "PyTorch eager (fla naive_recurrent_gated_delta_rule)"},
    }
    return {"bytes": 4 * Bz * T * H * K * 2 + 2 * Bz * T * H * 4, "flops": Bz * T * H * K * V * 6, "impls": run_impls(ctx, impls, ref), "notes": "torch.compile omitted: reference is a 2048-step Python loop"}


# ---------------------------------------------------------------------------------------------
# GB87: fla fused_recurrent_rwkv6
# ---------------------------------------------------------------------------------------------
@case("gb87")
def gb87(ctx: Ctx) -> Dict[str, Any]:
    from fla.ops.rwkv6 import fused_recurrent_rwkv6
    from fla.ops.rwkv6.recurrent_naive import naive_recurrent_rwkv6

    Bz, T, H, K, V = 8, 2048, 32, 64, 64
    scale = 1.0
    g0 = seeded(87)
    r = randn((Bz, T, H, K), gen=g0, scale=0.5)
    k = randn((Bz, T, H, K), gen=g0, scale=0.5)
    v = randn((Bz, T, H, V), gen=g0)
    w = (-torch.exp(torch.randn((Bz, T, H, K), device="cuda", generator=g0) * 0.5 - 1.0)).to(torch.bfloat16)
    u = randn((H, K), gen=g0, scale=0.5)
    rf, kf, vf, wf, uf = (x.float().transpose(1, 2) for x in (r, k, v, w, u.unsqueeze(0).unsqueeze(0)))
    uf = u.float()
    hs = torch.zeros((Bz, H, K, V), device="cuda", dtype=torch.float32)
    ref = torch.empty((Bz, H, T, V), device="cuda", dtype=torch.float32)
    for t in range(T):
        kv = kf[:, :, t, :, None] * vf[:, :, t, None, :]
        ref[:, :, t] = ((hs + uf[None, :, :, None] * kv) * (rf[:, :, t, :, None] * scale)).sum(-2)
        hs = hs * wf[:, :, t, :, None].exp() + kv
    ref = ref.transpose(1, 2).contiguous()
    del hs, rf, kf, vf, wf
    o = torch.empty_like(v)
    kern = ctx.kernel("gb87", "gb87_fla_rwkv6_recurrent_fwd", (Bz * H * 2,), 32, [r, k, v, w, u, o, scale])
    tr = lambda x: x.transpose(1, 2)  # noqa: E731
    impls = {
        "godel": {"fn": lambda: (kern(), o)[1], "lib": "Pure-Godel PTX"},
        "fla_fused_recurrent_rwkv6": {"fn": lambda: fused_recurrent_rwkv6(r, k, v, w, u, scale=scale)[0], "lib": "fla 0.5.2 fused_recurrent_rwkv6 (Triton)"},
        "torch_eager": {"fn": lambda: tr(naive_recurrent_rwkv6(tr(r), tr(k), tr(v), tr(w), u, scale=scale)[0]), "lib": "PyTorch eager (fla naive_recurrent_rwkv6)"},
    }
    return {"bytes": 5 * Bz * T * H * K * 2, "flops": Bz * T * H * K * V * 5, "impls": run_impls(ctx, impls, ref), "notes": "torch.compile omitted: reference is a 2048-step Python loop"}


# ---------------------------------------------------------------------------------------------
# GB80: Mamba-2 SSD _chunk_state_fwd (Tensor Core)
# ---------------------------------------------------------------------------------------------
@case("gb80")
def gb80(ctx: Ctx) -> Dict[str, Any]:
    from mamba_ssm.ops.triton.ssd_chunk_state import _chunk_state_fwd, chunk_state_ref

    Bz, C, CS, H, P, N = 8, 64, 256, 64, 64, 64
    L = C * CS
    g = seeded(80)
    x = randn((Bz, L, H, P), gen=g)
    Bm = randn((Bz, L, 1, N), gen=g)
    dt = rand((Bz, H, C, CS), dtype=torch.float32, gen=g, lo=0.001, hi=0.1)
    A = -torch.exp(rand((H,), dtype=torch.float32, gen=g, lo=0.0, hi=math.log(16.0)))
    dA_cs = torch.cumsum(dt * A[None, :, None, None], dim=-1)
    scale = torch.exp(torch.clamp(dA_cs[..., -1:] - dA_cs, max=0.0)) * dt  # [b,h,c,l]
    Bs = (Bm.view(Bz, C, CS, N).float()[:, None] * scale.permute(0, 1, 2, 3)[..., None]).to(torch.bfloat16).float()  # [b,h,c,l,n]
    xr = x.view(Bz, C, CS, H, P).permute(0, 1, 3, 4, 2).float()  # [b,c,h,p,l]
    ref = torch.matmul(xr, Bs.permute(0, 2, 1, 3, 4))  # [b,c,h,p,n]
    del Bs, xr, scale
    st = torch.empty((Bz, C, H, P, N), device="cuda", dtype=torch.float32)
    k = ctx.kernel("gb80", "gb80_mamba2_ssd_chunk_state", (Bz * C * H,), 128, [x, Bm, dt, dA_cs, st])
    tc = compiled(chunk_state_ref)
    impls = {
        "godel": {"fn": lambda: (k(), st)[1], "lib": "Pure-Godel PTX (mma.sync BF16)"},
        "mamba_chunk_state_fwd": {"fn": lambda: _chunk_state_fwd(Bm, x, dt, dA_cs), "lib": "mamba_ssm 2.3.2 _chunk_state_fwd (Triton tl.dot)"},
        "torch_eager": {"fn": lambda: chunk_state_ref(Bm, x, dt, dA_cs), "lib": "PyTorch eager (chunk_state_ref, BF16 einsum)"},
        "torch_compile": {"fn": lambda: tc(Bm, x, dt, dA_cs), "lib": "torch.compile (Inductor)"},
    }
    return {"bytes": Bz * L * H * P * 2 + Bz * L * N * 2 + 2 * Bz * H * L * 4 + Bz * C * H * P * N * 4, "flops": 2 * Bz * L * H * P * N, "impls": run_impls(ctx, impls, ref)}


# ---------------------------------------------------------------------------------------------
# GB85 / GB86: fla chunk_simple_gla / chunk_retention (Tensor Core, fused single kernel)
# ---------------------------------------------------------------------------------------------
def _sgla_inputs(seed: int):
    Bz, T, H, K, V = 4, 8192, 32, 128, 128
    g0 = seeded(seed)
    q = randn((Bz, T, H, K), gen=g0)
    k = randn((Bz, T, H, K), gen=g0)
    v = randn((Bz, T, H, V), gen=g0)
    return Bz, T, H, K, V, g0, q, k, v


@case("gb85")
def gb85(ctx: Ctx) -> Dict[str, Any]:
    from fla.ops.simple_gla import chunk_simple_gla
    from fla.ops.simple_gla.naive import naive_chunk_simple_gla

    Bz, T, H, K, V, g0, q, k, v = _sgla_inputs(85)
    g = F.logsigmoid(torch.randn((Bz, T, H), device="cuda", generator=g0) + 3.0)
    scale = K ** -0.5
    ref = naive_chunk_simple_gla(q, k, v, g, scale=scale)[0]
    o = torch.empty_like(v)
    kern = ctx.kernel("gb85", "gb85_fla_chunk_simple_gla_fwd", (Bz * H * 2,), 128, [q, k, v, g, o, scale])
    impls = {
        "godel": {"fn": lambda: (kern(), o)[1], "lib": "Pure-Godel PTX (fused, mma.sync BF16)"},
        "fla_chunk_simple_gla": {"fn": lambda: chunk_simple_gla(q, k, v, g=g, scale=scale)[0], "lib": "fla 0.5.2 chunk_simple_gla (Triton, 3 kernels)"},
        "torch_eager": {"fn": lambda: naive_chunk_simple_gla(q, k, v, g, scale=scale)[0], "lib": "PyTorch eager (fla naive_chunk_simple_gla, FP32)"},
    }
    flops = Bz * H * T * (4 * K * V + 64 * (K + V))
    return {"bytes": 4 * Bz * T * H * K * 2 + Bz * T * H * 4, "flops": flops, "impls": run_impls(ctx, impls, ref), "notes": "torch.compile omitted: chunked reference is a 128-iteration Python loop"}


@case("gb86")
def gb86(ctx: Ctx) -> Dict[str, Any]:
    from fla.ops.retention import chunk_retention
    from fla.ops.simple_gla.naive import naive_chunk_simple_gla

    Bz, T, H, K, V, g0, q, k, v = _sgla_inputs(86)
    scale = K ** -0.5
    g_gamma = (1 - q.new_tensor(2.0, dtype=torch.float).pow(-5.0 - q.new_tensor(range(H), dtype=torch.float))).log()
    g_full = g_gamma[None, None, :].expand(Bz, T, H).contiguous()
    ref = naive_chunk_simple_gla(q, k, v, g_full, scale=scale)[0]
    o = torch.empty_like(v)
    kern = ctx.kernel("gb86", "gb86_fla_chunk_retention_fwd", (Bz * H * 2,), 128, [q, k, v, g_gamma, o, scale])
    impls = {
        "godel": {"fn": lambda: (kern(), o)[1], "lib": "Pure-Godel PTX (fused, mma.sync BF16)"},
        "fla_chunk_retention": {"fn": lambda: chunk_retention(q, k, v, scale=scale)[0], "lib": "fla 0.5.2 chunk_retention (Triton)"},
        "torch_eager": {"fn": lambda: naive_chunk_simple_gla(q, k, v, g_full, scale=scale)[0], "lib": "PyTorch eager (chunked FP32, fixed gamma)"},
    }
    flops = Bz * H * T * (4 * K * V + 64 * (K + V))
    return {"bytes": 4 * Bz * T * H * K * 2, "flops": flops, "impls": run_impls(ctx, impls, ref), "notes": "torch.compile omitted: chunked reference is a 128-iteration Python loop"}


# ---------------------------------------------------------------------------------------------
# GB90: fla fused_chunk_based (2nd-order Taylor linear attention, use_norm=True)
# ---------------------------------------------------------------------------------------------
@case("gb90")
def gb90(ctx: Ctx) -> Dict[str, Any]:
    from fla.ops.based import fused_chunk_based
    from fla.ops.based.naive import naive_parallel_based

    Bz, T, H, D, V = 8, 4096, 16, 16, 64
    scale = D ** -0.5
    g0 = seeded(90)
    q = randn((Bz, T, H, D), gen=g0)
    k = randn((Bz, T, H, D), gen=g0)
    v = randn((Bz, T, H, V), gen=g0)
    tr = lambda x: x.transpose(1, 2)  # noqa: E731
    ref = torch.cat([tr(naive_parallel_based(tr(q[i : i + 1]).float(), tr(k[i : i + 1]).float(), tr(v[i : i + 1]).float(), scale=scale)) for i in range(Bz)])
    o = torch.empty_like(v)
    kern = ctx.kernel("gb90", "gb90_fla_based_taylor_linear_attn", (Bz * H,), 160, [q, k, v, o, scale])
    impls = {
        "godel": {"fn": lambda: (kern(), o)[1], "lib": "Pure-Godel PTX (fused chunked, mma.sync BF16)"},
        "fla_fused_chunk_based": {"fn": lambda: fused_chunk_based(q, k, v, scale=scale), "lib": "fla 0.5.2 fused_chunk_based (Triton)"},
        "torch_eager": {"fn": lambda: tr(naive_parallel_based(tr(q), tr(k), tr(v), scale=scale)), "lib": "PyTorch eager (fla naive_parallel_based, quadratic)"},
    }
    F2 = 1 + D + D * D
    flops = Bz * H * T * (2 * 2 * F2 * (V + 1) + 64 * 2 * (D + V + 1))
    return {"bytes": Bz * T * H * (2 * D + 2 * V) * 2, "flops": flops, "impls": run_impls(ctx, impls, ref)}


# ---------------------------------------------------------------------------------------------
# GB84: fla chunk_gla (per-channel gates, Tensor Core, fused single kernel)
# ---------------------------------------------------------------------------------------------
def gla_chunk_ref(q, k, v, g, scale, C=64):
    """FP32 chunked reference of the exact GLA recurrence (natural-log gates, exact exp(G_i - G_j))."""
    q, k, v, g = (x.transpose(1, 2).float() for x in (q, k, v, g))  # [B,H,T,*]
    Bz, H, T, K = q.shape
    V = v.shape[-1]
    S = torch.zeros((Bz, H, K, V), device=q.device, dtype=torch.float32)
    o = torch.empty((Bz, H, T, V), device=q.device, dtype=torch.float32)
    mask = torch.ones((C, C), device=q.device, dtype=torch.bool).tril()
    for c0 in range(0, T, C):
        qc, kc, vc, gc = q[:, :, c0:c0 + C], k[:, :, c0:c0 + C], v[:, :, c0:c0 + C], g[:, :, c0:c0 + C]
        G = gc.cumsum(2)
        diff = G[:, :, :, None, :] - G[:, :, None, :, :]
        diff = diff.masked_fill(~mask[None, None, :, :, None], float("-inf"))
        Am = (qc[:, :, :, None, :] * kc[:, :, None, :, :] * diff.exp()).sum(-1)
        o[:, :, c0:c0 + C] = scale * ((qc * G.exp()) @ S + Am @ vc)
        GL = G[:, :, -1]
        S = GL.exp()[..., None] * S + (kc * (GL[:, :, None, :] - G).exp()).transpose(-1, -2) @ vc
    return o.transpose(1, 2)


@case("gb84")
def gb84(ctx: Ctx) -> Dict[str, Any]:
    from fla.ops.gla import chunk_gla

    Bz, T, H, K, V = 4, 4096, 16, 128, 128
    scale = K ** -0.5
    g0 = seeded(84)
    q = randn((Bz, T, H, K), gen=g0)
    k = randn((Bz, T, H, K), gen=g0)
    v = randn((Bz, T, H, V), gen=g0)
    g = F.logsigmoid(torch.randn((Bz, T, H, K), device="cuda", generator=g0)) / 16.0
    ref = gla_chunk_ref(q, k, v, g, scale)
    o = torch.empty_like(v)
    kern = ctx.kernel("gb84", "gb84_fla_chunk_gla_fwd", (Bz * H * 2,), 128, [q, k, v, g, o, scale])
    impls = {
        "godel": {"fn": lambda: (kern(), o)[1], "lib": "Pure-Godel PTX (fused, mma.sync BF16)"},
        "fla_chunk_gla": {"fn": lambda: chunk_gla(q, k, v, g, scale=scale)[0], "lib": "fla 0.5.2 chunk_gla (Triton)"},
        "torch_eager": {"fn": lambda: gla_chunk_ref(q, k, v, g, scale), "lib": "PyTorch eager (chunked FP32 reference)"},
    }
    flops = Bz * H * T * (4 * K * V + 64 * (K + V))
    return {"bytes": 4 * Bz * T * H * K * 2 + Bz * T * H * K * 4, "flops": flops, "impls": run_impls(ctx, impls, ref), "notes": "GLA gates: logsigmoid(x) / 16 (fla GLA layer gate_logit_normalizer = 16); torch.compile omitted (64-iteration Python loop)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    args = ap.parse_args()
    meta = json.load(open(args.meta))
    drv = CudaDriver()
    ctx = Ctx(drv, meta, args.iters, args.warmup)
    only = [s for s in args.only.split(",") if s]
    results: Dict[str, Any] = {
        "env": {
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        }
    }
    for pkg in ("causal_conv1d", "mamba_ssm", "fla", "triton"):
        try:
            mod = __import__(pkg)
            results["env"][pkg] = getattr(mod, "__version__", "?")
        except Exception as e:  # noqa: BLE001
            results["env"][pkg] = f"unavailable: {e}"
    for cid, f in CASES.items():
        if only and cid not in only:
            continue
        if cid not in meta:
            print(f"skip {cid}: no cubin in meta", flush=True)
            continue
        print(f"=== {cid}", flush=True)
        try:
            results[cid] = f(ctx)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            results[cid] = {"error": f"{type(e).__name__}: {e}"}
        torch.cuda.empty_cache()
        json.dump(results, open(args.out, "w"), indent=1)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
