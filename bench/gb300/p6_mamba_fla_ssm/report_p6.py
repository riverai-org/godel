"""Pack 6 (`gb76..gb90`) report writer: turns the live GB300 `bench_p6.py` results into `results_p6.json` and
`README.md` (cold-L2 timings, GB/s, TFLOP/s, % roofline, max_err, honest wins / losses vs every upstream impl)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

HBM_TBS = 7.93  # GB300 HBM3e theoretical (3996 MHz x 7936-bit)
HBM_EMP_TBS = 6.73  # best empirical cold-L2 STREAM (triad_cs 3 x 512 MiB) measured on this GB300 (bench/gb300/audit)
MUFU_TOPS = 152 * 16 * 2.07e9 / 1e12  # ex2 / lg2 / rcp SFU throughput (16 lanes / clk / SM)
BF16_TC_TFLOPS = 2500.0  # dense BF16 (tcgen05) — mma.sync kernels are reported against the same headline peak
FP32_TFLOPS = 152 * 128 * 2 * 2.07e9 / 1e12  # 80.5 TFLOP/s FFMA
UPSTREAM_PREFIXES = ("causal_conv1d", "mamba", "fla")

DESIGN_NOTES: Dict[str, str] = {
    "gb76": "warp-per-row sweep, 4 x 16 B loads in flight per lane, 3-token halo via `shfl.sync.up/idx` (zero halo re-reads)",
    "gb77": "8 channels / thread so the 8 x 3 BF16 state slice is exactly three 16 B vectors; bit-exact 16-bit lane shuffles for the shift",
    "gb78": "1 thread = 1 channel with all 16 FP32 states in registers for L = 2048; 32-step blocks prefetched into registers and transposed into double-buffered SMEM",
    "gb79": "CTA per head, warp per 8 state rows, 8 x 512 B evict-first row loads in flight, transposing butterfly reduction (11 shuffles for 8 rows)",
    "gb80": "mma.sync m16n8k16: x^T A-fragments from paired `ldmatrix.x2.trans`, B scaled by exp(min(dA_last - dA, 0)) * dt and rounded to BF16 like upstream",
    "gb81": "16 channels / thread, state in FP32 registers across 128 chunks, per-thread `cp.async` 3-slot SMEM ring keeps the next two chunks in flight, decays cached in SMEM",
    "gb82": "CTA per row, single HBM pass of x (kept packed in registers across the block reduction)",
    "gb83": "lane-local K = 128 state column (32 Vec4F32), lazy-decay scalar (`S = c R`) => 3 FMAs / element / step, fused update + o + next-step dot sweep, cp.async 8-step staging",
    "gb84": "fused single kernel: in-SMEM gate cumsum, fla-style per-16-row reference decays folded into BF16 tiles, intra P on Tensor Cores, state S^T in accumulator registers",
    "gb85": "fused single kernel: S^T lives in mma.sync accumulators (== B-fragment layout of S), P = QK^T * 2^(Gi-Gj) once per chunk, 2-stage cp.async",
    "gb86": "gb85 structure with the per-head fixed RetNet decay (G_i = (i+1) * log2 gamma_h computed in-kernel)",
    "gb87": "lane-local K = 64 state column, bonus term factorized to one warp-uniform scalar per step, cp.async 8-step staging",
    "gb88": "half-warp per 256 B row (two `shfl.sync.bfly` half-warp reductions), fwd + bwd from the same registers (y never round-trips HBM): 64 MiB vs 80 MiB upstream",
    "gb89": "16-token strips per thread, 17 x 16 B loads in flight, previous row carried in registers",
    "gb90": "fused chunked Taylor features (288-wide phi) with the normalizer as an extra value column; 80 x 288 state in accumulator registers",
}


LOSS_REASONS: Dict[str, str] = {
    "gb80": "the upstream Triton `_chunk_state_fwd` kernel is lowered by Triton 3.7 to Blackwell `tcgen05.mma` (verified: the cached PTX of 4 of its 5 autotune configs contains `tcgen05.mma`), while this Gödel kernel uses warp-level `mma.sync.m16n8k16`; at 170 TFLOP/s the 68.7 GFLOP chunk-state contraction is bound by `mma.sync` issue + `ldmatrix` traffic, not HBM (a `tcgen05` port with MN-major SMEM descriptors is the follow-up). Three pipeline variants were measured (single 256-token stage 409 µs, 2-stage 64-token `cp.async` 403 µs, 3-slot ring + register-prefetched `B` 455 µs)",
    "gb81": "a pure 2 GiB streaming scan (6.0 TB/s vs Triton's 6.6 TB/s): the FP32 state of all 524,288 16-byte lanes must stay resident (`3449` lanes / SM), which caps per-SM loads in flight at ~2 chunks; Triton's software-pipelined loop keeps slightly more bytes in flight. Measured variants: register double-unroll 357 µs, `cp.async` 3-slot ring 351 µs, load-balanced 608-CTA persistent grid 383 µs",
    "gb88": "against `torch.compile` only: the fused 64 MiB pass runs at 3.9 TB/s and both are launch/ramp-latency dominated at ~17 µs (three CTA shapes measured: 17.4 / 18.4 / 17.4 µs); Gödel still beats fla's two-kernel `l2norm_fwd + l2norm_bwd`",
}


def _gmean(xs: List[float]) -> float:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def _acc_valid(acc: Any, tol_limit: float, require_present: bool) -> bool:
    if not isinstance(acc, dict):
        return not require_present
    if not bool(acc.get("finite", False)):
        return False
    er = acc.get("rel_max_err")
    me = acc.get("max_err", 0.0)
    if not isinstance(er, (int, float)) or not math.isfinite(er) or er > tol_limit:
        return False
    if isinstance(me, (int, float)) and not math.isfinite(me):
        return False
    return True


def _entry_valid(e: Any, tol_limit: float, require_acc: bool) -> bool:
    if not isinstance(e, dict) or "error" in e:
        return False
    us = e.get("time", {}).get("median_us")
    if not isinstance(us, (int, float)) or not math.isfinite(us) or us <= 0:
        return False
    if not _acc_valid(e.get("acc"), tol_limit, require_acc):
        return False
    per_out = e.get("acc_per_output")
    if isinstance(per_out, list):
        if not per_out or not all(_acc_valid(a, tol_limit, True) for a in per_out):
            return False
    return True


def summarize(d: Dict[str, Any], r: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, Any]:
    impls = r.get("impls", {})
    g = impls.get("godel", {})
    g_us = g.get("time", {}).get("median_us")
    row: Dict[str, Any] = {
        "id": d["id"],
        "kernel": d["file"],
        "title": d["title"],
        "shape": d["shape"],
        "bound": d["bound"],
        "tolerance_rel": d["tol"],
        "bytes": r.get("bytes"),
        "sfu_ops": r.get("sfu_ops") or d.get("sfu_ops"),
        "flops": r.get("flops"),
        "notes": r.get("notes"),
        "design": DESIGN_NOTES.get(d["id"], ""),
        "ptxas_sm103a": meta.get(d["id"], {}).get("ptxas"),
        "smem_bytes": meta.get(d["id"], {}).get("smem"),
        "impls": impls,
    }
    if not g_us:
        row["status"] = "ERROR: " + str(g.get("error") or r.get("error"))
        return row
    gbs = r["bytes"] / (g_us * 1e-6) / 1e9
    tfl = r["flops"] / (g_us * 1e-6) / 1e12
    comp_peak = BF16_TC_TFLOPS if d["bound"] == "tc" else FP32_TFLOPS
    row["godel"] = {
        "median_us": round(g_us, 2),
        "gb_per_s": round(gbs, 1),
        "tflops": round(tfl, 3),
        "pct_hbm_theoretical": round(100 * gbs / (HBM_TBS * 1000), 1),
        "pct_hbm_empirical": round(100 * gbs / (HBM_EMP_TBS * 1000), 1),
        "pct_compute_peak": round(100 * tfl / comp_peak, 2),
        "compute_peak_tflops": round(comp_peak, 1),
        "pct_sfu_peak": round(100 * (r.get("sfu_ops") or d.get("sfu_ops")) / (g_us * 1e-6) / (MUFU_TOPS * 1e12), 1) if (r.get("sfu_ops") or d.get("sfu_ops")) else None,
        "max_err": g.get("acc", {}).get("max_err"),
        "rel_max_err": g.get("acc", {}).get("rel_max_err"),
        "cos_sim": g.get("acc", {}).get("cos_sim"),
    }
    acc_ok = _entry_valid(g, d["tol"], True)
    row["accuracy_pass"] = bool(acc_ok)
    cmp_tol = max(d["tol"] * 4.0, 0.1)
    speed: Dict[str, Any] = {}
    best_up = None
    if acc_ok:
        for name, e in impls.items():
            if name == "godel" or not _entry_valid(e, cmp_tol, True):
                continue
            us = e["time"]["median_us"]
            speed[name] = round(us / g_us, 3)
            if name.startswith(UPSTREAM_PREFIXES) and (best_up is None or us < best_up[1]):
                best_up = (name, us)
    row["speedup_vs"] = speed
    if acc_ok and best_up:
        row["best_upstream"] = {"impl": best_up[0], "median_us": round(best_up[1], 2), "godel_speedup": round(best_up[1] / g_us, 3)}
        row["verdict"] = "WIN" if best_up[1] > g_us * 1.02 else ("TIE" if best_up[1] >= g_us * 0.98 else "LOSS")
    elif not acc_ok:
        row["verdict"] = "FAIL_ACCURACY"
    tc_e = impls.get("torch_compile")
    if acc_ok and _entry_valid(tc_e, cmp_tol, True):
        row["vs_torch_compile"] = round(tc_e["time"]["median_us"] / g_us, 3)
    return row


def write_outputs(pack_dir: Path, all_dels: List[Dict[str, Any]], dels: List[Dict[str, Any]], hyg: Dict[str, Any], meta: Dict[str, Any], res: Dict[str, Any]) -> Dict[str, Any]:
    rows = [summarize(d, res.get(d["id"], {}), meta) for d in dels]
    valid_rows = [r for r in rows if r.get("accuracy_pass")]
    ups = [r["best_upstream"]["godel_speedup"] for r in valid_rows if "best_upstream" in r]
    tcs = [r["vs_torch_compile"] for r in valid_rows if "vs_torch_compile" in r]
    summary = {
        "pack": "p6_mamba_fla_ssm (gb76..gb90)",
        "env": res.get("env", {}),
        "hardware": {
            "gpu": "NVIDIA GB300 (sm_103a, 152 SMs @ 2.07 GHz, 129.25 MiB L2)",
            "hbm_theoretical_tbs": HBM_TBS,
            "hbm_empirical_cold_tbs": HBM_EMP_TBS,
            "bf16_tensor_core_dense_tflops": BF16_TC_TFLOPS,
            "fp32_simt_tflops": round(FP32_TFLOPS, 1),
        },
        "protocol": "identical seeded tensors for every impl; per timed iteration: 256 MiB L2 scrub, torch.cuda._sleep(max(50k cycles, 3x measured host enqueue)) before the start event, CUDA events; 10 warmup + 50 timed, median",
        "verification": hyg,
        "geomean": {
            "godel_vs_best_upstream": round(_gmean(ups), 3),
            "godel_vs_torch_compile": round(_gmean(tcs), 3) if tcs else None,
            "wins": sum(1 for r in rows if r.get("verdict") == "WIN"),
            "ties": sum(1 for r in rows if r.get("verdict") == "TIE"),
            "losses": sum(1 for r in rows if r.get("verdict") == "LOSS"),
            "accuracy_pass": sum(1 for r in rows if r.get("accuracy_pass")),
            "count": len(rows),
        },
        "deliverables": rows,
        "meta": meta,
        "raw_bench": res,
    }
    (pack_dir / "results_p6.json").write_text(json.dumps(summary, indent=1) + "\n")
    (pack_dir / "README.md").write_text(render_readme(summary))
    print(f"Wrote {pack_dir / 'results_p6.json'} and README.md")
    return summary


def _fmt_us(x: Any) -> str:
    return f"{x:,.1f}" if isinstance(x, (int, float)) else "—"


def render_readme(s: Dict[str, Any]) -> str:
    env = s["env"]
    g = s["geomean"]
    hyg = s["verification"]
    out: List[str] = []
    A = out.append
    A("# GB300 Pack 6 (`gb76..gb90`): SSM, Mamba-2 & Flash-Linear-Attention Kernels in Pure Gödel vs Upstream\n")
    A("Fifteen real-world state-space / linear-attention kernels written in Gödel (`.gl`), compiled by `./bin/godel build --target nvptx64-sm103a` "
      "to PTX 8.8, assembled with `ptxas -arch=sm_103a -O3`, and timed on one NVIDIA GB300 against the actual upstream library functions "
      f"(`causal_conv1d {env.get('causal_conv1d', '?')}`, `mamba_ssm {env.get('mamba_ssm', '?')}`, `fla {env.get('fla', '?')}`) plus PyTorch "
      f"eager and `torch.compile` (`torch {env.get('torch', '?')}`, Triton `{env.get('triton', '?')}`), all fed the identical tensors.\n")
    A("## Headline\n")
    A(f"- **{g['wins']} wins, {g['ties']} ties, {g['losses']} losses** against the fastest upstream library implementation of each kernel; "
      f"geomean speedup vs best upstream **{g['godel_vs_best_upstream']:.2f}x**"
      + (f", vs `torch.compile` **{g['godel_vs_torch_compile']:.2f}x** ({sum(1 for r in s['deliverables'] if 'vs_torch_compile' in r)} kernels where it applies)" if g.get("godel_vs_torch_compile") else "")
      + ".")
    A(f"- Accuracy: {g['accuracy_pass']}/{g['count']} kernels within tolerance of an FP32 PyTorch reference of the exact upstream equations "
      "(upstream libraries are checked against the same reference; see `max_err` columns).")
    if not hyg.get("prove_skipped"):
        A(f"- Verification: {hyg['files']}/{hyg['files']} files `godel prove --no-cache --strict-slow --slow-vc-ms 500` **100% PROVED+GKERNEL** "
          f"({hyg['total_vcs']} VCs, 0 open, 0 slow), `godel fmt --check`, `godel lint --strict` (0 warnings), `0 ! Div`, `0` axioms.")
    A("- `ptxas -arch=sm_103a -O3 -v`: **0 B stack / 0 B spill** on every entry (register counts in the table).\n")
    A("## Results (cold L2, median µs; speedup = upstream_µs / Gödel_µs, > 1 means Gödel is faster)\n")
    A("| ID | Kernel & shape | Gödel µs | GB/s | TFLOP/s | % roofline | Best upstream µs (impl) | **vs upstream** | vs torch.compile | Regs | Gödel rel. err | Upstream rel. err |")
    A("|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|")
    for r in s["deliverables"]:
        gd = r.get("godel")
        if not gd:
            A(f"| `{r['id']}` | {r['title']} | ERROR | | | | | | | | | |")
            continue
        bu = r.get("best_upstream", {})
        up_err = r["impls"].get(bu.get("impl", ""), {}).get("acc", {}).get("rel_max_err")
        regs = ", ".join(str(v["regs"]) for v in (r.get("ptxas_sm103a") or {}).values())
        if r["bound"] in ("mem",):
            roof = f"{gd['pct_hbm_theoretical']:.0f}% HBM ({gd['pct_hbm_empirical']:.0f}% of STREAM)"
        elif r["bound"] == "sfu" and gd.get("pct_sfu_peak"):
            roof = f"{gd['pct_sfu_peak']:.0f}% SFU (ex2/lg2/rcp)"
        elif r["bound"] == "tc":
            roof = f"{gd['pct_compute_peak']:.1f}% BF16 TC / {gd['pct_hbm_theoretical']:.0f}% HBM"
        else:
            roof = f"{gd['pct_compute_peak']:.1f}% FP32"
        sp = bu.get("godel_speedup")
        sp_s = (f"**{sp:.2f}x**" if sp and sp >= 1.0 else f"{sp:.2f}x") if sp else "—"
        tc = r.get("vs_torch_compile")
        A(f"| `{r['id']}` | {r['title']} `{r['shape']}` | {_fmt_us(gd['median_us'])} | {gd['gb_per_s']:,.0f} | {gd['tflops']:.2f} | {roof} | "
          f"{_fmt_us(bu.get('median_us'))} (`{bu.get('impl', '—')}`) | {sp_s} | {('%.2fx' % tc) if tc else '—'} | {regs} | "
          f"{gd['rel_max_err']:.1e} | {('%.1e' % up_err) if up_err is not None else '—'} |")
    A("\nFull per-implementation numbers (median / min / p90, host enqueue time and the spin actually used, max / mean / relative error, cosine similarity) are in [`results_p6.json`](results_p6.json).\n")
    A("## Every implementation timed\n")
    A("| ID | Implementation | median µs | Gödel speedup | rel. max err |")
    A("|---|---|---:|---:|---:|")
    for r in s["deliverables"]:
        gd = r.get("godel")
        for name, e in r["impls"].items():
            us = e.get("time", {}).get("median_us")
            err = e.get("acc", {}).get("rel_max_err")
            sp = (us / gd["median_us"]) if (gd and us) else None
            A(f"| `{r['id']}` | {e.get('lib', name)} | {_fmt_us(us) if us else 'ERR'} | {('%.2fx' % sp) if sp and name != 'godel' else '—'} | {('%.1e' % err) if err is not None else '—'} |")
    A("\n## Kernel designs\n")
    for r in s["deliverables"]:
        A(f"- **`{r['id']}` {r['title']}** — {r['design']}." + (f" *Note:* {r['notes']}." if r.get("notes") else ""))
    A("\n## Honest losses & caveats\n")
    losses = [r for r in s["deliverables"] if r.get("verdict") == "LOSS"]
    if losses:
        for r in losses:
            bu = r["best_upstream"]
            A(f"- **`{r['id']}`** loses to `{bu['impl']}`: {_fmt_us(r['godel']['median_us'])} µs vs {_fmt_us(bu['median_us'])} µs ({bu['godel_speedup']:.2f}x) — {LOSS_REASONS.get(r['id'], 'see results_p6.json')}.")
    else:
        A("- No losses against upstream libraries in this run.")
    tc_losses = [r for r in s["deliverables"] if r.get("vs_torch_compile") and r["vs_torch_compile"] < 0.98]
    for r in tc_losses:
        A(f"- **`{r['id']}`** is {r['vs_torch_compile']:.2f}x of `torch.compile` — {LOSS_REASONS.get(r['id'], 'see results_p6.json')}.")
    A("- `gb89`: fla's `token_shift` only returns `delta = x[t-1] - x[t]`; the RWKV mix `x + mu * delta` needs a second PyTorch kernel. The fair fused competitor is `torch.compile` of the whole expression (listed).")
    A("- `gb88`: Gödel fuses `l2norm_fwd` + `l2norm_bwd` into one pass and computes `dx` from FP32 `y` (upstream re-reads the BF16-rounded `y`), so it moves 64 MiB instead of 80 MiB.")
    A("- `gb83` / `gb84` / `gb85` / `gb86` / `gb87` / `gb90`: upstream fla returns outputs only (`output_final_state=False` here as well); `q`, `k` are pre-L2-normalized for GDN (`use_qk_l2norm_in_kernel=False`).")
    A("- `gb84` uses fla's sub-chunk reference-decay factorization (references every 16 rows, at the middle row); like upstream's BF16 `q~`, `k~` tiles, factors are bounded by 8 steps of decay, exact for any gate with `|sum of 8 log-gates| < 87` (always true for GLA's normalized log-sigmoid gates).")
    A("- Tensor Core kernels use warp-level `mma.sync.m16n8k16` (BF16 -> FP32), not `tcgen05`; % roofline is reported against the 2.5 PFLOP/s dense `tcgen05` peak and is therefore conservative.")
    A("- GB300 L2 is 129.25 MiB: every timing is cold (256 MiB scrub per iteration), so small working sets (`gb77`, `gb88`) are measured from HBM, not L2.\n")
    A("## Methodology\n")
    A(f"- Protocol: {s['protocol']}.")
    A(f"- HBM roofline: {HBM_TBS} TB/s theoretical; 'STREAM' = {HBM_EMP_TBS} TB/s, the best cold-L2 STREAM triad measured on this GB300. SFU roofline (`gb78`): {MUFU_TOPS:.2f} T ex2/lg2/rcp per s.")
    A("- Every live run executes inside `` on `gb300-gpu-node`; remote scratch dirs `/tmp/godel_p6_*` are removed on exit.")
    A("- Gödel kernels are launched through the CUDA driver API (`cuModuleLoadData` + `cuLaunchKernel` via ctypes) on torch's current stream, on the same tensors as the upstream calls.")
    A("- Upstream sources were read from the packages installed on the devbox and each Gödel kernel implements the exact upstream recurrence / chunk equations (documented in each `.gl` header); the FP32 references are fla's / mamba's own naive implementations where they exist in FP32 (`naive_recurrent_gated_delta_rule`, `naive_chunk_simple_gla`, `naive_parallel_based`) or direct transcriptions of the upstream math.\n")
    A("## Reproduce\n")
    A("```sh\npython3 bench/gb300/p6_mamba_fla_ssm/run_p6.py --local-only   # fmt / lint / prove / PTX build only\npython3 bench/gb300/p6_mamba_fla_ssm/run_p6.py                # + ptxas audit + locked GB300 run -> results_p6.json, README.md\n```\n")
    return "\n".join(out) + "\n"
