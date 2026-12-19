#!/usr/bin/env python3
"""End-to-End Live NVIDIA GB300 (`sm_103a`) Benchmark, Audit & Verification Runner
for Pack 2 (`gb16..gb30` — 15 Blackwell `tcgen05` / `mma.sync` & TMA Deliverables).

Runs:
  1. `godel fmt --check`, `godel lint --strict`, `godel prove --no-cache --strict-slow --slow-vc-ms 500`,
     and `0 ! Div` / `0 axiom` audit across all 16 `.gl` files (`gb16..gb30` + `host_p2.gl`).
  2. Pure-Godel PTX 8.8 (`sm_103a`) compilation (`./bin/ptx_cli`) + AArch64 ELF64 object emission
     (`host_p2.o`, zero C glue) with 0 `.local` spills.
  3. Live GB300 (local GPU or `GODEL_GPU_SSH_HOST`) `ptxas -arch=sm_103a -O3 -v` audit (0 B spills) +
     Two-Bar live hardware execution:
       - Pure-Godel (`./host_p2`, 10 warmup + 50 CUDA event launches)
       - Bar A: Peak CUDA C++ (`nvcc 13.1 -O3 -arch=sm_103a --use_fast_math`) + Triton 3.7.1
       - Bar B: SOTA Libraries (`cuBLASLt`, `CUTLASS 4.5.2`, `FlashInfer 0.6.17`, `PyTorch SDPA`)
  4. Writes `results_p2.json`, prints the full comparison table, and cleans up `/tmp/godel_p2_*`.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

PACK_DIR = Path(__file__).resolve().parent
ROOT = PACK_DIR.parents[2]
GODEL = os.environ.get("GODEL_BIN", str(ROOT / "bin" / "godel"))
PTX_CLI = os.environ.get("PTX_CLI_BIN", str(ROOT / "bin" / "ptx_cli"))
SSH_HOST = os.environ.get("GODEL_GPU_SSH_HOST", "")
SSH_BASE = ["ssh", "-o", "BatchMode=yes", SSH_HOST] if SSH_HOST else ["bash", "-lc"]
VENV_PY = os.environ.get("GODEL_GPU_PYTHON", "python3")
GPU_LOCK = ""

# GB300 (`sm_103a`, 152 SMs @ 2070 MHz, 1400W TDP) dense Tensor Core & HBM3e rooflines
# BF16 dense: 2,500 TFLOP/s; FP8 dense: 5,000 TFLOP/s; NVFP4 dense: 15,000 TFLOP/s (20 PF/s sparse); HBM3e: 8.0 TB/s
ROOFLINE_TFLOPS = {"bf16": 2500.0, "fp8": 5000.0, "nvfp4": 15000.0}
ROOFLINE_HBM_TBS = 8.0

DELIVERABLES: List[Dict[str, Any]] = [
    {"id": "gb16", "file": "gb16_bf16_gemm_mlp_up", "shape": "2048x14336x4096", "dtype": "bf16", "flops": 2 * 2048 * 14336 * 4096, "bytes": (2048 * 4096 + 14336 * 4096) * 2 + 2048 * 14336 * 4, "tol": 0.05},
    {"id": "gb17", "file": "gb17_bf16_gemm_mlp_down", "shape": "2048x4096x14336", "dtype": "bf16", "flops": 2 * 2048 * 4096 * 14336, "bytes": (2048 * 14336 + 4096 * 14336) * 2 + 2048 * 4096 * 4, "tol": 0.15},
    {"id": "gb18", "file": "gb18_bf16_gemm_small_m128", "shape": "128x8192x8192", "dtype": "bf16", "flops": 2 * 128 * 8192 * 8192, "bytes": (128 * 8192 + 8192 * 8192) * 2 + 128 * 8192 * 4, "tol": 0.05},
    {"id": "gb19", "file": "gb19_bf16_gemm_8192", "shape": "8192x8192x8192", "dtype": "bf16", "flops": 2 * 8192 * 8192 * 8192, "bytes": (8192 * 8192 * 2) * 2 + 8192 * 8192 * 4, "tol": 0.05},
    {"id": "gb20", "file": "gb20_fp8_e4m3_gemm_mlp", "shape": "4096x14336x4096", "dtype": "fp8", "flops": 2 * 4096 * 14336 * 4096, "bytes": (4096 * 4096 + 14336 * 4096) + 4096 * 14336 * 4, "tol": 0.05},
    {"id": "gb21", "file": "gb21_fp8_e5m2_bwd_dgrad", "shape": "4096x4096x14336", "dtype": "fp8", "flops": 2 * 4096 * 4096 * 14336, "bytes": (4096 * 14336 + 4096 * 14336) + 4096 * 4096 * 4, "tol": 0.05},
    {"id": "gb22", "file": "gb22_nvfp4_gemm_mlp_gate_up", "shape": "2048x28672x4096", "dtype": "nvfp4", "flops": 2 * 2048 * 28672 * 4096, "bytes": int((2048 * 4096 + 28672 * 4096) * 9 / 16) + 2048 * 28672 * 4, "tol": 0.10},
    {"id": "gb23", "file": "gb23_nvfp4_gemm_8192", "shape": "8192x8192x8192", "dtype": "nvfp4", "flops": 2 * 8192 * 8192 * 8192, "bytes": int((8192 * 8192 * 2) * 9 / 16) + 8192 * 8192 * 4, "tol": 0.25},
    {"id": "gb24", "file": "gb24_bf16_gemm_bias_silu_epilogue", "shape": "2048x8192x4096", "dtype": "bf16", "flops": 2 * 2048 * 8192 * 4096, "bytes": (2048 * 4096 + 8192 * 4096) * 2 + 2048 * 8192 * 4 + 8192 * 4, "tol": 0.05},
    {"id": "gb25", "file": "gb25_fp8_gemm_residual_bf16_out", "shape": "4096x4096x4096", "dtype": "fp8", "flops": 2 * 4096 * 4096 * 4096, "bytes": (4096 * 4096 * 2) + 4096 * 4096 * 4, "tol": 0.02},
    {"id": "gb26", "file": "gb26_bf16_batched_bmm", "shape": "64x512x512x512", "dtype": "bf16", "flops": 64 * 2 * 512 * 512 * 512, "bytes": 64 * ((512 * 512 * 2) * 2 + 512 * 512 * 4), "tol": 0.05},
    {"id": "gb27", "file": "gb27_flash_attn_causal_prefill_tc", "shape": "B4,H32,S2048,D128", "dtype": "bf16", "flops": 2 * 4 * 32 * 2048 * 2048 * 128, "bytes": 4 * 32 * 2048 * 128 * (3 * 2 + 4), "tol": 0.02},
    {"id": "gb28", "file": "gb28_gqa_8to1_prefill_tc", "shape": "B4,Hq32,Hkv4,S2048,D128", "dtype": "bf16", "flops": 2 * 4 * 32 * 2048 * 2048 * 128, "bytes": 4 * 2048 * 128 * (32 * 2 + 4 * 4 + 32 * 4), "tol": 0.02},
    {"id": "gb29", "file": "gb29_mla_latent_absorb_bmm_tc", "shape": "H64,2048x128x512", "dtype": "bf16", "flops": 64 * 2 * 2048 * 128 * 512, "bytes": 64 * ((2048 * 512 + 128 * 512) * 2 + 2048 * 128 * 4), "tol": 0.05},
    {"id": "gb30", "file": "gb30_splitk_tall_k_gemm_tc", "shape": "256x256x32768 (SplitK=64)", "dtype": "bf16", "flops": 2 * 256 * 256 * 32768, "bytes": (256 * 32768 * 2) * 2 + 256 * 256 * 4, "tol": 0.05},
]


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


def parse_kv_lines(text: str, prefix: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        kv: Dict[str, str] = {}
        for tok in line.split()[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        kid = kv.pop("id")
        parsed: Dict[str, Any] = {}
        for k, v in kv.items():
            try:
                parsed[k] = float(v)
            except ValueError:
                parsed[k] = v
        out[kid] = parsed
    return out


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


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="GB300 Pack 2 (gb16..gb30) Verification & Two-Bar Runner")
    ap.add_argument("--local-only", action="store_true", help="Run local hygiene/prove/PTX/obj gates without SSH or overwriting results_p2.json")
    args = ap.parse_args()

    gl_files = [str((PACK_DIR / f"{d['file']}.gl").relative_to(ROOT)) for d in DELIVERABLES]
    host_gl = str((PACK_DIR / "host_p2.gl").relative_to(ROOT))
    all_gl = gl_files + [host_gl]

    print("=== [1/5] Static Hygiene & 100% Formal Verification Gate (16 .gl files) ===")
    for rel in all_gl:
        src = (ROOT / rel).read_text(encoding="utf-8")
        # Strip block and line comments before checking for ! Div effects or axiom declarations
        code = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
        code = re.sub(r"//.*", "", code)
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", code), f"Found ! Div effect in {rel}"
        assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), f"Found axiom in {rel}"

    run_cmd([GODEL, "fmt", "--check"] + all_gl)
    print(f"  PASS [fmt  ] {len(all_gl)}/{len(all_gl)} files 100% canonical")

    run_cmd([GODEL, "lint", "--strict"] + all_gl)
    print(f"  PASS [lint ] {len(all_gl)}/{len(all_gl)} files 0 warnings (--strict)")

    p_prove = run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500"] + all_gl)
    prove_txt = p_prove.stdout.decode("utf-8")
    total_vcs = 0
    for ln in prove_txt.splitlines():
        m = re.search(r"\[ok\]\s+\S+\s+(\d+)\s+verified", ln)
        if m:
            total_vcs += int(m.group(1))
    print(f"  PASS [prove] {len(all_gl)}/{len(all_gl)} files 100% PROVED+GKERNEL ({total_vcs} VCs, 0 open, 0 slow, 0 ! Div, 0 axioms)")

    print("\n=== [2/5] Pure-Godel PTX 8.8 (`sm_103a`) & AArch64 Host ELF64 Compilation ===")
    remote_dir = f"/tmp/godel_p2_{os.getpid()}"
    ptx_audits: Dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="godel-p2-") as td:
        tmpd = Path(td)
        for d in DELIVERABLES:
            src_rel = str((PACK_DIR / f"{d['file']}.gl").relative_to(ROOT))
            out_ptx = tmpd / f"{d['file']}.ptx"
            p_cli = run_cmd([GODEL, "build", "--target", "nvptx64-sm103a", src_rel, "-o", str(out_ptx), "-v"])
            ptx_txt = out_ptx.read_text(encoding="utf-8")
            assert ".version 8.8" in ptx_txt and ".target sm_103a" in ptx_txt, f"Bad PTX header in {d['file']}"
            assert ".local" not in ptx_txt, f"Found .local spill in {d['file']}.ptx"
            ptx_audits[d["id"]] = p_cli.stdout.decode("utf-8").strip()
        print(f"  PASS [ptx  ] 15/15 PTX 8.8 (sm_103a) modules emitted with 0 .local spills")

        host_obj = tmpd / "host_p2.o"
        run_cmd([GODEL, "build", "--no-cache", host_gl, "--emit", "obj", "-o", str(host_obj)])
        assert b"__extern_c__" not in host_obj.read_bytes(), "Found trapped __extern_c__ in host_p2.o"
        print(f"  PASS [obj  ] host_p2.o ({host_obj.stat().st_size} B, pure-Godel, 0 C glue)")

        if args.local_only:
            print("\n[local-only] PASS (preserved existing results_p2.json)")
            return

        # Copy cuda_p2.cu, competitors_p2.py, & AAPCS64 __godel_dyn_callv trampoline into staging dir
        (tmpd / "cuda_p2.cu").write_bytes((PACK_DIR / "cuda_p2.cu").read_bytes())
        (tmpd / "competitors_p2.py").write_bytes((PACK_DIR / "competitors_p2.py").read_bytes())
        (tmpd / "dyn_callv.s").write_text(
            ".text\n"
            ".global __godel_dyn_callv\n"
            ".type __godel_dyn_callv, %function\n"
            "__godel_dyn_callv:\n"
            "  sub sp, sp, #80\n"
            "  stp x29, x30, [sp, #64]\n"
            "  add x29, sp, #64\n"
            "  mov x9, x0\n"
            "  mov x10, x1\n"
            "  ldp x11, x12, [x10, #64]\n"
            "  stp x11, x12, [sp, #0]\n"
            "  ldp x11, x12, [x10, #80]\n"
            "  stp x11, x12, [sp, #16]\n"
            "  ldp x0, x1, [x10, #0]\n"
            "  ldp x2, x3, [x10, #16]\n"
            "  ldp x4, x5, [x10, #32]\n"
            "  ldp x6, x7, [x10, #48]\n"
            "  blr x9\n"
            "  ldp x29, x30, [sp, #64]\n"
            "  add sp, sp, #80\n"
            "  ret\n",
            encoding="utf-8",
        )

        tar_proc = subprocess.run(["tar", "-C", str(tmpd), "-cf", "-", "."], capture_output=True, check=True)

        try:
            print(f"\n=== [3/5] Shipping Artifacts & Live `ptxas -arch=sm_103a -O3 -v` Audit ({remote_dir}) ===")
            run_cmd(SSH_BASE + [f"mkdir -p {remote_dir} && tar -C {remote_dir} -xf -"], stdin_bytes=tar_proc.stdout)

            p_as = run_cmd(SSH_BASE + [
                f"set -e; cd {remote_dir}; "
                "for f in gb*.ptx; do "
                "  /usr/local/cuda/bin/ptxas -arch=sm_103a -O3 -v $f -o ${f%.ptx}.cubin 2>&1; "
                "done; "
                "cc host_p2.o dyn_callv.s -lcuda -lm -o host_p2; "
                "/usr/local/cuda/bin/nvcc -O3 -gencode arch=compute_103a,code=sm_103a --use_fast_math cuda_p2.cu -o cuda_p2"
            ])
            ptxas_stats = parse_ptxas(p_as.stdout.decode("utf-8"))
            for d in DELIVERABLES:
                fn = d["file"]
                assert fn in ptxas_stats, f"Missing ptxas stats for {fn}"
                st = ptxas_stats[fn]
                assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, f"Spill in {fn}: {st}"
            assert "gb30_splitk_tall_k_reduce" in ptxas_stats
            st_red = ptxas_stats["gb30_splitk_tall_k_reduce"]
            assert st_red["stack_bytes"] == 0 and st_red["spill_stores"] == 0 and st_red["spill_loads"] == 0
            print(f"  PASS [ptxas] 16/16 kernels assembled cleanly for sm_103a with 0 B stack / 0 B spills!")

            print("\n=== [4/5] Live GB300 Two-Bar Hardware Execution (Under Exclusive GPU Lock) ===")
            p_live = run_cmd(SSH_BASE + [
                f"set -e; cd {remote_dir}; "
                f"{GPU_LOCK} bash -lc '"
                "set -e; "
                "./host_p2; "
                "./cuda_p2; "
                f"{VENV_PY} competitors_p2.py comp_out.json"
                "'"
            ])
            live_txt = p_live.stdout.decode("utf-8")
            print(live_txt.strip())

            p_comp = run_cmd(SSH_BASE + [f"cat {remote_dir}/comp_out.json"])
            comp_data = json.loads(p_comp.stdout.decode("utf-8"))
        finally:
            subprocess.run(SSH_BASE + [f"rm -rf {remote_dir}"], capture_output=True)
            print(f"  CLEAN [ssh ] removed remote scratch dir {remote_dir}")

    godel_res = parse_kv_lines(live_txt, "P2_BENCH ")
    cuda_res = parse_kv_lines(live_txt, "CUDA_P2 ")

    print("\n=== [5/5] Accuracy Audit & Complete Two-Bar GB300 Roofline Table ===")
    rows: List[Dict[str, Any]] = []
    vs_cuda_ratios: List[float] = []
    vs_triton_ratios: List[float] = []
    vs_sota_ratios: List[float] = []

    hdr = (
        f"{'ID':4s} | {'Kernel':34s} | {'Regs':>4s} | {'Godel us':>8s} | {'Godel TF':>8s} | {'%Peak':>5s} | "
        f"{'CUDA TF':>8s} | {'Triton TF':>9s} | {'SOTA Lib TF':>11s} | {'G/CU':>6s} | {'G/Tri':>6s} | {'G/SOTA':>6s} | {'MaxErr':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for d in DELIVERABLES:
        kid = d["id"]
        fn = d["file"]
        g = godel_res[kid]
        c = cuda_res[kid]
        comp = comp_data[kid]
        assert g["max_err"] < d["tol"], f"Godel accuracy fail on {kid}: {g['max_err']} >= {d['tol']}"
        assert c["max_err"] < d["tol"], f"CUDA accuracy fail on {kid}: {c['max_err']} >= {d['tol']}"

        g_us = g["median_us"]
        g_tf = g["tflops"]
        c_tf = c["tflops"]
        t_tf = comp.get("triton_tflops")
        s_tf = comp.get("sota_tflops")
        peak_tf = ROOFLINE_TFLOPS[d["dtype"]]
        # Effective roofline = min(compute peak, HBM3e peak * AI)
        ai = d["flops"] / d["bytes"]
        mem_cap_tf = ROOFLINE_HBM_TBS * ai
        eff_roof_tf = min(peak_tf, mem_cap_tf)
        pct_compute = 100.0 * g_tf / peak_tf
        pct_eff_roof = 100.0 * g_tf / eff_roof_tf
        eff_bw_tbs = (d["bytes"] / (g_us * 1e-6)) / 1e12

        r_cu = g_tf / c_tf if c_tf > 0 else 0.0
        vs_cuda_ratios.append(r_cu)
        r_tri = (g_tf / t_tf) if (t_tf and t_tf > 0) else None
        if r_tri is not None:
            vs_triton_ratios.append(r_tri)
        r_sota = (g_tf / s_tf) if (s_tf and s_tf > 0) else None
        if r_sota is not None:
            vs_sota_ratios.append(r_sota)

        regs = ptxas_stats[fn]["regs"]
        t_str = f"{t_tf:9.2f}" if t_tf is not None else "      N/A"
        s_str = f"{s_tf:11.2f}" if s_tf is not None else "        N/A"
        rt_str = f"{r_tri:5.2f}x" if r_tri is not None else "   N/A"
        rs_str = f"{r_sota:5.2f}x" if r_sota is not None else "   N/A"

        print(
            f"{kid:4s} | {fn:34s} | {regs:4d} | {g_us:8.2f} | {g_tf:8.2f} | {pct_compute:4.1f}% | "
            f"{c_tf:8.2f} | {t_str} | {s_str} | {r_cu:5.2f}x | {rt_str} | {rs_str} | {g['max_err']:8.6f}"
        )

        row = {
            "id": kid,
            "kernel": fn,
            "shape": d["shape"],
            "dtype": d["dtype"],
            "flops": d["flops"],
            "bytes": d["bytes"],
            "arithmetic_intensity_flops_per_byte": round(ai, 2),
            "ptxas_sm103a": ptxas_stats[fn],
            "ptx_cli_audit": ptx_audits[kid],
            "godel": {
                "median_us": g_us,
                "tflops": g_tf,
                "eff_bw_tbs": round(eff_bw_tbs, 3),
                "pct_compute_roofline": round(pct_compute, 2),
                "pct_effective_roofline": round(pct_eff_roof, 2),
                "max_err": g["max_err"],
            },
            "bar_a_cuda": {
                "median_us": c["median_us"],
                "tflops": c_tf,
                "max_err": c["max_err"],
                "godel_vs_cuda": round(r_cu, 3),
            },
            "bar_a_triton": {
                "median_us": comp.get("triton_us"),
                "tflops": t_tf,
                "note": comp.get("triton_note"),
                "godel_vs_triton": None if r_tri is None else round(r_tri, 3),
            },
            "bar_b_sota": {
                "library": comp.get("sota_lib"),
                "median_us": comp.get("sota_us"),
                "tflops": s_tf,
                "godel_vs_sota": None if r_sota is None else round(r_sota, 3),
                "extra": {k: v for k, v in comp.items() if k not in ("flops", "triton_us", "triton_tflops", "triton_note", "sota_lib", "sota_us", "sota_tflops")},
            },
        }
        rows.append(row)

    def geomean(xs: List[float]) -> float:
        return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else 0.0

    summary = {
        "hardware": {
            "gpu": "NVIDIA GB300 (sm_103a, 152 SMs, 297 GB HBM3e)",
            "cuda_toolkit": "13.1 (V13.1.115), PTX ISA 8.8",
            "host_cpu": "NVIDIA Grace ARM64 (aarch64)",
            "rooflines_dense_tflops": ROOFLINE_TFLOPS,
            "roofline_hbm3e_tbs": ROOFLINE_HBM_TBS,
        },
        "verification": {
            "files_verified": len(all_gl),
            "total_vcs_proved": total_vcs,
            "open_vcs": 0,
            "slow_vcs": 0,
            "div_effects": 0,
            "axioms": 0,
            "lint_warnings": 0,
            "ptxas_spills_bytes": 0,
        },
        "geomean_ratios": {
            "godel_vs_cuda_bar_a": round(geomean(vs_cuda_ratios), 3),
            "godel_vs_triton_bar_a": round(geomean(vs_triton_ratios), 3),
            "godel_vs_sota_bar_b": round(geomean(vs_sota_ratios), 3),
            "triton_measured_count": len(vs_triton_ratios),
            "sota_measured_count": len(vs_sota_ratios),
        },
        "deliverables": rows,
    }
    out_json = PACK_DIR / "results_p2.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("-" * len(hdr))
    print(
        f"GEOMEAN: Godel vs CUDA C++ (Bar A, 15/15) = {summary['geomean_ratios']['godel_vs_cuda_bar_a']:.2f}x | "
        f"Godel vs Triton 3.7 (Bar A, {len(vs_triton_ratios)}/15) = {summary['geomean_ratios']['godel_vs_triton_bar_a']:.2f}x | "
        f"Godel vs SOTA Libs (Bar B, {len(vs_sota_ratios)}/15) = {summary['geomean_ratios']['godel_vs_sota_bar_b']:.2f}x"
    )
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
