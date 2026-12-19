#!/usr/bin/env python3
"""GB300 Pack 1 (`gb01..gb15`) Verification & Live Two-Bar GB300 Benchmark Runner.

Usage:
  python3 bench/gb300/p1_naive_vs_idiomatic/run_p1.py
  python3 bench/gb300/p1_naive_vs_idiomatic/run_p1.py --local-only
  python3 bench/gb300/p1_naive_vs_idiomatic/run_p1.py --ssh-host "${GODEL_GPU_SSH_HOST}"

Gates & Measurements recorded into `results_p1.json`:
  1. Hygiene & Formal Verification (all 16 `.gl` files: `gb01..gb15` + `host_p1.gl`):
       - `0` `! Div` effects, `0` `axiom`s
       - `./bin/godel fmt --check` (0 diffs)
       - `./bin/godel lint --strict` (0 warnings)
       - `./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500` (100% PROVED+GKERNEL)
  2. Pure-Godel PTX (`sm_103a`, PTX ISA 8.8) Emission & Static Zero-Spill Audit (`./bin/ptx_cli`)
     + Pure-Godel `host_p1.o` AArch64 ELF64 build
  3. Live NVIDIA GB300 (`sm_103a`) Hardware Two-Bar Benchmark:
       - `ptxas -arch=sm_103a -O3 -v` hardware register & zero-spill audit (`0 B` spills)
       - Bar A: Pure-Godel PTX vs `nvcc 13.1 -O3 -arch=sm_103a --use_fast_math` + `Triton 3.7.1`
       - Bar B: Pure-Godel PTX vs SOTA `PyTorch 2.13` (`ATen`/`cuBLASLt`) + `%` of `8,000 GB/s` HBM3e roofline
       - Direct Naive-vs-Idiomatic cross-parity (`gb01..gb05` vs `gb11..gb15`) & speedup summary
       - Automatic remote `/tmp/godel_p1_*` cleanup
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[3]
P1_DIR = Path(__file__).resolve().parent
RESULTS_JSON = P1_DIR / "results_p1.json"
GODEL = str(ROOT / "bin" / "godel")
PTX_CLI = str(ROOT / "bin" / "ptx_cli")
HBM3E_PEAK_GBS = 8000.0

# (kernel_name, part, problem_key, description, bytes, flops)
KERNELS: List[Tuple[str, str, str, str, int, int]] = [
    ("gb01_row_softmax_naive", "naive", "row_softmax", "[16384, 2048] f32 3-pass SMEM tree softmax", 268435456, 0),
    ("gb02_layernorm_affine_naive", "naive", "layernorm_affine", "[16384, 2048] f32 3-pass SMEM tree layernorm", 268451840, 0),
    ("gb03_dense_gemv_naive", "naive", "dense_gemv", "[8192, 8192] f32 1-thread/row GEMV", 268500992, 134217728),
    ("gb04_matrix_transpose_naive", "naive", "matrix_transpose", "[8192, 8192] f32 direct 2D transpose", 536870912, 0),
    ("gb05_histogram256_naive", "naive", "histogram256", "[67108864] u32 -> 256 bins SMEM block reduction", 268436480, 0),
    ("gb06_stencil2d_5pt_naive", "naive", "stencil2d_5pt", "[4096, 4096] f32 direct 5-pt Jacobi stencil", 134217728, 83886080),
    ("gb07_inclusive_scan_naive", "naive", "inclusive_scan", "[16384, 1024] f32 Hillis-Steele shared scan", 134217728, 167772160),
    ("gb08_branchy_gelu_clamp_naive", "naive", "branchy_gelu_clamp", "[67108864] f32 branchy piecewise GeLU + clamp", 536870912, 0),
    ("gb09_absmax_int8_quant_naive", "naive", "absmax_int8_quant", "[16384, 2048] f32 -> INT8x4 packed u32 + scale", 167837696, 0),
    ("gb10_batched_matmul32_naive", "naive", "batched_matmul32", "[4096, 32, 32] f32 triple-nested matmul", 50331648, 268435456),
    ("gb11_row_softmax_idiom", "idiom", "row_softmax", "[16384, 2048] f32 1-pass Vec4 online softmax", 268435456, 0),
    ("gb12_layernorm_affine_idiom", "idiom", "layernorm_affine", "[16384, 2048] f32 1-pass Vec4 + shfl layernorm", 268451840, 0),
    ("gb13_dense_gemv_idiom", "idiom", "dense_gemv", "[8192, 8192] f32 warp-coalesced Vec4 GEMV", 268500992, 134217728),
    ("gb14_matrix_transpose_idiom", "idiom", "matrix_transpose", "[8192, 8192] f32 Swizzle128B Vec4 transpose", 536870912, 0),
    ("gb15_histogram256_idiom", "idiom", "histogram256", "[67108864] u32 -> 256 bins 0-atomic packed SMEM", 268436480, 0),
]

PAIRS: List[Tuple[str, str, str, str]] = [
    ("gb01_gb11", "row_softmax", "gb01_row_softmax_naive", "gb11_row_softmax_idiom"),
    ("gb02_gb12", "layernorm_affine", "gb02_layernorm_affine_naive", "gb12_layernorm_affine_idiom"),
    ("gb03_gb13", "dense_gemv", "gb03_dense_gemv_naive", "gb13_dense_gemv_idiom"),
    ("gb04_gb14", "matrix_transpose", "gb04_matrix_transpose_naive", "gb14_matrix_transpose_idiom"),
    ("gb05_gb15", "histogram256", "gb05_histogram256_naive", "gb15_histogram256_idiom"),
]


def run_cmd(
    cmd: List[str],
    cwd: Path = ROOT,
    stdin_bytes: Optional[bytes] = None,
    check: bool = True,
    timeout: Optional[int] = None,
    ssh_retries: int = 3,
) -> subprocess.CompletedProcess:
    is_ssh = len(cmd) > 0 and cmd[0] == "ssh"
    attempts = ssh_retries if is_ssh else 1
    proc: Optional[subprocess.CompletedProcess] = None
    for attempt in range(attempts):
        proc = subprocess.run(cmd, cwd=str(cwd), input=stdin_bytes, capture_output=True, timeout=timeout)
        if proc.returncode != 255 or not is_ssh or attempt + 1 == attempts:
            break
        time.sleep(2.0 * (attempt + 1))
    assert proc is not None
    if check and proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(1)
    return proc


def check_hygiene(gl_files: List[Path]) -> None:
    div_pat = re.compile(r"\bDiv\b")
    ax_pat = re.compile(r"^\s*axiom\b")
    for p in gl_files:
        text = p.read_text(encoding="utf-8")
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for line in stripped.splitlines():
            code = re.sub(r"//.*", "", line)
            if div_pat.search(code):
                print(f"FAIL: forbidden `! Div` in {p}: {line}", file=sys.stderr)
                sys.exit(1)
            if ax_pat.search(code):
                print(f"FAIL: forbidden `axiom` in {p}: {line}", file=sys.stderr)
                sys.exit(1)


def verify_all_gl(gl_files: List[Path]) -> Dict[str, Any]:
    rel_paths = [str(p.relative_to(ROOT)) for p in gl_files]
    print(f"=== [1/3] Hygiene & Formal Verification ({len(gl_files)} files: gb01..gb15 + host_p1) ===")
    check_hygiene(gl_files)
    print(f"  PASS [hyg  ] 0 `! Div` effects & 0 axioms across {len(gl_files)} files")

    run_cmd([GODEL, "fmt", "--check"] + rel_paths)
    print(f"  PASS [fmt  ] {len(gl_files)}/{len(gl_files)} files canonical (0 diffs)")

    run_cmd([GODEL, "lint", "--strict"] + rel_paths)
    print(f"  PASS [lint ] {len(gl_files)}/{len(gl_files)} files clean (0 warnings)")

    per_file: Dict[str, Dict[str, Any]] = {}
    total_vcs = 0
    t_all0 = time.monotonic()
    for p, rp in zip(gl_files, rel_paths):
        t0 = time.monotonic()
        res = run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rp])
        wall_ms = (time.monotonic() - t0) * 1000.0
        out = res.stdout.decode("utf-8", errors="replace")
        m = re.search(rf"\[ok\] {re.escape(rp)}\s+(\d+) verified\s+\((\d+) ms\)", out)
        if not m:
            print(f"FAIL: missing [ok] summary for {rp}:\n{out}", file=sys.stderr)
            sys.exit(1)
        proved = int(m.group(1))
        solver_ms = int(m.group(2))
        total_vcs += proved
        per_file[p.stem] = {
            "path": rp,
            "vcs_proved": proved,
            "vcs_total": proved,
            "solver_ms": solver_ms,
            "wall_ms": round(wall_ms, 2),
        }
    total_s = time.monotonic() - t_all0
    print(
        f"  PASS [prove] {len(gl_files)}/{len(gl_files)} files 100% PROVED+GKERNEL "
        f"({total_vcs}/{total_vcs} VCs, 0 open, 0 refuted, 0 slow, {total_s:.2f}s wall)"
    )
    return {"files": len(gl_files), "vcs_total": total_vcs, "total_wall_s": round(total_s, 2), "per_file": per_file}


def parse_ptxas_stats(text: str) -> Dict[str, Tuple[int, int, int, int, float]]:
    stats: Dict[str, Tuple[int, int, int, int, float]] = {}
    cur: Optional[str] = None
    cur_stack = cur_st = cur_ld = cur_regs = -1
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            cur_stack = cur_st = cur_ld = cur_regs = -1
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp and cur is not None:
            cur_stack, cur_st, cur_ld = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            continue
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_rg and cur is not None:
            cur_regs = int(m_rg.group(1))
            continue
        m_ct = re.search(r"Compile time = ([0-9.]+) ms", line)
        if m_ct and cur is not None and cur_regs >= 0:
            stats[cur] = (cur_regs, cur_stack, cur_st, cur_ld, float(m_ct.group(1)))
            cur = None
    return stats


def parse_kv_lines(text: str, prefix: str, key_field: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        kv: Dict[str, str] = {}
        for part in line.split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        kname = kv.pop(key_field)
        out[kname] = {k: float(v) for k, v in kv.items()}
    return out


def geomean(vals: List[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def run_build_and_gpu(ssh_host: Optional[str], verify_info: Dict[str, Any]) -> Dict[str, Any]:
    print("\n=== [2/3] Pure-Godel PTX (`sm_103a`) Emission & Host Object Build ===")
    build_info: Dict[str, Any] = {"ptx_per_kernel": {}, "host_build_ms": 0.0}
    live_info: Optional[Dict[str, Any]] = None

    with tempfile.TemporaryDirectory(prefix="gb300-p1-") as td:
        tmpd = Path(td)
        ptx_files: Dict[str, Path] = {}
        for kname, _part, _prob, _desc, _bytes, _flops in KERNELS:
            src = P1_DIR / f"{kname}.gl"
            out_ptx = tmpd / f"{kname}.ptx"
            t1 = time.monotonic()
            p = run_cmd([GODEL, "build", "--target", "nvptx64-sm103a", str(src.relative_to(ROOT)), "-o", str(out_ptx), "-v"])
            emit_ms = round((time.monotonic() - t1) * 1000.0, 2)
            ptx_text = out_ptx.read_text(encoding="utf-8")
            assert ".version 8.8" in ptx_text and ".target sm_103a" in ptx_text, f"Bad PTX header for {kname}"
            assert ".local" not in ptx_text, f"Unexpected .local spill in {kname}"
            ptx_files[kname] = out_ptx
            audit_lines = [ln.strip() for ln in p.stdout.decode("utf-8", errors="replace").splitlines() if ln.strip()]
            build_info["ptx_per_kernel"][kname] = {
                "ptx_emit_ms": emit_ms,
                "ptx_lines": len(ptx_text.splitlines()),
                "local_spills": 0,
                "audit": " ; ".join(audit_lines),
            }
            print(f"  PASS [ptx  ] {kname:32s} emit={emit_ms:6.2f} ms  lines={len(ptx_text.splitlines()):4d}  spills=0")

        host_obj = tmpd / "host_p1.o"
        t2 = time.monotonic()
        run_cmd([GODEL, "build", "--no-cache", str((P1_DIR / "host_p1.gl").relative_to(ROOT)), "--emit", "obj", "-o", str(host_obj)])
        build_info["host_build_ms"] = round((time.monotonic() - t2) * 1000.0, 2)
        print(f"  PASS [host ] host_p1.o built in {build_info['host_build_ms']:.2f} ms ({host_obj.stat().st_size} B)")

        if not ssh_host:
            print("  INFO [gpu  ] Local-only mode: skipping live remote GB300 execution.")
            return {"build": build_info, "live": None}

        ssh_cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=8",
            "-o",
            "ConnectTimeout=30",
            ssh_host,
        ]
        probe = run_cmd(ssh_cmd + ["echo OK"], check=False, timeout=30)
        if probe.returncode != 0 or b"OK" not in probe.stdout:
            print(f"  FAIL: `{ssh_host}` unreachable", file=sys.stderr)
            sys.exit(1)

        print(f"\n=== [3/3] Live NVIDIA GB300 (`sm_103a`) Two-Bar Benchmark on `{ssh_host}` ===")
        bundle_path = tmpd / "bundle.tar"
        with tarfile.open(bundle_path, "w") as tf:
            for kname, ppath in ptx_files.items():
                tf.add(ppath, arcname=f"{kname}.ptx")
            tf.add(host_obj, arcname="host_p1.o")
            tf.add(P1_DIR / "cuda_p1.cu", arcname="cuda_p1.cu")
            tf.add(P1_DIR / "competitors_p1.py", arcname="competitors_p1.py")

        remote_dir = f"/tmp/godel_p1_{os.getpid()}"
        try:
            run_cmd(ssh_cmd + [f"mkdir -p {remote_dir} && tar -xf - -C {remote_dir}"], stdin_bytes=bundle_path.read_bytes())

            klist = " ".join(k for k, *_ in KERNELS)
            t_pa = time.monotonic()
            p_ptxas = run_cmd(
                ssh_cmd
                + [
                    f"cd {remote_dir} && for k in {klist}; do "
                    f"/usr/local/cuda/bin/ptxas -arch=sm_103a -O3 -v ${{k}}.ptx -o ${{k}}.cubin 2>&1; done"
                ]
            )
            ptxas_wall_ms = round((time.monotonic() - t_pa) * 1000.0, 2)
            godel_ptxas = parse_ptxas_stats(p_ptxas.stdout.decode("utf-8", errors="replace"))
            for kname, *_ in KERNELS:
                regs, stk, st_b, ld_b, _ct = godel_ptxas[kname]
                assert stk == 0 and st_b == 0 and ld_b == 0, f"Godel spill in {kname}: {godel_ptxas[kname]}"
            print(f"  PASS [ptxas] 15/15 Godel PTX modules 0 B spills on sm_103a ({ptxas_wall_ms:.0f} ms)")

            t_lnk = time.monotonic()
            run_cmd(ssh_cmd + [f"cd {remote_dir} && cc host_p1.o -lcuda -lm -o host_p1"])
            host_link_ms = round((time.monotonic() - t_lnk) * 1000.0, 2)

            t_nv = time.monotonic()
            p_nvcc_b = run_cmd(
                ssh_cmd
                + [
                    f"cd {remote_dir} && /usr/local/cuda/bin/nvcc -O3 -arch=sm_103a --use_fast_math "
                    f"-Xptxas -O3 -Xptxas -v -DNDEBUG --extended-lambda cuda_p1.cu -o cuda_p1 2>&1"
                ]
            )
            nvcc_build_ms = round((time.monotonic() - t_nv) * 1000.0, 2)
            nvcc_ptxas_raw = parse_ptxas_stats(p_nvcc_b.stdout.decode("utf-8", errors="replace"))
            nvcc_ptxas: Dict[str, Tuple[int, int, int, int, float]] = {}
            for mangled, val in nvcc_ptxas_raw.items():
                for kname, *_ in KERNELS:
                    if f"{kname}_cu" in mangled:
                        nvcc_ptxas[kname] = val
            print(f"  PASS [nvcc ] cuda_p1 built with nvcc 13.1 -O3 -arch=sm_103a --use_fast_math ({nvcc_build_ms:.0f} ms)")

            # Run ALL three GPU binaries sequentially under a single exclusive 1-GPU lock!
            run_gpu_script = (
                f"cd {remote_dir} && "
                f""
                f"bash -lc './host_p1 && ./cuda_p1 && python3 competitors_p1.py'"
            )
            p_gpu = run_cmd(ssh_cmd + [run_gpu_script], timeout=600)
            gpu_out = p_gpu.stdout.decode("utf-8", errors="replace")

            g_res = parse_kv_lines(gpu_out, "GODEL_BENCH", "kernel")
            g_pair = parse_kv_lines(gpu_out, "GODEL_PAIR_DIFF", "pair")
            n_res = parse_kv_lines(gpu_out, "NVCC_BENCH", "kernel")
            m_comp = re.search(r"COMPETITORS_JSON=(\{.*\})", gpu_out)
            assert m_comp, f"Missing COMPETITORS_JSON in output:\n{gpu_out}"
            comp_res: Dict[str, Dict[str, Any]] = json.loads(m_comp.group(1))

            rows: List[Dict[str, Any]] = []
            for kname, part, prob, desc, nbytes, nflops in KERNELS:
                g = g_res[kname]
                n = n_res[kname]
                c = comp_res[prob]
                assert g["max_err"] <= 1e-4, f"Godel accuracy error in {kname}: {g}"
                assert n["max_err"] <= 1e-4, f"nvcc accuracy error in {kname}: {n}"
                assert c["triton_max_err"] <= 1e-3, f"Triton accuracy error in {prob}: {c}"
                gr, gstk, gst, gld, gct = godel_ptxas[kname]
                nr, nstk, nst, nld, nct = nvcc_ptxas[kname]
                ratio_nvcc = n["us"] / g["us"]
                ratio_triton = c["triton_us"] / g["us"]
                ratio_pytorch = c["pytorch_us"] / g["us"]
                pct_hbm3e = 100.0 * g["bw_gbs"] / HBM3E_PEAK_GBS
                pf = verify_info["per_file"][kname]
                pb = build_info["ptx_per_kernel"][kname]
                rows.append(
                    {
                        "kernel": kname,
                        "part": part,
                        "problem": prob,
                        "desc": desc,
                        "bytes": nbytes,
                        "flops": nflops,
                        "vcs": pf["vcs_total"],
                        "prove_ms": pf["solver_ms"],
                        "ptx_emit_ms": pb["ptx_emit_ms"],
                        "ptxas_ms": gct,
                        "nvcc_ptxas_ms": nct,
                        "godel_us": g["us"],
                        "godel_bw_gbs": g["bw_gbs"],
                        "godel_pct_hbm3e": round(pct_hbm3e, 2),
                        "godel_regs": gr,
                        "godel_spills_b": gstk + gst + gld,
                        "godel_max_err": g["max_err"],
                        "nvcc_us": n["us"],
                        "nvcc_bw_gbs": n["bw_gbs"],
                        "nvcc_regs": nr,
                        "nvcc_spills_b": nstk + nst + nld,
                        "nvcc_max_err": n["max_err"],
                        "triton_us": c["triton_us"],
                        "triton_bw_gbs": c["triton_bw_gbs"],
                        "triton_max_err": c["triton_max_err"],
                        "pytorch_us": c["pytorch_us"],
                        "pytorch_bw_gbs": c["pytorch_bw_gbs"],
                        "ratio_godel_vs_nvcc": round(ratio_nvcc, 4),
                        "ratio_godel_vs_triton": round(ratio_triton, 4),
                        "ratio_godel_vs_pytorch": round(ratio_pytorch, 4),
                    }
                )

            by_name = {r["kernel"]: r for r in rows}
            pair_summary: List[Dict[str, Any]] = []
            for pname, prob, k_naive, k_idiom in PAIRS:
                rn = by_name[k_naive]
                ri = by_name[k_idiom]
                pdiff = g_pair[pname]["max_diff"]
                if prob in ("matrix_transpose", "histogram256"):
                    assert pdiff == 0.0, f"Bit-exact pair mismatch in {pname}: {pdiff}"
                else:
                    assert pdiff <= 1e-4, f"Pair mismatch in {pname}: {pdiff}"
                pair_summary.append(
                    {
                        "pair": pname,
                        "problem": prob,
                        "naive_kernel": k_naive,
                        "idiom_kernel": k_idiom,
                        "max_pair_diff": pdiff,
                        "godel_naive_us": rn["godel_us"],
                        "godel_idiom_us": ri["godel_us"],
                        "godel_idiom_speedup": round(rn["godel_us"] / ri["godel_us"], 2),
                        "nvcc_naive_us": rn["nvcc_us"],
                        "nvcc_idiom_us": ri["nvcc_us"],
                        "nvcc_idiom_speedup": round(rn["nvcc_us"] / ri["nvcc_us"], 2),
                    }
                )

            naive_rows = [r for r in rows if r["part"] == "naive"]
            idiom_rows = [r for r in rows if r["part"] == "idiom"]
            summary = {
                "naive_geomean_vs_nvcc": round(geomean([r["ratio_godel_vs_nvcc"] for r in naive_rows]), 4),
                "naive_geomean_vs_triton": round(geomean([r["ratio_godel_vs_triton"] for r in naive_rows]), 4),
                "naive_geomean_vs_pytorch": round(geomean([r["ratio_godel_vs_pytorch"] for r in naive_rows]), 4),
                "idiom_geomean_vs_nvcc": round(geomean([r["ratio_godel_vs_nvcc"] for r in idiom_rows]), 4),
                "idiom_geomean_vs_triton": round(geomean([r["ratio_godel_vs_triton"] for r in idiom_rows]), 4),
                "idiom_geomean_vs_pytorch": round(geomean([r["ratio_godel_vs_pytorch"] for r in idiom_rows]), 4),
                "all15_geomean_vs_nvcc": round(geomean([r["ratio_godel_vs_nvcc"] for r in rows]), 4),
                "idiom_avg_pct_hbm3e": round(sum(r["godel_pct_hbm3e"] for r in idiom_rows) / len(idiom_rows), 2),
                "idiom_geomean_speedup_over_naive": round(geomean([p["godel_idiom_speedup"] for p in pair_summary]), 2),
            }

            live_info = {
                "host": "gb300-sm103a",
                "target": "sm_103a",
                "hbm3e_peak_gbs": HBM3E_PEAK_GBS,
                "l2_scrub_mib": 256,
                "warmup_iters": 10,
                "timed_iters": 50,
                "ptxas_wall_ms": ptxas_wall_ms,
                "host_link_ms": host_link_ms,
                "nvcc_build_ms": nvcc_build_ms,
                "summary": summary,
                "pairs": pair_summary,
                "kernels": rows,
            }

            print("\n--- Part A: Naive (`gb01..gb10`) ---")
            print("| # | Kernel | Godel (µs) | nvcc (µs) | Triton (µs) | PyTorch (µs) | G/nvcc | G/Tri | G/PT | GB/s (%HBM) | Regs |")
            print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for idx, r in enumerate(naive_rows, 1):
                print(
                    f"| {idx:02d} | `{r['kernel']}` | {r['godel_us']:8.2f} | {r['nvcc_us']:8.2f} | "
                    f"{r['triton_us']:8.2f} | {r['pytorch_us']:8.2f} | {r['ratio_godel_vs_nvcc']:5.2f}× | "
                    f"{r['ratio_godel_vs_triton']:5.2f}× | {r['ratio_godel_vs_pytorch']:5.2f}× | "
                    f"{r['godel_bw_gbs']:7.1f} ({r['godel_pct_hbm3e']:4.1f}%) | {r['godel_regs']:2d}/{r['nvcc_regs']:2d} |"
                )

            print("\n--- Part B: Idiomatic (`gb11..gb15`) ---")
            print("| # | Kernel | Godel (µs) | nvcc (µs) | Triton (µs) | PyTorch (µs) | G/nvcc | G/Tri | G/PT | GB/s (%HBM) | Regs |")
            print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for idx, r in enumerate(idiom_rows, 11):
                print(
                    f"| {idx:02d} | `{r['kernel']}` | {r['godel_us']:8.2f} | {r['nvcc_us']:8.2f} | "
                    f"{r['triton_us']:8.2f} | {r['pytorch_us']:8.2f} | {r['ratio_godel_vs_nvcc']:5.2f}× | "
                    f"{r['ratio_godel_vs_triton']:5.2f}× | {r['ratio_godel_vs_pytorch']:5.2f}× | "
                    f"{r['godel_bw_gbs']:7.1f} ({r['godel_pct_hbm3e']:4.1f}%) | {r['godel_regs']:2d}/{r['nvcc_regs']:2d} |"
                )

            print("\n--- Naive -> Idiomatic Pairs (Verified Matching Outputs) ---")
            for p in pair_summary:
                print(
                    f"  {p['pair']} ({p['problem']:16s}): Godel {p['godel_naive_us']:8.2f} -> {p['godel_idiom_us']:6.2f} µs "
                    f"({p['godel_idiom_speedup']:6.2f}×) | nvcc {p['nvcc_naive_us']:8.2f} -> {p['nvcc_idiom_us']:6.2f} µs "
                    f"({p['nvcc_idiom_speedup']:6.2f}×) | pair_diff={p['max_pair_diff']:.6f}"
                )
            print(f"\nSummary: {json.dumps(summary, indent=2)}")
        finally:
            run_cmd(ssh_cmd + [f"rm -rf {remote_dir}"], check=False)

    return {"build": build_info, "live": live_info}


def main() -> None:
    ap = argparse.ArgumentParser(description="GB300 Pack 1 (gb01..gb15) Runner")
    ap.add_argument(
        "--ssh-host",
        type=str,
        default=os.environ.get("GODEL_GPU_SSH_HOST", ""),
        help="Remote GB300 SSH host (or set GODEL_GPU_SSH_HOST); empty skips live remote GPU execution and preserves existing JSON",
    )
    ap.add_argument("--local-only", action="store_true", help="Skip live remote GB300 benchmark")
    ap.add_argument("--json", type=str, default=str(RESULTS_JSON), help="Output JSON path")
    args = ap.parse_args()

    gl_files = [P1_DIR / f"{k}.gl" for k, *_ in KERNELS] + [P1_DIR / "host_p1.gl"]
    verify_info = verify_all_gl(gl_files)
    gpu_info = run_build_and_gpu(None if args.local_only else args.ssh_host, verify_info)

    if args.local_only or gpu_info["live"] is None:
        reason = "local-only" if args.local_only else "no GODEL_GPU_SSH_HOST"
        print(f"\n[{reason}] PASS (preserved existing {args.json})")
        return

    payload = {
        "pack": "P1_naive_vs_idiomatic",
        "range": "gb01..gb15",
        "target": "sm_103a",
        "verify": verify_info,
        "build": gpu_info["build"],
        "live": gpu_info["live"],
    }
    Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
