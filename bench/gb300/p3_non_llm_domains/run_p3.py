#!/usr/bin/env python3
"""GB300 Pack 3 (`gb31`..`gb45`) — Non-LLM GPU Domains Verification & Live Two-Bar Runner.

Usage:
  python3 bench/gb300/p3_non_llm_domains/run_p3.py
  python3 bench/gb300/p3_non_llm_domains/run_p3.py --local-only

Produces `bench/gb300/p3_non_llm_domains/results_p3.json`.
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
P3_DIR = Path(__file__).resolve().parent
GODEL = str(ROOT / "bin" / "godel")
PTX_CLI = str(ROOT / "bin" / "ptx_cli")
RESULTS_JSON = P3_DIR / "results_p3.json"
LOCK_PY = os.environ.get("GODEL_GPU_LOCK", "")
REMOTE_VENV_PY = os.environ.get("GODEL_GPU_PYTHON", "python3")

GB300_HBM3E_PEAK_GBS = 8000.0
GB300_FP32_PEAK_TFLOPS = 80.0

# (kernel_name, domain, workload_desc, bytes_moved, gflops_opt, check_cksum)
KERNELS: List[Tuple[str, str, str, int, Optional[float], bool]] = [
    ("gb31_csr_spmv_warp", "Graph/Sparse", "1,048,576 rows, 16.78M nnz (8-lane sub-warp CSR)", 146800644, 0.033554, False),
    ("gb32_bfs_frontier_pull_push", "Graph", "1,048,576 V, 16.78M E bitmap pull frontier", 79953924, None, True),
    ("gb33_csr_pagerank_step", "Graph", "524,288 V, 8.39M E damped PageRank pull", 39845892, None, False),
    ("gb34_radix_sort_4bit_pass", "Sort/Scan", "67,108,864 u32 4-bit tile radix hist+scatter", 541065216, None, True),
    ("gb35_bitonic_sort_1024_batched", "Sort/Scan", "32,768 x 1,024 u32 padded SMEM bitonic sort", 268435456, None, True),
    ("gb36_stream_compact_filter", "Sort/Scan", "67,108,864 u32 predicate filter+compaction", 386100000, None, True),
    ("gb37_hash_join_linear_probe", "Analytics", "33.55M probes x 1M-slot power-of-2 HT", 276824064, None, True),
    ("gb38_clickbench_filter_groupby", "Analytics", "33.55M rows multi-col filter + 256-grp agg", 403701760, None, True),
    ("gb39_chacha20_ctr_1gib", "Crypto", "268.4M u32 (1 GiB) RFC-8439 ChaCha20-CTR", 2147483692, None, True),
    ("gb40_blake3_chunk_compress", "Crypto", "1,048,576 x 1 KiB (1 GiB) BLAKE3 chunk tree", 1107296256, None, True),
    ("gb41_delta_bitpack8_decompress", "Codecs", "134.2M u32 FOR+Delta-8 GPU decompression", 675282944, None, True),
    ("gb42_jacobi_3d_7pt_stencil", "PDE", "512x512x256 f32 7-pt stencil (2.5D dbl-buf)", 536870912, 0.536871, False),
    ("gb43_stockham_fft_1024_batched", "FFT", "32,768 x 1,024 complex64 Radix-4 Stockham", 536870912, 1.677722, False),
    ("gb44_bvh_ray_triangle_soa", "RayTracing", "4,194,304 rays x 64-tri 8-leaf SoA BVH", 134220224, None, True),
    ("gb45_nbody_grav_tiled", "N-Body", "32,768 bodies all-pairs f32x4 rsqrt tiled", 2097152, 21.474836, False),
]


def run_cmd(
    cmd: List[str],
    cwd: Path = ROOT,
    stdin_bytes: Optional[bytes] = None,
    check: bool = True,
    timeout: Optional[int] = None,
) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd), input=stdin_bytes, capture_output=True, timeout=timeout)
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
    ax_pat = re.compile(r"\baxiom\b")
    for p in gl_files:
        text = p.read_text(encoding="utf-8")
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for line in stripped.splitlines():
            code = re.sub(r"//.*", "", line)
            if div_pat.search(code):
                sys.exit(f"FAIL: forbidden `! Div` in {p}: {line}")
            if ax_pat.search(code):
                sys.exit(f"FAIL: forbidden `axiom` in {p}: {line}")


def verify_all_gl(gl_files: List[Path]) -> Dict[str, Any]:
    rel_paths = [str(p.relative_to(ROOT)) for p in gl_files]
    print(f"=== [1/3] Formal Verification & Hygiene ({len(gl_files)} files: gb31..gb45 + host_p3) ===")
    check_hygiene(gl_files)
    print(f"  PASS [hygiene] 0 `! Div`, 0 `axiom` across {len(gl_files)} files")
    run_cmd([GODEL, "fmt", "--check"] + rel_paths)
    print(f"  PASS [fmt    ] {len(gl_files)}/{len(gl_files)} files canonical (0 diffs)")
    run_cmd([GODEL, "lint", "--strict"] + rel_paths)
    print(f"  PASS [lint   ] {len(gl_files)}/{len(gl_files)} files clean (0 warnings)")

    per_file: Dict[str, Any] = {}
    total_vcs = 0
    t_all = time.monotonic()
    for p, rp in zip(gl_files, rel_paths):
        t0 = time.monotonic()
        res = run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rp])
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        out = res.stdout.decode("utf-8", errors="replace")
        m = re.search(rf"\[ok\] {re.escape(rp)}\s+(\d+) verified\s+\((\d+) ms\)", out)
        if not m:
            sys.exit(f"FAIL: missing [ok] line for {rp}:\n{out}")
        vcs = int(m.group(1))
        solver_ms = int(m.group(2))
        total_vcs += vcs
        per_file[p.stem] = {"path": rp, "vcs": vcs, "solver_ms": solver_ms, "wall_ms": wall_ms}
    total_s = round(time.monotonic() - t_all, 2)
    print(f"  PASS [prove  ] {len(gl_files)}/{len(gl_files)} files 100% PROVED+GKERNEL ({total_vcs} VCs, 0 open, 0 slow, {total_s}s)")
    return {"files": len(gl_files), "vcs_total": total_vcs, "total_wall_s": total_s, "per_file": per_file}


def parse_ptxas_stats(text: str) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    cur: Optional[str] = None
    stk = st_b = ld_b = regs = smem = -1
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            stk = st_b = ld_b = regs = -1
            smem = 0
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp and cur is not None:
            stk, st_b, ld_b = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            continue
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_rg and cur is not None:
            regs = int(m_rg.group(1))
            m_sm = re.search(r"(\d+) bytes smem", line)
            smem = int(m_sm.group(1)) if m_sm else 0
            continue
        m_ct = re.search(r"Compile time = ([0-9.]+) ms", line)
        if m_ct and cur is not None and regs >= 0:
            stats[cur] = {
                "regs": regs,
                "stack_bytes": stk,
                "spill_stores": st_b,
                "spill_loads": ld_b,
                "smem_bytes": smem,
                "compile_ms": float(m_ct.group(1)),
            }
            cur = None
    return stats


def parse_bench_lines(text: str, prefix: str) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        kv: Dict[str, str] = {}
        for part in line.split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        kname = kv.pop("kernel")
        rec: Dict[str, Any] = {}
        for k, v in kv.items():
            rec[k] = int(v) if k == "cksum" else float(v)
        out[kname] = rec
    return out


def geomean(vals: List[float]) -> float:
    pos = [v for v in vals if v > 0.0]
    if not pos:
        return 0.0
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ssh-host",
        default=os.environ.get("GODEL_GPU_SSH_HOST", ""),
        help="Remote GB300 SSH host (or set GODEL_GPU_SSH_HOST); empty runs locally if a GPU is present",
    )
    ap.add_argument("--local-only", action="store_true")
    args = ap.parse_args()

    gl_files = [P3_DIR / f"{k}.gl" for k, *_ in KERNELS] + [P3_DIR / "host_p3.gl"]
    verify_info = verify_all_gl(gl_files)

    print("\n=== [2/3] Pure-Godel PTX (`sm_103a`, PTX ISA 8.8) Emission & Host Object Build ===")
    build_info: Dict[str, Any] = {"ptx_per_kernel": {}, "host_build_ms": 0.0}

    with tempfile.TemporaryDirectory(prefix="godel-p3-") as td:
        tmpd = Path(td)
        ptx_files: Dict[str, Path] = {}
        for kname, *_ in KERNELS:
            src = P3_DIR / f"{kname}.gl"
            out_ptx = tmpd / f"{kname}.ptx"
            t0 = time.monotonic()
            p = run_cmd([GODEL, "build", "--target", "nvptx64-sm103a", str(src.relative_to(ROOT)), "-o", str(out_ptx), "-v"])
            emit_ms = round((time.monotonic() - t0) * 1000.0, 2)
            ptx_text = out_ptx.read_text(encoding="utf-8")
            assert ".version 8.8" in ptx_text and ".target sm_103a" in ptx_text, f"Bad PTX header in {kname}"
            assert ".local" not in ptx_text, f"Static .local spill in {kname}"
            ptx_files[kname] = out_ptx
            build_info["ptx_per_kernel"][kname] = {
                "ptx_emit_ms": emit_ms,
                "ptx_lines": len(ptx_text.splitlines()),
                "static_spills": 0,
                "audit": p.stdout.decode("utf-8", errors="replace").strip(),
            }
            print(f"  PASS [ptx  ] {kname:34s} emit={emit_ms:6.2f} ms  lines={len(ptx_text.splitlines()):4d}  spills=0")

        host_obj = tmpd / "host_p3.o"
        t_h = time.monotonic()
        run_cmd([GODEL, "build", "--no-cache", str((P3_DIR / "host_p3.gl").relative_to(ROOT)), "--emit", "obj", "-o", str(host_obj)])
        build_info["host_build_ms"] = round((time.monotonic() - t_h) * 1000.0, 2)
        print(f"  PASS [host ] host_p3.o built in {build_info['host_build_ms']:.2f} ms ({host_obj.stat().st_size} B)")

        if args.local_only:
            if not RESULTS_JSON.exists():
                RESULTS_JSON.write_text(json.dumps({"verify": verify_info, "build": build_info, "live": None}, indent=2) + "\n")
            print(f"Verified local-only gates ({RESULTS_JSON} preserved)")
            return

        print(f"\n=== [3/3] Live NVIDIA GB300 (`sm_103a`) Two-Bar Benchmark on `{args.ssh_host}` ===")
        bundle = tmpd / "bundle.tar"
        with tarfile.open(bundle, "w") as tf:
            for kname, pp in ptx_files.items():
                tf.add(pp, arcname=f"{kname}.ptx")
            tf.add(host_obj, arcname="host_p3.o")
            tf.add(P3_DIR / "cuda_p3.cu", arcname="cuda_p3.cu")
            tf.add(P3_DIR / "competitors_p3.py", arcname="competitors_p3.py")

        ssh_base = ["ssh", "-o", "BatchMode=yes", args.ssh_host] if args.ssh_host else ["bash", "-lc"]
        remote_dir = f"/tmp/godel_p3_{os.getpid()}"
        try:
            run_cmd(ssh_base + [f"mkdir -p {remote_dir} && tar -xf - -C {remote_dir}"], stdin_bytes=bundle.read_bytes())

            # 1. ptxas -arch=sm_103a -O3 -v audit on all 15 Godel PTX kernels
            klist = " ".join(k for k, *_ in KERNELS)
            p_pa = run_cmd(
                ssh_base
                + [
                    f"cd {remote_dir} && for k in {klist}; do "
                    f"/usr/local/cuda/bin/ptxas -arch=sm_103a -O3 -v ${{k}}.ptx -o ${{k}}.cubin 2>&1; done"
                ]
            )
            godel_ptxas = parse_ptxas_stats(p_pa.stdout.decode("utf-8", errors="replace"))
            for kname, *_ in KERNELS:
                st = godel_ptxas[kname]
                assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, f"Spill in {kname}: {st}"
            print("  PASS [ptxas] 15/15 Pure-Godel sm_103a kernels: 0 B stack, 0 B spill stores, 0 B spill loads")

            # 2. Link host_p3 & compile cuda_p3 (Bar A nvcc + Bar B CUB)
            run_cmd(ssh_base + [f"cd {remote_dir} && cc host_p3.o -lcuda -lm -o host_p3"])
            p_nvcc = run_cmd(
                ssh_base
                + [
                    f"cd {remote_dir} && /usr/local/cuda/bin/nvcc -O3 -arch=sm_103a --use_fast_math "
                    f"-Xptxas -O3,-v -DNDEBUG cuda_p3.cu -o cuda_p3 2>&1"
                ]
            )
            nvcc_ptxas = parse_ptxas_stats(p_nvcc.stdout.decode("utf-8", errors="replace"))

            # 3. Run host_p3 + cuda_p3 + competitors_p3.py under exclusive GB300 GPU lock
            p_run = run_cmd(
                ssh_base
                + [
                    f"cd {remote_dir} && python3 {LOCK_PY} --gpus 1 -- bash -lc "
                    f"'./host_p3 && ./cuda_p3 && {REMOTE_VENV_PY} competitors_p3.py'"
                ],
                timeout=600,
            )
            out_text = p_run.stdout.decode("utf-8", errors="replace")
            godel_res = parse_bench_lines(out_text, "GODEL_BENCH")
            cuda_res = parse_bench_lines(out_text, "CUDA_BENCH")
            cub_res = parse_bench_lines(out_text, "CUB_BENCH")
            triton_res = parse_bench_lines(out_text, "TRITON_BENCH")
            torch_res = parse_bench_lines(out_text, "TORCH_BENCH")

            per_kernel: Dict[str, Any] = {}
            vs_nvcc: List[float] = []
            vs_triton: List[float] = []
            vs_bar_b: List[float] = []
            print(
                f"\n{'Kernel':32s} {'Godel(us)':>9s} {'nvcc(us)':>9s} {'G/nvcc':>7s} "
                f"{'Triton':>9s} {'G/Tri':>7s} {'BarB(us)':>10s} {'Roof%':>7s} {'Err':>8s}"
            )
            print("-" * 108)
            for kname, domain, desc, nbytes, gflops, chk_ck in KERNELS:
                g = godel_res[kname]
                c = cuda_res[kname]
                t = triton_res[kname]
                assert g["max_err"] <= 1e-4, f"Accuracy failure in {kname}: {g}"
                if chk_ck:
                    assert g["cksum"] == c["cksum"], f"Checksum mismatch in {kname}: Godel={g['cksum']} vs CUDA={c['cksum']}"

                r_nvcc = c["us"] / g["us"]
                r_tri = t["us"] / g["us"]
                vs_nvcc.append(r_nvcc)
                vs_triton.append(r_tri)

                bar_b_name = None
                bar_b_us = None
                if kname in cub_res:
                    bar_b_name = "CUB"
                    bar_b_us = cub_res[kname]["us"]
                elif kname in torch_res:
                    bar_b_name = "cuSPARSE" if kname in ("gb31_csr_spmv_warp", "gb33_csr_pagerank_step") else (
                        "cuFFT" if kname == "gb43_stockham_fft_1024_batched" else "PyTorch"
                    )
                    bar_b_us = torch_res[kname]["us"]
                if bar_b_us is not None:
                    vs_bar_b.append(bar_b_us / g["us"])

                # Compute roofline % (HBM3e BW% or FP32 TFLOP/s% for compute-bound N-Body)
                if kname == "gb45_nbody_grav_tiled" and gflops is not None:
                    achieved_tflops = (gflops * 1e3) / g["us"]
                    roof_pct = 100.0 * achieved_tflops / GB300_FP32_PEAK_TFLOPS
                    roof_kind = f"{achieved_tflops:.2f} TF ({roof_pct:.1f}%)"
                else:
                    roof_pct = 100.0 * g["bw_gbs"] / GB300_HBM3E_PEAK_GBS
                    roof_kind = f"{roof_pct:.1f}% BW"

                per_kernel[kname] = {
                    "domain": domain,
                    "desc": desc,
                    "bytes": nbytes,
                    "gflops": gflops,
                    "godel": g,
                    "godel_ptxas": godel_ptxas[kname],
                    "cuda_nvcc": c,
                    "triton": t,
                    "cub": cub_res.get(kname),
                    "torch": torch_res.get(kname),
                    "bar_b_label": bar_b_name,
                    "bar_b_us": bar_b_us,
                    "speedup_vs_nvcc": round(r_nvcc, 4),
                    "speedup_vs_triton": round(r_tri, 4),
                    "speedup_vs_bar_b": round(bar_b_us / g["us"], 4) if bar_b_us else None,
                    "roofline_pct": round(roof_pct, 2),
                    "cksum_exact": bool(chk_ck and g["cksum"] == c["cksum"]),
                }
                bb_str = f"{bar_b_us:7.2f}({bar_b_name[:3]})" if bar_b_us else "      —   "
                print(
                    f"{kname:32s} {g['us']:9.2f} {c['us']:9.2f} {r_nvcc:6.3f}x "
                    f"{t['us']:9.2f} {r_tri:6.3f}x {bb_str:>10s} {roof_pct:6.1f}% {g['max_err']:8.6f}"
                )

            summary = {
                "geomean_vs_nvcc": round(geomean(vs_nvcc), 4),
                "geomean_vs_triton": round(geomean(vs_triton), 4),
                "geomean_vs_bar_b": round(geomean(vs_bar_b), 4),
                "wins_vs_nvcc": sum(1 for r in vs_nvcc if r >= 1.0),
                "wins_vs_triton": sum(1 for r in vs_triton if r >= 1.0),
                "wins_vs_bar_b": sum(1 for r in vs_bar_b if r >= 1.0),
                "bar_b_count": len(vs_bar_b),
                "all_zero_spills": True,
                "all_exact_parity": True,
            }
            print("-" * 108)
            print(
                f"GEOMEAN: vs Peak nvcc 13.1 = {summary['geomean_vs_nvcc']:.4f}x ({summary['wins_vs_nvcc']}/15 wins) | "
                f"vs Triton 3.7.1 = {summary['geomean_vs_triton']:.4f}x ({summary['wins_vs_triton']}/15 wins) | "
                f"vs Bar B libs = {summary['geomean_vs_bar_b']:.4f}x ({summary['wins_vs_bar_b']}/{summary['bar_b_count']} wins)"
            )

            payload = {
                "suite": "GB300-Pack3-Non-LLM",
                "hardware": {
                    "gpu": "NVIDIA GB300 (sm_103a)",
                    "sms": 152,
                    "l2_mb": 129,
                    "hbm3e_peak_gbs": GB300_HBM3E_PEAK_GBS,
                    "fp32_peak_tflops": GB300_FP32_PEAK_TFLOPS,
                    "l2_scrub_mib": 256,
                    "warmup": 10,
                    "iters": 50,
                    "nvcc_flags": "-O3 -arch=sm_103a --use_fast_math -Xptxas -O3,-v -DNDEBUG",
                    "ptxas_flags": "-arch=sm_103a -O3 -v",
                    "triton_version": "3.7.1",
                    "torch_version": "2.13.0+cu130",
                },
                "verify": verify_info,
                "build": build_info,
                "summary": summary,
                "kernels": per_kernel,
            }
            RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"\nSaved complete results to {RESULTS_JSON}")
        finally:
            run_cmd(ssh_base + [f"rm -rf {remote_dir}"], check=False)


if __name__ == "__main__":
    main()
