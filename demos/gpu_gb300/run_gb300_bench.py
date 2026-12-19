#!/usr/bin/env python3
"""End-to-End Live 4x NVIDIA GB300 (`sm_103`) Verification & Benchmark Runner.

Executes:
  1. `godel fmt --check` on all GPU library, PTX compiler, and GB300 showcase files.
  2. `godel prove --no-cache std/gpu.gl demos/gpu_gb300/kernels.gl` (100% PROVED+GKERNEL).
  3. Compiles `demos/gpu_gb300/kernels.gl` -> PTX ISA 8.8 (`sm_103`) via `godelc/codegen/ptx.gl`.
  4. Compiles `demos/gpu_gb300/main.gl` -> AArch64 ELF64 `.o` via `godel build --emit obj`.
  5. Runs locally (or ships artifacts to `$SSH_HOST` under `$REMOTE_DIR` when `SSH_HOST` is set),
     verifies real `ptxas -arch=sm_103 -O3 -v` hardware register counts and 0 bytes stack/spill on
     every kernel, links `-lcuda -lm`, compiles `demos/gpu_gb300/nvcc_ref.cu` with
     `nvcc -O3 -arch=sm_103 -Xptxas -v`, and runs BOTH live across all 4x NVIDIA GB300 GPUs
     (10 warmup + 50 timed median).
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
SSH_HOST = os.environ.get("SSH_HOST", "").strip()
SSH_CMD = ["ssh", SSH_HOST] if SSH_HOST else []
REMOTE_DIR = os.environ.get("REMOTE_DIR", "~/godel-gb300")
CUDA_BIN = os.environ.get("CUDA_BIN", "/usr/local/cuda/bin")


def run_cmd(cmd: List[str], cwd: Path = ROOT, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        input=stdin_bytes,
        capture_output=True,
    )
    if proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(1)
    return proc


def parse_ptxas_stats(text: str) -> Dict[str, Tuple[int, int, int, int]]:
    """Parse `ptxas -v` output -> {kernel_name: (regs, stack_bytes, spill_stores, spill_loads)}."""
    stats: Dict[str, Tuple[int, int, int, int]] = {}
    cur: str | None = None
    cur_stack = cur_st = cur_ld = -1
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            cur_stack = cur_st = cur_ld = -1
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp and cur is not None:
            cur_stack = int(m_sp.group(1))
            cur_st = int(m_sp.group(2))
            cur_ld = int(m_sp.group(3))
            continue
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_rg and cur is not None:
            stats[cur] = (int(m_rg.group(1)), cur_stack, cur_st, cur_ld)
            cur = None
    return stats


def parse_bench_lines(text: str, prefix: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for line in text.splitlines():
        if not line.startswith(prefix):
            continue
        parts = line.split()[1:]
        kv: Dict[str, str] = {}
        for p in parts:
            if "=" in p:
                k, v = p.split("=", 1)
                kv[k] = v
        kname = kv.pop("kernel")
        out[kname] = {k: float(v) for k, v in kv.items()}
    return out


def main() -> None:
    print("=== [1/5] Format & Formal Verification (`godel fmt --check` + `godel prove --no-cache`) ===")
    run_cmd([GODEL, "fmt", "--check", "std/gpu.gl", "godelc/codegen/ptx.gl", "demos/gpu_gb300/kernels.gl", "demos/gpu_gb300/main.gl"])
    print("  PASS [fmt  ] 4/4 files 100% canonical")

    p_prove = run_cmd([GODEL, "prove", "--no-cache", "std/gpu.gl", "demos/gpu_gb300/kernels.gl"])
    prove_out = p_prove.stdout.decode("utf-8")
    for target in ("std/gpu.gl: PROVED", "demos/gpu_gb300/kernels.gl: PROVED"):
        matches = [ln for ln in prove_out.splitlines() if target in ln]
        assert matches, f"Missing {target} in prove output:\n{prove_out}"
        print(f"  PASS [prove] {matches[-1]}")

    with tempfile.TemporaryDirectory(prefix="godel-gb300-") as td:
        tmpd = Path(td)

        print("\n=== [2/5] Pure-Godel PTX 8.8 (`sm_103`) Compilation & AArch64 Host `.o` Emission ===")
        ptx_cli = tmpd / "ptx-cli"
        run_cmd([GODEL, "build", "tests/gpu_ptx/ptx_cli.gl", "-o", str(ptx_cli)])
        ptx_path = tmpd / "kernels.ptx"
        p_ptx = run_cmd([str(ptx_cli), "demos/gpu_gb300/kernels.gl", "-o", str(ptx_path)])
        ptx_bytes = ptx_path.read_bytes()
        ptx_text = ptx_bytes.decode("utf-8")
        assert ".version 8.8" in ptx_text and ".target sm_103" in ptx_text
        assert ".local" not in ptx_text
        for ln in p_ptx.stdout.decode("utf-8").splitlines():
            print(f"  {ln}")

        obj_path = tmpd / "godel_gb300.o"
        run_cmd([GODEL, "build", "--no-cache", "demos/gpu_gb300/main.gl", "--emit", "obj", "-o", str(obj_path)])
        obj_bytes = obj_path.read_bytes()
        assert b"__extern_c__" not in obj_bytes, "Found trapped __extern_c__ in godel_gb300.o!"
        print(f"  PASS [obj  ] godel_gb300.o ({len(obj_bytes)} B, 0 trapped extern_c)")

        print("\n=== [3/5] Live GB300 `ptxas -arch=sm_103 -O3 -v` Assembly & Spill Audit ===")
        nvcc_src = (ROOT / "demos" / "gpu_gb300" / "nvcc_ref.cu").read_bytes()
        ptxas_bin = f"{CUDA_BIN}/ptxas" if SSH_CMD else (shutil.which("ptxas") or f"{CUDA_BIN}/ptxas")
        nvcc_bin = f"{CUDA_BIN}/nvcc" if SSH_CMD else (shutil.which("nvcc") or f"{CUDA_BIN}/nvcc")

        def run_target(shell_cmd: str, stdin_bytes: bytes | None = None) -> subprocess.CompletedProcess:
            if SSH_CMD:
                return run_cmd(SSH_CMD + [shell_cmd], stdin_bytes=stdin_bytes)
            return run_cmd(["bash", "-lc", shell_cmd], cwd=tmpd, stdin_bytes=stdin_bytes)

        work_dir = REMOTE_DIR if SSH_CMD else shlex.quote(str(tmpd))
        if SSH_CMD:
            run_target(f"mkdir -p {work_dir} && cat > {work_dir}/kernels.ptx", stdin_bytes=ptx_bytes)
            run_target(f"cat > {work_dir}/godel_gb300.o", stdin_bytes=obj_bytes)
            run_target(f"cat > {work_dir}/nvcc_ref.cu", stdin_bytes=nvcc_src)
        else:
            (tmpd / "nvcc_ref.cu").write_bytes(nvcc_src)

        p_ptxas = run_target(
            f"{shlex.quote(ptxas_bin)} -arch=sm_103 -O3 -v {work_dir}/kernels.ptx -o {work_dir}/kernels.cubin 2>&1"
        )
        godel_ptxas = parse_ptxas_stats(p_ptxas.stdout.decode("utf-8"))
        for k, (regs, stk, st, ld) in sorted(godel_ptxas.items()):
            assert stk == 0 and st == 0 and ld == 0, f"Spill detected in {k}: {(regs, stk, st, ld)}"
            print(f"  PASS [ptxas] {k:24s} regs={regs:3d}  stack={stk}B  spill_st={st}B  spill_ld={ld}B")

        print("\n=== [4/5] Live 4x NVIDIA GB300 Execution: Pure-Godel vs `nvcc -O3 -arch=sm_103` ===")
        p_godel = run_target(
            f"cc {work_dir}/godel_gb300.o -lcuda -lm -o {work_dir}/godel_gb300 && cd {work_dir} && ./godel_gb300"
        )
        godel_out = p_godel.stdout.decode("utf-8")
        print(godel_out.strip())

        p_nvcc_build = run_target(
            f"{shlex.quote(nvcc_bin)} -O3 -arch=sm_103 -Xptxas -v {work_dir}/nvcc_ref.cu -o {work_dir}/nvcc_ref 2>&1"
        )
        nvcc_ptxas_raw = parse_ptxas_stats(p_nvcc_build.stdout.decode("utf-8"))
        nvcc_ptxas: Dict[str, Tuple[int, int, int, int]] = {}
        for mangled, val in nvcc_ptxas_raw.items():
            for name in (
                "stream_triad_v4",
                "rmsnorm_residual_4096",
                "softmax_online_4096",
                "gemm_swizzled_4x4",
                "gemm_swizzled_8x8_decomp",
                "gemm_swizzled_8x8",
            ):
                if f"{name}_cu" in mangled and name not in nvcc_ptxas:
                    nvcc_ptxas[name] = val
                    break

        p_nvcc = run_target(f"cd {work_dir} && ./nvcc_ref")
        nvcc_out = p_nvcc.stdout.decode("utf-8")
        print(nvcc_out.strip())

    g_res = parse_bench_lines(godel_out, "GODEL_BENCH")
    n_res = parse_bench_lines(nvcc_out, "NVCC_BENCH")

    for k in ("stream_triad_v4", "rmsnorm_residual_4096", "softmax_online_4096", "gemm_swizzled_4x4", "gemm_swizzled_8x8"):
        assert g_res[k]["max_err"] < 1e-5, f"Accuracy check failed for {k}: {g_res[k]}"

    print("\n=== [5/5] Side-by-Side GB300 Hardware Benchmark Summary (Median of 50 Launches, 10 Warmup) ===")
    print(f"{'Kernel':28s} | {'Godel us':>9s} | {'Godel Perf':>13s} | {'Regs':>4s} | {'nvcc us':>9s} | {'nvcc Perf':>13s} | {'Regs':>4s} | {'Ratio':>7s}")
    print("-" * 107)
    rows_spec = [
        ("stream_triad_v4", "stream_triad_v4", "bw_gbs", "GB/s"),
        ("rmsnorm_residual_4096", "rmsnorm_residual_4096", "bw_gbs", "GB/s"),
        ("softmax_online_4096", "softmax_online_4096", "bw_gbs", "GB/s"),
        ("gemm_swizzled_4x4", "gemm_swizzled_4x4", "tflops", "TFLOP/s"),
        ("gemm_swizzled_8x8", "gemm_swizzled_8x8", "tflops", "TFLOP/s"),
        ("gemm_swizzled_8x8 (vs decomp)", "gemm_swizzled_8x8_decomp", "tflops", "TFLOP/s"),
        ("multi4_stream_triad_v4", "multi4_stream_triad_v4", "agg_tbs", "TB/s"),
        ("multi4_gemm_swizzled_8x8", "multi4_gemm_swizzled_8x8", "agg_tflops", "TFLOP/s"),
    ]
    for label, n_key, metric, unit in rows_spec:
        g_key = "gemm_swizzled_8x8" if label.startswith("gemm_swizzled_8x8") else n_key
        g = g_res[g_key]
        n = n_res[n_key]
        g_reg = godel_ptxas.get(g_key, (0, 0, 0, 0))[0]
        n_reg = nvcc_ptxas.get(n_key, (0, 0, 0, 0))[0]
        ratio = g[metric] / n[metric]
        g_rs = f"{g_reg:4d}" if g_reg else "   -"
        n_rs = f"{n_reg:4d}" if n_reg else "   -"
        print(
            f"{label:28s} | {g['median_us']:9.2f} | {g[metric]:8.2f} {unit:4s} | {g_rs} | "
            f"{n['median_us']:9.2f} | {n[metric]:8.2f} {unit:4s} | {n_rs} | {ratio:6.2f}x"
        )
    print("\nALL LIVE 4x NVIDIA GB300 VERIFICATION & BENCHMARK GATES PASSED (0 SPILLS, 0 OPEN VCs, <1e-5 MAX ERR)!")


if __name__ == "__main__":
    main()
