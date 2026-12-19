#!/usr/bin/env python3
"""Task O12_gpu Verification & Live 4x NVIDIA GB300 Benchmark Runner.

Tests and benchmarks all four O12_gpu Blackwell sm_103 / sm_103a frontiers:
  1. Automatic 128-bit `.v4` Global Memory Load/Store Vectorization (`opt_autovec_v4_pass`)
  2. Native Blackwell Hardware Instructions (`tanh.approx.f32`, `sqrt.approx.f32`,
     `lg2.approx.ftz.f32`, `ex2.approx.ftz.f32`, `cvt.rn.satfinite.e2m1x2.f32`,
     `cvt.rn.f16x2.e2m1x2` with dedup)
  3. Cross-Kernel Producer-Consumer Megakernel Fusion (`@[gpu_fuse]` + `@[gpu_device]`)
  4. Verified Blackwell Tensor Core Warp `mma.sync` GEMM (`2048x2048x2048` BF16 & TF32)

Usage:
  python3 tests/opt_o12_gpu_fusion_mma/run_tests.py --godel ./bin/godel [--gpu-ssh <host>]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
DIR = Path(__file__).resolve().parent


def run_cmd(
    cmd: List[str],
    cwd: Path = ROOT,
    stdin_bytes: Optional[bytes] = None,
    check: bool = True,
) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(cwd), input=stdin_bytes, capture_output=True)
    if check and proc.returncode != 0:
        print(f"FAIL (exit {proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if proc.stdout:
            print(proc.stdout.decode("utf-8", errors="replace"), file=sys.stderr)
        if proc.stderr:
            print(proc.stderr.decode("utf-8", errors="replace"), file=sys.stderr)
        sys.exit(1)
    return proc


def parse_ptxas_stats(text: str) -> Dict[str, Tuple[int, int, int, int]]:
    stats: Dict[str, Tuple[int, int, int, int]] = {}
    cur: Optional[str] = None
    stk = st_b = ld_b = regs = -1
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            stk = st_b = ld_b = regs = -1
            continue
        m_sp = re.search(
            r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
            line,
        )
        if m_sp and cur is not None:
            stk, st_b, ld_b = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            continue
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_rg and cur is not None:
            regs = int(m_rg.group(1))
            stats[cur] = (regs, stk, st_b, ld_b)
            cur = None
    return stats


def parse_bench(text: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for line in text.splitlines():
        if not line.startswith("O12_BENCH "):
            continue
        kv: Dict[str, str] = {}
        for part in line.split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        name = kv.pop("test")
        out[name] = {k: float(v) for k, v in kv.items()}
    return out


def extract_kernel_ptx(full_ptx: str, kname: str) -> str:
    m = re.search(rf"\.visible\s+\.entry\s+{re.escape(kname)}\b[\s\S]*?\n\}}", full_ptx)
    assert m is not None, f"Kernel {kname} not found in PTX"
    return m.group(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=str(ROOT / "bin" / "godel"))
    ap.add_argument(
        "--gpu-ssh",
        default=os.environ.get("GODEL_GPU_SSH_HOST", ""),
        help="Remote GB300 SSH host (or set GODEL_GPU_SSH_HOST); empty uses local GPU if present",
    )
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--write-json", default="")
    args = ap.parse_args()

    godel = str(Path(args.godel).resolve())
    modules = [
        ("kernels_autovec_math", "sm_103"),
        ("kernel_e2m1_sm103a", "sm_103a"),
        ("kernels_fusion", "sm_103"),
        ("kernels_mma_gemm", "sm_103"),
    ]

    # 1. Verify all 4 kernel modules formally with gkernel
    gl_files = [str((DIR / f"{m}.gl").relative_to(ROOT)) for m, _ in modules]
    run_cmd([godel, "prove", "--no-cache"] + gl_files)
    print("PASS [prove  ] 4/4 O12 kernel modules PROVED+GKERNEL (0 open)")

    with tempfile.TemporaryDirectory(prefix="o12-gpu-") as td:
        tmpd = Path(td)
        ptx_cli = tmpd / "ptx_cli"
        run_cmd([godel, "build", "--no-cache", "tests/gpu_ptx/ptx_cli.gl", "-o", str(ptx_cli)])

        ptx_paths: Dict[str, Path] = {}
        ptx_texts: Dict[str, str] = {}
        for m, arch in modules:
            out_p = tmpd / f"{m}.ptx"
            run_cmd([str(ptx_cli), str((DIR / f"{m}.gl").relative_to(ROOT)), "-o", str(out_p)])
            txt = out_p.read_text(encoding="utf-8")
            assert f".target {arch}" in txt, f"Expected .target {arch} in {m}"
            assert ".local" not in txt, f"Static spill in {m}"
            ptx_paths[m] = out_p
            ptx_texts[m] = txt

        # Static PTX assertions for all 4 O12 pillars
        k_saxpy = extract_kernel_ptx(ptx_texts["kernels_autovec_math"], "autovec_saxpy_v4")
        assert k_saxpy.count("ld.global.nc.v4.f32") == 2, f"Expected 2 auto-.v4 loads:\n{k_saxpy}"
        assert k_saxpy.count("st.global.v4.f32") == 1, f"Expected 1 auto-.v4 store:\n{k_saxpy}"
        assert "ld.global.nc.f32" not in k_saxpy and "st.global.f32" not in k_saxpy

        k_math = extract_kernel_ptx(ptx_texts["kernels_autovec_math"], "blackwell_math_showcase")
        for ins in ("tanh.approx.f32", "sqrt.approx.f32", "lg2.approx.ftz.f32", "ex2.approx.ftz.f32"):
            assert k_math.count(ins) == 4, f"Expected 4x {ins} in blackwell_math_showcase"

        k_e2m1 = extract_kernel_ptx(ptx_texts["kernel_e2m1_sm103a"], "blackwell_nvfp4_e2m1_roundtrip")
        assert k_e2m1.count("cvt.rn.satfinite.e2m1x2.f32") == 4
        assert k_e2m1.count("cvt.rn.f16x2.e2m1x2") == 4  # deduplicated from 8 -> 4!

        k_fused = extract_kernel_ptx(ptx_texts["kernels_fusion"], "fused_rmsnorm_softcap")
        assert "tmp_ptr" not in k_fused, "Intermediate tmp_ptr was not eliminated!"
        assert k_fused.count("tanh.approx.f32") == 16
        assert k_fused.count("ld.global.") == 12
        assert k_fused.count("st.global.") == 4

        k_efused = extract_kernel_ptx(ptx_texts["kernels_fusion"], "fused_affine_softcap")
        assert "tmp_ptr" not in k_efused, "Intermediate tmp_ptr was not eliminated in elem fusion!"
        assert k_efused.count("tanh.approx.f32") == 4
        assert k_efused.count("ld.global.") == 1
        assert k_efused.count("st.global.") == 1

        k_bf16 = extract_kernel_ptx(ptx_texts["kernels_mma_gemm"], "gemm_mma_bf16_2048")
        k_tf32 = extract_kernel_ptx(ptx_texts["kernels_mma_gemm"], "gemm_mma_tf32_2048")
        assert k_bf16.count("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32") == 32
        assert k_tf32.count("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32") == 32
        assert k_tf32.count("cvt.rna.tf32.f32") == 32
        print("PASS [ptx    ] Static PTX verified: auto-.v4 (2 ld + 1 st), sm_103/103a math/e2m1, 0-tmp fusion, 32x mma.sync BF16 & TF32")

        if args.local_only:
            return

        has_local_gpu = (
            not args.gpu_ssh
            and shutil.which("nvidia-smi") is not None
            and run_cmd(["nvidia-smi", "-L"], check=False).returncode == 0
        )
        if not args.gpu_ssh and not has_local_gpu:
            print("SKIP [gpu    ] No local NVIDIA GPU and GODEL_GPU_SSH_HOST/--gpu-ssh not set; static PTX gates passed.")
            return

        if args.gpu_ssh:
            ssh_cmd = ["ssh", "-o", "BatchMode=yes", args.gpu_ssh]
            probe = run_cmd(ssh_cmd + ["echo OK"], check=False)
            if probe.returncode != 0 or b"OK" not in probe.stdout:
                print(f"SKIP [gpu    ] Remote GPU host `{args.gpu_ssh}` unreachable; static PTX gates passed.")
                return
        else:
            ssh_cmd = ["bash", "-lc"]

        bundle = tmpd / "o12_bundle.tar"
        with tarfile.open(bundle, "w") as tf:
            for m, _ in modules:
                tf.add(ptx_paths[m], arcname=f"{m}.ptx")
            tf.add(DIR / "bench_o12_gb300.cu", arcname="bench_o12_gb300.cu")

        remote_dir = f"/tmp/o12_gpu_{os.getpid()}"
        try:
            run_cmd(
                ssh_cmd + [f"mkdir -p {remote_dir} && tar -xf - -C {remote_dir}"],
                stdin_bytes=bundle.read_bytes(),
            )
            pa_cmds = " && ".join(
                f"/usr/local/cuda/bin/ptxas -arch={arch} -O3 -v {m}.ptx -o {m}.cubin 2>&1"
                for m, arch in modules
            )
            p_pa = run_cmd(ssh_cmd + [f"cd {remote_dir} && {pa_cmds}"])
            ptxas_stats = parse_ptxas_stats(p_pa.stdout.decode("utf-8", errors="replace"))
            expected_kernels = [
                "autovec_saxpy_v4",
                "blackwell_math_showcase",
                "blackwell_nvfp4_e2m1_roundtrip",
                "prod_rmsnorm",
                "cons_bias_softcap",
                "fused_rmsnorm_softcap",
                "prod_affine_elem",
                "cons_softcap_elem",
                "fused_affine_softcap",
                "gemm_mma_bf16_2048",
                "gemm_mma_tf32_2048",
            ]
            for kn in expected_kernels:
                regs, stk, st_b, ld_b = ptxas_stats[kn]
                assert stk == 0 and st_b == 0 and ld_b == 0, f"Spill in {kn}: {ptxas_stats[kn]}"
            print("PASS [ptxas  ] 8/8 kernels assembled on GB300 (sm_103 / sm_103a) with 0 B spills:")
            for kn in expected_kernels:
                print(f"    {kn:34s} regs={ptxas_stats[kn][0]:3d}  spills=0 B")

            run_cmd(
                ssh_cmd
                + [
                    f"cd {remote_dir} && /usr/local/cuda/bin/nvcc -O3 -arch=sm_103 "
                    f"bench_o12_gb300.cu -lcuda -o bench_o12_gb300"
                ]
            )
            p_run = run_cmd(ssh_cmd + [f"cd {remote_dir} && ./bench_o12_gb300"])
            out_txt = p_run.stdout.decode("utf-8", errors="replace")
            print("\n=== LIVE 4x NVIDIA GB300 O12_GPU SHOWCASE RESULTS ===")
            print(out_txt.strip())
            res = parse_bench(out_txt)

            assert res["autovec_saxpy_v4"]["max_err"] <= 1e-5
            assert res["blackwell_math_sm103"]["max_err"] <= 1e-4
            assert res["nvfp4_e2m1_sm103a"]["max_err"] == 0.0
            assert res["megakernel_fusion"]["err_vs_unf"] <= 1e-5
            assert res["megakernel_fusion"]["err_vs_nvcc"] <= 1e-4
            assert res["megakernel_fusion"]["speedup_vs_nvcc"] >= 1.5
            assert res["elem_megakernel_fusion"]["err_vs_unf"] <= 1e-5
            assert res["elem_megakernel_fusion"]["err_vs_nvcc"] <= 1e-4
            assert res["elem_megakernel_fusion"]["speedup_vs_nvcc"] >= 1.8
            assert res["mma_bf16_2048"]["max_err"] <= 1e-3
            assert res["mma_tf32_2048"]["max_err"] <= 1e-3
            print("PASS [gb300  ] All 5 live GB300 benchmarks verified for accuracy & performance!")

            if args.write_json:
                out_j = Path(args.write_json)
                out_j.parent.mkdir(parents=True, exist_ok=True)
                out_j.write_text(
                    json.dumps(
                        {
                            "host": args.gpu_ssh,
                            "ptxas": {k: {"regs": v[0], "spills_b": v[1] + v[2] + v[3]} for k, v in ptxas_stats.items()},
                            "benchmarks": res,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(f"Wrote {out_j}")
        finally:
            run_cmd(ssh_cmd + [f"rm -rf {remote_dir}"], check=False)


if __name__ == "__main__":
    main()
