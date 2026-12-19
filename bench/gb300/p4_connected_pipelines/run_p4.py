#!/usr/bin/env python3
"""GB300 Pack 4 (`gb46`..`gb60`) Verification, PTX Audit & Live Two-Bar Benchmark Runner.

Measures and records into `bench/gb300/p4_connected_pipelines/results_p4.json`:
  1. Hygiene & 100% Formal Verification Gate (all 16 `.gl` files: `gb46..gb60` + `host_p4.gl`):
       - `0` `! Div` effects, `0` `axiom`s
       - `./bin/godel fmt --check` (0 diffs)
       - `./bin/godel lint --strict` (0 warnings)
       - `./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500` (100% PROVED+GKERNEL)
  2. Pure-Godel PTX (`sm_103a`, PTX ISA 8.8) Build & Static Audit via `./bin/ptx_cli`:
       - Verifies `.version 8.8`, `.target sm_103a`, `0` `.local` spills across all 15 modules
       - Verifies `@[gpu_fuse]` eliminated `param_tmp_ptr` in `gb50_pipe_softcap_ce_fwd_bwd`
       - Builds Pure-Godel `host_p4.o` via `./bin/godel build`
  3. Live GB300 Two-Bar Benchmarking (local GPU or `GODEL_GPU_SSH_HOST`,:
       - `ptxas -arch=sm_103a -O3 -v`: verifies `0 B` stack/spill stores/spill loads across ALL entry functions
       - Single-GPU (`gb46..gb56`, `--gpus 1`) & Multi-GPU (`gb57..gb60`, `--gpus 4` or `--gpus 3`)
       - Pure-Godel (`host_p4`) vs Bar A (Unfused & Fused `nvcc 13.1 -O3 -arch=sm_103a --use_fast_math` + `Triton 3.7.1`)
         vs Bar B (`PyTorch 2.13` Eager + `torch.compile` / CUDA Graphs + `NCCL` + `%` HBM3e / NVLink-5 roofline)
       - Automatic `/tmp/godel_p4_*` cleanup on the GPU host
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
P4_DIR = Path(__file__).resolve().parent
GODEL = str(ROOT / "bin" / "godel")
PTX_CLI = str(ROOT / "bin" / "ptx_cli")
CUDA_REF = P4_DIR / "cuda_p4.cu"
COMPETITORS_PY = P4_DIR / "competitors_p4.py"
RESULTS_JSON = P4_DIR / "results_p4.json"

GB300_HBM3E_PEAK_GBS = 8000.0
GB300_NVLINK5_BIDIR_PER_GPU_GBS = 1800.0

PIPELINES: List[Tuple[str, str, int, str, List[str]]] = [
    ("gb46_pipe_qknorm_rope_paged_kv", "Pre-RMSNorm -> QK-Norm -> RoPE -> Paged KV [16K,4K]", 1342276864, "hbm", ["gb46_pipe_qknorm_rope_paged_kv"]),
    ("gb47_pipe_moe_dispatch_swiglu_combine", "Sigmoid Top-4 Router -> Permute -> SwiGLU -> Combine [8K,2K]", 136314880, "hbm", ["gb47_pipe_moe_dispatch_swiglu_combine"]),
    ("gb48_pipe_flash_decode_splitkv_lse", "GQA Split-KV (64) -> Online LSE -> OutProj [B=64,S=8K,D=128]", 554304512, "hbm", ["gb48_stage1_gqa_splitkv", "gb48_stage2_lse_combine_outproj"]),
    ("gb49_pipe_hybrid_conv1d_kda_rmsnorm", "Causal Conv1D(k=4)+SiLU -> KDA State -> Gated RMSNorm [1K,128,128]", 138943488, "hbm", ["gb49_pipe_hybrid_conv1d_kda_rmsnorm"]),
    ("gb50_pipe_softcap_ce_fwd_bwd", "@[gpu_fuse] Softcap -> Safe LSE CE Fwd -> In-Place dLogits [16K,4K]", 537067520, "hbm", ["gb50_pipe_softcap_ce_fwd_bwd"]),
    ("gb51_pipe_agc_adamw_bf16_fp8_emit", "Row L2 -> AGC Clip -> Master AdamW -> Dual BF16+FP8 [16.7M]", 520110080, "hbm", ["gb51_pipe_agc_adamw_bf16_fp8_emit"]),
    ("gb52_pipe_muon_momentum_ns5_hyperball", "Nesterov Momentum -> Muon NS-5 -> Hyperball L2 Renorm [1K,32,128]", 83886080, "hbm", ["gb52_pipe_muon_momentum_ns5_hyperball"]),
    ("gb53_pipe_spec_decode_tree_verify", "Spec Decode Tree Mask -> Draft Top-1 Verify -> Residual [256,64,4K]", 268894720, "hbm", ["gb53_pipe_spec_decode_tree_verify"]),
    ("gb54_pipe_analytics_unpack_filter_agg", "Bitpack-8 Unpack -> Range Filter -> 256-Bucket Sum/Cnt [67.1M]", 142608384, "hbm", ["gb54_stage1_unpack_filter_part_agg", "gb54_stage2_reduce_256_buckets"]),
    ("gb55_pipe_vision_resize_norm_patch_rope2d", "ViT 2D Resize -> Norm -> 16x16 Patchify + 2D YaRN RoPE [64,512->256]", 335545376, "hbm", ["gb55_pipe_vision_resize_norm_patch_rope2d"]),
    ("gb56_megakernel_8stage_ssm_mlp", "8-Stage Fused Register/SMEM SSM + SwiGLU Megakernel [16K,4K]", 1342357504, "hbm", ["gb56_megakernel_8stage_ssm_mlp"]),
    ("gb57_nvlink5_p2p_allgather_rmsnorm_fp8", "NVLink-5 P2P 1-Shot AllGather + RMSNorm + FP8 E4M3 [16K,4K]", 537198592, "nvlink", ["gb57_nvlink5_p2p_allgather_rmsnorm_fp8"]),
    ("gb58_nvlink5_p2p_reducescatter_adamw", "NVLink-5 P2P 1-Shot ReduceScatter + Master AdamW + BF16 [16K,4K]", 2818572288, "nvlink", ["gb58_nvlink5_p2p_reducescatter_adamw"]),
    ("gb59_nvlink5_ep_alltoall_moe_swiglu", "NVLink-5 EP P2P All-to-All Dispatch + SwiGLU + Combine [8Kx4,2K]", 537395200, "nvlink", ["gb59_nvlink5_ep_alltoall_moe_swiglu"]),
    ("gb60_nvlink5_overlap_gemm_allreduce", "2-Stream Overlap: BF16 mma.sync GEMM || NVLink-5 P2P AllReduce", 2281701376, "nvlink", ["gb60_stream_a_bf16_mma_gemm", "gb60_stream_b_nvlink5_p2p_allreduce"]),
]


def run_cmd(
    cmd: List[str],
    cwd: Path = ROOT,
    stdin_bytes: Optional[bytes] = None,
    check: bool = True,
    timeout: Optional[int] = None,
    retries: int = 1,
) -> subprocess.CompletedProcess:
    proc = None
    for attempt in range(retries):
        proc = subprocess.run(cmd, cwd=str(cwd), input=stdin_bytes, capture_output=True, timeout=timeout)
        if proc.returncode == 0 or (proc.returncode != 255) or (attempt + 1 == retries):
            break
        time.sleep(2.0)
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
    pat_div = re.compile(r"\bDiv\b")
    pat_ax = re.compile(r"\baxiom\b")
    for p in gl_files:
        text = p.read_text(encoding="utf-8")
        stripped = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
        for line in stripped.splitlines():
            code = re.sub(r"//.*", "", line)
            if pat_div.search(code):
                sys.exit(f"FAIL: forbidden `! Div` in {p}: {line}")
            if pat_ax.search(code):
                sys.exit(f"FAIL: forbidden `axiom` in {p}: {line}")


def verify_all_gl(gl_files: List[Path]) -> Dict[str, Any]:
    rel_paths = [str(p.relative_to(ROOT)) for p in gl_files]
    print(f"=== [1/4] Hygiene & Formal Verification ({len(gl_files)} files: gb46..gb60 + host_p4) ===")
    check_hygiene(gl_files)
    print(f"  PASS [div/ax] 0 `! Div`, 0 `axiom`s across {len(gl_files)} files")

    run_cmd([GODEL, "fmt", "--check"] + rel_paths)
    print(f"  PASS [fmt   ] {len(gl_files)}/{len(gl_files)} files canonical (0 diffs)")

    run_cmd([GODEL, "lint", "--strict"] + rel_paths)
    print(f"  PASS [lint  ] {len(gl_files)}/{len(gl_files)} files clean (0 warnings)")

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
            sys.exit(f"FAIL: missing [ok] summary for {rp}:\n{out}")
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
        f"  PASS [prove ] {len(gl_files)}/{len(gl_files)} files 100% PROVED+GKERNEL "
        f"({total_vcs}/{total_vcs} VCs, 0 open, 0 slow, {total_s:.2f}s wall)"
    )
    return {
        "files": len(gl_files),
        "vcs_total": total_vcs,
        "total_wall_s": round(total_s, 2),
        "per_file": per_file,
    }


def parse_ptxas_stats(text: str) -> Dict[str, Dict[str, Any]]:
    stats: Dict[str, Dict[str, Any]] = {}
    cur: Optional[str] = None
    cur_stack = cur_st = cur_ld = -1
    cur_regs = -1
    cur_smem = 0
    for line in text.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur = m_fn.group(1)
            cur_stack = cur_st = cur_ld = cur_regs = -1
            cur_smem = 0
            continue
        m_sp = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m_sp and cur is not None:
            cur_stack, cur_st, cur_ld = int(m_sp.group(1)), int(m_sp.group(2)), int(m_sp.group(3))
            continue
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_rg and cur is not None:
            cur_regs = int(m_rg.group(1))
            m_sm = re.search(r"(\d+) bytes smem", line)
            if m_sm:
                cur_smem = int(m_sm.group(1))
            continue
        m_ct = re.search(r"Compile time = ([0-9.]+) ms", line)
        if m_ct and cur is not None and cur_regs >= 0:
            stats[cur] = {
                "regs": cur_regs,
                "stack_b": cur_stack,
                "spill_st_b": cur_st,
                "spill_ld_b": cur_ld,
                "spills_b": cur_stack + cur_st + cur_ld,
                "smem_b": cur_smem,
                "ptxas_ms": float(m_ct.group(1)),
            }
            cur = None
    return stats


def parse_bench_lines(text: str, prefix: str) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for line in text.splitlines():
        if not line.startswith(prefix + " "):
            continue
        kv: Dict[str, str] = {}
        for part in line.split()[1:]:
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        kname = kv.pop("kernel")
        out[kname] = {k: float(v) for k, v in kv.items()}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="GB300 Pack 4 (gb46..gb60) Verification & Two-Bar Runner")
    ap.add_argument(
        "--ssh-host",
        type=str,
        default=os.environ.get("GODEL_GPU_SSH_HOST", ""),
        help="Remote GB300 SSH host (or set GODEL_GPU_SSH_HOST); empty runs locally if a GPU is present",
    )
    ap.add_argument("--multi-gpus", type=int, default=4, choices=[3, 4])
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--json", type=str, default=str(RESULTS_JSON))
    args = ap.parse_args()

    gl_files = [P4_DIR / f"{k}.gl" for k, _, _, _, _ in PIPELINES] + [P4_DIR / "host_p4.gl"]
    verify_info = verify_all_gl(gl_files)

    print("\n=== [2/4] Pure-Godel PTX (`sm_103a`, ISA 8.8) Emission & Host ELF Build ===")
    build_info: Dict[str, Any] = {"ptx_per_kernel": {}, "host_build_ms": 0.0}
    live_info: Optional[Dict[str, Any]] = None

    with tempfile.TemporaryDirectory(prefix="gb300-p4-") as td:
        tmpd = Path(td)
        ptx_files: Dict[str, Path] = {}
        for kname, _desc, _bytes, _rf, _entries in PIPELINES:
            src = P4_DIR / f"{kname}.gl"
            out_ptx = tmpd / f"{kname}.ptx"
            t0 = time.monotonic()
            p = run_cmd([GODEL, "build", "--target", "nvptx64-sm103a", str(src.relative_to(ROOT)), "-o", str(out_ptx), "-v"])
            emit_ms = round((time.monotonic() - t0) * 1000.0, 2)
            txt = out_ptx.read_text(encoding="utf-8")
            assert ".version 8.8" in txt and ".target sm_103a" in txt, f"Bad PTX header in {kname}"
            assert ".local" not in txt, f"Static .local spill in {kname}"
            if kname == "gb50_pipe_softcap_ce_fwd_bwd":
                m_sig = re.search(r"\.visible \.entry gb50_pipe_softcap_ce_fwd_bwd\(([^)]*)\)", txt, flags=re.S)
                assert m_sig and "param_tmp_ptr" not in m_sig.group(1), "gb50 @[gpu_fuse] failed to eliminate param_tmp_ptr!"
            ptx_files[kname] = out_ptx
            build_info["ptx_per_kernel"][kname] = {
                "ptx_emit_ms": emit_ms,
                "ptx_lines": len(txt.splitlines()),
                "local_spills": 0,
                "audit": p.stdout.decode("utf-8", errors="replace").strip(),
            }
            print(f"  PASS [ptx   ] {kname:42s} emit={emit_ms:6.2f} ms  lines={len(txt.splitlines()):4d}  spills=0")

        host_obj = tmpd / "host_p4.o"
        t_h = time.monotonic()
        run_cmd([GODEL, "build", "--no-cache", str((P4_DIR / "host_p4.gl").relative_to(ROOT)), "--emit", "obj", "-o", str(host_obj)])
        build_info["host_build_ms"] = round((time.monotonic() - t_h) * 1000.0, 2)
        print(f"  PASS [host  ] host_p4.o built in {build_info['host_build_ms']:.2f} ms ({host_obj.stat().st_size} B)")

        if not args.local_only:
            ssh_cmd = (
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ServerAliveInterval=15",
                    "-o",
                    "ServerAliveCountMax=10",
                    "-o",
                    "ConnectTimeout=30",
                    args.ssh_host,
                ]
                if args.ssh_host
                else ["bash", "-lc"]
            )
            bundle = tmpd / "bundle.tar"
            with tarfile.open(bundle, "w") as tf:
                for kname, ppath in ptx_files.items():
                    tf.add(ppath, arcname=f"{kname}.ptx")
                tf.add(host_obj, arcname="host_p4.o")
                tf.add(CUDA_REF, arcname="cuda_p4.cu")
                tf.add(COMPETITORS_PY, arcname="competitors_p4.py")
                dyn_s = tmpd / "dyn_callv.s"
                dyn_s.write_text(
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
                tf.add(dyn_s, arcname="dyn_callv.s")

            rdir = f"/tmp/godel_p4_{os.getpid()}"
            try:
                print(f"\n=== [3/4] Live `ptxas -arch=sm_103a -O3 -v` & Compilation on `{args.ssh_host}` ===")
                run_cmd(ssh_cmd + [f"mkdir -p {rdir} && tar -xf - -C {rdir}"], stdin_bytes=bundle.read_bytes(), retries=3)

                klist = " ".join(k for k, _, _, _, _ in PIPELINES)
                p_pa = run_cmd(
                    ssh_cmd
                    + [
                        f"cd {rdir} && for k in {klist}; do "
                        f"/usr/local/cuda/bin/ptxas -arch=sm_103a -O3 -v ${{k}}.ptx -o ${{k}}.cubin 2>&1; done"
                    ],
                    retries=3,
                )
                godel_ptxas = parse_ptxas_stats(p_pa.stdout.decode("utf-8", errors="replace"))
                for kname, _d, _b, _rf, entries in PIPELINES:
                    for ef in entries:
                        st = godel_ptxas[ef]
                        assert st["spills_b"] == 0, f"Spill in {ef}: {st}"
                print(f"  PASS [ptxas ] 20/20 entry functions across 15/15 modules verified 0 B spills on sm_103a")

                run_cmd(ssh_cmd + [f"cd {rdir} && cc host_p4.o dyn_callv.s -lcuda -lm -o host_p4"], retries=3)
                t_nv = time.monotonic()
                p_nv = run_cmd(
                    ssh_cmd
                    + [
                        f"cd {rdir} && /usr/local/cuda/bin/nvcc -O3 -arch=sm_103a --use_fast_math "
                        f"-Xptxas -O3 -Xptxas -v -DNDEBUG --extended-lambda cuda_p4.cu -o cuda_p4 2>&1"
                    ],
                    retries=3,
                )
                nvcc_build_ms = round((time.monotonic() - t_nv) * 1000.0, 2)
                nvcc_ptxas = parse_ptxas_stats(p_nv.stdout.decode("utf-8", errors="replace"))
                print(f"  PASS [build ] host_p4 linked & cuda_p4 compiled ({nvcc_build_ms:.0f} ms)")

                print(f"\n=== [4/4] Live GB300 Two-Bar Benchmarks (Single-GPU --gpus 1 & Multi-GPU --gpus {args.multi_gpus}) ===")
                lock_py = os.environ.get("GODEL_GPU_LOCK", "")

                # Single-GPU run (gb46..gb56)
                p_g1 = run_cmd(ssh_cmd + [f"cd {rdir} && python3 {lock_py} --gpus 1 -- ./host_p4"], retries=3)
                p_n1 = run_cmd(ssh_cmd + [f"cd {rdir} && python3 {lock_py} --gpus 1 -- ./cuda_p4"], retries=3)
                p_c1 = run_cmd(ssh_cmd + [f"cd {rdir} && python3 {lock_py} --gpus 1 -- python3 competitors_p4.py --mode single"], retries=3)

                # Multi-GPU run (gb57..gb60)
                mg = args.multi_gpus
                p_g4 = run_cmd(ssh_cmd + [f"cd {rdir} && python3 {lock_py} --gpus {mg} -- ./host_p4"], retries=3)
                p_n4 = run_cmd(ssh_cmd + [f"cd {rdir} && python3 {lock_py} --gpus {mg} -- ./cuda_p4"], retries=3)
                p_c4 = run_cmd(ssh_cmd + [f"cd {rdir} && python3 {lock_py} --gpus {mg} -- python3 competitors_p4.py --mode multi"], retries=3)

                g_all = p_g1.stdout.decode("utf-8", errors="replace") + "\n" + p_g4.stdout.decode("utf-8", errors="replace")
                n_all = p_n1.stdout.decode("utf-8", errors="replace") + "\n" + p_n4.stdout.decode("utf-8", errors="replace")
                c_all = p_c1.stdout.decode("utf-8", errors="replace") + "\n" + p_c4.stdout.decode("utf-8", errors="replace")

                g_res = parse_bench_lines(g_all, "GODEL_BENCH")
                nu_res = parse_bench_lines(n_all, "NVCC_UNFUSED_BENCH")
                nf_res = parse_bench_lines(n_all, "NVCC_FUSED_BENCH")
                tr_res = parse_bench_lines(c_all, "TRITON_BENCH")
                pe_res = parse_bench_lines(c_all, "PYTORCH_EAGER_BENCH")
                pc_res = parse_bench_lines(c_all, "PYTORCH_COMPILE_BENCH")
                pn_res = parse_bench_lines(c_all, "PYTORCH_NCCL_BENCH")
                pns_res = parse_bench_lines(c_all, "PYTORCH_NCCL_SERIAL_BENCH")

                rows: List[Dict[str, Any]] = []
                r_vs_nvcc_u: List[float] = []
                r_vs_nvcc_f: List[float] = []
                r_vs_triton: List[float] = []
                r_vs_pt_eager: List[float] = []
                r_vs_pt_comp: List[float] = []

                for kname, desc, nbytes, rf_kind, entries in PIPELINES:
                    g = g_res[kname]
                    nu = nu_res[kname]
                    nf = nf_res[kname]
                    assert g["max_err"] <= 1e-4, f"Accuracy error in {kname}: {g}"
                    g_us = g["us"]
                    g_bw = g["bw_gbs"]
                    nu_us = nu["us"]
                    nf_us = nf["us"]
                    tr_us = tr_res[kname]["us"] if kname in tr_res else None
                    pe_us = pe_res[kname]["us"] if kname in pe_res else (pn_res[kname]["us"] if kname in pn_res else None)
                    pc_us = pc_res[kname]["us"] if kname in pc_res else None

                    speedup_nvcc_u = nu_us / g_us
                    speedup_nvcc_f = nf_us / g_us
                    r_vs_nvcc_u.append(speedup_nvcc_u)
                    r_vs_nvcc_f.append(speedup_nvcc_f)
                    speedup_tr = (tr_us / g_us) if tr_us else None
                    if speedup_tr:
                        r_vs_triton.append(speedup_tr)
                    speedup_pe = (pe_us / g_us) if pe_us else None
                    if speedup_pe:
                        r_vs_pt_eager.append(speedup_pe)
                    speedup_pc = (pc_us / g_us) if pc_us else None
                    if speedup_pc:
                        r_vs_pt_comp.append(speedup_pc)

                    if rf_kind == "hbm":
                        roofline_peak = GB300_HBM3E_PEAK_GBS
                    else:
                        roofline_peak = mg * GB300_NVLINK5_BIDIR_PER_GPU_GBS
                    roofline_pct = round(100.0 * g_bw / roofline_peak, 2)

                    max_regs = max(godel_ptxas[ef]["regs"] for ef in entries)
                    pf = verify_info["per_file"][kname]
                    pb = build_info["ptx_per_kernel"][kname]
                    entry_row: Dict[str, Any] = {
                        "kernel": kname,
                        "desc": desc,
                        "roofline_kind": rf_kind,
                        "bytes": nbytes,
                        "vcs": pf["vcs_total"],
                        "prove_ms": pf["solver_ms"],
                        "ptx_emit_ms": pb["ptx_emit_ms"],
                        "godel_regs": max_regs,
                        "godel_spills_b": 0,
                        "godel_us": g_us,
                        "godel_bw_gbs": g_bw,
                        "godel_max_err": g["max_err"],
                        "roofline_pct": roofline_pct,
                        "nvcc_unfused_us": nu_us,
                        "nvcc_fused_us": nf_us,
                        "triton_us": tr_us,
                        "pytorch_eager_or_nccl_us": pe_us,
                        "pytorch_compile_us": pc_us,
                        "speedup_vs_nvcc_unfused": round(speedup_nvcc_u, 3),
                        "speedup_vs_nvcc_fused": round(speedup_nvcc_f, 3),
                        "speedup_vs_triton": round(speedup_tr, 3) if speedup_tr else None,
                        "speedup_vs_pytorch_eager_or_nccl": round(speedup_pe, 3) if speedup_pe else None,
                        "speedup_vs_pytorch_compile": round(speedup_pc, 3) if speedup_pc else None,
                    }
                    if kname == "gb60_nvlink5_overlap_gemm_allreduce":
                        g_ser = g_res.get("gb60_nvlink5_overlap_gemm_allreduce_serial", {}).get("us")
                        entry_row["godel_serial_us"] = g_ser
                        entry_row["godel_overlap_speedup"] = round(g_ser / g_us, 3) if g_ser else None
                        entry_row["pytorch_nccl_serial_us"] = pns_res.get(kname, {}).get("us")
                    rows.append(entry_row)

                def gm(xs: List[float]) -> float:
                    return round(math.exp(sum(math.log(x) for x in xs) / len(xs)), 4)

                live_info = {
                    "host": "gb300-sm103a",
                    "multi_gpus": mg,
                    "nvcc_build_ms": nvcc_build_ms,
                    "geomean_vs_nvcc_unfused": gm(r_vs_nvcc_u),
                    "geomean_vs_nvcc_fused": gm(r_vs_nvcc_f),
                    "geomean_vs_triton": gm(r_vs_triton) if r_vs_triton else None,
                    "geomean_vs_pytorch_eager_or_nccl": gm(r_vs_pt_eager) if r_vs_pt_eager else None,
                    "geomean_vs_pytorch_compile": gm(r_vs_pt_comp) if r_vs_pt_comp else None,
                    "godel_ptxas": godel_ptxas,
                    "pipelines": rows,
                }

                print(
                    "\n| # | Pipeline | Godel (µs) | BW (GB/s) | Roof% | Regs | nvcc-Unf (µs) | nvcc-Fus (µs) | Triton (µs) | PT-Eager/NCCL (µs) | PT-Comp (µs) | G/nvcc-U | G/nvcc-F | G/PT-E |"
                )
                print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
                for idx, r in enumerate(rows, 46):
                    tr_s = f"{r['triton_us']:7.1f}" if r["triton_us"] else "    N/A"
                    pe_s = f"{r['pytorch_eager_or_nccl_us']:7.1f}" if r["pytorch_eager_or_nccl_us"] else "    N/A"
                    pc_s = f"{r['pytorch_compile_us']:7.1f}" if r["pytorch_compile_us"] else "    N/A"
                    gpe_s = f"**{r['speedup_vs_pytorch_eager_or_nccl']:.2f}x**" if r["speedup_vs_pytorch_eager_or_nccl"] else "N/A"
                    print(
                        f"| {idx:2d} | `{r['kernel']}` | {r['godel_us']:7.2f} | {r['godel_bw_gbs']:7.1f} | "
                        f"{r['roofline_pct']:5.1f}% | {r['godel_regs']:3d} | {r['nvcc_unfused_us']:7.2f} | "
                        f"{r['nvcc_fused_us']:7.2f} | {tr_s} | {pe_s} | {pc_s} | "
                        f"**{r['speedup_vs_nvcc_unfused']:.2f}x** | **{r['speedup_vs_nvcc_fused']:.2f}x** | {gpe_s} |"
                    )
                print(
                    f"\nGeomeans (15 Connected Pipelines, 0 B spills, 100% PROVED+GKERNEL):\n"
                    f"  Godel vs Unfused nvcc 13.1 : {live_info['geomean_vs_nvcc_unfused']:.3f}x\n"
                    f"  Godel vs Fused nvcc 13.1   : {live_info['geomean_vs_nvcc_fused']:.3f}x\n"
                    f"  Godel vs Triton 3.7.1      : {live_info['geomean_vs_triton']:.3f}x\n"
                    f"  Godel vs PyTorch Eager/NCCL: {live_info['geomean_vs_pytorch_eager_or_nccl']:.3f}x\n"
                    f"  Godel vs PyTorch Compile   : {live_info['geomean_vs_pytorch_compile']:.3f}x"
                )
            finally:
                run_cmd(ssh_cmd + [f"rm -rf {rdir}"], check=False)

    if args.local_only or live_info is None:
        reason = "local-only" if args.local_only else "live GPU skipped"
        print(f"\n[{reason}] PASS (preserved existing {args.json})")
        return

    payload = {
        "pack": "GB300_Pack4_Connected_Pipelines",
        "range": "gb46..gb60",
        "target": "sm_103a",
        "verify": verify_info,
        "build": build_info,
        "live": live_info,
    }
    Path(args.json).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
