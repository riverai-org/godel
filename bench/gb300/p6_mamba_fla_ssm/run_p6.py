#!/usr/bin/env python3
"""End-to-end GB300 (`sm_103a`) audit + benchmark runner for Pack 6 (`gb76..gb90`):
15 real-world SSM / Mamba-2 / Flash-Linear-Attention kernels in Pure Gödel vs the upstream
open-source libraries `causal_conv1d 1.6.2`, `mamba_ssm 2.3.2`, `fla 0.5.2` (+ PyTorch / `torch.compile`).

Stages:
  1. Hygiene gate (local): `0 ! Div`, `0 axiom`, `godel fmt --check`, `godel lint --strict`,
     `godel prove --no-cache --strict-slow --slow-vc-ms 500` (100% PROVED+GKERNEL) on all 15 `.gl` files.
  2. Pure-Gödel PTX 8.8 build (local): `godel build --target nvptx64-sm103a K.gl -o K.ptx -v`
     (0 `.local` spill space in the PTX; dynamic SMEM bytes harvested per entry).
  3. GPU host (local or `GODEL_GPU_SSH_HOST`): `ptxas -arch=sm_103a -O3 -v` audit (0 B stack / 0 B spills).
  4. Remote, under ``: `bench_p6.py` runs every
     case on identical seeded tensors (cold-L2 256 MiB scrub + adaptive >= 50k-cycle GPU spin before the
     start event, 10 warmup + 50 timed, median), checks max_err vs an FP32 reference of the exact
     upstream equations, and times upstream + PyTorch + torch.compile.
  5. Writes `results_p6.json` + `README.md` (local) and removes all `/tmp/godel_p6_*` scratch dirs.

Usage:
    python3 bench/gb300/p6_mamba_fla_ssm/run_p6.py --local-only      # stages 1-2 only
    python3 bench/gb300/p6_mamba_fla_ssm/run_p6.py                   # full locked GB300 run
    python3 bench/gb300/p6_mamba_fla_ssm/run_p6.py --only gb89 --skip-prove --no-write   # dev loop
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

PACK_DIR = Path(__file__).resolve().parent
ROOT = PACK_DIR.parents[2]
GODEL = os.environ.get("GODEL_BIN", str(ROOT / "bin" / "godel"))
SSH_HOST = os.environ.get("GODEL_GPU_SSH_HOST", "")
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", SSH_HOST] if SSH_HOST else ["bash", "-lc"]
VENV_PY = os.environ.get("GODEL_GPU_PYTHON", "python3")
GPU_LOCK = ""
PTXAS = "/usr/local/cuda/bin/ptxas"

# GB300 (sm_103a, 152 SMs @ 2.07 GHz): HBM3e theoretical 7.93 TB/s, empirical cold STREAM ceiling
# ~6.4 TB/s (bench/gb300/audit); dense BF16 Tensor Core (tcgen05) 2,500 TFLOP/s, FP32 SIMT (FFMA) 80.5 TFLOP/s.
HBM_TBS = 7.93
HBM_EMPIRICAL_TBS = 6.4
BF16_TC_TFLOPS = 2500.0
FP32_SIMT_TFLOPS = 152 * 128 * 2 * 2.07e9 / 1e12

DELIVERABLES: List[Dict[str, Any]] = [
    {"id": "gb76", "file": "gb76_causal_conv1d_fwd_silu", "title": "Causal Conv1d fwd (width 4, bias, SiLU)", "shape": "x[B16,D4096,L4096] BF16", "bound": "mem", "tol": 2e-2},
    {"id": "gb77", "file": "gb77_causal_conv1d_decode_update", "title": "Causal Conv1d decode update", "shape": "x[B512,D4096], state[B,D,3] BF16", "bound": "mem", "tol": 2e-2},
    {"id": "gb78", "file": "gb78_mamba1_selective_scan_fwd", "title": "Mamba-1 selective scan fwd (+z gate)", "shape": "B8,D2048,L2048,N16 FP32 io / BF16", "bound": "sfu", "tol": 2e-2, "sfu_ops": 8 * 2048 * 2048 * (16 + 4)},
    {"id": "gb79", "file": "gb79_mamba2_selective_state_update", "title": "Mamba-2 selective_state_update (decode)", "shape": "state[B256,H64,P64,N128] FP32", "bound": "mem", "tol": 2e-2},
    {"id": "gb80", "file": "gb80_mamba2_ssd_chunk_state", "title": "Mamba-2 SSD chunk_state (Tensor Core)", "shape": "B8,nchunks64x256,H64,P64,N64", "bound": "mem", "tol": 3e-2},
    {"id": "gb81", "file": "gb81_mamba2_ssd_state_passing", "title": "Mamba-2 SSD state_passing", "shape": "states[B8,C128,H64,dim4096] FP32", "bound": "mem", "tol": 1e-3},
    {"id": "gb82", "file": "gb82_mamba2_layernorm_gated_rmsnorm", "title": "Gated RMSNorm  rmsnorm(x)*w*silu(z)", "shape": "[N32768,D4096] BF16", "bound": "mem", "tol": 3e-2},
    {"id": "gb83", "file": "gb83_fla_fused_recurrent_gdn", "title": "Gated DeltaNet fused recurrent fwd", "shape": "B8,T2048,H32,K128,V128 BF16", "bound": "fma", "tol": 3e-2},
    {"id": "gb84", "file": "gb84_fla_chunk_gla_fwd", "title": "GLA chunked fwd (Tensor Core)", "shape": "B4,T4096,H16,K128,V128 BF16", "bound": "tc", "tol": 5e-2},
    {"id": "gb85", "file": "gb85_fla_chunk_simple_gla_fwd", "title": "Simple-GLA chunked fwd (Tensor Core)", "shape": "B4,T8192,H32,K128,V128 BF16", "bound": "tc", "tol": 5e-2},
    {"id": "gb86", "file": "gb86_fla_chunk_retention_fwd", "title": "RetNet chunked retention fwd (Tensor Core)", "shape": "B4,T8192,H32,K128,V128 BF16", "bound": "tc", "tol": 5e-2},
    {"id": "gb87", "file": "gb87_fla_rwkv6_recurrent_fwd", "title": "RWKV-6 fused recurrent fwd", "shape": "B8,T2048,H32,K64,V64 BF16", "bound": "fma", "tol": 3e-2},
    {"id": "gb88", "file": "gb88_fla_l2norm_fwd_bwd", "title": "L2Norm fwd + bwd (fused)", "shape": "[N65536,D128] BF16", "bound": "mem", "tol": 3e-2},
    {"id": "gb89", "file": "gb89_fla_token_shift_fwd", "title": "RWKV token-shift channel mix", "shape": "[B16,T4096,D4096] BF16", "bound": "mem", "tol": 2e-2},
    {"id": "gb90", "file": "gb90_fla_based_taylor_linear_attn", "title": "Based 2nd-order Taylor linear attn", "shape": "B8,T4096,H16,D16,V64 BF16", "bound": "tc", "tol": 5e-2},
]


def run(cmd: List[str], cwd: Path = ROOT, stdin: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess:
    p = subprocess.run(cmd, cwd=str(cwd), input=stdin, capture_output=True)
    if check and p.returncode != 0:
        print(f"FAIL (exit {p.returncode}): {' '.join(cmd)[:300]}", file=sys.stderr)
        sys.stderr.write(p.stdout.decode(errors="replace")[-8000:])
        sys.stderr.write(p.stderr.decode(errors="replace")[-8000:])
        sys.exit(1)
    return p


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//.*", "", src)


def hygiene(files: List[str], skip_prove: bool) -> Dict[str, Any]:
    print(f"=== [1/5] Hygiene & formal verification gate ({len(files)} .gl files) ===")
    for rel in files:
        code = strip_comments((ROOT / rel).read_text())
        assert not re.search(r"!\s*(?:\{[^}]*\bDiv\b|\bDiv\b)", code), f"! Div effect in {rel}"
        assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), f"axiom in {rel}"
    run([GODEL, "fmt", "--check"] + files)
    print(f"  PASS [fmt  ] {len(files)}/{len(files)} canonical")
    p = run([GODEL, "lint", "--strict"] + files)
    lint_out = (p.stdout + p.stderr).decode()
    assert "warning" not in lint_out.lower(), lint_out
    print(f"  PASS [lint ] {len(files)}/{len(files)} 0 warnings (--strict)")
    total = 0
    per_file: Dict[str, int] = {}
    if not skip_prove:
        p = run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500"] + files)
        txt = (p.stdout + p.stderr).decode()
        for ln in txt.splitlines():
            m = re.search(r"\[ok\]\s+(\S+)\s+(\d+)\s+verified", ln)
            if m:
                per_file[m.group(1)] = int(m.group(2))
                total += int(m.group(2))
        assert len(per_file) == len(files), f"prove reported {len(per_file)} files, expected {len(files)}:\n{txt}"
        print(f"  PASS [prove] {len(files)}/{len(files)} 100% PROVED+GKERNEL ({total} VCs, 0 open, 0 slow, 0 ! Div, 0 axioms)")
    return {"files": len(files), "total_vcs": total, "per_file_vcs": per_file, "prove_skipped": skip_prove}


def build_ptx(dels: List[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    print(f"\n=== [2/5] Pure-Gödel PTX 8.8 build (`godel build --target nvptx64-sm103a`) ===")
    meta: Dict[str, Any] = {}
    for d in dels:
        src = PACK_DIR / f"{d['file']}.gl"
        ptx = out_dir / f"{d['id']}.ptx"
        p = run([GODEL, "build", "--target", "nvptx64-sm103a", str(src.relative_to(ROOT)), "-o", str(ptx), "-v"])
        txt = p.stdout.decode()
        ents = {m.group(1): int(m.group(2)) for m in re.finditer(r"kernel (\S+) target=\S+ smem_bytes=(\d+)", txt)}
        regs = {m.group(1): int(m.group(2)) for m in re.finditer(r"kernel (\S+) target=\S+ smem_bytes=\d+ peak_regs=(\d+)", txt)}
        body = ptx.read_text()
        assert ".target sm_103a" in body and ".version 8.8" in body, f"bad PTX header {d['id']}"
        assert ".local" not in body, f".local spill space in {d['id']}.ptx"
        meta[d["id"]] = {"ptx": ptx.name, "cubin": f"{d['id']}.cubin", "smem": ents, "godel_peak_regs": regs, "ptx_lines": body.count("\n")}
        print(f"  PASS [ptx  ] {d['id']} entries={list(ents)} smem={list(ents.values())} ({meta[d['id']]['ptx_lines']} lines, 0 .local)")
    return meta


def parse_ptxas(text: str) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    cur = None
    stk = st = ld = -1
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = m.group(1)
            stk = st = ld = -1
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m and cur:
            stk, st, ld = int(m.group(1)), int(m.group(2)), int(m.group(3))
            continue
        m = re.search(r"Used (\d+) registers", line)
        if m and cur:
            stats[cur] = {"regs": int(m.group(1)), "stack_bytes": stk, "spill_stores": st, "spill_loads": ld}
            cur = None
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-prove", action="store_true")
    ap.add_argument("--no-write", action="store_true", help="dev loop: do not overwrite results_p6.json / README.md")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--report-only", action="store_true", help="re-render README.md / results_p6.json from the saved raw results")
    args = ap.parse_args()
    if args.report_only:
        import report_p6  # noqa: E402

        saved = json.loads((PACK_DIR / "results_p6.json").read_text())
        ids = [d["id"] for d in saved["deliverables"]]
        report_p6.write_outputs(PACK_DIR, DELIVERABLES, [d for d in DELIVERABLES if d["id"] in ids], saved["verification"], saved["meta"], saved["raw_bench"])
        return
    only = [s for s in args.only.split(",") if s]
    dels = [d for d in DELIVERABLES if not only or d["id"] in only]
    files = [str((PACK_DIR / f"{d['file']}.gl").relative_to(ROOT)) for d in dels]

    hyg = hygiene(files, args.skip_prove)
    remote_dir = f"/tmp/godel_p6_{os.getpid()}"
    with tempfile.TemporaryDirectory(prefix="godel_p6_") as td:
        tmpd = Path(td)
        meta = build_ptx(dels, tmpd)
        if args.local_only:
            print("\n--local-only: skipping remote ptxas audit and live GB300 execution.")
            return
        shutil.copy(PACK_DIR / "bench_p6.py", tmpd)
        shutil.copy(PACK_DIR / "p6_common.py", tmpd)
        (tmpd / "meta.json").write_text(json.dumps(meta, indent=1))
        tar = subprocess.run(["tar", "-C", str(tmpd), "-cf", "-", "."], capture_output=True, check=True).stdout
        try:
            print(f"\n=== [3/5] Ship + `ptxas -arch=sm_103a -O3 -v` audit ({remote_dir}) ===")
            run(SSH + [f"mkdir -p {remote_dir} && tar -C {remote_dir} -xf -"], stdin=tar)
            p = run(SSH + [f"set -e; cd {remote_dir}; for f in gb*.ptx; do {PTXAS} -arch=sm_103a -O3 -v $f -o ${{f%.ptx}}.cubin 2>&1; done"])
            ptxas = parse_ptxas(p.stdout.decode())
            for d in dels:
                for ent in meta[d["id"]]["smem"]:
                    st = ptxas[ent]
                    assert st["stack_bytes"] == 0 and st["spill_stores"] == 0 and st["spill_loads"] == 0, f"spill in {ent}: {st}"
                    meta[d["id"]].setdefault("ptxas", {})[ent] = st
                    print(f"  PASS [ptxas] {ent:44s} regs={st['regs']:3d} stack=0 spill=0")
            print(f"\n=== [4/5] Live GB300 execution under exclusive GPU lock ===")
            # One locked remote process per case: a crash / OOM in one case can never lose the others.
            res = {}
            for d in dels:
                for attempt in range(3):
                    out = f"res_{d['id']}.json"
                    cmd = (f"cd {remote_dir} && {GPU_LOCK} {VENV_PY} bench_p6.py --meta meta.json --out {out} "
                           f"--iters {args.iters} --warmup {args.warmup} --only {d['id']}; echo BENCH_EXIT=$?")
                    p = run(SSH + [cmd], check=False)
                    sys.stdout.write(p.stdout.decode(errors="replace"))
                    sys.stderr.write(p.stderr.decode(errors="replace")[-3000:])
                    sys.stdout.flush()
                    got = run(SSH + [f"cat {remote_dir}/{out}"], check=False)
                    if got.returncode == 0:
                        part = json.loads(got.stdout.decode())
                        if d["id"] in part and "error" not in part[d["id"]]:
                            res["env"] = part.get("env", {})
                            res[d["id"]] = part[d["id"]]
                            break
                    print(f"  RETRY {d['id']} (attempt {attempt + 1} produced no result)", flush=True)

        finally:
            subprocess.run(SSH + [f"rm -rf {remote_dir}"], capture_output=True)
            print(f"  CLEAN [ssh ] removed {remote_dir}")
    if args.no_write:
        import report_p6  # noqa: E402
        bad = [d["id"] for d in dels if not report_p6.summarize(d, res.get(d["id"], {}), meta).get("accuracy_pass")]
        if bad:
            raise SystemExit(f"P6 live failure (accuracy/missing): {bad}")
        return
    if not any(d["id"] in res for d in dels):
        raise SystemExit("P6 live failure: no benchmark results collected (preserved existing results_p6.json)")
    import report_p6  # noqa: E402  (local module next to this script)

    summary = report_p6.write_outputs(PACK_DIR, DELIVERABLES, dels, hyg, meta, res)
    bad = [r["id"] for r in summary["deliverables"] if not r.get("accuracy_pass")]
    if bad:
        raise SystemExit(f"P6 live failure (accuracy/missing): {bad}")


if __name__ == "__main__":
    sys.path.insert(0, str(PACK_DIR))
    main()
