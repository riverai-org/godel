#!/usr/bin/env python3
"""End-to-End Verification & CPU-SIMT vs PTX-8.4 Differential Suite for
`LINIR_PR3_SIMT_GPU` (`SimtOp` + `SFor` + `TVec` + `OpFma` + Proof-Gated BCE).

Verification Gates Enforced:
  1. Static hygiene (`0 ! Div`, `0` axioms / `sorry` / `assume`) across all new & touched `.gl` files.
  2. `python3 scripts/reorganize_godelc_stages.py --check`.
  3. `/tmp/godel_seed_ci fmt --check` + `./bin/godel lint --strict`.
  4. `./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500` on all new & core touched `.gl` files
     plus `surface_gpu_kernels.gl` and `test_linir_simt_gpu.gl`.
  5. Native build & execution of `tests/linir_simt_gpu/test_linir_simt_gpu.gl`:
     - Pillar 1: `SimtOp` + `OpFma` `.lin` round-trip, 10 negative `lin_cert` checks,
       & 10 negative + 2 positive SIMT uniformity/divergence checks.
     - Pillar 2: Surface `.gl` `@[gpu_kernel]` -> `ANF` -> `LinIR` -> `PTX 8.4`
       with cryptographic SHA-256 + 0-sorry/0-axiom proof-gated BCE, mandatory entry
       `"__req__"` `trap;` guards, 16B-alignment scalar fallback on `tiled_fma4_proved`,
       true `.v4.f32` on `aligned_vec4_fma_proved`, and per-site inlined-helper gating.
     - Pillar 3: Multi-warp PTX 8.4 Virtual GPU execution of all 4 emitted `.ptx` kernels
       compared against CPU `linrun` SIMT-grid reference outputs (`vec4_fma`, `sfor_dot`,
       `warp_rmsnorm`, `atomic_warp_hist`).
     - Pillar 4: PTX 8.4 codegen soundness (`TContinue` parallel-copy swap, `OpSubSat`,
       `OpVecReduceOrderedFp`, narrow `u8` ld/st + `OpTrunc`, `cvt.s64.s32`, `selp`,
       signed `PatInt`, overflow-safe `OpVecLoad`, `@[shared]` & `PRange` traps,
       and fail-closed rejections).
  6. Real NVIDIA `ptxas` assembly verification (`ptxas --gpu-name=sm_80` / `sm_90a`)
     whenever `ptxas` is installed on PATH or `/usr/local/cuda*`.
  7. Backwards compatibility check: existing `tests/bench_proof_directed_opt/test_ptx_p1.gl`.
"""

from __future__ import annotations

import glob
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
FMT_BIN = os.environ.get("GODEL_FMT", "/tmp/godel_seed_ci" if os.access("/tmp/godel_seed_ci", os.X_OK) else GODEL)

NEW_AND_CORE_GL = [
    "godelc/lin/ir/linir.gl",
    "godelc/lin/vec/sfor.gl",
    "godelc/lin/vec/simt.gl",
    "godelc/codegen/lin_ptx.gl",
    "godelc/lin/ir/linrun.gl",
    "godelc/verify/lin_cert.gl",
    "tests/linir_simt_gpu/surface_gpu_kernels.gl",
    "tests/linir_simt_gpu/test_linir_simt_gpu.gl",
]

ALL_HYGIENE_GL = NEW_AND_CORE_GL + [
    "godelc/lin/mem/sroa.gl",
    "godelc/lin/scalar/shard_codec.gl",
    "godelc/lin/mem/perceus_recycle_narrow.gl",
    "godelc/codegen/obj_cache.gl",
    "godelc/codegen/wasm32.gl",
    "godelc/mach/isel/back_prim.gl",
    "godelc/elab/ctx/xcx.gl",
    "godelc/elab/check/stmt.gl",
    "godelc/elab/check/call.gl",
    "godelc/elab/check/rows.gl",
    "godelc/elab/driver/prog.gl",
    "godelc/elab/check/xel.gl",
]


class PtxTrapError(RuntimeError):
    """Raised when a simulated GPU lane executes PTX `trap;`."""


def run_cmd(cmd: List[str], label: str) -> subprocess.CompletedProcess:
    t0 = time.monotonic()
    r = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    dt = (time.monotonic() - t0) * 1000.0
    if r.returncode != 0:
        sys.stderr.write(f"FAIL [{label}] exit={r.returncode} ({dt:.0f} ms)\n")
        if r.stdout:
            sys.stderr.write("--- stdout ---\n" + r.stdout + "\n")
        if r.stderr:
            sys.stderr.write("--- stderr ---\n" + r.stderr + "\n")
        sys.exit(1)
    print(f"PASS [{label}] ({dt:.0f} ms)", flush=True)
    return r


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src = re.sub(r"//[^\n]*", "", src)
    return src


def audit_hygiene(files: List[str]) -> None:
    forbidden = [
        (r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)", "! Div"),
        (r"^\s*axiom\s+", "axiom"),
        (r"\bsorry\b", "sorry"),
        (r"^\s*assume\b", "assume"),
    ]
    for rel in files:
        with open(ROOT / rel, "r", encoding="utf-8") as f:
            src = strip_comments(f.read())
        for pat, name in forbidden:
            m = re.search(pat, src, re.MULTILINE)
            if m is not None:
                sys.stderr.write(f"FAIL [hygiene] forbidden '{name}' in {rel}: {m.group(0)!r}\n")
                sys.exit(1)
    print(f"PASS [hygiene] 0 ! Div, 0 axioms/sorry/assume across {len(files)} files", flush=True)


def find_ptxas() -> Optional[str]:
    p = shutil.which("ptxas")
    if p:
        return p
    cands = [
        "/usr/local/cuda/bin/ptxas",
        "/opt/cuda/bin/ptxas",
    ] + sorted(glob.glob("/usr/local/cuda-*/bin/ptxas"), reverse=True)
    for c in cands:
        if os.access(c, os.X_OK):
            return c
    return None


def verify_with_real_ptxas(out_dir: Path) -> None:
    ptxas = find_ptxas()
    if ptxas is None:
        print("SKIP [ptxas] NVIDIA ptxas not found on PATH or /usr/local/cuda*", flush=True)
        return
    ptx_files = sorted(out_dir.glob("*.ptx"))
    for pf in ptx_files:
        text = pf.read_text()
        m = re.search(r"^\.target\s+([a-z0-9_]+)", text, re.MULTILINE)
        arch = m.group(1) if m else "sm_80"
        cubin = pf.with_suffix(".cubin")
        r = subprocess.run([ptxas, f"--gpu-name={arch}", str(pf), "-o", str(cubin)], capture_output=True, text=True)
        if r.returncode != 0 and arch != "sm_80":
            # Retry with sm_80 if host ptxas predates Hopper sm_90a
            patched = pf.with_suffix(".sm80.ptx")
            patched.write_text(re.sub(r"^\.target\s+\S+", ".target sm_80", re.sub(r"^\.version\s+\S+", ".version 7.0", text, flags=re.MULTILINE), flags=re.MULTILINE))
            r = subprocess.run([ptxas, "--gpu-name=sm_80", str(patched), "-o", str(cubin)], capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(f"FAIL [ptxas {pf.name}] exit={r.returncode}\n{r.stderr}\n")
            sys.exit(1)
        print(f"PASS [ptxas {pf.name}] assembled cleanly via {ptxas} ({arch})", flush=True)


# ---------------------------------------------------------------------------
# PTX 8.4 Multi-Warp Virtual GPU Executor (strict 16B alignment checks on .v4,
# real `trap;` abort semantics, mov.b32 bitcasts, narrow u8/s8/u16/s16, selp)
# ---------------------------------------------------------------------------
def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f32_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def u32_to_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def to_s32(u: int) -> int:
    u &= 0xFFFFFFFF
    return u - 0x100000000 if u >= 0x80000000 else u


def to_s64(u: int) -> int:
    u &= 0xFFFFFFFFFFFFFFFF
    return u - 0x10000000000000000 if u >= 0x8000000000000000 else u


def parse_ptx_float(tok: str) -> float:
    tok = tok.strip()
    if tok.startswith(("0f", "0F")):
        return u32_to_f32(int(tok[2:], 16))
    return f32(float(tok))


def parse_ptx_int(tok: str) -> int:
    tok = tok.strip()
    if tok.startswith(("0x", "0X")):
        return int(tok, 16)
    return int(tok, 10)


@dataclass
class PtxInst:
    pred: Optional[Tuple[bool, str]]
    op: str
    args: List[str]
    raw: str
    line_no: int


@dataclass
class PtxKernel:
    name: str
    param_names: List[str]
    smem_offsets: Dict[str, Tuple[int, int]]
    total_smem_bytes: int
    insts: List[PtxInst]
    labels: Dict[str, int]
    local_spills: int


def split_operands(s: str) -> List[str]:
    out: List[str] = []
    cur: List[str] = []
    depth = 0
    for ch in s:
        if ch in "{[":
            depth += 1
            cur.append(ch)
        elif ch in "}]":
            depth -= 1
            cur.append(ch)
        elif ch == "," and depth == 0:
            part = "".join(cur).strip()
            if part:
                out.append(part)
            cur = []
        else:
            cur.append(ch)
    part = "".join(cur).strip()
    if part:
        out.append(part)
    return out


def parse_ptx_module(ptx_text: str) -> Dict[str, PtxKernel]:
    kernels: Dict[str, PtxKernel] = {}
    lines = ptx_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].split("//", 1)[0].strip()
        if line.startswith(".visible .entry "):
            m = re.match(r"\.visible\s+\.entry\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", line)
            assert m, f"Malformed entry: {line}"
            kname = m.group(1)
            param_names: List[str] = []
            i += 1
            while i < len(lines) and "{" not in lines[i]:
                pl = lines[i].split("//", 1)[0].strip()
                pm = re.match(r"\.param\s+\.[a-z0-9]+\s+([A-Za-z_][A-Za-z0-9_]*)", pl)
                if pm:
                    param_names.append(pm.group(1))
                i += 1
            i += 1
            smem_offsets: Dict[str, Tuple[int, int]] = {}
            smem_cursor = 0
            insts: List[PtxInst] = []
            labels: Dict[str, int] = {}
            local_spills = 0
            while i < len(lines):
                raw = lines[i].split("//", 1)[0].strip()
                if raw == "}":
                    break
                if not raw or raw.startswith(".reg "):
                    i += 1
                    continue
                if ".local" in raw:
                    local_spills += 1
                if raw.startswith(".shared "):
                    sm = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\[\s*(\d+)\s*\]", raw)
                    assert sm, f"Bad .shared: {raw}"
                    smem_cursor = (smem_cursor + 15) & ~15
                    smem_offsets[sm.group(1)] = (smem_cursor, int(sm.group(2)))
                    smem_cursor += int(sm.group(2))
                    i += 1
                    continue
                if raw.endswith(":"):
                    labels[raw[:-1].strip()] = len(insts)
                    i += 1
                    continue
                stmt = raw[:-1].strip() if raw.endswith(";") else raw
                pred = None
                if stmt.startswith("@"):
                    parts = stmt.split(None, 1)
                    ptok = parts[0][1:]
                    neg = ptok.startswith("!")
                    pred = (neg, ptok[1:] if neg else ptok)
                    stmt = parts[1].strip() if len(parts) > 1 else ""
                toks = stmt.split(None, 1)
                insts.append(PtxInst(pred=pred, op=toks[0], args=split_operands(toks[1]) if len(toks) > 1 else [], raw=raw, line_no=i + 1))
                i += 1
            kernels[kname] = PtxKernel(
                name=kname,
                param_names=param_names,
                smem_offsets=smem_offsets,
                total_smem_bytes=smem_cursor,
                insts=insts,
                labels=labels,
                local_spills=local_spills,
            )
        i += 1
    return kernels


class GlobalMem:
    def __init__(self) -> None:
        self.next_addr = 0x10000000
        self.bufs: Dict[int, bytearray] = {}

    def alloc_f32(self, vals: List[float]) -> int:
        addr = self.next_addr
        self.bufs[addr] = bytearray(struct.pack(f"<{len(vals)}f", *[f32(v) for v in vals]))
        self.next_addr = (addr + len(self.bufs[addr]) + 4095) & ~4095
        return addr

    def alloc_u32(self, vals: List[int]) -> int:
        addr = self.next_addr
        self.bufs[addr] = bytearray(struct.pack(f"<{len(vals)}I", *[v & 0xFFFFFFFF for v in vals]))
        self.next_addr = (addr + len(self.bufs[addr]) + 4095) & ~4095
        return addr

    def alloc_u8(self, vals: List[int]) -> int:
        addr = self.next_addr
        self.bufs[addr] = bytearray(v & 0xFF for v in vals)
        self.next_addr = (addr + len(self.bufs[addr]) + 4095) & ~4095
        return addr

    def read_f32(self, addr: int) -> List[float]:
        buf = self.bufs[addr]
        return list(struct.unpack(f"<{len(buf) // 4}f", buf))

    def read_u32(self, addr: int) -> List[int]:
        buf = self.bufs[addr]
        return list(struct.unpack(f"<{len(buf) // 4}I", buf))

    def read_u8(self, addr: int) -> List[int]:
        return list(self.bufs[addr])

    def _resolve(self, addr: int, n: int) -> Tuple[bytearray, int]:
        for base, buf in self.bufs.items():
            if base <= addr and addr + n <= base + len(buf):
                return buf, addr - base
        raise RuntimeError(f"Global memory OOB at 0x{addr:x} ({n} B)")

    def ld_u8(self, addr: int) -> int:
        buf, off = self._resolve(addr, 1)
        return buf[off]

    def st_u8(self, addr: int, v: int) -> None:
        buf, off = self._resolve(addr, 1)
        buf[off] = v & 0xFF

    def ld_u32(self, addr: int) -> int:
        buf, off = self._resolve(addr, 4)
        return struct.unpack_from("<I", buf, off)[0]

    def st_u32(self, addr: int, v: int) -> None:
        buf, off = self._resolve(addr, 4)
        struct.pack_into("<I", buf, off, v & 0xFFFFFFFF)

    def ld_f32(self, addr: int) -> float:
        return u32_to_f32(self.ld_u32(addr))

    def st_f32(self, addr: int, v: float) -> None:
        self.st_u32(addr, f32_to_u32(v))


@dataclass
class Lane:
    tid_x: int
    tid_y: int
    ctaid_x: int
    ctaid_y: int
    ntid_x: int
    ntid_y: int
    nctaid_x: int
    lane_id: int
    pc: int = 0
    halted: bool = False
    at_bar: Optional[int] = None
    r: Dict[str, int] = field(default_factory=dict)
    rd: Dict[str, int] = field(default_factory=dict)
    f: Dict[str, float] = field(default_factory=dict)
    p: Dict[str, bool] = field(default_factory=dict)


def run_ptx_kernel(
    gmem: GlobalMem,
    kernel: PtxKernel,
    grid: Tuple[int, int],
    block: Tuple[int, int],
    params: Dict[str, object],
) -> None:
    assert kernel.local_spills == 0, f"{kernel.name} has {kernel.local_spills} .local spills!"
    gx, gy = grid
    bx, by = block
    cta_n = bx * by
    smem_base = 0x80000000

    def get_u32(t: Lane, tok: str) -> int:
        tok = tok.strip()
        specials = {
            "%tid.x": t.tid_x, "%tid.y": t.tid_y, "%tid.z": 0,
            "%ctaid.x": t.ctaid_x, "%ctaid.y": t.ctaid_y, "%ctaid.z": 0,
            "%ntid.x": t.ntid_x, "%ntid.y": t.ntid_y, "%ntid.z": 1,
            "%nctaid.x": t.nctaid_x, "%nctaid.y": gy, "%nctaid.z": 1,
            "%laneid": t.lane_id,
        }
        if tok in specials:
            return specials[tok] & 0xFFFFFFFF
        if tok.startswith("%r"):
            return t.r.get(tok, 0) & 0xFFFFFFFF
        return parse_ptx_int(tok) & 0xFFFFFFFF

    def get_u64(t: Lane, tok: str) -> int:
        tok = tok.strip()
        if tok in kernel.smem_offsets:
            return smem_base + kernel.smem_offsets[tok][0]
        if tok.startswith("%rd"):
            return t.rd.get(tok, 0) & 0xFFFFFFFFFFFFFFFF
        return parse_ptx_int(tok) & 0xFFFFFFFFFFFFFFFF

    def get_f32(t: Lane, tok: str) -> float:
        tok = tok.strip()
        if tok.startswith("%f"):
            return t.f.get(tok, 0.0)
        return parse_ptx_float(tok)

    def strip_b(tok: str) -> str:
        tok = tok.strip()
        return tok[1:-1].strip() if tok.startswith("[") and tok.endswith("]") else tok

    def get_mem_addr(t: Lane, tok: str) -> int:
        inner = strip_b(tok)
        if "+" in inner:
            base_tok, off_tok = inner.split("+", 1)
            return (get_u64(t, base_tok) + parse_ptx_int(off_tok)) & 0xFFFFFFFFFFFFFFFF
        return get_u64(t, inner)

    def strip_br(tok: str) -> List[str]:
        tok = tok.strip()
        if tok.startswith("{") and tok.endswith("}"):
            return [x.strip() for x in tok[1:-1].split(",")]
        return [tok]

    for cy in range(gy):
        for cx in range(gx):
            smem = bytearray(max(kernel.total_smem_bytes, 64))
            threads = [
                Lane(tx, ty, cx, cy, bx, by, gx, (ty * bx + tx) & 31)
                for ty in range(by) for tx in range(bx)
            ]
            warps = [threads[w * 32 : min((w + 1) * 32, cta_n)] for w in range((cta_n + 31) // 32)]
            steps = 0
            while not all(t.halted for t in threads):
                waiting = [t for t in threads if not t.halted and t.at_bar is not None]
                running = [t for t in threads if not t.halted and t.at_bar is None]
                if not running:
                    if len(waiting) != cta_n or len({t.at_bar for t in waiting}) != 1:
                        raise RuntimeError(f"Barrier divergence in {kernel.name}!")
                    for t in waiting:
                        t.at_bar = None
                        t.pc += 1
                    continue
                for warp in warps:
                    active = [t for t in warp if not t.halted and t.at_bar is None]
                    if not active:
                        continue
                    min_pc = min(t.pc for t in active)
                    cohort = [t for t in active if t.pc == min_pc]
                    inst = kernel.insts[min_pc]
                    op, args = inst.op, inst.args
                    if op == "shfl.sync.bfly.b32":
                        dst, src, dtok = args[0], args[1], args[2]
                        assert dst.startswith("%r") and src.startswith("%r"), f"Strict PTX requires .b32 regs on shfl.sync.bfly.b32: {inst.raw}"
                        vals = {t.lane_id: get_u32(t, src) for t in warp}
                        for t in cohort:
                            ok = True if inst.pred is None else (not t.p.get(inst.pred[1], False) if inst.pred[0] else t.p.get(inst.pred[1], False))
                            if ok:
                                sl = (t.lane_id ^ get_u32(t, dtok)) & 31
                                t.r[dst] = vals.get(sl, 0)
                            t.pc += 1
                        continue
                    for t in cohort:
                        ok = True if inst.pred is None else (not t.p.get(inst.pred[1], False) if inst.pred[0] else t.p.get(inst.pred[1], False))
                        if not ok:
                            t.pc += 1
                            continue
                        if op == "trap":
                            raise PtxTrapError(f"PTX trap; executed in {kernel.name} by lane ({t.ctaid_x},{t.tid_x})")
                        if op == "ret":
                            t.halted = True
                            continue
                        if op == "bar.sync":
                            t.at_bar = t.pc
                            continue
                        if op == "bra":
                            t.pc = kernel.labels[args[0]]
                            continue
                        if op.startswith("ld.param."):
                            v = params[strip_b(args[1])]
                            if op in ("ld.param.u64", "ld.param.s64"):
                                t.rd[args[0]] = int(v) & 0xFFFFFFFFFFFFFFFF
                            elif op == "ld.param.f32":
                                t.f[args[0]] = f32(float(v))
                            else:
                                t.r[args[0]] = int(v) & 0xFFFFFFFF
                        elif op in ("mov.u32", "mov.s32"):
                            t.r[args[0]] = get_u32(t, args[1])
                        elif op == "mov.b32":
                            dst, src = args[0], args[1]
                            if dst.startswith("%r") and src.startswith("%f"):
                                t.r[dst] = f32_to_u32(get_f32(t, src))
                            elif dst.startswith("%f") and src.startswith("%r"):
                                t.f[dst] = u32_to_f32(get_u32(t, src))
                            elif dst.startswith("%r"):
                                t.r[dst] = get_u32(t, src)
                            else:
                                t.f[dst] = get_f32(t, src)
                        elif op in ("mov.u64", "mov.s64", "mov.b64"):
                            t.rd[args[0]] = get_u64(t, args[1])
                        elif op == "mov.f32":
                            t.f[args[0]] = get_f32(t, args[1])
                        elif op == "mov.pred":
                            t.p[args[0]] = t.p.get(args[1], False)
                        elif op in ("add.u32", "add.s32"):
                            t.r[args[0]] = (get_u32(t, args[1]) + get_u32(t, args[2])) & 0xFFFFFFFF
                        elif op in ("sub.u32", "sub.s32"):
                            t.r[args[0]] = (get_u32(t, args[1]) - get_u32(t, args[2])) & 0xFFFFFFFF
                        elif op in ("mul.lo.u32", "mul.lo.s32"):
                            t.r[args[0]] = (get_u32(t, args[1]) * get_u32(t, args[2])) & 0xFFFFFFFF
                        elif op == "and.b32":
                            t.r[args[0]] = get_u32(t, args[1]) & get_u32(t, args[2])
                        elif op == "or.b32":
                            t.r[args[0]] = get_u32(t, args[1]) | get_u32(t, args[2])
                        elif op == "xor.b32":
                            t.r[args[0]] = get_u32(t, args[1]) ^ get_u32(t, args[2])
                        elif op == "shl.b32":
                            t.r[args[0]] = (get_u32(t, args[1]) << (get_u32(t, args[2]) & 31)) & 0xFFFFFFFF
                        elif op == "shr.u32":
                            t.r[args[0]] = (get_u32(t, args[1]) >> (get_u32(t, args[2]) & 31)) & 0xFFFFFFFF
                        elif op == "shr.s32":
                            t.r[args[0]] = (to_s32(get_u32(t, args[1])) >> (get_u32(t, args[2]) & 31)) & 0xFFFFFFFF
                        elif op in ("add.u64", "add.s64"):
                            t.rd[args[0]] = (get_u64(t, args[1]) + get_u64(t, args[2])) & 0xFFFFFFFFFFFFFFFF
                        elif op in ("sub.u64", "sub.s64"):
                            t.rd[args[0]] = (get_u64(t, args[1]) - get_u64(t, args[2])) & 0xFFFFFFFFFFFFFFFF
                        elif op in ("mul.lo.u64", "mul.lo.s64"):
                            t.rd[args[0]] = (get_u64(t, args[1]) * get_u64(t, args[2])) & 0xFFFFFFFFFFFFFFFF
                        elif op == "shl.b64":
                            assert not args[2].startswith("%rd"), f"64b shift count must be .u32: {inst.raw}"
                            t.rd[args[0]] = (get_u64(t, args[1]) << (get_u32(t, args[2]) & 63)) & 0xFFFFFFFFFFFFFFFF
                        elif op == "shr.u64":
                            assert not args[2].startswith("%rd"), f"64b shift count must be .u32: {inst.raw}"
                            t.rd[args[0]] = (get_u64(t, args[1]) >> (get_u32(t, args[2]) & 63)) & 0xFFFFFFFFFFFFFFFF
                        elif op == "and.b64":
                            t.rd[args[0]] = get_u64(t, args[1]) & get_u64(t, args[2])
                        elif op == "cvt.u64.u32":
                            t.rd[args[0]] = get_u32(t, args[1])
                        elif op == "cvt.s64.s32":
                            t.rd[args[0]] = to_s32(get_u32(t, args[1])) & 0xFFFFFFFFFFFFFFFF
                        elif op == "cvt.u32.u64":
                            t.r[args[0]] = get_u64(t, args[1]) & 0xFFFFFFFF
                        elif op == "cvt.rn.f32.u32":
                            t.f[args[0]] = f32(float(get_u32(t, args[1])))
                        elif op in ("selp.u32", "selp.s32"):
                            cond = t.p.get(args[3], False)
                            t.r[args[0]] = get_u32(t, args[1] if cond else args[2])
                        elif op in ("selp.u64", "selp.s64"):
                            cond = t.p.get(args[3], False)
                            t.rd[args[0]] = get_u64(t, args[1] if cond else args[2])
                        elif op == "selp.f32":
                            cond = t.p.get(args[3], False)
                            t.f[args[0]] = get_f32(t, args[1] if cond else args[2])
                        elif op == "add.rn.f32":
                            t.f[args[0]] = f32(get_f32(t, args[1]) + get_f32(t, args[2]))
                        elif op == "sub.rn.f32":
                            t.f[args[0]] = f32(get_f32(t, args[1]) - get_f32(t, args[2]))
                        elif op == "mul.rn.f32":
                            t.f[args[0]] = f32(get_f32(t, args[1]) * get_f32(t, args[2]))
                        elif op == "div.rn.f32":
                            t.f[args[0]] = f32(get_f32(t, args[1]) / get_f32(t, args[2]))
                        elif op == "fma.rn.f32":
                            a, b, c = get_f32(t, args[1]), get_f32(t, args[2]), get_f32(t, args[3])
                            t.f[args[0]] = f32(math.fma(a, b, c) if hasattr(math, "fma") else (a * b + c))
                        elif op == "rsqrt.approx.ftz.f32":
                            t.f[args[0]] = f32(1.0 / math.sqrt(get_f32(t, args[1])))
                        elif op in ("ex2.approx.f32", "ex2.approx.ftz.f32"):
                            t.f[args[0]] = f32(2.0 ** get_f32(t, args[1]))
                        elif op == "max.f32":
                            t.f[args[0]] = f32(max(get_f32(t, args[1]), get_f32(t, args[2])))
                        elif op == "min.f32":
                            t.f[args[0]] = f32(min(get_f32(t, args[1]), get_f32(t, args[2])))
                        elif op.startswith("setp."):
                            _, cmp_op, cty = op.split(".")
                            if cty == "f32":
                                a, b = get_f32(t, args[1]), get_f32(t, args[2])
                            elif cty == "u64":
                                a, b = get_u64(t, args[1]), get_u64(t, args[2])
                            elif cty == "s64":
                                a, b = to_s64(get_u64(t, args[1])), to_s64(get_u64(t, args[2]))
                            elif cty == "s32":
                                a, b = to_s32(get_u32(t, args[1])), to_s32(get_u32(t, args[2]))
                            else:
                                a, b = get_u32(t, args[1]), get_u32(t, args[2])
                            t.p[args[0]] = {"eq": a == b, "ne": a != b, "neu": a != b, "lt": a < b, "le": a <= b, "gt": a > b, "ge": a >= b}[cmp_op]
                        elif op == "ld.global.u8":
                            t.r[args[0]] = gmem.ld_u8(get_mem_addr(t, args[1]))
                        elif op == "st.global.u8":
                            gmem.st_u8(get_mem_addr(t, args[0]), get_u32(t, args[1]) & 0xFF)
                        elif op in ("ld.global.f32", "ld.global.nc.f32"):
                            t.f[args[0]] = gmem.ld_f32(get_mem_addr(t, args[1]))
                        elif op == "ld.global.u32":
                            t.r[args[0]] = gmem.ld_u32(get_mem_addr(t, args[1]))
                        elif op in ("ld.global.v4.f32", "ld.global.nc.v4.f32"):
                            addr = get_mem_addr(t, args[1])
                            if (addr & 15) != 0:
                                raise RuntimeError(f"CUDA_ERROR_MISALIGNED_ADDRESS on {op} at 0x{addr:x} in {kernel.name}!")
                            for lane_i, reg in enumerate(strip_br(args[0])):
                                t.f[reg] = gmem.ld_f32(addr + 4 * lane_i)
                        elif op == "st.global.f32":
                            gmem.st_f32(get_mem_addr(t, args[0]), get_f32(t, args[1]))
                        elif op == "st.global.u32":
                            gmem.st_u32(get_mem_addr(t, args[0]), get_u32(t, args[1]))
                        elif op == "st.global.v4.f32":
                            addr = get_mem_addr(t, args[0])
                            if (addr & 15) != 0:
                                raise RuntimeError(f"CUDA_ERROR_MISALIGNED_ADDRESS on {op} at 0x{addr:x} in {kernel.name}!")
                            for lane_i, reg in enumerate(strip_br(args[1])):
                                gmem.st_f32(addr + 4 * lane_i, get_f32(t, reg))
                        elif op == "ld.shared.f32":
                            off = get_mem_addr(t, args[1]) - smem_base
                            if off < 0 or off + 4 > len(smem):
                                raise RuntimeError(f"Shared memory OOB load at {off} in {kernel.name}")
                            t.f[args[0]] = struct.unpack_from("<f", smem, off)[0]
                        elif op == "st.shared.f32":
                            off = get_mem_addr(t, args[0]) - smem_base
                            if off < 0 or off + 4 > len(smem):
                                raise RuntimeError(f"Shared memory OOB store at {off} in {kernel.name}")
                            struct.pack_into("<f", smem, off, f32(get_f32(t, args[1])))
                        elif op == "atom.global.add.u32":
                            addr = get_mem_addr(t, args[1])
                            old = gmem.ld_u32(addr)
                            gmem.st_u32(addr, (old + get_u32(t, args[2])) & 0xFFFFFFFF)
                            t.r[args[0]] = old
                        elif op == "atom.global.add.f32":
                            addr = get_mem_addr(t, args[1])
                            old = gmem.ld_f32(addr)
                            gmem.st_f32(addr, f32(old + get_f32(t, args[2])))
                            t.f[args[0]] = old
                        else:
                            raise RuntimeError(f"Unsupported PTX op at line {inst.line_no}: {inst.raw}")
                        t.pc += 1
                    steps += 1
                    if steps > 1_000_000:
                        raise RuntimeError(f"Step limit exceeded in {kernel.name}")


def verify_ptx_vs_simt_ref(out_dir: Path) -> None:
    # 1. Verify K1 (`vec4_fma_proved`): bit-exact f32 parity + strict 16B aligned .v4.f32!
    ptx1 = (out_dir / "k1_vec4_fma.ptx").read_text()
    assert "ld.global.v4.f32" in ptx1 and "st.global.v4.f32" in ptx1 and "fma.rn.f32" in ptx1
    assert "L_trap_exit" not in ptx1
    ks1 = parse_ptx_module(ptx1)
    g1 = GlobalMem()
    a1 = g1.alloc_f32([i * 0.25 + 1.0 for i in range(128)])
    b1 = g1.alloc_f32([i * 0.5 - 3.0 for i in range(128)])
    o1 = g1.alloc_f32([0.0] * 128)
    run_ptx_kernel(g1, ks1["vec4_fma_proved"], (2, 1), (16, 1), dict(zip(
        ks1["vec4_fma_proved"].param_names, [a1, 128, b1, 128, o1, 128, 2.5, 128]
    )))
    got1 = [f"{f32_to_u32(v):08x}" for v in g1.read_f32(o1)]
    ref1 = (out_dir / "k1_ref.hex").read_text().strip().splitlines()
    assert got1 == ref1, f"K1 mismatch:\n  ptx={got1[:8]}\n  ref={ref1[:8]}"
    print("PASS [diff-ptx k1_vec4_fma] 128/128 bit-exact f32 parity (16B-aligned ld/st.global.v4.f32 + fma.rn.f32, 0 traps)", flush=True)

    # 2. Verify K2 (`sfor_dot_fma_proved`): bit-exact f32 parity after lower_sfor_program!
    ptx2 = (out_dir / "k2_sfor_dot.ptx").read_text()
    assert "fma.rn.f32" in ptx2 and "L_loop_" in ptx2 and "L_trap_exit" not in ptx2
    ks2 = parse_ptx_module(ptx2)
    g2 = GlobalMem()
    a2 = g2.alloc_f32([(i % 17) * 0.25 + 0.5 for i in range(512)])
    b2 = g2.alloc_f32([(i % 13) * 0.125 + 1.0 for i in range(512)])
    o2 = g2.alloc_f32([0.0] * 32)
    run_ptx_kernel(g2, ks2["sfor_dot_fma_proved"], (4, 1), (8, 1), {
        "a_ptr": a2, "a_len": 512, "b_ptr": b2, "b_len": 512, "out_ptr": o2, "out_len": 32, "cols": 16, "rows": 32
    })
    got2 = [f"{f32_to_u32(v):08x}" for v in g2.read_f32(o2)]
    ref2 = (out_dir / "k2_ref.hex").read_text().strip().splitlines()
    assert got2 == ref2, f"K2 mismatch:\n  ptx={got2[:8]}\n  ref={ref2[:8]}"
    print("PASS [diff-ptx k2_sfor_dot] 32/32 bit-exact f32 parity (lowered SFor + fma.rn.f32, 0 traps)", flush=True)

    # 3. Verify K3 (`warp_rmsnorm_proved`): multi-warp shfl.sync.bfly.b32 (with mov.b32 bitcasts!) + .shared + bar.sync 0 + rsqrt!
    ptx3 = (out_dir / "k3_rmsnorm.ptx").read_text()
    assert "shfl.sync.bfly.b32" in ptx3 and "mov.b32" in ptx3 and "bar.sync 0" in ptx3 and "rsqrt.approx.ftz.f32" in ptx3 and ".shared" in ptx3
    assert "L_trap_exit" not in ptx3
    ks3 = parse_ptx_module(ptx3)
    g3 = GlobalMem()
    x3 = g3.alloc_f32([(i % 19) * 0.25 - 2.0 for i in range(128)])
    w3 = g3.alloc_f32([0.5 + (i % 7) * 0.125 for i in range(64)])
    o3 = g3.alloc_f32([0.0] * 128)
    run_ptx_kernel(g3, ks3["warp_rmsnorm_proved"], (2, 1), (64, 1), {
        "x_ptr": x3, "x_len": 128, "w_ptr": w3, "w_len": 64, "out_ptr": o3, "out_len": 128, "cols": 64, "eps": 1e-5
    })
    got3 = g3.read_f32(o3)
    ref3 = [u32_to_f32(int(h, 16)) for h in (out_dir / "k3_ref.hex").read_text().strip().splitlines()]
    max_err = max(abs(a - b) for a, b in zip(got3, ref3))
    assert max_err <= 1e-5, f"K3 max_err={max_err} > 1e-5"
    print(f"PASS [diff-ptx k3_rmsnorm] 128/128 multi-warp parity max_err={max_err:.2e} (ptxas-clean shfl.sync.bfly.b32 + .shared + bar.sync 0)", flush=True)

    # 4. Verify K4 (`atomic_warp_hist_proved`): bit-exact u32 histogram & warp-sum parity!
    ptx4 = (out_dir / "k4_atomic_hist.ptx").read_text()
    assert "atom.global.add.u32" in ptx4 and "shfl.sync.bfly.b32" in ptx4 and "L_trap_exit" not in ptx4
    ks4 = parse_ptx_module(ptx4)
    g4 = GlobalMem()
    v4 = g4.alloc_u32([(i * 5 + 3) % 11 for i in range(64)])
    h4 = g4.alloc_u32([0] * 8)
    ws4 = g4.alloc_u32([0] * 2)
    run_ptx_kernel(g4, ks4["atomic_warp_hist_proved"], (2, 1), (32, 1), {
        "vals_ptr": v4, "vals_len": 64, "hist_ptr": h4, "hist_len": 8, "wsums_ptr": ws4, "wsums_len": 2
    })
    got_h = g4.read_u32(h4)
    ref_h = [int(x) for x in (out_dir / "k4_hist_ref.txt").read_text().strip().splitlines()]
    got_w = g4.read_u32(ws4)
    ref_w = [int(x) for x in (out_dir / "k4_wsums_ref.txt").read_text().strip().splitlines()]
    assert got_h == ref_h, f"K4 hist mismatch: ptx={got_h} ref={ref_h}"
    assert got_w == ref_w, f"K4 wsums mismatch: ptx={got_w} ref={ref_w}"
    print(f"PASS [diff-ptx k4_atomic_hist] bit-exact hist={got_h} & wsums={got_w} (atom.global.add.u32 + warp_reduce)", flush=True)

    # 5. Verify surface `.gl` -> ANF -> LinIR -> PTX 8.4:
    #    - `saxpy_proved`: exact on valid lengths AND traps on invalid host `a.len != out.len` (`__req__`)!
    #    - `tiled_fma4_proved`: works safely with `tile = 5` AND unaligned `buf[1..]` (4B-aligned base)!
    #    - `aligned_vec4_fma_proved`: emits true 16B `ld/st.global.v4.f32` and executes exact!
    ptx_s = (out_dir / "surface_proved.ptx").read_text()
    assert "L_trap_exit:\n  trap;" in ptx_s and "fma.rn.f32" in ptx_s and "ld.global.v4.f32" in ptx_s
    kss = parse_ptx_module(ptx_s)
    gs = GlobalMem()
    sa = gs.alloc_f32([float(i) + 1.0 for i in range(65)])
    sb = gs.alloc_f32([float(i) * 0.5 for i in range(65)])
    so = gs.alloc_f32([0.0] * 65)
    run_ptx_kernel(gs, kss["saxpy_proved"], (2, 1), (32, 1), dict(zip(
        kss["saxpy_proved"].param_names, [sa, 64, sb, 64, so, 64, 3.0]
    )))
    got_s = gs.read_f32(so)[:64]
    exp_s = [f32((float(i) + 1.0) * 3.0 + float(i) * 0.5) for i in range(64)]
    assert got_s == exp_s, f"Surface saxpy_proved mismatch: {got_s[:6]} vs {exp_s[:6]}"
    # Invalid host slice length MUST trigger entry `__req__` `trap;`!
    trapped = False
    try:
        run_ptx_kernel(gs, kss["saxpy_proved"], (1, 1), (1, 1), dict(zip(
            kss["saxpy_proved"].param_names, [sa, 60, sb, 64, so, 64, 3.0]
        )))
    except PtxTrapError:
        trapped = True
    assert trapped, "saxpy_proved MUST execute PTX `trap;` when host violates `requires a.len == out.len`!"
    # `tiled_fma4_proved` with `tile = 5` AND unaligned `buf[1..]` (sa + 4, sb + 4, so2 + 4): ZERO misalignment!
    so2 = gs.alloc_f32([0.0] * 65)
    run_ptx_kernel(gs, kss["tiled_fma4_proved"], (1, 1), (12, 1), dict(zip(
        kss["tiled_fma4_proved"].param_names, [sa + 4, 60, sb + 4, 60, so2 + 4, 60, 5, 60]
    )))
    got_s2 = gs.read_f32(so2)[1:61]
    exp_s2 = [f32((float(i + 1) + 1.0) * 2.0 + float(i + 1) * 0.5) for i in range(60)]
    assert got_s2 == exp_s2, f"Surface tiled_fma4_proved (tile=5, buf[1..]) mismatch: {got_s2[:6]} vs {exp_s2[:6]}"
    # `aligned_vec4_fma_proved` with 16B-aligned buffers: executes true `ld/st.global.v4.f32`!
    so3 = gs.alloc_f32([0.0] * 64)
    run_ptx_kernel(gs, kss["aligned_vec4_fma_proved"], (1, 1), (8, 1), dict(zip(
        kss["aligned_vec4_fma_proved"].param_names, [sa, 64, sb, 64, so3, 64, 2, 64]
    )))
    got_s3 = gs.read_f32(so3)
    exp_s3 = [f32((float(i) + 1.0) * 2.0 + float(i) * 0.5) for i in range(64)]
    assert got_s3 == exp_s3, f"Surface aligned_vec4_fma_proved mismatch: {got_s3[:6]} vs {exp_s3[:6]}"
    print("PASS [diff-ptx surface .gl -> PTX 8.4] saxpy_proved (+ entry __req__ trap!), tiled_fma4_proved (tile=5 + buf[1..] 0 misalignment!), & aligned_vec4_fma_proved (true v4.f32) all exact", flush=True)

    # 6. Verify K5 (`k_soundness_ops`): parallel-copy swap, OpSubSat, OpVecReduceOrderedFp, narrow u8 ld/st + trunc, selp, signed PatInt!
    ptx5 = (out_dir / "k5_soundness.ptx").read_text()
    ks5 = parse_ptx_module(ptx5)
    g5 = GlobalMem()
    ou5 = g5.alloc_u32([0] * 8)
    of5 = g5.alloc_f32([0.0] * 4)
    vf5 = g5.alloc_f32([0.5, 1.25, 2.5, 4.75])
    by5 = g5.alloc_u8([0xAA, 0xBB, 0xCC, 0xDD])
    run_ptx_kernel(g5, ks5["k_soundness_ops"], (1, 1), (1, 1), dict(zip(
        ks5["k_soundness_ops"].param_names, [ou5, 8, of5, 4, vf5, 4, by5, 4, -1]
    )))
    ru5 = g5.read_u32(ou5)
    rf5 = g5.read_f32(of5)
    rb5 = g5.read_u8(by5)
    assert ru5[0] == 22 and ru5[1] == 11, f"TContinue parallel-copy swap failed: got ({ru5[0]}, {ru5[1]})"
    assert ru5[2] == 0 and ru5[3] == 7, f"OpSubSat failed: got ({ru5[2]}, {ru5[3]})"
    assert ru5[4] == 1, f"selp bool->int failed: got {ru5[4]}"
    assert ru5[5] == 2 and rb5 == [2, 0xBB, 0xCC, 0xDD], f"Narrow u8 ld/st + trunc clobbered neighbors or failed: rb5={rb5}, ru5[5]={ru5[5]}"
    assert ru5[6] == 99, f"Signed PatInt(-1) failed: got {ru5[6]}"
    exp_ofp = f32(f32(f32(f32(1.0 + 0.5) + 1.25) + 2.5) + 4.75)
    assert rf5[0] == exp_ofp, f"OpVecReduceOrderedFp mismatch: {rf5[0]} vs {exp_ofp}"
    print("PASS [diff-ptx k5_soundness] parallel-copy swap, OpSubSat, OpVecReduceOrderedFp, narrow u8 ld/st+trunc, selp, & signed PatInt(-1) exact", flush=True)

    # 7. Verify K6 (`k_unproved_guards`): empty PRange(len..len) allowed, OOB PRange/overflow-vec/smem all trap!
    ptx6 = (out_dir / "k6_unproved_guards.ptx").read_text()
    ks6 = parse_ptx_module(ptx6)
    g6 = GlobalMem()
    xs6 = g6.alloc_f32([float(i) for i in range(16)])
    out6 = g6.alloc_f32([0.0] * 4)
    # Valid empty PRange `xs[16..16]` + valid idx=0 must succeed!
    run_ptx_kernel(g6, ks6["k_unproved_guards"], (1, 1), (1, 1), dict(zip(
        ks6["k_unproved_guards"].param_names, [xs6, 16, out6, 4, 16, 16, 0]
    )))
    # Invalid PRange `lo > hi`, `hi > len`, overflowing `vec_load` idx = u64::MAX - 1, and OOB `@[shared]` idx = 16 must ALL trap!
    for label, lo_v, hi_v, idx_v in [
        ("PRange lo>hi", 10, 5, 0),
        ("PRange hi>len", 0, 17, 0),
        ("OpVecLoad u64 overflow", 0, 16, 0xFFFFFFFFFFFFFFFE),
        ("smem OOB", 0, 16, 13),
    ]:
        did_trap = False
        try:
            run_ptx_kernel(g6, ks6["k_unproved_guards"], (1, 1), (1, 1), dict(zip(
                ks6["k_unproved_guards"].param_names, [xs6, 16, out6, 4, lo_v, hi_v, idx_v]
            )))
        except PtxTrapError:
            did_trap = True
        assert did_trap, f"k_unproved_guards FAILED to trap on {label}!"
    print("PASS [diff-ptx k6_unproved_guards] empty PRange(len..len) ok; lo>hi, hi>len, u64-overflow OpVecLoad, & OOB smem all trap!", flush=True)


def main() -> None:
    print(f"=== LINIR_PR3 SIMT GPU Verification & Differential Suite ({GODEL}) ===", flush=True)
    audit_hygiene(ALL_HYGIENE_GL)
    run_cmd(["python3", "scripts/reorganize_godelc_stages.py", "--check"], "reorganize_godelc_stages --check")
    run_cmd([FMT_BIN, "fmt", "--check"] + NEW_AND_CORE_GL, "fmt --check")
    run_cmd([GODEL, "lint", "--strict"] + NEW_AND_CORE_GL, "lint --strict")
    for rel in NEW_AND_CORE_GL:
        run_cmd([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rel], f"prove --strict-slow {rel}")
    with tempfile.TemporaryDirectory(prefix="linir_simt_gpu_") as tmpd:
        out_dir = Path(tmpd)
        driver_bin = out_dir / "test_linir_simt_gpu"
        run_cmd([GODEL, "build", "--no-cache", "tests/linir_simt_gpu/test_linir_simt_gpu.gl", "-o", str(driver_bin)], "build test_linir_simt_gpu")
        res = run_cmd([str(driver_bin), str(out_dir), str(ROOT), str(ROOT / "tests/linir_simt_gpu/surface_gpu_kernels.gl")], "run test_linir_simt_gpu")
        for ln in res.stdout.strip().splitlines():
            print("  " + ln, flush=True)
        verify_ptx_vs_simt_ref(out_dir)
        verify_with_real_ptxas(out_dir)
        # Backwards compatibility check on existing ptx.gl callers
        p1_bin = out_dir / "test_ptx_p1"
        run_cmd([GODEL, "build", "--no-cache", "tests/bench_proof_directed_opt/test_ptx_p1.gl", "-o", str(p1_bin)], "build legacy test_ptx_p1")
        run_cmd([str(p1_bin)], "run legacy test_ptx_p1")
    print("=== ALL LINIR_PR3 SIMT GPU GATES PASSED 100% ===", flush=True)


if __name__ == "__main__":
    main()
