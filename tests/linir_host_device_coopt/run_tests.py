#!/usr/bin/env python3
"""End-to-End Differential & Soundness Suite for `LINIR_PR4_HOST_DEVICE_COOPT`
(Host<->Device Launch-Boundary Co-Optimization & Dual-Vendor GPU Lowering).

Verification Gates Enforced:
  1. Static hygiene (`0 ! Div`, `0` axioms / `sorry` / `assume`) across all new & touched `.gl` files.
  2. `python3 scripts/reorganize_godelc_stages.py --check`.
  3. `./bin/godel fmt --check` + `./bin/godel lint --strict`.
  4. `./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500` on ALL new & touched `.gl` files.
  5. Native build & execution of `tests/linir_host_device_coopt/test_linir_host_device_coopt.gl`:
     - Pillar 1: Host `OpAlloc` (`RRepeat`/`OpVecWithCapacity`) -> kernel launch specializes
       ordinary parameter names (`a, b, out`) to `.v4` (`ld.global.v4.f32`/`st.global.v4.f32`
       on PTX, `global_load_dwordx4`/`global_store_dwordx4` on `gfx942`, `global_load_b128`/
       `global_store_b128` on `gfx1100`), while unspecialized public entrypoints remain scalar
       and misaligned `buf[1..]` subslices & mixed launch sites fail closed!
     - Pillar 2: Producer->Consumer elementwise kernel fusion (`k_relu_scale` -> `k_fma_bias`)
       eliminates global VRAM traffic for `tmp` (2 global loads + 1 global store total), removes
       dead host `tmp` allocation, matches unfused CPU-SIMT bit-for-bit, and fails closed across
       6 negative tests (host escape, `tmp[gid ^ 1]`, `tmp[gid + 1]`, grid/block mismatch,
       barrier, argument aliasing).
     - Pillar 3: Dual-vendor parity across NVIDIA PTX 8.4 (`sm_90a`) and AMDGPU (`gfx942` CDNA3
       & `gfx1100` RDNA3) with identical `lp_verify_proved_clean_set` proof-clean gating
       (`0` bounds traps on proved kernels, `trap;` / `s_trap 2` on unproved & forged-SHA kernels).
  6. Real `llvm-mc` ELF64 object assembly verification for EVERY emitted `.gfx942.s` & `.gfx1100.s`
     kernel (plus NVIDIA `ptxas` when installed).
  7. Dual-vendor multi-warp Virtual GPU differential execution (PTX 8.4 + AMDGPU `gfx942`)
     against CPU-SIMT (`simt_run_kernel_grid`) reference outputs + runtime `trap;` / `s_trap 2` checks.
"""

from __future__ import annotations

import glob
import importlib.util
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

PR4_GL_FILES = [
    "godelc/lin/vec/host_device.gl",
    "godelc/codegen/lin_ptx.gl",
    "godelc/codegen/lin_amdgpu.gl",
    "tests/linir_host_device_coopt/surface_dual_vendor_kernels.gl",
    "tests/linir_host_device_coopt/test_linir_host_device_coopt.gl",
]


class AmdgpuTrapError(RuntimeError):
    """Raised when a simulated AMDGPU wavefront executes `s_trap 2`."""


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


def find_llvm_mc() -> Optional[str]:
    for cand in ["llvm-mc-18", "llvm-mc", "/usr/bin/llvm-mc-18", "/usr/bin/llvm-mc"]:
        p = shutil.which(cand) if not cand.startswith("/") else (cand if os.access(cand, os.X_OK) else None)
        if p:
            return p
    return None


def find_ptxas() -> Optional[str]:
    p = shutil.which("ptxas")
    if p:
        return p
    cands = ["/usr/local/cuda/bin/ptxas", "/opt/cuda/bin/ptxas"] + sorted(
        glob.glob("/usr/local/cuda-*/bin/ptxas"), reverse=True
    )
    for c in cands:
        if os.access(c, os.X_OK):
            return c
    return None


def find_llvm_objdump() -> Optional[str]:
    for cand in ["llvm-objdump-18", "llvm-objdump", "/usr/bin/llvm-objdump-18", "/usr/bin/llvm-objdump"]:
        p = shutil.which(cand) if not cand.startswith("/") else (cand if os.access(cand, os.X_OK) else None)
        if p:
            return p
    return None


def _extract_rodata_bytes(obj_path: Path) -> bytes:
    objdump = find_llvm_objdump()
    if objdump is None:
        sys.stderr.write("FAIL [llvm-objdump] llvm-objdump not found for .rodata KD verification\n")
        sys.exit(1)
    r = subprocess.run([objdump, "-s", "-j", ".rodata", str(obj_path)], capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(f"FAIL [llvm-objdump {obj_path.name}] exit={r.returncode}\n{r.stderr}\n")
        sys.exit(1)
    raw = bytearray()
    for ln in r.stdout.splitlines():
        parts = ln.strip().split()
        if parts and len(parts[0]) == 4 and all(c in "0123456789abcdef" for c in parts[0]):
            for word in parts[1:5]:
                if len(word) % 2 == 0 and all(c in "0123456789abcdef" for c in word):
                    raw.extend(bytes.fromhex(word))
    return bytes(raw)


def verify_amdgpu_with_llvm_mc(out_dir: Path) -> None:
    llvm_mc = find_llvm_mc()
    if llvm_mc is None:
        sys.stderr.write("FAIL [llvm-mc] llvm-mc not found for AMDGPU assembly verification\n")
        sys.exit(1)
    for cpu, suffix in [("gfx942", "*.gfx942.s"), ("gfx1100", "*.gfx1100.s")]:
        files = sorted(out_dir.glob(suffix))
        if not files:
            sys.stderr.write(f"FAIL [llvm-mc {cpu}] no {suffix} files emitted\n")
            sys.exit(1)
        for sf in files:
            obj = sf.with_suffix(".o")
            r = subprocess.run(
                [llvm_mc, "-triple=amdgcn-amd-amdhsa", f"-mcpu={cpu}", "-filetype=obj", str(sf), "-o", str(obj)],
                capture_output=True,
                text=True,
            )
            if r.returncode != 0:
                sys.stderr.write(f"FAIL [llvm-mc {cpu} {sf.name}] exit={r.returncode}\n{r.stderr}\n")
                sys.exit(1)
            sz = obj.stat().st_size
            print(f"PASS [llvm-mc {cpu} {sf.name}] assembled cleanly ({sz} B ELF64)", flush=True)
            kd_bin = sf.with_suffix(".kd.bin")
            if kd_bin.exists():
                got_kd = kd_bin.read_bytes()
                exp_kd = _extract_rodata_bytes(obj)
                if got_kd != exp_kd:
                    sys.stderr.write(
                        f"FAIL [A7 kd_bytes parity {cpu} {sf.name}] 64B descriptor mismatch!\n"
                        f"  got={got_kd.hex()}\n  exp={exp_kd.hex()}\n"
                    )
                    sys.exit(1)
                print(f"PASS [A7 kd_bytes {cpu} {sf.name}] 64/64 bytes BIT-EXACT vs llvm-mc .rodata!", flush=True)


def verify_ptx_with_ptxas(out_dir: Path) -> None:
    ptxas = find_ptxas()
    if ptxas is None:
        print("SKIP [ptxas] NVIDIA ptxas not installed on host (PTX virtual GPU executor still validates)", flush=True)
        return
    for pf in sorted(out_dir.glob("*.ptx")):
        cubin = pf.with_suffix(".cubin")
        r = subprocess.run([ptxas, "--gpu-name=sm_90a", str(pf), "-o", str(cubin)], capture_output=True, text=True)
        if r.returncode != 0:
            sys.stderr.write(f"FAIL [ptxas {pf.name}] exit={r.returncode}\n{r.stderr}\n")
            sys.exit(1)
        print(f"PASS [ptxas {pf.name}] assembled cleanly", flush=True)


# ---------------------------------------------------------------------------
# Float/Int Helpers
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


# ---------------------------------------------------------------------------
# AMDGPU `gfx942` (CDNA3) Multi-Wavefront Virtual GPU Simulator
# Supports full HSA dispatch/kernarg ABI, EXEC mask predication, 16B-aligned
# `global_load_dwordx4`/`global_store_dwordx4`, `ds_read_b32`/`ds_write_b32`,
# `s_barrier`, `ds_swizzle_b32` BITMASK_PERM, DPP `quad_perm`, `global_atomic_add`,
# `v_fma_f32`, `v_rsq_f32_e32`, and real `s_trap 2` abort semantics!
# ---------------------------------------------------------------------------
@dataclass
class AmdKernel:
    name: str
    insts: List[Tuple[str, List[str]]]
    labels: Dict[str, int]


def parse_amdgpu_asm(asm_text: str) -> Dict[str, AmdKernel]:
    kernels: Dict[str, AmdKernel] = {}
    cur_name: Optional[str] = None
    cur_insts: List[Tuple[str, List[str]]] = []
    cur_labels: Dict[str, int] = {}
    in_text = False
    for raw in asm_text.splitlines():
        line = raw.split(";")[0].split("//")[0].strip()
        if not line:
            continue
        if line == ".text":
            in_text = True
            continue
        if line == ".rodata":
            if cur_name is not None:
                kernels[cur_name] = AmdKernel(cur_name, cur_insts, cur_labels)
                cur_name = None
            in_text = False
            continue
        if not in_text or line.startswith((".globl", ".p2align", ".type")):
            continue
        if line.endswith(":"):
            lbl = line[:-1].strip()
            if cur_name is None and not lbl.startswith("."):
                cur_name = lbl
                cur_insts = []
                cur_labels = {}
            else:
                cur_labels[lbl] = len(cur_insts)
            continue
        if cur_name is None:
            continue
        parts = line.split(None, 1)
        op = parts[0]
        rest = parts[1] if len(parts) > 1 else ""
        # Split operands respecting brackets `[...]` and parentheses `(...)`
        ops: List[str] = []
        buf: List[str] = []
        depth = 0
        for ch in rest:
            if ch in "[{(":
                depth += 1
                buf.append(ch)
            elif ch in "]})":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                tok = "".join(buf).strip()
                if tok:
                    ops.append(tok)
                buf = []
            else:
                buf.append(ch)
        tok = "".join(buf).strip()
        if tok:
            ops.append(tok)
        cur_insts.append((op, ops))
    if cur_name is not None:
        kernels[cur_name] = AmdKernel(cur_name, cur_insts, cur_labels)
    return kernels


def _parse_vreg(tok: str) -> int:
    m = re.fullmatch(r"v(\d+)", tok)
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"v\[(\d+):(\d+)\]", tok)
    if m:
        return int(m.group(1))
    raise ValueError(f"bad vgpr token: {tok!r}")


def _parse_sreg(tok: str) -> int:
    m = re.fullmatch(r"s(\d+)", tok)
    if m:
        return int(m.group(1))
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", tok)
    if m:
        return int(m.group(1))
    raise ValueError(f"bad sgpr token: {tok!r}")


def _parse_imm(tok: str) -> int:
    tok = tok.strip()
    if tok.startswith(("0x", "0X")):
        return int(tok, 16)
    return int(tok, 10)


def u64_to_f64(u: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", u & 0xFFFFFFFFFFFFFFFF))[0]


def f64_to_u64(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def run_amdgpu_gfx942(
    kernel: AmdKernel,
    grid_x: int,
    block_x: int,
    kernargs: bytes,
    gmem: bytearray,
    grid_y: int = 1,
    grid_z: int = 1,
    block_y: int = 1,
    block_z: int = 1,
) -> None:
    """Lockstep workgroup / wavefront simulator for AMDGPU `gfx942` (CDNA3, ABI v5 packed v0)."""
    # Build 64-byte HSA AQL dispatch packet: grid_size_{x,y,z} = total work-items (`grid_blocks * block_threads`)!
    dispatch_pkt = bytearray(64)
    struct.pack_into("<HHH", dispatch_pkt, 4, block_x, block_y, block_z)
    struct.pack_into("<III", dispatch_pkt, 12, grid_x * block_x, grid_y * block_y, grid_z * block_z)
    DISPATCH_BASE = 0x0001_0000_0000_0000
    KERNARG_BASE = 0x0002_0000_0000_0000

    total_block_threads = block_x * block_y * block_z
    for bz in range(grid_z):
      for by in range(grid_y):
        for bx in range(grid_x):
          lds = bytearray(65536)
          # Split workgroup into 64-lane CDNA3 wavefronts
          num_waves = (total_block_threads + 63) // 64
          waves = []
          for wi in range(num_waves):
              w_lanes = min(64, total_block_threads - wi * 64)
              init_exec = (1 << w_lanes) - 1
              sgprs = [0] * 128
              sgprs[0] = DISPATCH_BASE & 0xFFFFFFFF
              sgprs[1] = (DISPATCH_BASE >> 32) & 0xFFFFFFFF
              sgprs[2] = KERNARG_BASE & 0xFFFFFFFF
              sgprs[3] = (KERNARG_BASE >> 32) & 0xFFFFFFFF
              sgprs[4] = bx
              sgprs[5] = by
              sgprs[6] = bz
              vgprs = [[0] * 256 for _ in range(w_lanes)]
              for l in range(w_lanes):
                  lin = wi * 64 + l
                  tx = lin % block_x
                  ty = (lin // block_x) % block_y
                  tz = lin // (block_x * block_y)
                  vgprs[l][0] = (tz << 20) | (ty << 10) | tx
              waves.append(
                  {
                      "pc": 0,
                      "done": False,
                      "at_barrier": False,
                      "lanes": w_lanes,
                      "exec": init_exec,
                      "vcc": 0,
                      "s": sgprs,
                      "v": vgprs,
                  }
              )

          def read_src32(w: dict, lane: int, tok: str) -> int:
              if tok.startswith("v"):
                  return w["v"][lane][_parse_vreg(tok)] & 0xFFFFFFFF
              if tok.startswith("s"):
                  return w["s"][_parse_sreg(tok)] & 0xFFFFFFFF
              return _parse_imm(tok) & 0xFFFFFFFF

          def read_v64(w: dict, lane: int, tok: str) -> int:
              r = _parse_vreg(tok)
              return (w["v"][lane][r] & 0xFFFFFFFF) | ((w["v"][lane][r + 1] & 0xFFFFFFFF) << 32)

          def read_f64_src(w: dict, lane: int, tok: str) -> float:
              t = tok.strip()
              neg = False
              if t.startswith("-"):
                  neg = True
                  t = t[1:].strip()
              if t.startswith("v"):
                  val = u64_to_f64(read_v64(w, lane, t))
              else:
                  val = float(t)
              return -val if neg else val

          def write_v64(w: dict, lane: int, tok: str, val: int) -> None:
              r = _parse_vreg(tok)
              w["v"][lane][r] = val & 0xFFFFFFFF
              w["v"][lane][r + 1] = (val >> 32) & 0xFFFFFFFF

          def read_s64(w: dict, tok: str) -> int:
              r = _parse_sreg(tok)
              return (w["s"][r] & 0xFFFFFFFF) | ((w["s"][r + 1] & 0xFFFFFFFF) << 32)

          def write_s64(w: dict, tok: str, val: int) -> None:
              r = _parse_sreg(tok)
              w["s"][r] = val & 0xFFFFFFFF
              w["s"][r + 1] = (val >> 32) & 0xFFFFFFFF

          def read_smem(base: int, off: int, nbytes: int) -> bytes:
              if base == DISPATCH_BASE:
                  return bytes(dispatch_pkt[off : off + nbytes])
              if base == KERNARG_BASE:
                  return bytes(kernargs[off : off + nbytes])
              raise RuntimeError(f"unexpected SMEM base {hex(base)}")

          steps = 0
          while any(not w["done"] for w in waves):
              steps += 1
              if steps > 200000:
                  raise RuntimeError(f"AMDGPU virtual execution exceeded step limit in {kernel.name}")
              if all(w["at_barrier"] or w["done"] for w in waves):
                  for w in waves:
                      if w["at_barrier"]:
                          w["at_barrier"] = False
                          w["pc"] += 1
              for w in waves:
                  if w["done"] or w["at_barrier"]:
                      continue
                  if w["pc"] >= len(kernel.insts):
                      w["done"] = True
                      continue
                  op, ops = kernel.insts[w["pc"]]
                  w["pc"] += 1
                  ex = w["exec"]
                  wlanes = w["lanes"]

                  if op == "s_endpgm":
                      w["done"] = True
                  elif op == "s_waitcnt":
                      pass
                  elif op == "s_barrier":
                      w["at_barrier"] = True
                      w["pc"] -= 1
                  elif op == "s_trap":
                      if ex != 0:
                          raise AmdgpuTrapError(f"s_trap {ops[0] if ops else ''} fired with exec={hex(ex)}")
                  elif op == "s_branch":
                      w["pc"] = kernel.labels[ops[0]]
                  elif op == "s_cbranch_execz":
                      if ex == 0:
                          w["pc"] = kernel.labels[ops[0]]
                  elif op == "s_cbranch_vccz":
                      if (w["vcc"] & ex) == 0:
                          w["pc"] = kernel.labels[ops[0]]
                  elif op == "s_cbranch_vccnz":
                      if (w["vcc"] & ex) != 0:
                          w["pc"] = kernel.labels[ops[0]]
                  elif op == "s_load_dword":
                      sd = _parse_sreg(ops[0])
                      base = read_s64(w, ops[1])
                      off = _parse_imm(ops[2])
                      w["s"][sd] = struct.unpack("<I", read_smem(base, off, 4))[0]
                  elif op == "s_load_dwordx2":
                      base = read_s64(w, ops[1])
                      off = _parse_imm(ops[2])
                      val = struct.unpack("<Q", read_smem(base, off, 8))[0]
                      write_s64(w, ops[0], val)
                  elif op == "s_and_b32":
                      w["s"][_parse_sreg(ops[0])] = (
                          (w["s"][_parse_sreg(ops[1])] if ops[1].startswith("s") else _parse_imm(ops[1]))
                          & (w["s"][_parse_sreg(ops[2])] if ops[2].startswith("s") else _parse_imm(ops[2]))
                      ) & 0xFFFFFFFF
                  elif op == "s_lshr_b32":
                      w["s"][_parse_sreg(ops[0])] = (
                          (w["s"][_parse_sreg(ops[1])] & 0xFFFFFFFF) >> (_parse_imm(ops[2]) & 31)
                      ) & 0xFFFFFFFF
                  elif op == "s_and_saveexec_b64":
                      write_s64(w, ops[0], ex)
                      w["exec"] = ex & w["vcc"]
                  elif op == "s_xor_b64":
                      if ops[0] == "exec":
                          w["exec"] = (w["exec"] ^ read_s64(w, ops[2])) & ((1 << wlanes) - 1)
                  elif op == "s_mov_b64":
                      if ops[0] == "exec":
                          w["exec"] = read_s64(w, ops[1]) & ((1 << wlanes) - 1)
                      elif ops[1] == "exec":
                          write_s64(w, ops[0], ex)
                  elif op == "v_mov_b32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = read_src32(w, l, ops[1])
                  elif op == "v_bfe_u32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              src = read_src32(w, l, ops[1])
                              off = read_src32(w, l, ops[2]) & 31
                              wid = read_src32(w, l, ops[3]) & 31
                              w["v"][l][vd] = (src >> off) & ((1 << wid) - 1) if wid > 0 else 0
                  elif op == "v_bfe_i32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              src = read_src32(w, l, ops[1])
                              off = read_src32(w, l, ops[2]) & 31
                              wid = read_src32(w, l, ops[3]) & 31
                              if wid == 0:
                                  w["v"][l][vd] = 0
                              else:
                                  val = (src >> off) & ((1 << wid) - 1)
                                  if val & (1 << (wid - 1)):
                                      val -= 1 << wid
                                  w["v"][l][vd] = val & 0xFFFFFFFF
                  elif op == "v_add_u32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = (read_src32(w, l, ops[1]) + read_src32(w, l, ops[2])) & 0xFFFFFFFF
                  elif op == "v_sub_u32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = (read_src32(w, l, ops[1]) - read_src32(w, l, ops[2])) & 0xFFFFFFFF
                  elif op == "v_add_co_u32_e32":
                      vd = _parse_vreg(ops[0])
                      new_vcc = 0
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              s = read_src32(w, l, ops[2]) + read_src32(w, l, ops[3])
                              w["v"][l][vd] = s & 0xFFFFFFFF
                              if s > 0xFFFFFFFF:
                                  new_vcc |= 1 << l
                      w["vcc"] = new_vcc
                  elif op == "v_addc_co_u32_e32":
                      vd = _parse_vreg(ops[0])
                      new_vcc = 0
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              c = (w["vcc"] >> l) & 1
                              s = read_src32(w, l, ops[2]) + read_src32(w, l, ops[3]) + c
                              w["v"][l][vd] = s & 0xFFFFFFFF
                              if s > 0xFFFFFFFF:
                                  new_vcc |= 1 << l
                      w["vcc"] = new_vcc
                  elif op == "v_sub_co_u32_e32":
                      vd = _parse_vreg(ops[0])
                      new_vcc = 0
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = read_src32(w, l, ops[2])
                              b = read_src32(w, l, ops[3])
                              w["v"][l][vd] = (a - b) & 0xFFFFFFFF
                              if a < b:
                                  new_vcc |= 1 << l
                      w["vcc"] = new_vcc
                  elif op == "v_subb_co_u32_e32":
                      vd = _parse_vreg(ops[0])
                      new_vcc = 0
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = read_src32(w, l, ops[2])
                              b = read_src32(w, l, ops[3])
                              c = (w["vcc"] >> l) & 1
                              w["v"][l][vd] = (a - b - c) & 0xFFFFFFFF
                              if a < b + c:
                                  new_vcc |= 1 << l
                      w["vcc"] = new_vcc
                  elif op == "v_mul_lo_u32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = (read_src32(w, l, ops[1]) * read_src32(w, l, ops[2])) & 0xFFFFFFFF
                  elif op == "v_mul_hi_u32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = ((read_src32(w, l, ops[1]) * read_src32(w, l, ops[2])) >> 32) & 0xFFFFFFFF
                  elif op == "v_lshlrev_b32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = (read_src32(w, l, ops[2]) << (read_src32(w, l, ops[1]) & 31)) & 0xFFFFFFFF
                  elif op == "v_lshrrev_b32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = (read_src32(w, l, ops[2]) >> (read_src32(w, l, ops[1]) & 31)) & 0xFFFFFFFF
                  elif op == "v_ashrrev_i32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = (to_s32(read_src32(w, l, ops[2])) >> (read_src32(w, l, ops[1]) & 31)) & 0xFFFFFFFF
                  elif op == "v_lshlrev_b64":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              sh = read_src32(w, l, ops[1]) & 63
                              write_v64(w, l, ops[0], (read_v64(w, l, ops[2]) << sh) & 0xFFFFFFFFFFFFFFFF)
                  elif op == "v_lshrrev_b64":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              sh = read_src32(w, l, ops[1]) & 63
                              write_v64(w, l, ops[0], (read_v64(w, l, ops[2]) >> sh) & 0xFFFFFFFFFFFFFFFF)
                  elif op == "v_ashrrev_i64":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              sh = read_src32(w, l, ops[1]) & 63
                              write_v64(w, l, ops[0], (to_s64(read_v64(w, l, ops[2])) >> sh) & 0xFFFFFFFFFFFFFFFF)
                  elif op in ("v_and_b32_e32", "v_or_b32_e32", "v_xor_b32_e32"):
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a, b = read_src32(w, l, ops[1]), read_src32(w, l, ops[2])
                              w["v"][l][vd] = (a & b) if op == "v_and_b32_e32" else ((a | b) if op == "v_or_b32_e32" else (a ^ b))
                  elif op == "v_add_f32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = f32_to_u32(f32(u32_to_f32(read_src32(w, l, ops[1])) + u32_to_f32(read_src32(w, l, ops[2]))))
                  elif op == "v_sub_f32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = f32_to_u32(f32(u32_to_f32(read_src32(w, l, ops[1])) - u32_to_f32(read_src32(w, l, ops[2]))))
                  elif op == "v_mul_f32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = f32_to_u32(f32(u32_to_f32(read_src32(w, l, ops[1])) * u32_to_f32(read_src32(w, l, ops[2]))))
                  elif op == "v_fma_f32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = u32_to_f32(read_src32(w, l, ops[1]))
                              b = u32_to_f32(read_src32(w, l, ops[2]))
                              c = u32_to_f32(read_src32(w, l, ops[3]))
                              w["v"][l][vd] = f32_to_u32(f32(math.fma(a, b, c) if hasattr(math, "fma") else (a * b + c)))
                  elif op == "v_add_f64":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = read_f64_src(w, l, ops[1])
                              b = read_f64_src(w, l, ops[2])
                              write_v64(w, l, ops[0], f64_to_u64(a + b))
                  elif op == "v_mul_f64":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = read_f64_src(w, l, ops[1])
                              b = read_f64_src(w, l, ops[2])
                              write_v64(w, l, ops[0], f64_to_u64(a * b))
                  elif op == "v_fma_f64":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = read_f64_src(w, l, ops[1])
                              b = read_f64_src(w, l, ops[2])
                              c = read_f64_src(w, l, ops[3])
                              val = math.fma(a, b, c) if hasattr(math, "fma") else (a * b + c)
                              write_v64(w, l, ops[0], f64_to_u64(val))
                  elif op == "v_rcp_f64_e32":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = read_f64_src(w, l, ops[1])
                              write_v64(w, l, ops[0], f64_to_u64(1.0 / a))
                  elif op == "v_cvt_f64_u32_e32":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              write_v64(w, l, ops[0], f64_to_u64(float(read_src32(w, l, ops[1]))))
                  elif op == "v_cvt_f64_i32_e32":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              write_v64(w, l, ops[0], f64_to_u64(float(to_s32(read_src32(w, l, ops[1])))))
                  elif op == "v_cvt_f32_f64_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = f32_to_u32(f32(read_f64_src(w, l, ops[1])))
                  elif op == "v_cvt_u32_f64_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              fv = read_f64_src(w, l, ops[1])
                              iv = 0 if fv <= 0.0 else min(0xFFFFFFFF, int(fv))
                              w["v"][l][vd] = iv & 0xFFFFFFFF
                  elif op == "v_cvt_i32_f64_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              fv = read_f64_src(w, l, ops[1])
                              iv = max(-0x80000000, min(0x7FFFFFFF, int(fv)))
                              w["v"][l][vd] = iv & 0xFFFFFFFF
                  elif op == "v_max_f32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = u32_to_f32(read_src32(w, l, ops[1]))
                              b = u32_to_f32(read_src32(w, l, ops[2]))
                              w["v"][l][vd] = f32_to_u32(a if a >= b else b)
                  elif op == "v_min_f32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = u32_to_f32(read_src32(w, l, ops[1]))
                              b = u32_to_f32(read_src32(w, l, ops[2]))
                              w["v"][l][vd] = f32_to_u32(a if a <= b else b)
                  elif op == "v_rsq_f32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = u32_to_f32(read_src32(w, l, ops[1]))
                              w["v"][l][vd] = f32_to_u32(f32(1.0 / math.sqrt(a)))
                  elif op == "v_exp_f32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              a = u32_to_f32(read_src32(w, l, ops[1]))
                              w["v"][l][vd] = f32_to_u32(f32(2.0 ** a))
                  elif op == "v_cndmask_b32_e32":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = read_src32(w, l, ops[2]) if ((w["vcc"] >> l) & 1) else read_src32(w, l, ops[1])
                  elif op.startswith("v_cmp_"):
                      parts = op.split("_")
                      pred = parts[2]
                      ty = parts[3]
                      new_vcc = 0
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              if ty in ("u64", "i64"):
                                  a = read_v64(w, l, ops[1])
                                  b = read_v64(w, l, ops[2])
                                  if ty == "i64":
                                      a, b = to_s64(a), to_s64(b)
                              elif ty == "f32":
                                  a = u32_to_f32(read_src32(w, l, ops[1]))
                                  b = u32_to_f32(read_src32(w, l, ops[2]))
                              elif ty == "f64":
                                  a = read_f64_src(w, l, ops[1])
                                  b = read_f64_src(w, l, ops[2])
                              else:
                                  a = read_src32(w, l, ops[1])
                                  b = read_src32(w, l, ops[2])
                                  if ty == "i32":
                                      a, b = to_s32(a), to_s32(b)
                              ok = (
                                  (a == b) if pred == "eq" else
                                  (a != b) if pred in ("ne", "neq") else
                                  (a < b) if pred == "lt" else
                                  (a <= b) if pred == "le" else
                                  (a > b) if pred == "gt" else
                                  (a >= b)
                              )
                              if ok:
                                  new_vcc |= 1 << l
                      w["vcc"] = new_vcc
                  elif op == "global_load_ubyte":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              w["v"][l][vd] = struct.unpack_from("<B", gmem, addr)[0]
                  elif op == "global_load_sbyte":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              w["v"][l][vd] = struct.unpack_from("<b", gmem, addr)[0] & 0xFFFFFFFF
                  elif op == "global_load_ushort":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              w["v"][l][vd] = struct.unpack_from("<H", gmem, addr)[0]
                  elif op == "global_load_sshort":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              w["v"][l][vd] = struct.unpack_from("<h", gmem, addr)[0] & 0xFFFFFFFF
                  elif op == "global_load_dword":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              w["v"][l][vd] = struct.unpack_from("<I", gmem, addr)[0]
                  elif op == "global_load_dwordx2":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              write_v64(w, l, ops[0], struct.unpack_from("<Q", gmem, addr)[0])
                  elif op == "global_load_dwordx4":
                      vd = _parse_vreg(ops[0])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              if addr % 16 != 0:
                                  raise RuntimeError(f"MISALIGNED global_load_dwordx4 at {hex(addr)}")
                              vals = struct.unpack_from("<4I", gmem, addr)
                              for k in range(4):
                                  w["v"][l][vd + k] = vals[k]
                  elif op == "global_store_byte":
                      vs = _parse_vreg(ops[1])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[0])
                              struct.pack_into("<B", gmem, addr, w["v"][l][vs] & 0xFF)
                  elif op == "global_store_short":
                      vs = _parse_vreg(ops[1])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[0])
                              struct.pack_into("<H", gmem, addr, w["v"][l][vs] & 0xFFFF)
                  elif op == "global_store_dword":
                      vs = _parse_vreg(ops[1])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[0])
                              struct.pack_into("<I", gmem, addr, w["v"][l][vs] & 0xFFFFFFFF)
                  elif op == "global_store_dwordx2":
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[0])
                              struct.pack_into("<Q", gmem, addr, read_v64(w, l, ops[1]))
                  elif op == "global_store_dwordx4":
                      vs = _parse_vreg(ops[1])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[0])
                              if addr % 16 != 0:
                                  raise RuntimeError(f"MISALIGNED global_store_dwordx4 at {hex(addr)}")
                              struct.pack_into("<4I", gmem, addr, *[w["v"][l][vs + k] & 0xFFFFFFFF for k in range(4)])
                  elif op == "global_atomic_add":
                      vd = _parse_vreg(ops[0])
                      vs = _parse_vreg(ops[2])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              addr = read_v64(w, l, ops[1])
                              old = struct.unpack_from("<I", gmem, addr)[0]
                              w["v"][l][vd] = old
                              struct.pack_into("<I", gmem, addr, (old + w["v"][l][vs]) & 0xFFFFFFFF)
                  elif op == "ds_write_b32":
                      va = _parse_vreg(ops[0])
                      vs = _parse_vreg(ops[1])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              struct.pack_into("<I", lds, w["v"][l][va] & 0xFFFF, w["v"][l][vs] & 0xFFFFFFFF)
                  elif op == "ds_read_b32":
                      vd = _parse_vreg(ops[0])
                      va = _parse_vreg(ops[1])
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              w["v"][l][vd] = struct.unpack_from("<I", lds, w["v"][l][va] & 0xFFFF)[0]
                  elif op == "ds_swizzle_b32":
                      vd = _parse_vreg(ops[0])
                      vs_tok = ops[1].split()[0]
                      vs = _parse_vreg(vs_tok)
                      m = re.search(r'"([ip]{5})"', " ".join(ops[1:]))
                      assert m is not None, f"bad ds_swizzle: {ops}"
                      pat = m.group(1)
                      xor_mask = 0
                      for bit_i, ch in enumerate(reversed(pat)):
                          if ch == "i":
                              xor_mask |= 1 << bit_i
                      snap = [w["v"][l][vs] for l in range(wlanes)]
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              base32 = (l // 32) * 32
                              peer = base32 + ((l % 32) ^ xor_mask)
                              w["v"][l][vd] = snap[peer] if peer < wlanes else 0
                  elif op == "v_add_f32_dpp":
                      vd = _parse_vreg(ops[0])
                      va = _parse_vreg(ops[1])
                      vb = _parse_vreg(ops[2].split()[0])
                      m = re.search(r"quad_perm:\[(\d+),(\d+),(\d+),(\d+)\]", " ".join(ops[2:]))
                      assert m is not None, f"bad dpp: {ops}"
                      perm = [int(m.group(k)) for k in range(1, 5)]
                      snap_a = [w["v"][l][va] for l in range(wlanes)]
                      snap_b = [w["v"][l][vb] for l in range(wlanes)]
                      for l in range(wlanes):
                          if (ex >> l) & 1:
                              qbase = (l // 4) * 4
                              src_lane = qbase + perm[l % 4]
                              a = u32_to_f32(snap_a[src_lane] if src_lane < wlanes else 0)
                              b = u32_to_f32(snap_b[l])
                              w["v"][l][vd] = f32_to_u32(f32(a + b))
                  else:
                      raise RuntimeError(f"unsupported AMDGPU op in virtual executor: {op} {ops}")


def run_dual_vendor_virtual_gpu_diff(out_dir: Path) -> None:
    # Load PR 3's proven PTX 8.4 virtual GPU executor without module-name collision!
    pr3_path = ROOT / "tests" / "linir_simt_gpu" / "run_tests.py"
    spec = importlib.util.spec_from_file_location("pr3_ptx_vgpu", str(pr3_path))
    assert spec is not None and spec.loader is not None
    pr3 = importlib.util.module_from_spec(spec)
    sys.modules["pr3_ptx_vgpu"] = pr3
    spec.loader.exec_module(pr3)

    # 1. Pillar 1: `fma_plain__hd_spec` (PTX `.v4` + AMDGPU `gfx942` `dwordx4` vs CPU-SIMT)
    ref_p1 = [int(x.strip(), 16) for x in (out_dir / "p1_spec_fma.ref.txt").read_text().splitlines() if x.strip()]
    a_vals = [f32((i + 1) * 0.25) for i in range(256)]
    b_vals = [f32(((i % 13) + 1) * 0.5) for i in range(256)]

    # 1a. PTX 8.4 Virtual GPU (16B-aligned bases via GlobalMem)
    ptx_p1 = pr3.parse_ptx_module((out_dir / "p1_spec_fma.ptx").read_text())
    g1 = pr3.GlobalMem()
    p_a1 = g1.alloc_f32(a_vals)
    p_b1 = g1.alloc_f32(b_vals)
    p_o1 = g1.alloc_f32([0.0] * 256)
    k1 = ptx_p1["fma_plain__hd_spec"]
    pr3.run_ptx_kernel(g1, k1, (1, 1), (64, 1), dict(zip(k1.param_names, [p_a1, 256, p_b1, 256, p_o1, 256, 256])))
    got_ptx = [f32_to_u32(v) for v in g1.read_f32(p_o1)]
    assert got_ptx == ref_p1, "Pillar 1 PTX .v4 mismatch vs CPU-SIMT"

    # 1b. AMDGPU gfx942 Virtual GPU (`global_load_dwordx4` + `global_store_dwordx4`, strict 16B check)
    amd_p1 = parse_amdgpu_asm((out_dir / "p1_spec_fma.gfx942.s").read_text())
    gmem_amd = bytearray(4096)
    struct.pack_into("<256f", gmem_amd, 0, *a_vals)
    struct.pack_into("<256f", gmem_amd, 1024, *b_vals)
    ka_p1 = struct.pack("<7Q", 0, 256, 1024, 256, 2048, 256, 256)
    run_amdgpu_gfx942(amd_p1["fma_plain__hd_spec"], 1, 64, ka_p1, gmem_amd)
    got_amd = list(struct.unpack_from("<256I", gmem_amd, 2048))
    assert got_amd == ref_p1, "Pillar 1 AMDGPU gfx942 dwordx4 mismatch vs CPU-SIMT"
    print("PASS [VGPU Pillar 1] fma_plain__hd_spec (.v4 / dwordx4): CPU-SIMT == PTX 8.4 == AMDGPU gfx942 (256/256 bit-exact)", flush=True)

    # 2. Pillar 2: Fused `k_relu_scale_fused_k_fma_bias` (PTX + AMDGPU gfx942 vs unfused CPU-SIMT!)
    ref_p2 = [int(x.strip(), 16) for x in (out_dir / "p2_fused_relu_fma.ref.txt").read_text().splitlines() if x.strip()]
    a2 = [f32((i - 100) * 0.125) for i in range(256)]
    b2 = [f32(((i % 9) + 1) * 0.25) for i in range(256)]
    bias_f = f32(1.5)

    ptx_p2 = pr3.parse_ptx_module((out_dir / "p2_fused_relu_fma.ptx").read_text())
    g2 = pr3.GlobalMem()
    p_a2 = g2.alloc_f32(a2)
    p_b2 = g2.alloc_f32(b2)
    p_o2 = g2.alloc_f32([0.0] * 256)
    k2 = ptx_p2["k_relu_scale_fused_k_fma_bias"]
    pr3.run_ptx_kernel(
        g2,
        k2,
        (2, 1),
        (128, 1),
        dict(zip(k2.param_names, [p_a2, 256, 256, p_b2, 256, p_o2, 256, bias_f, 256])),
    )
    got_ptx2 = [f32_to_u32(v) for v in g2.read_f32(p_o2)]
    assert got_ptx2 == ref_p2, "Pillar 2 fused PTX mismatch vs unfused CPU-SIMT"

    amd_p2 = parse_amdgpu_asm((out_dir / "p2_fused_relu_fma.gfx942.s").read_text())
    gmem_amd2 = bytearray(4096)
    struct.pack_into("<256f", gmem_amd2, 0, *a2)
    struct.pack_into("<256f", gmem_amd2, 1024, *b2)
    ka_p2 = struct.pack("<7QIIQ", 0, 256, 256, 1024, 256, 2048, 256, f32_to_u32(bias_f), 0, 256)
    run_amdgpu_gfx942(amd_p2["k_relu_scale_fused_k_fma_bias"], 2, 128, ka_p2, gmem_amd2)
    got_amd2 = list(struct.unpack_from("<256I", gmem_amd2, 2048))
    assert got_amd2 == ref_p2, "Pillar 2 fused AMDGPU gfx942 mismatch vs unfused CPU-SIMT"
    print("PASS [VGPU Pillar 2] k_relu_scale_fused_k_fma_bias: Unfused CPU-SIMT == Fused PTX 8.4 == Fused AMDGPU gfx942 (256/256 bit-exact)", flush=True)

    # 3. Pillar 3: `warp_rmsnorm` + `atomic_hist` + `saxpy_dual_proved/unproved` trap checks on BOTH PTX & AMDGPU!
    ref_rms = [u32_to_f32(int(x.strip(), 16)) for x in (out_dir / "p3_warp_rmsnorm.ref.txt").read_text().splitlines() if x.strip()]
    rx = [f32((i + 1) * 0.25) for i in range(32)]
    ptx_p3 = pr3.parse_ptx_module((out_dir / "p3_simt_ops.ptx").read_text())
    g3 = pr3.GlobalMem()
    px3 = g3.alloc_f32(rx)
    po3 = g3.alloc_f32([0.0] * 32)
    k_rms_ptx = ptx_p3["warp_rmsnorm"]
    pr3.run_ptx_kernel(g3, k_rms_ptx, (1, 1), (32, 1), dict(zip(k_rms_ptx.param_names, [px3, 32, po3, 32, f32(0.0001)])))
    got_rms_ptx = g3.read_f32(po3)
    for i in range(32):
        assert abs(got_rms_ptx[i] - ref_rms[i]) <= 1e-5, f"warp_rmsnorm PTX diff at {i}"

    amd_p3 = parse_amdgpu_asm((out_dir / "p3_simt_ops.gfx942.s").read_text())
    gmem_rms = bytearray(1024)
    struct.pack_into("<32f", gmem_rms, 0, *rx)
    ka_rms = struct.pack("<4QII", 0, 32, 256, 32, f32_to_u32(f32(0.0001)), 0)
    run_amdgpu_gfx942(amd_p3["warp_rmsnorm"], 1, 32, ka_rms, gmem_rms)
    got_rms = list(struct.unpack_from("<32f", gmem_rms, 256))
    for i in range(32):
        assert abs(got_rms[i] - ref_rms[i]) <= 1e-5, f"warp_rmsnorm gfx942 diff at {i}: {got_rms[i]} vs {ref_rms[i]}"

    ref_hist = [int(x.strip()) for x in (out_dir / "p3_atomic_hist.ref.txt").read_text().splitlines() if x.strip()]
    hvals = [(i * 3 + 1) for i in range(64)]
    gh = pr3.GlobalMem()
    ph_in = gh.alloc_u32(hvals)
    ph_out = gh.alloc_u32([0] * 8)
    k_hist_ptx = ptx_p3["atomic_hist"]
    pr3.run_ptx_kernel(gh, k_hist_ptx, (2, 1), (32, 1), dict(zip(k_hist_ptx.param_names, [ph_in, 64, ph_out, 8])))
    assert gh.read_u32(ph_out) == ref_hist, "atomic_hist PTX mismatch"

    gmem_hist = bytearray(1024)
    struct.pack_into("<64I", gmem_hist, 0, *hvals)
    ka_hist = struct.pack("<4Q", 0, 64, 512, 8)
    run_amdgpu_gfx942(amd_p3["atomic_hist"], 2, 32, ka_hist, gmem_hist)
    got_hist = list(struct.unpack_from("<8I", gmem_hist, 512))
    assert got_hist == ref_hist, f"atomic_hist gfx942 mismatch: {got_hist} vs {ref_hist}"

    # 3b. Surface dual-vendor `saxpy_dual_proved` & `saxpy_dual_unproved` runtime execution + trap parity!
    ptx_surf = pr3.parse_ptx_module((out_dir / "p3_surface_dual.ptx").read_text())
    amd_surf = parse_amdgpu_asm((out_dir / "p3_surface_dual.gfx942.s").read_text())
    sa = [f32((i + 1) * 0.5) for i in range(32)]
    sb = [f32((i + 2) * 0.25) for i in range(32)]

    gs = pr3.GlobalMem()
    psa = gs.alloc_f32(sa)
    psb = gs.alloc_f32(sb)
    pso = gs.alloc_f32([0.0] * 32)
    ks_ptx = ptx_surf["saxpy_dual_proved"]
    pr3.run_ptx_kernel(gs, ks_ptx, (1, 1), (32, 1), dict(zip(ks_ptx.param_names, [psa, 32, psb, 32, pso, 32, f32(3.0)])))
    got_s_ptx = gs.read_f32(pso)

    gmem_s = bytearray(2048)
    struct.pack_into("<32f", gmem_s, 0, *sa)
    struct.pack_into("<32f", gmem_s, 256, *sb)
    ka_ok = struct.pack("<6QII", 0, 32, 256, 32, 512, 32, f32_to_u32(f32(3.0)), 0)
    run_amdgpu_gfx942(amd_surf["saxpy_dual_proved"], 1, 32, ka_ok, gmem_s)
    got_s_amd = list(struct.unpack_from("<32f", gmem_s, 512))
    for i in range(32):
        exp = f32(sa[i] * f32(3.0) + sb[i])
        assert abs(got_s_ptx[i] - exp) <= 1e-5, f"saxpy_dual_proved PTX diff at {i}"
        assert abs(got_s_amd[i] - exp) <= 1e-5, f"saxpy_dual_proved gfx942 diff at {i}"

    # Verify entry `__req__` fires `trap;` on PTX AND `s_trap 2` on AMDGPU gfx942 on mismatched lengths!
    ptx_trapped = False
    try:
        pr3.run_ptx_kernel(gs, ks_ptx, (1, 1), (32, 1), dict(zip(ks_ptx.param_names, [psa, 16, psb, 32, pso, 32, f32(3.0)])))
    except pr3.PtxTrapError:
        ptx_trapped = True
    assert ptx_trapped, "saxpy_dual_proved PTX failed to fire trap; on violated requires!"

    ka_bad_req = struct.pack("<6QII", 0, 16, 256, 32, 512, 32, f32_to_u32(f32(3.0)), 0)
    amd_trapped = False
    try:
        run_amdgpu_gfx942(amd_surf["saxpy_dual_proved"], 1, 32, ka_bad_req, gmem_s)
    except AmdgpuTrapError:
        amd_trapped = True
    assert amd_trapped, "saxpy_dual_proved gfx942 failed to fire s_trap 2 on violated requires!"
    print("PASS [VGPU Pillar 3] warp_rmsnorm, atomic_hist, saxpy_dual_proved + trap;/s_trap 2 verified on BOTH PTX 8.4 & AMDGPU gfx942!", flush=True)

    # 4. Rev2 AMDGPU Semantic/ABI Virtual Execution Tests (A1..A6)!
    amd_r2 = parse_amdgpu_asm((out_dir / "r2_amd_fixes.gfx942.s").read_text())

    # A1: Divergent integer TCase (`case tid { 0 => 11; 2 => 33; _ => 22 }`)
    gmem_a1 = bytearray(256)
    run_amdgpu_gfx942(amd_r2["k_a1_case"], 1, 4, struct.pack("<2Q", 0, 4), gmem_a1)
    got_a1 = list(struct.unpack_from("<4I", gmem_a1, 0))
    assert got_a1 == [11, 22, 33, 22], f"A1 divergent integer TCase mismatch: {got_a1}"

    # A2: 3D packed workitem IDs (x, y, z) on block (4, 3, 2) = 24 threads!
    gmem_a2 = bytearray(512)
    run_amdgpu_gfx942(amd_r2["k_a2_tid3d"], 1, 4, struct.pack("<2Q", 0, 24), gmem_a2, block_y=3, block_z=2)
    got_a2 = list(struct.unpack_from("<24I", gmem_a2, 0))
    exp_a2 = [tx + 10 * ty + 100 * tz for tz in range(2) for ty in range(3) for tx in range(4)]
    assert got_a2 == exp_a2, f"A2 3D packed workitem ID mismatch: {got_a2} vs {exp_a2}"

    # A3: f64 OpSub & OpNeg
    a3_a = [3.5, -2.25, 0.0, -0.0]
    a3_b = [1.25, 0.75, 4.5, 1.0]
    gmem_a3 = bytearray(512)
    struct.pack_into("<4d", gmem_a3, 0, *a3_a)
    struct.pack_into("<4d", gmem_a3, 64, *a3_b)
    ka_a3 = struct.pack("<8Q", 0, 4, 64, 4, 128, 4, 192, 4)
    run_amdgpu_gfx942(amd_r2["k_a3_f64"], 1, 4, ka_a3, gmem_a3)
    got_a3_sub = list(struct.unpack_from("<4Q", gmem_a3, 128))
    got_a3_neg = list(struct.unpack_from("<4Q", gmem_a3, 192))
    exp_a3_sub = [f64_to_u64(a3_a[i] - a3_b[i]) for i in range(4)]
    exp_a3_neg = [f64_to_u64(-a3_a[i]) for i in range(4)]
    assert got_a3_sub == exp_a3_sub, f"A3 f64 sub mismatch: {got_a3_sub} vs {exp_a3_sub}"
    assert got_a3_neg == exp_a3_neg, f"A3 f64 neg mismatch: {got_a3_neg} vs {exp_a3_neg}"

    # A4: Signed OpDiv / OpRem (i32 & i64) toward zero!
    a4_32 = [-4, -3, -5, 5, -2147483648, 0, 7, -1]
    a4_64 = [-4, -3, -5, 5, -(1 << 40) - 3, 0, 7, -1]
    gmem_a4 = bytearray(1024)
    struct.pack_into("<8i", gmem_a4, 0, *a4_32)
    struct.pack_into("<8q", gmem_a4, 64, *a4_64)
    ka_a4 = struct.pack("<12Q", 0, 8, 64, 8, 192, 8, 256, 8, 320, 8, 448, 8)
    run_amdgpu_gfx942(amd_r2["k_a4_sdiv_srem"], 1, 8, ka_a4, gmem_a4)
    got_q32 = list(struct.unpack_from("<8i", gmem_a4, 192))
    got_r32 = list(struct.unpack_from("<8i", gmem_a4, 256))
    got_q64 = list(struct.unpack_from("<8q", gmem_a4, 320))
    got_r64 = list(struct.unpack_from("<8q", gmem_a4, 448))
    exp_q32 = [int(x / 2) for x in a4_32]
    exp_r32 = [x - int(x / 4) * 4 for x in a4_32]
    exp_q64 = [int(x / 2) for x in a4_64]
    exp_r64 = [x - int(x / 2) * 2 for x in a4_64]
    assert got_q32 == exp_q32, f"A4 i32 div mismatch: {got_q32} vs {exp_q32}"
    assert got_r32 == exp_r32, f"A4 i32 rem mismatch: {got_r32} vs {exp_r32}"
    assert got_q64 == exp_q64, f"A4 i64 div mismatch: {got_q64} vs {exp_q64}"
    assert got_r64 == exp_r64, f"A4 i64 rem mismatch: {got_r64} vs {exp_r64}"

    # A4b: Signed 64-bit OpDiv / OpRem with sh >= 32 (div/rem by 2^33 = 8589934592 and 2^32 = 4294967296)!
    def trunc_div_rem(x: int, d: int) -> Tuple[int, int]:
        q = -((-x) // d) if x < 0 else (x // d)
        return q, x - q * d

    a4_hi = [
        -8589934592,       # -2^33 -> q33=-1, r33=0
        -8589934593,       # -2^33 - 1 -> q33=-1, r33=-1
        -8589934591,       # -2^33 + 1 -> q33=0, r33=-2^33+1
        -17179869184,      # -2^34 -> q33=-2, r33=0
        8589934592,        # +2^33 -> q33=+1, r33=0
        8589934593,        # +2^33 + 1 -> q33=+1, r33=+1
        -(1 << 62),        # -2^62 -> q33=-2^29, r33=0
        -4294967296,       # -2^32 -> q33=0, q32=-1, r32=0
    ]
    gmem_a4h = bytearray(1024)
    struct.pack_into("<8q", gmem_a4h, 0, *a4_hi)
    ka_a4h = struct.pack("<10Q", 0, 8, 64, 8, 128, 8, 192, 8, 256, 8)
    run_amdgpu_gfx942(amd_r2["k_a4_sdiv_srem_hi64"], 1, 8, ka_a4h, gmem_a4h)
    got_q33 = list(struct.unpack_from("<8q", gmem_a4h, 64))
    got_r33 = list(struct.unpack_from("<8q", gmem_a4h, 128))
    got_q32h = list(struct.unpack_from("<8q", gmem_a4h, 192))
    got_r32h = list(struct.unpack_from("<8q", gmem_a4h, 256))
    exp_q33 = [trunc_div_rem(x, 1 << 33)[0] for x in a4_hi]
    exp_r33 = [trunc_div_rem(x, 1 << 33)[1] for x in a4_hi]
    exp_q32h = [trunc_div_rem(x, 1 << 32)[0] for x in a4_hi]
    exp_r32h = [trunc_div_rem(x, 1 << 32)[1] for x in a4_hi]
    assert got_q33 == exp_q33, f"A4b i64 div 2^33 mismatch: {got_q33} vs {exp_q33}"
    assert got_r33 == exp_r33, f"A4b i64 rem 2^33 mismatch: {got_r33} vs {exp_r33}"
    assert got_q32h == exp_q32h, f"A4b i64 div 2^32 mismatch: {got_q32h} vs {exp_q32h}"
    assert got_r32h == exp_r32h, f"A4b i64 rem 2^32 mismatch: {got_r32h} vs {exp_r32h}"

    # A5: 64-bit u64/i64 -> f32/f64 OpConv!
    a5_u = [0, 4294967296, 4294967297, (1 << 40) + 12345]
    a5_i = [0, -1, -4294967296, -(1 << 40) - 512]
    gmem_a5 = bytearray(1024)
    struct.pack_into("<4Q", gmem_a5, 0, *a5_u)
    struct.pack_into("<4q", gmem_a5, 64, *a5_i)
    ka_a5 = struct.pack("<12Q", 0, 4, 64, 4, 128, 4, 192, 4, 256, 4, 320, 4)
    run_amdgpu_gfx942(amd_r2["k_a5_i64_cvt"], 1, 4, ka_a5, gmem_a5)
    got_uf32 = list(struct.unpack_from("<4I", gmem_a5, 128))
    got_uf64 = list(struct.unpack_from("<4Q", gmem_a5, 192))
    got_if32 = list(struct.unpack_from("<4I", gmem_a5, 256))
    got_if64 = list(struct.unpack_from("<4Q", gmem_a5, 320))
    assert got_uf32 == [f32_to_u32(f32(float(x))) for x in a5_u], f"A5 u64->f32 mismatch: {got_uf32}"
    assert got_uf64 == [f64_to_u64(float(x)) for x in a5_u], f"A5 u64->f64 mismatch: {got_uf64}"
    assert got_if32 == [f32_to_u32(f32(float(x))) for x in a5_i], f"A5 i64->f32 mismatch: {got_if32}"
    assert got_if64 == [f64_to_u64(float(x)) for x in a5_i], f"A5 i64->f64 mismatch: {got_if64}"

    # A6: simt_grid_dim(0/1/2) on HSA-spec AQL packet (`grid_size = grid_blocks * workgroup_size`)
    # Test BOTH power-of-2 AND non-power-of-2 workgroup dimensions!
    gmem_a6 = bytearray(256)
    run_amdgpu_gfx942(
        amd_r2["k_a6_gdim"],
        7,
        6,
        struct.pack("<2Q", 0, 3),
        gmem_a6,
        grid_y=4,
        grid_z=2,
        block_y=5,
        block_z=3,
    )
    got_a6 = list(struct.unpack_from("<3I", gmem_a6, 0))
    assert got_a6 == [7, 4, 2], f"A6 non-pow2 simt_grid_dim mismatch: {got_a6} vs [7, 4, 2]"
    gmem_a6b = bytearray(256)
    run_amdgpu_gfx942(
        amd_r2["k_a6_gdim"],
        13,
        64,
        struct.pack("<2Q", 0, 3),
        gmem_a6b,
        grid_y=9,
        grid_z=5,
        block_y=1,
        block_z=1,
    )
    got_a6b = list(struct.unpack_from("<3I", gmem_a6b, 0))
    assert got_a6b == [13, 9, 5], f"A6 pow2 simt_grid_dim mismatch: {got_a6b} vs [13, 9, 5]"
    gmem_a6c = bytearray(256)
    run_amdgpu_gfx942(
        amd_r2["k_a6_gdim"],
        11,
        64,
        struct.pack("<2Q", 0, 3),
        gmem_a6c,
        grid_y=3,
        grid_z=1,
        block_y=2,
        block_z=1,
    )
    got_a6c = list(struct.unpack_from("<3I", gmem_a6c, 0))
    assert got_a6c == [11, 3, 1], f"A6 2D (64,2,1) simt_grid_dim mismatch: {got_a6c} vs [11, 3, 1]"
    print("PASS [VGPU Rev2 A1..A6] divergent TCase, 3D packed tid, f64 sub/neg, signed i32/i64 div/rem, u64/i64->f32/f64, HSA AQL grid_dim ALL 100% BIT-EXACT!", flush=True)

    # 5. Rev3 AMDGPU Virtual Execution Tests (Nested 2-arm PatBool TCase + Narrow Int Load/Trunc)!
    amd_r3 = parse_amdgpu_asm((out_dir / "r3_amd_fixes.gfx942.s").read_text())

    # R3-1: Nested 2-arm PatBool TCase (`case c1 { true => case c2 { ... }, false => ... }`)
    gmem_r3_if = bytearray(256)
    run_amdgpu_gfx942(amd_r3["k_r3_nested_if"], 1, 4, struct.pack("<2Q", 0, 4), gmem_r3_if)
    got_r3_if = list(struct.unpack_from("<4I", gmem_r3_if, 0))
    assert got_r3_if == [10, 20, 30, 30], f"R3-1 nested if mismatch: {got_r3_if} vs [10, 20, 30, 30]"

    # R3-4: Narrow integer signed loads (i8/i16/u8/u16) + OpTrunc narrow VGPR masking/sign-extension!
    in_i8 = [-6, -128, 0, 127]
    in_i16 = [-300, -32768, 0, 32767]
    in_u8 = [250, 128, 0, 255]
    in_u16 = [65236, 32768, 0, 65535]
    in_x64 = [320, 250, 70000, 65530]
    gmem_r3_n = bytearray(1024)
    struct.pack_into("<4b", gmem_r3_n, 0, *in_i8)
    struct.pack_into("<4h", gmem_r3_n, 16, *in_i16)
    struct.pack_into("<4B", gmem_r3_n, 32, *in_u8)
    struct.pack_into("<4H", gmem_r3_n, 48, *in_u16)
    struct.pack_into("<4Q", gmem_r3_n, 64, *in_x64)
    ka_r3_n = struct.pack(
        "<26Q",
        0, 4,
        16, 4,
        32, 4,
        48, 4,
        64, 4,
        128, 4,
        160, 4,
        192, 4,
        224, 4,
        256, 4,
        288, 4,
        320, 4,
        352, 4,
    )
    run_amdgpu_gfx942(amd_r3["k_r3_narrow"], 1, 4, ka_r3_n, gmem_r3_n)
    got_i8 = list(struct.unpack_from("<4i", gmem_r3_n, 128))
    got_i16 = list(struct.unpack_from("<4i", gmem_r3_n, 160))
    got_u8 = list(struct.unpack_from("<4I", gmem_r3_n, 192))
    got_u16 = list(struct.unpack_from("<4I", gmem_r3_n, 224))
    got_tu8 = list(struct.unpack_from("<4I", gmem_r3_n, 256))
    got_ti8 = list(struct.unpack_from("<4i", gmem_r3_n, 288))
    got_tu16 = list(struct.unpack_from("<4I", gmem_r3_n, 320))
    got_ti16 = list(struct.unpack_from("<4i", gmem_r3_n, 352))
    assert got_i8 == in_i8, f"R3-4 i8 load mismatch: {got_i8} vs {in_i8}"
    assert got_i16 == in_i16, f"R3-4 i16 load mismatch: {got_i16} vs {in_i16}"
    assert got_u8 == in_u8, f"R3-4 u8 load mismatch: {got_u8} vs {in_u8}"
    assert got_u16 == in_u16, f"R3-4 u16 load mismatch: {got_u16} vs {in_u16}"
    exp_tu8 = [x & 0xFF for x in in_x64]
    exp_ti8 = [((x & 0xFF) - 256 if (x & 0x80) else (x & 0xFF)) for x in in_x64]
    exp_tu16 = [x & 0xFFFF for x in in_x64]
    exp_ti16 = [((x & 0xFFFF) - 65536 if (x & 0x8000) else (x & 0xFFFF)) for x in in_x64]
    assert got_tu8 == exp_tu8, f"R3-4 trunc->u8 mismatch: {got_tu8} vs {exp_tu8}"
    assert got_ti8 == exp_ti8, f"R3-4 trunc->i8 mismatch: {got_ti8} vs {exp_ti8}"
    assert got_tu16 == exp_tu16, f"R3-4 trunc->u16 mismatch: {got_tu16} vs {exp_tu16}"
    assert got_ti16 == exp_ti16, f"R3-4 trunc->i16 mismatch: {got_ti16} vs {exp_ti16}"
    print("PASS [VGPU Rev3] nested PatBool TCase + narrow i8/i16/u8/u16 signed loads & OpTrunc VGPR masking ALL 100% BIT-EXACT!", flush=True)


def main() -> None:
    print(f"=== LINIR_PR4 Host<->Device Co-Opt & Dual-Vendor GPU Suite ({GODEL}) ===", flush=True)
    audit_hygiene(PR4_GL_FILES)
    run_cmd(["python3", "scripts/reorganize_godelc_stages.py", "--check"], "reorganize_godelc_stages --check")
    run_cmd([GODEL, "fmt", "--check"] + PR4_GL_FILES, "fmt --check")
    run_cmd([GODEL, "lint", "--strict"] + PR4_GL_FILES, "lint --strict")
    for rel in PR4_GL_FILES:
        run_cmd(
            [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rel],
            f"prove --strict-slow {rel}",
        )
    with tempfile.TemporaryDirectory(prefix="linir_pr4_") as tmpd:
        out_dir = Path(tmpd)
        driver_bin = out_dir / "test_linir_host_device_coopt"
        run_cmd(
            [GODEL, "build", "--no-cache", "tests/linir_host_device_coopt/test_linir_host_device_coopt.gl", "-o", str(driver_bin)],
            "build test_linir_host_device_coopt",
        )
        res = run_cmd(
            [str(driver_bin), str(out_dir), str(ROOT), str(ROOT / "tests/linir_host_device_coopt/surface_dual_vendor_kernels.gl")],
            "run test_linir_host_device_coopt",
        )
        for ln in res.stdout.strip().splitlines():
            print("  " + ln, flush=True)
        verify_amdgpu_with_llvm_mc(out_dir)
        verify_ptx_with_ptxas(out_dir)
        run_dual_vendor_virtual_gpu_diff(out_dir)
    print("=== ALL LINIR_PR4 HOST<->DEVICE CO-OPT & DUAL-VENDOR GPU GATES PASSED 100% ===", flush=True)


if __name__ == "__main__":
    main()
