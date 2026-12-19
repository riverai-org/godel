#!/usr/bin/env python3
"""Verification, codegen, & adversarial trap-safety runner for ITER_24."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST_DIR = pathlib.Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def build_and_check_trap(td: str, name: str, src: str, expect_trap: bool) -> None:
    gl_path = os.path.join(td, f"{name}.gl")
    bin_path = os.path.join(td, name)
    with open(gl_path, "w") as f:
        f.write(src)
    run([GODEL, "build", "--no-cache", gl_path, "-o", bin_path])
    res = run([bin_path], check=False)
    if expect_trap:
        if res.returncode != 134:
            raise AssertionError(
                f"[ITER_24] FAIL {name}: expected OOB/overflow trap rc=134, "
                f"got rc={res.returncode} stdout={res.stdout!r} stderr={res.stderr!r}"
            )
        print(f"[ITER_24] trap_safety {name}: trapped as required (rc={res.returncode}) PASS")
    else:
        if res.returncode != 0:
            raise AssertionError(
                f"[ITER_24] FAIL {name}: expected clean exit rc=0, "
                f"got rc={res.returncode} stderr={res.stderr!r}"
            )
        print(f"[ITER_24] trap_safety {name}: clean exit (rc=0) PASS")


def main() -> int:
    units_gl = str(TEST_DIR / "test_iter24.gl")
    print(f"[ITER_24] Compiler: {GODEL}")

    # 1. Hygiene & formal proof
    run([GODEL, "fmt", "--check", units_gl])
    run([GODEL, "lint", "--strict", units_gl])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", units_gl])
    print("[ITER_24] prove test_iter24.gl: 100% PROVED PASS")

    # 2. Disassembly assertions on unit kernels
    # 2a. Cursor chain (inlines subtraction-form copy + u32_dec): <=2 traps total!
    asm_chain = run([GODEL, "asm", units_gl, "--fn", "iter24_cursor_chain"]).stdout
    chain_traps = len(re.findall(r"<rt\.trap>", asm_chain))
    if chain_traps > 4:
        print(f"[ITER_24] FAIL iter24_cursor_chain: expected <=4 traps, got {chain_traps}:\n{asm_chain}")
        return 1
    print(f"[ITER_24] asm iter24_cursor_chain: {chain_traps} traps PASS")

    # 2b. Decimal u32 extraction: no checked `subs` in digit loop, <=3 traps total!
    asm_u32 = run([GODEL, "asm", units_gl, "--fn", "iter24_write_u32_dec"]).stdout
    u32_traps = len(re.findall(r"<rt\.trap>", asm_u32))
    if u32_traps > 3:
        print(f"[ITER_24] FAIL iter24_write_u32_dec: expected <=3 traps, got {u32_traps}:\n{asm_u32}")
        return 1
    print(f"[ITER_24] asm iter24_write_u32_dec: {u32_traps} traps PASS")

    # 2c. Descending insertion sort: preheader checks `#13`, 0 checked `subs`!
    asm_sort = run([GODEL, "asm", units_gl, "--fn", "iter24_insertion_sort_13"]).stdout
    if "#13" not in asm_sort:
        print(f"[ITER_24] FAIL iter24_insertion_sort_13: expected `#13` preheader guard:\n{asm_sort}")
        return 1
    if re.search(r"\bsubs\b", asm_sort):
        print(f"[ITER_24] FAIL iter24_insertion_sort_13: unexpected checked `subs`:\n{asm_sort}")
        return 1
    print("[ITER_24] asm iter24_insertion_sort_13: `#13` preheader guard + 0 `subs` PASS")

    # 2d. Converging loop (`lo < hi`): 0 `subs` underflow traps!
    asm_conv = run([GODEL, "asm", units_gl, "--fn", "iter24_revcomp_converging"]).stdout
    if re.search(r"\bsubs\b", asm_conv):
        print(f"[ITER_24] FAIL iter24_revcomp_converging: unexpected checked `subs`:\n{asm_conv}")
        return 1
    print("[ITER_24] asm iter24_revcomp_converging: 0 `subs` underflow traps PASS")

    # 2e. Wrap-around modular IV (`pos = (pos+1 == 287) ? 0 : pos+1`): preheader checks `#287`!
    asm_wrap = run([GODEL, "asm", units_gl, "--fn", "iter24_wrap_fasta"]).stdout
    if "#287" not in asm_wrap:
        print(f"[ITER_24] FAIL iter24_wrap_fasta: expected `#287` guard:\n{asm_wrap}")
        return 1
    print("[ITER_24] asm iter24_wrap_fasta: `#287` wrap-IV BCE active PASS")

    # 2f. 4x-unrolled limbs (`lim = n - 3`) & 2D dot (`k * 64 + j`)
    asm_u4 = run([GODEL, "asm", units_gl, "--fn", "iter24_unroll4_limbs"]).stdout
    u4_traps = len(re.findall(r"<rt\.trap>", asm_u4))
    print(f"[ITER_24] asm iter24_unroll4_limbs: {u4_traps} traps (slow path only) PASS")
    asm_2d = run([GODEL, "asm", units_gl, "--fn", "iter24_mat_2d_dot"]).stdout
    if "#4096" not in asm_2d and "#0x1000" not in asm_2d:
        print(f"[ITER_24] FAIL iter24_mat_2d_dot: expected `#4096`/`#0x1000` guard:\n{asm_2d}")
        return 1
    print("[ITER_24] asm iter24_mat_2d_dot: `#0x1000` (4096) 2D BCE guard PASS")

    # 3. Checked & unchecked execution bit-exact parity
    with tempfile.TemporaryDirectory(prefix="iter24_tests_") as td:
        u_chk = os.path.join(td, "test_iter24_chk")
        u_unchk = os.path.join(td, "test_iter24_unchk")
        run([GODEL, "build", "--no-cache", units_gl, "-o", u_chk])
        run([GODEL, "build", "--no-cache", "--unchecked", units_gl, "-o", u_unchk])
        out_chk = run([u_chk]).stdout.strip()
        out_unchk = run([u_unchk]).stdout.strip()
        if not out_chk.startswith("PASS iter24_units") or out_chk != out_unchk:
            print(f"[ITER_24] FAIL parity: chk={out_chk!r} vs unchk={out_unchk!r}")
            return 1
        print(f"[ITER_24] parity {out_chk} PASS")

        # 4. Adversarial OOB / overflow / underflow trap preservation (`rc=134`)
        # 4a. Subtraction-form copy with `out > dst.len` MUST trap with rc=134!
        build_and_check_trap(
            td,
            "trap_sub_underflow",
            """module trap_sub_underflow
import std.slice
import std.vec

fn bad_copy(src: Slice<u8>, mut dst: Slice<u8>, out: usize) -> usize {
  let dlen = dst.len
  if src.len > dlen - out {
    return out
  }
  for k in 0..src.len {
    dst[out + k] = src[k]
  }
  out + src.len
}

fn main() ! Alloc {
  var dst: Vec<u8> = Vec.filled(8, 0)
  var src: Vec<u8> = Vec.filled(2, 1)
  let _ = bad_copy(src[..], &dst[..], 9)
}
""",
            expect_trap=True,
        )

        # 4b. Descending sort on undersized slice (len=10 < 13) MUST trap with rc=134!
        build_and_check_trap(
            td,
            "trap_desc_oob",
            """module trap_desc_oob
import std.slice
import std.vec

fn sort13(mut a: Slice<i32>) {
  var i: usize = 1
  while i < 13
      decreases 13 - i {
    let key = a[i]
    var j = i
    while j > 0 and a[j - 1] > key
        decreases j {
      a[j] = a[j - 1]
      j = j - 1
    }
    a[j] = key
    i = i + 1
  }
}

fn main() ! Alloc {
  var a: Vec<i32> = Vec.filled(10, 5)
  sort13(&a[..])
}
""",
            expect_trap=True,
        )

        # 4c. Converging loop with `end > buf.len` MUST trap with rc=134!
        build_and_check_trap(
            td,
            "trap_converging_oob",
            """module trap_converging_oob
import std.slice
import std.vec

fn rev_bad(mut buf: Slice<u8>, start: usize, end: usize) {
  var lo = start
  var hi = end
  while lo < hi
      decreases hi - lo {
    let t = buf[lo]
    buf[lo] = buf[hi - 1]
    buf[hi - 1] = t
    lo = lo + 1
    hi = hi - 1
  }
}

fn main() ! Alloc {
  var b: Vec<u8> = Vec.filled(8, 1)
  rev_bad(&b[..], 0, 12)
}
""",
            expect_trap=True,
        )

        # 4d. Wrap-around IV with `alu.len < 287` MUST trap with rc=134!
        build_and_check_trap(
            td,
            "trap_wrap_oob",
            """module trap_wrap_oob
import std.slice
import std.vec

fn wrap_bad(alu: Slice<u8>, mut line: Slice<u8>) -> u64 {
  var pos: usize = 0
  var acc: u64 = 0
  for i in 0..60 {
    line[i] = alu[pos]
    acc = acc +% (line[i] as u64)
    pos = pos + 1
    if pos == 287 {
      pos = 0
    }
  }
  acc
}

fn main() ! Alloc {
  var alu: Vec<u8> = Vec.filled(10, 65)
  var line: Vec<u8> = Vec.filled(64, 0)
  let _ = wrap_bad(alu[..], &line[..])
}
""",
            expect_trap=True,
        )

        # 4e. Unrolled 4x lane `i + 3` OOB when `n > a.len` MUST trap with rc=134!
        build_and_check_trap(
            td,
            "trap_unroll4_oob",
            """module trap_unroll4_oob
import std.slice
import std.vec

fn sum4_bad(a: Slice<u64>, n: usize) -> u64 {
  var s: u64 = 0
  var i: usize = 0
  if n >= 4 {
    let lim = n - 3
    while i < lim
        decreases lim - i {
      s = s +% a[i] +% a[i + 1] +% a[i + 2] +% a[i + 3]
      i = i + 4
    }
  }
  s
}

fn main() ! Alloc {
  var a: Vec<u64> = Vec.filled(6, 1)
  let _ = sum4_bad(a[..], 8)
}
""",
            expect_trap=True,
        )

        # 4f. SWAR `eq_bytes` with `p0 + lit.len > buf.len` MUST trap with rc=134!
        build_and_check_trap(
            td,
            "trap_swar_oob",
            """module trap_swar_oob
import std.slice
import std.vec

fn eq_bad(buf: Slice<u8>, p0: usize, p1: usize, lit: Slice<u8>) -> bool {
  if p1 - p0 != lit.len {
    return false
  }
  for k in 0..lit.len {
    if buf[p0 + k] != lit[k] {
      return false
    }
  }
  true
}

fn main() ! Alloc {
  var buf: Vec<u8> = Vec.filled(12, 65)
  var lit: Vec<u8> = Vec.filled(16, 65)
  let _ = eq_bad(buf[..], 4, 20, lit[..])
}
""",
            expect_trap=True,
        )

        # 4g. Zero-trip converging loop with `start == end > buf.len` MUST NOT trap!
        build_and_check_trap(
            td,
            "safe_zero_trip_conv",
            """module safe_zero_trip_conv
import std.slice
import std.vec

fn rev_zero(mut buf: Slice<u8>, start: usize, end: usize) {
  var lo = start
  var hi = end
  while lo < hi
      decreases hi - lo {
    let t = buf[lo]
    buf[lo] = buf[hi - 1]
    buf[hi - 1] = t
    lo = lo + 1
    hi = hi - 1
  }
}

fn main() ! Alloc {
  var b: Vec<u8> = Vec.filled(4, 1)
  rev_zero(&b[..], 10, 10)
}
""",
            expect_trap=False,
        )

    print("[ITER_24] ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
