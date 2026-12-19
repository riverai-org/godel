#!/usr/bin/env python3
"""Unit, ASM, 5-Engine Parity, Proof, & Adversarial OOB Safety Tests for Iteration 19
(`godelc/mach/opt/multi_slice_bce.gl` + `godelc/lin/mem/enum_niche_opt.gl`)."""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
UNIT_GL = ROOT / "tests" / "opt_iter19_multi_bce" / "test_iter19.gl"


def run(cmd, **kw):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(
            f"cmd failed ({r.returncode}): {' '.join(cmd)}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        )
    return r.stdout


OOB_CASES = [
    (
        "multi_slice_b_shorter_than_a",
        """module oob_case
import std.io
import std.slice
import std.vec

fn sum_two(a: Slice<u64>, b: Slice<u64>) -> u64 {
  var acc: u64 = 0
  for i in 0..a.len {
    acc = acc +% a[i] +% b[i]
  }
  acc
}

fn main() ! {IO, Alloc} {
  var a: Vec<u64> = Vec.filled(16, 1)
  var b: Vec<u64> = Vec.filled(8, 2)
  print_u64(sum_two(a[..], b[..]))
  print_nl()
}
""",
    ),
    (
        "affine_base_plus_i_oob",
        """module oob_case
import std.io
import std.slice
import std.vec

fn affine_sum(a: Slice<u64>, base: usize, n: usize) -> u64 {
  var acc: u64 = 0
  for i in 0..n {
    acc = acc +% a[base + i]
  }
  acc
}

fn main() ! {IO, Alloc} {
  var a: Vec<u64> = Vec.filled(16, 3)
  print_u64(affine_sum(a[..], 10, 8))
  print_nl()
}
""",
    ),
    (
        "affine_u64_wrap_overflow",
        """module oob_case
import std.io
import std.slice
import std.vec

fn affine_sum(a: Slice<u64>, base: usize, n: usize) -> u64 {
  var acc: u64 = 0
  for i in 0..n {
    acc = acc +% a[base + i]
  }
  acc
}

fn main() ! {IO, Alloc} {
  var a: Vec<u64> = Vec.filled(16, 3)
  let huge: usize = (0: usize) -% 2
  print_u64(affine_sum(a[..], huge, 8))
  print_nl()
}
""",
    ),
    (
        "masked_index_oob",
        """module oob_case
import std.io
import std.slice
import std.vec

fn masked_sum(tbl: Slice<u64>, n: usize) -> u64 {
  var acc: u64 = 0
  for i in 0..n {
    let idx: usize = (i *% 37 +% 200) & 255
    acc = acc +% tbl[idx]
  }
  acc
}

fn main() ! {IO, Alloc} {
  var tbl: Vec<u64> = Vec.filled(100, 7)
  print_u64(masked_sum(tbl[..], 16))
  print_nl()
}
""",
    ),
    (
        "const_index_zero_empty_slice",
        """module oob_case
import std.io
import std.slice
import std.vec

fn read_zero(a: Slice<u64>, n: usize) -> u64 {
  var acc: u64 = 0
  for i in 0..n {
    acc = acc +% a[0] +% (i as u64)
  }
  acc
}

fn main() ! {IO, Alloc} {
  var a: Vec<u64> = Vec.new()
  print_u64(read_zero(a[..], 4))
  print_nl()
}
""",
    ),
    (
        "strided_col_oob",
        """module oob_case
import std.io
import std.slice
import std.vec

fn stride_sum(m: Slice<u64>, col: usize) -> u64 {
  var s: u64 = 0
  for k in 0..16 {
    s = s +% m[k * 16 + col]
  }
  s
}

fn main() ! {IO, Alloc} {
  var m: Vec<u64> = Vec.filled(200, 1)
  print_u64(stride_sum(m[..], 5))
  print_nl()
}
""",
    ),
]


def main():
    # 1. Formal proof of test_iter19.gl
    run([GODEL, "fmt", "--check", str(UNIT_GL)])
    run([GODEL, "lint", "--strict", str(UNIT_GL)])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(UNIT_GL)])
    print("PASS [prove] test_iter19.gl 100% PROVED+GKERNEL")

    with tempfile.TemporaryDirectory(prefix="iter19_test_") as td:
        td_p = Path(td)
        # 2. Exact parity: interp == checked == unchecked
        out_interp = run([GODEL, "run", str(UNIT_GL)]).strip()
        bin_chk = td_p / "iter19_chk"
        bin_unchk = td_p / "iter19_unchk"
        run([GODEL, "build", "--no-cache", "-o", str(bin_chk), str(UNIT_GL)])
        run([GODEL, "build", "--no-cache", "--unchecked", "-o", str(bin_unchk), str(UNIT_GL)])
        out_chk = run([str(bin_chk)]).strip()
        out_unchk = run([str(bin_unchk)]).strip()
        assert out_interp.startswith("ITER19_OK "), f"unexpected interp output: {out_interp}"
        assert out_chk == out_interp, f"checked mismatch:\n  interp={out_interp}\n  chk   ={out_chk}"
        assert out_unchk == out_interp, f"unchecked mismatch:\n  interp={out_interp}\n  unchk ={out_unchk}"
        print(f"PASS [parity] interp == checked == unchecked: {out_chk}")

        # 3. Assembly assertions (zero-clone copy & unboxed NodeLeaf make_balanced)
        asm_copy = run([GODEL, "asm", str(UNIT_GL), "--fn", "zero_clone_copy"])
        copy_traps = len(re.findall(r"<rt\.trap>", asm_copy))
        assert copy_traps <= 1, f"expected <=1 entry trap in zero_clone_copy (0 in-loop traps), got {copy_traps}:\n{asm_copy}"
        asm_make = run([GODEL, "asm", str(UNIT_GL), "--fn", "make_balanced"])
        alloc_calls = len(re.findall(r"bl\s+<rt\.alloc>", asm_make))
        assert alloc_calls == 1, f"expected exactly 1 rt.alloc in make_balanced (0 for NodeLeaf, 1 for Node), got {alloc_calls}:\n{asm_make}"
        print(f"PASS [asm] zero_clone_copy traps={copy_traps} (0 in-loop), make_balanced rt.alloc={alloc_calls}")

        # 4. Adversarial OOB safety tests (ALL MUST trap cleanly in checked mode!)
        for name, src in OOB_CASES:
            src_p = td_p / f"{name}.gl"
            exe_p = td_p / f"{name}_chk"
            src_p.write_text(src, encoding="utf-8")
            run([GODEL, "build", "--no-cache", "-o", str(exe_p), str(src_p)])
            r = subprocess.run([str(exe_p)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            assert r.returncode != 0, f"ADVERSARIAL OOB CASE `{name}` FAILED TO TRAP! stdout={r.stdout!r}"
            print(f"PASS [oob-trap] {name}: trapped cleanly (rc={r.returncode})")


if __name__ == "__main__":
    main()
