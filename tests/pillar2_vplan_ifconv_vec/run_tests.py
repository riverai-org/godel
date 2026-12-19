#!/usr/bin/env python3
"""Pillar 2 regression + codegen + trap-safety test runner."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "bin", "godel")

UNIT = os.path.join(os.path.dirname(__file__), "test_pillar2_vplan.gl")
TRAP = os.path.join(os.path.dirname(__file__), "test_pillar2_oob_trap.gl")


def run(cmd, check=True):
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=check)


with tempfile.TemporaryDirectory(prefix="pillar2_tests_") as scratch:
    # 1. Hygiene + formal verification on test_pillar2_vplan.gl
    run([GODEL, "fmt", "--check", UNIT])
    run([GODEL, "lint", "--strict", UNIT])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", UNIT])
    print("[ok] fmt + lint + prove on test_pillar2_vplan.gl")

    # 2. Checked vs Unchecked vs Interp bit-exact parity (includes all P0 soundness regressions)
    b_chk = os.path.join(scratch, "test_pillar2_chk")
    b_unc = os.path.join(scratch, "test_pillar2_unc")
    run([GODEL, "build", UNIT, "-o", b_chk, "-q"])
    run([GODEL, "build", "--unchecked", UNIT, "-o", b_unc, "-q"])
    o_chk = run([b_chk]).stdout.strip()
    o_unc = run([b_unc]).stdout.strip()
    o_run = run([GODEL, "run", "--backend", "interp", UNIT]).stdout.strip()
    assert o_chk == o_unc == o_run, f"Parity mismatch: chk={o_chk!r} unc={o_unc!r} interp={o_run!r}"
    print(f"[ok] 3-engine bit-exact parity: {o_chk}")

    # 3. Codegen assertions (verify real decoded AArch64 NEON instructions via objdump + per-fn godel asm)
    full_dis = run(["objdump", "-d", b_chk]).stdout
    for mnem in ["trn1", "trn2", "zip1", "zip2", "umax", "umin", "sshr", "fmla", "tbl"]:
        assert f"\t{mnem}\t" in full_dis, f"Expected decoded NEON instruction {mnem!r} in {b_chk}!"
    for fn_name in ["pred_filter_dual_agg", "pred_count_ge_small", "outer_red_jam_kernel", "nibble_unpack_groups"]:
        fn_asm = run([GODEL, "asm", "--fn", fn_name, UNIT]).stdout
        assert "ldr     q" in fn_asm or "str     q" in fn_asm, f"{fn_name} did not emit 128-bit NEON vector loads/stores!"
    print("[ok] decoded AArch64 NEON codegen assertions passed (PredVPlan, OuterRedJamPlan, NibbleUnpack)")

    # 4. Trap safety: non-inlined PredVPlan speculative load MUST trap on OOB in checked mode
    b_trap = os.path.join(scratch, "test_pillar2_oob_trap")
    run([GODEL, "build", TRAP, "-o", b_trap, "-q"])
    tr = run([b_trap], check=False)
    assert tr.returncode != 0, f"Expected OOB trap, got exit 0: {tr.stdout}"
    print(f"[ok] checked OOB trap preserved (exit={tr.returncode})")

    # 5. Checked-mode dead TUsize overflow trap preservation across NibbleUnpack, OuterRedJam, PredVPlan, and LICM 0-trip header
    dead_ov_cases = {
        "nibble_dead_ov": """module nibble_dead_ov
import std.io
fn nib_trap(enc: Slice<u8>, mut out: Slice<u32>, groups: usize, big: usize) -> usize {
  var pos: usize = 0
  var w: usize = 0
  var g: usize = 0
  while g < groups and pos + 4 <= enc.len and w + 8 <= out.len
      decreases groups - g {
    let _must_trap: usize = big + g
    let b0 = enc[pos] as u32
    let b1 = enc[pos + 1] as u32
    let b2 = enc[pos + 2] as u32
    let b3 = enc[pos + 3] as u32
    out[w] = b0 & 15
    out[w + 1] = b0 >> 4
    out[w + 2] = b1 & 15
    out[w + 3] = b1 >> 4
    out[w + 4] = b2 & 15
    out[w + 5] = b2 >> 4
    out[w + 6] = b3 & 15
    out[w + 7] = b3 >> 4
    pos = pos + 4
    w = w + 8
    g = g + 1
  }
  pos
}
fn main() -> u64 ! {Alloc, IO} {
  var enc: Vec<u8> = Vec.filled(64, 0x35)
  var out: Vec<u32> = Vec.filled(128, 0)
  let r0 = nib_trap(enc[0..64], &out[0..128], 1, 0)
  let big: usize = 0 -% 1
  let r1 = nib_trap(enc[0..64], &out[0..128], 8, big)
  print_u64((r0 +% r1) as u64)
  print_nl()
  0
}
""",
        "orj_dead_ov": """module orj_dead_ov
import std.io
fn orj_trap(a: Slice<f64>, b: Slice<f64>, mut out: Slice<f64>, big: usize) {
  for u in 0..8 {
    let _must_trap: usize = big + u
    var acc: f64 = 0.0
    for y in 0..8 {
      let a_row = y * 8
      for x in 0..8 {
        acc = acc + a[a_row + x] * b[u * 8 + x]
      }
    }
    out[u] = acc
  }
}
fn main() -> u64 ! {Alloc, IO} {
  var a: Vec<f64> = Vec.filled(64, 1.0)
  var b: Vec<f64> = Vec.filled(64, 1.0)
  var out: Vec<f64> = Vec.filled(8, 0.0)
  orj_trap(a[0..64], b[0..64], &out[0..8], 0)
  let big: usize = 0 -% 1
  orj_trap(a[0..64], b[0..64], &out[0..8], big)
  print_u64(if out[0] > 0.0 { 1 as u64 } else { 0 as u64 })
  print_nl()
  0
}
""",
        "pred_dead_ov": """module pred_dead_ov
import std.seq
import std.io
fn pred_trap(flags: Slice<u32>, lat: Slice<u32>, bytes: Slice<u64>, n: usize, min_lat: u32, big: usize) -> u64 {
  (0..n).filter(i => {
    let _must_trap: usize = big + i
    (flags[i] & 7) == 2 and lat[i] >= min_lat
  }).fold(0 as u64, (s, i) => s +% bytes[i])
}
fn main() -> u64 ! {Alloc, IO} {
  var flags: Vec<u32> = Vec.filled(8, 2)
  var lat: Vec<u32> = Vec.filled(8, 100)
  var bytes: Vec<u64> = Vec.filled(8, 5)
  let r0 = pred_trap(flags[0..8], lat[0..8], bytes[0..8], 1, 50, 0)
  let big: usize = 0 -% 1
  let r1 = pred_trap(flags[0..8], lat[0..8], bytes[0..8], 8, 50, big)
  print_u64(r0 +% r1)
  print_nl()
  0
}
""",
        "licm_hdr_0trip": """module licm_hdr_0trip
import std.io
fn licm_trap(a: Slice<u64>, n: usize, row: usize, stride: usize, d: u64) -> u64 {
  var i: usize = 0
  var acc: u64 = 0
  while {
    let _q = (100 as u64) / d
    i < n
  }
      decreases n - i {
    let base = row * stride
    acc = acc +% a[base + i]
    i = i + 1
  }
  acc
}
fn main() -> u64 ! {Alloc, IO} {
  var a: Vec<u64> = Vec.filled(64, 3)
  let r0 = licm_trap(a[0..64], 4, 1, 8, 2)
  let r1 = licm_trap(a[0..64], 0, 1, 8, 0)
  print_u64(r0 +% r1)
  print_nl()
  0
}
""",
    }
    for name, src in dead_ov_cases.items():
        p_gl = os.path.join(scratch, f"{name}.gl")
        p_bin = os.path.join(scratch, name)
        with open(p_gl, "w", encoding="utf-8") as f:
            f.write(src)
        run([GODEL, "build", p_gl, "-o", p_bin, "-q"])
        r_nat = run([p_bin], check=False)
        r_int = run([GODEL, "run", "--backend", "interp", p_gl], check=False)
        assert r_nat.returncode != 0 and r_int.returncode != 0, (
            f"{name}: expected checked overflow trap! nat={r_nat.returncode} interp={r_int.returncode}"
        )
    print("[ok] dead checked-TUsize overflow traps preserved across NibbleUnpack, OuterRedJam, PredVPlan")
