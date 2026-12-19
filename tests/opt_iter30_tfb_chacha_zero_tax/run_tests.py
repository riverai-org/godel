#!/usr/bin/env python3
"""Iteration 30 verification & genuine OOB / __req__ trap preservation test suite."""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
TEST_GL = os.path.join(os.path.dirname(__file__), "test_iter30.gl")

TRAP_CASES = [
    (
        "copy_slice_bounded_req_oob",
        """module trap_copy_req
import std.text
import std.slice
import std.vec

fn copy_slice_bounded(src: Slice<u8>, mut dst: Slice<u8>, out: usize) -> usize
  requires out <= dst.len
{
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
  var buf: Vec<u8> = Vec.filled(8, 0)
  let _ = copy_slice_bounded("hello".as_bytes, &buf[..], 9)
}
""",
    ),
    (
        "eq_bytes_req_p0_gt_p1",
        """module trap_eq_req1
import std.text
import std.slice

fn eq_bytes(buf: Slice<u8>, p0: usize, p1: usize, lit: Slice<u8>) -> bool
  requires p0 <= p1 and p1 <= buf.len
{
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

fn main() {
  let _ = eq_bytes("GET / HTTP/1.1".as_bytes, 5, 2, "GET".as_bytes)
}
""",
    ),
    (
        "eq_bytes_req_p1_gt_len",
        """module trap_eq_req2
import std.text
import std.slice

fn eq_bytes(buf: Slice<u8>, p0: usize, p1: usize, lit: Slice<u8>) -> bool
  requires p0 <= p1 and p1 <= buf.len
{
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

fn main() {
  let _ = eq_bytes("GET".as_bytes, 0, 5, "GET".as_bytes)
}
""",
    ),
    (
        "starts_with_ci_req_oob",
        """module trap_swci_req
import std.text
import std.slice

fn lower_ascii(b: u8) -> u8 = if b >= b'A' and b <= b'Z' { b + 32 } else { b }

fn starts_with_ci(buf: Slice<u8>, p0: usize, end: usize, needle: Slice<u8>) -> bool
  requires p0 <= end and end <= buf.len
{
  if p0 + needle.len > end {
    return false
  }
  for k in 0..needle.len {
    if lower_ascii(buf[p0 + k]) != needle[k] {
      return false
    }
  }
  true
}

fn main() {
  let _ = starts_with_ci("host:".as_bytes, 0, 99, "host:".as_bytes)
}
""",
    ),
    (
        "chacha_qr_short_state_oob",
        """module trap_chacha_oob
import std.slice
import std.vec

fn rotl32(v: u32, c: u32) -> u32 = (v << c) | (v >> (32 - c))

fn chacha_qr(mut st: Slice<u32>, ia: usize, ib: usize, ic: usize, id: usize)
  requires 16 <= st.len and ia < 16 and ib < 16 and ic < 16 and id < 16
{
  var a = st[ia]
  var b = st[ib]
  var c = st[ic]
  var d = st[id]
  a = a +% b
  d = rotl32(d ^ a, 16)
  c = c +% d
  b = rotl32(b ^ c, 12)
  a = a +% b
  d = rotl32(d ^ a, 8)
  c = c +% d
  b = rotl32(b ^ c, 7)
  st[ia] = a
  st[ib] = b
  st[ic] = c
  st[id] = d
}

fn main() ! Alloc {
  var st: Vec<u32> = Vec.filled(8, 0)
  for _ in 0..2 {
    chacha_qr(&st[..], 0, 4, 8, 12)
    chacha_qr(&st[..], 1, 5, 9, 13)
    chacha_qr(&st[..], 2, 6, 10, 14)
    chacha_qr(&st[..], 3, 7, 11, 15)
    chacha_qr(&st[..], 0, 5, 10, 15)
    chacha_qr(&st[..], 1, 6, 11, 12)
    chacha_qr(&st[..], 2, 7, 8, 13)
    chacha_qr(&st[..], 3, 4, 9, 14)
  }
}
""",
    ),
    (
        "copy_slice_bytes_oob",
        """module trap_csb_oob
import std.slice
import std.vec
import std.simd

fn copy_slice_bytes(src: Slice<u8>, s_off: usize, mut dst: Slice<u8>, d_off: usize, count: usize)
  requires s_off + count <= src.len and d_off + count <= dst.len
{
  var i: usize = 0
  while i + 16 <= count
      decreases count - i {
    let v = Simd.load_u8x16(src, s_off + i)
    Simd.store_u8x16(v, &dst, d_off + i)
    i = i + 16
  }
  while i < count
      decreases count - i {
    dst[d_off + i] = src[s_off + i]
    i = i + 1
  }
}

fn main() ! Alloc {
  var src: Vec<u8> = Vec.filled(32, 1)
  var dst: Vec<u8> = Vec.filled(20, 0)
  copy_slice_bytes(src[..], 0, &dst[..], 0, 24)
}
""",
    ),
]


def run(cmd, **kwargs):
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, **kwargs)


def main():
    # 1. Hygiene + formal verification of test_iter30.gl
    for step, cmd in [
        ("fmt", [GODEL, "fmt", "--check", TEST_GL]),
        ("lint", [GODEL, "lint", "--strict", TEST_GL]),
        ("prove", [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", TEST_GL]),
    ]:
        r = run(cmd)
        if r.returncode != 0:
            print(f"FAIL [{step}] {TEST_GL}:\n{r.stdout}\n{r.stderr}")
            sys.exit(1)
        print(f"PASS [{step}] {os.path.relpath(TEST_GL, ROOT)}")

    with tempfile.TemporaryDirectory() as td:
        # 2. Functional parity (Checked vs Unchecked)
        for mode, flags in [("checked", []), ("unchecked", ["--unchecked"])]:
            out_bin = os.path.join(td, f"test_iter30_{mode}")
            rb = run([GODEL, "build", "--no-cache", "-q", *flags, "-o", out_bin, TEST_GL])
            if rb.returncode != 0:
                print(f"FAIL [build-{mode}]:\n{rb.stdout}\n{rb.stderr}")
                sys.exit(1)
            rr = run([out_bin])
            if rr.returncode != 0 or rr.stdout.strip() != "ITER30_PASS":
                print(f"FAIL [run-{mode}] rc={rr.returncode} out={rr.stdout!r} err={rr.stderr!r}")
                sys.exit(1)
            print(f"PASS [run-{mode}] ITER30_PASS")

        # 3. Genuine OOB / __req__ trap preservation (all must trap with rc != 0!)
        for name, src in TRAP_CASES:
            src_p = os.path.join(td, f"{name}.gl")
            bin_p = os.path.join(td, name)
            with open(src_p, "w") as f:
                f.write(src)
            rb = run([GODEL, "build", "--no-cache", "-q", "-o", bin_p, src_p])
            if rb.returncode != 0:
                print(f"FAIL [trap-build {name}]:\n{rb.stdout}\n{rb.stderr}")
                sys.exit(1)
            rr = run([bin_p])
            if rr.returncode == 0:
                print(f"FAIL [trap {name}] expected rc != 0, got rc=0!")
                sys.exit(1)
            print(f"PASS [trap {name}] trapped as expected (rc={rr.returncode})")

    print("ALL ITER30 TESTS PASSED")


if __name__ == "__main__":
    main()
