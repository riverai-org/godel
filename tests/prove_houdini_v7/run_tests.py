#!/usr/bin/env python3
"""Benchmark & Soundness Suite for Houdini v7 — In-Place `.len`/Struct-Field Frames,
`*.wf` Predicate Abstraction, Argmin/Argmax Element Linking (`v == xs[idx]`),
and Inner-Guard Constant Caps.

Tests:
  1. 8 realistic unannotated programs (ZERO manual loop invariants!) covering all 4
     Houdini v7 engines (failing on v1..v6 baseline, 100% PROVED+GKERNEL with v7):
     - In-place Vec element mutation preserving fixed length (`st.len == 16`)
     - In-place Vec element mutation preserving symbolic `xs.len == old(xs).len`
     - Struct with multiple Vec fields (`m.keys.len == cap and m.vals.len == cap`)
       mutated in-place inside a loop (zero manual invariants!)
     - Predicate-abstraction `*.wf(s)` preserved across helper calls in a loop
     - Argmin (`min_v == xs[min_i]`, `min_i < xs.len`) with ZERO invariants
     - Argmax (`max_v == xs[max_i]`, `max_i < xs.len`) with ZERO invariants
     - Inner-guard cap (`if stack_len < 54 { stack_len += 1 }` -> `stack_len <= 54`)
     - Large i32.max accumulator cap (`if acc <= 2147483647 - x`)
  2. 5 negative soundness tests (mutating len via push, breaking `*.wf`, wrong
     argmin init, off-by-one guard cap, false struct field invariant MUST fail!).
  3. Lazy zero-overhead check on already-passing modules.
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

V7_SUITE = r"""module test_houdini_v7
import std.slice
import std.vec

struct KvTable: Data {
  keys: Vec<u64>
  vals: Vec<u64>
  cap: usize
}

spec fn KvTable.wf(t: KvTable) -> bool {
  t.cap > 0 and t.keys.len == t.cap and t.vals.len == t.cap
}

fn kv_put_slot(mut t: KvTable, slot: usize, k: u64, v: u64)
  requires hwf: KvTable.wf(t)
  requires hs: slot < t.cap
  ensures hwf_out: KvTable.wf(t)
  ensures hcap: t.cap == old(t).cap
{
  proof { reveal KvTable.wf }
  t.keys[slot] = k
  t.vals[slot] = v
}

// 1. In-place element mutation preserving fixed constant length (`st.len == 16`)
fn xor_block16(mut st: Vec<u8>, mask: u8)
  requires h16: st.len == 16
  ensures h16_out: st.len == 16
{
  var i: usize = 0
  while i < 16
      decreases 16 - i {
    st[i] = st[i] ^ mask
    i += 1
  }
}

// 2. In-place element mutation preserving symbolic `xs.len == old(xs).len`
fn scale_in_place(mut xs: Vec<u64>, k: u64)
  ensures hlen: xs.len == old(xs).len
{
  let n = xs.len
  var i: usize = 0
  while i < n
      decreases n - i {
    xs[i] = xs[i] *% k
    i += 1
  }
}

// 3. Multi-field struct mutated in place preserving `t.keys.len == t.cap and t.vals.len == t.cap`
fn zero_kv_table(mut t: KvTable)
  requires hcap: t.cap > 0
  requires hk: t.keys.len == t.cap
  requires hv: t.vals.len == t.cap
  ensures hk_out: t.keys.len == t.cap
  ensures hv_out: t.vals.len == t.cap
{
  let n = t.cap
  var i: usize = 0
  while i < n
      decreases n - i {
    t.keys[i] = 0
    t.vals[i] = 0
    i += 1
  }
}

// 4. Predicate-abstraction `KvTable.wf(t)` preserved across helper calls in a loop
fn fill_kv_wf(mut t: KvTable, v: u64)
  requires hwf: KvTable.wf(t)
  ensures hwf_out: KvTable.wf(t)
{
  let n = t.cap
  var i: usize = 0
  while i < n
      decreases n - i {
    kv_put_slot(&t, i, i as u64, v)
    i += 1
  }
}

// 5. Argmin: `min_v == xs[min_i]` and `min_i < xs.len` (ZERO invariants!)
fn find_argmin(xs: Slice<u64>) -> (usize, u64)
  requires hne: xs.len > 0
  ensures hidx: result.0 < xs.len
  ensures hval: result.1 == xs[result.0]
{
  var best_i: usize = 0
  var best_v: u64 = xs[0]
  var i: usize = 1
  while i < xs.len
      decreases xs.len - i {
    if xs[i] < best_v {
      best_v = xs[i]
      best_i = i
    }
    i += 1
  }
  (best_i, best_v)
}

// 6. Argmax: `max_v == xs[max_i]` and `max_i < xs.len` (ZERO invariants!)
fn find_argmax(xs: Slice<u64>) -> (usize, u64)
  requires hne: xs.len > 0
  ensures hidx: result.0 < xs.len
  ensures hval: result.1 == xs[result.0]
{
  var best_i: usize = 0
  var best_v: u64 = xs[0]
  var i: usize = 1
  while i < xs.len
      decreases xs.len - i {
    if xs[i] > best_v {
      best_v = xs[i]
      best_i = i
    }
    i += 1
  }
  (best_i, best_v)
}

// 7. Inner-guard cap (`if stack_len < 54 { stack_len += 1 }` -> `stack_len <= 54`)
fn capped_push_count(xs: Slice<u64>) -> usize
  ensures hcap: result <= 54
{
  var stack_len: usize = 0
  var i: usize = 0
  while i < xs.len
      decreases xs.len - i {
    if xs[i] != 0 and stack_len < 54 {
      stack_len += 1
    }
    i += 1
  }
  stack_len
}

// 8. Large i32.max accumulator cap (`acc <= 2147483647`)
fn capped_i32_acc(xs: Slice<u32>) -> u64
  ensures hcap: result <= 2147483647
{
  var acc: u64 = 0
  var i: usize = 0
  while i < xs.len
      decreases xs.len - i {
    let v = xs[i] as u64
    if acc <= 2147483647 and v <= 2147483647 - acc {
      acc += v
    }
    i += 1
  }
  acc
}
"""

NEGATIVE_TESTS = [
    (
        "neg_push_breaks_len16",
        """module neg_push_breaks_len16
import std.vec
fn bad(mut st: Vec<u8>) ! Alloc
  requires h16: st.len == 16
  ensures h16_out: st.len == 16
{
  var i: usize = 0
  while i < 4 decreases 4 - i {
    st.push(0)
    i += 1
  }
}
""",
        "ensures.h16_out",
    ),
    (
        "neg_bad_argmin_mismatch",
        """module neg_bad_argmin_mismatch
import std.slice
fn bad(xs: Slice<u64>) -> (usize, u64)
  requires hne: xs.len > 0
  ensures hval: result.1 == xs[result.0]
{
  var best_i: usize = 0
  var best_v: u64 = xs[0] +% 1
  var i: usize = 1
  while i < xs.len decreases xs.len - i {
    if xs[i] < best_v {
      best_v = xs[i]
      best_i = i
    }
    i += 1
  }
  (best_i, best_v)
}
""",
        "ensures.hval",
    ),
    (
        "neg_bad_guard_cap_off_by_one",
        """module neg_bad_guard_cap_off_by_one
import std.slice
fn bad(xs: Slice<u64>) -> usize
  ensures hcap: result <= 54
{
  var stack_len: usize = 0
  var i: usize = 0
  while i < xs.len decreases xs.len - i {
    if stack_len <= 54 { stack_len += 1 }
    i += 1
  }
  stack_len
}
""",
        "ensures.hcap",
    ),
    (
        "neg_bad_wf_not_preserved",
        """module neg_bad_wf_not_preserved
import std.vec
struct Box2: Data {
  a: Vec<u64>
  cap: usize
}
spec fn Box2.wf(b: Box2) -> bool { b.a.len == b.cap }
fn bad(mut b: Box2) ! Alloc
  requires hwf: Box2.wf(b)
  ensures hwf_out: Box2.wf(b)
{
  var i: usize = 0
  while i < 3 decreases 3 - i {
    b = { a: b.a, cap: b.cap +% 1 }
    i += 1
  }
}
""",
        "ensures.hwf_out",
    ),
    (
        "neg_bad_struct_len_oob",
        """module neg_bad_struct_len_oob
import std.vec
struct PairV: Data {
  a: Vec<u64>
  b: Vec<u64>
}
fn bad(mut p: PairV, n: usize)
  requires ha: p.a.len == n
  ensures hb: p.b.len == n
{
  var i: usize = 0
  while i < n decreases n - i {
    p.a[i] = 1
    i += 1
  }
}
""",
        "ensures.hb",
    ),
]


def run_cmd(cmd: list[str], cwd: pathlib.Path) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    return p.returncode, p.stdout, p.stderr, (time.perf_counter() - t0) * 1000.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", required=True)
    ap.add_argument("--baseline", default="")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parents[2]
    godel = str(pathlib.Path(args.godel).resolve())
    base = str(pathlib.Path(args.baseline).resolve()) if args.baseline else ""

    with tempfile.TemporaryDirectory(prefix="houdini_v7_test_") as td:
        tdp = pathlib.Path(td)
        f1 = tdp / "test_houdini_v7.gl"
        f1.write_text(V7_SUITE)

        print("=== Part 1: 8 Unannotated Houdini v7 Programs (len-frame, *.wf, argmin/max, guard-caps) ===")
        if base:
            rc_b, out_b, err_b, ms_b = run_cmd([base, "prove", "--no-cache", str(f1)], repo)
            last_b = (err_b.strip().splitlines() or out_b.strip().splitlines() or [""])[-1]
            print(f"  Baseline (v1..v6): rc={rc_b} ({ms_b:.1f} ms) {last_b}")
            if rc_b == 0:
                print("FAIL: baseline unexpectedly proved v7 suite!", file=sys.stderr)
                return 1

        times = []
        for idx in range(3):
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", str(f1)], repo)
            if rc != 0:
                print(f"FAIL: Houdini v7 failed suite:\n{out}\n{err}", file=sys.stderr)
                return 1
            times.append(ms)
            if idx == 0:
                print(f"  Houdini v7       : rc=0 {out.strip()}")
        print(f"  Houdini v7 median cold prove (8 fns): {statistics.median(times):.1f} ms")

        print(f"\n=== Part 2: Negative Soundness Suite ({len(NEGATIVE_TESTS)}/{len(NEGATIVE_TESTS)} MUST parse, typecheck, & fail prove) ===")
        for name, src, expected_ob in NEGATIVE_TESTS:
            nf = tdp / f"{name}.gl"
            nf.write_text(src)
            rc_chk, out_chk, err_chk, _ = run_cmd([godel, "check", str(nf)], repo)
            if rc_chk != 0:
                print(f"NEGATIVE TEST FIXTURE COMPILE ERROR in {name}:\n{out_chk}\n{err_chk}", file=sys.stderr)
                return 1
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", str(nf)], repo)
            combined = out + "\n" + err
            if rc == 0:
                print(f"SOUNDNESS FAILURE: {name} unexpectedly passed!\n{combined}", file=sys.stderr)
                return 1
            if "compile error" in combined or "error[prove]:" not in combined or expected_ob not in combined:
                print(f"NEGATIVE TEST DIAGNOSTIC MISMATCH in {name} (expected `error[prove]:` + `{expected_ob}`):\n{combined}", file=sys.stderr)
                return 1
            print(f"  [PASS] {name} checked OK & rejected by prover on `{expected_ob}` (rc={rc}, {ms:.1f} ms)")

        print("\n=== Part 3: Lazy Zero-Overhead Check on Already-Passing Modules ===")
        for mod in ["godelc/prove/ir.gl", "std/slice.gl", "godelc/prove/houdini_v2.gl"]:
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", mod], repo)
            if rc != 0:
                print(f"FAIL: {mod} regressed:\n{out}\n{err}", file=sys.stderr)
                return 1
            if base and mod != "godelc/prove/houdini_v2.gl":
                _, _, _, bms = run_cmd([base, "prove", "--no-cache", mod], repo)
                print(f"  [PASS] {mod}: {ms:.0f} ms (base={bms:.0f} ms, ratio={ms/max(bms,1.0):.2f}x)  {out.strip()}")
            else:
                print(f"  [PASS] {mod}: {ms:.0f} ms  {out.strip()}")

    print("\nALL HOUDINI V7 TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
