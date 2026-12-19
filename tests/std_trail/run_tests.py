#!/usr/bin/env python3
"""Verification, negative linearity, and performance benchmark suite for `std/trail.gl`.

Verifies:
  1. Static gates: 0 `! Div`, 0 `axiom`, 0 `sorry`, `godel fmt --check`,
     `godel lint --strict`, `godel prove --no-cache --strict-slow --slow-vc-ms 500`.
  2. Functional e2e correctness (native binary):
     - Nested 5-deep `checkpoint` / `set` / `push` / `rollback` / `commit` on `TrailVec<u64>`,
       including inner commit with `log_len == 0` rolled back by an outer checkpoint,
       root commit undo-log reset across 1,000 sequential transactions, and `IndexedSeq` / `as_slice()`.
     - Nested 5-deep `checkpoint` / `insert` / `get` / `contains_key` / `rollback` / `commit`
       on `TrailMap<u64>` (both fresh inserts and overwrites, growth before checkpoint,
       immediate checkpoint on empty map, and root commit undo-log reset).
     - Real N-Queens (`N = 12`) backtracking solver using `TrailVec<u64>` verifying exact
       solution count (`14,200`).
  3. Negative compile-time linear-type tests (`godel check` must reject):
     - Dropping an unconsumed `TrailMark`,
     - Reusing a `TrailMark` twice,
     - Leaking a `TrailMark` on an early-return branch,
     - Forging a `TrailMark` struct literal outside `std.trail`,
     - Destructuring `TrailMark.mk` outside `std.trail`.
  4. Native performance benchmarks:
     - `TrailVec<u64>` vs `Vec<u64>.clone`: 100,000 branch checkpoints over 4,096 entries (`> 50x` speedup),
     - `TrailMap<u64>` vs table clone: 100,000 scoped symbol-table checkpoints over 4,096 entries (`> 50x` speedup),
     - `TrailVec.as_slice().sum()` vs raw `Vec<u64>[..].sum()` SIMD read throughput (`~1.00x`).
"""

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.environ.get("GODEL_BIN", os.path.join(ROOT, "bin", "godel"))


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return "\n".join(re.sub(r"//.*", "", line) for line in text.splitlines())


def gate_static() -> bool:
    trail_path = os.path.join(ROOT, "std", "trail.gl")
    code = strip_comments(open(trail_path, "r", encoding="utf-8").read())
    bad = []
    for idx, line in enumerate(code.splitlines(), 1):
        if re.search(r"!\s*(\{[^}]*\bDiv\b|Div\b)", line):
            bad.append(f"std/trail.gl:{idx}: unexpected ! Div")
        if re.match(r"^\s*axiom\b", line):
            bad.append(f"std/trail.gl:{idx}: unexpected axiom")
        if re.search(r"\bsorry\b", line):
            bad.append(f"std/trail.gl:{idx}: unexpected sorry")
    if bad:
        print("[FAIL] static scan:")
        for b in bad:
            print(" ", b)
        return False
    print("[1/8] 0 ! Div, 0 axioms, 0 sorry in std/trail.gl: PASS")

    r_fmt = run([GODEL, "fmt", "--check", "std/trail.gl"])
    if r_fmt.returncode != 0:
        print("[FAIL] godel fmt --check std/trail.gl")
        print(r_fmt.stdout + r_fmt.stderr)
        return False
    print("[2/8] godel fmt --check std/trail.gl: PASS")

    r_lint = run([GODEL, "lint", "--strict", "std/trail.gl"])
    if r_lint.returncode != 0:
        print("[FAIL] godel lint --strict std/trail.gl")
        print(r_lint.stdout + r_lint.stderr)
        return False
    print("[3/8] godel lint --strict std/trail.gl: PASS")

    r_prove = run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "std/trail.gl"])
    if r_prove.returncode != 0:
        print("[FAIL] godel prove --no-cache --strict-slow --slow-vc-ms 500 std/trail.gl")
        print(r_prove.stdout + r_prove.stderr)
        return False
    summary = (r_prove.stdout + r_prove.stderr).strip().splitlines()[-1]
    print(f"[4/8] godel prove (--no-cache --strict-slow): PASS ({summary})")
    return True


NEGATIVE_TESTS = [
    (
        "drop_unconsumed_mark_vec",
        """module neg_drop_vec
import std.trail

fn bad_drop() -> Unit ! Alloc {
  var tv: TrailVec<u64> = TrailVec.new()
  TrailVec.push(&tv, 10)
  let _mk = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 0, 20)
  ()
}
""",
    ),
    (
        "drop_unconsumed_mark_map",
        """module neg_drop_map
import std.trail

fn bad_drop_map() -> Unit ! Alloc {
  var m: TrailMap<u64> = TrailMap.new()
  let _mk = TrailMap.checkpoint(&m)
  TrailMap.insert(&m, 1, 42)
  ()
}
""",
    ),
    (
        "reuse_mark_twice",
        """module neg_reuse
import std.trail

fn bad_reuse() -> Unit ! Alloc {
  var tv: TrailVec<u64> = TrailVec.new()
  TrailVec.push(&tv, 10)
  let mk = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 0, 20)
  TrailVec.rollback(&tv, mk)
  TrailVec.commit(&tv, mk)
  ()
}
""",
    ),
    (
        "leak_mark_on_early_return",
        """module neg_branch_leak
import std.trail

fn bad_branch(flag: bool) -> u64 ! Alloc {
  var tv: TrailVec<u64> = TrailVec.new()
  TrailVec.push(&tv, 10)
  let mk = TrailVec.checkpoint(&tv)
  if flag {
    return 1
  }
  TrailVec.rollback(&tv, mk)
  0
}
""",
    ),
    (
        "forge_mark_outside_module",
        """module neg_forge
import std.trail

fn bad_forge() -> Unit ! Alloc {
  var tv: TrailVec<u64> = TrailVec.new()
  let mk: TrailMark<TrailVec<u64>> = { vec_len: 0, log_len: 0, depth: 0, trail_id: 0 }
  TrailVec.commit(&tv, mk)
  ()
}
""",
    ),
    (
        "destructure_mark_outside_module",
        """module neg_destructure
import std.trail

fn bad_destructure() -> usize ! Alloc {
  var tv: TrailVec<u64> = TrailVec.new()
  let mk = TrailVec.checkpoint(&tv)
  let TrailMark.mk(v, _, _, _) = mk
  v
}
""",
    ),
    (
        "mix_vec_and_map_mark",
        """module neg_mix_vec_map
import std.trail

fn bad_mix() -> Unit ! Alloc {
  var tv: TrailVec<u64> = TrailVec.new()
  var tm: TrailMap<u64> = TrailMap.new()
  let mv = TrailVec.checkpoint(&tv)
  let mm = TrailMap.checkpoint(&tm)
  TrailMap.rollback(&tm, mv)
  TrailVec.rollback(&tv, mm)
  ()
}
""",
    ),
    (
        "mix_different_vec_elem_mark",
        """module neg_mix_elem
import std.trail

fn bad_mix_elem() -> Unit ! Alloc {
  var v1: TrailVec<u64> = TrailVec.new()
  var v2: TrailVec<i64> = TrailVec.new()
  let m1 = TrailVec.checkpoint(&v1)
  let m2 = TrailVec.checkpoint(&v2)
  TrailVec.rollback(&v2, m1)
  TrailVec.rollback(&v1, m2)
  ()
}
""",
    ),
]


RUNTIME_TRAP_TESTS = [
    (
        "vec_out_of_order_rollback_same_log_len",
        """module trap_vec_ooo
import std.trail

fn main() -> Unit ! Alloc {
  var tv: TrailVec<u64> = TrailVec.new()
  let m1 = TrailVec.checkpoint(&tv)
  TrailVec.push(&tv, 11)
  let m2 = TrailVec.checkpoint(&tv)
  TrailVec.push(&tv, 22)
  // Both m1.log_len == 0 and m2.log_len == 0; out-of-order rollback(m1) MUST trap!
  TrailVec.rollback(&tv, m1)
  TrailVec.rollback(&tv, m2)
  ()
}
""",
    ),
    (
        "map_out_of_order_rollback_same_log_len",
        """module trap_map_ooo
import std.trail

fn main() -> Unit ! Alloc {
  var m: TrailMap<u64> = TrailMap.with_capacity(12)
  let m1 = TrailMap.checkpoint(&m)
  let m2 = TrailMap.checkpoint(&m)
  TrailMap.insert(&m, 1, 10)
  // Both m1.log_len == 0 and m2.log_len == 0; out-of-order rollback(m1) MUST trap!
  TrailMap.rollback(&m, m1)
  TrailMap.rollback(&m, m2)
  ()
}
""",
    ),
    (
        "vec_cross_instance_id_mismatch",
        """module trap_vec_id
import std.trail

fn main() -> Unit ! Alloc {
  var v1: TrailVec<u64> = TrailVec.new_with_id(101)
  var v2: TrailVec<u64> = TrailVec.new_with_id(202)
  let m1 = TrailVec.checkpoint(&v1)
  let m2 = TrailVec.checkpoint(&v2)
  // Passing v2's mark to v1 MUST trap on trail_id mismatch!
  TrailVec.rollback(&v1, m2)
  TrailVec.rollback(&v2, m1)
  ()
}
""",
    ),
    (
        "map_cross_instance_id_mismatch",
        """module trap_map_id
import std.trail

fn main() -> Unit ! Alloc {
  var m1: TrailMap<u64> = TrailMap.new_with_id(101)
  var m2: TrailMap<u64> = TrailMap.new_with_id(202)
  let mk1 = TrailMap.checkpoint(&m1)
  let mk2 = TrailMap.checkpoint(&m2)
  // Passing m2's mark to m1 MUST trap on trail_id mismatch!
  TrailMap.rollback(&m1, mk2)
  TrailMap.rollback(&m2, mk1)
  ()
}
""",
    ),
]


VERIFIED_CALLER_SRC = r"""module verified_trail_caller
import std.list
import std.trail

/// End-to-end verified external caller: proves `push(10); checkpoint; set(0, 99); rollback`
/// statically restores `get(tv, 0) == 10` using only `std.trail`'s public contracts & theorems!
fn caller_push_set_rollback() -> u64 ! Alloc
  ensures exact: result == 10
{
  var tv: TrailVec<u64> = TrailVec.new()
  TrailVec.push(&tv, 10)
  let ghost snap = tv.data
  let ghost u0 = tv.undo_idx
  let ghost v0 = tv.undo_val
  let mk: TrailMark<TrailVec<u64>> = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 0, 99)
  let ghost d_after = tv.data
  let ghost u1 = tv.undo_idx
  let ghost v1 = tv.undo_val
  proof {
    let _mv = TrailVec.mark_valid(tv, mk)
    reveal TrailVec.mark_valid
  }
  TrailVec.rollback(&tv, mk)
  proof {
    trail_replay_inv_done(tv.data, d_after, u1, v1, 0, 1, 0)
    TrailVec.set_rollback_restores(snap, u0, v0, 0, 99, 0)
    assert h0: snap[0] == 10
  }
  TrailVec.get(tv, 0)
}
"""


def gate_negative_linear() -> bool:
    ok = True
    with tempfile.TemporaryDirectory() as td:
        for name, src in NEGATIVE_TESTS:
            p = os.path.join(td, f"{name}.gl")
            with open(p, "w", encoding="utf-8") as f:
                f.write(src)
            r = run([GODEL, "check", "--no-cache", p])
            if r.returncode == 0:
                print(f"  [FAIL] {name}: expected compile-time linear/type error, but godel check succeeded!")
                ok = False
            else:
                first_err = next(
                    (ln.strip() for ln in (r.stderr + r.stdout).splitlines() if "error" in ln),
                    "rejected",
                )
                print(f"  [ok] {name}: rejected ({first_err})")
    print(f"[5/8] Negative compile-time linearity & phantom-type tests ({len(NEGATIVE_TESTS)}/{len(NEGATIVE_TESTS)}): {'PASS' if ok else 'FAIL'}")
    return ok


def gate_verified_caller() -> bool:
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "verified_trail_caller.gl")
        with open(p, "w", encoding="utf-8") as f:
            f.write(VERIFIED_CALLER_SRC)
        r = run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", p])
        if r.returncode != 0:
            print("[FAIL] External verified caller proof failed:")
            print(r.stdout + r.stderr)
            return False
        summary = (r.stdout + r.stderr).strip().splitlines()[-1]
        print(f"[6/8] External verified caller end-to-end proof: PASS ({summary})")
        return True


def gate_runtime_contract_traps() -> bool:
    ok = True
    with tempfile.TemporaryDirectory() as td:
        for name, src in RUNTIME_TRAP_TESTS:
            src_path = os.path.join(td, f"{name}.gl")
            bin_path = os.path.join(td, name)
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(src)
            r_build = run([GODEL, "build", "--no-cache", "-o", bin_path, src_path])
            if r_build.returncode != 0:
                print(f"  [FAIL] {name}: failed to build runtime trap test:")
                print(r_build.stdout + r_build.stderr)
                ok = False
                continue
            r_run = run([bin_path])
            if r_run.returncode == 0:
                print(f"  [FAIL] {name}: expected runtime __req__ trap (non-zero exit), but exited 0!")
                ok = False
            else:
                print(f"  [ok] {name}: trapped at runtime (rc={r_run.returncode})")
    print(f"[7/8] Runtime __req__ contract trap tests ({len(RUNTIME_TRAP_TESTS)}/{len(RUNTIME_TRAP_TESTS)}): {'PASS' if ok else 'FAIL'}")
    return ok


E2E_AND_BENCH_SRC = r"""module test_std_trail
import std.io
import std.vec
import std.seq
import std.sync
import std.trail

fn check(cond: bool, msg: str) -> Unit ! IO {
  if not cond {
    print_str("FAIL: ")
    print_str(msg)
    print_nl()
    exit(1)
  }
}

fn print_kv(key: str, val: u64) -> Unit ! IO {
  print_str(key)
  print_str("=")
  print_u64(val)
  print_nl()
}

fn test_trail_vec_nested_5() -> Unit ! {IO, Alloc} {
  var tv: TrailVec<u64> = TrailVec.with_capacity(16, 32)
  TrailVec.push(&tv, 10)
  TrailVec.push(&tv, 20)
  TrailVec.push(&tv, 30)
  TrailVec.set(&tv, 1, 25)
  check(TrailVec.log_len(tv) == 0, "set outside checkpoint should not log")
  check(TrailVec.get(tv, 1) == 25, "outside set applied")

  // Level 1 checkpoint: [10, 25, 30]
  let m1 = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 0, 100)
  TrailVec.push(&tv, 40)

  // Level 2 checkpoint: [100, 25, 30, 40]
  let m2 = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 3, 400)
  TrailVec.push(&tv, 50)

  // Level 3 checkpoint: [100, 25, 30, 400, 50]
  let m3 = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 0, 1000)
  TrailVec.set(&tv, 4, 500)
  TrailVec.push(&tv, 60)

  // Level 4 checkpoint: [1000, 25, 30, 400, 500, 60]
  let m4 = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 2, 3000)
  TrailVec.push(&tv, 70)

  // Level 5 checkpoint: [1000, 25, 3000, 400, 500, 60, 70]
  let m5 = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 0, 9999)
  TrailVec.set(&tv, 6, 7777)
  TrailVec.push(&tv, 80)
  check(TrailVec.len(tv) == 8, "L5 len == 8")
  check(TrailVec.get(tv, 0) == 9999, "L5 [0]")
  check(TrailVec.get(tv, 6) == 7777, "L5 [6]")
  check(TrailVec.get(tv, 7) == 80, "L5 [7]")

  // Rollback L5 -> [1000, 25, 3000, 400, 500, 60, 70]
  TrailVec.rollback(&tv, m5)
  check(TrailVec.len(tv) == 7, "after L5 rollback len == 7")
  check(TrailVec.get(tv, 0) == 1000, "after L5 rollback [0]")
  check(TrailVec.get(tv, 2) == 3000, "after L5 rollback [2]")
  check(TrailVec.get(tv, 6) == 70, "after L5 rollback [6]")

  // Commit L4 -> keep [1000, 25, 3000, 400, 500, 60, 70]
  TrailVec.commit(&tv, m4)
  check(TrailVec.len(tv) == 7, "after L4 commit len == 7")
  check(TrailVec.get(tv, 2) == 3000, "after L4 commit [2]")

  // Rollback L3 -> must undo BOTH L4's committed changes AND L3's changes!
  // -> [100, 25, 30, 400, 50]
  TrailVec.rollback(&tv, m3)
  check(TrailVec.len(tv) == 5, "after L3 rollback len == 5")
  check(TrailVec.get(tv, 0) == 100, "after L3 rollback [0]")
  check(TrailVec.get(tv, 2) == 30, "after L3 rollback [2]")
  check(TrailVec.get(tv, 3) == 400, "after L3 rollback [3]")
  check(TrailVec.get(tv, 4) == 50, "after L3 rollback [4]")

  // Rollback L2 -> [100, 25, 30, 40]
  TrailVec.rollback(&tv, m2)
  check(TrailVec.len(tv) == 4, "after L2 rollback len == 4")
  check(TrailVec.get(tv, 3) == 40, "after L2 rollback [3]")

  // Rollback L1 -> [10, 25, 30]
  TrailVec.rollback(&tv, m1)
  check(TrailVec.len(tv) == 3, "after L1 rollback len == 3")
  check(TrailVec.get(tv, 0) == 10, "after L1 rollback [0]")
  check(TrailVec.get(tv, 1) == 25, "after L1 rollback [1]")
  check(TrailVec.get(tv, 2) == 30, "after L1 rollback [2]")
  check(TrailVec.log_len(tv) == 0, "after L1 rollback log_len == 0")
  check(TrailVec.depth(tv) == 0, "after L1 rollback depth == 0")

  // Tricky edge case: outer checkpoint with NO mutations, then inner checkpoint
  // (inner.log_len == 0) commits, then outer checkpoint rolls back!
  let mo = TrailVec.checkpoint(&tv)
  let mi = TrailVec.checkpoint(&tv)
  TrailVec.set(&tv, 0, 555)
  TrailVec.commit(&tv, mi)
  check(TrailVec.get(tv, 0) == 555, "inner commit kept 555")
  TrailVec.rollback(&tv, mo)
  check(TrailVec.get(tv, 0) == 10, "outer rollback undid committed inner log_len==0!")
  check(TrailVec.log_len(tv) == 0, "log_len == 0 after outer rollback")

  // Sequential root commits must clear undo log to 0 every time (bounded memory!)
  for iter in 0..1000 {
    let mk = TrailVec.checkpoint(&tv)
    TrailVec.set(&tv, 0, (iter as u64) +% 1)
    TrailVec.set(&tv, 1, (iter as u64) +% 2)
    TrailVec.commit(&tv, mk)
    check(TrailVec.log_len(tv) == 0, "root commit cleared undo log")
  }
  check(TrailVec.get(tv, 0) == 1000, "final committed [0] == 1000")
  check(TrailVec.get(tv, 1) == 1001, "final committed [1] == 1001")

  // `as_slice().sum()`, `IndexedSeq` `.sum()`, `from_vec`, `into_vec`
  let s1: u64 = TrailVec.as_slice(tv).sum()
  let s2: u64 = tv.sum()
  check(s1 == 2031 and s2 == 2031, "slice and IndexedSeq sum parity")
  let raw: Vec<u64> = TrailVec.into_vec(tv)
  let tv2: TrailVec<u64> = TrailVec.from_vec(raw)
  check(TrailVec.len(tv2) == 3 and TrailVec.get(tv2, 2) == 30, "from_vec/into_vec roundtrip")
  ()
}

fn test_trail_map_nested_5() -> Unit ! {IO, Alloc} {
  // Edge case 1: immediate checkpoint on empty TrailMap.new()
  var m0: TrailMap<u64> = TrailMap.new()
  let e_mk = TrailMap.checkpoint(&m0)
  TrailMap.insert(&m0, 101, 9001)
  TrailMap.insert(&m0, 202, 9002)
  check(TrailMap.len(m0) == 2, "m0 len == 2")
  check(TrailMap.get(m0, 101) == Some(9001), "m0 get 101")
  TrailMap.rollback(&m0, e_mk)
  check(TrailMap.len(m0) == 0, "m0 rolled back to empty")
  check(TrailMap.get(m0, 101) == None, "m0 101 gone")
  check(TrailMap.get(m0, 202) == None, "m0 202 gone")

  // Automatic growth before checkpoint (0 -> 16 -> 32 -> 64 -> 128 -> 256)
  var m: TrailMap<u64> = TrailMap.new()
  for i in 0..100 {
    TrailMap.insert(&m, i as u64, (i as u64) *% 10)
  }
  check(TrailMap.len(m) == 100, "100 base keys")
  check(TrailMap.log_len(m) == 0, "no undo log before checkpoint")

  // Nested 5-deep checkpoints mixing fresh inserts, overwrites, commits, rollbacks
  let m1 = TrailMap.checkpoint(&m)
  TrailMap.insert(&m, 5, 555)
  TrailMap.insert(&m, 1001, 11)

  let m2 = TrailMap.checkpoint(&m)
  TrailMap.insert(&m, 5, 5555)
  TrailMap.insert(&m, 1002, 22)

  let m3 = TrailMap.checkpoint(&m)
  TrailMap.insert(&m, 10, 1010)
  TrailMap.insert(&m, 1003, 33)

  let m4 = TrailMap.checkpoint(&m)
  TrailMap.insert(&m, 1001, 1111)
  TrailMap.insert(&m, 1004, 44)

  let m5 = TrailMap.checkpoint(&m)
  TrailMap.insert(&m, 1004, 4444)
  TrailMap.insert(&m, 1005, 55)
  check(TrailMap.len(m) == 105, "L5 map len == 105")
  check(TrailMap.get(m, 1004) == Some(4444), "L5 1004")
  check(TrailMap.get(m, 1005) == Some(55), "L5 1005")

  // Rollback L5
  TrailMap.rollback(&m, m5)
  check(TrailMap.len(m) == 104, "after L5 rollback len == 104")
  check(TrailMap.get(m, 1004) == Some(44), "after L5 rollback 1004 == 44")
  check(TrailMap.get(m, 1005) == None, "after L5 rollback 1005 gone")

  // Commit L4
  TrailMap.commit(&m, m4)
  check(TrailMap.get(m, 1001) == Some(1111), "after L4 commit 1001 == 1111")
  check(TrailMap.get(m, 1004) == Some(44), "after L4 commit 1004 == 44")

  // Rollback L3 (undoes both L4 commit and L3 inserts)
  TrailMap.rollback(&m, m3)
  check(TrailMap.len(m) == 102, "after L3 rollback len == 102")
  check(TrailMap.get(m, 10) == Some(100), "after L3 rollback 10 == 100")
  check(TrailMap.get(m, 1001) == Some(11), "after L3 rollback 1001 == 11")
  check(TrailMap.get(m, 1003) == None, "after L3 rollback 1003 gone")
  check(TrailMap.get(m, 1004) == None, "after L3 rollback 1004 gone")

  // Rollback L2
  TrailMap.rollback(&m, m2)
  check(TrailMap.len(m) == 101, "after L2 rollback len == 101")
  check(TrailMap.get(m, 5) == Some(555), "after L2 rollback 5 == 555")
  check(TrailMap.get(m, 1002) == None, "after L2 rollback 1002 gone")

  // Rollback L1
  TrailMap.rollback(&m, m1)
  check(TrailMap.len(m) == 100, "after L1 rollback len == 100")
  check(TrailMap.get(m, 5) == Some(50), "after L1 rollback 5 == 50")
  check(TrailMap.get(m, 1001) == None, "after L1 rollback 1001 gone")
  check(TrailMap.log_len(m) == 0, "after L1 rollback log_len == 0")

  // Verify every original key 0..100 is 100% intact
  for i in 0..100 {
    check(TrailMap.get(m, i as u64) == Some((i as u64) *% 10), "base key intact")
  }

  // Root commit clears undo log across 500 sequential transactions
  for t in 0..500 {
    let mk = TrailMap.checkpoint(&m)
    TrailMap.insert(&m, 0, (t as u64) +% 7)
    TrailMap.commit(&m, mk)
    check(TrailMap.log_len(m) == 0, "map root commit cleared log")
  }
  check(TrailMap.get(m, 0) == Some(506), "final committed map[0] == 506")
  ()
}

fn test_trail_map_resize_inside_checkpoint_and_seq() -> Unit ! {IO, Alloc} {
  // Unlimited undo-translating rehash inside nested checkpoints:
  // 0 -> 16 -> 32 -> 64 -> 128 -> 256 across 3 nested TrailMarks + overwrites!
  var m: TrailMap<u64> = TrailMap.new()
  // Base 5 keys before any checkpoint (cap = 16)
  for i in 0..5 {
    TrailMap.insert(&m, i as u64, (i as u64) *% 10 +% 1)
  }
  check(TrailMap.len(m) == 5 and TrailMap.capacity(m) == 16, "5 base keys in cap 16")

  // L1 checkpoint: insert 30 fresh keys + overwrite base keys 0..5 (triggers 16 -> 32 -> 64)
  let m1 = TrailMap.checkpoint(&m)
  check(TrailMark.depth(m1) == 0 and TrailMap.depth(m) == 1, "m1 depth == 0")
  for i in 5..35 {
    TrailMap.insert(&m, i as u64, (i as u64) *% 10 +% 1)
  }
  for i in 0..5 {
    TrailMap.insert(&m, i as u64, 5000 +% (i as u64))
  }
  check(TrailMap.len(m) == 35 and TrailMap.capacity(m) >= 64, "L1 grew inside checkpoint to >= 64")

  // L2 checkpoint: insert 70 more keys (35..105 -> triggers 64 -> 128 -> 256!) + overwrite keys 0..10
  let m2 = TrailMap.checkpoint(&m)
  check(TrailMark.depth(m2) == 1 and TrailMap.depth(m) == 2, "m2 depth == 1")
  for i in 35..105 {
    TrailMap.insert(&m, i as u64, (i as u64) *% 10 +% 1)
  }
  for i in 0..10 {
    TrailMap.insert(&m, i as u64, 9000 +% (i as u64))
  }
  check(TrailMap.len(m) == 105 and TrailMap.capacity(m) >= 256, "L2 grew inside checkpoint to >= 256")
  // Verify every single key 0..105 reads back accurately!
  for i in 0..10 {
    check(TrailMap.get(m, i as u64) == Some(9000 +% (i as u64)), "L2 overwritten key exact")
  }
  for i in 10..105 {
    check(TrailMap.get(m, i as u64) == Some((i as u64) *% 10 +% 1), "L2 fresh key exact")
  }

  // Test `Seq<TrailMap<u64>, (u64, u64)>` fold/map/sum/count pipelines
  check(m.map(kv => kv.0).count() == 105, "TrailMap Seq.map().count() == 105")
  var expected_sum: u64 = 0
  for i in 0..10 { expected_sum = expected_sum +% (9000 +% (i as u64)) }
  for i in 10..105 { expected_sum = expected_sum +% ((i as u64) *% 10 +% 1) }
  let seq_sum: u64 = m.map(kv => kv.1).sum()
  check(seq_sum == expected_sum, "TrailMap Seq.map/sum exact match")

  // Rollback L2 (across 2 resizes!) -> exact 35 keys, 0..5 == 5000+i, 5..35 == 10*i+1, 35..105 == None
  TrailMap.rollback(&m, m2)
  check(TrailMap.len(m) == 35 and TrailMap.depth(m) == 1, "after L2 rollback len == 35")
  for i in 0..5 {
    check(TrailMap.get(m, i as u64) == Some(5000 +% (i as u64)), "after L2 rollback 0..5 == 5000+i")
  }
  for i in 5..35 {
    check(TrailMap.get(m, i as u64) == Some((i as u64) *% 10 +% 1), "after L2 rollback 5..35 intact")
  }
  for i in 35..105 {
    check(TrailMap.get(m, i as u64) == None, "after L2 rollback 35..105 gone")
  }

  // Rollback L1 (across 4 resizes total!) -> exact 5 base keys, 5..105 == None, log_len == 0
  TrailMap.rollback(&m, m1)
  check(TrailMap.len(m) == 5 and TrailMap.depth(m) == 0 and TrailMap.log_len(m) == 0, "after L1 rollback clean")
  for i in 0..5 {
    check(TrailMap.get(m, i as u64) == Some((i as u64) *% 10 +% 1), "after L1 rollback base key restored")
  }
  for i in 5..105 {
    check(TrailMap.get(m, i as u64) == None, "after L1 rollback 5..105 gone")
  }

  // Test `new_with_id` + `TrailMark.depth` / `TrailMark.trail_id` readers
  var tv_id: TrailVec<u64> = TrailVec.new_with_id(42)
  check(TrailVec.trail_id(tv_id) == 42, "TrailVec.new_with_id == 42")
  TrailVec.push(&tv_id, 5)
  let mv1 = TrailVec.checkpoint(&tv_id)
  let mv2 = TrailVec.checkpoint(&tv_id)
  check(TrailMark.depth(mv1) == 0 and TrailMark.depth(mv2) == 1, "TrailVec nested mark depths")
  check(TrailMark.trail_id(mv1) == 42 and TrailMark.trail_id(mv2) == 42, "TrailVec mark trail_ids")
  TrailVec.rollback(&tv_id, mv2)
  TrailVec.commit(&tv_id, mv1)

  var tm_id: TrailMap<u64> = TrailMap.new_with_id(77)
  check(TrailMap.trail_id(tm_id) == 77, "TrailMap.new_with_id == 77")
  let mm1 = TrailMap.checkpoint(&tm_id)
  check(TrailMark.depth(mm1) == 0 and TrailMark.trail_id(mm1) == 77, "TrailMap mark depth/trail_id")
  TrailMap.commit(&tm_id, mm1)
  ()
}

// Real N-Queens backtracking solver using `TrailVec<u64>` + `linear TrailMark`
fn nqueens_solve(mut cols: TrailVec<u64>, mut diag1: TrailVec<u64>, mut diag2: TrailVec<u64>, row: usize, n: usize) -> u64 ! Alloc
  decreases n - row
{
  if row >= n {
    return 1
  }
  var total: u64 = 0
  for c in 0..n {
    let d1 = row + c
    let d2 = row + n - 1 - c
    if TrailVec.get(cols, c) == 0 and TrailVec.get(diag1, d1) == 0 and TrailVec.get(diag2, d2) == 0 {
      let mc = TrailVec.checkpoint(&cols)
      let md1 = TrailVec.checkpoint(&diag1)
      let md2 = TrailVec.checkpoint(&diag2)
      TrailVec.set(&cols, c, 1)
      TrailVec.set(&diag1, d1, 1)
      TrailVec.set(&diag2, d2, 1)
      total = total +% nqueens_solve(&cols, &diag1, &diag2, row + 1, n)
      TrailVec.rollback(&cols, mc)
      TrailVec.rollback(&diag1, md1)
      TrailVec.rollback(&diag2, md2)
    }
  }
  total
}

fn test_nqueens() -> Unit ! {IO, Alloc} {
  let n: usize = 12
  var cols: TrailVec<u64> = TrailVec.from_vec(Vec.filled(n, 0 as u64))
  var diag1: TrailVec<u64> = TrailVec.from_vec(Vec.filled(2 * n, 0 as u64))
  var diag2: TrailVec<u64> = TrailVec.from_vec(Vec.filled(2 * n, 0 as u64))
  let sols = nqueens_solve(&cols, &diag1, &diag2, 0, n)
  check(sols == 14200, "12-Queens exact solution count == 14200")
  check(TrailVec.log_len(cols) == 0 and TrailVec.depth(cols) == 0, "nqueens clean state")
  print_kv("NQUEENS_12", sols)
  ()
}

fn bench_trail_vec_vs_clone() -> Unit ! {IO, Alloc} {
  let n: usize = 4096
  let branches: usize = 100000

  var base_vec: Vec<u64> = Vec.with_capacity(n)
  for i in 0..n {
    base_vec.push((i as u64) *% 3 +% 1)
  }

  // 1. TrailVec: 100,000 branch checkpoints x (4 sets + 1 push + rollback) over 4,096 entries
  var tv: TrailVec<u64> = TrailVec.with_capacity(n + 8, 16)
  for i in 0..n {
    TrailVec.push(&tv, base_vec[i])
  }
  let t0 = clock_ns()
  var acc_tv: u64 = 0
  for b in 0..branches {
    let mk = TrailVec.checkpoint(&tv)
    let i0 = (b *% 17) & 4095
    let i1 = (b *% 31 +% 7) & 4095
    let i2 = (b *% 53 +% 13) & 4095
    let i3 = (b *% 97 +% 29) & 4095
    TrailVec.set(&tv, i0, (b as u64) +% 10)
    TrailVec.set(&tv, i1, (b as u64) +% 20)
    TrailVec.set(&tv, i2, (b as u64) +% 30)
    TrailVec.set(&tv, i3, (b as u64) +% 40)
    TrailVec.push(&tv, b as u64)
    acc_tv = acc_tv +% TrailVec.get(tv, i0) +% TrailVec.get(tv, n)
    TrailVec.rollback(&tv, mk)
  }
  let t1 = clock_ns()
  let dt_tv = t1 -% t0

  // 2. Baseline Vec.clone: 100,000 clones of 4,096-entry Vec
  let t2 = clock_ns()
  var acc_cl: u64 = 0
  for b in 0..branches {
    var snap: Vec<u64> = base_vec.clone
    let i0 = (b *% 17) & 4095
    let i1 = (b *% 31 +% 7) & 4095
    let i2 = (b *% 53 +% 13) & 4095
    let i3 = (b *% 97 +% 29) & 4095
    snap[i0] = (b as u64) +% 10
    snap[i1] = (b as u64) +% 20
    snap[i2] = (b as u64) +% 30
    snap[i3] = (b as u64) +% 40
    snap.push(b as u64)
    acc_cl = acc_cl +% snap[i0] +% snap[n]
  }
  let t3 = clock_ns()
  let dt_cl = t3 -% t2

  check(acc_tv == acc_cl, "TrailVec vs Vec.clone checksum parity")
  check(TrailVec.as_slice(tv).sum() == base_vec[..].sum(), "TrailVec restored exactly after 100k branches")

  // 3. SIMD read speed parity: TrailVec.as_slice().sum() vs raw Vec[..].sum()
  let reads: usize = 100000
  let s0 = clock_ns()
  var sum_tv: u64 = 0
  for _ in 0..reads {
    sum_tv = sum_tv +% TrailVec.as_slice(tv).sum()
  }
  let s1 = clock_ns()
  let dt_sum_tv = s1 -% s0

  let s2 = clock_ns()
  var sum_raw: u64 = 0
  for _ in 0..reads {
    sum_raw = sum_raw +% base_vec[..].sum()
  }
  let s3 = clock_ns()
  let dt_sum_raw = s3 -% s2
  check(sum_tv == sum_raw, "SIMD read sum parity")

  print_kv("BENCH_VEC_TRAIL_NS", dt_tv)
  print_kv("BENCH_VEC_CLONE_NS", dt_cl)
  print_kv("BENCH_SIMD_TRAIL_NS", dt_sum_tv)
  print_kv("BENCH_SIMD_RAW_NS", dt_sum_raw)
  ()
}

fn bench_trail_map_vs_clone() -> Unit ! {IO, Alloc} {
  let n: usize = 4096
  let branches: usize = 100000

  var tm: TrailMap<u64> = TrailMap.with_capacity(n + 64)
  for i in 0..n {
    TrailMap.insert(&tm, i as u64, (i as u64) *% 7 +% 3)
  }

  // 1. TrailMap: 100,000 scoped symbol-table branch checkpoints over 4,096 entries
  let t0 = clock_ns()
  var acc_tm: u64 = 0
  for b in 0..branches {
    let mk = TrailMap.checkpoint(&tm)
    let k0: u64 = ((b *% 17) & 4095) as u64
    let k1: u64 = ((b *% 31 +% 5) & 4095) as u64
    let k2: u64 = 1000000 +% (b as u64)
    let k3: u64 = 2000000 +% (b as u64)
    TrailMap.insert(&tm, k0, (b as u64) +% 100)
    TrailMap.insert(&tm, k1, (b as u64) +% 200)
    TrailMap.insert(&tm, k2, (b as u64) +% 300)
    TrailMap.insert(&tm, k3, (b as u64) +% 400)
    match TrailMap.get(tm, k0) {
      Some(v) => { acc_tm = acc_tm +% v }
      None => ()
    }
    match TrailMap.get(tm, k2) {
      Some(v) => { acc_tm = acc_tm +% v }
      None => ()
    }
    TrailMap.rollback(&tm, mk)
  }
  let t1 = clock_ns()
  let dt_tm = t1 -% t0

  // 2. Baseline: clone the 3 flat backing arrays (keys + vals + states) on every branch
  let cap = TrailMap.capacity(tm)
  var base_keys: Vec<u64> = Vec.with_capacity(cap)
  var base_vals: Vec<u64?> = Vec.with_capacity(cap)
  var base_states: Vec<u8> = Vec.with_capacity(cap)
  for i in 0..cap {
    base_keys.push(tm.keys[i])
    base_vals.push(tm.vals[i])
    base_states.push(tm.states[i])
  }

  let t2 = clock_ns()
  var acc_cl: u64 = 0
  for b in 0..branches {
    var ck = base_keys.clone
    var cv = base_vals.clone
    var cs = base_states.clone
    var cloned: TrailMap<u64> = {
      keys: ck,
      vals: cv,
      states: cs,
      count: n,
      undo_slot: Vec.new(),
      undo_state: Vec.new(),
      undo_key: Vec.new(),
      undo_val: Vec.new(),
      trail_id: 0,
      depth: 0
    }
    let k0: u64 = ((b *% 17) & 4095) as u64
    let k1: u64 = ((b *% 31 +% 5) & 4095) as u64
    let k2: u64 = 1000000 +% (b as u64)
    let k3: u64 = 2000000 +% (b as u64)
    TrailMap.insert(&cloned, k0, (b as u64) +% 100)
    TrailMap.insert(&cloned, k1, (b as u64) +% 200)
    TrailMap.insert(&cloned, k2, (b as u64) +% 300)
    TrailMap.insert(&cloned, k3, (b as u64) +% 400)
    match TrailMap.get(cloned, k0) {
      Some(v) => { acc_cl = acc_cl +% v }
      None => ()
    }
    match TrailMap.get(cloned, k2) {
      Some(v) => { acc_cl = acc_cl +% v }
      None => ()
    }
  }
  let t3 = clock_ns()
  let dt_cl = t3 -% t2

  check(acc_tm == acc_cl, "TrailMap vs clone checksum parity")
  check(TrailMap.len(tm) == n, "TrailMap len restored after 100k branches")
  check(TrailMap.get(tm, 1000000) == None, "TrailMap fresh keys rolled back")
  check(TrailMap.get(tm, 42) == Some(42 *% 7 +% 3), "TrailMap base key intact")

  print_kv("BENCH_MAP_TRAIL_NS", dt_tm)
  print_kv("BENCH_MAP_CLONE_NS", dt_cl)
  ()
}

fn main() -> Unit ! {IO, Alloc} {
  test_trail_vec_nested_5()
  test_trail_map_nested_5()
  test_trail_map_resize_inside_checkpoint_and_seq()
  test_nqueens()
  bench_trail_vec_vs_clone()
  bench_trail_map_vs_clone()
  print_str("ALL_TESTS_OK")
  print_nl()
  ()
}
"""


def gate_e2e_and_bench() -> bool:
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, "test_std_trail.gl")
        bin_path = os.path.join(td, "test_std_trail")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(E2E_AND_BENCH_SRC)
        r_build = run([GODEL, "build", "--no-cache", "-o", bin_path, src_path])
        if r_build.returncode != 0:
            print("[FAIL] native build of e2e/bench failed:")
            print(r_build.stdout + r_build.stderr)
            return False
        r_run = run([bin_path])
        if r_run.returncode != 0 or "ALL_TESTS_OK" not in r_run.stdout:
            print("[FAIL] e2e/bench execution failed:")
            print(r_run.stdout + r_run.stderr)
            return False

        kv = {}
        for line in r_run.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = int(v.strip())

        vec_trail = kv["BENCH_VEC_TRAIL_NS"]
        vec_clone = kv["BENCH_VEC_CLONE_NS"]
        simd_trail = kv["BENCH_SIMD_TRAIL_NS"]
        simd_raw = kv["BENCH_SIMD_RAW_NS"]
        map_trail = kv["BENCH_MAP_TRAIL_NS"]
        map_clone = kv["BENCH_MAP_CLONE_NS"]

        vec_speedup = vec_clone / max(vec_trail, 1)
        map_speedup = map_clone / max(map_trail, 1)
        simd_ratio = simd_trail / max(simd_raw, 1)

        print(f"[8/8] Native e2e + N-Queens (12Q={kv['NQUEENS_12']}) + Benchmarks:")
        print(f"      TrailVec 100k branches (4,096 elems): {vec_trail / 1e6:.2f} ms vs Vec.clone {vec_clone / 1e6:.2f} ms  -> {vec_speedup:.1f}x speedup")
        print(f"      TrailMap 100k branches (4,096 elems): {map_trail / 1e6:.2f} ms vs table clone {map_clone / 1e6:.2f} ms -> {map_speedup:.1f}x speedup")
        print(f"      as_slice().sum() SIMD read parity   : {simd_trail / 1e6:.2f} ms vs raw Vec {simd_raw / 1e6:.2f} ms       -> {simd_ratio:.2f}x")

        ok = True
        if vec_speedup < 50.0:
            print(f"  [FAIL] TrailVec speedup {vec_speedup:.1f}x < 50x target!")
            ok = False
        if map_speedup < 50.0:
            print(f"  [FAIL] TrailMap speedup {map_speedup:.1f}x < 50x target!")
            ok = False
        if simd_ratio > 1.25:
            print(f"  [FAIL] as_slice().sum() ratio {simd_ratio:.2f}x > 1.25x!")
            ok = False
        return ok


def main() -> int:
    ok = True
    ok = gate_static() and ok
    ok = gate_negative_linear() and ok
    ok = gate_verified_caller() and ok
    ok = gate_runtime_contract_traps() and ok
    ok = gate_e2e_and_bench() and ok
    print("\nSUMMARY:", "ALL GATES PASSED" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
