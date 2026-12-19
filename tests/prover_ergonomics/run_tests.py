#!/usr/bin/env python3
"""Developer-ergonomics & soundness regression suite for Task Q1:
  1. `prover_cex` exact sequence evaluation (`>= 16`, `42`, `1000`) — true postconditions
     NEVER falsely refute, and genuine bugs at index `42` and `1000` ARE caught (`[REFUTED]`).
  2. `prover_cex` poison-bit soundness — obligations hitting uninterpreted/opaque `spec`
     functions or unsampled quantifiers NEVER falsely report `[REFUTED]`.
  3. `deriving(Eq, Clone)` & `deriving(Traverse)` on structs, nested structs, enums,
     recursive ADTs, generic types, `Vec<T>`, `Option<T>`, `List<T>`, and tuples prove
     100% `PROVED+GKERNEL` (`< 500 ms`/VC) with zero manual `impl Clone` boilerplate and
     execute accurately at runtime.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_godel(args: list[str], cwd: Path = ROOT, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [GODEL, *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def write_and_prove(td: Path, name: str, src: str, extra_args: list[str] | None = None) -> tuple[int, str, str]:
    p = td / name
    p.write_text(src)
    args = ["prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000"]
    if extra_args:
        args.extend(extra_args)
    args.append(str(p))
    res = run_godel(args)
    return res.returncode, strip_ansi(res.stdout), strip_ansi(res.stderr)


def test_cex_true_high_indices(td: Path) -> None:
    src = """\
module cex_true_high_indices
import std.slice

fn set_idx_ge_16(mut xs: Slice<u32>, i: usize, v: u32)
  requires ok_i: i < xs.len
  requires big: i >= 16
  ensures same_val: xs[i] == v
{
  xs[i] = v
}

fn set_idx_42(mut xs: Slice<u32>, v: u32)
  requires big: xs.len > 42
  ensures same_val: xs[42] == v
{
  xs[42] = v
}

fn set_idx_1000_sparse(mut xs: Slice<u32>, v: u32)
  requires big: xs.len > 1000
  ensures same_val: xs[1000] == v
{
  xs[1000] = v
}

fn set_two_high_indices(mut xs: Slice<u32>, v1: u32, v2: u32)
  requires big: xs.len > 100
  ensures first_kept: xs[42] == v1
  ensures second_kept: xs[100] == v2
{
  xs[42] = v1
  xs[100] = v2
}
"""
    rc, out, err = write_and_prove(td, "cex_true_high_indices.gl", src)
    check(rc == 0, f"true high-index slice updates must PROVE (rc={rc}):\n{out}\n{err}")
    check("refuted" not in err, f"must never falsely refute:\n{err}")
    check("[ok]" in out and "verified" in out, f"expected [ok] verified:\n{out}")
    print("  [PASS] true slice updates at indices >= 16, 42, and 1000 (sparse) PROVED+GKERNEL")


def test_cex_real_bugs_at_42_and_1000(td: Path) -> None:
    src = """\
module cex_real_bugs
import std.slice

fn bug_idx_42(mut xs: Slice<u32>, v: u32)
  requires big: xs.len > 42
  requires no_ovf: v < 100
  ensures wrong: xs[42] == v + 1
{
  xs[42] = v
}

fn bug_idx_1000_sparse(mut xs: Slice<u32>, v: u32)
  requires big: xs.len > 1000
  requires no_ovf: v < 100
  ensures wrong: xs[1000] == v + 1
{
  xs[1000] = v
}

fn bug_wrong_index_read(mut xs: Slice<u32>, v1: u32, v2: u32)
  requires big: xs.len > 50
  ensures wrong: xs[42] == v2
{
  xs[42] = v1
  xs[43] = v2
}
"""
    rc, out, err = write_and_prove(td, "cex_real_bugs.gl", src)
    check(rc != 0, f"planted bugs at index 42 / 1000 must fail:\n{out}\n{err}")
    check("refuted in `bug_idx_42`" in err, f"bug_idx_42 must be refuted:\n{err}")
    check("refuted in `bug_idx_1000_sparse`" in err, f"bug_idx_1000_sparse must be refuted:\n{err}")
    check("refuted in `bug_wrong_index_read`" in err, f"bug_wrong_index_read must be refuted:\n{err}")
    check("counterexample:" in err, f"expected counterexample diagnostic:\n{err}")
    print("  [PASS] real bugs at indices 42 and 1000 (dense & sparse) caught with [REFUTED]")


def test_cex_poison_soundness_no_false_refutation(td: Path) -> None:
    src = """\
module cex_poison_soundness

spec fn double_it(x: i64) -> i64 = x + x

// True postcondition over an opaque spec fn now proves automatically via Lazy Reveal-Houdini:
fn auto_revealed_spec(x: i64) -> i64
  requires lo: x >= 0
  requires hi: x <= 100
  ensures ok: result == double_it(x)
{
  x + x
}

spec fn deep_opaque(n: Nat, x: i64) -> i64
  decreases n
{
  if n == 0 { x } else { deep_opaque(n - 1, x) }
}

// True postcondition that stays unproved beyond bounded reveal fuel (no induction on runtime fn):
// MUST report [OPEN] (refuted=0), NEVER a bogus [REFUTED]!
fn unrevealed_spec(n: usize, x: i64) -> i64
  requires lo: x >= 0
  requires hi: x <= 100
  ensures ok: result == deep_opaque(n as Nat, x)
{
  x
}
"""
    rc, out, err = write_and_prove(td, "cex_poison_soundness.gl", src)
    check(rc != 0, f"unrevealed deep spec should remain open:\n{out}\n{err}")
    check("refuted" not in err, f"opaque spec fn must NEVER trigger false refutation:\n{err}")
    check("open obligation" in err and "unrevealed_spec" in err, f"expected open obligation for unrevealed_spec:\n{err}")
    check("auto_revealed_spec" not in err, f"auto_revealed_spec should prove via Lazy Reveal-Houdini:\n{err}")
    print("  [PASS] opaque spec fn poisons concrete evaluator -> [OPEN], 0 false [REFUTED] (+ auto_revealed_spec PROVED)")


def test_deriving_clone_and_traverse_prove_and_run(td: Path) -> None:
    src = """\
module derive_ergonomics
import std.slice
import std.vec
import std.classes

struct Inner: Data {
  id: u32
  tag: Vec<u8>
  flag: bool
  weight: f64
} deriving(Eq, Clone)

struct Outer: Data {
  items: Vec<Inner>
  primary: Inner?
  note: Vec<u8>?
  pair: (u32, Vec<u8>)
  chain: List<Inner>
} deriving(Eq, Clone)

enum Tree: Data {
  Leaf(v: u32, info: Inner)
  Branch(children: Vec<Tree>, opt_child: Tree?, label: Vec<u8>)
} deriving(Clone, Traverse)

struct Boxed<a: Data>: Data {
  val: a
  xs: Vec<a>
  opt: a?
} deriving(Clone)

enum MaybePair<a: Data>: Data {
  MpEmpty
  MpOne(x: a)
  MpTwo(x: a, ys: Vec<a>)
} deriving(Clone)

fn bump_leaves(own t: Tree) -> Tree ! Alloc {
  match t {
    Leaf(v, info) => Leaf(v +% 1, info)
    other => Tree.map_children(other, c => bump_leaves(c))
  }
}

fn sum_leaves(t: Tree) -> u32 {
  match t {
    Leaf(v, _) => v
    other => Tree.fold_children(other, 0, (acc, c) => acc +% sum_leaves(c))
  }
}

fn main() -> i32 ! Alloc {
  let i1: Inner = { id: 10, tag: Vec.from_slice(b"alpha"), flag: true, weight: 2.5 }
  let i2: Inner = { id: 20, tag: Vec.from_slice(b"beta"), flag: false, weight: 3.5 }
  let o: Outer = {
    items: Vec.new().push(i1.clone).push(i2.clone),
    primary: Some(i1.clone),
    note: Some(Vec.from_slice(b"hello")),
    pair: (42, Vec.from_slice(b"world")),
    chain: Cons(i1.clone, Cons(i2.clone, Nil)),
  }
  let o2 = o.clone
  if o2.items.len != 2 or o2.pair.0 != 42 {
    return 1
  }
  let t: Tree = Branch(
    Vec.new().push(Leaf(1, i1.clone)).push(Leaf(2, i2.clone)),
    Some(Leaf(3, i1.clone)),
    Vec.from_slice(b"root"),
  )
  let t2 = t.clone
  let t3 = bump_leaves(t2)
  let total = sum_leaves(t3)
  let bx: Boxed<u32> = { val: 7, xs: Vec.new().push(8), opt: Some(9) }
  let bx2 = bx.clone
  let mp: MaybePair<u32> = MpTwo(5, Vec.new().push(6))
  let mp2 = mp.clone
  let mp_ok = match mp2 {
    MpTwo(x, ys) => x == 5 and ys.len == 1
    _ => false
  }
  if total == 9 and bx2.val == 7 and mp_ok { 0 } else { 2 }
}
"""
    rc, out, err = write_and_prove(td, "derive_ergonomics.gl", src, extra_args=["-v"])
    check(rc == 0, f"deriving(Eq, Clone, Traverse) must PROVE 100%:\n{out}\n{err}")
    for fn_name in [
        "Inner.clone",
        "Outer.clone",
        "Tree.clone",
        "Tree.map_vec'",
        "Tree.fold_vec'",
        "Boxed.clone",
        "MaybePair.clone",
    ]:
        check(fn_name in out, f"missing {fn_name} in verbose prove output:\n{out}")

    # Also compile & execute to verify runtime behavior
    src_path = td / "derive_ergonomics.gl"
    bin_path = td / "derive_ergonomics"
    build_res = run_godel(["build", "--no-cache", str(src_path), "-o", str(bin_path)])
    check(build_res.returncode == 0, f"build failed:\n{build_res.stdout}\n{build_res.stderr}")
    run_res = subprocess.run([str(bin_path)], capture_output=True, text=True, timeout=30)
    check(run_res.returncode == 0, f"runtime exit code {run_res.returncode}:\n{run_res.stdout}\n{run_res.stderr}")
    print("  [PASS] deriving(Eq, Clone, Traverse) structs/enums/generics PROVED+GKERNEL & runtime OK")


def main() -> int:
    print(f"=== Prover Ergonomics Regression Suite (GODEL={GODEL}) ===")
    with tempfile.TemporaryDirectory(prefix="godel-prover-ergo-") as tmp:
        td = Path(tmp)
        test_cex_true_high_indices(td)
        test_cex_real_bugs_at_42_and_1000(td)
        test_cex_poison_soundness_no_false_refutation(td)
        test_deriving_clone_and_traverse_prove_and_run(td)
    print("=== ALL PROVER ERGONOMICS TESTS PASSED (4/4) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
