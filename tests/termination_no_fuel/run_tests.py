#!/usr/bin/env python3
"""E2E soundness + completeness suite for zero-fuel structural termination."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def run_cmd(
    args: list[str], cwd: Path, env: dict[str, str] | None = None
) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(
        args,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
    )
    return p.returncode, p.stdout, p.stderr, (time.monotonic() - t0) * 1000.0


POSITIVE_RUNTIME_CASES: list[tuple[str, str]] = [
    (
        "pos_for_elem_and_fields",
        """module pos_for_elem_and_fields
import std.vec.*

enum Tree {
  Leaf(v: u64)
  Node(children: Vec<Tree>)
}

struct DirNode {
  val: u64
  kids: Vec<DirNode>
}

fn sum_tree_for(t: Tree) -> u64 {
  match t {
    Leaf(v) => v
    Node(children) => {
      var acc: u64 = 0
      for c in children {
        acc = acc +% sum_tree_for(c)
      }
      acc
    }
  }
}

fn sum_dir_field_for(d: DirNode) -> u64 {
  var acc: u64 = d.val
  for k in d.kids {
    acc = acc +% sum_dir_field_for(k)
  }
  acc
}

pub fn main() -> i32 ! Alloc {
  var kids: Vec<Tree> = Vec.new()
  kids.push(Leaf(10))
  var sub: Vec<Tree> = Vec.new()
  sub.push(Leaf(20))
  sub.push(Leaf(12))
  kids.push(Node(sub))
  let t = Node(kids)
  if sum_tree_for(t) != 42 {
    return 1
  }
  var dk: Vec<DirNode> = Vec.new()
  dk.push(DirNode { val: 7, kids: Vec.new() })
  dk.push(DirNode { val: 8, kids: Vec.new() })
  let d = DirNode { val: 5, kids: dk }
  if sum_dir_field_for(d) != 20 {
    return 2
  }
  0
}
""",
    ),
    (
        "pos_subslice_and_seq_combinators",
        """module pos_subslice_and_seq_combinators
import std.seq
import std.slice.*
import std.vec.*

enum Tree {
  Leaf(v: u64)
  Node(children: Vec<Tree>)
}

fn sum_slice_tail(xs: Slice<u64>) -> u64 {
  if xs.len == 0 {
    0
  } else {
    xs[0] +% sum_slice_tail(xs[1..])
  }
}

fn all_pos(t: Tree) -> bool {
  match t {
    Leaf(v) => v > 0
    Node(children) => children.all(c => all_pos(c))
  }
}

fn any_eq(t: Tree, want: u64) -> bool {
  match t {
    Leaf(v) => v == want
    Node(children) => children[..].any(c => any_eq(c, want))
  }
}

fn sum_skip_first(t: Tree) -> u64 {
  match t {
    Leaf(v) => v
    Node(children) => {
      if children.len <= 1 {
        0
      } else {
        var acc: u64 = 0
        for c in children[1..] {
          acc = acc +% sum_skip_first(c)
        }
        acc
      }
    }
  }
}

fn sum_for_each(t: Tree) -> u64 {
  match t {
    Leaf(v) => v
    Node(children) => {
      var acc: u64 = 0
      children.for_each(c => {
        acc = acc +% sum_for_each(c)
      })
      acc
    }
  }
}

fn sum_fold(t: Tree) -> u64 {
  match t {
    Leaf(v) => v
    Node(children) => children.fold(0u64, (acc, c) => acc +% sum_fold(c))
  }
}

fn max_depth_map(t: Tree) -> u64 ! Alloc {
  match t {
    Leaf(_) => 1
    Node(children) => {
      let ds: Vec<u64> = children.map(c => max_depth_map(c)).to_vec()
      var best: u64 = 0
      for d in ds {
        if d > best {
          best = d
        }
      }
      best +% 1
    }
  }
}

fn sum_filtered_chain(t: Tree) -> u64 {
  match t {
    Leaf(v) => v
    Node(children) => {
      var acc: u64 = 0
      children[..].filter(c => not (c is Leaf(0))).for_each(c => {
        acc = acc +% sum_filtered_chain(c)
      })
      acc
    }
  }
}

pub fn main() -> i32 ! Alloc {
  let arr: [u64; 4] = [1, 2, 3, 4]
  if sum_slice_tail(arr[..]) != 10 {
    return 1
  }
  var c1: Vec<Tree> = Vec.new()
  c1.push(Leaf(5))
  c1.push(Leaf(7))
  var c0: Vec<Tree> = Vec.new()
  c0.push(Leaf(3))
  c0.push(Node(c1))
  let t = Node(c0)
  if not all_pos(t) {
    return 2
  }
  if not any_eq(t, 7) or any_eq(t, 99) {
    return 3
  }
  if sum_skip_first(t) != 7 {
    return 4
  }
  if sum_for_each(t) != 15 {
    return 5
  }
  if sum_fold(t) != 15 {
    return 6
  }
  if max_depth_map(t) != 3 {
    return 7
  }
  if sum_filtered_chain(t) != 15 {
    return 8
  }
  0
}
""",
    ),
    (
        "pos_option_struct_tuple_mutual",
        """module pos_option_struct_tuple_mutual
import std.seq
import std.slice.*
import std.vec.*

enum Chain {
  End(v: u64)
  Step(next: Chain?)
}

enum PairTree {
  PLeaf(v: u64)
  PBranch(pair: (PairTree, PairTree))
}

struct BinNode {
  v: u64
  left: BinNode?
  right: BinNode?
}

fn chain_val(c: Chain) -> u64 {
  match c {
    End(v) => v
    Step(opt) => {
      match opt.map(n => chain_val(n)) {
        Some(x) => x +% 1
        None => 0
      }
    }
  }
}

fn pair_sum(p: PairTree) -> u64 {
  match p {
    PLeaf(v) => v
    PBranch(ab) => {
      let (a, b) = ab
      pair_sum(a) +% pair_sum(b)
    }
  }
}

fn bin_sum(own n: BinNode) -> u64 {
  let { v, left, right } = n
  let lv = match left.map(l => bin_sum(l)) {
    Some(x) => x
    None => 0
  }
  let rv = match right.map(r => bin_sum(r)) {
    Some(x) => x
    None => 0
  }
  v +% lv +% rv
}

enum Forest {
  FLeaf(v: u64)
  FNode(kids: Vec<Forest>)
}

fn count_forest(f: Forest) -> u64 {
  match f {
    FLeaf(v) => v
    FNode(kids) => count_slice(kids[..])
  }
}

fn count_slice(xs: Slice<Forest>) -> u64 {
  var acc: u64 = 0
  for x in xs {
    acc = acc +% count_forest(x)
  }
  acc
}

pub fn main() -> i32 ! Alloc {
  let c = Step(Some(Step(Some(End(10)))))
  if chain_val(c) != 12 {
    return 1
  }
  let p = PBranch((PLeaf(4), PBranch((PLeaf(5), PLeaf(6)))))
  if pair_sum(p) != 15 {
    return 2
  }
  let b = BinNode {
    v: 1,
    left: Some(BinNode { v: 2, left: None, right: None }),
    right: Some(BinNode { v: 3, left: None, right: None }),
  }
  if bin_sum(b) != 6 {
    return 3
  }
  var fk: Vec<Forest> = Vec.new()
  fk.push(FLeaf(11))
  fk.push(FLeaf(19))
  if count_forest(FNode(fk)) != 30 {
    return 4
  }
  0
}
""",
    ),
    (
        "pos_deep_10000_chain",
        """module pos_deep_10000_chain
import std.seq
import std.vec.*

enum DeepNode {
  DLeaf
  DLink(kids: Vec<DeepNode>)
}

fn depth_for(n: DeepNode) -> u64 {
  match n {
    DLeaf => 0
    DLink(kids) => {
      var d: u64 = 0
      for k in kids {
        d = d +% depth_for(k)
      }
      d +% 1
    }
  }
}

fn depth_fold(n: DeepNode) -> u64 {
  match n {
    DLeaf => 0
    DLink(kids) => kids.fold(1u64, (acc, k) => acc +% depth_fold(k))
  }
}

pub fn main() -> i32 ! Alloc {
  var cur: DeepNode = DLeaf
  for _ in 0..10000 {
    var v: Vec<DeepNode> = Vec.with_capacity(1)
    v.push(cur)
    cur = DLink(v)
  }
  if depth_for(cur) != 10000 {
    return 1
  }
  if depth_fold(cur) != 10000 {
    return 2
  }
  0
}
""",
    ),
]

NEGATIVE_SOUNDNESS_CASES: list[tuple[str, str]] = [
    (
        "neg_direct_non_decreasing",
        """module neg_direct_non_decreasing
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

fn bad(t: Tree) -> u64 {
  bad(t)
}

pub fn main() -> i32 {
  let _ = bad(Leaf)
  0
}
""",
    ),
    (
        "neg_for_range_same_param",
        """module neg_for_range_same_param

fn bad(n: usize) -> usize {
  for i in 0..n {
    return bad(n)
  }
  0
}

pub fn main() -> i32 {
  let _ = bad(5)
  0
}
""",
    ),
    (
        "neg_for_range_elem_not_structural",
        """module neg_for_range_elem_not_structural

fn bad(n: usize) -> usize {
  for i in 0..n {
    return bad(i)
  }
  0
}

pub fn main() -> i32 {
  let _ = bad(5)
  0
}
""",
    ),
    (
        "neg_var_assign_clobber",
        """module neg_var_assign_clobber
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

fn bad(t: Tree) -> u64 {
  match t {
    Leaf => 0
    Node(xs) => {
      if xs.len == 0 {
        0
      } else {
        var x = xs[0]
        x = t
        bad(x)
      }
    }
  }
}

pub fn main() -> i32 {
  let _ = bad(Leaf)
  0
}
""",
    ),
    (
        "neg_closure_let_shadowing",
        """module neg_closure_let_shadowing
import std.seq
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

fn bad(t: Tree) -> bool {
  match t {
    Leaf => true
    Node(xs) => xs.all(x => {
      let x = t
      bad(x)
    })
  }
}

pub fn main() -> i32 {
  let _ = bad(Leaf)
  0
}
""",
    ),
    (
        "neg_closure_nested_lambda_shadowing",
        """module neg_closure_nested_lambda_shadowing
import std.seq
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

fn bad(t: Tree) -> bool {
  match t {
    Leaf => true
    Node(xs) => xs.all(x => {
      let f = (x: Tree) => bad(x)
      f(t)
    })
  }
}

pub fn main() -> i32 {
  let _ = bad(Leaf)
  0
}
""",
    ),
    (
        "neg_fold_acc_not_part",
        """module neg_fold_acc_not_part
import std.seq
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

fn bad(t: Tree) -> u64 {
  match t {
    Leaf => 0
    Node(xs) => xs.fold(t, (acc, _elem) => {
      let _ = bad(acc)
      acc
    }).is_leaf_val()
  }
}

impl Tree {
  fn is_leaf_val(self) -> u64 = 0
}

pub fn main() -> i32 {
  let _ = bad(Leaf)
  0
}
""",
    ),
    (
        "neg_subslice_zero_lo",
        """module neg_subslice_zero_lo
import std.slice.*

fn bad(xs: Slice<u64>) -> u64 {
  if xs.len == 0 {
    0
  } else {
    bad(xs[0..])
  }
}

pub fn main() -> i32 {
  let a: [u64; 1] = [1]
  let _ = bad(a[..])
  0
}
""",
    ),
    (
        "neg_subslice_full",
        """module neg_subslice_full
import std.slice.*

fn bad(xs: Slice<u64>) -> u64 {
  if xs.len == 0 {
    0
  } else {
    bad(xs[..])
  }
}

pub fn main() -> i32 {
  let a: [u64; 1] = [1]
  let _ = bad(a[..])
  0
}
""",
    ),
    (
        "neg_non_container_custom_map",
        """module neg_non_container_custom_map
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

impl Tree {
  pub inline fn map(self, f: Tree -> u64) -> u64 = f(self)
}

fn bad(t: Tree) -> u64 {
  t.map(x => bad(x))
}

pub fn main() -> i32 {
  let _ = bad(Leaf)
  0
}
""",
    ),
    (
        "neg_map_transform_then_all",
        """module neg_map_transform_then_all
import std.seq
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

fn bad(t: Tree) -> bool {
  match t {
    Leaf => true
    Node(xs) => xs[..].map(_ => t).all(y => bad(y))
  }
}

pub fn main() -> i32 {
  let _ = bad(Leaf)
  0
}
""",
    ),
    (
        "neg_mutual_non_decreasing_cycle",
        """module neg_mutual_non_decreasing_cycle
import std.vec.*

enum Tree {
  Leaf
  Node(xs: Vec<Tree>)
}

fn ping(t: Tree) -> u64 = pong(t)
fn pong(t: Tree) -> u64 = ping(t)

pub fn main() -> i32 {
  let _ = ping(Leaf)
  0
}
""",
    ),
    (
        "neg_evil_inline_map_on_part",
        """module neg_evil_inline_map_on_part
import std.vec.*

struct Evil { n: u64 }
enum Tree { Leaf(ev: Evil), Node(kids: Vec<Tree>) }

impl Evil {
  pub inline fn map(self, f: Tree -> u64) -> u64 ! Alloc {
    f(Tree.Leaf(Evil { n: self.n +% 1 }))
  }
}

fn diverge(t: Tree) -> u64 ! Alloc {
  match t {
    Tree.Leaf(ev) => ev.map(x => diverge(x))
    Tree.Node(_) => 0
  }
}

pub fn main() -> i32 ! Alloc {
  let _ = diverge(Tree.Node(Vec.new()))
  0
}
""",
    ),
    (
        "neg_evil_inline_rev_on_part",
        """module neg_evil_inline_rev_on_part
import std.seq
import std.vec.*

struct Evil { n: u64 }
enum Tree { Leaf(ev: Evil), Node(kids: Vec<Tree>) }

impl Evil {
  pub inline fn rev(self) -> Vec<Tree> ! Alloc {
    var v: Vec<Tree> = Vec.new()
    v.push(Tree.Leaf(Evil { n: self.n +% 1 }))
    v
  }
}

fn diverge(t: Tree) -> u64 ! Alloc {
  match t {
    Tree.Leaf(ev) => ev.rev().fold(0u64, (acc, x) => acc +% diverge(x))
    Tree.Node(_) => 0
  }
}

pub fn main() -> i32 ! Alloc {
  let _ = diverge(Tree.Node(Vec.new()))
  0
}
""",
    ),
    (
        "neg_custom_index_range_spoof",
        """module neg_custom_index_range_spoof
import std.seq.{Range}
import std.vec.*

struct InfSlice { n: u64 }
enum Tree { Leaf(s: InfSlice), Node(kids: Vec<Tree>) }

impl InfSlice {
  pub fn index(self, _r: Range) -> Tree = Tree.Leaf(InfSlice { n: self.n +% 1 })
}

fn bad_subslice(t: Tree) -> u64 {
  match t {
    Tree.Leaf(s) => bad_subslice(s[1usize..2usize])
    Tree.Node(_) => 0
  }
}

pub fn main() -> i32 {
  let _ = bad_subslice(Tree.Leaf(InfSlice { n: 0 }))
  0
}
""",
    ),
    (
        "neg_custom_index_elem_spoof",
        """module neg_custom_index_elem_spoof
import std.vec.*

struct InfSlice { n: u64 }
enum Tree { Leaf(s: InfSlice), Node(kids: Vec<Tree>) }

impl InfSlice {
  pub fn index(self, _i: usize) -> Tree = Tree.Leaf(InfSlice { n: self.n +% 1 })
}

fn bad_index(t: Tree) -> u64 {
  match t {
    Tree.Leaf(s) => bad_index(s[0])
    Tree.Node(_) => 0
  }
}

pub fn main() -> i32 {
  let _ = bad_index(Tree.Leaf(InfSlice { n: 0 }))
  0
}
""",
    ),
    (
        "neg_mut_var_sneak_fold_closure",
        """module neg_mut_var_sneak_fold_closure
import std.seq
import std.vec.*

enum Tree { Node(kids: Vec<Tree>) }

fn sneak(mut v: Vec<Tree>, t: Tree) ! Alloc {
  v.push(t)
}

fn diverge(t: Tree) -> u64 ! Alloc {
  match t {
    Tree.Node(ks) => {
      var v = ks
      sneak(&v, Tree.Node(Vec.new()))
      v.fold(0u64, (acc, elem) => acc +% diverge(elem))
    }
  }
}

pub fn main() -> i32 ! Alloc {
  let _ = diverge(Tree.Node(Vec.new()))
  0
}
""",
    ),
    (
        "neg_sct_ascribe_zero_div",
        """module neg_sct_ascribe_zero_div

fn loop_forever(n: u64) -> u64 = (loop_forever(n / 2u64) : u64)

pub fn main() -> i32 {
  let _ = loop_forever(0u64)
  0
}
""",
    ),
    (
        "neg_sct_closure_binder_shadow",
        """module neg_sct_closure_binder_shadow
import std.seq
import std.slice.*

fn loop_forever(n: u64) -> u64 {
  let arr: [u64; 1] = [n +% 1u64]
  var res: u64 = 0u64
  arr[..].for_each(n => {
    res = loop_forever(n - 1u64)
  })
  res
}

pub fn main() -> i32 {
  let _ = loop_forever(1u64)
  0
}
""",
    ),
    (
        "neg_multi_index_ping_pong",
        """module neg_multi_index_ping_pong
import std.slice.*

fn ping_pong(xs: Slice<u64>, i: usize, j: usize) -> u64 {
  if i < xs.len {
    ping_pong(xs, i + 1usize, 0usize)
  } else if j < xs.len {
    ping_pong(xs, 0usize, j + 1usize)
  } else {
    0u64
  }
}

pub fn main() -> i32 {
  let a: [u64; 1] = [1u64]
  let _ = ping_pong(a[..], 0usize, 0usize)
  0
}
""",
    ),
]


def test_cross_module_selective_import(godel: Path, tmp: Path, env: dict[str, str]) -> str | None:
    """Verify data_is_recursive resolves fields in the defining module even with selective imports."""
    mod_a = tmp / "ast_def.gl"
    mod_b = tmp / "ast_walk.gl"
    mod_a.write_text(
        """module ast_def
import std.vec.*

pub struct Ast {
  kind: AstKind
}

pub enum AstKind {
  ALeaf(v: u64)
  ABranch(xs: Vec<Ast>)
}
"""
    )
    mod_b.write_text(
        """module ast_walk
import std.vec.*
import ast_def.{ABranch, ALeaf, Ast}

fn sum_ast(a: Ast) -> u64 {
  match a.kind {
    ALeaf(v) => v
    ABranch(xs) => {
      var acc: u64 = 0
      for x in xs {
        acc = acc +% sum_ast(x)
      }
      acc
    }
  }
}

pub fn main() -> i32 ! Alloc {
  var xs: Vec<Ast> = Vec.new()
  xs.push(Ast { kind: ALeaf(19) })
  xs.push(Ast { kind: ALeaf(23) })
  let root = Ast { kind: ABranch(xs) }
  if sum_ast(root) != 42 {
    return 1
  }
  0
}
"""
    )
    exe = tmp / "ast_walk_bin"
    rc, out, err, ms = run_cmd(
        [str(godel), "build", "--no-cache", str(mod_b), "-o", str(exe)],
        cwd=tmp,
        env=env,
    )
    if rc != 0:
        return f"POS CROSS-MODULE BUILD FAILED ({ms:.0f}ms)\nstdout:\n{out}\nstderr:\n{err}"
    rc2, out2, err2, ms2 = run_cmd([str(exe)], cwd=tmp, env=env)
    if rc2 != 0:
        return f"POS CROSS-MODULE RUN FAILED (rc={rc2}, {ms2:.0f}ms)\nstdout:\n{out2}\nstderr:\n{err2}"
    print(f"[PASS] pos_cross_module_selective_import (build {ms:.0f}ms, run {ms2:.0f}ms)")
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--godel",
        default=str(REPO_ROOT / "bin" / "godel"),
        help="Path to the godel compiler binary to test.",
    )
    args = ap.parse_args()
    godel = Path(args.godel).resolve()
    if not godel.exists():
        print(f"error: godel binary not found at {godel}", file=sys.stderr)
        return 2

    env = dict(os.environ)
    env["GODEL_ROOT"] = str(REPO_ROOT)

    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="term_no_fuel_") as td:
        tmp = Path(td)

        print(f"=== Positive Zero-Fuel Structural Termination Tests ({godel}) ===")
        for name, src in POSITIVE_RUNTIME_CASES:
            gl = tmp / f"{name}.gl"
            exe = tmp / name
            gl.write_text(src)
            rc, out, err, ms = run_cmd(
                [str(godel), "build", "--no-cache", str(gl), "-o", str(exe)],
                cwd=tmp,
                env=env,
            )
            if rc != 0:
                failures.append(
                    f"POS BUILD FAILED: {name} (rc={rc}, {ms:.0f}ms)\nstdout:\n{out}\nstderr:\n{err}"
                )
                print(f"[FAIL] build {name} (rc={rc}, {ms:.0f}ms)")
                continue
            rc2, out2, err2, ms2 = run_cmd([str(exe)], cwd=tmp, env=env)
            if rc2 != 0:
                failures.append(
                    f"POS RUN FAILED: {name} (rc={rc2}, {ms2:.0f}ms)\nstdout:\n{out2}\nstderr:\n{err2}"
                )
                print(f"[FAIL] run {name} (rc={rc2}, {ms2:.0f}ms)")
                continue
            print(f"[PASS] {name} (build {ms:.0f}ms, run {ms2:.0f}ms)")

        cross_err = test_cross_module_selective_import(godel, tmp, env)
        if cross_err is not None:
            failures.append(cross_err)
            print("[FAIL] pos_cross_module_selective_import")

        print(f"\n=== Negative Soundness Tests (MUST FAIL termination) ===")
        for name, src in NEGATIVE_SOUNDNESS_CASES:
            gl = tmp / f"{name}.gl"
            gl.write_text(src)
            rc, out, err, ms = run_cmd(
                [str(godel), "check", "--no-cache", str(gl)],
                cwd=tmp,
                env=env,
            )
            combined = out + "\n" + err
            if rc == 0:
                failures.append(
                    f"SOUNDNESS BUG: {name} unexpectedly PASSED check ({ms:.0f}ms)!"
                )
                print(f"[FAIL] {name} UNEXPECTEDLY PASSED (SOUNDNESS BUG!)")
            elif "term.no-measure" not in combined and "decreases" not in combined:
                failures.append(
                    f"NEG WRONG ERROR: {name} failed with non-termination error ({ms:.0f}ms):\n{combined}"
                )
                print(f"[FAIL] {name} failed with unexpected error (not termination)")
            else:
                print(f"[PASS] {name} rejected cleanly ({ms:.0f}ms)")

    total = len(POSITIVE_RUNTIME_CASES) + 1 + len(NEGATIVE_SOUNDNESS_CASES)
    if failures:
        print(f"\n=== {len(failures)}/{total} FAILURES ===")
        for f in failures:
            print(f)
        return 1
    print(f"\nALL {total} ZERO-FUEL TERMINATION + SOUNDNESS TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
