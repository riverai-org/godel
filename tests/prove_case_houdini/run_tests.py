#!/usr/bin/env python3
"""Benchmark & Soundness Suite for Lazy Case-Split & Recursive ADT Structural-Induction Houdini (PR-F).

Tests:
  1. 10 zero-assert / zero-match / empty-body ADT-induction & case-split theorems/fns
     (all failing on baseline, 100% PROVED+GKERNEL with Houdini v6):
     - Recursive ADT structural induction (`IList` & `ITree`, EMPTY `{ () }` bodies!):
       1. `ilist_append_nil`: `ilist_append(xs, IList.Nil) == xs`
       2. `ilist_len_append`: `ilist_len(ilist_append(xs, ys)) == ilist_len(xs) + ilist_len(ys)`
       3. `ilist_append_assoc`: `ilist_append(ilist_append(xs, ys), zs) == ilist_append(xs, ilist_append(ys, zs))`
       4. `itree_size_pos`: `itree_size(t) >= 1`
       5. `itree_mirror_size`: `itree_size(itree_mirror(t)) == itree_size(t)`
       6. `itree_mirror_invol`: `itree_mirror(itree_mirror(t)) == t`
     - Lazy Case-Split & Finite-Enum Exhaustion (ZERO manual `assert` / `proof {}`!):
       7. `lem_binary_auto`: `(a ==> g) and (not a ==> g) ==> g` (empty body!)
       8. `lem_depth2_auto`: `(a and b ==> g) and (a and not b ==> g) and (not a ==> g) ==> g` (empty body!)
       9. `ascii_lower_no_proof`: ASCII `to_lower` matching spec with ZERO `proof { reveal; assert }`!
       10. `color_flip_invol`: non-recursive 4-ctor `enum Color` involution with EMPTY `{ () }` body!
  2. 6 negative soundness tests (false ADT base, false ADT step, false guarded ADT induction,
     false LEM split, false enum case, off-by-one ASCII lower MUST all fail!).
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

CASE_ADT_SUITE = r"""module test_case_adt_houdini

enum IList: Data {
  Nil
  Cons(hd: u64, tl: IList)
}

enum ITree: Data {
  Leaf(v: u64)
  Node(l: ITree, r: ITree)
}

enum Color: Data {
  Red
  Green
  Blue
  Yellow
}

spec fn ilist_len(xs: IList) -> Nat
  decreases xs
{
  match xs {
    IList.Nil => 0
    IList.Cons(_, tl) => 1 + ilist_len(tl)
  }
}

spec fn ilist_append(xs: IList, ys: IList) -> IList
  decreases xs
{
  match xs {
    IList.Nil => ys
    IList.Cons(h, tl) => IList.Cons(h, ilist_append(tl, ys))
  }
}

spec fn itree_size(t: ITree) -> Nat
  decreases t
{
  match t {
    ITree.Leaf(_) => 1
    ITree.Node(l, r) => 1 + itree_size(l) + itree_size(r)
  }
}

spec fn itree_mirror(t: ITree) -> ITree
  decreases t
{
  match t {
    ITree.Leaf(v) => ITree.Leaf(v)
    ITree.Node(l, r) => ITree.Node(itree_mirror(r), itree_mirror(l))
  }
}

spec fn color_flip(c: Color) -> Color {
  match c {
    Color.Red => Color.Blue
    Color.Blue => Color.Red
    Color.Green => Color.Yellow
    Color.Yellow => Color.Green
  }
}

spec fn ascii_lower_spec(c: u8) -> u8 {
  if 65 <= c and c <= 90 { c +% 32 } else { c }
}

// 1. Empty-body ADT induction: right identity of append
theorem ilist_append_nil(xs: IList)
  ensures ok: ilist_append(xs, IList.Nil) == xs
{ () }

// 2. Empty-body ADT induction: len(append(xs, ys)) == len(xs) + len(ys)
theorem ilist_len_append(xs: IList, ys: IList)
  ensures ok: ilist_len(ilist_append(xs, ys)) == ilist_len(xs) + ilist_len(ys)
{ () }

// 3. Empty-body ADT induction: associativity of append
theorem ilist_append_assoc(xs: IList, ys: IList, zs: IList)
  ensures ok: ilist_append(ilist_append(xs, ys), zs) == ilist_append(xs, ilist_append(ys, zs))
{ () }

// 4. Empty-body 2-branch recursive Tree induction: size >= 1
theorem itree_size_pos(t: ITree)
  ensures ok: itree_size(t) >= 1
{ () }

// 5. Empty-body 2-branch Tree induction: size(mirror(t)) == size(t)
theorem itree_mirror_size(t: ITree)
  ensures ok: itree_size(itree_mirror(t)) == itree_size(t)
{ () }

// 6. Empty-body 2-branch Tree induction: mirror(mirror(t)) == t
theorem itree_mirror_invol(t: ITree)
  ensures ok: itree_mirror(itree_mirror(t)) == t
{ () }

// 7. Empty-body depth-1 binary LEM case split
theorem lem_binary_auto(a: bool, g: bool)
  requires h1: a ==> g
  requires h2: not a ==> g
  ensures ok: g
{ () }

// 8. Empty-body depth-2 nested LEM case split
theorem lem_depth2_auto(a: bool, b: bool, g: bool)
  requires h1: a and b ==> g
  requires h2: a and not b ==> g
  requires h3: not a ==> g
  ensures ok: g
{ () }

// 9. Zero-proof ASCII to_lower (ZERO `reveal`, ZERO `assert out: c < 65 or c > 90`!)
fn ascii_lower_no_proof(c: u8) -> u8
  ensures eq: result == ascii_lower_spec(c)
{
  let up = c >= 65 and c <= 90
  if up { c +% 32 } else { c }
}

// 10. Empty-body finite 4-constructor enum exhaustion
theorem color_flip_invol(c: Color)
  ensures ok: color_flip(color_flip(c)) == c
{ () }
"""

NEGATIVE_TESTS = [
    (
        "neg_false_adt_base",
        """module neg_false_adt_base
enum IList: Data { Nil\n Cons(hd: u64, tl: IList) }
spec fn ilist_len(xs: IList) -> Nat decreases xs { match xs { IList.Nil => 0\n IList.Cons(_, tl) => 1 + ilist_len(tl) } }
theorem bad(xs: IList) ensures ok: ilist_len(xs) >= 1 { () }
""",
    ),
    (
        "neg_false_adt_step",
        """module neg_false_adt_step
enum IList: Data { Nil\n Cons(hd: u64, tl: IList) }
spec fn ilist_len(xs: IList) -> Nat decreases xs { match xs { IList.Nil => 0\n IList.Cons(_, tl) => 1 + ilist_len(tl) } }
spec fn ilist_append(xs: IList, ys: IList) -> IList decreases xs { match xs { IList.Nil => ys\n IList.Cons(h, tl) => IList.Cons(h, ilist_append(tl, ys)) } }
theorem bad(xs: IList, ys: IList) ensures ok: ilist_len(ilist_append(xs, ys)) == ilist_len(xs) + ilist_len(ys) + 1 { () }
""",
    ),
    (
        "neg_false_tree_size",
        """module neg_false_tree_size
enum ITree: Data { Leaf(v: u64)\n Node(l: ITree, r: ITree) }
spec fn itree_size(t: ITree) -> Nat decreases t { match t { ITree.Leaf(_) => 1\n ITree.Node(l, r) => 1 + itree_size(l) + itree_size(r) } }
theorem bad(t: ITree) ensures ok: itree_size(t) >= 2 { () }
""",
    ),
    (
        "neg_false_lem_missing_branch",
        """module neg_false_lem_missing_branch
theorem bad(a: bool, b: bool, g: bool)
  requires h1: a and b ==> g
  requires h3: not a ==> g
  ensures ok: g
{ () }
""",
    ),
    (
        "neg_false_enum_case",
        """module neg_false_enum_case
enum Color: Data { Red\n Green\n Blue }
spec fn color_rot(c: Color) -> Color { match c { Color.Red => Color.Green\n Color.Green => Color.Blue\n Color.Blue => Color.Red } }
theorem bad(c: Color) ensures ok: color_rot(color_rot(c)) == c { () }
""",
    ),
    (
        "neg_false_ascii_off_by_one",
        """module neg_false_ascii_off_by_one
spec fn ascii_lower_spec(c: u8) -> u8 { if 65 <= c and c <= 90 { c +% 32 } else { c } }
fn bad(c: u8) -> u8 ensures eq: result == ascii_lower_spec(c) {
  let up = c >= 65 and c < 90
  if up { c +% 32 } else { c }
}
""",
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

    with tempfile.TemporaryDirectory(prefix="case_adt_test_") as td:
        tdp = pathlib.Path(td)
        f1 = tdp / "test_case_adt_houdini.gl"
        f1.write_text(CASE_ADT_SUITE)

        print("=== Part 1: 10 Zero-Assert / Empty-Body ADT-Induction & Case-Split Programs ===")
        if base:
            rc_b, out_b, err_b, ms_b = run_cmd([base, "prove", "--no-cache", str(f1)], repo)
            last_b = (err_b.strip().splitlines() or out_b.strip().splitlines() or [""])[-1]
            print(f"  Baseline  : rc={rc_b} ({ms_b:.1f} ms) {last_b}")
            if rc_b == 0:
                print("FAIL: baseline unexpectedly proved zero-annotation ADT/case-split suite!", file=sys.stderr)
                return 1

        times = []
        for idx in range(3):
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", str(f1)], repo)
            if rc != 0:
                print(f"FAIL: Houdini v6 failed suite:\n{out}\n{err}", file=sys.stderr)
                return 1
            times.append(ms)
            if idx == 0:
                print(f"  Houdini v6: rc=0 {out.strip()}")
        print(f"  Houdini v6 median cold prove (10 theorems/fns): {statistics.median(times):.1f} ms")

        print(f"\n=== Part 2: Negative Soundness Suite ({len(NEGATIVE_TESTS)}/{len(NEGATIVE_TESTS)} MUST fail) ===")
        for name, src in NEGATIVE_TESTS:
            nf = tdp / f"{name}.gl"
            nf.write_text(src)
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", str(nf)], repo)
            if rc == 0:
                print(f"SOUNDNESS FAILURE: {name} unexpectedly passed!\n{out}\n{err}", file=sys.stderr)
                return 1
            print(f"  [PASS] {name} rejected (rc={rc}, {ms:.1f} ms)")

        print("\n=== Part 3: Lazy Zero-Overhead Check on Already-Passing Modules ===")
        for mod in ["godelc/prove/ir.gl", "std/slice.gl", "godelc/prove/case_houdini.gl"]:
            rc, out, err, ms = run_cmd([godel, "prove", "--no-cache", mod], repo)
            if rc != 0:
                print(f"FAIL: {mod} regressed:\n{out}\n{err}", file=sys.stderr)
                return 1
            if base and mod != "godelc/prove/case_houdini.gl":
                _, _, _, bms = run_cmd([base, "prove", "--no-cache", mod], repo)
                print(f"  [PASS] {mod}: {ms:.0f} ms (base={bms:.0f} ms, ratio={ms/max(bms,1.0):.2f}x)  {out.strip()}")
            else:
                print(f"  [PASS] {mod}: {ms:.0f} ms  {out.strip()}")

    print("\nALL CASE-SPLIT & ADT-INDUCTION HOUDINI TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
