#!/usr/bin/env python3
"""End-to-end test, soundness, & benchmark suite for Lazy Reveal, Lemma, & Induction Houdini.

Tests all 3 strictly-lazy, zero-TCB engines in `godelc/prove/reveal_houdini.gl`:
  1. Fuel-Bounded Lazy `reveal`-Houdini (1-step, 2-step transitive, & `wf` spec unfolding
     with ZERO manual `reveal` statements!).
  2. Symbol-Indexed Lazy Lemma-Houdini (prior-SCC theorem/lemma discovery & mandatory
     precondition certification with ZERO manual lemma calls or `proof {}` blocks!).
  3. Structural Peano-Induction Houdini (empty-body `{}` theorems over `Nat`/`usize`
     recursive `spec fn`s proved via `gkernel`-certified `ind.base` + `ind.step`!).
  4. Negative Soundness Suite (6 false/buggy theorems MUST be rejected!).
  5. Lazy Zero-Overhead Verification on already-passing modules.
"""

from __future__ import annotations

import argparse
import pathlib
import statistics
import subprocess
import sys
import tempfile
import time

V3_PROGRAMS = r"""module test_reveal_houdini
import std.slice
import std.vec

// --- Opaque spec definitions ---
spec fn in_range(x: i64, lo: i64, hi: i64) -> bool {
  lo <= x and x <= hi
}

spec fn double_in_range(x: i64, lo: i64, hi: i64) -> bool {
  in_range(x, lo, hi) and in_range(x + 1, lo, hi + 1)
}

spec fn sum_to(n: Nat) -> Nat
  decreases n
{
  if n == 0 { 0 } else { n + sum_to(n - 1) }
}

spec fn pow2_nat(n: Nat) -> Nat
  decreases n
{
  if n == 0 { 1 } else { 2 * pow2_nat(n - 1) }
}

spec fn count_nz(xs: Slice<u8>, n: Nat) -> Nat
  decreases n
{
  if n == 0 or n > xs.len as Nat { 0 } else if xs[n - 1] != 0 { 1 + count_nz(xs, n - 1) } else { count_nz(xs, n - 1) }
}

// 1. Engine 1 (Fuel-1 Lazy Reveal): ZERO manual `reveal in_range`!
theorem range_widen(x: i64, lo: i64, hi: i64)
  requires h: in_range(x, lo, hi)
  ensures ok: in_range(x, lo - 1, hi + 1)
{}

// 2. Engine 1 (Fuel-2 Transitive Lazy Reveal): unfolds `double_in_range` -> `in_range`!
theorem double_range_implies_bounds(x: i64, lo: i64, hi: i64)
  requires h: double_in_range(x, lo, hi)
  ensures ok: lo <= x and x <= hi
{}

// 3. Engine 1 (Concrete Base-Case Lazy Reveal): `sum_to(2) == 3` with ZERO manual `reveal`!
theorem sum_to_two()
  ensures ok: sum_to(2) == 3
{}

// 4. Engine 1 (Executable function using opaque `spec fn` postcondition, ZERO `reveal`!)
fn clamp_to_range(x: i64, lo: i64, hi: i64) -> i64
  requires h: lo <= hi
  ensures ok: in_range(result, lo, hi)
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

// 5. Engine 3 (Structural Peano-Induction Houdini + Auto-Reveal): EMPTY BODY `{}`!
theorem sum_to_ge_n(n: Nat)
  ensures ok: sum_to(n) >= n
{}

// 6. Engine 3 (Structural Peano-Induction Houdini + Auto-Reveal): `pow2_nat(n) >= 1` EMPTY BODY!
theorem pow2_nat_pos(n: Nat)
  ensures ok: pow2_nat(n) >= 1
{}

// 7. Engine 3 (Structural Peano-Induction on `Slice` + `Nat`): `count_nz(xs, n) <= n` EMPTY BODY!
theorem count_nz_le_n(xs: Slice<u8>, n: Nat)
  requires hle: n <= xs.len as Nat
  ensures ok: count_nz(xs, n) <= n
{}

// 8. Engine 3 (Conditional Peano Induction): `n >= 1 ==> sum_to(n) >= 1` EMPTY BODY!
theorem sum_to_pos(n: Nat)
  requires hpos: n >= 1
  ensures ok: sum_to(n) >= 1
{}

// 9. Engine 2 (Prior-SCC Lemma-Houdini): uses `pow2_nat_pos` automatically with ZERO lemma call!
theorem pow2_sum_ge_2(a: Nat, b: Nat)
  ensures ok: pow2_nat(a) + pow2_nat(b) >= 2
{}

// 10. Engine 2 (Prior-SCC Lemma-Houdini with Precondition Check): uses `count_nz_le_n` automatically!
theorem count_nz_total_bound(xs: Slice<u8>)
  ensures ok: count_nz(xs, xs.len as Nat) <= xs.len as Nat
{}

// 11. Engine 2 (Prior-SCC Lemma-Houdini in executable `fn`): uses `sum_to_ge_n` automatically!
fn use_sum_bound(n: usize) -> usize
  ensures ok: sum_to(result as Nat) >= n as Nat
{
  n
}

// 12. Engine 2 + Engine 1 Combined: uses `pow2_nat_pos` + `sum_to_ge_n` automatically!
theorem combined_spec_bound(n: Nat)
  ensures ok: sum_to(n) + pow2_nat(n) >= n + 1
{}
"""

NEGATIVE_PROGRAMS = [
    (
        "neg_false_reveal",
        """module neg_false_reveal
spec fn in_range(x: i64, lo: i64, hi: i64) -> bool { lo <= x and x <= hi }
theorem bad_narrow(x: i64, lo: i64, hi: i64)
  requires h: in_range(x, lo, hi)
  ensures ok: in_range(x, lo + 1, hi)
{}
""",
    ),
    (
        "neg_false_ind_base",
        """module neg_false_ind_base
spec fn sum_to(n: Nat) -> Nat decreases n { if n == 0 { 0 } else { n + sum_to(n - 1) } }
theorem bad_base(n: Nat)
  ensures ok: sum_to(n) >= 1
{}
""",
    ),
    (
        "neg_false_ind_step",
        """module neg_false_ind_step
spec fn sum_to(n: Nat) -> Nat decreases n { if n == 0 { 0 } else { n + sum_to(n - 1) } }
theorem bad_step(n: Nat)
  ensures ok: sum_to(n) == n
{}
""",
    ),
    (
        "neg_false_cond_ind",
        """module neg_false_cond_ind
spec fn sum_to(n: Nat) -> Nat decreases n { if n == 0 { 0 } else { n + sum_to(n - 1) } }
theorem bad_cond(n: Nat)
  requires h: n >= 1
  ensures ok: sum_to(n) >= 2 * n
{}
""",
    ),
    (
        "neg_unmet_lemma_req",
        """module neg_unmet_lemma_req
spec fn f(n: i64) -> i64 { n + 1 }
lemma f_pos(n: i64)
  requires hn: n >= 10
  ensures ok: f(n) >= 11
{ reveal f }
theorem bad_use(n: i64)
  ensures ok: f(n) >= 11
{}
""",
    ),
    (
        "neg_false_pow2",
        """module neg_false_pow2
spec fn pow2_nat(n: Nat) -> Nat decreases n { if n == 0 { 1 } else { 2 * pow2_nat(n - 1) } }
theorem bad_pow2(n: Nat)
  ensures ok: pow2_nat(n) >= 2
{}
""",
    ),
    (
        "neg_sort_mismatch_lemma",
        """module neg_sort_mismatch_lemma
spec fn tag_id(x: i64) -> i64 { x }
lemma nat_nonneg_tag(n: Nat)
  ensures ok: tag_id(n) >= 0
{ reveal tag_id }
theorem bad_i64_inst(x: i64)
  ensures ok: tag_id(x) >= 0
{}
""",
    ),
]


def run_cmd(cmd: list[str], cwd: pathlib.Path) -> tuple[int, str, str, float]:
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, dt_ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", required=True, help="Path to Houdini v3 godel binary")
    ap.add_argument("--baseline", default="", help="Optional baseline godel binary without v3")
    args = ap.parse_args()

    repo = pathlib.Path(__file__).resolve().parents[2]
    godel_v3 = str(pathlib.Path(args.godel).resolve())
    godel_base = str(pathlib.Path(args.baseline).resolve()) if args.baseline else ""

    with tempfile.TemporaryDirectory(prefix="houdini_v3_test_") as td:
        tdir = pathlib.Path(td)
        v3_file = tdir / "test_reveal_houdini.gl"
        v3_file.write_text(V3_PROGRAMS)

        print("=== Part 1: 12 Zero-Reveal / Zero-Lemma-Call / Empty-Body Induction Theorems ===")
        if godel_base:
            rc0, out0, err0, ms0 = run_cmd([godel_base, "prove", "--no-cache", "--all", str(v3_file)], repo)
            s0 = [l for l in (out0 + "\n" + err0).splitlines() if "[fail]" in l or "[ok]" in l]
            print(f"  Baseline  : rc={rc0} ({ms0:.1f} ms) {s0[-1] if s0 else ''}")

        times_v3 = []
        for r in range(3):
            rc3, out3, err3, ms3 = run_cmd(
                [godel_v3, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--all", str(v3_file)],
                repo,
            )
            if rc3 != 0:
                print(f"FAIL: Houdini v3 failed on test_reveal_houdini.gl (rc={rc3}):\n{out3}\n{err3}")
                return 1
            times_v3.append(ms3)
            if r == 0:
                s3 = [l for l in (out3 + "\n" + err3).splitlines() if "[ok]" in l]
                print(f"  Houdini v3: rc=0 {s3[-1] if s3 else ''}")
        print(f"  Houdini v3 median cold prove (12 theorems/fns): {statistics.median(times_v3):.1f} ms")

        print("\n=== Part 2: Negative Soundness Suite (6/6 false theorems MUST fail) ===")
        for name, src in NEGATIVE_PROGRAMS:
            nf = tdir / f"{name}.gl"
            nf.write_text(src)
            rcn, outn, errn, msn = run_cmd([godel_v3, "prove", "--no-cache", str(nf)], repo)
            if rcn == 0:
                print(f"SOUNDNESS FAILURE: {name} was wrongly PROVED!")
                return 1
            print(f"  [PASS] {name} rejected (rc={rcn}, {msn:.1f} ms)")

    print("\n=== Part 3: Lazy Zero-Overhead Check on Already-Passing Modules ===")
    for mod in ["godelc/prove/ir.gl", "std/slice.gl", "godelc/prove/reveal_houdini.gl"]:
        rc_m, out_m, err_m, ms_m = run_cmd(
            [godel_v3, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", mod], repo
        )
        if rc_m != 0:
            print(f"FAIL on {mod}:\n{out_m}\n{err_m}")
            return 1
        line = [l for l in (out_m + "\n" + err_m).splitlines() if "[ok]" in l]
        extra = ""
        if godel_base and mod != "godelc/prove/reveal_houdini.gl":
            _, _, _, ms_b = run_cmd([godel_base, "prove", "--no-cache", mod], repo)
            extra = f" (base={ms_b:.0f} ms, ratio={ms_m/ms_b:.2f}x)"
        print(f"  [PASS] {mod}: {ms_m:.0f} ms{extra}  {line[-1] if line else ''}")

    print("\nALL REVEAL/LEMMA/INDUCTION HOUDINI TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
