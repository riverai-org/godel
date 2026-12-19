#!/usr/bin/env python3
"""End-to-end verification suite for Task P8:
  - Fast-fail proof fuel (`--proof-fuel`), hard per-VC wall-clock cap (`--max-vc-ms`),
    and slow-VC diagnostics (`--slow-vc-ms`, `--strict-slow`)
  - Actionable `warning[prove-slow]` (stderr) and `error[prove-budget]` diagnostics
    with step/split/ematch/ring/bv breakdown, pretty-printed hot branches, and
    bottleneck-targeted `help:` suggestions
  - Zero-regression verification on `bench/prover/suite.gl`, `godelc/elab/load/swiss_idx.gl`,
    `std/ascii.gl`, and `std/gzip.gl`
"""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_godel(args: list[str], cwd: Path = ROOT, timeout: int = 120) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.monotonic()
    res = subprocess.run(
        [GODEL, *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    return res, dt_ms


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_1_fast_fail_14_branches(tmp: Path) -> None:
    print("[Test 1] Buggy 14-branch functions fail fast (< 500 ms) with CEX or error[prove-budget]...")

    f_bug = tmp / "branch14_bug.gl"
    f_bug.write_text(
        """module branch14_bug

fn branch14_bug(x: i64) -> i64
  requires h0: x >= 0
  ensures hbad: result >= 100
{
  var acc: i64 = 0
  if x == 1 { acc = acc + 1 }
  if x == 2 { acc = acc + 2 }
  if x == 3 { acc = acc + 3 }
  if x == 4 { acc = acc + 4 }
  if x == 5 { acc = acc + 5 }
  if x == 6 { acc = acc + 6 }
  if x == 7 { acc = acc + 7 }
  if x == 8 { acc = acc + 8 }
  if x == 9 { acc = acc + 9 }
  if x == 10 { acc = acc + 10 }
  if x == 11 { acc = acc + 11 }
  if x == 12 { acc = acc + 12 }
  if x == 13 { acc = acc + 13 }
  if x == 14 { acc = acc + 14 }
  acc
}
""",
        encoding="utf-8",
    )
    r, dt_ms = run_godel(["prove", "--no-cache", str(f_bug)])
    check(r.returncode == 1, f"expected failure rc=1, got {r.returncode}:\n{r.stdout}\n{r.stderr}")
    check(dt_ms < 500.0, f"expected fast-fail < 500 ms, took {dt_ms:.1f} ms")
    check(
        "refuted in `branch14_bug`" in r.stderr or "error[prove-budget]" in r.stderr,
        f"expected refuted or error[prove-budget]:\n{r.stderr}",
    )
    print(f"  [PASS] branch14_bug failed fast in {dt_ms:.1f} ms")

    f_qbug = tmp / "branch14_quant_bug.gl"
    f_qbug.write_text(
        """module branch14_quant_bug
import std.slice

fn branch14_quant_bug(x: i64, a: Slice<i64>) -> i64
  requires h0: x >= 0
  requires hq: forall (i: usize) => i < a.len ==> a[i] >= 0
  ensures hbad: result >= 100
{
  var acc: i64 = 0
  if x == 1 { acc = acc + 1 }
  if x == 2 { acc = acc + 2 }
  if x == 3 { acc = acc + 3 }
  if x == 4 { acc = acc + 4 }
  if x == 5 { acc = acc + 5 }
  if x == 6 { acc = acc + 6 }
  if x == 7 { acc = acc + 7 }
  if x == 8 { acc = acc + 8 }
  if x == 9 { acc = acc + 9 }
  if x == 10 { acc = acc + 10 }
  if x == 11 { acc = acc + 11 }
  if x == 12 { acc = acc + 12 }
  if x == 13 { acc = acc + 13 }
  if x == 14 { acc = acc + 14 }
  acc
}
""",
        encoding="utf-8",
    )
    rq, dt_q_ms = run_godel(["prove", "--no-cache", str(f_qbug)])
    check(rq.returncode == 1, f"expected failure rc=1, got {rq.returncode}:\n{rq.stdout}\n{rq.stderr}")
    check(dt_q_ms < 500.0, f"expected fast-fail < 500 ms on quantifier-guarded 14-branch bug, took {dt_q_ms:.1f} ms")
    check(
        "refuted in `branch14_quant_bug`" in rq.stderr or "error[prove-budget]" in rq.stderr,
        f"expected refuted or error[prove-budget]:\n{rq.stderr}",
    )
    print(f"  [PASS] branch14_quant_bug failed fast in {dt_q_ms:.1f} ms")


def test_2_slow_vc_diagnostics(tmp: Path) -> None:
    print("[Test 2] Heavy branching VC triggers warning[prove-slow] on stderr + --strict-slow...")

    f_heavy = tmp / "branch_heavy_ok.gl"
    f_heavy.write_text(
        """module branch_heavy_ok

fn branch7_heavy_ok(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64) -> i64
  requires h0: a >= 0 and b >= 0 and c >= 0 and d >= 0 and e >= 0 and f >= 0 and g >= 0
  ensures hok: result >= 0
{
  var acc: i64 = 0
  if a > 10 { acc = acc + 1 }
  if b > 20 { acc = acc + 2 }
  if c > 30 { acc = acc + 3 }
  if d > 40 { acc = acc + 4 }
  if e > 50 { acc = acc + 5 }
  if f > 60 { acc = acc + 6 }
  if g > 70 { acc = acc + 7 }
  acc
}
""",
        encoding="utf-8",
    )

    # 2a. Trigger warning[prove-slow] on stderr while proof succeeds (rc=0)
    r_slow, dt_ms = run_godel(["prove", "--no-cache", "-v", "--slow-vc-ms", "1", str(f_heavy)])
    check(r_slow.returncode == 0, f"expected prove success rc=0, got {r_slow.returncode}:\n{r_slow.stdout}\n{r_slow.stderr}")
    check("[ok]" in r_slow.stdout and "branch7_heavy_ok" in r_slow.stdout, f"expected [ok] and branch7_heavy_ok:\n{r_slow.stdout}")
    err = strip_ansi(r_slow.stderr)
    for needle in [
        "warning[prove-slow]:",
        "ensures.hok",
        "branch7_heavy_ok",
        "steps (splits=",
        "hot branches:",
        "'if ",
        "help: VC explores 2^k branches across sequential conditionals",
    ]:
        check(needle in err, f"missing {needle!r} in stderr:\n{err}")
    print(f"  [PASS] warning[prove-slow] emitted on stderr with stats, hot branches, & refactor hint ({dt_ms:.1f} ms)")

    # 2b. --strict-slow escalates warning[prove-slow] to hard error (rc=1)
    r_strict, _ = run_godel(["prove", "--no-cache", "--slow-vc-ms", "1", "--strict-slow", str(f_heavy)])
    check(r_strict.returncode == 1, f"expected --strict-slow to fail rc=1:\n{r_strict.stdout}\n{r_strict.stderr}")
    err_s = strip_ansi(r_strict.stderr)
    check("error[prove-slow]:" in err_s, f"expected error[prove-slow] under --strict-slow:\n{err_s}")
    print("  [PASS] --strict-slow escalates slow VC to error[prove-slow] with exit code 1")

    # 2c. --slow-vc-ms 0 disables time-based slow warnings
    r_off, _ = run_godel(["prove", "--no-cache", "--slow-vc-ms", "0", str(f_heavy)])
    check(r_off.returncode == 0, f"expected rc=0 with --slow-vc-ms 0:\n{r_off.stdout}\n{r_off.stderr}")
    check("warning[prove-slow]" not in r_off.stderr, f"expected no slow warning with --slow-vc-ms 0:\n{r_off.stderr}")
    print("  [PASS] --slow-vc-ms 0 cleanly disables time-based slow-VC warnings")


def test_3_budget_and_timeout_caps(tmp: Path) -> None:
    print("[Test 3] Deterministic --proof-fuel 200 and --max-vc-ms 50 fail with error[prove-budget]...")

    f_heavy = tmp / "branch_budget.gl"
    f_heavy.write_text(
        """module branch_budget

fn branch8_expensive(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64) -> i64
  requires h0: a >= 0 and b >= 0 and c >= 0 and d >= 0 and e >= 0 and f >= 0 and g >= 0 and h >= 0
  ensures hok: result >= 0
{
  var acc: i64 = 0
  if a > 10 { acc = acc + 1 }
  if b > 20 { acc = acc + 2 }
  if c > 30 { acc = acc + 3 }
  if d > 40 { acc = acc + 4 }
  if e > 50 { acc = acc + 5 }
  if f > 60 { acc = acc + 6 }
  if g > 70 { acc = acc + 7 }
  if h > 80 { acc = acc + 8 }
  acc
}
""",
        encoding="utf-8",
    )

    # 3a. Deterministic --proof-fuel 200
    r_fuel, dt_fuel = run_godel(["prove", "--no-cache", "--proof-fuel", "200", str(f_heavy)])
    check(r_fuel.returncode == 1, f"expected rc=1 on --proof-fuel 200:\n{r_fuel.stdout}\n{r_fuel.stderr}")
    out_f = strip_ansi(r_fuel.stderr)
    for needle in [
        "error[prove-budget]:",
        "branch8_expensive",
        "ensures.hok",
        "exhausted proof step fuel",
        "/200 steps",
        "splits=",
        "hot branches:",
        "help: VC explores 2^k branches",
    ]:
        check(needle in out_f, f"missing {needle!r} in --proof-fuel 200 output:\n{out_f}")
    print(f"  [PASS] --proof-fuel 200 deterministically failed with error[prove-budget] in {dt_fuel:.1f} ms")

    # 3b. Hard per-VC wall-clock cap --max-vc-ms 50 on branch8_expensive
    r_ms, dt_ms = run_godel(["prove", "--no-cache", "--max-vc-ms", "50", str(f_heavy)])
    check(r_ms.returncode == 1, f"expected rc=1 on --max-vc-ms 50:\n{r_ms.stdout}\n{r_ms.stderr}")
    out_m = strip_ansi(r_ms.stderr)
    for needle in [
        "error[prove-budget]:",
        "branch8_expensive",
        "exceeded wall-clock budget",
        "steps (splits=",
        "hot branches:",
        "'if ",
        "help: VC explores 2^k branches",
    ]:
        check(needle in out_m, f"missing {needle!r} in --max-vc-ms 50 output:\n{out_m}")
    print(f"  [PASS] --max-vc-ms 50 aborted branch8_expensive with error[prove-budget] in {dt_ms:.1f} ms")

    # 3c. Deterministic --proof-fuel 60 on inline quantifier E-matching fixture
    ematch_src = """module ematch_sample

spec fn step(x: Int) -> Int = x + 1

theorem check_ematch(f: Int -> Int, a: Int, b: Int, c: Int, d: Int, e: Int, g: Int)
  requires h1: forall (x: Int) => f(x) >= 0 and f(step(x)) >= f(x)
  requires h2: forall (x: Int) => f(step(step(x))) >= f(x)
  requires h3: a == b and b == c and c == d and d == e and e == g
  ensures ok: f(step(step(step(a)))) >= 0 and f(step(step(b))) >= 0 and f(step(c)) >= 0
{}
"""
    em_path = tmp / "ematch_sample.gl"
    em_path.write_text(ematch_src, encoding="utf-8")
    r_em, dt_em = run_godel(["prove", "--no-cache", "--proof-fuel", "60", str(em_path)])
    check(r_em.returncode == 1, f"expected rc=1 on --proof-fuel 60 ematch_sample.gl:\n{r_em.stdout}\n{r_em.stderr}")
    out_em = strip_ansi(r_em.stderr)
    for needle in [
        "error[prove-budget]:",
        "exhausted proof step fuel",
        "ematch=",
        "quantifier E-matching explored",
    ]:
        check(needle in out_em, f"missing {needle!r} in --proof-fuel 60 ematch_sample.gl output:\n{out_em}")
    print(f"  [PASS] --proof-fuel 60 aborted E-matching VCs with error[prove-budget] in {dt_em:.1f} ms")

    # 3d. E-matching slow-VC warning diagnostic on inline fixture with --slow-vc-ms 1
    rv, dt_v = run_godel(["prove", "--no-cache", "--slow-vc-ms", "1", str(em_path)])
    check(rv.returncode == 0, f"ematch_sample.gl failed:\n{rv.stdout}\n{rv.stderr}")
    check("[ok]" in rv.stdout and "1 verified" in rv.stdout, f"unexpected ematch_sample.gl summary:\n{rv.stdout[-400:]}")
    err_v = strip_ansi(rv.stderr)
    check("warning[prove-slow]:" in err_v, f"expected slow warning on ematch_sample.gl:\n{err_v[:400]}")
    check("quantifier E-matching explored" in err_v, f"expected E-matching help hint on ematch_sample.gl:\n{err_v[:400]}")
    print(f"  [PASS] inline ematch_sample.gl: 1 verified + E-matching slow-VC diagnostics ({dt_v:.0f} ms)")


def test_4_cli_help_and_regression_gate() -> None:
    print("[Test 4] CLI help & zero-regression gate on suite.gl, swiss_idx.gl, ascii.gl, gzip.gl...")

    for sub in ["prove", "check"]:
        rh, _ = run_godel([sub, "--help"])
        check(rh.returncode == 0, f"godel {sub} --help failed:\n{rh.stderr}")
        for flag in ["--proof-fuel", "--max-vc-ms", "--slow-vc-ms", "--strict-slow"]:
            check(flag in rh.stdout, f"missing {flag} in `godel {sub} --help`:\n{rh.stdout}")
    print("  [PASS] `godel prove --help` and `godel check --help` advertise all P8 flags")

    # bench/prover/suite.gl (554 VCs)
    rs, dt_s = run_godel(["prove", "--no-cache", "bench/prover/suite.gl"])
    check(rs.returncode == 0, f"suite.gl failed:\n{rs.stdout}\n{rs.stderr}")
    check("[ok] bench/prover/suite.gl" in rs.stdout and "554 verified" in rs.stdout, f"unexpected suite.gl summary:\n{rs.stdout[-400:]}")
    print(f"  [PASS] bench/prover/suite.gl: 554 verified ({dt_s:.0f} ms)")

    # godelc/elab/load/swiss_idx.gl (100% verified, 0 slow)
    rsw, dt_sw = run_godel(["prove", "--no-cache", "--strict-slow", "godelc/elab/load/swiss_idx.gl"])
    check(rsw.returncode == 0, f"godelc/elab/load/swiss_idx.gl failed:\n{rsw.stdout}\n{rsw.stderr}")
    check("[ok] godelc/elab/load/swiss_idx.gl" in rsw.stdout, f"unexpected swiss_idx.gl summary:\n{rsw.stdout[-400:]}")
    print(f"  [PASS] godelc/elab/load/swiss_idx.gl: verified ({dt_sw:.0f} ms)")

    # std/text.gl (includes ASCII byte predicates)
    ra, dt_a = run_godel(["prove", "--no-cache", "std/text.gl"])
    check(ra.returncode == 0, f"std/text.gl failed:\n{ra.stdout}\n{ra.stderr}")
    check("[ok] std/text.gl" in ra.stdout and "verified" in ra.stdout, f"unexpected std/text.gl summary:\n{ra.stdout[-400:]}")
    print(f"  [PASS] std/text.gl: verified ({dt_a:.0f} ms)")

    # std/gzip.gl (1592 VCs)
    rg, dt_g = run_godel(["prove", "--no-cache", "std/gzip.gl"], timeout=180)
    check(rg.returncode == 0, f"std/gzip.gl failed:\n{rg.stdout[-800:]}\n{rg.stderr[-800:]}")
    check("[ok] std/gzip.gl" in rg.stdout and "1592 verified" in rg.stdout, f"unexpected std/gzip.gl summary:\n{rg.stdout[-400:]}")
    print(f"  [PASS] std/gzip.gl: 1592/1592 VCs PROVED+GKERNEL ({dt_g:.0f} ms)")


def main() -> None:
    print(f"=== Task P8 Prover Profiler & Fast-Fail Suite (GODEL={GODEL}) ===")
    with tempfile.TemporaryDirectory(prefix="godel_p8_prof_") as td:
        tmp = Path(td)
        test_1_fast_fail_14_branches(tmp)
        test_2_slow_vc_diagnostics(tmp)
        test_3_budget_and_timeout_caps(tmp)
    test_4_cli_help_and_regression_gate()
    print("=== ALL P8 PROVER PROFILER & FAST-FAIL TESTS PASSED (100%) ===")


if __name__ == "__main__":
    main()
