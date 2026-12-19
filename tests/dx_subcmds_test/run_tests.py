#!/usr/bin/env python3
"""End-to-end verification suite for DX_3_SUBCMDS_TEST:
  1. `godel bench` (Variant-1 synthesis, std.hint.black_box anti-DCE/LICM,
     --filter, Cargo-green ANSI output, and `--json` via synthesize_bench_source_opts)
  2. `godel doc --html` (100% of std/*.gl, clean Variant-1 signatures) and
     `godel doc --check` (auto-wrap statement/expression snippets, enclosing module import)
  3. `godel test` (assert/assert_eq/assert_ne exact file:line + left/right values,
     @[should_trap] & @[should_trap("substring")] via forked wait4)
  4. `godel asm` (hide main_2/rt.* clutter, clean `fn main:`, exact `--fn` parity)
  5. `godel audit` (`error[prove]:` routed to stderr, clean stdout scorecard, --strict, --json)
"""
from __future__ import annotations

import glob
import html
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL") or str(ROOT / "bin" / "godel")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run_godel(args: list[str], cwd: Path = ROOT, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [GODEL, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_bench() -> None:
    print("[1/5] Testing `godel bench` (Variant-1, black_box barrier, --filter, Cargo-green, --json)...")
    with tempfile.TemporaryDirectory(prefix="dx3_bench_") as td:
        bfile = Path(td) / "micro.gl"
        bfile.write_text(
            """@[bench]
fn bench_hash_10() -> u64 {
  var x: u64 = 0x9e3779b97f4a7c15
  for i in 0..10 {
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9 +% (i as u64)
  }
  x
}

@[bench]
fn bench_hash_1000() -> u64 {
  var x: u64 = 0x9e3779b97f4a7c15
  for i in 0..1000 {
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9 +% (i as u64)
  }
  x
}

test "bench:inline_xor" {
  var acc: u64 = 1
  for i in 0..64 {
    acc = acc ^ ((i as u64) *% 31 +% 7)
  }
  let _ = acc
}
""",
            encoding="utf-8",
        )
        r = run_godel(["bench", "--time-ms", "40", "--warmup-ms", "10", str(bfile)])
        check(r.returncode == 0, f"godel bench failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        check("bench_hash_10" in r.stdout, f"missing bench_hash_10:\n{r.stdout}")
        check("bench_hash_1000" in r.stdout, f"missing bench_hash_1000:\n{r.stdout}")
        check("inline_xor" in r.stdout, f"missing inline_xor:\n{r.stdout}")
        check("[ok] Benchmarked 3 benchmark(s) natively" in r.stdout, f"missing footer:\n{r.stdout}")

        m10 = re.search(r"bench_hash_10\s+\d+\s+(\d+\.\d+)", r.stdout)
        m1000 = re.search(r"bench_hash_1000\s+\d+\s+(\d+\.\d+)", r.stdout)
        check(m10 is not None and m1000 is not None, f"could not parse ns/op:\n{r.stdout}")
        ns10 = float(m10.group(1))
        ns1000 = float(m1000.group(1))
        check(ns10 > 0.0 and ns1000 > 0.0, f"expected non-zero ns/op, got {ns10}, {ns1000}")
        check(
            ns1000 > ns10 * 10.0,
            f"expected bench_hash_1000 ({ns1000} ns) > 10x bench_hash_10 ({ns10} ns) — black_box anti-LICM check!",
        )

        # --filter + Cargo-green ANSI output
        r_flt = run_godel(
            ["bench", "--color", "always", "--filter", "hash_1000", "--time-ms", "20", "--warmup-ms", "5", str(bfile)]
        )
        check(r_flt.returncode == 0, f"filtered bench failed:\n{r_flt.stderr}")
        check("bench_hash_1000" in r_flt.stdout and "inline_xor" not in r_flt.stdout, f"filter failed:\n{r_flt.stdout}")
        check("\x1b[1;32m[ok]\x1b[0m" in r_flt.stdout, f"missing Cargo-green [ok] tag:\n{r_flt.stdout!r}")

        # Verify synthesize_bench_source_opts(..., json_mode=true) end-to-end
        with tempfile.TemporaryDirectory(prefix="_tmp_json_", dir=str(ROOT / "tests" / "dx_subcmds_test")) as ltd:
            json_driver = Path(ltd) / "gen_json_bench.gl"
            json_out_gl = Path(td) / "bench_json_prog.gl"
            json_driver.write_text(
                """module tests.dx_subcmds_test.tmp.gen_json_bench
import std.io
import std.text
import std.vec
import godelc.cli.bench

fn main() ! {IO, Alloc} {
  let src = Vec.from_slice("@[bench]\\nfn bench_mix() -> u64 {\\n  var x: u64 = 7\\n  for i in 0..50 { x = (x ^ (x >> 13)) *% 0xbf58476d1ce4e5b9 +% (i as u64) }\\n  x\\n}\\n".as_bytes())
  match synthesize_bench_source_opts(src, None, 5, 20, false, true) {
    Err(e) => {
      eprint_bytes(e[..])
      exit(1)
    }
    Ok((aug, _)) => {
      print_bytes(aug[..])
    }
  }
}
""",
                encoding="utf-8",
            )
            r_gen = run_godel(["run", "--backend", "a64", str(json_driver.relative_to(ROOT))])
            check(r_gen.returncode == 0, f"synthesize_bench_source_opts failed:\n{r_gen.stderr}")
            json_out_gl.write_text(r_gen.stdout, encoding="utf-8")
            r_jrun = run_godel(["run", "--backend", "a64", str(json_out_gl)])
            check(r_jrun.returncode == 0, f"json bench execution failed:\n{r_jrun.stderr}")
            parsed = json.loads(r_jrun.stdout.strip())
            check(parsed.get("ok") is True and parsed.get("count") == 1, f"bad json bench output: {parsed}")
            b0 = parsed["benchmarks"][0]
            check(b0["name"] == "bench_mix" and b0["iters"] > 0 and b0["ns_per_op"] > 0.0 and b0["ops_per_sec"] > 0, f"bad entry: {b0}")
        print(f"      PASS: bench_hash_10={ns10:.1f} ns/op, bench_hash_1000={ns1000:.1f} ns/op ({ns1000/ns10:.1f}x), Cargo-green + JSON verified")


def test_doc() -> None:
    print("[2/5] Testing `godel doc --html` (all std/*.gl) & `godel doc --check` (auto-wrap)...")
    std_files = sorted(glob.glob(str(ROOT / "std" / "*.gl")))
    check(len(std_files) >= 100, f"expected >= 100 std/*.gl files, found {len(std_files)}")
    with tempfile.TemporaryDirectory(prefix="dx3_doc_") as td:
        out_dir = Path(td) / "html_out"
        r_html = run_godel(["doc", "--html", "--out", str(out_dir), *std_files])
        check(r_html.returncode == 0, f"doc --html std/*.gl failed:\nSTDOUT:\n{r_html.stdout}\nSTDERR:\n{r_html.stderr}")
        index_html = out_dir / "index.html"
        check(index_html.exists() and index_html.stat().st_size > 100_000, "index.html missing or too small")
        html_txt = index_html.read_text(encoding="utf-8")
        check("std.hint" in html_txt and "black_box" in html_txt, "std.hint missing from HTML docs")
        # Ensure effect rows `! {Alloc | e}` are preserved and body `{` is stripped from sig-box
        sigs = [html.unescape(m) for m in re.findall(r'class="sig-box"[^>]*>(.*?)</', html_txt, re.S)]
        check(len(sigs) >= 5000, f"expected >=5000 signatures, got {len(sigs)}")
        check(
            any("fn black_box<a>(own x: a) -> a" == s for s in sigs),
            "clean Variant-1 signature for black_box missing",
        )
        check(
            any("! {Alloc | e}" in s for s in sigs),
            "effect row `! {Alloc | e}` was truncated in dochtml_find_sig_stop",
        )

        # Auto-wrap doc-tests in .gl (statements + bare expression + enclosing module)
        doc_gl = Path(td) / "doc_wrap.gl"
        doc_gl.write_text(
            """module doc_wrap

/// Compute `2 * x + 1`.
///
/// ```godel
/// let y = double_plus_one(20)
/// assert_eq(y, 41)
/// assert_ne(y, 40)
/// ```
///
/// Expression-only snippet:
/// ```godel
/// double_plus_one(5)
/// ```
///
/// Block with a `test` declaration:
/// ```godel
/// @[should_trap("division by zero")]
/// test "doc trap" {
///   let a: u64 = 1
///   let b: u64 = 0
///   let _ = a / b
/// }
/// ```
fn double_plus_one(x: u64) -> u64 = x *% 2 +% 1
""",
            encoding="utf-8",
        )
        r_chk = run_godel(["doc", "--check", "-v", str(doc_gl)])
        check(r_chk.returncode == 0, f"doc --check failed:\nSTDOUT:\n{r_chk.stdout}\nSTDERR:\n{r_chk.stderr}")
        check("3 doc-tests passed" in r_chk.stdout, f"expected 3 doc-tests passed:\n{r_chk.stdout}")

        # Auto-wrap doc-test importing std.hint in .md
        doc_md = Path(td) / "doc_hint.md"
        doc_md.write_text(
            """# Hint example

```godel
import std.hint
let v: u64 = black_box(123)
assert(v == 123)
```
""",
            encoding="utf-8",
        )
        r_md = run_godel(["doc", "--check", "-v", str(doc_md)])
        check(r_md.returncode == 0 and "1 doc-test passed" in r_md.stdout, f"md doc-test failed:\n{r_md.stdout}\n{r_md.stderr}")

        # Failing auto-wrapped doc-test must fail with exact file:line
        doc_bad = Path(td) / "doc_bad.gl"
        doc_bad.write_text(
            """module doc_bad

/// ```godel
/// let x = inc(4)
/// assert_eq(x, 99)
/// ```
fn inc(a: u64) -> u64 = a +% 1
""",
            encoding="utf-8",
        )
        r_bad = run_godel(["doc", "--check", str(doc_bad)])
        check(r_bad.returncode != 0, "expected failing doc-test to exit non-zero")
        check("doc_bad.gl:" in r_bad.stderr, f"expected doc_bad.gl:line in stderr:\n{r_bad.stderr}")
        print(f"      PASS: doc --html succeeded on all {len(std_files)} std/*.gl ({len(sigs)} decls); doc --check auto-wrap verified")


def test_first_class_test() -> None:
    print("[3/5] Testing `godel test` (assert_eq/assert_ne exact file:line + left/right + @[should_trap] wait4)...")
    with tempfile.TemporaryDirectory(prefix="dx3_test_") as td:
        t_ok = Path(td) / "pass_suite.gl"
        t_ok.write_text(
            """import std.slice
import std.vec

struct Pair: Data {
  a: u64
  b: u64
} deriving(Eq)

fn add(x: u64, y: u64) -> u64 = x +% y

test "asserts and borrows" {
  let v = Vec.new().push(1 as u64).push(2 as u64)
  assert_eq(v, Vec.new().push(1 as u64).push(2 as u64))
  assert_eq(v.len, 2)
  assert(add(2, 3) == 5)
  assert(add(2, 3) != 6)
  assert_ne("foo", "bar")
  let p1: Pair = { a: 1, b: 2 }
  let p2: Pair = { a: 1, b: 2 }
  assert_eq(p1, p2)
  assert(add(1, 2) == 3 and add(3, 4) == 7)
}

@[should_trap]
test "trap div zero" {
  let a: u64 = 7
  let b: u64 = 0
  let _ = a / b
}

@[should_trap("division by zero")]
test "trap div zero substring" {
  let a: u64 = 7
  let b: u64 = 0
  let _ = a / b
}

@[should_trap(expected = "index out of bounds")]
test "trap oob expected kw" {
  let v: Vec<u64> = Vec.new()
  let _ = v[0]
}
""",
            encoding="utf-8",
        )
        r_ok = run_godel(["test", "--no-cache", "-v", str(t_ok)])
        check(r_ok.returncode == 0, f"pass_suite failed:\nSTDOUT:\n{r_ok.stdout}\nSTDERR:\n{r_ok.stderr}")
        check("4 passed" in r_ok.stdout, f"expected 4 passed:\n{r_ok.stdout}")

        t_fail = Path(td) / "fail_suite.gl"
        t_fail.write_text(
            """fn add(x: u64, y: u64) -> u64 = x +% y

test "assert_eq mismatch" {
  let x = add(2, 2)
  assert_eq(x, 4)
  assert_eq(x, 5)
}

test "assert eq syntax mismatch" {
  let s = "hello"
  assert(s == "world")
}

test "assert_ne mismatch" {
  let z: u64 = 42
  assert_ne(z, 42)
}

@[should_trap("expected needle")]
test "trap wrong substring" {
  let a: u64 = 1
  let b: u64 = 0
  let _ = a / b
}

@[should_trap]
test "trap did not happen" {
  let a: u64 = 1 + 1
  assert_eq(a, 2)
}
""",
            encoding="utf-8",
        )
        r_fail = run_godel(["test", "--no-cache", str(t_fail)])
        check(r_fail.returncode != 0, "expected fail_suite to exit non-zero")
        err = r_fail.stderr
        # Line 6 is `assert_eq(x, 5)`, NOT line 3 (`test "assert_eq mismatch"`)
        check("fail_suite.gl:6: test \"assert_eq mismatch\"" in err, f"missing exact line 6:\n{err}")
        check("left: 4" in err and "right: 5" in err, f"missing left: 4 / right: 5:\n{err}")
        # Line 11 is `assert(s == "world")`, NOT line 9
        check("fail_suite.gl:11: test \"assert eq syntax mismatch\"" in err, f"missing exact line 11:\n{err}")
        check('left: "hello"' in err and 'right: "world"' in err, f"missing string left/right:\n{err}")
        # Line 16 is `assert_ne(z, 42)`
        check("fail_suite.gl:16: test \"assert_ne mismatch\"" in err, f"missing exact line 16:\n{err}")
        check("left == right" in err and "left: 42" in err and "right: 42" in err, f"missing assert_ne detail:\n{err}")
        # Substring mismatch & missing trap
        check('expected trap containing "expected needle", got "division by zero"' in err, f"missing trap mismatch:\n{err}")
        check("expected trap, but test completed without trapping" in err, f"missing non-trap failure:\n{err}")
        check("0 passed, 5 failed" in err, f"expected 0 passed, 5 failed:\n{err}")
        print("      PASS: exact file:line, left/right values, and forked wait4 @[should_trap] verified")


def test_asm() -> None:
    print("[4/5] Testing `godel asm` (clean `fn main:`, no `main_2`/rt clutter, exact `--fn` parity)...")
    with tempfile.TemporaryDirectory(prefix="dx3_asm_") as td:
        prog = Path(td) / "simple.gl"
        prog.write_text(
            """fn add_mul(a: u64, b: u64) -> u64 = (a +% b) *% 3

fn main() {
  let _ = add_mul(10, 20)
}
""",
            encoding="utf-8",
        )
        r_all = run_godel(["asm", str(prog)])
        check(r_all.returncode == 0, f"asm simple.gl failed:\n{r_all.stderr}")
        check("fn main:" in r_all.stdout, f"expected clean `fn main:` header:\n{r_all.stdout}")
        check("fn main_2:" not in r_all.stdout, f"internal `fn main_2:` leaked:\n{r_all.stdout}")
        check("fn rt." not in r_all.stdout, f"internal `fn rt.` stub leaked:\n{r_all.stdout}")

        r_main = run_godel(["asm", "--fn", "main", str(prog)])
        check(r_main.returncode == 0, f"asm --fn main failed:\n{r_main.stderr}")
        check("fn main:" in r_main.stdout and "fn main_2:" not in r_main.stdout, f"bad --fn main:\n{r_main.stdout}")
        check("b       <main_2>" not in r_main.stdout, f"wrapper trampoline shown for --fn main:\n{r_main.stdout}")

        # Exact parity check on examples/chacha20.gl
        r_cc_all = run_godel(["asm", "examples/chacha20.gl"])
        check(r_cc_all.returncode == 0, f"asm chacha20 failed:\n{r_cc_all.stderr}")
        r_cc_qr = run_godel(["asm", "--fn", "qr", "examples/chacha20.gl"])
        check(r_cc_qr.returncode == 0, f"asm --fn qr failed:\n{r_cc_qr.stderr}")
        lines = r_cc_all.stdout.splitlines()
        s_idx = next(i for i, ln in enumerate(lines) if ln.startswith("fn qr:"))
        e_idx = s_idx + 1
        while e_idx < len(lines) and not lines[e_idx].startswith("fn "):
            e_idx += 1
        expected_qr = "\n".join(lines[s_idx:e_idx]).strip()
        check(r_cc_qr.stdout.strip() == expected_qr, "asm --fn qr parity mismatch on chacha20.gl")
        print("      PASS: `fn main:` clean, `main_2`/`rt.*` hidden, `--fn` exact parity verified")


def test_audit() -> None:
    print("[5/5] Testing `godel audit` (`error[prove]:` routed to stderr, clean stdout scorecard)...")
    with tempfile.TemporaryDirectory(prefix="dx3_audit_") as td:
        bad = Path(td) / "bad_proof.gl"
        bad.write_text(
            """// Variant-1 comment line
fn bad_inc(x: u64) -> u64
  ensures result == x + 1
{
  x
}
""",
            encoding="utf-8",
        )
        r_bad = run_godel(["audit", str(bad)])
        check(r_bad.returncode == 0, f"non-strict audit unexpectedly exited {r_bad.returncode}:\n{r_bad.stderr}")
        check("error[prove]:" not in r_bad.stdout, f"error[prove]: leaked to stdout!\nSTDOUT:\n{r_bad.stdout}")
        check("error[prove]:" in r_bad.stderr, f"error[prove]: missing from stderr!\nSTDERR:\n{r_bad.stderr}")
        check("audit  " in r_bad.stdout and "1 refuted" in r_bad.stdout, f"scorecard missing from stdout:\n{r_bad.stdout}")

        r_strict = run_godel(["audit", "--strict", str(bad)])
        check(r_strict.returncode == 1, f"strict audit expected exit 1, got {r_strict.returncode}")
        check("error[prove]:" not in r_strict.stdout and "error[prove]:" in r_strict.stderr, "strict stderr routing failed")

        r_json = run_godel(["audit", "--json", str(bad)])
        check(r_json.returncode == 0, f"audit --json failed: {r_json.stderr}")
        jdata = json.loads(r_json.stdout)
        check(jdata["proofs"]["refuted"] == 1 and r_json.stderr == "", f"bad json/stderr: {jdata}, err={r_json.stderr!r}")

        r_clean = run_godel(["audit", "--strict", "std/hint.gl"])
        check(r_clean.returncode == 0, f"audit std/hint.gl failed:\n{r_clean.stdout}\n{r_clean.stderr}")
        check("[ok] clean" in r_clean.stdout and r_clean.stderr == "", f"unexpected clean audit output:\nOUT:{r_clean.stdout}\nERR:{r_clean.stderr}")
        print("      PASS: audit stderr routing, --strict, --json, and std/hint.gl clean audit verified")


def main() -> int:
    print(f"=== DX_3_SUBCMDS_TEST End-to-End Suite ({GODEL}) ===")
    test_bench()
    test_doc()
    test_first_class_test()
    test_asm()
    test_audit()
    print("=== ALL 5 DX_3_SUBCMDS_TEST SUITES PASSED 100% ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
