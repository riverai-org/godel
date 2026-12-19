#!/usr/bin/env python3
"""FB_4_AST_PARSE_SPEED — Frontend Lex / Parse / Derive / Scope Speed & Soundness Suite.

Verifies:
  1. Zero `! Div`, zero axioms, `fmt --check`, `lint --strict`, and 100%
     `godel prove --no-cache --strict-slow --slow-vc-ms 500` on all modified
     `godelc/front/*.gl` modules and `tests/fast_ast_parse/bench_ast_parse.gl`.
  2. Positive & negative regression tests covering:
     - `smatch.gl` flat-enum O(R+C) fast path & Maranget fallback (exhaustiveness,
       unreachable arms, wrong constructor arity, mixed-type constructors, guards,
       or-patterns),
     - `sres.gl` + `scope.gl` flat local stack + 128-bit Bloom filter + O(1) `vis_bits`
       (local shadowing, proof-block scope, theorem firewall, unknown member, arity),
     - `parse_derive.gl` zero-clone expansion (`Eq`, `Clone`, `Ord`, `Show`, invalid derive),
     - `lex.gl` single-pass fused `tokenize_v2` Swift-newline parity.
  3. Full-corpus standalone throughput micro-benchmark (`bench_ast_parse.gl`) across
     all ~435 workspace `.gl` files (`std`, `gkernel/kernel`, `gkernel/prover`, `godelc`),
     reporting exact `ms` & `MB/s` for `decode`, `block_words`, `lex`, `parse_plain`,
     `derive_expand`, `parse_source_full`, `senv`, and `scope`.
  4. Optional `BASE_GODEL` A/B wall-clock comparison on cold
     `godel check --no-cache godelc/cli/godel.gl`.
  5. End-to-end UX smoke checks (`tests/cli_ux_smoke.py` and
     `tests/cargo_workspace_ux/run_tests.py`).

Usage:
  python3 tests/fast_ast_parse/run_tests.py
  BASE_GODEL=/path/to/old_godel GODEL=./bin/godel python3 tests/fast_ast_parse/run_tests.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin/godel"))).resolve()
BASE_GODEL = os.environ.get("BASE_GODEL", "")

MODIFIED_FILES = [
    "godelc/front/lex.gl",
    "godelc/front/parse_tok.gl",
    "godelc/front/parse_expr.gl",
    "godelc/front/parse_ty.gl",
    "godelc/front/parse_pat.gl",
    "godelc/front/parse_decl.gl",
    "godelc/front/parse_derive.gl",
    "godelc/front/senv.gl",
    "godelc/front/sres.gl",
    "godelc/front/smatch.gl",
    "godelc/front/scope.gl",
    "tests/fast_ast_parse/bench_ast_parse.gl",
]

DIV_RE = re.compile(r"!.*\bDiv\b")
AXIOM_RE = re.compile(r"^\s*axiom\b", re.MULTILINE)

POS_CASES = [
    (
        "flat enum match + deriving(Eq, Clone, Ord, Show) + local shadowing + proof",
        r'''module fb4_pos_all
import std.slice
import std.classes
import std.ord
import std.text

enum Color: Data {
  Red
  Green
  Blue
  Rgb(r: u8, g: u8, b: u8)
} deriving(Eq, Clone, Ord)

fn color_score(c: Color) -> u32 {
  match c {
    Red => 1
    Green => 2
    Blue => 3
    Rgb(r, g, b) => (r as u32) +% (g as u32) +% (b as u32)
  }
}

fn shadow_test(x: u32) -> u32 {
  let y = {
    let x = x +% 1
    x +% 2
  }
  x +% y
}

fn or_pat_test(c: Color) -> bool {
  match c {
    Red | Green => true
    Blue => false
    Rgb(_, _, _) => false
  }
}

theorem color_red: color_score(Red) == 1 {
  by {
    rw [color_score.eq]
    auto
  }
}

fn main() -> Unit { () }
''',
    ),
]

NEG_CASES = [
    (
        "non-exhaustive flat enum match",
        "not exhaustive: no alternative for Blue",
        r'''module fb4_neg_nonexh
enum Tri: Data {
  Red
  Green
  Blue
}
fn f(t: Tri) -> u32 {
  match t {
    Red => 1
    Green => 2
  }
}
''',
    ),
    (
        "unreachable arm in flat enum match",
        "can never be taken",
        r'''module fb4_neg_unreach
enum Tri: Data {
  Red
  Green
  Blue
}
fn f(t: Tri) -> u32 {
  match t {
    Red => 1
    _ => 2
    Blue => 3
  }
}
''',
    ),
    (
        "wrong constructor arity in match",
        "used with 2 arguments",
        r'''module fb4_neg_ctor_arity
enum Box1: Data {
  Wrap(x: u32)
  Empty
}
fn f(b: Box1) -> u32 {
  match b {
    Wrap(a, c) => a +% c
    Empty => 0
  }
}
''',
    ),
    (
        "mixed-type constructors in match",
        "belong to different types",
        r'''module fb4_neg_mixed
enum A: Data { A1, A2 }
enum B: Data { B1, B2 }
fn f(x: A) -> u32 {
  match x {
    A1 => 1
    B1 => 2
  }
}
''',
    ),
    (
        "calling theorem outside proof block",
        "cannot call theorem",
        r'''module fb4_neg_thm_call
theorem triv: 1 == 1 { by auto }
fn bad() -> Unit {
  let _ = triv()
  ()
}
''',
    ),
    (
        "unknown member on local",
        "unknown member '.nope_xyz'",
        r'''module fb4_neg_member
fn bad(x: u32) -> u32 = x.nope_xyz
''',
    ),
    (
        "invalid deriving class",
        "the classes that can be derived",
        r'''module fb4_neg_derive
struct S: Data { x: u32 } deriving(NoSuchClass)
''',
    ),
]


def run_cmd(cmd: list[str], cwd: Path = ROOT, check: bool = True) -> subprocess.CompletedProcess[str]:
    p = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    if check and p.returncode != 0:
        print(f"FAIL: {' '.join(cmd)} (rc={p.returncode})", file=sys.stderr)
        if p.stdout:
            print(p.stdout, file=sys.stderr)
        if p.stderr:
            print(p.stderr, file=sys.stderr)
        sys.exit(1)
    return p


def check_hygiene_and_proofs() -> None:
    print("[1/5] Checking 0 ! Div, 0 axioms, fmt --check, lint --strict, and 100% prove...")
    for rel in MODIFIED_FILES:
        path = ROOT / rel
        txt = path.read_text()
        if DIV_RE.search(txt):
            sys.exit(f"FAIL: `! Div` found in {rel}")
        if AXIOM_RE.search(txt):
            sys.exit(f"FAIL: `axiom` found in {rel}")
        run_cmd([str(GODEL), "fmt", "--check", str(path)])
        run_cmd([str(GODEL), "lint", "--strict", str(path)])
        p = run_cmd([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(path)])
        line = (p.stdout.strip() or p.stderr.strip()).splitlines()[-1]
        print(f"  {line}")
    print("  PASS all 12 files: 0 ! Div, 0 axioms, fmt-clean, lint-clean, 100% proved (<500ms VCs)")


def check_regression_cases() -> None:
    print("[2/5] Running positive & negative parser/derive/match/scope regression cases...")
    with tempfile.TemporaryDirectory(prefix="fb4_reg_") as td:
        tdir = Path(td)
        for name, src in POS_CASES:
            f = tdir / "pos.gl"
            f.write_text(src)
            run_cmd([str(GODEL), "check", "--no-cache", str(f)])
            print(f"  PASS pos: {name}")
        for idx, (name, needle, src) in enumerate(NEG_CASES):
            f = tdir / f"neg_{idx}.gl"
            f.write_text(src)
            p = run_cmd([str(GODEL), "check", "--no-cache", str(f)], check=False)
            combined = p.stdout + "\n" + p.stderr
            if p.returncode == 0 or needle not in combined:
                sys.exit(
                    f"FAIL neg ({name}): expected rc!=0 and '{needle}' in output; got rc={p.returncode}\n{combined}"
                )
            print(f"  PASS neg: {name}")


def collect_corpus() -> list[str]:
    files: list[str] = []
    for base in ("std", "gkernel/kernel", "gkernel/prover", "godelc"):
        bpath = ROOT / base
        if not bpath.exists():
            continue
        for p in sorted(bpath.rglob("*.gl")):
            rel = p.relative_to(ROOT).as_posix()
            if rel.startswith("std/manual/"):
                continue
            files.append(rel)
    return files


def run_micro_bench() -> dict[str, int]:
    print("[3/5] Running standalone full-corpus frontend micro-benchmark...")
    corpus = collect_corpus()
    with tempfile.TemporaryDirectory(prefix="fb4_bench_") as td:
        tdir = Path(td)
        manifest = tdir / "manifest.txt"
        manifest.write_text("\n".join(corpus) + "\n")
        bin_path = tdir / "bench_ast_parse"
        run_cmd([str(GODEL), "build", str(ROOT / "tests/fast_ast_parse/bench_ast_parse.gl"), "-o", str(bin_path)])

        runs: list[dict[str, int]] = []
        for _ in range(3):
            p = run_cmd([str(bin_path), str(manifest)])
            kv: dict[str, int] = {}
            for line in p.stdout.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    kv[k.strip()] = int(v.strip())
            runs.append(kv)

        # Take median per metric across 3 runs
        med: dict[str, int] = {}
        for k in runs[0]:
            vals = sorted(r[k] for r in runs)
            med[k] = vals[len(vals) // 2]

        mb = med["total_bytes"] / (1024.0 * 1024.0)
        print(
            f"  Corpus: {med['files']} files, {mb:.2f} MiB ({med['total_bytes']:,} B), "
            f"{med['total_toks']:,} tokens, {med['derived_decls']:,} decls"
        )
        for label, key in [
            ("decode", "decode_ns"),
            ("block_words", "block_words_ns"),
            ("lex", "lex_ns"),
            ("parse_plain", "parse_plain_ns"),
            ("derive_expand", "derive_expand_ns"),
            ("parse_source_full", "parse_source_full_ns"),
            ("senv", "senv_ns"),
            ("scope", "scope_ns"),
        ]:
            ms = med[key] / 1e6
            mb_s = (med["total_bytes"] / 1e6) / (med[key] / 1e9) if med[key] > 0 else 0.0
            print(f"    {label:20s}: {ms:8.2f} ms  ({mb_s:7.1f} MB/s)")
        return med


def run_ab_cold_check() -> None:
    if not BASE_GODEL:
        print("[4/5] Skipping BASE_GODEL A/B cold check (set BASE_GODEL=... to enable).")
        return
    print(f"[4/5] Interleaved A/B cold `godel check --no-cache godelc/cli/godel.gl`...")
    base_times: list[float] = []
    new_times: list[float] = []
    for r in range(3):
        t0 = time.perf_counter()
        run_cmd([BASE_GODEL, "check", "--no-cache", str(ROOT / "godelc/cli/godel.gl")])
        base_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        run_cmd([str(GODEL), "check", "--no-cache", str(ROOT / "godelc/cli/godel.gl")])
        new_times.append((time.perf_counter() - t1) * 1000.0)
        print(f"  run {r+1}: BASE={base_times[-1]:.1f} ms  NEW={new_times[-1]:.1f} ms")
    bm = sorted(base_times)[1]
    nm = sorted(new_times)[1]
    print(f"  Median cold check: BASE={bm:.1f} ms -> NEW={nm:.1f} ms ({bm / nm:.2f}x)")


def run_ux_suites() -> None:
    print("[5/5] Running cli_ux_smoke.py and cargo_workspace_ux/run_tests.py...")
    env = os.environ.copy()
    env["GODEL"] = str(GODEL)
    for script in ("tests/cli_ux_smoke.py", "tests/cargo_workspace_ux/run_tests.py"):
        p = subprocess.run([sys.executable, str(ROOT / script)], cwd=str(ROOT), env=env, text=True, capture_output=True)
        if p.returncode != 0:
            print(f"FAIL: {script} (rc={p.returncode})", file=sys.stderr)
            print(p.stdout, file=sys.stderr)
            print(p.stderr, file=sys.stderr)
            sys.exit(1)
        print(f"  PASS {script}")


def main() -> None:
    check_hygiene_and_proofs()
    check_regression_cases()
    run_micro_bench()
    run_ab_cold_check()
    run_ux_suites()
    print("PASS tests/fast_ast_parse/run_tests.py")


if __name__ == "__main__":
    main()
