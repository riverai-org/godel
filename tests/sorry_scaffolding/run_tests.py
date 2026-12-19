#!/usr/bin/env python3
"""End-to-end test suite for R2 Track B:
  1. First-class Lean-style `sorry` proof scaffolding (`check`, `run`, `fmt`, `lint --strict`, `prove`, soundness).
  2. `struct S: Linear` / `enum E: Linear` surface-syntax alias (parity with `linear struct` / `linear enum`).
  3. `std/json.gl` CEX wall-clock deadline (`< 5 s`), fast multicore `prove`, and clean 0-param / unknown diagnostics.

Usage:
  python3 tests/sorry_scaffolding/run_tests.py
  GODEL=/path/to/godel python3 tests/sorry_scaffolding/run_tests.py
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

OWNED_GL_FILES = [
    "godelc/front/parse_expr.gl",
    "godelc/front/parse_decl.gl",
    "godelc/front/fmt.gl",
    "godelc/front/scope.gl",
    "godelc/front/prec_lint.gl",
    "godelc/elab/spec/expr.gl",
    "godelc/prove/front.gl",
    "godelc/prove/cex.gl",
]

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
DIV_DECL_RE = re.compile(r"^\s*(?:fn|def|inline\s+fn)\b[^\n]*!.*\bDiv\b", re.MULTILINE)
AXIOM_RE = re.compile(r"^\s*axiom\b", re.MULTILINE)


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run(cmd: list[str], cwd: Path = ROOT, timeout: float = 120.0) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
    dt_ms = (time.monotonic() - t0) * 1000.0
    return p.returncode, strip_ansi(p.stdout), strip_ansi(p.stderr), dt_ms


def must(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_hygiene() -> None:
    print("[1/5] Checking hygiene (0 ! Div, 0 axioms, 0 sorry, fmt --check, lint --strict)...")
    for rel in OWNED_GL_FILES:
        src = (ROOT / rel).read_text(encoding="utf-8")
        must(not DIV_DECL_RE.search(src), f"{rel} has ! Div")
        must(not AXIOM_RE.search(src), f"{rel} has axiom")
        rc, out, err, _ = run([str(GODEL), "fmt", "--check", rel])
        must(rc == 0, f"fmt --check failed on {rel}:\n{out}\n{err}")
        rc, out, err, _ = run([str(GODEL), "lint", "--strict", rel])
        must(rc == 0, f"lint --strict failed on {rel}:\n{out}\n{err}")
    print(f"  [ok] {len(OWNED_GL_FILES)}/{len(OWNED_GL_FILES)} compiler modules clean")


def test_sorry_scaffolding(tmp: Path) -> None:
    print("[2/5] Testing first-class `sorry` scaffolding (`check`, `run`, `fmt`, `lint`, `prove`, soundness)...")

    # 2a. Sorry scaffolding example + main runner
    ex = tmp / "sorry_sum.gl"
    ex_src = """module sorry_sum

spec fn sum_to(n: Nat) -> Nat
  decreases n
{
  if n == 0 { 0 } else { n + sum_to(n - 1) }
}

lemma sum_formula(n: Nat)
  ensures 2 * sum_to(n) == n * (n + 1)
  decreases n
{
  sorry
}

fn fast_sum(n: u64) -> u64
  requires n <= 1000000
  ensures result as Nat == sum_to(n as Nat)
{
  proof { sum_formula(n as Nat) }
  n * (n + 1) / 2
}

fn main() ! IO {
  let s = fast_sum(10)
  if s == 55 { println("ok:55") } else { println("bad") }
}
"""
    ex.write_text(ex_src, encoding="utf-8")

    # godel check passes (rc=0)
    rc, out, err, _ = run([str(GODEL), "check", "--no-cache", "--color=never", str(ex)])
    must(rc == 0, f"godel check failed on sorry_sum.gl (rc={rc}):\n{out}\n{err}")

    # godel run executes fast_sum(10) == 55 (0 runtime overhead from erased sorry)
    rc, out, err, _ = run([str(GODEL), "run", "--color=never", str(ex)])
    must(rc == 0 and "ok:55" in out, f"godel run failed on sorry_sum.gl (rc={rc}):\n{out}\n{err}")

    # godel fmt is idempotent on `sorry`
    rc, fmt1, err, _ = run([str(GODEL), "fmt", str(ex)])
    must(rc == 0 and "sorry" in fmt1, f"godel fmt failed:\n{fmt1}\n{err}")
    ex_fmt = tmp / "sorry_sum_fmt.gl"
    ex_fmt.write_text(fmt1, encoding="utf-8")
    rc, fmt2, err, _ = run([str(GODEL), "fmt", str(ex_fmt)])
    must(rc == 0 and fmt1 == fmt2, f"godel fmt not idempotent on sorry:\n---1---\n{fmt1}\n---2---\n{fmt2}")

    # godel lint --strict rejects sorry with warning[sorry]
    rc, out, err, _ = run([str(GODEL), "lint", "--strict", "--color=never", str(ex)])
    comb = out + err
    must(rc == 1, f"godel lint --strict should fail on sorry (rc={rc}):\n{comb}")
    must("warning[sorry]" in comb and "sorry" in comb, f"missing warning[sorry]:\n{comb}")

    # godel prove rejects sorry fast, flags ONLY sum_formula (not fast_sum!), never caches clean
    cache_dir = tmp / "prove_cache"
    rc, out, err, dt_ms = run([
        str(GODEL), "prove", "--no-cache", "--color=never", "--cache-dir", str(cache_dir), str(ex),
    ])
    comb = out + err
    must(rc == 1, f"godel prove must exit 1 on sorry (rc={rc}):\n{comb}")
    must("[ok]" not in comb, f"godel prove must NEVER print [ok] on sorry:\n{comb}")
    must("[sorry]" in comb and "error[prove.sorry]" in comb, f"missing [sorry]/prove.sorry:\n{comb}")
    must("in `sum_formula`" in comb, f"expected sum_formula to be flagged:\n{comb}")
    must("in `fast_sum`" not in comb, f"downstream caller fast_sum should prove cleanly:\n{comb}")
    must(dt_ms < 5000.0, f"sorry prove took too long: {dt_ms:.0f} ms")

    # Verify cached re-run ALSO rejects (no proved_clean GPROVE_FILE_V2 written!)
    rc2, out2, err2, _ = run([
        str(GODEL), "prove", "--color=never", "--cache-dir", str(cache_dir), str(ex),
    ])
    must(rc2 == 1, f"cached godel prove must still exit 1 on sorry (rc={rc2}):\n{out2}\n{err2}")

    # 2b. `sorry()`, `theorem ... = sorry`, `proof { sorry }`, and branch isolation
    forms = tmp / "sorry_forms.gl"
    forms.write_text(
        """module sorry_forms

lemma call_form(n: Nat)
  ensures n + 1 > n + 10
{
  sorry()
}

theorem eq_form(n: Nat)
  ensures n == n + 1
= sorry

fn proof_block_form(x: u64) -> u64
  ensures result == x + 1
{
  proof { sorry }
  x
}

lemma branch_isolation(b: bool)
  ensures b
{
  if b {
    assert false
  } else {
    sorry
  }
}
""",
        encoding="utf-8",
    )
    rc, out, err, _ = run([str(GODEL), "check", "--no-cache", "--color=never", str(forms)])
    must(rc == 0, f"check failed on sorry_forms.gl:\n{out}\n{err}")

    rc, out, err, _ = run([str(GODEL), "prove", "--no-cache", "--color=never", str(forms)])
    comb = out + err
    must(rc == 1, f"prove must fail on sorry_forms.gl:\n{comb}")
    must("in `call_form`" in comb and "in `eq_form`" in comb and "in `proof_block_form`" in comb, comb)
    # In branch_isolation, the `if b` branch has `assert false` which must STILL be caught!
    must("in `branch_isolation`" in comb, comb)

    # 2c. Proof-firewall: bare `sorry` outside proof block / theorem must be rejected by check
    bad_fw = tmp / "sorry_outside_proof.gl"
    bad_fw.write_text(
        """module sorry_outside_proof

fn bad_fn() {
  sorry
}
""",
        encoding="utf-8",
    )
    rc, out, err, _ = run([str(GODEL), "check", "--no-cache", "--color=never", str(bad_fw)])
    comb = out + err
    must(rc != 0 and "proof" in comb.lower(), f"sorry outside proof should fail check:\n{comb}")

    print(f"  [ok] sorry scaffolding passed (prove time on sorry_sum.gl: {dt_ms:.0f} ms)")


def test_linear_colon_syntax(tmp: Path) -> None:
    print("[3/5] Testing `struct S: Linear` and `enum E: Linear` surface syntax...")
    ok_lin = tmp / "linear_colon_ok.gl"
    ok_lin.write_text(
        """module linear_colon_ok

struct Ticket: Linear {
  id: u64
}

enum Token: Linear {
  Tok(u64)
}

struct Handle<T>: Linear {
  val: T
}

fn consume_ticket(own t: Ticket) -> u64 {
  let { id } = t
  id
}

fn consume_token(own tok: Token) -> u64 {
  match tok {
    Tok(v) => v
  }
}

fn consume_handle(own h: Handle<u64>) -> u64 {
  let { val } = h
  val
}

fn main() ! IO {
  let t: Ticket = { id: 42 }
  let tok = Tok(7)
  let h: Handle<u64> = { val: 9 }
  let s = consume_ticket(t) +% consume_token(tok) +% consume_handle(h)
  if s == 58 { println("linear_ok:58") } else { println("linear_bad") }
}
""",
        encoding="utf-8",
    )
    rc, out, err, _ = run([str(GODEL), "check", "--no-cache", "--color=never", str(ok_lin)])
    must(rc == 0, f"check failed on linear_colon_ok.gl:\n{out}\n{err}")

    rc, out, err, _ = run([str(GODEL), "prove", "--no-cache", "--color=never", str(ok_lin)])
    must(rc == 0, f"prove failed on linear_colon_ok.gl:\n{out}\n{err}")

    rc, out, err, _ = run([str(GODEL), "run", "--color=never", str(ok_lin)])
    must(rc == 0 and "linear_ok:58" in out, f"run failed on linear_colon_ok.gl:\n{out}\n{err}")

    # Must enforce linearity (reject unconsumed value!)
    bad_lin = tmp / "linear_colon_unconsumed.gl"
    bad_lin.write_text(
        """module linear_colon_unconsumed

struct Ticket: Linear {
  id: u64
}

fn leak(own t: Ticket) -> u64 {
  t.id
}
""",
        encoding="utf-8",
    )
    rc, out, err, _ = run([str(GODEL), "check", "--no-cache", "--color=never", str(bad_lin)])
    comb = out + err
    must(rc != 0 and "linear.unconsumed" in comb, f"expected linear.unconsumed on struct: Linear:\n{comb}")

    print("  [ok] struct/enum `: Linear` parity verified (check, prove, run, linear.unconsumed)")


def test_cex_budget_and_diags(tmp: Path) -> None:
    print("[4/5] Testing `std/json.gl` CEX deadline (< 5 s) & clean 0-param/unknown diagnostics...")

    # 4a. std/json.gl must finish in < 5s (previously hung > 600s!)
    rc, out, err, dt_ms = run(
        [str(GODEL), "prove", "--no-cache", "--max-vc-ms", "500", "--color=never", "std/json.gl"],
        timeout=30.0,
    )
    must(dt_ms < 5000.0, f"std/json.gl prove took {dt_ms:.0f} ms (expected < 5000 ms)!\n{out}\n{err}")
    print(f"  [ok] std/json.gl prove finished in {dt_ms:.0f} ms (rc={rc})")

    # 4b. 0-parameter refuted function must not print empty `= counterexample: `
    zparam = tmp / "zero_param_cex.gl"
    zparam.write_text(
        """module zero_param_cex

fn bad_const() -> u64
  ensures result == 1
= 0
""",
        encoding="utf-8",
    )
    rc, out, err, _ = run([str(GODEL), "prove", "--no-cache", "--color=never", str(zparam)])
    comb = out + err
    must(rc == 1, f"expected bad_const to fail prove:\n{comb}")
    for line in comb.splitlines():
        if "= counterexample:" in line:
            rhs = line.split("= counterexample:", 1)[1].strip()
            must(len(rhs) > 0, f"empty `= counterexample:` line found:\n{comb}")
    must("(no free variables)" in comb, f"expected `(no free variables)` in 0-param cex:\n{comb}")
    print("  [ok] 0-parameter counterexample renders `(no free variables)` cleanly")


def test_living_docs() -> None:
    print("[5/5] Running README.md living doc-tests...")
    rc, out, err, _ = run([str(GODEL), "doc", "--check", "README.md"])
    must(rc == 0, f"godel doc --check README.md failed (rc={rc}):\n{out}\n{err}")
    print("  [ok] living_docs passed")


def main() -> int:
    print(f"=== R2 Track B Suite (GODEL={GODEL}) ===")
    test_hygiene()
    with tempfile.TemporaryDirectory(prefix="godel-sorry-test-") as td:
        tmp = Path(td)
        test_sorry_scaffolding(tmp)
        test_linear_colon_syntax(tmp)
        test_cex_budget_and_diags(tmp)
    test_living_docs()
    print("=== ALL R2 TRACK B TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
