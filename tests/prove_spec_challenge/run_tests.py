#!/usr/bin/env python3
"""PROVE_SPEC_CHALLENGE — Two-Tier Spec Sanity & AST-Mutation Spec-Gap Challenger Suite.

Verifies:
  1. Hygiene (`0 ! Div`, `0` axioms, `0` `sorry`, 10-stage layout, `fmt --check`,
     `lint --strict`) and 100% formal verification (`prove --no-cache --strict-slow
     --slow-vc-ms 500`) on `godelc/prove/spec_challenge.gl`.
  2. Tier 1 — Fast Spec Sanity (`< 1-2 ms`/fn):
     - Check 1A (`error[prove.vacuous-requires]`): catches `slice_window` with
       `requires lo < hi and hi < lo + 1`, while exempting explicit refutation
       lemmas (`ensures false`).
     - Check 1B (`warning[prove.trivial-ensures]`): catches `ensures result >= 0`
       on `u32` return without inspecting body.
     - Check 1C (`warning[prove.ensures-ignores-result]`): catches `ensures x >= 0`
       on pure non-`Unit` function `fn f(x: u32) -> u32`, while NOT flagging
       `mut`-parameter functions or effectful `Unit` functions (`fn f() ! {IO}`).
  3. Tier 2 — Deep AST-Mutation Spec-Gap Challenger (`--challenge` & `@[complete_spec]`):
     - `README.md` `clamp` with weak `ensures inside: lo <= result and result <= hi`:
       caught with surviving mutants (`note[spec.weak]`), exact span, valid
       distinguishing input `(x, lo, hi)`, `original returns != mutant returns`
       both inside `[lo, hi]`, AND equivalent mutants (`<` -> `<=`, `>` -> `>=`)
       suppressed in Step 1 (`mutants_equivalent >= 2`).
     - Windowed `clamp` (`lo == 1`, `hi == 9`, `x == 5`): verifies concrete witness
       `x = 5, lo = 1, hi = 9` with `original returns 5, mutant returns 1`.
     - Weak `clamp` under `@[complete_spec]` -> `error[spec.incomplete]` (`rc == 1`).
     - Strengthened `clamp` (`inside` + `low` + `high` + `mid`) under `@[complete_spec]`
       -> `0` surviving mutants, `mutants_equivalent >= 2`, `mutants_killed >= 10` (`rc == 0`).
     - Arithmetic/constant perturbation (`+` -> `-`, `1` -> `0`) weak vs complete,
       and `max_u32` equivalent `>` -> `>=` suppression.
  4. Workspace Zero-False-Positive Audit across representative `std/` and `godelc/`
     modules (`0` false `vacuous-requires` errors; `main` in `godel.gl` not flagged).

Usage:
  python3 tests/prove_spec_challenge/run_tests.py
  GODEL=/path/to/godel python3 tests/prove_spec_challenge/run_tests.py
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_GODEL = ROOT / "bin/godel_test" if (ROOT / "bin/godel_test").exists() else ROOT / "bin/godel"
GODEL = Path(os.environ.get("GODEL", str(_DEFAULT_GODEL))).resolve()

SPEC_MOD = "godelc/prove/spec_challenge.gl"
DRIVER_SRC = "tests/prove_spec_challenge/spec_driver.gl"

DIV_DECL_RE = re.compile(r"^\s*(?:fn|def|inline\s+fn)\b[^\n]*!.*\bDiv\b", re.MULTILINE)
AXIOM_RE = re.compile(r"^\s*axiom\b", re.MULTILINE)
SORRY_RE = re.compile(r"\bsorry\b")

AUDIT_MODULES = [
    "std/seq.gl",
    "std/text.gl",
    "std/bits.gl",
    "std/chacha20.gl",
    "std/lz4.gl",
    "godelc/prove/ir.gl",
    "godelc/prove/vc.gl",
    "godelc/prove/par.gl",
    "godelc/prove/spec_challenge.gl",
    "godelc/cli/godel.gl",
]


def run(cmd, cwd=ROOT, check=False):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check)


def must_contain(label: str, text: str, needles: list[str], forbidden: list[str] | None = None):
    for nd in needles:
        if nd not in text:
            raise AssertionError(f"[{label}] expected substring {nd!r} not found in:\n{text}")
    for fb in (forbidden or []):
        if fb in text:
            raise AssertionError(f"[{label}] forbidden substring {fb!r} found in:\n{text}")


def test_hygiene_and_prove():
    print("[1/5] Checking hygiene, stage layout, fmt, lint --strict, and 100% prove...")
    rs = run([sys.executable, "scripts/reorganize_godelc_stages.py", "--check"])
    if rs.returncode != 0:
        raise AssertionError(f"reorganize_godelc_stages.py --check failed:\n{rs.stdout}\n{rs.stderr}")

    src = (ROOT / SPEC_MOD).read_text()
    if DIV_DECL_RE.search(src):
        raise AssertionError(f"{SPEC_MOD} contains ! Div declaration")
    if AXIOM_RE.search(src):
        raise AssertionError(f"{SPEC_MOD} contains axiom declaration")
    if SORRY_RE.search(src):
        raise AssertionError(f"{SPEC_MOD} contains sorry")

    rf = run([str(GODEL), "fmt", "--check", SPEC_MOD])
    if rf.returncode != 0:
        raise AssertionError(f"fmt --check failed on {SPEC_MOD}:\n{rf.stdout}\n{rf.stderr}")

    rl = run([str(GODEL), "lint", "--strict", SPEC_MOD])
    if rl.returncode != 0:
        raise AssertionError(f"lint --strict failed on {SPEC_MOD}:\n{rl.stdout}\n{rl.stderr}")

    rp = run([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", SPEC_MOD])
    if rp.returncode != 0:
        raise AssertionError(f"prove failed on {SPEC_MOD}:\n{rp.stdout}\n{rp.stderr}")
    print(f"  [ok] {SPEC_MOD}: {rp.stdout.strip()}")


def build_driver(tmp: Path) -> Path:
    print("[2/5] Building native spec_driver test harness...")
    drv = tmp / "spec_driver"
    rb = run([str(GODEL), "build", "--path", ".", "-o", str(drv), DRIVER_SRC])
    if rb.returncode != 0:
        raise AssertionError(f"building {DRIVER_SRC} failed:\n{rb.stdout}\n{rb.stderr}")
    print(f"  [ok] built {drv.name}")
    return drv


def test_tier1_spec_sanity(drv: Path, tmp: Path):
    print("[3/5] Testing Tier-1 Fast Spec Sanity (1A vacuous, 1B trivial, 1C ignores-result)...")
    f = tmp / "tier1_cases.gl"
    f.write_text(
        """module tier1_cases
import std.io

// 1A: Vacuous requires (unsatisfiable integer interval)
fn slice_window(buf: Slice<u8>, lo: usize, hi: usize) -> usize
  requires lo < hi and hi < lo + 1
  ensures result <= buf.len
{
  lo
}

// 1A exempt: explicit refutation lemma (ensures false)
lemma refutation_u32(x: u32)
  requires x < 0
  ensures false
{ () }

// 1B: Trivial ensures holding for every u32 return value without inspecting body
fn trivial_u32(x: u32) -> u32
  ensures nonneg: result >= 0
{
  x +% 1
}

// 1C: Pure non-Unit function whose ensures ignores result
fn ignores_result_u32(x: u32) -> u32
  ensures x_nonneg: x >= 0
{
  x +% 1
}

// Clean: mut parameter function constraining mutated param (NOT pure -> no 1C warning)
fn bump_mut(mut x: u32) -> bool
  requires x < 100
  ensures x == old(x) + 1
{
  x = x + 1
  true
}

// Clean: effectful Unit function (Unit return -> no 1B/1C warning)
fn io_unit_ok() ! {IO}
  ensures ok: true
{ () }

// Clean: effectful non-Unit helper (like require_opt_val: ! {IO, Alloc} -> NOT pure -> no 1C warning)
fn io_nonunit_ok(x: u32) -> u32 ! {IO, Alloc}
  requires x < 100
  ensures x_bound: x < 100
{
  x + 1
}

// 1B with refine_ret: return refinement `{ r: u32 | r > 0 }` is a hypothesis,
// so repeating `ensures pos: result > 0` is trivial without inspecting the body.
fn refined_trivial(x: u32) -> { r: u32 | r > 0 }
  requires x < 100
  ensures pos: result > 0
{
  x + 1
}

// Forward-referenced spec fn (defined AFTER this fn) -> must register in pre-pass
fn uses_fwd_spec(x: u32) -> u32
  requires x < 100
  ensures ok: result == fwd_inc(x)
{
  proof { reveal fwd_inc }
  x + 1
}

spec fn fwd_inc(x: u32) -> u32 = x + 1

// Clean: genuine non-trivial contract (0 errors, 0 warnings)
fn clamp_clean(x: u32, lo: u32, hi: u32) -> u32
  requires lo <= hi
  ensures inside: lo <= result and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}
"""
    )

    # Verify --no-spec-check opts out of Tier-1 (vacuous requires proves vacuously!)
    rp_optout = run([str(GODEL), "prove", "--no-cache", "--no-spec-check", str(f)])
    if rp_optout.returncode != 0:
        raise AssertionError(f"godel prove --no-spec-check failed on tier1_cases.gl:\n{rp_optout.stdout}\n{rp_optout.stderr}")

    # Verify default `godel prove` runs Tier-1 (1A + 1C) automatically and fails on vacuous requires
    rp_def = run([str(GODEL), "prove", "--no-cache", str(f)])
    if rp_def.returncode != 1:
        raise AssertionError(f"expected default godel prove rc=1 on vacuous requires, got {rp_def.returncode}:\n{rp_def.stdout}\n{rp_def.stderr}")
    must_contain(
        "cli_default_tier1",
        rp_def.stdout + rp_def.stderr,
        needles=[
            "error[prove.vacuous-requires]: requires clause is unsatisfiable; postconditions hold vacuously in `slice_window`",
            "warning[prove.ensures-ignores-result]: postcondition on pure non-Unit function does not reference 'result' in `ignores_result_u32`",
        ],
        forbidden=[
            "warning[prove.trivial-ensures]",
            "`refutation_u32`",
            "`bump_mut`",
            "`io_unit_ok`",
            "`io_nonunit_ok`",
            "`uses_fwd_spec`",
            "`clamp_clean`",
        ],
    )

    # Verify `godel prove --json` surfaces spec-check failure in valid JSON without corrupting stdout
    rp_json = run([str(GODEL), "prove", "--no-cache", "--json", str(f)])
    if rp_json.returncode != 1:
        raise AssertionError(f"expected godel prove --json rc=1 on vacuous requires, got {rp_json.returncode}:\n{rp_json.stdout}\n{rp_json.stderr}")
    jdata = json.loads(rp_json.stdout.strip().splitlines()[-1])
    assert jdata.get("ok") is False, f"expected ok=false in JSON output:\n{rp_json.stdout}"
    jerrs = "\n".join(str(e) for fe in jdata.get("files", []) for e in fe.get("errors", []))
    must_contain("cli_json_tier1", jerrs, needles=["prove.vacuous-requires", "slice_window"])

    # Verify `godel prove --help` documents --challenge and --no-spec-check
    rp_help = run([str(GODEL), "prove", "--help"])
    if rp_help.returncode != 0:
        raise AssertionError(f"godel prove --help failed:\n{rp_help.stdout}\n{rp_help.stderr}")
    must_contain("cli_prove_help", rp_help.stdout, needles=["--challenge", "--no-spec-check"])

    rs = run([str(drv), "--sanity", str(f)])
    if rs.returncode != 1:
        raise AssertionError(f"expected exit code 1 for vacuous requires, got {rs.returncode}:\n{rs.stdout}\n{rs.stderr}")
    must_contain(
        "tier1_cases",
        rs.stdout,
        needles=[
            "error[prove.vacuous-requires]: requires clause is unsatisfiable; postconditions hold vacuously in `slice_window`",
            "warning[prove.trivial-ensures]: postcondition holds for every possible return value without inspecting function body in `trivial_u32`",
            "warning[prove.trivial-ensures]: postcondition holds for every possible return value without inspecting function body in `refined_trivial`",
            "warning[prove.ensures-ignores-result]: postcondition on pure non-Unit function does not reference 'result' in `ignores_result_u32`",
            "checked=10 errors=1 warnings=3",
        ],
        forbidden=[
            "`refutation_u32`",
            "`bump_mut`",
            "`io_unit_ok`",
            "`io_nonunit_ok`",
            "`uses_fwd_spec`",
            "`clamp_clean`",
        ],
    )
    print("  [ok] Tier-1 CLI + driver caught slice_window (1A), trivial_u32 & refined_trivial (1B), ignores_result_u32 (1C), --no-spec-check, --json, 0 FP")


def parse_challenge_summary(out: str) -> tuple[int, int, int, int, int]:
    m = re.search(
        r"\[challenge\].*?:\s+(\d+)\s+fn\(s\),\s+(\d+)\s+mutants\s+\((\d+)\s+equivalent discarded,\s+(\d+)\s+killed,\s+(\d+)\s+survived\)",
        out,
    )
    if not m:
        raise AssertionError(f"missing [challenge] summary line in:\n{out}")
    return tuple(int(g) for g in m.groups())  # type: ignore[return-value]


def test_tier2_challenge(drv: Path, tmp: Path):
    print("[4/5] Testing Tier-2 AST-Mutation Spec-Gap Challenger & @[complete_spec]...")
    f = tmp / "tier2_cases.gl"
    f.write_text(
        """module tier2_cases

// Builtin @[complete_spec] & @[no_spec_check] attributes (no `attribute ...` decl needed!)

// 1. README.md clamp with weak range-only ensures
fn clamp_weak(x: u32, lo: u32, hi: u32) -> u32
  requires lo <= hi
  ensures inside: lo <= result and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

// 2. Windowed clamp witness demo (x=5, lo=1, hi=9 -> orig=5 vs mut=1)
fn clamp_window_519(x: u32, lo: u32, hi: u32) -> u32
  requires lo == 1 and hi == 9 and x == 5
  ensures inside: lo <= result and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

// 3. Weak clamp under @[complete_spec] -> must emit error[spec.incomplete]
@[complete_spec]
fn clamp_weak_strict(x: u32, lo: u32, hi: u32) -> u32
  requires lo <= hi
  ensures inside: lo <= result and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

// 4. Strengthened clamp under @[complete_spec] -> 0 surviving mutants!
//    Equivalent mutants (< -> <=, > -> >=) must be suppressed in Step 1!
@[complete_spec]
fn clamp_complete(x: u32, lo: u32, hi: u32) -> u32
  requires lo <= hi
  ensures inside: lo <= result and result <= hi
  ensures low: x < lo ==> result == lo
  ensures high: x > hi ==> result == hi
  ensures mid: lo <= x and x <= hi ==> result == x
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

// 5. Arithmetic/constant perturbation: weak vs complete
fn bump_weak(x: u32) -> u32
  requires x >= 1 and x < 100
  ensures bound: result <= 101
{
  x + 1
}

@[complete_spec]
fn bump_complete(x: u32) -> u32
  requires x >= 1 and x < 100
  ensures exact: result == x + 1
{
  x + 1
}

// 6. Equivalent-mutant suppression on max_u32 (> -> >= is equivalent!)
@[complete_spec]
fn max_u32(a: u32, b: u32) -> u32
  ensures ge_a: result >= a
  ensures ge_b: result >= b
  ensures one_of: result == a or result == b
{
  if a > b { a } else { b }
}

// 7. Nested conditional early returns: @[complete_spec] FP regression + weak-spec detection
@[complete_spec]
fn nested_early_fp(x: u32, y: u32) -> u32
  requires x > 0
  ensures pos_y: y > 0 ==> result == 1
  ensures zero_y: y == 0 ==> result == 0
{
  if x > 0 {
    if y > 0 {
      return 1
    }
  } else {
    return 0
  }
  0
}

fn nested_early_weak(x: u32, y: u32) -> u32
  ensures bound: result <= 1
{
  if x > 0 {
    if y > 0 {
      return 1
    }
  }
  0
}

// 8. @[complete_spec] skipped notes for loop & mut-param functions
@[complete_spec]
fn complete_with_loop(n: u32) -> u32
  requires n <= 10
  ensures eq: result == n
{
  var i: u32 = 0
  while i < n
      invariant i <= n
      decreases n - i {
    i += 1
  }
  i
}

@[complete_spec]
fn complete_with_mut(mut x: u32) -> u32
  requires x < 100
  ensures eq: result == old(x) + 1
{
  x = x + 1
  x
}

// 9. Finding 2 regression: free-variable canonicalization across independent lowerings
//    (slice element & pattern-bound match variables with equivalent < <-> <= mutants).
@[complete_spec]
fn clamp_slice_elem(buf: Slice<u8>, idx: usize, lo: u8, hi: u8) -> u8
  requires idx < buf.len and lo <= hi
  ensures inside: lo <= result and result <= hi
  ensures low: buf[idx] < lo ==> result == lo
  ensures high: buf[idx] > hi ==> result == hi
  ensures mid: lo <= buf[idx] and buf[idx] <= hi ==> result == buf[idx]
{
  let v = buf[idx]
  if v < lo { lo } else if v > hi { hi } else { v }
}

struct ScBounds: Data {
  lo: u32
  hi: u32
}

@[complete_spec]
fn clamp_struct_bounds(x: u32, b: ScBounds) -> u32
  requires b.lo <= b.hi
  ensures inside: b.lo <= result and result <= b.hi
  ensures low: x < b.lo ==> result == b.lo
  ensures high: x > b.hi ==> result == b.hi
  ensures mid: b.lo <= x and x <= b.hi ==> result == x
{
  let lo = b.lo
  let hi = b.hi
  if x < lo { lo } else if x > hi { hi } else { x }
}

@[no_spec_check]
fn opted_out_vacuous(x: u32) -> u32
  requires x < 0
  ensures result == x
{ x }
"""
    )

    # First verify `--no-spec-check` proves all VCs cleanly
    rp = run([str(GODEL), "prove", "--no-cache", "--no-spec-check", str(f)])
    if rp.returncode != 0:
        raise AssertionError(f"godel prove --no-spec-check failed on tier2_cases.gl:\n{rp.stdout}\n{rp.stderr}")

    # Real CLI: `godel prove --no-cache --challenge --filter clamp_weak_only` / `clamp_window_519`
    cli_519 = run([str(GODEL), "prove", "--no-cache", "--challenge", "--filter", "clamp_window_519", str(f)])
    if cli_519.returncode != 0:
        raise AssertionError(f"CLI godel prove --challenge failed on clamp_window_519 (rc={cli_519.returncode}):\n{cli_519.stdout}\n{cli_519.stderr}")
    must_contain(
        "cli_challenge_519",
        cli_519.stdout,
        needles=[
            "note[spec.weak]: surviving mutant",
            "x = 5",
            "lo = 1",
            "hi = 9",
            "original returns 5, mutant returns 1",
            "[challenge]",
        ],
    )

    # Real CLI: default `godel prove` enforces `@[complete_spec]` automatically!
    cli_strict = run([str(GODEL), "prove", "--no-cache", "--filter", "clamp_weak_strict", str(f)])
    if cli_strict.returncode != 1:
        raise AssertionError(f"expected CLI godel prove rc=1 on incomplete @[complete_spec], got {cli_strict.returncode}:\n{cli_strict.stdout}\n{cli_strict.stderr}")
    must_contain(
        "cli_complete_spec_fail",
        cli_strict.stdout + cli_strict.stderr,
        needles=[
            "error[spec.incomplete]: surviving mutant in '@[complete_spec]' function: specification is incomplete in `clamp_weak_strict`",
        ],
    )

    cli_comp = run([str(GODEL), "prove", "--no-cache", "--filter", "clamp_complete", str(f)])
    if cli_comp.returncode != 0:
        raise AssertionError(f"CLI godel prove failed on clamp_complete:\n{cli_comp.stdout}\n{cli_comp.stderr}")
    must_contain("cli_complete_spec_ok", cli_comp.stdout, needles=["0 survived"])

    # Real CLI: `@[no_spec_check]` suppresses vacuous-requires error
    cli_optout = run([str(GODEL), "prove", "--no-cache", "--filter", "opted_out_vacuous", str(f)])
    if cli_optout.returncode != 0:
        raise AssertionError(f"@[no_spec_check] failed to exempt opted_out_vacuous:\n{cli_optout.stdout}\n{cli_optout.stderr}")

    # Real CLI: Finding 2 regression (slice & match free-variable canonicalization under @[complete_spec])
    cli_slice = run([str(GODEL), "prove", "--no-cache", "--filter", "clamp_slice_elem", str(f)])
    if cli_slice.returncode != 0:
        raise AssertionError(f"Finding 2 clamp_slice_elem failed (rc={cli_slice.returncode}):\n{cli_slice.stdout}\n{cli_slice.stderr}")
    _, gen_sl, eqv_sl, kill_sl, surv_sl = parse_challenge_summary(cli_slice.stdout)
    assert eqv_sl >= 2 and kill_sl >= 6 and surv_sl == 0, f"unexpected clamp_slice_elem stats: {(gen_sl, eqv_sl, kill_sl, surv_sl)}"

    cli_sb = run([str(GODEL), "prove", "--no-cache", "--filter", "clamp_struct_bounds", str(f)])
    if cli_sb.returncode != 0:
        raise AssertionError(f"Finding 2 clamp_struct_bounds failed (rc={cli_sb.returncode}):\n{cli_sb.stdout}\n{cli_sb.stderr}")
    _, gen_sb, eqv_sb, kill_sb, surv_sb = parse_challenge_summary(cli_sb.stdout)
    assert gen_sb >= 8 and eqv_sb >= 2 and surv_sb == 0, f"unexpected clamp_struct_bounds stats: {(gen_sb, eqv_sb, kill_sb, surv_sb)}"
    print(f"  [ok] real CLI `godel prove --challenge`, `@[complete_spec]`, `@[no_spec_check]`, & Finding 2 canonicalization passed (slice: {eqv_sl} equiv/{kill_sl} killed; struct: {eqv_sb} equiv/{kill_sb} killed)")

    # 4A: README.md clamp_weak (note[spec.weak], distinguishing input + orig != mut, equiv suppressed)
    r_weak = run([str(drv), "--challenge", "--filter", "clamp_weak", str(f)])
    # Filter matches clamp_weak AND clamp_weak_strict; check clamp_weak specifically via substrings
    must_contain(
        "clamp_weak",
        r_weak.stdout,
        needles=[
            "note[spec.weak]: surviving mutant: specification allows a behaviorally different implementation in `clamp_weak`",
            "mutation: collapsed 'if' to then-branch",
            "distinguishing input:",
            "outputs: original returns",
            "both outputs satisfy all 'ensures' clauses",
        ],
        forbidden=[
            "replaced '<' with '<='",
            "replaced '>' with '>='",
        ],
    )
    # Check concrete witness validity on the first surviving mutant of clamp_weak
    m_wit = re.search(
        r"in `clamp_weak`.*?distinguishing input: \{ x = (\d+), lo = (\d+), hi = (\d+) \}\s*\n\s*= outputs: original returns (\d+), mutant returns (\d+)",
        r_weak.stdout,
        re.S,
    )
    if not m_wit:
        raise AssertionError(f"could not parse distinguishing input/outputs for clamp_weak:\n{r_weak.stdout}")
    wx, wlo, whi, worig, wmut = (int(g) for g in m_wit.groups())
    assert wlo <= whi, f"invalid witness: lo={wlo} > hi={whi}"
    assert worig != wmut, f"witness not distinguishing: orig={worig} == mut={wmut}"
    assert wlo <= worig <= whi and wlo <= wmut <= whi, f"outputs outside [lo, hi]: {worig}, {wmut}"
    print(f"  [ok] README clamp_weak caught (witness x={wx}, lo={wlo}, hi={whi}: orig={worig} vs mut={wmut}; equiv '<->=' suppressed)")

    # 4B: Exact x=5, lo=1, hi=9 witness demo
    r_519 = run([str(drv), "--challenge", "--filter", "clamp_window_519", str(f)])
    if r_519.returncode != 0:
        raise AssertionError(f"clamp_window_519 challenge unexpected rc={r_519.returncode}:\n{r_519.stdout}")
    must_contain(
        "clamp_window_519",
        r_519.stdout,
        needles=[
            "note[spec.weak]: surviving mutant",
            "x = 5",
            "lo = 1",
            "hi = 9",
            "original returns 5, mutant returns 1",
        ],
    )
    print("  [ok] clamp_window_519 caught with exact witness x=5, lo=1, hi=9 (orig=5 vs mut=1)")

    # 4C: Weak clamp under @[complete_spec] -> error[spec.incomplete] & rc == 1
    r_strict = run([str(drv), "--complete-spec", "--filter", "clamp_weak_strict", str(f)])
    if r_strict.returncode != 1:
        raise AssertionError(f"expected rc=1 for incomplete @[complete_spec] clamp, got {r_strict.returncode}:\n{r_strict.stdout}")
    must_contain(
        "clamp_weak_strict",
        r_strict.stdout,
        needles=[
            "error[spec.incomplete]: surviving mutant in '@[complete_spec]' function: specification is incomplete in `clamp_weak_strict`",
        ],
        forbidden=["replaced '<' with '<='", "replaced '>' with '>='"],
    )
    fns, gen, eqv, killed, surv = parse_challenge_summary(r_strict.stdout)
    assert fns == 1 and eqv >= 2 and surv >= 1 and eqv + killed + surv <= gen
    print(f"  [ok] @[complete_spec] clamp_weak_strict failed as expected ({gen} mutants: {eqv} equiv, {killed} killed, {surv} survived)")

    # 4D: Strengthened clamp under @[complete_spec] -> 0 surviving mutants & rc == 0
    r_comp = run([str(drv), "--complete-spec", "--filter", "clamp_complete", str(f)])
    if r_comp.returncode != 0:
        raise AssertionError(f"expected rc=0 for strengthened clamp_complete, got {r_comp.returncode}:\n{r_comp.stdout}")
    fns, gen, eqv, killed, surv = parse_challenge_summary(r_comp.stdout)
    assert fns == 1 and gen >= 12 and eqv >= 2 and killed >= 10 and surv == 0, (
        f"unexpected clamp_complete stats: {(fns, gen, eqv, killed, surv)}\n{r_comp.stdout}"
    )
    print(f"  [ok] @[complete_spec] clamp_complete passed ({gen} mutants: {eqv} equiv discarded, {killed} killed, 0 survived)")

    # 4E: Arithmetic/constant perturbation weak vs complete
    r_bw = run([str(drv), "--challenge", "--filter", "bump_weak", str(f)])
    must_contain("bump_weak", r_bw.stdout, needles=["note[spec.weak]: surviving mutant", "in `bump_weak`"])
    _, _, _, _, surv_bw = parse_challenge_summary(r_bw.stdout)
    assert surv_bw >= 1

    r_bc = run([str(drv), "--complete-spec", "--filter", "bump_complete", str(f)])
    if r_bc.returncode != 0:
        raise AssertionError(f"bump_complete failed:\n{r_bc.stdout}")
    _, gen_bc, _, kill_bc, surv_bc = parse_challenge_summary(r_bc.stdout)
    assert gen_bc >= 2 and kill_bc >= 2 and surv_bc == 0
    print(f"  [ok] arithmetic/constant perturbation: bump_weak caught ({surv_bw} survived), bump_complete passed ({kill_bc} killed, 0 survived)")

    # 4F: max_u32 equivalent mutant (> -> >=) suppression
    r_mx = run([str(drv), "--complete-spec", "--filter", "max_u32", str(f)])
    if r_mx.returncode != 0:
        raise AssertionError(f"max_u32 failed:\n{r_mx.stdout}")
    _, gen_mx, eqv_mx, kill_mx, surv_mx = parse_challenge_summary(r_mx.stdout)
    assert eqv_mx >= 1 and kill_mx >= 4 and surv_mx == 0, f"unexpected max_u32 stats: {(gen_mx, eqv_mx, kill_mx, surv_mx)}"
    print(f"  [ok] max_u32 equivalent-mutant suppression ({gen_mx} mutants: {eqv_mx} equiv discarded, {kill_mx} killed, 0 survived)")

    # 4G: Nested conditional early return regression (nested_early_fp + nested_early_weak)
    r_nfp = run([str(drv), "--complete-spec", "--filter", "nested_early_fp", str(f)])
    if r_nfp.returncode != 0:
        raise AssertionError(f"nested_early_fp false positive (rc={r_nfp.returncode}):\n{r_nfp.stdout}")
    fns_nfp, gen_nfp, eqv_nfp, kill_nfp, surv_nfp = parse_challenge_summary(r_nfp.stdout)
    assert fns_nfp == 1 and gen_nfp >= 5 and eqv_nfp >= 1 and kill_nfp >= 1 and surv_nfp == 0, (
        f"unexpected nested_early_fp stats: {(fns_nfp, gen_nfp, eqv_nfp, kill_nfp, surv_nfp)}\n{r_nfp.stdout}"
    )

    r_nwk = run([str(drv), "--challenge", "--filter", "nested_early_weak", str(f)])
    if r_nwk.returncode != 0:
        raise AssertionError(f"nested_early_weak unexpected rc={r_nwk.returncode}:\n{r_nwk.stdout}")
    must_contain(
        "nested_early_weak",
        r_nwk.stdout,
        needles=[
            "note[spec.weak]: surviving mutant",
            "in `nested_early_weak`",
            "perturbed constant '1' to '0'",
        ],
    )
    _, _, _, _, surv_nwk = parse_challenge_summary(r_nwk.stdout)
    assert surv_nwk >= 1, f"expected surviving mutant(s) on nested_early_weak:\n{r_nwk.stdout}"
    print(f"  [ok] nested early returns: nested_early_fp passed (0 FP, {eqv_nfp} equiv, {kill_nfp} killed), nested_early_weak caught ({surv_nwk} survived)")

    # 4H: @[complete_spec] skipped notes (loops & mut params)
    r_loop = run([str(drv), "--complete-spec", "--filter", "complete_with_loop", str(f)])
    if r_loop.returncode != 0:
        raise AssertionError(f"complete_with_loop unexpected rc={r_loop.returncode}:\n{r_loop.stdout}")
    must_contain(
        "complete_with_loop",
        r_loop.stdout,
        needles=[
            "note[spec.challenge-skipped]: '@[complete_spec]' challenge skipped: function body contains a loop in `complete_with_loop`",
        ],
    )
    r_mut = run([str(drv), "--complete-spec", "--filter", "complete_with_mut", str(f)])
    if r_mut.returncode != 0:
        raise AssertionError(f"complete_with_mut unexpected rc={r_mut.returncode}:\n{r_mut.stdout}")
    must_contain(
        "complete_with_mut",
        r_mut.stdout,
        needles=[
            "note[spec.challenge-skipped]: '@[complete_spec]' challenge skipped: function has 'mut' parameter(s) in `complete_with_mut`",
        ],
    )
    print("  [ok] @[complete_spec] skipped notes emitted for loops & mut params")

    # 4I: Combined single-load spec_check_file_path driver
    r_sc = run([str(drv), "--spec-check", "--filter", "clamp_complete", str(f)])
    if r_sc.returncode != 0:
        raise AssertionError(f"--spec-check failed on clamp_complete:\n{r_sc.stdout}")
    must_contain("spec_check", r_sc.stdout, needles=["0 survived"])
    print("  [ok] combined single-load spec_check_file_path passed")


def test_workspace_zero_fp_audit(drv: Path):
    print("[5/5] Running Tier-1 zero-false-positive audit across std/ & godelc/ modules...")
    total_checked = 0
    total_ms = 0
    for rel in AUDIT_MODULES:
        rs = run([str(drv), "--sanity", rel])
        if rs.returncode != 0:
            raise AssertionError(f"false vacuous-requires error on {rel}:\n{rs.stdout}\n{rs.stderr}")
        if "error[prove.vacuous-requires]" in rs.stdout:
            raise AssertionError(f"vacuous-requires diagnostic on {rel}:\n{rs.stdout}")
        if rel == "godelc/cli/godel.gl" and ("in `main`" in rs.stdout or "in `require_opt_val`" in rs.stdout):
            raise AssertionError(f"effectful fn (`main`/`require_opt_val`) falsely flagged in godel.gl:\n{rs.stdout}")
        m = re.search(r"checked=(\d+)\s+errors=(\d+)\s+warnings=(\d+)\s+\((\d+)\s+ms\)", rs.stdout)
        if not m:
            raise AssertionError(f"missing [sanity] summary for {rel}:\n{rs.stdout}")
        chk, errs, _warns, ms = (int(g) for g in m.groups())
        assert errs == 0, f"non-zero errors on {rel}: {errs}"
        total_checked += chk
        total_ms += ms
    avg = total_ms / max(total_checked, 1)
    print(f"  [ok] {len(AUDIT_MODULES)} workspace modules audited: {total_checked} contracted decls, 0 false errors, {total_ms} ms ({avg:.2f} ms/decl)")


def main() -> int:
    test_hygiene_and_prove()
    with tempfile.TemporaryDirectory(prefix="prove_spec_challenge_") as td:
        tmp = Path(td)
        drv = build_driver(tmp)
        test_tier1_spec_sanity(drv, tmp)
        test_tier2_challenge(drv, tmp)
        test_workspace_zero_fp_audit(drv)
    print("\nALL PROVE_SPEC_CHALLENGE TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
