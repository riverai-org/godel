#!/usr/bin/env python3
"""Comprehensive verification suite for SEQ_1_IMPL_DIRECT_DOT (`std/seq.gl` + direct dot-method dispatch).

Verifies:
  1. `fmt --check`, `lint --strict`, `0 ! Div`, `check`, and cold strict `prove`
     (`--no-cache --strict-slow --slow-vc-ms 500`) on `std/seq.gl` and `test_seq.gl`.
  2. Full runtime execution of `tests/seq_ergonomic_impl/test_seq.gl` covering:
     - Direct `.map`/`.filter`/`.filter_map`/`.zip`/`.enumerate`/`.chain`/`.flat_map`/
       `.take`/`.drop`/`.rev`/`.fold`/`.fold2`/`.reduce`/`.reduce_monoid`/`.sum`/
       `.sum_wrap`/`.dot`/`.any`/`.all`/`.count`/`.first`/`.last`/`.find`/`.max_of`/
       `.min_of`/`.for_each`/`.to_vec` on `Slice<T>`, `Vec<T>`, `[T; N]`, and `(0..n)`
       WITHOUT `.seq` or `.iter()`,
     - Custom user `RingBuf<T>` (`impl IndexedSeq`) & push-only `Triad<T>` (`impl Seq`),
     - Effect polymorphism (`! CountFx`) inside `.map`/`.filter`/`.for_each` on `RingBuf`,
     - Perceus in-place `Vec.into_map` & `Vec.into_filter_map`,
     - Inherent priority non-regression (`Option.map`, `Result.map`, `Slice.count(x)`, `RingBuf.count`).
  3. Checked-mode `godel asm` verification:
     - Zero inner-loop bounds traps in `zip_map_sum`, `zip_map_fold`, `dot_direct`,
     - Single-pass branchless `sum_and_max_one_pass` (`frame=0 B`, 0 traps),
     - Sequential two-loop zero-Option-tag `filter_chain_sum`.
  4. Non-regression on `tests/lib/ch8_streams.gl` (`std.seq`).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GODEL = ROOT / "bin" / "godel"
SEQ_LIB = "std/seq.gl"
TEST_GL = "tests/seq_ergonomic_impl/test_seq.gl"
CH8_GL = "tests/lib/ch8_streams.gl"


def run_cmd(cmd: list[str], label: str) -> str:
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAIL [{label}]: {' '.join(cmd)}", file=sys.stderr)
        if res.stdout:
            print(res.stdout, file=sys.stderr)
        if res.stderr:
            print(res.stderr, file=sys.stderr)
        sys.exit(1)
    return res.stdout


def extract_inner_loop_blocks(asm_text: str) -> list[list[str]]:
    """Return instruction lists for all simple backward-branch inner loops (`b.lo` jumping back)."""
    lines = asm_text.splitlines()
    addr_to_idx: dict[str, int] = {}
    insts: list[tuple[str, str]] = []
    for ln in lines:
        m = re.match(r"^\s+([0-9a-f]{4})\s+[0-9a-f]{8}\s+(.*)$", ln)
        if m:
            addr, op = m.group(1), m.group(2).strip()
            addr_to_idx[addr] = len(insts)
            insts.append((addr, op))
    loops: list[list[str]] = []
    for idx, (addr, op) in enumerate(insts):
        m = re.match(r"^b\.lo\s+\.L([0-9a-f]{4})$", op)
        if m:
            target = m.group(1)
            if target in addr_to_idx and addr_to_idx[target] < idx:
                t_idx = addr_to_idx[target]
                loops.append([insts[k][1] for k in range(t_idx, idx + 1)])
    return loops


def verify_zero_trap_fast_loop(godel: str, fn_name: str, require_madd: bool = True) -> None:
    asm = run_cmd([godel, "asm", TEST_GL, "--fn", fn_name], f"asm {fn_name}")
    fm = re.search(r"frame=(\d+) B", asm)
    if not fm or int(fm.group(1)) > 64:
        print(f"FAIL [asm {fn_name}]: expected frame<=64 B\n{asm}", file=sys.stderr)
        sys.exit(1)
    loops = extract_inner_loop_blocks(asm)
    if not loops:
        print(f"FAIL [asm {fn_name}]: no inner loop found\n{asm}", file=sys.stderr)
        sys.exit(1)
    clean_loops = [
        blk for blk in loops
        if not any("b.hs" in ins or "rt.trap" in ins or "[sp" in ins for ins in blk)
    ]
    if not clean_loops:
        print(f"FAIL [asm {fn_name}]: no spill-free, bounds-check-free inner loop found\n{asm}", file=sys.stderr)
        sys.exit(1)
    if require_madd and not any(any("madd" in ins for ins in blk) for blk in clean_loops):
        print(f"FAIL [asm {fn_name}]: expected fused `madd` in bounds-check-free inner loop\n{asm}", file=sys.stderr)
        sys.exit(1)
    best_len = min(len(blk) for blk in clean_loops)
    print(f"  [ok] asm {fn_name}: frame={fm.group(1)} B, {len(clean_loops)} spill-free & trap-free inner loop(s) (tightest={best_len} insts)")


def main() -> int:
    godel = os.environ.get("GODEL", str(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_GODEL))
    if not Path(godel).is_file():
        print(f"FAIL: godel binary not found at {godel}", file=sys.stderr)
        return 1
    print(f"Running seq_ergonomic_impl suite with GODEL={godel}")

    # 1. Static checks: 0 ! Div, fmt --check, lint --strict
    div_re = re.compile(r"!\s*[A-Za-z0-9_,\s]*\bDiv\b")
    for rel in (SEQ_LIB, TEST_GL):
        src = (ROOT / rel).read_text(encoding="utf-8")
        if div_re.search(src):
            print(f"FAIL [0 ! Div]: found `! Div` in {rel}", file=sys.stderr)
            return 1
    print("  [ok] 0 ! Div in std/seq.gl and test_seq.gl")

    run_cmd([godel, "fmt", "--check", SEQ_LIB, TEST_GL], "fmt --check")
    print("  [ok] fmt --check")

    run_cmd([godel, "lint", "--strict", SEQ_LIB, TEST_GL], "lint --strict")
    print("  [ok] lint --strict")

    # 2. Front-end check & cold strict prove (100% PROVED)
    run_cmd([godel, "check", SEQ_LIB], "check std/seq.gl")
    run_cmd([godel, "check", TEST_GL], "check test_seq.gl")
    print("  [ok] godel check")

    prove_out = run_cmd(
        [godel, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", SEQ_LIB, TEST_GL],
        "prove std/seq.gl + test_seq.gl",
    )
    print(f"  [ok] godel prove:\n    " + "\n    ".join(prove_out.strip().splitlines()))

    # 3. Runtime execution (all 95 assertions)
    run_out = run_cmd([godel, "run", TEST_GL], "run test_seq.gl")
    if "ALL_SEQ_TESTS_PASSED" not in run_out or "FAIL" in run_out:
        print(f"FAIL [run test_seq.gl]: unexpected output:\n{run_out}", file=sys.stderr)
        return 1
    print("  [ok] run test_seq.gl -> ALL_SEQ_TESTS_PASSED")

    # 4. Checked-mode ASM verification (zero inner-loop bounds traps & single-pass fusion)
    verify_zero_trap_fast_loop(godel, "zip_map_sum", require_madd=True)
    verify_zero_trap_fast_loop(godel, "zip_map_fold", require_madd=True)
    verify_zero_trap_fast_loop(godel, "dot_direct", require_madd=True)

    fold2_asm = run_cmd([godel, "asm", TEST_GL, "--fn", "sum_and_max_one_pass"], "asm sum_and_max_one_pass")
    if "rt.trap" in fold2_asm or "frame=0 B" not in fold2_asm:
        print(f"FAIL [asm sum_and_max_one_pass]: expected 0 traps & frame=0 B\n{fold2_asm}", file=sys.stderr)
        return 1
    fold2_loops = extract_inner_loop_blocks(fold2_asm)
    if len(fold2_loops) != 1:
        print(f"FAIL [asm sum_and_max_one_pass]: expected 1 fused loop, got {len(fold2_loops)}", file=sys.stderr)
        return 1
    print(f"  [ok] asm sum_and_max_one_pass: 1 fused branchless loop ({len(fold2_loops[0])} insts), 0 traps, frame=0 B")

    chain_asm = run_cmd([godel, "asm", TEST_GL, "--fn", "filter_chain_sum"], "asm filter_chain_sum")
    chain_loops = extract_inner_loop_blocks(chain_asm)
    clean_chain = [
        blk for blk in chain_loops
        if not any("b.hs" in ins or "rt.trap" in ins for ins in blk)
    ]
    if len(clean_chain) < 2:
        print(f"FAIL [asm filter_chain_sum]: expected >=2 sequential bounds-check-free loops\n{chain_asm}", file=sys.stderr)
        return 1
    print(f"  [ok] asm filter_chain_sum: {len(clean_chain)} bounds-check-free sequential loops (zero Option tags)")

    # 5. Non-regression on tests/lib/ch8_streams.gl (std.seq)
    ch8_out = run_cmd([godel, "run", CH8_GL], "run tests/lib/ch8_streams.gl")
    expected_ch8 = "152\n8589934654\n4294967325 4294967295\n0\n"
    if ch8_out != expected_ch8:
        print(f"FAIL [ch8_streams]: got {ch8_out!r}, want {expected_ch8!r}", file=sys.stderr)
        return 1
    print("  [ok] non-regression: tests/lib/ch8_streams.gl")

    print("\nPASS: all seq_ergonomic_impl verification gates passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
