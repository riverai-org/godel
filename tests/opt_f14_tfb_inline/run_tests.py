#!/usr/bin/env python3
"""Verification runner for Task F14 (`godelc/lin/mem/mut_inline_fmt.gl`)."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
TEST_DIR = pathlib.Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=check,
    )


def extract_fn_asm(full_asm: str, fn_name: str) -> str:
    lines: list[str] = []
    show = False
    prefix = f"fn {fn_name}:"
    for line in full_asm.splitlines():
        if line.startswith("fn "):
            show = line.startswith(prefix)
        if show:
            lines.append(line)
    return "\n".join(lines)


def main() -> int:
    units_gl = str(TEST_DIR / "test_f14_units.gl")
    trap_gl = str(TEST_DIR / "test_f14_trap_safety.gl")

    print(f"[F14] Compiler: {GODEL}")
    run([GODEL, "fmt", "--check", units_gl, trap_gl])
    run([GODEL, "lint", "--strict", units_gl, trap_gl])
    run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", units_gl])
    print("[F14] prove test_f14_units.gl: PASS")

    # Full-program disassembly (exact `godel build` pipeline without `--fn` synthetic roots)
    full_asm = run([GODEL, "asm", units_gl]).stdout

    # 1. Pillar 1: PMMut slice + scalar helper inlining
    html_asm = extract_fn_asm(full_asm, "f14_html_escape_all")
    if not html_asm or "bl      <f14_write_html_byte>" in html_asm:
        print(f"[F14] FAIL: `f14_write_html_byte` was not inlined into `f14_html_escape_all`:\n{html_asm}")
        return 1
    print("[F14] asm f14_html_escape_all: 0 calls to f14_write_html_byte (PASS)")

    lru_asm = extract_fn_asm(full_asm, "f14_lru_run")
    if not lru_asm or "bl      <f14_lru_unlink>" in lru_asm or "bl      <f14_lru_push_front>" in lru_asm:
        print(f"[F14] FAIL: scalar+slice PMMut LRU helpers not inlined into `f14_lru_run`:\n{lru_asm}")
        return 1
    print("[F14] asm f14_lru_run: 0 calls to f14_lru_unlink/f14_lru_push_front (PASS)")

    # 2. Pillar 2: Constant-byte-literal slice copy specialization
    json_asm = extract_fn_asm(full_asm, "f14_format_json_record")
    if not json_asm or "bl      <f14_copy_slice_bounded>" in json_asm:
        print(f"[F14] FAIL: constant-literal `f14_copy_slice_bounded` not specialized:\n{json_asm}")
        return 1
    print("[F14] asm f14_format_json_record: 0 calls to f14_copy_slice_bounded (PASS)")

    # 3. Pillar 3: `[u8; 10]` zero-init loop collapse + dead stack copy elimination
    dec_asm = extract_fn_asm(full_asm, "f14_write_u32_dec_bounded")
    if not dec_asm or "str     xzr, [sp]" not in dec_asm or "strh    wzr, [sp, #8]" not in dec_asm:
        print(f"[F14] FAIL: `[0; 10]` zero-init loop not collapsed to `str xzr` + `strh wzr`:\n{dec_asm}")
        return 1
    if "frame=16 B" not in dec_asm.splitlines()[0]:
        print(f"[F14] FAIL: dead stack copy not eliminated (`frame=16 B` expected):\n{dec_asm.splitlines()[0]}")
        return 1
    print("[F14] asm f14_write_u32_dec_bounded: direct xzr/wzr stores, frame=16 B (PASS)")

    # 4. Pillar 4: Remainder-bounded narrow cast / ASCII add trap elision + SWAR hoisting/BCE
    hex_asm = run([GODEL, "asm", units_gl, "--fn", "f14_rem_hex_ascii"]).stdout
    if not hex_asm or "rt.trap" in hex_asm:
        print(f"[F14] FAIL: `f14_rem_hex_ascii` still has arithmetic trap:\n{hex_asm}")
        return 1
    print("[F14] asm f14_rem_hex_ascii: 0 traps (PASS)")

    lf_asm = extract_fn_asm(full_asm, "f14_find_lf")
    if not lf_asm or "eor     x" not in lf_asm:
        print(f"[F14] FAIL: `f14_find_lf` missing hoisted SWAR register ops:\n{lf_asm}")
        return 1
    print("[F14] asm f14_find_lf: hoisted SWAR constants + loop BCE (PASS)")

    # 5. Cross-engine bit-exact runtime parity: checked native vs unchecked native vs linrun
    with tempfile.TemporaryDirectory(prefix="f14_test_") as td:
        bin_chk = os.path.join(td, "units_chk")
        bin_unc = os.path.join(td, "units_unc")
        bin_trap = os.path.join(td, "trap_chk")
        run([GODEL, "build", "--no-cache", units_gl, "-o", bin_chk])
        run([GODEL, "build", "--no-cache", "--unchecked", units_gl, "-o", bin_unc])
        out_chk = run([bin_chk]).stdout
        out_unc = run([bin_unc]).stdout
        out_lin = run([GODEL, "run", units_gl]).stdout
        if out_chk != out_unc or out_chk != out_lin:
            print(f"[F14] FAIL: cross-engine output mismatch!\nCHK:\n{out_chk}\nUNC:\n{out_unc}\nLIN:\n{out_lin}")
            return 1
        expected_substrings = [
            'json={"id":42,"randomNumber":987654}',
            "tiny=7",
            "dec=0,4294967295",
            'html=Hello, world! &lt;b&gt;&quot;Tom &amp; Jerry&#x27;s&quot;&lt;/b&gt; #42 ~|fgb',
            "eq=111,1001,0",
            "lf=24,41",
        ]
        for sub in expected_substrings:
            if sub not in out_chk:
                print(f"[F14] FAIL: missing expected output line `{sub}` in:\n{out_chk}")
                return 1
        print("[F14] cross-engine parity (a64_chk == a64_unchk == linrun): PASS")

        # 6. Trap safety: checked native MUST trap on OOB `eq_bytes`
        run([GODEL, "build", "--no-cache", trap_gl, "-o", bin_trap])
        tr = run([bin_trap], check=False)
        if tr.returncode == 0:
            print("[F14] FAIL: trap_safety binary exited 0 instead of trapping!")
            return 1
        print(f"[F14] trap_safety checked OOB trap (rc={tr.returncode}): PASS")

    print("[F14] ALL TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
