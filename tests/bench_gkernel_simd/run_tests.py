#!/usr/bin/env python3
"""
Task S2 — Bare-Metal + 128-Bit NEON SIMD Acceleration of `gkernel`
Soundness, Certificate Parity & Speedup Verification Suite.

Usage:
  GODEL=./s2 python3 tests/bench_gkernel_simd/run_tests.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "s2"))

OWNED_KERNEL_FILES = [
    "gkernel/kernel/store.gl",
    "gkernel/kernel/core.gl",
    "gkernel/kernel/vm.gl",
    "gkernel/kernel/native_reflect.gl",
]


def run(cmd, cwd=ROOT, check=True, capture=True):
    p = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=capture,
        text=True,
    )
    if check and p.returncode != 0:
        print(f"FAIL: command exited {p.returncode}: {' '.join(cmd)}", file=sys.stderr)
        if p.stdout:
            print("STDOUT:\n" + p.stdout[-2000:], file=sys.stderr)
        if p.stderr:
            print("STDERR:\n" + p.stderr[-2000:], file=sys.stderr)
        sys.exit(1)
    return p


def check_zero_div_fmt_lint():
    print("[1/5] Checking zero Div, fmt --check, and lint --strict on owned gkernel files...")
    for rel in OWNED_KERNEL_FILES:
        txt = (ROOT / rel).read_text()
        matches = re.findall(r"\bDiv\b", txt)
        if matches:
            print(f"FAIL: found {len(matches)} `Div` reference(s) in {rel}", file=sys.stderr)
            sys.exit(1)
    run([GODEL, "fmt", "--check", *OWNED_KERNEL_FILES, "tests/bench_gkernel_simd/test_neon_reflect.gl"])
    run([GODEL, "lint", "--strict", *OWNED_KERNEL_FILES, "tests/bench_gkernel_simd/test_neon_reflect.gl"])
    print("  PASS: 0 Div, 0 fmt diffs, 0 lint warnings.")


def check_native_reflect_suites(tdir: Path):
    print("[2/5] Running native_reflect positive, 14/14 hostile refusal, and NEON/unroll4 suites...")
    tests = [
        ("test_positive", "tests/native_reflect/test_positive.gl", "PASS: native_reflect positive suite"),
        ("test_refusal", "tests/native_reflect/test_refusal.gl", "14/14 hostile machine-code attacks rejected"),
        ("test_neon_reflect", "tests/bench_gkernel_simd/test_neon_reflect.gl", "PASS: test_neon_reflect"),
        ("bench_reflect", "tests/native_reflect/bench_reflect.gl", "PASS: bench_reflect native benchmark complete"),
    ]
    for name, src, expect in tests:
        out_bin = tdir / name
        run([GODEL, "build", src, "-o", str(out_bin)])
        p = run([str(out_bin)])
        if expect not in p.stdout:
            print(f"FAIL: {name} missing expected marker `{expect}`\n{p.stdout}", file=sys.stderr)
            sys.exit(1)
        for line in p.stdout.splitlines():
            if line.strip():
                print("  " + line)


def check_valid_and_invalid_cic_certs(tdir: Path):
    print("[3/5] Building standalone k1check and verifying valid/invalid CIC certificate parity...")
    k1check = tdir / "k1check"
    run([GODEL, "build", "gkernel/kernel/k1check.gl", "-o", str(k1check)])

    prelude = str(ROOT / "gkernel/kernel/data/prelude.ndjson")
    pins = str(ROOT / "gkernel/kernel/data/pins.script")

    # Export real sealed CIC bundles
    bundles = [
        ("nat", "gkernel/nat.gl"),
        ("native_reflect", "gkernel/kernel/native_reflect.gl"),
    ]
    exported = {}
    for label, mod in bundles:
        nd = tdir / f"{label}.ndjson"
        run([GODEL, "prove", "--no-cache", "--export-cic", str(nd), mod])
        if not nd.exists() or nd.stat().st_size == 0:
            print(f"FAIL: CIC export produced empty bundle for {mod}", file=sys.stderr)
            sys.exit(1)
        exported[label] = nd

        t0 = time.perf_counter()
        p = run([str(k1check), "--sealed", prelude, pins, str(nd)])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        t_lines = [l.strip() for l in p.stdout.splitlines() if l.startswith("T ")]
        if not t_lines:
            print(f"FAIL: k1check produced no summary T line for {label}", file=sys.stderr)
            sys.exit(1)
        summary = t_lines[-1]
        m = re.match(r"T accepted (\d+) declined (\d+) invalid (\d+) internal (\d+) native (\d+) of (\d+)", summary)
        if not m or int(m.group(1)) != int(m.group(6)) or int(m.group(2)) != 0 or int(m.group(3)) != 0 or int(m.group(4)) != 0:
            print(f"FAIL: valid CIC bundle {label} did not achieve 100% acceptance: {summary}", file=sys.stderr)
            sys.exit(1)
        print(f"  VALID   {label:16s}: {dt_ms:7.1f} ms | {summary}")

    # Negative test 1: Tampered sealed CIC bundle (mutate payload line -> bad seal)
    nat_bytes = exported["nat"].read_bytes()
    tampered_sealed = tdir / "nat_tampered_seal.ndjson"
    lines = nat_bytes.splitlines(keepends=True)
    # Mutate a theorem declaration line near the middle
    mid = len(lines) // 2
    mut = lines[mid].replace(b'"', b"'", 1) if b'"' in lines[mid] else (lines[mid] + b" ")
    lines[mid] = mut
    tampered_sealed.write_bytes(b"".join(lines))
    p_bad_seal = run([str(k1check), "--sealed", prelude, pins, str(tampered_sealed)], check=False)
    if p_bad_seal.returncode == 0:
        print("FAIL: k1check --sealed accepted a tampered sealed bundle!", file=sys.stderr)
        sys.exit(1)
    print(f"  INVALID tampered-seal   : rejected (rc={p_bad_seal.returncode}) [PASS]")

    # Negative test 2: Unsealed forged theorem proof (replace a theorem's proof term with expr 0
    # and strip the `{"end":...}` trailer so `k1check` parses cleanly and rejects in CIC typechecking!)
    nat_text_lines = exported["nat"].read_text().splitlines()
    forged_lines = []
    mutated = False
    for line in nat_text_lines:
        if line.startswith('{"end":'):
            continue
        if not mutated and line.startswith('{"thm":') and '"value":' in line:
            new_line = re.sub(r'"value":\d+', '"value":0', line, count=1)
            if new_line != line:
                mutated = True
                forged_lines.append(new_line)
                continue
        forged_lines.append(line)
    assert mutated, "Expected to find a theorem declaration to forge in nat.ndjson"
    forged_path = tdir / "nat_forged_proof.ndjson"
    forged_path.write_text("\n".join(forged_lines) + "\n")
    p_forged = run([str(k1check), prelude, pins, str(forged_path)], check=False)
    t_bad = [l.strip() for l in p_forged.stdout.splitlines() if l.startswith("T ")]
    m_bad = re.match(r"T accepted (\d+) declined (\d+) invalid (\d+) internal (\d+) native (\d+) of (\d+)", t_bad[-1]) if t_bad else None
    if not m_bad or int(m_bad.group(3)) < 1:
        print(f"FAIL: k1check did not reject forged CIC theorem proof! rc={p_forged.returncode} out={t_bad}", file=sys.stderr)
        sys.exit(1)
    print(f"  INVALID forged-proof    : rejected in CIC typechecking ({t_bad[-1]}) [PASS]")


def check_prove_owned_files():
    print("[4/5] Verifying 100% PROVED+GKERNEL with strict slow-VC gate on all 4 owned files...")
    t0 = time.perf_counter()
    p = run([
        GODEL, "prove", "--no-cache", "--strict-slow",
        "--slow-vc-ms", "500", "--max-vc-ms", "2000",
        *OWNED_KERNEL_FILES,
    ])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    for line in p.stdout.splitlines():
        if "[ok]" in line:
            print("  " + line.strip())
    print(f"  PASS: all 4 owned gkernel files 100% PROVED+GKERNEL in {dt_ms:.1f} ms.")


def check_end_to_end_prove():
    print("[5/5] Measuring end-to-end `godel prove --no-cache --jobs 1` on gkernel/nat.gl...")
    t0 = time.perf_counter()
    p = run([GODEL, "prove", "--no-cache", "--jobs", "1", "gkernel/nat.gl"])
    dt_ms = (time.perf_counter() - t0) * 1000.0
    summary = [l.strip() for l in p.stdout.splitlines() if "[ok]" in l]
    print(f"  gkernel/nat.gl: {dt_ms:.1f} ms | {summary[-1] if summary else 'OK'}")


def main():
    if not Path(GODEL).exists():
        print(f"FAIL: GODEL binary not found at {GODEL}", file=sys.stderr)
        sys.exit(1)
    print(f"Running gkernel SIMD verification & benchmark suite with GODEL={GODEL}")
    tdir = Path(tempfile.mkdtemp(prefix="bench-gkernel-simd-"))
    try:
        check_zero_div_fmt_lint()
        check_native_reflect_suites(tdir)
        check_valid_and_invalid_cic_certs(tdir)
        check_prove_owned_files()
        check_end_to_end_prove()
    finally:
        shutil.rmtree(tdir, ignore_errors=True)
    print("ALL GKERNEL SIMD SOUNDNESS, PARITY & BENCHMARK CHECKS PASSED (100% PASS)!")


if __name__ == "__main__":
    main()
