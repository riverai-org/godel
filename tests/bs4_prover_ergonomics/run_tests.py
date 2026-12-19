#!/usr/bin/env python3
"""BS4 Prover Ergonomics Test Suite (Positive + Negative Soundness)."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent.parent
GODEL_BIN = REPO_ROOT / "bin" / "godel"

POS_FILES = [
    SUITE_DIR / "const_defs.gl",
    SUITE_DIR / "pos_nonlin.gl",
    SUITE_DIR / "pos_const.gl",
    SUITE_DIR / "pos_const_alias.gl",
    SUITE_DIR / "pos_struct_fields.gl",
    SUITE_DIR / "pos_float.gl",
]

MUST_FAIL_DIR = SUITE_DIR / "must_fail"


def run_cmd(args: list[str]) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(
        args,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    ms = (time.monotonic() - t0) * 1000.0
    return p.returncode, p.stdout, p.stderr, ms


def main() -> int:
    failures: list[str] = []

    print("=== BS4 Positive Tests (prove + lint) ===")
    for f in POS_FILES:
        rel = f.relative_to(REPO_ROOT)
        rc, out, err, ms = run_cmd(
            [
                str(GODEL_BIN),
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--color=never",
                str(rel),
            ]
        )
        if rc != 0 or "[ok]" not in out:
            failures.append(
                f"POS PROVE FAILED: {rel} (rc={rc}, {ms:.0f}ms)\nstdout:\n{out}\nstderr:\n{err}"
            )
            print(f"[FAIL] prove {rel} (rc={rc}, {ms:.0f}ms)")
        else:
            print(f"[PASS] prove {rel} ({ms:.0f}ms)")

        rc_l, out_l, err_l, ms_l = run_cmd(
            [str(GODEL_BIN), "lint", "--strict", "--color=never", str(rel)]
        )
        if rc_l != 0:
            failures.append(
                f"POS LINT FAILED: {rel} (rc={rc_l}, {ms_l:.0f}ms)\nstdout:\n{out_l}\nstderr:\n{err_l}"
            )
            print(f"[FAIL] lint  {rel} (rc={rc_l}, {ms_l:.0f}ms)")
        else:
            print(f"[PASS] lint  {rel} ({ms_l:.0f}ms)")

    print("\n=== BS4 Negative / Must-Fail Soundness Tests ===")
    neg_files = sorted(MUST_FAIL_DIR.glob("*.gl"))
    if not neg_files:
        failures.append(f"No must-fail .gl tests found in {MUST_FAIL_DIR}")

    for f in neg_files:
        rel = f.relative_to(REPO_ROOT)
        rc, out, err, ms = run_cmd(
            [str(GODEL_BIN), "prove", "--no-cache", "--color=never", str(rel)]
        )
        if rc == 0 or "[ok]" in out:
            failures.append(
                f"SOUNDNESS BUG (must-fail passed!): {rel} (rc={rc}, {ms:.0f}ms)\nstdout:\n{out}\nstderr:\n{err}"
            )
            print(f"[FAIL] must_fail {rel} PASSED VACUOUSLY!")
        else:
            print(f"[PASS] must_fail {rel} rejected rc={rc} ({ms:.0f}ms)")

    if failures:
        print("\n=== FAILURES ===")
        for msg in failures:
            print(msg)
        return 1

    print(
        f"\nALL BS4 TESTS PASSED: {len(POS_FILES)} positive (prove+lint) + {len(neg_files)} negative soundness tests."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
