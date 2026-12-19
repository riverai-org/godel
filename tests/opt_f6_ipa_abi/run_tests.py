#!/usr/bin/env python3
"""Task F6 Verification Suite: Whole-Program IPA Clobber-Mask ABI & Stack Traffic Elimination."""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent


def run(cmd: list[str], cwd: pathlib.Path = ROOT) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAILED ({res.returncode}): {' '.join(cmd)}", file=sys.stderr)
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    return res


def main() -> None:
    godel = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
    units_gl = HERE / "test_f6_ipa_units.gl"
    cert_gl = HERE / "test_f6_cert_ipa.gl"

    # 1. Hygiene: 0 `! Div`, fmt --check, lint --strict
    for p in (units_gl, cert_gl):
        if "! Div" in p.read_text():
            sys.exit(f"FAIL: `! Div` found in {p}")
    run([godel, "fmt", "--check", str(units_gl), str(cert_gl)])
    run([godel, "lint", "--strict", str(units_gl), str(cert_gl)])

    # 2. Formal verification (100% PROVED+GKERNEL)
    run([
        godel, "prove", "--no-cache", "--strict-slow",
        "--slow-vc-ms", "500", "--max-vc-ms", "2000",
        str(units_gl), str(cert_gl),
    ])

    with tempfile.TemporaryDirectory(prefix="f6_test_") as td:
        tmp = pathlib.Path(td)
        # 3. Checked vs unchecked bit-exact parity on test_f6_ipa_units.gl
        u_chk = tmp / "units_chk"
        u_unc = tmp / "units_unc"
        run([godel, "build", "--no-cache", str(units_gl), "-o", str(u_chk)])
        run([godel, "build", "--no-cache", "--unchecked", str(units_gl), "-o", str(u_unc)])
        out_chk = run([str(u_chk)]).stdout.strip()
        out_unc = run([str(u_unc)]).stdout.strip()
        assert out_chk == out_unc, f"checked/unchecked mismatch:\n  {out_chk}\n  {out_unc}"
        assert out_chk.startswith("F6_UNITS "), f"unexpected output: {out_chk}"
        print(f"PASS units (checked == unchecked): {out_chk}")

        # 4. Direct certifier & adversarial negative tests
        cert_bin = tmp / "cert_ipa"
        run([godel, "build", "--no-cache", str(cert_gl), "-o", str(cert_bin)])
        out_cert = run([str(cert_bin)]).stdout.strip()
        assert out_cert == "F6_CERT_IPA PASS", f"unexpected cert output: {out_cert}"
        print(f"PASS certifier + adversarial negative tests: {out_cert}")

    print("ALL F6 TESTS PASSED")


if __name__ == "__main__":
    main()
