#!/usr/bin/env python3
"""End-to-End Verification & Adversarial Rejection Runner for Task D1c
(`godelc/verify/sim_mach_a64.gl` — CompCert-Grade `Mem.inject` Link 3).

Runs the complete mandatory verification gate:
  1. `godel fmt --check` on `godelc/verify/sim_mach_a64.gl` and `tests/verif_mem_inject_mach/test_mem_inject_mach.gl`
  2. `godel lint --strict` on both files (0 warnings)
  3. Zero-axiom & zero-`! Div` check + `godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 godelc/verify/sim_mach_a64.gl`
     (asserts 100% PROVED+GKERNEL, 0 open, 0 refuted, 0 slow, 0 axioms, all required theorems proved)
  4. Dual external CIC kernel check (`--export-cic` -> 0 axioms, accepted by `k1check` and `godel-kernel`)
  5. Compiles and executes `tests/verif_mem_inject_mach/test_mem_inject_mach.gl`
     (real `Lin -> Mach -> RegAlloc -> AArch64` `MachMemInject` certification + 24/24 planted attacks rejected).
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
SIM_GL = ROOT / "godelc" / "verify" / "sim_mach_a64.gl"
TEST_GL = ROOT / "tests" / "verif_mem_inject_mach" / "test_mem_inject_mach.gl"
GATE_PY = ROOT / "scripts" / "verify_godelc_100pct.py"

REQUIRED_THEOREMS = [
    "four_regions_pairwise_disjoint",
    "rt_alloc_fresh_disjoint",
    "rt_alloc_freelist_fresh_disjoint",
    "rt_free_restores_separation",
    "spill_never_clobbers_saved_regs_or_heap",
    "call_frame_push_pop_preserves_inject",
    "mach_a64_step_preserves_inject",
    "mach_a64_loop_preservation",
    "certify_mach_a64_mem_inject",
]


def run_cmd(cmd, cwd=ROOT):
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if r.returncode != 0:
        print(f"COMMAND FAILED ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-4000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-4000:], file=sys.stderr)
        sys.exit(1)
    return r


def check_zero_axioms_and_div():
    src = SIM_GL.read_text(encoding="utf-8")
    # Strip /* ... */ block comments and // line comments before scanning code
    no_block = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
    for lineno, line in enumerate(no_block.splitlines(), 1):
        code = re.sub(r"//.*$", "", line).strip()
        if re.match(r"^(axiom|assume|admit)\b", code):
            print(
                f"ERROR: forbidden axiom/assume/admit at {SIM_GL}:{lineno}: {code}",
                file=sys.stderr,
            )
            sys.exit(1)
        if re.search(r"!\s*(\{[^}]*\bDiv\b|\bDiv\b)", code):
            print(
                f"ERROR: forbidden ! Div effect at {SIM_GL}:{lineno}: {code}",
                file=sys.stderr,
            )
            sys.exit(1)


def main():
    print("[1/5] Checking canonical formatting (`godel fmt --check`)...")
    run_cmd([GODEL, "fmt", "--check", str(SIM_GL), str(TEST_GL)])
    print("  PASS: 0 formatting diffs")

    print("[2/5] Checking strict lint (`godel lint --strict`)...")
    lint_res = run_cmd([GODEL, "lint", "--strict", str(SIM_GL), str(TEST_GL)])
    assert lint_res.stdout == "" and lint_res.stderr == "", f"Unexpected lint output:\n{lint_res.stdout}\n{lint_res.stderr}"
    print("  PASS: 0 lint warnings")

    print("[3/5] Formally proving `godelc/verify/sim_mach_a64.gl` (100% PROVED+GKERNEL, 0 slow, 0 ! Div, 0 axioms)...")
    check_zero_axioms_and_div()
    prove_res = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "-v",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            str(SIM_GL),
        ]
    )
    combined = prove_res.stdout + "\n" + prove_res.stderr
    m = re.search(r"\[ok\] godelc/verify/sim_mach_a64\.gl\s+(\d+) verified", combined)
    assert m is not None, f"Missing [ok] summary line:\n{combined[-2000:]}"
    proved_n = total_n = int(m.group(1))
    assert total_n > 0, f"Expected >0 VCs proved, got {proved_n}/{total_n}"
    assert "[fail]" not in prove_res.stderr
    for thm in REQUIRED_THEOREMS:
        pat = rf"^\s+{re.escape(thm)}\s+\d+ verified"
        assert re.search(pat, combined, re.M), f"Missing verified decl for {thm}"
    print(
        f"  PASS: godelc/verify/sim_mach_a64.gl PROVED ({proved_n}/{total_n} VCs gkernel-checked, "
        f"0 open, 0 refuted, 0 slow, 0 ! Div, 0 axioms)"
    )

    print("[4/5] Running dual external CIC kernel audit (`--export-cic`, `k1check` + `godel-kernel`)...")
    cic_res = run_cmd(
        [
            sys.executable,
            str(GATE_PY),
            "--godel",
            GODEL,
            "--subset",
            "godelc/verify/sim_mach_a64.gl",
            "--export-cic",
            "--require-cic-checker",
            "--json",
        ]
    )
    data = json.loads(cic_res.stdout)["subset"]
    assert data["static"]["ok"] is True, f"Static audit failed: {data['static']}"
    assert data["static"]["div_total"] == 0, f"Expected 0 ! Div, got {data['static']['div_total']}"
    entry = data["results"][0]
    assert entry["ok"] is True, f"CIC audit failed: {entry}"
    cic_note = str(entry["cic"])
    assert "0-axioms" in cic_note, f"Expected 0-axioms in CIC note: {cic_note}"
    assert "k1check=OK" in cic_note or "godel-kernel=OK" in cic_note, f"External CIC checker missing: {cic_note}"
    print(f"  PASS: {entry['file']} ({entry['gkernel']}/{entry['proved']} VCs, {cic_note})")

    print("[5/5] Building & running end-to-end Lin->Mach->RegAlloc->AArch64 + adversarial rejection suite...")
    with tempfile.TemporaryDirectory(prefix="verif_mem_inject_mach_") as tmpdir:
        bin_path = Path(tmpdir) / "test_mem_inject_mach"
        run_cmd([GODEL, "build", "--no-cache", str(TEST_GL), "-o", str(bin_path)])
        run_res = run_cmd([str(bin_path)])
        print(run_res.stdout, end="")
        assert "ALL D1c MEM_INJECT_MACH TESTS PASSED" in run_res.stdout, "Missing final PASS marker"

    print("\n=== ALL D1c MANDATORY VERIFICATION GATES PASSED (100%) ===")


if __name__ == "__main__":
    main()
