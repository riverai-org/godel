#!/usr/bin/env python3
"""End-to-end verification & anti-gaming test suite for Task V0.2 (`tests/verif_gate`).

Usage:
  GODEL=./s2 python3 tests/verif_gate/run_tests.py
  python3 tests/verif_gate/run_tests.py
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Callable, List, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
GATE_SCRIPT = ROOT / "scripts" / "verify_godelc_100pct.py"


def resolve_godel() -> str:
    env = os.environ.get("GODEL")
    if env:
        p = pathlib.Path(env)
        if not p.is_absolute():
            p = (pathlib.Path.cwd() / p).resolve()
        if not p.is_file():
            raise SystemExit(f"FAIL: GODEL={env} does not exist")
        return str(p)
    default = ROOT / "bin" / "godel"
    if not default.is_file():
        raise SystemExit(f"FAIL: default godel binary not found at {default}")
    return str(default)


def run_cmd(cmd: List[str], cwd: pathlib.Path = ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


def make_lightweight_sandbox(tmp_dir: pathlib.Path) -> pathlib.Path:
    """Create a fast symlinked copy of repo root with mutable `godelc/` files for mutation tests."""
    sandbox = tmp_dir / "repo"
    sandbox.mkdir()
    for entry in ROOT.iterdir():
        if entry.name in (".git", ".godel-cache", "godelc"):
            continue
        os.symlink(entry, sandbox / entry.name)
    shutil.copytree(ROOT / "godelc", sandbox / "godelc")
    return sandbox


def test_audit_static(godel: str) -> None:
    print("[1/6] Running `--audit-static` across all godelc/ + transitive gkernel/...")
    t0 = time.monotonic()
    r = run_cmd([sys.executable, str(GATE_SCRIPT), "--godel", godel, "--audit-static", "--json"])
    dt = time.monotonic() - t0
    if r.returncode != 0:
        raise AssertionError(f"--audit-static failed (rc={r.returncode}):\n{r.stdout}\n{r.stderr}")
    data = json.loads(r.stdout)["audit_static"]
    assert data["ok"] is True, f"audit_static ok=False: {data}"
    assert data["scanned_files"] >= 185, f"expected ~190 scanned files, got {data['scanned_files']}"
    assert len(data["forbidden_hits"]) == 0, f"forbidden hits: {data['forbidden_hits']}"
    assert len(data["fmt_errors"]) == 0, f"fmt errors: {data['fmt_errors']}"
    assert len(data["godelc_lint_errors"]) == 0, f"godelc lint errors: {data['godelc_lint_errors']}"
    assert len(data["div_violations"]) == 0, f"div violations: {data['div_violations']}"
    assert len(data["lock_errors"]) == 0, f"lock errors: {data['lock_errors']}"
    print(
        f"  PASS: {data['scanned_files']} files ({data['godelc_files']} godelc + "
        f"{data['gkernel_files']} transitive gkernel), 0 forbidden, 0 fmt/lint errors, "
        f"!Div={data['div_total']}/{data['div_baseline_total']}, lock=OK ({dt:.2f}s)"
    )


def test_subset_strict_prove(godel: str) -> None:
    print("[2/6] Running `--subset` strict `< 500ms`/VC cold proofs...")
    targets = [
        "godelc/verify/enc_verified.gl",
        "godelc/codegen/ptx_opt.gl",
        "godelc/verify/verified_theorems.gl",
    ]
    r = run_cmd(
        [
            sys.executable,
            str(GATE_SCRIPT),
            "--godel",
            godel,
            "--subset",
            *targets,
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            "--json",
        ]
    )
    if r.returncode != 0:
        raise AssertionError(f"--subset failed (rc={r.returncode}):\n{r.stdout}\n{r.stderr}")
    sub = json.loads(r.stdout)["subset"]
    assert sub["proved_modules"] == len(targets), f"expected {len(targets)} proved: {sub}"
    for entry in sub["results"]:
        assert entry["ok"] is True, f"module failed: {entry}"
        assert entry["refuted"] == 0 and entry["open"] == 0 and entry["slow"] == 0
        assert entry["gkernel"] == entry["proved"] and entry["proved"] > 0
    print(
        f"  PASS: {sub['proved_modules']}/{sub['total_modules']} modules, "
        f"{sub['gkernel_vcs']}/{sub['total_vcs']} VCs PROVED+GKERNEL (0 open, 0 refuted, 0 slow)"
    )


def test_cic_export_audit(godel: str) -> None:
    print("[3/6] Running `--subset --export-cic` sealed `.lean4export` v3.1.0 audit...")
    r = run_cmd(
        [
            sys.executable,
            str(GATE_SCRIPT),
            "--godel",
            godel,
            "--subset",
            "godelc/verify/verified_theorems.gl",
            "--export-cic",
            "--json",
        ]
    )
    if r.returncode != 0:
        raise AssertionError(f"--export-cic failed (rc={r.returncode}):\n{r.stdout}\n{r.stderr}")
    res = json.loads(r.stdout)["subset"]["results"][0]
    assert res["ok"] is True, f"CIC export audit failed: {res}"
    assert "0-axioms" in str(res["cic"]), f"unexpected CIC note: {res}"
    print(f"  PASS: {res['file']} ({res['gkernel']}/{res['proved']} VCs, {res['cic']})")


def test_anti_gaming_mutations(godel: str) -> None:
    print("[4/6] Running 8 anti-gaming negative mutation tests in isolated sandbox...")
    with tempfile.TemporaryDirectory(prefix="verif_gate_sandbox_") as td:
        sandbox = make_lightweight_sandbox(pathlib.Path(td))
        ptx_path = sandbox / "godelc" / "codegen" / "ptx_opt.gl"
        vt_path = sandbox / "godelc" / "verify" / "verified_theorems.gl"
        orig_ptx = ptx_path.read_text(encoding="utf-8")
        orig_vt = vt_path.read_text(encoding="utf-8")

        def run_sandbox_audit() -> Tuple[int, dict]:
            r = run_cmd(
                [
                    sys.executable,
                    str(GATE_SCRIPT),
                    "--root",
                    str(sandbox),
                    "--godel",
                    godel,
                    "--audit-static",
                    "--json",
                ],
                cwd=sandbox,
            )
            return r.returncode, json.loads(r.stdout)["audit_static"]

        def write_changed(path: pathlib.Path, orig: str, new_txt: str) -> None:
            assert new_txt != orig, f"mutation produced no change on {path.name}"
            path.write_text(new_txt, encoding="utf-8")

        cases: List[Tuple[str, Callable[[], None], Callable[[dict], bool]]] = [
            (
                "inject `axiom` declaration",
                lambda: write_changed(ptx_path, orig_ptx, orig_ptx + "\naxiom cheat_ax: True\n"),
                lambda rep: any("`axiom`" in h for h in rep["forbidden_hits"]),
            ),
            (
                "inject `assume` escape",
                lambda: write_changed(
                    ptx_path,
                    orig_ptx,
                    orig_ptx + "\nfn cheat_assume(x: u32) -> bool {\n  assume cheat_h: x > 0\n  x > 0\n}\n",
                ),
                lambda rep: any("`assume`" in h for h in rep["forbidden_hits"]),
            ),
            (
                "inject `sorry` stub",
                lambda: write_changed(
                    ptx_path,
                    orig_ptx,
                    orig_ptx + "\nfn cheat_sorry() -> bool {\n  let _ = sorry\n  true\n}\n",
                ),
                lambda rep: any("`sorry`" in h for h in rep["forbidden_hits"]),
            ),
            (
                "inject `@[extern_c]` FFI bypass",
                lambda: write_changed(
                    ptx_path, orig_ptx, orig_ptx + "\n@[extern_c]\nfn cheat_ffi()\n"
                ),
                lambda rep: any("`extern_c`" in h for h in rep["forbidden_hits"]),
            ),
            (
                "slap `! Div` onto terminating function",
                lambda: write_changed(
                    ptx_path,
                    orig_ptx,
                    orig_ptx.replace(
                        "fn opt_bytes_eq(a: Vec<u8>, b: Vec<u8>) -> bool {",
                        "fn opt_bytes_eq(a: Vec<u8>, b: Vec<u8>) -> bool ! Div {",
                        1,
                    ),
                ),
                lambda rep: len(rep["div_violations"]) > 0,
            ),
            (
                "tamper with locked `godelc/verify/verified_theorems.gl`",
                lambda: write_changed(vt_path, orig_vt, orig_vt + "\n// sneaky edit\n"),
                lambda rep: len(rep["lock_errors"]) > 0,
            ),
            (
                "introduce unparenthesized precedence warning",
                lambda: write_changed(
                    ptx_path,
                    orig_ptx,
                    orig_ptx + "\nfn lint_bad(a: u32, b: u32) -> bool { a & b == 0 }\n",
                ),
                lambda rep: len(rep["godelc_lint_errors"]) > 0,
            ),
            (
                "introduce formatting violation",
                lambda: write_changed(ptx_path, orig_ptx, orig_ptx + "\n\n\n\n"),
                lambda rep: len(rep["fmt_errors"]) > 0,
            ),
        ]

        for label, mutate, check in cases:
            ptx_path.write_text(orig_ptx, encoding="utf-8")
            vt_path.write_text(orig_vt, encoding="utf-8")
            mutate()
            rc, rep = run_sandbox_audit()
            assert rc != 0 and rep["ok"] is False, f"mutation `{label}` was NOT rejected!"
            assert check(rep), f"mutation `{label}` failed for wrong reason: {rep}"
            print(f"  PASS (rejected): {label}")


def test_unit_tests(godel: str) -> None:
    print("[5/6] Running `godel test` on `enc_verified.gl` and `verified_theorems.gl`...")
    r = run_cmd([godel, "test", "godelc/verify/enc_verified.gl", "godelc/verify/verified_theorems.gl"])
    if r.returncode != 0:
        raise AssertionError(f"godel test failed:\n{r.stdout}\n{r.stderr}")
    print("  PASS: all unit tests passed")


def test_compiler_check(godel: str) -> None:
    print("[6/6] Running `godel check` on `godelc/cli/godel.gl`...")
    r = run_cmd([godel, "check", "godelc/cli/godel.gl"])
    if r.returncode != 0:
        raise AssertionError(f"godel check godelc/cli/godel.gl failed:\n{r.stdout}\n{r.stderr}")
    print(f"  PASS: {r.stdout.strip()}")


def main() -> int:
    godel = resolve_godel()
    print(f"=== V0.2 Verification Gate Test Suite (GODEL={godel}) ===")
    t0 = time.monotonic()
    test_audit_static(godel)
    test_subset_strict_prove(godel)
    test_cic_export_audit(godel)
    test_anti_gaming_mutations(godel)
    test_unit_tests(godel)
    test_compiler_check(godel)
    dt = time.monotonic() - t0
    print(f"=== ALL 6/6 VERIFICATION GATE SUITES PASSED ({dt:.2f}s) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
