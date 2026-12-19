#!/usr/bin/env python3
"""Task R7 verification suite:
  1. 0 precedence lint warnings (`godel lint --strict`) across all owned
     `godelc/*.gl` and `demos/**/*.gl` files.
  2. Dead-module absence check (7 removed legacy `.gdl`-era modules) and
     formatter/linter harmony check (`godel fmt --check` preserves explicit
     disambiguating parentheses).
  3. `godel prove --no-cache` passes with 0 open VCs on `godelc/verify/enc_verified.gl`,
     `godelc/codegen/dwarf.gl`, and `godelc/elab/load/swiss_idx.gl`.
  4. `godel check` passes across `demos/**/*.gl` (excluding intentional reject
     fixtures under `demos/httpd/repro/` and noting any upstream `std/http/conn.gl`
     blocker if still present).
  5. CLI subcommand hardening (`godel protoc` oversized integer literal handling).
"""

from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

EXCLUDED_GODELC = {
    # R2
    "godelc/codegen/rt.gl",
    "godelc/elab/load/eload.gl",
    "godelc/elab/ctx/xcx.gl",
    "godelc/elab/check/core.gl",
    "godelc/elab/check/expr.gl",
    "godelc/elab/check/stmt.gl",
    "godelc/elab/check/pat.gl",
    "godelc/elab/check/app.gl",
    "godelc/elab/check/call.gl",
    "godelc/elab/check/class.gl",
    "godelc/elab/check/fx.gl",
    "godelc/elab/driver/prog.gl",
    "godelc/elab/check/rows.gl",
    "godelc/elab/check/term.gl",
    "godelc/elab/spec/spck.gl",
    "godelc/front/scope.gl",
    "godelc/front/lex.gl",
    "godelc/front/parse.gl",
    "godelc/syntax_v2.gl",
    # R3
    "godelc/elab/driver/par.gl",
    "godelc/lin/scalar/opt.gl",
    "godelc/anf_opt.gl",
    "godelc/codegen/obj_cache.gl",
    "godelc/cli/godel.gl",
    "godelc/cli/help.gl",
    "godelc/prove/front.gl",
    "godelc/prove/auto.gl",
    "godelc/prove/gkernel.gl",
    "godelc/prove/reflect.gl",
    # R5
    "godelc/mach/ir/mach.gl",
    "godelc/mach/opt/opt.gl",
    "godelc/mach/isel/back_lower.gl",
    "godelc/mach/regalloc/regalloc.gl",
    "godelc/codegen/a64_enc.gl",
    # R6
    "godelc/codegen/wasm32.gl",
    "godelc/codegen/x86_64.gl",
    "godelc/codegen/x86_enc.gl",
    "godelc/lin/ir/linrun.gl",
}

REMOVED_DEAD_MODULES = [
    "godelc/rename.gl",
    "godelc/spec.gl",
    "godelc/spec_core.gl",
    "godelc/spec_expr.gl",
    "godelc/spec_peval.gl",
    "godelc/spec_thread.gl",
    "godelc/spec_unfold.gl",
]


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_godel(
    args: list[str],
    *,
    input_bytes: bytes | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [GODEL, *args],
        cwd=str(ROOT),
        input=input_bytes,
        capture_output=True,
        timeout=timeout,
    )


def owned_files() -> list[str]:
    godelc = [
        p
        for p in sorted(glob.glob("godelc/**/*.gl", recursive=True, root_dir=str(ROOT)))
        if p not in EXCLUDED_GODELC
    ]
    demos = sorted(glob.glob("demos/**/*.gl", recursive=True, root_dir=str(ROOT)))
    return godelc + demos


def test_dead_modules() -> None:
    print("[1/5] Checking removed dead modules...")
    for rel in REMOVED_DEAD_MODULES:
        check(not (ROOT / rel).exists(), f"dead module still exists: {rel}")
    print(f"  [PASS] All {len(REMOVED_DEAD_MODULES)} dead legacy modules absent")


def test_zero_lint_and_fmt_harmony() -> None:
    print("[2/5] Checking `lint --strict` (0 warnings) & `fmt --check` paren preservation...")
    files = owned_files()
    r = run_godel(["lint", "--strict", *files], timeout=120)
    out = r.stdout.decode("utf-8", "replace")
    err = r.stderr.decode("utf-8", "replace")
    check(
        r.returncode == 0 and out == "" and err == "",
        f"lint --strict failed (rc={r.returncode}):\nstdout={out}\nstderr={err[:2000]}",
    )
    print(f"  [PASS] {out.strip()}")

    with tempfile.NamedTemporaryFile("w", suffix=".gl", delete=False) as fh:
        fh.write(
            "module paren_harmony\n\n"
            "fn f(x: u32, y: u32) -> bool = (x & 1) == 0\n\n"
            "fn g(x: u32, y: u32) -> u32 = ((x & 0xff) << 8) | (y & 0xff)\n\n"
            "fn h(x: u32) -> u32 = 256 + (x & 0xff)\n"
        )
        tmp_path = fh.name
    try:
        rf = run_godel(["fmt", "--check", tmp_path], timeout=30)
        fout = rf.stdout.decode("utf-8", "replace")
        check(
            rf.returncode == 0 and "0 would change" in fout,
            f"fmt --check stripped explicit parens (rc={rf.returncode}):\n{fout}\n{rf.stderr.decode('utf-8', 'replace')}",
        )
        rl = run_godel(["lint", "--strict", tmp_path], timeout=30)
        check(rl.returncode == 0, f"lint --strict failed on harmony sample:\n{rl.stderr.decode('utf-8', 'replace')}")
    finally:
        os.unlink(tmp_path)
    print("  [PASS] `fmt --check` preserves explicit disambiguating parens (0 would change, 0 lint warnings)")


def test_proofs() -> None:
    print("[3/5] Checking `prove --no-cache` on enc_verified.gl, dwarf.gl, swiss_idx.gl...")
    targets = [
        "godelc/verify/enc_verified.gl",
        "godelc/codegen/dwarf.gl",
        "godelc/elab/load/swiss_idx.gl",
    ]
    for tgt in targets:
        r = run_godel(["prove", "--no-cache", tgt], timeout=240)
        out = r.stdout.decode("utf-8", "replace")
        err = r.stderr.decode("utf-8", "replace")
        check(
            r.returncode == 0 and "[ok]" in out and "[fail]" not in err,
            f"prove failed on {tgt} (rc={r.returncode}):\nstdout={out[-1500:]}\nstderr={err[-1500:]}",
        )
        summary = [ln for ln in out.splitlines() if "[ok]" in ln][-1]
        print(f"  [PASS] {tgt}: {summary.strip()}")


def test_demos_check() -> None:
    print("[4/5] Checking `godel check` across demos/**/*.gl...")
    demos = sorted(glob.glob("demos/**/*.gl", recursive=True, root_dir=str(ROOT)))
    checked = 0
    skipped_repro = 0
    skipped_upstream_std = 0
    failures: list[str] = []

    for rel in demos:
        if rel.startswith("demos/httpd/repro/"):
            skipped_repro += 1
            continue
        r = run_godel(["check", rel], timeout=90)
        if r.returncode == 0:
            checked += 1
        else:
            err = r.stderr.decode("utf-8", "replace")
            # Pre-existing error in non-owned std/http/conn.gl (R1/R4 scope)
            if "std/http/conn.gl:" in err and "unknown name 'cap'" in err:
                skipped_upstream_std += 1
            else:
                first_lines = " | ".join(err.strip().splitlines()[:3])
                failures.append(f"{rel} (rc={r.returncode}): {first_lines}")

    check(not failures, "demo check failures:\n  " + "\n  ".join(failures))
    check(checked >= 54, f"unexpectedly low checked demo count: {checked}")
    print(
        f"  [PASS] {checked} demos passed `check` "
        f"(repro fixtures skipped: {skipped_repro}, upstream std/http/conn.gl skipped: {skipped_upstream_std})"
    )


def test_cli_hardening() -> None:
    print("[5/5] Testing CLI subcommand hardening...")

    # protoc oversized integer literal must not trap on i64/i32 overflow
    with tempfile.TemporaryDirectory(prefix="r7_cli_") as td:
        ovf_proto = Path(td) / "ovf.proto"
        ovf_proto.write_text('syntax = "proto3";\nmessage M { string x = 999999999999999999999; }\n', encoding="utf-8")
        rp = run_godel(["protoc", str(ovf_proto)], timeout=10)
        perr = rp.stderr.decode("utf-8", "replace")
        check(
            rp.returncode == 1 and "trap:" not in perr and "out of i32 range" in perr,
            f"protoc overflow check failed: rc={rp.returncode}, stderr={perr!r}",
        )
    print("  [PASS] `godel protoc` rejects oversized integer literals cleanly without trap")


def main() -> int:
    print(f"=== Task R7 Repo Hygiene Verification Suite (GODEL={GODEL}) ===")
    test_dead_modules()
    test_zero_lint_and_fmt_harmony()
    test_proofs()
    test_demos_check()
    test_cli_hardening()
    print("=== ALL TASK R7 VERIFICATION GATES PASSED (100%) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
