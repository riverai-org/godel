#!/usr/bin/env python3
"""End-to-end verification suite for SPEED_PROVE_BUILD_UNCRUFT:
  1. Formal CLI & linear TaskSlotTicket contracts (+ negative compile-time linear drop test).
  2. Real-PTY live progress streaming on `godel prove --no-cache <files...>` (nt > 1).
  3. `--max-vc-ms` CEX budget enforcement (no `refute_vc_deep` hang).
  4. Fast single-file `godel build` (dev default) vs `--release` (O3) cache isolation,
     `pack_rt.gobj` runtime object caching in `target/cache/obj/`, warm `module(s)` line,
     and `--json` output on `build` / `test`.
  5. Multi-file `godel check`, fast syntax-typo rejection, `doc --html -o`, `--bake`,
     and proof-gated zero-trap soundness (unproved OOB still traps).

Usage: python3 tests/speed_prove_build_specs/run_tests.py [./bin/godel]
"""
from __future__ import annotations

import json
import os
import pty
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "bin" / "godel").resolve())
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run_godel(
    args: list[str],
    cwd: Path = ROOT,
    env_extra: dict[str, str] | None = None,
    timeout: int = 120,
) -> tuple[subprocess.CompletedProcess[str], float]:
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e.pop("GODEL_BUILD_PROFILE", None)
    e["GODEL_ROOT"] = str(ROOT)
    if env_extra:
        e.update(env_extra)
    t0 = time.perf_counter()
    res = subprocess.run(
        [GODEL, *args],
        cwd=str(cwd),
        env=e,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return res, (time.perf_counter() - t0) * 1000.0


def run_pty_timed(
    args: list[str], cwd: Path = ROOT, env_extra: dict[str, str] | None = None
) -> tuple[int, list[tuple[float, str]]]:
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e["TERM"] = "xterm-256color"
    e["GODEL_ROOT"] = str(ROOT)
    if env_extra:
        e.update(env_extra)
    master, slave = pty.openpty()
    frames: list[tuple[float, str]] = []
    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(
            [GODEL, *args],
            cwd=str(cwd),
            env=e,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        while True:
            try:
                data = os.read(master, 4096)
                if not data:
                    break
                frames.append(((time.perf_counter() - t0) * 1000.0, data.decode("utf-8", "replace")))
            except OSError:
                break
        rc = proc.wait()
        return rc, frames
    finally:
        os.close(master)


def test_formal_linear_and_cli_contracts() -> None:
    spec = ROOT / "tests" / "speed_prove_build_specs" / "linear_cli_contracts.gl"
    r_fmt, _ = run_godel(["fmt", "--check", str(spec)])
    check(r_fmt.returncode == 0, f"fmt --check failed: {r_fmt.stderr}")
    r_lint, _ = run_godel(["lint", "--strict", str(spec)])
    check(r_lint.returncode == 0, f"lint --strict failed: {r_lint.stderr}")
    r_prv, _ = run_godel(["prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(spec)])
    check(r_prv.returncode == 0, f"prove failed: {r_prv.stdout}\n{r_prv.stderr}")

    # Negative compile-time linearity test: forgetting to call par_fp_complete_slot MUST fail!
    with tempfile.TemporaryDirectory(prefix="godel-lin-neg-") as td:
        bad = Path(td) / "drop_ticket.gl"
        bad.write_text(
            "module drop_ticket\n"
            "import godelc.prove.par\n\n"
            "fn bad_drop(shm: u64) -> usize\n"
            "  requires shm != 0\n"
            "{\n"
            "  match par_fp_claim_slot(shm, 4) {\n"
            "    Claimed(_t) => 1\n"
            "    Exhausted => 0\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        r_bad, _ = run_godel(["check", "--no-cache", str(bad)])
        check(r_bad.returncode != 0, "dropping linear TaskSlotTicket MUST be a compile-time error!")

    # Conflicting fmt flags (-w + --check) MUST exit 2
    r_cf, _ = run_godel(["fmt", "-w", "--check", str(spec)])
    check(r_cf.returncode == 2, f"fmt -w --check expected rc=2, got {r_cf.returncode}")

    print("  [PASS] Linear TaskSlotTicket + CLI contracts + compile-time drop rejection")


def test_live_pty_prove_progress() -> None:
    files = [
        "std/text.gl", "std/path.gl", "std/fs.gl", "std/seq.gl",
        "std/io.gl", "std/bytes.gl", "std/algebra.gl", "std/prelude.gl",
        "std/acme.gl", "pkg/ml/ann.gl",
    ]
    rc, frames = run_pty_timed(["prove", "--no-cache"] + files)
    full_plain = strip_ansi("".join(txt for _, txt in frames))
    check(rc == 0, f"PTY prove 10 std files failed rc={rc}:\n{full_plain[-600:]}")
    fracs = re.findall(r"Proving \[[^\]]+\]\s+(\d+)/(\d+)", full_plain)
    check(len(fracs) >= 2, f"expected >= 2 live Proving [...] progress ticks, got {fracs!r}")
    seen_intermediate = any(0 < int(d) < int(t) for d, t in fracs)
    check(seen_intermediate, f"expected intermediate 0 < done < total ticks, got {fracs!r}")
    check("Finished proved target(s)" in full_plain, f"missing Finished proved summary:\n{full_plain[-300:]}")
    print(f"  [PASS] Live PTY prove streaming ({len(fracs)} ticks on 10 std files)")


def test_max_vc_ms_budget_and_no_hang() -> None:
    # A file with an unprovable complex VC must respect --max-vc-ms quickly without hanging in refute_vc_deep
    with tempfile.TemporaryDirectory(prefix="godel-budget-") as td:
        src = Path(td) / "hard_open.gl"
        src.write_text(
            "module hard_open\n\n"
            "fn bad_prop(a: u64, b: u64, c: u64) -> u64\n"
            "  requires a < 100000 and b < 100000 and c < 100000\n"
            "  ensures result == a +% b +% c +% 1\n"
            "{\n"
            "  a +% b +% c\n"
            "}\n",
            encoding="utf-8",
        )
        r, dt = run_godel(["prove", "--no-cache", "--max-vc-ms", "200", str(src)], timeout=15)
        check(r.returncode != 0, "false postcondition must fail")
        check(dt < 5000.0, f"--max-vc-ms 200 took too long: {dt:.1f} ms")
    print(f"  [PASS] --max-vc-ms budget respected cleanly ({dt:.1f} ms)")


def test_single_file_dev_release_pack_rt_and_json() -> None:
    with tempfile.TemporaryDirectory(prefix="godel-sf-dev-") as td:
        p = Path(td)
        tdir = p / "target"
        src = p / "hello.gl"
        src.write_text(
            "module hello\n"
            "import std.io\n\n"
            "fn main() ! IO {\n"
            "  print_str(\"HELLO_DEV_OK\\n\")\n"
            "}\n",
            encoding="utf-8",
        )
        out_dev = p / "hello_dev"
        out_rel = p / "hello_rel"
        env = {"GODEL_TARGET_DIR": str(tdir)}

        # 1. Cold single-file dev build populates pack_rt.gobj in target/cache/obj/
        r1, dt1 = run_godel(["build", str(src), "-o", str(out_dev)], cwd=p, env_extra=env)
        check(r1.returncode == 0 and out_dev.is_file(), f"dev build failed: {r1.stderr}")
        check(not (p / ".godel-cache").exists(), "single-file build must NOT litter .godel-cache/")
        pack_rt = tdir / "cache" / "obj" / "pack_rt.gobj"
        check(pack_rt.is_file(), f"expected pre-cached runtime packfile at {pack_rt}")
        rr = subprocess.run([str(out_dev)], capture_output=True, text=True)
        check(rr.returncode == 0 and rr.stdout.strip() == "HELLO_DEV_OK", f"dev bin failed: {rr.stdout!r}")

        # 2. Warm single-file build reports `module(s)` (never bogus `20 functions`)
        r_warm, dt_warm = run_godel(["build", str(src), "-o", str(out_dev)], cwd=p, env_extra=env)
        check(r_warm.returncode == 0, f"warm build failed: {r_warm.stderr}")
        check("cached" in r_warm.stdout, f"expected cached line: {r_warm.stdout!r}")
        check("functions" not in r_warm.stdout, f"warm build must not print bogus 'functions': {r_warm.stdout!r}")
        check("module" in r_warm.stdout, f"expected 'module(s)' in warm line: {r_warm.stdout!r}")

        # 3. Single-file --release (-r) & --json output
        r_rel, _ = run_godel(["build", "-r", "--json", str(src), "-o", str(out_rel)], cwd=p, env_extra=env)
        check(r_rel.returncode == 0 and out_rel.is_file(), f"-r --json build failed: {r_rel.stderr}")
        j = json.loads(r_rel.stdout)
        check(j.get("ok") is True and j.get("profile") == "release", f"unexpected build JSON: {j}")

        # 4. --bake flag accepted cleanly
        r_bake, _ = run_godel(["build", "--bake", str(src), "-o", str(p / "hello_bake")], cwd=p, env_extra=env)
        check(r_bake.returncode == 0, f"--bake build failed: {r_bake.stderr}")

        # 5. Multi-file godel check + fast syntax-typo fail
        src2 = p / "other.gl"
        src2.write_text("module other\nfn add1(x: u64) -> u64 = x +% 1\n", encoding="utf-8")
        r_mc, _ = run_godel(["check", "--json", str(src), str(src2)], cwd=p, env_extra=env)
        check(r_mc.returncode == 0, f"multi-file check failed: {r_mc.stderr}")
        jm = json.loads(r_mc.stdout)
        check(jm.get("ok") is True and jm.get("files") == 2, f"unexpected multi-check JSON: {jm}")

        typo = p / "typo.gl"
        typo.write_text("module typo\nfn broken( => ???\n", encoding="utf-8")
        r_ty, dt_ty = run_godel(["check", "--no-cache", str(typo)], cwd=p, env_extra=env)
        check(r_ty.returncode != 0, "syntax typo must fail")
        check(dt_ty < 250.0, f"syntax typo stalled too long (Pass-2 scan?): {dt_ty:.1f} ms")

        # 6. `godel doc --html -o <dir>` alias
        doc_dir = p / "html_docs"
        r_doc, _ = run_godel(["doc", "--html", "-o", str(doc_dir), str(src2)], cwd=p, env_extra=env)
        check(r_doc.returncode == 0 and doc_dir.is_dir(), f"doc --html -o failed: {r_doc.stderr}")

        # 7. Proof-gated zero-trap soundness: unproved OOB STILL traps at runtime!
        oob = p / "oob_trap.gl"
        oob.write_text(
            "module oob_trap\n"
            "import std.vec\n"
            "import std.io\n\n"
            "fn bad_idx(i: usize) -> u64 ! Alloc {\n"
            "  var xs: Vec<u64> = Vec.filled(2, 7)\n"
            "  xs[i]\n"
            "}\n\n"
            "fn main() ! {IO, Alloc} {\n"
            "  let v = bad_idx(5)\n"
            "  print_u64(v)\n"
            "}\n",
            encoding="utf-8",
        )
        oob_bin = p / "oob_bin"
        r_oob_b, _ = run_godel(["build", "-r", str(oob), "-o", str(oob_bin)], cwd=p, env_extra=env)
        check(r_oob_b.returncode == 0, f"oob build failed: {r_oob_b.stderr}")
        r_oob_r = subprocess.run([str(oob_bin)], capture_output=True, text=True)
        check(r_oob_r.returncode != 0, "unproved OOB MUST still trap in checked mode!")

    print(f"  [PASS] Single-file dev/release, pack_rt.gobj, warm module(s), --json, multi-check, typo={dt_ty:.1f}ms, zero-trap soundness")


def main() -> None:
    print(f"=== SPEED_PROVE_BUILD_UNCRUFT Spec Suite ({GODEL}) ===")
    test_formal_linear_and_cli_contracts()
    test_live_pty_prove_progress()
    test_max_vc_ms_budget_and_no_hang()
    test_single_file_dev_release_pack_rt_and_json()
    print("=== ALL SPEED_PROVE_BUILD_UNCRUFT TESTS PASSED ===")


if __name__ == "__main__":
    main()
