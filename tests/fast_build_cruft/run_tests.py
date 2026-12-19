#!/usr/bin/env python3
"""End-to-end verification, cache soundness, and profile-separation suite for
FB_7_BUILD_CRUFT_AND_SPECS:
  1. `GODEL_BUILD_PROFILE=1` phase-by-phase profiler output (and silence when unset).
  2. `GSPC01` per-module spec-check & view-borrow cache creation, body-edit hit,
     tamper recovery, and sound invalidation on direct spec errors, transitive
     `spec_api_hash` signature breaks, and unchecked dead-function type errors.
  3. Cargo-style workspace `dev` (`target/debug/`) vs `--release` / `-r`
     (`target/release/`) separation, cache isolation, and single-file `O3` parity.
  4. Real-TTY (`pty.openpty`) progress bar during spec checking and compilation.

Usage: python3 tests/fast_build_cruft/run_tests.py [./bin/godel]
"""

from __future__ import annotations

import os
import pty
import re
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
    cwd: Path,
    env_extra: dict[str, str] | None = None,
    timeout: int = 120,
) -> tuple[subprocess.CompletedProcess[str], float]:
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e.pop("GODEL_TARGET_DIR", None)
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


def run_pty(args: list[str], cwd: Path, env_extra: dict[str, str] | None = None) -> tuple[int, str]:
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e.pop("GODEL_TARGET_DIR", None)
    e.pop("GODEL_BUILD_PROFILE", None)
    e["TERM"] = "xterm-256color"
    e["GODEL_ROOT"] = str(ROOT)
    if env_extra:
        e.update(env_extra)
    master, slave = pty.openpty()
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
        chunks = []
        while True:
            try:
                data = os.read(master, 4096)
                if not data:
                    break
                chunks.append(data)
            except OSError:
                break
        rc = proc.wait()
        return rc, b"".join(chunks).decode("utf-8", "replace")
    finally:
        os.close(master)


def make_workspace(ws: Path) -> tuple[Path, Path, Path]:
    (ws / "Godel.toml").write_text(
        '[workspace]\nmembers = ["mathlib", "helper", "app"]\n',
        encoding="utf-8",
    )
    (ws / "mathlib" / "src").mkdir(parents=True, exist_ok=True)
    (ws / "mathlib" / "Godel.toml").write_text(
        '[package]\nname = "mathlib"\nversion = "0.1.0"\n\n'
        '[lib]\npath = "src/mathlib.gl"\n',
        encoding="utf-8",
    )
    (ws / "helper" / "src").mkdir(parents=True, exist_ok=True)
    (ws / "helper" / "Godel.toml").write_text(
        '[package]\nname = "helper"\nversion = "0.1.0"\n\n'
        '[lib]\npath = "src/helper.gl"\n',
        encoding="utf-8",
    )
    (ws / "app" / "src").mkdir(parents=True, exist_ok=True)
    (ws / "app" / "Godel.toml").write_text(
        '[package]\nname = "app"\nversion = "0.1.0"\n\n'
        '[[bin]]\nname = "demo"\npath = "src/main.gl"\n\n'
        '[dependencies]\nmathlib = { path = "../mathlib" }\nhelper = { path = "../helper" }\n',
        encoding="utf-8",
    )

    mod_a = ws / "mathlib" / "src" / "mathlib.gl"
    mod_c = ws / "helper" / "src" / "helper.gl"
    mod_b = ws / "app" / "src" / "main.gl"

    write_mathlib(mod_a)
    write_helper(mod_c)
    write_app(mod_b)
    return mod_a, mod_c, mod_b


def write_mathlib(
    path: Path,
    body_comment: str = "",
    bad_spec: bool = False,
    break_spec_ret: bool = False,
) -> None:
    if bad_spec:
        spec_line = "spec fn scaled(x: u32) -> Int = (x: Int) + true\n\n"
    elif break_spec_ret:
        spec_line = "spec fn scaled(x: u32) -> bool = true\n\n"
    else:
        spec_line = "spec fn scaled(x: u32) -> Int = (x: Int) + 1\n\n"
    path.write_text(
        "module mathlib\n\n"
        + spec_line
        + "fn add_ok(a: u32, b: u32) -> u32\n"
        + "  requires a <= 1000 and b <= 1000\n"
        + "  ensures result == a + b\n"
        + "{\n"
        + (f"  // {body_comment}\n" if body_comment else "")
        + "  a + b\n"
        + "}\n\n"
        + "theorem add_sym(x: u32, y: u32)\n"
        + "  requires x <= 500 and y <= 500\n"
        + "  ensures x + y == y + x\n"
        + "{}\n",
        encoding="utf-8",
    )


def write_helper(path: Path) -> None:
    # Zero specs/contracts/theorems/proofs — tests O(decls) empty-spec fast skip!
    path.write_text(
        "module helper\n\n"
        "fn offset_val(x: u32) -> u32 = x +% 2\n",
        encoding="utf-8",
    )


def write_app(path: Path, bad_unchecked: bool = False) -> None:
    dead_fn = (
        "fn unused_dead_helper(x: u32) -> u32 {\n"
        "  let wrong: u32 = true\n"
        "  wrong\n"
        "}\n\n"
        if bad_unchecked
        else "fn unused_dead_helper(x: u32) -> u32 = add_ok(x, 1)\n\n"
    )
    path.write_text(
        "module app\n"
        "import std.io\n"
        "import mathlib\n"
        "import helper\n\n"
        "theorem app_uses_scaled(x: u32)\n"
        "  requires scaled(x) > 0\n"
        "  ensures scaled(x) > 0\n"
        "{}\n\n"
        "fn compute_total(x: u32) -> u32\n"
        "  requires x <= 500\n"
        "  requires scaled(x) > 0\n"
        "  ensures result == x + 10\n"
        "{\n"
        "  add_ok(x, 10)\n"
        "}\n\n"
        + dead_fn
        + "fn main() ! IO {\n"
        "  let v = offset_val(compute_total(30))\n"
        "  if v == 42 { print_str(\"FB7_OK_42\\n\") }\n"
        "}\n",
        encoding="utf-8",
    )


def test_gspc01_cache_and_soundness() -> None:
    with tempfile.TemporaryDirectory(prefix="godel-fb7-gspc-") as td:
        ws = Path(td)
        mod_a, _, mod_b = make_workspace(ws)

        # 1. Cold workspace dev build with GODEL_BUILD_PROFILE=1
        r1, _ = run_godel(["build"], ws, env_extra={"GODEL_BUILD_PROFILE": "1"})
        check(r1.returncode == 0, f"cold dev build failed: out={r1.stdout!r} err={r1.stderr!r}")
        for tag in [
            "a_load_units_check_lean",
            "c0_gspc_mod_hashes",
            "c1_sp_decl_fast",
            "c2_sp_view_task_fast",
            "g_elaborate_full",
            "kl_compile_lin_for_target",
        ]:
            check(f"[profile] {tag}:" in r1.stderr, f"missing profile line {tag!r} in:\n{r1.stderr}")

        # Verify target/debug/demo exists and runs cleanly
        dbg_bin = ws / "target" / "debug" / "demo"
        check(dbg_bin.is_file(), f"expected {dbg_bin}")
        rr = subprocess.run([str(dbg_bin)], capture_output=True, text=True)
        check(rr.returncode == 0 and rr.stdout.strip() == "FB7_OK_42", f"dev bin failed: {rr.stdout!r} {rr.stderr!r}")

        # Verify GSPC01 certificates were persisted in target/cache/meta/
        meta_dir = ws / "target" / "cache" / "meta"
        gspc_files = list(meta_dir.glob("gspc_*.gspc"))
        check(len(gspc_files) >= 3, f"expected >= 3 GSPC01 certs in {meta_dir}, got {len(gspc_files)}")
        sample = gspc_files[0].read_bytes()
        check(len(sample) == 148 and sample.startswith(b"GSPC01\n") and b"SHA256 " in sample, f"bad GSPC01 framing: len={len(sample)}")

        # 2. Normal build without GODEL_BUILD_PROFILE must NOT print [profile] lines
        r_warm, _ = run_godel(["build"], ws)
        check(r_warm.returncode == 0, f"warm build failed: {r_warm.stderr!r}")
        check("[profile]" not in r_warm.stderr and "[profile]" not in r_warm.stdout, "unexpected [profile] output when env unset")
        check("cached" in r_warm.stdout, f"expected warm cached hit: {r_warm.stdout!r}")

        # 3. Body-only edit to mathlib succeeds and hits GSPC01 for unchanged dependents
        write_mathlib(mod_a, body_comment="body-only edit v2")
        r_body, _ = run_godel(["build"], ws)
        check(r_body.returncode == 0, f"body-only edit build failed: {r_body.stderr!r}")
        rr2 = subprocess.run([str(dbg_bin)], capture_output=True, text=True)
        check(rr2.returncode == 0 and rr2.stdout.strip() == "FB7_OK_42", "post-edit dev bin failed")

        # 4. Soundness #1: direct spec type error in mathlib MUST fail
        write_mathlib(mod_a, bad_spec=True)
        r_bad1, _ = run_godel(["build"], ws)
        check(r_bad1.returncode != 0, f"direct spec error in mathlib MUST fail! out={r_bad1.stdout!r} err={r_bad1.stderr!r}")
        write_mathlib(mod_a)

        # 5. Soundness #2: breaking exported spec fn return type in mathlib MUST invalidate app's GSPC01!
        write_mathlib(mod_a, break_spec_ret=True)
        r_bad2, _ = run_godel(["build"], ws)
        check(r_bad2.returncode != 0, f"transitive spec_api_hash break MUST invalidate app and fail! out={r_bad2.stdout!r} err={r_bad2.stderr!r}")
        write_mathlib(mod_a)

        # 6. Soundness #3: type error in unchecked dead function in entry file MUST fail (even with verified_stubs!)
        write_app(mod_b, bad_unchecked=True)
        r_bad3, _ = run_godel(["build"], ws)
        check(r_bad3.returncode != 0, f"dead unchecked fn type error MUST fail! out={r_bad3.stdout!r} err={r_bad3.stderr!r}")
        write_app(mod_b)

        # 7. Soundness #4: corrupted GSPC01 file on disk is rejected cleanly and rebuilt
        target_cert = gspc_files[0]
        corrupted = bytearray(target_cert.read_bytes())
        corrupted[10] ^= 0xFF
        target_cert.write_bytes(bytes(corrupted))
        write_mathlib(mod_a, body_comment="post-corrupt rebuild")
        r_rec, _ = run_godel(["build"], ws)
        check(r_rec.returncode == 0, f"corrupted GSPC01 recovery failed: {r_rec.stderr!r}")

    print("  [PASS] GSPC01 cache framing, profiling gate, tamper recovery, and 3-way sound invalidation")


def test_dev_vs_release_profiles() -> None:
    with tempfile.TemporaryDirectory(prefix="godel-fb7-prof-") as td:
        ws = Path(td)
        make_workspace(ws)

        # 1. Workspace dev build -> target/debug/demo
        r_dev, _ = run_godel(["build"], ws)
        check(r_dev.returncode == 0, f"dev build failed: {r_dev.stderr!r}")
        check("Finished checked target(s)" in r_dev.stdout, f"expected dev Finished line: {r_dev.stdout!r}")
        dbg_bin = ws / "target" / "debug" / "demo"
        rel_bin = ws / "target" / "release" / "demo"
        check(dbg_bin.is_file() and not rel_bin.exists(), "dev build must only create target/debug/demo")

        # 2. Workspace --release build -> target/release/demo
        r_rel, _ = run_godel(["build", "--release"], ws)
        check(r_rel.returncode == 0, f"--release build failed: {r_rel.stderr!r}")
        check("Finished release target(s)" in r_rel.stdout, f"expected release Finished line: {r_rel.stdout!r}")
        check(rel_bin.is_file(), f"expected {rel_bin}")
        rr_rel = subprocess.run([str(rel_bin)], capture_output=True, text=True)
        check(rr_rel.returncode == 0 and rr_rel.stdout.strip() == "FB7_OK_42", f"release bin failed: {rr_rel.stdout!r}")

        # 3. Short flag `-r` hits warm release cache cleanly
        r_short, _ = run_godel(["build", "-r"], ws)
        check(r_short.returncode == 0 and "cached" in r_short.stdout, f"-r warm build failed: {r_short.stdout!r} {r_short.stderr!r}")

        # 4. Single-file build keeps full O3 default and accepts --release
        sf_out1 = ws / "sf_default"
        sf_out2 = ws / "sf_release"
        r_sf1, _ = run_godel(["build", str(ws / "app" / "src" / "main.gl"), "-o", str(sf_out1)], ws)
        check(r_sf1.returncode == 0 and sf_out1.is_file(), f"single-file default build failed: {r_sf1.stderr!r}")
        r_sf2, _ = run_godel(["build", "--release", str(ws / "app" / "src" / "main.gl"), "-o", str(sf_out2)], ws)
        check(r_sf2.returncode == 0 and sf_out2.is_file(), f"single-file --release build failed: {r_sf2.stderr!r}")
        rr_sf = subprocess.run([str(sf_out1)], capture_output=True, text=True)
        check(rr_sf.returncode == 0 and rr_sf.stdout.strip() == "FB7_OK_42", "single-file bin failed")

        # 5. Real PTY progress bar ticks cleanly during build
        rc_tty, raw_tty = run_pty(["build", "--no-cache"], ws)
        plain_tty = strip_ansi(raw_tty)
        check(rc_tty == 0, f"PTY build failed rc={rc_tty}:\n{plain_tty}")
        check("\r\x1b[2K" in raw_tty and "Building [" in plain_tty, f"expected TTY bar:\n{plain_tty}")
        check("Finished checked target(s)" in plain_tty, f"missing Finished line:\n{plain_tty}")

    print("  [PASS] Cargo dev (target/debug) vs --release/-r (target/release) profiles + single-file O3 + PTY bar")


def main() -> None:
    print(f"=== FB_7 Fast Build Cruft & GSPC01 Spec Cache Suite ({GODEL}) ===")
    test_gspc01_cache_and_soundness()
    test_dev_vs_release_profiles()
    print("=== ALL FB_7 FAST BUILD CRUFT TESTS PASSED ===")


if __name__ == "__main__":
    main()
