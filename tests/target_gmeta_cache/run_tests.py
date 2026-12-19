#!/usr/bin/env python3
"""End-to-end verification & speed-gate suite for FB_5_TARGET_GMETA:
1. Unified Cargo-style `target/` layout (`target/cache/{prove,check,audit,doc,test,meta,ast,dep}/`
   + `target/debug/`) + `GODEL_TARGET_DIR` sharing across two directories + `godel clean`
   (wiping both `target/` and legacy `.godel-cache/` with Cargo-style `Removed ...` output).
2. Split-Hash Proof-Carrying `.gmeta` (`GMET01` + `GMTH01`) Early-Cutoff Proof Test:
   - Module `B` imports Module `A`; prove workspace (`A` + `B`);
   - Edit `A`'s `fn` implementation body (and `theorem` proof script) WITHOUT changing its
     signature / `requires` / `ensures` -> verify `A` re-proves while `B` hits `GMET01`
     `spec_api_hash` early-cutoff in `< 25 ms` with `0` VCs re-run!
   - Tested across standalone `godel prove B.gl`, workspace bare `godel prove`, and multi-file
     batch `godel prove A.gl B.gl`.
3. Sound Invalidation Tests:
   - Changing `A`'s `ensures` contract invalidates `B` and catches broken caller in `B`!
   - Changing a non-opaque `spec fn` body in `A` invalidates `B` and catches broken caller!
   - Introducing a syntax error in `A` invalidates `B` and fails cleanly!

Usage: python3 tests/target_gmeta_cache/run_tests.py [./bin/godel]
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())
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
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return res, dt_ms


def make_workspace(ws: Path, body_variant: int = 0) -> tuple[Path, Path]:
    (ws / "Godel.toml").write_text(
        '[workspace]\nmembers = ["corelib", "app"]\n',
        encoding="utf-8",
    )
    (ws / "corelib" / "src").mkdir(parents=True, exist_ok=True)
    (ws / "corelib" / "Godel.toml").write_text(
        '[package]\nname = "corelib"\nversion = "0.1.0"\n\n'
        '[lib]\npath = "src/corelib.gl"\n',
        encoding="utf-8",
    )
    (ws / "app" / "src").mkdir(parents=True, exist_ok=True)
    (ws / "app" / "Godel.toml").write_text(
        '[package]\nname = "app"\nversion = "0.1.0"\n\n'
        '[[bin]]\nname = "myapp"\npath = "src/main.gl"\n\n'
        '[dependencies]\ncorelib = { path = "../corelib" }\n',
        encoding="utf-8",
    )

    mod_a = ws / "corelib" / "src" / "corelib.gl"
    mod_b = ws / "app" / "src" / "main.gl"
    write_mod_a(mod_a, body_variant=body_variant)
    write_mod_b(mod_b)
    return mod_a, mod_b


def write_mod_a(path: Path, body_variant: int = 0, ensures_plus: int = 0, spec_bonus: int = 1) -> None:
    if body_variant == 0:
        impl_body = f"  a + b + {ensures_plus}\n" if ensures_plus > 0 else "  a + b\n"
        thm_body = ""
    elif body_variant == 1:
        impl_body = (
            "  // body-only refactor #1 (signature & contracts unchanged!)\n"
            "  let lhs = a\n"
            "  let rhs = b\n"
            + (f"  lhs + rhs + {ensures_plus}\n" if ensures_plus > 0 else "  lhs + rhs\n")
        )
        thm_body = "\n  // proof script comment only\n"
    else:
        impl_body = (
            "  // body-only refactor #2 (extra blank lines & locals shift spans!)\n\n"
            "  let x0 = a\n"
            "  let y0 = b\n"
            "  let acc = x0 + y0\n"
            + (f"  acc + {ensures_plus}\n" if ensures_plus > 0 else "  acc\n")
        )
        thm_body = "\n  // proof script refactor #2\n"

    ens_expr = f"result == a + b + {ensures_plus}" if ensures_plus > 0 else "result == a + b"
    src = (
        "module corelib\n\n"
        "/// Add two bounded unsigned integers.\n"
        "/// ```gl\n"
        "/// let x: u32 = 10\n"
        "/// assert(x + 2 == 12)\n"
        "/// ```\n"
        "spec fn bonus_val(x: u32) -> Int = (x: Int) + "
        + str(spec_bonus)
        + "\n\n"
        "fn add_bounded(a: u32, b: u32) -> u32\n"
        "  requires a <= 1000 and b <= 1000\n"
        f"  ensures {ens_expr}\n"
        "{\n"
        + impl_body
        + "}\n\n"
        "theorem add_comm(x: u32, y: u32)\n"
        "  requires x <= 1000 and y <= 1000\n"
        "  ensures x + y == y + x\n"
        "{"
        + thm_body
        + "}\n\n"
        'test "corelib_add" {\n'
        "  assert(add_bounded(20, 22) == 42)\n"
        "}\n"
    )
    path.write_text(src, encoding="utf-8")


def write_mod_b(path: Path) -> None:
    src = (
        "module app\n"
        "import std.io\n"
        "import corelib\n\n"
        "fn double_sum(x: u32, y: u32) -> u32\n"
        "  requires x <= 200 and y <= 200\n"
        "  ensures result == x + y + x + y\n"
        "{\n"
        "  let s1 = add_bounded(x, y)\n"
        "  add_bounded(s1, s1)\n"
        "}\n\n"
        "theorem check_bonus(x: u32)\n"
        "  requires x <= 100\n"
        "  ensures bonus_val(x) == (x: Int) + 1\n"
        "{\n"
        "  reveal bonus_val\n"
        "}\n\n"
        "fn main() ! IO {\n"
        "  let v = double_sum(10, 11)\n"
        "  if v == 42 {\n"
        '    print_str("GMETA_OK_42\\n")\n'
        "  }\n"
        "}\n\n"
        'test "app_double_sum" {\n'
        "  assert(double_sum(10, 11) == 42)\n"
        "}\n"
    )
    path.write_text(src, encoding="utf-8")


def age_files(paths: list[Path], seconds: float = 3.0) -> None:
    past = time.time() - seconds
    for p in paths:
        os.utime(p, (past, past))


def test_1_target_layout_env_and_clean() -> None:
    print("[Test 1] Unified `target/` layout, `GODEL_TARGET_DIR` sharing across 2 worktrees, and `godel clean`...")
    with tempfile.TemporaryDirectory(prefix="godel-target-layout-") as td_s:
        td = Path(td_s)
        ws = td / "ws"
        ws.mkdir()
        mod_a, mod_b = make_workspace(ws)
        age_files([mod_a, mod_b])

        # Exercise build, check, prove, test, doc --check, audit in `ws`
        r_bld, _ = run_godel(["build"], cwd=ws)
        check(r_bld.returncode == 0, f"build failed:\n{r_bld.stdout}\n{r_bld.stderr}")
        out_bin = ws / "target" / "debug" / "myapp"
        check(out_bin.is_file(), f"expected binary at {out_bin}")
        r_run = subprocess.run([str(out_bin)], capture_output=True, text=True)
        check(r_run.returncode == 0 and r_run.stdout.strip() == "GMETA_OK_42", f"run failed: {r_run.stdout!r}")

        r_chk, _ = run_godel(["check"], cwd=ws)
        check(r_chk.returncode == 0, f"check failed:\n{r_chk.stdout}\n{r_chk.stderr}")

        r_prv, _ = run_godel(["prove"], cwd=ws)
        check(r_prv.returncode == 0, f"prove failed:\n{r_prv.stdout}\n{r_prv.stderr}")

        r_tst, _ = run_godel(["test"], cwd=ws)
        check(r_tst.returncode == 0, f"test failed:\n{r_tst.stdout}\n{r_tst.stderr}")

        r_doc, _ = run_godel(["doc", "--check", str(mod_a)], cwd=ws)
        check(r_doc.returncode == 0, f"doc --check failed:\n{r_doc.stdout}\n{r_doc.stderr}")

        r_aud, _ = run_godel(["audit", str(mod_a)], cwd=ws)
        check(r_aud.returncode == 0, f"audit failed:\n{r_aud.stdout}\n{r_aud.stderr}")

        # Verify unified `target/cache/{prove,check,audit,doc,test,meta,ast,dep}/` + `target/debug/`
        tdir = ws / "target"
        cdir = tdir / "cache"
        for sub in ["prove", "check", "audit", "doc", "test", "meta", "ast", "dep"]:
            p = cdir / sub
            check(p.is_dir() and any(p.iterdir()), f"expected non-empty target/cache/{sub}/, got {list(cdir.iterdir()) if cdir.is_dir() else 'missing'}")

        # Verify GMET01 and GMTH01 headers inside target/cache/meta/
        gmeta_files = list((cdir / "meta").glob("gmeta_*.gmeta"))
        gmth_files = list((cdir / "meta").glob("gmth_*.gmth"))
        check(len(gmeta_files) >= 2, f"expected >=2 .gmeta files, got {len(gmeta_files)}")
        check(len(gmth_files) >= 2, f"expected >=2 .gmth files, got {len(gmth_files)}")
        check(gmeta_files[0].read_bytes().startswith(b"GMET01\n"), "bad GMET01 magic header")
        check(gmth_files[0].read_bytes().startswith(b"GMTH01\n"), "bad GMTH01 magic header")

        # Test `godel clean` wipes BOTH `target/` and legacy `.godel-cache/`
        legacy = ws / ".godel-cache" / "legacy"
        legacy.mkdir(parents=True, exist_ok=True)
        (legacy / "old.bin").write_bytes(b"legacy-cache-bytes")
        check(tdir.is_dir() and (ws / ".godel-cache").is_dir(), "expected both target/ and .godel-cache/ before clean")

        r_cln, _ = run_godel(["clean"], cwd=ws)
        check(r_cln.returncode == 0, f"godel clean failed:\n{r_cln.stdout}\n{r_cln.stderr}")
        cln_out = strip_ansi(r_cln.stdout)
        check("Removed " in cln_out and "total" in cln_out, f"expected Cargo-style Removed line, got: {cln_out!r}")
        check(not tdir.exists(), f"target/ still exists after godel clean")
        check(not (ws / ".godel-cache").exists(), f".godel-cache/ still exists after godel clean")

        # Second `godel clean` is a clean 0-file no-op
        r_cln2, _ = run_godel(["clean"], cwd=ws)
        check(r_cln2.returncode == 0 and "Removed 0 files" in strip_ansi(r_cln2.stdout), f"second clean failed: {r_cln2.stdout!r}")

        # `godel clean --help` and `godel help clean`
        for hargs in [["clean", "--help"], ["help", "clean"]]:
            rh, _ = run_godel(hargs, cwd=ws)
            check(rh.returncode == 0 and "Usage: godel clean" in strip_ansi(rh.stdout), f"{hargs} failed: {rh.stdout!r}")

        # Test `GODEL_TARGET_DIR` shared across TWO separate worktree directories!
        shared = td / "shared_target"
        wt1 = td / "wt1"
        wt2 = td / "wt2"
        wt1.mkdir()
        wt2.mkdir()
        a1, b1 = make_workspace(wt1)
        a2, b2 = make_workspace(wt2)
        age_files([a1, b1, a2, b2])

        env_sh = {"GODEL_TARGET_DIR": str(shared)}
        r_w1, _ = run_godel(["prove"], cwd=wt1, env_extra=env_sh)
        check(r_w1.returncode == 0, f"wt1 prove failed:\n{r_w1.stdout}\n{r_w1.stderr}")
        check(not (wt1 / "target").exists(), "wt1 should NOT create local target/ when GODEL_TARGET_DIR is set")
        check((shared / "cache" / "prove").is_dir(), "expected shared_target/cache/prove/")
        check((shared / "cache" / "meta").is_dir(), "expected shared_target/cache/meta/")

        # Now prove wt2 using the EXACT SAME `GODEL_TARGET_DIR` -> hits shared GPROVE/GMET01 cache!
        r_w2, dt_w2 = run_godel(["prove", "--json"], cwd=wt2, env_extra=env_sh)
        check(r_w2.returncode == 0, f"wt2 prove failed:\n{r_w2.stdout}\n{r_w2.stderr}")
        check(not (wt2 / "target").exists(), "wt2 should NOT create local target/ when GODEL_TARGET_DIR is set")
        j_w2 = json.loads(r_w2.stdout)
        check(len(j_w2["files"]) == 2, f"expected 2 files in wt2 json: {j_w2}")
        for fentry in j_w2["files"]:
            check(fentry["ok"] and fentry["cached"], f"expected shared GODEL_TARGET_DIR cache hit in wt2: {fentry}")

        # `GODEL_TARGET_DIR=<shared> godel clean` cleans `<shared>`!
        r_cln_sh, _ = run_godel(["clean"], cwd=wt2, env_extra=env_sh)
        check(r_cln_sh.returncode == 0 and not shared.exists(), f"GODEL_TARGET_DIR clean failed: {r_cln_sh.stdout!r}")

    print(f"  [PASS] unified target/ layout, GMET01+GMTH01 headers, GODEL_TARGET_DIR sharing (wt2={dt_w2:.1f} ms), and godel clean")


def test_2_early_cutoff_proof_and_sound_invalidation() -> None:
    print("[Test 2] Split-Hash `.gmeta` Early-Cutoff (< 25 ms, 0 VCs re-run on B) & Sound Invalidation...")
    with tempfile.TemporaryDirectory(prefix="godel-gmeta-cutoff-") as td_s:
        ws = Path(td_s)
        mod_a, mod_b = make_workspace(ws, body_variant=0)
        age_files([mod_a, mod_b])

        # 1. Cold prove of workspace (A + B)
        r_cold, dt_cold = run_godel(["prove", "--json"], cwd=ws)
        check(r_cold.returncode == 0, f"cold workspace prove failed:\n{r_cold.stdout}\n{r_cold.stderr}")
        j_cold = json.loads(r_cold.stdout)
        check(len(j_cold["files"]) == 2 and all(f["ok"] for f in j_cold["files"]), f"bad cold json: {j_cold}")

        # Verify standalone warm prove of B first (populates B's GFP02 record)
        r_b_warm, _ = run_godel(["prove", "app/src/main.gl"], cwd=ws)
        check(r_b_warm.returncode == 0, f"warm B failed:\n{r_b_warm.stderr}")

        # 2. Edit A's fn implementation body & theorem proof script WITHOUT changing signature/requires/ensures!
        write_mod_a(mod_a, body_variant=1)

        # 2a. Standalone `godel prove app/src/main.gl`: MUST hit GMET01 early-cutoff in < 25 ms with 0 VCs re-run!
        r_b_ec, dt_b_ec = run_godel(["prove", "--trace", "app/src/main.gl"], cwd=ws)
        check(r_b_ec.returncode == 0, f"early-cutoff B failed:\n{r_b_ec.stdout}\n{r_b_ec.stderr}")
        b_out = strip_ansi(r_b_ec.stdout)
        b_err = strip_ansi(r_b_ec.stderr)
        check("(cached)" in b_out, f"expected (cached) on B after A body-only edit:\n{b_out}")
        check("GMET01 spec_api_hash early-cutoff" in b_err, f"expected GMET01 early-cutoff trace on B:\n{b_err}")
        check(dt_b_ec < 25.0, f"early-cutoff B took {dt_b_ec:.1f} ms (gate: < 25 ms)")

        # 2b. Another body-only edit to A -> run bare workspace `godel prove --json`:
        #     A MUST re-prove (cached=false), while B MUST hit GMET01 early-cutoff (cached=true, 0 VCs re-run, < 25 ms)!
        write_mod_a(mod_a, body_variant=2)
        r_ws_ec, _ = run_godel(["prove", "--json"], cwd=ws)
        check(r_ws_ec.returncode == 0, f"workspace early-cutoff failed:\n{r_ws_ec.stdout}\n{r_ws_ec.stderr}")
        j_ws = json.loads(r_ws_ec.stdout)
        check(len(j_ws["files"]) == 2, f"expected 2 files: {j_ws}")
        fa, fb = j_ws["files"][0], j_ws["files"][1]
        check(fa["ok"] and not fa["cached"], f"expected A to re-prove after body edit: {fa}")
        check(fb["ok"] and fb["cached"], f"expected B to hit GMET01 early-cutoff (cached=true): {fb}")
        check(fb["elapsed_ms"] < 25, f"expected B elapsed_ms < 25 ms, got {fb['elapsed_ms']} ms")
        check(all(d["cached"] for d in fb["decls"]), f"expected 0 VCs re-run in B: {fb['decls']}")

        # 2c. Multi-file batch `godel prove corelib/src/corelib.gl app/src/main.gl`:
        #     Cold-prime batch cache, then edit A body -> A re-proves while B hits GPROVE_FILE_V2 cache!
        r_bat0, _ = run_godel(["prove", "--path", str(ws / "corelib" / "src"), str(mod_a), str(mod_b)], cwd=ws)
        check(r_bat0.returncode == 0, f"batch cold failed:\n{r_bat0.stdout}\n{r_bat0.stderr}")
        write_mod_a(mod_a, body_variant=1)
        r_bat1, _ = run_godel(["prove", "--json", "--path", str(ws / "corelib" / "src"), str(mod_a), str(mod_b)], cwd=ws)
        check(r_bat1.returncode == 0, f"batch early-cutoff failed:\n{r_bat1.stdout}\n{r_bat1.stderr}")
        j_bat = json.loads(r_bat1.stdout)
        check(len(j_bat["files"]) == 2, f"expected 2 batch files: {j_bat}")
        check(j_bat["files"][0]["ok"] and not j_bat["files"][0]["cached"], f"expected batch A to re-prove: {j_bat['files'][0]}")
        check(j_bat["files"][1]["ok"] and j_bat["files"][1]["cached"], f"expected batch B to hit early-cutoff: {j_bat['files'][1]}")

        # 3a. Sound Invalidation Test 1: Change A's `ensures` contract -> B MUST re-prove and FAIL!
        write_mod_a(mod_a, body_variant=0, ensures_plus=1)
        r_inv1, _ = run_godel(["prove", "app/src/main.gl"], cwd=ws)
        check(r_inv1.returncode == 1, f"changing A's ensures contract MUST invalidate B and fail! out={r_inv1.stdout!r} err={r_inv1.stderr!r}")
        inv1_err = strip_ansi(r_inv1.stderr)
        check("refuted" in inv1_err or "open obligation" in inv1_err, f"expected proof failure diagnostic in B:\n{inv1_err}")

        # Restore A -> B passes again
        write_mod_a(mod_a, body_variant=0, ensures_plus=0, spec_bonus=1)
        r_ok1, _ = run_godel(["prove", "app/src/main.gl"], cwd=ws)
        check(r_ok1.returncode == 0, f"expected B to pass after restoring A:\n{r_ok1.stderr}")

        # 3b. Sound Invalidation Test 2: Change non-opaque `spec fn bonus_val` in A -> B MUST re-prove and FAIL!
        write_mod_a(mod_a, body_variant=0, ensures_plus=0, spec_bonus=2)
        r_inv2, _ = run_godel(["prove", "app/src/main.gl"], cwd=ws)
        check(r_inv2.returncode == 1, f"changing A's non-opaque spec fn MUST invalidate B and fail! out={r_inv2.stdout!r} err={r_inv2.stderr!r}")

        # 3c. Sound Invalidation Test 3: Syntax error in A -> B MUST invalidate and report parse error!
        mod_a.write_text("module corelib\nfn broken(x: u32 -> {\n", encoding="utf-8")
        r_inv3, _ = run_godel(["prove", "app/src/main.gl"], cwd=ws)
        check(r_inv3.returncode != 0, f"syntax error in A MUST invalidate B and fail!")

    print(
        f"  [PASS] GMET01 early-cutoff: standalone B={dt_b_ec:.1f} ms (< 25 ms, 0 VCs re-run), "
        f"workspace B={fb['elapsed_ms']} ms (0 VCs re-run), batch B cached, "
        f"sound invalidation on ensures/spec/parse-error verified!"
    )


def main() -> int:
    print(f"Running FB_5_TARGET_GMETA suite with {GODEL}")
    test_1_target_layout_env_and_clean()
    test_2_early_cutoff_proof_and_sound_invalidation()
    print("\nALL TARGET & SPLIT-HASH .GMETA TESTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
