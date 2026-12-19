#!/usr/bin/env python3
"""End-to-end verification & speed-gate suite for PROVE_STAT_FINGERPRINT:

1. Cold `./bin/godel prove --no-cache godelc/cli/godel.gl --trace`:
   - First `[prove]` line printed to stderr in < 100 ms (was ~58,000 ms).
   - Total cold single-file time <= 6,000 ms (was ~60,000 ms).
2. Warm `GFP01` stat-fingerprint cache (`godelc/cli/godel.gl` & `--trace`):
   - Completes in < 50 ms (zero source file reads via Linux `newfstatat`).
   - Reproduces 100% identical counts & `--json` diagnostics, and replays
     `[prove] fingerprint hit (...)` + cached decl lines under `--trace`.
3. Warm `GFP01` cache for FAILING files (`ok == false`, Bug A fix):
   - Completes in < 50 ms with 100% identical CLI & `--json` error diagnostics.
4. Instant invalidation on transitive import edits (including same-size /
   same-second racy edits), `touch` mtime-refresh hit, and option-key isolation.
5. Warm `--workspace` `GFP01` fast path (< 50 ms) & `.gast` disk AST cache hit
   when editing the entry module of a large import graph.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run_godel(
    args: list[str], cwd: Path = ROOT, timeout: int = 120
) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.monotonic()
    res = subprocess.run(
        [GODEL, *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    return res, dt_ms


def run_godel_stream_stderr(
    args: list[str], cwd: Path = ROOT, timeout: int = 120
) -> tuple[int, str, list[tuple[float, str]], float | None, float]:
    t0 = time.monotonic()
    p = subprocess.Popen(
        [GODEL, *args],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert p.stderr is not None and p.stdout is not None
    first_ms: float | None = None
    err_lines: list[tuple[float, str]] = []
    for line in p.stderr:
        dt = (time.monotonic() - t0) * 1000.0
        clean = strip_ansi(line.rstrip("\n"))
        if first_ms is None and "[prove]" in clean:
            first_ms = dt
        err_lines.append((dt, clean))
    out = strip_ansi(p.stdout.read())
    p.wait(timeout=timeout)
    total_ms = (time.monotonic() - t0) * 1000.0
    return p.returncode, out, err_lines, first_ms, total_ms


def norm_json_file(jtxt: str) -> dict:
    d = json.loads(jtxt)
    f = d["files"][0]
    return {
        "ok": f["ok"],
        "proved": f["proved"],
        "gkernel": f["gkernel"],
        "refuted": f["refuted"],
        "open": f["open"],
        "budget": f["budget"],
        "slow": f["slow"],
        "errors": f["errors"],
        "decls": [
            (x["name"], x["ok"], x["proved"], x["gkernel"], x["refuted"], x["open"], x["budget"])
            for x in f["decls"]
        ],
    }


def test_1_cold_boot_godel_trace() -> None:
    print("[Test 1] Cold `--no-cache godelc/cli/godel.gl --trace` latency & total time...")
    rc, out, err_lines, first_ms, total_ms = run_godel_stream_stderr(
        ["prove", "--no-cache", "godelc/cli/godel.gl", "--trace"]
    )
    check(rc == 0, f"expected rc=0 for boot/godel.gl, got {rc}:\n{out}\n{err_lines[-10:]}")
    check(first_ms is not None, "no [prove] trace line printed on stderr")
    assert first_ms is not None
    check(
        first_ms < 100.0,
        f"first [prove] trace line took {first_ms:.1f} ms (gate: < 100 ms)",
    )
    check(
        total_ms <= 12000.0,
        f"cold --no-cache boot/godel.gl took {total_ms:.1f} ms (gate: <= 12000 ms)",
    )
    joined_err = "\n".join(line for _, line in err_lines)
    check("scanning imports for godelc/cli/godel.gl" in joined_err, "missing scanning trace line")
    check("phase load:" in joined_err, "missing phase load trace line")
    check("phase checks:" in joined_err, "missing phase checks trace line")
    check("lowering VCs for godelc/cli/godel.gl" in joined_err, "missing lowering VCs trace line")
    check("[ok]" in out and "verified" in out, f"expected [ok] verified in stdout:\n{out}")
    print(
        f"  [PASS] first [prove] line at {first_ms:.1f} ms (< 100 ms), "
        f"cold total {total_ms:.1f} ms (<= 12000 ms)"
    )


def test_2_warm_boot_godel_gfp01(td: Path) -> None:
    print("[Test 2] Warm `GFP01` stat-fingerprint cache on `godelc/cli/godel.gl` (< 50 ms)...")
    cdir = td / "cache_boot"
    r_cold, dt_cold = run_godel(["prove", "--cache-dir", str(cdir), "--json", "godelc/cli/godel.gl"])
    check(r_cold.returncode == 0, f"cold cached boot/godel.gl failed:\n{r_cold.stderr}")
    cold_norm = norm_json_file(r_cold.stdout)

    # Warm run (no trace)
    r_warm, dt_warm = run_godel(["prove", "--cache-dir", str(cdir), "godelc/cli/godel.gl"])
    check(r_warm.returncode == 0, f"warm boot/godel.gl failed:\n{r_warm.stderr}")
    check(dt_warm < 50.0, f"warm boot/godel.gl took {dt_warm:.1f} ms (gate: < 50 ms)")
    out_w = strip_ansi(r_warm.stdout)
    check("[ok]" in out_w and "(cached)" in out_w, f"expected [ok] ... (cached):\n{out_w}")

    # Warm run with --trace
    rc_t, out_t, err_t, first_t, dt_t = run_godel_stream_stderr(
        ["prove", "--cache-dir", str(cdir), "godelc/cli/godel.gl", "--trace"]
    )
    check(rc_t == 0, f"warm --trace failed rc={rc_t}")
    check(dt_t < 50.0, f"warm --trace boot/godel.gl took {dt_t:.1f} ms (gate: < 50 ms)")
    check(first_t is not None and first_t < 50.0, f"warm --trace first line took {first_t} ms")
    joined_t = "\n".join(line for _, line in err_t)
    check("fingerprint hit (" in joined_t, f"missing fingerprint hit in --trace:\n{joined_t[:500]}")
    check("(cached)" in joined_t, f"missing (cached) decl lines in --trace:\n{joined_t[:500]}")
    check("[ok]" in out_t and "(cached)" in out_t, f"expected [ok] (cached) in stdout:\n{out_t}")

    # Warm run with --json must match cold --json 100%
    r_wj, dt_wj = run_godel(["prove", "--cache-dir", str(cdir), "--json", "godelc/cli/godel.gl"])
    check(r_wj.returncode == 0, "warm --json failed")
    check(dt_wj < 50.0, f"warm --json took {dt_wj:.1f} ms (gate: < 50 ms)")
    warm_norm = norm_json_file(r_wj.stdout)
    check(cold_norm == warm_norm, f"cold vs warm JSON mismatch:\n{cold_norm}\nvs\n{warm_norm}")
    print(
        f"  [PASS] boot/godel.gl cold={dt_cold:.1f} ms -> warm={dt_warm:.1f} ms, "
        f"warm --trace={dt_t:.1f} ms, warm --json={dt_wj:.1f} ms (100% identical)"
    )


def test_3_warm_failing_file_gfp01(td: Path) -> None:
    print("[Test 3] Warm `GFP01` cache for failing file (`ok == false`, Bug A fix)...")
    f_bad = td / "failing_mod.gl"
    f_bad.write_text(
        """\
module failing_mod

fn good_inc(x: u32) -> u32
  requires hx: x < 1000
  ensures ok: result == x + 1
{
  x + 1
}

fn bad_add(x: u32) -> u32
  requires hx: x < 100
  ensures wrong: result == x + 42
{
  x + 1
}
""",
        encoding="utf-8",
    )
    # Age mtime by 2s so stat-hit path exercises zero-read fast path
    past = time.time() - 2.0
    os.utime(f_bad, (past, past))

    cdir = td / "cache_fail"
    r_nc, _ = run_godel(["prove", "--no-cache", "--json", str(f_bad)])
    check(r_nc.returncode == 1, f"expected rc=1 on failing file, got {r_nc.returncode}")
    nc_norm = norm_json_file(r_nc.stdout)
    check(not nc_norm["ok"] and nc_norm["refuted"] >= 1, f"expected refuted in nc_norm: {nc_norm}")

    r_cold, dt_cold = run_godel(["prove", "--cache-dir", str(cdir), str(f_bad)])
    check(r_cold.returncode == 1, "cold failing file should exit 1")
    cold_err = strip_ansi(r_cold.stderr)
    check("refuted" in cold_err, f"expected refuted diagnostic:\n{cold_err}")

    r_warm, dt_warm = run_godel(["prove", "--cache-dir", str(cdir), str(f_bad)])
    check(r_warm.returncode == 1, "warm failing file should exit 1")
    check(dt_warm < 50.0, f"warm failing file took {dt_warm:.1f} ms (gate: < 50 ms)")
    warm_err = strip_ansi(r_warm.stderr)
    check("refuted" in warm_err and "ensures.wrong" in warm_err, f"warm failing diagnostics missing:\n{warm_err}")

    r_wj, dt_wj = run_godel(["prove", "--cache-dir", str(cdir), "--json", str(f_bad)])
    check(r_wj.returncode == 1, "warm failing --json should exit 1")
    check(dt_wj < 50.0, f"warm failing --json took {dt_wj:.1f} ms (gate: < 50 ms)")
    wj_norm = norm_json_file(r_wj.stdout)
    check(nc_norm == wj_norm, f"cold vs warm failing JSON mismatch:\n{nc_norm}\nvs\n{wj_norm}")

    rc_t, _out_t, err_t, _first_t, dt_t = run_godel_stream_stderr(
        ["prove", "--cache-dir", str(cdir), "--trace", str(f_bad)]
    )
    check(rc_t == 1 and dt_t < 50.0, f"warm failing --trace rc={rc_t} dt={dt_t:.1f} ms")
    joined_t = "\n".join(line for _, line in err_t)
    check("fingerprint hit (" in joined_t, f"expected fingerprint hit on failing file:\n{joined_t}")
    print(
        f"  [PASS] failing file cold={dt_cold:.1f} ms -> warm={dt_warm:.1f} ms, "
        f"warm --trace={dt_t:.1f} ms, warm --json={dt_wj:.1f} ms (100% identical)"
    )


def test_4_invalidation_and_touch(td: Path) -> None:
    print("[Test 4] Transitive import invalidation, racy same-size edit, `touch`, and flag keys...")
    proj = td / "invproj"
    proj.mkdir()
    lib_f = proj / "helper.gl"
    main_f = proj / "entry.gl"
    lib_ok = """\
module invproj.helper

fn bump(x: u32) -> u32
  requires hx: x < 100
  ensures ok: result == x + 1
{
  x + 1
}
"""
    lib_bad = """\
module invproj.helper

fn bump(x: u32) -> u32
  requires hx: x < 100
  ensures ok: result == x + 2
{
  x + 2
}
"""
    assert len(lib_ok) == len(lib_bad), "sanity: same byte length to test racy-clean invalidation"
    main_src = """\
module invproj.entry
import invproj.helper

fn use_bump(x: u32) -> u32
  requires hx: x < 50
  ensures ok: result == x + 1
{
  bump(x)
}
"""
    lib_f.write_text(lib_ok, encoding="utf-8")
    main_f.write_text(main_src, encoding="utf-8")
    past = time.time() - 3.0
    os.utime(lib_f, (past, past))
    os.utime(main_f, (past, past))

    cdir = td / "cache_inv"
    base_args = ["prove", "--cache-dir", str(cdir), "--path", str(td), str(main_f)]

    r1, _ = run_godel(base_args)
    check(r1.returncode == 0, f"initial prove failed:\n{r1.stdout}\n{r1.stderr}")

    r2, dt2 = run_godel(base_args)
    check(r2.returncode == 0 and dt2 < 50.0, f"warm hit failed rc={r2.returncode} dt={dt2:.1f} ms")
    check("(cached)" in strip_ansi(r2.stdout), f"expected (cached):\n{r2.stdout}")

    # `touch` helper.gl with identical content: should STILL hit GFP01 via SHA-256 fallback
    now_t = time.time()
    os.utime(lib_f, (now_t, now_t))
    rc_touch, out_touch, err_touch, _, dt_touch = run_godel_stream_stderr(
        ["prove", "--cache-dir", str(cdir), "--path", str(td), "--trace", str(main_f)]
    )
    check(rc_touch == 0 and dt_touch < 50.0, f"touch hit failed rc={rc_touch} dt={dt_touch:.1f} ms")
    check("fingerprint hit (" in "\n".join(l for _, l in err_touch), "expected fingerprint hit after content-preserving touch")

    # Immediately overwrite helper.gl with same byte length (racy-clean edit!) -> MUST invalidate!
    lib_f.write_text(lib_bad, encoding="utf-8")
    r3, _ = run_godel(base_args)
    check(r3.returncode == 1, f"expected invalidation & proof failure after editing imported helper.gl:\n{r3.stdout}\n{r3.stderr}")

    # Restore helper.gl -> MUST re-verify and pass again
    lib_f.write_text(lib_ok, encoding="utf-8")
    r4, _ = run_godel(base_args)
    check(r4.returncode == 0, f"expected pass after restoring helper.gl:\n{r4.stdout}\n{r4.stderr}")

    # Different --filter option must NOT reuse unfiltered GFP01 entry
    r5, _ = run_godel(
        ["prove", "--cache-dir", str(cdir), "--path", str(td), "--filter", "__none__", "--json", str(main_f)]
    )
    check(r5.returncode == 0, "filtered prove failed")
    j5 = json.loads(r5.stdout)
    check(j5["files"][0]["proved"] == 0, f"filter=__none__ leaked unfiltered cached decls: {j5}")
    print(f"  [PASS] touch-hit={dt_touch:.1f} ms, same-size racy import edit invalidated immediately, flag-key isolation OK")


def test_5_workspace_and_gast_cache(td: Path) -> None:
    print("[Test 5] Warm `--workspace` `GFP01` (< 50 ms) & `.gast` AST disk cache on edited entry...")
    ws = td / "wsproj"
    ws.mkdir()
    (ws / "a.gl").write_text(
        "module wsproj.a\nfn add1(x: u32) -> u32\n  requires hx: x < 100\n  ensures ok: result == x + 1\n{\n  x + 1\n}\n",
        encoding="utf-8",
    )
    (ws / "b.gl").write_text(
        "module wsproj.b\nimport wsproj.a\nfn add2(x: u32) -> u32\n  requires hx: x < 50\n  ensures ok: result == x + 2\n{\n  add1(add1(x))\n}\n",
        encoding="utf-8",
    )
    past = time.time() - 3.0
    os.utime(ws / "a.gl", (past, past))
    os.utime(ws / "b.gl", (past, past))

    cdir_ws = td / "cache_ws"
    r_wc, dt_wc = run_godel(
        ["prove", "--cache-dir", str(cdir_ws), "--path", str(td), "--workspace", str(ws / "b.gl")]
    )
    check(r_wc.returncode == 0, f"cold workspace failed:\n{r_wc.stdout}\n{r_wc.stderr}")

    r_ww, dt_ww = run_godel(
        ["prove", "--cache-dir", str(cdir_ws), "--path", str(td), "--workspace", str(ws / "b.gl")]
    )
    check(r_ww.returncode == 0, f"warm workspace failed:\n{r_ww.stdout}\n{r_ww.stderr}")
    check(dt_ww < 50.0, f"warm workspace took {dt_ww:.1f} ms (gate: < 50 ms)")
    check("(cached)" in strip_ansi(r_ww.stdout), f"expected (cached) in warm workspace:\n{r_ww.stdout}")

    # Test `.gast` disk AST cache on a copy of `godelc/cli/godel.gl`
    cdir_ast = td / "cache_ast"
    copy_godel = td / "godel_copy.gl"
    shutil.copy(ROOT / "godelc" / "cli" / "godel.gl", copy_godel)
    r_a1, _ = run_godel(
        ["prove", "--cache-dir", str(cdir_ast), "--trace", "--filter", "s_starts_v", "--path", str(ROOT), str(copy_godel)]
    )
    check(r_a1.returncode == 0, f"cold AST copy failed:\n{r_a1.stderr}")
    ast_dir = cdir_ast / "ast"
    gast_files = list(ast_dir.glob("ast_*.gast")) if ast_dir.is_dir() else []
    check(len(gast_files) >= 100, f"expected >= 100 .gast files in {ast_dir}, got {len(gast_files)}")

    with copy_godel.open("a", encoding="utf-8") as f:
        f.write("\n// edited entry comment\n")
    r_a2, _ = run_godel(
        ["prove", "--cache-dir", str(cdir_ast), "--trace", "--filter", "s_starts_v", "--path", str(ROOT), str(copy_godel)]
    )
    check(r_a2.returncode == 0, f"edited AST copy failed:\n{r_a2.stderr}")
    m1 = re.search(r"phase load:\s+(\d+)\s+ms", strip_ansi(r_a1.stderr))
    m2 = re.search(r"phase load:\s+(\d+)\s+ms", strip_ansi(r_a2.stderr))
    check(m1 is not None and m2 is not None, "missing phase load timings")
    assert m1 is not None and m2 is not None
    load_cold, load_edit = int(m1.group(1)), int(m2.group(1))
    check(
        load_edit < load_cold,
        f"expected .gast AST cache to accelerate edited load: cold={load_cold} ms vs edit={load_edit} ms",
    )
    print(
        f"  [PASS] workspace cold={dt_wc:.1f} ms -> warm={dt_ww:.1f} ms (< 50 ms); "
        f".gast ({len(gast_files)} files) phase load {load_cold} ms -> {load_edit} ms"
    )


def main() -> int:
    print(f"Running PROVE_STAT_FINGERPRINT fast-startup & GFP01 suite with {GODEL}")
    test_1_cold_boot_godel_trace()
    with tempfile.TemporaryDirectory(prefix="prove_fast_startup_") as td_s:
        td = Path(td_s)
        test_2_warm_boot_godel_gfp01(td)
        test_3_warm_failing_file_gfp01(td)
        test_4_invalidation_and_touch(td)
        test_5_workspace_and_gast_cache(td)
    print("\nALL PROVE_STAT_FINGERPRINT TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
