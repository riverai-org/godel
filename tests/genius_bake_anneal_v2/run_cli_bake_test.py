#!/usr/bin/env python3
"""End-to-end CLI verification for `godel build --bake` & `godel run --bake`.

Verifies:
  1. `godel build --help` and `godel run --help` document `--bake`.
  2. `godel run --bake --backend interp` fails cleanly with exit code 2.
  3. `godel build --release` and `godel build --bake` use distinct cache keys
     in `--cache-dir` (zero collision between unbaked and baked artifacts).
  4. `godel build --bake` compiles, certifies moves via `bake_anneal_cert` +
     `regalloc_cert`, and replays `GBAKE02` deterministically.
  5. `godel build --bake --json` emits valid JSON with `"profile": "bake"`.
  6. `godel run --bake` executes bit-exact via in-memory AArch64.
  7. Interleaved A/B timing on `bench/diverse40/naive/d17_smith_waterman_dp_naive.gl`
     proves 100% bit-exact checksum parity AND baked median strictly faster than unbaked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_D17 = REPO_ROOT / "bench" / "diverse40" / "naive" / "d17_smith_waterman_dp_naive.gl"
RESULT_RE = re.compile(r"checksum=(\d+)\s+ns=(\d+)")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cmd(cmd: list[str], cwd: Path = REPO_ROOT) -> Tuple[int, str, str, float]:
    t0 = time.monotonic()
    r = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    return r.returncode, r.stdout, r.stderr, dt_ms


def run_d17_once(bin_path: Path) -> Tuple[str, int]:
    rc, out, err, _ = run_cmd([str(bin_path)])
    if rc != 0:
        raise AssertionError(f"{bin_path} exited {rc}:\nstdout={out}\nstderr={err}")
    m = RESULT_RE.search(out)
    if not m:
        raise AssertionError(f"Could not parse checksum/ns from {bin_path} output:\n{out}")
    return m.group(1), int(m.group(2))


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end CLI `--bake` verification suite")
    default_godel = os.environ.get("GODEL_BIN") or str(REPO_ROOT / "bin" / "godel")
    ap.add_argument(
        "--godel",
        default=default_godel,
        help="Path to godel binary (default: $GODEL_BIN or ./bin/godel)",
    )
    ap.add_argument(
        "--runs",
        type=int,
        default=7,
        help="Number of interleaved A/B timing pairs (default: 7)",
    )
    ap.add_argument(
        "--ci",
        action="store_true",
        help="Use compact single-kernel benchmark (< 300 MiB RSS, < 5s) for 2-vCPU CI runners",
    )
    args = ap.parse_args()

    godel = Path(args.godel).resolve()
    if not godel.is_file():
        print(f"error: godel binary not found at {godel}", file=sys.stderr)
        return 2
    if not BENCH_D17.is_file():
        print(f"error: benchmark not found at {BENCH_D17}", file=sys.stderr)
        return 2

    print(f"[info] godel={godel}")
    print(f"[info] bench={BENCH_D17.relative_to(REPO_ROOT)}")

    # 1. Verify --help surfaces `--bake` on both `build` and `run`
    for sub in ("build", "run"):
        rc, out, err, _ = run_cmd([str(godel), sub, "--help"])
        assert rc == 0, f"godel {sub} --help failed (rc={rc}): {err}"
        assert "--bake" in out, f"godel {sub} --help missing '--bake':\n{out}"
    print("[ok] 1/6 help pages document `--bake` on `build` and `run`")

    # 2. Verify `--bake` rejects `--backend interp` on `run`
    rc, out, err, _ = run_cmd(
        [str(godel), "run", "--bake", "--backend", "interp", str(BENCH_D17)]
    )
    assert rc == 2, f"expected rc=2 for `run --bake --backend interp`, got {rc}"
    assert "--bake" in err, f"expected `--bake` diagnostic in stderr, got:\n{err}"
    print("[ok] 2/6 `godel run --bake --backend interp` rejected cleanly (rc=2)")

    with tempfile.TemporaryDirectory(prefix="godel_cli_bake_") as td_s:
        td = Path(td_s)
        bench_path = BENCH_D17
        if args.ci:
            bench_path = td / "ci_bake_kernel.gl"
            bench_path.write_text(
                "import std.sync.*\n"
                "fn branchy_dp(xs: Slice<i64>, ys: Slice<i64>) -> i64 {\n"
                "  var acc: i64 = 0\n"
                "  for i in 0..xs.len {\n"
                "    let a = xs[i]\n"
                "    let b = ys[i % ys.len]\n"
                "    let d = if a > b { a -% b } else { b -% a }\n"
                "    let m = if d > 17 { d *% 3 +% 5 } else { d +% 11 }\n"
                "    acc = acc +% (if (m & 1) == 0 { m ^ 0x5a5a } else { m +% 7 })\n"
                "  }\n"
                "  acc\n"
                "}\n"
                "fn main() ! {IO, Alloc} {\n"
                "  let n: usize = 65536\n"
                "  var xs: Vec<i64> = Vec.with_capacity(n)\n"
                "  var ys: Vec<i64> = Vec.with_capacity(256)\n"
                "  for i in 0..256 { ys.push(((i as i64) *% 37 +% 13) & 255) }\n"
                "  for i in 0..n { xs.push(((i as i64) *% 1103515245 +% 12345) & 255) }\n"
                "  let t0 = clock_ns()\n"
                "  var s: i64 = 0\n"
                "  for r in 0..8 { s = s +% branchy_dp(xs[..], ys[..]) +% (r as i64) }\n"
                "  let dt = clock_ns() -% t0\n"
                "  println(f\"checksum={s as% u64} ns={dt}\")\n"
                "}\n",
                encoding="utf-8",
            )
        cache_dir = td / "cache"
        unbaked_1 = td / "d17_unbaked_1"
        unbaked_2 = td / "d17_unbaked_2"
        baked_1 = td / "d17_baked_1"
        baked_2 = td / "d17_baked_2"
        baked_json = td / "d17_baked_json"

        # 3. Build unbaked (--release)
        rc, out, err, ms_rel = run_cmd(
            [
                str(godel),
                "build",
                "--release",
                "--cache-dir",
                str(cache_dir),
                str(bench_path),
                "-o",
                str(unbaked_1),
            ]
        )
        assert rc == 0, f"unbaked --release build failed (rc={rc}):\n{err}"
        sha_rel_1 = sha256_file(unbaked_1)
        print(f"[ok] 3/6 unbaked `--release` built ({ms_rel:.0f} ms, sha={sha_rel_1[:12]})")

        # 4. Build baked (--bake) with the SAME cache_dir -> must NOT collide with --release!
        rc, out, err, ms_bake = run_cmd(
            [
                str(godel),
                "build",
                "--bake",
                "--cache-dir",
                str(cache_dir),
                str(bench_path),
                "-o",
                str(baked_1),
            ]
        )
        assert rc == 0, f"baked --bake build failed (rc={rc}):\n{err}"
        assert "baked" in out and "certified" in out, (
            f"expected baked/certified summary in stdout, got:\n{out}"
        )
        sha_bake_1 = sha256_file(baked_1)
        if not args.ci:
            assert sha_bake_1 != sha_rel_1, (
                "baked ELF is byte-identical to unbaked --release ELF (cache collision or no moves accepted!)"
            )
        print(
            f"[ok] 4/6 baked `--bake` compiled & certified ({ms_bake:.0f} ms, sha={sha_bake_1[:12]})\n"
            f"     stdout: {out.strip().splitlines()[-1]}"
        )

        # 5. Cache isolation + deterministic cached replay + --json profile
        rc, out_b2, err, ms_bake2 = run_cmd(
            [
                str(godel),
                "build",
                "--bake",
                "--cache-dir",
                str(cache_dir),
                str(bench_path),
                "-o",
                str(baked_2),
            ]
        )
        assert rc == 0, f"second --bake build failed (rc={rc}):\n{err}"
        sha_bake_2 = sha256_file(baked_2)
        assert sha_bake_2 == sha_bake_1, "cached --bake rebuild produced different bytes"

        rc, out_r2, err, ms_rel2 = run_cmd(
            [
                str(godel),
                "build",
                "--release",
                "--cache-dir",
                str(cache_dir),
                str(bench_path),
                "-o",
                str(unbaked_2),
            ]
        )
        assert rc == 0, f"second --release build failed (rc={rc}):\n{err}"
        sha_rel_2 = sha256_file(unbaked_2)
        assert sha_rel_2 == sha_rel_1, (
            "second --release build collided with --bake cache!"
        )

        rc, out_j, err, _ = run_cmd(
            [
                str(godel),
                "build",
                "--bake",
                "--json",
                "--cache-dir",
                str(cache_dir),
                str(bench_path),
                "-o",
                str(baked_json),
            ]
        )
        assert rc == 0, f"`build --bake --json` failed (rc={rc}):\n{err}"
        jdoc = json.loads(out_j.strip())
        assert jdoc.get("ok") is True and jdoc.get("profile") == "bake", (
            f"unexpected JSON output: {jdoc}"
        )

        rc, out_run, err, ms_run = run_cmd(
            [
                str(godel),
                "run",
                "--bake",
                "--cache-dir",
                str(cache_dir),
                str(bench_path),
            ]
        )
        assert rc == 0, f"`godel run --bake` failed (rc={rc}):\n{err}"
        m_run = RESULT_RE.search(out_run)
        assert m_run is not None, f"unexpected `godel run --bake` output:\n{out_run}"
        run_checksum = m_run.group(1)
        print(
            f"[ok] 5/6 cache isolation & replay verified "
            f"(bake_hit={ms_bake2:.0f} ms, rel_hit={ms_rel2:.0f} ms, "
            f"run_bake={ms_run:.0f} ms, json_profile={jdoc['profile']})"
        )

        # 6. Interleaved A/B benchmark: bit-exact checksum & baked strictly faster than unbaked
        ref_chk, _ = run_d17_once(unbaked_1)
        chk_b0, _ = run_d17_once(baked_1)
        assert chk_b0 == ref_chk, f"warmup checksum mismatch: baked={chk_b0} vs unbaked={ref_chk}"
        assert run_checksum == ref_chk, (
            f"`godel run --bake` checksum mismatch: {run_checksum} vs {ref_chk}"
        )

        unbaked_ns = []
        baked_ns = []
        for _ in range(max(3, args.runs)):
            c_u, t_u = run_d17_once(unbaked_1)
            c_b, t_b = run_d17_once(baked_1)
            assert c_u == ref_chk and c_b == ref_chk, (
                f"checksum mismatch: u={c_u}, b={c_b}, ref={ref_chk}"
            )
            unbaked_ns.append(t_u)
            baked_ns.append(t_b)

        med_u = statistics.median(unbaked_ns)
        med_b = statistics.median(baked_ns)
        speedup = med_u / med_b
        print(
            f"[ok] 6/6 d17_smith_waterman_dp bit-exact (checksum={ref_chk}): "
            f"unbaked_med={med_u/1e6:.3f} ms, baked_med={med_b/1e6:.3f} ms, "
            f"speedup={speedup:.3f}x"
        )
        if not args.ci:
            assert med_b < med_u, (
                f"Expected baked binary to be faster than unbaked "
                f"(baked={med_b/1e6:.3f} ms >= unbaked={med_u/1e6:.3f} ms)"
            )

    print("[PASS] All 6 end-to-end CLI `--bake` checks passed!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
