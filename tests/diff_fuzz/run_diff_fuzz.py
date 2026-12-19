#!/usr/bin/env python3
"""Differential Miscompilation Fuzzer & Torture Harness for Godel.

Compiles and executes curated torture programs (`tests/diff_fuzz/torture_*.gl`)
plus N deterministic seeded generated programs (`gen_fuzz.py`) across all 5
execution engines and verifies 100% bit-exact stdout & exit-code agreement:

  1. linrun      : `$GODEL run --backend interp <prog.gl>`
  2. a64_chk     : `$GODEL build <prog.gl>` -> native AArch64 (checked)
  3. a64_unchk   : `$GODEL build --unchecked <prog.gl>` -> native AArch64 (unchecked)
  4. x86_64      : `$GODEL build --target x86_64-linux <prog.gl>` -> `qemu-x86_64`
  5. wasm32      : `$GODEL build --target wasm32-wasi <prog.gl>` -> `node` WASI runner

Usage:
  GODEL=./bin/godel python3 tests/diff_fuzz/run_diff_fuzz.py
  GODEL=./s2 python3 tests/diff_fuzz/run_diff_fuzz.py --seeds 120 --jobs 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import difflib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[2]
DIFF_DIR = pathlib.Path(__file__).resolve().parent
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"

ALL_ENGINES = ("linrun", "a64_chk", "a64_unchk", "x86_64", "wasm32")


@dataclass
class EngineResult:
    engine: str
    ok: bool
    stage: str  # "compile" | "run" | "ok"
    returncode: int
    stdout: bytes
    stderr: bytes
    elapsed_ms: float


def run_cmd(cmd: list[str], cwd: pathlib.Path, timeout: float) -> tuple[int, bytes, bytes]:
    try:
        p = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, bytes) else b""
        err = exc.stderr if isinstance(exc.stderr, bytes) else b""
        return 124, out, err + f"\n[TIMEOUT after {timeout}s]".encode()


def run_engine(
    engine: str,
    godel: str,
    src: pathlib.Path,
    work: pathlib.Path,
    timeout: float,
) -> EngineResult:
    t0 = time.monotonic()
    if engine == "linrun":
        rc, out, err = run_cmd([godel, "run", "--backend", "interp", str(src)], ROOT, timeout)
        dt = (time.monotonic() - t0) * 1000.0
        return EngineResult(engine, rc == 0, "ok" if rc == 0 else "run", rc, out, err, dt)

    if engine == "a64_chk":
        bin_path = work / "bin_a64_chk"
        rc, out, err = run_cmd([godel, "build", "--no-cache", str(src), "-o", str(bin_path)], ROOT, timeout)
        if rc != 0:
            return EngineResult(engine, False, "compile", rc, out, err, (time.monotonic() - t0) * 1000.0)
        rc, out, err = run_cmd([str(bin_path)], ROOT, timeout)
        return EngineResult(engine, rc == 0, "ok" if rc == 0 else "run", rc, out, err, (time.monotonic() - t0) * 1000.0)

    if engine == "a64_unchk":
        bin_path = work / "bin_a64_unchk"
        rc, out, err = run_cmd(
            [godel, "build", "--no-cache", "--unchecked", str(src), "-o", str(bin_path)], ROOT, timeout
        )
        if rc != 0:
            return EngineResult(engine, False, "compile", rc, out, err, (time.monotonic() - t0) * 1000.0)
        rc, out, err = run_cmd([str(bin_path)], ROOT, timeout)
        return EngineResult(engine, rc == 0, "ok" if rc == 0 else "run", rc, out, err, (time.monotonic() - t0) * 1000.0)

    if engine == "x86_64":
        bin_path = work / "bin_x64"
        rc, out, err = run_cmd(
            [godel, "build", "--no-cache", "--target", "x86_64-linux", str(src), "-o", str(bin_path)], ROOT, timeout
        )
        if rc != 0:
            return EngineResult(engine, False, "compile", rc, out, err, (time.monotonic() - t0) * 1000.0)
        rc, out, err = run_cmd(["qemu-x86_64", str(bin_path)], ROOT, timeout)
        return EngineResult(engine, rc == 0, "ok" if rc == 0 else "run", rc, out, err, (time.monotonic() - t0) * 1000.0)

    if engine == "wasm32":
        wasm_path = work / "bin.wasm"
        rc, out, err = run_cmd(
            [godel, "build", "--no-cache", "--target", "wasm32-wasi", str(src), "-o", str(wasm_path)], ROOT, timeout
        )
        if rc != 0:
            return EngineResult(engine, False, "compile", rc, out, err, (time.monotonic() - t0) * 1000.0)
        rc, out, err = run_cmd(["node", "--no-warnings", str(WASM_RUNNER), str(wasm_path)], ROOT, timeout)
        return EngineResult(engine, rc == 0, "ok" if rc == 0 else "run", rc, out, err, (time.monotonic() - t0) * 1000.0)

    raise ValueError(f"unknown engine: {engine}")


def test_one_program(
    label: str,
    src: pathlib.Path,
    godel: str,
    engines: tuple[str, ...],
    timeout: float,
) -> tuple[str, bool, str]:
    with tempfile.TemporaryDirectory(prefix=f"godel-df-{label}-") as td:
        work = pathlib.Path(td)
        results: list[EngineResult] = []
        for eng in engines:
            results.append(run_engine(eng, godel, src, work, timeout))

    failures = [r for r in results if not r.ok]
    if failures:
        lines = [f"FAIL [{label}] ({src}): engine error(s):"]
        for r in results:
            status = "OK" if r.ok else f"ERR({r.stage}, rc={r.returncode})"
            lines.append(f"  - {r.engine:10s}: {status} ({r.elapsed_ms:.0f}ms)")
            if not r.ok:
                err_txt = (r.stderr or r.stdout).decode("utf-8", errors="replace").strip()
                if err_txt:
                    for ln in err_txt.splitlines()[:12]:
                        lines.append(f"      {ln}")
        return label, False, "\n".join(lines)

    ref = results[0]
    mismatches = [r for r in results[1:] if r.stdout != ref.stdout]
    if mismatches:
        lines = [f"MISMATCH [{label}] ({src}): stdout diverged across backends!"]
        for r in results:
            lines.append(f"  - {r.engine:10s}: {len(r.stdout)} bytes ({r.elapsed_ms:.0f}ms)")
        ref_lines = ref.stdout.decode("utf-8", errors="replace").splitlines(keepends=True)
        for r in mismatches:
            got_lines = r.stdout.decode("utf-8", errors="replace").splitlines(keepends=True)
            lines.append(f"  --- diff {ref.engine} vs {r.engine} ---")
            diff = list(difflib.unified_diff(ref_lines, got_lines, fromfile=ref.engine, tofile=r.engine, n=2))
            for d in diff[:30]:
                lines.append("    " + d.rstrip("\n"))
        return label, False, "\n".join(lines)

    timing = " ".join(f"{r.engine}={r.elapsed_ms:.0f}ms" for r in results)
    return label, True, f"PASS [{label}] ({len(ref.stdout)}B exact match across {len(results)} engines; {timing})"


def main() -> int:
    ap = argparse.ArgumentParser(description="Godel 5-engine differential miscompilation fuzzer")
    ap.add_argument("--godel", default=os.environ.get("GODEL", str(ROOT / "bin" / "godel")))
    ap.add_argument("--seeds", type=int, default=120, help="Number of generated differential fuzz seeds (default: 120)")
    ap.add_argument("--seed-start", type=int, default=1, help="Starting seed number (default: 1)")
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4), help="Parallel worker count")
    ap.add_argument("--timeout", type=float, default=45.0, help="Per-engine compile/run timeout seconds")
    ap.add_argument("--only-torture", action="store_true", help="Run only curated torture_*.gl tests")
    ap.add_argument("--only-fuzz", action="store_true", help="Run only generated fuzz seeds")
    ap.add_argument("--filter", default="", help="Substring filter on test label")
    ap.add_argument(
        "--engines",
        default=",".join(ALL_ENGINES),
        help=f"Comma-separated engines (default: {','.join(ALL_ENGINES)})",
    )
    ap.add_argument("--keep-failures", default="", help="Directory to copy failing generated .gl programs into")
    args = ap.parse_args()

    godel = str(pathlib.Path(args.godel).resolve())
    if not os.path.isfile(godel) or not os.access(godel, os.X_OK):
        print(f"ERROR: godel binary not executable: {godel}", file=sys.stderr)
        return 2

    engines = tuple(e.strip() for e in args.engines.split(",") if e.strip())
    for e in engines:
        if e not in ALL_ENGINES:
            print(f"ERROR: unknown engine '{e}' (valid: {', '.join(ALL_ENGINES)})", file=sys.stderr)
            return 2

    tasks: list[tuple[str, pathlib.Path]] = []
    if not args.only_fuzz:
        for p in sorted(DIFF_DIR.glob("torture_*.gl")):
            label = p.stem
            if not args.filter or args.filter in label:
                tasks.append((label, p))

    fuzz_tmp: tempfile.TemporaryDirectory[str] | None = None
    if not args.only_torture and args.seeds > 0:
        sys.path.insert(0, str(DIFF_DIR))
        import gen_fuzz  # type: ignore

        fuzz_tmp = tempfile.TemporaryDirectory(prefix="godel-diff-fuzz-src-")
        fuzz_dir = pathlib.Path(fuzz_tmp.name)
        for s in range(args.seed_start, args.seed_start + args.seeds):
            label = f"fuzz_seed_{s:04d}"
            if args.filter and args.filter not in label:
                continue
            src_path = fuzz_dir / f"{label}.gl"
            src_path.write_text(gen_fuzz.generate_program(s), encoding="utf-8")
            tasks.append((label, src_path))

    if not tasks:
        print("No tests selected.")
        return 0

    print(f"=== Godel Differential Fuzzer: {len(tasks)} program(s) x {len(engines)} engines ({', '.join(engines)}) ===")
    print(f"    compiler: {godel}")
    t_start = time.monotonic()
    passed = 0
    failed = 0
    failure_reports: list[str] = []

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
            fut_map = {
                ex.submit(test_one_program, label, src, godel, engines, args.timeout): (label, src)
                for label, src in tasks
            }
            for fut in concurrent.futures.as_completed(fut_map):
                label, src = fut_map[fut]
                lbl, ok, msg = fut.result()
                if ok:
                    passed += 1
                    if lbl.startswith("torture_") or passed % 20 == 0 or len(tasks) <= 25:
                        print(msg)
                else:
                    failed += 1
                    print(msg)
                    failure_reports.append(msg)
                    if args.keep_failures:
                        kd = pathlib.Path(args.keep_failures)
                        kd.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, kd / f"{lbl}.gl")
    finally:
        if fuzz_tmp is not None:
            fuzz_tmp.cleanup()

    elapsed = time.monotonic() - t_start
    print(
        f"\n=== Summary: {passed}/{len(tasks)} PASSED, {failed} FAILED "
        f"({len(engines)} engines, {elapsed:.1f}s) ==="
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
