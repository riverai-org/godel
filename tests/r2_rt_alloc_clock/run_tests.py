#!/usr/bin/env python3
"""Regression & `strace` syscall/page-fault verification suite for R2 Track A:
1. Hygiene & formal verification of `godelc/mach/ir/rt_a64.gl` and
   `tests/r2_rt_alloc_clock/test_rt_alloc_clock.gl` (0 `! Div`, fmt, lint, prove).
2. Builds `test_rt_alloc_clock.gl` with `$GODEL` (default `./bin/godel`) and executes
   it under `strace -c -f` + `/usr/bin/time -v`:
   - Verifies exact `PASS` across sub-64K pooling, huge/sawtooth pooling (`96K..4M`),
     `Vec` growth churn (`64B..1M`), `Vec.zeros` recycled-block zeroing, `> 16 MiB` direct
     mmap/munmap, `region_enter`/`region_exit` isolation, 8-thread concurrent stress,
     and 50,000+ userspace `cntvct_el0` clock samples (`clock_ns` + `now_ms`).
   - Asserts `0` `clock_gettime` syscalls!
   - Asserts `mmap <= 150` and `munmap <= 100` despite `10,000+` `2 KiB .. 4 MiB`
     allocations & frees across 8 threads!
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
TEST_GL = HERE / "test_rt_alloc_clock.gl"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run_cmd(cmd: list[str], timeout: float = 180.0) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    return p.returncode, p.stdout, p.stderr


def must(cmd: list[str], desc: str) -> str:
    rc, out, err = run_cmd(cmd)
    if rc != 0:
        print(f"FAIL [{desc}]: rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}", file=sys.stderr)
        sys.exit(1)
    return out


def parse_strace_counts(stderr: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for ln in stderr.splitlines():
        m = re.match(r"^\s*[\d.]+\s+[\d.]+\s+\d+\s+(\d+)\s+(?:\d+\s+)?(\w+)\s*$", ln)
        if m:
            counts[m.group(2)] = int(m.group(1))
    return counts


def main() -> int:
    print(f"[R2_TRACK_A] Using GODEL={GODEL}")
    for rel in ["godelc/mach/ir/rt_a64.gl", str(TEST_GL.relative_to(ROOT))]:
        txt = (ROOT / rel).read_text()
        assert "! Div" not in txt, f"{rel} contains ! Div"
        must([GODEL, "fmt", "--check", rel], f"fmt --check {rel}")
        must([GODEL, "lint", "--strict", rel], f"lint --strict {rel}")
        must([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rel], f"prove {rel}")
    print("  PASS [verify] rt_a64.gl + test_rt_alloc_clock.gl: 0 ! Div, fmt, lint, prove 100%")

    with tempfile.TemporaryDirectory(prefix="r2_rt_alloc_clock_") as td:
        bin_path = str(pathlib.Path(td) / "test_rt_alloc_clock")
        must([GODEL, "build", "--no-cache", str(TEST_GL.relative_to(ROOT)), "-o", bin_path], "build test")

        rc, out, err = run_cmd(["strace", "-c", "-f", bin_path])
        if rc != 0 and ("Operation not permitted" in err or "PTRACE_TRACEME" in err):
            print("  [strace] skipped (ptrace restricted in container)")
        else:
            if rc != 0 or "PASS\n" not in out:
                print(f"FAIL [run under strace]: rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}", file=sys.stderr)
                return 1
            sc = parse_strace_counts(err)
            mmap_n = sc.get("mmap", 0)
            munmap_n = sc.get("munmap", 0)
            clk_n = sc.get("clock_gettime", 0)
            print(f"  [strace] mmap={mmap_n} munmap={munmap_n} clock_gettime={clk_n}")
            if clk_n != 0:
                print(f"FAIL [clock_gettime]: expected 0 syscalls, got {clk_n}\n{err}", file=sys.stderr)
                return 1
            if mmap_n > 150 or munmap_n > 100:
                print(f"FAIL [mmap/munmap pooling]: expected mmap<=150 and munmap<=100, got mmap={mmap_n} munmap={munmap_n}\\n{err}", file=sys.stderr)
                return 1

        rc2, out2, err2 = run_cmd(["/usr/bin/time", "-v", bin_path])
        if rc2 != 0 or "PASS\n" not in out2:
            print(f"FAIL [time -v]: rc={rc2}\nSTDOUT:\n{out2}\nSTDERR:\n{err2}", file=sys.stderr)
            return 1
        m_flt = re.search(r"Minor \(reclaiming a frame\) page faults:\s*(\d+)", err2)
        m_rss = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", err2)
        minflt = int(m_flt.group(1)) if m_flt else -1
        rss_kb = int(m_rss.group(1)) if m_rss else -1
        print(f"  [time -v] minor_faults={minflt} max_rss_kb={rss_kb}")
        if minflt > 25000:
            print(f"FAIL [minor page faults]: expected <= 25000, got {minflt}\n{err2}", file=sys.stderr)
            return 1
        print("  PASS [all R2 Track A runtime allocator + userspace clock gates]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
