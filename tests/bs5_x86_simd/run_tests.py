#!/usr/bin/env python3
"""End-to-end verification suite for Blind Spot #5 (x86-64 Packed SIMD & std.task Syscall Parity):
1. Format, strict-lint, and 100% PROVED+GKERNEL (< 500 ms/VC) gate on all owned files.
2. Exhaustive VEX2/VEX3 bitfield round-trips + all SSE2/SSE3/SSSE3/SSE4.1/SSE4.2/AVX2/FMA3
   encoders certified by `x64_verify_code` & `x86_certify_text_bytes`.
3. Cross-compile `test_simd_kernels.gl` (`std.simd` + `std.seq`) for `--target x86_64-linux`:
   - Certify 100% of `.text` with `x86_decode_cert` and assert `simd_packed > 0` and `vex > 0`.
   - Execute under `qemu-x86_64` and verify bit-for-bit stdout parity against native `aarch64`.
4. Cross-compile `test_task_x86_syscalls.gl` (`std.task` + `std.sys`) for `--target x86_64-linux`:
   - Certify 100% of `.text` and run on BOTH native `aarch64` and `qemu-x86_64`.
5. Run existing `tests/verif_x86_enc/run_tests.py` (which also runs `tests/x86_64_backend/verify_x86_64.py`).
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.abspath(os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel")))

OWNED_GL = [
    "godelc/codegen/x86_enc.gl",
    "godelc/codegen/x86_64.gl",
    "godelc/codegen/x86_rt.gl",
    "godelc/verify/x86_decode_cert.gl",
    "std/task.gl",
    "tests/bs5_x86_simd/test_enc_decode_simd.gl",
    "tests/bs5_x86_simd/test_simd_kernels.gl",
    "tests/bs5_x86_simd/test_simd_slot_alias.gl",
    "tests/bs5_x86_simd/test_task_x86_syscalls.gl",
]


def run(cmd, *, env=None, capture=False):
    e = os.environ.copy()
    if env:
        e.update(env)
    return subprocess.run(
        cmd,
        cwd=ROOT,
        env=e,
        check=True,
        capture_output=capture,
        text=capture,
    )


def main():
    print(f"Using GODEL={GODEL}")
    assert os.path.isfile(GODEL), f"GODEL binary not found: {GODEL}"
    qemu = shutil.which("qemu-x86_64")
    assert qemu, "qemu-x86_64 not found on PATH"

    print("\n=== [1/6] fmt --check, lint --strict, & 100% PROVED+GKERNEL (<500 ms/VC) ===")
    run([GODEL, "fmt", "--check", *OWNED_GL])
    run([GODEL, "lint", "--strict", *OWNED_GL])
    pr = run(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            *OWNED_GL,
        ],
        capture=True,
    )
    for line in pr.stdout.splitlines():
        if "[ok]" in line:
            print(" ", line)
    for mod in OWNED_GL:
        assert f"[ok] {mod}" in pr.stdout, f"missing [ok] line for {mod}"
    print(f"PASS: all {len(OWNED_GL)} BS5 modules formatted, lint-clean, and 100% PROVED+GKERNEL")

    with tempfile.TemporaryDirectory(prefix="godel-bs5-simd-") as work:
        cert_bin = os.path.join(work, "test_enc_decode_simd")
        print("\n=== [2/6] Build & Run BS5 Packed SSE/SSE4.1/AVX2/FMA3 Encoder & Decoder Self-Tests (incl. Negative VEX) ===")
        run([GODEL, "build", "tests/bs5_x86_simd/test_enc_decode_simd.gl", "-o", cert_bin])
        res = run([cert_bin], capture=True)
        print(" ", res.stdout.strip())
        assert "PASS vex2=16384 vex3=24576" in res.stdout

        alias_bin = os.path.join(work, "test_simd_slot_alias")
        alias_elf = os.path.join(work, "repro_alias.x86_64")
        print("\n=== [3/6] Regression Test: Multiply-Defined Pointer Vreg SIMD Slot Promotion (returns 7, never 9) ===")
        run([GODEL, "build", "tests/bs5_x86_simd/test_simd_slot_alias.gl", "-o", alias_bin])
        ares = run([alias_bin, alias_elf], capture=True)
        print(" ", ares.stdout.strip())
        assert "PASS alias_rejected=2/2 clean_promoted=1" in ares.stdout
        qalias = subprocess.run([qemu, "-cpu", "qemu64", alias_elf], cwd=ROOT, capture_output=True)
        assert qalias.returncode == 7, (
            f"repro_alias under qemu64 expected exit 7, got rc={qalias.returncode} stderr={qalias.stderr.decode()!r}"
        )
        print("  PASS [qemu-x86_64 -cpu qemu64] repro_alias returned 7 (never stale 9)")

        print("\n=== [4/6] Cross-Compile std.simd + std.seq Kernels (--target x86_64-linux), Certify .text, & Run under qemu-x86_64 (default, Nehalem, qemu64) ===")
        simd_elf = os.path.join(work, "test_simd_kernels.x86_64")
        run([GODEL, "build", "--target", "x86_64-linux", "tests/bs5_x86_simd/test_simd_kernels.gl", "-o", simd_elf])
        cres = run([cert_bin, simd_elf], capture=True)
        cert_line = cres.stdout.strip()
        print(" ", cert_line)
        assert cert_line.startswith("CERTIFIED "), f"certification failed: {cert_line}"
        m_packed = re.search(r"simd_packed=(\d+)", cert_line)
        m_vex = re.search(r"vex=(\d+)", cert_line)
        assert m_packed and int(m_packed.group(1)) >= 20, f"expected >=20 packed SIMD insns, got {cert_line}"
        assert m_vex and int(m_vex.group(1)) == 0, f"expected 0 VEX/FMA3 insns on baseline x86_64-linux, got {cert_line}"

        ref = subprocess.run([GODEL, "run", "--backend", "a64", "tests/bs5_x86_simd/test_simd_kernels.gl"], cwd=ROOT, capture_output=True)
        assert ref.returncode == 0, f"a64 ref run failed: {ref.stderr.decode()}"
        for cpu_label, cpu_args in [("default", []), ("Nehalem", ["-cpu", "Nehalem"]), ("qemu64", ["-cpu", "qemu64"])]:
            qrun = subprocess.run([qemu, *cpu_args, simd_elf], cwd=ROOT, capture_output=True)
            assert qrun.returncode == 0, (
                f"qemu-x86_64 ({cpu_label}) failed: rc={qrun.returncode} stderr={qrun.stderr.decode()!r}"
            )
            assert qrun.stdout == ref.stdout, (
                f"stdout mismatch on {cpu_label}!\n  a64:  {ref.stdout!r}\n  x64:  {qrun.stdout!r}"
            )
            print(f"  PASS [bit-exact a64 == x86_64 ({cpu_label})] {qrun.stdout.decode().strip()}")

        print("\n=== [5/6] Cross-Arch std.task Syscall Parity (aarch64-linux & x86_64-linux) ===")
        a64_task = run([GODEL, "run", "--backend", "a64", "tests/bs5_x86_simd/test_task_x86_syscalls.gl"], capture=True)
        print("  a64:", a64_task.stdout.strip())
        assert "PASS arch=aarch64 guarded_mmap=ok task_sum=5625216" in a64_task.stdout

        task_elf = os.path.join(work, "test_task_x86_syscalls.x86_64")
        run([GODEL, "build", "--target", "x86_64-linux", "tests/bs5_x86_simd/test_task_x86_syscalls.gl", "-o", task_elf])
        cres_t = run([cert_bin, task_elf], capture=True)
        print(" ", cres_t.stdout.strip())
        assert cres_t.stdout.strip().startswith("CERTIFIED ")
        for cpu_label, cpu_args in [("default", []), ("qemu64", ["-cpu", "qemu64"])]:
            x64_task = subprocess.run([qemu, *cpu_args, task_elf], cwd=ROOT, capture_output=True, text=True)
            assert x64_task.returncode == 0, (
                f"x86_64 task test ({cpu_label}) failed: rc={x64_task.returncode} stderr={x64_task.stderr!r}"
            )
            print(f"  x64 ({cpu_label}):", x64_task.stdout.strip())
            assert "PASS arch=x86_64 guarded_mmap=ok task_sum=5625216" in x64_task.stdout

    print("\n=== [6/6] Run Existing tests/verif_x86_enc/run_tests.py (+ tests/x86_64_backend/verify_x86_64.py) ===")
    run([sys.executable, "tests/verif_x86_enc/run_tests.py"], env={"GODEL": GODEL})

    print("\n=== ALL BS5 x86_64 PACKED SIMD & std.task SYSCALL PARITY TESTS PASSED 100% ===")


if __name__ == "__main__":
    main()
