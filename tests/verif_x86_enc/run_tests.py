#!/usr/bin/env python3
"""End-to-end verification suite for Task V4.2:
1. Format & strict-lint check on `godelc/{x86_enc,x86_64,x86_decode_cert}.gl` & `test_x86_enc.gl`.
2. Formal proof gate: `100% PROVED+GKERNEL` (`0` open, `0` refuted, `0` slow >= 500 ms).
3. Exhaustive runtime round-trip & instruction-family certification via `test_x86_enc.gl`.
4. Compile real `.gl` programs with `--target x86_64-linux`, certify 100% of every
   ELF64 `.text` stream with proved `x86_certify_elf64_bytes` / `x86_certify_text_bytes`,
   and execute every binary under `qemu-x86_64` comparing bit-for-bit against `godel run`.
5. Run `tests/x86_64_backend/verify_x86_64.py` (ELF64 emulator + overflow traps + Mach-O 64).
"""

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.abspath(os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel")))

OWNED_GL = [
    "godelc/codegen/x86_enc.gl",
    "godelc/codegen/x86_64.gl",
    "godelc/verify/x86_decode_cert.gl",
    "tests/verif_x86_enc/test_x86_enc.gl",
]

PROVE_GL = [
    "godelc/codegen/x86_enc.gl",
    "godelc/codegen/x86_64.gl",
    "godelc/verify/x86_decode_cert.gl",
]

REAL_PROGRAMS = [
    ("test_algos", "tests/x86_64_backend/test_algos.gl"),
    ("test_adt_vec", "tests/x86_64_backend/test_adt_vec.gl"),
    ("test_fmt_float", "tests/x86_64_backend/test_fmt_float.gl"),
    ("target_arith_rec", "tests/targets/test_arith_rec.gl"),
    ("target_structs_match", "tests/targets/test_structs_match.gl"),
    ("target_vec_slice_str", "tests/targets/test_vec_slice_str.gl"),
    ("target_floats", "tests/targets/test_floats.gl"),
    ("target_prover_kernel", "tests/targets/test_prover_kernel.gl"),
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

    print("\n=== [1/5] fmt --check & lint --strict ===")
    run([GODEL, "fmt", "--check", *OWNED_GL])
    run([GODEL, "lint", "--strict", *OWNED_GL])
    print("PASS: fmt --check (0 diffs) & lint --strict (0 warnings)")

    print("\n=== [2/5] Formal Proof Gate (100% PROVED+GKERNEL, <500 ms/VC) ===")
    pr = run(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            *PROVE_GL,
        ],
        capture=True,
    )
    for line in pr.stdout.splitlines():
        if "[ok]" in line:
            print(" ", line)
    for mod in PROVE_GL:
        assert f"[ok] {mod}" in pr.stdout, f"missing [ok] line for {mod}"
    print("PASS: all 3 backend/certifier modules 100% PROVED+GKERNEL")

    with tempfile.TemporaryDirectory(prefix="godel-verif-x86-") as work:
        cert_bin = os.path.join(work, "test_x86_enc")
        print("\n=== [3/5] Build & Run Proved Certifier Self-Tests (REX/ModRM/SIB + All Families + Negative) ===")
        run([GODEL, "build", "tests/verif_x86_enc/test_x86_enc.gl", "-o", cert_bin])
        res = run([cert_bin], capture=True)
        print(" ", res.stdout.strip())
        assert "PASS rex_modrm=512 rex_sib=98304" in res.stdout

        print("\n=== [4/5] Compile Real Programs (--target x86_64-linux), Certify 100% .text, & Run under qemu-x86_64 ===")
        qemu = shutil.which("qemu-x86_64")
        assert qemu, "qemu-x86_64 not found on PATH"
        elf_paths = []
        for name, src in REAL_PROGRAMS:
            elf_path = os.path.join(work, f"{name}.x86_64")
            run([GODEL, "build", "--target", "x86_64-linux", src, "-o", elf_path])
            elf_paths.append(elf_path)

            # Certify 100% of ELF64 .text stream via proved x86_certify_elf64_bytes / x86_certify_text_bytes
            cres = run([cert_bin, elf_path], capture=True)
            cert_line = cres.stdout.strip()
            assert cert_line.startswith("CERTIFIED "), f"certification failed: {cert_line}"

            # Execute under real qemu-x86_64 and compare bit-for-bit against native a64 godel run
            ref = subprocess.run([GODEL, "run", "--backend", "a64", src], cwd=ROOT, capture_output=True)
            assert ref.returncode == 0, f"reference run failed on {src}: {ref.stderr.decode()}"
            qrun = subprocess.run([qemu, elf_path], cwd=ROOT, capture_output=True)
            assert qrun.returncode == ref.returncode, (
                f"{name}: qemu-x86_64 exit {qrun.returncode} != {ref.returncode}; stderr={qrun.stderr.decode()!r}"
            )
            assert qrun.stdout == ref.stdout, (
                f"{name}: qemu-x86_64 stdout mismatch!\n  ref:  {ref.stdout!r}\n  qemu: {qrun.stdout!r}"
            )
            print(f"  PASS [cert + qemu-x86_64] {name}: {cert_line.split(' ', 2)[2]}")

        # Also compile & certify overflow test ELF64 and confirm exit 134 under qemu-x86_64
        ov_elf = os.path.join(work, "test_overflow.x86_64")
        run([GODEL, "build", "--target", "x86_64-linux", "tests/x86_64_backend/test_overflow.gl", "-o", ov_elf])
        cres_ov = run([cert_bin, ov_elf], capture=True)
        assert cres_ov.stdout.strip().startswith("CERTIFIED ")
        qov = subprocess.run([qemu, ov_elf], cwd=ROOT, capture_output=True)
        assert qov.returncode == 134 and b"arithmetic overflow" in qov.stderr, (
            f"overflow qemu check failed: rc={qov.returncode} stderr={qov.stderr!r}"
        )
        print(f"  PASS [cert + qemu-x86_64] test_overflow: exit=134, {cres_ov.stdout.strip().split(' ', 2)[2]}")

    print("\n=== [5/5] Run tests/x86_64_backend/verify_x86_64.py ===")
    run([sys.executable, "tests/x86_64_backend/verify_x86_64.py"], env={"GODEL": GODEL})

    print("\n=== ALL V4.2 x86_64 ENCODER/BACKEND/DECODER CERTIFICATION TESTS PASSED 100% ===")


if __name__ == "__main__":
    main()
