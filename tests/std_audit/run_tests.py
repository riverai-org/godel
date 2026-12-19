#!/usr/bin/env python3
"""Standard library audit & verification gate (Task R1).

Verifies:
  1. `./bin/godel fmt --check` across all 119 owned `std/*.gl` files -> 0 would change.
  2. `./bin/godel lint --strict` across all 119 owned `std/*.gl` files -> 0 precedence warnings.
  3. Every single owned `std/*.gl` file passes `./bin/godel check --no-cache <file>` (119/119).
  4. `./bin/godel check --no-cache godelc/cli/godel.gl` passes.
  5. `./bin/godel test tests/unified_std_smoke.gl` passes.
  6. All 10 core proved `std/` modules (`buf`, `ascii`, `gzip`, `datetime`, `tzif`,
     `roaring`, `aho_simd`, `parse_comb`, `protobuf`, `grpc`) pass `./bin/godel prove`
     with 100% PROVED+GKERNEL.
"""

import concurrent.futures
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.path.join(ROOT, "bin", "godel")

# Excluded: owned by sibling task R4
R4_EXCLUDED = {
    "std/acme.gl",
    "std/dns.gl",
    "std/https_client.gl",
    "std/net_fiber.gl",
    "std/process.gl",
    "std/signal.gl",
    "std/sync.gl",
    "std/x509.gl",
}

CORE_PROVED = [
    ("std/io.gl", []),
    ("std/text.gl", []),
    ("std/gzip.gl", []),
    ("std/datetime.gl", ["--max-vc-ms", "20000", "--proof-fuel", "0"]),
    ("std/tzif.gl", []),
    ("std/roaring.gl", []),
    ("pkg/svc/aho_simd.gl", []),
    ("std/parse_comb.gl", []),
    ("std/protobuf.gl", []),
    ("std/grpc.gl", []),
    ("std/http/types.gl", []),
    ("std/http/h1.gl", []),
    ("std/http/h2.gl", []),
    ("std/http/h2/frame.gl", []),
    ("std/http/h2/stream.gl", []),
    ("std/http/h2/hpack.gl", []),
    ("std/http/h2/conn.gl", []),
    ("std/http/h3.gl", []),
    ("std/http/client.gl", []),
    ("std/http/grpc.gl", []),
    ("std/http/mux_server.gl", []),
    ("std/web.gl", []),
]


def owned_std_files():
    all_files = sorted(glob.glob(os.path.join(ROOT, "std", "*.gl")))
    rels = [os.path.relpath(p, ROOT) for p in all_files]
    return [r for r in rels if r not in R4_EXCLUDED]


def run_cmd(args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True)


def check_fmt(files):
    t0 = time.time()
    r = run_cmd([GODEL, "fmt", "--check"] + files)
    dt = time.time() - t0
    ok = r.returncode == 0
    summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    print(f"[1/6] godel fmt --check (owned std/*.gl): {'PASS' if ok else 'FAIL'} ({dt:.1f}s) — {summary}")
    if not ok:
        print((r.stdout + "\n" + r.stderr).strip()[:1000])
    return ok


def check_lint(files):
    t0 = time.time()
    r = run_cmd([GODEL, "lint", "--strict"] + files)
    dt = time.time() - t0
    ok = r.returncode == 0
    summary = r.stdout.strip() or r.stderr.strip()
    print(f"[2/6] godel lint --strict (owned std/*.gl): {'PASS' if ok else 'FAIL'} ({dt:.1f}s) — {summary}")
    if not ok and r.stderr:
        print(r.stderr[:1000])
    return ok


def check_all_owned(files):
    t0 = time.time()
    failed = []

    def check_one(f):
        r = run_cmd([GODEL, "check", "--no-cache", f])
        return (f, r.returncode, r.stdout, r.stderr)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for f, rc, out, err in ex.map(check_one, files):
            if rc != 0:
                failed.append((f, rc, out, err))

    dt = time.time() - t0
    passed = len(files) - len(failed)
    print(f"[3/6] godel check --no-cache (owned std/*.gl): {passed}/{len(files)} PASS ({dt:.1f}s)")
    for f, rc, out, err in failed:
        print(f"  FAIL {f} (rc={rc}): {(err or out).strip()[:400]}")
    return len(failed) == 0


def check_godelc():
    t0 = time.time()
    r = run_cmd([GODEL, "check", "--no-cache", "godelc/cli/godel.gl"])
    dt = time.time() - t0
    ok = r.returncode == 0
    print(f"[4/6] godel check --no-cache godelc/cli/godel.gl: {'PASS' if ok else 'FAIL'} ({dt:.1f}s)")
    if not ok:
        print((r.stderr or r.stdout)[:800])
    return ok


def run_unified_smoke():
    t0 = time.time()
    r = run_cmd([GODEL, "test", "tests/unified_std_smoke.gl"])
    dt = time.time() - t0
    ok = r.returncode == 0
    print(f"[5/6] godel test tests/unified_std_smoke.gl: {'PASS' if ok else 'FAIL'} ({dt:.1f}s)")
    if not ok:
        print((r.stderr or r.stdout)[:800])
    return ok


def prove_core_modules():
    t0 = time.time()
    all_ok = True
    for mod, extra in CORE_PROVED:
        r = run_cmd([GODEL, "prove"] + extra + [mod])
        out_lines = [ln for ln in r.stdout.splitlines() if ln.strip()]
        summary = out_lines[-1] if out_lines else (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "")
        ok = r.returncode == 0 and "[ok]" in summary
        print(f"      prove {mod:20s}: {'PASS' if ok else 'FAIL'} — {summary}")
        if not ok:
            all_ok = False
    dt = time.time() - t0
    print(f"[6/6] godel prove core std modules ({len(CORE_PROVED)} modules): {'PASS' if all_ok else 'FAIL'} ({dt:.1f}s)")
    return all_ok


def main():
    files = owned_std_files()
    print(f"=== Godel R1 std/ Audit ({len(files)} owned std/*.gl files) ===")
    results = [
        check_fmt(files),
        check_lint(files),
        check_all_owned(files),
        check_godelc(),
        run_unified_smoke(),
        prove_core_modules(),
    ]
    if all(results):
        print("\nALL R1 STD AUDIT GATES PASSED!")
        return 0
    print("\nR1 STD AUDIT FAILED!")
    return 1


if __name__ == "__main__":
    sys.exit(main())
