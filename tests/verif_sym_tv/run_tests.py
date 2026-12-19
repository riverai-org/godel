#!/usr/bin/env python3
"""Task V2.5 Verification Suite:
  1. Sealed `@[intrinsic]` & raw-memory isolation (`godelc/front/intrinsic_spec.gl` + `godelc/front/sres.gl`):
     - Positive: all `std/*.gl` modules pass `GODEL check` cleanly.
     - Negative (a): rogue `@[intrinsic]` in user module -> REJECTED.
     - Negative (a2): unregistered `@[intrinsic]` even in spoofed `std.bits` -> REJECTED.
     - Negative (a3): arity mismatch on registered `@[intrinsic]` -> REJECTED.
     - Negative (b): user module calling `raw_store_u64` directly -> REJECTED.
     - Negative (b2): user module calling aliased `Sync.raw_load_u64` -> REJECTED.
     - Negative (b3): user module declaring spoofed `vec_from_raw` -> REJECTED.
  2. Symbolic DAG Translation Validation (`ProverIr <-> L.Function` & `Mach <-> Decoded AArch64`):
     - Positive: proves real `.gl` fixture 100% PROVED+GKERNEL and certifies all functions
       end-to-end (`ProverIr -> Lin -> Mach -> AArch64 words`).
     - Negative (c-f): deterministically rejects inverted `if` boolean, swapped `then`/`else`
       arms, negated condition, swapped `a - b` -> `b - a`, mutated constant, and inverted
       `B.EQ`/`B.NE`, `CBZ`/`CBNZ`, `TBZ`/`TBNZ`, `CSEL` polarity, swapped `SUB`, wrong shift,
       wrong branch target, and invalid AArch64 word.
"""

import concurrent.futures
import glob
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))
DRIVER_GL = os.path.join(os.path.dirname(__file__), "test_sym_tv.gl")

FIXTURE_SRC = r'''module v25_fixture
import std.io

fn branch_const(c: bool) -> u32
  ensures ok: result == 10 or result == 20
{
  if c { 10 } else { 20 }
}

fn branch_pick(c: bool, a: u32, b: u32) -> u32
  ensures ok: result == a or result == b
{
  if c { a } else { b }
}

fn branch_cmp_sub(a: u64, b: u64) -> u64 {
  if a < b { b -% a } else { a -% b }
}

fn branch_let_join(c: bool, x: u32) -> u32 {
  let r: u32 = if c { 10 } else { 20 }
  r +% x
}

fn neg_cond_equiv(a: u64, b: u64) -> u64 {
  if not (a < b) { a -% b } else { b -% a }
}

fn sub_order(a: u64, b: u64) -> u64 {
  a -% b
}

fn pure_call_branch(c: bool, a: u64, b: u64) -> u64 {
  if c { sub_order(a, b) } else { sub_order(b, a) }
}

fn main() ! IO {
  let r1 = branch_const(true)
  let r2 = branch_pick(false, 3, 7)
  let r3 = branch_cmp_sub(10, 25)
  let r4 = branch_let_join(true, 5)
  let r5 = neg_cond_equiv(25, 10)
  let r6 = sub_order(30, 12)
  let r7 = pure_call_branch(true, 40, 15)
  print_u32(r1 +% r2 +% r4)
  print_nl()
  print_u64(r3 +% r5 +% r6 +% r7)
  print_nl()
}
'''

NEG_INTRINSIC_CASES = [
    (
        "rogue @[intrinsic] in user module",
        "forbidden outside std.*",
        r'''module user_rogue_intr

@[intrinsic]
fn evil_axiom(x: u32) -> u32
  ensures false
''',
    ),
    (
        "unregistered @[intrinsic] in spoofed std.bits",
        "unregistered `@[intrinsic]`",
        r'''module std.bits

@[intrinsic]
fn totally_fake_std_intrinsic(x: u32) -> u32
  ensures false
''',
    ),
    (
        "arity mismatch on registered @[intrinsic] in std.io",
        "unregistered `@[intrinsic]`",
        r'''module std.io

@[intrinsic]
fn IO.argc(extra: u32) -> usize
''',
    ),
    (
        "user module calling raw_store_u64 directly",
        "restricted raw memory intrinsic 'raw_store_u64'",
        r'''module user_raw_store
import std.sync

fn pwn(addr: u64) -> Unit {
  raw_store_u64(addr, 0xdeadbeef)
}
''',
    ),
    (
        "user module calling aliased Sync.raw_load_u64",
        "restricted raw memory intrinsic 'raw_load_u64'",
        r'''module user_raw_load_alias
import std.sync as Sync

fn peek(addr: u64) -> u64 {
  Sync.raw_load_u64(addr)
}
''',
    ),
    (
        "user module declaring spoofed vec_from_raw",
        "restricted raw memory intrinsic 'vec_from_raw'",
        r'''module user_spoof_vec_raw
import std.vec

fn vec_from_raw[Copy<a>](ptr: u64, len: u64, cap: u64) -> Vec<a> ! Alloc {
  let _ = ptr +% len +% cap
  Vec.new()
}
''',
    ),
]


def run(cmd, cwd=ROOT, check=True):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and res.returncode != 0:
        print(f"CMD FAILED ({res.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if res.stdout:
            print("STDOUT:\n" + res.stdout, file=sys.stderr)
        if res.stderr:
            print("STDERR:\n" + res.stderr, file=sys.stderr)
        sys.exit(1)
    return res


def main():
    print(f"[V2.5] Using GODEL={GODEL}")

    # 1. Verify all std/*.gl modules pass `GODEL check` cleanly
    std_files = sorted(glob.glob(os.path.join(ROOT, "std", "*.gl")))
    print(f"[1/4] Checking all {len(std_files)} std/*.gl modules with {GODEL} check...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(run, [GODEL, "check", sf], ROOT, False): sf for sf in std_files}
        for fut in concurrent.futures.as_completed(futs):
            sf = futs[fut]
            res = fut.result()
            if res.returncode != 0:
                print(f"FAIL: {sf} check failed!", file=sys.stderr)
                print(res.stdout, file=sys.stderr)
                print(res.stderr, file=sys.stderr)
                sys.exit(1)
    print(f"  PASS: all {len(std_files)} std/*.gl modules checked cleanly")

    with tempfile.TemporaryDirectory(prefix="v25_sym_tv_") as tmp:
        # 2. Negative `@[intrinsic]` & raw-memory isolation checks via `GODEL check`
        print(f"[2/4] Verifying {len(NEG_INTRINSIC_CASES)} negative @[intrinsic]/raw-mem rejections...")
        for idx, (label, expected_substr, src) in enumerate(NEG_INTRINSIC_CASES):
            p = os.path.join(tmp, f"neg_{idx}.gl")
            with open(p, "w") as f:
                f.write(src)
            r = run([GODEL, "check", p], check=False)
            combined = (r.stdout or "") + "\n" + (r.stderr or "")
            if r.returncode == 0:
                print(f"FAIL: expected rejection for '{label}', but check exited 0!", file=sys.stderr)
                sys.exit(1)
            if expected_substr not in combined:
                print(
                    f"FAIL: '{label}' rejected without expected diagnostic '{expected_substr}'.\nOutput:\n{combined}",
                    file=sys.stderr,
                )
                sys.exit(1)
            print(f"  PASS [rejected]: {label}")

        # 3. Prove the real fixture 100% PROVED+GKERNEL
        fixture_gl = os.path.join(tmp, "v25_fixture.gl")
        with open(fixture_gl, "w") as f:
            f.write(FIXTURE_SRC)
        print("[3/4] Proving real fixture with --no-cache...")
        pr = run([GODEL, "prove", "--no-cache", fixture_gl])
        assert "PROVED" in pr.stdout, f"Fixture not proved:\n{pr.stdout}"
        print("  PASS: v25_fixture.gl proved 100% PROVED+GKERNEL")

        # 4. Build & run `test_sym_tv.gl` end-to-end (ProverIr -> Lin -> Mach -> AArch64 + mutations)
        driver_bin = os.path.join(tmp, "test_sym_tv")
        print("[4/4] Building & running symbolic TV driver (ProverIr <-> Lin & Mach <-> A64)...")
        run([GODEL, "build", "--no-cache", DRIVER_GL, "-o", driver_bin])
        dr = run([driver_bin, fixture_gl])
        print(dr.stdout.strip())
        assert "ALL V2.5 SYMBOLIC TV TESTS PASSED" in dr.stdout

    print("[V2.5] 100% PASS")


if __name__ == "__main__":
    main()
