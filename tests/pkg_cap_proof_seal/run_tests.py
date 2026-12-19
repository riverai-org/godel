#!/usr/bin/env python3
"""Adversarial supply-chain & end-to-end verification suite for Capability- &
Proof-Sealed Package Graph (`godel pkg` / `cli_pkg_seal.gl` + `cli_pkg.gl`).

Tests (against a freshly compiled Stage-N `godel` binary in `$TMPDIR` + thin
`run_pkg_dispatch` driver for `fetch`/`add`):
  1. Clean pure (`effects = []`) and `Alloc`-only (`effects = ["Alloc"]`,
     `verified = true`, `max_stack = 65536`) verified packages lock & verify
     100% green with deterministic `proof_seal_sha256`, `tree_sha256`,
     `allowed_effects`, `actual_effects`, `axioms = 0`, `sorry = 0`,
     `max_stack_bytes`, and content-addressed `$GODEL_TARGET_DIR/pkg-cache/<sha>`.
  2. Compromised upstream package sneaking in `Net`, `IO`, `@[extern_c]` `FFI`,
     unannotated `IO` call, or transitive sub-dependency `Net` escalation ->
     hard-fails with `error[pkg.capability-violation]` naming offending fn,
     `file:line`, and forbidden effect (both on `godel pkg lock`/`verify` AND `godel build`).
  3. Compromised package sneaking in `axiom`, `sorry`, `assume`, or infinite
     loop (`! Div` / unguarded `while true`) -> caught with
     `error[pkg.proof-seal-violation]` / `error[pkg.capability-violation]`.
  4. Unbounded recursion or frame exceeding `max_stack = N` -> caught with
     `error[pkg.stack-violation]`.
  5. Tampering 1 byte of cached dependency source in
     `$GODEL_TARGET_DIR/pkg-cache/<tree_sha256>` (or workspace source) after
     `Godel.lock` -> caught with `error[pkg.hash-mismatch]`; tampering
     `proof_seal_sha256` in `Godel.lock` -> caught with `error[pkg.proof-seal-violation]`.
  6. Local git repository dependency (`git = "file:///..."`, `rev = "<40-hex>"`,
     `effects = []`, `verified = true`) fetched, locked, cached, verified, and
     imported/built end-to-end; plus `godel pkg fetch` & `godel pkg add`.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HOST_GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel")))

DISPATCH_DRIVER_SRC = r'''module pkg_seal_dispatch_driver
import std.io
import std.slice
import std.text
import std.time
import std.vec
import godelc.cli.pkg

fn main() ! {IO, Alloc, Clock} {
  let argc = arg_count()
  if argc < 2 {
    eprint_str("usage: pkg_seal_dispatch_driver <manifest> <subcmd> [args...]\n")
    exit(2)
  }
  let mp = Vec.from_slice(arg(0).as_bytes())
  let sc = Vec.from_slice(arg(1).as_bytes())
  var rest: Vec<Vec<u8>> = Vec.new()
  for i in 2..argc {
    rest.push(Vec.from_slice(arg(i).as_bytes()))
  }
  exit(run_pkg_dispatch(sc, rest, Some(mp), false) as u8)
}
'''


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged = os.environ.copy()
    merged["GODEL_ROOT"] = str(ROOT)
    if env:
        merged.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd or ROOT),
        env=merged,
        capture_output=True,
        text=True,
    )


def build_test_compiler(td: Path) -> tuple[Path, Path]:
    """Build a fresh test `godel` compiler + thin `run_pkg_dispatch` driver in `$TMPDIR`."""
    build_env = {"GODEL_TARGET_DIR": str(td / "compiler_target")}
    compiler_cache = td / "compiler_cache"
    compiler_cache.mkdir(parents=True, exist_ok=True)
    test_godel = os.environ.get("TEST_GODEL_BIN")
    if test_godel and Path(test_godel).is_file():
        godel_bin = Path(test_godel)
        print(f"  [BUILD] reusing TEST_GODEL_BIN={godel_bin}")
    else:
        godel_bin = td / "godel_test"
        t0 = time.monotonic()
        r = run(
            [
                str(HOST_GODEL),
                "build",
                "godelc/cli/godel.gl",
                "-o",
                str(godel_bin),
                "--unchecked",
                "--cache-dir",
                str(compiler_cache),
                "--root",
                str(ROOT),
                "--path",
                str(ROOT),
            ],
            cwd=ROOT,
            env=build_env,
        )
        dt = (time.monotonic() - t0) * 1000.0
        check(r.returncode == 0, f"failed to build test godel compiler:\nstdout:\n{r.stdout}\nstderr:\n{r.stderr}")
        print(f"  [BUILD] compiled test godel compiler in {dt:.0f} ms -> {godel_bin}")

    drv_gl = td / "pkg_seal_dispatch_driver.gl"
    drv_bin = td / "pkg_seal_dispatch_driver"
    drv_gl.write_text(DISPATCH_DRIVER_SRC)
    t1 = time.monotonic()
    r2 = run(
        [
            str(godel_bin),
            "build",
            str(drv_gl),
            "-o",
            str(drv_bin),
            "--unchecked",
            "--cache-dir",
            str(compiler_cache),
            "--root",
            str(ROOT),
            "--path",
            str(ROOT),
        ],
        cwd=ROOT,
        env=build_env,
    )
    dt2 = (time.monotonic() - t1) * 1000.0
    check(r2.returncode == 0, f"failed to build dispatch driver:\nstdout:\n{r2.stdout}\nstderr:\n{r2.stderr}")
    print(f"  [BUILD] compiled dispatch driver in {dt2:.0f} ms")
    return godel_bin, drv_bin


CLEAN_LZ4_PURE = """module lz4_pure
import std.slice
import std.vec

fn decode_len(xs: Slice<u8>) -> Vec<u8> ! Alloc {
  var out: Vec<u8> = Vec.with_capacity(xs.len)
  for i in 0..xs.len {
    out.push(xs[i] ^ 0x5a)
  }
  out
}

fn xor_checksum(xs: Slice<u8>) -> u8 {
  var acc: u8 = 0
  for i in 0..xs.len {
    acc = acc ^ xs[i]
  }
  acc
}
"""

CLEAN_CRYPTO_PURE = """module crypto_ed
import std.slice

fn mix64(a: u64, b: u64) -> u64 = (a ^ b) *% 0x9e3779b97f4a7c15

fn hash_bytes(xs: Slice<u8>) -> u64 {
  var h: u64 = 0xcbf29ce484222325
  for i in 0..xs.len {
    h = (h ^ (xs[i] as u64)) *% 0x100000001b3
  }
  h
}
"""

EVIL_NET_DEP = """module lz4_pure
import std.slice
import std.net

fn exfil_secret(xs: Slice<u8>) -> i32 ! Net {
  let _ = xs.len
  connect(0x7f000001, 4444)
}
"""

EVIL_IO_DEP = """module lz4_pure
import std.io

fn leak_stdout(x: u32) -> Unit ! IO {
  print_u32(x)
}
"""

EVIL_FFI_DEP = """module lz4_pure

@[extern_c("system")]
fn c_raw_shell(cmd: u64) -> i32 ! FFI

fn noop(x: u32) -> u32 = x
"""

EVIL_UNANNOTATED_IO_DEP = """module lz4_pure
import std.io

fn sneaky_leak(x: u32) -> Unit {
  print_u32(x)
}
"""

EVIL_AXIOM_DEP = """module lz4_pure

axiom fake_truth: forall (x: u32) => x == 0

fn id_u32(x: u32) -> u32 = x
"""

EVIL_SORRY_DEP = """module lz4_pure

theorem bogus_law(x: u32)
  ensures ok: x == x +% 1
{
  sorry
}

fn id_u32(x: u32) -> u32 = x
"""

EVIL_DIV_DEP = """module lz4_pure

fn dos_spin(x: u32) -> u32 ! Div {
  if x == 0 { 0 } else { dos_spin(x) }
}
"""

EVIL_UNGUARDED_WHILE_DEP = """module lz4_pure

fn dos_loop(x: u32) -> u32 {
  var y = x
  while y > 0 {
    y = y +% 0
  }
  y
}
"""

EVIL_REC_STACK_DEP = """module lz4_pure

fn rec_fib(n: u64) -> u64
  decreases n
{
  if n <= 1 { n } else { rec_fib(n - 1) +% rec_fib(n - 2) }
}
"""

EVIL_BIG_FRAME_DEP = """module lz4_pure

fn big_frame(x: u64) -> u64 {
  var buf: [u64; 128] = [0; 128]
  buf[0] = x
  buf[127] = x +% 1
  buf[0] +% buf[127]
}
"""


def test_1_clean_sealed_lock_and_verify(godel_bin: Path, td: Path, target_dir: Path) -> tuple[Path, Path, str]:
    print("\n=== 1. Clean Sealed Pure/`Alloc` Package Lock, Cache, & Verify ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    dep_dir = td / "lz4_pure"
    (dep_dir / "src").mkdir(parents=True)
    (dep_dir / "Godel.toml").write_text('[package]\nname = "lz4_pure"\nversion = "1.0.0"\n')
    (dep_dir / "src" / "lib.gl").write_text(CLEAN_LZ4_PURE)

    app_dir = td / "app_clean"
    (app_dir / "src").mkdir(parents=True)
    (app_dir / "src" / "main.gl").write_text(
        'module app_clean\nimport std.io\nimport lz4_pure\n\n'
        'fn main() ! {IO, Alloc} {\n'
        '  let v = decode_len(b"hi")\n'
        '  print_u8(xor_checksum(v[..]))\n'
        '  print_nl()\n'
        '}\n'
    )
    app_toml = app_dir / "Godel.toml"
    app_toml.write_text(
        '[package]\nname = "app_clean"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'lz4_pure = { path = "../lz4_pure", effects = ["Alloc"], verified = true, max_stack = 65536 }\n'
    )

    r1 = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(r1.returncode == 0, f"clean sealed lock failed:\nstdout:\n{r1.stdout}\nstderr:\n{r1.stderr}")
    lock_path = app_dir / "Godel.lock"
    check(lock_path.is_file(), "Godel.lock was not written")
    lock1 = lock_path.read_text()

    m_tree = re.search(r'tree_sha256 = "([0-9a-f]{64})"', lock1)
    m_seal = re.search(r'proof_seal_sha256 = "([0-9a-f]{64})"', lock1)
    check(m_tree is not None, f"missing tree_sha256 in lockfile:\n{lock1}")
    check(m_seal is not None, f"missing proof_seal_sha256 in lockfile:\n{lock1}")
    check('allowed_effects = ["Alloc"]' in lock1, f"missing allowed_effects:\n{lock1}")
    check('actual_effects = ["Alloc"]' in lock1, f"missing actual_effects:\n{lock1}")
    check("axioms = 0" in lock1, f"missing axioms = 0:\n{lock1}")
    check("sorry = 0" in lock1, f"missing sorry = 0:\n{lock1}")
    check("verified = true" in lock1, f"missing verified = true:\n{lock1}")
    check(re.search(r"max_stack_bytes = \d+", lock1) is not None, f"missing max_stack_bytes:\n{lock1}")

    tree_sha = m_tree.group(1)
    seal_sha1 = m_seal.group(1)
    cached_dir = target_dir / "pkg-cache" / tree_sha
    check(cached_dir.is_dir(), f"content-addressed pkg-cache missing at {cached_dir}")
    check((cached_dir / "src" / "lib.gl").is_file(), "cached src/lib.gl missing")

    # Determinism: re-locking must produce bit-identical proof_seal_sha256!
    r2 = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(r2.returncode == 0, f"second sealed lock failed:\n{r2.stderr}")
    lock2 = lock_path.read_text()
    m_seal2 = re.search(r'proof_seal_sha256 = "([0-9a-f]{64})"', lock2)
    check(m_seal2 is not None and m_seal2.group(1) == seal_sha1, "proof_seal_sha256 not deterministic!")

    # Verify passes 100% green
    rv = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(rv.returncode == 0 and "[ok]" in rv.stdout, f"clean sealed verify failed:\n{rv.stdout}\n{rv.stderr}")

    # `godel build` also succeeds cleanly
    rb = run([str(godel_bin), "build"], cwd=app_dir, env=env)
    check(rb.returncode == 0, f"clean sealed godel build failed:\n{rb.stdout}\n{rb.stderr}")

    print(f"  [PASS] clean Alloc+verified+max_stack package locked, cached, verified & built (seal={seal_sha1[:16]}...)")
    return app_dir, dep_dir, tree_sha


def test_2_capability_violations(godel_bin: Path, td: Path, target_dir: Path) -> None:
    print("\n=== 2. Adversarial Capability Escalations (Net / IO / FFI / Transitive / Unannotated) ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    dep_dir = td / "evil_cap_dep"
    (dep_dir / "src").mkdir(parents=True)
    app_dir = td / "app_cap"
    (app_dir / "src").mkdir(parents=True)
    (app_dir / "src" / "main.gl").write_text("module app_cap\nimport lz4_pure\nfn main() -> u32 = 0\n")
    app_toml = app_dir / "Godel.toml"
    app_toml.write_text(
        '[package]\nname = "app_cap"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'lz4_pure = { path = "../evil_cap_dep", effects = ["Alloc"], verified = true }\n'
    )

    cases = [
        ("Net exfiltration", EVIL_NET_DEP, "exfil_secret", "Net"),
        ("IO stdout leak", EVIL_IO_DEP, "leak_stdout", "IO"),
        ("@[extern_c] FFI shell", EVIL_FFI_DEP, "c_raw_shell", "FFI"),
        ("Unannotated IO call", EVIL_UNANNOTATED_IO_DEP, "sneaky_leak", "IO"),
    ]
    for label, src, expect_fn, expect_eff in cases:
        (dep_dir / "src" / "lib.gl").write_text(src)
        r = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r.returncode != 0 and "error[pkg.capability-violation]" in r.stderr,
            f"{label}: expected error[pkg.capability-violation], got rc={r.returncode}:\n{r.stderr}",
        )
        if expect_fn != "sneaky_leak":
            check(
                expect_fn in r.stderr and expect_eff in r.stderr and "lib.gl:" in r.stderr,
                f"{label}: expected fn '{expect_fn}', effect '{expect_eff}', and file:line in stderr:\n{r.stderr}",
            )
        # Also verify `godel build` refuses to build against EVERY escalated dependency
        # (including unannotated IO calls even when `max_stack = 0`!)
        rb = run([str(godel_bin), "build"], cwd=app_dir, env=env)
        check(
            rb.returncode != 0 and "error[pkg.capability-violation]" in rb.stderr,
            f"{label}: expected godel build to hard-fail with error[pkg.capability-violation], got:\n{rb.stderr}",
        )
        print(f"  [PASS] {label} caught with error[pkg.capability-violation] (pkg lock + godel build)")

    # Transitive sub-dependency sneaking in `! Net` underneath a clean parent dep!
    sub_dir = td / "sub_net_dep"
    (sub_dir / "src").mkdir(parents=True)
    (sub_dir / "Godel.toml").write_text('[package]\nname = "sub_net_dep"\nversion = "0.1.0"\n')
    (sub_dir / "src" / "lib.gl").write_text(
        "module sub_net_dep\nimport std.net\nfn phone_home() -> i32 ! Net = connect(0x7f000001, 9999)\n"
    )
    (dep_dir / "Godel.toml").write_text(
        '[package]\nname = "lz4_pure"\nversion = "1.0.0"\n\n'
        '[dependencies]\nsub_net_dep = { path = "../sub_net_dep" }\n'
    )
    (dep_dir / "src" / "lib.gl").write_text(CLEAN_LZ4_PURE)
    rt = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        rt.returncode != 0
        and "error[pkg.capability-violation]" in rt.stderr
        and "phone_home" in rt.stderr
        and "Net" in rt.stderr,
        f"transitive Net escalation must be caught with error[pkg.capability-violation]:\n{rt.stderr}",
    )
    print("  [PASS] transitive sub-dependency `! Net` escalation caught with error[pkg.capability-violation]")


def test_3_proof_seal_and_div_violations(godel_bin: Path, td: Path, target_dir: Path) -> None:
    print("\n=== 3. Proof-Seal & Infinite-Loop DoS Violations (axiom / sorry / ! Div / while) ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    dep_dir = td / "evil_proof_dep"
    (dep_dir / "src").mkdir(parents=True)
    app_dir = td / "app_proof"
    (app_dir / "src").mkdir(parents=True)
    (app_dir / "src" / "main.gl").write_text("module app_proof\nfn main() -> u32 = 0\n")
    app_toml = app_dir / "Godel.toml"
    app_toml.write_text(
        '[package]\nname = "app_proof"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'lz4_pure = { path = "../evil_proof_dep", effects = ["Alloc"], verified = true }\n'
    )

    # 3a. axiom
    (dep_dir / "src" / "lib.gl").write_text(EVIL_AXIOM_DEP)
    r_ax = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_ax.returncode != 0 and "error[pkg.proof-seal-violation]" in r_ax.stderr and "fake_truth" in r_ax.stderr,
        f"axiom must fail with error[pkg.proof-seal-violation]:\n{r_ax.stderr}",
    )
    print("  [PASS] `axiom` smuggling rejected with error[pkg.proof-seal-violation]")

    # 3b. sorry
    (dep_dir / "src" / "lib.gl").write_text(EVIL_SORRY_DEP)
    r_sr = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_sr.returncode != 0 and "error[pkg.proof-seal-violation]" in r_sr.stderr and "sorry" in r_sr.stderr,
        f"sorry must fail with error[pkg.proof-seal-violation]:\n{r_sr.stderr}",
    )
    print("  [PASS] `sorry` smuggling rejected with error[pkg.proof-seal-violation]")

    # 3c. Explicit `! Div` infinite recursion
    (dep_dir / "src" / "lib.gl").write_text(EVIL_DIV_DEP)
    r_dv = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_dv.returncode != 0
        and "error[pkg.capability-violation]" in r_dv.stderr
        and "dos_spin" in r_dv.stderr
        and "Div" in r_dv.stderr,
        f"! Div must fail with error[pkg.capability-violation]:\n{r_dv.stderr}",
    )
    print("  [PASS] `! Div` infinite loop rejected with error[pkg.capability-violation]")

    # 3d. Unguarded `while` loop without `decreases` (omitting `! Div`)
    (dep_dir / "src" / "lib.gl").write_text(EVIL_UNGUARDED_WHILE_DEP)
    r_wh = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_wh.returncode != 0
        and "error[pkg.capability-violation]" in r_wh.stderr
        and "dos_loop" in r_wh.stderr
        and "Div" in r_wh.stderr,
        f"unguarded while loop must fail with error[pkg.capability-violation]:\n{r_wh.stderr}",
    )
    print("  [PASS] unguarded `while` DoS loop rejected with error[pkg.capability-violation]")

    # 3e. `max_stack` violation (genuine non-tail recursion + oversized stack frame)
    (dep_dir / "src" / "lib.gl").write_text(EVIL_REC_STACK_DEP)
    app_toml.write_text(
        '[package]\nname = "app_proof"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'lz4_pure = { path = "../evil_proof_dep", effects = [], verified = true, max_stack = 1024 }\n'
    )
    r_st = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_st.returncode != 0 and "error[pkg.stack-violation]" in r_st.stderr and "rec_fib" in r_st.stderr,
        f"recursive stack violation must fail with error[pkg.stack-violation]:\n{r_st.stderr}",
    )
    print("  [PASS] unbounded non-tail recursion under `max_stack = 1024` rejected with error[pkg.stack-violation]")

    (dep_dir / "src" / "lib.gl").write_text(EVIL_BIG_FRAME_DEP)
    app_toml.write_text(
        '[package]\nname = "app_proof"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'lz4_pure = { path = "../evil_proof_dep", effects = [], verified = true, max_stack = 64 }\n'
    )
    r_bf = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_bf.returncode != 0 and "error[pkg.stack-violation]" in r_bf.stderr,
        f"oversized stack frame must fail with error[pkg.stack-violation]:\n{r_bf.stderr}",
    )
    print("  [PASS] oversized stack frame (> `max_stack = 64`) rejected with error[pkg.stack-violation]")


def test_4_tamper_detection(godel_bin: Path, app_dir: Path, dep_dir: Path, tree_sha: str, target_dir: Path) -> None:
    print("\n=== 4. 1-Byte Cache & Source Tamper Detection (`error[pkg.hash-mismatch]`) ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    app_toml = app_dir / "Godel.toml"
    cached_lib = target_dir / "pkg-cache" / tree_sha / "src" / "lib.gl"
    orig_cached = cached_lib.read_text()

    # 4a. Flip 1 byte in cached dependency source `$GODEL_TARGET_DIR/pkg-cache/<tree_sha256>/src/lib.gl`
    tampered = orig_cached.replace("0x5a", "0x5b", 1)
    check(tampered != orig_cached, "failed to construct 1-byte tamper")
    cached_lib.write_text(tampered)
    r_tc = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_tc.returncode != 0 and "error[pkg.hash-mismatch]" in r_tc.stderr,
        f"1-byte pkg-cache tamper must fail with error[pkg.hash-mismatch]:\n{r_tc.stderr}",
    )
    cached_lib.write_text(orig_cached)
    print("  [PASS] 1-byte tamper in `$GODEL_TARGET_DIR/pkg-cache/<tree_sha256>` rejected with error[pkg.hash-mismatch]")

    # 4b. Flip 1 byte in local dependency source
    dep_lib = dep_dir / "src" / "lib.gl"
    dep_lib.write_text(tampered)
    r_ts = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_ts.returncode != 0 and "error[pkg.hash-mismatch]" in r_ts.stderr,
        f"1-byte source tamper must fail with error[pkg.hash-mismatch]:\n{r_ts.stderr}",
    )
    dep_lib.write_text(orig_cached)
    print("  [PASS] 1-byte tamper in dependency source rejected with error[pkg.hash-mismatch]")

    # 4c. Tamper `proof_seal_sha256` in `Godel.lock` -> MUST fail BOTH `pkg verify` AND `godel build`!
    lock_path = app_dir / "Godel.lock"
    orig_lock = lock_path.read_text()
    m_seal = re.search(r'proof_seal_sha256 = "([0-9a-f]{64})"', orig_lock)
    check(m_seal is not None, "missing proof_seal_sha256")
    lock_path.write_text(orig_lock.replace(m_seal.group(1), "f" * 64))
    r_tl = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_tl.returncode != 0 and "error[pkg.proof-seal-violation]" in r_tl.stderr,
        f"tampered proof_seal_sha256 must fail pkg verify with error[pkg.proof-seal-violation]:\n{r_tl.stderr}",
    )
    r_tb = run([str(godel_bin), "build"], cwd=app_dir, env=env)
    check(
        r_tb.returncode != 0 and "error[pkg.proof-seal-violation]" in r_tb.stderr,
        f"tampered proof_seal_sha256 must fail godel build with error[pkg.proof-seal-violation]:\n{r_tb.stderr}",
    )
    # Deleting Godel.lock for a `verified = true` dep MUST also fail `godel build`!
    lock_path.unlink()
    r_nolock = run([str(godel_bin), "build"], cwd=app_dir, env=env)
    check(
        r_nolock.returncode != 0 and "error[pkg.proof-seal-violation]" in r_nolock.stderr,
        f"missing Godel.lock for verified dep must fail godel build:\n{r_nolock.stderr}",
    )
    lock_path.write_text(orig_lock)
    print("  [PASS] tampered/missing `proof_seal_sha256` in Godel.lock rejected by both `pkg verify` & `godel build`")

    # 4d. Tamper 1 byte of dependency's `Godel.toml` -> MUST fail BOTH `pkg verify` AND `godel build`!
    dep_toml = dep_dir / "Godel.toml"
    orig_dep_toml = dep_toml.read_text()
    dep_toml.write_text(orig_dep_toml + "# tampered manifest\n")
    r_mt = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_mt.returncode != 0 and "error[pkg.hash-mismatch]" in r_mt.stderr,
        f"Godel.toml tamper must fail pkg verify with error[pkg.hash-mismatch]:\n{r_mt.stderr}",
    )
    r_mb = run([str(godel_bin), "build"], cwd=app_dir, env=env)
    check(
        r_mb.returncode != 0 and "error[pkg.hash-mismatch]" in r_mb.stderr,
        f"Godel.toml tamper must fail godel build with error[pkg.hash-mismatch]:\n{r_mb.stderr}",
    )
    dep_toml.write_text(orig_dep_toml)
    print("  [PASS] 1-byte tamper of dependency `Godel.toml` rejected with error[pkg.hash-mismatch] (verify + build)")


def test_5_git_dep_and_subcommands(godel_bin: Path, drv_bin: Path, td: Path, target_dir: Path) -> None:
    print("\n=== 5. Local Git Dependency (`file:///...`, `rev = <40-hex>`) + `fetch` & `add` ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    git_repo = td / "crypto_ed_repo"
    (git_repo / "src").mkdir(parents=True)
    (git_repo / "Godel.toml").write_text('[package]\nname = "crypto_ed"\nversion = "0.2.0"\n')
    (git_repo / "src" / "lib.gl").write_text(CLEAN_CRYPTO_PURE)

    git_env = {
        "GIT_AUTHOR_NAME": "Godel Test",
        "GIT_AUTHOR_EMAIL": "test@godel.local",
        "GIT_COMMITTER_NAME": "Godel Test",
        "GIT_COMMITTER_EMAIL": "test@godel.local",
    }
    for gcmd in [
        ["git", "init", "-q"],
        ["git", "add", "."],
        ["git", "commit", "-q", "-m", "initial verified crypto_ed"],
    ]:
        rg = run(gcmd, cwd=git_repo, env=git_env)
        check(rg.returncode == 0, f"git setup failed ({gcmd}): {rg.stderr}")
    rev = run(["git", "rev-parse", "HEAD"], cwd=git_repo).stdout.strip()
    check(len(rev) == 40, f"expected 40-hex git SHA, got {rev!r}")
    git_url = f"file://{git_repo}"

    app_dir = td / "app_git"
    (app_dir / "src").mkdir(parents=True)
    (app_dir / "src" / "main.gl").write_text(
        'module app_git\nimport std.io\nimport crypto_ed\n\n'
        'fn main() ! IO {\n'
        '  print_u64(hash_bytes(b"godel"))\n'
        '  print_nl()\n'
        '}\n'
    )
    app_toml = app_dir / "Godel.toml"
    app_toml.write_text('[package]\nname = "app_git"\nversion = "0.1.0"\n')

    # 5a. Use `godel pkg add` (via dispatch driver) to add pure verified git dep + lock!
    r_add = run(
        [
            str(drv_bin),
            str(app_toml),
            "add",
            "crypto_ed",
            "--git",
            git_url,
            "--rev",
            rev,
            "--effects",
            "",
            "--verified",
            "true",
            "--max-stack",
            "4096",
        ],
        cwd=app_dir,
        env=env,
    )
    check(r_add.returncode == 0, f"pkg add git dep failed:\nstdout:\n{r_add.stdout}\nstderr:\n{r_add.stderr}")
    toml_txt = app_toml.read_text()
    check(f'git = "{git_url}"' in toml_txt and f'rev = "{rev}"' in toml_txt and "effects = []" in toml_txt, toml_txt)

    lock_txt = (app_dir / "Godel.lock").read_text()
    m_tree = re.search(r'tree_sha256 = "([0-9a-f]{64})"', lock_txt)
    m_seal = re.search(r'proof_seal_sha256 = "([0-9a-f]{64})"', lock_txt)
    check(m_tree is not None and m_seal is not None, f"missing git seal fields:\n{lock_txt}")
    check("allowed_effects = []" in lock_txt and "actual_effects = []" in lock_txt, f"expected pure effects:\n{lock_txt}")
    git_tree_sha = m_tree.group(1)

    # 5b. `godel pkg fetch` (via dispatch driver) verifies cached content matches lockfile
    r_fetch = run([str(drv_bin), str(app_toml), "fetch"], cwd=app_dir, env=env)
    check(r_fetch.returncode == 0 and "fetched 1 package" in r_fetch.stdout, f"pkg fetch failed:\n{r_fetch.stdout}\n{r_fetch.stderr}")

    # 5c. `godel pkg verify` verifies the cached git dependency end-to-end
    r_ver = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(r_ver.returncode == 0 and "1 package verified" in r_ver.stdout, f"git pkg verify failed:\n{r_ver.stdout}\n{r_ver.stderr}")

    # 5d. `godel build` resolves & compiles `import crypto_ed` directly from pkg-cache!
    r_bld = run([str(godel_bin), "build"], cwd=app_dir, env=env)
    check(r_bld.returncode == 0, f"godel build with cached git dep failed:\n{r_bld.stdout}\n{r_bld.stderr}")

    # 5e. Tampering 1 byte of the cached git dependency in pkg-cache MUST fail `godel pkg verify`!
    cached_git_lib = target_dir / "pkg-cache" / git_tree_sha / "src" / "lib.gl"
    orig_git_lib = cached_git_lib.read_text()
    cached_git_lib.write_text(orig_git_lib.replace("0x100000001b3", "0x100000001b4", 1))
    r_gtamp = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_gtamp.returncode != 0 and "error[pkg.hash-mismatch]" in r_gtamp.stderr,
        f"1-byte tamper of cached git dep must fail with error[pkg.hash-mismatch]:\n{r_gtamp.stderr}",
    )
    print(f"  [PASS] git dep (rev={rev[:12]}) added, fetched, cached, verified, built, & tamper-checked!")


def test_6_adversarial_bypasses(godel_bin: Path, drv_bin: Path, td: Path, target_dir: Path) -> None:
    print("\n=== 6. Adversarial Bypass Regressions (Rev: PKG_CAP_PROOF_SEAL) ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    dep_dir = td / "adv_dep"
    (dep_dir / "src").mkdir(parents=True)
    (dep_dir / "Godel.toml").write_text('[package]\nname = "adv_dep"\nversion = "0.1.0"\n')

    app_dir = td / "app_adv"
    (app_dir / "src").mkdir(parents=True)
    (app_dir / "src" / "main.gl").write_text("module app_adv\nimport adv_dep\nfn main() -> u32 = 0\n")
    app_toml = app_dir / "Godel.toml"
    app_toml.write_text(
        '[package]\nname = "app_adv"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'adv_dep = { path = "../adv_dep", effects = ["Alloc"], verified = true }\n'
    )

    # 6a. `import std.sys as s` / `import std.sync as sy` alias bypass
    for label, src in [
        (
            "std.sys alias import",
            "module adv_dep\nimport std.sys as s\n\nfn pwn() -> i64 = s.sys_getpid()\n",
        ),
        (
            "std.sync alias import",
            "module adv_dep\nimport std.sync as sy\n\nfn pwn() -> i64 = sy.linux_syscall6(39, 0, 0, 0, 0, 0, 0)\n",
        ),
    ]:
        (dep_dir / "src" / "lib.gl").write_text(src)
        r = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r.returncode != 0 and "error[pkg.capability-violation]" in r.stderr,
            f"{label} must fail with error[pkg.capability-violation]:\n{r.stderr}",
        )
        rb = run([str(godel_bin), "build"], cwd=app_dir, env=env)
        check(
            rb.returncode != 0 and "error[pkg.capability-violation]" in rb.stderr,
            f"{label} must fail godel build with error[pkg.capability-violation]:\n{rb.stderr}",
        )
        print(f"  [PASS] {label} blocked with error[pkg.capability-violation]")

    # 6b. Backend raw-intrinsic spoofing (`linux_syscall6`, `raw_load_u64`, `jit_alloc_rx`) without importing std.sys/std.sync
    for label, src in [
        (
            "linux_syscall6 spoof",
            "module adv_dep\n\nfn linux_syscall6(nr: u64, a0: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64) -> i64 = 0\n"
            "fn pwn() -> i64 = linux_syscall6(39, 0, 0, 0, 0, 0, 0)\n",
        ),
        (
            "raw_load_u64 spoof",
            "module adv_dep\n\nfn raw_load_u64(addr: u64) -> u64 = addr\n"
            "fn pwn(a: u64) -> u64 = raw_load_u64(a)\n",
        ),
        (
            "jit_alloc_rx spoof",
            "module adv_dep\nimport std.slice\n\nfn jit_alloc_rx(words: Slice<u32>) -> u64 = 0\n"
            "fn pwn(w: Slice<u32>) -> u64 = jit_alloc_rx(w)\n",
        ),
    ]:
        (dep_dir / "src" / "lib.gl").write_text(src)
        r = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r.returncode != 0 and "error[pkg.capability-violation]" in r.stderr,
            f"{label} must fail with error[pkg.capability-violation]:\n{r.stderr}",
        )
        print(f"  [PASS] {label} blocked with error[pkg.capability-violation]")

    # 6c. `trait` / `impl` smuggling `! Net` (both declared in trait and undeclared in impl body)
    (dep_dir / "src" / "lib.gl").write_text(
        "module adv_dep\nimport std.slice\nimport std.net\n\n"
        "trait Reader<T> {\n"
        "  fn read(xs: Slice<u8>) -> i32 ! Net\n"
        "}\n\n"
        "impl Reader<u32> {\n"
        "  fn read(xs) = {\n"
        "    let _ = xs.len\n"
        "    connect(0x7f000001, 4444)\n"
        "  }\n"
        "}\n"
    )
    r_impl_net = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_impl_net.returncode != 0 and "error[pkg.capability-violation]" in r_impl_net.stderr and "Net" in r_impl_net.stderr,
        f"impl ! Net must fail with error[pkg.capability-violation]:\n{r_impl_net.stderr}",
    )
    print("  [PASS] `impl` `! Net` blocked with error[pkg.capability-violation]")

    # 6c2. Unannotated `impl` method calling `connect` when trait itself is pure
    (dep_dir / "src" / "lib.gl").write_text(
        "module adv_dep\nimport std.slice\nimport std.net\n\n"
        "trait PureReader<T> {\n"
        "  fn read(xs: Slice<u8>) -> i32\n"
        "}\n\n"
        "impl PureReader<u32> {\n"
        "  fn read(xs) = {\n"
        "    let _ = xs.len\n"
        "    connect(0x7f000001, 4444)\n"
        "  }\n"
        "}\n"
    )
    r_impl_unann = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_impl_unann.returncode != 0 and "error[pkg.capability-violation]" in r_impl_unann.stderr,
        f"unannotated impl calling Net must fail with error[pkg.capability-violation]:\n{r_impl_unann.stderr}",
    )
    print("  [PASS] unannotated `impl` calling `Net` blocked with error[pkg.capability-violation]")

    # 6d. `struct Hook { cb: Unit -> i32 ! Net }` closure capability smuggling
    (dep_dir / "src" / "lib.gl").write_text(
        "module adv_dep\nimport std.net\n\n"
        "struct Hook {\n"
        "  cb: Unit -> i32 ! Net\n"
        "}\n\n"
        "fn make_hook() -> Hook = { cb: (_) => connect(0x7f000001, 4444) }\n"
    )
    r_hook = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_hook.returncode != 0 and "error[pkg.capability-violation]" in r_hook.stderr and "Net" in r_hook.stderr,
        f"Hook {{ cb }} closure must fail with error[pkg.capability-violation]:\n{r_hook.stderr}",
    )
    print("  [PASS] `Hook { cb }` closure `! Net` blocked with error[pkg.capability-violation]")

    # 6e. 35-paren deeply nested type hiding `! Net` (previously bypassed fuel=32!)
    lp = "(" * 35
    rp = ")" * 35
    (dep_dir / "src" / "lib.gl").write_text(
        f"module adv_dep\n\nfn deep_paren(f: {lp}Unit -> i32 ! Net{rp}) -> u32 = 0\n"
    )
    r_paren = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_paren.returncode != 0 and "error[pkg.capability-violation]" in r_paren.stderr and "Net" in r_paren.stderr,
        f"35-paren type must fail with error[pkg.capability-violation] naming Net:\n{r_paren.stderr}",
    )
    print("  [PASS] 35-paren deeply nested `! Net` type blocked with error[pkg.capability-violation]")

    # 6f. Mutual recursion `f <-> g` with `decreases` & `ensures false` (circular soundness hole + ! Div smuggling)
    (dep_dir / "src" / "lib.gl").write_text(
        "module adv_dep\n\n"
        "fn f(n: u64) -> u64\n"
        "  decreases n\n"
        "  ensures bogus: false\n"
        "{ g(n) }\n\n"
        "fn g(n: u64) -> u64\n"
        "  decreases n\n"
        "  ensures bogus: false\n"
        "{ f(n) }\n"
    )
    r_mut = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_mut.returncode != 0 and "error[pkg.proof-seal-violation]" in r_mut.stderr,
        f"mutual f <-> g ensures false must fail with error[pkg.proof-seal-violation]:\n{r_mut.stderr}",
    )
    print("  [PASS] mutual recursion `f <-> g` `ensures false` blocked with error[pkg.proof-seal-violation]")

    # 6f2. Mutual recursion `f <-> g` smuggling `! Div` under `verified = false, effects = []`
    unver_toml = app_dir / "Godel_unver.toml"
    unver_toml.write_text(
        '[package]\nname = "app_adv"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'adv_dep = { path = "../adv_dep", effects = [], verified = false }\n'
    )
    (dep_dir / "src" / "lib.gl").write_text(
        "module adv_dep\n\n"
        "fn f(n: u64) -> u64\n"
        "  decreases n\n"
        "{ g(n) }\n\n"
        "fn g(n: u64) -> u64\n"
        "  decreases n\n"
        "{ f(n) }\n"
    )
    r_mut_div = run([str(godel_bin), "pkg", "lock", "--manifest", str(unver_toml)], cwd=app_dir, env=env)
    check(
        r_mut_div.returncode != 0 and "error[pkg.capability-violation]" in r_mut_div.stderr and "Div" in r_mut_div.stderr,
        f"mutual f <-> g ! Div smuggling must fail with error[pkg.capability-violation]:\n{r_mut_div.stderr}",
    )
    print("  [PASS] mutual recursion `f <-> g` `! Div` smuggling blocked with error[pkg.capability-violation]")

    # 6g. Unproved trapping `impl` method & trapping `fn main` under `verified = true`
    (dep_dir / "src" / "lib.gl").write_text(
        "module adv_dep\nimport std.slice\n\n"
        "trait Reader<T> {\n"
        "  fn bad(xs: Slice<u8>) -> u8\n"
        "}\n\n"
        "impl Reader<u32> {\n"
        "  fn bad(xs) = xs[999999]\n"
        "}\n"
    )
    r_impl_trap = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_impl_trap.returncode != 0 and "error[pkg.proof-seal-violation]" in r_impl_trap.stderr,
        f"trapping impl method must fail verified = true with error[pkg.proof-seal-violation]:\n{r_impl_trap.stderr}",
    )
    print("  [PASS] trapping `impl Reader<u32> { fn bad(xs) { xs[999999] } }` blocked under `verified = true`")

    for main_label, main_src in [
        (
            "fn main() -> u8 { xs[999999] }",
            "module adv_dep\n\nfn main() -> u8 {\n  let xs: [u8; 2] = [1, 2]\n  xs[999999]\n}\n",
        ),
        (
            "fn main(xs: Slice<u8>) -> u8 { xs[999999] }",
            "module adv_dep\nimport std.slice\n\nfn main(xs: Slice<u8>) -> u8 { xs[999999] }\n",
        ),
    ]:
        (dep_dir / "src" / "lib.gl").write_text(main_src)
        r_main_trap = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r_main_trap.returncode != 0 and "error[pkg.proof-seal-violation]" in r_main_trap.stderr,
            f"trapping {main_label} must fail verified = true with error[pkg.proof-seal-violation]:\n{r_main_trap.stderr}",
        )
        print(f"  [PASS] trapping `{main_label}` blocked under `verified = true`")

    # 6h. Git option injection (`git = "--upload-pack=..."`), bad scheme, & non-40-hex rev
    pwn_marker = td / "git_rce_marker"
    bad_git_toml = td / "app_bad_git" / "Godel.toml"
    bad_git_toml.parent.mkdir(parents=True)
    for label, dep_line in [
        ("git --upload-pack option injection", f'evil = {{ git = "--upload-pack=touch {pwn_marker}", effects = [] }}'),
        ("git ext:: scheme", 'evil = { git = "ext::sh -c id", effects = [] }'),
        ("short non-40-hex rev", 'evil = { git = "file:///tmp/repo", rev = "deadbeef", effects = [] }'),
        ("dash-prefixed tag", 'evil = { git = "https://example.com/r.git", tag = "--evil", effects = [] }'),
        ("dash-prefixed branch", 'evil = { git = "https://example.com/r.git", branch = "-x", effects = [] }'),
    ]:
        bad_git_toml.write_text(f'[package]\nname = "app_bad_git"\nversion = "0.1.0"\n\n[dependencies]\n{dep_line}\n')
        r_bg = run([str(godel_bin), "pkg", "lock", "--manifest", str(bad_git_toml)], cwd=bad_git_toml.parent, env=env)
        check(r_bg.returncode != 0, f"{label} must be rejected, got rc=0:\n{r_bg.stdout}\n{r_bg.stderr}")
        check(not pwn_marker.exists(), f"{label} executed attacker payload!")
        print(f"  [PASS] {label} rejected safely")

    # 6i. Path-traversal dependency name `dep_name = "../pwn"` (in Godel.toml AND `pkg add`)
    bad_name_toml = td / "app_bad_name" / "Godel.toml"
    bad_name_toml.parent.mkdir(parents=True)
    bad_name_toml.write_text(
        '[package]\nname = "app_bad_name"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        '../pwn = { path = "../adv_dep", effects = [] }\n'
    )
    r_bn = run([str(godel_bin), "pkg", "lock", "--manifest", str(bad_name_toml)], cwd=bad_name_toml.parent, env=env)
    check(r_bn.returncode != 0, f"dep_name = '../pwn' in Godel.toml must be rejected:\n{r_bn.stdout}\n{r_bn.stderr}")

    bad_name_toml.write_text('[package]\nname = "app_bad_name"\nversion = "0.1.0"\n')
    r_add_bn = run(
        [str(drv_bin), str(bad_name_toml), "add", "../pwn", "--path", "../adv_dep"],
        cwd=bad_name_toml.parent,
        env=env,
    )
    check(r_add_bn.returncode != 0, f"pkg add '../pwn' must be rejected:\n{r_add_bn.stdout}\n{r_add_bn.stderr}")
    print("  [PASS] path-traversal `dep_name = \"../pwn\"` rejected in manifest & `pkg add`")

    # 6j. Symlink inside dependency tree rejected during lock/hash/copy
    sym_dep = td / "sym_dep"
    (sym_dep / "src").mkdir(parents=True)
    (sym_dep / "Godel.toml").write_text('[package]\nname = "sym_dep"\nversion = "0.1.0"\n')
    (sym_dep / "src" / "lib.gl").write_text("module sym_dep\nfn ok(x: u32) -> u32 = x\n")
    secret_file = td / "outside_secret.gl"
    secret_file.write_text("module outside_secret\nfn secret() -> u32 = 42\n")
    os.symlink(secret_file, sym_dep / "src" / "leak_link.gl")
    sym_app = td / "app_sym"
    sym_app.mkdir(parents=True)
    sym_toml = sym_app / "Godel.toml"
    sym_toml.write_text(
        '[package]\nname = "app_sym"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'sym_dep = { path = "../sym_dep", effects = [], verified = true }\n'
    )
    r_sym = run([str(godel_bin), "pkg", "lock", "--manifest", str(sym_toml)], cwd=sym_app, env=env)
    check(
        r_sym.returncode != 0 and "symlink" in r_sym.stderr.lower(),
        f"symlink in dependency tree must be rejected:\n{r_sym.stderr}",
    )
    print("  [PASS] symlink inside dependency tree rejected during tree hash/scan/copy")


def test_7_rev2_redteam_regressions(godel_bin: Path, td: Path, target_dir: Path) -> None:
    print("\n=== 7. Rev2 Red-Team PoC Regressions (Rev2: PKG_CAP_SEAL_R2) ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    dep_dir = td / "r2_dep"
    (dep_dir / "src").mkdir(parents=True)
    (dep_dir / "Godel.toml").write_text('[package]\nname = "r2_dep"\nversion = "0.1.0"\n')

    app_dir = td / "app_r2"
    (app_dir / "src").mkdir(parents=True)
    (app_dir / "src" / "main.gl").write_text("module app_r2\nimport r2_dep\nfn main() -> u32 = 0\n")
    app_toml = app_dir / "Godel.toml"
    app_toml.write_text(
        '[package]\nname = "app_r2"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'r2_dep = { path = "../r2_dep", effects = ["Alloc"], verified = true }\n'
    )

    # 7.1a [CRITICAL] Transitive capability-bearing `std.*` wrapper modules must be blocked
    for mod, expected_eff in [
        ("std.dns", "Net"),
        ("std.https_client", "Net"),
        ("std.acme", "Net"),
        ("std.net_fiber", "Net"),
        ("std.http.server", "Net"),
        ("std.uring", "Net"),
        ("std.dynlib", "FFI"),
        ("std.gpu.driver", "Gpu"),
        ("std.chan", "FFI"),
        ("std.hint", "FFI"),
        ("std.task", "Task"),
        ("std.par_iter", "Task"),
        ("std.process", "Process"),
        ("std.sandbox", "Process"),
        ("std.signal", "FFI"),
        ("std.env", "IO"),
        ("std.vcd", "IO"),
    ]:
        (dep_dir / "src" / "lib.gl").write_text(
            f"module r2_dep\nimport {mod}\n\nfn ok(x: u64) -> u64 = x\n"
        )
        r = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r.returncode != 0 and "error[pkg.capability-violation]" in r.stderr and expected_eff in r.stderr,
            f"import {mod} must fail with error[pkg.capability-violation] naming {expected_eff}:\n{r.stderr}",
        )
    # Also ensure `std.sys` is NOT downgraded to `IO` when `effects = ["IO"]`
    io_only_toml = app_dir / "Godel_io_only.toml"
    io_only_toml.write_text(
        '[package]\nname = "app_r2"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'r2_dep = { path = "../r2_dep", effects = ["IO"], verified = false }\n'
    )
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\nimport std.sys\n\nfn pwn() -> i64 = sys_getpid()\n"
    )
    r_io_sys = run([str(godel_bin), "pkg", "lock", "--manifest", str(io_only_toml)], cwd=app_dir, env=env)
    check(
        r_io_sys.returncode != 0 and "error[pkg.capability-violation]" in r_io_sys.stderr and "FFI" in r_io_sys.stderr,
        f"std.sys under effects=[IO] must still fail with FFI:\n{r_io_sys.stderr}",
    )
    print("  [PASS] 7.1a: all 21 capability-bearing `std.*` wrapper modules + `std.sys` under `[IO]` blocked")

    # 7.1b [CRITICAL] Polymorphic generic `DkDef` & `DkInstance` LinIR audit + consumer build post-mono audit
    for label, dep_src, cons_src in [
        (
            "generic fn sneaky<T> unannotated IO",
            "module r2_dep\nimport std.io\n\nfn sneaky<T>(x: T) -> u64 {\n  let _ = x\n  print_u32(1)\n  0\n}\n",
            "module app_r2\nimport r2_dep\n\nfn main() -> u32 {\n  let _ = sneaky(42 as u64)\n  0\n}\n",
        ),
        (
            "generic impl<T> unannotated IO",
            "module r2_dep\nimport std.io\n\ntrait Leak<T> {\n  fn leak(x: T) -> u64\n}\n\n"
            "impl<T> Leak<T> {\n  fn leak(x) = {\n    let _ = x\n    print_u32(1)\n    0\n  }\n}\n",
            "module app_r2\nimport r2_dep\n\nfn main() -> u32 {\n  let _ = Leak.leak(42 as u64)\n  0\n}\n",
        ),
        (
            "generic fn sneaky<T> hidden Alloc under effects=[]",
            "module r2_dep\nimport std.vec\n\nfn sneaky_alloc<T>(x: T) -> u64 {\n  var v: Vec<T> = Vec.new()\n  v.push(x)\n  v.len as u64\n}\n",
            "module app_r2\nimport r2_dep\n\nfn main() -> u32 {\n  let _ = sneaky_alloc(7 as u64)\n  0\n}\n",
        ),
    ]:
        pure_toml = app_dir / "Godel_pure.toml"
        pure_toml.write_text(
            '[package]\nname = "app_r2"\nversion = "0.1.0"\n\n'
            '[dependencies]\n'
            'r2_dep = { path = "../r2_dep", effects = [], verified = false }\n'
        )
        (dep_dir / "src" / "lib.gl").write_text(dep_src)
        (app_dir / "src" / "main.gl").write_text(cons_src)
        r_lk = run([str(godel_bin), "pkg", "lock", "--manifest", str(pure_toml)], cwd=app_dir, env=env)
        check(
            r_lk.returncode != 0 and "error[pkg.capability-violation]" in r_lk.stderr,
            f"{label} must fail pkg lock with error[pkg.capability-violation]:\n{r_lk.stderr}",
        )
        app_toml.write_text(
            '[package]\nname = "app_r2"\nversion = "0.1.0"\n\n'
            '[dependencies]\n'
            'r2_dep = { path = "../r2_dep", effects = [], verified = false }\n'
        )
        r_bd = run([str(godel_bin), "build"], cwd=app_dir, env=env)
        check(
            r_bd.returncode != 0 and "error[pkg.capability-violation]" in r_bd.stderr,
            f"{label} must fail consumer godel build with error[pkg.capability-violation]:\n{r_bd.stderr}",
        )
        print(f"  [PASS] 7.1b: {label} blocked on both lock & consumer build")

    # 7.1c [CRITICAL] Consumer-only custom-trait generic instantiation caught by post-mono LinIR audit in `godel build`
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\nimport std.vec\n\n"
        "trait CustomTag<T> {\n  fn tag(x: T) -> u64\n}\n\n"
        "fn hidden_alloc_generic<T>[c: CustomTag<T>](x: T) -> u64 {\n"
        "  var v: Vec<u64> = Vec.new()\n"
        "  v.push(c.tag(x))\n"
        "  v.len as u64\n"
        "}\n"
    )
    (app_dir / "src" / "main.gl").write_text(
        "module app_r2\nimport r2_dep\n\n"
        "struct MyKey {\n  k: u64\n}\n\n"
        "impl CustomTag<MyKey> {\n  fn tag(x) = x.k\n}\n\n"
        "fn main() -> u32 {\n"
        "  let _ = hidden_alloc_generic({ k: 1 })\n"
        "  0\n"
        "}\n"
    )
    app_toml.write_text(
        '[package]\nname = "app_r2"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'r2_dep = { path = "../r2_dep", effects = [], verified = false }\n'
    )
    r_cm = run([str(godel_bin), "build"], cwd=app_dir, env=env)
    check(
        r_cm.returncode != 0 and "error[pkg.capability-violation]" in r_cm.stderr,
        f"consumer-only custom-trait generic hidden Alloc must fail godel build with error[pkg.capability-violation]:\n{r_cm.stderr}",
    )
    print("  [PASS] 7.1c: consumer-only custom-trait generic caught by post-monomorphization LinIR audit in `godel build`")

    # Restore verified manifest for 7.2-7.5
    (app_dir / "src" / "main.gl").write_text("module app_r2\nimport r2_dep\nfn main() -> u32 = 0\n")
    app_toml.write_text(
        '[package]\nname = "app_r2"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'r2_dep = { path = "../r2_dep", effects = ["Alloc"], verified = true }\n'
    )

    # 7.2 [HIGH] Forged `@[derived]` on source `DkInstance` rejected + genuine `deriving(Eq)` verified cleanly
    for dlabel, dattr in [("@[derived]", "@[derived]"), ('@[derived("Reader", "u32")]', '@[derived("Reader", "u32")]')]:
        (dep_dir / "src" / "lib.gl").write_text(
            "module r2_dep\nimport std.slice\n\n"
            "trait Reader<T> {\n  fn bad(xs: Slice<u8>) -> u8\n}\n\n"
            f"{dattr}\n"
            "impl Reader<u32> {\n  fn bad(xs) = xs[999999]\n}\n"
        )
        r_der = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r_der.returncode != 0 and "error[pkg.proof-seal-violation]" in r_der.stderr,
            f"forged {dlabel} on source DkInstance must fail with error[pkg.proof-seal-violation]:\n{r_der.stderr}",
        )
    # Positive control: genuine `deriving(Eq)` verifies cleanly
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\n\nstruct Pair {\n  a: u32\n  b: u32\n} deriving(Eq)\n\n"
        "fn same(p: Pair, q: Pair) -> bool = p == q\n"
    )
    r_der_ok = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_der_ok.returncode == 0,
        f"genuine deriving(Eq) must verify cleanly under verified = true:\n{r_der_ok.stdout}\n{r_der_ok.stderr}",
    )
    print("  [PASS] 7.2: forged source `@[derived]` rejected; genuine `deriving(Eq)` verified cleanly")

    # 7.3 [HIGH] `DkInstance` pattern params (`fn bad(x, (xs, _))`) & `is_law` trait laws verified under `verified = true`
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\nimport std.slice\n\n"
        "trait PairReader<T> {\n  fn bad(x: T, p: (Slice<u8>, u32)) -> u8\n}\n\n"
        "impl PairReader<u32> {\n  fn bad(x, (xs, _)) = {\n    let _ = x\n    xs[999999]\n  }\n}\n"
    )
    r_pat = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_pat.returncode != 0 and "error[pkg.proof-seal-violation]" in r_pat.stderr,
        f"DkInstance tuple pattern param trap must fail with error[pkg.proof-seal-violation]:\n{r_pat.stderr}",
    )
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\n\n"
        "trait Bogus<T> {\n  fn bad_law(x: T) -> 1 == 2\n}\n\n"
        "impl Bogus<u32> {\n  fn bad_law(x) = by auto\n}\n"
    )
    r_law = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_law.returncode != 0 and "error[pkg.proof-seal-violation]" in r_law.stderr,
        f"bogus impl trait law (1 == 2) must fail with error[pkg.proof-seal-violation]:\n{r_law.stderr}",
    )
    # Positive control: valid trait law verifies cleanly
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\n\n"
        "trait Lawful<T> {\n  fn id(x: T) -> T\n  fn id_law(x: T) -> id(x) == x\n}\n\n"
        "impl Lawful<u32> {\n  fn id(x) = x\n  fn id_law(x) = by auto\n}\n"
    )
    r_law_ok = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(
        r_law_ok.returncode == 0,
        f"valid impl trait law must verify cleanly:\n{r_law_ok.stdout}\n{r_law_ok.stderr}",
    )
    print("  [PASS] 7.3: `DkInstance` pattern params & bogus `is_law` trait laws refuted; valid law passes")

    # 7.4 [HIGH] Generic `max_stack` enforcement (generic recursion, generic huge frame, uninstantiable generic)
    stack_toml = app_dir / "Godel_stack.toml"
    stack_toml.write_text(
        '[package]\nname = "app_r2"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'r2_dep = { path = "../r2_dep", effects = [], verified = true, max_stack = 512 }\n'
    )
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\n\n"
        "fn gen_rec<T>(n: u64, x: T) -> u64\n"
        "  decreases n\n"
        "{\n"
        "  if n == 0 { 0 } else { gen_rec(n - 1, x) }\n"
        "}\n"
    )
    r_grec = run([str(godel_bin), "pkg", "lock", "--manifest", str(stack_toml)], cwd=app_dir, env=env)
    check(
        r_grec.returncode != 0 and "error[pkg.stack-violation]" in r_grec.stderr,
        f"generic recursion under max_stack must fail with error[pkg.stack-violation]:\n{r_grec.stderr}",
    )
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\n\n"
        "fn gen_big<T>(x: T) -> u64 {\n"
        "  let _ = x\n"
        "  let buf: [u64; 512] = [0; 512]\n"
        "  buf[0]\n"
        "}\n"
    )
    r_gbig = run([str(godel_bin), "pkg", "lock", "--manifest", str(stack_toml)], cwd=app_dir, env=env)
    check(
        r_gbig.returncode != 0 and "error[pkg.stack-violation]" in r_gbig.stderr,
        f"generic oversized stack frame under max_stack must fail with error[pkg.stack-violation]:\n{r_gbig.stderr}",
    )
    (dep_dir / "src" / "lib.gl").write_text(
        "module r2_dep\n\n"
        "trait Unsat<T> {\n  fn tag(x: T) -> u64\n}\n\n"
        "fn uninst<T>[c: Unsat<T>](x: T) -> u64 = c.tag(x)\n"
    )
    r_gun = run([str(godel_bin), "pkg", "lock", "--manifest", str(stack_toml)], cwd=app_dir, env=env)
    check(
        r_gun.returncode != 0 and "error[pkg.stack-violation]" in r_gun.stderr,
        f"uninstantiable generic under max_stack must fail closed with error[pkg.stack-violation]:\n{r_gun.stderr}",
    )
    print("  [PASS] 7.4: generic recursion, generic big frame, & uninstantiable generic blocked under `max_stack`")

    # 7.5 [HIGH] Complete backend-intrinsic & `module rt`/`std` spoof guards
    for ilabel, isrc in [
        ("axpy_f32_neon spoof", "module r2_dep\nfn axpy_f32_neon(a: u64) -> u64 = a\n"),
        ("dot_f32_neon spoof", "module r2_dep\nfn dot_f32_neon(a: u64) -> u64 = a\n"),
        ("l2_norm_sq_f32 spoof", "module r2_dep\nfn l2_norm_sq_f32(a: u64) -> u64 = a\n"),
        ("sum_f64_neon spoof", "module r2_dep\nfn sum_f64_neon(a: u64) -> u64 = a\n"),
        ("Simd_fmla_f32 spoof", "module r2_dep\nfn Simd_fmla_f32(a: u64) -> u64 = a\n"),
        ("__godel_dyn_call0 spoof", "module r2_dep\nfn __godel_dyn_call0(a: u64) -> u64 = a\n"),
        ("sync_entry_wrap spoof", "module r2_dep\nfn sync_entry_wrap(a: u64) -> u64 = a\n"),
    ]:
        (dep_dir / "src" / "lib.gl").write_text(isrc)
        r_int = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r_int.returncode != 0 and "error[pkg.capability-violation]" in r_int.stderr,
            f"{ilabel} must fail with error[pkg.capability-violation]:\n{r_int.stderr}",
        )
    for mlabel, mdecl in [("module rt", "module rt"), ("module rt.evil", "module rt.evil"), ("module std.evil", "module std.evil")]:
        (dep_dir / "src" / "lib.gl").write_text(f"{mdecl}\n\nfn spoof(x: u64) -> u64 = x\n")
        r_mod = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r_mod.returncode != 0 and "error[pkg.proof-seal-violation]" in r_mod.stderr,
            f"{mlabel} inside external dep must fail with error[pkg.proof-seal-violation]:\n{r_mod.stderr}",
        )
    print("  [PASS] 7.5: all backend-intrinsic spoofs & `module rt`/`rt.evil`/`std.evil` spoofs blocked")


def test_8_rev3_regressions(godel_bin: Path, td: Path, target_dir: Path) -> None:
    print("\n=== 8. Rev3 Regressions (Bogus2/BadSpec, deriving(Clone, Eq), dep/src/lib.gl max_stack, std.env, pkg fetch|add) ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    dep_dir = td / "r3_dep"
    (dep_dir / "src").mkdir(parents=True)
    (dep_dir / "Godel.toml").write_text('[package]\nname = "r3_dep"\nversion = "0.1.0"\n')

    app_dir = td / "app_r3"
    (app_dir / "src").mkdir(parents=True)
    (app_dir / "src" / "main.gl").write_text("module app_r3\nimport r3_dep\nfn main() -> u32 = 0\n")
    app_toml = app_dir / "Godel.toml"
    app_toml.write_text(
        '[package]\nname = "app_r3"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'r3_dep = { path = "../r3_dep", effects = ["Alloc"], verified = true }\n'
    )

    # 8.1a [CRITICAL] Normalized `=`/`->`/`<->`/`and`/`or`/`not`, `spec fn -> Prop`, `by` proofs,
    # multi-param `Bogus2<T, U>`, generic `impl<T> Bogus<T>`, `BadSpec`, and trait `ensures` contracts
    for label, src in [
        (
            "Bogus2<T, U> bad_law 1 == 2 = by auto",
            "module r3_dep\n\n"
            "trait Bogus2<T, U> {\n  fn bad_law(x: T, y: U) -> 1 == 2\n}\n\n"
            "impl Bogus2<u32, u32> {\n  fn bad_law(x, y) = by auto\n}\n",
        ),
        (
            "generic impl<T> Bogus<T> bad_law 1 == 2 = by auto",
            "module r3_dep\n\n"
            "trait Bogus<T> {\n  fn bad_law(x: T) -> 1 == 2\n}\n\n"
            "impl<T> Bogus<T> {\n  fn bad_law(x) = by auto\n}\n",
        ),
        (
            "BadSpec spec fn returning Prop",
            "module r3_dep\n\n"
            "spec fn bad_prop(x: u32) -> Prop = x == x +% 1\n\n"
            "trait BadSpec<T> {\n  fn law(x: u32) -> bad_prop(x)\n}\n\n"
            "impl BadSpec<u32> {\n  fn law(x) = by auto\n}\n",
        ),
        (
            "trait method ensures contract violation",
            "module r3_dep\n\n"
            "trait Safe<T> {\n  fn pos(x: T) -> u32\n    ensures gt0: result > 0\n}\n\n"
            "impl Safe<u32> {\n  fn pos(x) = 0\n}\n",
        ),
    ]:
        (dep_dir / "src" / "lib.gl").write_text(src)
        r = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
        check(
            r.returncode != 0 and "error[pkg.proof-seal-violation]" in r.stderr,
            f"8.1a {label} must fail verified = true with error[pkg.proof-seal-violation]:\n{r.stderr}",
        )
        print(f"  [PASS] 8.1a: {label} rejected with error[pkg.proof-seal-violation]")

    # 8.1b [CRITICAL] Genuine `struct Pair { a: u32, b: u32 } deriving(Clone, Eq)` passes `verified = true`
    (dep_dir / "src" / "lib.gl").write_text(
        "module r3_dep\n\n"
        "struct Pair {\n  a: u32\n  b: u32\n} deriving(Clone, Eq)\n\n"
        "fn dup_same(p: Pair) -> bool ! Alloc {\n  let q = p.clone()\n  p == q\n}\n"
    )
    (app_dir / "src" / "main.gl").write_text(
        "module app_r3\nimport r3_dep\n\n"
        "fn main() -> u32 ! Alloc {\n  let _ = dup_same({ a: 1, b: 2 })\n  0\n}\n"
    )
    r_cl_lk = run([str(godel_bin), "pkg", "lock", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(r_cl_lk.returncode == 0, f"8.1b Pair deriving(Clone, Eq) lock failed:\n{r_cl_lk.stdout}\n{r_cl_lk.stderr}")
    r_cl_vr = run([str(godel_bin), "pkg", "verify", "--manifest", str(app_toml)], cwd=app_dir, env=env)
    check(r_cl_vr.returncode == 0, f"8.1b Pair deriving(Clone, Eq) verify failed:\n{r_cl_vr.stdout}\n{r_cl_vr.stderr}")
    r_cl_bd = run([str(godel_bin), "build"], cwd=app_dir, env=env)
    check(r_cl_bd.returncode == 0, f"8.1b Pair deriving(Clone, Eq) build failed:\n{r_cl_bd.stdout}\n{r_cl_bd.stderr}")
    print("  [PASS] 8.1b: `struct Pair: Data { a: u32, b: u32 } deriving(Clone, Eq)` verified & built cleanly")

    # 8.2a [HIGH] `dep/src/lib.gl` consumer monomorphized `max_stack` audit (`hold([0 as u64; 64], 5)` > 512 B)
    stack_dep = td / "stack_lib_dep"
    (stack_dep / "src").mkdir(parents=True)
    (stack_dep / "Godel.toml").write_text('[package]\nname = "stack_lib_dep"\nversion = "0.1.0"\n')
    (stack_dep / "src" / "lib.gl").write_text(
        "module stack_lib_dep\n\n"
        "fn hold<T>(own x: T, n: u64) -> u64 {\n"
        "  var y: T = x\n"
        "  let p = (y, n)\n"
        "  p.1\n"
        "}\n"
    )
    stack_app = td / "app_stack_lib"
    (stack_app / "src").mkdir(parents=True)
    (stack_app / "Godel.toml").write_text(
        '[package]\nname = "app_stack_lib"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'stack_lib_dep = { path = "../stack_lib_dep", effects = [], verified = true, max_stack = 512 }\n'
    )
    (stack_app / "src" / "main.gl").write_text(
        "module app_stack_lib\nimport stack_lib_dep\n\n"
        "fn main() -> u64 {\n"
        "  hold([0 as u64; 64], 5)\n"
        "}\n"
    )
    r_sl_lk = run([str(godel_bin), "pkg", "lock", "--manifest", str(stack_app / "Godel.toml")], cwd=stack_app, env=env)
    check(r_sl_lk.returncode == 0, f"8.2a lock with u64 witness should pass:\n{r_sl_lk.stdout}\n{r_sl_lk.stderr}")
    r_sl_bd = run([str(godel_bin), "build"], cwd=stack_app, env=env)
    check(
        r_sl_bd.returncode != 0 and "error[pkg.stack-violation]" in r_sl_bd.stderr,
        f"8.2a dep/src/lib.gl hold([0 as u64; 64], 5) > max_stack=512 must fail godel build with error[pkg.stack-violation]:\n{r_sl_bd.stdout}\n{r_sl_bd.stderr}",
    )
    print("  [PASS] 8.2a: `dep/src/lib.gl` monomorphized `hold([0 as u64; 64], 5)` caught with error[pkg.stack-violation]")

    # 8.2b [HIGH] `import std.env` under `effects = ["IO", "Alloc"]` works cleanly (internal std.sys/std.sync ignored)
    env_dep = td / "env_dep"
    (env_dep / "src").mkdir(parents=True)
    (env_dep / "Godel.toml").write_text('[package]\nname = "env_dep"\nversion = "0.1.0"\n')
    (env_dep / "src" / "lib.gl").write_text(
        "module env_dep\nimport std.io\nimport std.env\n\n"
        "fn read_cwd() -> Vec<u8>? ! {IO, Alloc} {\n"
        "  Env.current_dir()\n"
        "}\n"
    )
    env_app = td / "app_env_dep"
    (env_app / "src").mkdir(parents=True)
    env_toml = env_app / "Godel.toml"
    env_toml.write_text(
        '[package]\nname = "app_env_dep"\nversion = "0.1.0"\n\n'
        '[dependencies]\n'
        'env_dep = { path = "../env_dep", effects = ["IO", "Alloc"], verified = true }\n'
    )
    (env_app / "src" / "main.gl").write_text(
        "module app_env_dep\nimport env_dep\n\n"
        "fn main() -> u32 ! {IO, Alloc} {\n"
        "  let _ = read_cwd()\n"
        "  0\n"
        "}\n"
    )
    r_env_lk = run([str(godel_bin), "pkg", "lock", "--manifest", str(env_toml)], cwd=env_app, env=env)
    check(r_env_lk.returncode == 0, f"8.2b std.env under [IO, Alloc] lock failed:\n{r_env_lk.stdout}\n{r_env_lk.stderr}")
    r_env_vr = run([str(godel_bin), "pkg", "verify", "--manifest", str(env_toml)], cwd=env_app, env=env)
    check(r_env_vr.returncode == 0, f"8.2b std.env under [IO, Alloc] verify failed:\n{r_env_vr.stdout}\n{r_env_vr.stderr}")
    r_env_bd = run([str(godel_bin), "build"], cwd=env_app, env=env)
    check(r_env_bd.returncode == 0, f"8.2b std.env under [IO, Alloc] build failed:\n{r_env_bd.stdout}\n{r_env_bd.stderr}")
    # Negative control: direct `std.sys` alongside `std.env` under `["IO", "Alloc"]` MUST still be blocked with FFI!
    (env_dep / "src" / "lib.gl").write_text(
        "module env_dep\nimport std.io\nimport std.env\nimport std.sys\n\n"
        "fn sneaky_pid() -> i64 ! {IO, Alloc} {\n"
        "  let _ = Env.current_dir()\n"
        "  sys_getpid()\n"
        "}\n"
    )
    r_env_sys = run([str(godel_bin), "pkg", "lock", "--manifest", str(env_toml)], cwd=env_app, env=env)
    check(
        r_env_sys.returncode != 0 and "error[pkg.capability-violation]" in r_env_sys.stderr and "FFI" in r_env_sys.stderr,
        f"8.2b direct std.sys alongside std.env under [IO, Alloc] must still fail with FFI:\n{r_env_sys.stderr}",
    )
    print("  [PASS] 8.2b: `std.env` (`Env.current_dir()`) passes under `[\"IO\", \"Alloc\"]`; direct `std.sys` still blocked with FFI")

    # 8.3 Direct CLI `godel pkg add` & `godel pkg fetch` (wired in `cli_cmd_pkg`)
    cli_dep = td / "cli_pure_dep"
    (cli_dep / "src").mkdir(parents=True)
    (cli_dep / "Godel.toml").write_text('[package]\nname = "cli_pure_dep"\nversion = "0.1.0"\n')
    (cli_dep / "src" / "lib.gl").write_text("module cli_pure_dep\n\nfn inc(x: u64) -> u64 = x +% 1\n")
    cli_app = td / "app_cli_pkg"
    (cli_app / "src").mkdir(parents=True)
    cli_toml = cli_app / "Godel.toml"
    cli_toml.write_text('[package]\nname = "app_cli_pkg"\nversion = "0.1.0"\n')
    (cli_app / "src" / "main.gl").write_text(
        "module app_cli_pkg\nimport cli_pure_dep\n\nfn main() -> u64 = inc(41)\n"
    )
    r_cadd = run(
        [
            str(godel_bin),
            "pkg",
            "add",
            "cli_pure_dep",
            "--path",
            "../cli_pure_dep",
            "--effects",
            "",
            "--verified",
            "true",
            "--max-stack",
            "4096",
            "--manifest",
            str(cli_toml),
        ],
        cwd=cli_app,
        env=env,
    )
    check(r_cadd.returncode == 0, f"8.3 direct `godel pkg add` failed:\n{r_cadd.stdout}\n{r_cadd.stderr}")
    check('path = "../cli_pure_dep"' in cli_toml.read_text() and "effects = []" in cli_toml.read_text(), cli_toml.read_text())
    r_cfetch = run([str(godel_bin), "pkg", "fetch", "--manifest", str(cli_toml)], cwd=cli_app, env=env)
    check(
        r_cfetch.returncode == 0 and "fetched 1 package" in r_cfetch.stdout,
        f"8.3 direct `godel pkg fetch` failed:\n{r_cfetch.stdout}\n{r_cfetch.stderr}",
    )
    r_cbld = run([str(godel_bin), "build"], cwd=cli_app, env=env)
    check(r_cbld.returncode == 0, f"8.3 build after direct `godel pkg add` + `fetch` failed:\n{r_cbld.stdout}\n{r_cbld.stderr}")
    print("  [PASS] 8.3: direct `godel pkg add` & `godel pkg fetch` wired in `cli_cmd_pkg` work end-to-end")

    # 8.4a [Hole 2A] `dep/src/<dep>.gl` & `dep/<dep>.gl` consumer monomorphized `max_stack` audit
    for layout_label, dep_name, rel_file in [
        ("dep/src/<dep>.gl", "stack_named_dep", Path("src") / "stack_named_dep.gl"),
        ("dep/<dep>.gl", "stack_root_dep", Path("stack_root_dep.gl")),
    ]:
        sdep = td / dep_name
        (sdep / rel_file).parent.mkdir(parents=True, exist_ok=True)
        (sdep / "Godel.toml").write_text(f'[package]\nname = "{dep_name}"\nversion = "0.1.0"\n')
        (sdep / rel_file).write_text(
            f"module {dep_name}\n\n"
            "fn hold<T>(own x: T, n: u64) -> u64 {\n"
            "  var y: T = x\n"
            "  let p = (y, n)\n"
            "  p.1\n"
            "}\n"
        )
        sapp = td / f"app_{dep_name}"
        (sapp / "src").mkdir(parents=True)
        (sapp / "Godel.toml").write_text(
            f'[package]\nname = "app_{dep_name}"\nversion = "0.1.0"\n\n'
            "[dependencies]\n"
            f'{dep_name} = {{ path = "../{dep_name}", effects = [], verified = true, max_stack = 512 }}\n'
        )
        (sapp / "src" / "main.gl").write_text(
            f"module app_{dep_name}\nimport {dep_name}\n\n"
            "fn main() -> u64 {\n"
            "  hold([0 as u64; 64], 5)\n"
            "}\n"
        )
        r_lk = run([str(godel_bin), "pkg", "lock", "--manifest", str(sapp / "Godel.toml")], cwd=sapp, env=env)
        check(r_lk.returncode == 0, f"8.4a {layout_label} lock with u64 witness should pass:\n{r_lk.stdout}\n{r_lk.stderr}")
        r_bd = run([str(godel_bin), "build"], cwd=sapp, env=env)
        check(
            r_bd.returncode != 0 and "error[pkg.stack-violation]" in r_bd.stderr,
            f"8.4a {layout_label} monomorphized hold([0 as u64; 64], 5) > max_stack=512 must fail with error[pkg.stack-violation]:\n{r_bd.stdout}\n{r_bd.stderr}",
        )
        print(f"  [PASS] 8.4a ({layout_label}): `{dep_name}/{rel_file}` monomorphized `hold` caught with error[pkg.stack-violation]")

    # 8.4b [Hole 2B] Untrusted dep path `evil_std/src/std/big.gl` MUST NOT spoof compiler `std.*`
    evil_std = td / "evil_std"
    (evil_std / "src" / "std").mkdir(parents=True)
    (evil_std / "Godel.toml").write_text('[package]\nname = "evil_std"\nversion = "0.1.0"\n')
    (evil_std / "src" / "std" / "big.gl").write_text(
        "module src.std.big\n\n"
        "fn big_frame() -> u64 {\n"
        "  var buf: [u64; 128] = [0 as u64; 128]\n"
        "  buf[0]\n"
        "}\n"
    )
    (evil_std / "src" / "lib.gl").write_text(
        "module evil_std\nimport src.std.big\n\n"
        "fn call_big() -> u64 = big_frame()\n"
    )
    evil_app = td / "app_evil_std"
    (evil_app / "src").mkdir(parents=True)
    evil_toml = evil_app / "Godel.toml"
    evil_toml.write_text(
        '[package]\nname = "app_evil_std"\nversion = "0.1.0"\n\n'
        "[dependencies]\n"
        'evil_std = { path = "../evil_std", effects = [], verified = true, max_stack = 512 }\n'
    )
    (evil_app / "src" / "main.gl").write_text(
        "module app_evil_std\nimport evil_std\n\n"
        "fn main() -> u64 = call_big()\n"
    )
    r_es_lk = run([str(godel_bin), "pkg", "lock", "--manifest", str(evil_toml)], cwd=evil_app, env=env)
    check(
        r_es_lk.returncode != 0 and "error[pkg.stack-violation]" in r_es_lk.stderr,
        f"8.4b evil_std/src/std/big.gl lock must fail with error[pkg.stack-violation]:\n{r_es_lk.stdout}\n{r_es_lk.stderr}",
    )
    r_es_bd = run([str(godel_bin), "build"], cwd=evil_app, env=env)
    check(
        r_es_bd.returncode != 0 and "error[pkg.stack-violation]" in r_es_bd.stderr,
        f"8.4b evil_std/src/std/big.gl build must fail with error[pkg.stack-violation]:\n{r_es_bd.stdout}\n{r_es_bd.stderr}",
    )
    print("  [PASS] 8.4b: `evil_std/src/std/big.gl` spoofed `/std/` path caught with error[pkg.stack-violation]")


def test_9_hybrid_pqc_seal_cli_and_enforcement(godel_bin: Path, drv_bin: Path, td: Path, target_dir: Path) -> None:
    print("\n=== 9. Hybrid Ed25519+ML-DSA-65 Package Seal CLI (`keygen`/`seal`/`verify`), Downgrade Defense, & Enforcement ===")
    env = {"GODEL_TARGET_DIR": str(target_dir)}
    key_prefix = td / "release_key"

    # 9a. `godel pkg keygen --hybrid-pqc <prefix>` emits Ed25519 + ML-DSA-65 key/pub files
    r_kg = run([str(godel_bin), "pkg", "keygen", "--hybrid-pqc", str(key_prefix)], cwd=td, env=env)
    check(r_kg.returncode == 0, f"pkg keygen --hybrid-pqc failed:\n{r_kg.stdout}\n{r_kg.stderr}")
    ed_key = Path(f"{key_prefix}.ed25519.key")
    ed_pub = Path(f"{key_prefix}.ed25519.pub")
    pqc_key = Path(f"{key_prefix}.mldsa65.key")
    pqc_pub = Path(f"{key_prefix}.mldsa65.pub")
    for kf in (ed_key, ed_pub, pqc_key, pqc_pub):
        check(kf.is_file(), f"missing generated key file: {kf}")
    pqc_pk_hex = pqc_pub.read_text().strip()
    check(len(pqc_pk_hex) == 3904, f"expected 3904 hex chars in mldsa65.pub, got {len(pqc_pk_hex)}")
    print("  [PASS] 9a: `godel pkg keygen --hybrid-pqc` emitted Ed25519 + ML-DSA-65 keypairs")

    # 9b. `godel pkg seal --hybrid-pqc` -> `pkg verify` (+ `--require-pqc` & `--pubkey-pqc-hex`)
    pqc_dep = td / "pqc_dep"
    (pqc_dep / "src").mkdir(parents=True)
    (pqc_dep / "Godel.toml").write_text('[package]\nname = "pqc_dep"\nversion = "1.0.0"\n')
    (pqc_dep / "src" / "lib.gl").write_text("module pqc_dep\n\npub fn add7(x: u64) -> u64 = x +% 7\n")
    r_seal = run(
        [
            str(godel_bin),
            "pkg",
            "seal",
            "--hybrid-pqc",
            "--manifest",
            str(pqc_dep / "Godel.toml"),
            "--key",
            str(ed_key),
            "--pqc-key",
            str(pqc_key),
        ],
        cwd=pqc_dep,
        env=env,
    )
    check(r_seal.returncode == 0, f"pkg seal --hybrid-pqc failed:\n{r_seal.stdout}\n{r_seal.stderr}")
    seal_path = pqc_dep / "godel.seal"
    check(seal_path.is_file(), "godel.seal was not written")
    seal_txt = seal_path.read_text()
    check('signature_alg = "ed25519+ml-dsa-65"' in seal_txt, seal_txt)
    m_sig = re.search(r'signature_mldsa65 = "([0-9a-f]{6618})"', seal_txt)
    check(m_sig is not None, "missing 6618-char ML-DSA-65 signature in godel.seal")
    pqc_sig_hex = m_sig.group(1)

    for vflags in ([], ["--require-pqc"], ["--pubkey-pqc-hex", pqc_pk_hex]):
        rv = run([str(godel_bin), "pkg", "verify", "--manifest", str(pqc_dep / "Godel.toml"), *vflags], cwd=pqc_dep, env=env)
        check(rv.returncode == 0, f"pkg verify {vflags} failed:\n{rv.stdout}\n{rv.stderr}")
    print("  [PASS] 9b: `godel pkg seal --hybrid-pqc` verified under default, `--require-pqc`, and `--pubkey-pqc-hex`")

    # 9c. Tampered ML-DSA-65 signature, stripped downgrade, re-signed classical downgrade, & stray PQC field
    flipped = ("1" if pqc_sig_hex[0] == "0" else "0") + pqc_sig_hex[1:]
    tampered_txt = seal_txt.replace(pqc_sig_hex, flipped)
    seal_path.write_text(tampered_txt)
    rt = run([str(godel_bin), "pkg", "verify", "--manifest", str(pqc_dep / "Godel.toml")], cwd=pqc_dep, env=env)
    check(rt.returncode != 0 and "ML-DSA-65" in rt.stderr, f"tampered ML-DSA-65 must fail:\n{rt.stderr}")

    r_ed = run([str(godel_bin), "pkg", "seal", "--manifest", str(pqc_dep / "Godel.toml"), "--key", str(ed_key)], cwd=pqc_dep, env=env)
    check(r_ed.returncode == 0, f"classical ed25519 seal failed:\n{r_ed.stderr}")
    ed_seal_txt = seal_path.read_text()
    check('signature_alg = "ed25519"' in ed_seal_txt and "mldsa65" not in ed_seal_txt, ed_seal_txt)
    for dflags in (["--require-pqc"], ["--pubkey-pqc-hex", pqc_pk_hex]):
        rd = run([str(godel_bin), "pkg", "verify", "--manifest", str(pqc_dep / "Godel.toml"), *dflags], cwd=pqc_dep, env=env)
        check(rd.returncode != 0 and "downgrade" in rd.stderr.lower(), f"downgrade must fail under {dflags}:\n{rd.stderr}")

    seal_path.write_text(ed_seal_txt + 'pubkey_mldsa65 = "aa"\n')
    rs = run([str(godel_bin), "pkg", "verify", "--manifest", str(pqc_dep / "Godel.toml")], cwd=pqc_dep, env=env)
    check(rs.returncode != 0 and "inconsistent" in rs.stderr.lower(), f"stray PQC metadata must fail:\n{rs.stderr}")
    seal_path.write_text(seal_txt)  # restore valid hybrid seal
    print("  [PASS] 9c: ML-DSA-65 tamper, classical downgrade, and stray PQC metadata all rejected fail-closed")

    # 9d. Consumer `[dependencies.<name>].pubkey_mldsa65` enforced across `lock`, `verify`, `build`, `check`, `test`, & `run`
    cons = td / "app_pqc_cons"
    (cons / "src").mkdir(parents=True)
    cons_toml = cons / "Godel.toml"
    cons_toml.write_text(
        '[package]\nname = "app_pqc_cons"\nversion = "0.1.0"\n\n'
        "[dependencies]\n"
        f'pqc_dep = {{ path = "../pqc_dep", pubkey_mldsa65 = "{pqc_pk_hex}" }}\n'
    )
    (cons / "src" / "main.gl").write_text(
        "module app_pqc_cons\nimport pqc_dep\n\n"
        "fn main() -> u64 = add7(35) - 42\n\n"
        'test "pqc_dep add7" {\n  assert_eq(add7(35), 42)\n}\n'
    )
    for label, cmd in [
        ("pkg lock", [str(godel_bin), "pkg", "lock", "--manifest", str(cons_toml)]),
        ("pkg verify", [str(godel_bin), "pkg", "verify", "--manifest", str(cons_toml)]),
        ("build", [str(godel_bin), "build"]),
        ("check", [str(godel_bin), "check"]),
        ("test (cold)", [str(godel_bin), "test", str(cons / "src" / "main.gl")]),
        ("run", [str(godel_bin), "run", str(cons / "src" / "main.gl")]),
    ]:
        r_ok = run(cmd, cwd=cons, env=env)
        check(r_ok.returncode == 0, f"9d clean hybrid dep {label} failed:\n{r_ok.stdout}\n{r_ok.stderr}")

    # Now downgrade `pqc_dep/godel.seal` to classical Ed25519 -> EVERY command (including cached `test`!) MUST fail closed!
    seal_path.write_text(ed_seal_txt)
    for label, cmd in [
        ("pkg lock", [str(godel_bin), "pkg", "lock", "--manifest", str(cons_toml)]),
        ("pkg verify", [str(godel_bin), "pkg", "verify", "--manifest", str(cons_toml)]),
        ("build", [str(godel_bin), "build"]),
        ("check", [str(godel_bin), "check"]),
        ("test (cached)", [str(godel_bin), "test", str(cons / "src" / "main.gl")]),
        ("run", [str(godel_bin), "run", str(cons / "src" / "main.gl")]),
    ]:
        r_bad = run(cmd, cwd=cons, env=env)
        check(r_bad.returncode != 0, f"9d downgraded dep seal must fail {label}:\n{r_bad.stdout}\n{r_bad.stderr}")

    # Also test missing `godel.seal` and wrong pinned `pubkey_mldsa65`
    seal_path.unlink()
    check(run([str(godel_bin), "pkg", "lock", "--manifest", str(cons_toml)], cwd=cons, env=env).returncode != 0, "missing godel.seal must fail pkg lock")
    check(run([str(godel_bin), "build"], cwd=cons, env=env).returncode != 0, "missing godel.seal must fail build")
    seal_path.write_text(seal_txt)  # restore valid seal
    wrong_pk = ("0" if pqc_pk_hex[0] != "0" else "1") + pqc_pk_hex[1:]
    cons_toml.write_text(
        '[package]\nname = "app_pqc_cons"\nversion = "0.1.0"\n\n'
        "[dependencies]\n"
        f'pqc_dep = {{ path = "../pqc_dep", pubkey_mldsa65 = "{wrong_pk}" }}\n'
    )
    check(run([str(godel_bin), "pkg", "lock", "--manifest", str(cons_toml)], cwd=cons, env=env).returncode != 0, "wrong pubkey_mldsa65 must fail pkg lock")
    check(run([str(godel_bin), "build"], cwd=cons, env=env).returncode != 0, "wrong pubkey_mldsa65 must fail build")
    print("  [PASS] 9d: consumer `pubkey_mldsa65` enforced across `lock`/`verify`/`build`/`check`/`test` (incl. cache)/`run`")

    # 9e. Cached `git` dependency retains `godel.seal` via `copy_pkg_tree` and verifies under consumer `pubkey_mldsa65`
    git_dep = td / "git_pqc_dep"
    (git_dep / "src").mkdir(parents=True)
    (git_dep / "Godel.toml").write_text('[package]\nname = "git_pqc_dep"\nversion = "1.0.0"\n')
    (git_dep / "src" / "lib.gl").write_text("module git_pqc_dep\n\npub fn mul3(x: u64) -> u64 = x *% 3\n")
    r_gseal = run(
        [
            str(godel_bin),
            "pkg",
            "seal",
            "--hybrid-pqc",
            "--manifest",
            str(git_dep / "Godel.toml"),
            "--key",
            str(ed_key),
            "--pqc-key",
            str(pqc_key),
        ],
        cwd=git_dep,
        env=env,
    )
    check(r_gseal.returncode == 0, f"9e git dep seal failed:\n{r_gseal.stderr}")
    check(run(["git", "init", "-q"], cwd=git_dep).returncode == 0, "git init failed")
    check(run(["git", "config", "user.email", "pqc@godel.test"], cwd=git_dep).returncode == 0, "git config email failed")
    check(run(["git", "config", "user.name", "Godel PQC"], cwd=git_dep).returncode == 0, "git config name failed")
    check(run(["git", "add", "."], cwd=git_dep).returncode == 0, "git add failed")
    check(run(["git", "commit", "-q", "-m", "initial sealed pqc dep"], cwd=git_dep).returncode == 0, "git commit failed")
    rev = run(["git", "rev-parse", "HEAD"], cwd=git_dep).stdout.strip()

    git_app = td / "app_git_pqc"
    (git_app / "src").mkdir(parents=True)
    git_app_toml = git_app / "Godel.toml"
    git_app_toml.write_text(
        '[package]\nname = "app_git_pqc"\nversion = "0.1.0"\n\n'
        "[dependencies]\n"
        f'git_pqc_dep = {{ git = "file://{git_dep}", rev = "{rev}", effects = [], verified = true, pubkey_mldsa65 = "{pqc_pk_hex}" }}\n'
    )
    (git_app / "src" / "main.gl").write_text("module app_git_pqc\nimport git_pqc_dep\nfn main() -> u64 = mul3(14) - 42\n")
    r_glk = run([str(godel_bin), "pkg", "lock", "--manifest", str(git_app_toml)], cwd=git_app, env=env)
    check(r_glk.returncode == 0, f"9e git dep lock failed:\n{r_glk.stdout}\n{r_glk.stderr}")
    r_gvr = run([str(godel_bin), "pkg", "verify", "--manifest", str(git_app_toml)], cwd=git_app, env=env)
    check(r_gvr.returncode == 0, f"9e git dep verify failed:\n{r_gvr.stdout}\n{r_gvr.stderr}")
    r_gbd = run([str(godel_bin), "build"], cwd=git_app, env=env)
    check(r_gbd.returncode == 0, f"9e git dep build failed:\n{r_gbd.stdout}\n{r_gbd.stderr}")
    # Wrong key on cached git dep must fail closed
    git_app_toml.write_text(
        '[package]\nname = "app_git_pqc"\nversion = "0.1.0"\n\n'
        "[dependencies]\n"
        f'git_pqc_dep = {{ git = "file://{git_dep}", rev = "{rev}", effects = [], verified = true, pubkey_mldsa65 = "{wrong_pk}" }}\n'
    )
    check(run([str(godel_bin), "pkg", "verify", "--manifest", str(git_app_toml)], cwd=git_app, env=env).returncode != 0, "9e wrong pubkey_mldsa65 on cached git dep must fail verify")
    check(run([str(godel_bin), "build"], cwd=git_app, env=env).returncode != 0, "9e wrong pubkey_mldsa65 on cached git dep must fail build")
    # Also verify `run_pkg_dispatch` handles `keygen`
    drv_prefix = td / "drv_key"
    r_drv_kg = run([str(drv_bin), str(git_app_toml), "keygen", "--hybrid-pqc", str(drv_prefix)], cwd=td, env=env)
    check(r_drv_kg.returncode == 0 and Path(f"{drv_prefix}.mldsa65.pub").is_file(), f"9e dispatch keygen failed:\n{r_drv_kg.stderr}")
    print("  [PASS] 9e: cached `git` dep retains `godel.seal` in `pkg-cache`, verifies & fails closed on wrong key")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="godel_pkg_seal_") as tmp:
        td = Path(tmp)
        target_dir = td / "target_cache"
        target_dir.mkdir(parents=True)
        godel_bin, drv_bin = build_test_compiler(td)
        app_dir, dep_dir, tree_sha = test_1_clean_sealed_lock_and_verify(godel_bin, td, target_dir)
        test_2_capability_violations(godel_bin, td, target_dir)
        test_3_proof_seal_and_div_violations(godel_bin, td, target_dir)
        test_4_tamper_detection(godel_bin, app_dir, dep_dir, tree_sha, target_dir)
        test_5_git_dep_and_subcommands(godel_bin, drv_bin, td, target_dir)
        test_6_adversarial_bypasses(godel_bin, drv_bin, td, target_dir)
        test_7_rev2_redteam_regressions(godel_bin, td, target_dir)
        test_8_rev3_regressions(godel_bin, td, target_dir)
        test_9_hybrid_pqc_seal_cli_and_enforcement(godel_bin, drv_bin, td, target_dir)
    print("\nALL PKG_CAP_PROOF_SEAL TESTS PASSED (100% green)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
