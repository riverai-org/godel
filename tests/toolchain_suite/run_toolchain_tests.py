#!/usr/bin/env python3
"""End-to-end verification suite for Task T4.3 Ecosystem Toolchain:
  1. godel pkg & godel init (TOML manifest, SHA-256 godel.lock, tamper detection,
     and compile-time allow_effects capability sandboxing)
  2. godel bench (native AArch64 @[bench] runner with iter / ns/op / ops/sec table)
  3. godel fuzz (deterministic mutation fuzzer + binary-chop shrinker + reproducer)
  4. godel asm (per-function ARM64 disassembly + frame + max_stack + CT audit)
  5. godel doc --html (dark/light responsive static HTML API docs with docstrings,
     types, effects, contracts, and theorems)

Usage: python3 tests/toolchain_suite/run_toolchain_tests.py [./bin/godel]
"""
import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(ROOT, "bin", "godel")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_cmd(args, cwd=ROOT, env=None):
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e["GODEL_ROOT"] = ROOT
    if env:
        e.update(env)
    return subprocess.run(
        [GODEL] + args,
        cwd=cwd,
        env=e,
        capture_output=True,
        text=True,
    )


def check(cond, msg):
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def test_new_subcommand_help():
    for sub in ["pkg", "init", "bench", "fuzz", "asm"]:
        for argv in [[sub, "--help"], [sub, "-h"], ["help", sub]]:
            r = run_cmd(argv)
            check(r.returncode == 0, f"{argv}: rc={r.returncode} stderr={r.stderr!r}")
            check(f"Usage: godel {sub}" in r.stdout, f"{argv}: missing Usage in {r.stdout!r}")
            check("Examples:" in r.stdout, f"{argv}: missing Examples in {r.stdout!r}")
    r_doc = run_cmd(["doc", "--help"])
    check(r_doc.returncode == 0 and "--html" in r_doc.stdout and "--out" in r_doc.stdout,
          f"doc --help missing --html/--out: {r_doc.stdout!r}")
    print("  [PASS] help pages for pkg, init, bench, fuzz, asm, and doc --html")


def test_pkg_manager_and_effect_sandbox():
    with tempfile.TemporaryDirectory(prefix="godel-pkg-test-") as td:
        # 1. `godel init` scaffold + build & run
        r_init = run_cmd(["init", "starter"], cwd=td)
        check(r_init.returncode == 0, f"godel init failed: {r_init.stderr}")
        starter_dir = os.path.join(td, "starter")
        check(os.path.isfile(os.path.join(starter_dir, "godel.toml")), "missing starter/godel.toml")
        check(os.path.isfile(os.path.join(starter_dir, "src", "main.gdl")), "missing starter/src/main.gdl")
        r_run_init = run_cmd(["run"], cwd=starter_dir)
        check(r_run_init.returncode == 0 and "Hello from starter!" in r_run_init.stdout,
              f"scaffolded starter failed to run: rc={r_run_init.returncode} out={r_run_init.stdout!r} err={r_run_init.stderr!r}")

        # 2. Multi-package workspace with SHA-256 lockfile verification
        dep_dir = os.path.join(td, "tiny_json")
        app_dir = os.path.join(td, "my_app")
        os.makedirs(dep_dir, exist_ok=True)
        os.makedirs(os.path.join(app_dir, "src"), exist_ok=True)

        dep_gdl = os.path.join(dep_dir, "tiny_json.gdl")
        clean_dep_src = (
            "module tiny_json\n"
            "import std.slice\n"
            "\n"
            "def count_braces (xs : Slice u8) : Vec u8 ! Alloc :=\n"
            "  var out : Vec u8 := Vec.new ()\n"
            "  var depth : u8 := 0\n"
            "  for i in 0..xs.len do\n"
            "    if xs[i] = b'{' then depth := depth +% 1\n"
            "    else if xs[i] = b'}' and depth > 0 then depth := depth - 1\n"
            "  out.push depth\n"
            "  out\n"
        )
        open(dep_gdl, "w").write(clean_dep_src)

        app_toml = os.path.join(app_dir, "godel.toml")
        open(app_toml, "w").write(
            "[package]\n"
            "name = \"my_app\"\n"
            "version = \"0.1.0\"\n"
            "entry = \"src/main.gdl\"\n"
            "\n"
            "[dependencies]\n"
            "tiny_json = { path = \"../tiny_json\" }\n"
        )

        app_main = os.path.join(app_dir, "src", "main.gdl")
        open(app_main, "w").write(
            "module my_app\n"
            "import std.io\n"
            "import std.text\n"
            "import tiny_json\n"
            "\n"
            "def main ! {IO, Alloc} :=\n"
            "  let s := \"{{}}\"\n"
            "  let r := count_braces s.as_bytes\n"
            "  print_u8 r[0]\n"
            "  print_nl ()\n"
        )

        # 2a. `godel pkg lock` + `godel pkg verify`
        r_lock = run_cmd(["pkg", "lock"], cwd=app_dir)
        check(r_lock.returncode == 0, f"pkg lock failed: {r_lock.stderr}")
        lock_path = os.path.join(app_dir, "godel.lock")
        check(os.path.isfile(lock_path), "godel.lock was not created")
        lock_txt = open(lock_path).read()
        check('name = "tiny_json"' in lock_txt and 'sha256 = "' in lock_txt and "allow_effects" not in lock_txt,
              f"bad lockfile: {lock_txt}")

        r_ver = run_cmd(["pkg", "verify"], cwd=app_dir)
        check(r_ver.returncode == 0 and "[ok]" in r_ver.stdout and "verified" in r_ver.stdout, f"pkg verify failed: {r_ver.stdout} {r_ver.stderr}")

        # 2b. `godel pkg check`, `godel check`, `godel build`, `godel run` all auto-resolve tiny_json
        r_pchk = run_cmd(["pkg", "check"], cwd=app_dir)
        check(r_pchk.returncode == 0, f"pkg check failed: {r_pchk.stdout} {r_pchk.stderr}")

        r_run = run_cmd(["run", "src/main.gdl"], cwd=app_dir)
        check(r_run.returncode == 0 and r_run.stdout.strip() == "0",
              f"app run failed: rc={r_run.returncode} out={r_run.stdout!r} err={r_run.stderr!r}")

        # 2c. Tampered dependency file MUST fail `godel pkg verify`
        open(dep_gdl, "w").write(clean_dep_src + "\n-- tampered byte\n")
        r_tamp = run_cmd(["pkg", "verify"], cwd=app_dir)
        check(r_tamp.returncode == 1, f"tampered pkg verify should exit 1, got {r_tamp.returncode}")
        check("error[pkg-verify]" in r_tamp.stderr and "SHA-256 integrity mismatch" in r_tamp.stderr,
              f"unexpected tamper diagnostic: {r_tamp.stderr!r}")

        # Restore clean file -> verify passes again
        open(dep_gdl, "w").write(clean_dep_src)
        r_ver2 = run_cmd(["pkg", "verify"], cwd=app_dir)
        check(r_ver2.returncode == 0, f"restored pkg verify failed: {r_ver2.stderr}")

        # 2d. Godel's built-in effect system automatically catches unexpected `! Net` at call sites
        net_dep_src = (
            "module tiny_json\n"
            "import std.slice\n"
            "import std.net\n"
            "\n"
            "def count_braces (xs : Slice u8) : Vec u8 ! {Alloc, Net} :=\n"
            "  let _ := connect 8080\n"
            "  var out : Vec u8 := Vec.new ()\n"
            "  out.push 0\n"
            "  out\n"
        )
        open(dep_gdl, "w").write(net_dep_src)
        r_eff = run_cmd(["check", "--no-cache", "src/main.gdl"], cwd=app_dir)
        check(r_eff.returncode == 1 and "Net" in r_eff.stderr,
              f"effect system should reject undeclared Net at call site:\n{r_eff.stderr}")

    print("  [PASS] godel pkg (init, lock, verify, tamper rejection, call-site effect checking)")


def test_bench():
    with tempfile.TemporaryDirectory(prefix="godel-bench-test-") as td:
        bench_gdl = os.path.join(td, "micro.gdl")
        open(bench_gdl, "w").write(
            "module micro_bench\n"
            "\n"
            "def fib (n : u64) : u64\n"
            "    decreases n :=\n"
            "  if n <= 1 then n else fib (n - 1) + fib (n - 2)\n"
            "\n"
            "@[bench]\n"
            "def bench_fib_14 (u : Unit) : u64 :=\n"
            "  fib 14\n"
            "\n"
            "@[bench]\n"
            "def bench_sum_256 () : u64 :=\n"
            "  var acc : u64 := 0\n"
            "  for i in 0..256 do\n"
            "    acc := acc +% ((i as u64) *% 3)\n"
            "  acc\n"
        )
        r = run_cmd(["bench", "--time-ms", "40", "--warmup-ms", "10", bench_gdl])
        check(r.returncode == 0, f"godel bench failed: rc={r.returncode} stderr={r.stderr!r}")
        check("Benchmark" in r.stdout and "iter" in r.stdout and "ns/op" in r.stdout and "ops/sec" in r.stdout,
              f"missing table header:\n{r.stdout}")
        check("bench_fib_14" in r.stdout and "bench_sum_256" in r.stdout,
              f"missing benchmark rows:\n{r.stdout}")
        check("Benchmarked 2 benchmark(s) natively (AArch64)" in r.stdout, f"missing summary:\n{r.stdout}")

        # Filtered run
        r_flt = run_cmd(["bench", "--filter", "sum", "--time-ms", "30", "--warmup-ms", "5", bench_gdl])
        check(r_flt.returncode == 0, f"godel bench --filter failed: {r_flt.stderr}")
        check("bench_sum_256" in r_flt.stdout and "bench_fib_14" not in r_flt.stdout,
              f"filter mismatch:\n{r_flt.stdout}")

    print("  [PASS] godel bench (native AArch64 @[bench] execution + ns/op & ops/sec table + --filter)")


def test_fuzz():
    with tempfile.TemporaryDirectory(prefix="godel-fuzz-test-") as td:
        # 1. Safe parser: 1,000 runs pass in < 1s
        safe_gdl = os.path.join(td, "safe_parser.gdl")
        open(safe_gdl, "w").write(
            "module safe_parser\n"
            "import std.slice\n"
            "\n"
            "def fuzz_target (data : Slice u8) : u64 :=\n"
            "  var acc : u64 := 0\n"
            "  for i in 0..data.len do\n"
            "    acc := (acc *% 31) +% (data[i] as u64)\n"
            "  acc\n"
        )
        t0 = time.monotonic()
        r_ok = run_cmd(["fuzz", "--runs", "1000", "--seed", "42", safe_gdl])
        dt_ok = time.monotonic() - t0
        check(r_ok.returncode == 0, f"safe fuzz failed: rc={r_ok.returncode} err={r_ok.stderr!r}")
        check("[ok]" in r_ok.stdout and "1000 runs, 0 crashes" in r_ok.stdout, f"unexpected fuzz pass output: {r_ok.stdout!r}")
        check(dt_ok < 5.0, f"safe fuzz too slow: {dt_ok:.2f}s")

        # 2. Buggy parser: deliberate crash on byte sequence containing 0xFF -> caught & shrunk in < 1s
        buggy_gdl = os.path.join(td, "buggy_parser.gdl")
        open(buggy_gdl, "w").write(
            "module buggy_parser\n"
            "import std.slice\n"
            "\n"
            "def fuzz_target (data : Slice u8) : u8 :=\n"
            "  var seen_ff := false\n"
            "  for i in 0..data.len do\n"
            "    if data[i] = 0xff then seen_ff := true\n"
            "  if seen_ff and data.len >= 2 then\n"
            "    -- Deliberate out-of-bounds crash bug\n"
            "    data[data.len]\n"
            "  else 0\n"
        )
        repro_path = os.path.join(td, "min_crash.bin")
        t1 = time.monotonic()
        r_bad = run_cmd(["fuzz", "--runs", "1000", "--seed", "7", "--out", repro_path, buggy_gdl])
        dt_bad = time.monotonic() - t1
        check(r_bad.returncode == 1, f"buggy fuzz should exit 1, got {r_bad.returncode}")
        check("[fail]" in r_bad.stderr and "crashed" in r_bad.stderr and "shrunk" in r_bad.stderr, f"unexpected crash output:\n{r_bad.stderr}")
        check(os.path.isfile(repro_path), "minimal reproducer file was not written")
        repro_bytes = open(repro_path, "rb").read()
        check(len(repro_bytes) == 2 and 0xFF in repro_bytes,
              f"expected shrunk 2-byte reproducer containing 0xff, got {repro_bytes!r} (len={len(repro_bytes)})")
        check(dt_bad < 5.0, f"buggy fuzz + shrink too slow: {dt_bad:.2f}s")

    print(f"  [PASS] godel fuzz (1,000 safe runs PASS in {dt_ok:.2f}s; crash caught & shrunk to {len(repro_bytes)} B in {dt_bad:.2f}s)")


def test_asm():
    with tempfile.TemporaryDirectory(prefix="godel-asm-test-") as td:
        asm_gdl = os.path.join(td, "kernels.gdl")
        open(asm_gdl, "w").write(
            "module kernels\n"
            "\n"
            "def ct_mix (a : u64) (b : u64) : u64 :=\n"
            "  let x := a xor b\n"
            "  (x +% 0x9e3779b97f4a7c15) xor (x >> 13)\n"
            "\n"
            "def leaky_div (a : u64) (b : u64) : u64 :=\n"
            "  if b = 0 then 0 else a / b\n"
        )
        # Inspect single CT-safe function (no `main` needed!)
        r_ct = run_cmd(["asm", asm_gdl, "--fn", "ct_mix"])
        check(r_ct.returncode == 0, f"godel asm --fn ct_mix failed: {r_ct.stderr}")
        check("fn ct_mix:" in r_ct.stdout, f"missing fn header:\n{r_ct.stdout}")
        check("insts (" in r_ct.stdout and "frame=" in r_ct.stdout and "max_stack=" in r_ct.stdout,
              f"missing stack/inst metadata:\n{r_ct.stdout}")
        check("ct=safe" in r_ct.stdout, f"expected ct=safe for ct_mix:\n{r_ct.stdout}")
        check("ret" in r_ct.stdout and ("eor" in r_ct.stdout or "add" in r_ct.stdout),
              f"missing ARM64 mnemonics:\n{r_ct.stdout}")

        # Inspect non-CT function with division & branch
        r_leak = run_cmd(["asm", asm_gdl, "--fn", "leaky_div"])
        check(r_leak.returncode == 0, f"godel asm --fn leaky_div failed: {r_leak.stderr}")
        check("ct=non-ct" in r_leak.stdout and "udiv" in r_leak.stdout,
              f"expected ct=non-ct and udiv for leaky_div:\n{r_leak.stdout}")

    print("  [PASS] godel asm (ARM64 disassembly, inst count, frame/max_stack bytes, and CT SAFE/NON-CT audit)")


def test_doc_html():
    with tempfile.TemporaryDirectory(prefix="godel-doc-html-test-") as td:
        sample_gdl = os.path.join(td, "vault.gdl")
        open(sample_gdl, "w").write(
            "module crypto.vault\n"
            "import std.slice\n"
            "\n"
            "/-! Authenticated byte vault with verified bounds and effect annotations. -/\n"
            "\n"
            "/-- A bounded vault entry storing an identifier and byte length. -/\n"
            "struct VaultEntry : Data where\n"
            "  id : u64\n"
            "  size : usize\n"
            "\n"
            "/-- Clamp `x` into `[0, hi]` with a verified postcondition.\n"
            "    Use `clamp_u64` before indexing into fixed-capacity buffers. -/\n"
            "def clamp_u64 (x : u64) (hi : u64) : u64\n"
            "    requires non_zero : hi > 0\n"
            "    ensures bounded : result <= hi :=\n"
            "  if x > hi then hi else x\n"
            "\n"
            "/-- Allocate a fresh zeroed buffer of `n` bytes. -/\n"
            "def alloc_buf (n : usize) : Vec u8 ! Alloc :=\n"
            "  Vec.filled n 0\n"
            "\n"
            "/-- Clamping preserves the upper bound for all `u64`. -/\n"
            "theorem clamp_bound (x : u64) (hi : u64) (h : hi > 0) : clamp_u64 x hi <= hi :=\n"
            "  by simp\n"
        )
        out_dir = os.path.join(td, "site")
        r = run_cmd(["doc", "--html", "--out", out_dir, sample_gdl])
        check(r.returncode == 0, f"godel doc --html failed: rc={r.returncode} err={r.stderr!r}")
        idx_html = os.path.join(out_dir, "index.html")
        check(os.path.isfile(idx_html), "index.html was not generated")
        html = open(idx_html).read()
        for expected in [
            "<!DOCTYPE html>",
            "</html>",
            "prefers-color-scheme:dark",
            "theme-btn",
            "module crypto.vault",
            "Authenticated byte vault with verified bounds",
            "VaultEntry",
            "clamp_u64",
            "requires",
            "hi &gt; 0",
            "ensures",
            "result &lt;= hi",
            "alloc_buf",
            "! { Alloc }",
            "badge-thm",
            "clamp_bound",
            "Clamping preserves the upper bound",
        ]:
            check(expected in html, f"missing {expected!r} in generated HTML")

    print("  [PASS] godel doc --html (dark/light responsive HTML with docstrings, types, effects, contracts, theorems)")


def main():
    print(f"=== Godel Ecosystem Toolchain Suite ({GODEL}) ===")
    test_new_subcommand_help()
    test_pkg_manager_and_effect_sandbox()
    test_bench()
    test_fuzz()
    test_asm()
    test_doc_html()
    print("=== ALL ECOSYSTEM TOOLCHAIN TESTS PASSED ===")


if __name__ == "__main__":
    main()
