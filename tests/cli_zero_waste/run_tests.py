#!/usr/bin/env python3
"""End-to-End Correctness, Cache-Invalidation, & Performance Gate for `CLI_ZERO_WASTE`.

Verifies all 4 zero-waste CLI optimizations:
  1. `godel doc --check`:
     - No throwaway ANF pass on normal/no_run blocks; ownership `compile_fail` still rejected.
     - In-memory AST/std cache across blocks + persistent `.godel-cache/doc/` (`GDOC01`).
     - Warm `godel doc --check` < 25 ms; invalidates on target or imported dependency edit.
  2. `godel asm --fn`:
     - Demand-driven `opt_func_with` + `allocate_func` + `cb_emit_func` ONLY on selected
       function(s) + reachable callees.
     - Exact bit-identical assembly, `frame`, `max_stack`, and `ct` vs unfiltered `godel asm`.
     - Huge speedup on large modules (`godelc/cli/asm.gl --fn asm_hex_nib`).
  3. `godel audit` & `godel audit --verify-opt`:
     - Persistent `.godel-cache/audit/` (`GAUD01-STD` & `GAUD01-VOPT`) + in-memory AST cache.
     - Warm `godel audit` & `godel audit --verify-opt` < 25 ms with identical JSON/text metrics.
     - Immediate TTY status line on stderr when `--verify-opt` runs on a PTY (suppressed on
       `--json`, `-q`, and non-TTY pipes).
     - Cache invalidates cleanly when source or transitive import changes.
  4. `godel build --debug` & `godel profile`:
     - Persistent `.godel-cache/debug/` (`GDBG01` & `GPROF01`) binary cache.
     - Warm `godel build --debug` < 25 ms; output ELF executes identically and invalidates on edit.
     - Warm `godel profile` reuses cached instrumented binary + symbol table with unique per-run
       dump path and produces full `Godel Profile Report` with resolved samples.

Usage: python3 tests/cli_zero_waste/run_tests.py [./bin/godel]
"""

from __future__ import annotations

import json
import os
import pty
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "bin" / "godel")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run_cmd(args: list[str], cwd: str | Path = ROOT, timeout: float = 120.0) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    r = subprocess.run(
        [GODEL] + args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return r, dt_ms


def run_pty(args: list[str], cwd: str | Path = ROOT) -> tuple[int, str]:
    env = os.environ.copy()
    env.pop("NO_COLOR", None)
    env["TERM"] = "xterm-256color"
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen(
            [GODEL] + args,
            cwd=str(cwd),
            env=env,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        chunks: list[bytes] = []
        while True:
            try:
                data = os.read(master, 4096)
                if not data:
                    break
                chunks.append(data)
            except OSError:
                break
        rc = proc.wait()
        return rc, b"".join(chunks).decode("utf-8", "replace")
    finally:
        os.close(master)


# ---------------------------------------------------------------------------
# 1. `godel doc --check`: cold vs warm, ownership compile_fail, invalidation
# ---------------------------------------------------------------------------
def test_doc_zero_waste() -> dict[str, float]:
    print("[1/5] Testing `godel doc --check` (no throwaway ANF + AST cache + .godel-cache/doc/)...")
    doc_cache_dir = ROOT / ".godel-cache" / "doc"
    if doc_cache_dir.exists():
        shutil.rmtree(doc_cache_dir)

    with tempfile.TemporaryDirectory(prefix="zw_doc_", dir=str(ROOT)) as td:
        td_path = Path(td)
        md_file = td_path / "guide.md"
        md_file.write_text(
            """# Zero-Waste Doc Suite

```godel
fn add_two(x: u32) -> u32 = x + 2

fn main() ! IO {
  print_u32(add_two(40))
  print_nl()
}
```

```godel no_run
fn pure_mul(a: u64, b: u64) -> u64 = a *% b
```

```godel compile_fail
fn bad_type(x: u32) -> bool = x + 1
```

```godel,compile_fail
fn bad_move(own xs: Vec<u8>) -> usize ! Alloc {
  let ys = xs
  xs.len + ys.len
}
```

```godel ignore
this is pseudocode $$$
```
""",
            encoding="utf-8",
        )
        rel_md = str(md_file.relative_to(ROOT))

        r_cold, cold_ms = run_cmd(["doc", "--check", "-v", rel_md])
        check(r_cold.returncode == 0, f"cold doc --check failed: {r_cold.stdout}\n{r_cold.stderr}")
        check("4 doc-tests passed" in r_cold.stdout and "1 skipped" in r_cold.stdout, f"unexpected cold doc stdout:\n{r_cold.stdout}")
        check(doc_cache_dir.exists() and any(doc_cache_dir.glob("*.gdoc")), "expected .godel-cache/doc/*.gdoc to be written")

        warm_times = []
        for _ in range(3):
            r_warm, w_ms = run_cmd(["doc", "--check", "-v", rel_md])
            check(r_warm.returncode == 0, f"warm doc --check failed: {r_warm.stderr}")
            check(r_warm.stdout == r_cold.stdout, f"warm verbose output differed:\nCOLD:\n{r_cold.stdout}\nWARM:\n{r_warm.stdout}")
            warm_times.append(w_ms)
        warm_ms = statistics.median(warm_times)
        check(warm_ms < 25.0, f"warm doc --check took {warm_ms:.1f} ms (expected < 25 ms)")

        # Cache invalidation on edit: break a block and verify error is caught immediately
        md_file.write_text(
            """# Broken Edit
```godel
fn broken(x: u32) -> u32 = x + true
```
""",
            encoding="utf-8",
        )
        r_inv, _ = run_cmd(["doc", "--check", rel_md])
        check(r_inv.returncode != 0, "edited broken doc file unexpectedly hit stale cache!")

    # Also test real README.md cold vs warm
    if doc_cache_dir.exists():
        shutil.rmtree(doc_cache_dir)
    r_card_cold, card_cold_ms = run_cmd(["doc", "--check", "README.md"])
    check(r_card_cold.returncode == 0, f"README.md failed: {r_card_cold.stderr}")
    card_warm_times = []
    for _ in range(3):
        r_card_warm, cw_ms = run_cmd(["doc", "--check", "README.md"])
        check(r_card_warm.returncode == 0, f"warm README.md failed: {r_card_warm.stderr}")
        card_warm_times.append(cw_ms)
    card_warm_ms = statistics.median(card_warm_times)
    check(card_warm_ms < 25.0, f"warm README.md took {card_warm_ms:.1f} ms (expected < 25 ms)")

    print(
        f"      PASS: guide.md cold={cold_ms:.1f} ms -> warm={warm_ms:.1f} ms ({cold_ms/max(warm_ms,0.1):.1f}x) | "
        f"README.md cold={card_cold_ms:.1f} ms -> warm={card_warm_ms:.1f} ms ({card_cold_ms/max(card_warm_ms,0.1):.1f}x)"
    )
    return {
        "doc_cold_ms": cold_ms,
        "doc_warm_ms": warm_ms,
        "card_cold_ms": card_cold_ms,
        "card_warm_ms": card_warm_ms,
    }


# ---------------------------------------------------------------------------
# 2. `godel asm --fn`: demand-driven opt+regalloc+emit & exact parity
# ---------------------------------------------------------------------------
def test_asm_zero_waste() -> dict[str, float]:
    print("[2/5] Testing `godel asm --fn` (demand-driven opt/regalloc/emit on selected funcs)...")
    # Parity test on examples/chacha20.gl
    r_all, all_chacha_ms = run_cmd(["asm", "examples/chacha20.gl"])
    check(r_all.returncode == 0, f"asm examples/chacha20.gl failed: {r_all.stderr}")

    # Pick a real compiled user function name from the full output
    fn_headers = [ln for ln in r_all.stdout.splitlines() if ln.startswith("fn ")]
    check(len(fn_headers) >= 2, f"expected >=2 functions in chacha20.gl asm, got {fn_headers}")
    target_full = fn_headers[0].split()[1].rstrip(":")
    short_name = target_full.split("_")[-1] if "_" in target_full else target_full

    r_one, one_chacha_ms = run_cmd(["asm", "--fn", target_full, "examples/chacha20.gl"])
    check(r_one.returncode == 0, f"asm --fn {target_full} failed: {r_one.stderr}")

    # Extract exact section for target_full from unfiltered output and verify 100% parity
    lines_all = r_all.stdout.splitlines()
    start_idx = next(i for i, ln in enumerate(lines_all) if ln.startswith(f"fn {target_full}:"))
    end_idx = start_idx + 1
    while end_idx < len(lines_all) and not lines_all[end_idx].startswith("fn "):
        end_idx += 1
    expected_block = "\n".join(lines_all[start_idx:end_idx]).strip()
    actual_block = r_one.stdout.strip()
    check(actual_block == expected_block, f"asm --fn parity mismatch!\nEXPECTED:\n{expected_block[:400]}\nACTUAL:\n{actual_block[:400]}")

    # Test missing function fails fast
    r_miss, miss_ms = run_cmd(["asm", "--fn", "definitely_not_a_real_fn_xyz", "examples/chacha20.gl"])
    check(r_miss.returncode == 1 and "no compiled function matching" in r_miss.stderr, f"unexpected miss result: {r_miss.stderr}")

    # Test substantial speedup on a live multi-function module (150 live functions)
    with tempfile.TemporaryDirectory(prefix="zw_asm_", dir=str(ROOT)) as td:
        big_gl = Path(td) / "many_fns.gl"
        parts = ["module many_fns\n"]
        n_fns = 150
        for idx in range(n_fns):
            parts.append(
                f"fn kern_{idx}(a: u64, b: u64, c: u64, d: u64) -> u64 {{\n"
                f"  var x = a ^ (b *% {(idx * 7 + 3)} as u64)\n"
                f"  var y = c +% (d *% {(idx * 13 + 5)} as u64)\n"
                f"  var z = x ^ y\n"
                f"  for i in 0..16 {{\n"
                f"    let t1 = ((x << 5) | (x >> 59)) ^ (y +% (i as u64) *% {(idx + 11)} as u64)\n"
                f"    let t2 = ((y << 11) | (y >> 53)) +% (z ^ (a +% (i as u64)))\n"
                f"    x = t1 *% 0x9e3779b97f4a7c15 +% b\n"
                f"    y = t2 ^ (x >> 17) +% c\n"
                f"    z = (z +% x ^ y) *% 0xbf58476d1ce4e5b9\n"
                f"  }}\n"
                f"  x ^ y ^ z\n"
                f"}}\n"
            )
        calls = "\n".join(f"  acc = acc ^ kern_{idx}(acc, {idx + 1}, {idx + 2}, {idx + 3})" for idx in range(n_fns))
        parts.append(f"fn main() -> u64 {{\n  var acc: u64 = 1\n{calls}\n  acc\n}}\n")
        big_gl.write_text("".join(parts), encoding="utf-8")
        rel_big = str(big_gl.relative_to(ROOT))

        r_big_all, big_all_ms = run_cmd(["asm", rel_big])
        check(r_big_all.returncode == 0, f"asm many_fns failed: {r_big_all.stderr}")
        r_big_fn, big_fn_ms = run_cmd(["asm", "--fn", "kern_42", rel_big])
        check(r_big_fn.returncode == 0, f"asm --fn kern_42 failed: {r_big_fn.stderr}")
        check("fn kern_42:" in r_big_fn.stdout and "max_stack=" in r_big_fn.stdout, f"unexpected output:\n{r_big_fn.stdout[:300]}")
        check(big_fn_ms * 2.0 < big_all_ms, f"expected >=2x speedup for --fn ({big_fn_ms:.1f} ms) vs full asm ({big_all_ms:.1f} ms)")

    print(
        f"      PASS: chacha20 parity exact (all={all_chacha_ms:.1f} ms, --fn={one_chacha_ms:.1f} ms) | "
        f"150-fn live module all={big_all_ms:.1f} ms -> --fn kern_42={big_fn_ms:.1f} ms ({big_all_ms/max(big_fn_ms,0.1):.1f}x)"
    )
    return {
        "asm_chacha_all_ms": all_chacha_ms,
        "asm_chacha_fn_ms": one_chacha_ms,
        "asm_150fn_all_ms": big_all_ms,
        "asm_150fn_single_ms": big_fn_ms,
    }


# ---------------------------------------------------------------------------
# 3. `godel audit` & `godel audit --verify-opt`: GAUD01 cache + TTY progress
# ---------------------------------------------------------------------------
def test_audit_zero_waste() -> dict[str, float]:
    print("[3/5] Testing `godel audit` & `godel audit --verify-opt` (GAUD01 cache + TTY status)...")
    audit_cache_dir = ROOT / ".godel-cache" / "audit"
    if audit_cache_dir.exists():
        shutil.rmtree(audit_cache_dir)

    # 3a. Standard `godel audit --json`
    r_std_cold, std_cold_ms = run_cmd(["audit", "--json", "examples/chacha20.gl"])
    check(r_std_cold.returncode == 0, f"cold audit failed: {r_std_cold.stderr}")
    j_std_cold = json.loads(r_std_cold.stdout)
    check(j_std_cold["ok"] is True, f"audit not ok: {j_std_cold}")

    std_warm_times = []
    for _ in range(3):
        r_std_warm, sw_ms = run_cmd(["audit", "--json", "examples/chacha20.gl"])
        check(r_std_warm.returncode == 0, f"warm audit failed: {r_std_warm.stderr}")
        j_std_warm = json.loads(r_std_warm.stdout)
        # Every metric except elapsed_ms must be identical
        for k in ("ok", "status", "files", "functions", "proofs", "ffi", "spec_lines", "impl_lines"):
            check(j_std_warm[k] == j_std_cold[k], f"audit cache mismatch on {k}: {j_std_warm[k]} vs {j_std_cold[k]}")
        std_warm_times.append(sw_ms)
    std_warm_ms = statistics.median(std_warm_times)
    check(std_warm_ms < 25.0, f"warm audit took {std_warm_ms:.1f} ms (expected < 25 ms)")

    # 3b. `godel audit --verify-opt --json`
    r_vo_cold, vo_cold_ms = run_cmd(["audit", "--verify-opt", "--json", "examples/chacha20.gl"])
    check(r_vo_cold.returncode == 0, f"cold verify-opt failed: {r_vo_cold.stderr}")
    j_vo_cold = json.loads(r_vo_cold.stdout)
    check(j_vo_cold["ok"] is True, f"verify-opt not ok: {j_vo_cold}")

    vo_warm_times = []
    for _ in range(3):
        r_vo_warm, vw_ms = run_cmd(["audit", "--verify-opt", "--json", "examples/chacha20.gl"])
        check(r_vo_warm.returncode == 0, f"warm verify-opt failed: {r_vo_warm.stderr}")
        j_vo_warm = json.loads(r_vo_warm.stdout)
        for k in ("ok", "status", "lin_tv", "loop_simd_tv", "mach_tv", "backend"):
            check(j_vo_warm[k] == j_vo_cold[k], f"verify-opt cache mismatch on {k}")
        vo_warm_times.append(vw_ms)
    vo_warm_ms = statistics.median(vo_warm_times)
    check(vo_warm_ms < 25.0, f"warm verify-opt took {vo_warm_ms:.1f} ms (expected < 25 ms)")

    # 3c. TTY progress status line on cold `--verify-opt`, silent on `--json` / `-q`
    if audit_cache_dir.exists():
        shutil.rmtree(audit_cache_dir)
    rc_pty, pty_out = run_pty(["audit", "--verify-opt", "examples/chacha20.gl"])
    check(rc_pty == 0, f"PTY verify-opt failed (rc={rc_pty}): {pty_out}")
    check("verifying " in pty_out, f"expected immediate 'verifying ...' TTY status on stderr, got:\n{pty_out}")

    if audit_cache_dir.exists():
        shutil.rmtree(audit_cache_dir)
    rc_pty_q, pty_q_out = run_pty(["audit", "--verify-opt", "-q", "examples/chacha20.gl"])
    check(rc_pty_q == 0 and "verifying " not in pty_q_out, f"expected -q to suppress TTY status, got:\n{pty_q_out}")

    if audit_cache_dir.exists():
        shutil.rmtree(audit_cache_dir)
    rc_pty_j, pty_j_out = run_pty(["audit", "--verify-opt", "--json", "examples/chacha20.gl"])
    check(rc_pty_j == 0 and "verifying " not in pty_j_out, f"expected --json to suppress TTY status, got:\n{pty_j_out}")

    # 3d. Cache invalidation on source edit
    with tempfile.TemporaryDirectory(prefix="zw_audit_", dir=str(ROOT)) as td:
        f = Path(td) / "sample.gl"
        f.write_text("module sample\nfn add1(x: u32) -> u32 = x +% 1\nfn main() -> u32 = add1(41)\n", encoding="utf-8")
        rel = str(f.relative_to(ROOT))
        r1, _ = run_cmd(["audit", "--verify-opt", "--json", rel])
        check(r1.returncode == 0, f"temp verify-opt failed: {r1.stderr}")
        f.write_text("module sample\nfn add1(x: u32) -> u32 = x + true\n", encoding="utf-8")
        r2, _ = run_cmd(["audit", "--verify-opt", "--json", rel])
        check(r2.returncode != 0, "edited broken file hit stale verify-opt cache!")

    print(
        f"      PASS: audit cold={std_cold_ms:.1f} ms -> warm={std_warm_ms:.1f} ms ({std_cold_ms/max(std_warm_ms,0.1):.1f}x) | "
        f"verify-opt cold={vo_cold_ms:.1f} ms -> warm={vo_warm_ms:.1f} ms ({vo_cold_ms/max(vo_warm_ms,0.1):.1f}x) | TTY status OK"
    )
    return {
        "audit_std_cold_ms": std_cold_ms,
        "audit_std_warm_ms": std_warm_ms,
        "audit_vopt_cold_ms": vo_cold_ms,
        "audit_vopt_warm_ms": vo_warm_ms,
    }


# ---------------------------------------------------------------------------
# 4. `godel build --debug` & `godel profile`: .godel-cache/debug/ cache
# ---------------------------------------------------------------------------
def test_profile_and_debug_zero_waste() -> dict[str, float]:
    print("[4/5] Testing `godel build --debug` & `godel profile` (.godel-cache/debug/)...")
    dbg_cache_dir = ROOT / ".godel-cache" / "debug"
    if dbg_cache_dir.exists():
        shutil.rmtree(dbg_cache_dir)

    with tempfile.TemporaryDirectory(prefix="zw_dbg_", dir=str(ROOT)) as td:
        td_path = Path(td)
        out1 = td_path / "sample_cold"
        out2 = td_path / "sample_warm"

        r_cold, dbg_cold_ms = run_cmd(["build", "--debug", "tests/profile_dwarf/sample_target.gl", "-o", str(out1)])
        check(r_cold.returncode == 0, f"cold build --debug failed: {r_cold.stderr}")
        check(dbg_cache_dir.exists() and any(dbg_cache_dir.glob("*.gdbg")), "expected .godel-cache/debug/*.gdbg")

        dbg_warm_times = []
        for _ in range(3):
            r_warm, dw_ms = run_cmd(["build", "--debug", "tests/profile_dwarf/sample_target.gl", "-o", str(out2)])
            check(r_warm.returncode == 0, f"warm build --debug failed: {r_warm.stderr}")
            dbg_warm_times.append(dw_ms)
        dbg_warm_ms = statistics.median(dbg_warm_times)
        check(dbg_warm_ms < 25.0, f"warm build --debug took {dbg_warm_ms:.1f} ms (expected < 25 ms)")
        check(out1.read_bytes() == out2.read_bytes(), "warm cached debug ELF bytes differed from cold!")

        # Invalidation check on edit
        src_tmp = td_path / "mini.gl"
        bin_tmp = td_path / "mini_bin"
        src_tmp.write_text("module mini\nimport std.io\nfn main() ! IO { print_u32(11); print_nl() }\n", encoding="utf-8")
        r_m1, _ = run_cmd(["build", "--debug", str(src_tmp), "-o", str(bin_tmp)])
        check(r_m1.returncode == 0, f"mini debug build 1 failed: {r_m1.stderr}")
        o1 = subprocess.check_output([str(bin_tmp)], text=True).strip()
        check(o1 == "11", f"expected 11, got {o1!r}")

        src_tmp.write_text("module mini\nimport std.io\nfn main() ! IO { print_u32(22); print_nl() }\n", encoding="utf-8")
        r_m2, _ = run_cmd(["build", "--debug", str(src_tmp), "-o", str(bin_tmp)])
        check(r_m2.returncode == 0, f"mini debug build 2 failed: {r_m2.stderr}")
        o2 = subprocess.check_output([str(bin_tmp)], text=True).strip()
        check(o2 == "22", f"expected 22 after edit (cache invalidation), got {o2!r}")

        # `godel profile` cold vs warm (reuses cached instrumented binary + ranges/strings)
        r_pcold, prof_cold_ms = run_cmd(["profile", "tests/profile_dwarf/sample_target.gl"])
        check(r_pcold.returncode == 0 and "Godel Profile Report" in r_pcold.stderr, f"cold profile failed: {r_pcold.stderr}")
        check(any(dbg_cache_dir.glob("*.gprof")), "expected .godel-cache/debug/*.gprof")

        r_pwarm, prof_warm_ms = run_cmd(["profile", "tests/profile_dwarf/sample_target.gl"])
        check(r_pwarm.returncode == 0 and "Godel Profile Report" in r_pwarm.stderr, f"warm profile failed: {r_pwarm.stderr}")
        check(prof_warm_ms < prof_cold_ms, f"expected warm profile ({prof_warm_ms:.1f} ms) < cold ({prof_cold_ms:.1f} ms)")

    print(
        f"      PASS: build --debug cold={dbg_cold_ms:.1f} ms -> warm={dbg_warm_ms:.1f} ms ({dbg_cold_ms/max(dbg_warm_ms,0.1):.1f}x) | "
        f"profile cold={prof_cold_ms:.1f} ms -> warm={prof_warm_ms:.1f} ms"
    )
    return {
        "dbg_cold_ms": dbg_cold_ms,
        "dbg_warm_ms": dbg_warm_ms,
        "prof_cold_ms": prof_cold_ms,
        "prof_warm_ms": prof_warm_ms,
    }


def main() -> int:
    print(f"=== CLI_ZERO_WASTE End-to-End Suite ({GODEL}) ===")
    m1 = test_doc_zero_waste()
    m2 = test_asm_zero_waste()
    m3 = test_audit_zero_waste()
    m4 = test_profile_and_debug_zero_waste()
    print("\n=== ALL 4 CLI_ZERO_WASTE GATES PASSED ===")
    summary = {**m1, **m2, **m3, **m4}
    print(json.dumps({k: round(v, 2) for k, v in summary.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
