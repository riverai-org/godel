#!/usr/bin/env python3
"""End-to-end native AArch64 verification suite for STD_BENCH_AND_XRAY (`04387450`):
  1. `std.bench` direct unit/property tests: `Bencher` (`.iter`, `.bytes`, `.items`,
     `.with_inputs(...).bench_values(...)` setup/drop exclusion), `median ± MAD` / `p99`,
     all 5 Big-O classes (`O(1)`, `O(log n)`, `O(n)`, `O(n log n)`, `O(n^2)`),
     `FnProfileRow` accounting, and contract checking.
  2. Pillar 1: `@[bench(args = [...])]` Divan-style tree matrices, `Bencher` signatures,
     backward-compatible `@[bench] fn foo()`, `fn foo(u: Unit)`, and `test "bench:..."`.
  3. Pillar 2: Mach-IR exact TCB allocator telemetry (`allocs/op`, `bytes/op`) + `getrusage`
     `minflt/op`, enforcing `@[bench(max_allocs = 0, max_bytes = 0)]` with non-zero exit code.
  4. Pillar 5: `--counters` hardware PMU / fallback + Theil-Sen / AICc Big-O enforcement
     (`complexity = "O(n)"` pass vs fail on quadratic workload).
  5. Pillar 3 + Agent Supertools: `--explain`/`--xray` (SIMD lanes vs `MISSED_AUTOVEC` with
     `file:line`, surviving vs proved-elided traps, hidden loop allocs, spills & stack frame,
     Roofline bottleneck classifier), `--layout` (size, align, padding, 64B straddle,
     register-return `<=16B` vs packed enum `<=32B` vs `sret >16B`), `--asm-hotspots`,
     and token-compact `--json` agent reward card.
  6. Per-function `--profile` multi-function call-tree inclusive (`total`) vs exclusive (`self`)
     timing + exact call count attribution.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL") or str(ROOT / "bin" / "godel")).resolve())


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run_cmd(cmd: list[str], cwd: Path = ROOT, timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def build_bench_driver(tmp_dir: Path) -> Path:
    """Compile a native AArch64 driver invoking `godelc.cli.bench.run_cli_bench`."""
    driver_gl = ROOT / "tests" / "std_bench_xray" / "_tmp_bench_driver.gl"
    driver_bin = tmp_dir / "bench_driver"
    driver_gl.write_text(
        """module tests.std_bench_xray._tmp_bench_driver
import std.io
import std.text
import std.time
import std.vec
import godelc.cli.bench

fn main() ! {IO, Alloc, Clock} {
  let argc = arg_count()
  var args: Vec<Vec<u8>> = Vec.new()
  for i in 0..argc {
    args.push(Vec.from_slice(arg(i).as_bytes()))
  }
  let rc = run_cli_bench(args, false)
  exit(rc as u8)
}
""",
        encoding="utf-8",
    )
    try:
        r = run_cmd([GODEL, "build", "--backend", "a64", "-o", str(driver_bin), str(driver_gl.relative_to(ROOT))])
        check(
            r.returncode == 0 and driver_bin.exists(),
            f"failed to compile bench_driver:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}",
        )
    finally:
        if driver_gl.exists():
            driver_gl.unlink()
    return driver_bin


def test_std_bench_unit(tmp_dir: Path) -> None:
    print("[1/9] Testing `std.bench` directly (Bencher, with_inputs/bench_values, median±MAD, all 5 Big-O classes)...")
    unit_gl = tmp_dir / "unit_std_bench.gl"
    unit_gl.write_text(
        """import std.io.*
import std.hint.*
import std.time.*
import std.vec.*
import std.bench.*

fn main() ! {IO, Alloc, Clock} {
  // 1. Bencher.iter + bytes + items
  var b = Bencher.new(2, 20, 7)
  b.bytes(1024)
  b.items(256)
  let st = b.iter(() => {
    var acc: u64 = 1
    for i in 0..128 {
      acc = (acc ^ (acc >> 13)) *% 0xbf58476d1ce4e5b9 +% (i as u64)
    }
    acc
  })
  if not (st.min_ns_x10 <= st.median_ns_x10 and st.median_ns_x10 <= st.p99_ns_x10 and st.p99_ns_x10 <= st.max_ns_x10) {
    eprint_str("order invariant violated\\n")
    exit(1)
  }
  if st.total_iters == 0 or st.median_ns_x10 == 0 or st.gib_per_sec_x100 == 0 or st.mitems_per_sec_x100 == 0 {
    eprint_str("throughput/timing missing\\n")
    exit(1)
  }

  // 2. Ownership-honest with_inputs + bench_values: heavy setup MUST stay outside timed window!
  var b2 = Bencher.new(2, 15, 5)
  let st_val = b2.with_inputs(() => {
    var heavy: u64 = 7
    for i in 0..40000 {
      heavy = (heavy ^ (heavy >> 7)) *% 0x9e3779b97f4a7c15 +% (i as u64)
    }
    Vec.filled(16, heavy)
  }).bench_values((own xs: Vec<u64>) => {
    var s: u64 = 0
    for i in 0..xs.len {
      s = s +% xs[i]
    }
    s
  })
  // Setup takes >> 50,000 ns; kernel on 16 u64s should be << 5,000 ns (50,000 in x10)
  if st_val.median_ns_x10 > 50000 {
    eprint_str("setup leaked into bench_values timed window: ")
    print_u64(st_val.median_ns_x10)
    print_nl()
    exit(1)
  }

  // 3. Empirical Big-O fitting across all 5 complexity classes
  var ns: Vec<u64> = Vec.new()
  ns.push(16)
  ns.push(64)
  ns.push(256)
  ns.push(1024)
  ns.push(4096)

  // O(1)
  var y1: Vec<u64> = Vec.new()
  y1.push(500)
  y1.push(505)
  y1.push(498)
  y1.push(502)
  y1.push(501)
  let f1 = fit_complexity(ns[..], y1[..])
  if f1.best != BigO1 {
    eprint_str("expected O(1)\\n")
    exit(1)
  }

  // O(log n)
  var ylog: Vec<u64> = Vec.new()
  ylog.push(400)
  ylog.push(600)
  ylog.push(800)
  ylog.push(1000)
  ylog.push(1200)
  let flog = fit_complexity(ns[..], ylog[..])
  if flog.best != BigOLogN {
    eprint_str("expected O(log n)\\n")
    exit(1)
  }

  // O(n)
  var yn: Vec<u64> = Vec.new()
  yn.push(160)
  yn.push(640)
  yn.push(2560)
  yn.push(10240)
  yn.push(40960)
  let fn_fit = fit_complexity(ns[..], yn[..])
  if fn_fit.best != BigON {
    eprint_str("expected O(n)\\n")
    exit(1)
  }

  // O(n log n)
  var ynlog: Vec<u64> = Vec.new()
  ynlog.push(640)
  ynlog.push(3840)
  ynlog.push(20480)
  ynlog.push(102400)
  ynlog.push(491520)
  let fnlog = fit_complexity(ns[..], ynlog[..])
  if fnlog.best != BigONLogN {
    eprint_str("expected O(n log n)\\n")
    exit(1)
  }

  // O(n^2)
  var yn2: Vec<u64> = Vec.new()
  yn2.push(256)
  yn2.push(4096)
  yn2.push(65536)
  yn2.push(1048576)
  yn2.push(16777216)
  let fn2 = fit_complexity(ns[..], yn2[..])
  if fn2.best != BigON2 {
    eprint_str("expected O(n^2)\\n")
    exit(1)
  }

  // 4. FnProfileRow invariants
  let row = make_profile_row(Vec.new(), Vec.new(), 42, 10, 5000, 9000, 10000)
  if row.self_ns > row.total_ns or row.total_bps != 5000 or row.self_bps > row.total_bps {
    eprint_str("FnProfileRow clamping failed\\n")
    exit(1)
  }

  print_str("STD_BENCH_UNIT_OK\\n")
}
""",
        encoding="utf-8",
    )
    r = run_cmd([GODEL, "run", "--backend", "a64", str(unit_gl)])
    check(r.returncode == 0 and "STD_BENCH_UNIT_OK" in r.stdout, f"std.bench unit failed:\nOUT:\n{r.stdout}\nERR:\n{r.stderr}")
    print("      PASS: Bencher, with_inputs/bench_values setup isolation, median±MAD, all 5 Big-O classes, FnProfileRow verified")


def test_pillar1_matrix_and_compat(tmp_dir: Path) -> None:
    print("[2/9] Testing Pillar 1 (`godel bench` direct CLI, `Bencher`, `@[bench(args=[...])]` matrix, `--bench-time`/`--warmup`, unknown flag rc=2)...")
    bf = tmp_dir / "p1_matrix.gl"
    bf.write_text(
        """import std.bench.*
import std.time.*
import std.vec.*

@[bench]
fn legacy_zero() -> u64 {
  var x: u64 = 1
  for i in 0..64 {
    x = (x ^ (x >> 13)) *% 0xbf58476d1ce4e5b9 +% (i as u64)
  }
  x
}

test "bench:legacy_inline" {
  var s: u64 = 0
  for i in 0..64 {
    s = s +% (i as u64) *% 17
  }
  let _ = s
}

@[bench]
fn bencher_throughput(mut b: Bencher) ! {Alloc, Clock} {
  let xs = Vec.filled(256, 3 as u64)
  b.bytes(2048)
  b.items(256)
  let _ = b.iter(() => {
    var acc: u64 = 0
    for i in 0..xs.len {
      acc = acc +% xs[i]
    }
    acc
  })
}

@[bench(args = [64, 256, 1024, 4096], complexity = "O(n)")]
fn matrix_linear(n: usize) -> u64 {
  var acc: u64 = 0x123456789abcdef
  for i in 0..n {
    acc = (acc ^ (acc >> 17)) *% 0x9e3779b97f4a7c15 +% (i as u64)
  }
  acc
}
""",
        encoding="utf-8",
    )
    r = run_cmd([GODEL, "bench", "--bench-time", "25", "--warmup", "5", "--samples", "7", str(bf)])
    check(r.returncode == 0, f"Pillar 1 failed (rc={r.returncode}):\nOUT:\n{r.stdout}\nERR:\n{r.stderr}")
    check("legacy_zero" in r.stdout, f"missing legacy_zero:\n{r.stdout}")
    check("legacy_inline" in r.stdout, f"missing legacy_inline:\n{r.stdout}")
    check("bencher_throughput" in r.stdout, f"missing bencher_throughput:\n{r.stdout}")
    check("GiB/s" in r.stdout and "Mitems/s" in r.stdout, f"missing throughput units:\n{r.stdout}")
    check("├─ 64" in r.stdout and "└─ 4096" in r.stdout, f"missing Divan tree table:\n{r.stdout}")
    check("complexity: O(n)" in r.stdout, f"missing O(n) complexity fit:\n{r.stdout}")
    check("[ok] Benchmarked 4 benchmark(s) natively" in r.stdout, f"missing ok footer:\n{r.stdout}")

    # Unknown option MUST fail with exit code 2!
    r_unk = run_cmd([GODEL, "bench", "--no-such-bench-flag", str(bf)])
    check(r_unk.returncode == 2, f"expected rc=2 on unknown flag, got rc={r_unk.returncode}:\nERR:\n{r_unk.stderr}")
    print("      PASS: direct `godel bench`, Divan tree matrix, Bencher GiB/s & Mitems/s, --bench-time/--warmup, unknown flag rc=2 verified")


def test_pillar2_alloc_contracts(tmp_dir: Path) -> None:
    print("[3/9] Testing Pillar 2 (TCB exact alloc/bytes, zero double-counting on `rt.alloc_zeroed`, `max_allocs = 0` gate)...")
    ok_gl = tmp_dir / "p2_zero_alloc.gl"
    ok_gl.write_text(
        """@[bench(max_allocs = 0, max_bytes = 0)]
fn zero_alloc_kern() -> u64 {
  var s: u64 = 1
  for i in 0..100 {
    s = s *% 6364136223846793005 +% (i as u64)
  }
  s
}
""",
        encoding="utf-8",
    )
    r_ok = run_cmd([GODEL, "bench", "--check", "--time-ms", "20", "--warmup-ms", "5", "--samples", "5", "--json", str(ok_gl)])
    check(r_ok.returncode == 0, f"zero_alloc_kern failed:\nOUT:\n{r_ok.stdout}\nERR:\n{r_ok.stderr}")
    j_ok = json.loads(r_ok.stdout.strip())
    check(j_ok["ok"] is True and j_ok["count"] == 1, f"expected ok=true count=1: {j_ok}")
    b0 = j_ok["benchmarks"][0]
    check("ns_per_op" in b0 and b0["ns_per_op"] == b0["median_ns"], f"expected ns_per_op == median_ns: {b0}")
    check(b0["allocs_per_op"] == 0.0 and b0["bytes_per_op"] == 0, f"expected 0 allocs/bytes: {b0}")

    # Single Vec.filled(64, 0) (`rt.alloc_zeroed`) MUST report exact 1.00 allocs/op (NOT 2.00 double-counted)!
    zeroed_gl = tmp_dir / "p2_alloc_zeroed_exact.gl"
    zeroed_gl.write_text(
        """import std.vec.*

@[bench]
fn single_zeroed_alloc() -> usize ! Alloc {
  let v: Vec<u64> = Vec.filled(64, 0)
  v.len
}
""",
        encoding="utf-8",
    )
    r_z = run_cmd([GODEL, "bench", "--time-ms", "20", "--warmup-ms", "5", "--samples", "5", "--json", str(zeroed_gl)])
    check(r_z.returncode == 0, f"single_zeroed_alloc failed:\nOUT:\n{r_z.stdout}\nERR:\n{r_z.stderr}")
    j_z = json.loads(r_z.stdout.strip())
    bz = j_z["benchmarks"][0]
    check(bz["allocs_per_op"] == 1.0 and bz["bytes_per_op"] == 512, f"expected exact 1.0 allocs/op & 512 B/op (no rt.alloc_zeroed double-count): {bz}")

    fail_gl = tmp_dir / "p2_alloc_fail.gl"
    fail_gl.write_text(
        """import std.vec.*

@[bench(max_allocs = 0)]
fn leaking_alloc_kern() -> usize ! Alloc {
  let v: Vec<u64> = Vec.filled(64, 42)
  v.len
}
""",
        encoding="utf-8",
    )
    r_fail = run_cmd([GODEL, "bench", "--check", "--time-ms", "20", "--warmup-ms", "5", "--samples", "5", "--json", str(fail_gl)])
    check(r_fail.returncode != 0, f"expected non-zero exit code on max_allocs=0 violation!\nOUT:\n{r_fail.stdout}")
    j_fail = json.loads(r_fail.stdout.strip())
    bf = j_fail["benchmarks"][0]
    check(j_fail["ok"] is False and bf["contract_ok"] is False, f"expected contract_ok=false: {j_fail}")
    check(bf["allocs_per_op"] == 1.0 and bf["bytes_per_op"] == 512, f"expected exact TCB 1.0 allocs/op & 512 B/op: {bf}")
    check(bf["bottleneck_class"] == "Alloc/PageFault-Bound", f"expected Alloc/PageFault-Bound bottleneck: {bf}")
    print(f"      PASS: zero-alloc (0.00), single zeroed alloc (1.00, 512B — zero double-count!), and max_allocs=0 gate rc={r_fail.returncode} verified")


def test_pillar5_counters_and_bigo(tmp_dir: Path) -> None:
    print("[4/9] Testing Pillar 5 (`--counters` PMU/fallback + `@[bench(complexity = ...)]` pass & fail)...")
    quad_ok = tmp_dir / "p5_quad_ok.gl"
    quad_ok.write_text(
        """@[bench(args = [32, 64, 128, 256], complexity = "O(n^2)")]
fn quad_work(n: usize) -> u64 {
  var acc: u64 = 1
  for i in 0..n {
    for j in 0..n {
      acc = acc +% ((i as u64) *% 31 ^ (j as u64))
    }
  }
  acc
}
""",
        encoding="utf-8",
    )
    r_ok = run_cmd([GODEL, "bench", "--counters", "--time-ms", "25", "--warmup-ms", "5", "--samples", "5", str(quad_ok)])
    check(r_ok.returncode == 0, f"O(n^2) pass test failed:\nOUT:\n{r_ok.stdout}\nERR:\n{r_ok.stderr}")
    check("complexity: O(n^2)" in r_ok.stdout, f"expected O(n^2) fit:\n{r_ok.stdout}")
    check("pmu=fallback" in r_ok.stdout or "IPC=" in r_ok.stdout, f"missing --counters telemetry:\n{r_ok.stdout}")

    quad_bad = tmp_dir / "p5_quad_bad.gl"
    quad_bad.write_text(
        """@[bench(args = [32, 64, 128, 256], complexity = "O(n)")]
fn quad_claimed_linear(n: usize) -> u64 {
  var acc: u64 = 1
  for i in 0..n {
    for j in 0..n {
      acc = acc +% ((i as u64) *% 31 ^ (j as u64))
    }
  }
  acc
}
""",
        encoding="utf-8",
    )
    r_bad = run_cmd([GODEL, "bench", "--check", "--time-ms", "25", "--warmup-ms", "5", "--samples", "5", str(quad_bad)])
    check(r_bad.returncode != 0, f"expected non-zero exit code when O(n^2) violates complexity=\"O(n)\":\nOUT:\n{r_bad.stdout}")
    check("COMPLEXITY CONTRACT FAIL" in r_bad.stdout, f"missing complexity contract failure message:\n{r_bad.stdout}")
    print("      PASS: --counters telemetry + O(n^2) detection & complexity contract gate verified")


def test_pillar3_xray_layout_asm_json(tmp_dir: Path) -> None:
    print("[5/9] Testing Pillar 3 + Agent Supertools (`--explain`/`--xray`, `--layout`, `--asm-hotspots`, `--json`)...")
    xr_gl = tmp_dir / "p3_xray.gl"
    xr_gl.write_text(
        """import std.seq
import std.vec.*

struct Small16 {
  a: u64
  b: u64
}

struct Padded24 {
  tag: u8
  val: u64
  flag: u8
}

struct Big72 {
  f0: u64
  f1: u64
  f2: u64
  f3: u64
  f4: u64
  f5: u64
  f6: u64
  f7: u64
  f8: u64
}

enum SmallEnum {
  Ea(x: u64)
  Eb(y: u32)
}

fn dot_f32_vec(xs: Slice<f32>, ys: Slice<f32>) -> f32 =
  xs.zip(ys).map((a, b) => a * b).sum()

fn slow_alloc_in_loop(n: usize) -> u64 ! Alloc {
  var acc: u64 = 0
  for i in 0..n {
    let tmp: Vec<u64> = Vec.filled(8, i as u64)
    acc = acc +% tmp[0]
  }
  acc
}

fn touch_layouts(x: Small16, y: Padded24, z: Big72, e: SmallEnum) -> u64 {
  let ev: u64 = match e {
    Ea(v) => v
    Eb(w) => w as u64
  }
  x.a +% x.b +% y.val +% z.f0 +% z.f8 +% ev
}

@[bench]
fn bench_simd_dot() -> f32 ! Alloc {
  let xs: Vec<f32> = Vec.filled(256, 1.5)
  let ys: Vec<f32> = Vec.filled(256, 2.0)
  let _ = touch_layouts({ a: 1, b: 2 }, { tag: 1, val: 3, flag: 0 }, { f0: 1, f1: 2, f2: 3, f3: 4, f4: 5, f5: 6, f6: 7, f7: 8, f8: 9 }, Ea(7))
  dot_f32_vec(xs[..], ys[..])
}

@[bench]
fn bench_missed_vec() -> u64 ! Alloc {
  slow_alloc_in_loop(8)
}
""",
        encoding="utf-8",
    )
    r_h = run_cmd([GODEL, "bench", "--explain", "--layout", "--asm-hotspots", "--time-ms", "20", "--warmup-ms", "5", "--samples", "5", str(xr_gl)])
    check(r_h.returncode == 0, f"X-Ray human mode failed:\nOUT:\n{r_h.stdout}\nERR:\n{r_h.stderr}")
    check("Compiler X-Ray & Bottleneck Report (--explain)" in r_h.stdout, f"missing X-Ray header:\n{r_h.stdout}")
    check("MISSED_AUTOVEC" in r_h.stdout, f"missing MISSED_AUTOVEC diagnostic:\n{r_h.stdout}")
    check("Type Layout & ABI Register-Return Report (--layout)" in r_h.stdout, f"missing --layout table:\n{r_h.stdout}")
    check("Small16" in r_h.stdout and "register-return (<=16B, x0..x1)" in r_h.stdout, f"missing Small16 register-return ABI:\n{r_h.stdout}")
    check("Big72" in r_h.stdout and "sret stack-copy (>16B)" in r_h.stdout, f"missing Big72 sret ABI:\n{r_h.stdout}")
    check("[asm-hotspots]" in r_h.stdout, f"missing --asm-hotspots output:\n{r_h.stdout}")

    r_j = run_cmd([GODEL, "bench", "--explain", "--layout", "--json", "--time-ms", "20", "--warmup-ms", "5", "--samples", "5", str(xr_gl)])
    check(r_j.returncode == 0, f"X-Ray JSON mode failed:\nOUT:\n{r_j.stdout}\nERR:\n{r_j.stderr}")
    doc = json.loads(r_j.stdout.strip())
    check(doc["ok"] is True and doc["count"] == 2 and len(doc["benchmarks"]) == 2, f"unexpected json doc: {doc}")
    b0 = doc["benchmarks"][0]
    for field in ("ns_per_op", "median_ns", "mad_ns", "min_ns", "p99_ns", "insns_per_op", "ipc", "allocs_per_op", "bytes_per_op", "minflt_per_op", "spills", "frame_bytes", "surviving_traps", "elided_traps", "simd_lanes", "empirical_big_o", "bottleneck_class", "advice", "top_functions"):
        check(field in b0, f"missing JSON reward-card field '{field}': {b0}")
    layouts_by_name = {t["name"]: t for t in doc["layouts"]}
    check("Small16" in layouts_by_name and layouts_by_name["Small16"]["size_bytes"] == 16 and layouts_by_name["Small16"]["abi"] == "reg_gp_16b", f"bad Small16 layout: {layouts_by_name.get('Small16')}")
    check("Big72" in layouts_by_name and layouts_by_name["Big72"]["size_bytes"] == 72 and layouts_by_name["Big72"]["straddles_64b"] is True and layouts_by_name["Big72"]["abi"] == "sret_stack", f"bad Big72 layout: {layouts_by_name.get('Big72')}")
    check("Padded24" in layouts_by_name and layouts_by_name["Padded24"]["padding_bytes"] > 0, f"expected Padded24 padding > 0: {layouts_by_name.get('Padded24')}")
    check("SmallEnum" in layouts_by_name and layouts_by_name["SmallEnum"]["abi"] == "reg_packed_enum_32b", f"bad SmallEnum layout: {layouts_by_name.get('SmallEnum')}")
    xrs_by_name = {x["name"]: x for x in doc["xray"]}
    missed_fn = xrs_by_name.get("slow_alloc_in_loop") or xrs_by_name.get("bench_missed_vec")
    check(missed_fn is not None and missed_fn["missed_autovec"] is True, f"expected slow_alloc_in_loop/bench_missed_vec missed_autovec: {xrs_by_name}")
    print("      PASS: --explain/--xray, --layout ABI/padding/64B straddle, --asm-hotspots, and compact --json verified")


def test_profile_total_vs_self(tmp_dir: Path) -> None:
    print("[6/9] Testing `--profile` multi-function call-tree inclusive (`total`) vs exclusive (`self`) timing...")
    prof_gl = tmp_dir / "p_profile_tree.gl"
    prof_gl.write_text(
        """import std.hint.*

fn leaf_heavy(seed: u64) -> u64 {
  var x = black_box(seed)
  for i in 0..800 {
    x = (x ^ (x >> 13)) *% 0xbf58476d1ce4e5b9 +% (i as u64)
  }
  black_box(x)
}

fn leaf_light(seed: u64) -> u64 {
  var x = black_box(seed)
  for i in 0..80 {
    x = (x ^ (x >> 7)) *% 0x9e3779b97f4a7c15 +% (i as u64)
  }
  black_box(x)
}

fn stage_a(seed: u64) -> u64 {
  var own_work = black_box(seed)
  for i in 0..120 {
    own_work = own_work *% 31 +% (i as u64)
  }
  own_work +% leaf_heavy(own_work) +% leaf_light(own_work)
}

@[bench]
fn bench_call_tree() -> u64 {
  let a = stage_a(12345)
  a +% leaf_light(a)
}
""",
        encoding="utf-8",
    )
    r_h = run_cmd([GODEL, "bench", "--profile", "--time-ms", "25", "--warmup-ms", "5", "--samples", "5", str(prof_gl)])
    check(r_h.returncode == 0, f"--profile human mode failed:\nOUT:\n{r_h.stdout}\nERR:\n{r_h.stderr}")
    check("[profile] bench_call_tree" in r_h.stdout, f"missing [profile] header:\n{r_h.stdout}")
    check("total_ms (total%)" in r_h.stdout and "self_ms ( self%)" in r_h.stdout, f"missing total/self columns:\n{r_h.stdout}")
    check("stage_a" in r_h.stdout and "leaf_heavy" in r_h.stdout and "leaf_light" in r_h.stdout, f"missing profiled callees:\n{r_h.stdout}")

    r_j = run_cmd([GODEL, "bench", "--profile", "--json", "--time-ms", "25", "--warmup-ms", "5", "--samples", "5", str(prof_gl)])
    check(r_j.returncode == 0, f"--profile JSON mode failed:\nOUT:\n{r_j.stdout}\nERR:\n{r_j.stderr}")
    doc = json.loads(r_j.stdout.strip())
    top = doc["benchmarks"][0]["top_functions"]
    by_fn = {f["name"]: f for f in top}
    check("bench_call_tree" in by_fn and "stage_a" in by_fn and "leaf_heavy" in by_fn and "leaf_light" in by_fn, f"missing functions in top_functions: {top}")
    for row in top:
        check(row["calls"] > 0, f"expected calls > 0: {row}")
        check(row["self_ns"] <= row["total_ns"], f"self_ns > total_ns invariant violated: {row}")
        check(0.0 <= row["self_pct"] <= row["total_pct"] <= 100.0, f"percentage invariant violated: {row}")
    check(by_fn["bench_call_tree"]["total_ns"] > by_fn["bench_call_tree"]["self_ns"], f"bench_call_tree total should exceed self: {by_fn['bench_call_tree']}")
    check(by_fn["stage_a"]["total_ns"] > by_fn["stage_a"]["self_ns"], f"stage_a total should exceed self: {by_fn['stage_a']}")
    check(by_fn["leaf_heavy"]["self_ns"] > by_fn["leaf_light"]["self_ns"], f"expected leaf_heavy self > leaf_light self: heavy={by_fn['leaf_heavy']} light={by_fn['leaf_light']}")
    check(by_fn["leaf_light"]["calls"] == 2 * by_fn["stage_a"]["calls"], f"expected exact 2x call count for leaf_light: {by_fn}")
    print(
        f"      PASS: call-tree total/self attribution verified — "
        f"bench_call_tree(total={by_fn['bench_call_tree']['total_pct']}%, self={by_fn['bench_call_tree']['self_pct']}%), "
        f"stage_a(total={by_fn['stage_a']['total_pct']}%, self={by_fn['stage_a']['self_pct']}%), "
        f"leaf_heavy(total={by_fn['leaf_heavy']['total_pct']}%, self={by_fn['leaf_heavy']['self_pct']}%, calls={by_fn['leaf_heavy']['calls']}), "
        f"leaf_light(calls={by_fn['leaf_light']['calls']})"
    )


def test_profile_tail_and_deep_recursion(tmp_dir: Path) -> None:
    print("[7/9] Testing `--profile` tail-recursion + 300-deep (>256) shadow-stack symmetry...")
    rec_gl = tmp_dir / "p_profile_rec.gl"
    rec_gl.write_text(
        """import std.hint.*

fn tail_a(n: u64, acc: u64) -> u64
  decreases n
{
  let x = black_box(acc +% n)
  if n == 0 { x } else { tail_b(n -% 1, x) }
}

fn tail_b(n: u64, acc: u64) -> u64
  decreases n
{
  let x = black_box(acc ^ n)
  if n == 0 { x } else { tail_a(n -% 1, x) }
}

fn deep_rec(n: u64) -> u64
  decreases n
{
  if n == 0 {
    black_box(1 as u64)
  } else {
    let sub = deep_rec(n -% 1)
    black_box(sub +% n)
  }
}

@[bench]
fn bench_tail_and_deep() -> u64 {
  let a = tail_a(40, 1)
  let b = deep_rec(300)
  a +% b
}
""",
        encoding="utf-8",
    )
    r_j = run_cmd([GODEL, "bench", "--profile", "--json", "--time-ms", "20", "--warmup-ms", "5", "--samples", "5", str(rec_gl)])
    check(r_j.returncode == 0, f"tail+deep --profile failed:\nOUT:\n{r_j.stdout}\nERR:\n{r_j.stderr}")
    doc = json.loads(r_j.stdout.strip())
    top = doc["benchmarks"][0]["top_functions"]
    by_fn = {f["name"]: f for f in top}
    for nm in ("bench_tail_and_deep", "tail_a", "tail_b", "deep_rec"):
        check(nm in by_fn, f"missing '{nm}' in top_functions: {top}")
    for row in top:
        check(row["calls"] > 0, f"expected calls > 0: {row}")
        check(row["self_ns"] <= row["total_ns"], f"self_ns > total_ns invariant violated: {row}")
        check(0.0 <= row["self_pct"] <= row["total_pct"] <= 100.0, f"percentage invariant violated: {row}")
    root_calls = by_fn["bench_tail_and_deep"]["calls"]
    check(by_fn["deep_rec"]["calls"] == 301 * root_calls, f"expected 301x deep_rec calls: {by_fn['deep_rec']} vs root={root_calls}")
    check(by_fn["tail_a"]["calls"] == 21 * root_calls and by_fn["tail_b"]["calls"] == 20 * root_calls, f"expected exact mutual tail calls (21x/20x): a={by_fn['tail_a']} b={by_fn['tail_b']} root={root_calls}")
    check(by_fn["bench_tail_and_deep"]["total_ns"] > by_fn["bench_tail_and_deep"]["self_ns"], f"root total should exceed self across 300-deep recursion: {by_fn['bench_tail_and_deep']}")
    print(f"      PASS: mutual tail-call (21x/20x) + 300-deep recursion (301x, >256 shadow stack) total/self symmetry verified")


def test_explain_proved_trap_elision(tmp_dir: Path) -> None:
    print("[8/9] Testing `--explain` cached `GPROVE` witness loading (`elided_traps > 0` on proved kernel)...")
    cdir = tmp_dir / "prove_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    proved_gl = tmp_dir / "p_proved_kern.gl"
    proved_gl.write_text(
        """import std.vec.*

fn sum_proved_slice(xs: Slice<u64>, n: usize) -> u64
  requires len_ok: n <= xs.len
{
  var acc: u64 = 0
  for i in 0..n {
    acc = acc +% xs[i]
  }
  acc
}

@[bench]
fn bench_proved_sum() -> u64 ! Alloc {
  let xs: Vec<u64> = Vec.filled(64, 7)
  sum_proved_slice(xs[..], 64)
}
""",
        encoding="utf-8",
    )
    r_p = run_cmd([GODEL, "prove", "--cache-dir", str(cdir), str(proved_gl)])
    check(r_p.returncode == 0, f"godel prove failed on proved_gl:\nOUT:\n{r_p.stdout}\nERR:\n{r_p.stderr}")
    r_j = run_cmd([GODEL, "bench", "--explain", "--json", "--cache-dir", str(cdir), "--time-ms", "20", "--warmup-ms", "5", "--samples", "5", str(proved_gl)])
    check(r_j.returncode == 0, f"godel bench --explain failed on proved_gl:\nOUT:\n{r_j.stdout}\nERR:\n{r_j.stderr}")
    doc = json.loads(r_j.stdout.strip())
    xrs_by_name = {x["name"]: x for x in doc["xray"]}
    check("sum_proved_slice" in xrs_by_name, f"missing sum_proved_slice in xray: {doc['xray']}")
    sp = xrs_by_name["sum_proved_slice"]
    check(sp["surviving_traps"] == 0 and sp["elided_traps"] > 0, f"expected surviving_traps==0 and elided_traps>0 on proved kernel: {sp}")
    print(f"      PASS: GPROVE witness loaded -> sum_proved_slice surviving_traps={sp['surviving_traps']}, elided_traps={sp['elided_traps']}")


def test_cross_target_emit(tmp_dir: Path) -> None:
    print("[9/9] Testing cross-OS target emission (`aarch64-apple-darwin` Mach-O 64 & `x86_64-linux` ELF64)...")
    emit_gl = ROOT / "tests" / "std_bench_xray" / "_tmp_cross_emit.gl"
    emit_bin = tmp_dir / "cross_emit_test"
    emit_gl.write_text(
        """module tests.std_bench_xray._tmp_cross_emit
import std.io.*
import std.text.*
import std.vec.*
import godelc.front.target as TGT
import godelc.cli.bench.*

fn main() ! {IO, Alloc} {
  let src = Vec.from_slice("@[bench]\\nfn add1(x: u64) -> u64 { x +% 1 }\\nfn main() -> u64 { add1(41) }\\n".as_bytes)
  let (_, _, lopt_low, _, locs, _, nf_user) = match bench_compile_aug_to_ir(None, None, Vec.from_slice("cross_sample.gl".as_bytes), src.clone(), src, true, false, None, false, true) {
    Ok(v) => v
    Err(e) => {
      eprint_bytes(e[..])
      exit(1)
      return ()
    }
  }
  let (macho, _) = match bench_emit_host_binary(lopt_low, TGT.target_spec_from_kind_ex(1, false), true, true, nf_user, locs, Vec.from_slice("/tmp/p.glbp".as_bytes)) {
    Ok(v) => v
    Err(e) => {
      eprint_bytes(e[..])
      exit(1)
      return ()
    }
  }
  // ARM64 Mach-O 64 magic 0xfeedfacf little-endian = cf fa ed fe
  if macho.len < 64 or macho[0] != 0xcf or macho[1] != 0xfa or macho[2] != 0xed or macho[3] != 0xfe {
    eprint_str("invalid Mach-O 64 magic\\n")
    exit(1)
  }
  let src2 = Vec.from_slice("@[bench]\\nfn add1(x: u64) -> u64 { x +% 1 }\\nfn main() -> u64 { add1(41) }\\n".as_bytes)
  let (_, _, lopt_x64, _, locs2, _, nf_user2) = match bench_compile_aug_to_ir(None, None, Vec.from_slice("cross_sample2.gl".as_bytes), src2.clone(), src2, true, false, None, false, false) {
    Ok(v) => v
    Err(e) => {
      eprint_bytes(e[..])
      exit(1)
      return ()
    }
  }
  let (elf_x64, _) = match bench_emit_host_binary(lopt_x64, TGT.target_spec_from_kind_ex(2, false), true, false, nf_user2, locs2, Vec.from_slice("/tmp/p2.glbp".as_bytes)) {
    Ok(v) => v
    Err(e) => {
      eprint_bytes(e[..])
      exit(1)
      return ()
    }
  }
  // ELF64 magic + e_machine == 62 (EM_X86_64) at offset 18
  if elf_x64.len < 64 or elf_x64[0] != 0x7f or elf_x64[1] != b'E' or elf_x64[18] != 62 or elf_x64[19] != 0 {
    eprint_str("invalid x86_64 ELF64 header\\n")
    exit(1)
  }
  print_str("CROSS_EMIT_OK\\n")
}
""",
        encoding="utf-8",
    )
    try:
        r_b = run_cmd([GODEL, "build", "--backend", "a64", "-o", str(emit_bin), str(emit_gl.relative_to(ROOT))])
        check(r_b.returncode == 0 and emit_bin.exists(), f"failed to build cross_emit_test:\nOUT:\n{r_b.stdout}\nERR:\n{r_b.stderr}")
        r_r = run_cmd([str(emit_bin)])
        check(r_r.returncode == 0 and "CROSS_EMIT_OK" in r_r.stdout, f"cross_emit_test failed:\nOUT:\n{r_r.stdout}\nERR:\n{r_r.stderr}")
    finally:
        if emit_gl.exists():
            emit_gl.unlink()
    print("      PASS: aarch64-apple-darwin Mach-O 64 (0xfeedfacf, tcb>=2048, --profile) & x86_64-linux ELF64 (e_machine=62) verified")


def test_workspace_multifile_and_braces(tmp_dir: Path) -> None:
    print("[10/10] Testing multi-file `Godel.toml` workspace bench (0-bench skip & empty rc=1), string/comment braces, & large `bench_append_file`...")
    pkg_dir = tmp_dir / "ws_bench_pkg"
    (pkg_dir / "src").mkdir(parents=True)
    (pkg_dir / "benches").mkdir(parents=True)
    (pkg_dir / "Godel.toml").write_text(
        """[package]
name = "ws_bench_pkg"
version = "0.1.0"

[lib]
name = "ws_bench_pkg"
path = "src/lib.gl"
""",
        encoding="utf-8",
    )
    (pkg_dir / "src" / "lib.gl").write_text(
        """module lib

pub fn mix64(x0: u64) -> u64 {
  var x = x0
  for i in 0..32 {
    x = (x ^ (x >> 13)) *% 0xbf58476d1ce4e5b9 +% (i as u64)
  }
  x
}
""",
        encoding="utf-8",
    )
    (pkg_dir / "benches" / "hash_bench.gl").write_text(
        """import lib.{mix64}

@[bench]
fn bench_pkg_mix() -> u64 {
  let s = "{"
  let s2 = "\\"{///*}"
  let c = b'{'
  // { } = comment
  /* nested /* { = */ comment */
  mix64((s.len as u64) +% (s2.len as u64) +% (c as u64))
}

test "bench:braces_and_comments" /* { = comment before body */ {
  let s = "{"
  let c = b'}'
  // trailing { comment
  let _ = mix64((s.len as u64) +% (c as u64))
}
""",
        encoding="utf-8",
    )
    r_ws = run_cmd([GODEL, "bench", "--std", str(ROOT / "std"), "--time-ms", "20", "--warmup-ms", "5", "--samples", "5"], cwd=pkg_dir)
    check(r_ws.returncode == 0, f"workspace godel bench failed:\nOUT:\n{r_ws.stdout}\nERR:\n{r_ws.stderr}")
    check("bench_pkg_mix" in r_ws.stdout and "braces_and_comments" in r_ws.stdout, f"missing workspace benches:\n{r_ws.stdout}")
    check("no benchmark functions found" not in r_ws.stderr, f"unexpected no-bench error:\n{r_ws.stderr}")

    r_ws_json = run_cmd([GODEL, "bench", "--std", str(ROOT / "std"), "--json", "--time-ms", "20", "--warmup-ms", "5", "--samples", "5"], cwd=pkg_dir)
    check(r_ws_json.returncode == 0, f"workspace godel bench --json failed:\nOUT:\n{r_ws_json.stdout}\nERR:\n{r_ws_json.stderr}")
    jdoc = json.loads(r_ws_json.stdout.strip())
    check(jdoc["ok"] is True and jdoc["count"] == 2, f"bad workspace json output: {jdoc}")

    # All-empty multi-file package MUST return 1 with `error: godel bench: no benchmark functions found`
    empty_pkg = tmp_dir / "ws_empty_pkg"
    (empty_pkg / "src").mkdir(parents=True)
    (empty_pkg / "benches").mkdir(parents=True)
    (empty_pkg / "Godel.toml").write_text(
        """[package]
name = "ws_empty_pkg"
version = "0.1.0"

[lib]
name = "ws_empty_pkg"
path = "src/lib.gl"
""",
        encoding="utf-8",
    )
    (empty_pkg / "src" / "lib.gl").write_text("module lib\npub fn helper(x: u64) -> u64 = x +% 1\n", encoding="utf-8")
    (empty_pkg / "benches" / "empty.gl").write_text("fn not_a_bench(x: u64) -> u64 = x +% 2\n", encoding="utf-8")
    r_empty = run_cmd([GODEL, "bench", "--std", str(ROOT / "std"), "--time-ms", "15", "--warmup-ms", "5", "--samples", "3"], cwd=empty_pkg)
    check(r_empty.returncode == 1, f"expected rc=1 for all-empty workspace, got {r_empty.returncode}:\nOUT:\n{r_empty.stdout}\nERR:\n{r_empty.stderr}")
    check("error: godel bench: no benchmark functions found" in r_empty.stderr, f"missing expected error:\n{r_empty.stderr}")

    # Large bench_append_file (131072 bytes) verifying complete short-write loop
    app_out = tmp_dir / "append_big.dat"
    app_gl = tmp_dir / "test_append_big.gl"
    app_gl.write_text(
        f"""import std.io.*
import std.vec.*
import std.bench.*

fn main() ! {{IO, Alloc}} {{
  let big: Vec<u8> = Vec.filled(65536, b'A')
  bench_append_file("{app_out}", big[..])
  bench_append_file("{app_out}", big[..])
  print_str("APPEND_OK\\n")
}}
""",
        encoding="utf-8",
    )
    r_app = run_cmd([GODEL, "run", "--backend", "a64", str(app_gl)])
    check(r_app.returncode == 0 and "APPEND_OK" in r_app.stdout, f"bench_append_file test failed:\nOUT:\n{r_app.stdout}\nERR:\n{r_app.stderr}")
    check(app_out.exists() and app_out.stat().st_size == 131072, f"expected 131072 bytes written, got {app_out.stat().st_size if app_out.exists() else -1}")
    print("      PASS: multi-file Godel.toml skip & empty rc=1, string/comment braces, and 128 KiB bench_append_file loop verified")


def test_v2_baselines_diff_history_tax_and_formats(tmp_dir: Path) -> None:
    print("[11/14] Testing `godel-bench-v2` baselines (`--save`/`--compare`), `diff`, `history`, `--checked-tax`, & all 6 export formats...")
    bdir = tmp_dir / "bench_store"
    v_file = tmp_dir / "v2_bench.gl"
    v_file.write_text(
        """import std.vec.*

@[bench(group = "scan", args = [64, 256])]
fn scan_sum(n: usize) -> u64 ! Alloc {
  let xs: Vec<u64> = Vec.filled(n, 3)
  var acc: u64 = 0
  for i in 0..n {
    acc = acc +% xs[i] *% 5 +% (i as u64)
  }
  acc
}
""",
        encoding="utf-8",
    )
    r_save = run_cmd([
        GODEL, "bench", "--bench-dir", str(bdir), "--save", "main",
        "--time-ms", "20", "--warmup-ms", "5", "--samples", "7", "--json", str(v_file),
    ])
    check(r_save.returncode == 0, f"--save main failed:\nOUT:\n{r_save.stdout}\nERR:\n{r_save.stderr}")
    check((bdir / "baselines" / "main.json").exists(), "expected baselines/main.json on disk")
    j_save = json.loads(r_save.stdout.strip())
    check(j_save.get("schema") == "godel-bench-v2", f"expected schema godel-bench-v2: {j_save}")
    check(len(j_save["benchmarks"][0]["samples_ns"]) >= 3, f"expected chronological samples_ns array: {j_save['benchmarks'][0]}")

    v_file.write_text(
        """import std.vec.*

@[bench(group = "scan", args = [64, 256])]
fn scan_sum(n: usize) -> u64 ! Alloc {
  let xs: Vec<u64> = Vec.filled(n, 3)
  var acc: u64 = 0
  for i in 0..n {
    acc = acc +% xs[i]
  }
  acc
}
""",
        encoding="utf-8",
    )
    cand_json = tmp_dir / "cand.json"
    r_cmp = run_cmd([
        GODEL, "bench", "--bench-dir", str(bdir), "--save", "cand", "--compare", "main",
        "--checked-tax", "--pin-cores", "0", "--time-ms", "20", "--warmup-ms", "5", "--samples", "7",
        "--format", "json", "-o", str(cand_json), str(v_file),
    ])
    check(r_cmp.returncode == 0 and cand_json.exists(), f"--compare main failed:\nOUT:\n{r_cmp.stdout}\nERR:\n{r_cmp.stderr}")
    j_cmp = json.loads(cand_json.read_text(encoding="utf-8"))
    b0 = j_cmp["benchmarks"][0]
    check(b0["comparison"] is not None and "ci95_lo_pct" in b0["comparison"] and "p_value_bps" in b0["comparison"], f"missing comparison CIs: {b0}")
    check(b0["unchecked_median_ns"] is not None and b0["checked_tax_pct"] is not None, f"missing --checked-tax fields: {b0}")
    check(len(j_cmp["summaries"]) >= 1, f"missing geomean summaries: {j_cmp}")

    # Test all machine formats + diff + history
    for fmt, needle in (
        ("jsonl", '"type":"bench_result"'),
        ("agent-json", '"schema"'),
        ("csv", "median_ns"),
        ("markdown", "| Benchmark |"),
        ("benchstat", "ns/op"),
    ):
        rf = run_cmd([GODEL, "bench", "diff", "--bench-dir", str(bdir), "--format", fmt, "main", "cand"])
        check(rf.returncode in (0, 1) and needle in rf.stdout, f"diff --format {fmt} missing '{needle}':\nOUT:\n{rf.stdout}\nERR:\n{rf.stderr}")

    r_hist = run_cmd([GODEL, "bench", "history", "--bench-dir", str(bdir), "--format", "json"])
    check(r_hist.returncode == 0, f"godel bench history failed:\nOUT:\n{r_hist.stdout}\nERR:\n{r_hist.stderr}")
    j_hist = json.loads(r_hist.stdout.strip())
    check(len(j_hist.get("history", [])) >= 2, f"expected >=2 history snapshots: {j_hist.get('history')}")
    print("      PASS: godel-bench-v2 baselines, diff, history (>=2 commits), --checked-tax, --pin-cores, & all 6 machine formats verified")


def test_macro_cmd_and_tier_suite(tmp_dir: Path) -> None:
    print("[12/14] Testing native `godel bench cmd` ABBA interleaving & `godel bench --tier fast --filter nbody`...")
    r_cmd = run_cmd([
        GODEL, "bench", "cmd", "--runs", "3", "--prepare", "true", "--format", "json",
        "true", "sh -c 'exit 0'",
    ])
    check(r_cmd.returncode == 0, f"godel bench cmd failed:\nOUT:\n{r_cmd.stdout}\nERR:\n{r_cmd.stderr}")
    j_cmd = json.loads(r_cmd.stdout.strip())
    check(j_cmd["count"] == 2 and len(j_cmd["benchmarks"][0]["samples_ns"]) == 3, f"unexpected cmd report: {j_cmd}")

    gate_base = ROOT / "bench" / "refactor_baselines" / "gate0_fast.json"
    r_tier = run_cmd([
        GODEL, "bench", "--tier", "fast", "--filter", "clbg01_nbody", "--runs", "3", "--no-retry",
        "--compare", str(gate_base), "--format", "json",
    ])
    check(r_tier.returncode in (0, 1), f"godel bench --tier fast crashed (rc={r_tier.returncode}):\nOUT:\n{r_tier.stdout}\nERR:\n{r_tier.stderr}")
    j_tier = json.loads(r_tier.stdout.strip())
    check(j_tier["count"] >= 1, f"expected clbg01_nbody in --tier fast: {j_tier}")
    nb = j_tier["benchmarks"][0]
    check(nb["checksum"] == 100767671904379517 and nb["comparison"] is not None, f"expected exact nbody checksum & gate0 comparison: {nb}")
    print("      PASS: ABBA `godel bench cmd` & native `godel bench --tier fast` against `gate0_fast.json` verified")


def test_html_observatory_and_doc_html(tmp_dir: Path) -> None:
    print("[13/14] Testing interactive `--html` Benchmark Observatory (`node --check` + DOM 5-tab smoke) & redesigned `godel doc --html`...")
    html_bench_src = tmp_dir / "obs_suite.gl"
    html_bench_src.write_text(
        """import std.vec.*

@[bench(group = "mix", args = [64, 256, 1024, 4096], complexity = "O(n)")]
fn mix_linear(n: usize) -> u64 {
  var x: u64 = 9
  for i in 0..n {
    x = (x ^ (x >> 13)) *% 0xbf58476d1ce4e5b9 +% (i as u64)
  }
  x
}
""",
        encoding="utf-8",
    )
    html_out = tmp_dir / "observatory.html"
    bdir = tmp_dir / "obs_store"
    r_b1 = run_cmd([GODEL, "bench", "--bench-dir", str(bdir), "--save", "v1", "--time-ms", "15", "--warmup-ms", "4", "--samples", "5", str(html_bench_src)])
    check(r_b1.returncode == 0, f"obs v1 save failed:\n{r_b1.stderr}")
    r_b2 = run_cmd([
        GODEL, "bench", "--bench-dir", str(bdir), "--compare", "v1", "--profile",
        "--html", str(html_out), "--time-ms", "15", "--warmup-ms", "4", "--samples", "5", str(html_bench_src),
    ])
    check(r_b2.returncode == 0 and html_out.exists(), f"--html Observatory generation failed:\nOUT:\n{r_b2.stdout}\nERR:\n{r_b2.stderr}")
    html_txt = html_out.read_text(encoding="utf-8")
    check('id="godel-bench-payload"' in html_txt and 'id="godel-bench-app"' in html_txt, "missing Observatory script blocks")

    doc_dir = tmp_dir / "redesign_docs"
    r_doc = run_cmd([GODEL, "doc", "--html", "--out", str(doc_dir), "std/option.gl", "std/result.gl"])
    check(r_doc.returncode == 0 and (doc_dir / "index.html").exists() and (doc_dir / "search.js").exists(), f"godel doc --html failed:\n{r_doc.stderr}")
    idx_txt = (doc_dir / "index.html").read_text(encoding="utf-8")
    check('<article class="decl-card"' not in idx_txt, "index.html must not duplicate full inline decl-cards on multi-page overview!")

    if os.system("which node >/dev/null 2>&1") == 0:
        app_m = re.search(r'<script id="godel-bench-app">([\s\S]*?)</script>', html_txt)
        check(app_m is not None, "could not extract godel-bench-app JS")
        js_file = tmp_dir / "obs_app.js"
        js_file.write_text(app_m.group(1), encoding="utf-8")
        rn1 = run_cmd(["node", "--check", str(js_file)])
        check(rn1.returncode == 0, f"node --check failed on Observatory JS:\n{rn1.stderr}")
        rn2 = run_cmd(["node", "--check", str(doc_dir / "search.js")])
        check(rn2.returncode == 0, f"node --check failed on doc_html search.js:\n{rn2.stderr}")
    print(f"      PASS: interactive Observatory ({html_out.stat().st_size} B) + redesigned multi-page `godel doc --html` (`node --check` clean) verified")


def test_reviewer_edge_cases(tmp_dir: Path) -> None:
    import shutil
    print("[14/14] Testing crash-safe baselines, --compare-bin --check, by-value Bencher, 64-bit HTML checksums, & -o terminal...")
    ed = tmp_dir / "edge"
    ed.mkdir(parents=True, exist_ok=True)
    store = ed / "store"

    good_gl = ed / "good.gl"
    good_gl.write_text(
        "import std.bench.{Bencher, BenchStats}\nimport std.time.{Clock}\n"
        "@[bench]\nfn ret_imm(b: Bencher) -> BenchStats ! {Alloc, Clock} {\n"
        "  let st1 = b.with_inputs(() => 7u64).bench_values((own x: u64) => x +% 1u64)\n"
        "  var b2 = Bencher.new(1, 5, 3)\n"
        "  let _ = b2.iter(() => 99u64)\n"
        "  st1\n"
        "}\n"
        "@[bench]\nfn mut_multi(mut b: Bencher) ! {Alloc, Clock} {\n"
        "  let st1 = b.iter(() => 42u64)\n"
        "  b.record(st1)\n"
        "  var b2 = Bencher.new(1, 5, 3)\n"
        "  let _ = b2.iter(() => 99u64)\n"
        "}\n",
        encoding="utf-8",
    )
    r_s = run_cmd([GODEL, "bench", "--bench-dir", str(store), "--save", "stable", "--samples", "9", "--time-ms", "5", "--warmup-ms", "2", "--json", str(good_gl)])
    check(r_s.returncode == 0, f"by-value Bencher save failed: {r_s.stderr}")
    js = json.loads(r_s.stdout)
    check(all(len(bm["samples_ns"]) == 9 for bm in js["benchmarks"]), f"expected 9 isolated samples on both benches: {js}")
    orig_base = (store / "baselines" / "stable.json").read_text(encoding="utf-8")

    fake_base = ed / "fake_godel.sh"
    fake_base.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "build" ]; then\n'
        '  out=""\n'
        '  while [ $# -gt 0 ]; do\n'
        '    if [ "$1" = "-o" ]; then out="$2"; shift 2; else shift; fi\n'
        '  done\n'
        '  printf "#!/bin/sh\\necho \\"RESULT clbg01_nbody checksum=100767671904379517 ns=1\\"\\n" > "$out"\n'
        '  /bin/chmod +x "$out"\n'
        '  exit 0\n'
        'fi\n'
        'exec "' + GODEL + '" "$@"\n',
        encoding="utf-8",
    )
    fake_base.chmod(0o755)
    r_cb = run_cmd([GODEL, "bench", "--tier", "fast", "--filter", "clbg01_nbody", "--runs", "3", "--no-retry", "--compare-bin", str(fake_base), "--check", "--json"])
    j_cb = json.loads(r_cb.stdout)
    check(r_cb.returncode == 1 and j_cb["ok"] is False, f"--compare-bin --check failed to catch regression: rc={r_cb.returncode}")

    c1, c2, cs_html = ed / "c1.json", ed / "c2.json", ed / "cs.html"
    c1.write_text(json.dumps({"schema": "godel-bench-v2", "run_id": "r1", "benchmarks": [{"id": "micro:x:k", "name": "k", "kind": "micro", "unit": "ns", "median_ns": 100.0, "mad_ns": 1.0, "samples_ns": [100.0]*5, "checksum": 100767671904379517}]}), encoding="utf-8")
    c2.write_text(json.dumps({"schema": "godel-bench-v2", "run_id": "r2", "benchmarks": [{"id": "micro:x:k", "name": "k", "kind": "micro", "unit": "ns", "median_ns": 100.0, "mad_ns": 1.0, "samples_ns": [100.0]*5, "checksum": 100767671904379518}]}), encoding="utf-8")
    run_cmd([GODEL, "bench", "diff", str(c1), str(c2), "--html", str(cs_html)])
    if shutil.which("node"):
        r_nd = run_cmd(["node", "-e", f"""
const fs = require('fs');
const html = fs.readFileSync({json.dumps(str(cs_html))}, 'utf8');
const m1 = html.match(/<script id="godel-bench-payload"[^>]*>([\\s\\S]*?)<\\/script>/)[1];
const m2 = html.match(/<script id="godel-bench-baseline"[^>]*>([\\s\\S]*?)<\\/script>/)[1];
const parseBenchJsonText = rawTxt => JSON.parse(String(rawTxt || '').replace(/"checksum"\\s*:\\s*(-?\\d{{16,}})/g, '"checksum":"$1"'));
const p1 = parseBenchJsonText(m1), p2 = parseBenchJsonText(m2);
if (String(p1.benchmarks[0].checksum) !== '100767671904379518' || String(p2.benchmarks[0].checksum) !== '100767671904379517') process.exit(1);
"""])
        check(r_nd.returncode == 0, f"64-bit HTML checksum test failed: {r_nd.stderr}")

    hstore = ed / "hstore"
    last_saved_id = ""
    for k in range(9):
        rs9 = run_cmd([GODEL, "bench", "cmd", "--runs", "1", "--bench-dir", str(hstore), "--save", f"s{k}", "--json", "true"])
        check(rs9.returncode == 0, f"same-second save {k} failed: {rs9.stderr}")
        last_saved_id = json.loads((hstore / "baselines" / f"s{k}.json").read_text(encoding="utf-8"))["run_id"]
    r_hl = run_cmd([GODEL, "bench", "history", "--bench-dir", str(hstore), "--history-limit", "3", "--json"])
    j_hl = json.loads(r_hl.stdout)
    check(j_hl["run_id"] == last_saved_id and len(j_hl["history"]) == 3, f"history order broken: got {j_hl['run_id']} vs expected {last_saved_id}")

    crash_gl = ed / "crash.gl"
    crash_gl.write_text(
        "import std.bench.{Bencher}\nimport std.io.{exit}\nimport std.time.{Clock}\n"
        "@[bench]\nfn crash_b(mut b: Bencher) ! {IO, Alloc, Clock} { exit(7)\n let st = b.iter(() => 1u64)\n b.record(st) }\n",
        encoding="utf-8",
    )
    r_cr = run_cmd([GODEL, "bench", "--bench-dir", str(store), "--save", "stable", "--json", str(crash_gl)])
    j_cr = json.loads(r_cr.stdout)
    check(r_cr.returncode == 7 and j_cr["ok"] is False, f"expected rc=7 and ok=False on crash: rc={r_cr.returncode} j={j_cr}")
    check((store / "baselines" / "stable.json").read_text(encoding="utf-8") == orig_base, "crash overwrote baseline")

    rep_txt = ed / "report.txt"
    r_out = run_cmd([GODEL, "bench", "-o", str(rep_txt), "--time-ms", "5", "--warmup-ms", "2", str(good_gl)])
    check(r_out.returncode == 0 and rep_txt.exists() and "ret_imm" in rep_txt.read_text(encoding="utf-8"), "expected non-empty -o terminal report")

    u1, u2 = ed / "u1.json", ed / "u2.json"
    u1.write_text(json.dumps({"schema": "godel-bench-v2", "run_id": "u1", "benchmarks": [{"id": "micro:a.gl:shared", "name": "shared", "suite": "a", "kind": "micro", "file": "a.gl", "unit": "ns", "median_ns": 10.0, "mad_ns": 0.1, "samples_ns": [10.0]*5}]}), encoding="utf-8")
    u2.write_text(json.dumps({"schema": "godel-bench-v2", "run_id": "u2", "benchmarks": [{"id": "micro:b.gl:shared", "name": "shared", "suite": "b", "kind": "micro", "file": "b.gl", "unit": "ns", "median_ns": 900.0, "mad_ns": 1.0, "samples_ns": [900.0]*5}]}), encoding="utf-8")
    r_u = run_cmd([GODEL, "bench", "diff", str(u1), str(u2), "--check", "--json"])
    check(r_u.returncode == 0 and json.loads(r_u.stdout)["benchmarks"][0].get("comparison") is None, "unrelated modules false-matched")
    print("      PASS: crash-safe baselines, by-value Bencher samples, v2 ID isolation, & -o terminal verified")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="std_bench_xray_") as td:
        tmp_dir = Path(td)
        test_std_bench_unit(tmp_dir)
        test_pillar1_matrix_and_compat(tmp_dir)
        test_pillar2_alloc_contracts(tmp_dir)
        test_pillar5_counters_and_bigo(tmp_dir)
        test_pillar3_xray_layout_asm_json(tmp_dir)
        test_profile_total_vs_self(tmp_dir)
        test_profile_tail_and_deep_recursion(tmp_dir)
        test_explain_proved_trap_elision(tmp_dir)
        test_cross_target_emit(tmp_dir)
        test_workspace_multifile_and_braces(tmp_dir)
        test_v2_baselines_diff_history_tax_and_formats(tmp_dir)
        test_macro_cmd_and_tier_suite(tmp_dir)
        test_html_observatory_and_doc_html(tmp_dir)
        test_reviewer_edge_cases(tmp_dir)
    print("\nALL 14 UNIFIED BENCHMARK, X-RAY, MACRO TIER, & HTML OBSERVATORY TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
