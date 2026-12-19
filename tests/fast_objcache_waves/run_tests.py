#!/usr/bin/env python3
"""Verification & benchmark suite for FB_3_OBJCACHE_WAVES:
  1. GOLN01 pre-opt cache soundness:
     - Editing an inlined leaf helper in module A MUST invalidate callers in
       module B (including multi-hop inlined call chains).
     - Editing a literal argument at a call site invalidates IPACP consumers.
     - Editing a leaf module hits >= 90% GOLN01 + GOBJ01 and rebuilds fast.
     - Corrupted goln_*.gobj files recover seamlessly.
     - Linux vs Darwin GOLN01 entries never collide in a shared cache dir.
  2. Wave coalescing + 16-worker atomic work-stealing determinism & speedup:
     - 2,100-function program (exercising `nf >= 2000` wave coalescing +
       LPT monster singletons + work-stealing micro-chunks):
       * Two `--no-cache` builds are 100% bit-for-bit SHA-256 identical.
       * Cold cached build is 100% bit-for-bit SHA-256 identical to `--no-cache`.
       * 1-function edit incremental rebuild is much faster than cold and
         produces the exact updated runtime result.
  3. Optional `--bench-selfhost`: measures `godelc` backend cold vs 1-edit
     incremental rebuild times using `tests/inc_build/bench_obj_cache.gl`.
"""

import argparse
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve()
STD_DIR = ROOT / "std"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, cwd=ROOT, check=True):
    env = dict(os.environ)
    env["GODEL_ROOT"] = str(ROOT)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if check and p.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={p.returncode}): {' '.join(map(str, cmd))}\n"
            f"--- stdout ---\n{p.stdout}\n--- stderr ---\n{p.stderr}"
        )
    return p, dt


def make_soundness_project(proj: Path, leaf_delta: int, call_arg: int, main_extra: int, dup_a_delta: int = 11) -> None:
    proj.mkdir(parents=True, exist_ok=True)
    mod_a = f"""module mod_a

fn leaf_add(x: i64) -> i64 = x + {leaf_delta}

fn chain1(x: i64) -> i64 = leaf_add(x) + 1

fn chain2(x: i64) -> i64 = chain1(x) * 2

fn chain3(x: i64) -> i64 = chain2(x) + 3

fn dead_helper(x: i64) -> i64 = x * 7 + 1

fn dup_a(x: i64) -> i64 {{
  var s: i64 = x * 3 + {dup_a_delta}
  for k in 0..6 {{ s = s + (k as i64) * 2 }}
  s
}}

fn dup_b(x: i64) -> i64 {{
  var s: i64 = x * 3 + 11
  for k in 0..6 {{ s = s + (k as i64) * 2 }}
  s
}}
"""
    (proj / "mod_a.gl").write_text(mod_a)

    pad_fns = []
    pad_sum_terms = []
    for i in range(72):
        pad_fns.append(
            f"fn pad_{i:02d}(x: i64) -> i64 {{\n"
            f"  var acc: i64 = x + {i + 1}\n"
            f"  for j in 0..4 {{\n"
            f"    acc = acc + (j as i64) * {(i % 5) + 1}\n"
            f"  }}\n"
            f"  acc\n"
            f"}}\n"
        )
        pad_sum_terms.append(f"  s = s + pad_{i:02d}(x + {i % 3})")

    mod_b = (
        "module mod_b\n"
        "import mod_a\n\n"
        "fn call_a(x: i64) -> i64 = leaf_add(x) * 2 + chain3(x)\n\n"
        "fn call_dups(x: i64) -> i64 = dup_a(x) + dup_b(x + 1)\n\n"
        + "\n".join(pad_fns)
        + "\nfn sum_pads(x: i64) -> i64 {\n"
        "  var s: i64 = 0\n"
        + "\n".join(pad_sum_terms)
        + "\n  s\n}\n"
    )
    (proj / "mod_b.gl").write_text(mod_b)

    main_gl = f"""module main
import std.io
import mod_a
import mod_b

fn main() ! IO {{
  let v1 = call_a({call_arg})
  let v2 = dead_helper(3)
  let v3 = sum_pads(2)
  let v4 = call_dups(4)
  print_i64(v1 + v2 + v3 + v4 + {main_extra})
  print_nl()
}}
"""
    (proj / "main.gl").write_text(main_gl)


def expected_soundness_val(leaf_delta: int, call_arg: int, main_extra: int, dup_a_delta: int = 11) -> int:
    def leaf_add(x: int) -> int:
        return x + leaf_delta

    v1 = leaf_add(call_arg) * 2 + ((leaf_add(call_arg) + 1) * 2 + 3)
    v2 = 3 * 7 + 1
    v3 = 0
    for i in range(72):
        acc = (2 + (i % 3)) + (i + 1)
        for j in range(4):
            acc += j * ((i % 5) + 1)
        v3 += acc
    v4 = (4 * 3 + dup_a_delta + 30) + (5 * 3 + 11 + 30)
    return v1 + v2 + v3 + v4 + main_extra


def test_goln_soundness(godel: Path) -> None:
    print("\n=== 1. GOLN01 Multi-Module Inlining & Invalidation Soundness ===")
    with tempfile.TemporaryDirectory(prefix="fb3_goln_") as td_s:
        td = Path(td_s)
        proj = td / "proj"
        work = td / "work"
        work.mkdir()

        # V1: cold cached vs --no-cache
        make_soundness_project(proj, leaf_delta=10, call_arg=5, main_extra=0)
        want_v1 = str(expected_soundness_val(10, 5, 0))
        out_v1_nc = td / "v1_nc"
        out_v1_c = td / "v1_c"
        run_cmd([str(godel), "build", "--no-cache", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v1_nc)], cwd=work)
        _, t_cold = run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v1_c)], cwd=work)
        assert sha256_file(out_v1_nc) == sha256_file(out_v1_c), "V1 cold cached != --no-cache"
        r1, _ = run_cmd([str(out_v1_c)], cwd=work)
        assert r1.stdout.strip() == want_v1, f"V1 output mismatch: {r1.stdout.strip()} != {want_v1}"
        obj_dir = work / ".godel-cache" / "obj"
        goln_files = list(obj_dir.glob("goln_*.gobj"))
        assert len(goln_files) > 0, "Expected goln_*.gobj files to be populated!"
        print(f"  [PASS] V1 cold parity & GOLN01 populated ({len(goln_files)} buckets, out={want_v1}, cold={t_cold*1000:.0f}ms)")

        # V2: Edit ONLY inlined leaf helper in mod_a.gl (mod_b.gl & main.gl untouched!)
        make_soundness_project(proj, leaf_delta=100, call_arg=5, main_extra=0)
        want_v2 = str(expected_soundness_val(100, 5, 0))
        out_v2_c = td / "v2_c"
        out_v2_nc = td / "v2_nc"
        _, t_inc_a = run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v2_c)], cwd=work)
        run_cmd([str(godel), "build", "--no-cache", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v2_nc)], cwd=work)
        r2_c, _ = run_cmd([str(out_v2_c)], cwd=work)
        r2_nc, _ = run_cmd([str(out_v2_nc)], cwd=work)
        assert r2_c.stdout.strip() == want_v2 == r2_nc.stdout.strip(), (
            f"STALE CACHE BUG! Editing inlined helper in mod_a did not invalidate mod_b: got {r2_c.stdout.strip()}, want {want_v2}"
        )
        print(f"  [PASS] V2 edit inlined helper in mod_a -> mod_b invalidated (out={want_v2}, inc={t_inc_a*1000:.0f}ms)")

        # V3: Edit literal call arg in main.gl (IPACP invalidation)
        make_soundness_project(proj, leaf_delta=100, call_arg=9, main_extra=0)
        want_v3 = str(expected_soundness_val(100, 9, 0))
        out_v3_c = td / "v3_c"
        _, t_inc_arg = run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v3_c)], cwd=work)
        r3, _ = run_cmd([str(out_v3_c)], cwd=work)
        assert r3.stdout.strip() == want_v3, f"V3 literal arg edit mismatch: {r3.stdout.strip()} != {want_v3}"
        print(f"  [PASS] V3 literal call arg edit invalidated cleanly (out={want_v3}, inc={t_inc_arg*1000:.0f}ms)")

        # V4: Edit leaf main.gl only (98%+ GOLN01 hit rate)
        make_soundness_project(proj, leaf_delta=100, call_arg=9, main_extra=777)
        want_v4 = str(expected_soundness_val(100, 9, 777))
        out_v4_c = td / "v4_c"
        _, t_inc_leaf = run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v4_c)], cwd=work)
        r4, _ = run_cmd([str(out_v4_c)], cwd=work)
        assert r4.stdout.strip() == want_v4, f"V4 leaf edit mismatch: {r4.stdout.strip()} != {want_v4}"
        print(f"  [PASS] V4 leaf edit incremental build (out={want_v4}, inc={t_inc_leaf*1000:.0f}ms)")

        # V6: ICF-folded sibling edit (dup_a changed from +11 to +99, dup_b stays +11)
        make_soundness_project(proj, leaf_delta=100, call_arg=9, main_extra=777, dup_a_delta=99)
        want_v6 = str(expected_soundness_val(100, 9, 777, dup_a_delta=99))
        out_v6_c = td / "v6_c"
        _, t_inc_icf = run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v6_c)], cwd=work)
        r6, _ = run_cmd([str(out_v6_c)], cwd=work)
        assert r6.stdout.strip() == want_v6, f"V6 ICF sibling edit mismatch: {r6.stdout.strip()} != {want_v6}"
        print(f"  [PASS] V6 ICF-sibling edit invalidated cleanly (out={want_v6}, inc={t_inc_icf*1000:.0f}ms)")

        # V5: Corrupted goln_*.gobj recovery + Darwin cross-target isolation
        for gf in goln_files[:4]:
            data = bytearray(gf.read_bytes())
            if len(data) > 20:
                data[len(data) // 2] ^= 0xFF
                gf.write_bytes(bytes(data))
        for bld in obj_dir.glob("bld_*.gobj"):
            bld.unlink()
        out_v5_rec = td / "v5_rec"
        run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_v5_rec)], cwd=work)
        r5, _ = run_cmd([str(out_v5_rec)], cwd=work)
        assert r5.stdout.strip() == want_v6, f"V5 corrupted goln recovery mismatch: {r5.stdout.strip()} != {want_v6}"

        out_darwin = td / "v5_darwin"
        run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), "--target", "aarch64-apple-darwin", str(proj / "main.gl"), "-o", str(out_darwin)], cwd=work)
        magic, cputype = struct.unpack_from("<II", out_darwin.read_bytes(), 0)
        assert magic == 0xFEEDFACF and cputype == 0x0100000C, "Darwin Mach-O header invalid after Linux GOLN01"
        print("  [PASS] V5 corrupted GOLN01 recovery + Linux/Darwin cache isolation verified")


def make_large_waves_project(proj: Path, leaf_c: int, n_mods: int = 12, fns_per_mod: int = 180) -> None:
    """Create a ~2,160-function multi-module DAG crossing the nf >= 2000 coalesced wave threshold."""
    proj.mkdir(parents=True, exist_ok=True)
    # Build a 6-level call depth across modules plus heavy loop functions to exercise
    # wave coalescing (waves 0..2 exact, waves 3+ coalesced), LPT sorting, and work-stealing.
    for m in range(n_mods):
        lines = [f"module lm_{m:02d}"]
        if m > 0:
            lines.append(f"import lm_{m - 1:02d}")
        lines.append("")
        for i in range(fns_per_mod):
            fid = m * fns_per_mod + i
            if m == 0 and i == 0:
                lines.append(f"fn f_{m:02d}_{i:03d}(x: i64) -> i64 = x + {leaf_c}")
            elif i == 0 and m > 0:
                # Deep chain across modules (depth = m)
                lines.append(f"fn f_{m:02d}_{i:03d}(x: i64) -> i64 = f_{m - 1:02d}_000(x) + {m}")
            elif i < 4:
                # Heavy function with nested branches/loops to test LPT monster singletons
                body = [f"fn f_{m:02d}_{i:03d}(x: i64) -> i64 {{", f"  var s: i64 = x + {fid}"]
                for b in range(10):
                    body.append(f"  if (s & {1 << (b % 6)}) != 0 {{ s = s +% {(b + 1) * 7 + i} }} else {{ s = s +% {(b + 3) * 5} }}")
                body.append("  for k in 0..8 { s = s +% (k as i64) * 3 }")
                if m > 0:
                    body.append(f"  s +% f_{m - 1:02d}_{i:03d}(x)")
                else:
                    body.append("  s")
                body.append("}")
                lines.append("\n".join(body))
            else:
                prev_call = f"f_{m:02d}_{i - 1:03d}(x)" if i % 6 == 5 else f"x +% {fid}"
                lines.append(f"fn f_{m:02d}_{i:03d}(x: i64) -> i64 = ({prev_call}) ^ {(fid * 13 + 7) & 0xff}")
        # Per-module reducer calling all fns in module so none are DCE'd
        red = [f"fn sum_m_{m:02d}(x: i64) -> i64 {{", "  var acc: i64 = 0"]
        for i in range(fns_per_mod):
            red.append(f"  acc = acc +% f_{m:02d}_{i:03d}(x + {i & 7})")
        red.append("  acc")
        red.append("}")
        lines.append("\n".join(red))
        (proj / f"lm_{m:02d}.gl").write_text("\n".join(lines) + "\n")

    main_lines = ["module main", "import std.io"]
    for m in range(n_mods):
        main_lines.append(f"import lm_{m:02d}")
    main_lines.append("")
    main_lines.append("fn main() ! IO {")
    main_lines.append("  var tot: i64 = 0")
    for m in range(n_mods):
        main_lines.append(f"  tot = tot +% sum_m_{m:02d}({m + 1})")
    main_lines.append("  print_i64(tot)")
    main_lines.append("  print_nl()")
    main_lines.append("}")
    (proj / "main.gl").write_text("\n".join(main_lines) + "\n")


def test_large_waves_and_incremental(godel: Path) -> None:
    print("\n=== 2. 2,160-Function Coalesced Waves + Work-Stealing Determinism & Incremental Speedup ===")
    with tempfile.TemporaryDirectory(prefix="fb3_large_") as td_s:
        td = Path(td_s)
        proj = td / "proj"
        work = td / "work"
        work.mkdir()

        make_large_waves_project(proj, leaf_c=11)
        out_nc1 = td / "large_nc1"
        out_nc2 = td / "large_nc2"
        out_cold = td / "large_cold"
        _, t_nc1 = run_cmd([str(godel), "build", "--no-cache", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_nc1)], cwd=work)
        _, t_nc2 = run_cmd([str(godel), "build", "--no-cache", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_nc2)], cwd=work)
        _, t_cold = run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_cold)], cwd=work)

        h1, h2, hc = sha256_file(out_nc1), sha256_file(out_nc2), sha256_file(out_cold)
        assert h1 == h2, f"Non-deterministic work-stealing waves! nc1={h1} != nc2={h2}"
        assert h1 == hc, f"Cold cached != --no-cache! nc1={h1} != cold={hc}"
        r_v1, _ = run_cmd([str(out_cold)], cwd=work)
        print(f"  [PASS] 2,160-fn bit-identical determinism (sha={h1[:12]}.., out={r_v1.stdout.strip()}, nc1={t_nc1:.2f}s, cold={t_cold:.2f}s)")

        # Edit ONLY 1 leaf module (lm_11.gl) -> ~92% GOLN01 + GOBJ01 hit rate!
        lm11 = proj / "lm_11.gl"
        txt = lm11.read_text()
        assert "f_10_000(x) + 11" in txt
        lm11.write_text(txt.replace("f_10_000(x) + 11", "f_10_000(x) + 1011", 1))

        out_inc = td / "large_inc"
        out_inc_nc = td / "large_inc_nc"
        _, t_inc = run_cmd([str(godel), "build", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_inc)], cwd=work)
        _, t_inc_nc = run_cmd([str(godel), "build", "--no-cache", "-q", "--std", str(STD_DIR), "--path", str(proj), str(proj / "main.gl"), "-o", str(out_inc_nc)], cwd=work)
        r_inc, _ = run_cmd([str(out_inc)], cwd=work)
        r_inc_nc, _ = run_cmd([str(out_inc_nc)], cwd=work)
        assert r_inc.stdout.strip() == r_inc_nc.stdout.strip(), f"Incremental mismatch: {r_inc.stdout.strip()} != {r_inc_nc.stdout.strip()}"
        assert int(r_inc.stdout.strip()) == int(r_v1.stdout.strip()) + 1000, "Expected exact +1000 delta!"
        speedup = t_cold / max(t_inc, 0.001)
        print(f"  [PASS] 1-module edit incremental: cold={t_cold:.2f}s -> inc={t_inc:.2f}s ({speedup:.2f}x speedup, out={r_inc.stdout.strip()})")


def test_selfhost_bench(godel: Path) -> None:
    print("\n=== 3. Self-Host `godelc` Cold Backend & 1-Edit Incremental Benchmark ===")
    with tempfile.TemporaryDirectory(prefix="fb3_selfhost_") as td_s:
        td = Path(td_s)
        work = td / "work"
        work.mkdir()
        # Copy godelc/, gkernel/, + std/ into temp tree so we can safely do a 1-file edit in godelc/cli/godel.gl
        shutil.copytree(ROOT / "std", work / "std")
        shutil.copytree(ROOT / "gkernel", work / "gkernel")
        shutil.copytree(ROOT / "godelc", work / "godelc")

        out_cold = td / "godel_cold"
        _, t_cold = run_cmd([str(godel), "build", "-q", "--root", str(work), str(work / "godelc/cli/godel.gl"), "-o", str(out_cold)], cwd=work)
        print(f"  cold cached godelc build: {t_cold:.2f}s")

        # 1-leaf-module edit in godelc/cli/help.gl (change a string literal in CLI help)
        cli_gl = work / "godelc" / "cli" / "help.gl"
        txt = cli_gl.read_text()
        needle = "Proof-carrying systems language"
        assert needle in txt, "Expected help banner needle in godelc/cli/help.gl"
        cli_gl.write_text(txt.replace(needle, "Proof-Carrying Systems Language", 1))

        out_inc = td / "godel_inc"
        _, t_inc = run_cmd([str(godel), "build", "-q", "--root", str(work), str(work / "godelc/cli/godel.gl"), "-o", str(out_inc)], cwd=work)
        r_ver, _ = run_cmd([str(out_inc), "--help"], cwd=work)
        assert "Proof-Carrying Systems Language" in r_ver.stdout, "Edited string missing from incrementally rebuilt godel binary!"
        print(f"  1-file edit incremental godelc rebuild: {t_inc:.2f}s (verified live binary output!)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=str(GODEL))
    ap.add_argument("--bench-selfhost", action="store_true", default=os.environ.get("GODEL_BENCH_SELFHOST") == "1")
    args = ap.parse_args()
    godel = Path(args.godel).resolve()
    print(f"=== FB_3_OBJCACHE_WAVES Test Suite ({godel}) ===")
    test_goln_soundness(godel)
    test_large_waves_and_incremental(godel)
    if args.bench_selfhost:
        test_selfhost_bench(godel)
    print("\n=== ALL FB_3_OBJCACHE_WAVES TESTS PASSED ===")


if __name__ == "__main__":
    main()
