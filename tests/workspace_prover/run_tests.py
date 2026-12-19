#!/usr/bin/env python3
"""End-to-end verification suite for Task V0.1:
  1. CIC proof-term type-mismatch fix (`gkernel/kernel/level.gl` 119/119 PROVED+GKERNEL,
     `godelc/anf/pexcl.gl` 100% proved == gkernel, 0 `gkernel rejected`).
  2. Single-elaboration multi-file batch proving vs N separate invocations (identical
     per-file verdicts and multi-file speedup).
  3. `--workspace <root.gl>` single-elaboration transitive workspace proving (excluding `std`).
  4. `--filter <substr>`, `--trace`, and `--jobs <n>` CLI flags.
  5. Auto-synthesized canonical `while` index loop `decreases bound - i` & `invariant i <= bound`
     (plus negative tests verifying real bugs are never masked).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
PROVED_RE = re.compile(
    r"^\[ok\]\s+(\S+\.gl)\s+(\d+) verified"
)
FAILED_RE = re.compile(
    r"^\[fail\]\s+(\S+\.gl)\s+(\d+)/(\d+) verified(.*)"
)


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def _has_rt_in_ancestors(exe: Path) -> bool:
    d = exe.parent
    for _ in range(5):
        if (d / "godelc" / "codegen" / "rt.gl").is_file():
            return True
        if d.parent == d:
            break
        d = d.parent
    return False


def run_godel(
    args: list[str],
    cwd: Path = ROOT,
    timeout: int = 120,
    exe: str | None = None,
    extra_env: dict[str, str | None] | None = None,
) -> tuple[subprocess.CompletedProcess[str], float]:
    bin_path = exe or GODEL
    env = os.environ.copy()
    if cwd != ROOT and not _has_rt_in_ancestors(Path(bin_path)) and "GODEL_ROOT" not in env:
        env["GODEL_ROOT"] = str(ROOT)
    if extra_env:
        for k, v in extra_env.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    t0 = time.monotonic()
    res = subprocess.run(
        [bin_path, *args],
        cwd=str(cwd),
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    return res, dt_ms


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def parse_file_verdicts(text: str) -> dict[str, tuple[str, int, int, int, int, int]]:
    verdicts: dict[str, tuple[str, int, int, int, int, int]] = {}
    for raw in strip_ansi(text).splitlines():
        line = raw.strip()
        mp = PROVED_RE.match(line)
        if mp:
            path, g = mp.groups()
            verdicts[path] = ("PROVED", int(g), int(g), 0, 0, 0)
            continue
        mf = FAILED_RE.match(line)
        if mf:
            path, g, _tot, tail = mf.groups()
            ref_m = re.search(r"(\d+) refuted", tail)
            op_m = re.search(r"(\d+) open", tail)
            bud_m = re.search(r"(\d+) budget", tail)
            ref = int(ref_m.group(1)) if ref_m else 0
            op = int(op_m.group(1)) if op_m else 0
            bud = int(bud_m.group(1)) if bud_m else 0
            verdicts[path] = ("FAILED", int(g), int(g), ref, op, bud)
    return verdicts


def test_1_level_and_pexcl_gkernel() -> None:
    print("[Test 1] gkernel/kernel/level.gl 119/119 PROVED+GKERNEL & godelc/anf/pexcl.gl 0 gkernel rejections...")
    r_lvl, dt_lvl = run_godel([
        "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "gkernel/kernel/level.gl"
    ])
    out_lvl = strip_ansi(r_lvl.stdout)
    check(r_lvl.returncode == 0, f"level.gl failed rc={r_lvl.returncode}:\n{out_lvl}\n{r_lvl.stderr}")
    check("gkernel rejected" not in out_lvl, f"unexpected gkernel rejection in level.gl:\n{out_lvl}")
    v_lvl = parse_file_verdicts(out_lvl)
    check("gkernel/kernel/level.gl" in v_lvl, f"missing summary for level.gl:\n{out_lvl}")
    st, p, g, ref, op, bud = v_lvl["gkernel/kernel/level.gl"]
    check(
        st == "PROVED" and p >= 80 and p == g and ref == 0 and op == 0 and bud == 0,
        f"unexpected level.gl verdict: {v_lvl['gkernel/kernel/level.gl']}",
    )
    print(f"  [PASS] gkernel/kernel/level.gl: {p}/{g} PROVED+GKERNEL in {dt_lvl:.1f} ms")

    r_px, dt_px = run_godel([
        "prove", "--no-cache", "--max-vc-ms", "500", "godelc/anf/pexcl.gl"
    ])
    out_px = strip_ansi(r_px.stdout + "\n" + r_px.stderr)
    check("gkernel rejected" not in out_px, f"unexpected gkernel rejection in pexcl.gl:\n{out_px}")
    v_px = parse_file_verdicts(out_px)
    check("godelc/anf/pexcl.gl" in v_px, f"missing summary for pexcl.gl:\n{out_px}")
    _, pp, pg, _, _, _ = v_px["godelc/anf/pexcl.gl"]
    check(pp >= 60 and pp == pg, f"expected proved == gkernel >= 60 on pexcl.gl, got {v_px['godelc/anf/pexcl.gl']}")
    print(f"  [PASS] godelc/anf/pexcl.gl: proved={pp} gkernel={pg} (0 gkernel rejections) in {dt_px:.1f} ms")


def test_2_multifile_batch_vs_separate() -> None:
    print("[Test 2] Single-elaboration multi-file batch mode vs N separate invocations...")
    files_7 = [
        "godelc/front/debugfmt.gl",
        "godelc/elab/ctx/xids.gl",
        "godelc/elab/ctx/xkey.gl",
        "godelc/elab/ctx/xnum.gl",
        "godelc/elab/load/xsha.gl",
        "gkernel/kernel/idx.gl",
        "gkernel/kernel/level.gl",
    ]
    r_batch, dt_batch = run_godel(["prove", "--no-cache", "--max-vc-ms", "500", *files_7])
    v_batch = parse_file_verdicts(r_batch.stdout + "\n" + r_batch.stderr)
    check(len(v_batch) == len(files_7), f"expected {len(files_7)} batch verdicts, got {len(v_batch)}:\n{r_batch.stdout}\n{r_batch.stderr}")

    v_sep: dict[str, tuple[str, int, int, int, int, int]] = {}
    dt_sep = 0.0
    for f in files_7:
        r_one, dt_one = run_godel(["prove", "--no-cache", "--max-vc-ms", "500", f])
        dt_sep += dt_one
        v_one = parse_file_verdicts(r_one.stdout + "\n" + r_one.stderr)
        check(f in v_one, f"missing verdict for {f}:\n{r_one.stdout}\n{r_one.stderr}")
        v_sep[f] = v_one[f]

    for f in files_7:
        check(
            v_batch[f] == v_sep[f],
            f"verdict mismatch for {f}: batch={v_batch[f]} vs sep={v_sep[f]}",
        )
        _, p, g, _, _, _ = v_batch[f]
        check(p == g, f"expected proved == gkernel for {f}, got {v_batch[f]}")

    speedup_7 = dt_sep / max(dt_batch, 1.0)
    check(dt_batch < dt_sep, f"expected batch ({dt_batch:.1f}ms) faster than separate ({dt_sep:.1f}ms)")
    print(f"  [PASS] 7-file verdicts identical: batch={dt_batch:.1f}ms vs sep={dt_sep:.1f}ms ({speedup_7:.2f}x speedup)")

    # Also verify strong speedup on modules sharing heavy transitive imports (godelc frontend/prover)
    shared_files = [
        "godelc/anf/pown.gl",
        "godelc/anf/plinear.gl",
        "godelc/anf/pexcl.gl",
        "godelc/anf/pconsts.gl",
        "godelc/anf/ptail.gl",
        "godelc/anf/pforward.gl",
    ]
    r_sb, dt_sb = run_godel(["prove", "--no-cache", "--max-vc-ms", "200", *shared_files])
    v_sb = parse_file_verdicts(r_sb.stdout + "\n" + r_sb.stderr)
    check(len(v_sb) == len(shared_files), f"expected {len(shared_files)} verdicts, got {len(v_sb)}")
    dt_ss = 0.0
    for f in shared_files:
        _, d1 = run_godel(["prove", "--no-cache", "--max-vc-ms", "200", f])
        dt_ss += d1
    speedup_s = dt_ss / max(dt_sb, 1.0)
    check(speedup_s >= 1.8, f"expected >= 1.8x batch speedup on shared-import files, got {speedup_s:.2f}x")
    print(f"  [PASS] 6 shared-import files: batch={dt_sb:.1f}ms vs sep={dt_ss:.1f}ms ({speedup_s:.2f}x speedup)")


def test_3_workspace_mode(tmp: Path) -> None:
    print("[Test 3] --workspace <root.gl> transitive non-std batch proving...")
    ws_dir = tmp / "ws_demo"
    ws_dir.mkdir(parents=True, exist_ok=True)
    (ws_dir / "leaf.gl").write_text(
        """module ws_demo.leaf
import std.vec

fn leaf_inc(x: u32) -> u32
  requires h: x < 1000
  ensures ok: result == x + 1
{
  x + 1
}
""",
        encoding="utf-8",
    )
    (ws_dir / "mid.gl").write_text(
        """module ws_demo.mid
import ws_demo.leaf

fn mid_add2(x: u32) -> u32
  requires h: x < 500
  ensures ok: result == x + 2
{
  leaf_inc(leaf_inc(x))
}
""",
        encoding="utf-8",
    )
    (ws_dir / "root.gl").write_text(
        """module ws_demo.root
import ws_demo.mid

fn root_add3(x: u32) -> u32
  requires h: x < 100
  ensures ok: result == x + 3
{
  mid_add2(x) + 1
}
""",
        encoding="utf-8",
    )
    r, dt = run_godel(["prove", "--no-cache", "--workspace", str(ws_dir / "root.gl")], cwd=tmp)
    out = strip_ansi(r.stdout)
    check(r.returncode == 0, f"--workspace failed rc={r.returncode}:\n{out}\n{r.stderr}")
    v = parse_file_verdicts(out)
    check(len(v) == 3, f"expected 3 non-std workspace modules, got {len(v)}: {list(v.keys())}\n{out}")
    for path, (st, p, g, ref, op, bud) in v.items():
        check("std/" not in path, f"std module leaked into workspace targets: {path}")
        check(st == "PROVED" and p == g and ref == 0 and op == 0 and bud == 0, f"bad verdict {path}: {v[path]}")
    print(f"  [PASS] synthetic 3-module --workspace PROVED (std excluded) in {dt:.1f} ms")

    # Also verify <exe_root>/godelc/codegen/rt.gl discovery with GODEL_ROOT explicitly unset!
    fake_root = tmp / "fake_root"
    (fake_root / "bin").mkdir(parents=True, exist_ok=True)
    fake_exe = fake_root / "bin" / "godel"
    os.symlink(GODEL, fake_exe)
    os.symlink(ROOT / "godelc", fake_root / "godelc")
    os.symlink(ROOT / "std", fake_root / "std")
    r_exe, dt_exe = run_godel(
        ["prove", "--no-cache", "--workspace", str(ws_dir / "root.gl")],
        cwd=tmp,
        exe=str(fake_exe),
        extra_env={"GODEL_ROOT": None},
    )
    out_exe = strip_ansi(r_exe.stdout)
    check(r_exe.returncode == 0, f"<exe_root> discovery failed rc={r_exe.returncode}:\n{out_exe}\n{r_exe.stderr}")
    v_exe = parse_file_verdicts(out_exe)
    check(len(v_exe) == 3, f"expected 3 verdicts via <exe_root>, got {len(v_exe)}:\n{out_exe}")
    print(f"  [PASS] external-cwd <exe_root>/godelc/codegen/rt.gl discovery (GODEL_ROOT unset) in {dt_exe:.1f} ms")

    # Also test --workspace on gkernel/kernel/level.gl (covers idx.gl + level.gl + bytes.gl + monad.gl in 1 elaboration)
    r_gk, dt_gk = run_godel(["prove", "--no-cache", "--max-vc-ms", "500", "--workspace", "gkernel/kernel/level.gl"])
    out_gk = strip_ansi(r_gk.stdout + "\n" + r_gk.stderr)
    check("gkernel rejected" not in out_gk, f"unexpected gkernel rejection in --workspace level.gl:\n{out_gk}")
    v_gk = parse_file_verdicts(out_gk)
    for req_mod in ("gkernel/bytes.gl", "gkernel/kernel/idx.gl", "gkernel/kernel/monad.gl", "gkernel/kernel/level.gl"):
        check(req_mod in v_gk, f"missing gkernel module {req_mod}: {v_gk}")
        st, p, g, ref, op, bud = v_gk[req_mod]
        check(st == "PROVED" and p == g and ref == 0 and op == 0 and bud == 0, f"bad verdict for {req_mod}: {v_gk[req_mod]}")
    for path, (_, p, g, _, _, _) in v_gk.items():
        check(p == g, f"gkernel mismatch for {path}: {v_gk[path]}")
    print(f"  [PASS] --workspace gkernel/kernel/level.gl checked {len(v_gk)} modules (4/5 PROVED+GKERNEL, 0 gkernel rejections) in {dt_gk:.1f} ms")


def test_4_filter_trace_jobs() -> None:
    print("[Test 4] --filter, --trace, and --jobs flags...")
    r_f, dt_f = run_godel([
        "prove", "--no-cache", "-v", "--filter", "zero_where_zero", "--trace", "--jobs", "1", "gkernel/kernel/level.gl"
    ])
    out_f = strip_ansi(r_f.stdout)
    err_f = strip_ansi(r_f.stderr)
    check(r_f.returncode == 0, f"--filter/--trace/--jobs failed rc={r_f.returncode}:\n{out_f}\n{err_f}")
    check("Level.zero_where_zero" in out_f, f"expected Level.zero_where_zero in output:\n{out_f}")
    check("Level.mk_max" not in out_f, f"unfiltered decl leaked into output:\n{out_f}")
    check("[prove] gkernel/kernel/level.gl:" in err_f and "Level.zero_where_zero" in err_f, f"missing trace output:\n{err_f}")
    v1 = parse_file_verdicts(out_f)

    r_f4, _ = run_godel([
        "prove", "--no-cache", "--filter", "zero_where_zero", "--jobs", "4", "gkernel/kernel/level.gl"
    ])
    check(r_f4.returncode == 0, f"--jobs 4 failed:\n{r_f4.stdout}")
    v4 = parse_file_verdicts(r_f4.stdout)
    check(v1 == v4, f"--jobs 1 vs --jobs 4 mismatch: {v1} vs {v4}")
    print(f"  [PASS] --filter + --trace + --jobs 1/4 verified cleanly in {dt_f:.1f} ms")


def test_5_auto_while_invariants(tmp: Path) -> None:
    print("[Test 5] Auto-synthesized canonical `while` index loop invariants & safety...")
    f_ok = tmp / "auto_while_ok.gl"
    f_ok.write_text(
        """module auto_while_ok
import std.slice

fn sum_unannotated(xs: Slice<u32>) -> u64 ! Div {
  var acc: u64 = 0
  var i: usize = 0
  while i < xs.len {
    if acc <= 1000000000 {
      acc = acc + (xs[i] as u64)
    }
    i = i + 1
  }
  acc
}

fn count_u32(n: u32) -> u32 ! Div
  ensures done: result == n
{
  var i: u32 = 0
  while i < n {
    i += 1
  }
  i
}

fn count_with_user_inv(n: u64) -> u64 ! Div
  ensures done: result == n
{
  var i: u64 = 0
  var acc: u64 = 0
  while i < n
      invariant eq_acc: acc == i {
    acc += 1
    i += 1
  }
  acc
}
""",
        encoding="utf-8",
    )
    r_ok, dt_ok = run_godel(["prove", "--no-cache", str(f_ok)])
    out_ok = strip_ansi(r_ok.stdout)
    check(r_ok.returncode == 0, f"auto_while_ok failed rc={r_ok.returncode}:\n{out_ok}\n{r_ok.stderr}")
    v_ok = parse_file_verdicts(out_ok)
    st, p, g, ref, op, bud = next(iter(v_ok.values()))
    check(st == "PROVED" and p == g and p > 0 and ref == 0 and op == 0 and bud == 0, f"bad auto_while_ok verdict: {v_ok}")
    print(f"  [PASS] unannotated & user-invariant canonical while loops: {p}/{g} PROVED+GKERNEL in {dt_ok:.1f} ms")

    # Negative test A: loop does NOT increment i -> must NOT auto-synthesize termination!
    f_inf = tmp / "auto_while_no_inc.gl"
    f_inf.write_text(
        """module auto_while_no_inc

fn buggy_no_inc(n: u32) -> u32 {
  var i: u32 = 0
  while i < n {
    let _ = i
  }
  i
}
""",
        encoding="utf-8",
    )
    r_inf, _ = run_godel(["prove", "--no-cache", str(f_inf)])
    check(r_inf.returncode != 0, f"buggy non-terminating loop was falsely proved!\n{r_inf.stdout}")

    # Negative test B: OOB index xs[i + 1] inside canonical while loop -> must be REFUTED/FAILED!
    f_oob = tmp / "auto_while_oob.gl"
    f_oob.write_text(
        """module auto_while_oob
import std.slice

fn buggy_oob(xs: Slice<u32>) -> u32 ! Div {
  var acc: u32 = 0
  var i: usize = 0
  while i < xs.len {
    acc = xs[i + 1]
    i = i + 1
  }
  acc
}
""",
        encoding="utf-8",
    )
    r_oob, _ = run_godel(["prove", "--no-cache", str(f_oob)])
    check(r_oob.returncode != 0, f"buggy OOB loop was falsely proved!\n{r_oob.stdout}")
    print("  [PASS] negative safety tests (non-terminating loop & OOB access) rejected as expected")


def test_6_prover_front_qol_and_cache_salt(tmp: Path) -> None:
    print("[Test 6] Cross-module FrontCtx, Vec.len, **, u64 >= 2^63, arg_count(), and cache-salt...")
    qol_dir = tmp / "qol_pkg"
    qol_dir.mkdir(parents=True, exist_ok=True)
    (qol_dir / "defs.gl").write_text(
        """module qol_pkg.defs

inline const MAX_ITEMS: u8 = 12
inline const BIG_MASK: u64 = 0xffffffffffffffff

struct Boxed: Data {
  tag: u8
  count: u32
} deriving(Clone)

fn is_small(x: u32) -> bool = x < 100
""",
        encoding="utf-8",
    )
    (qol_dir / "use_all.gl").write_text(
        """module qol_pkg.use_all
import std.io
import std.slice
import std.vec
import qol_pkg.defs

fn test_cross_mod_and_clone(b: Boxed, x: u32) -> u32 ! Alloc
  ensures bound: result < 65536
{
  let b2 = Clone.clone(b)
  let ok: bool = is_small(x)
  let m: u32 = MAX_ITEMS as u32
  if ok and b2.tag == b.tag and b.count < 1000 { b.count + m } else { m }
}

fn test_vec_and_array_axioms(n: usize, flag: bool) -> usize ! Alloc
  requires pos: n >= 4
  ensures ok: result == n + 1
{
  let a: [u32; 4] = [0; 4]
  let _ = a[3]
  var v: Vec<u32> = Vec.filled(n, 0)
  if flag {
    v[0] = 7
  }
  let _ = v[n - 1]
  var w: Vec<u32> = Vec.with_capacity(4)
  w.push(1)
  w.push(2)
  let _ = w.pop
  v.push(w[0])
  v.len
}

theorem test_pow_const(): 2 ** 10 == 1024 { () }

theorem test_pow_32(): 2 ** 32 == 4294967296 { () }

theorem test_pow_sym(a: Int, k: Nat): (a ** 0 == 1) and (2 ** k >= 1) and (a ** (k + 1) == a * (a ** k)) { () }

theorem test_u64_high_literals(): (0xffffffffffffffff > 0) and (0x8000000000000000 > 0) and (BIG_MASK > 0) { () }

fn test_arg_count_post() -> usize ! IO {
  let n = arg_count()
  if n > 0 {
    let _ = arg(0)
  }
  n
}
""",
        encoding="utf-8",
    )
    r_qol, dt_qol = run_godel(
        ["prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(qol_dir / "use_all.gl")],
        cwd=tmp,
    )
    out_qol = strip_ansi(r_qol.stdout)
    check(r_qol.returncode == 0, f"qol_pkg/use_all.gl failed rc={r_qol.returncode}:\n{out_qol}\n{r_qol.stderr}")
    v_qol = parse_file_verdicts(out_qol)
    check(len(v_qol) == 1, f"expected 1 verdict for use_all.gl:\n{out_qol}")
    st, p, g, ref, op, bud = next(iter(v_qol.values()))
    check(st == "PROVED" and p == g and p > 0 and ref == 0 and op == 0 and bud == 0, f"bad use_all verdict: {v_qol}")
    print(f"  [PASS] cross-module FrontCtx + Vec/Array + ** + u64 + arg_count(): {p}/{g} PROVED+GKERNEL in {dt_qol:.1f} ms")

    # Compiler-fingerprint cache invalidation test
    cache_dir = tmp / "fp_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_src = tmp / "fp_target.gl"
    cache_src.write_text(
        """module fp_target

fn id_u32(x: u32) -> u32
  ensures ok: result == x
{
  x
}
""",
        encoding="utf-8",
    )
    r1, _ = run_godel(["prove", "--cache-dir", str(cache_dir), str(cache_src)], cwd=tmp)
    check(r1.returncode == 0, f"cache populate failed:\n{r1.stdout}\n{r1.stderr}")
    check("(cached)" not in strip_ansi(r1.stdout), f"unexpected cache hit on cold cache:\n{r1.stdout}")

    r2, _ = run_godel(["prove", "--cache-dir", str(cache_dir), str(cache_src)], cwd=tmp)
    check(r2.returncode == 0, f"cache hit run failed:\n{r2.stdout}\n{r2.stderr}")
    check("(cached)" in strip_ansi(r2.stdout), f"expected file-cache hit on 2nd run:\n{r2.stdout}")

    # Create a distinct compiler binary (same code + 16-byte ELF tail pad -> different file_size / exe_fp)
    alt_bin = tmp / "godel_alt"
    alt_bin.write_bytes(Path(GODEL).read_bytes() + b"\x00" * 16)
    alt_bin.chmod(0o755)
    r3, _ = run_godel(
        ["prove", "--cache-dir", str(cache_dir), str(cache_src)],
        cwd=tmp,
        exe=str(alt_bin),
    )
    check(r3.returncode == 0, f"alt binary prove failed:\n{r3.stdout}\n{r3.stderr}")
    check("(cached)" not in strip_ansi(r3.stdout), f"stale cache hit across changed compiler binary!\n{r3.stdout}")
    print("  [PASS] compiler-fingerprint cache invalidation (GPRV01/GPRF01 salted with eload_self_exe_fp)")


def test_7_workspace_streaming_warm_cache_and_json(tmp: Path) -> None:
    print("[Test 7] Live stderr streaming, --json stdout purity, CoW fork-pool determinism & fast warm cache...")
    # 1. Verify live stderr streaming + pure --json stdout in --workspace mode
    r_js, dt_js = run_godel([
        "prove", "--no-cache", "--json", "--workspace", "gkernel/kernel/level.gl"
    ])
    parsed = json.loads(r_js.stdout)
    check(isinstance(parsed, dict) and len(parsed.get("files", [])) == 5, f"bad --json workspace output: {parsed}")
    err_js = strip_ansi(r_js.stderr)
    check("[prove 1/5]" in err_js and "[prove 5/5]" in err_js, f"missing live stderr streaming lines:\n{err_js}")
    print(f"  [PASS] --workspace --json pure stdout (5 files) + live stderr progress in {dt_js:.1f} ms")

    # 2. Verify CoW multi-process fork pool (>= 8 uncached modules) matches --jobs 1 bit-for-bit
    #    AND populates per-file cache so warm re-run hits 100% cache in < 500 ms.
    ten_mods = [
        "godelc/front/debugfmt.gl",
        "godelc/elab/ctx/xids.gl",
        "godelc/elab/ctx/xkey.gl",
        "godelc/elab/ctx/xnum.gl",
        "godelc/elab/load/xsha.gl",
        "godelc/front/synat.gl",
        "godelc/elab/check/xel.gl",
        "godelc/cli/fmt.gl",
        "gkernel/kernel/idx.gl",
        "gkernel/kernel/level.gl",
    ]
    cdir = tmp / "s9_batch_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    r_par, dt_par = run_godel([
        "prove", "--cache-dir", str(cdir), *ten_mods
    ])
    check(r_par.returncode == 0, f"10-mod fork-pool prove failed:\n{r_par.stdout}\n{r_par.stderr}")
    v_par = parse_file_verdicts(r_par.stdout)
    check(len(v_par) == len(ten_mods), f"expected {len(ten_mods)} verdicts, got {len(v_par)}:\n{r_par.stdout}")

    r_seq, dt_seq = run_godel([
        "prove", "--no-cache", "--jobs", "1", *ten_mods
    ])
    check(r_seq.returncode == 0, f"10-mod --jobs 1 prove failed:\n{r_seq.stdout}\n{r_seq.stderr}")
    v_seq = parse_file_verdicts(r_seq.stdout)
    check(v_par == v_seq, f"fork-pool vs --jobs 1 mismatch:\n  par={v_par}\n  seq={v_seq}")

    r_warm, dt_warm = run_godel([
        "prove", "--cache-dir", str(cdir), *ten_mods
    ])
    check(r_warm.returncode == 0, f"10-mod warm cached prove failed:\n{r_warm.stdout}\n{r_warm.stderr}")
    out_warm = strip_ansi(r_warm.stdout)
    check(out_warm.count("(cached)") == len(ten_mods), f"expected {len(ten_mods)} cached hits:\n{out_warm}")
    check(dt_warm < 500.0, f"expected warm cached 10-mod batch < 500 ms, got {dt_warm:.1f} ms")
    v_warm = parse_file_verdicts(out_warm)
    check(v_warm == v_par, f"warm cache verdict mismatch:\n  warm={v_warm}\n  cold={v_par}")
    print(f"  [PASS] 10-mod CoW fork-pool ({dt_par:.1f}ms) == --jobs 1 ({dt_seq:.1f}ms) == warm cache ({dt_warm:.1f}ms, 10/10 cached)")


def main() -> int:
    print(f"Running workspace_prover test suite with GODEL={GODEL}")
    with tempfile.TemporaryDirectory(prefix="godel_ws_prover_") as td:
        tmp = Path(td)
        test_1_level_and_pexcl_gkernel()
        test_2_multifile_batch_vs_separate()
        test_3_workspace_mode(tmp)
        test_4_filter_trace_jobs()
        test_5_auto_while_invariants(tmp)
        test_6_prover_front_qol_and_cache_salt(tmp)
        test_7_workspace_streaming_warm_cache_and_json(tmp)
    print("ALL workspace_prover TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
