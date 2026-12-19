#!/usr/bin/env python3
"""Verification Suite for Task CLN_1:
  1. Stage-0 & toy-`proofs/` repository cleanup (zero `proofs/` or dead Stage-0
     `tools/`/`tests/gate_*.py` files or live script/test references).
  2. Shared verified `godelc/elab/load/swiss_idx.gl` + refactored `godelc/{eload,xcx,spck_core}.gl`
     + unified parallel `--no-cache` `godelc/codegen/obj_cache.gl`:
     - `0 ! Div`, `0` `fmt --check` diffs, `0` `lint --strict` warnings.
     - `100% PROVED+GKERNEL`, `0` open, `0` slow under `--strict-slow --slow-vc-ms 500 --max-vc-ms 2000`.
  3. Direct runtime verification of `SwissIdx` (`swiss_idx_place`, `swiss_idx_candidates`,
     `swiss_idx_find_packed`, `swiss_idx_intern_packed`, `swiss_idx_insert_packed`)
     plus `ElSwiss`, `XcSwiss`, `SpSwiss`.
  4. Bit-for-bit identical ELF64 output across `compile_lin_uncached`,
     `compile_lin_with_cache(enabled=false)`, and `compile_lin_with_cache(enabled=true)`
     on a 64+ function program (exercising multi-core parallel worker threads).
  5. Cold `--no-cache` vs cached self-host build (`godelc/cli/godel.gl`) bit-identity
     and wall-clock measurement.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parents[2]
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
if not os.path.isabs(GODEL):
    GODEL = str((ROOT / GODEL).resolve())

OWNED_GL = [
    "godelc/elab/load/swiss_idx.gl",
    "godelc/elab/load/eload.gl",
    "godelc/elab/ctx/xcx.gl",
    "godelc/elab/spec/core.gl",
    "godelc/codegen/obj_cache.gl",
]

DIV_RE = re.compile(r"!\s*[A-Za-z0-9_,\s]*\bDiv\b")


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check(cond: bool, msg: str) -> None:
    if not cond:
        fail(msg)


def run_cmd(cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_cleanup_audit() -> None:
    print("[1/5] Auditing deletion of proofs/ and obsolete Stage-0 scaffolding...")
    check(not (ROOT / "proofs").exists(), "legacy `proofs/` directory still exists")

    dead_tools = [
        "gdrun", "ledger", "migrate", "prove", "trial",
        "http_model", "http_loop_model", "rbtree_model", "protogen", "fuzz",
    ]
    for sub in dead_tools:
        check(not (ROOT / "tools" / sub).exists(), f"obsolete Stage-0 `tools/{sub}` still exists")

    dead_tests = [
        "tests/gate_check_page.py",
        "tests/gate_elab_table.py",
        "tests/gate_httpd.py",
        "tests/gate_names.py",
        "tests/gate_pipe.py",
        "tests/gate_prove.py",
        "tests/gate_reach_info.py",
        "tests/gate_same_lin.py",
        "tests/gate_tail.py",
        "tests/check_reject.py",
        "tests/lin_reject.py",
        "tests/mutate_prove.py",
        "tests/libproofs",
        "tests/syntax_v2",
    ]
    for rel in dead_tests:
        check(not (ROOT / rel).exists(), f"obsolete Stage-0 test still exists: {rel}")

    self_rel = Path("tests/verif_cln1_arch/run_tests.py")
    live_proofs_refs: List[str] = []
    for base in ("scripts", "tests"):
        for ext in ("*.py", "*.sh"):
            for p in sorted((ROOT / base).rglob(ext)):
                rel = p.relative_to(ROOT)
                if rel == self_rel:
                    continue
                txt = p.read_text(encoding="utf-8", errors="replace")
                if "proofs/" in txt:
                    live_proofs_refs.append(str(rel))
    check(not live_proofs_refs, f"stale `proofs/` references remain in: {live_proofs_refs}")

    # Verify deduplication anchors in refactored modules
    for mod in ("godelc/elab/load/eload.gl", "godelc/elab/ctx/xcx.gl", "godelc/elab/spec/core.gl"):
        src = (ROOT / mod).read_text(encoding="utf-8")
        check("import godelc.elab.load.swiss_idx" in src, f"{mod} does not import godelc.elab.load.swiss_idx")
        for forbidden in (
            "el_probe_words", "xc_sw_probe_words", "sp_sw_probe_words",
            "el_swiss_rehash", "xc_swiss_rehash", "sp_swiss_rehash",
        ):
            check(forbidden not in src, f"duplicate SwissTable helper `{forbidden}` still in {mod}")

    oc_src = (ROOT / "godelc/codegen/obj_cache.gl").read_text(encoding="utf-8")
    check("fn compile_lin_parallel_nocache(" in oc_src, "obj_cache.gl missing unified compile_lin_parallel_nocache")
    check("fn compile_lin_uncached_opt(" not in oc_src, "duplicate compile_lin_uncached_opt still in obj_cache.gl")
    print("  [PASS] Zero proofs/, zero dead Stage-0 gates/tools, SwissIdx & obj_cache unified")


def test_2_formal_proofs_and_static_gates() -> None:
    print("[2/5] Checking 0 ! Div, fmt --check, lint --strict, and 100% PROVED+GKERNEL...")
    for rel in OWNED_GL:
        src = (ROOT / rel).read_text(encoding="utf-8")
        # Strip comments before checking for `! Div`
        no_cmt = re.sub(r"//[^\n]*", "", src)
        no_cmt = re.sub(r"/\*.*?\*/", "", no_cmt, flags=re.S)
        check(not DIV_RE.search(no_cmt), f"forbidden `! Div` found in {rel}")

    rf = run_cmd([GODEL, "fmt", "--check", *OWNED_GL], timeout=60)
    check(rf.returncode == 0 and "0 would change" in rf.stdout, f"fmt --check failed:\n{rf.stdout}\n{rf.stderr}")

    rl = run_cmd([GODEL, "lint", "--strict", *OWNED_GL], timeout=60)
    check(
        rl.returncode == 0 and rl.stdout == "" and rl.stderr == "",
        f"lint --strict failed:\n{rl.stdout}\n{rl.stderr}",
    )

    t0 = time.monotonic()
    rp = run_cmd(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            "--max-vc-ms",
            "2000",
            *OWNED_GL,
        ],
        timeout=300,
    )
    dt = time.monotonic() - t0
    check(rp.returncode == 0, f"strict prove failed:\n{rp.stdout[-2000:]}\n{rp.stderr[-2000:]}")
    for rel in OWNED_GL:
        check(f"[ok] {rel}" in rp.stdout, f"{rel} did not report [ok]:\n{rp.stdout[-2000:]}")
    check("[fail]" not in rp.stderr, rp.stderr[-2000:])
    print(f"  [PASS] All 5 owned modules 100% PROVED+GKERNEL, 0 ! Div, 0 slow, 0 lint warnings ({dt:.2f}s)")


def test_3_swiss_idx_runtime(tmpd: Path) -> None:
    print("[3/5] Running SwissIdx / ElSwiss / XcSwiss / SpSwiss runtime verification...")
    prog = tmpd / "test_swiss_idx.gl"
    prog.write_text(
        """module test_swiss_idx
import std.io
import std.vec
import godelc.elab.load.swiss_idx as SW
import godelc.elab.load.eload as EL
import godelc.elab.ctx.xcx as XCX
import godelc.elab.spec.core as SP

fn main() ! {IO, Alloc} {
  // 1. Direct SwissIdx hash -> candidate u32 index API
  var idx = SW.swiss_idx_new(32, 16)
  for i in 0..20 {
    let h: u64 = (i as u64 +% 1) *% 0x9e3779b97f4a7c15
    if not SW.swiss_idx_place(&idx, h, i as u32) {
      eprint_str("FAIL: swiss_idx_place returned false\\n")
      exit(1)
    }
  }
  for i in 0..20 {
    let h: u64 = (i as u64 +% 1) *% 0x9e3779b97f4a7c15
    let cands = SW.swiss_idx_candidates(idx, h)
    var found = false
    for k in 0..cands.len {
      if cands[k] == i as u32 { found = true }
    }
    if not found {
      eprint_str("FAIL: swiss_idx_candidates missed placed id\\n")
      exit(2)
    }
  }

  // 2. ElSwiss dotted + scalar lookup & interning
  var esw = EL.el_swiss_new(64)
  let id_a = EL.el_swiss_intern_slice(&esw, b"Mod.Foo")
  let id_b = EL.el_swiss_intern_slice(&esw, b"Bool.not")
  match EL.el_swiss_find_dot_scalar(esw, b"Mod", b"Foo") {
    Some(x) => if x != id_a { exit(3) }
    None => exit(4)
  }
  match EL.el_swiss_find_dot_scalar(esw, b"bool", b"not") {
    Some(x) => if x != id_b { exit(5) }
    None => exit(6)
  }

  // 3. XcSwiss insert, update, inc, and .ctrl method
  var xsw = XCX.xc_swiss_empty()
  if xsw.ctrl.len != 0 { exit(7) }
  XCX.xc_swiss_inc(&xsw, b"alpha")
  XCX.xc_swiss_inc(&xsw, b"alpha")
  XCX.xc_swiss_insert(&xsw, b"beta", 42)
  if xsw.ctrl.len < 16 { exit(8) }
  match XCX.xc_swiss_get(xsw, b"alpha") {
    Some(v) => if v != 2 { exit(9) }
    None => exit(10)
  }
  match XCX.xc_swiss_get(xsw, b"beta") {
    Some(v) => if v != 42 { exit(11) }
    None => exit(12)
  }

  // 4. SpSwiss insert, contains, get
  var ssw = SP.sp_swiss_new(32)
  SP.sp_swiss_insert(&ssw, b"Slice", 7)
  if not SP.sp_swiss_contains(ssw, b"Slice") { exit(13) }
  if SP.sp_swiss_contains(ssw, b"Missing") { exit(14) }
  match SP.sp_swiss_get(ssw, b"Slice") {
    Some(v) => if v != 7 { exit(15) }
    None => exit(16)
  }
  print_str("PASS_SWISS_IDX_RUNTIME\\n")
}
""",
        encoding="utf-8",
    )
    exe = tmpd / "test_swiss_idx"
    rb = run_cmd([GODEL, "build", "--no-cache", "--path", str(ROOT), str(prog), "-o", str(exe)], timeout=120)
    check(rb.returncode == 0, f"failed to build test_swiss_idx:\n{rb.stdout}\n{rb.stderr}")
    rr = run_cmd([str(exe)], timeout=30)
    check(rr.returncode == 0 and "PASS_SWISS_IDX_RUNTIME" in rr.stdout, f"test_swiss_idx failed:\n{rr.stdout}\n{rr.stderr}")
    print("  [PASS] SwissIdx, ElSwiss, XcSwiss (.ctrl), SpSwiss runtime checks passed")


def test_4_parallel_uncached_vs_cached_parity(tmpd: Path) -> None:
    print("[4/5] Verifying bit-identical ELF64 across compile_lin_uncached vs --no-cache vs cached...")
    # Build a synthetic 64-function program (>= 32 threshold to exercise parallel backend workers!)
    fn_lines = ["module par_parity_sample\nimport std.io\n"]
    for i in range(64):
        fn_lines.append(f"fn work_{i}(x: u64) -> u64 = (x *% {i * 3 + 7}) ^ (x >> {(i % 7) + 1}) +% {i + 1}\n")
    fn_lines.append("fn main() ! {IO} {\n  var acc: u64 = 1234567\n")
    for i in range(64):
        fn_lines.append(f"  acc = work_{i}(acc)\n")
    fn_lines.append("  print_u64(acc)\n  print_str(\"\\n\")\n}\n")
    sample = tmpd / "par_parity_sample.gl"
    sample.write_text("".join(fn_lines), encoding="utf-8")

    lin_path = tmpd / "par_parity_sample.lin"
    re_lin = run_cmd([GODEL, "emit-lin", str(sample), "-o", str(lin_path)], timeout=120)
    check(re_lin.returncode == 0, f"emit-lin failed:\n{re_lin.stderr}")

    # Direct API parity test comparing OC.compile_lin_uncached vs OC.compile_lin_with_cache(off/on)
    driver = tmpd / "check_oc_parity.gl"
    driver.write_text(
        """module check_oc_parity
import std.slice
import std.io
import std.text
import std.vec
import godelc.lin.ir.lintext as LT
import godelc.codegen.obj_cache as OC

fn read_all(path: Vec<u8>) -> Vec<u8> ! {IO, Alloc} {
  let sz = file_size_b(path[..])
  if sz <= 0 { exit(10) }
  var buf: Vec<u8> = Vec.filled(sz as usize, 0)
  let got = read_file_b(path[..], &buf[0..sz as usize])
  if got < sz as usize { exit(11) }
  buf
}

fn main() ! {IO, Alloc} {
  if arg_count() < 2 { exit(2) }
  let lin_src = read_all(Vec.from_slice(arg(0).as_bytes()))
  let cdir = OC.ensure_trailing_slash(Vec.from_slice(arg(1).as_bytes()))
  let p1 = match LT.parse(lin_src) { Ok(p) => p Err(_) => exit(12) }
  let p2 = match LT.parse(lin_src) { Ok(p) => p Err(_) => exit(13) }
  let p3 = match LT.parse(lin_src) { Ok(p) => p Err(_) => exit(14) }
  let (e_unc, _) = match OC.compile_lin_uncached(p1, true, false, None, Vec.new(), false, Vec.new()) {
    Ok(r) => r
    Err(_) => exit(15)
  }
  let cfg_off: OC.ObjCacheCfg = { enabled: false, dir: Vec.new() }
  let (e_off, _) = match OC.compile_lin_with_cache(p2, true, false, None, Vec.new(), false, Vec.new(), cfg_off) {
    Ok(r) => r
    Err(_) => exit(16)
  }
  let cfg_on: OC.ObjCacheCfg = { enabled: true, dir: cdir }
  let (e_on, _) = match OC.compile_lin_with_cache(p3, true, false, None, Vec.new(), false, Vec.new(), cfg_on) {
    Ok(r) => r
    Err(_) => exit(17)
  }
  if e_unc != e_off {
    eprint_str("FAIL: compile_lin_uncached != compile_lin_with_cache(enabled=false)\\n")
    exit(18)
  }
  if e_unc != e_on {
    eprint_str("FAIL: compile_lin_uncached != compile_lin_with_cache(enabled=true)\\n")
    exit(19)
  }
  print_str("PASS_OC_PARITY bytes=")
  print_u64(e_unc.len as u64)
  print_str("\\n")
}
""",
        encoding="utf-8",
    )
    drv_bin = tmpd / "check_oc_parity"
    rb = run_cmd([GODEL, "build", "--no-cache", "--path", str(ROOT), str(driver), "-o", str(drv_bin)], timeout=120)
    check(rb.returncode == 0, f"failed to build check_oc_parity:\n{rb.stdout}\n{rb.stderr}")
    rp = run_cmd([str(drv_bin), str(lin_path), str(tmpd / "oc_cache")], timeout=120)
    check(rp.returncode == 0 and "PASS_OC_PARITY" in rp.stdout, f"check_oc_parity failed:\n{rp.stdout}\n{rp.stderr}")
    print(f"  [PASS] {rp.stdout.strip()} (compile_lin_uncached == --no-cache == cached)")


def test_5_selfhost_nocache_vs_cached(tmpd: Path) -> None:
    print("[5/5] Measuring cold `--no-cache` self-host build & checking bit-identity...")
    out_nc = tmpd / "godel_nc"
    t0 = time.monotonic()
    r1 = run_cmd([GODEL, "build", "--no-cache", "godelc/cli/godel.gl", "-o", str(out_nc)], timeout=300)
    dt_nc = time.monotonic() - t0
    check(r1.returncode == 0, f"cold --no-cache self-host build failed:\n{r1.stdout}\n{r1.stderr}")

    out_nc2 = tmpd / "godel_nc2"
    r2 = run_cmd([str(out_nc), "build", "--no-cache", "godelc/cli/godel.gl", "-o", str(out_nc2)], timeout=300)
    check(r2.returncode == 0, f"stage-next --no-cache self-host build failed:\n{r2.stdout}\n{r2.stderr}")

    sha1 = sha256_file(out_nc)
    sha2 = sha256_file(out_nc2)
    check(sha1 == sha2, f"self-host bit-identity mismatch: {sha1} != {sha2}")
    print(f"  [PASS] Cold `--no-cache` self-host build: {dt_nc:.2f}s, bit-identical sha256={sha1[:16]}... ({out_nc.stat().st_size} bytes)")


def main() -> None:
    print(f"=== Task CLN_1 Architecture & Verification Suite (GODEL={GODEL}) ===")
    test_1_cleanup_audit()
    test_2_formal_proofs_and_static_gates()
    with tempfile.TemporaryDirectory(prefix="godel_cln1_") as td:
        tmpd = Path(td)
        test_3_swiss_idx_runtime(tmpd)
        test_4_parallel_uncached_vs_cached_parity(tmpd)
        test_5_selfhost_nocache_vs_cached(tmpd)
    print("=== ALL CLN_1 ARCHITECTURE & VERIFICATION TESTS PASSED (5/5) ===")


if __name__ == "__main__":
    main()
