#!/usr/bin/env python3
"""Multi-core scaling, determinism, watermark/scratch-tier GkEnv, and soundness suite
for Task S5 (`godelc/prove/par.gl` & `godelc/prove/gkernel.gl`).

Tests:
  1. Bit-identical determinism (`--jobs 1 == --jobs 8 == --jobs 16`) on a heavy-tail
     multi-VC stress module (one large 40-VC function + small functions + 1 refuted
     function) AND on `godelc/prove/par.gl`.
  2. Dual external CIC kernel audit (`godel-kernel` + `k1check --sealed`, 0 rejected,
     axioms: none) + bit-identical `--export-cic` across `--jobs 1` vs `--jobs 16`.
  3. In-process `GkProver` soundness, forged-proof rejection, K4 self-test,
     zero-persistent-growth `gk_verify_obligation_ephemeral` (64 VCs, constant
     `pers_count` & `fe.consts.len`), and O(1) `gk_prover_reset_keep_cache` watermark
     rollback check.
  4. Multi-core `--jobs 1` vs `--jobs 0` scaling & verdict parity on
     `godelc/prove/gkernel.gl`, `godelc/prove/auto.gl`, `godelc/codegen/a64_enc.gl`, and
     `godelc/codegen/wasm32.gl`.
  5. TCB hygiene & zero `! Div` check on `godelc/prove/par.gl` and
     `godelc/prove/gkernel.gl`.
"""

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())
RUST_KERNEL = Path(
    os.environ.get("RUST_KERNEL", "/tmp/godel-scratch/target/release/godel-kernel")
)
K1CHECK = Path(
    os.environ.get("GKERNEL_BIN", "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check")
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
import json
SUMMARY_RE = re.compile(r"\[ok\]\s+\S+\s+(\d+) verified")
DECL_LINE_RE = re.compile(r"^\s+(\S+\s+\d+ verified)\s+\(")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_cmd(cmd, cwd=ROOT, env=None):
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, strip_ansi(p.stdout), strip_ansi(p.stderr), dt_ms


def canonicalize_verdicts(out: str) -> list:
    s = strip_ansi(out).strip()
    if s.startswith("{"):
        d = json.loads(s)
        f = d["files"][0]
        return [(x["name"], x["ok"], x["proved"], x["gkernel"], x["refuted"], x["open"], x["budget"]) for x in f["decls"]] + [
            (e.get("kind"), e.get("decl"), e.get("obligation"), e.get("counterexample")) for e in f["errors"]
        ]
    lines = []
    for raw in s.splitlines():
        m = DECL_LINE_RE.match(raw)
        if m:
            lines.append(m.group(1))
        elif "counterexample:" in raw or "obligation `" in raw:
            lines.append(raw.strip())
    return lines


def run_dual_kernel_audit(ndjson: Path, label: str):
    if not RUST_KERNEL.exists():
        raise RuntimeError(f"Missing Rust godel-kernel at {RUST_KERNEL}")
    rc_r, out_r, err_r, _ = run_cmd([str(RUST_KERNEL), str(ndjson)])
    if rc_r != 0 or "0 rejected" not in out_r or "axioms: none" not in out_r:
        raise RuntimeError(
            f"Rust godel-kernel rejected {label} (rc={rc_r}):\n{out_r}\n{err_r}"
        )
    if not K1CHECK.exists():
        raise RuntimeError(f"Missing k1check at {K1CHECK}")
    env = os.environ.copy()
    env["GKERNEL_BIN"] = str(K1CHECK)
    rc_k, out_k, err_k, _ = run_cmd(
        ["sh", str(ROOT / "gkernel/kernel/run.sh"), "--sealed", str(ndjson)],
        env=env,
    )
    if rc_k != 0 or "declined 0 invalid 0 internal 0 native 0" not in out_k:
        raise RuntimeError(
            f"k1check --sealed rejected {label} (rc={rc_k}):\n{out_k}\n{err_k}"
        )
    rk_decl = re.search(r"^declarations: .*$", out_r, re.M)
    k1_line = re.search(r"^T accepted .*$", out_k, re.M)
    print(
        f"  [PASS] dual-kernel audit ({label}): "
        f"godel-kernel=({rk_decl.group(0) if rk_decl else 'ok'}, axioms: none) | "
        f"k1check=({k1_line.group(0) if k1_line else 'ok'})",
        flush=True,
    )


def make_heavy_tail_src(include_refuted: bool) -> str:
    """Generate a module with one large ~40-VC function plus 16 small functions."""
    lines = [
        "module bench_par_steal_stress",
        "import std.vec",
        "",
        "fn heavy_multi_vc(a: Vec<u8>, b: Vec<u8>, n: usize) -> u8",
        "  requires n >= 32",
        "  requires a.len >= n",
        "  requires b.len >= n",
        "{",
        "  var acc: u8 = 0",
    ]
    for i in range(20):
        lines.append(f"  acc = acc +% a[{i}] +% b[{i}]")
    lines.append("  acc")
    lines.append("}")
    lines.append("")
    for k in range(16):
        lines.extend(
            [
                f"fn small_{k}(x: usize, y: usize) -> usize",
                f"  requires x < {50 + k}",
                f"  requires y < {50 + k}",
                f"  ensures result < {100 + 2 * k}",
                "{",
                "  x + y",
                "}",
                "",
            ]
        )
    if include_refuted:
        lines.extend(
            [
                "fn intentional_oob(v: Vec<u8>, i: usize) -> u8 {",
                "  v[i]",
                "}",
                "",
            ]
        )
    return "\n".join(lines)


GK_WATERMARK_HARNESS = """module test_gk_watermark_ephemeral
import std.format
import std.io
import std.slice
import std.time
import std.vec
import godelc.prove.ir
import godelc.prove.auto
import godelc.prove.gkernel
import gkernel.kernel.store

fn main() ! {IO, Alloc, Clock} {
  var gk = gk_prover_new()
  if not gk.prelude_ok {
    println("FAIL: prelude not ok")
    exit(1)
  }
  if not gk_check_forged_rejected(&gk) {
    println("FAIL: forged proof accepted")
    exit(1)
  }
  let (k4_ok, k4_err) = gk_check_k4_self_test(&gk)
  if not k4_ok {
    eprint_bytes(k4_err[..])
    println("FAIL: k4 self-test failed")
    exit(1)
  }
  // 1. Test O(1) watermark rollback via gk_prover_reset_keep_cache (20 resets).
  let t0 = now_ms()
  for _ in 0..20 {
    gk_prover_reset_keep_cache(&gk)
  }
  let dt_reset = now_ms() -% t0
  if not gk.prelude_ok {
    println("FAIL: prelude not ok after watermark reset")
    exit(1)
  }
  if not gk_check_forged_rejected(&gk) {
    println("FAIL: forged proof accepted after watermark reset")
    exit(1)
  }
  // 2. Test zero-persistent-growth ephemeral verification over 64 obligations.
  let pers_before = gk.st.store.pers_count
  let consts_before = gk.fe.consts.len
  for iter in 0..64 {
    var a = arena_new()
    let vx = mk_var(&a, b"x", PsInt)
    let c0 = mk_int(&a, iter as i64)
    let sum_t = mk_add(&a, vx, c0)
    let eq_xx = arena_intern(&a, TkEq(sum_t, sum_t), PsBool)
    let empty_h: Vec<u32> = Vec.new()
    var steps: Vec<ProverCert> = Vec.new()
    steps.push(PcRefl)
    let bundle: CertBundle = { steps, root: 0 }
    let r = gk_verify_obligation_ephemeral(&gk, &a, b"refl_ephemeral", empty_h[..], eq_xx, bundle)
    if not r.cert_ok or not r.gk_ok {
      println("FAIL: valid ephemeral obligation rejected")
      exit(1)
    }
  }
  let pers_after = gk.st.store.pers_count
  let consts_after = gk.fe.consts.len
  if pers_after != pers_before or consts_after != consts_before {
    print_str("FAIL: persistent growth detected: pers ")
    print_u64(pers_before as u64)
    print_str(" -> ")
    print_u64(pers_after as u64)
    print_str(", consts ")
    print_u64(consts_before as u64)
    print_str(" -> ")
    print_u64(consts_after as u64)
    println("")
    exit(1)
  }
  // 3. Test invalid bundle is rejected in ephemeral mode AND still leaves state clean.
  var a_bad = arena_new()
  let empty_h2: Vec<u32> = Vec.new()
  var bad_steps: Vec<ProverCert> = Vec.new()
  bad_steps.push(PcTrue)
  let bad_bundle: CertBundle = { steps: bad_steps, root: 0 }
  let r_bad = gk_verify_obligation_ephemeral(&gk, &a_bad, b"bad_ephemeral", empty_h2[..], a_bad.t_false, bad_bundle)
  if r_bad.gk_ok {
    println("FAIL: forged ephemeral bundle accepted")
    exit(1)
  }
  if gk.st.store.pers_count != pers_before or gk.fe.consts.len != consts_before {
    println("FAIL: failed ephemeral check leaked persistent state")
    exit(1)
  }
  print_str("PASS: watermark 20x reset in ")
  print_u64(dt_reset)
  println(" ms; 64 ephemeral checks with 0 persistent growth; forged rejected")
}
"""


def test_1_determinism_jobs_1_8_16(tmp: Path):
    print("[1/5] Testing bit-identical verdicts across --jobs 1 == --jobs 8 == --jobs 16...", flush=True)
    stress_gl = tmp / "heavy_tail_mixed.gl"
    stress_gl.write_text(make_heavy_tail_src(include_refuted=True))
    verdicts = {}
    rcs = {}
    for j in ["1", "8", "16"]:
        rc, out, err, dt = run_cmd([GODEL, "prove", "--no-cache", "--json", "--jobs", j, str(stress_gl)])
        rcs[j] = rc
        verdicts[j] = canonicalize_verdicts(out)
        if rc == 0:
            raise RuntimeError(f"Expected non-zero rc on mixed fixture (jobs={j}):\n{out}\n{err}")
    if not (rcs["1"] == rcs["8"] == rcs["16"]):
        raise RuntimeError(f"Exit code mismatch across jobs: {rcs}")
    if not (verdicts["1"] == verdicts["8"] == verdicts["16"]) or len(verdicts["1"]) < 18:
        raise RuntimeError(
            f"Verdict mismatch on heavy_tail_mixed.gl:\n1={verdicts['1']}\n8={verdicts['8']}\n16={verdicts['16']}"
        )
    print(
        f"  [PASS] heavy_tail_mixed.gl (--jobs 1 == 8 == 16): {len(verdicts['1'])} verdict entries bit-identical",
        flush=True,
    )

    pv = {}
    for j in ["1", "8", "16"]:
        rc, out, err, dt = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--json",
                "--jobs",
                j,
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                "godelc/prove/par.gl",
            ]
        )
        if rc != 0:
            raise RuntimeError(f"godelc/prove/par.gl failed at jobs={j} (rc={rc}):\n{out[-1000:]}\n{err[-1000:]}")
        pv[j] = canonicalize_verdicts(out)
    if not (pv["1"] == pv["8"] == pv["16"]):
        raise RuntimeError("godelc/prove/par.gl verdict mismatch across --jobs 1/8/16!")
    print(
        f"  [PASS] godelc/prove/par.gl (--jobs 1 == 8 == 16): {len(pv['1'])} decl verdicts bit-identical",
        flush=True,
    )


def test_2_dual_kernel_export_determinism(tmp: Path):
    print("[2/5] Testing dual-kernel --export-cic acceptance & bit-identical export (--jobs 1 vs 16)...", flush=True)
    clean_gl = tmp / "heavy_tail_clean.gl"
    clean_gl.write_text(make_heavy_tail_src(include_refuted=False))
    nd1 = tmp / "clean_j1.ndjson"
    nd16 = tmp / "clean_j16.ndjson"
    rc1, out1, err1, _ = run_cmd(
        [GODEL, "prove", "--no-cache", "--jobs", "1", str(clean_gl), "--export-cic", str(nd1)]
    )
    rc16, out16, err16, _ = run_cmd(
        [GODEL, "prove", "--no-cache", "--jobs", "16", str(clean_gl), "--export-cic", str(nd16)]
    )
    if rc1 != 0 or rc16 != 0:
        raise RuntimeError(f"clean export failed: rc1={rc1} rc16={rc16}\n{out1}\n{out16}\n{err1}\n{err16}")
    if nd1.read_bytes() != nd16.read_bytes():
        raise RuntimeError("--export-cic output differs between --jobs 1 and --jobs 16!")
    print(f"  [PASS] heavy_tail_clean.gl --export-cic: --jobs 1 == --jobs 16 bit-identical ({nd1.stat().st_size} bytes)", flush=True)
    run_dual_kernel_audit(nd16, "heavy_tail_clean.gl")

    nd_par = tmp / "prover_par.ndjson"
    rcp, outp, errp, _ = run_cmd(
        [GODEL, "prove", "--no-cache", "--jobs", "16", "godelc/prove/par.gl", "--export-cic", str(nd_par)]
    )
    if rcp != 0:
        raise RuntimeError(f"prover_par.gl export failed (rc={rcp}):\n{outp[-1000:]}\n{errp[-1000:]}")
    run_dual_kernel_audit(nd_par, "godelc/prove/par.gl")


def test_3_gkenv_watermark_and_ephemeral(tmp: Path):
    print("[3/5] Testing GkProver O(1) watermark reset, 0-growth ephemeral checks, & forged rejection...", flush=True)
    h_gl = tmp / "test_gk_watermark_ephemeral.gl"
    h_bin = tmp / "test_gk_watermark_ephemeral"
    h_gl.write_text(GK_WATERMARK_HARNESS)
    rc_b, out_b, err_b, _ = run_cmd(
        [GODEL, "build", "--no-cache", "--root", str(ROOT), "--path", str(ROOT), "-o", str(h_bin), str(h_gl)]
    )
    if rc_b != 0:
        raise RuntimeError(f"Failed to build watermark harness (rc={rc_b}):\n{out_b}\n{err_b}")
    rc_r, out_r, err_r, _ = run_cmd([str(h_bin)])
    if rc_r != 0 or "PASS: watermark 20x reset" not in out_r:
        raise RuntimeError(f"Watermark harness failed (rc={rc_r}):\n{out_r}\n{err_r}")
    print(f"  [PASS] {out_r.strip()}", flush=True)


def test_4_multicore_scaling_4_modules():
    print("[4/5] Testing multi-core --jobs 1 vs --jobs 0 scaling & parity on 4 benchmark modules...", flush=True)
    targets = [
        ("godelc/prove/gkernel.gl", True),
        ("godelc/prove/auto.gl", True),
        ("godelc/codegen/a64_enc.gl", False),
        ("godelc/codegen/wasm32.gl", False),
    ]
    for rel, expect_zero in targets:
        rc1, out1, err1, dt1 = run_cmd([GODEL, "prove", "--no-cache", "--json", "--jobs", "1", rel])
        rc0, out0, err0, dt0 = run_cmd([GODEL, "prove", "--no-cache", "--json", "--jobs", "0", rel])
        if expect_zero and (rc1 != 0 or rc0 != 0):
            raise RuntimeError(f"{rel} failed unexpectedly: rc1={rc1} rc0={rc0}\n{out0[-800:]}\n{err0[-800:]}")
        if rc1 != rc0:
            raise RuntimeError(f"{rel} rc mismatch between --jobs 1 ({rc1}) and --jobs 0 ({rc0})")
        v1 = canonicalize_verdicts(out1)
        v0 = canonicalize_verdicts(out0)
        if v1 != v0:
            raise RuntimeError(f"{rel} verdict mismatch between --jobs 1 and --jobs 0!")
        speedup = dt1 / dt0 if dt0 > 0 else 1.0
        if dt0 >= dt1:
            raise RuntimeError(f"{rel} failed to speed up under --jobs 0: j1={dt1:.0f}ms j0={dt0:.0f}ms")
        print(
            f"  [PASS] {rel:26s}: --jobs 1 = {dt1:7.0f} ms | --jobs 0 = {dt0:6.0f} ms "
            f"({speedup:.2f}x wall speedup, {len(v0)} decls bit-identical)",
            flush=True,
        )


def test_5_tcb_hygiene():
    print("[5/5] Checking TCB hygiene & zero ! Div on prover_par.gl & prover_gkernel.gl...", flush=True)
    forbidden = [
        (re.compile(r"(?m)^\s*axiom\b"), "axiom"),
        (re.compile(r"\bassume\b"), "assume"),
        (re.compile(r"\bsorry\b"), "sorry"),
        (re.compile(r"@\[extern_c\]"), "@[extern_c]"),
        (re.compile(r"\blinux_clone_thread\b"), "linux_clone_thread"),
        (re.compile(r"!\s*(?:\{[^}]*\bDiv\b[^}]*\}|\bDiv\b)"), "! Div"),
    ]
    for rel in ["godelc/prove/gkernel.gl", "godelc/prove/par.gl"]:
        txt = (ROOT / rel).read_text()
        txt_nc = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        txt_nc = re.sub(r"//[^\n]*", "", txt_nc)
        for pat, name in forbidden:
            m = pat.search(txt_nc)
            if m:
                raise RuntimeError(f"Forbidden construct '{name}' found in {rel}: {m.group(0)!r}")
    print("  [PASS] 0 axioms/assume/sorry/@[extern_c]/linux_clone_thread/!Div", flush=True)


def main() -> int:
    print(f"Running bench_prover_par_steal suite with GODEL={GODEL}", flush=True)
    with tempfile.TemporaryDirectory(prefix="godel_bench_par_steal_") as td:
        tmp = Path(td)
        test_1_determinism_jobs_1_8_16(tmp)
        test_2_dual_kernel_export_determinism(tmp)
        test_3_gkenv_watermark_and_ephemeral(tmp)
        test_4_multicore_scaling_4_modules()
        test_5_tcb_hygiene()
    print("ALL 5/5 bench_prover_par_steal TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
