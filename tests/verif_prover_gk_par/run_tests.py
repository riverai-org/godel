#!/usr/bin/env python3
"""Verification & QoL test suite for Task V1B.6b (`prover_gkernel.gl` & `prover_par.gl`).

Tests:
  1. Disjunctive early-return `cert_bundle` De Morgan replay (`if not a or b { return }`,
     `if x != 0 or i >= v.len { return }`, nested `or` with `not`, struct guards) ->
     100% PROVED+GKERNEL + dual external kernel (`godel-kernel` + `k1check --sealed`) audit.
  2. In-process `prover_gkernel` TCB checks: forged proof rejected, K4 self-test passes,
     direct `gk_normalize_bundle` De Morgan repair accepted, and honest `internal-cert:`
     diagnostic prefix (`internal-cert: SMT discharged VC, but gkernel rejected proof term: `)
     emitted whenever `gkernel` rejects a proof term.
  3. Schedule-independent determinism: `--jobs 1` vs `--jobs 8` produce bit-identical
     per-declaration verdicts (status, VC counts, counterexamples) on both a mixed
     proved+refuted fixture and `godelc/prove/par.gl` itself.
  4. Dual-kernel `--export-cic` audit (`godel-kernel` + `k1check --sealed`, 0 rejected,
     0 axioms) on both the De Morgan test module and `godelc/prove/par.gl`.
  5. TCB hygiene & anti-gaming scan on `godelc/prove/gkernel.gl` and `godelc/prove/par.gl`.
"""

import os
import re
import subprocess
import sys
import tempfile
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
SUMMARY_RE = re.compile(r"\[ok\]\s+\S+\s+(\d+) verified")
DECL_LINE_RE = re.compile(r"^\s+(\S+\s+\d+ verified)\s+\(")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_cmd(cmd, cwd=ROOT, env=None):
    p = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    return p.returncode, strip_ansi(p.stdout), strip_ansi(p.stderr)


def run_dual_kernel_audit(ndjson: Path, label: str):
    if not RUST_KERNEL.exists():
        raise RuntimeError(f"Missing Rust godel-kernel at {RUST_KERNEL}")
    rc_r, out_r, err_r = run_cmd([str(RUST_KERNEL), str(ndjson)])
    if rc_r != 0 or "0 rejected" not in out_r or "axioms: none" not in out_r:
        raise RuntimeError(
            f"Rust godel-kernel rejected {label} (rc={rc_r}):\n{out_r}\n{err_r}"
        )
    if not K1CHECK.exists():
        raise RuntimeError(f"Missing k1check at {K1CHECK}")
    env = os.environ.copy()
    env["GKERNEL_BIN"] = str(K1CHECK)
    rc_k, out_k, err_k = run_cmd(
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


def canonicalize_verdicts(out: str) -> list[str]:
    """Extract canonical declaration verdict lines with wall-clock ms stripped."""
    lines = []
    for raw in out.splitlines():
        m = DECL_LINE_RE.match(raw.strip())
        if m:
            lines.append(m.group(1) + ")")
        elif "counterexample:" in raw or "obligation `" in raw:
            lines.append(raw.strip())
    return lines


DEMORGAN_SRC = """module test_demorgan_replay
import std.vec

struct Reader: Data {
  buf: Vec<u8>
  pos: usize
  bad: bool
}

fn guard_not_left(v: Vec<u8>, i: usize, ok: bool) -> u8 {
  if not ok or i >= v.len {
    return 0
  }
  v[i]
}

fn guard_not_right(v: Vec<u8>, i: usize, ok: bool) -> u8 {
  if i >= v.len or not ok {
    return 0
  }
  v[i]
}

fn guard_double_not_chain(v: Vec<u8>, i: usize, a: bool, b: bool) -> u8 {
  if not a or not b or i >= v.len {
    return 0
  }
  v[i]
}

fn guard_neq_and_bounds(v: Vec<u8>, i: usize, tag: usize) -> u8 {
  if tag != 0 or i >= v.len {
    return 0
  }
  v[i]
}

fn guard_struct_and_neq(r: Reader, tag: usize) -> u8 {
  if r.bad or tag != 7 or r.pos >= r.buf.len {
    return 0
  }
  r.buf[r.pos]
}

fn guard_multi_index(v: Vec<u8>, i: usize, ok: bool, tag: usize) -> u8 {
  if not ok or tag != 0 or i + 3 >= v.len {
    return 0
  }
  v[i] +% v[i + 3]
}

fn guard_requires_not_or(x: usize, a: bool) -> usize
  requires not (not a or x == 0)
  ensures result > 0
{
  x
}

fn guard_nested_or_not(v: Vec<u8>, i: usize, a: bool, b: bool) -> u8 {
  if i >= v.len or (not a or not b) {
    return 0
  }
  v[i]
}
"""


MIXED_DETERMINISM_SRC = """module test_par_determinism
import std.vec

fn p0(v: Vec<u8>, i: usize, ok: bool) -> u8 {
  if not ok or i >= v.len { return 0 }
  v[i]
}

fn p1(v: Vec<u8>, i: usize, tag: usize) -> u8 {
  if tag != 0 or i >= v.len { return 0 }
  v[i]
}

fn p2(x: usize, y: usize) -> usize
  requires x < 100
  requires y < 100
  ensures result < 200
{
  x + y
}

fn p3(v: Vec<u8>, i: usize, j: usize) -> u8 {
  if i >= v.len or j >= v.len { return 0 }
  v[i] +% v[j]
}

fn p4(v: Vec<u8>, i: usize) -> u8
  requires i < v.len
{
  v[i]
}

fn bad_oob(v: Vec<u8>, i: usize) -> u8 {
  v[i]
}
"""


INTERNAL_CERT_HARNESS = """module test_internal_cert
import std.format
import std.io
import std.slice
import std.vec
import godelc.prove.ir
import godelc.prove.auto
import godelc.prove.gkernel

fn bytes_starts_with(s: Slice<u8>, pre: Slice<u8>) -> bool {
  if s.len < pre.len {
    return false
  }
  for i in 0..pre.len {
    if s[i] != pre[i] {
      return false
    }
  }
  true
}

fn main() ! {IO, Alloc} {
  var gk = gk_prover_new()
  if not gk.prelude_ok {
    println("FAIL: prelude not ok")
    exit(1)
  }
  if not gk_check_forged_rejected(&gk) {
    println("FAIL: forged proof was not rejected")
    exit(1)
  }
  let (k4_ok, k4_err) = gk_check_k4_self_test(&gk)
  if not k4_ok {
    eprint_bytes(k4_err[..])
    println("FAIL: k4 self-test failed")
    exit(1)
  }
  // 1. Deliberately invalid cert bundle -> must classify with honest internal-cert prefix.
  var a1 = arena_new()
  let empty_h: Vec<u32> = Vec.new()
  var bad_steps: Vec<ProverCert> = Vec.new()
  bad_steps.push(PcTrue)
  let bad_bundle: CertBundle = { steps: bad_steps, root: 0 }
  let r_bad = gk_verify_obligation(&gk, &a1, b"bad_cert", empty_h[..], a1.t_false, bad_bundle)
  if r_bad.gk_ok {
    println("FAIL: invalid cert bundle accepted by gkernel")
    exit(1)
  }
  let want_prefix = b"internal-cert: SMT discharged obligation, but gkernel rejected proof term: "
  if not bytes_starts_with(r_bad.error_msg[..], want_prefix) {
    print_str("FAIL: unexpected error_msg: ")
    eprint_bytes(r_bad.error_msg[..])
    exit(1)
  }
  // 2. Direct De Morgan PcNotIntro on non-TkNot goal (`not (not p or q) |- p`) -> must normalize & pass gkernel!
  var a2 = arena_new()
  let vp = mk_var(&a2, b"p", PsBool)
  let vq = mk_var(&a2, b"q", PsBool)
  let np = mk_not(&a2, vp)
  let por = mk_or(&a2, np, vq)
  let npor = mk_not(&a2, por)
  var hyps2: Vec<u32> = Vec.new()
  hyps2.push(npor)
  // Build raw De Morgan bundle that prover_auto produces: PcNotIntro(PcCut(por, PcOrIntroL(PcHyp(1)), PcContra(2, 0)))
  var dm_steps: Vec<ProverCert> = Vec.new()
  dm_steps.push(PcHyp(1))
  dm_steps.push(PcOrIntroL(0))
  dm_steps.push(PcContra(2, 0))
  dm_steps.push(PcCut(por, 1, 2))
  dm_steps.push(PcNotIntro(3))
  let dm_bundle: CertBundle = { steps: dm_steps, root: 4 }
  let r_dm = gk_verify_obligation(&gk, &a2, b"demorgan_not_or", hyps2[..], vp, dm_bundle)
  if not r_dm.cert_ok or not r_dm.gk_ok {
    print_str("FAIL: De Morgan bundle rejected: ")
    eprint_bytes(r_dm.error_msg[..])
    exit(1)
  }
  println("PASS: internal-cert diagnostics + forged rejection + K4 self-test + De Morgan replay")
}
"""


def test_1_demorgan_and_dual_kernel(tmp: Path):
    print("[1/5] Testing disjunctive early-return De Morgan cert_bundle replay + dual-kernel audit...", flush=True)
    gl_path = tmp / "demorgan.gl"
    ndjson = tmp / "demorgan.ndjson"
    gl_path.write_text(DEMORGAN_SRC)
    rc, out, err = run_cmd(
        [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(gl_path), "--export-cic", str(ndjson)]
    )
    if rc != 0:
        raise RuntimeError(f"De Morgan test failed (rc={rc}):\n{out}\n{err}")
    m = SUMMARY_RE.search(out)
    if not m or int(m.group(1)) < 8:
        raise RuntimeError(f"De Morgan suite not 100% verified:\n{out}\n{err}")
    print(f"  [PASS] De Morgan early-return suite: {m.group(1)} verified", flush=True)
    run_dual_kernel_audit(ndjson, "demorgan.gl")


def test_2_internal_cert_and_tcb(tmp: Path):
    print("[2/5] Testing honest internal-cert diagnostics, forged rejection, K4 self-test, & De Morgan normalizer...", flush=True)
    harness_gl = tmp / "test_internal_cert.gl"
    harness_bin = tmp / "test_internal_cert"
    harness_gl.write_text(INTERNAL_CERT_HARNESS)
    rc_b, out_b, err_b = run_cmd(
        [GODEL, "build", "--no-cache", "--root", str(ROOT), "--path", str(ROOT), "-o", str(harness_bin), str(harness_gl)]
    )
    if rc_b != 0:
        raise RuntimeError(f"Failed to build internal-cert harness (rc={rc_b}):\n{out_b}\n{err_b}")
    rc_r, out_r, err_r = run_cmd([str(harness_bin)])
    if rc_r != 0 or "PASS: internal-cert diagnostics" not in out_r:
        raise RuntimeError(f"internal-cert harness failed (rc={rc_r}):\n{out_r}\n{err_r}")
    print(f"  [PASS] {out_r.strip()}", flush=True)


def test_3_jobs1_vs_jobs8_determinism(tmp: Path):
    print("[3/5] Testing --jobs 1 vs --jobs 8 bit-identical verdicts...", flush=True)
    mix_gl = tmp / "mixed.gl"
    mix_gl.write_text(MIXED_DETERMINISM_SRC)
    rc1, out1, err1 = run_cmd([GODEL, "prove", "--no-cache", "--json", "--jobs", "1", str(mix_gl)])
    rc8, out8, err8 = run_cmd([GODEL, "prove", "--no-cache", "--json", "--jobs", "8", str(mix_gl)])
    if rc1 != rc8 or rc1 == 0:
        raise RuntimeError(f"Expected identical non-zero rc on mixed fixture: rc1={rc1} rc8={rc8}\n{out1}\n{out8}")
    import json
    def norm_json(s):
        d = json.loads(s)
        f = d["files"][0]
        return (f["ok"], [(x["name"], x["ok"], x["proved"], x["gkernel"], x["refuted"], x["open"]) for x in f["decls"]], f["errors"])
    n1, n8 = norm_json(out1), norm_json(out8)
    if n1 != n8 or len(n1[1]) < 4:
        raise RuntimeError(f"Verdict mismatch between --jobs 1 and --jobs 8 on mixed.gl:\n--jobs 1:\n{n1}\n--jobs 8:\n{n8}")
    print(f"  [PASS] mixed.gl --jobs 1 vs --jobs 8: {len(n1[1])} decls bit-identical", flush=True)

    rcp1, outp1, errp1 = run_cmd(
        [GODEL, "prove", "--no-cache", "-v", "--jobs", "1", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", "godelc/prove/par.gl"]
    )
    rcp8, outp8, errp8 = run_cmd(
        [GODEL, "prove", "--no-cache", "-v", "--jobs", "8", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", "godelc/prove/par.gl"]
    )
    if rcp1 != 0 or rcp8 != 0:
        raise RuntimeError(f"prover_par.gl failed: rc1={rcp1} rc8={rcp8}\n{outp1[-1000:]}\n{outp8[-1000:]}")
    vp1 = canonicalize_verdicts(outp1)
    vp8 = canonicalize_verdicts(outp8)
    if vp1 != vp8:
        raise RuntimeError(f"prover_par.gl verdict mismatch between --jobs 1 and --jobs 8:\n{vp1}\nvs\n{vp8}")
    mp = SUMMARY_RE.search(outp8)
    if not mp:
        raise RuntimeError(f"prover_par.gl summary parse failed:\n{outp8[-500:]}")
    print(
        f"  [PASS] godelc/prove/par.gl --jobs 1 vs --jobs 8: "
        f"{len(vp1)} decls ({mp.group(1)} verified) bit-identical",
        flush=True,
    )


def test_4_dual_kernel_export_prover_par(tmp: Path):
    print("[4/5] Testing dual-kernel --export-cic acceptance on godelc/prove/par.gl...", flush=True)
    ndjson = tmp / "prover_par.ndjson"
    rc, out, err = run_cmd(
        [GODEL, "prove", "--no-cache", "--jobs", "8", "godelc/prove/par.gl", "--export-cic", str(ndjson)]
    )
    if rc != 0:
        raise RuntimeError(f"prove --export-cic prover_par.gl failed (rc={rc}):\n{out[-1500:]}\n{err[-1500:]}")
    m = SUMMARY_RE.search(out)
    if not m:
        raise RuntimeError(f"prover_par.gl not 100% proved on export:\n{out[-1000:]}")
    run_dual_kernel_audit(ndjson, "godelc/prove/par.gl")


def test_5_tcb_hygiene():
    print("[5/5] Checking TCB hygiene & anti-gaming constraints on prover_gkernel.gl & prover_par.gl...", flush=True)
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
        # Strip comments before checking
        txt_nc = re.sub(r"/\*.*?\*/", "", txt, flags=re.S)
        txt_nc = re.sub(r"//[^\n]*", "", txt_nc)
        for pat, name in forbidden:
            m = pat.search(txt_nc)
            if m:
                raise RuntimeError(f"Forbidden construct '{name}' found in {rel}: {m.group(0)!r}")
    par_txt = (ROOT / "godelc/prove/par.gl").read_text()
    if "thread_spawn(" not in par_txt:
        raise RuntimeError("godelc/prove/par.gl must dispatch workers via std.sync.thread_spawn")
    print("  [PASS] 0 axioms/assume/sorry/@[extern_c]/linux_clone_thread/!Div; thread_spawn verified", flush=True)


def main() -> int:
    print(f"Running verif_prover_gk_par suite with GODEL={GODEL}", flush=True)
    with tempfile.TemporaryDirectory(prefix="godel_verif_gk_par_") as td:
        tmp = Path(td)
        test_1_demorgan_and_dual_kernel(tmp)
        test_2_internal_cert_and_tcb(tmp)
        test_3_jobs1_vs_jobs8_determinism(tmp)
        test_4_dual_kernel_export_prover_par(tmp)
        test_5_tcb_hygiene()
    print("ALL 5/5 verif_prover_gk_par TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
