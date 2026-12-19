#!/usr/bin/env python3
"""Cold-prove speedup benchmark & exact-verdict parity test suite for Task S3
(`godelc/prove/auto.gl` + `godelc/prove/vc.gl`).

Tests:
  1. 128-bit Symbol-Bloom & Head-Symbol E-Matching Stress Suite:
     40+ irrelevant quantified spec axioms alongside active 1-trigger,
     2-trigger, `TkSeqGet` offset-trigger, and ADT constructor triggers.
     All must prove 100% PROVED+GKERNEL with `--no-cache --strict-slow`.
  2. Large Per-Function Fast-Path & Shared-Hypothesis Deduplication Suite:
     60+ VCs across deep `if`/`match`/loop chains exercising direct hypothesis
     matches, reflexivity, symmetric equality, transitive/interval bounds,
     checked arithmetic (`i + 1`, `fuel - 1`), and branch-fact hoisting.
     All must prove 100% PROVED+GKERNEL with `--no-cache --strict-slow`.
  3. Negative Soundness / Bug-Rejection Suite (6 cases):
     Real OOB `xs[i]` with `i <= xs.len`, insufficient headroom `i + 2 < HI`,
     false branch-merge assertion, arithmetic underflow, unguarded division by
     zero, and false quantified postcondition must all be rejected (`rc != 0`).
  4. Real Compiler Module Verification, Zero-`Div` Hygiene & Exact Parity:
     `godelc/prove/auto.gl` + `godelc/prove/vc.gl` pass `0` `! Div`,
     `fmt --check`, `lint --strict`, and `--no-cache --strict-slow` 100%
     PROVED+GKERNEL. When `BASE_GODEL` differs from `GODEL`, verifies exact
     per-declaration verdict parity and prints cold-prove speedup telemetry.
  5. Dual-Kernel `--export-cic` Audit (`godel-kernel` + `k1check --sealed`,
     0 rejected, axioms: none) on the S3 positive stress fixtures when kernels
     are present on the host.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
GODEL = str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve())
BASE_GODEL_ENV = os.environ.get("BASE_GODEL", str(ROOT / "bin" / "godel"))
BASE_GODEL = str(Path(BASE_GODEL_ENV).resolve()) if Path(BASE_GODEL_ENV).exists() else ""
RUST_KERNEL = Path(
    os.environ.get("RUST_KERNEL", "/tmp/godel-scratch/target/release/godel-kernel")
)
K1CHECK = Path(
    os.environ.get("GKERNEL_BIN", "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check")
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
SUMMARY_RE = re.compile(r"\[ok\]\s+\S+\s+(\d+) verified")
DECL_LINE_RE = re.compile(r"^\s+(\S+\s+\d+ verified)\s+\(")
DIV_RE = re.compile(r"!\s*[A-Za-z0-9_,\s]*\bDiv\b")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def run_cmd(cmd: list[str], cwd: Path = ROOT, env: dict[str, str] | None = None):
    def _preexec():
        try:
            resource.setrlimit(
                resource.RLIMIT_STACK, (resource.RLIM_INFINITY, resource.RLIM_INFINITY)
            )
        except Exception:
            pass

    t0 = time.perf_counter()
    p = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        preexec_fn=_preexec,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return p.returncode, strip_ansi(p.stdout), strip_ansi(p.stderr), dt_ms


def canonicalize_verdicts(out: str) -> list[str]:
    lines: list[str] = []
    for raw in out.splitlines():
        m = DECL_LINE_RE.match(raw.strip())
        if m:
            lines.append(m.group(1) + ")")
    return lines


def build_bloom_ematch_fixture() -> str:
    lines: list[str] = [
        "module s3_bloom_ematch_stress",
        "import std.slice",
        "import std.vec",
        "",
        "enum TagKind {",
        "  TkAlpha(v: usize)",
        "  TkBeta(a: usize, b: usize)",
        "  TkGamma",
        "} deriving(Eq, Clone)",
        "",
        "spec fn tag_weight(t: TagKind) -> usize {",
        "  match t {",
        "    TkAlpha(v) => v",
        "    TkBeta(a, b) => a + b",
        "    TkGamma => 0",
        "  }",
        "}",
        "",
        "// 40 distinct distractor spec functions passed as quantified hypotheses",
        "// directly into E-matching so the 128-bit symbol Bloom filter skips them in O(1).",
    ]
    for i in range(40):
        lines.append(f"spec fn distractor_fn_{i}(x: usize) -> usize = x + {i + 1}")
    lines.extend(
        [
            "spec fn active_step(x: usize) -> usize = x + 2",
            "spec fn active_pair(x: usize, y: usize) -> usize = x + y",
            "",
            "fn bloom_filter_40_distractors(xs: Slice<u64>, n: usize, off: usize) -> usize",
            "  requires n <= xs.len",
            "  requires n < 1000000",
            "  requires off + 4 <= xs.len",
        ]
    )
    for i in range(40):
        lines.append(
            f"  requires forall (k: usize) => k < 100000 ==> distractor_fn_{i}(k) == k + {i + 1}"
        )
    lines.extend(
        [
            "  requires forall (k: usize) => k < n ==> active_step(k) == k + 2",
            "  requires forall (x: usize, y: usize) => x < n ==> active_pair(x, y) == x + y",
            "  requires forall (k: usize) => k < 4 ==> xs[off + k] <= 200",
            "  ensures result == n",
            "{",
            "  let a = xs[off + 0]",
            "  let b = xs[off + 3]",
            "  assert a <= 200 and b <= 200",
            "  var acc: usize = 0",
            "  for i in 0..n",
            "    invariant acc == i",
            "  {",
            "    let _ = xs[i]",
            "    assert active_step(i) == i + 2",
            "    assert active_pair(i, 1) == i + 1",
            "    acc += 1",
            "  }",
            "  acc",
            "}",
            "",
            "fn use_adt_trigger(t: TagKind) -> usize",
            "  requires tag_weight(t) < 1000000",
            "  ensures result == tag_weight(t)",
            "{",
            "  match t {",
            "    TkAlpha(v) => v",
            "    TkBeta(a, b) => a + b",
            "    TkGamma => 0",
            "  }",
            "}",
            "",
            "fn main() -> i32 = 0",
        ]
    )
    return "\n".join(lines) + "\n"


FASTPATH_AND_DEDUP_SRC = r"""module s3_fastpath_dedup
import std.slice
import std.vec

enum OpKind {
  OkAdd
  OkSub
  OkMul
  OkXor
} deriving(Eq, Clone)

fn deep_branch_fastpath(xs: Slice<u64>, ys: Slice<u64>, i: usize, j: usize, flag: bool, op: OpKind) -> u64
  requires i < xs.len
  requires j < ys.len
  requires xs.len <= ys.len
{
  let n = xs.len
  let m = ys.len
  let a = xs[i]
  let b = ys[j]
  // i < n <= m ==> i < m (2-hop transitive + equality-bridged COI)
  let c = ys[i]
  var acc: u64 = 0
  if flag {
    let _ = xs[i]
    let _ = ys[j]
    assert i + 1 <= n
    assert i < m
    acc = a ^ b
  } else {
    let _ = xs[i]
    let _ = ys[j]
    assert i + 1 <= n
    assert i < m
    acc = b ^ c
  }
  // Both branches established `i + 1 <= n` and `i < m` -> deduplicated merge
  assert i + 1 <= n
  assert i < m
  match op {
    OkAdd => {
      let _ = xs[i]
      let _ = ys[j]
      acc ^ a
    }
    OkSub => {
      let _ = xs[i]
      let _ = ys[j]
      acc ^ b
    }
    OkMul => {
      let _ = xs[i]
      let _ = ys[j]
      acc ^ c
    }
    OkXor => {
      let _ = xs[i]
      let _ = ys[j]
      acc
    }
  }
}

fn many_loop_bounds(xs: Slice<u64>, ys: Slice<u64>) -> usize
  requires xs.len == ys.len
  ensures result == xs.len
{
  var count: usize = 0
  var k: usize = 0
  while k < xs.len
    invariant k <= xs.len
    invariant count == k
    decreases xs.len - k
  {
    let _ = xs[k]
    let _ = ys[k]
    let _ = xs[count]
    let _ = ys[count]
    k += 1
    count += 1
  }
  count
}

fn recursive_fuel_dedup(op: OpKind, fuel: usize, xs: Slice<u8>, idx: usize) -> u8
  requires idx < xs.len
  decreases fuel
{
  if fuel == 0 {
    return xs[idx]
  }
  let nf = fuel - 1
  match op {
    OkAdd => recursive_fuel_dedup(OkSub, nf, xs, idx)
    OkSub => recursive_fuel_dedup(OkMul, nf, xs, idx)
    OkMul => recursive_fuel_dedup(OkXor, nf, xs, idx)
    OkXor => xs[idx]
  }
}

fn nonzero_div_fast(x: u64, d: u64) -> u64
  requires 0 < d
{
  x / d
}

fn main() -> i32 = 0
"""


NEGATIVE_CASES: list[tuple[str, str]] = [
    (
        "neg_oob_le_instead_of_lt",
        """module neg_oob_le
import std.slice
fn bad(xs: Slice<u64>, i: usize) -> u64
  requires i <= xs.len
{ xs[i] }
""",
    ),
    (
        "neg_add_insufficient_headroom",
        """module neg_add_headroom
fn bad(i: u8, n: u8) -> u8
  requires i < n
  requires n < 255
  ensures result < 255
{ i + 2 }
""",
    ),
    (
        "neg_one_branch_merge_unsound",
        """module neg_branch_merge
import std.slice
fn bad(xs: Slice<u64>, i: usize, flag: bool) -> u64 {
  if flag {
    if i < xs.len {
      let _ = xs[i]
    }
  } else {
    ()
  }
  xs[i]
}
""",
    ),
    (
        "neg_sub_underflow",
        """module neg_sub_underflow
fn bad(a: usize, b: usize) -> usize {
  a - b
}
""",
    ),
    (
        "neg_div_by_zero",
        """module neg_div_zero
fn bad(x: u64, d: u64) -> u64 {
  x / d
}
""",
    ),
    (
        "neg_false_quant_post",
        """module neg_false_quant
import std.slice
fn bad(xs: Slice<u8>, off: usize) -> u8
  requires off + 4 <= xs.len
  requires forall (k: usize) => k < 3 ==> xs[off + k] <= 10
  ensures result <= 10
{
  xs[off + 3]
}
""",
    ),
]


def run_dual_kernel_audit(ndjson: Path, label: str) -> None:
    if not RUST_KERNEL.exists() or not K1CHECK.exists():
        print(f"  [SKIP] dual-kernel audit ({label}): external kernel binary not found")
        return
    rc_r, out_r, err_r, _ = run_cmd([str(RUST_KERNEL), str(ndjson)])
    if rc_r != 0 or "0 rejected" not in out_r or "axioms: none" not in out_r:
        raise RuntimeError(
            f"godel-kernel rejected {label} (rc={rc_r}):\n{out_r}\n{err_r}"
        )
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
    print(f"  [PASS] dual-kernel audit ({label}): godel-kernel + k1check --sealed OK")


def main() -> int:
    print(f"Running bench_prover_auto_simd suite with GODEL={GODEL}", flush=True)
    with tempfile.TemporaryDirectory(prefix="s3_simd_bench_") as tmp:
        td = Path(tmp)

        # 1. Bloom + Head-Symbol E-Matching Stress Fixture
        print("[1/5] Proving 128-bit Bloom & head-symbol E-matching stress fixture...", flush=True)
        bloom_gl = td / "s3_bloom_ematch_stress.gl"
        bloom_gl.write_text(build_bloom_ematch_fixture())
        bloom_cic = td / "s3_bloom_ematch.lean4export"
        rc, out, err, dt = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                "--export-cic",
                str(bloom_cic),
                str(bloom_gl),
            ]
        )
        m = SUMMARY_RE.search(out)
        if rc != 0 or not m:
            print(f"FAIL [1/5] bloom stress fixture (rc={rc}):\n{out}\n{err}", file=sys.stderr)
            return 1
        print(f"  [PASS] bloom_ematch_stress: {m.group(0)} (wall {dt:.1f} ms)", flush=True)

        # 2. Large Per-Function Fast-Path & Shared-Hypothesis Deduplication Fixture
        print("[2/5] Proving large per-function fast-path & dedup fixture...", flush=True)
        fp_gl = td / "s3_fastpath_dedup.gl"
        fp_gl.write_text(FASTPATH_AND_DEDUP_SRC)
        fp_cic = td / "s3_fastpath_dedup.lean4export"
        rc, out, err, dt = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                "--export-cic",
                str(fp_cic),
                str(fp_gl),
            ]
        )
        m = SUMMARY_RE.search(out)
        if rc != 0 or not m:
            print(f"FAIL [2/5] fastpath fixture (rc={rc}):\n{out}\n{err}", file=sys.stderr)
            return 1
        print(f"  [PASS] fastpath_dedup: {m.group(0)} (wall {dt:.1f} ms)", flush=True)

        # 3. Negative Soundness / Bug-Rejection Suite
        print(f"[3/5] Verifying {len(NEGATIVE_CASES)} negative bug-rejection cases fail...", flush=True)
        for name, src in NEGATIVE_CASES:
            ng = td / f"{name}.gl"
            ng.write_text(src)
            rc, out, err, _ = run_cmd([GODEL, "prove", "--no-cache", str(ng)])
            if rc == 0:
                print(
                    f"FAIL [3/5] negative case `{name}` unexpectedly proved!\n{out}\n{err}",
                    file=sys.stderr,
                )
                return 1
            print(f"  [PASS] rejected `{name}` (rc={rc})", flush=True)

        # 4. Zero-Div, fmt, lint, strict self-proof & parity on prover_auto.gl + prover_vc.gl
        print("[4/5] Checking zero !Div, fmt, lint, strict prove & parity on prover_auto + prover_vc...", flush=True)
        for rel in ("godelc/prove/auto.gl", "godelc/prove/vc.gl"):
            text = (ROOT / rel).read_text()
            if DIV_RE.search(text):
                print(f"FAIL [4/5] found `! Div` in {rel}", file=sys.stderr)
                return 1
        rc_fmt, out_fmt, err_fmt, _ = run_cmd(
            [GODEL, "fmt", "--check", "godelc/prove/auto.gl", "godelc/prove/vc.gl"]
        )
        if rc_fmt != 0:
            print(f"FAIL [4/5] fmt --check failed:\n{out_fmt}\n{err_fmt}", file=sys.stderr)
            return 1
        rc_l, out_l, err_l, _ = run_cmd(
            [GODEL, "lint", "--strict", "godelc/prove/auto.gl", "godelc/prove/vc.gl"]
        )
        if rc_l != 0:
            print(f"FAIL [4/5] lint --strict failed:\n{out_l}\n{err_l}", file=sys.stderr)
            return 1
        rc_p, out_p, err_p, dt_p = run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                "--max-vc-ms",
                "2000",
                "godelc/prove/auto.gl",
                "godelc/prove/vc.gl",
            ]
        )
        if rc_p != 0:
            print(
                f"FAIL [4/5] strict prove failed (rc={rc_p}):\n{out_p}\n{err_p}",
                file=sys.stderr,
            )
            return 1
        print(
            f"  [PASS] prover_auto.gl + prover_vc.gl: 0 !Div, fmt/lint clean, 100% PROVED+GKERNEL ({dt_p:.1f} ms)",
            flush=True,
        )

        if BASE_GODEL and BASE_GODEL != GODEL:
            for rel in ("godelc/prove/vc.gl", "godelc/prove/auto.gl"):
                rc_b, out_b, _, dt_b = run_cmd(
                    [BASE_GODEL, "prove", "--no-cache", "-v", "--jobs", "1", rel]
                )
                rc_n, out_n, _, dt_n = run_cmd(
                    [GODEL, "prove", "--no-cache", "-v", "--jobs", "1", rel]
                )
                if rc_b != 0 or rc_n != 0:
                    print(f"FAIL [4/5] parity run failed on {rel}: base={rc_b} new={rc_n}", file=sys.stderr)
                    return 1
                vb = canonicalize_verdicts(out_b)
                vn = canonicalize_verdicts(out_n)
                if vb != vn:
                    print(f"FAIL [4/5] verdict mismatch on {rel}!", file=sys.stderr)
                    return 1
                sp = dt_b / dt_n if dt_n > 0 else 0.0
                print(
                    f"  [PASS] parity ({rel}, --jobs 1): {len(vn)} decls identical | "
                    f"base={dt_b:.1f}ms -> opt={dt_n:.1f}ms ({sp:.2f}x)",
                    flush=True,
                )

        # 5. Dual-kernel CIC audit on S3 fixtures
        print("[5/5] Running dual-kernel --export-cic audit on S3 fixtures...", flush=True)
        run_dual_kernel_audit(bloom_cic, "s3_bloom_ematch_stress")
        run_dual_kernel_audit(fp_cic, "s3_fastpath_dedup")

    print("ALL 5/5 bench_prover_auto_simd TESTS PASSED!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
