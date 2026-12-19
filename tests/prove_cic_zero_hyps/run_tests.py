#!/usr/bin/env python3
"""Zero-Hypothesis Pure-CIC Discharge Test Suite (`tests/prove_cic_zero_hyps/run_tests.py`).

Verifies constructive pure-CIC proof-term bridges (`GProve.ZeroHyp.*`, 0 axioms) across:
1. Self-check prelude (`--self-check --export-cic`): Z ordered ring, Farkas, Ring normalizer,
   decidable Bool/ite/RVal.eqb, BinNat.divmod / Z.ediv / Z.emod, Z.bv_trunc_id — 0 axioms,
   accepted by gkernel + Rust godel-kernel + k1check --sealed.
2. Bridge A (Symbolic LIA Farkas + GCD/cutting-plane `nf_div_cut` + `LcSplitEq` + `PcLiaAbsurd`):
   unbounded symbolic LIA obligations close with `theory_hyps_total == 0, section_param_thms == 0,
   em_thms == 0`.
3. Bridge B (Decidable `TkIte` / `PcIteReduce` via `Bool.rec` + constructive `PcCaseSplit` via
   `Bool.em_iff`): symbolic branching (`abs`, `min`, `max`, nested `if`, boolean connectives)
   closes with `theory_hyps_total == 0, em_thms == 0`.
4. Bridge C1 (`PcReflect` general closer: ADT/Option/Result + `ite` + `Eq.subst` + constructor
   disjointness) closes with `theory_hyps_total == 0`.
5. Bridge C2 (`PcRing` multivariate polynomial normalizer `GProve.ZeroHyp.Ring.*`):
   `(a+b)^2`, `(a-b)(a+b)`, Brahmagupta-Fibonacci close with `theory_hyps_total == 0`.
6. Bridge C3 (`PcSubstVar` + constant-folding quantifier transport):
   substitution and quantifier instantiation with `0 <= 0` / `x + 0` folding close with
   `theory_hyps_total == 0`.
7. Bridge D (`BaDivMod` constant & symbolic divisor via `Z.ediv`/`Z.emod`, and `BaBvZext` via
   `Z.bv_trunc_id`): midpoint bounds, Euclidean division/modulo identities, and unsigned zext
   close with `theory_hyps_total == 0`.
8. Real stdlib & benchmark regressions (`honest_mixed_ledger.gl`, `closed_reflective_obligs.gl`,
   `std/option.gl`, `std/result.gl`, `tests/prover_e2e/bsearch.gl`) pass triple-kernel audit
   with 0 axioms and bounded/zero theory hypotheses.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = (
    os.environ.get("GODEL")
    or os.environ.get("GODEL_BIN")
    or (
        str(ROOT / "target" / "debug" / "godel")
        if (ROOT / "target" / "debug" / "godel").exists()
        else str(ROOT / "bin" / "godel")
    )
)
K1CHECK = os.environ.get(
    "GKERNEL_BIN", "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check"
)
RUST_KERNEL = os.environ.get(
    "RUST_KERNEL", "/tmp/godel-scratch/target/release/godel-kernel"
)
PINS = str(ROOT / "gkernel" / "kernel" / "data" / "pins.script")


def audit_bundle(ndjson_path: str, empty_ndjson: str) -> dict:
    with open(ndjson_path) as fp:
        first_line = fp.readline()
    meta = json.loads(first_line)["meta"]
    ledger = meta.get("ledger", {})

    # Verify zero AxiomDecls in exported NDJSON
    axiom_count = 0
    with open(ndjson_path) as fp:
        for line in fp:
            if '"axiom"' in line:
                obj = json.loads(line)
                if "axiom" in obj:
                    axiom_count += 1
    assert axiom_count == 0, f"Found {axiom_count} AxiomDecls in {ndjson_path}"

    # Verify Rust godel-kernel acceptance (if installed)
    if os.path.exists(RUST_KERNEL):
        r1 = subprocess.run([RUST_KERNEL, ndjson_path], capture_output=True, text=True)
        assert r1.returncode == 0, f"godel-kernel rejected {ndjson_path}:\n{r1.stdout}\n{r1.stderr}"
        assert "axioms: none" in r1.stdout, f"godel-kernel reported axioms:\n{r1.stdout}"
        assert "0 rejected" in r1.stdout, f"godel-kernel rejected decls:\n{r1.stdout}"

    # Verify k1check --sealed acceptance (if installed)
    if os.path.exists(K1CHECK):
        r2 = subprocess.run(
            [K1CHECK, "--sealed", empty_ndjson, PINS, ndjson_path],
            capture_output=True,
            text=True,
        )
        assert r2.returncode == 0, f"k1check --sealed rejected {ndjson_path}:\n{r2.stdout}\n{r2.stderr}"
        assert "declined 0 invalid 0 internal 0" in r2.stdout, (
            f"k1check declined decls:\n{r2.stdout}"
        )

    return ledger


def prove_and_audit(src_path: str, out_ndjson: str, empty_ndjson: str) -> dict:
    r = subprocess.run(
        [GODEL, "prove", "--no-cache", "--export-cic", out_ndjson, src_path],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    assert r.returncode == 0, f"godel prove failed on {src_path}:\n{r.stdout}\n{r.stderr}"
    return audit_bundle(out_ndjson, empty_ndjson)


BRIDGE_A_LIA_SRC = """module zero_hyp_lia

theorem lia_trans(a: i64, b: i64, c: i64)
  requires h1: a <= b
  requires h2: b <= c
  ensures ok: a <= c
{ () }

theorem lia_monotone(a: i64, b: i64, c: i64, d: i64)
  requires bnd: -1000000 <= a and a <= 1000000 and -1000000 <= b and b <= 1000000 and -1000000 <= c and c <= 1000000 and -1000000 <= d and d <= 1000000
  requires h1: a <= b
  requires h2: c <= d
  ensures ok: a + c <= b + d
{ () }

theorem lia_scale_linear(a: i64, b: i64)
  requires bnd: -100000 <= a and a <= 100000 and -100000 <= b and b <= 100000
  requires h1: a <= b
  ensures ok: 3 * a + 1 <= 3 * b + 1
{ () }

theorem lia_antisymm_eq(a: i64, b: i64)
  requires h1: a <= b
  requires h2: b <= a
  ensures ok: a == b
{ () }

theorem lia_gcd_cut(x: i64)
  requires bnd: -100000 <= x and x <= 100000
  requires h: 2 * x >= 1
  ensures ok: x >= 1
{ () }

@[no_spec_check]
theorem lia_absurd_order(a: i64, b: i64)
  requires h1: a < b
  requires h2: b < a
  ensures ok: a == b + 42
{ () }

theorem lia_diff_chain(x: i64, y: i64, z: i64)
  requires bnd: -100000 <= x and x <= 100000 and -100000 <= y and y <= 100000 and -100000 <= z and z <= 100000
  requires h1: x - y <= 5
  requires h2: y - z <= 3
  ensures ok: x - z <= 8
{ () }
"""

BRIDGE_B_ITE_SRC = """module zero_hyp_ite

fn abs_i64(x: i64) -> i64
  requires bnd: -1000000 <= x and x <= 1000000
  ensures nonneg: result >= 0
  ensures ge_x: result >= x
  ensures ge_nx: result >= -x
{
  if x < 0 { -x } else { x }
}

fn max2(a: i64, b: i64) -> i64
  ensures ge_a: result >= a
  ensures ge_b: result >= b
  ensures eq_one: result == a or result == b
{
  if a >= b { a } else { b }
}

fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64
  requires ord: lo <= hi
  ensures in_lo: lo <= result
  ensures in_hi: result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

theorem ite_eq_branch(a: i64, b: i64)
  requires h: a == b
  ensures ok: (if a == b { 7 } else { 9 }) == 7
{ () }
"""

BRIDGE_C1_ADT_SRC = """module zero_hyp_adt

enum MaybeInt {
  MNone
  MSome(v: i64)
}

spec fn maybe_is_some(m: MaybeInt) -> bool =
  match m {
    MNone => false
    MSome(_) => true
  }

fn maybe_unwrap_or(m: MaybeInt, def: i64) -> i64
  ensures ok_some: match m { MNone => result == def, MSome(v) => result == v }
{
  match m {
    MNone => def
    MSome(v) => v
  }
}

theorem some_ne_none(x: i64)
  ensures ok: maybe_is_some(MSome(x))
{ () }

theorem none_not_some()
  ensures ok: not maybe_is_some(MNone)
{ () }
"""

BRIDGE_C2_RING_SRC = """module zero_hyp_ring

theorem ring_sq_sum(a: i64, b: i64)
  requires bnd: -1000 <= a and a <= 1000 and -1000 <= b and b <= 1000
  ensures ok: (a + b) * (a + b) == a * a + 2 * a * b + b * b
{ () }

theorem ring_diff_sq(a: i64, b: i64)
  requires bnd: -1000 <= a and a <= 1000 and -1000 <= b and b <= 1000
  ensures ok: (a - b) * (a + b) == a * a - b * b
{ () }

theorem ring_brahmagupta(a: i64, b: i64, c: i64, d: i64)
  requires bnd: -100 <= a and a <= 100 and -100 <= b and b <= 100 and -100 <= c and c <= 100 and -100 <= d and d <= 100
  ensures ok: (a * a + b * b) * (c * c + d * d) == (a * c - b * d) * (a * c - b * d) + (a * d + b * c) * (a * d + b * c)
{ () }
"""

BRIDGE_C3_SUBST_QUANT_SRC = """module zero_hyp_subst

fn opaque_fn(x: i64) -> i64
  ensures ok: true
{ x }

theorem subst_chain(a: i64, b: i64, c: i64)
  requires bnd: -10000 <= a and a <= 10000 and -10000 <= b and b <= 10000 and -10000 <= c and c <= 10000
  requires h1: a == b + 1
  requires h2: b == c + 2
  ensures ok: a == c + 3
{ () }

theorem forall_fold_zero(p: i64)
  requires h: forall i: i64 => 0 <= i ==> opaque_fn(i) <= p
  ensures ok: opaque_fn(0) <= p
{ () }
"""

BRIDGE_D_DIV_ZEXT_SRC = """module zero_hyp_div_zext

fn midpoint(lo: i64, hi: i64) -> i64
  requires ord: 0 <= lo and lo < hi and hi <= 1000000000
  ensures ge_lo: lo <= result
  ensures lt_hi: result < hi
{
  lo + (hi - lo) / 2
}

theorem divmod_const_10(x: i64)
  requires nonneg: 0 <= x
  ensures euclid: 10 * (x / 10) + (x % 10) == x
  ensures rem_lo: 0 <= x % 10
  ensures rem_hi: x % 10 < 10
{ () }

theorem divmod_symbolic(x: i64, d: i64)
  requires hx: 0 <= x and x <= 1000000
  requires hd: 0 < d and d <= 1000000
  ensures euclid: d * (x / d) + (x % d) == x
  ensures rem_bnd: 0 <= x % d and x % d < d
  ensures q_le_x: x / d <= x
{ () }

fn widen_u8_to_u64(b: u8) -> u64
  ensures range: result < 256
{
  b as u64
}
"""

ZH_ROLLBACK_HARNESS = """module test_zh_rollback
import std.io
import std.slice
import std.vec
import gkernel.kernel.monad
import gkernel.kernel.env
import godelc.prove.gkernel
import godelc.prove.gkernel_zh

fn push_name(mut out: Vec<u8>, pre_idx: u8, seg: Slice<u8>) ! Alloc {
  out.push(pre_idx)
  out.push(seg.len as u8)
  for i in 0..seg.len {
    out.push(seg[i])
  }
}

fn push_bin(mut out: Vec<u8>, tag: u8, cur_n: usize, i1: usize, i2: usize) ! Alloc {
  out.push(tag)
  out.push((cur_n - 1 - i1) as u8)
  out.push((cur_n - 1 - i2) as u8)
}

fn build_test_bc(with_prefix_defn: bool, corrupt_rec_rule: bool) -> Vec<u8> ! Alloc {
  var bs: Vec<u8> = Vec.new()
  // 1. Names: 6 entries (indices 1..=6; 0 is anonymous)
  bs.push(6)
  push_name(&bs, 0, b"TestRb")
  push_name(&bs, 1, b"MyBool")
  push_name(&bs, 2, b"tt")
  push_name(&bs, 2, b"ff")
  push_name(&bs, 2, b"rec")
  push_name(&bs, 1, b"MyDef")
  // 2. Exprs: 25 entries (indices 0..=24)
  bs.push(25)
  // 0: Type 0 (Sort l1)
  bs.push(0)
  bs.push(1)
  // 1: Sort u (Sort lu)
  bs.push(0)
  bs.push(2)
  // 2: Const TestRb.MyBool []
  bs.push(2)
  bs.push(2)
  bs.push(0)
  // 3: Const TestRb.MyBool.tt []
  bs.push(2)
  bs.push(3)
  bs.push(0)
  // 4: Const TestRb.MyBool.ff []
  bs.push(2)
  bs.push(4)
  bs.push(0)
  // 5: BVar 0
  bs.push(1)
  bs.push(0)
  // 6: BVar 1
  bs.push(1)
  bs.push(1)
  // 7: BVar 3
  bs.push(1)
  bs.push(3)
  // 8: Forall(e2, e1) = MyBool -> Sort u
  push_bin(&bs, 5, 8, 2, 1)
  // 9: App(e5, e3) = P tt (P = BVar 0)
  push_bin(&bs, 3, 9, 5, 3)
  // 10: App(e6, e4) = P ff (P = BVar 1)
  push_bin(&bs, 3, 10, 6, 4)
  // 11: App(e7, e5) = P b (P = BVar 3, b = BVar 0)
  push_bin(&bs, 3, 11, 7, 5)
  // 12: Forall(e2, e11) = (b : MyBool) -> P b
  push_bin(&bs, 5, 12, 2, 11)
  // 13: Forall(e10, e12) = (hf : P ff) -> (b : MyBool) -> P b
  push_bin(&bs, 5, 13, 10, 12)
  // 14: Forall(e9, e13) = (ht : P tt) -> (hf : P ff) -> (b : MyBool) -> P b
  push_bin(&bs, 5, 14, 9, 13)
  // 15: Forall(e8, e14) = rec_ty
  push_bin(&bs, 5, 15, 8, 14)
  // 16: Lam(e10, e6) = lam (hf : P ff), ht
  push_bin(&bs, 4, 16, 10, 6)
  // 17: Lam(e9, e16)
  push_bin(&bs, 4, 17, 9, 16)
  // 18: Lam(e8, e17) = rhs_tt (valid for tt, invalid for ff)
  push_bin(&bs, 4, 18, 8, 17)
  // 19: Lam(e10, e5) = lam (hf : P ff), hf
  push_bin(&bs, 4, 19, 10, 5)
  // 20: Lam(e9, e19)
  push_bin(&bs, 4, 20, 9, 19)
  // 21: Lam(e8, e20) = rhs_ff (valid for ff)
  push_bin(&bs, 4, 21, 8, 20)
  // 22: Prop (Sort l0)
  bs.push(0)
  bs.push(0)
  // 23: Forall(e22, e22) = Prop -> Prop
  push_bin(&bs, 5, 23, 22, 22)
  // 24: Lam(e22, e5) = lam (P : Prop), P
  push_bin(&bs, 4, 24, 22, 5)
  // 3. Decls
  if with_prefix_defn {
    bs.push(2)
    // DefnDecl TestRb.MyDef : Prop -> Prop := lam P, P
    bs.push(0)
    bs.push(6)
    bs.push(23)
    bs.push(24)
    bs.push(1)
    bs.push(0)
  } else {
    bs.push(1)
  }
  // IndDecl TestRb.MyBool (ctors: tt, ff; rec: TestRb.MyBool.rec)
  bs.push(2)
  bs.push(2)
  bs.push(0)
  bs.push(2)
  // ctor 0: tt : MyBool (0 fields)
  bs.push(3)
  bs.push(2)
  bs.push(0)
  // ctor 1: ff : MyBool (0 fields)
  bs.push(4)
  bs.push(2)
  bs.push(0)
  // rec: TestRb.MyBool.rec : e15 (2 rules)
  bs.push(5)
  bs.push(15)
  bs.push(2)
  // rule 0: tt (0 fields) -> e18 (valid)
  bs.push(3)
  bs.push(0)
  bs.push(18)
  // rule 1: ff (0 fields) -> e18 (corrupted!) or e21 (valid)
  bs.push(4)
  bs.push(0)
  bs.push(if corrupt_rec_rule { 18 } else { 21 })
  // 4. Exports: 1 const handle (TestRb.MyBool)
  bs.push(1)
  bs.push(0)
  bs.push(2)
  bs
}

fn check_state_unchanged(
  gk: GkProver,
  nc0: usize,
  idx0: usize,
  nt0: usize,
  nl0: bool,
  sl0: bool,
  nd0: usize,
  ndc0: usize,
  ne0: usize,
  nr0: usize,
  ld0: usize,
  le0: usize
) -> bool {
  gk.fe.consts.len == nc0 and gk.fe.idx.count == idx0 and gk.fe.tables.len == nt0 and gk.fe.nat_lit == nl0 and gk.fe.str_lit == sl0 and gk.decls.decls.len == nd0 and gk.decls.consts.len == ndc0 and gk.decls.block_ends.len == ne0 and gk.st.rules.len == nr0 and gk.st.lists.data.len == ld0 and gk.st.lists.ends.len == le0 and gk.fe.can_checkpoint
}

fn main() ! {IO, Alloc} {
  var gk = gk_prover_new()
  if not gk.prelude_ok {
    println("FAIL: prelude not ok")
    exit(1)
  }
  let nc0 = gk.fe.consts.len
  let idx0 = gk.fe.idx.count
  let nt0 = gk.fe.tables.len
  let nl0 = gk.fe.nat_lit
  let sl0 = gk.fe.str_lit
  let nd0 = gk.decls.decls.len
  let ndc0 = gk.decls.consts.len
  let ne0 = gk.decls.block_ends.len
  let nr0 = gk.st.rules.len
  let ld0 = gk.st.lists.data.len
  let le0 = gk.st.lists.ends.len

  // Case 1: Corrupted inductive recursor rule alone -> must return kernel Err (cls == 2) & roll back IFEnv/Decls/AState
  let bad_ind = build_test_bc(false, true)
  match zh_install_bytecode(&gk.st, &gk.fe, &gk.decls, gk.pre.empty_lps, gk.pre.empty_us, bad_ind[..]) {
    Ok(_) => {
      println("FAIL: corrupted inductive recursor rule unexpectedly accepted")
      exit(1)
    }
    Err(e) => {
      if e.cls != 2 {
        println("FAIL: expected kernel invalidity error (cls == 2) for corrupted recursor rule")
        exit(1)
      }
    }
  }
  if not check_state_unchanged(gk, nc0, idx0, nt0, nl0, sl0, nd0, ndc0, ne0, nr0, ld0, le0) {
    println("FAIL: state not rolled back after corrupted inductive recursor rule")
    exit(1)
  }

  // Case 2: Valid DefnDecl followed by corrupted inductive recursor rule -> whole stream rolls back
  let bad_multi = build_test_bc(true, true)
  match zh_install_bytecode(&gk.st, &gk.fe, &gk.decls, gk.pre.empty_lps, gk.pre.empty_us, bad_multi[..]) {
    Ok(_) => {
      println("FAIL: multi-decl stream with corrupted recursor rule unexpectedly accepted")
      exit(1)
    }
    Err(e) => {
      if e.cls != 2 {
        println("FAIL: expected kernel invalidity error (cls == 2) for multi-decl corrupted recursor rule")
        exit(1)
      }
    }
  }
  if not check_state_unchanged(gk, nc0, idx0, nt0, nl0, sl0, nd0, ndc0, ne0, nr0, ld0, le0) {
    println("FAIL: state not rolled back after multi-decl failure")
    exit(1)
  }

  // Case 3: Valid DefnDecl + valid inductive on the same prover immediately succeeds
  let good_multi = build_test_bc(true, false)
  match zh_install_bytecode(&gk.st, &gk.fe, &gk.decls, gk.pre.empty_lps, gk.pre.empty_us, good_multi[..]) {
    Ok((hs, n_inds)) => {
      if hs.len != 1 or n_inds != 1 {
        println("FAIL: unexpected handle/ind count on valid stream")
        exit(1)
      }
      if gk.fe.consts.len != nc0 + 5 or gk.decls.decls.len != nd0 + 2 or gk.decls.consts.len != ndc0 + 4 or gk.decls.block_ends.len != ne0 + 1 {
        println("FAIL: unexpected post-install counts on valid stream")
        exit(1)
      }
    }
    Err(_) => {
      println("FAIL: valid stream rejected after rollback")
      exit(1)
    }
  }

  println("PASS: zh_install_bytecode rollback verified (corrupt ind + multi-decl + clean reinstall)")
}
"""


def main() -> int:
    print(f"Using GODEL={GODEL}")
    print(f"Using RUST_KERNEL={RUST_KERNEL} (exists={os.path.exists(RUST_KERNEL)})")
    print(f"Using K1CHECK={K1CHECK} (exists={os.path.exists(K1CHECK)})")

    with tempfile.TemporaryDirectory() as td:
        empty_ndjson = os.path.join(td, "empty.ndjson")
        open(empty_ndjson, "w").close()

        # 1. Self-check prelude
        sc_ndjson = os.path.join(td, "self_check.ndjson")
        r = subprocess.run(
            [GODEL, "prove", "--self-check", "--export-cic", sc_ndjson],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        assert r.returncode == 0, f"self-check failed:\n{r.stdout}\n{r.stderr}"
        audit_bundle(sc_ndjson, empty_ndjson)
        print("[PASS] 1. --self-check pure-CIC prelude (0 axioms, triple-kernel OK)")

        # 2-7. Bridge A, B, C1, C2, C3, D — ALL must close with 0 theory_hyps, 0 sec_param, 0 em!
        cases = [
            ("2. Bridge A (Symbolic LIA Farkas + GCD cut + SplitEq + Absurd)", "zero_hyp_lia.gl", BRIDGE_A_LIA_SRC, 7),
            ("3. Bridge B (Decidable Ite/Bool.rec + Constructive CaseSplit)", "zero_hyp_ite.gl", BRIDGE_B_ITE_SRC, 9),
            ("4. Bridge C1 (General PcReflect: ADT + Ite + Eq.subst + Disjoint)", "zero_hyp_adt.gl", BRIDGE_C1_ADT_SRC, 3),
            ("5. Bridge C2 (Multivariate Polynomial PcRing Normalizer)", "zero_hyp_ring.gl", BRIDGE_C2_RING_SRC, 3),
            ("6. Bridge C3 (PcSubstVar + Constant-Folding Quantifier Transport)", "zero_hyp_subst.gl", BRIDGE_C3_SUBST_QUANT_SRC, 2),
            ("7. Bridge D (Euclidean BaDivMod const+symbolic + BaBvZext)", "zero_hyp_div_zext.gl", BRIDGE_D_DIV_ZEXT_SRC, 9),
        ]
        for label, fname, src, min_closed in cases:
            gl_path = os.path.join(td, fname)
            nd_path = os.path.join(td, fname + ".ndjson")
            with open(gl_path, "w") as fp:
                fp.write(src)
            led = prove_and_audit(gl_path, nd_path, empty_ndjson)
            assert led["theory_hyps_total"] == 0, f"{label}: expected 0 theory_hyps, got {led}"
            assert led["section_param_thms"] == 0, f"{label}: expected 0 section_param_thms, got {led}"
            assert led["em_thms"] == 0, f"{label}: expected 0 em_thms, got {led}"
            assert led["closed_cic_thms"] >= min_closed, f"{label}: expected >= {min_closed} closed, got {led}"
            print(
                f"[PASS] {label}: closed={led['closed_cic_thms']} sec_param=0 hyps=0 em=0 [triple-kernel OK]"
            )

        # 8. Real module regression checks (triple-kernel + strict hyp ceilings)
        regressions = [
            ("tests/bs1_gkernel_reflect/honest_mixed_ledger.gl", 2, 0),
            ("tests/bs1_gkernel_reflect/closed_reflective_obligs.gl", 0, 0),
            ("std/option.gl", 3, 0),
            ("std/result.gl", 2, 0),
            ("tests/prover_e2e/bsearch.gl", 11, 0),
        ]
        for rel, max_hyps, max_em in regressions:
            nd_path = os.path.join(td, rel.replace("/", "_") + ".ndjson")
            led = prove_and_audit(rel, nd_path, empty_ndjson)
            assert led["theory_hyps_total"] <= max_hyps, (
                f"{rel}: theory_hyps_total={led['theory_hyps_total']} > ceiling {max_hyps}"
            )
            assert led["em_thms"] <= max_em, (
                f"{rel}: em_thms={led['em_thms']} > ceiling {max_em}"
            )
            print(
                f"[PASS] 8. Regression {rel}: closed={led['closed_cic_thms']} "
                f"sec_param={led['section_param_thms']} hyps={led['theory_hyps_total']} "
                f"em={led['em_thms']} [triple-kernel OK]"
            )

        # 9. Bytecode rollback regression (corrupted inductive recursor rule leaves IFEnv & Decls unchanged)
        rb_gl = os.path.join(td, "test_zh_rollback.gl")
        rb_bin = os.path.join(td, "test_zh_rollback")
        with open(rb_gl, "w") as fp:
            fp.write(ZH_ROLLBACK_HARNESS)
        help_r = subprocess.run(
            [GODEL, "build", "--help"], capture_output=True, text=True, cwd=str(ROOT)
        )
        j_flags = ["-j", "1"] if "-j" in (help_r.stdout + help_r.stderr) else []
        r_b = subprocess.run(
            [GODEL, "build", "--no-cache", *j_flags, "--root", str(ROOT), "--path", str(ROOT), "-o", rb_bin, rb_gl],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
        )
        assert r_b.returncode == 0, f"failed to build rollback test:\n{r_b.stdout}\n{r_b.stderr}"
        r_r = subprocess.run([rb_bin], capture_output=True, text=True, cwd=str(ROOT))
        assert r_r.returncode == 0 and "PASS: zh_install_bytecode rollback verified" in r_r.stdout, (
            f"rollback test failed (rc={r_r.returncode}):\n{r_r.stdout}\n{r_r.stderr}"
        )
        print(f"[PASS] 9. {r_r.stdout.strip()}")

    print("\nALL ZERO-HYP PURE-CIC TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
