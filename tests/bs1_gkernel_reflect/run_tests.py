#!/usr/bin/env python3
"""Blind Spot #1: Foundational gkernel Reflective Discharge & Honest Ledger Tests.

Verifies:
1. `./bin/godel prove --self-check --export-cic` installs K4 Pos/Z/RVal + Z.le_split +
   Z.le_lt_absurd + z_add_17_25 with 0 axioms, 0 theory hyps, and passes k1check & Rust kernel.
2. `closed_reflective_obligs.gl` (17 obligations covering ground LIA/absurd/ring/BV,
   bounded i64/u8/2D/side-hyp domains, symbolic ADT/struct axioms, and constructive prop)
   discharges ALL 17 obligations with:
     - section_param_thms == 0
     - theory_hyps_total == 0
     - em_thms == 0
     - closed_cic_thms == 17
     - closed_reflective_steps > 0
     - ZERO opaque theory preamble binders (no Sort(1) Val, no em, no denote_form bridge)
     - valid FNV-1a 64 seal, 0 AxiomDecls, accepted by k1check --sealed & Rust godel-kernel.
3. `honest_mixed_ledger.gl` transparently separates closed CIC theorems (ground/BV/ADT +
   unbounded symbolic LIA closed via `GProve.ZeroHyp.*`) from genuinely section-parameterized
   `Seq` theorems in `meta.ledger` (never hiding them).
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
K1CHECK = os.environ.get(
    "GKERNEL_BIN", "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check"
)
RUST_KERNEL = os.environ.get(
    "RUST_KERNEL", "/tmp/godel-scratch/target/release/godel-kernel"
)
PINS_SCRIPT = str(ROOT / "gkernel" / "kernel" / "data" / "pins.script")


def run_cmd(args, desc):
    p = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True)
    if p.returncode != 0:
        print(f"FAIL ({desc}): {' '.join(args)}", file=sys.stderr)
        if p.stdout:
            print("STDOUT:\n" + p.stdout, file=sys.stderr)
        if p.stderr:
            print("STDERR:\n" + p.stderr, file=sys.stderr)
        sys.exit(1)
    return p.stdout, p.stderr


def fnv1a_64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def parse_ndjson(path: Path):
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    assert len(lines) >= 2, f"too few records in {path}"
    end_obj = json.loads(lines[-1].decode("utf-8"))
    assert "end" in end_obj, f"missing sealed end record in {path}"
    body_bytes = b"".join(lines[:-1])
    expected_fnv = f"{fnv1a_64(body_bytes):016x}"
    actual_fnv = end_obj["end"]["fnv1a64"]
    assert (
        actual_fnv == expected_fnv
    ), f"FNV-1a mismatch in {path}: got {actual_fnv}, expected {expected_fnv}"
    assert end_obj["end"]["records"] == len(lines) - 1

    meta_obj = json.loads(lines[0].decode("utf-8"))
    assert "meta" in meta_obj, f"first line not meta in {path}"
    ledger = meta_obj["meta"].get("ledger")
    assert ledger is not None, f"missing meta.ledger in {path}"

    names = {}
    exprs = {}
    thms = []
    axioms = []
    decls = 0
    for ln in lines[1:-1]:
        obj = json.loads(ln.decode("utf-8"))
        if "in" in obj:
            idx = obj["in"]
            if "str" in obj:
                pre = names.get(obj["str"]["pre"], "")
                names[idx] = (pre + "." if pre else "") + obj["str"]["str"]
            elif "num" in obj:
                pre = names.get(obj["num"]["pre"], "")
                names[idx] = (pre + "." if pre else "") + str(obj["num"]["i"])
        elif "ie" in obj:
            exprs[obj["ie"]] = obj
        elif "thm" in obj:
            thms.append(obj["thm"])
            decls += 1
        elif "axiom" in obj:
            axioms.append(obj["axiom"])
            decls += 1
        elif any(k in obj for k in ("def", "opaque", "inductive", "quot")):
            decls += 1

    assert (
        end_obj["end"]["declarations"] == decls
    ), f"decl count mismatch: end={end_obj['end']['declarations']}, parsed={decls}"
    assert len(axioms) == 0, f"unexpected AxiomDecls in {path}: {axioms}"
    return ledger, names, exprs, thms, decls


def audit_external(label: str, ndjson_path: Path, empty_pre: Path):
    if os.path.isfile(K1CHECK) and os.access(K1CHECK, os.X_OK):
        out, err = run_cmd(
            [K1CHECK, "--sealed", str(empty_pre), PINS_SCRIPT, str(ndjson_path)],
            f"k1check --sealed ({label})",
        )
        assert (
            "declined 0 invalid 0 internal 0 native 0" in out
        ), f"k1check rejected {label}:\n{out}\n{err}"
        summary = [ln for ln in out.splitlines() if ln.startswith("T accepted")][-1]
        print(f"  [k1check --sealed ] {label}: {summary}")
    if os.path.isfile(RUST_KERNEL) and os.access(RUST_KERNEL, os.X_OK):
        out, err = run_cmd([RUST_KERNEL, str(ndjson_path)], f"godel-kernel ({label})")
        assert (
            "0 rejected, 0 hit a limit, 0 not supported" in out
        ), f"godel-kernel rejected {label}:\n{out}\n{err}"
        assert "\naxioms: none\n" in out, f"godel-kernel found axioms in {label}"
        decl_line = [ln for ln in out.splitlines() if ln.startswith("declarations:")][0]
        print(f"  [RUST godel-kernel] {label}: {decl_line} (axioms: none)")


def expr_contains_const(eid, exprs, names, target_name, seen=None):
    if seen is None:
        seen = set()
    if eid in seen or eid not in exprs:
        return False
    seen.add(eid)
    e = exprs[eid]
    if "const" in e:
        return names.get(e["const"]["name"], "") == target_name
    if "app" in e:
        return expr_contains_const(
            e["app"]["fn"], exprs, names, target_name, seen
        ) or expr_contains_const(e["app"]["arg"], exprs, names, target_name, seen)
    if "forallE" in e:
        return expr_contains_const(
            e["forallE"]["type"], exprs, names, target_name, seen
        ) or expr_contains_const(e["forallE"]["body"], exprs, names, target_name, seen)
    if "lam" in e:
        return expr_contains_const(
            e["lam"]["type"], exprs, names, target_name, seen
        ) or expr_contains_const(e["lam"]["body"], exprs, names, target_name, seen)
    return False


def is_em_binder(eid, exprs, names):
    """Detect `forall (P : Sort 0), GProve.Or #0 (GProve.Not #0)`."""
    e = exprs.get(eid, {})
    if "forallE" not in e:
        return False
    dom = exprs.get(e["forallE"]["type"], {})
    if dom.get("sort") != 0:
        return False
    body = e["forallE"]["body"]
    return expr_contains_const(body, exprs, names, "GProve.Or") and expr_contains_const(
        body, exprs, names, "GProve.Not"
    )


def main():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        empty_pre = tmp / "empty_pre.ndjson"
        empty_pre.write_text('{"meta":{"format":{"version":"3.1.0"}}}\n')

        print("=== 1. Self-Check + K4 Pos/Z/RVal Export Audit ===")
        sc_ndjson = tmp / "self_check.ndjson"
        run_cmd(
            [GODEL, "prove", "--self-check", "--export-cic", str(sc_ndjson)],
            "prove --self-check",
        )
        sc_ledger, sc_names, _, sc_thms, _ = parse_ndjson(sc_ndjson)
        print(f"  self_check ledger: {sc_ledger}")
        assert sc_ledger["section_param_thms"] == 0
        assert sc_ledger["theory_hyps_total"] == 0
        assert sc_ledger["em_thms"] == 0
        assert sc_ledger["closed_cic_thms"] >= 3
        sc_thm_names = {sc_names.get(t["name"], "") for t in sc_thms}
        for req_thm in (
            "GProve.Reflect.Z.le_split",
            "GProve.Reflect.Z.le_lt_absurd",
            "GProve.Test.z_add_17_25",
            "GProve.Test.zero_ne_one",
            "GProve.Test.even_id",
        ):
            assert (
                req_thm in sc_thm_names
            ), f"missing expected self-check theorem {req_thm}"
        audit_external("self_check", sc_ndjson, empty_pre)

        print("\n=== 2. 100% Closed Reflective & Structural Obligations ===")
        closed_gl = HERE / "closed_reflective_obligs.gl"
        run_cmd([GODEL, "lint", "--strict", str(closed_gl)], "lint closed_reflective_obligs.gl")
        closed_ndjson = tmp / "closed_reflective_obligs.ndjson"
        run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                str(closed_gl),
                "--export-cic",
                str(closed_ndjson),
            ],
            "prove closed_reflective_obligs.gl",
        )
        c_ledger, c_names, c_exprs, c_thms, _ = parse_ndjson(closed_ndjson)
        print(f"  closed_reflective_obligs ledger: {c_ledger}")
        assert (
            c_ledger["section_param_thms"] == 0
        ), f"expected 0 section_param_thms, got {c_ledger}"
        assert (
            c_ledger["theory_hyps_total"] == 0
        ), f"expected 0 theory_hyps_total, got {c_ledger}"
        assert c_ledger["em_thms"] == 0, f"expected 0 em_thms, got {c_ledger}"
        assert (
            c_ledger["closed_reflective_steps"] > 0
        ), f"expected >0 closed_reflective_steps, got {c_ledger}"

        obl_thms = [
            t for t in c_thms if c_names.get(t["name"], "").startswith("GProve.Thm.")
        ]
        assert len(obl_thms) == 17, f"expected 17 obligation thms, got {len(obl_thms)}"
        assert c_ledger["closed_cic_thms"] == len(obl_thms)

        for t in obl_thms:
            nm = c_names.get(t["name"], "")
            eid = t["type"]
            bidx = 0
            while eid in c_exprs and "forallE" in c_exprs[eid]:
                dom_id = c_exprs[eid]["forallE"]["type"]
                dom_e = c_exprs.get(dom_id, {})
                assert (
                    dom_e.get("sort") != 1
                ), f"{nm} binder[{bidx}] has abstract Sort(1) Val binder!"
                assert not is_em_binder(
                    dom_id, c_exprs, c_names
                ), f"{nm} binder[{bidx}] has unexpected classical em binder!"
                assert not expr_contains_const(
                    dom_id, c_exprs, c_names, "GProve.Reflect.denote_form"
                ), f"{nm} binder[{bidx}] has opaque denote_form theory bridge!"
                eid = c_exprs[eid]["forallE"]["body"]
                bidx += 1
        print(
            f"  [VERIFIED] All {len(obl_thms)}/17 obligation theorems have 0 opaque theory hyps, 0 Val, 0 em, 0 denote_form bridges!"
        )
        audit_external("closed_reflective_obligs", closed_ndjson, empty_pre)

        print("\n=== 3. Honest Mixed Ledger (Closed incl. Symbolic LIA + Section-Param Seq) ===")
        mixed_gl = HERE / "honest_mixed_ledger.gl"
        run_cmd([GODEL, "lint", "--strict", str(mixed_gl)], "lint honest_mixed_ledger.gl")
        mixed_ndjson = tmp / "honest_mixed_ledger.ndjson"
        run_cmd(
            [
                GODEL,
                "prove",
                "--no-cache",
                "--strict-slow",
                "--slow-vc-ms",
                "500",
                str(mixed_gl),
                "--export-cic",
                str(mixed_ndjson),
            ],
            "prove honest_mixed_ledger.gl",
        )
        m_ledger, m_names, _, m_thms, _ = parse_ndjson(mixed_ndjson)
        print(f"  honest_mixed_ledger ledger: {m_ledger}")
        m_obls = [
            t for t in m_thms if m_names.get(t["name"], "").startswith("GProve.Thm.")
        ]
        assert len(m_obls) == 7, f"expected 7 obligation thms, got {len(m_obls)}"
        assert (
            m_ledger["closed_cic_thms"] == 5
        ), f"expected 5 closed_cic_thms (incl. 2 symbolic LIA closed with 0 hyps), got {m_ledger}"
        assert (
            m_ledger["closed_reflective_steps"] >= 4
        ), f"expected >=4 closed_reflective_steps, got {m_ledger}"
        assert (
            m_ledger["section_param_thms"] == 2
        ), f"expected 2 honest section_param_thms for Seq obligations, got {m_ledger}"
        assert m_ledger["em_thms"] == 0, f"expected 0 em_thms, got {m_ledger}"
        assert m_ledger["theory_hyps_total"] >= m_ledger["section_param_thms"]
        assert (
            m_ledger["closed_cic_thms"] + m_ledger["section_param_thms"] == len(m_obls)
        )
        audit_external("honest_mixed_ledger", mixed_ndjson, empty_pre)

        print("\n=== ALL BS1 GKERNEL REFLECTIVE DISCHARGE & HONEST LEDGER TESTS PASSED ===")


if __name__ == "__main__":
    main()
