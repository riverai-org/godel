#!/usr/bin/env python3
"""Soundness regressions for the IEEE-754 float prover.

Usage: python3 tests/soundness_regressions/run_tests.py [--godel ./bin/godel]

The prover must not accept float postconditions that are false under IEEE 754. Every function in
`ieee_float_false.gl` must stay unproved (and `godel test` shows each one failing on a concrete
input); every function in `ieee_float_true.gl` must prove. `ieee_float_known.gl` holds the known
remaining cases (`==` on values that hold floats, generic `Eq` code at f32, a resolved generic
method's float result), which need a language or typing decision; they are reported, not failed.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
REL = HERE.relative_to(ROOT)

FP_FALSE = [
    "assoc", "fmax_naive", "eq_refl", "eq_bits", "eq_recip", "zero_bits", "mul_one", "sub_self",
    "trichotomy", "not_lt_ge", "grows", "cancel", "add_comm_nonan", "field_refl", "slice_refl",
    "eq_refl64", "eq_bits64", "sum_refl", "let_sum_refl", "var_sum_refl", "max_refl", "max_payload_refl",
    "first_payload_refl", "tuple_let_refl",
]

# False at run time but still proved, pending a language decision (see ieee_float_known.gl).
FP_KNOWN = [
    "struct_refl", "nested_refl", "enum_refl", "option_refl", "tuple_refl", "slice_eq_refl", "last_refl",
    "map_sum_refl", "fold_refl", "gen_at_f32",
]

FAILURES: list[str] = []


def run(godel: str, args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run([godel, *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def expect(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILURES.append(name)


def prove_json(godel: str, rel: str) -> dict:
    res = run(godel, ["prove", "--no-cache", "--json", "--color=never", rel])
    try:
        return json.loads(res.stdout)
    except json.JSONDecodeError:
        return {"files": [], "stdout": res.stdout, "stderr": res.stderr}


def decls_of(report: dict) -> dict[str, dict]:
    return {d["name"]: d for f in report.get("files", []) for d in f.get("decls", [])}


def test_fp(godel: str) -> None:
    print("=== float prover: IEEE 754 semantics ===")
    false_rel = str(REL / "ieee_float_false.gl")
    decls = decls_of(prove_json(godel, false_rel))
    for name in FP_FALSE:
        d = decls.get(name)
        expect(f"false postcondition `{name}` is not proved", d is not None and not d["ok"],
               "missing from report" if d is None else f"proved={d['proved']} open={d['open']}")
    res = run(godel, ["test", "--no-cache", "--color=never", false_rel])
    expect("`godel test` breaks every false postcondition on a concrete input", res.returncode == 0,
           (res.stdout + res.stderr).strip()[-400:])
    known_rel = str(REL / "ieee_float_known.gl")
    kdecls = decls_of(prove_json(godel, known_rel))
    expect("ieee_float_known.gl reports every known case", all(n in kdecls for n in FP_KNOWN),
           f"missing: {[n for n in FP_KNOWN if n not in kdecls]}")
    for name in FP_KNOWN:
        d = kdecls.get(name)
        if d is None:
            continue
        if d["ok"]:
            print(f"  [KNOWN] false postcondition `{name}` still proves (ieee_float_known.gl)")
        else:
            print(f"  [KNOWN RED IS GREEN] `{name}` no longer proves: move it to ieee_float_false.gl")
    res = run(godel, ["test", "--no-cache", "--color=never", known_rel])
    expect("`godel test` breaks every known case on a concrete input", res.returncode == 0,
           (res.stdout + res.stderr).strip()[-400:])
    true_rel = str(REL / "ieee_float_true.gl")
    report = prove_json(godel, true_rel)
    files = report.get("files", [])
    for name, d in decls_of(report).items():
        expect(f"true postcondition `{name}` is proved", d["ok"], f"open={d['open']} refuted={d['refuted']}")
    expect("ieee_float_true.gl proves with 0 open", len(files) == 1 and files[0]["ok"],
           json.dumps(report.get("summary", report))[:400])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default=str(ROOT / "bin" / "godel"))
    args = ap.parse_args()
    godel = str(pathlib.Path(args.godel).resolve())
    print(f"Soundness regressions with: {godel}")
    test_fp(godel)
    if FAILURES:
        print(f"\n{len(FAILURES)} soundness regression(s) FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("\nALL SOUNDNESS REGRESSIONS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
