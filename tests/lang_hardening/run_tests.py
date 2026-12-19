#!/usr/bin/env python3
"""Task R2 verification harness: language hardening, borrow soundness,
godel.rt / error[unsupported] migration, zero-lint frontend, and regressions."""

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.environ.get("GODEL", os.path.join(ROOT, "bin", "godel"))

OWNED_FRONTEND_FILES = [
    "godelc/codegen/rt.gl",
    "godelc/elab/load/eload.gl",
    "godelc/elab/ctx/xcx.gl",
    "godelc/elab/check/core.gl",
    "godelc/elab/check/expr.gl",
    "godelc/elab/check/stmt.gl",
    "godelc/elab/check/pat.gl",
    "godelc/elab/check/app.gl",
    "godelc/elab/check/call.gl",
    "godelc/elab/check/class.gl",
    "godelc/elab/check/fx.gl",
    "godelc/elab/driver/prog.gl",
    "godelc/elab/check/rows.gl",
    "godelc/elab/check/term.gl",
    "godelc/elab/spec/spck.gl",
    "godelc/front/scope.gl",
    "godelc/front/lex.gl",
    "godelc/front/parse.gl",
]

passed = 0
failed = 0


def run_cmd(cmd, cwd=ROOT, timeout=300):
    p = subprocess.run(
        cmd,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


def check(name, ok, detail=""):
    global passed, failed
    if ok:
        passed += 1
        print(f"  [PASS] {name}")
    else:
        failed += 1
        print(f"  [FAIL] {name}")
        if detail:
            for line in detail.strip().splitlines()[:12]:
                print(f"         {line}")


def expect_reject(tmpdir, label, src, must_match=None):
    path = os.path.join(tmpdir, f"{label}.gl")
    with open(path, "w") as f:
        f.write(src)
    rc, out, err = run_cmd([GODEL, "check", path])
    combined = out + "\n" + err
    ok = rc != 0
    if ok and must_match is not None:
        ok = bool(re.search(must_match, combined))
    check(
        f"reject: {label}",
        ok,
        f"rc={rc}\n{combined}" if not ok else "",
    )


def main():
    print(f"Running R2 language hardening suite with GODEL={GODEL}")
    with tempfile.TemporaryDirectory(prefix="r2_hardening_") as tmp:
        # 1. Positive end-to-end test: build (native A64) + run (Lin interpreter)
        print("\n[1] Struct-held views, reborrows, nested patterns, & godel_* intrinsics")
        test_gl = os.path.join(ROOT, "tests", "lang_hardening", "test_lang_hardening.gl")
        # Wait: make sure no bug in test_lang_hardening.gl (like Slice.copy_from length mismatch)!
        out_bin = os.path.join(tmp, "test_lang_hardening")
        rc, out, err = run_cmd([GODEL, "build", "--no-cache", test_gl, "-o", out_bin])
        check("build test_lang_hardening.gl", rc == 0, out + err)
        if rc == 0:
            rc_run, out_run, err_run = run_cmd([out_bin])
            expected = "buf_writer=428 view_buf=114 nested=187 runtime=514"
            check(
                "native exec test_lang_hardening",
                rc_run == 0 and out_run.strip() == expected,
                f"rc={rc_run} got={out_run.strip()!r} expected={expected!r} err={err_run}",
            )
        rc_i, out_i, err_i = run_cmd([GODEL, "run", test_gl])
        expected = "buf_writer=428 view_buf=114 nested=187 runtime=514"
        check(
            "interp run test_lang_hardening",
            rc_i == 0 and out_i.strip() == expected,
            f"rc={rc_i} got={out_i.strip()!r} expected={expected!r} err={err_i}",
        )

        # 2. Existing view-field accept repros
        print("\n[2] Existing view-field ACCEPT repros")
        for rel, exp in [
            ("tests/lib/repro/lin_view_field_accept.gl", "2 4 7 9 0 0"),
            ("tests/lib/repro/lin_view_field_accept_disjoint.gl", "2 1 0 0 0 2 0 0 0"),
            ("tests/lib/repro/front_view_field_arg.gl", "2"),
        ]:
            b = os.path.join(tmp, os.path.basename(rel) + ".bin")
            rc, out, err = run_cmd([GODEL, "build", "--no-cache", rel, "-o", b])
            if rc == 0:
                rc2, out2, err2 = run_cmd([b])
                check(
                    f"accept {rel}",
                    rc2 == 0 and out2.strip() == exp,
                    f"rc={rc2} got={out2.strip()!r} exp={exp!r} err={err2}",
                )
            else:
                check(f"accept {rel}", False, out + err)

        # 3. Soundness negative tests (immutability, aliasing B2, shared-view V4, source-in-use V4, view-overlap V4/B3)
        print("\n[3] Soundness negative tests (spck + elab borrow/exclusivity)")
        for rel, pat in [
            ("tests/lib/repro/lin_view_field_reject_shared.gl", r"borrow\.shared-view"),
            ("tests/lib/repro/lin_view_field_reject_source.gl", r"borrow\.source-in-use"),
            ("tests/lib/repro/lin_view_field_reject_overlap.gl", r"borrow\.view-overlap"),
        ]:
            rc, out, err = run_cmd([GODEL, "check", rel])
            combined = out + "\n" + err
            check(
                f"reject {rel}",
                rc != 0 and bool(re.search(pat, combined)),
                f"rc={rc}\n{combined}",
            )

        expect_reject(
            tmp,
            "immutable_let_struct_store",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn main() {
  var raw: [u8; 4] = [0; 4]
  let w: BufWriter = { dst: raw[..], pos: 0 }
  w.dst[0] = 42
}
""",
            r"not assignable",
        )

        expect_reject(
            tmp,
            "immutable_param_struct_store",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn bad(w: BufWriter) {
  w.dst[0] = 42
}
fn main() {
  var raw: [u8; 4] = [0; 4]
  let w: BufWriter = { dst: raw[..], pos: 0 }
  bad(w)
}
""",
            r"not assignable",
        )

        expect_reject(
            tmp,
            "immutable_let_struct_reborrow",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn fill(mut s: Slice<u8>) { s[0] = 1 }
fn main() {
  var raw: [u8; 4] = [0; 4]
  let w: BufWriter = { dst: raw[..], pos: 0 }
  fill(&w.dst)
}
""",
            r"must be a `var`, a `mut` parameter or a part of one",
        )

        expect_reject(
            tmp,
            "alias_same_slice_field",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn alias2(mut a: Slice<u8>, mut b: Slice<u8>) { a[0] = 1; b[0] = 2 }
fn main() {
  var raw: [u8; 4] = [0; 4]
  var w: BufWriter = { dst: raw[..], pos: 0 }
  alias2(&w.dst, &w.dst)
}
""",
            r"overlapping|borrow\.overlap",
        )

        expect_reject(
            tmp,
            "alias_whole_and_subslice",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn alias2(mut a: Slice<u8>, mut b: Slice<u8>) { a[0] = 1; b[0] = 2 }
fn main() {
  var raw: [u8; 8] = [0; 8]
  var w: BufWriter = { dst: raw[..], pos: 0 }
  alias2(&w.dst, &w.dst[0..4])
}
""",
            r"overlapping|borrow\.overlap",
        )

        expect_reject(
            tmp,
            "alias_overlapping_subranges",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn alias2(mut a: Slice<u8>, mut b: Slice<u8>) { a[0] = 1; b[0] = 2 }
fn main() {
  var raw: [u8; 8] = [0; 8]
  var w: BufWriter = { dst: raw[..], pos: 0 }
  alias2(&w.dst[0..4], &w.dst[3..8])
}
""",
            r"overlapping|borrow\.overlap",
        )

        expect_reject(
            tmp,
            "alias_nested_slice_field",
            """
view struct Inner { dst: Slice<u8> }
view struct Outer { inner: Inner }
fn alias2(mut a: Slice<u8>, mut b: Slice<u8>) { a[0] = 1; b[0] = 2 }
fn main() {
  var raw: [u8; 4] = [0; 4]
  var o: Outer = { inner: { dst: raw[..] } }
  alias2(&o.inner.dst, &o.inner.dst)
}
""",
            r"overlapping|borrow\.overlap",
        )

        expect_reject(
            tmp,
            "shared_let_array_backing_store",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn main() {
  let raw: [u8; 4] = [1, 2, 3, 4]
  var w: BufWriter = { dst: raw[..], pos: 0 }
  w.dst[0] = 99
}
""",
            r"borrow\.shared-view",
        )

        expect_reject(
            tmp,
            "shared_param_slice_reborrow",
            """
view struct BufWriter { dst: Slice<u8>, pos: usize }
fn fill(mut s: Slice<u8>) { s[0] = 1 }
fn bad(xs: Slice<u8>) {
  var w: BufWriter = { dst: xs, pos: 0 }
  fill(&w.dst)
}
fn main() {
  let raw: [u8; 4] = [1, 2, 3, 4]
  bad(raw[..])
}
""",
            r"borrow\.shared-view",
        )

        # 4. Zero `stage0.unsupported` / `stage 0` relics in diagnostics & binary
        print("\n[4] Zero stage0.unsupported & godel.rt runtime naming")
        unsup_gl = os.path.join(tmp, "unsup_diag.gl")
        with open(unsup_gl, "w") as f:
            f.write("fn main() {\n  let l: List<u32> = 7 :: Nil\n}\n")
        rc, out, err = run_cmd([GODEL, "check", unsup_gl])
        combined = out + "\n" + err
        check(
            "diagnostic uses error[unsupported] without stage0",
            rc != 0
            and "error[unsupported]:" in combined
            and "stage0.unsupported" not in combined
            and "stage 0" not in combined,
            combined,
        )

        rc_str, out_str, _ = run_cmd(["strings", GODEL])
        if rc_str == 0:
            check(
                "compiler binary uses godel.rt / <godel runtime> with 0 stage0.rt / stage0.unsupported",
                ("godel.rt" in out_str)
                and ("<godel runtime>" in out_str)
                and ("stage0.rt" not in out_str)
                and ("<stage0 runtime>" not in out_str)
                and ("stage0.unsupported" not in out_str),
                "found legacy stage0 strings in compiler binary",
            )

        # 5. Zero precedence lint warnings across all owned godelc/ frontend modules
        print("\n[5] Precedence lint --strict across all 18 owned frontend modules")
        rc, out, err = run_cmd([GODEL, "lint", "--strict"] + OWNED_FRONTEND_FILES)
        check(
            "lint --strict == 0 warnings",
            rc == 0 and (out + err) == "",
            out + err,
        )

        # 6. Full regression checks: demos/httpd/httpd.gl, tests/unified_std_smoke.gl, bench/prover/suite.gl
        print("\n[6] Regression suite (httpd, unified_std_smoke, bench/prover/suite)")
        httpd_bin = os.path.join(tmp, "httpd")
        rc, out, err = run_cmd(
            [GODEL, "build", "--no-cache", "demos/httpd/httpd.gl", "-o", httpd_bin]
        )
        check("build demos/httpd/httpd.gl", rc == 0, out + err)
        if rc == 0:
            rc_ht, out_ht, err_ht = run_cmd([httpd_bin, "selftest"])
            check("demos/httpd selftest", rc_ht == 0, out_ht + err_ht)

        rc, out, err = run_cmd([GODEL, "test", "tests/unified_std_smoke.gl"])
        check("tests/unified_std_smoke.gl", rc == 0, out + err)

        rc, out, err = run_cmd([GODEL, "check", "bench/prover/suite.gl"])
        check("check bench/prover/suite.gl", rc == 0, out + err)
        rc, out, err = run_cmd([GODEL, "prove", "bench/prover/suite.gl"])
        check("prove bench/prover/suite.gl", rc == 0, out + err)

    print(f"\nSummary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
