#!/usr/bin/env python3
"""End-to-End Verification & Soundness Test Suite for PILLAR_1:
  - Proof-Gated Trap Elision (`anf.gl`, `anflower.gl`, `anf_vc_bridge.gl`)
  - General `Slice<T>` Header & Window SROA + Interprocedural Multi-Slice
    Parameter Scalarization (`lin_sroa.gl`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = Path(__file__).resolve().parent
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run(cmd, cwd=ROOT, check=True, env=None):
    p = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        print(f"FAIL (rc={p.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if p.stdout:
            print(p.stdout, file=sys.stderr)
        if p.stderr:
            print(p.stderr, file=sys.stderr)
        sys.exit(1)
    return p


def main() -> None:
    tmp_root = Path(os.environ.get("TMPDIR", "/tmp/godel-scratch/pillar1"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root), prefix="p1_test_") as td:
        work = Path(td)

        # 1. Positive Slice SROA test (checked == unchecked parity)
        chk_bin = work / "test_slice_sroa_chk"
        unc_bin = work / "test_slice_sroa_unc"
        run([GODEL, "build", "--no-cache", "-q", "-o", str(chk_bin), str(TEST_DIR / "test_slice_sroa.gl")])
        run([GODEL, "build", "--no-cache", "--unchecked", "-q", "-o", str(unc_bin), str(TEST_DIR / "test_slice_sroa.gl")])
        out_c = run([str(chk_bin)]).stdout.strip()
        out_u = run([str(unc_bin)]).stdout.strip()
        assert out_c == "PASS test_slice_sroa" and out_u == "PASS test_slice_sroa", (out_c, out_u)
        print("[ok] test_slice_sroa (checked == unchecked)")

        # 2. Negative soundness test: entry __req__ trap preserved even when window promoted
        req_bin = work / "neg_req_trap"
        run([GODEL, "build", "--no-cache", "-q", "-o", str(req_bin), str(TEST_DIR / "neg_req_trap.gl")])
        p = run([str(req_bin)], check=False)
        assert p.returncode != 0, f"neg_req_trap MUST trap in checked mode! stdout={p.stdout!r}"
        print(f"[ok] neg_req_trap trapped cleanly (rc={p.returncode})")

        # 3. Negative soundness test: no speculative hoisting past conditional branch, OOB still traps
        oob_bin = work / "neg_oob_window_trap"
        run([GODEL, "build", "--no-cache", "-q", "-o", str(oob_bin), str(TEST_DIR / "neg_oob_window_trap.gl")])
        p = run([str(oob_bin)], check=False)
        assert "SAFE_BRANCH_OK" in p.stdout, f"Safe branch spuriously trapped! stdout={p.stdout!r} stderr={p.stderr!r}"
        assert p.returncode != 0, f"OOB branch MUST trap in checked mode! stdout={p.stdout!r}"
        print(f"[ok] neg_oob_window_trap safe-branch ok + OOB trapped cleanly (rc={p.returncode})")

        # 4. Negative soundness test: unproved checked arithmetic overflow MUST trap
        arith_bin = work / "neg_unproved_arith_trap"
        run([GODEL, "build", "--no-cache", "-q", "-o", str(arith_bin), str(TEST_DIR / "neg_unproved_arith_trap.gl")])
        p = run([str(arith_bin)], check=False)
        assert p.returncode != 0, f"neg_unproved_arith_trap MUST trap in checked mode!"
        print(f"[ok] neg_unproved_arith_trap trapped cleanly (rc={p.returncode})")

        # 5. End-to-end transitive `GPROVE_FILE_V2` cache + proof-gated ANF lowering driver
        proj = work / "pg_proj"
        proj.mkdir()
        helper_gl = proj / "helper.gl"
        entry_gl = proj / "entry.gl"
        helper_gl.write_text(
            "module helper\n\n"
            "fn helper_add(x: u32, y: u32) -> u32\n"
            "  requires x <= 1000 and y <= 1000\n"
            "  ensures bound: result <= 2000\n"
            "{\n"
            "  x + y\n"
            "}\n"
        )
        entry_gl.write_text(
            "module entry\n"
            "import helper\n\n"
            "struct Boxed: Copy { v: u32 }\n\n"
            "trait MyOp<T> {\n"
            "  fn do_op(x: T, y: u32) -> u32\n"
            "}\n\n"
            "impl MyOp<Boxed> {\n"
            "  fn do_op(x, y) = x.v + y\n"
            "}\n\n"
            "fn call_inst_op(b: Boxed) -> u32\n"
            "  requires b.v <= 1000\n"
            "{\n"
            "  MyOp.do_op(b, 1)\n"
            "}\n\n"
            "fn proved_add(a: u32, b: u32) -> u32\n"
            "  requires a <= 1000 and b <= 1000\n"
            "{\n"
            "  helper_add(a, b) + 1\n"
            "}\n\n"
            "fn unproved_add(a: u32, b: u32) -> u32\n"
            "  requires a <= 1000 and b <= 1000\n"
            "{\n"
            "  a + b\n"
            "}\n\n"
            "fn unverified_ops(x: u64, y: u64, s: i32) -> (u64, u8, i32) {\n"
            "  (x + y, x as u8, -s)\n"
            "}\n\n"
            "fn main() {\n"
            "  let _ = proved_add(10, 20)\n"
            "  let _ = unproved_add(10, 20)\n"
            "  let _ = unverified_ops(1, 2, 3)\n"
            "  let _ = call_inst_op({ v: 7 })\n"
            "}\n"
        )
        # Build driver and run populate -> verify transitive GPROVE_FILE_V2 cache + proof-gated ANF lowering!
        cache_dir = proj / "target" / "cache" / "prove"
        cache_dir.mkdir(parents=True, exist_ok=True)
        drv_bin = work / "test_proof_gate_driver"
        run([GODEL, "build", "--no-cache", "-q", "-o", str(drv_bin), str(TEST_DIR / "test_proof_gate_driver.gl")])
        rt_gl = ROOT / "godelc" / "codegen" / "rt.gl"
        prelude_gl = ROOT / "std" / "prelude.gl"
        out_d = run(
            [str(drv_bin), str(rt_gl), str(prelude_gl), "helper.gl", "entry.gl", str(cache_dir), "populate"],
            cwd=proj,
        ).stdout.strip()
        assert out_d == "PASS test_proof_gate_driver", out_d
        print("[ok] test_proof_gate_driver (transitive GPROVE_FILE_V2 + ANF proof-gating + certifier)")

        # 6. Tamper test: corrupt 1 byte in every file_*.gprove -> driver MUST fail closed!
        gprove_files = list(cache_dir.glob("file_*.gprove"))
        assert len(gprove_files) >= 2, f"expected >=2 file_*.gprove records, found {len(gprove_files)}"
        for gf in gprove_files:
            raw = bytearray(gf.read_bytes())
            raw[len(raw) // 2] ^= 0x01
            gf.write_bytes(bytes(raw))
        p_tamper = run(
            [str(drv_bin), str(rt_gl), str(prelude_gl), "helper.gl", "entry.gl", str(cache_dir), "verify_only"],
            cwd=proj,
            check=False,
        )
        assert p_tamper.returncode != 0, "Tampered GPROVE_FILE_V2 cache MUST be rejected!"
        print("[ok] tampered GPROVE_FILE_V2 cache rejected cleanly")

    print("ALL PILLAR_1 TESTS PASSED")


if __name__ == "__main__":
    main()
