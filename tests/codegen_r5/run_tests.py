#!/usr/bin/env python3
"""Verification & benchmark harness for AArch64 Codegen Round 5 (R5).

Usage:
  GODEL=./s2 python3 tests/codegen_r5/run_tests.py
  GODEL=./s2 BASELINE_GODEL=./bin/godel python3 tests/codegen_r5/run_tests.py
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH_GL = ROOT / "tests" / "codegen_r5" / "bench_r5.gl"
CPU_SUITE_GL = ROOT / "bench" / "cpu" / "suite.gl"
AEAD_DEMO_GL = ROOT / "demos" / "aead_tunnel" / "main.gl"
GODEL_ENTRY_GL = ROOT / "godelc" / "cli" / "godel.gl"

OWNED_BACKEND_FILES = [
    "godelc/mach/ir/mach.gl",
    "godelc/mach/opt/opt.gl",
    "godelc/mach/isel/back_lower.gl",
    "godelc/mach/regalloc/regalloc.gl",
    "godelc/codegen/a64_enc.gl",
]


def run_cmd(cmd, cwd=ROOT, check=True):
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if check and r.returncode != 0:
        print(f"COMMAND FAILED ({r.returncode}): {' '.join(cmd)}", file=sys.stderr)
        if r.stdout:
            print("STDOUT:\n" + r.stdout[-3000:], file=sys.stderr)
        if r.stderr:
            print("STDERR:\n" + r.stderr[-3000:], file=sys.stderr)
        sys.exit(1)
    return r


def godel_asm(godel_bin: str, gl_file: Path, fn_filter: str, unchecked: bool = False) -> str:
    cmd = [godel_bin, "asm", str(gl_file), "--fn", fn_filter, "--color", "never"]
    if unchecked:
        cmd.insert(2, "--unchecked")
    return run_cmd(cmd).stdout


def parse_asm_words(asm_text: str):
    """Extract list of (offset_hex, word_u32, text_rest) from `godel asm` output."""
    out = []
    for line in asm_text.splitlines():
        m = re.match(r"^\s+([0-9a-f]+)\s+([0-9a-f]{8})\s+(.*)$", line)
        if m:
            out.append((m.group(1), int(m.group(2), 16), m.group(3).strip()))
    return out


def is_tbz_or_tbnz(word: int) -> bool:
    return (word & 0x7E000000) == 0x36000000


def is_cbz_or_cbnz(word: int) -> bool:
    return (word & 0x7E000000) == 0x34000000


def check_asm_patterns(godel_bin: str, tmpdir: Path):
    print("[1/5] Verifying AArch64 assembly patterns via `godel asm` & `objdump -d`...")

    # 1. tbz / tbnz bit-test fusion
    bm_asm = godel_asm(godel_bin, BENCH_GL, "r5_bitmask_probe")
    bm_words = parse_asm_words(bm_asm)
    tbz_hits = [(off, w) for off, w, _ in bm_words if is_tbz_or_tbnz(w)]
    assert len(tbz_hits) >= 8, (
        f"Expected >=8 tbz/tbnz instructions in r5_bitmask_probe, got {len(tbz_hits)}:\n{bm_asm}"
    )
    print(f"  PASS tbz/tbnz fusion: {len(tbz_hits)} single-inst bit-test branches in r5_bitmask_probe")

    # Also verify via objdump -d on compiled binary if objdump is installed
    bench_bin = tmpdir / "bench_r5_new"
    run_cmd([godel_bin, "build", "--no-cache", str(BENCH_GL), "-o", str(bench_bin)])
    if shutil.which("objdump"):
        od = run_cmd(["objdump", "-d", str(bench_bin)]).stdout
        od_tbz = re.findall(r"\b(?:tbz|tbnz)\b", od)
        assert len(od_tbz) >= 8, f"objdump -d found only {len(od_tbz)} tbz/tbnz mnemonics"
        print(f"  PASS objdump -d confirmed {len(od_tbz)} literal tbz/tbnz mnemonics in ELF")

    # 2. cbz / cbnz fusion + 2-arm Option switch collapse
    cbz_asm = godel_asm(godel_bin, BENCH_GL, "r5_cbz_probe")
    cbz_words = parse_asm_words(cbz_asm)
    cbz_hits = [(off, w) for off, w, _ in cbz_words if is_cbz_or_cbnz(w)]
    assert len(cbz_hits) >= 4, (
        f"Expected >=4 cbz/cbnz instructions in r5_cbz_probe, got {len(cbz_hits)}:\n{cbz_asm}"
    )
    assert "br      x16" not in cbz_asm, f"2-arm Option match still used indirect jump table:\n{cbz_asm}"
    print(f"  PASS cbz/cbnz fusion & 2-arm Option collapse: {len(cbz_hits)} cbz/cbnz, 0 indirect jump tables")

    # 3. Dense 32-arm VM dispatch -> O(1) jump table
    vm_asm = godel_asm(godel_bin, BENCH_GL, "r5_vm_dispatch_step")
    jt_load = next((op for op in ("ldrb", "ldrh", "ldrsw") if op in vm_asm), None)
    assert jt_load is not None and "br      x16" in vm_asm, (
        f"Expected O(1) jump table in r5_vm_dispatch_step:\n{vm_asm}"
    )
    print(f"  PASS dense 32-arm VM switch -> O(1) PC-relative jump table ({jt_load} + adr + add + br)")

    # 4. Sparse 24-arm lexer switch -> O(log2 N) binary-search tree
    lex_asm = godel_asm(godel_bin, BENCH_GL, "r5_sparse_lexer_class")
    blo_hits = re.findall(r"\bb\.lo\b", lex_asm)
    assert len(blo_hits) >= 5, (
        f"Expected >=5 O(log N) binary-search b.lo pivots in r5_sparse_lexer_class, got {len(blo_hits)}:\n{lex_asm}"
    )
    print(f"  PASS sparse 24-arm lexer switch -> O(log2 N) BST ({len(blo_hits)} b.lo pivots)")

    # 5. Signed sparse switch -> O(log2 N) signed binary-search tree or branchless csel ladder
    ssw_asm = godel_asm(godel_bin, BENCH_GL, "r5_signed_sparse_switch")
    blt_hits = re.findall(r"\bb\.lt\b", ssw_asm)
    csel_hits = re.findall(r"\bcsel\b", ssw_asm)
    assert len(blt_hits) >= 2 or len(csel_hits) >= 8, (
        f"Expected >=2 signed b.lt pivots or branchless csel ladder in r5_signed_sparse_switch, got {len(blt_hits)} b.lt / {len(csel_hits)} csel:\n{ssw_asm}"
    )
    if len(blt_hits) >= 2:
        print(f"  PASS signed sparse switch -> O(log2 N) signed BST ({len(blt_hits)} b.lt pivots)")
    else:
        print(f"  PASS signed sparse switch -> branchless csel ladder ({len(csel_hits)} csel)")

    # 6. Prologue/epilogue shrink-wrapping & tail-call leaf fast-path
    sw_asm = godel_asm(godel_bin, BENCH_GL, "r5_shrink_wrap_fast")
    sw_words = parse_asm_words(sw_asm)
    assert len(sw_words) >= 2 and is_cbz_or_cbnz(sw_words[0][1]), (
        f"Expected shrink-wrapped entry guard (cbz/cbnz before prologue) in r5_shrink_wrap_fast:\n{sw_asm}"
    )
    print("  PASS prologue/epilogue shrink-wrapping: entry block executes cbz/cbnz before stack frame setup")

    tl_asm = godel_asm(godel_bin, BENCH_GL, "r5_tail_leaf_wrap")
    assert "frame=0 B" in tl_asm and ("1 insts" in tl_asm or "bl      " not in tl_asm), (
        f"Expected frame=0 B tail-call or inlined leaf in r5_tail_leaf_wrap:\n{tl_asm}"
    )
    print("  PASS tail-call / inlined leaf fast-path: r5_tail_leaf_wrap has frame=0 B (no x30 save/restore)")

    # 7. Store-to-load forwarding & redundant spill reload elimination
    sp_asm = godel_asm(godel_bin, BENCH_GL, "r5_spill_fwd_heavy")
    sp_lines = [rest for _, _, rest in parse_asm_words(sp_asm)]
    for i in range(len(sp_lines) - 1):
        m_st = re.match(r"^str\s+x(\d+),\s+\[sp(?:,\s+#(\d+))?\]$", sp_lines[i])
        m_ld = re.match(r"^ldr\s+x(\d+),\s+\[sp(?:,\s+#(\d+))?\]$", sp_lines[i + 1])
        if m_st and m_ld and (m_st.group(2) or "0") == (m_ld.group(2) or "0"):
            raise AssertionError(
                f"Found unforwarded back-to-back store->load to [sp, #{m_st.group(2) or '0'}]:\n"
                f"  {sp_lines[i]}\n  {sp_lines[i + 1]}\nFull asm:\n{sp_asm}"
            )
    print("  PASS store-to-load forwarding: 0 back-to-back str->ldr to identical [sp, #off] in r5_spill_fwd_heavy")


def parse_bench_r5(output: str):
    res = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] == "BENCH_R5":
            res[parts[1]] = (int(parts[2]), int(parts[3]), parts[4])
    return res


def parse_cpu_suite(output: str):
    res = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) == 6 and parts[0] == "BENCH":
            res[parts[1]] = (int(parts[2]), parts[3], int(parts[4]), parts[5])
    return res


def run_benchmarks(godel_bin: str, base_bin: str | None, tmpdir: Path):
    print("[2/5] Running R5 microbenchmarks & correctness checks...")
    new_bin = tmpdir / "bench_r5_run"
    run_cmd([godel_bin, "build", "--no-cache", str(BENCH_GL), "--unchecked", "-o", str(new_bin)])
    new_out = run_cmd([str(new_bin)]).stdout
    assert "codegen_r5_bench: PASS" in new_out, f"bench_r5 failed:\n{new_out}"
    new_r5 = parse_bench_r5(new_out)

    base_r5 = None
    if base_bin:
        b_bin = tmpdir / "bench_r5_base"
        run_cmd([base_bin, "build", "--no-cache", str(BENCH_GL), "--unchecked", "-o", str(b_bin)])
        base_out = run_cmd([str(b_bin)]).stdout
        assert "codegen_r5_bench: PASS" in base_out, f"baseline bench_r5 failed:\n{base_out}"
        base_r5 = parse_bench_r5(base_out)

    for name, (ops, ns, cksum) in new_r5.items():
        if base_r5 and name in base_r5:
            _, bns, bck = base_r5[name]
            assert cksum == bck, f"Checksum mismatch on {name}: new={cksum} vs base={bck}"
            spd = bns / ns if ns > 0 else 0.0
            print(f"  {name:24s}  base={bns/1e6:7.2f} ms  new={ns/1e6:7.2f} ms  speedup={spd:5.2f}x  checksum=OK")
        else:
            print(f"  {name:24s}  new={ns/1e6:7.2f} ms ({ops} ops)  checksum={cksum}")

    print("[3/5] Running bench/cpu/suite.gl...")
    cpu_new = tmpdir / "cpu_suite_new"
    run_cmd([godel_bin, "build", "--no-cache", str(CPU_SUITE_GL), "--unchecked", "-o", str(cpu_new)])
    cpu_new_res = parse_cpu_suite(run_cmd([str(cpu_new)]).stdout)

    cpu_base_res = None
    if base_bin:
        cpu_base = tmpdir / "cpu_suite_base"
        run_cmd([base_bin, "build", "--no-cache", str(CPU_SUITE_GL), "--unchecked", "-o", str(cpu_base)])
        cpu_base_res = parse_cpu_suite(run_cmd([str(cpu_base)]).stdout)

    for name, (ops, unit, ns, cksum) in cpu_new_res.items():
        if cpu_base_res and name in cpu_base_res:
            _, _, bns, bck = cpu_base_res[name]
            assert cksum == bck, f"CPU suite checksum mismatch on {name}: new={cksum} vs base={bck}"
            spd = bns / ns if ns > 0 else 0.0
            print(f"  {name:24s}  base={bns/1e6:7.2f} ms  new={ns/1e6:7.2f} ms  speedup={spd:5.2f}x")
        else:
            print(f"  {name:24s}  new={ns/1e6:7.2f} ms ({ops} {unit})")

    if os.environ.get("R5_SKIP_SELFBUILD") != "1":
        print("[4/5] Measuring cold --no-cache self-build time & binary size...")
        out_new = tmpdir / "self_new"
        t0 = time.perf_counter()
        run_cmd([godel_bin, "build", str(GODEL_ENTRY_GL), "--no-cache", "-o", str(out_new)])
        t_new = time.perf_counter() - t0
        sz_new = out_new.stat().st_size
        if base_bin:
            out_base = tmpdir / "self_base"
            t0 = time.perf_counter()
            run_cmd([base_bin, "build", str(GODEL_ENTRY_GL), "--no-cache", "-o", str(out_base)])
            t_base = time.perf_counter() - t0
            sz_base = out_base.stat().st_size
            pct_sz = (sz_new - sz_base) * 100.0 / sz_base
            print(
                f"  self-build (--no-cache):  base={t_base:.3f}s ({sz_base:,} B)  "
                f"new={t_new:.3f}s ({sz_new:,} B, {pct_sz:+.1f}%)"
            )
        else:
            print(f"  self-build (--no-cache):  new={t_new:.3f}s ({sz_new:,} B)")
    else:
        print("[4/5] Skipping self-build timing (R5_SKIP_SELFBUILD=1)")


def check_ct_and_lint(godel_bin: str, tmpdir: Path):
    print("[5/5] Verifying --verify-ct and fmt/lint gates...")
    aead_out = tmpdir / "aead_tunnel"
    r = run_cmd([godel_bin, "build", "--no-cache", str(AEAD_DEMO_GL), "--verify-ct", "-o", str(aead_out)])
    ct_passes = re.findall(r"^(?:\[ok\] ct\s+|ct: PASS )", r.stdout, re.M)
    assert len(ct_passes) >= 6, f"Expected >=6 CT PASS lines on demos/aead_tunnel/main.gl:\n{r.stdout}"
    print(f"  PASS --verify-ct demos/aead_tunnel/main.gl ({len(ct_passes)}/6 CT functions verified)")

    run_cmd([godel_bin, "fmt", "--check", *OWNED_BACKEND_FILES])
    print("  PASS fmt --check on all 5 owned backend files")

    lint_r = run_cmd([godel_bin, "lint", "--strict", *OWNED_BACKEND_FILES])
    assert lint_r.stdout == "" and lint_r.stderr == "", (
        f"Expected 0 lint warnings:\n{lint_r.stdout}\n{lint_r.stderr}"
    )
    print("  PASS lint --strict on all 5 owned backend files (0 warnings)")


def main():
    godel_bin = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))
    base_env = os.environ.get("BASELINE_GODEL")
    if base_env:
        base_bin = base_env
    else:
        default_base = ROOT / "bin" / "godel"
        base_bin = str(default_base) if Path(godel_bin).resolve() != default_base.resolve() else None

    print(f"=== Codegen R5 Verification Suite (GODEL={godel_bin}, BASELINE={base_bin}) ===")
    with tempfile.TemporaryDirectory(prefix="godel_r5_") as td:
        tmpdir = Path(td)
        check_asm_patterns(godel_bin, tmpdir)
        run_benchmarks(godel_bin, base_bin, tmpdir)
        check_ct_and_lint(godel_bin, tmpdir)
    print("=== ALL R5 CHECKS PASSED ===")


if __name__ == "__main__":
    main()
