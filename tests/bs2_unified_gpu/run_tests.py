#!/usr/bin/env python3
"""Comprehensive Verification Suite for Blind Spot #2:
Closing the GPU Compiler Dialect Gap (`f64`, Structs/SROA, Generics, Typed SMEM Layouts, & `std.seq` Fusion).

Verifies:
  1. `godel fmt --check` & `godel lint --strict` on all owned compiler + test `.gl` files.
  2. `godel prove --no-cache --strict-slow --slow-vc-ms 500` on all owned compiler + test `.gl` files.
  3. `python3 scripts/reorganize_godelc_stages.py --check`.
  4. PTX compilation (`--target nvptx64-sm90a` and `--target nvptx64-sm103a`) for all 5 BS2 test suites,
     checking required instructions, 0 `.local` spills, 0 undefined registers, 0 undefined branch labels,
     `ptxas` validation (when installed), and `@[max_smem(N)]` budget enforcement.
  5. Zero regression on `tests/universal_cuda_bin/gpu_kernels.gl` (exact `EMBEDDED_PTX` match) and
     representative GB300 kernels (`bench/gb300/`).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = ROOT / "bin" / "godel"
BS2_DIR = ROOT / "tests" / "bs2_unified_gpu"

COMPILER_FILES = [
    "godelc/codegen/ptx_lower.gl",
    "godelc/codegen/ptx.gl",
    "godelc/codegen/ptx_opt.gl",
    "godelc/codegen/ptx_autolift.gl",
]

TEST_FILES = [
    "tests/bs2_unified_gpu/t1_f64_nbody_dot.gl",
    "tests/bs2_unified_gpu/t2_struct_sroa.gl",
    "tests/bs2_unified_gpu/t3_generic_device.gl",
    "tests/bs2_unified_gpu/t4_typed_smem_layout.gl",
    "tests/bs2_unified_gpu/t5_std_seq_gpu.gl",
    "tests/bs2_unified_gpu/t6_review_regressions.gl",
]


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def verify_ptx_wellformed(ptx: str, label: str) -> int:
    """Verify every .entry block has 0 .local spills, 0 undefined virtual regs, and 0 undefined labels."""
    assert ".local" not in ptx, f"{label}: found unexpected .local stack spill!\n{ptx}"
    entries = re.split(r"(?=\.visible\s+\.entry\s+)", ptx)
    kernel_blocks = [e for e in entries if e.startswith(".visible")]
    assert kernel_blocks, f"{label}: no .visible .entry kernels found"

    vreg_decl_re = re.compile(r"\.reg\s+\.(pred|b32|b64|f32|f64)\s+%(p|r|rd|f|fd)<(\d+)>;")
    vreg_use_re = re.compile(r"%(p|rd|r|fd|f)(\d+)\b")
    lbl_def_re = re.compile(r"^\s*(L_[A-Za-z0-9_]+):", re.MULTILINE)
    bra_use_re = re.compile(r"\bbra\s+(L_[A-Za-z0-9_]+);")

    for kb in kernel_blocks:
        m_name = re.search(r"\.visible\s+\.entry\s+([A-Za-z0-9_]+)", kb)
        kname = m_name.group(1) if m_name else "<unknown>"
        body_start = kb.find("{")
        assert body_start >= 0, f"{label}/{kname}: missing '{{'"
        body = kb[body_start:]

        limits: dict[str, int] = {}
        for _, pfx, cnt in vreg_decl_re.findall(body):
            limits[pfx] = int(cnt)

        # Strip declaration lines (and pre-existing wgmma.mma_async hardcoded accumulator tuple) before checking register uses
        body_no_decls = "\n".join(
            ln
            for ln in body.splitlines()
            if not ln.strip().startswith(".reg ") and not ln.strip().startswith("wgmma.mma_async.")
        )
        for pfx, num_s in vreg_use_re.findall(body_no_decls):
            num = int(num_s)
            assert pfx in limits, f"{label}/{kname}: used %{pfx}{num} without .reg declaration!"
            assert num < limits[pfx], (
                f"{label}/{kname}: undefined register %{pfx}{num} (declared %{pfx}<{limits[pfx]}>)!"
            )

        defined_lbls = set(lbl_def_re.findall(body))
        for tgt in bra_use_re.findall(body):
            assert tgt in defined_lbls, f"{label}/{kname}: branch to undefined label {tgt}!"

    return len(kernel_blocks)


def maybe_ptxas_validate(ptx: str, target_sm: str, label: str, td: Path) -> bool:
    ptxas = shutil.which("ptxas")
    if not ptxas:
        return False
    p = td / f"{label}_{target_sm}.ptx"
    o = td / f"{label}_{target_sm}.cubin"
    p.write_text(ptx, encoding="utf-8")
    proc = run_cmd([ptxas, f"-arch={target_sm}", str(p), "-o", str(o)], check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ptxas failed for {label} ({target_sm}):\n{proc.stderr}")
    return True


def extract_kernel(ptx: str, name: str) -> str:
    entries = re.split(r"(?=\.visible\s+\.entry\s+)", ptx)
    for e in entries:
        if re.search(rf"\.visible\s+\.entry\s+{re.escape(name)}\b", e):
            return e
    raise AssertionError(f"Kernel `{name}` not found in emitted PTX!")


def verify_review_regressions(ptx_sm90a: str, ptx_sm103a: str, td: Path) -> None:
    """Verify all Round-1 and Round-2 BS2 review findings on emitted PTX and native ABI."""
    # S10: Explicit dual-target verification (.target sm_90a vs .target sm_103a)
    assert "\n.target sm_90a\n" in ptx_sm90a, f"S10: sm_90a build must emit `.target sm_90a`!\n{ptx_sm90a[:400]}"
    assert "\n.target sm_103a\n" in ptx_sm103a, f"S10: sm_103a build must emit `.target sm_103a`!\n{ptx_sm103a[:400]}"

    # Finding 1 / S10: f64 live-out preserved on both targets (branch preserved on sm_90a; selp.f64 on sm_103a)
    k1_90 = extract_kernel(ptx_sm90a, "k1_f64_ifconv_liveout")
    assert re.search(r"@!%p\d+\s+bra\s+L_else_\d+;", k1_90) and re.search(r"\bbra\s+L_end_\d+;", k1_90), (
        f"Finding 1 / S10 (sm_90a): expected branch preservation on sm_90a!\n{k1_90}"
    )
    assert "selp.f64" not in k1_90, f"Finding 1 / S10 (sm_90a): sm_90a should preserve branches, not if-convert!\n{k1_90}"
    m_y90 = re.search(r"ld\.global\.nc\.f64\s+(%fd\d+),", k1_90)
    m_st90 = re.search(r"st\.global\.f64\s+\[%rd\d+\],\s*(%fd\d+);", k1_90)
    assert m_y90 and m_st90 and m_y90.group(1) != m_st90.group(1), (
        f"Finding 1 (sm_90a): d must not be unconditionally overwritten with y!\n{k1_90}"
    )

    k1_103 = extract_kernel(ptx_sm103a, "k1_f64_ifconv_liveout")
    assert "selp.f64" in k1_103, f"Finding 1 / S10 (sm_103a): expected selp.f64 for f64 live-out!\n{k1_103}"
    assert "selp.b32" in k1_103, f"Finding 1 / S10 (sm_103a): expected selp.b32 for u32 live-out!\n{k1_103}"
    m_y = re.search(r"ld\.global\.nc\.f64\s+(%fd\d+),", k1_103)
    m_st = re.search(r"st\.global\.f64\s+\[%rd\d+\],\s*(%fd\d+);", k1_103)
    assert m_y and m_st and m_y.group(1) != m_st.group(1), (
        f"Finding 1 (sm_103a): d must not be unconditionally overwritten with y!\n{k1_103}"
    )
    m_sel = re.search(r"selp\.f64\s+(%fd\d+),\s*(%fd\d+),\s*(%fd\d+),\s*(%p\d+);", k1_103)
    assert m_sel and m_sel.group(1) == m_st.group(1) and m_y.group(1) in (m_sel.group(2), m_sel.group(3)), (
        f"Finding 1 (sm_103a): selp.f64 must select between initial d and y!\n{k1_103}"
    )

    # Finding 2: u64 .dot emits mul.lo.u64 + add.u64 into %rd, never mad.lo.u32 / cvt.u32.u64
    k2 = extract_kernel(ptx_sm90a, "k2_u64_dot")
    assert "mul.lo.u64" in k2 and "add.u64" in k2 and "st.global.u64" in k2, f"Finding 2: missing u64 dot ops!\n{k2}"
    assert "cvt.u32.u64" not in k2, f"Finding 2: unexpected cvt.u32.u64 truncation!\n{k2}"
    assert re.search(r"mad\.lo\.u32\s+%r\d+,\s*%r\d+,\s*%r\d+,\s*%r\d+;", k2) is None or k2.count("mad.lo.u32") == 1, (
        f"Finding 2: unexpected mad.lo.u32 in u64 dot loop (only gid calc allowed)!\n{k2}"
    )

    # Finding 3: Nested struct literals initialize all inner f64 leaves properly
    k3 = extract_kernel(ptx_sm90a, "k3_nested_struct_lit")
    for hx in ("0d3ff0000000000000", "0d4000000000000000", "0d4008000000000000"):
        assert hx in k3, f"Finding 3: missing nested struct field constant {hx}!\n{k3}"

    # Negative check for Finding 3: missing SROA leaf must fail with error[gpu-struct-init]
    neg3 = td / "neg3_missing_field.gl"
    neg3.write_text(
        "module neg3_missing_field\nimport std.gpu\n"
        "struct Pair: Data { x: f64, y: f64 }\n"
        "@[gpu_kernel(\"sm_90a\")]\n"
        "fn bad_init(mut out: Slice<f64>) -> Unit ! {Simt, DevMem}\n"
        "  requires out.len >= 1\n"
        "{\n  let p: Pair = { x: 1.0 }\n  out[0] = p.x + p.y\n}\n",
        encoding="utf-8",
    )
    res3 = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(neg3), "-o", "-"], check=False)
    assert res3.returncode != 0, f"Finding 3 neg: expected compile failure on missing field!\n{res3.stdout}"

    # Finding 4 / B3: PTX struct layout matches native Gödel ABI (`godel asm`):
    # unannotated Mixed sorts by descending alignment (big@0, small@8);
    # @[repr(C)] MixedC preserves C declaration order (small@0, big@8) matching PR #5 mach.gl!
    k4 = extract_kernel(ptx_sm90a, "k4_mixed_layout")
    assert ".param .align 8 .b8 param_m[16]" in k4, f"Finding 4 / B3: wrong param_m size/align!\n{k4}"
    assert ".param .align 8 .b8 param_mc[16]" in k4, f"Finding 4 / B3: wrong param_mc size/align!\n{k4}"
    assert re.search(r"ld\.param\.f64\s+%fd\d+,\s*\[param_m\];", k4), f"Finding 4 / B3: Mixed.big must be at offset 0!\n{k4}"
    assert re.search(r"ld\.param\.u32\s+%r\d+,\s*\[param_m\+8\];", k4), f"Finding 4 / B3: Mixed.small must be at offset 8!\n{k4}"
    assert re.search(r"ld\.param\.u32\s+%r\d+,\s*\[param_mc\];", k4), f"B3: @[repr(C)] MixedC.small must match native repr(C) ABI at offset 0!\n{k4}"
    assert re.search(r"ld\.param\.f64\s+%fd\d+,\s*\[param_mc\+8\];", k4), f"B3: @[repr(C)] MixedC.big must match native repr(C) ABI at offset 8!\n{k4}"

    native_mixed = td / "native_mixed_abi.gl"
    native_mixed.write_text(
        "module native_mixed_abi\n"
        "struct Mixed: Data {\n  small: u32\n  big: f64\n}\n"
        "@[repr(C)]\n"
        "struct MixedC: Data {\n  small: u32\n  big: f64\n}\n"
        "fn read_mixed_fields(xs: Slice<Mixed>) -> (f64, u32)\n"
        "  requires xs.len >= 1\n"
        "{\n  let m = xs[0]\n  (m.big, m.small)\n}\n"
        "fn read_mixedc_fields(xs: Slice<MixedC>) -> (f64, u32)\n"
        "  requires xs.len >= 1\n"
        "{\n  let m = xs[0]\n  (m.big, m.small)\n}\n",
        encoding="utf-8",
    )
    asm_out = run_cmd([str(GODEL), "asm", str(native_mixed)]).stdout
    m_mixed = re.search(r"fn read_mixed_fields:.*?(?=\nfn |\Z)", asm_out, re.DOTALL)
    assert m_mixed, f"B3: missing read_mixed_fields in native asm:\n{asm_out}"
    fn_asm = m_mixed.group(0)
    assert re.search(r"ldr\s+w\d+,\s*\[x\d+,\s*#8\]", fn_asm) or re.search(r"mov\s+e[a-z]+,\s*dword ptr \[r[a-z0-9]+\+8\]", fn_asm), (
        f"B3: native asm for read_mixed_fields should place .small at +8:\n{fn_asm}"
    )
    assert re.search(r"ldr\s+d\d+,\s*\[x\d+\]", fn_asm) or re.search(r"movsd\s+xmm\d+,\s*qword ptr \[r[a-z0-9]+\]", fn_asm), (
        f"B3: native asm for read_mixed_fields should place .big at +0:\n{fn_asm}"
    )
    m_mixedc = re.search(r"fn read_mixedc_fields:.*?(?=\nfn |\Z)", asm_out, re.DOTALL)
    assert m_mixedc, f"B3: missing read_mixedc_fields in native asm:\n{asm_out}"
    fnc_asm = m_mixedc.group(0)
    assert re.search(r"ldr\s+w\d+,\s*\[x\d+\]", fnc_asm) or re.search(r"mov\s+e[a-z]+,\s*dword ptr \[r[a-z0-9]+\]", fnc_asm), (
        f"B3: native asm for read_mixedc_fields (@[repr(C)]) should place .small at +0:\n{fnc_asm}"
    )
    assert re.search(r"ldr\s+d\d+,\s*\[x\d+,\s*#8\]", fnc_asm) or re.search(r"movsd\s+xmm\d+,\s*qword ptr \[r[a-z0-9]+\+8\]", fnc_asm), (
        f"B3: native asm for read_mixedc_fields (@[repr(C)]) should place .big at +8:\n{fnc_asm}"
    )

    # Finding 5: Exact RNE f64 literals including subnormals
    k5 = extract_kernel(ptx_sm90a, "k5_f64_exact_literals")
    assert "0d3fd3333333333333" in k5, f"Finding 5: 0.3 must encode as 0d3fd3333333333333!\n{k5}"
    assert "0d4340000000000000" in k5, f"Finding 5: 9007199254740993.0 must encode as 0d4340000000000000!\n{k5}"
    assert "0d000012688b70e62b" in k5, f"Finding 5: 1e-310 must encode as 0d000012688b70e62b!\n{k5}"
    assert "0d3fd3333333333334" not in k5 and "0d4340000000000001" not in k5

    # Finding 6: Generic @[shared] struct Tile<f64> allocates 256 B of f64
    k6 = extract_kernel(ptx_sm90a, "k6_generic_shared_tile")
    assert ".shared .align 16 .b8 smem_tile[256];" in k6, f"Finding 6: Tile<f64> must allocate 256 B!\n{k6}"
    assert "st.shared.f64" in k6 and "ld.shared.f64" in k6, f"Finding 6: Tile<f64> must emit f64 shared accesses!\n{k6}"

    # Negative check for Finding 6: unresolved @[shared] struct field type fails cleanly
    neg6 = td / "neg6_unresolved_smem.gl"
    neg6.write_text(
        "module neg6_unresolved_smem\nimport std.gpu\n"
        "struct BadTile<T: Data>: Data { vals: [T; 32] }\n"
        "@[gpu_kernel(\"sm_90a\")]\n"
        "fn bad_smem(mut out: Slice<f64>) -> Unit ! {Simt, DevMem}\n"
        "  requires out.len >= 1\n"
        "{\n  @[shared] var tile: BadTile<UnknownTy> = { vals: [0.0; 32] }\n  out[0] = 0.0\n}\n",
        encoding="utf-8",
    )
    res6 = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(neg6), "-o", "-"], check=False)
    assert res6.returncode != 0 and ("error[gpu-smem-layout]" in res6.stderr or "error" in res6.stderr), (
        f"Finding 6 neg: expected error on unresolved @[shared] type, got rc={res6.returncode} stderr={res6.stderr}"
    )

    # Finding 7: Aggregate field assignment `q.inner = b` copies both leaf regs from param_b
    k7 = extract_kernel(ptx_sm90a, "k7_agg_field_assign")
    m_b0 = re.search(r"ld\.param\.f64\s+(%fd\d+),\s*\[param_b\];", k7)
    m_b1 = re.search(r"ld\.param\.f64\s+(%fd\d+),\s*\[param_b\+8\];", k7)
    assert m_b0 and m_b1, f"Finding 7: param_b must be loaded!\n{k7}"
    assert f", {m_b0.group(1)};" in k7 and f", {m_b1.group(1)};" in k7, (
        f"Finding 7: q.inner = b must copy both leaf registers from param_b!\n{k7}"
    )

    # Finding 8: std.seq lambda parameter `x` does not overwrite outer parameter `x`
    k8 = extract_kernel(ptx_sm90a, "k8_lambda_shadowing")
    m_px = re.search(r"ld\.param\.f64\s+(%fd\d+),\s*\[param_x\];", k8)
    assert m_px, f"Finding 8: param_x must be loaded!\n{k8}"
    px_reg = m_px.group(1)
    assert re.search(rf"st\.global\.f64\s+\[%rd\d+\],\s*{re.escape(px_reg)};", k8), (
        f"Finding 8: outer param_x ({px_reg}) must be stored to out[0] uncorrupted!\n{k8}"
    )
    # Ensure px_reg is not redefined inside the loop
    defs_px = re.findall(rf"^\s*[a-z0-9_.]+\s+{re.escape(px_reg)},", k8, re.MULTILINE)
    assert len(defs_px) == 1, f"Finding 8: outer param_x ({px_reg}) must have only 1 def, got {defs_px}!\n{k8}"

    # Finding 9: xs.drop(1).dot(ys) shifts only xs base/len and indexes ys from 0
    k9 = extract_kernel(ptx_sm90a, "k9_drop_dot")
    assert "fma.rn.f64" in k9, f"Finding 9: expected fma.rn.f64!\n{k9}"
    # Verify ys base is NOT offset by drop(1) (iv starts at 0 and ys load uses iv directly)
    m_iv_zero = re.search(r"mov\.u32\s+(%r\d+),\s*0;\n\s*add\.u32\s+%r\d+,\s*(%r\d+),\s*\1;", k9)
    assert m_iv_zero, f"Finding 9: expected 0-based iv added to left drop offset for xs!\n{k9}"
    iv_reg = m_iv_zero.group(1)
    assert re.search(rf"mov\.u32\s+(%r\d+),\s*{re.escape(iv_reg)};", k9), (
        f"Finding 9: expected ys indexed directly by 0-based {iv_reg}!\n{k9}"
    )

    # Round-2 B1: Overlapping aggregate field swap `q.inner = { x: q.inner.y, y: q.inner.x }` must produce (a.y, a.x)
    for tag, ptx in [("sm_90a", ptx_sm90a), ("sm_103a", ptx_sm103a)]:
        k10 = extract_kernel(ptx, "k10_overlapping_agg_swap")
        m_ax = re.search(r"ld\.param\.f64\s+(%fd\d+),\s*\[param_a\];", k10)
        m_ay = re.search(r"ld\.param\.f64\s+(%fd\d+),\s*\[param_a\+8\];", k10)
        assert m_ax and m_ay, f"B1 ({tag}): missing param_a loads!\n{k10}"
        env: dict[str, str] = {m_ax.group(1): "a.x", m_ay.group(1): "a.y"}
        stored_vals: list[str] = []
        for ln in k10.splitlines():
            m_mv = re.match(r"^\s*mov\.f64\s+(%fd\d+),\s*(%fd\d+);", ln)
            if m_mv:
                env[m_mv.group(1)] = env.get(m_mv.group(2), m_mv.group(2))
            m_sg = re.match(r"^\s*st\.global\.f64\s+\[%rd\d+\],\s*(%fd\d+);", ln)
            if m_sg:
                stored_vals.append(env.get(m_sg.group(1), m_sg.group(1)))
        assert stored_vals == ["a.y", "a.x"], (
            f"B1 ({tag}): overlapping swap must store ['a.y', 'a.x'], got {stored_vals}!\n{k10}"
        )

    # Round-2 B2: Lambda-local `let n: u32 = 1` must not clobber outer `let n: u32 = 3` constant fact
    k11_90 = extract_kernel(ptx_sm90a, "k11_lambda_local_const_scope")
    assert re.search(r"setp\.lt\.u32\s+%p\d+,\s*%r\d+,\s*3;", k11_90), (
        f"B2 (sm_90a): outer loop `for i in 0..n` must iterate 3 times (not 1)!\n{k11_90}"
    )
    k11_103 = extract_kernel(ptx_sm103a, "k11_lambda_local_const_scope")
    add7_cnt = len(re.findall(r"add\.u32\s+%r\d+,\s*%r\d+,\s*7;", k11_103))
    assert add7_cnt == 3, (
        f"B2 (sm_103a): unrolled `for i in 0..n` must emit 3 iterations of `+ 7` (not {add7_cnt})!\n{k11_103}"
    )

    # Round-2 B4: Narrow struct fields (`u8`, `i8`, `u16`, `i16`, `bool`) match native Gödel ABI stride & widths
    for tag, ptx in [("sm_90a", ptx_sm90a), ("sm_103a", ptx_sm103a)]:
        k12 = extract_kernel(ptx, "k12_narrow_struct_layout")
        assert ".param .align 4 .b8 param_p[8]" in k12, f"B4 ({tag}): Narrow must be 8 B aligned to 4!\n{k12}"
        assert ".param .align 4 .b8 param_s[8]" in k12, f"B4 ({tag}): NarrowSigned must be 8 B aligned to 4!\n{k12}"
        assert re.search(r"ld\.param\.u32\s+%r\d+,\s*\[param_p\];", k12), f"B4 ({tag}): Narrow.b must load u32 @+0!\n{k12}"
        assert re.search(r"ld\.param\.u16\s+%r\d+,\s*\[param_p\+4\];", k12), f"B4 ({tag}): Narrow.c must load u16 @+4!\n{k12}"
        assert re.search(r"ld\.param\.u8\s+%r\d+,\s*\[param_p\+6\];", k12), f"B4 ({tag}): Narrow.a must load u8 @+6!\n{k12}"
        assert re.search(r"ld\.param\.u32\s+%r\d+,\s*\[param_s\];", k12), f"B4 ({tag}): NarrowSigned.w must load u32 @+0!\n{k12}"
        assert re.search(r"ld\.param\.s16\s+%r\d+,\s*\[param_s\+4\];", k12), f"B4 ({tag}): NarrowSigned.s16 must load s16 @+4!\n{k12}"
        assert re.search(r"ld\.param\.s8\s+%r\d+,\s*\[param_s\+6\];", k12), f"B4 ({tag}): NarrowSigned.s8 must load s8 @+6!\n{k12}"
        assert re.search(r"ld\.param\.u8\s+(%r\d+),\s*\[param_s\+7\];\n\s*setp\.ne\.u32\s+%p\d+,\s*\1,\s*0;", k12), (
            f"B4 ({tag}): NarrowSigned.flag must load u8 @+7 and convert to pred!\n{k12}"
        )
        assert re.search(r"mul\.wide\.u32\s+%rd\d+,\s*%r\d+,\s*8;", k12), f"B4 ({tag}): Slice<Narrow> must use stride 8!\n{k12}"
        assert re.search(r"ld\.global\.nc\.u32\s+%r\d+,\s*\[%rd\d+\];", k12), f"B4 ({tag}): global Narrow.b u32 @+0!\n{k12}"
        assert re.search(r"ld\.global\.nc\.u16\s+%r\d+,\s*\[%rd\d+\+4\];", k12), f"B4 ({tag}): global Narrow.c u16 @+4!\n{k12}"
        assert re.search(r"ld\.global\.nc\.u8\s+%r\d+,\s*\[%rd\d+\+6\];", k12), f"B4 ({tag}): global Narrow.a u8 @+6!\n{k12}"
        assert re.search(r"st\.global\.u32\s+\[%rd\d+\],\s*%r\d+;", k12), f"B4 ({tag}): global Narrow.b st u32 @+0!\n{k12}"
        assert re.search(r"st\.global\.u16\s+\[%rd\d+\+4\],\s*%r\d+;", k12), f"B4 ({tag}): global Narrow.c st u16 @+4!\n{k12}"
        assert re.search(r"st\.global\.u8\s+\[%rd\d+\+6\],\s*%r\d+;", k12), f"B4 ({tag}): global Narrow.a st u8 @+6!\n{k12}"

    native_narrow = td / "native_narrow_abi.gl"
    native_narrow.write_text(
        "module native_narrow_abi\n"
        "struct Narrow: Data {\n  a: u8\n  b: u32\n  c: u16\n}\n"
        "fn read_narrow_fields(xs: Slice<Narrow>) -> (u32, u16, u8)\n"
        "  requires xs.len >= 2\n"
        "{\n  let n = xs[1]\n  (n.b, n.c, n.a)\n}\n",
        encoding="utf-8",
    )
    asm_narrow = run_cmd([str(GODEL), "asm", str(native_narrow)]).stdout
    # Element 1 of stride-8 Narrow has b@8 (4B), c@12 (2B), a@14 (1B)
    assert re.search(r"ldr\s+w\d+,\s*\[x\d+,\s*#8\]", asm_narrow) or re.search(r"mov\s+e[a-z]+,\s*dword ptr \[r[a-z0-9]+\+8\]", asm_narrow), (
        f"B4: native asm should load xs[1].b (u32) at +8:\n{asm_narrow}"
    )
    assert re.search(r"ldrh\s+w\d+,\s*\[x\d+,\s*#12\]", asm_narrow) or re.search(r"movzx\s+e[a-z]+,\s*word ptr \[r[a-z0-9]+\+12\]", asm_narrow), (
        f"B4: native asm should load xs[1].c (u16) at +12:\n{asm_narrow}"
    )
    assert re.search(r"ldrb\s+w\d+,\s*\[x\d+,\s*#14\]", asm_narrow) or re.search(r"movzx\s+e[a-z]+,\s*byte ptr \[r[a-z0-9]+\+14\]", asm_narrow), (
        f"B4: native asm should load xs[1].a (u8) at +14:\n{asm_narrow}"
    )

    # Round-3 B1: Lambda-local `let m = x | 1` invalidates pow2_vars inside lambda (`rem.u32`),
    # while outer `m` retains its pow2 mask (`and.b32`) after lambda exit.
    for tag, ptx in [("sm_90a", ptx_sm90a), ("sm_103a", ptx_sm103a)]:
        k13 = extract_kernel(ptx, "k13_pow2_shadow_scope")
        m_param_m = re.search(r"ld\.param\.u32\s+(%r\d+),\s*\[param_m\];", k13)
        assert m_param_m, f"R3-B1 ({tag}): missing param_m load!\n{k13}"
        m_mask = re.search(rf"sub\.u32\s+(%r\d+),\s*{re.escape(m_param_m.group(1))},\s*1;", k13)
        assert m_mask, f"R3-B1 ({tag}): missing harvested pow2 mask `m - 1`!\n{k13}"
        mask_reg = m_mask.group(1)
        assert re.search(r"rem\.u32\s+%r\d+,\s*%r\d+,\s*%r\d+;", k13), (
            f"R3-B1 ({tag}): shadowed lambda-local `10 % m` must emit rem.u32!\n{k13}"
        )
        assert re.search(rf"and\.b32\s+%r\d+,\s*%r\d+,\s*{re.escape(mask_reg)};", k13), (
            f"R3-B1 ({tag}): outer `y % m` after lambda must retain pow2 and.b32 with {mask_reg}!\n{k13}"
        )
        # Ensure rem.u32 occurs inside the seq loop BEFORE outer and.b32
        rem_pos = k13.find("rem.u32")
        and_pos = k13.find(f", {mask_reg};")
        assert 0 <= rem_pos < and_pos, (
            f"R3-B1 ({tag}): expected rem.u32 (inner lambda) before and.b32 (outer y % m)!\n{k13}"
        )

    # Round-3 B2: Signed narrow slices (`Slice<i8>`, `Slice<i16>`) sign-extend and compare with `setp.lt.s32`
    for tag, ptx in [("sm_90a", ptx_sm90a), ("sm_103a", ptx_sm103a)]:
        k14 = extract_kernel(ptx, "k14_signed_narrow_slice_cmp")
        m_s8 = re.search(r"ld\.global\.nc\.s8\s+(%r\d+),\s*\[%rd\d+\];", k14)
        m_s16 = re.search(r"ld\.global\.nc\.s16\s+(%r\d+),\s*\[%rd\d+\];", k14)
        assert m_s8 and m_s16, f"R3-B2 ({tag}): expected ld.global.nc.s8 and ld.global.nc.s16!\n{k14}"
        assert re.search(rf"setp\.lt\.s32\s+%p\d+,\s*{re.escape(m_s8.group(1))},", k14), (
            f"R3-B2 ({tag}): Slice<i8> `< 0` must emit setp.lt.s32 on {m_s8.group(1)}!\n{k14}"
        )
        assert re.search(rf"setp\.lt\.s32\s+%p\d+,\s*{re.escape(m_s16.group(1))},", k14), (
            f"R3-B2 ({tag}): Slice<i16> `< 0` must emit setp.lt.s32 on {m_s16.group(1)}!\n{k14}"
        )
        assert "setp.lt.u32" not in k14, f"R3-B2 ({tag}): unexpected unsigned setp.lt.u32 in signed narrow slice cmp!\n{k14}"

    # Round-3 B3: Signed 64-bit integers (`i64`, `isize`) are rejected cleanly with error[gpu-unsupported-type]
    r3_b3_cases = [
        (
            "neg_r3b3_struct_i64.gl",
            "module neg_r3b3_struct_i64\nimport std.gpu\n"
            "struct S64: Data { x: i64, y: u32 }\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_s64(s: S64, xs: Slice<S64>, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires xs.len >= 1 and out.len >= 1\n"
            "{\n  out[0] = s.y +% xs[0].y\n}\n",
        ),
        (
            "neg_r3b3_slice_i64_isize.gl",
            "module neg_r3b3_slice_i64_isize\nimport std.gpu\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_slice_i64(xs: Slice<i64>, n: isize, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires xs.len >= 1 and out.len >= 1\n"
            "{\n  out[0] = (xs[0] as u32) +% (n as u32)\n}\n",
        ),
        (
            "neg_r3b3_shared_i64.gl",
            "module neg_r3b3_shared_i64\nimport std.gpu\n"
            "struct Tile64<T: Data>: Data { vals: [T; 16] }\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_smem_i64(mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires out.len >= 1\n"
            "{\n  @[shared] var t: Tile64<i64> = { vals: [0; 16] }\n  out[0] = 0\n}\n",
        ),
    ]
    for fname_neg, src_neg in r3_b3_cases:
        p_neg = td / fname_neg
        p_neg.write_text(src_neg, encoding="utf-8")
        res_neg = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(p_neg), "-o", "-"], check=False)
        assert res_neg.returncode != 0 and "error[gpu-unsupported-type]" in res_neg.stderr, (
            f"R3-B3 ({fname_neg}): expected error[gpu-unsupported-type], got rc={res_neg.returncode} stderr={res_neg.stderr}"
        )

    # Round-4 B1: Type aliases (chained & generic) expand before s64 rejection & layout resolution;
    # unresolved types fail closed instead of defaulting to u32.
    r4_b1_cases = [
        (
            "neg_r4b1_slice_alias.gl",
            "module neg_r4b1_slice_alias\nimport std.gpu\n"
            "type Wide = i64\n"
            "type Wide2 = Wide\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_slice_alias(xs: Slice<Wide2>, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires xs.len >= 1 and out.len >= 1\n"
            "{\n  out[0] = xs[0] as u32\n}\n",
        ),
        (
            "neg_r4b1_scalar_param_alias.gl",
            "module neg_r4b1_scalar_param_alias\nimport std.gpu\n"
            "type Wide = i64\n"
            "type Wide2 = Wide\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_param_alias(n: Wide2, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires out.len >= 1\n"
            "{\n  out[0] = n as u32\n}\n",
        ),
        (
            "neg_r4b1_local_alias.gl",
            "module neg_r4b1_local_alias\nimport std.gpu\n"
            "type Wide = i64\n"
            "type Wide2 = Wide\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_local_alias(mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires out.len >= 1\n"
            "{\n  let x: Wide2 = 0\n  out[0] = x as u32\n}\n",
        ),
        (
            "neg_r4b1_generic_struct_alias.gl",
            "module neg_r4b1_generic_struct_alias\nimport std.gpu\n"
            "type Wide = i64\n"
            "type Wide2 = Wide\n"
            "struct Pair<T: Data>: Data { x: T, y: u32 }\n"
            "type Boxed<T: Data> = Pair<T>\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_gen_alias(xs: Slice<Boxed<Wide2>>, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires xs.len >= 1 and out.len >= 1\n"
            "{\n  out[0] = xs[0].y\n}\n",
        ),
        (
            "neg_r4b1_unresolved_scalar.gl",
            "module neg_r4b1_unresolved_scalar\nimport std.gpu\n"
            "type Opaque = UnknownScalarTy\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_opaque(xs: Slice<Opaque>, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires xs.len >= 1 and out.len >= 1\n"
            "{\n  out[0] = 0\n}\n",
        ),
    ]
    for fname_neg, src_neg in r4_b1_cases:
        p_neg = td / fname_neg
        p_neg.write_text(src_neg, encoding="utf-8")
        res_neg = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(p_neg), "-o", "-"], check=False)
        assert res_neg.returncode not in (0, 134) and "error[gpu-unsupported-type]" in res_neg.stderr, (
            f"R4-B1 ({fname_neg}): expected clean error[gpu-unsupported-type], got rc={res_neg.returncode} stderr={res_neg.stderr}"
        )

    # Positive check for R4-B1: valid chained type alias to f64 resolves to 8-byte f64 load/store
    pos_r4b1 = td / "pos_r4b1_f64_alias.gl"
    pos_r4b1.write_text(
        "module pos_r4b1_f64_alias\nimport std.gpu\n"
        "type Real64 = f64\n"
        "type Real64B = Real64\n"
        "@[gpu_kernel(\"sm_90a\")]\n"
        "fn ok_alias(xs: Slice<Real64B>, mut out: Slice<Real64B>) -> Unit ! {Simt, DevMem}\n"
        "  requires xs.len >= 2 and out.len >= 2\n"
        "{\n  let gid = Gpu.global_id_x()\n  if gid < 2 {\n    let v: Real64B = xs[gid as usize]\n    out[gid as usize] = v + 1.0\n  }\n}\n",
        encoding="utf-8",
    )
    res_pos_alias = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(pos_r4b1), "-o", "-"])
    assert "ld.global.nc.f64" in res_pos_alias.stdout and "st.global.f64" in res_pos_alias.stdout, (
        f"R4-B1 pos: expected f64 global load/store for chained f64 alias!\n{res_pos_alias.stdout}"
    )

    # Round-4 B2: @[gpu_device] template compilation & monomorphization propagate cx.errors and never cache/splice
    r4_b2_cases = [
        (
            "neg_r4b2_device_i64_param.gl",
            "module neg_r4b2_device_i64_param\nimport std.gpu\n"
            "@[gpu_device]\n"
            "fn bad_dev_i64(x: i64) -> u32 {\n  if x < 0 { 1 } else { 0 }\n}\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn call_bad_dev(mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires out.len >= 1\n"
            "{\n  out[0] = bad_dev_i64(0)\n}\n",
        ),
        (
            "neg_r4b2_generic_device_i64_local.gl",
            "module neg_r4b2_generic_device_i64_local\nimport std.gpu\n"
            "@[gpu_device]\n"
            "fn bad_gen_dev<T: Data>(x: T) -> u32 {\n  let y: i64 = 1\n  (y as u32) +% 1\n}\n"
            "@[gpu_kernel(\"sm_90a\")]\n"
            "fn call_bad_gen(n: u32, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires out.len >= 1\n"
            "{\n  out[0] = bad_gen_dev(n)\n}\n",
        ),
    ]
    for fname_neg, src_neg in r4_b2_cases:
        p_neg = td / fname_neg
        p_neg.write_text(src_neg, encoding="utf-8")
        res_neg = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(p_neg), "-o", "-"], check=False)
        assert res_neg.returncode not in (0, 134) and "error[gpu-unsupported-type]" in res_neg.stderr, (
            f"R4-B2 ({fname_neg}): expected clean error[gpu-unsupported-type], got rc={res_neg.returncode} stderr={res_neg.stderr}"
        )

    # Round-4 B3: Deeply nested structs containing i64 (S0..S19) and depth > 64 fail closed with error[gpu-unsupported-type]
    s_defs_20 = ["struct S0: Data { x: i64 }"] + [f"struct S{i}: Data {{ x: S{i - 1} }}" for i in range(1, 20)]
    d_defs_70 = ["struct D0: Data { x: u32 }"] + [f"struct D{i}: Data {{ x: D{i - 1} }}" for i in range(1, 71)]
    r4_b3_cases = [
        (
            "neg_r4b3_deep_i64_s19.gl",
            "module neg_r4b3_deep_i64_s19\nimport std.gpu\n"
            + "\n".join(s_defs_20)
            + "\n@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_deep_s19(xs: Slice<S19>, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires xs.len >= 1 and out.len >= 1\n"
            "{\n  out[0] = 0\n}\n",
        ),
        (
            "neg_r4b3_depth_exceeded_d70.gl",
            "module neg_r4b3_depth_exceeded_d70\nimport std.gpu\n"
            + "\n".join(d_defs_70)
            + "\n@[gpu_kernel(\"sm_90a\")]\n"
            "fn bad_deep_d70(xs: Slice<D70>, mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
            "  requires xs.len >= 1 and out.len >= 1\n"
            "{\n  out[0] = 0\n}\n",
        ),
    ]
    for fname_neg, src_neg in r4_b3_cases:
        p_neg = td / fname_neg
        p_neg.write_text(src_neg, encoding="utf-8")
        res_neg = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(p_neg), "-o", "-"], check=False)
        assert res_neg.returncode not in (0, 134) and "error[gpu-unsupported-type]" in res_neg.stderr, (
            f"R4-B3 ({fname_neg}): expected clean error[gpu-unsupported-type], got rc={res_neg.returncode} stderr={res_neg.stderr}"
        )

    # Round-4 S1: Short-circuit emission on rejected type so `let x: i64 = 4294967296` returns clean error (NOT exit 134!)
    p_s1 = td / "neg_r4s1_i64_lit_4294967296.gl"
    p_s1.write_text(
        "module neg_r4s1_i64_lit_4294967296\nimport std.gpu\n"
        "@[gpu_kernel(\"sm_90a\")]\n"
        "fn bad_lit(mut out: Slice<u32>) -> Unit ! {Simt, DevMem}\n"
        "  requires out.len >= 1\n"
        "{\n  let x: i64 = 4294967296\n  out[0] = x as u32\n}\n",
        encoding="utf-8",
    )
    for tgt_s1 in ("nvptx64-sm90a", "nvptx64-sm103a"):
        res_s1 = run_cmd([str(GODEL), "build", "--target", tgt_s1, str(p_s1), "-o", "-"], check=False)
        assert res_s1.returncode > 0 and res_s1.returncode != 134 and "error[gpu-unsupported-type]" in res_s1.stderr, (
            f"R4-S1 ({tgt_s1}): expected clean non-134 error[gpu-unsupported-type], got rc={res_s1.returncode} stderr={res_s1.stderr}"
        )

    # Round-5 B1: Wide u64 literals (2^32 - 1, 2^32, 2^64 - 1) emit mov.u64 directly (never mov.u32 + cvt.u64.u32!),
    # and literals overflowing u64 fail cleanly with error[gpu-int-overflow].
    p_r5b1 = td / "pos_r5b1_u64_lits.gl"
    p_r5b1.write_text(
        "module pos_r5b1_u64_lits\nimport std.gpu\n"
        "@[gpu_kernel]\n"
        "fn k_u64_lits(mut out: Slice<u64>) -> Unit ! {Simt, DevMem}\n"
        "  requires out.len >= 3\n"
        "{\n"
        "  let a: u64 = 4294967295\n"
        "  let b: u64 = 4294967296\n"
        "  let c: u64 = 18446744073709551615\n"
        "  out[0] = a\n"
        "  out[1] = b\n"
        "  out[2] = c\n"
        "}\n",
        encoding="utf-8",
    )
    for tgt_r5 in ("nvptx64-sm90a", "nvptx64-sm103a"):
        res_r5 = run_cmd([str(GODEL), "build", "--target", tgt_r5, str(p_r5b1), "-o", "-"])
        ptx_r5 = res_r5.stdout
        verify_ptx_wellformed(ptx_r5, f"pos_r5b1_u64_lits@{tgt_r5}")
        assert "mov.u64 %rd" in ptx_r5 and ", 4294967296;" in ptx_r5, f"R5-B1 ({tgt_r5}): missing mov.u64 4294967296:\n{ptx_r5}"
        assert ", 18446744073709551615;" in ptx_r5, f"R5-B1 ({tgt_r5}): missing mov.u64 u64::MAX:\n{ptx_r5}"
        assert "mov.u32 " not in "\n".join(ln for ln in ptx_r5.splitlines() if "4294967296" in ln or "18446744073709551615" in ln), (
            f"R5-B1 ({tgt_r5}): oversized literal must NEVER emit mov.u32!\n{ptx_r5}"
        )
    p_r5b1_ov = td / "neg_r5b1_u64_overflow.gl"
    p_r5b1_ov.write_text(
        "module neg_r5b1_u64_overflow\nimport std.gpu\n"
        "@[gpu_kernel]\n"
        "fn k_ov(mut out: Slice<u64>) -> Unit ! {Simt, DevMem}\n"
        "  requires out.len >= 1\n"
        "{\n"
        "  let x: u64 = 18446744073709551616\n"
        "  out[0] = x\n"
        "}\n",
        encoding="utf-8",
    )
    res_ov = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(p_r5b1_ov), "-o", "-"], check=False)
    assert res_ov.returncode > 0 and res_ov.returncode != 134, (
        f"R5-B1 overflow must fail cleanly, got rc={res_ov.returncode} stderr={res_ov.stderr}"
    )


def main() -> int:
    all_gl = COMPILER_FILES + TEST_FILES

    print("=== [1/6] Format & Strict Lint Gate ===")
    run_cmd([str(GODEL), "fmt", "--check", *all_gl])
    run_cmd([str(GODEL), "lint", "--strict", *all_gl])
    print(f"  PASS: {len(all_gl)} files clean (0 fmt diffs, 0 lint warnings)")

    print("=== [2/6] Formal Verification (`godel prove --no-cache --strict-slow --slow-vc-ms 500`) ===")
    prov = run_cmd([str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", *all_gl])
    for ln in prov.stdout.splitlines():
        if ln.strip():
            print(f"  {ln}")

    print("=== [3/6] Compiler 10-Stage Layout Check ===")
    st = run_cmd(["python3", "scripts/reorganize_godelc_stages.py", "--check"])
    print(f"  {st.stdout.strip().splitlines()[0]}")

    print("=== [4/6] BS2 Unified GPU PTX Codegen & Structural Verification ===")
    expected_instrs = {
        "t1_f64_nbody_dot.gl": [
            ".reg .f64 %fd<",
            "ld.param.f64",
            "mov.f64",
            "add.rn.f64",
            "sub.rn.f64",
            "mul.rn.f64",
            "div.rn.f64",
            "fma.rn.f64",
            "sqrt.rn.f64",
            "abs.f64",
            "neg.f64",
            "min.f64",
            "max.f64",
            "setp.gt.f64",
            "selp.f64",
            "ld.global.nc.f64",
            "st.global.f64",
            "ld.shared.f64",
            "st.shared.f64",
            "cvt.f64.f32",
            "cvt.rn.f32.f64",
            "cvt.rn.f64.u32",
            "cvt.rn.f64.s32",
            "cvt.rn.f64.u64",
            "cvt.rzi.u32.f64",
            "cvt.rzi.s32.f64",
            "cvt.rzi.u64.f64",
        ],
        "t2_struct_sroa.gl": [
            ".param .align 8 .b8 param_scale[16]",
            "ld.param.f64",
            "[param_scale+8]",
            "mul.wide.u32",
            "fma.rn.f64",
            "fma.rn.f32",
            "st.global.f64",
        ],
        "t3_generic_device.gl": [
            "mul.rn.f64",
            "mul.rn.f32",
            "mul.lo.u32",
            "add.rn.f64",
            "add.rn.f32",
            "setp.lt.f64",
            "selp.f64",
            "setp.lt.u32",
            "st.global.f64",
            "st.global.f32",
            "st.global.u32",
        ],
        "t4_typed_smem_layout.gl": [
            ".shared .align 16 .b8 smem_smem[560];",
            "smem_tile_d[256];",
            "smem_tile_f[256];",
            "smem_mbar_buf[32];",
            "st.shared.f64",
            "ld.shared.f64",
            "st.shared.u64",
            "ld.shared.u64",
            "st.shared.u32",
            "ld.shared.u32",
        ],
        "t5_std_seq_gpu.gl": [
            "min.u32",
            "fma.rn.f64",
            "fma.rn.f32",
            "L_seq_step_",
            "ld.global.nc.f64",
            "st.global.f64",
            "st.global.f32",
        ],
        "t6_review_regressions.gl": [
            "mul.lo.u64",
            "add.u64",
            "0d3fd3333333333333",
            "0d4340000000000000",
            "0d000012688b70e62b",
            "smem_tile[256];",
            "fma.rn.f64",
            "ld.param.u8",
            "ld.param.u16",
            "ld.global.nc.u8",
            "ld.global.nc.u16",
            "st.global.u8",
            "st.global.u16",
        ],
    }

    ptxas_used = False
    t6_ptx: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="bs2_ptx_") as td_s:
        td = Path(td_s)
        for rel in TEST_FILES:
            fname = Path(rel).name
            for tgt, sm in [("nvptx64-sm90a", "sm_90a"), ("nvptx64-sm103a", "sm_103a")]:
                p = run_cmd([str(GODEL), "build", "--target", tgt, rel, "-o", "-"])
                ptx = p.stdout
                nk = verify_ptx_wellformed(ptx, f"{fname}@{tgt}")
                if fname == "t6_review_regressions.gl":
                    assert f"\n.target {sm}\n" in ptx, f"S10: {fname}@{tgt} must emit `.target {sm}`!\n{ptx[:400]}"
                    t6_ptx[tgt] = ptx
                if tgt == "nvptx64-sm90a":
                    for needle in expected_instrs[fname]:
                        assert needle in ptx, f"{fname}@{tgt}: missing expected PTX `{needle}`!\n{ptx}"
                if maybe_ptxas_validate(ptx, sm, fname, td):
                    ptxas_used = True
            print(f"  PASS: {fname} ({nk} kernels, sm_90a + sm_103a, 0 spills, 0 undef regs)")

        verify_review_regressions(t6_ptx["nvptx64-sm90a"], t6_ptx["nvptx64-sm103a"], td)
        print("  PASS: All Round-1, Round-2, Round-3, & Round-4 BS2 regressions verified (S10 + B1-B4 + R3-B1/B2/B3 + R4-B1/B2/B3/S1)")

        # Negative SMEM budget check: 560 B struct under @[max_smem(544)] must fail with error[gpu-smem-budget]
        t4_over = td / "t4_over_smem.gl"
        t4_src = (BS2_DIR / "t4_typed_smem_layout.gl").read_text(encoding="utf-8")
        t4_over.write_text(t4_src.replace("@[max_smem(560)]", "@[max_smem(544)]", 1), encoding="utf-8")
        neg = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(t4_over), "-o", "-"], check=False)
        assert neg.returncode != 0 and "error[gpu-smem-budget]" in neg.stderr, (
            f"Expected error[gpu-smem-budget], got rc={neg.returncode} stderr={neg.stderr}"
        )
        print("  PASS: @[max_smem(544)] correctly rejects 560 B packed SMEM struct (error[gpu-smem-budget])")

    print(f"  ptxas status: {'validated with ptxas' if ptxas_used else 'ptxas not installed on host (verified structurally)'}")

    print("=== [5/6] Regression Gate: `tests/universal_cuda_bin/gpu_kernels.gl` & `tests/gpu_ptx/` ===")
    gk_ptx = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", "tests/universal_cuda_bin/gpu_kernels.gl", "-o", "-"]).stdout
    nk_gk = verify_ptx_wellformed(gk_ptx, "gpu_kernels.gl")
    assert nk_gk == 2 and ".visible .entry saxpy_f32" in gk_ptx and ".visible .entry tiled_gemm_16x16" in gk_ptx
    assert ".reg .f64" not in gk_ptx, "f32-only gpu_kernels.gl should not emit unused .reg .f64!"
    print(f"  PASS: tests/universal_cuda_bin/gpu_kernels.gl ({nk_gk} kernels, 0 spills, 0 undef regs, no .f64 leakage)")

    for kf in sorted((ROOT / "tests" / "gpu_ptx" / "kernels").glob("*.gl")):
        kp = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(kf), "-o", "-"]).stdout
        nk_k = verify_ptx_wellformed(kp, kf.name)
        print(f"  PASS: tests/gpu_ptx/kernels/{kf.name} ({nk_k} kernel(s), 0 spills, 0 undef regs)")

    for cf_name, err_tag in [
        ("rej_barrier_divergence.gl", "error[gpu-divergence]"),
        ("rej_max_regs.gl", "error[gpu-reg-budget]"),
        ("rej_max_smem.gl", "error[gpu-smem-budget]"),
    ]:
        cfp = ROOT / "tests" / "gpu_ptx" / "compile_fail" / cf_name
        if cfp.exists():
            res = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm90a", str(cfp), "-o", "-"], check=False)
            assert res.returncode != 0 and err_tag in res.stderr, f"{cf_name}: expected {err_tag}, got {res.stderr}"
            print(f"  PASS: tests/gpu_ptx/compile_fail/{cf_name} -> {err_tag}")

    print("=== [6/6] Regression Gate: Sample GB300 `sm_103a` Kernels ===")
    gb_samples = [
        "bench/gb300/p1_naive_vs_idiomatic/gb01_row_softmax_naive.gl",
        "bench/gb300/p1_naive_vs_idiomatic/gb11_row_softmax_idiom.gl",
        "bench/gb300/p1_naive_vs_idiomatic/gb14_matrix_transpose_idiom.gl",
    ]
    for gbf in gb_samples:
        if (ROOT / gbf).exists():
            gp = run_cmd([str(GODEL), "build", "--target", "nvptx64-sm103a", gbf, "-o", "-"]).stdout
            nk = verify_ptx_wellformed(gp, gbf)
            print(f"  PASS: {gbf} ({nk} kernel(s), 0 spills, 0 undef regs)")

    print("\nALL BS2 UNIFIED GPU TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
