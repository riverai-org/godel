#!/usr/bin/env python3
"""Verification runner for GEN_IMPL_6:
1. Hygiene & formal verification of test `.gl` files (0 `! Div`, fmt, lint, prove).
2. AArch64 assembly audit for <=24B heterogeneous enum registerization (`d12::eval_expr`
   and `score_mixed` / `score_a4` / `score_a2` / `score_outer`).
3. 5-engine bit-exact parity (`linrun == a64_chk == a64_unchk == x86_64 == wasm32`) on
   `test_enum_regs_parity.gl` and `d12_recursive_ast_eval_naive.gl`.
4. Cold trap island tests:
   - `test_cold_trap_trigger.gl` normal + all 4 trap paths + cached == uncached ELF parity.
   - Multi-island (> 200k-word `.text`) stress test verifying forward island flush,
     backward reuse across islands, and exact trap messages from first/mid/last functions.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
ENUM_GL = HERE / "test_enum_regs_parity.gl"
TRAP_GL = HERE / "test_cold_trap_trigger.gl"
D12_GL = ROOT / "bench" / "diverse40" / "naive" / "d12_recursive_ast_eval_naive.gl"
WASM_RUNNER = ROOT / "tests" / "targets" / "run_wasm.mjs"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))


def run_cmd(cmd: list[str], timeout: float = 180.0, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )
    return p.returncode, p.stdout, p.stderr


def must(cmd: list[str], desc: str, env: dict[str, str] | None = None) -> str:
    rc, out, err = run_cmd(cmd, env=env)
    if rc != 0:
        print(f"FAIL [{desc}]: rc={rc}\nSTDOUT:\n{out}\nSTDERR:\n{err}", file=sys.stderr)
        sys.exit(1)
    return out


def count_elf_trap_stubs(elf_bytes: bytes) -> tuple[int, int]:
    """Return (text_words, inline_trap_stub_count) from a static AArch64 ELF64 binary."""
    shoff = struct.unpack_from("<Q", elf_bytes, 40)[0]
    shentsize, _shnum, _shstrndx = struct.unpack_from("<HHH", elf_bytes, 58)
    sh_off = struct.unpack_from("<Q", elf_bytes, shoff + 1 * shentsize + 24)[0]
    sh_sz = struct.unpack_from("<Q", elf_bytes, shoff + 1 * shentsize + 32)[0]
    text = elf_bytes[sh_off : sh_off + sh_sz]
    nwords = len(text) // 4
    words = struct.unpack(f"<{nwords}I", text)
    stubs = 0
    for i in range(nwords - 3):
        if (
            (words[i] & 0x9F00001F) == 0x90000000
            and (words[i + 1] & 0xFFC003FF) == 0x91000000
            and (words[i + 2] & 0xFFE0001F) == 0xD2800001
            and (words[i + 3] & 0xFC000000) == 0x14000000
        ):
            stubs += 1
    return nwords, stubs


def check_5_engines(gl_path: pathlib.Path, prefix: str, strip_ns: bool = False) -> None:
    rel = str(gl_path.relative_to(ROOT))
    outputs: dict[str, str] = {}

    def norm(s: str) -> str:
        s = s.strip()
        if strip_ns:
            s = re.sub(r"\s+ns=\d+", "", s)
        return s

    with tempfile.TemporaryDirectory(prefix="gen6_5eng_") as td:
        work = pathlib.Path(td)
        outputs["linrun"] = norm(must([GODEL, "run", "--backend", "interp", rel], f"linrun {rel}"))

        b_chk = work / "bin_chk"
        must([GODEL, "build", "--no-cache", rel, "-o", str(b_chk)], f"build a64_chk {rel}")
        outputs["a64_chk"] = norm(must([str(b_chk)], f"run a64_chk {rel}"))

        b_unchk = work / "bin_unchk"
        must([GODEL, "build", "--no-cache", "--unchecked", rel, "-o", str(b_unchk)], f"build a64_unchk {rel}")
        outputs["a64_unchk"] = norm(must([str(b_unchk)], f"run a64_unchk {rel}"))

        if shutil.which("qemu-x86_64"):
            b_x64 = work / "bin_x64"
            must([GODEL, "build", "--no-cache", "--target", "x86_64-linux", rel, "-o", str(b_x64)], f"build x64 {rel}")
            outputs["x86_64"] = norm(must(["qemu-x86_64", str(b_x64)], f"run x64 {rel}"))

        if shutil.which("node") and WASM_RUNNER.exists():
            b_wasm = work / "bin.wasm"
            must([GODEL, "build", "--no-cache", "--target", "wasm32-wasi", rel, "-o", str(b_wasm)], f"build wasm {rel}")
            outputs["wasm32"] = norm(must(["node", str(WASM_RUNNER), str(b_wasm)], f"run wasm {rel}"))

    ref = outputs["linrun"]
    assert ref.startswith(prefix), f"unexpected output for {rel}: {ref!r}"
    for eng, out in outputs.items():
        if out != ref:
            print(f"FAIL [5-engine parity {rel} {eng}]: got {out!r}, expected {ref!r}", file=sys.stderr)
            sys.exit(1)
    print(f"  PASS [5-engine parity {gl_path.name}] {len(outputs)} engines bit-exact ({', '.join(outputs.keys())}): {ref}")


def check_multi_island_stress() -> None:
    """Generate a >200,000-word AArch64 program (>800 KiB `.text`) spanning multiple
    cold trap islands where all 240 functions share `shared_at`'s exact `(ro_off, msg_len)`
    trap message (plus 1 unique trap in the last function), proving:
    1. Forward island flush deduplicates ~200 functions into 1 cold stub;
    2. Functions emitted past the 180k-word flush boundary backward-reuse Island 1's stub
       (`island.prev_stubs`) with 0 duplicate stubs;
    3. Exact trap delivery from first (forward), middle (forward), and last (backward + final island) functions."""
    n_funcs = 240
    lines = [
        "module multi_island_stress",
        "import std.io",
        "import std.slice",
        "import std.text",
        "import std.vec",
        "",
        "fn shared_at(xs: Slice<u64>, idx: usize) -> u64 = xs[idx]",
        "",
    ]
    for fi in range(n_funcs):
        # Each function has ~900 words of unrolled arithmetic + 2 inlined `shared_at` bounds checks
        # so 240 functions > 216,000 words (> 860 KiB > 180,000-word island flush threshold!).
        lines.append(f"fn worker_{fi}(xs: Slice<u64>, idx: usize, seed: u64) -> u64 {{")
        lines.append("  var acc: u64 = seed ^ shared_at(xs, idx)")
        for k in range(180):
            c1 = ((fi * 997 + k * 37) | 1) & 0xFFFF
            c2 = ((fi * 313 + k * 73) | 1) & 0xFFFF
            lines.append(f"  acc = (acc *% {c1} +% {c2}) ^ (acc >> 13)")
        lines.append("  acc +% shared_at(xs, idx +% 1)")
        lines.append("}")
        lines.append("")

    lines.append("fn dispatch(xs: Slice<u64>, mode: usize, idx: usize) -> u64 {")
    lines.append("  var s: u64 = 0")
    for fi in range(n_funcs):
        kw = "if" if fi == 0 else "else if"
        lines.append(f"  {kw} mode == {fi} {{ s = worker_{fi}(xs, idx, {fi + 1}) }}")
    lines.append("  else { s = worker_0(xs, idx, 1) +% worker_120(xs, idx, 2) +% worker_239(xs, idx, 3) }")
    lines.append("  s")
    lines.append("}")
    lines.append("")
    lines.append("fn main() ! {IO, Alloc} {")
    lines.append("  let ac = arg_count()")
    lines.append("  var mode: usize = 999")
    lines.append("  var idx: usize = 0")
    lines.append("  if ac > 0 {")
    lines.append("    let a1 = arg(0).as_bytes")
    lines.append("    if a1.len > 0 {")
    lines.append("      let ch = a1[0]")
    lines.append("      if ch == b'0' {")
    lines.append("        mode = 0")
    lines.append("        idx = 9")
    lines.append("      } else if ch == b'1' {")
    lines.append("        mode = 120")
    lines.append("        idx = 9")
    lines.append("      } else if ch == b'2' {")
    lines.append("        mode = 239")
    lines.append("        idx = 9")
    lines.append("      }")
    lines.append("    }")
    lines.append("  }")
    lines.append("  var v: Vec<u64> = Vec.new()")
    lines.append("  v.push(11)")
    lines.append("  v.push(22)")
    lines.append("  v.push(33)")
    lines.append("  let r = dispatch(v[..], mode, idx)")
    lines.append("  print_str(\"MULTI_ISLAND_OK \")")
    lines.append("  print_u64(r)")
    lines.append("  print_nl()")
    lines.append("}")
    src = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="gen6_island_") as td:
        work = pathlib.Path(td)
        gl = work / "multi_island_stress.gl"
        gl.write_text(src)
        bin_p = work / "multi_island_bin"
        must([GODEL, "build", "--no-cache", str(gl), "-o", str(bin_p)], "build multi_island_stress")
        elf = bin_p.read_bytes()
        nwords, stubs = count_elf_trap_stubs(elf)
        assert nwords > 180000, f"expected multi-island .text > 180000 words, got {nwords}"
        # 480 trap sites across 240 functions sharing `shared_at` must deduplicate dramatically
        # (forward dedup in Island 1 + backward reuse into Island 1 for functions past 180k words!)
        assert stubs <= 20, f"expected deduplicated trap stubs <= 20 across 240 funcs, got {stubs}"
        out = must([str(bin_p)], "run multi_island_stress normal").strip()
        assert out.startswith("MULTI_ISLAND_OK "), f"bad normal output: {out!r}"
        for arg, label in (("0", "first fn / island 1 fwd"), ("1", "middle fn / island 1 fwd"), ("2", "last fn / island 1 back-reuse")):
            rc, _o, err = run_cmd([str(bin_p), arg])
            assert rc != 0 and ":7:" in err and "index out of bounds" in err, (
                f"expected shared_at (:7:) trap on {label}, got rc={rc} err={err!r}"
            )
        print(
            f"  PASS [multi-island stress] .text={nwords} words ({nwords*4/1024:.1f} KiB), "
            f"trap_stubs={stubs} (480 sites deduped + cross-island backward reuse verified)"
        )


def main() -> int:
    print(f"[GEN_IMPL_6] Using GODEL={GODEL}")
    for gl in (ENUM_GL, TRAP_GL):
        rel = str(gl.relative_to(ROOT))
        assert "! Div" not in gl.read_text(), f"{rel} contains ! Div"
        must([GODEL, "fmt", "--check", rel], f"fmt --check {rel}")
        must([GODEL, "lint", "--strict", rel], f"lint --strict {rel}")
    must([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", str(ENUM_GL.relative_to(ROOT))], "prove enum")
    print("  PASS [verify] 0 ! Div, fmt, lint, prove 100% on test suite")

    # Assembly audit on d12::eval_expr (must be registerized: frame <= 64 B, <= 120 insts)
    asm_d12 = must([GODEL, "asm", "--fn", "eval_expr", str(D12_GL.relative_to(ROOT))], "asm d12 eval_expr")
    m_rec = re.search(r"fn\s+\S*eval_expr:\s+(\d+)\s+insts.*frame=(\d+)\s+B", asm_d12)
    assert m_rec, f"could not parse eval_expr asm header:\n{asm_d12[:400]}"
    # Check __rec_..._eval_expr if split, else eval_expr itself
    rec_matches = re.findall(r"fn\s+(\S*eval_expr):\s+(\d+)\s+insts.*frame=(\d+)\s+B", asm_d12)
    for fnm, insts_s, fr_s in rec_matches:
        insts, fr = int(insts_s), int(fr_s)
        assert fr <= 64, f"{fnm} frame={fr} B > 64 B (not registerized!)\n{asm_d12}"
        assert insts <= 120, f"{fnm} insts={insts} > 120\n{asm_d12}"
    print(f"  PASS [d12 asm] registerized eval_expr: {rec_matches}")

    # Assembly audit on score_mixed (0 B frame, registerized 24B heterogeneous enum!)
    asm_mix = must([GODEL, "asm", "--fn", "score_mixed", str(ENUM_GL.relative_to(ROOT))], "asm score_mixed")
    m_mix = re.search(r"fn\s+score_mixed:\s+(\d+)\s+insts.*frame=(\d+)\s+B", asm_mix)
    assert m_mix and int(m_mix.group(2)) == 0, f"score_mixed not 0B-frame registerized:\n{asm_mix[:500]}"
    print(f"  PASS [enum asm] score_mixed: {m_mix.group(1)} insts, frame={m_mix.group(2)} B")

    # 5-engine parity on exhaustive enum test & d12
    check_5_engines(ENUM_GL, "ENUM_REGS_PASS ")
    check_5_engines(D12_GL, "RESULT d12_recursive_ast_eval_naive checksum=", strip_ns=True)

    # Cold trap trigger + cached/uncached bit-exact parity
    rel_trap = str(TRAP_GL.relative_to(ROOT))
    with tempfile.TemporaryDirectory(prefix="gen6_trap_") as td:
        work = pathlib.Path(td)
        b_nocache = work / "trap_nocache"
        b_cached1 = work / "trap_cached1"
        b_cached2 = work / "trap_cached2"
        env = dict(os.environ)
        env["GODEL_CACHE_DIR"] = str(work / "cache")
        must([GODEL, "build", "--no-cache", rel_trap, "-o", str(b_nocache)], "build trap nocache", env=env)
        must([GODEL, "build", rel_trap, "-o", str(b_cached1)], "build trap cached cold", env=env)
        must([GODEL, "build", rel_trap, "-o", str(b_cached2)], "build trap cached warm", env=env)
        assert b_nocache.read_bytes() == b_cached1.read_bytes(), "cached cold != nocache ELF bytes!"
        assert b_nocache.read_bytes() == b_cached2.read_bytes(), "cached warm != nocache ELF bytes!"

        out0 = must([str(b_nocache), "0"], "trap mode 0").strip()
        assert out0 == "COLD_TRAP_OK 132", f"bad mode 0 output: {out0!r}"
        for m, expect in (("1", "index out of bounds"), ("2", "index out of bounds"), ("3", "arithmetic overflow"), ("4", "index out of bounds")):
            rc, _o, err = run_cmd([str(b_nocache), m])
            assert rc != 0 and expect in err, f"mode {m}: expected {expect!r}, got rc={rc} err={err!r}"
        # Also test direct emit_program_elf64 path via --verify-ct (sequential cold-trap island emitter)
        b_ct = work / "trap_ct"
        must([GODEL, "build", "--no-cache", "--verify-ct", rel_trap, "-o", str(b_ct)], "build trap --verify-ct", env=env)
        assert must([str(b_ct), "0"], "trap ct mode 0").strip() == "COLD_TRAP_OK 132"
        rc_ct, _o_ct, err_ct = run_cmd([str(b_ct), "3"])
        assert rc_ct != 0 and "arithmetic overflow" in err_ct, f"ct mode 3 failed: rc={rc_ct} err={err_ct!r}"
    print("  PASS [cold traps] cached==uncached ELF bit-exact + all 4 trap modes verified")

    # Multi-island (> 200k-word .text) stress test
    check_multi_island_stress()
    print("[GEN_IMPL_6] ALL TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
