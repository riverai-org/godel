#!/usr/bin/env python3
"""End-to-End DWARF v5 Verification Suite (`tests/dwarf_debug/run_tests.py`).

Validates that `godelc/codegen/dwarf.gl` emits spec-compliant DWARF v5 debug
sections (`.debug_abbrev`, `.debug_info`, `.debug_str`, `.debug_line`) that
external GNU binutils tools (`readelf`, `objdump`, `addr2line`, `nm`) parse
with zero warnings or corruption, including:
  - `DW_TAG_compile_unit` + `DW_TAG_subprogram` DIEs with exact `DW_AT_name`,
    `DW_AT_low_pc`, `DW_AT_high_pc`, `DW_AT_decl_file`, `DW_AT_decl_line`,
    `DW_AT_frame_base`, and `DW_AT_external`
  - DWARF v5 `.debug_str` (`SHF_MERGE | SHF_STRINGS`) string table
  - DWARF v5 `.debug_line` directory/file tables, special opcodes, and
    `prologue_end` markers
  - `addr2line -e -f` resolution across function entry and post-prologue PCs
  - Runtime `GLSY01` multi-frame source-mapped trap backtraces
"""

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
RUNNER = os.path.join("tests", "dwarf_debug", "dwarf_runner.gl")
SAMPLE = os.path.join("tests", "profile_dwarf", "sample_target.gl")

EXPECTED_FNS = (
    "hot_compute_kernel",
    "cold_helper",
    "dispatch_workload",
    "trigger_bounds_trap",
    "middle_stage",
    "outer_stage",
    "main",
)


def run(cmd, cwd=ROOT, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError(
            f"command failed (rc={r.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}"
        )
    return r


def find_fn_line(src_path, fn_name):
    pat = re.compile(rf"^fn\s+{re.escape(fn_name)}\b")
    with open(os.path.join(ROOT, src_path), "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            if pat.match(line):
                return idx
    raise AssertionError(f"function {fn_name} not found in {src_path}")


def parse_subprograms(info_text):
    """Parse DW_TAG_subprogram DIEs from `objdump --dwarf=info` output."""
    subprograms = {}
    cur = None
    for raw in info_text.splitlines():
        line = raw.strip()
        if "Abbrev Number:" in line:
            if cur is not None and "name" in cur:
                subprograms[cur["name"]] = cur
            if "(DW_TAG_subprogram)" in line:
                cur = {}
            else:
                cur = None
            continue
        if cur is None:
            continue
        if "DW_AT_name" in line:
            cur["name"] = line.rsplit(":", 1)[-1].strip()
        elif "DW_AT_low_pc" in line:
            cur["low_pc"] = int(line.rsplit(":", 1)[-1].strip(), 16)
        elif "DW_AT_high_pc" in line:
            val = line.rsplit(":", 1)[-1].strip()
            cur["high_pc"] = int(val, 16) if val.startswith("0x") else int(val, 10)
        elif "DW_AT_decl_file" in line:
            cur["decl_file"] = int(line.rsplit(":", 1)[-1].strip(), 10)
        elif "DW_AT_decl_line" in line:
            cur["decl_line"] = int(line.rsplit(":", 1)[-1].strip(), 10)
        elif "DW_AT_frame_base" in line:
            cur["frame_base"] = line
        elif "DW_AT_external" in line:
            cur["external"] = True
    if cur is not None and "name" in cur:
        subprograms[cur["name"]] = cur
    return subprograms


def main():
    os.chdir(ROOT)
    expected_lines = {fn: find_fn_line(SAMPLE, fn) for fn in EXPECTED_FNS}

    with tempfile.TemporaryDirectory(prefix="godel_dwarf_v5_") as tmp:
        runner_bin = os.path.join(tmp, "dwarf_runner")
        sample_bin = os.path.join(tmp, "sample_target")

        print("[1/6] Building live dwarf_runner against godelc/codegen/dwarf.gl...")
        run([GODEL, "build", RUNNER, "-o", runner_bin])

        print("[2/6] Emitting debug ELF64 binary with DWARF v5 sections...")
        run([runner_bin, SAMPLE, "-o", sample_bin, "--no-cache"])

        print("[3/6] Verifying ELF64 section headers (readelf -S)...")
        sec_out = run(["readelf", "-S", sample_bin]).stdout
        for sec in (".symtab", ".strtab", ".debug_line", ".debug_abbrev", ".debug_info", ".debug_str"):
            assert sec in sec_out, f"missing ELF section {sec} in:\n{sec_out}"
        assert re.search(r"\.debug_str\s+PROGBITS\s+.*\n.*\s+MS\s+", sec_out), (
            f".debug_str missing SHF_MERGE|SHF_STRINGS flags in:\n{sec_out}"
        )

        print("[4/6] Verifying objdump & readelf parse every DWARF v5 section with 0 warnings...")
        od_full = run(["objdump", "--dwarf=info,abbrev,decodedline,rawline,str", sample_bin])
        assert od_full.stderr.strip() == "", f"objdump DWARF warnings:\n{od_full.stderr}"
        re_full = run(["readelf", "-w", sample_bin])
        assert re_full.stderr.strip() == "", f"readelf -w warnings:\n{re_full.stderr}"

        od_info = run(["objdump", "--dwarf=info", sample_bin])
        assert od_info.stderr.strip() == "", f"objdump --dwarf=info warnings:\n{od_info.stderr}"
        info_txt = od_info.stdout
        assert "Version:       5" in info_txt, f"expected DWARF v5 CU header:\n{info_txt}"
        assert "DW_UT_compile (1)" in info_txt, f"expected DW_UT_compile:\n{info_txt}"
        assert "Pointer Size:  8" in info_txt, f"expected 64-bit pointer size:\n{info_txt}"
        assert "DW_TAG_compile_unit" in info_txt
        assert "godelc" in info_txt
        assert SAMPLE in info_txt

        # Cross-check every DW_TAG_subprogram against nm -S symbol addresses & sizes.
        nm_out = run(["nm", "-S", sample_bin]).stdout
        sym_addrs = {}
        for ln in nm_out.splitlines():
            parts = ln.split()
            if len(parts) == 4 and parts[2] in ("T", "t"):
                sym_addrs[parts[3]] = (int(parts[0], 16), int(parts[1], 16))

        subprogs = parse_subprograms(info_txt)
        assert "_start" in subprogs, f"missing _start subprogram DIE in:\n{info_txt}"
        assert "DW_OP_reg31" in subprogs["_start"].get("frame_base", "")
        for fn in EXPECTED_FNS:
            assert fn in sym_addrs, f"missing {fn} in nm -S"
            assert fn in subprogs, f"missing DW_TAG_subprogram for {fn} in .debug_info"
            sp = subprogs[fn]
            sym_va, sym_sz = sym_addrs[fn]
            assert sp["low_pc"] == sym_va, f"{fn}: low_pc {hex(sp['low_pc'])} != {hex(sym_va)}"
            assert sp["high_pc"] == sym_sz, f"{fn}: high_pc {sp['high_pc']} != {sym_sz}"
            assert sp["decl_file"] == 0, f"{fn}: expected decl_file=0, got {sp['decl_file']}"
            assert sp["decl_line"] == expected_lines[fn], (
                f"{fn}: decl_line {sp['decl_line']} != {expected_lines[fn]}"
            )
            assert sp.get("external") is True, f"{fn}: expected DW_AT_external"
            assert "DW_OP_reg29" in sp.get("frame_base", ""), (
                f"{fn}: expected DW_OP_reg29 frame_base, got {sp.get('frame_base')}"
            )
        print(f"      PASS: {len(subprogs)} DW_TAG_subprogram DIEs verified against nm -S & source lines")

        print("[5/6] Verifying DWARF v5 .debug_line (decodedline, rawline, addr2line)...")
        od_line = run(["objdump", "--dwarf=decodedline", sample_bin])
        assert od_line.stderr.strip() == "", f"decodedline warnings:\n{od_line.stderr}"
        assert "sample_target.gl" in od_line.stdout
        re_raw = run(["readelf", "--debug-dump=rawline", sample_bin])
        assert re_raw.stderr.strip() == "", f"rawline warnings:\n{re_raw.stderr}"
        assert "DWARF Version:               5" in re_raw.stdout
        assert "prologue_end" in re_raw.stdout.lower(), "missing prologue_end in .debug_line"
        assert "Special opcode" in re_raw.stdout, "expected DWARF v5 special opcodes in .debug_line"

        for fn in EXPECTED_FNS:
            sym_va, sym_sz = sym_addrs[fn]
            addrs = [hex(sym_va + 4)]
            if sym_sz > 8:
                addrs.append(hex(sym_va + 8))
            a2l = run(["addr2line", "-e", sample_bin, "-f", *addrs]).stdout.strip().splitlines()
            assert len(a2l) == 2 * len(addrs), f"unexpected addr2line output for {fn}: {a2l}"
            exp_suffix = f"sample_target.gl:{expected_lines[fn]}"
            for i in range(len(addrs)):
                got_fn = a2l[2 * i].strip()
                got_loc = a2l[2 * i + 1].strip()
                assert got_fn == fn, f"addr2line fn mismatch at {addrs[i]}: {got_fn} != {fn}"
                assert got_loc.endswith(exp_suffix), (
                    f"addr2line loc mismatch for {fn} at {addrs[i]}: {got_loc} !endswith {exp_suffix}"
                )

        # Also verify _start resolves via DWARF to _start / <runtime>:1.
        start_va = sym_addrs["_start"][0]
        a2l_start = run(["addr2line", "-e", sample_bin, "-f", hex(start_va)]).stdout.strip().splitlines()
        assert a2l_start[0].strip() == "_start", f"unexpected _start fn: {a2l_start}"
        assert a2l_start[1].strip().endswith("<runtime>:1"), f"unexpected _start loc: {a2l_start}"
        print(f"      PASS: addr2line verified for all {len(EXPECTED_FNS)} user functions (+4/+8) and _start")

        print("[6/6] Verifying GLSY01 runtime multi-frame trap backtrace...")
        trap_res = run([sample_bin, "trap"], check=False)
        assert trap_res.returncode == 134, f"expected rc=134, got {trap_res.returncode}"
        bt = trap_res.stderr
        assert f"panicked at {SAMPLE}:{expected_lines['trigger_bounds_trap']} in trigger_bounds_trap" in bt
        for frame_fn in ("trigger_bounds_trap", "middle_stage", "outer_stage"):
            assert f"{frame_fn} ({SAMPLE}:{expected_lines[frame_fn]})" in bt
        print("      PASS: multi-frame GLSY01 trap backtrace verified")

    print("\nALL DWARF v5 VERIFICATION GATES PASSED (100%).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
