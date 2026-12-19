#!/usr/bin/env python3
"""End-to-End Verification Gate for W2.7:
1. Canonical `.gl` formatting (`godel fmt --check`) & 100% PROVED+GKERNEL (`godel prove --no-cache`)
2. ELF64 `.symtab`/`.strtab` (`nm -S`, `readelf -s`, `objdump -d`) & DWARF v5 `.debug_line`
   (`readelf --debug-dump=decodedline`, `addr2line -e -f`)
3. Multi-frame runtime trap source-mapped backtrace (`GLSY01` + AArch64 `x29`/`x30` unwind)
4. Hardware PMU / `SIGPROF` sampling profiler (`cli_profile.gl`) + interactive SVG Flamegraph
"""

import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
SAMPLE = os.path.join("tests", "profile_dwarf", "sample_target.gl")
RUNNER = os.path.join("tests", "profile_dwarf", "profile_runner.gl")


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


def main():
    os.chdir(ROOT)
    expected_lines = {
        fn: find_fn_line(SAMPLE, fn)
        for fn in (
            "hot_compute_kernel",
            "cold_helper",
            "dispatch_workload",
            "trigger_bounds_trap",
            "middle_stage",
            "outer_stage",
            "main",
        )
    }

    # Gate 1: Formatting + 100% PROVED+GKERNEL on godelc/codegen/dwarf.gl
    print("[1/5] Checking canonical formatting (godel fmt --check)...")
    gl_files = [
        "godelc/codegen/dwarf.gl",
        "godelc/cli/profile.gl",
        RUNNER,
        SAMPLE,
    ]
    r = run([GODEL, "fmt", "--check", *gl_files])
    assert "0 would change" in r.stdout, f"unexpected fmt output:\n{r.stdout}"
    print(f"      PASS: {r.stdout.strip()}")

    print("[2/5] Verifying 100% PROVED+GKERNEL on godelc/codegen/dwarf.gl (godel prove --no-cache)...")
    r = run([GODEL, "prove", "--no-cache", "godelc/codegen/dwarf.gl"])
    assert "[ok] godelc/codegen/dwarf.gl" in r.stdout, f"prove failed:\n{r.stdout}\n{r.stderr}"
    assert "[fail]" not in r.stderr
    summary = [ln for ln in r.stdout.splitlines() if "[ok] godelc/codegen/dwarf.gl" in ln][-1]
    print(f"      PASS: {summary}")

    with tempfile.TemporaryDirectory(prefix="godel_profile_dwarf_") as tmp:
        runner_bin = os.path.join(tmp, "profile_runner")
        sample_bin = os.path.join(tmp, "sample_target")
        flame_svg = os.path.join(tmp, "flamegraph.svg")

        run([GODEL, "build", RUNNER, "-o", runner_bin])
        r_self = run([runner_bin, "selftest"])
        assert "selftest: PASS" in r_self.stdout

        # Gate 2: ELF64 .symtab/.strtab + DWARF v5 .debug_line
        print("[3/5] Verifying ELF64 .symtab/.strtab & DWARF v5 .debug_line with nm/readelf/addr2line...")
        run([runner_bin, "debug-build", SAMPLE, "-o", sample_bin])

        nm_out = run(["nm", "-S", sample_bin]).stdout
        sym_addrs = {}
        for line in nm_out.splitlines():
            parts = line.split()
            if len(parts) == 4 and parts[2] in ("T", "t"):
                addr_hex, size_hex, _typ, name = parts
                sym_addrs[name] = (int(addr_hex, 16), int(size_hex, 16))
        for fn in expected_lines:
            assert fn in sym_addrs, f"missing symbol {fn} in nm output:\n{nm_out}"
            addr, sz = sym_addrs[fn]
            assert addr >= 0x4000B0 and sz > 0, f"invalid symbol {fn}: addr={hex(addr)} sz={sz}"

        readelf_s = run(["readelf", "-s", sample_bin]).stdout
        for fn in ("hot_compute_kernel", "cold_helper", "trigger_bounds_trap", "main"):
            assert re.search(rf"FUNC\s+GLOBAL\s+DEFAULT\s+1\s+{re.escape(fn)}\b", readelf_s), (
                f"missing STT_FUNC GLOBAL entry for {fn} in readelf -s"
            )

        decoded = run(["readelf", "--debug-dump=decodedline", sample_bin])
        assert decoded.stderr.strip() == "", f"readelf DWARF warnings:\n{decoded.stderr}"
        assert "sample_target.gl" in decoded.stdout

        check_fns = ["hot_compute_kernel", "cold_helper", "trigger_bounds_trap", "middle_stage", "outer_stage"]
        query_addrs = [hex(sym_addrs[fn][0] + 4) for fn in check_fns]
        a2l_lines = run(["addr2line", "-e", sample_bin, "-f", *query_addrs]).stdout.strip().splitlines()
        assert len(a2l_lines) == 2 * len(check_fns), f"unexpected addr2line output:\n{a2l_lines}"
        for idx, fn in enumerate(check_fns):
            got_fn = a2l_lines[2 * idx].strip()
            got_loc = a2l_lines[2 * idx + 1].strip()
            exp_suffix = f"sample_target.gl:{expected_lines[fn]}"
            assert got_fn == fn, f"addr2line fn mismatch: expected {fn}, got {got_fn}"
            assert got_loc.endswith(exp_suffix), (
                f"addr2line line mismatch for {fn}: expected *{exp_suffix}, got {got_loc}"
            )
        print(f"      PASS: {len(check_fns)} functions verified via nm -S, readelf -s, decodedline, and addr2line")

        # Gate 3: Multi-frame runtime trap source-mapped stack trace
        print("[4/5] Verifying multi-frame runtime trap source-mapped backtrace...")
        trap_res = run([sample_bin, "trap"], check=False)
        assert trap_res.returncode == 134, f"expected trap rc=134, got {trap_res.returncode}\n{trap_res.stderr}"
        bt = trap_res.stderr
        assert f"panicked at {SAMPLE}:{expected_lines['trigger_bounds_trap']} in trigger_bounds_trap" in bt, (
            f"missing panicked header in trap stderr:\n{bt}"
        )
        assert "stack backtrace:" in bt, f"missing stack backtrace header:\n{bt}"
        for frame_fn in ("trigger_bounds_trap", "middle_stage", "outer_stage"):
            needle = f"{frame_fn} ({SAMPLE}:{expected_lines[frame_fn]})"
            assert needle in bt, f"missing backtrace frame '{needle}' in:\n{bt}"
        assert f"({SAMPLE}:{expected_lines['main']})" in bt, f"missing main frame in:\n{bt}"
        print("      PASS: 4-frame source-mapped backtrace verified (trigger_bounds_trap -> middle_stage -> outer_stage -> main)")

        # Gate 4: Hardware PMU / SIGPROF sampling profiler + interactive SVG Flamegraph
        print("[5/5] Verifying hardware PMU / SIGPROF profiler & interactive SVG Flamegraph...")
        prof_res = run([runner_bin, "profile", SAMPLE, "--freq", "1000", "--svg", flame_svg])
        out = prof_res.stdout
        assert "Godel Profile Report" in out, f"missing profile report header:\n{out}"
        assert "Top Hot Functions:" in out, f"missing hot functions table:\n{out}"
        assert "rusage:" in out, f"missing rusage metrics:\n{out}"

        hot_rows = []
        in_table = False
        for ln in out.splitlines():
            if ln.startswith("----"):
                in_table = True
                continue
            if in_table:
                if not ln.strip() or ln.startswith("Flamegraph"):
                    break
                hot_rows.append(ln)
        assert len(hot_rows) >= 2, f"expected >=2 hot function rows, got:\n{out}"
        assert "hot_compute_kernel" in hot_rows[0], (
            f"expected hot_compute_kernel as #1 hot function, got:\n{hot_rows[0]}"
        )
        assert f"{SAMPLE}:{expected_lines['hot_compute_kernel']}" in hot_rows[0], (
            f"expected source file:line in top hot row, got:\n{hot_rows[0]}"
        )

        # Validate SVG as strict XML and inspect call tree
        tree = ET.parse(flame_svg)
        root = tree.getroot()
        assert root.tag.endswith("svg"), f"invalid SVG root tag: {root.tag}"
        svg_text = open(flame_svg, "r", encoding="utf-8").read()
        for sym in ("hot_compute_kernel", "dispatch_workload", f"{SAMPLE}:{expected_lines['hot_compute_kernel']}"):
            assert sym in svg_text, f"missing '{sym}' in SVG flamegraph"
        rects = [el for el in root.iter() if el.tag.endswith("rect")]
        titles = [el.text or "" for el in root.iter() if el.tag.endswith("title")]
        assert len(rects) >= 4, f"expected >=4 flamegraph bars, got {len(rects)}"
        assert any("hot_compute_kernel" in t and "%" in t for t in titles), (
            f"expected hover tooltip for hot_compute_kernel with %, got: {titles}"
        )
        print(f"      PASS: #1 hot function = hot_compute_kernel, valid XML SVG with {len(rects)} rects & {len(titles)} tooltips")

    print("\nALL W2.7 PROFILE + DWARF VERIFICATION GATES PASSED (100%).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
