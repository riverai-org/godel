#!/usr/bin/env python3
"""Head-to-Head Functional SOAC Benchmark Runner (8 Kernels: clang -O3 vs Checked vs Unchecked Godel)."""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
HERE = pathlib.Path(__file__).resolve().parent
GL_SRC = HERE / "seq_bench.gl"
C_SRC = HERE / "c_ref" / "seq_bench.c"
GODEL = os.environ.get("GODEL", str(ROOT / "bin" / "godel"))

RESULT_RE = re.compile(r"^RESULT\s+(\S+)\s+checksum=(\d+)\s+ns=(\d+)\s*$")
ASM_FN_RE = re.compile(r"^fn\s+(k_\S+):\s+(\d+)\s+insts")

KERNELS = [
    "dot_f32",
    "l2_distance_f64",
    "sum_max_count_tuple",
    "filter_map_compact_u64",
    "axpy_zip_map",
    "byte_escape_count",
    "spectral_row_reduce",
    "histogram_4way",
]

FLOAT_KERNELS = {"dot_f32", "l2_distance_f64", "axpy_zip_map", "spectral_row_reduce"}


def run_cmd(cmd: list[str], timeout: float = 300.0) -> tuple[int, str, str]:
    p = subprocess.run(
        cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout
    )
    return p.returncode, p.stdout, p.stderr


def parse_results(stdout: str) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for line in stdout.splitlines():
        m = RESULT_RE.match(line.strip())
        if m:
            out[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return out


def parse_godel_inst_counts(asm_out: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for line in asm_out.splitlines():
        m = ASM_FN_RE.match(line.strip())
        if m:
            counts[m.group(1)[2:]] = int(m.group(2))
    return counts


def parse_objdump_inst_counts(dis_out: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    cur: str | None = None
    for line in dis_out.splitlines():
        m = re.match(r"^[0-9a-f]+\s+<(k_\w+)>:", line)
        if m:
            cur = m.group(1)[2:]
            counts[cur] = 0
            continue
        if cur is not None:
            if not line.strip():
                cur = None
            elif re.match(r"^\s+[0-9a-f]+:\s+[0-9a-f]{8}\s+", line):
                counts[cur] += 1
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5, help="Timed runs per binary (median reported)")
    ap.add_argument("--json", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    print(f"[SEQ_BENCH] Compiler: {GODEL}")
    # 1. Verify 0 ! Div, fmt, lint, strict formal proof on seq_bench.gl
    src_text = GL_SRC.read_text()
    if "! Div" in src_text:
        print("FAIL: seq_bench.gl contains `! Div`", file=sys.stderr)
        return 1
    for label, cmd in [
        ("fmt --check", [GODEL, "fmt", "--check", str(GL_SRC)]),
        ("lint --strict", [GODEL, "lint", "--strict", str(GL_SRC)]),
        (
            "prove --no-cache --strict-slow",
            [GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", "--max-vc-ms", "2000", str(GL_SRC)],
        ),
    ]:
        rc, out, err = run_cmd(cmd)
        if rc != 0:
            print(f"FAIL {label}:\n{out}\n{err}", file=sys.stderr)
            return 1
        print(f"  PASS {label}")

    with tempfile.TemporaryDirectory(prefix="seq_bench_") as td:
        td_p = pathlib.Path(td)
        bin_c = td_p / "seq_c"
        bin_chk = td_p / "seq_chk"
        bin_unc = td_p / "seq_unc"

        # 2. Build all 3 binaries
        for label, cmd in [
            ("clang -O3 -mcpu=native -flto -ffast-math", ["clang", "-O3", "-mcpu=native", "-mtune=native", "-flto", "-fomit-frame-pointer", "-ffast-math", "-DNDEBUG", str(C_SRC), "-lm", "-o", str(bin_c)]),
            ("godel checked", [GODEL, "build", "--no-cache", str(GL_SRC), "-o", str(bin_chk)]),
            ("godel unchecked", [GODEL, "build", "--no-cache", "--unchecked", str(GL_SRC), "-o", str(bin_unc)]),
        ]:
            rc, out, err = run_cmd(cmd)
            if rc != 0:
                print(f"FAIL build {label}:\n{out}\n{err}", file=sys.stderr)
                return 1
        print("  PASS built clang -O3 -mcpu=native, Godel Checked, and Godel Unchecked")

        # 3. Collect per-kernel instruction counts (query each kernel explicitly if inlined)
        _, dis_c, _ = run_cmd(["objdump", "-d", str(bin_c)])
        inst_c = parse_objdump_inst_counts(dis_c)
        inst_chk: dict[str, int] = {}
        inst_unc: dict[str, int] = {}
        for k in KERNELS:
            _, a_chk, _ = run_cmd([GODEL, "asm", str(GL_SRC), "--fn", f"k_{k}"])
            _, a_unc, _ = run_cmd([GODEL, "asm", "--unchecked", str(GL_SRC), "--fn", f"k_{k}"])
            inst_chk.update(parse_godel_inst_counts(a_chk))
            inst_unc.update(parse_godel_inst_counts(a_unc))

        # 4. Run median-of-N benchmarks (1 warmup + N measured runs)
        timings: dict[str, dict[str, list[int]]] = {
            "c": {k: [] for k in KERNELS},
            "chk": {k: [] for k in KERNELS},
            "unc": {k: [] for k in KERNELS},
        }
        chks: dict[str, dict[str, int]] = {"c": {}, "chk": {}, "unc": {}}

        for tag, bp in [("c", bin_c), ("chk", bin_chk), ("unc", bin_unc)]:
            # warmup
            rc, out, err = run_cmd([str(bp)])
            if rc != 0:
                print(f"FAIL warmup {tag}:\n{out}\n{err}", file=sys.stderr)
                return 1
            for _ in range(args.runs):
                rc, out, err = run_cmd([str(bp)])
                if rc != 0:
                    print(f"FAIL run {tag}:\n{out}\n{err}", file=sys.stderr)
                    return 1
                res = parse_results(out)
                for k in KERNELS:
                    if k not in res:
                        print(f"FAIL missing kernel {k} in {tag} output:\n{out}", file=sys.stderr)
                        return 1
                    cval, ns = res[k]
                    chks[tag][k] = cval
                    timings[tag][k].append(ns)

        # 5. Verify checksums & print 3-way table
        print()
        hdr = (
            f"{'Kernel':<24} {'Clang(ms)':>10} {'G-Chk(ms)':>10} {'G-Unc(ms)':>10} "
            f"{'Chk/C':>8} {'Unc/C':>8} {'Tax%':>7} {'Inst(C/K/U)':>15}"
        )
        print(hdr)
        print("-" * len(hdr))

        ratios_chk: list[float] = []
        ratios_unc: list[float] = []
        taxes: list[float] = []
        rows_json: list[dict[str, object]] = []
        all_ok = True

        for k in KERNELS:
            cc, ck, cu = chks["c"][k], chks["chk"][k], chks["unc"][k]
            if ck != cu:
                print(f"FAIL checked != unchecked checksum on {k}: {ck} != {cu}", file=sys.stderr)
                all_ok = False
            if k in FLOAT_KERNELS:
                diff = abs(ck - cc)
                rel = diff / max(1, abs(cc))
                if rel > 1e-3:
                    print(f"FAIL float checksum drift on {k}: godel={ck} clang={cc} rel={rel:.2e}", file=sys.stderr)
                    all_ok = False
            else:
                if ck != cc:
                    print(f"FAIL integer checksum mismatch on {k}: godel={ck} != clang={cc}", file=sys.stderr)
                    all_ok = False

            mc = statistics.median(timings["c"][k]) / 1e6
            mk = statistics.median(timings["chk"][k]) / 1e6
            mu = statistics.median(timings["unc"][k]) / 1e6
            sp_chk = mc / mk if mk > 0 else 0.0
            sp_unc = mc / mu if mu > 0 else 0.0
            tax = ((mk - mu) / mu * 100.0) if mu > 0 else 0.0
            ratios_chk.append(sp_chk)
            ratios_unc.append(sp_unc)
            taxes.append(tax)

            ic = inst_c.get(k, 0)
            ik = inst_chk.get(k, 0)
            iu = inst_unc.get(k, 0)
            print(
                f"{k:<24} {mc:10.3f} {mk:10.3f} {mu:10.3f} "
                f"{sp_chk:7.2f}x {sp_unc:7.2f}x {tax:+6.2f}% {f'{ic}/{ik}/{iu}':>15}"
            )
            rows_json.append(
                {
                    "kernel": k,
                    "clang_ms": round(mc, 4),
                    "godel_chk_ms": round(mk, 4),
                    "godel_unc_ms": round(mu, 4),
                    "speedup_chk_vs_clang": round(sp_chk, 4),
                    "speedup_unc_vs_clang": round(sp_unc, 4),
                    "checked_tax_pct": round(tax, 3),
                    "insts_clang": ic,
                    "insts_godel_chk": ik,
                    "insts_godel_unc": iu,
                    "checksum_clang": cc,
                    "checksum_godel_chk": ck,
                    "checksum_godel_unc": cu,
                }
            )

        geo_chk = math.exp(sum(math.log(x) for x in ratios_chk) / len(ratios_chk))
        geo_unc = math.exp(sum(math.log(x) for x in ratios_unc) / len(ratios_unc))
        med_tax = statistics.median(taxes)
        wins_chk = sum(1 for x in ratios_chk if x >= 1.0)
        wins_unc = sum(1 for x in ratios_unc if x >= 1.0)
        print("-" * len(hdr))
        print(
            f"{'GEOMEAN / SUMMARY':<24} {'':>10} {'':>10} {'':>10} "
            f"{geo_chk:7.2f}x {geo_unc:7.2f}x {med_tax:+6.2f}%  "
            f"(wins: {wins_chk}/8 chk, {wins_unc}/8 unc)"
        )

        if args.json:
            payload = {
                "compiler": GODEL,
                "runs": args.runs,
                "geomean_speedup_chk_vs_clang": round(geo_chk, 4),
                "geomean_speedup_unc_vs_clang": round(geo_unc, 4),
                "median_checked_tax_pct": round(med_tax, 3),
                "wins_chk": wins_chk,
                "wins_unc": wins_unc,
                "kernels": rows_json,
            }
            pathlib.Path(args.json).write_text(json.dumps(payload, indent=2) + "\n")

        if not all_ok:
            return 1

    print("[SEQ_BENCH] ALL 8 KERNELS VERIFIED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
