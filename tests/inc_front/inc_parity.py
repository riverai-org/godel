#!/usr/bin/env python3
"""Deterministic 65-case incremental vs cold diagnostic parity harness (M2.3).

Verifies:
  1. 65 randomized edits (18 valid body, 10 type-error, 8 scope-error,
     6 syntax-error, 5 uninferred-meta-ID, 5 effect-row, 5 ownership/move,
     5 signature, 3 termination) on a temporary 26k+ LOC clone of godelc/xel.gdl:
     incremental cached `godel check` MUST match fresh cold uncached `godel check`
     byte-for-byte (exit code + stdout + stderr), with median valid body edit <= 250ms.
  2. Multi-module Salsa early cutoff (body-only import edit) & cross-module
     signature invalidation.
  3. Direct ANF Program Core (`--pcore-direct` / `emit-pcore`): 0 W1-W6 violations
     and byte-for-byte identical Lin output vs `tlower.gdl` on refinements.gdl,
     ex_msort.gdl, and demos/httpd/httpd.gdl.
"""

import argparse
import os
import re
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def find_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p.parent, *p.parents]:
        if (parent / "selfhost" / "xel.gdl").is_file() and (parent / "compiler" / "Cargo.toml").is_file():
            return parent
    raise RuntimeError("Could not locate Godel repository root")


def find_stage1(root: Path, godel: Path) -> Path:
    env_s1 = os.environ.get("GODEL_STAGE1")
    if env_s1 and Path(env_s1).is_file():
        return Path(env_s1)
    # Ensure stage-1 is built and pick the newest binary in the stage1 cache
    subprocess.run([str(godel), "check", "godelc/lower.gdl"], cwd=root, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cache_env = os.environ.get("GODEL_CACHE")
    candidates = []
    if cache_env:
        candidates.append(Path(cache_env) / "stage1")
    candidates.extend([
        Path.home() / "godel-scratch" / "cache" / "stage1",
        Path.home() / ".cache" / "godel" / "stage1",
        root / "compiler" / "target" / "godelc" / "stage1",
    ])
    found = []
    for base in candidates:
        if base.is_dir():
            for exe in base.glob("*/godelc"):
                if exe.is_file():
                    found.append(exe)
    if not found:
        raise RuntimeError("Could not locate stage-1 godelc binary; pass --stage1 or set GODEL_STAGE1")
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0]


def run_check(root: Path, godel: Path, stage1: Path, target: str, warm_dir: Path, tmp: Path, cold: bool):
    env = os.environ.copy()
    if cold:
        cdir = tmp / f"cold_{time.time_ns()}"
        cdir.mkdir(parents=True, exist_ok=True)
        s1 = cdir / "godelc"
        os.symlink(stage1, s1)
        env["GODEL_STAGE1"] = str(s1)
        t0 = time.perf_counter()
        p = subprocess.run([str(godel), "check", target], cwd=root, env=env, capture_output=True, text=True)
        dt = (time.perf_counter() - t0) * 1000.0
        shutil.rmtree(cdir, ignore_errors=True)
        return p.returncode, p.stdout, p.stderr, dt
    else:
        s1 = warm_dir / "godelc"
        env["GODEL_STAGE1"] = str(s1)
        t0 = time.perf_counter()
        p = subprocess.run([str(godel), "check", target], cwd=root, env=env, capture_output=True, text=True)
        dt = (time.perf_counter() - t0) * 1000.0
        return p.returncode, p.stdout, p.stderr, dt


def run_65_parity(root: Path, godel: Path, stage1: Path, warm_dir: Path, tmp: Path, seed: int, max_median_ms: float) -> int:
    src_path = root / "selfhost" / "xel.gdl"
    orig_text = src_path.read_text()
    # Copy to a sibling temp module so godelc/xel.gdl is never modified on disk
    clone_rel = "godelc/_inc_parity_tmp.gdl"
    clone_path = root / clone_rel
    base_text = orig_text.replace("module godelc.elab.check.xel\n", "module godelc._inc_parity_tmp\n", 1)
    lines = base_text.splitlines(keepends=True)

    defs = []
    i = 0
    while i < len(lines):
        m = re.match(r'^def ([a-zA-Z0-9_]+) \(([^)]*)\)([^:\n]*):([^:=\n]+):=\s*$', lines[i])
        if m and i + 1 < len(lines) and lines[i + 1].startswith('  ') and not lines[i + 1].lstrip().startswith('--'):
            if not any(k in lines[i + 1] for k in ("decreases", "requires", "ensures")):
                defs.append((m.group(1), i, i + 1, lines[i], lines[i + 1]))
        i += 1

    rng = random.Random(seed)
    rng.shuffle(defs)

    try:
        clone_path.write_text(base_text)
        rc0, out0, err0, dt0 = run_check(root, godel, stage1, clone_rel, warm_dir, tmp, cold=False)
        if rc0 != 0:
            print(f"FAIL: initial cold check failed (rc={rc0}):\n{out0}\n{err0}", file=sys.stderr)
            return 1
        rc1, _, _, dt1 = run_check(root, godel, stage1, clone_rel, warm_dir, tmp, cold=False)
        assert rc1 == 0
        print(f"[suite 1] clone of godelc/xel.gdl ({len(lines)} LOC): cold={dt0:.0f}ms warm_noop={dt1:.1f}ms")

        tests = []
        idx = 0

        # 1. 18 valid single-body edits
        for k in range(18):
            name, sl, bl, sline, bline = defs[idx]; idx += 1
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}let _p{k} : u64 := {100 + k}\n{bline}"
            tests.append((f"valid_body_{k}({name})", "".join(nl), True))

        # 2. 10 type-error single-body edits
        for k in range(10):
            name, sl, bl, sline, bline = defs[idx]; idx += 1
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}let _bad{k} : u64 := true\n{bline}"
            tests.append((f"type_err_{k}({name})", "".join(nl), False))

        # 3. 8 scope-error single-body edits
        for k in range(8):
            name, sl, bl, sline, bline = defs[idx]; idx += 1
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}let _u{k} := __undef_var_{k}__\n{bline}"
            tests.append((f"scope_err_{k}({name})", "".join(nl), False))

        # 4. 6 syntax-error single-body edits
        for k in range(6):
            name, sl, bl, sline, bline = defs[idx]; idx += 1
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}let _syn{k} := (1 + \n{bline}"
            tests.append((f"syntax_err_{k}({name})", "".join(nl), False))

        # 5. 5 uninferred-meta-ID errors
        pure_defs = [d for d in defs[idx:] if "!" not in d[3]]
        for k in range(min(5, len(pure_defs))):
            name, sl, bl, sline, bline = pure_defs[k]
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}let _meta{k} := Vec.new ()\n{bline}"
            tests.append((f"meta_err_{k}({name})", "".join(nl), False))

        # 6. 5 effect-row errors
        for k in range(min(5, max(0, len(pure_defs) - 5))):
            name, sl, bl, sline, bline = pure_defs[5 + k]
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}let _eff{k} : Vec u8 := Vec.new ()\n{bline}"
            tests.append((f"effect_err_{k}({name})", "".join(nl), False))

        # 7. 5 ownership / use-after-move edits
        alloc_defs = [d for d in defs[idx + 5:] if "Alloc" in d[3]]
        for k in range(min(5, len(alloc_defs))):
            name, sl, bl, sline, bline = alloc_defs[k]
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}let _v1 : Vec u8 := s_of \"hi\"\n{indent}let _v2 := s_cat _v1 _v1\n{bline}"
            tests.append((f"own_err_{k}({name})", "".join(nl), False))

        # 8. 5 signature edits
        sig_defs = [d for d in defs[idx + 15:] if ": Bool :=" in d[3]]
        for k in range(min(5, len(sig_defs))):
            name, sl, bl, sline, bline = sig_defs[k]
            nl = lines[:]
            nl[sl] = sline.replace(": Bool :=", ": u64 :=", 1)
            tests.append((f"sig_edit_{k}({name})", "".join(nl), False))

        # 9. 3 termination edits
        for k in range(min(3, max(0, len(pure_defs) - 10))):
            name, sl, bl, sline, bline = pure_defs[10 + k]
            indent = bline[:len(bline) - len(bline.lstrip(' '))]
            nl = lines[:]
            nl[bl] = f"{indent}while true do ()\n{bline}"
            tests.append((f"term_err_{k}({name})", "".join(nl), False))

        inc_times = []
        failures = 0
        for idx_t, (label, content, is_valid_body) in enumerate(tests):
            clone_path.write_text(content)
            rc_i, out_i, err_i, dt_i = run_check(root, godel, stage1, clone_rel, warm_dir, tmp, cold=False)
            rc_c, out_c, err_c, dt_c = run_check(root, godel, stage1, clone_rel, warm_dir, tmp, cold=True)
            if (rc_i, out_i, err_i) != (rc_c, out_c, err_c):
                failures += 1
                print(f"MISMATCH [{idx_t + 1}/{len(tests)}] {label}: rc inc={rc_i} cold={rc_c}")
                print(f"  STDOUT inc : {out_i[:300]!r}")
                print(f"  STDOUT cold: {out_c[:300]!r}")
                print(f"  STDERR inc : {err_i[:300]!r}")
                print(f"  STDERR cold: {err_c[:300]!r}")
            else:
                if is_valid_body:
                    inc_times.append(dt_i)
                if (idx_t + 1) % 10 == 0 or idx_t == len(tests) - 1:
                    print(f"  [{idx_t + 1}/{len(tests)}] PASS {label}: inc={dt_i:.0f}ms cold={dt_c:.0f}ms rc={rc_i}")

        inc_times.sort()
        med = inc_times[len(inc_times) // 2] if inc_times else 0.0
        print(f"[suite 1] {len(tests) - failures}/{len(tests)} BYTE-FOR-BYTE IDENTICAL; valid body edit min={min(inc_times):.0f}ms median={med:.0f}ms max={max(inc_times):.0f}ms")
        if failures > 0:
            return 1
        if max_median_ms > 0 and med > max_median_ms:
            print(f"FAIL: median valid body edit {med:.0f}ms exceeded budget {max_median_ms:.0f}ms", file=sys.stderr)
            return 1
        return 0
    finally:
        if clone_path.exists():
            clone_path.unlink()


def run_multimod_salsa(root: Path, godel: Path, stage1: Path, warm_dir: Path, tmp: Path) -> int:
    pkg = tmp / "salsa_pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    mod_a = pkg / "mod_a.gdl"
    mod_b = pkg / "mod_b.gdl"
    mod_a.write_text("module mod_a\ndef helper (x : u64) : u64 := x + 1\n")
    mod_b.write_text("module mod_b\nimport mod_a\ndef caller (x : u64) : u64 := helper x + 2\n")
    rc1, _, e1, _ = run_check(root, godel, stage1, str(mod_a), warm_dir, tmp, cold=False)
    rc2, _, e2, _ = run_check(root, godel, stage1, str(mod_b), warm_dir, tmp, cold=False)
    if rc1 != 0 or rc2 != 0:
        print(f"FAIL: multi-mod cold check failed: {e1}\n{e2}", file=sys.stderr)
        return 1
    # Body-only edit to mod_a -> check mod_a -> check mod_b (early cutoff)
    mod_a.write_text("module mod_a\ndef helper (x : u64) : u64 := x + 100\n")
    rc3, _, _, _ = run_check(root, godel, stage1, str(mod_a), warm_dir, tmp, cold=False)
    rc4, o4, e4, t4 = run_check(root, godel, stage1, str(mod_b), warm_dir, tmp, cold=False)
    rc4c, o4c, e4c, t4c = run_check(root, godel, stage1, str(mod_b), warm_dir, tmp, cold=True)
    if rc3 != 0 or (rc4, o4, e4) != (rc4c, o4c, e4c):
        print("FAIL: multi-module early cutoff mismatch", file=sys.stderr)
        return 1
    # Signature edit to mod_a -> mod_b MUST report identical error
    mod_a.write_text("module mod_a\ndef helper (x : u64) : Bool := x = 0\n")
    rc5, o5, e5, _ = run_check(root, godel, stage1, str(mod_b), warm_dir, tmp, cold=False)
    rc5c, o5c, e5c, _ = run_check(root, godel, stage1, str(mod_b), warm_dir, tmp, cold=True)
    if rc5 != 1 or (rc5, o5, e5) != (rc5c, o5c, e5c):
        print("FAIL: multi-module signature invalidation mismatch", file=sys.stderr)
        return 1
    print(f"[suite 2] PASS multi-module Salsa early cutoff (inc={t4:.0f}ms cold={t4c:.0f}ms) & signature invalidation")
    return 0


def run_pcore_direct_parity(root: Path, stage1: Path, tmp: Path) -> int:
    targets = [
        "tests/run/lang_simp/refinements.gdl",
        "tests/run/ex_msort.gdl",
        "demos/httpd/httpd.gdl",
    ]
    for rel in targets:
        p = subprocess.run([str(stage1), "emit-pcore", rel], cwd=root, capture_output=True, text=True)
        if p.returncode != 0 or "wf_violations=0" not in p.stdout:
            print(f"FAIL: emit-pcore {rel}: rc={p.returncode} out={p.stdout!r} err={p.stderr!r}", file=sys.stderr)
            return 1
        lin_t = subprocess.run([str(stage1), "emit-lin", rel], cwd=root, capture_output=True)
        lin_p = subprocess.run([str(stage1), "emit-lin", "--pcore-direct", rel], cwd=root, capture_output=True)
        if lin_t.returncode != 0 or lin_p.returncode != 0 or lin_t.stdout != lin_p.stdout:
            print(f"FAIL: --pcore-direct Lin mismatch on {rel}", file=sys.stderr)
            return 1
        print(f"[suite 3] PASS --pcore-direct {rel}: {p.stdout.strip()} ({len(lin_p.stdout)}B byte-equal)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260417)
    ap.add_argument("--godel", type=str, default=None)
    ap.add_argument("--stage1", type=str, default=None)
    ap.add_argument("--max-median-ms", type=float, default=250.0)
    args = ap.parse_args()

    root = find_repo_root()
    godel = Path(args.godel) if args.godel else root / "compiler" / "target" / "release" / "godel"
    stage1 = Path(args.stage1) if args.stage1 else find_stage1(root, godel)

    with tempfile.TemporaryDirectory(prefix="godel_inc_parity_") as td:
        tmp = Path(td)
        warm_dir = tmp / "warm"
        warm_dir.mkdir()
        os.symlink(stage1, warm_dir / "godelc")

        if run_65_parity(root, godel, stage1, warm_dir, tmp, args.seed, args.max_median_ms) != 0:
            return 1
        if run_multimod_salsa(root, godel, stage1, warm_dir, tmp) != 0:
            return 1
        if run_pcore_direct_parity(root, stage1, tmp) != 0:
            return 1
    print("ALL INC-FRONT PARITY SUITES PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
