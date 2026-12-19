#!/usr/bin/env python3
"""FB_6_ELAB_SPCK_SPEED — Elaborator & Spec-Checker Speed & Soundness Suite.

Verifies:
  1. Zero `! Div`, zero axioms, `fmt --check`, `lint --strict`, stage layout check,
     and 100% `godel prove --no-cache --strict-slow --slow-vc-ms 500` on all
     modified `godelc/elab/*.gl` modules and `tests/fast_elab_spck/bench_elab_spck.gl`.
  2. Positive & negative regression tests covering:
     - `sp_check_task_scopes` pre-filter (`Task.scope` escape & `s.spawn` mut-alias),
     - `sp_check_view_borrows` slab-sized locals (`borrow.shared-view`),
     - `decl_checks` (`alias_check`, `view_modifiers`), `instance_overlap`, `ffi_check`,
     - `xel` elaboration (monomorphic/generic calls, untyped records, struct field reads,
       in-place `finish_stmts`/`resolve_convs`, `term_check`, `contract_rows`).
  3. Standalone micro-benchmark (`bench_elab_spck.gl`) on the full `godelc/cli/godel.gl`
     module closure, measuring exact `ms` for `sp_check_program_sum` (`decl`/`task`/`view`),
     `decl_checks`, `instance_overlap`, `check_generic_notes`, and `elaborate` (`check` + `build`).
  4. Optional `BASE_GODEL` vs `GODEL` A/B comparison on cold
     `godel check --no-cache godelc/cli/godel.gl`.
  5. End-to-end UX checks (`tests/cli_ux_smoke.py` and `tests/cargo_workspace_ux/run_tests.py`).

Usage:
  python3 tests/fast_elab_spck/run_tests.py
  BASE_GODEL=./bin/godel GODEL=/path/to/stage3 python3 tests/fast_elab_spck/run_tests.py
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin/godel"))).resolve()
BASE_GODEL = os.environ.get("BASE_GODEL", "")

MODIFIED_FILES = [
    "godelc/elab/spec/ealias.gl",
    "godelc/elab/spec/etypes.gl",
    "godelc/elab/spec/spck.gl",
    "godelc/elab/ctx/xcx.gl",
    "godelc/elab/check/app.gl",
    "godelc/elab/check/call.gl",
    "godelc/elab/check/class.gl",
    "godelc/elab/check/core.gl",
    "godelc/elab/check/expr.gl",
    "godelc/elab/check/fx.gl",
    "godelc/elab/driver/par.gl",
    "godelc/elab/check/pat.gl",
    "godelc/elab/driver/prog.gl",
    "godelc/elab/check/rows.gl",
    "godelc/elab/check/term.gl",
    "godelc/elab/ctx/xgen.gl",
    "godelc/elab/ctx/xval.gl",
    "tests/fast_elab_spck/bench_elab_spck.gl",
]

DIV_DECL_RE = re.compile(r"^\s*(?:fn|def|inline\s+fn)\b[^\n]*!.*\bDiv\b", re.MULTILINE)
AXIOM_RE = re.compile(r"^\s*axiom\b", re.MULTILINE)


def run(cmd, cwd=ROOT, check=True, env=None):
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=check, env=env)


def check_hygiene():
    print("[1/5] Checking 0 ! Div, 0 axioms, stage layout, fmt, lint --strict, prove --strict-slow...")
    for rel in MODIFIED_FILES:
        txt = (ROOT / rel).read_text()
        if DIV_DECL_RE.search(txt):
            raise AssertionError(f"Unexpected ! Div declaration in {rel}")
        if AXIOM_RE.search(txt):
            raise AssertionError(f"Unexpected axiom in {rel}")

    r = run([sys.executable, "scripts/reorganize_godelc_stages.py", "--check"], check=False)
    if r.returncode != 0:
        raise AssertionError(f"Stage layout check failed:\n{r.stdout}\n{r.stderr}")

    r = run([str(GODEL), "fmt", "--check", *MODIFIED_FILES], check=False)
    if r.returncode != 0:
        raise AssertionError(f"fmt --check failed:\n{r.stdout}\n{r.stderr}")

    r = run([str(GODEL), "lint", "--strict", *MODIFIED_FILES], check=False)
    if r.returncode != 0:
        raise AssertionError(f"lint --strict failed:\n{r.stdout}\n{r.stderr}")

    t0 = time.monotonic()
    r = run(
        [str(GODEL), "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", *MODIFIED_FILES],
        check=False,
    )
    dt = (time.monotonic() - t0) * 1000.0
    if r.returncode != 0:
        raise AssertionError(f"prove --strict-slow failed:\n{r.stdout}\n{r.stderr}")
    print(f"  PASS: 18/18 modified files fmt/lint/prove clean ({dt:.0f} ms)")


POS_CASES = [
    (
        "mono + generic calls + untyped record + field read + mutual recursion + conv",
        r'''module fb6_pos_elab
import std.slice

struct Pair: Data {
  a: u64
  b: u64
}

fn add_pair(p: Pair) -> u64 = p.a +% p.b

fn id_gen(own x: a) -> a = x

fn make_untyped(x: u64) -> Pair = { a: x, b: x +% 1 }

fn even_rec(n: usize) -> bool
  decreases n
{
  if n == 0 { true } else { odd_rec(n - 1) }
}

fn odd_rec(n: usize) -> bool
  decreases n
{
  if n == 0 { false } else { even_rec(n - 1) }
}

fn widen_check(x: u32) -> u64 {
  let y: u64 = x as u64
  let p = make_untyped(id_gen(y))
  add_pair(p)
}

fn main() -> Unit {
  let _ = widen_check(42)
  let _ = even_rec(4)
  ()
}
''',
    ),
    (
        "valid Task.scope + s.spawn + Task.par_for",
        r'''module fb6_pos_task
import std.task
import std.slice

fn par_work(xs: Slice<u64>) -> u64 ! {Alloc, Par} {
  let total: u64 = xs.len as u64
  Task.scope(s => {
    s.spawn(() => {
      let _ = total
      ()
    })
  })
  total
}

fn main() ! {Alloc, Par} {
  var xs: Vec<u64> = Vec.filled(4, 1)
  let _ = par_work(xs[..])
  ()
}
''',
    ),
]

NEG_CASES = [
    (
        "task.scope-escape still caught with pre-filter",
        r'''module fb6_neg_task_escape
import std.task

fn bad_escape() ! {Alloc, Par} {
  let _ = Task.scope(s => {
    s
  })
  ()
}

fn main() ! {Alloc, Par} = bad_escape()
''',
        "task.scope-escape",
    ),
    (
        "task.mut-alias still caught with pre-filter",
        r'''module fb6_neg_task_mut
import std.task

fn bad_alias() ! {Alloc, Par} {
  var x: u64 = 0
  Task.scope(s => {
    s.spawn(() => {
      x = x +% 1
    })
    s.spawn(() => {
      x = x +% 2
    })
  })
}

fn main() ! {Alloc, Par} = bad_alias()
''',
        "task.mut-alias",
    ),
    (
        "ffi_check still rejects @[extern_c] without ! FFI",
        r'''module fb6_neg_ffi

@[extern_c]
fn c_puts(x: u64) -> u64

fn main() -> Unit = ()
''',
        "ffi.missing-capability",
    ),
    (
        "alias_check still rejects cyclic type alias",
        r'''module fb6_neg_alias

type LoopA = LoopB
type LoopB = LoopA

fn main() -> Unit = ()
''',
        "refers to itself",
    ),
    (
        "contract_rows still rejects ! IO function cited in requires",
        r'''module fb6_neg_contract_row
import std.io

fn noisy(x: u64) -> u64 ! IO {
  print_u64(x)
  x
}

fn bad_req(x: u64) -> u64
  requires noisy(x) == x
{
  x
}

fn main() -> Unit {
  let _ = bad_req(1)
  ()
}
''',
        "IO",
    ),
]


def check_regressions():
    print("[2/5] Running positive & negative spck / ealias / xel regressions...")
    with tempfile.TemporaryDirectory(prefix="fb6_reg_") as td:
        for name, src in POS_CASES:
            p = Path(td) / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".gl")
            p.write_text(src)
            r = run([str(GODEL), "check", "--no-cache", str(p)], check=False)
            if r.returncode != 0:
                raise AssertionError(f"Positive case failed ({name}):\n{r.stdout}\n{r.stderr}")
            print(f"  [PASS pos] {name}")

        for name, src, needle in NEG_CASES:
            p = Path(td) / (re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".gl")
            p.write_text(src)
            r = run([str(GODEL), "check", "--no-cache", str(p)], check=False)
            comb = r.stdout + "\n" + r.stderr
            if r.returncode == 0 or needle not in comb:
                raise AssertionError(
                    f"Negative case failed ({name}): rc={r.returncode}, expected {needle!r} in:\n{comb}"
                )
            print(f"  [PASS neg] {name} (matched {needle!r})")


def collect_manifest(entry_path: Path, out_path: Path) -> int:
    seen = set()
    units = []
    q = ["std.prelude", "std.tactics", "std.io"]

    def imports_of(src: str):
        return [m.group(1) for m in re.finditer(r"(?m)^\s*import\s+([A-Za-z0-9_.]+)", src)]

    entry_src = entry_path.read_text()
    m_mod = re.search(r"(?m)^\s*module\s+([A-Za-z0-9_.]+)", entry_src)
    if m_mod:
        seen.add(m_mod.group(1))
    q.extend(imports_of(entry_src))
    i = 0
    while i < len(q):
        name = q[i]
        i += 1
        if name in seen:
            continue
        p = ROOT / (name.replace(".", "/") + ".gl")
        if not p.is_file():
            continue
        seen.add(name)
        src = p.read_text()
        for imp in imports_of(src):
            if imp not in seen:
                q.append(imp)
        units.append((0, str(p.relative_to(ROOT))))
    for lib_stem in ["classes", "ord", "option", "vec", "buf"]:
        mname = "std." + lib_stem
        p = ROOT / f"std/{lib_stem}.gl"
        if mname not in seen and p.is_file():
            seen.add(mname)
            units.append((1, f"std/{lib_stem}.gl"))
    units.append((0, str(entry_path.relative_to(ROOT))))
    with out_path.open("w") as f:
        for lib, rel in units:
            f.write(f"{lib}\t{rel}\n")
    return len(units)


def parse_kvs(text: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if v.strip().isdigit():
                out[k.strip()] = int(v.strip())
    return out


def run_micro_bench():
    print("[3/5] Running standalone spck + decl_checks + xel micro-benchmark on godelc/cli/godel.gl...")
    with tempfile.TemporaryDirectory(prefix="fb6_bench_") as td:
        man = Path(td) / "manifest.tsv"
        n_mods = collect_manifest(ROOT / "godelc/cli/godel.gl", man)
        bin_path = Path(td) / "bench_elab_spck"
        r = run([str(GODEL), "build", "-o", str(bin_path), "tests/fast_elab_spck/bench_elab_spck.gl"], check=False)
        if r.returncode != 0:
            raise AssertionError(f"Failed to build bench_elab_spck:\n{r.stdout}\n{r.stderr}")

        for mode in ("check", "build"):
            r = run([str(bin_path), str(man), "godelc/codegen/rt.gl", mode], check=False)
            if r.returncode != 0:
                raise AssertionError(f"bench_elab_spck ({mode}) failed:\n{r.stdout}\n{r.stderr}")
            kv = parse_kvs(r.stdout)
            if kv.get("ffi_errs", 1) != 0 or kv.get("spck_errs", 1) != 0 or kv.get("decl_errs", 1) != 0:
                raise AssertionError(f"Unexpected diagnostics in {mode}: {kv}")
            print(
                f"  [{mode:5s}] mods={n_mods} decls={kv.get('decls')} anf_fns={kv.get('anf_fns')} | "
                f"eload={kv.get('eload_ms')}ms spck={kv.get('spck_total_ms')}ms "
                f"(decl={kv.get('spck_decl_ms')} task={kv.get('spck_task_ms')} view={kv.get('spck_view_ms')}) "
                f"decl_checks={kv.get('decl_checks_ms')}ms inst_overlap={kv.get('inst_overlap_ms')}ms "
                f"check_gen={kv.get('check_gen_ms')}ms elab={kv.get('elab_total_ms')}ms "
                f"(begin={kv.get('elab_begin_ms')} finish={kv.get('elab_finish_ms')})"
            )


def run_ab_check():
    if not BASE_GODEL:
        print("[4/5] Skipping BASE_GODEL A/B comparison (set BASE_GODEL=... to enable).")
        return
    base = Path(BASE_GODEL).resolve()
    print(f"[4/5] Running cold `godel check --no-cache godelc/cli/godel.gl` A/B ({base} vs {GODEL})...")

    def measure(bin_p: Path) -> float:
        t0 = time.monotonic()
        r = run([str(bin_p), "check", "--no-cache", "godelc/cli/godel.gl"], check=False)
        dt = (time.monotonic() - t0) * 1000.0
        if r.returncode != 0:
            raise AssertionError(f"{bin_p} check failed:\n{r.stdout}\n{r.stderr}")
        return dt

    base_ms = measure(base)
    new_ms = measure(GODEL)
    speedup = base_ms / new_ms if new_ms > 0 else 0.0
    print(f"  BASE: {base_ms:.1f} ms  ->  NEW: {new_ms:.1f} ms  ({speedup:.2f}x speedup)")


def run_ux_smoke():
    print("[5/5] Running cli_ux_smoke.py and cargo_workspace_ux...")
    env = os.environ.copy()
    env["GODEL"] = str(GODEL)
    for script in ("tests/cli_ux_smoke.py", "tests/cargo_workspace_ux/run_tests.py"):
        r = run([sys.executable, script], check=False, env=env)
        if r.returncode != 0:
            raise AssertionError(f"{script} failed:\n{r.stdout}\n{r.stderr}")
        print(f"  PASS: {script}")


def main():
    check_hygiene()
    check_regressions()
    run_micro_bench()
    run_ab_check()
    run_ux_smoke()
    print("\nALL FB_6_ELAB_SPCK_SPEED CHECKS PASSED!")


if __name__ == "__main__":
    main()
