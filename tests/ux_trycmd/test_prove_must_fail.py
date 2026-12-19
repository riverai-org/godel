#!/usr/bin/env python3
"""Area 4: Negative Soundness `prove_must_fail/` Corpus.

Auto-discovers every `.gl` file in `cases/prove_must_fail/` and asserts that
`godel prove --no-cache` MUST reject it (`rc != 0`, never `[ok]` / vacuous pass).
Supports compiletest-style `//@` header directives:
  //@ dx: DX_4
  //@ gate: true|false
  //@ expect-stderr: <substring>
  //@ high-cex-dx: DX_4
  //@ high-cex-min: <integer>
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Callable, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import (  # noqa: E402
    CaseResult,
    SuiteConfig,
    clean_env,
    parse_directives,
    run_case,
    run_pipe,
    strip_ansi,
)

SUITE = "prove_must_fail"
CASES_DIR = Path(__file__).resolve().parent / "cases" / "prove_must_fail"
CEX_INT_RE = re.compile(r"=\s*(-?\d+)")


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def collect_tasks(cfg: SuiteConfig) -> List[Callable[[], CaseResult]]:
    tasks: List[Callable[[], CaseResult]] = []
    gl_files = sorted(CASES_DIR.glob("*.gl"))
    if not gl_files:
        raise RuntimeError(f"No .gl files found in {CASES_DIR}")

    for path in gl_files:
        directives = parse_directives(path)
        dx = directives.get("dx", ["DX_4"])[0]
        gate_str = directives.get("gate", ["true"])[0].lower()
        gate = gate_str not in ("false", "0", "no")
        expect_subs = directives.get("expect-stderr", [])
        reason = directives.get("reason", [""])[0]
        rel = path.relative_to(cfg.repo_root)

        def make_fail_check(p: Path, rpath: Path, subs: List[str], why: str) -> Callable[[], str]:
            def _run() -> str:
                env = clean_env()
                rc, out_b, err_b, ms = run_pipe(
                    [str(cfg.godel_bin), "prove", "--no-cache", "--color=never", str(rpath)],
                    cwd=cfg.repo_root,
                    env=env,
                )
                out = strip_ansi(out_b.decode("utf-8", "replace"))
                err = strip_ansi(err_b.decode("utf-8", "replace"))
                _assert(
                    rc != 0,
                    f"VACUOUS PROOF BUG: `{rpath}` passed `godel prove` with rc=0! "
                    f"({why}) stdout={out.strip()!r}",
                )
                _assert("[ok]" not in out, f"`{rpath}` printed `[ok]` despite rc={rc}: {out!r}")
                for sub in subs:
                    _assert(
                        sub in err,
                        f"`{rpath}` failed (rc={rc}) but stderr missed {sub!r}:\n{err.strip()[:300]}",
                    )
                has_cex = "= counterexample:" in err
                tag = "refuted+cex" if has_cex else "rejected(open)"
                return f"rc={rc} {tag} ({ms:.0f}ms)"

            return _run

        tasks.append(
            (lambda s=path.stem, d=dx, g=gate, fn=make_fail_check(path, rel, expect_subs, reason): run_case(SUITE, s, d, g, fn, cfg))
        )

        # Optional forward DX check for concrete high counterexamples (e.g., u32 x * 2)
        if "high-cex-min" in directives:
            cex_min = int(directives["high-cex-min"][0])
            cex_dx = directives.get("high-cex-dx", [dx])[0]

            def make_high_cex_check(rpath: Path, min_val: int) -> Callable[[], str]:
                def _run_cex() -> str:
                    env = clean_env()
                    rc, _, err_b, ms = run_pipe(
                        [str(cfg.godel_bin), "prove", "--no-cache", "--color=never", str(rpath)],
                        cwd=cfg.repo_root,
                        env=env,
                    )
                    err = strip_ansi(err_b.decode("utf-8", "replace"))
                    _assert(rc != 0, f"`{rpath}` must fail prove (got rc=0)")
                    cex_lines = [ln for ln in err.splitlines() if "= counterexample:" in ln]
                    _assert(
                        bool(cex_lines),
                        f"{cex_dx}: `{rpath}` needs a concrete `= counterexample:` with value >= {min_val}, "
                        f"got:\n{err.strip()[:300]}",
                    )
                    vals = [int(m.group(1)) for ln in cex_lines for m in CEX_INT_RE.finditer(ln)]
                    _assert(
                        any(v >= min_val for v in vals),
                        f"{cex_dx}: counterexample {cex_lines[0]!r} has no value >= {min_val}",
                    )
                    return f"{cex_lines[0].strip()} ({ms:.0f}ms)"

                return _run_cex

            tasks.append(
                (lambda s=f"{path.stem}_high_cex", d=cex_dx, fn=make_high_cex_check(rel, cex_min): run_case(SUITE, s, d, False, fn, cfg))
            )

    return tasks


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    godel = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "bin" / "godel"
    cfg = SuiteConfig(repo_root=root, godel_bin=godel.resolve(), mode="full-dx")
    ok = True
    for task in collect_tasks(cfg):
        r = task()
        tag = "PASS" if r.ok else ("PEND" if not r.gate else "FAIL")
        print(f"[{tag}] {r.suite}::{r.name} ({r.dx}, {r.duration_ms:.0f}ms) {r.detail}")
        if not r.ok and r.gate:
            ok = False
    sys.exit(0 if ok else 1)
