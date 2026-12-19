#!/usr/bin/env python3
"""Area 5: Golden UI Diagnostics (`cases/ui_diagnostics/*.gl` + `.stderr` snapshots).

`rustc` `tests/ui`-style golden snapshot harness with `--bless` support:
  - Auto-discovers every `.gl` file in `cases/ui_diagnostics/`
  - Runs `godel check --no-cache --color=never <case.gl>`
  - Asserts non-zero exit code and exact normalized `.stderr` match
  - `--bless` writes/updates `.stderr` snapshots deterministically
  - Optional `//@ full-dx-hint: <substr>` checks forward DX_4 diagnostic hints
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import (  # noqa: E402
    CaseResult,
    SuiteConfig,
    clean_env,
    normalize_snapshot,
    parse_directives,
    run_case,
    run_pipe,
    unified_diff,
)

SUITE = "ui_diagnostics"
CASES_DIR = Path(__file__).resolve().parent / "cases" / "ui_diagnostics"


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
        rel = path.relative_to(cfg.repo_root)
        snap_path = path.with_suffix(".stderr")

        def make_ui_check(p: Path, rpath: Path, sp: Path) -> Callable[[], str]:
            def _run() -> str:
                env = clean_env()
                rc, out_b, err_b, ms = run_pipe(
                    [str(cfg.godel_bin), "check", "--no-cache", "--color=never", str(rpath)],
                    cwd=cfg.repo_root,
                    env=env,
                )
                _assert(rc != 0, f"UI diagnostic case `{rpath}` unexpectedly succeeded (rc=0)!")
                _assert(out_b == b"", f"UI diagnostic case `{rpath}` emitted unexpected stdout: {out_b!r}")
                actual = normalize_snapshot(err_b.decode("utf-8", "replace"), cfg.repo_root)
                _assert(actual.strip() != "", f"UI diagnostic case `{rpath}` emitted empty stderr!")

                if cfg.bless:
                    sp.write_text(actual, encoding="utf-8")
                    return f"[blessed] {sp.name} ({ms:.0f}ms)"

                _assert(
                    sp.is_file(),
                    f"Missing golden snapshot `{sp.relative_to(cfg.repo_root)}` (run with --bless to create)",
                )
                expected = normalize_snapshot(sp.read_text(encoding="utf-8"), cfg.repo_root)
                if actual != expected:
                    diff = unified_diff(expected, actual, sp.name)
                    raise AssertionError(
                        f"UI stderr snapshot mismatch for `{rpath}` (run with --bless if intentional):\n{diff}"
                    )
                return f"snapshot matched ({ms:.0f}ms)"

            return _run

        tasks.append(
            (lambda s=path.stem, d=dx, g=gate, fn=make_ui_check(path, rel, snap_path): run_case(SUITE, s, d, g, fn, cfg))
        )

        for hint_idx, hint in enumerate(directives.get("full-dx-hint", [])):
            def make_hint_check(rpath: Path, want_hint: str) -> Callable[[], str]:
                def _run_hint() -> str:
                    env = clean_env()
                    rc, _, err_b, _ = run_pipe(
                        [str(cfg.godel_bin), "check", "--no-cache", "--color=never", str(rpath)],
                        cwd=cfg.repo_root,
                        env=env,
                    )
                    err = err_b.decode("utf-8", "replace")
                    _assert(rc != 0, f"`{rpath}` expected rc!=0")
                    has_help = ("= help:" in err or "help:" in err) and (want_hint in err)
                    _assert(
                        has_help,
                        f"DX_4: `{rpath}` should include an actionable Rust->Godel `= help:` hint mentioning "
                        f"{want_hint!r}, got:\n{err.strip()[:260]}",
                    )
                    return f"hint contains {want_hint!r}"

                return _run_hint

            suffix = f"_hint" if hint_idx == 0 else f"_hint_{hint_idx}"
            tasks.append(
                (lambda s=f"{path.stem}{suffix}", d=dx, fn=make_hint_check(rel, hint): run_case(SUITE, s, d, False, fn, cfg))
            )

    return tasks


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    bless = "--bless" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--bless"]
    godel = Path(args[0]) if args else root / "bin" / "godel"
    cfg = SuiteConfig(repo_root=root, godel_bin=godel.resolve(), mode="full-dx", bless=bless)
    ok = True
    for task in collect_tasks(cfg):
        r = task()
        tag = "PASS" if r.ok else ("PEND" if not r.gate else "FAIL")
        print(f"[{tag}] {r.suite}::{r.name} ({r.dx}, {r.duration_ms:.0f}ms) {r.detail}")
        if not r.ok and r.gate:
            ok = False
    sys.exit(0 if ok else 1)
