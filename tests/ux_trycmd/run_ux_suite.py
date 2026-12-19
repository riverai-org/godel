#!/usr/bin/env python3
"""Godel Cargo `trycmd` + `rustc` `tests/ui` Black-Box UX, PTY, & Negative-Soundness Suite.

Usage:
  python3 tests/ux_trycmd/run_ux_suite.py --gate [--godel ./bin/godel]
  python3 tests/ux_trycmd/run_ux_suite.py --full-dx [--godel ./bin/godel]
  python3 tests/ux_trycmd/run_ux_suite.py --bless [--godel ./bin/godel]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from harness import (  # noqa: E402
    CaseResult,
    DX_DESCRIPTIONS,
    DX_ORDER,
    SuiteConfig,
    clean_env,
    run_case,
    run_pipe,
    run_tasks_parallel,
    strip_ansi,
)
import test_cleanroom_path  # noqa: E402
import test_lexopt_flags  # noqa: E402
import test_prove_must_fail  # noqa: E402
import test_pty_streams  # noqa: E402
import test_ui_diagnostics  # noqa: E402

SUITES = (
    test_cleanroom_path,
    test_pty_streams,
    test_lexopt_flags,
    test_prove_must_fail,
    test_ui_diagnostics,
)

UNIFY_SUITE = "cli_godel_unify"


def _uassert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def collect_cli_unify_tasks(cfg: SuiteConfig):
    import tempfile

    def t_check_pkg_manifest_and_multi_target_status() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-unify-chk-") as td:
            env = clean_env({"GODEL_TARGET_DIR": str(Path(td) / "target")})
            cdir = str(Path(td) / "cache")
            for argv in (
                ["check", "--cache-dir", cdir, "gbuild"],
                ["check", "--cache-dir", cdir, "-p", "gbuild"],
                ["check", "--cache-dir", cdir, "--package=gbuild"],
                ["check", "--cache-dir", cdir, "gbuild/build.gl"],
            ):
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + argv, cwd=cfg.repo_root, env=env, timeout=60.0)
                plain = strip_ansi(out.decode("utf-8", "replace"))
                _uassert(rc == 0, f"{argv} failed: rc={rc} out={plain!r} err={err!r}")
                _uassert("[ok] gbuild (gbuild-cluster)" in plain, f"missing disambiguated gbuild-cluster line in {argv}: {plain!r}")
                _uassert("[ok] gbuild (gbuild)" in plain, f"missing disambiguated gbuild line in {argv}: {plain!r}")

            rc_dep, out_dep, err_dep, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--cache-dir", cdir, "-p", "deploy"],
                cwd=cfg.repo_root,
                env=env,
            )
            _uassert(rc_dep == 0, f"check -p deploy failed: rc={rc_dep} out={out_dep!r} err={err_dep!r}")
            return "check gbuild/-p gbuild/gbuild/build.gl/-p deploy + multi-target status ok"

    def t_build_and_run_bin_bare_and_bzl_label() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-unify-bin-") as td:
            td_p = Path(td)
            env = clean_env({"GODEL_TARGET_DIR": str(td_p / "target"), "GBUILD": "", "GMK": ""})
            cdir = str(td_p / "cache")
            for idx, argv in enumerate((
                ["build", "--cache-dir", cdir, "--out-dir", str(td_p / f"o{idx}"), "gbuild-cluster"]
                for idx in range(1)
            )):
                pass
            build_variants = [
                (["build", "--cache-dir", cdir, "--out-dir", str(td_p / "b1"), "gbuild-cluster"], td_p / "b1" / "gbuild-cluster"),
                (["build", "--cache-dir", cdir, "--out-dir", str(td_p / "b2"), "--bin", "gbuild-cluster"], td_p / "b2" / "gbuild-cluster"),
                (["build", "--cache-dir", cdir, "--out-dir", str(td_p / "b3"), "-p", "gbuild", "--bin=gbuild-cluster"], td_p / "b3" / "gbuild-cluster"),
                (["build", "--cache-dir", cdir, "--out-dir", str(td_p / "b4"), "gbuild:gbuild-cluster"], td_p / "b4" / "gbuild-cluster"),
            ]
            for argv, out_bin in build_variants:
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + argv, cwd=cfg.repo_root, env=env, timeout=90.0)
                _uassert(rc == 0 and out_bin.is_file(), f"{argv} failed: rc={rc} out={out!r} err={err!r}")

            for rargv in (
                ["run", "--cache-dir", cdir, "gbuild-cluster", "--", "--help"],
                ["run", "--cache-dir", cdir, "--bin", "gbuild-cluster", "--", "--help"],
                ["run", "--cache-dir", cdir, "-p", "gbuild", "--bin", "gbuild-cluster", "--", "--help"],
            ):
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + rargv, cwd=cfg.repo_root, env=env, timeout=90.0)
                _uassert(rc == 0 and b"gbuild-cluster" in out and err == b"", f"{rargv} failed: rc={rc} out={out!r} err={err!r}")
            return "build/run bare/flag/bzl-label gbuild-cluster ok"

    def t_run_multi_bin_disambig_and_modern_no_main_err() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-unify-run-") as td:
            td_p = Path(td)
            env = clean_env({"GODEL_TARGET_DIR": str(td_p / "target")})
            rc, _, err, _ = run_pipe([str(cfg.godel_bin), "run", "-p", "gbuild"], cwd=cfg.repo_root, env=env)
            perr = strip_ansi(err.decode("utf-8", "replace"))
            _uassert(rc == 2, f"run -p gbuild expected rc=2, got {rc}: {perr!r}")
            _uassert("pass '--bin <NAME>'" in perr and "gbuild-cluster" in perr and "gbuild" in perr, f"bad disambig err: {perr!r}")

            lib_only = td_p / "lib_only.gl"
            lib_only.write_text("module lib_only\nfn helper(x: u32) -> u32 = x +% 1\n", encoding="utf-8")
            rc_nm, _, err_nm, _ = run_pipe(
                [str(cfg.godel_bin), "build", "--no-cache", str(lib_only), "-o", str(td_p / "lib_bin")],
                cwd=cfg.repo_root,
                env=env,
            )
            pnm = strip_ansi(err_nm.decode("utf-8", "replace"))
            _uassert(rc_nm != 0 and "module has no `fn main()` entry point" in pnm, f"expected modern fn main() error, got {pnm!r}")
            return "multi-bin run error + modern fn main() error ok"

    def t_prove_pkg_dir_and_ws_excludes_manifest() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-unify-prove-") as td:
            td_p = Path(td)
            env = clean_env({"GODEL_TARGET_DIR": str(td_p / "target")})
            cdir = str(td_p / "pcache")
            for pargv in (["prove", "--cache-dir", cdir, "pkg/svc"], ["prove", "--cache-dir", cdir, "-p", "svc"]):
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + pargv, cwd=cfg.repo_root, env=env, timeout=120.0)
                pout = strip_ansi(out.decode("utf-8", "replace"))
                _uassert(rc == 0, f"{pargv} failed: rc={rc} out={pout!r} err={err!r}")
                _uassert("pkg/svc/build.gl" not in pout and "pkg/svc/cache.gl" in pout and "pkg/svc/rate_limit.gl" in pout and " files, " in pout, f"bad prove output: {pout!r}")

            ws = td_p / "ws"
            (ws / "a").mkdir(parents=True)
            (ws / "b").mkdir(parents=True)
            (ws / "build.gl").write_text("import std.build.*\nworkspace_name(\"w\")\nmembers([\"a\", \"b\"])\n", encoding="utf-8")
            (ws / "a" / "build.gl").write_text("import std.build.*\nbin(\"app_a\", { main: \"main.gl\", srcs: [\"main.gl\"] })\n", encoding="utf-8")
            (ws / "b" / "build.gl").write_text("import std.build.*\nbin(\"app_b\", { main: \"main.gl\", srcs: [\"main.gl\"] })\n", encoding="utf-8")
            (ws / "a" / "main.gl").write_text("fn inc(x: u32) -> u32 requires x < 10 ensures result == x + 1 { x + 1 }\nfn main() {}\n", encoding="utf-8")
            (ws / "b" / "main.gl").write_text("fn dec(x: u32) -> u32 requires x > 0 ensures result == x - 1 { x - 1 }\nfn main() {}\n", encoding="utf-8")
            rc_w, out_w, err_w, _ = run_pipe([str(cfg.godel_bin), "prove", "--no-cache", "--root", str(cfg.repo_root)], cwd=ws, env=env)
            pw = strip_ansi(out_w.decode("utf-8", "replace"))
            _uassert(rc_w == 0 and "2 files," in pw and "build.gl" not in pw, f"bare ws prove failed: rc={rc_w} out={pw!r} err={err_w!r}")
            return "prove pkg/svc/-p svc/bare multi-pkg ws excludes build.gl ok"

    def t_doc_audit_and_help_flags() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-unify-da-") as td:
            td_p = Path(td)
            env = clean_env({"GODEL_TARGET_DIR": str(td_p / "target")})
            rc_d, out_d, err_d, _ = run_pipe([str(cfg.godel_bin), "doc", "-p", "svc"], cwd=cfg.repo_root, env=env, timeout=60.0)
            pd = strip_ansi(out_d.decode("utf-8", "replace"))
            _uassert(rc_d == 0 and "pkg/svc/cache.gl" in pd and "pkg/svc/build.gl" not in pd, f"doc -p svc failed: rc={rc_d} out={pd[:200]!r} err={err_d!r}")

            rc_a, out_a, err_a, _ = run_pipe([str(cfg.godel_bin), "audit", "-p", "svc"], cwd=cfg.repo_root, env=env, timeout=120.0)
            pa = strip_ansi(out_a.decode("utf-8", "replace"))
            _uassert(rc_a == 0 and "svc" in pa, f"audit -p svc failed: rc={rc_a} out={pa[:200]!r} err={err_a!r}")

            for sub, req_flags in (
                ("build", ("--package", "--workspace", "--bin")),
                ("check", ("--package", "--workspace", "--bin")),
                ("run", ("--package", "--workspace", "--bin")),
                ("test", ("--package", "--workspace", "--bin")),
                ("bench", ("--package", "--workspace", "--bin")),
                ("doc", ("--package", "--workspace")),
                ("audit", ("--package", "--workspace")),
            ):
                rc_h, out_h, _, _ = run_pipe([str(cfg.godel_bin), sub, "--help"], cwd=cfg.repo_root, env=env)
                ph = strip_ansi(out_h.decode("utf-8", "replace"))
                _uassert(rc_h == 0 and all(f in ph for f in req_flags), f"{sub} --help missing flags {req_flags}: {ph!r}")
            return "doc -p svc, audit -p svc, & subcommand --help flags ok"

    def t_review_edge_cases() -> str:
        import shutil
        with tempfile.TemporaryDirectory(prefix="godel-unify-rev-") as td:
            td_p = Path(td)
            env = clean_env({"GODEL_TARGET_DIR": str(td_p / "target")})
            # 1 & 2: single-root --workspace transitive prove + mixed dir/file prove in both orders
            (td_p / "good").mkdir()
            (td_p / "good" / "good.gl").write_text("module good.good\nfn ok(x: u32) -> u32 ensures result == x { x }\n", encoding="utf-8")
            (td_p / "dep.gl").write_text("module dep\nfn bad() -> u32 ensures result == 1 { 0 }\n", encoding="utf-8")
            (td_p / "root.gl").write_text("import dep.*\nfn top() -> u32 { bad() }\n", encoding="utf-8")
            for pargv in (
                ["prove", "--no-cache", "--root", str(cfg.repo_root), "--path", str(td_p), "--workspace", str(td_p / "root.gl")],
                ["prove", "--no-cache", "--root", str(cfg.repo_root), str(td_p / "good"), str(td_p / "dep.gl")],
                ["prove", "--no-cache", "--root", str(cfg.repo_root), str(td_p / "dep.gl"), str(td_p / "good")],
            ):
                rc_p, out_p, err_p, _ = run_pipe([str(cfg.godel_bin)] + pargv, cwd=td_p, env=env)
                _uassert(rc_p != 0, f"expected failure for {pargv}, got rc=0 out={out_p!r} err={err_p!r}")

            # 3, 4, & 5: --manifest-path selection + fmt/lint --manifest-path + strict ':target' current-pkg scope
            ws = td_p / "ws"
            (ws / "a").mkdir(parents=True)
            (ws / "b").mkdir(parents=True)
            (ws / "build.gl").write_text('import std.build.*\n\nworkspace_name("w")\n\nmembers(["a", "b"])\n', encoding="utf-8")
            (ws / "a" / "build.gl").write_text('import std.build.*\n\nbin("app_a", { main: "main.gl", srcs: ["main.gl"] })\n', encoding="utf-8")
            (ws / "b" / "build.gl").write_text('import std.build.*\n\nbin("app_b", { main: "main.gl", srcs: ["main.gl"] })\n', encoding="utf-8")
            (ws / "a" / "main.gl").write_text("fn main() {}\n", encoding="utf-8")
            (ws / "b" / "main.gl").write_text("fn  f(x:u32)->u32 {\n  x & 1 + 2\n}\nfn main() {}\n", encoding="utf-8")

            rc_mp1, out_mp1, err_mp1, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--no-cache", "--root", str(cfg.repo_root), "--manifest-path", str(ws / "a" / "build.gl"), "-p", "b"],
                cwd=td_p, env=env,
            )
            pmp1 = strip_ansi(out_mp1.decode("utf-8", "replace"))
            _uassert(rc_mp1 == 0 and "[ok] b " in pmp1 and "[ok] a " not in pmp1, f"manifest-path -p b bad: {pmp1!r} {err_mp1!r}")

            rc_mp2, out_mp2, err_mp2, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--no-cache", "--root", str(cfg.repo_root), "--manifest-path", str(ws / "a" / "build.gl"), "--workspace"],
                cwd=td_p, env=env,
            )
            pmp2 = strip_ansi(out_mp2.decode("utf-8", "replace"))
            _uassert(rc_mp2 == 0 and "[ok] a " in pmp2 and "[ok] b " in pmp2, f"manifest-path --workspace bad: {pmp2!r} {err_mp2!r}")

            rc_l, _, err_l, _ = run_pipe(
                [str(cfg.godel_bin), "lint", "--strict", "--manifest-path", str(ws / "build.gl"), "-p", "a"],
                cwd=td_p, env=env,
            )
            _uassert(rc_l == 0, f"lint --manifest-path -p a failed: {err_l!r}")
            rc_f, _, err_f, _ = run_pipe(
                [str(cfg.godel_bin), "fmt", "--check", "--manifest-path", str(ws / "build.gl"), "-p", "a"],
                cwd=td_p, env=env,
            )
            _uassert(rc_f == 0, f"fmt --manifest-path -p a failed: {err_f!r}")

            rc_cur, _, err_cur, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--no-cache", "--root", str(cfg.repo_root), ":app_b"],
                cwd=ws / "a", env=env,
            )
            _uassert(rc_cur == 2, f"expected rc=2 for :app_b in pkg a, got {rc_cur}: {err_cur!r}")

            # 6: audit -p deploy must not silently fall back to "."; audit --manifest-path with explicit file stays scoped
            rc_ad, _, err_ad, _ = run_pipe([str(cfg.godel_bin), "audit", "--no-cache", "-p", "deploy"], cwd=cfg.repo_root, env=env)
            _uassert(rc_ad == 2 and b"no auditable" in err_ad, f"audit -p deploy bad: rc={rc_ad} err={err_ad!r}")
            rc_af, out_af, err_af, _ = run_pipe(
                [str(cfg.godel_bin), "audit", "--no-cache", "--json", "--manifest-path", str(ws / "a" / "build.gl"), str(td_p / "good" / "good.gl")],
                cwd=cfg.repo_root, env=env,
            )
            _uassert(rc_af == 0 and b'"files":1' in out_af, f"audit --manifest-path explicit file bad: rc={rc_af} out={out_af!r} err={err_af!r}")

            # 7: standalone doc --html without compiler sysroot/rt.gl + multi-group --export-cic aggregation
            (td_p / "two.gl").write_text("module two\nfn id2(x: u32) -> u32 ensures result == x { x }\n", encoding="utf-8")
            cic_two = td_p / "two_only.cic"
            cic_both = td_p / "both.cic"
            rc_c1, _, err_c1, _ = run_pipe(
                [str(cfg.godel_bin), "prove", "--no-cache", "--root", str(cfg.repo_root), "--export-cic", str(cic_two), str(td_p / "two.gl")],
                cwd=td_p, env=env,
            )
            rc_c2, _, err_c2, _ = run_pipe(
                [str(cfg.godel_bin), "prove", "--no-cache", "--root", str(cfg.repo_root), "--export-cic", str(cic_both), str(td_p / "good"), str(td_p / "two.gl")],
                cwd=td_p, env=env,
            )
            _uassert(rc_c1 == 0 and rc_c2 == 0 and cic_both.stat().st_size > cic_two.stat().st_size, f"--export-cic overwrote group: {err_c1!r} {err_c2!r}")
            iso = td_p / "iso"
            iso.mkdir()
            iso_bin = iso / "godel"
            shutil.copy2(cfg.godel_bin, iso_bin)
            iso_html = iso / "out.html"
            rc_dh, _, err_dh, _ = run_pipe(
                [str(iso_bin), "doc", "--html", "--out", str(iso_html), str(td_p / "good" / "good.gl")],
                cwd=iso, env=clean_env({"HOME": str(iso)}),
            )
            _uassert(rc_dh == 0 and iso_html.is_file(), f"standalone doc --html failed: rc={rc_dh} err={err_dh!r}")
            return "all 7 review edge cases verified"

    specs = [
        ("check_pkg_manifest_and_multi_target_status", "DX_1", True, t_check_pkg_manifest_and_multi_target_status),
        ("build_and_run_bin_bare_and_bzl_label", "DX_1", True, t_build_and_run_bin_bare_and_bzl_label),
        ("run_multi_bin_disambig_and_modern_no_main_err", "DX_3", True, t_run_multi_bin_disambig_and_modern_no_main_err),
        ("prove_pkg_dir_and_ws_excludes_manifest", "DX_4", True, t_prove_pkg_dir_and_ws_excludes_manifest),
        ("doc_audit_and_help_flags", "DX_3", True, t_doc_audit_and_help_flags),
        ("review_edge_cases", "DX_3", True, t_review_edge_cases),
    ]
    return [
        (lambda n=name, d=dx, g=gate, f=fn: run_case(UNIFY_SUITE, n, d, g, f, cfg))
        for name, dx, gate, fn in specs
    ]


def parse_args(argv: List[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Godel black-box UX, PTY, negative-soundness, UI snapshot, & living-docs suite.",
    )
    ap.add_argument(
        "--godel",
        default=str(REPO_ROOT / "bin" / "godel"),
        help="Path to the godel binary under test (default: ./bin/godel)",
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--gate",
        action="store_true",
        help="Run the CI regression gate (default; 100%% must pass on current binary)",
    )
    mode.add_argument(
        "--full-dx",
        action="store_true",
        help="Run all gate + forward DX_1..6 acceptance checks and print DX_1..6 breakdown",
    )
    ap.add_argument(
        "--bless",
        action="store_true",
        help="Update golden .stderr snapshots under cases/ui_diagnostics/",
    )
    ap.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=min(12, max(4, os.cpu_count() or 4)),
        help="Parallel worker count (default: min(12, cpu_count))",
    )
    ap.add_argument(
        "--filter",
        default=None,
        help="Only run tests whose `suite::name` or DX track contains this substring",
    )
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print every passing test case line",
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report to stdout",
    )
    return ap.parse_args(argv)


def build_dx_summary(results: List[CaseResult]) -> Dict[str, Dict[str, int]]:
    summary: Dict[str, Dict[str, int]] = {}
    for dx in DX_ORDER:
        dx_res = [r for r in results if r.dx == dx]
        summary[dx] = {
            "total": len(dx_res),
            "passed": sum(1 for r in dx_res if not r.skipped and r.ok),
            "failed_gate": sum(1 for r in dx_res if not r.skipped and not r.ok and r.gate),
            "pending_dx": sum(1 for r in dx_res if not r.skipped and not r.ok and not r.gate),
            "deferred": sum(1 for r in dx_res if r.skipped and not r.gate),
        }
    return summary


def main(argv: List[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    godel_path = Path(args.godel)
    if not godel_path.is_absolute():
        godel_path = (Path.cwd() / godel_path).resolve()
    if not godel_path.is_file():
        print(f"error: godel binary not found at {godel_path}", file=sys.stderr)
        return 2

    mode = "full-dx" if args.full_dx else "gate"
    cfg = SuiteConfig(
        repo_root=REPO_ROOT,
        godel_bin=godel_path,
        mode=mode,
        bless=args.bless,
        jobs=max(1, args.jobs),
        filter_expr=args.filter,
        verbose=args.verbose,
    )

    t0 = time.monotonic()
    tasks = []
    for mod in SUITES:
        tasks.extend(mod.collect_tasks(cfg))
    tasks.extend(collect_cli_unify_tasks(cfg))

    results = run_tasks_parallel(tasks, cfg.jobs)
    wall_s = time.monotonic() - t0

    ran = [r for r in results if not r.skipped]
    passed = [r for r in ran if r.ok]
    failed_gate = [r for r in ran if not r.ok and r.gate]
    pending_dx = [r for r in ran if not r.ok and not r.gate]
    deferred = [r for r in results if r.skipped and not r.gate]
    blessed = [r for r in ran if r.blessed]
    dx_summary = build_dx_summary(results)

    if args.json:
        payload = {
            "mode": mode,
            "godel": str(godel_path),
            "wall_secs": round(wall_s, 3),
            "ok": len(failed_gate) == 0 and (mode == "gate" or len(pending_dx) == 0),
            "counts": {
                "ran": len(ran),
                "passed": len(passed),
                "failed_gate": len(failed_gate),
                "pending_dx": len(pending_dx),
                "deferred_in_gate": len(deferred),
                "blessed": len(blessed),
            },
            "dx_breakdown": dx_summary,
            "cases": [
                {
                    "suite": r.suite,
                    "name": r.name,
                    "dx": r.dx,
                    "gate": r.gate,
                    "status": (
                        "SKIP"
                        if r.skipped
                        else ("PASS" if r.ok else ("FAIL" if r.gate else "PENDING"))
                    ),
                    "duration_ms": round(r.duration_ms, 1),
                    "detail": r.detail,
                }
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== Godel UX Trycmd + UI Suite ({mode}) | bin={godel_path} | jobs={cfg.jobs} ===")
        by_suite: Dict[str, List[CaseResult]] = {}
        for r in results:
            by_suite.setdefault(r.suite, []).append(r)

        for suite_name, s_res in by_suite.items():
            s_ran = [r for r in s_res if not r.skipped]
            s_pass = sum(1 for r in s_ran if r.ok)
            s_fail = sum(1 for r in s_ran if not r.ok and r.gate)
            s_pend = sum(1 for r in s_ran if not r.ok and not r.gate)
            s_def = sum(1 for r in s_res if r.skipped and not r.gate)
            extra = []
            if s_fail:
                extra.append(f"{s_fail} FAIL")
            if s_pend:
                extra.append(f"{s_pend} pending-DX")
            if s_def:
                extra.append(f"{s_def} deferred(--full-dx)")
            suffix = f"  [{', '.join(extra)}]" if extra else ""
            print(f"  {suite_name:<18} {s_pass:2d}/{len(s_ran):2d} passed{suffix}")
            for r in s_ran:
                if args.verbose or not r.ok or r.blessed:
                    tag = "BLESS" if r.blessed else ("PASS" if r.ok else ("FAIL" if r.gate else "PEND"))
                    first_line = r.detail.splitlines()[0] if r.detail else ""
                    print(f"    [{tag:<5}] {r.name} ({r.dx}, {r.duration_ms:.0f}ms): {first_line}")
                    if not r.ok and "\n" in r.detail:
                        for ln in r.detail.splitlines()[1:25]:
                            print(f"            {ln}")

        print("\n--- DX_1..6 Scorecard ---")
        for dx in DX_ORDER:
            s = dx_summary[dx]
            if mode == "gate":
                print(
                    f"  {dx}: {s['passed']:2d} gate-pass, {s['failed_gate']:2d} gate-fail, "
                    f"{s['deferred']:2d} forward(--full-dx)  | {DX_DESCRIPTIONS[dx]}"
                )
            else:
                state = "READY" if (s["failed_gate"] == 0 and s["pending_dx"] == 0) else "PENDING"
                print(
                    f"  {dx} [{state:<7}]: {s['passed']:2d}/{s['total']:2d} pass, "
                    f"{s['pending_dx']:2d} pending, {s['failed_gate']:2d} gate-fail  | {DX_DESCRIPTIONS[dx]}"
                )

        print(
            f"\nSummary ({mode}): {len(passed)}/{len(ran)} passed, "
            f"{len(failed_gate)} gate-fail, {len(pending_dx)} pending-DX, "
            f"{len(deferred)} deferred | wall={wall_s:.2f}s"
        )
        if blessed:
            print(f"Blessed {len(blessed)} golden UI snapshot(s).")

    if failed_gate:
        return 1
    if mode == "full-dx" and pending_dx:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
