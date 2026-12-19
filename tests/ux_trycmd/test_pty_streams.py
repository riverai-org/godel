#!/usr/bin/env python3
"""Area 2: Real PTY (`pty.openpty()`) & Unix Stream Discipline.

Verifies terminal and pipe discipline under real pseudo-terminals:
  - `godel build` NEVER dumps raw `\\x7fELF` binary bytes to a PTY
  - `NO_COLOR=1`, `TERM=dumb`, and `--color=never` emit zero `\\x1b[`
  - TTY `godel build` uses Cargo bold-green `\\x1b[1;32m` and zero `\\x1b[1;34m` / `\\x1b[1;36m`
  - `godel run` keeps `stdout` 100% pure (zero compiler banners/ANSI)
  - `--json` emits valid, ANSI-free JSON on `stdout` across commands
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Callable, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from harness import (  # noqa: E402
    CaseResult,
    SuiteConfig,
    clean_env,
    has_ansi,
    has_ansi_bytes,
    run_case,
    run_pipe,
    run_pty,
    strip_ansi,
)

SUITE = "pty_streams"

HELLO_GL = """module pty_hello
import std.io

fn main() ! IO {
  print_str("pure-stdout-line\\n")
}
"""


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def collect_tasks(cfg: SuiteConfig) -> List[Callable[[], CaseResult]]:
    def t_pty_build_cargo_green() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-pty-green-") as td:
            src = Path(td) / "hello.gl"
            out_bin = Path(td) / "hello_bin"
            src.write_text(HELLO_GL, encoding="utf-8")
            env = clean_env({"TERM": "xterm-256color"})
            rc, raw, _ = run_pty(
                [str(cfg.godel_bin), "build", "--no-cache", str(src), "-o", str(out_bin)],
                cwd=cfg.repo_root,
                env=env,
            )
            _assert(rc == 0, f"PTY build failed: rc={rc} raw={raw[:200]!r}")
            _assert(b"\x7fELF" not in raw, "PTY build with -o leaked ELF bytes to terminal!")
            _assert(b"\x1b[1;32m" in raw, f"PTY build missing Cargo bold-green \\x1b[1;32m: {raw[:200]!r}")
            _assert(b"\x1b[1;34m" not in raw, f"PTY build emitted forbidden bold-blue \\x1b[1;34m: {raw[:200]!r}")
            _assert(b"\x1b[1;36m" not in raw, f"PTY build emitted forbidden bold-cyan \\x1b[1;36m: {raw[:200]!r}")
            _assert(out_bin.is_file(), "PTY build did not emit output binary")
            return "Cargo green \\x1b[1;32m, zero blue/cyan"

    def t_pty_no_color_and_color_never() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-pty-nocolor-") as td:
            src = Path(td) / "hello.gl"
            out_bin = Path(td) / "hello_bin"
            src.write_text(HELLO_GL, encoding="utf-8")

            # NO_COLOR=1 on PTY build and --help
            env_nc = clean_env({"TERM": "xterm-256color", "NO_COLOR": "1"}, drop_no_color=False)
            for argv in [
                [str(cfg.godel_bin), "--help"],
                [str(cfg.godel_bin), "build", "--no-cache", str(src), "-o", str(out_bin)],
            ]:
                rc, raw, _ = run_pty(argv, cwd=cfg.repo_root, env=env_nc)
                _assert(rc == 0, f"NO_COLOR=1 {argv[1]} rc={rc}")
                _assert(not has_ansi_bytes(raw), f"NO_COLOR=1 leaked ANSI escapes on {argv[1]}: {raw[:160]!r}")

            # --color=never on PTY build and --help
            env_tty = clean_env({"TERM": "xterm-256color"})
            for argv in [
                [str(cfg.godel_bin), "--color=never", "--help"],
                [str(cfg.godel_bin), "build", "--no-cache", "--color=never", str(src), "-o", str(out_bin)],
            ]:
                rc, raw, _ = run_pty(argv, cwd=cfg.repo_root, env=env_tty)
                _assert(rc == 0, f"--color=never {argv} rc={rc}")
                _assert(not has_ansi_bytes(raw), f"--color=never leaked ANSI escapes: {raw[:160]!r}")

            # TERM=dumb on PTY --help
            env_dumb = clean_env({"TERM": "dumb"})
            rc_d, raw_d, _ = run_pty([str(cfg.godel_bin), "--help"], cwd=cfg.repo_root, env=env_dumb)
            _assert(rc_d == 0 and not has_ansi_bytes(raw_d), f"TERM=dumb leaked ANSI escapes: {raw_d[:160]!r}")
            return "NO_COLOR=1, --color=never, TERM=dumb all zero-ANSI"

    def t_run_stdout_purity() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-run-pure-") as td:
            src = Path(td) / "hello.gl"
            src.write_text(HELLO_GL, encoding="utf-8")
            env = clean_env({"TERM": "xterm-256color"})
            import platform
            backends = [[]]
            if sys.platform == "linux" and platform.machine() in ("aarch64", "arm64"):
                backends.append(["--backend", "a64"])
            for extra in backends:
                rc, out, err, _ = run_pipe(
                    [str(cfg.godel_bin), "run"] + extra + [str(src)],
                    cwd=cfg.repo_root,
                    env=env,
                )
                _assert(rc == 0, f"godel run {extra} rc={rc} err={err!r}")
                _assert(out == b"pure-stdout-line\n", f"godel run {extra} polluted stdout: {out!r}")
                _assert(err == b"", f"godel run {extra} polluted stderr: {err!r}")
            return "interp + a64 stdout 100% pure"

    def t_json_stdout_validity() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-json-") as td:
            good = Path(td) / "good.gl"
            good.write_text(
                "module json_good\n\n"
                "fn add_one(x: u32) -> u32\n"
                "  requires x < 100\n"
                "  ensures result == x + 1\n"
                "{\n"
                "  x + 1\n"
                "}\n",
                encoding="utf-8",
            )
            bad = Path(td) / "bad.gl"
            bad.write_text("module json_bad\nfn f() -> u64 { \"oops\" }\n", encoding="utf-8")
            env = clean_env({"TERM": "xterm-256color"})

            # Format good.gl canonically first so `fmt --check --json` reports ok=true
            rc_fw, _, err_fw, _ = run_pipe([str(cfg.godel_bin), "fmt", "-w", str(good)], cwd=cfg.repo_root, env=env)
            _assert(rc_fw == 0, f"fmt -w good.gl failed: rc={rc_fw} err={err_fw!r}")

            for cmd_args in [
                ["check", "--no-cache", "--json", str(good)],
                ["lint", "--json", str(good)],
                ["fmt", "--check", "--json", str(good)],
                ["prove", "--no-cache", "--json", str(good)],
                ["audit", "--json", str(good)],
            ]:
                rc, out, err, _ = run_pipe([str(cfg.godel_bin)] + cmd_args, cwd=cfg.repo_root, env=env)
                txt = out.decode("utf-8", "replace")
                _assert(rc == 0, f"{cmd_args[0]} --json failed: rc={rc} out={txt!r} err={err!r}")
                _assert(not has_ansi(txt), f"{cmd_args[0]} --json emitted ANSI on stdout: {txt!r}")
                doc = json.loads(txt)
                _assert(isinstance(doc, dict) and doc.get("ok") is True, f"{cmd_args[0]} --json invalid: {doc!r}")

            # Failure JSON on check must still emit valid JSON with ok=false on stdout
            rc_b, out_b, err_b, _ = run_pipe(
                [str(cfg.godel_bin), "check", "--no-cache", "--json", str(bad)],
                cwd=cfg.repo_root,
                env=env,
            )
            txt_b = out_b.decode("utf-8", "replace")
            _assert(rc_b == 1, f"bad check --json expected rc=1, got {rc_b}")
            _assert(err_b == b"", f"bad check --json polluted stderr: {err_b!r}")
            doc_b = json.loads(txt_b)
            _assert(doc_b.get("ok") is False and len(doc_b.get("errors", [])) >= 1, f"bad check --json: {doc_b!r}")
            return "check/lint/fmt/prove/audit + error --json valid"

    def t_dx2_build_never_dumps_elf_to_pty() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-pty-elf-") as td:
            src = Path(td) / "hello.gl"
            src.write_text(HELLO_GL, encoding="utf-8")
            env = clean_env({"TERM": "xterm-256color"})
            rc, raw, _ = run_pty(
                [str(cfg.godel_bin), "build", "--no-cache", str(src)],
                cwd=cfg.repo_root,
                env=env,
            )
            _assert(
                b"\x7fELF" not in raw,
                f"DX_2: `godel build file.gl` (without `-o`) dumped {len(raw)} bytes of raw \\x7fELF to a PTY!",
            )
            # Ensure clean human-readable output or clean error, never binary garbage
            _assert(b"\x00\x00\x00\x00" not in raw, f"DX_2: `godel build` wrote raw NUL bytes to PTY ({len(raw)} B)")
            plain = strip_ansi(raw.decode("utf-8", "replace"))
            _assert(rc == 0 or "error:" in plain, f"unexpected rc={rc} out={plain[:120]!r}")
            return "zero \\x7fELF on PTY without -o"

    def t_pty_build_monotonic_single_bar() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-pty-mono-single-") as td:
            td_p = Path(td)
            (td_p / "alpha.gl").write_text(
                "module alpha\n"
                "pub fn alpha_val(x: u64) -> u64 = x +% 7\n",
                encoding="utf-8",
            )
            (td_p / "beta.gl").write_text(
                "module beta\n"
                "import alpha.{alpha_val}\n"
                "pub fn beta_val(x: u64) -> u64 = alpha_val(x) +% 11\n",
                encoding="utf-8",
            )
            src = td_p / "main.gl"
            out_bin = td_p / "main_bin"
            src.write_text(
                "module main\n"
                "import std.io\n"
                "import beta.{beta_val}\n"
                "fn main() ! IO {\n"
                "  let v = beta_val(24)\n"
                "  if v == 42 { print_str(\"ok\\n\") }\n"
                "}\n",
                encoding="utf-8",
            )
            env = clean_env({"TERM": "xterm-256color"})
            rc, raw, _ = run_pty(
                [str(cfg.godel_bin), "build", "--no-cache", str(src), "-o", str(out_bin)],
                cwd=cfg.repo_root,
                env=env,
            )
            plain = strip_ansi(raw.decode("utf-8", "replace"))
            _assert(rc == 0, f"PTY multi-module build failed: rc={rc} out={plain!r}")
            _assert(out_bin.is_file(), "PTY multi-module build did not emit binary")

            bar_re = re.compile(r"Building \[[^\]]+\]\s+(\d+)/(\d+)(.*)")
            frames = []
            for seg in plain.split("\r"):
                m = bar_re.search(seg)
                if m:
                    frames.append((int(m.group(1)), int(m.group(2)), m.group(3).strip()))

            _assert(len(frames) >= 2, f"expected >=2 Building bar frames, got {frames!r} from {plain!r}")
            totals = {t for _, t, _ in frames}
            _assert(len(totals) == 1, f"denominator switched across frames: totals={sorted(totals)} frames={frames!r}")
            tot = next(iter(totals))
            _assert(tot >= 3, f"unexpected small total={tot} frames={frames!r}")

            prev_d = 0
            for d, t, det in frames:
                _assert(prev_d <= d <= t, f"non-monotonic progress: prev={prev_d}, cur={d}/{t}, frames={frames!r}")
                prev_d = d
            _assert(frames[-1][0] == tot, f"final bar frame did not reach {tot}/{tot}: {frames!r}")

            for bad_tok in ("stages:", "lowering ANF", "lowering Lin IR", "optimizing Lin IR", "parsing...", "<godel runtime>"):
                _assert(bad_tok not in plain, f"forbidden stage/IR text {bad_tok!r} in PTY output: {plain!r}")

            all_dets = " ".join(det for _, _, det in frames)
            _assert(
                any(nm in all_dets for nm in ("main", "alpha", "beta")),
                f"expected active user module name in bar details, got {all_dets!r}",
            )
            _assert("Compiling main" in plain, f"missing Cargo Compiling header: {plain!r}")
            _assert("Finished " in plain, f"missing Cargo Finished summary: {plain!r}")
            return f"monotonic 0..{tot}/{tot} across {len(frames)} frames, zero stage-switching"

    def t_pty_build_workspace_monotonic_bar() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-pty-mono-ws-") as td:
            ws = Path(td)
            (ws / "build.gl").write_text(
                "@[context_dsl]\nimport std.build\n\n"
                "members([\"mylib\", \"myapp\"])\n",
                encoding="utf-8",
            )
            (ws / "mylib").mkdir()
            (ws / "mylib" / "build.gl").write_text(
                "@[context_dsl]\nimport std.build\n\n"
                "lib(\"mylib\", { root: \"lib.gl\", srcs: [\"lib.gl\"] })\n",
                encoding="utf-8",
            )
            (ws / "mylib" / "lib.gl").write_text(
                "module mylib.lib\n"
                "pub fn magic() -> u64 = 42\n",
                encoding="utf-8",
            )
            (ws / "myapp").mkdir()
            (ws / "myapp" / "build.gl").write_text(
                "@[context_dsl]\nimport std.build\n\n"
                "dep(\"mylib\", { path: \"../mylib\" })\n"
                "bin(\"myapp\", { main: \"main.gl\", srcs: [\"main.gl\"] })\n",
                encoding="utf-8",
            )
            (ws / "myapp" / "main.gl").write_text(
                "module myapp.main\n"
                "import std.io\n"
                "import mylib.lib.{magic}\n"
                "fn main() ! IO {\n"
                "  if magic() == 42 { print_str(\"ws-ok\\n\") }\n"
                "}\n",
                encoding="utf-8",
            )
            env = clean_env({"TERM": "xterm-256color"})
            rc, raw, _ = run_pty(
                [str(cfg.godel_bin), "build", "--no-cache", "--root", str(cfg.repo_root)],
                cwd=ws,
                env=env,
            )
            plain = strip_ansi(raw.decode("utf-8", "replace"))
            _assert(rc == 0, f"PTY workspace build failed: rc={rc} out={plain!r}")
            _assert("Compiling mylib v0.1.0" in plain, f"missing mylib header: {plain!r}")
            _assert("Compiling myapp v0.1.0" in plain, f"missing myapp header: {plain!r}")
            _assert("Finished " in plain and "2 packages" in plain, f"missing Finished 2 packages summary: {plain!r}")

            bar_re = re.compile(r"Building \[[^\]]+\]\s+(\d+)/(\d+)(.*)")
            frames = []
            for seg in plain.split("\r"):
                m = bar_re.search(seg)
                if m:
                    frames.append((int(m.group(1)), int(m.group(2)), m.group(3).strip()))

            _assert(len(frames) >= 2, f"expected >=2 workspace Building frames, got {frames!r} from {plain!r}")
            totals = {t for _, t, _ in frames}
            _assert(len(totals) == 1, f"workspace bar denominator switched: totals={sorted(totals)} frames={frames!r}")
            tot = next(iter(totals))
            prev_d = 0
            for d, t, _ in frames:
                _assert(prev_d <= d <= t, f"workspace bar regressed: prev={prev_d}, cur={d}/{t}, frames={frames!r}")
                prev_d = d
            _assert(frames[-1][0] == tot, f"workspace bar did not reach {tot}/{tot}: {frames!r}")

            for bad_tok in ("stages:", "lowering ANF", "lowering Lin IR", "optimizing Lin IR", "parsing...", "<godel runtime>"):
                _assert(bad_tok not in plain, f"forbidden stage/IR text {bad_tok!r} in workspace PTY output: {plain!r}")
            return f"workspace monotonic 0..{tot}/{tot}, 2 package headers"

    def t_incremental_release_tree_niche_soundness() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-inc-niche-") as td:
            td_p = Path(td)
            cdir = td_p / "cache"
            src = td_p / "tree_niche.gl"
            bin1 = td_p / "tree1"
            bin2 = td_p / "tree2"

            def make_src(leaf_val: int) -> str:
                # >= 64 live functions so GOLN01 pre-opt cache activates, while
                # `block_niche(own b: Box<Tree>)` stays >4 hops from `sum_tree`
                # so Build 2's partial subgraph omits `block_niche`.
                helpers = [
                    f"fn h_{i}(x: u64) -> u64 = {'x +% 1' if i == 0 else f'h_{i - 1}(x) +% 1'}"
                    for i in range(72)
                ]
                return "\n".join([
                    "module tree_niche",
                    "import std.io",
                    "",
                    "enum Tree: Data {",
                    "  Leaf",
                    "  Node(l: Box<Tree>, r: Box<Tree>)",
                    "}",
                    "",
                    *helpers,
                    "",
                    "fn mk_tree(depth: u64) -> Tree ! Alloc",
                    "  decreases depth",
                    "{",
                    "  if depth == 0 { Leaf } else {",
                    "    let l = mk_tree(depth - 1)",
                    "    let r = mk_tree(depth - 1)",
                    "    Node(Box.new(l), Box.new(r))",
                    "  }",
                    "}",
                    "",
                    "fn block_niche(own b: Box<Tree>) -> u64 {",
                    "  match Box.into(b) {",
                    "    Leaf => 1",
                    "    Node(_, _) => 2",
                    "  }",
                    "}",
                    "",
                    "fn keep_b1() -> u64 ! Alloc = block_niche(Box.new(Leaf))",
                    "fn keep_b2() -> u64 ! Alloc = keep_b1() +% 1",
                    "fn keep_b3() -> u64 ! Alloc = keep_b2() +% 1",
                    "fn keep_b4() -> u64 ! Alloc = keep_b3() +% 1",
                    "fn keep_b5() -> u64 ! Alloc = keep_b4() +% 1",
                    "",
                    "fn sum_tree(own t: Tree) -> u64 ! {Alloc, Div} {",
                    "  match t {",
                    f"    Leaf => {leaf_val}",
                    "    Node(l, r) => sum_tree(Box.into(l)) +% sum_tree(Box.into(r)) +% 1",
                    "  }",
                    "}",
                    "",
                    "fn main() ! {IO, Alloc, Div} {",
                    "  let s = sum_tree(mk_tree(4))",
                    "  let b = keep_b5()",
                    "  let h = h_71(0)",
                    "  if s > 0 and b == 5 and h == 72 {",
                    f"    print_str(\"sum={leaf_val}:\")",
                    "    if s == 31 { print_str(\"31\\n\") } else if s == 47 { print_str(\"47\\n\") } else { print_str(\"bad\\n\") }",
                    "  }",
                    "}",
                    "",
                ])

            env = clean_env({"TERM": "xterm-256color"})
            src.write_text(make_src(1), encoding="utf-8")
            rc1, out1, err1, _ = run_pipe(
                [str(cfg.godel_bin), "build", "--release", "--cache-dir", str(cdir), str(src), "-o", str(bin1)],
                cwd=cfg.repo_root,
                env=env,
            )
            _assert(rc1 == 0, f"Build 1 failed: rc={rc1} out={out1!r} err={err1!r}")
            r1, ro1, re1, _ = run_pipe([str(bin1)], cwd=td_p, env=env)
            _assert(r1 == 0 and ro1 == b"sum=1:31\n", f"bin1 failed: rc={r1} out={ro1!r} err={re1!r}")

            # Edit only `sum_tree` (1/79 fns dirty -> GOLN01 partial subgraph)
            src.write_text(make_src(2), encoding="utf-8")
            rc2, out2, err2, _ = run_pipe(
                [str(cfg.godel_bin), "build", "--release", "--cache-dir", str(cdir), str(src), "-o", str(bin2)],
                cwd=cfg.repo_root,
                env=env,
            )
            _assert(rc2 == 0, f"Build 2 failed: rc={rc2} out={out2!r} err={err2!r}")
            r2, ro2, re2, _ = run_pipe([str(bin2)], cwd=td_p, env=env)
            _assert(r2 == 0 and ro2 == b"sum=2:47\n", f"bin2 ABI mismatch/crash: rc={r2} out={ro2!r} err={re2!r}")
            return "2-build incremental --release Tree+block_niche rc=0 (31 -> 47)"

    def t_release_then_dev_cache_dir_isolation() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-rel-dev-cache-") as td:
            td_p = Path(td)
            cdir = td_p / "shared_cache"
            src = td_p / "prog.gl"
            out_rel = td_p / "out_rel"
            out_dev = td_p / "out_dev"
            src.write_text(
                "module rel_dev_iso\n"
                "import std.io\n\n"
                "fn work(n: u64) -> u64 {\n"
                "  var acc: u64 = 0\n"
                "  for i in 0..n { acc = acc +% (i *% 3 +% 1) }\n"
                "  acc\n"
                "}\n\n"
                "fn main() ! IO {\n"
                "  if work(10) == 145 { print_str(\"iso-ok\\n\") }\n"
                "}\n",
                encoding="utf-8",
            )
            env = clean_env({"TERM": "xterm-256color"})

            # Step 1: --release with --cache-dir
            rc1, raw1, _ = run_pty(
                [str(cfg.godel_bin), "build", "--release", "--cache-dir", str(cdir), str(src), "-o", str(out_rel)],
                cwd=cfg.repo_root,
                env=env,
            )
            plain1 = strip_ansi(raw1.decode("utf-8", "replace"))
            _assert(rc1 == 0, f"--release build failed: rc={rc1} out={plain1!r}")
            _assert("Finished release" in plain1, f"expected Finished release in Step 1: {plain1!r}")

            # Step 2: dev build with same --cache-dir on PTY (must NOT hit release cache or leave dangling bar)
            rc2, raw2, _ = run_pty(
                [str(cfg.godel_bin), "build", "--cache-dir", str(cdir), str(src), "-o", str(out_dev)],
                cwd=cfg.repo_root,
                env=env,
            )
            plain2 = strip_ansi(raw2.decode("utf-8", "replace"))
            _assert(rc2 == 0, f"dev build failed: rc={rc2} out={plain2!r}")
            _assert("Finished checked" in plain2, f"dev build polluted by --release cache or missing Finished checked: {plain2!r}")
            _assert("[ok]" not in plain2, f"dev TTY build leaked pipe [ok] line from eload cache hit: {plain2!r}")
            last_line = [ln.strip() for ln in plain2.replace("\r", "\n").splitlines() if ln.strip()][-1]
            _assert(last_line.startswith("Finished checked"), f"dangling TTY bar on final line: {last_line!r} full={plain2!r}")
            # Also verify `(+N left)` never ticked up by +1 due to virtual `<godel runtime>`
            left_re = re.compile(r"\(\+(\d+)\s+left\)")
            lefts = [int(m.group(1)) for m in left_re.finditer(plain2)]
            for idx in range(1, len(lefts)):
                _assert(lefts[idx] <= lefts[idx - 1], f"(+N left) ticked up from {lefts[idx - 1]} to {lefts[idx]}: {plain2!r}")

            # Ensure obj cache stayed inside `<cdir>/obj/` with zero sibling leaks in `td_p`
            _assert((cdir / "obj").is_dir(), f"expected {cdir / 'obj'} directory")
            leaks = [p.name for p in td_p.iterdir() if p.name.startswith("shared_cache") and p.name != "shared_cache"]
            _assert(not leaks, f"cli_cache_dir_for leaked cache files outside --cache-dir: {leaks!r}")

            for tag, bpath in (("release", out_rel), ("dev", out_dev)):
                rr, ro, re_, _ = run_pipe([str(bpath)], cwd=td_p, env=env)
                _assert(rr == 0 and ro == b"iso-ok\n", f"{tag} binary failed: rc={rr} out={ro!r} err={re_!r}")
            return "--release -> dev --cache-dir isolated, clean TTY Finished checked, zero leaks"

    def t_pty_build_release_realtime_redraws() -> str:
        with tempfile.TemporaryDirectory(prefix="godel-pty-live-rel-") as td:
            td_p = Path(td)
            mod_names = [f"m_{i}" for i in range(6)]
            for idx, mname in enumerate(mod_names):
                prev_imp = f"import {mod_names[idx - 1]}.{{{mod_names[idx - 1]}_sum}}\n" if idx > 0 else ""
                prev_call = f"{mod_names[idx - 1]}_sum(n)" if idx > 0 else "0 as u64"
                fns = [
                    f"fn {mname}_h{k}(x: u64) -> u64 = (x *% {2 * k + 3}) ^ (x >> {(k % 7) + 1})"
                    for k in range(24)
                ]
                body_acc = " +% ".join(f"{mname}_h{k}(i +% {idx})" for k in range(8))
                (td_p / f"{mname}.gl").write_text(
                    f"module {mname}\n{prev_imp}\n"
                    + "\n".join(fns)
                    + f"\npub fn {mname}_sum(n: u64) -> u64 {{\n"
                    f"  var acc: u64 = {prev_call}\n"
                    f"  var i: u64 = 0\n"
                    f"  while i < n decreases n - i {{\n"
                    f"    acc = acc +% ({body_acc})\n"
                    f"    i = i + 1\n"
                    f"  }}\n"
                    f"  acc\n"
                    f"}}\n",
                    encoding="utf-8",
                )
            src = td_p / "live_main.gl"
            out_bin = td_p / "live_bin"
            src.write_text(
                f"module live_main\nimport std.io\nimport {mod_names[-1]}.{{{mod_names[-1]}_sum}}\n"
                f"fn main() ! IO {{\n"
                f"  let v = {mod_names[-1]}_sum(4)\n"
                f"  if v != 123456789 {{ print_str(\"live-ok\\n\") }}\n"
                f"}}\n",
                encoding="utf-8",
            )
            env = clean_env({"TERM": "xterm-256color"})
            rc, raw, _ = run_pty(
                [str(cfg.godel_bin), "build", "--no-cache", "--release", str(src), "-o", str(out_bin)],
                cwd=cfg.repo_root,
                env=env,
            )
            plain = strip_ansi(raw.decode("utf-8", "replace"))
            _assert(rc == 0 and out_bin.is_file(), f"PTY release live build failed: rc={rc} out={plain!r}")
            bar_re = re.compile(r"Building \[[^\]]+\]\s+(\d+)/(\d+)(.*)")
            frames = []
            for seg in plain.split("\r"):
                m = bar_re.search(seg)
                if m:
                    frames.append((int(m.group(1)), int(m.group(2)), m.group(3).strip()))
            _assert(len(frames) >= 4, f"expected >=4 live redraw frames on --release build, got {len(frames)}: {frames!r}")
            totals = {t for _, t, _ in frames}
            _assert(len(totals) == 1, f"denominator switched across frames: {totals!r}")
            tot = next(iter(totals))
            distinct_d = {d for d, _, _ in frames}
            _assert(len(distinct_d) >= 3, f"expected smooth intermediate done values across lin_opt/waves, got {distinct_d!r}")
            prev_d = 0
            for d, t, _ in frames:
                _assert(prev_d <= d <= t, f"non-monotonic live bar: prev={prev_d}, cur={d}/{t}")
                prev_d = d
            _assert(frames[-1][0] == tot, f"final frame did not reach {tot}/{tot}: {frames!r}")
            left_re = re.compile(r"\(\+(\d+)\s+left\)")
            lefts = [int(m.group(1)) for m in left_re.finditer(plain)]
            for idx in range(1, len(lefts)):
                _assert(lefts[idx] <= lefts[idx - 1], f"(+N left) ticked up from {lefts[idx - 1]} to {lefts[idx]}: {lefts!r}")
            last_line = [ln.strip() for ln in plain.replace("\r", "\n").splitlines() if ln.strip()][-1]
            _assert(last_line.startswith("Finished release"), f"dangling live bar after Finished: {last_line!r}")
            return f"realtime --release bar: {len(frames)} frames, {len(distinct_d)} steps, monotonic (+N left)"

    specs = [
        ("pty_build_cargo_green_no_blue_cyan", "DX_2", True, t_pty_build_cargo_green),
        ("pty_no_color_and_color_never", "DX_2", True, t_pty_no_color_and_color_never),
        ("run_stdout_purity", "DX_2", True, t_run_stdout_purity),
        ("json_stdout_valid", "DX_2", True, t_json_stdout_validity),
        ("dx2_build_never_dumps_elf_to_pty", "DX_2", False, t_dx2_build_never_dumps_elf_to_pty),
        ("pty_build_monotonic_single_bar", "DX_2", True, t_pty_build_monotonic_single_bar),
        ("pty_build_workspace_monotonic_bar", "DX_2", True, t_pty_build_workspace_monotonic_bar),
        ("incremental_release_tree_niche_soundness", "DX_2", True, t_incremental_release_tree_niche_soundness),
        ("release_then_dev_cache_dir_isolation", "DX_2", True, t_release_then_dev_cache_dir_isolation),
        ("pty_build_release_realtime_redraws", "DX_2", True, t_pty_build_release_realtime_redraws),
    ]
    return [
        (lambda n=name, d=dx, g=gate, f=fn: run_case(SUITE, n, d, g, f, cfg))
        for name, dx, gate, fn in specs
    ]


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
