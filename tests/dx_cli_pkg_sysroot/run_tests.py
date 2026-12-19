#!/usr/bin/env python3
"""End-to-end verification suite for DX_1 + DX_2 + DX_3 CLI, Lexopt, Sysroot, & Pkg:
  1. /proc/self/exe + $PATH + $GODEL_ROOT + standalone copied-binary sysroot discovery
  2. Safe default `godel build <file.gl>` output (`./<stem>`, zero \\x7fELF on PTY/pipe, `-o -` refused on TTY)
  3. `lexopt` flag grammar (`--opt=val`, `-o=val`, `-oval`, `-pval`, clustered `-vq`/`-wq`/`-rv`,
     `--opt=val` typo suggestions, boolean `=val` rejection, conflicting `fmt -w --check` rc=2,
     `check --prove` ordering, dynamic host triple in `--version`, `new`/`clean`/`completions` in help)
  4. `godel new <dir> [--lib]` + fixed pre-formatted `godel init [dir] [--lib]` + `getcwd` package name
     inference + `.gitignore` + subdirectory workspace discovery (`pkg/src` & `godelc/cli`)
  5. Executable `#!` shebang scripts (`#!/usr/bin/env -S godel run`) & `godel completions <bash|zsh|fish>`

Usage: python3 tests/dx_cli_pkg_sysroot/run_tests.py [./bin/godel]
"""
from __future__ import annotations

import os
import platform
import pty
import re
import select
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else os.environ.get("GODEL") or os.environ.get("GODEL_BIN") or (ROOT / "bin" / "godel")
).resolve()
GODEL_HAS_ADJACENT_SYSROOT = (GODEL.parent.parent / "godelc" / "codegen" / "rt.gl").is_file()
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run_pipe(cmd, cwd=None, env=None, timeout=60.0):
    e = os.environ.copy() if env is None else dict(env)
    e.pop("NO_COLOR", None)
    if env is None and not GODEL_HAS_ADJACENT_SYSROOT:
        e.setdefault("GODEL_ROOT", str(ROOT))
    return subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd) if cwd is not None else str(ROOT),
        env=e,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )


def run_pty(cmd, cwd=None, env=None, timeout=60.0):
    e = os.environ.copy() if env is None else dict(env)
    e.pop("NO_COLOR", None)
    if env is None and not GODEL_HAS_ADJACENT_SYSROOT:
        e.setdefault("GODEL_ROOT", str(ROOT))
    e.setdefault("TERM", "xterm-256color")
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen(
            [str(x) for x in cmd],
            cwd=str(cwd) if cwd is not None else str(ROOT),
            env=e,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        slave = -1
        chunks = []
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                proc.kill()
                raise TimeoutError(f"PTY timeout: {cmd}")
            rlist, _, _ = select.select([master], [], [], min(rem, 0.2))
            if rlist:
                try:
                    data = os.read(master, 65536)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
            elif proc.poll() is not None:
                while True:
                    r2, _, _ = select.select([master], [], [], 0.02)
                    if not r2:
                        break
                    try:
                        data = os.read(master, 65536)
                    except OSError:
                        break
                    if not data:
                        break
                    chunks.append(data)
                break
        rc = proc.wait(timeout=5.0)
        return rc, b"".join(chunks)
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)


def install_sysroot_layout(prefix: Path) -> Path:
    """Create a standalone `<prefix>/bin/godel` + `<prefix>/std/` + `<prefix>/godelc/codegen/rt.gl` layout."""
    bin_dir = prefix / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    copied = bin_dir / "godel"
    shutil.copy2(GODEL, copied)
    os.chmod(copied, 0o755)
    shutil.copytree(ROOT / "std", prefix / "std", ignore=shutil.ignore_patterns("Godel.toml"))
    rt_dst = prefix / "godelc" / "codegen" / "rt.gl"
    rt_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "godelc" / "codegen" / "rt.gl", rt_dst)
    return copied


def test_sysroot_path_symlink_and_standalone():
    hello_src = (
        "module sysroot_probe\n"
        "import std.io\n"
        "import std.seq\n\n"
        "fn sq_sum(n: usize) -> usize = (0..n).map(i => i *% i).sum()\n\n"
        "fn main() ! IO {\n"
        "  if sq_sum(5) == 30 { print_str(\"SYSROOT_OK\\n\") }\n"
        "}\n"
    )
    with tempfile.TemporaryDirectory(prefix="godel-dx-sysroot-") as td:
        tdp = Path(td)
        work = tdp / "work"
        work.mkdir()
        src = work / "probe.gl"
        src.write_text(hello_src, encoding="utf-8")

        # Isolated installed prefix (`<dir>/bin/godel` + `<dir>/std` + `<dir>/godelc/codegen/rt.gl`)
        solo_prefix = tdp / "solo_prefix"
        solo_godel = install_sysroot_layout(solo_prefix)
        path_target = GODEL if GODEL_HAS_ADJACENT_SYSROOT else solo_godel

        # 1a. Invoked via bin/ on $PATH from outside repo root
        env_path = {
            "PATH": f"{path_target.parent}:/usr/bin:/bin",
            "HOME": str(tdp / "home1"),
            "TMPDIR": str(tdp),
            "LANG": "C.UTF-8",
        }
        (tdp / "home1").mkdir()
        r = run_pipe([path_target.name, "run", str(src)], cwd=work, env=env_path)
        check(r.returncode == 0 and r.stdout == b"SYSROOT_OK\n", f"$PATH run failed: rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")

        # 1b. Invoked via symlink on $PATH (`/proc/self/exe` resolves symlink to `<prefix>/bin/godel`)
        symdir = tdp / "symbin"
        symdir.mkdir()
        sym = symdir / "godel"
        os.symlink(path_target, sym)
        env_sym = {
            "PATH": f"{symdir}:/usr/bin:/bin",
            "HOME": str(tdp / "home2"),
            "TMPDIR": str(tdp),
            "LANG": "C.UTF-8",
        }
        (tdp / "home2").mkdir()
        r_sym = run_pipe(["godel", "check", "--no-cache", str(src)], cwd=work, env=env_sym)
        check(r_sym.returncode == 0, f"symlink $PATH check failed: rc={r_sym.returncode} err={r_sym.stderr!r}")

        # 1c. Standalone installed layout (`<dir>/bin/godel` + `<dir>/std` + `<dir>/godelc/codegen/rt.gl`)
        #     in isolated $TMPDIR with zero --root, zero GODEL_ROOT, and zero GODEL_HOME
        env_solo = {
            "PATH": f"{solo_prefix / 'bin'}:/usr/bin:/bin",
            "HOME": str(tdp / "home3"),
            "TMPDIR": str(tdp / "solo_tmp"),
            "LANG": "C.UTF-8",
        }
        (tdp / "home3").mkdir()
        (tdp / "solo_tmp").mkdir()
        r_srun = run_pipe(["godel", "run", str(src)], cwd=work, env=env_solo)
        check(r_srun.returncode == 0 and r_srun.stdout == b"SYSROOT_OK\n",
              f"standalone installed run failed: rc={r_srun.returncode} out={r_srun.stdout!r} err={r_srun.stderr!r}")
        r_sprv = run_pipe(["godel", "prove", "--no-cache", str(src)], cwd=work, env=env_solo)
        check(r_sprv.returncode == 0, f"standalone installed prove failed: rc={r_sprv.returncode} err={r_sprv.stderr!r}")

        # 1d. Detached naked binary discovers sysroot via explicit $GODEL_ROOT and $GODEL_HOME
        detached_bin = tdp / "detached_bin"
        detached_bin.mkdir()
        detached = detached_bin / "godel"
        shutil.copy2(GODEL, detached)
        os.chmod(detached, 0o755)
        for env_key, env_val in (("GODEL_ROOT", str(ROOT)), ("GODEL_HOME", str(solo_prefix))):
            env_gr = {
                "PATH": f"{detached_bin}:/usr/bin:/bin",
                "HOME": str(tdp / "home3"),
                "TMPDIR": str(tdp / "solo_tmp"),
                "LANG": "C.UTF-8",
                env_key: env_val,
            }
            r_gr = run_pipe(["godel", "check", "--no-cache", str(src)], cwd=work, env=env_gr)
            check(r_gr.returncode == 0, f"${env_key} check failed: rc={r_gr.returncode} err={r_gr.stderr!r}")

    print("  [PASS] /proc/self/exe, symlink $PATH, $GODEL_ROOT/$GODEL_HOME, & standalone installed-layout sysroot")


def test_safe_default_build_output():
    src_txt = (
        "module safe_build\n"
        "import std.io\n\n"
        "fn main() ! IO = print_str(\"SAFE_BUILD_OK\\n\")\n"
    )
    with tempfile.TemporaryDirectory(prefix="godel-dx-build-") as td:
        tdp = Path(td)
        sdir = tdp / "src"
        sdir.mkdir()
        src = sdir / "hello_app.gl"
        src.write_text(src_txt, encoding="utf-8")

        # 2a. PTY build without -o writes ./hello_app (0755), NEVER raw \x7fELF
        rc, raw = run_pty([GODEL, "build", "--no-cache", str(src)], cwd=tdp)
        check(rc == 0, f"PTY build without -o failed: rc={rc} raw={raw[:200]!r}")
        check(b"\x7fELF" not in raw, "PTY build leaked \\x7fELF!")
        check(b"\x00\x00\x00\x00" not in raw, "PTY build leaked NUL bytes!")
        check(b"\x1b[1;32m" in raw, f"PTY build missing Cargo green: {raw[:200]!r}")
        out_bin = tdp / "hello_app"
        check(out_bin.is_file(), "PTY build without -o did not create ./hello_app")
        check(bool(out_bin.stat().st_mode & stat.S_IXUSR), "./hello_app is not executable")
        r_exec = run_pipe([out_bin], cwd=tdp)
        check(r_exec.returncode == 0 and r_exec.stdout == b"SAFE_BUILD_OK\n", f"exec ./hello_app failed: {r_exec.stdout!r}")

        # 2b. Pipe build without -o also writes ./hello_app (never dumps ELF to stdout)
        out_bin.unlink()
        r_pipe = run_pipe([GODEL, "build", "--no-cache", str(src)], cwd=tdp)
        check(r_pipe.returncode == 0, f"pipe build failed: {r_pipe.stderr!r}")
        check(b"\x7fELF" not in r_pipe.stdout, "pipe build without -o dumped ELF to stdout!")
        check(out_bin.is_file(), "pipe build without -o did not create ./hello_app")

        # 2c. Explicit `-o -` on PTY MUST be refused with rc=2
        rc_tty_dash, raw_dash = run_pty([GODEL, "build", "--no-cache", str(src), "-o", "-"], cwd=tdp)
        check(rc_tty_dash == 2, f"PTY build -o - expected rc=2, got {rc_tty_dash}")
        check(b"\x7fELF" not in raw_dash, "PTY build -o - leaked ELF!")
        check("refusing to write binary output to a terminal" in strip_ansi(raw_dash.decode("utf-8", "replace")),
              f"unexpected -o - PTY error: {raw_dash!r}")

        # 2d. Explicit `-o -` on pipe writes ELF bytes to stdout
        r_pipe_dash = run_pipe([GODEL, "build", "--no-cache", str(src), "-o", "-"], cwd=tdp)
        check(r_pipe_dash.returncode == 0 and r_pipe_dash.stdout.startswith(b"\x7fELF"),
              f"pipe build -o - expected ELF on stdout, rc={r_pipe_dash.returncode}")

    print("  [PASS] safe default `godel build` output (`./<stem>`, zero ELF on PTY, `-o -` guarded)")


def test_lexopt_flags_version_help_and_check_prove():
    with tempfile.TemporaryDirectory(prefix="godel-dx-lexopt-") as td:
        tdp = Path(td)
        ok_src = tdp / "ok.gl"
        ok_src.write_text(
            "module lex_ok\n"
            "import std.io\n\n"
            "fn inc(x: u32) -> u32\n"
            "  requires x < 100\n"
            "  ensures result == x + 1\n"
            "{ x + 1 }\n\n"
            "fn main() ! IO = print_str(\"LEXOPT_OK\\n\")\n",
            encoding="utf-8",
        )
        bad_type = tdp / "bad_type.gl"
        bad_type.write_text("module bad_t\nfn f() -> u64 = \"not_a_u64\"\n", encoding="utf-8")
        bad_proof = tdp / "bad_proof.gl"
        bad_proof.write_text("module bad_p\nfn f(x: u8) -> u8 = x + 1\n", encoding="utf-8")
        unfmt = tdp / "unfmt.gl"
        unfmt_orig = "module unfmt\nfn f()->u32{1+2}\n"
        unfmt.write_text(unfmt_orig, encoding="utf-8")

        # 3a. `--long=value`, `-o=path`, `-opath` attached short options
        out_eq = tdp / "out_eq"
        out_att = tdp / "out_att"
        r1 = run_pipe([GODEL, "build", "--no-cache", "--color=never", f"-o={out_eq}", str(ok_src)])
        check(r1.returncode == 0 and out_eq.is_file(), f"-o=path failed: {r1.stderr!r}")
        r2 = run_pipe([GODEL, "build", "--no-cache", "--target=x86_64-linux", f"-o{out_att}", str(ok_src)])
        check(r2.returncode == 0 and out_att.is_file(), f"--target=... -opath failed: {r2.stderr!r}")
        check(out_att.read_bytes()[18:20] == b"\x3e\x00", "expected x86_64 ELF from --target=x86_64-linux")

        # 3b. Clustered short boolean flags (`-vq`, `-qv`, `-wq`, `-vo<path>`)
        r_vq = run_pipe([GODEL, "check", "--no-cache", "-vq", str(ok_src)])
        check(r_vq.returncode == 0 and r_vq.stdout == b"", f"check -vq failed: rc={r_vq.returncode} out={r_vq.stdout!r}")
        out_vo = tdp / "out_vo"
        r_vo = run_pipe([GODEL, "build", "--no-cache", f"-vo{out_vo}", str(ok_src)])
        check(r_vo.returncode == 0 and out_vo.is_file(), f"build -vo<path> failed: {r_vo.stderr!r}")
        r_gf = run_pipe([GODEL, "-qv", "check", "--no-cache", str(ok_src)])
        check(r_gf.returncode == 0, f"global -qv failed: {r_gf.stderr!r}")

        # 3c. `--colr=never` typo suggestion -> `'--color'` (rc=2)
        r_typo = run_pipe([GODEL, "build", "--colr=never", str(ok_src)])
        err_t = strip_ansi(r_typo.stderr.decode("utf-8", "replace"))
        check(r_typo.returncode == 2 and "'--color'" in err_t, f"--colr=never failed: rc={r_typo.returncode} err={err_t!r}")

        # 3d. Boolean flag given `=val` rejected with rc=2
        r_bval = run_pipe([GODEL, "build", "--unchecked=true", str(ok_src)])
        check(r_bval.returncode == 2 and "does not take a value" in r_bval.stderr.decode("utf-8", "replace"),
              f"--unchecked=true expected rc=2, got rc={r_bval.returncode} err={r_bval.stderr!r}")

        # 3e. Conflicting fmt flags (`-w --check`, `--check -w`, `-w --verify`, `--check --verify`)
        for combo in [["-w", "--check"], ["--check", "-w"], ["-w", "--verify"], ["--check", "--verify"]]:
            rc_c = run_pipe([GODEL, "fmt"] + combo + [str(unfmt)])
            check(rc_c.returncode == 2, f"fmt {combo} expected rc=2, got {rc_c.returncode}")
            check("cannot be used with" in rc_c.stderr.decode("utf-8", "replace"), f"fmt {combo} err: {rc_c.stderr!r}")
            check(unfmt.read_text(encoding="utf-8") == unfmt_orig, f"fmt {combo} modified disk file!")

        # 3f. `godel fmt -wq` clustered short flag works
        r_wq = run_pipe([GODEL, "fmt", "-wq", str(unfmt)])
        check(r_wq.returncode == 0, f"fmt -wq failed: {r_wq.stderr!r}")
        r_chk = run_pipe([GODEL, "fmt", "--check", str(unfmt)])
        check(r_chk.returncode == 0, "fmt -wq did not format file")

        # 3g. `godel check --prove` ordering: check FIRST, prove ONLY on check success!
        r_cp_bad = run_pipe([GODEL, "check", "--no-cache", "--prove", str(bad_type)])
        err_cp_bad = strip_ansi(r_cp_bad.stderr.decode("utf-8", "replace"))
        check(r_cp_bad.returncode == 1, f"check --prove on bad_type expected rc=1, got {r_cp_bad.returncode}")
        check("error[prove]" not in err_cp_bad, f"check --prove ran prove before check failed: {err_cp_bad!r}")

        r_cp_ok = run_pipe([GODEL, "check", "--no-cache", "--prove", str(ok_src)])
        check(r_cp_ok.returncode == 0 and "verified" in r_cp_ok.stdout.decode("utf-8", "replace"),
              f"check --prove on valid file failed: rc={r_cp_ok.returncode} out={r_cp_ok.stdout!r} err={r_cp_ok.stderr!r}")

        r_cp_prf = run_pipe([GODEL, "check", "--no-cache", "--prove", str(bad_proof)])
        check(r_cp_prf.returncode == 1 and "error[prove]" in strip_ansi(r_cp_prf.stderr.decode("utf-8", "replace")),
              f"check --prove on bad_proof must fail in prover: rc={r_cp_prf.returncode} err={r_cp_prf.stderr!r}")

        # 3h. Dynamic host triple in `--version` / `-V` / `version`
        mach = platform.machine().lower()
        sysname = platform.system().lower()
        expected_arch = "aarch64" if mach in ("aarch64", "arm64") else "x86_64"
        expected_os = "apple-darwin" if sysname == "darwin" else "linux"
        want_triple = f"({expected_arch}-{expected_os})"
        for argv in [["--version"], ["-V"], ["version"]]:
            rv = run_pipe([GODEL] + argv)
            out_v = rv.stdout.decode("utf-8", "replace")
            check(rv.returncode == 0 and want_triple in out_v, f"{argv}: expected {want_triple} in {out_v!r}")

        # 3i. `new`, `clean`, `completions` listed in `--help` and have dedicated `--help`
        rh = run_pipe([GODEL, "--help"])
        ht = rh.stdout.decode("utf-8", "replace")
        for sub in ("new", "clean", "completions"):
            check(sub in ht, f"main --help missing subcommand {sub!r}")
            rs = run_pipe([GODEL, sub, "--help"])
            check(rs.returncode == 0 and f"Usage: godel {sub}" in rs.stdout.decode("utf-8", "replace"),
                  f"{sub} --help failed: rc={rs.returncode} out={rs.stdout!r}")

    print("  [PASS] lexopt flag grammar, conflicting flags, `check --prove` order, dynamic version & help")


def test_new_init_and_subdir_workspaces():
    with tempfile.TemporaryDirectory(prefix="godel-dx-pkg-") as td:
        tdp = Path(td)

        # 4a. `godel new <dir>` creates build.gl, .gitignore, pre-formatted src/main.gl
        r_new = run_pipe([GODEL, "new", "hello_new"], cwd=tdp)
        check(r_new.returncode == 0, f"godel new failed: {r_new.stderr!r}")
        pnew = tdp / "hello_new"
        check((pnew / "build.gl").is_file() and not (pnew / "Godel.toml").exists(), "godel new missing build.gl")
        check((pnew / ".gitignore").is_file() and "/target/" in (pnew / ".gitignore").read_text(), "godel new missing .gitignore")
        check((pnew / "src" / "main.gl").is_file(), "godel new missing src/main.gl")
        # Refuses if directory already exists
        r_dup = run_pipe([GODEL, "new", "hello_new"], cwd=tdp)
        check(r_dup.returncode == 1, f"godel new on existing dir expected rc=1, got {r_dup.returncode}")

        # Full lifecycle on freshly scaffolded `godel new` without touching a byte!
        for step in [
            ["fmt", "--check"],
            ["lint", "--strict"],
            ["check", "--no-cache"],
            ["test", "--no-cache"],
            ["prove", "--no-cache"],
            ["build", "--no-cache"],
            ["run"],
        ]:
            rs = run_pipe([GODEL] + step, cwd=pnew)
            check(rs.returncode == 0, f"godel new lifecycle {step} failed: rc={rs.returncode} out={rs.stdout!r} err={rs.stderr!r}")
            if step == ["run"]:
                check(rs.stdout == b"Hello, world!\n", f"unexpected new run output: {rs.stdout!r}")

        # 4b. `godel new --lib <dir>` creates library package
        r_lib = run_pipe([GODEL, "new", "--lib", "my-cool-lib"], cwd=tdp)
        check(r_lib.returncode == 0, f"godel new --lib failed: {r_lib.stderr!r}")
        plib = tdp / "my-cool-lib"
        check((plib / "build.gl").is_file() and 'lib("my-cool-lib"' in (plib / "build.gl").read_text(), "missing lib(...) in build.gl")
        check((plib / "src" / "lib.gl").is_file() and "module my_cool_lib" in (plib / "src" / "lib.gl").read_text(), "bad lib.gl")
        for step in [["fmt", "--check"], ["lint", "--strict"], ["check", "--no-cache"], ["test", "--no-cache"], ["prove", "--no-cache"]]:
            rs = run_pipe([GODEL] + step, cwd=plib)
            check(rs.returncode == 0, f"godel new --lib {step} failed: {rs.stderr!r}")

        # 4c. `godel init` in existing dir infers package name from `getcwd()` (NOT "my_app")!
        in_dir = tdp / "custom_cwd_name"
        in_dir.mkdir()
        r_init = run_pipe([GODEL, "init"], cwd=in_dir)
        check(r_init.returncode == 0, f"godel init in . failed: {r_init.stderr!r}")
        bgl_txt = (in_dir / "build.gl").read_text(encoding="utf-8")
        check('bin("custom_cwd_name"' in bgl_txt, f"init did not infer cwd name: {bgl_txt!r}")
        check((in_dir / ".gitignore").is_file(), "init did not create .gitignore")
        r_fmt = run_pipe([GODEL, "fmt", "--check"], cwd=in_dir)
        check(r_fmt.returncode == 0, f"godel init output not preformatted: {r_fmt.stderr!r}")

        # 4d. Subdirectory workspace discovery inside repo (`cd godelc/cli && ../../bin/godel check`)
        r_sub_repo = run_pipe([GODEL, "check", "-p", "std"], cwd=ROOT / "godelc" / "cli")
        check(r_sub_repo.returncode == 0, f"subdir repo `godel check -p std` from godelc/cli failed: {r_sub_repo.stderr!r}")

    print("  [PASS] `godel new [--lib]`, pre-formatted `godel init` (`getcwd`), & subdir workspace discovery")


def test_shebang_scripts_and_completions():
    with tempfile.TemporaryDirectory(prefix="godel-dx-shebang-") as td:
        tdp = Path(td)
        script = tdp / "hello_script.gl"
        script.write_text(
            "#!/usr/bin/env -S godel run\n"
            "module shebang_demo\n"
            "import std.io\n\n"
            "fn main() ! IO = print_str(\"SHEBANG_OK\\n\")\n",
            encoding="utf-8",
        )
        os.chmod(script, 0o755)
        r_run = run_pipe([GODEL, "run", str(script)], cwd=tdp)
        check(r_run.returncode == 0 and r_run.stdout == b"SHEBANG_OK\n",
              f"shebang run failed: rc={r_run.returncode} out={r_run.stdout!r} err={r_run.stderr!r}")
        r_chk = run_pipe([GODEL, "check", "--no-cache", str(script)], cwd=tdp)
        check(r_chk.returncode == 0, f"shebang check failed: {r_chk.stderr!r}")

        # Line numbers preserved after shebang line 1!
        bad_script = tdp / "bad_shebang.gl"
        bad_script.write_text(
            "#!/usr/bin/env -S godel run\n"
            "module bad_sb\n"
            "fn f() -> u64 = \"oops\"\n",
            encoding="utf-8",
        )
        r_err = run_pipe([GODEL, "check", "--no-cache", str(bad_script)], cwd=tdp)
        err_txt = strip_ansi(r_err.stderr.decode("utf-8", "replace"))
        check(r_err.returncode == 1 and ":3:" in err_txt, f"shebang did not preserve line 3 in error: {err_txt!r}")

        # Direct executable invocation via `#!/usr/bin/env -S godel run` with godel on PATH
        sb_bin = tdp / "sbbin"
        sb_bin.mkdir()
        os.symlink(GODEL, sb_bin / "godel")
        env_sb = os.environ.copy()
        env_sb["PATH"] = f"{sb_bin}:{env_sb.get('PATH', '/usr/bin:/bin')}"
        if not GODEL_HAS_ADJACENT_SYSROOT:
            env_sb.setdefault("GODEL_ROOT", str(ROOT))
        r_exec = run_pipe([str(script)], cwd=tdp, env=env_sb)
        check(r_exec.returncode == 0 and r_exec.stdout == b"SHEBANG_OK\n",
              f"direct shebang exec failed: rc={r_exec.returncode} out={r_exec.stdout!r} err={r_exec.stderr!r}")

        # Shell completions
        for sh, marker in [("bash", "complete -F _godel_completions godel"), ("zsh", "#compdef godel"), ("fish", "complete -c godel")]:
            rc_sh = run_pipe([GODEL, "completions", sh])
            txt = rc_sh.stdout.decode("utf-8", "replace")
            check(rc_sh.returncode == 0 and rc_sh.stderr == b"" and marker in txt,
                  f"completions {sh} failed: rc={rc_sh.returncode} err={rc_sh.stderr!r}")
        r_bad_sh = run_pipe([GODEL, "completions", "powershell"])
        check(r_bad_sh.returncode == 2, f"completions powershell expected rc=2, got {r_bad_sh.returncode}")

    print("  [PASS] executable `#!` shebang scripts (line-preserving) & `godel completions bash|zsh|fish`")


def main():
    print(f"=== DX_1/2/3 CLI, Lexopt, Sysroot & Pkg Suite ({GODEL}) ===")
    test_sysroot_path_symlink_and_standalone()
    test_safe_default_build_output()
    test_lexopt_flags_version_help_and_check_prove()
    test_new_init_and_subdir_workspaces()
    test_shebang_scripts_and_completions()
    print("=== ALL DX_1/2/3 CLI/LEXOPT/SYSROOT/PKG TESTS PASSED ===")


if __name__ == "__main__":
    main()
