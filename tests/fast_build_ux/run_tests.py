#!/usr/bin/env python3
"""End-to-end test suite for Fast-Build UX (FB_1):
1. `< 30 ms` warm bare `godel build`, `godel build -p godelc`, `godel build --workspace`,
   and single-file `godel build godelc/cli/godel.gl -o ...`.
2. Instant cache invalidation on 1-byte same-size source edit, deleted output binary,
   and flag changes (`--unchecked`, `--target`).
3. Real `pty.openpty()` TTY progress bar showing real module counts (`> 100`, NEVER stuck at `2/3`),
   permanent Cargo-style `Compiling <pkg> v0.1.0 (<N> modules)` lines, and multi-phase progress
   (`parsing`, `elaborating`, `optimizing Lin IR`), plus clean non-TTY pipe output & silent `-q`/`godelc`.
4. Deliverable 3 soundness: `front_check_unchecked_decls` eliminates redundant full-program
   re-elaboration while still catching type & ownership/move errors in unused entry-file functions.
5. Formal verification & lint hygiene on `tests/fast_build_ux/hello_fast.gl`.

Usage: python3 tests/fast_build_ux/run_tests.py [./bin/godel]
"""

import os
import pty
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "bin", "godel"))
HERE = os.path.dirname(os.path.abspath(__file__))
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def check(cond, msg):
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run_pipe(args, cwd=ROOT, env=None):
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e["GODEL_ROOT"] = ROOT
    if env:
        e.update(env)
    return subprocess.run(
        [GODEL] + args,
        cwd=cwd,
        env=e,
        capture_output=True,
        text=True,
    )


def run_pty(args, cwd=ROOT, env=None):
    e = os.environ.copy()
    e.pop("NO_COLOR", None)
    e["TERM"] = "xterm-256color"
    e["GODEL_ROOT"] = ROOT
    if env:
        e.update(env)
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen(
            [GODEL] + args,
            cwd=cwd,
            env=e,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        chunks = []
        while True:
            try:
                data = os.read(master, 4096)
                if not data:
                    break
                chunks.append(data)
            except OSError:
                break
        rc = proc.wait()
        return rc, b"".join(chunks).decode("utf-8", "replace")
    finally:
        os.close(master)


def time_cmd_ms(args, cwd=ROOT):
    t0 = time.perf_counter()
    r = run_pipe(args, cwd=cwd)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return r, dt_ms


def create_synthetic_workspace(td):
    with open(os.path.join(td, "Godel.toml"), "w") as f:
        f.write('[workspace]\nmembers = ["corelib", "app"]\n')
    os.makedirs(os.path.join(td, "corelib", "src"), exist_ok=True)
    with open(os.path.join(td, "corelib", "Godel.toml"), "w") as f:
        f.write(
            '[package]\nname = "corelib"\nversion = "0.1.0"\n\n'
            '[lib]\npath = "src/corelib.gl"\n'
        )
    with open(os.path.join(td, "corelib", "src", "corelib.gl"), "w") as f:
        f.write(
            "module corelib\n\n"
            "fn magic_val() -> u32 {\n"
            "  42\n"
            "}\n\n"
            "fn add_checked(a: u32, b: u32) -> u32\n"
            "  requires a < 1000\n"
            "{\n"
            "  a + b\n"
            "}\n"
        )
    os.makedirs(os.path.join(td, "app", "src"), exist_ok=True)
    with open(os.path.join(td, "app", "Godel.toml"), "w") as f:
        f.write(
            '[package]\nname = "app"\nversion = "0.1.0"\n\n'
            '[[bin]]\nname = "myapp"\npath = "src/main.gl"\n\n'
            '[dependencies]\ncorelib = { path = "../corelib" }\n'
        )
    with open(os.path.join(td, "app", "src", "main.gl"), "w") as f:
        f.write(
            "module app\n"
            "import std.io\n"
            "import corelib\n\n"
            "fn main() ! IO {\n"
            "  let k = arg_count() as u32\n"
            "  let v = add_checked(magic_val(), k)\n"
            "  if v == 42 + k {\n"
            '    print_str("VAL_42\\n")\n'
            "  } else {\n"
            '    print_str("VAL_99\\n")\n'
            "  }\n"
            "}\n"
        )


def test_hello_fast_prove_and_lint():
    gl = os.path.join(HERE, "hello_fast.gl")
    r_fmt = run_pipe(["fmt", "--check", gl])
    check(r_fmt.returncode == 0, f"fmt --check hello_fast.gl failed: {r_fmt.stderr}")
    r_lint = run_pipe(["lint", "--strict", gl])
    check(r_lint.returncode == 0, f"lint --strict hello_fast.gl failed: {r_lint.stderr}")
    r_prv = run_pipe(["prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", gl])
    check(r_prv.returncode == 0, f"prove hello_fast.gl failed:\n{r_prv.stdout}\n{r_prv.stderr}")
    print("  [PASS] tests/fast_build_ux/hello_fast.gl fmt + lint --strict + prove 100%")


def test_warm_invalidation_and_flags():
    with tempfile.TemporaryDirectory(prefix="godel-fb1-inval-") as td:
        create_synthetic_workspace(td)
        out_bin = os.path.join(td, "target", "debug", "myapp")

        # 1. Cold bare `godel build`
        r_cold = run_pipe(["build"], cwd=td)
        check(r_cold.returncode == 0, f"cold workspace build failed:\n{r_cold.stdout}\n{r_cold.stderr}")
        check("\r" not in r_cold.stdout and "\x1b[2K" not in r_cold.stdout, f"pipe output had TTY escapes: {r_cold.stdout!r}")
        check(os.path.isfile(out_bin), f"missing {out_bin}")
        r_run = subprocess.run([out_bin], capture_output=True, text=True)
        check(r_run.returncode == 0 and r_run.stdout.strip() == "VAL_42", f"expected VAL_42, got {r_run.stdout!r}")

        # 2. Warm bare `godel build` -> fast < 30 ms cache hit
        r_warm, dt_warm = time_cmd_ms(["build"], cwd=td)
        check(r_warm.returncode == 0, f"warm workspace build failed: {r_warm.stderr}")
        check("cached" in r_warm.stdout, f"expected cached in warm build output: {r_warm.stdout!r}")
        check(dt_warm < 30.0, f"warm synthetic workspace build took {dt_warm:.1f} ms (expected < 30 ms)")

        # 3. Deleted output binary MUST immediately invalidate cache & restore binary!
        os.remove(out_bin)
        check(not os.path.exists(out_bin), "out_bin should be deleted")
        r_del = run_pipe(["build"], cwd=td)
        check(r_del.returncode == 0, f"rebuild after delete failed: {r_del.stderr}")
        check(os.path.isfile(out_bin), "deleted output binary MUST be recreated on rebuild!")
        r_run2 = subprocess.run([out_bin], capture_output=True, text=True)
        check(r_run2.returncode == 0 and r_run2.stdout.strip() == "VAL_42", f"restored bin failed: {r_run2.stdout!r}")

        # 4. 1-byte same-size edit in transitive dep (`corelib`) MUST immediately invalidate!
        lib_gl = os.path.join(td, "corelib", "src", "corelib.gl")
        orig = open(lib_gl).read()
        mut = orig.replace("42", "99")
        check(len(orig) == len(mut), "edit must be same byte length")
        open(lib_gl, "w").write(mut)
        r_edit = run_pipe(["build"], cwd=td)
        check(r_edit.returncode == 0, f"rebuild after 1-byte edit failed: {r_edit.stderr}")
        r_run3 = subprocess.run([out_bin], capture_output=True, text=True)
        check(r_run3.returncode == 0 and r_run3.stdout.strip() == "VAL_99", f"1-byte edit did NOT invalidate cache! got {r_run3.stdout!r}")

        # 5. Flag changes (`--unchecked`, `--target`) MUST invalidate cache & produce distinct artifacts!
        checked_bytes = open(out_bin, "rb").read()
        r_unc = run_pipe(["build", "--unchecked"], cwd=td)
        check(r_unc.returncode == 0, f"build --unchecked failed: {r_unc.stderr}")
        unchecked_bytes = open(out_bin, "rb").read()
        check(unchecked_bytes != checked_bytes, "build --unchecked MUST overwrite checked binary with unchecked artifact!")
        r_unc_warm, dt_unc = time_cmd_ms(["build", "--unchecked"], cwd=td)
        check(r_unc_warm.returncode == 0 and "cached" in r_unc_warm.stdout, f"second --unchecked build should cache: {r_unc_warm.stdout!r}")
        check(dt_unc < 30.0, f"warm --unchecked build took {dt_unc:.1f} ms (expected < 30 ms)")
        # Switching back to checked at the same path MUST invalidate the unchecked binary!
        r_chk_back = run_pipe(["build"], cwd=td)
        check(r_chk_back.returncode == 0, f"switch back to checked build failed: {r_chk_back.stderr}")
        check(open(out_bin, "rb").read() == checked_bytes, "switching back to checked MUST restore checked binary!")

        # Cross-target build (`--target x86_64-linux`) to same single-file dest invalidates host binary
        single_out = os.path.join(td, "single_bin")
        hello_gl = os.path.join(HERE, "hello_fast.gl")
        r_s1 = run_pipe(["build", hello_gl, "-o", single_out], cwd=td)
        check(r_s1.returncode == 0 and os.path.isfile(single_out), f"single-file build failed: {r_s1.stderr}")
        hdr_host = open(single_out, "rb").read(20)
        r_s2, dt_s2 = time_cmd_ms(["build", hello_gl, "-o", single_out], cwd=td)
        check(r_s2.returncode == 0 and "cached" in r_s2.stdout and dt_s2 < 30.0, f"warm single-file build failed/slow ({dt_s2:.1f} ms): {r_s2.stdout!r}")
        r_x64 = run_pipe(["build", "--target", "x86_64-linux", hello_gl, "-o", single_out], cwd=td)
        check(r_x64.returncode == 0, f"x86_64 target build failed: {r_x64.stderr}")
        hdr_x64 = open(single_out, "rb").read(20)
        check(hdr_x64[18:20] == b"\x3e\x00", f"expected EM_X86_64 (0x3e) ELF header after --target change, got {hdr_x64[18:20]!r}")
        # Switching back to host target at same path must NOT falsely hit stale host GDEP entry!
        r_back = run_pipe(["build", hello_gl, "-o", single_out], cwd=td)
        check(r_back.returncode == 0, f"switch back to host target failed: {r_back.stderr}")
        hdr_back = open(single_out, "rb").read(20)
        check(hdr_back == hdr_host, f"switching back to host target must overwrite x86_64 artifact!")
        r_run_back = subprocess.run([single_out], capture_output=True, text=True)
        check(r_run_back.returncode == 0 and r_run_back.stdout.strip() == "FAST_BUILD_OK_230", r_run_back.stdout)

        # 6. `godelc` symlink & `-q` remain completely silent on warm hits too!
        r_q = run_pipe(["build", "-q"], cwd=td)
        check(r_q.returncode == 0 and r_q.stdout == "" and r_q.stderr == "", f"-q warm build not silent: {r_q.stdout!r} {r_q.stderr!r}")
        gc_link = os.path.join(td, "godelc")
        os.symlink(GODEL, gc_link)
        r_gc = subprocess.run(
            [gc_link, "build"],
            cwd=td,
            env={**os.environ, "GODEL_ROOT": ROOT},
            capture_output=True,
            text=True,
        )
        check(r_gc.returncode == 0 and r_gc.stdout == "" and r_gc.stderr == "", f"godelc warm build not silent: {r_gc.stdout!r} {r_gc.stderr!r}")

    print(f"  [PASS] warm cache ({dt_warm:.1f} ms ws, {dt_s2:.1f} ms single) + delete/1-byte-edit/flag invalidation + -q/godelc silence")


def test_unchecked_decl_soundness():
    with tempfile.TemporaryDirectory(prefix="godel-fb1-unchk-") as td:
        # Valid unused helper builds & runs cleanly
        ok_out = os.path.join(td, "hello_fast_bin")
        r_ok = run_pipe(["build", "--no-cache", os.path.join(HERE, "hello_fast.gl"), "-o", ok_out])
        check(r_ok.returncode == 0, f"valid unused helper build failed: {r_ok.stderr}")
        r_run = subprocess.run([ok_out], capture_output=True, text=True)
        check(r_run.returncode == 0 and r_run.stdout.strip() == "FAST_BUILD_OK_230", r_run.stdout)

        # Broken unused helper (type error) MUST fail build
        bad_ty = os.path.join(td, "bad_unused_type.gl")
        open(bad_ty, "w").write(
            "module bad_unused_type\n"
            "import std.io\n\n"
            "fn dead_bad_type(x: u32) -> bool {\n"
            "  x + 1\n"
            "}\n\n"
            "fn main() ! IO {\n"
            '  print_str("ok\\n")\n'
            "}\n"
        )
        r_bt = run_pipe(["build", "--no-cache", bad_ty, "-o", os.path.join(td, "bt_bin")])
        check(r_bt.returncode != 0, "unused helper with type error MUST fail build!")

        # Broken unused helper (use-after-move error caught by ANF passes) MUST fail build
        bad_mv = os.path.join(td, "bad_unused_move.gl")
        open(bad_mv, "w").write(
            "module bad_unused_move\n"
            "import std.io\n\n"
            "fn dead_bad_move(own v: Vec<u32>) -> usize {\n"
            "  let a = v\n"
            "  let b = v\n"
            "  a.len + b.len\n"
            "}\n\n"
            "fn main() ! IO {\n"
            '  print_str("ok\\n")\n'
            "}\n"
        )
        r_bm = run_pipe(["build", "--no-cache", bad_mv, "-o", os.path.join(td, "bm_bin")])
        check(r_bm.returncode != 0, "unused helper with move error MUST fail build!")

    print("  [PASS] front_check_unchecked_decls preserves type & move checking on unused entry-file fns")


def test_repo_pty_progress_and_warm_speed():
    target_dir = os.path.join(ROOT, "target")
    had_target = os.path.exists(target_dir)
    try:
        with tempfile.TemporaryDirectory(prefix="godel-fb1-repo-") as td:
            out_dir = os.path.join(td, "out")
            os.makedirs(out_dir, exist_ok=True)

            # 1. Real PTY cold workspace build (`godel build --no-cache --out-dir ...`)
            #    Must show smooth multi-phase progress with real module counts (> 100), NEVER stuck at `2/3`!
            rc, raw = run_pty(["build", "--no-cache", "--out-dir", out_dir], cwd=ROOT)
            plain = strip_ansi(raw)
            check(rc == 0, f"PTY repo workspace build failed rc={rc}:\n{plain}")
            check("\r\x1b[2K" in raw, f"expected transient \\r\\x1b[2K bar in PTY output")
            check("Building [" in plain, f"expected Building [...] progress bar in PTY output:\n{plain}")
            check("Compiling godelc v0.1.0 (" in plain, f"expected permanent Compiling godelc status line:\n{plain}")
            check("Finished checked target(s)" in plain, f"expected Finished summary:\n{plain}")

            # Parse all `done/total` progress fractions from `Building [...] done/total`
            fracs = re.findall(r"Building \[[^\]]+\]\s+(\d+)/(\d+)", plain)
            check(len(fracs) >= 5, f"expected smooth multi-phase progress updates (>=5), got {len(fracs)}: {fracs[:10]}")
            totals = [int(t) for _, t in fracs]
            max_total = max(totals)
            check(max_total > 100, f"expected real workspace module total > 100, got max_total={max_total} ({fracs[:10]})")
            check(("2", "3") not in fracs and all(t > 100 for t in totals), f"progress bar MUST NEVER show frozen 2/3! got fracs={fracs[:10]}")

            # Verify multiple build phases appeared in the bar
            phases_seen = [p for p in ["parsing", "elaborating", "lowering ANF", "lowering Lin IR", "optimizing Lin IR"] if p in plain]
            check(len(phases_seen) >= 3, f"expected >= 3 live build phases in PTY bar, saw {phases_seen}")

            # Verify built binary exists and works
            built_godel = os.path.join(out_dir, "godel")
            check(os.path.isfile(built_godel), f"missing {built_godel}")

            # 2. Warm bare `godel build` (zero args!) -> MUST complete in < 30 ms!
            r_prime = run_pipe(["build"], cwd=ROOT)
            check(r_prime.returncode == 0, f"priming bare repo `godel build` failed: {r_prime.stderr}")
            times_ws = []
            for _ in range(3):
                r_w, dt = time_cmd_ms(["build"], cwd=ROOT)
                check(r_w.returncode == 0, f"warm bare repo build failed: {r_w.stderr}")
                check("cached" in r_w.stdout, f"expected cached on warm repo build: {r_w.stdout!r}")
                times_ws.append(dt)
            med_ws = sorted(times_ws)[1]
            check(med_ws < 30.0, f"warm bare repo `godel build` median={med_ws:.1f} ms (expected < 30 ms, runs={times_ws})")

            # 3. Warm `godel build -p godelc` -> < 30 ms!
            r_p_cold = run_pipe(["build", "-p", "godelc"], cwd=ROOT)
            check(r_p_cold.returncode == 0, f"build -p godelc failed: {r_p_cold.stderr}")
            times_p = []
            for _ in range(3):
                r_pw, dt = time_cmd_ms(["build", "-p", "godelc"], cwd=ROOT)
                check(r_pw.returncode == 0 and "cached" in r_pw.stdout, f"warm -p godelc failed: {r_pw.stdout!r} {r_pw.stderr!r}")
                times_p.append(dt)
            med_p = sorted(times_p)[1]
            check(med_p < 30.0, f"warm `godel build -p godelc` median={med_p:.1f} ms (expected < 30 ms, runs={times_p})")

            # 4. Warm `godel build --workspace` -> < 30 ms!
            r_ws_w, dt_wsw = time_cmd_ms(["build", "--workspace"], cwd=ROOT)
            check(r_ws_w.returncode == 0 and "cached" in r_ws_w.stdout, f"warm --workspace failed: {r_ws_w.stdout!r}")
            check(dt_wsw < 30.0, f"warm `godel build --workspace` took {dt_wsw:.1f} ms (expected < 30 ms)")

            # 5. Warm single-file `godel build godelc/cli/godel.gl -o ...` -> < 30 ms!
            single_godel = os.path.join(td, "godel_single")
            r_sf1 = run_pipe(["build", "godelc/cli/godel.gl", "-o", single_godel], cwd=ROOT)
            check(r_sf1.returncode == 0 and os.path.isfile(single_godel), f"single-file godel build failed: {r_sf1.stderr}")
            times_sf = []
            for _ in range(3):
                r_sfw, dt = time_cmd_ms(["build", "godelc/cli/godel.gl", "-o", single_godel], cwd=ROOT)
                check(r_sfw.returncode == 0 and "cached" in r_sfw.stdout, f"warm single-file godel build failed: {r_sfw.stdout!r}")
                times_sf.append(dt)
            med_sf = sorted(times_sf)[1]
            check(med_sf < 30.0, f"warm single-file `godel build godelc/cli/godel.gl` median={med_sf:.1f} ms (expected < 30 ms, runs={times_sf})")

        print(
            f"  [PASS] repo PTY bar (max_total={max_total}, {len(fracs)} updates, phases={phases_seen}, 0x '2/3') "
            f"& warm speed (ws={med_ws:.1f} ms, -p={med_p:.1f} ms, --workspace={dt_wsw:.1f} ms, single={med_sf:.1f} ms)"
        )
    finally:
        if not had_target and os.path.exists(target_dir):
            shutil.rmtree(target_dir, ignore_errors=True)


def main():
    print(f"=== Fast-Build UX Suite (FB_1) ({GODEL}) ===")
    test_hello_fast_prove_and_lint()
    test_warm_invalidation_and_flags()
    test_unchecked_decl_soundness()
    test_repo_pty_progress_and_warm_speed()
    print("=== ALL FAST-BUILD UX TESTS PASSED ===")


if __name__ == "__main__":
    main()
