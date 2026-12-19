#!/usr/bin/env python3
"""End-to-end verification suite for R2_TRACK_D_SYSROOT_DOC_STD:

1. Living ```gl``` & ```godel``` doc-tests (`godel doc --check README.md`, fence
   attributes `ignore`/`no_run`/`compile_fail`, `<!-- godel-check: skip -->`,
   non-Godel `glsl` non-match, failure diagnostics, and `GODEL_TARGET_DIR` cache routing).
2. Full standalone sysroot discovery via installed layout (`<root>/bin/godel` +
   `<root>/std/*.gl` + `<root>/godelc/codegen/rt.gl`) and `$GODEL_HOME` / `$GODEL_ROOT`,
   with NO repo in CWD/ancestors and ZERO `/tmp/godel-sysroot-*` extraction:
   - compiles & runs `import std.fs`, `import std.path`, `import std.hint`, `import std.hashmap`, `import std.json`
   - runs `godel bench` standalone
   - runs `godel init` and verifies canonical `build.gl` (not legacy `Godel.toml`/`godel.toml`)
   - runs `godel doc --check README.md` standalone (`>= 2 doc-tests passed`)
3. Workspace `godel fmt` (`fmt_discover_workspace_files`) inside a `Godel.toml` package/workspace.
4. Stdlib standalone & DX_4 64-bit overflow hygiene (`std/slice.gl`, `std/gzip.gl`, `std/prelude.gl`).

Usage:
  python3 tests/r2_cli_sysroot_doc/run_tests.py [PATH_TO_GODEL_BIN]
"""

from __future__ import annotations

import glob
import os
import re
import shutil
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
ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def strip_ansi(s: str) -> str:
    return ANSI_RE.sub("", s)


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"FAIL: {msg}")


def run(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> tuple[subprocess.CompletedProcess[str], float]:
    t0 = time.perf_counter()
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return res, (time.perf_counter() - t0) * 1000.0


def make_clean_env(tmp_dir: Path, bin_dir: Path) -> dict[str, str]:
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_dir / "home"),
        "TMPDIR": str(tmp_dir / "tmp"),
        "NO_COLOR": "1",
    }
    (tmp_dir / "home").mkdir(parents=True, exist_ok=True)
    (tmp_dir / "tmp").mkdir(parents=True, exist_ok=True)
    return env


def install_standalone_layout(inst_root: Path) -> Path:
    """Create a standalone installed layout (`<root>/bin/godel`, `<root>/std/`, `<root>/godelc/codegen/rt.gl`)."""
    bin_dir = inst_root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    solo = bin_dir / "godel"
    shutil.copy2(GODEL, solo)
    os.chmod(solo, 0o755)
    shutil.copytree(ROOT / "std", inst_root / "std", ignore=shutil.ignore_patterns("Godel.toml"))
    rt_dst = inst_root / "godelc" / "codegen" / "rt.gl"
    rt_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "godelc" / "codegen" / "rt.gl", rt_dst)
    return solo


def test_standalone_sysroot_and_cli() -> None:
    print("[1/4] Testing standalone installed sysroot layout (`<root>/bin/godel` + `std/` + `rt.gl`) & `$GODEL_HOME`/`$GODEL_ROOT`...")
    expected_std_count = len(glob.glob(str(ROOT / "std" / "*.gl")))
    check(expected_std_count >= 150, f"expected >= 150 std/*.gl in repo, got {expected_std_count}")

    with tempfile.TemporaryDirectory(prefix="godel-r2-standalone-") as td:
        tdp = Path(td)
        inst_root = tdp / "installed_godel"
        work_dir = tdp / "empty_work"
        work_dir.mkdir()
        solo = install_standalone_layout(inst_root)
        env = make_clean_env(tdp, inst_root / "bin")

        # 1a. `godel init` creates canonical `build.gl` (NOT legacy `Godel.toml`/`godel.toml`)
        r_init, _ = run([str(solo), "init", "hello_solo"], cwd=work_dir, env=env)
        check(r_init.returncode == 0, f"standalone init failed: {r_init.stdout}\n{r_init.stderr}")
        pkg = work_dir / "hello_solo"
        check((pkg / "build.gl").is_file(), "standalone `godel init` did not create canonical `build.gl`")
        check(not (pkg / "Godel.toml").exists() and not (pkg / "godel.toml").exists(), "standalone `godel init` unexpectedly created legacy `Godel.toml`/`godel.toml`")
        for sub in [["fmt", "--check"], ["lint", "--strict"], ["check", "--no-cache"], ["test", "--no-cache"], ["prove", "--no-cache"]]:
            r_s, _ = run([str(solo), *sub], cwd=pkg, env=env)
            check(r_s.returncode == 0, f"standalone {sub} failed: {r_s.stdout}\n{r_s.stderr}")

        # 1b. Verify NO legacy `/tmp/godel-sysroot-*` LZSS extraction dir is created
        sysroot_dirs = list((tdp / "tmp").glob("godel-sysroot-*"))
        check(len(sysroot_dirs) == 0, f"unexpected legacy embedded sysroot extraction dir(s): {sysroot_dirs}")
        installed_std = list((inst_root / "std").glob("*.gl"))
        check(
            len(installed_std) == expected_std_count,
            f"expected {expected_std_count} installed std/*.gl files, found {len(installed_std)}",
        )
        check((inst_root / "godelc" / "codegen" / "rt.gl").is_file(), "missing installed rt.gl")

        # 1c. Standalone imports of non-core std modules: std.fs, std.path, std.hint, std.hashmap, std.json
        prog = work_dir / "use_std_mods.gl"
        prog.write_text(
            "module use_std_mods\n"
            "import std.fs\n"
            "import std.path\n"
            "import std.hint\n"
            "import std.hashmap\n"
            "import std.json\n"
            "\n"
            "fn main() ! {IO, Alloc} {\n"
            "  let ok_j = match Json.parse(b\"{\\\"k\\\":42}\") {\n"
            "    Ok(_) => true\n"
            "    Err(_) => false\n"
            "  }\n"
            "  let ok_fs = Fs.path_exists(b\".\")\n"
            "  let ok_path = match Path.file_name(b\"/a/b/demo.gl\") {\n"
            "    Some(nm) => nm.len == 7\n"
            "    None => false\n"
            "  }\n"
            "  let _ = black_box(42)\n"
            "  var hm: HashMap<u64, u64> = HashMap.new()\n"
            "  let _ = HashMap.insert(&hm, 7, 99)\n"
            "  let got = match HashMap.get(hm, 7) {\n"
            "    Some(v) => v\n"
            "    None => 0\n"
            "  }\n"
            "  if ok_j and ok_fs and ok_path and got == 99 {\n"
            "    println(\"STANDALONE_STD_OK\")\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        out_bin = work_dir / "use_std_mods"
        r_bld, _ = run([str(solo), "build", "--no-cache", str(prog), "-o", str(out_bin)], cwd=work_dir, env=env)
        check(
            r_bld.returncode == 0 and out_bin.is_file(),
            f"standalone std.fs/path/hint/hashmap/json build failed:\nOUT:\n{r_bld.stdout}\nERR:\n{r_bld.stderr}",
        )
        r_run, _ = run([str(out_bin)], cwd=work_dir, env=env)
        check(
            r_run.returncode == 0 and "STANDALONE_STD_OK" in r_run.stdout,
            f"standalone std.fs/path/hint/hashmap/json exec failed:\nOUT:\n{r_run.stdout}\nERR:\n{r_run.stderr}",
        )

        # 1d. Standalone `godel bench` (previously failed because std.hint was missing!)
        bench_gl = work_dir / "micro_bench.gl"
        bench_gl.write_text(
            "module micro_bench\n"
            "import std.hint\n"
            "\n"
            "@[bench]\n"
            "fn bench_add() -> u64 {\n"
            "  var acc: u64 = 0\n"
            "  for i in 0..64 {\n"
            "    acc = acc +% black_box(i as u64)\n"
            "  }\n"
            "  acc\n"
            "}\n",
            encoding="utf-8",
        )
        r_bench, _ = run([str(solo), "bench", "--time-ms", "30", "--warmup-ms", "10", str(bench_gl)], cwd=work_dir, env=env)
        check(
            r_bench.returncode == 0 and "bench_add" in r_bench.stdout,
            f"standalone `godel bench` failed:\nOUT:\n{r_bench.stdout}\nERR:\n{r_bench.stderr}",
        )

        # 1e. Standalone `godel doc --check README.md`
        readme_copy = work_dir / "README.md"
        shutil.copy2(ROOT / "README.md", readme_copy)
        r_doc, _ = run([str(solo), "doc", "--check", "-v", str(readme_copy)], cwd=work_dir, env=env)
        out_doc = strip_ansi(r_doc.stdout)
        check(
            r_doc.returncode == 0 and "2 doc-tests passed" in out_doc,
            f"standalone `godel doc --check README.md` failed:\nOUT:\n{out_doc}\nERR:\n{r_doc.stderr}",
        )
        # 1f. Detached binary discovers sysroot via `$GODEL_HOME` and `$GODEL_ROOT`
        detached_dir = tdp / "detached_bin"
        detached_dir.mkdir()
        detached = detached_dir / "godel_detached"
        shutil.copy2(GODEL, detached)
        os.chmod(detached, 0o755)
        for env_var in ("GODEL_HOME", "GODEL_ROOT"):
            det_env = make_clean_env(tdp, detached_dir)
            det_env[env_var] = str(inst_root)
            r_det, _ = run([str(detached), "check", "--no-cache", str(prog)], cwd=work_dir, env=det_env)
            check(
                r_det.returncode == 0,
                f"detached binary via ${env_var} failed:\nOUT:\n{r_det.stdout}\nERR:\n{r_det.stderr}",
            )

        print(f"  [PASS] standalone installed sysroot ({len(installed_std)} std/*.gl, 0 tmp extraction), GODEL_HOME/GODEL_ROOT, init=build.gl, bench, doc --check README.md")


def test_living_gl_doc_tests_and_cache_root() -> None:
    print("[2/4] Testing living ```gl``` doc-tests, fence attributes, skip comments, & GODEL_TARGET_DIR...")
    with tempfile.TemporaryDirectory(prefix="godel-r2-doc-") as td:
        tdp = Path(td)
        tdir = tdp / "custom_target"
        env = os.environ.copy()
        env["GODEL_ROOT"] = str(ROOT)
        env["GODEL_TARGET_DIR"] = str(tdir)
        env["NO_COLOR"] = "1"

        md = tdp / "living.md"
        md.write_text(
            "# Living Doc Tests\n\n"
            "```gl\n"
            "fn dbl(x: u64) -> u64 = x *% 2\n"
            "test \"dbl works\" { assert(dbl(21) == 42) }\n"
            "```\n\n"
            "```gl no_run\n"
            "fn typed_only(x: u32) -> u32 = x +% 1\n"
            "```\n\n"
            "```gl compile_fail\n"
            "fn bad_type() -> u32 = \"not_a_u32\"\n"
            "```\n\n"
            "```gl ignore\n"
            "this is intentionally skipped by fence attr\n"
            "```\n\n"
            "<!-- godel-check: skip (skipped by HTML comment) -->\n"
            "```gl\n"
            "this is intentionally skipped by HTML comment\n"
            "```\n\n"
            "```godel\n"
            "test \"legacy godel fence\" { assert(2 + 2 == 4) }\n"
            "```\n\n"
            "```glsl\n"
            "void main() { gl_FragColor = vec4(1.0); }\n"
            "```\n",
            encoding="utf-8",
        )
        r_ok, _ = run([str(GODEL), "doc", "--check", "-v", str(md)], cwd=tdp, env=env)
        out_ok = strip_ansi(r_ok.stdout)
        check(
            r_ok.returncode == 0 and "4 doc-tests passed" in out_ok and "2 skipped" in out_ok,
            f"living.md unexpected result:\nOUT:\n{out_ok}\nERR:\n{r_ok.stderr}",
        )
        # Verify cache went to GODEL_TARGET_DIR/cache/doc, NOT .godel-cache/doc
        check((tdir / "cache" / "doc").is_dir() and any((tdir / "cache" / "doc").glob("*.gdoc")), "expected doc cache in GODEL_TARGET_DIR/cache/doc")
        check(not (tdp / ".godel-cache").exists(), "unexpected legacy .godel-cache created")

        # Broken ```gl``` block must fail!
        bad_md = tdp / "broken.md"
        bad_md.write_text(
            "# Broken\n\n"
            "```gl\n"
            "test \"fails\" { assert(1 == 2) }\n"
            "```\n",
            encoding="utf-8",
        )
        r_bad, _ = run([str(GODEL), "doc", "--check", str(bad_md)], cwd=tdp, env=env)
        check(r_bad.returncode != 0, f"expected broken ```gl``` block to fail, got rc=0:\n{r_bad.stdout}")

        # Verify repo README.md directly
        r_rm, _ = run([str(GODEL), "doc", "--check", "README.md"], cwd=ROOT, env=env)
        out_rm = strip_ansi(r_rm.stdout)
        check(
            r_rm.returncode == 0 and "2 doc-tests passed" in out_rm,
            f"repo README.md doc --check failed:\nOUT:\n{out_rm}\nERR:\n{r_rm.stderr}",
        )
        print("  [PASS] ```gl``` + ```godel``` doc-tests (4 passed, 2 skipped, glsl ignored, README.md 2/2, GODEL_TARGET_DIR cache)")


def test_workspace_fmt() -> None:
    print("[3/4] Testing workspace `godel fmt` discovery (`Godel.toml`, skipping `target/`)...")
    with tempfile.TemporaryDirectory(prefix="godel-r2-fmt-") as td:
        tdp = Path(td)
        (tdp / "Godel.toml").write_text('[workspace]\nmembers = ["pkg_a", "pkg_b"]\n', encoding="utf-8")
        for nm in ("pkg_a", "pkg_b"):
            (tdp / nm / "src").mkdir(parents=True)
            (tdp / nm / "Godel.toml").write_text(
                f'[package]\nname = "{nm}"\nversion = "0.1.0"\n\n[lib]\npath = "src/lib.gl"\n',
                encoding="utf-8",
            )
            # Deliberately unformatted spacing
            (tdp / nm / "src" / "lib.gl").write_text(f"module {nm}\nfn f(x: u64)->u64=x+%1\n", encoding="utf-8")
        # Garbage file inside target/ must be skipped by fmt!
        (tdp / "target").mkdir()
        (tdp / "target" / "junk.gl").write_text("not valid godel @@@\n", encoding="utf-8")

        env = os.environ.copy()
        env["NO_COLOR"] = "1"
        r_chk1, _ = run([str(GODEL), "fmt", "--check"], cwd=tdp, env=env)
        check(r_chk1.returncode == 1, f"expected fmt --check to detect unformatted files, got rc={r_chk1.returncode}")
        r_w, _ = run([str(GODEL), "fmt", "-w"], cwd=tdp, env=env)
        check(r_w.returncode == 0, f"workspace fmt -w failed: {r_w.stderr}")
        r_chk2, _ = run([str(GODEL), "fmt", "--check"], cwd=tdp, env=env)
        check(r_chk2.returncode == 0, f"workspace fmt --check after -w failed: {r_chk2.stderr}")
        print("  [PASS] workspace `godel fmt --check` & `fmt -w` across multi-member Godel.toml (target/ skipped)")


def test_stdlib_hygiene() -> None:
    print("[4/4] Testing stdlib standalone (`std/slice.gl`) & DX_4 64-bit prove (`std/gzip.gl`, `std/prelude.gl`)...")
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    r_sl, _ = run([str(GODEL), "check", "--no-cache", "std/slice.gl"], cwd=ROOT, env=env)
    check(r_sl.returncode == 0, f"std/slice.gl standalone check failed:\n{r_sl.stderr}")
    r_pr, _ = run([str(GODEL), "prove", "--no-cache", "--jobs", "4", "--strict-slow", "--slow-vc-ms", "500", "std/prelude.gl"], cwd=ROOT, env=env)
    check(r_pr.returncode == 0, f"std/prelude.gl prove failed:\n{r_pr.stderr}")
    r_gz, _ = run([str(GODEL), "prove", "--no-cache", "--jobs", "1", "--strict-slow", "--slow-vc-ms", "500", "std/gzip.gl"], cwd=ROOT, env=env)
    check(r_gz.returncode == 0, f"std/gzip.gl prove failed:\n{r_gz.stderr}")
    print("  [PASS] std/slice.gl check OK, std/prelude.gl & std/gzip.gl 100% proved under DX_4")


def main() -> int:
    test_standalone_sysroot_and_cli()
    test_living_gl_doc_tests_and_cache_root()
    test_workspace_fmt()
    test_stdlib_hygiene()
    print("\nALL 4/4 R2_TRACK_D_SYSROOT_DOC_STD VERIFICATION GATES PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
