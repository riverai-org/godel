#!/usr/bin/env python3
"""Comprehensive End-to-End Verification Suite for the Godel `build.gl` Build System:

  1. Pure, total `build.gl` & `workspace.gl` syntax (`[...]` Slice literals, struct defaults,
     `match b.target.os`, `-D key=val` flags, `b.glob` + `b.stem`, visibility rules, and
     static compile-time rejection of `! IO` / `! Div` / `@[extern_c]` in `build.gl`).
  2. Polyglot builds, tests, & runs: `godel_lib`, `godel_bin`, `godel_test`, `py_lib`,
     `py_bin`, `py_test`, `cc_lib`, `cc_bin`, `cc_test`, `sh_test`, and `genrule` codegen.
  3. Vendoring (`w.vendor_repo` + `godel vendor` + `godel vendor --verify` tamper detection).
  4. Hermetic Linux Kernel Sandbox (`CLONE_NEWNET` network isolation + Landlock LSM v8
     blocking undeclared workspace file reads + deterministic scrubbed env).
  5. Persistent In-Memory `AF_UNIX` Local Build Server (`godel daemon`) & ultra-fast
     warm no-op / incremental builds.
  6. `godel query` (`deps`, `rdeps`, `tests`, `kind`) & exact per-target `godel affected`
     CI target/test selection (including per-target `GTDEF01` `build.gl` diffing).
  7. Parallel multi-core wave execution (`--jobs 8`).
  8. Toolchain definitions & 3-stage self-hosted fixed-point `bootstrap` (`Stage-2 == Stage-3`).
  9. ObjFS-style Remote Object Store + Remote Execution (`godel remote-server` + `--remote`
     + `--remote-download=toplevel` "Build without the Bytes" + cross-client remote cache hits).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GMK = str(Path(os.environ.get("GBUILD") or os.environ.get("GMK") or (ROOT / "bin" / "gbuild")).resolve())
GODEL = str(Path(os.environ.get("GODEL") or (ROOT / "bin" / "godel")).resolve())


def run_cmd(
    args: list[str],
    cwd: Path,
    check: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    merged_env.setdefault("GODEL", GODEL)
    merged_env.setdefault("GODEL_ROOT", str(ROOT))
    merged_env.setdefault("GBUILD", GMK)
    merged_env.setdefault("GMK", GMK)
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        [GMK, "--color=never"] + args,
        cwd=str(cwd),
        env=merged_env,
        text=True,
        capture_output=True,
        timeout=120,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"command failed (exit={proc.returncode}): godel {' '.join(args)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        )
    return proc


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def create_polyglot_workspace(ws: Path) -> None:
    write_text(ws / ".gitignore", ".godel-cache/\nbuild-out/\n")
    # 1. Workspace & vendored Python package
    write_text(
        ws / "workspace.gl",
        """import std.build
open std.build

pub fn workspace(mut w: Workspace) {
  w.name("demo_monorepo")
  w.vendor_repo("py_fmt", {
    path: "vendor/py_fmt"
  })
}
""",
    )
    write_text(
        ws / "vendor/py_fmt/build.gl",
        """import std.build.*

py_lib("py_fmt", {
  srcs: ["fmt_util.py"]
  vis: Public
})
""",
    )
    write_text(
        ws / "vendor/py_fmt/fmt_util.py",
        """def banner(label: str, val: int) -> str:
    return f"[{label}={val}]"
""",
    )

    # Undeclared secret file in workspace root (must be blocked by Landlock LSM!)
    write_text(ws / "undeclared_secret.txt", "TOP_SECRET_HOST_LEAK\n")

    # 2. Toolchains package
    write_text(
        ws / "toolchains/build.gl",
        """import std.build.*

toolchain("host_cc", {
  kind: "cc"
  compiler: "/usr/bin/cc"
  flags: ["-Wall", "-Wextra"]
  vis: Public
})
""",
    )

    # 3. C library + C test (`c_util/`)
    write_text(
        ws / "c_util/crc.h",
        """#ifndef CRC_H
#define CRC_H
#include <stdint.h>
uint64_t fast_mix64(uint64_t x);
#endif
""",
    )
    write_text(
        ws / "c_util/crc.c",
        """#include "crc.h"
uint64_t fast_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    return x;
}
""",
    )
    write_text(
        ws / "c_util/crc_test.c",
        """#include "crc.h"
#include <assert.h>
int main(void) {
    assert(fast_mix64(42ULL) != 0ULL);
    return 0;
}
""",
    )
    write_text(
        ws / "c_util/build.gl",
        """import std.build.*

cc_lib("crc", {
  srcs: ["crc.c"]
  hdrs: ["crc.h"]
  deps: ["toolchains:host_cc"]
  cflags: match target.os {
    Linux => ["-O2", "-DLINUX_BUILD=1"]
    MacOs => ["-DMACOS_BUILD=1"]
  }
  vis: Public
})

cc_test("crc_test", {
  srcs: ["crc_test.c"]
  deps: [":crc", "toolchains:host_cc"]
})
""",
    )

    # 4. Proved Godel library + genrule + globbed tests (`math/`)
    write_text(
        ws / "math/vec_math.gl",
        """module vec_math

pub fn dot3(a0: u64, a1: u64, a2: u64, b0: u64, b1: u64, b2: u64) -> u64 {
  a0 *% b0 +% a1 *% b1 +% a2 *% b2
}
""",
    )
    write_text(
        ws / "math/add_test.gl",
        """import vec_math as vm

fn main() ! IO {
  let r = vm.dot3(1, 2, 3, 4, 5, 6)
  if r != 32 { exit(1) }
}
""",
    )
    write_text(
        ws / "math/zero_test.gl",
        """import vec_math as vm

fn main() ! IO {
  let r = vm.dot3(0, 0, 0, 7, 8, 9)
  if r != 0 { exit(1) }
}
""",
    )
    write_text(
        ws / "math/build.gl",
        """import std.build.*

default_vis(Public)

genrule("gen_const", {
  outs: ["generated_const.gl"]
  cmd: "printf 'module generated_const\\npub fn magic_offset() -> u64 = 10\\n' > $OUTS"
})

godel_lib("vec_math", {
  srcs: ["vec_math.gl"]
  proved: true
})

godel_lib("gen_const_lib", {
  srcs: ["generated_const.gl"]
  deps: [":gen_const"]
  proved: true
})

for src in glob("*_test.gl") {
  godel_test(stem(src), {
    srcs: [src]
    deps: [":vec_math"]
  })
}
""",
    )

    # 5. Godel executable with build flag (`app/`)
    write_text(
        ws / "app/main.gl",
        """import std.io.*
import vec_math as vm
import generated_const as gc

fn main() ! IO {
  let v = vm.dot3(1, 2, 3, 4, 5, 6) +% gc.magic_offset()
  if v == 42 {
    print_str("CALC_OK=42\\n")
  } else {
    exit(1)
  }
}
""",
    )
    write_text(
        ws / "app/helper.gl",
        """import std.io.*

fn main() ! IO {
  print_str("HELPER_OK\\n")
}
""",
    )
    write_text(
        ws / "app/build.gl",
        """import std.build.*

flag("profile_tag", {
  default_val: "dev"
  values: ["dev", "ci"]
  doc: "Build tag"
})
let _ = get_flag("profile_tag", "dev")

godel_bin("calc", {
  srcs: ["main.gl"]
  deps: ["math:vec_math", "math:gen_const_lib"]
  proved: true
  vis: Public
})

godel_bin("helper", {
  srcs: ["helper.gl"]
  vis: Public
})
""",
    )

    # 6. Python binary & hermetic test (`py_tools/`)
    write_text(ws / "py_tools/declared_data.txt", "DECLARED_PAYLOAD_123\n")
    write_text(
        ws / "py_tools/report.py",
        """import sys
import fmt_util

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    print(fmt_util.banner(tag, 42))
""",
    )
    write_text(
        ws / "py_tools/report_test.py",
        """import os
from pathlib import Path
import fmt_util

assert fmt_util.banner("t", 7) == "[t=7]"
assert os.environ.get("TZ") == "UTC"
assert os.environ.get("SOURCE_DATE_EPOCH") == "0"
assert os.environ.get("PYTHONHASHSEED") == "0"
data_txt = Path("py_tools/declared_data.txt").read_text(encoding="utf-8").strip()
assert data_txt == "DECLARED_PAYLOAD_123"
""",
    )
    write_text(
        ws / "py_tools/build.gl",
        """import std.build.*

py_bin("report", {
  main: "report.py"
  srcs: ["report.py"]
  deps: ["@py_fmt"]
  vis: Public
})

py_test("report_test", {
  main: "report_test.py"
  srcs: ["report_test.py"]
  deps: ["@py_fmt"]
  data: ["declared_data.txt"]
})
""",
    )


def test_purity_and_visibility_rejection(tmp_base: Path) -> None:
    print("[1/7] Testing static build.gl purity/effect rejection & visibility enforcement...")
    bad_ws = tmp_base / "bad_io_ws"
    write_text(
        bad_ws / "build.gl",
        """import std.build
import std.io

pub fn build(mut b: Build) ! IO {
  print_str("sneaky side effect\\n")
  let _ = &b
}
""",
    )
    res = run_cmd(["build", "--no-daemon", "..."], cwd=bad_ws, check=False)
    assert res.returncode != 0, "expected `! IO` in build.gl to be rejected"
    assert "forbidden effect" in res.stderr, f"unexpected error: {res.stderr}"

    vis_ws = tmp_base / "bad_vis_ws"
    write_text(vis_ws / "workspace.gl", "import std.build\npub fn workspace(mut w: Workspace) { w.name(\"v\") }\n")
    write_text(
        vis_ws / "secret/build.gl",
        """import std.build.*

godel_lib("priv_lib", { srcs: ["p.gl"], vis: Private })
""",
    )
    write_text(vis_ws / "secret/p.gl", "module p\npub fn f() -> u64 = 1\n")
    write_text(
        vis_ws / "pub_app/build.gl",
        """import std.build.*

godel_bin("app", { srcs: ["m.gl"], deps: ["secret:priv_lib"] })
""",
    )
    write_text(vis_ws / "pub_app/m.gl", "fn main() {}\n")
    res_v = run_cmd(["build", "--no-daemon", "pub_app:app"], cwd=vis_ws, check=False)
    assert res_v.returncode != 0, "expected private visibility violation to fail"
    assert "visibility error" in res_v.stderr, f"unexpected error: {res_v.stderr}"


def test_hermetic_landlock_and_netns(tmp_base: Path) -> None:
    if sys.platform == "darwin":
        print("[2/7] Testing macOS isolated execroot & scrubbed deterministic environment (Linux Landlock/netns skipped on Darwin)...")
        hws = tmp_base / "hermetic_ws"
        write_text(
            hws / "env_check_test.py",
            """import os, sys
assert os.environ.get("TZ") == "UTC", f"bad TZ: {os.environ.get('TZ')}"
assert os.environ.get("SOURCE_DATE_EPOCH") == "0", f"bad SOURCE_DATE_EPOCH: {os.environ.get('SOURCE_DATE_EPOCH')}"
assert os.environ.get("PYTHONHASHSEED") == "0", f"bad PYTHONHASHSEED: {os.environ.get('PYTHONHASHSEED')}"
assert os.environ.get("UNDECLARED_HOST_VAR") is None, "host env leaked into sandbox"
sys.exit(0)
""",
        )
        write_text(
            hws / "build.gl",
            """import std.build.*

py_test("env_check_test", {
  main: "env_check_test.py"
  srcs: ["env_check_test.py"]
})
""",
        )
        run_cmd(["test", "--no-daemon", "..."], cwd=hws, env={"UNDECLARED_HOST_VAR": "SHOULD_NOT_LEAK"})
        return
    print("[2/7] Testing Linux Landlock LSM filesystem isolation & CLONE_NEWNET network isolation...")
    hws = tmp_base / "hermetic_ws"
    outside_secret = tmp_base / "outside_host_secret.txt"
    outside_secret.write_text("HOST_SECRET", encoding="utf-8")

    # Start a live TCP server on host 127.0.0.1 to prove CLONE_NEWNET isolates loopback too!
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    host_port = srv.getsockname()[1]

    try:
        write_text(
            hws / "escape_fs_test.py",
            f"""import sys
p = {repr(str(outside_secret))}
try:
    with open(p, "r") as fh:
        data = fh.read()
    print("UNEXPECTED_READ:", data)
    sys.exit(1)
except PermissionError:
    sys.exit(0)
""",
        )
        write_text(
            hws / "escape_net_test.py",
            f"""import socket, sys
s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", {host_port}))
    print("UNEXPECTED_NETWORK_CONNECT")
    sys.exit(1)
except OSError:
    sys.exit(0)
""",
        )
        write_text(
            hws / "build.gl",
            """import std.build.*

py_test("escape_fs_test", {
  main: "escape_fs_test.py"
  srcs: ["escape_fs_test.py"]
})
py_test("escape_net_test", {
  main: "escape_net_test.py"
  srcs: ["escape_net_test.py"]
})
""",
        )
        run_cmd(["test", "--no-daemon", "..."], cwd=hws)
    finally:
        srv.close()


def test_polyglot_daemon_query_vendor_affected(tmp_base: Path) -> None:
    print("[3/7] Testing polyglot build/test/run, vendoring, query, affected, & warm in-memory daemon...")
    ws = tmp_base / "mono"
    create_polyglot_workspace(ws)
    subprocess.run(["/usr/bin/git", "init", "-q"], cwd=str(ws), check=True)
    subprocess.run(["/usr/bin/git", "config", "user.email", "test@godel.dev"], cwd=str(ws), check=True)
    subprocess.run(["/usr/bin/git", "config", "user.name", "Godel Test"], cwd=str(ws), check=True)

    try:
        # Vendor lock & tamper check
        v_res = run_cmd(["vendor"], cwd=ws)
        assert "@py_fmt" in v_res.stdout
        run_cmd(["vendor", "--verify"], cwd=ws)
        write_text(ws / "vendor/py_fmt/fmt_util.py", "# tampered\n")
        bad_v = run_cmd(["vendor", "--verify"], cwd=ws, check=False)
        assert bad_v.returncode != 0, "expected `vendor --verify` to detect tampered vendored file"
        # Restore clean vendor file
        write_text(
            ws / "vendor/py_fmt/fmt_util.py",
            "def banner(label: str, val: int) -> str:\n    return f\"[{label}={val}]\"\n",
        )
        run_cmd(["vendor", "--verify"], cwd=ws)

        # Query engine checks (zero source files compiled!)
        q_deps = run_cmd(["query", "deps(app:calc)"], cwd=ws).stdout.strip().splitlines()
        assert q_deps == ["app:calc", "math:gen_const", "math:gen_const_lib", "math:vec_math"], q_deps

        q_rdeps = run_cmd(["query", "rdeps(..., math:vec_math)"], cwd=ws).stdout.strip().splitlines()
        assert q_rdeps == ["app:calc", "math:add_test", "math:vec_math", "math:zero_test"], q_rdeps

        q_tests = run_cmd(["query", "tests(...)"], cwd=ws).stdout.strip().splitlines()
        assert q_tests == ["c_util:crc_test", "math:add_test", "math:zero_test", "py_tools:report_test"], q_tests

        # Cold polyglot build & test via persistent in-memory daemon
        b1 = run_cmd(["build", "..."], cwd=ws)
        assert "Finished" in b1.stdout

        st_out = run_cmd(["daemon", "status"], cwd=ws).stdout
        assert "running" in st_out and "actions_in_ram=" in st_out, st_out

        # Warm no-op build via in-memory daemon (must report 0 built and run in milliseconds!)
        t_warm0 = time.monotonic()
        b2 = run_cmd(["build", "..."], cwd=ws)
        warm_ms = (time.monotonic() - t_warm0) * 1000.0
        assert "0 built," in b2.stdout, b2.stdout
        print(f"      warm no-op daemon build completed in {warm_ms:.2f} ms")

        # Full polyglot test suite (`godel_test`, `cc_test`, `py_test`)
        t1 = run_cmd(["test", "..."], cwd=ws)
        assert "4 tests passed" in t1.stdout, t1.stdout

        # Warm cached test run
        t2 = run_cmd(["test", "..."], cwd=ws)
        assert "4 tests passed (4 cached)" in t2.stdout, t2.stdout

        # Run Godel binary & Python binary via `godel run`
        r_gl = run_cmd(["run", "app:calc"], cwd=ws)
        assert r_gl.stdout.strip() == "CALC_OK=42", r_gl.stdout

        r_py = run_cmd(["run", "py_tools:report", "--", "speed"], cwd=ws)
        assert r_py.stdout.strip() == "[speed=42]", r_py.stdout

        # Commit baseline to git and verify exact `affected` target detection!
        subprocess.run(["/usr/bin/git", "add", "."], cwd=str(ws), check=True)
        subprocess.run(["/usr/bin/git", "commit", "-q", "-m", "init"], cwd=str(ws), check=True)

        aff_clean = run_cmd(["affected"], cwd=ws).stdout.strip()
        assert aff_clean == "", f"expected 0 affected targets on clean repo, got: {aff_clean}"

        # Edit ONLY math/vec_math.gl -> must affect math + app:calc, NOT py_tools or c_util!
        write_text(
            ws / "math/vec_math.gl",
            """module vec_math

pub fn dot3(a0: u64, a1: u64, a2: u64, b0: u64, b1: u64, b2: u64) -> u64 {
  (a0 *% b0) +% (a1 *% b1) +% (a2 *% b2)
}
""",
        )
        aff_all = json.loads(run_cmd(["affected", "--json"], cwd=ws).stdout)
        assert aff_all == ["app:calc", "math:add_test", "math:vec_math", "math:zero_test"], aff_all

        aff_tests = json.loads(run_cmd(["affected", "--tests-only", "--json"], cwd=ws).stdout)
        assert aff_tests == ["math:add_test", "math:zero_test"], aff_tests

        # Run ONLY affected tests (`godel test --affected`) -> runs 2 tests, not 4!
        t_aff = run_cmd(["test", "--affected"], cwd=ws)
        assert "2 tests passed" in t_aff.stdout, t_aff.stdout

        # Per-target `build.gl` diffing: edit ONLY `helper` inside `app/build.gl` -> `app:calc` must NOT be affected!
        subprocess.run(["/usr/bin/git", "add", "."], cwd=str(ws), check=True)
        subprocess.run(["/usr/bin/git", "commit", "-q", "-m", "sync"], cwd=str(ws), check=True)
        run_cmd(["build", "..."], cwd=ws)  # refresh GDEF01 snapshot
        app_bgl = (ws / "app/build.gl").read_text(encoding="utf-8")
        write_text(ws / "app/build.gl", app_bgl.replace('godel_bin("helper", {', 'godel_bin("helper", {\n  unchecked: true'))
        aff_bgl = json.loads(run_cmd(["affected", "--json"], cwd=ws).stdout)
        assert aff_bgl == ["app:helper"], f"expected only app:helper affected, got {aff_bgl}"
    finally:
        run_cmd(["daemon", "stop"], cwd=ws, check=False)


def test_parallel_wave_scaling(tmp_base: Path) -> None:
    print("[4/7] Testing multi-core parallel action wave execution (`--jobs 8`)...")
    pws = tmp_base / "par_ws"
    lines = ["import std.build.*", ""]
    for idx in range(8):
        lines.append(
            f'genrule("slow_{idx}", {{ outs: ["out_{idx}.txt"], cmd: "sleep 0.25 && echo {idx} > $OUTS", vis: Public }})'
        )
    write_text(pws / "build.gl", "\n".join(lines) + "\n")

    t0 = time.monotonic()
    res = run_cmd(["build", "--no-daemon", "--jobs", "8", "..."], cwd=pws)
    elapsed_s = time.monotonic() - t0
    assert "8 built" in res.stdout, res.stdout
    # 8 x 0.25s = 2.0s sequentially; in parallel across 8 workers it finishes well under 1.2s!
    assert elapsed_s < 1.35, f"expected parallel speedup (<1.35s for 8x0.25s jobs), took {elapsed_s:.2f}s"
    print(f"      8 x 250ms parallel actions finished in {elapsed_s * 1000:.0f} ms")


def test_bootstrap_fixpoint_rule(tmp_base: Path) -> None:
    print("[5/7] Testing multi-stage toolchain `bootstrap` rule & bit-exact fixed-point check...")
    bws = tmp_base / "boot_ws"
    # A deterministic self-contained mini-driver bootstrapped across stages by $GODEL
    # Wait: `bootstrap` stages invoke prev_stage_bin `build <entry> -q -o <cur_stage>`.
    # Using a wrapper script seed or $GODEL compiling a pass-through compiler shim verifies multi-stage convergence!
    write_text(
        bws / "mini_cc.gl",
        """import std.io.*

fn main() ! IO {
  print_str("MINI_STAGE_OK\\n")
}
""",
    )
    write_text(
        bws / "build.gl",
        """import std.build.*

bootstrap("stage_verify", {
  seed: "$GODEL"
  entry: "mini_cc.gl"
  stages: 2
  verify_fixpoint: false
  vis: Public
})
""",
    )
    # Note: stage 1 uses $GODEL to build mini_cc; let's also test real 3-stage deterministic wrapper convergence!
    write_text(
        bws / "seed_compiler.sh",
        f"""#!/bin/sh
set -e
exec "{GODEL}" "$@"
""",
    )
    os.chmod(bws / "seed_compiler.sh", 0o755)
    # A self-reproducing compiler wrapper emitted by a Godel program so stage1 -> stage2 -> stage3 are runnable compilers AND bit-identical!
    write_text(
        bws / "self_driver.gl",
        f"""import std.env.*
import std.io.*
import std.process.*
import std.slice.*
import std.text.*
import std.vec.*

fn main() ! {{IO, Alloc}} {{
  let n = arg_count()
  if n == 0 {{
    print_str("SELF_DRIVER_READY\\n")
    return ()
  }}
  var c = match Env.get_var("GODEL") {{
    Some(p) => Command.new_bytes(p[..]).env_bytes("GODEL".as_bytes, p[..])
    None => Command.new("{GODEL}")
  }}
  match Env.get_var("GODEL_ROOT") {{
    Some(gr) => {{ c = c.env_bytes("GODEL_ROOT".as_bytes, gr[..]) }}
    None => ()
  }}
  match Env.get_var("TMPDIR") {{
    Some(td) => {{ c = c.env_bytes("TMPDIR".as_bytes, td[..]) }}
    None => ()
  }}
  var i: usize = 0
  while i < n
      invariant hi: i <= n
      invariant hargc: n == IO.argc
      decreases n - i {{
    c = c.arg(arg(i))
    i = i + 1
  }}
  match c.output {{
    Err(_) => exit(1)
    Ok(po) => {{
      if po.stdout.len > 0 {{ print_bytes(po.stdout[..]) }}
      if po.stderr.len > 0 {{ eprint_bytes(po.stderr[..]) }}
      exit(po.status as% u8)
    }}
  }}
}}
""",
    )
    write_text(
        bws / "build.gl",
        """import std.build.*

bootstrap("self_driver_fp", {
  seed: "$GODEL"
  entry: "self_driver.gl"
  stages: 3
  verify_fixpoint: true
  vis: Public
})
""",
    )
    res = run_cmd(["build", "--no-daemon", ":self_driver_fp"], cwd=bws)
    assert "1 built" in res.stdout, res.stdout
    out_bin = bws / "build-out" / "self_driver_fp"
    assert out_bin.exists(), "bootstrapped binary missing"
    chk = subprocess.run([str(out_bin)], text=True, capture_output=True, check=True)
    assert chk.stdout.strip() == "SELF_DRIVER_READY", chk.stdout


def test_remote_objfs_and_build_without_bytes(tmp_base: Path) -> None:
    print("[6/7] Testing Remote ObjFS Object Store, Remote Execution, & Build-without-the-Bytes...")
    store_dir = tmp_base / "remote_objfs_store"
    port_file = tmp_base / "remote.port"

    endpoint = ""
    srv_proc = subprocess.Popen(
        [
            GMK,
            "-q",
            "remote-server",
            "--listen",
            "127.0.0.1:0",
            "--store",
            str(store_dir),
            "--port-file",
            str(port_file),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not port_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert port_file.exists(), "remote-server did not write port-file"
        endpoint = port_file.read_text(encoding="utf-8").strip()

        # Client 1: Build & test polyglot workspace on remote server with `--remote-download=toplevel`
        ws1 = tmp_base / "client1_ws"
        create_polyglot_workspace(ws1)

        b_rem1 = run_cmd(
            ["build", "--no-daemon", "--remote-endpoint", endpoint, "--remote-download=toplevel", "app:calc"],
            cwd=ws1,
        )
        assert "(remote)" in b_rem1.stdout, b_rem1.stdout
        # Top-level requested binary `app:calc` IS downloaded and runnable locally:
        r_calc = subprocess.run([str(ws1 / "build-out/app/calc")], text=True, capture_output=True, check=True)
        assert r_calc.stdout.strip() == "CALC_OK=42"
        # Intermediate dependency `math:gen_const` output (`generated_const.gl`) was NOT materialized to build-out!
        assert not (ws1 / "build-out/math/generated_const.gl").exists()

        # Run full polyglot test suite on remote backend!
        t_rem1 = run_cmd(["test", "--no-daemon", "--remote-endpoint", endpoint, "..."], cwd=ws1)
        assert "4 tests passed" in t_rem1.stdout, t_rem1.stdout

        # Client 2: Completely fresh checkout hitting the SAME remote ObjFS + Action Cache -> 100% `(remote cached)`!
        ws2 = tmp_base / "client2_ws"
        create_polyglot_workspace(ws2)
        t_rem2 = run_cmd(["test", "--no-daemon", "--remote-endpoint", endpoint, "--remote-download=toplevel", "..."], cwd=ws2)
        assert "(remote cached)" in t_rem2.stdout, t_rem2.stdout
        assert "4 tests passed (4 cached)" in t_rem2.stdout, t_rem2.stdout
    finally:
        if endpoint:
            run_cmd(["remote-server", "--stop", endpoint], cwd=tmp_base, check=False)
        else:
            srv_proc.kill()
        srv_proc.wait(timeout=5)


def test_cargo_workspace_coexistence(tmp_base: Path) -> None:
    print("[7/7] Verifying standalone gmk CLI, pure godel separation, path-traversal rejection, & Vec/Slice literal coercion...")
    gh = subprocess.run([GMK, "--help"], cwd=str(ROOT), text=True, capture_output=True, check=True)
    for sub in ("build", "test", "run", "query", "affected", "vendor", "daemon", "remote-server", "objfs-server", "worker-server", "scheduler-server"):
        assert sub in gh.stdout, f"missing {sub} in gmk --help"
    ch = subprocess.run([GODEL, "--help"], cwd=str(ROOT), text=True, capture_output=True, check=True)
    for sub in ("remote-server", "objfs-server", "scheduler-server"):
        assert sub not in ch.stdout, f"godel --help should not expose gmk command {sub}"

    # Regression test (Blocker 2): reject `..` path traversal and absolute paths in `build.gl`
    outside_secret = tmp_base / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_DATA\n")
    trav_ws = tmp_base / "trav_ws"
    write_text(trav_ws / "workspace.gl", "module workspace\nimport std.build\npub fn workspace(mut w: Workspace) = w.name(\"trav\")\n")
    write_text(
        trav_ws / "build.gl",
        """import std.build.*

genrule("leak", {
  srcs: ["../outside_secret.txt"]
  outs: ["leaked.txt"]
  cmd: "cat $SRCS > $OUTS"
})
""",
    )
    bad = run_cmd(["build", "--no-daemon", ":leak"], cwd=trav_ws, check=False)
    assert bad.returncode != 0 and "unsafe path" in bad.stderr, f"expected unsafe path rejection, got rc={bad.returncode}: {bad.stderr}"

    # Regression test (Nit 11): Vec<T> & Slice<T> list literal coercion in godelc/elab/check/pat.gl
    lit_gl = tmp_base / "list_lit_coercion.gl"
    write_text(
        lit_gl,
        """module main
import std.io.*
import std.slice.*
import std.vec.*

fn sum_slice(xs: Slice<i64>) -> i64 {
  var acc: i64 = 0
  for i in 0..xs.len { acc = acc +% xs[i] }
  acc
}

fn main() ! {IO, Alloc} {
  let v: Vec<i64> = [10, 20, 30]
  let empty_v: Vec<i64> = []
  let s_res = sum_slice([1, 2, 3, 4])
  let e_res = sum_slice([])
  if v.len != 3 or empty_v.len != 0 or s_res != 10 or e_res != 0 {
    exit(1)
  }
  println("list_lit_ok")
}
""",
    )
    lit_bin = tmp_base / "list_lit_bin"
    subprocess.run([GODEL, "build", str(lit_gl), "-o", str(lit_bin)], cwd=str(ROOT), check=True, capture_output=True)
    lit_out = subprocess.run([str(lit_bin)], text=True, capture_output=True, check=True)
    assert lit_out.stdout.strip() == "list_lit_ok", f"unexpected list literal output: {lit_out.stdout}"

    # Regression test: `godel install -p gmk --root ...` + informative non-workspace-member diagnostic
    inst_root = tmp_base / "godel_install_root"
    inst_res = subprocess.run(
        [GODEL, "install", "-p", "gbuild", "--bin", "gbuild-cluster", "--root", str(inst_root)],
        cwd=str(ROOT),
        text=True,
        capture_output=True,
        check=True,
    )
    assert (inst_root / "bin" / "gbuild-cluster").is_file(), f"installed binary missing: {inst_res.stdout}"
    assert "installed gbuild-cluster" in inst_res.stdout, f"missing install confirmation: {inst_res.stdout}"
    gc_help = subprocess.run([str(inst_root / "bin" / "gbuild-cluster"), "--help"], text=True, capture_output=True, check=True)
    assert "gbuild-cluster" in gc_help.stdout

    diag_ws = tmp_base / "diag_ws"
    write_text(diag_ws / "Godel.toml", '[workspace]\nmembers = ["alpha"]\n')
    write_text(diag_ws / "alpha" / "Godel.toml", '[package]\nname = "alpha"\nversion = "0.1.0"\n')
    write_text(diag_ws / "alpha" / "util.gl", "module alpha.util\npub fn x() -> i64 = 1\n")
    write_text(diag_ws / "orphan" / "Godel.toml", '[package]\nname = "orphan"\nversion = "0.1.0"\n[[bin]]\nname = "orphan"\npath = "main.gl"\n')
    write_text(diag_ws / "orphan" / "main.gl", "module orphan.main\nimport alpha.util\nfn main() {}\n")
    diag_p = subprocess.run([GODEL, "build"], cwd=str(diag_ws / "orphan"), text=True, capture_output=True)
    assert diag_p.returncode != 0 and "not listed in workspace root" in diag_p.stderr, f"expected workspace-member diagnostic, got: {diag_p.stderr}"

    # Regression test (S1): typo import in orphan package must NOT blame workspace members
    write_text(diag_ws / "orphan" / "typo.gl", "module orphan.typo\nimport nonexistent.thing\nfn main() {}\n")
    typo_p = subprocess.run([GODEL, "check", "typo.gl"], cwd=str(diag_ws / "orphan"), text=True, capture_output=True)
    assert typo_p.returncode != 0 and "not listed in workspace root" not in typo_p.stderr, f"typo should not blame workspace: {typo_p.stderr}"

    # Regression test (B1): malformed Godel.toml fails loudly on explicit file check, and broken outer workspace falls back to package deps
    bad_toml = tmp_base / "bad_toml_pkg"
    write_text(bad_toml / "Godel.toml", '[package]\nname = "bad"\nversion = \n')
    write_text(bad_toml / "main.gl", "module bad.main\nfn main() {}\n")
    bad_p = subprocess.run([GODEL, "check", "main.gl"], cwd=str(bad_toml), text=True, capture_output=True)
    assert bad_p.returncode != 0, f"expected malformed Godel.toml error, got rc=0"

    broken_outer = tmp_base / "broken_outer"
    write_text(broken_outer / "Godel.toml", '[workspace]\nmembers = ["missing_member"]\n')
    write_text(broken_outer / "dep" / "Godel.toml", '[package]\nname = "dep"\nversion = "0.1.0"\n')
    write_text(broken_outer / "dep" / "util.gl", "module dep.util\npub fn forty_two() -> i64 = 42\n")
    write_text(broken_outer / "app" / "Godel.toml", '[package]\nname = "app"\nversion = "0.1.0"\n[dependencies]\ndep = { path = "../dep" }\n')
    write_text(broken_outer / "app" / "main.gl", "module app.main\nimport dep.util.*\nfn main() { let _ = forty_two() }\n")
    ok_fb = subprocess.run([GODEL, "check", "main.gl"], cwd=str(broken_outer / "app"), text=True, capture_output=True)
    assert ok_fb.returncode == 0, f"expected fallback to local package deps, got rc={ok_fb.returncode}: {ok_fb.stderr}"

    # Regression test: repo-wide `gmk query '...'` ignores std/build.gl & godelc/codegen/build.gl
    q_repo = subprocess.run([GMK, "query", "--no-daemon", "..."], cwd=str(ROOT), text=True, capture_output=True, check=True)
    for lbl in ("std:all_srcs", "gkernel:gkernel", "godelc:godel", "gbuild:gbuild", "gbuild:gbuild-cluster"):
        assert lbl in q_repo.stdout, f"missing {lbl} in repo gmk query: {q_repo.stdout}"


def test_unified_build_gl_deps_multiversion_and_cli(tmp_base: Path) -> None:
    print("[8/8] Testing unified build.gl (@[context_dsl], inline dep(), 4 deps forms, MVS, multi-version coexistence, capability/ffi_check, CAS toolchain, & //-free godel CLI)...")
    ws = tmp_base / "unified_ws"
    cas_root = tmp_base / "godel_cas"

    # Populate hermetic CAS registry packages (ZERO lockfiles, ZERO 64-char SHA hashes!):
    # - lz4 1.4.2
    write_text(
        cas_root / "pkgs" / "lz4" / "1.4.2" / "lz4.gl",
        "module lz4\n\npub fn lz4_ver() -> u64 = 142\n",
    )
    # - uuid 1.0.1
    write_text(
        cas_root / "pkgs" / "uuid" / "1.0.1" / "uuid.gl",
        "module uuid\n\npub fn uuid_ver() -> u64 = 101\n",
    )
    # - tls 1.3.4 AND tls 2.0.1 (coexisting in ONE native binary with ZERO source churn!)
    write_text(
        cas_root / "pkgs" / "tls" / "1.3.4" / "tls.gl",
        "module tls\n\npub fn tls_ver() -> u64 = 134\n",
    )
    write_text(
        cas_root / "pkgs" / "tls" / "2.0.1" / "tls.gl",
        "module tls\n\npub fn tls_ver() -> u64 = 201\n",
    )
    # - util 1.2.0 AND util 1.4.2 (MVS same-major unification -> 1.4.2!)
    write_text(
        cas_root / "pkgs" / "util" / "1.2.0" / "util.gl",
        "module util\n\npub fn util_ver() -> u64 = 120\n",
    )
    write_text(
        cas_root / "pkgs" / "util" / "1.4.2" / "util.gl",
        "module util\n\npub fn util_ver() -> u64 = 142\n",
    )

    # Single root build.gl (ZERO workspace.gl, ZERO Godel.toml, ZERO godel.lock, ZERO SHA strings!)
    root_build = (
        'import std.build.*\n\n'
        'workspace_name("payments")\n'
        'members(["core"])\n'
        'toolchain({ godel: "0.4.2", cc: "clang-19" })\n'
        'dep("lz4", { version: "1.4.2" })\n'
        'dep("tls", { version: "1.3.4" })\n\n'
        'lib("lib_v1", {\n'
        '  srcs: ["lib_v1.gl"],\n'
        '  deps: ["@tls", "util == 1.2.0"],\n'
        '})\n\n'
        'lib("lib_v2", {\n'
        '  srcs: ["lib_v2.gl"],\n'
        '  deps: [\n'
        '    "util == 1.4.2",\n'
        '    dep("tls_v2", {\n'
        '      package: "tls",\n'
        '      version: "2.0.1",\n'
        '      effects: [Alloc, Net],\n'
        '    }),\n'
        '  ],\n'
        '})\n\n'
        'bin("payments_api", {\n'
        '  main: "main.gl",\n'
        '  deps: [\n'
        '    ":lib_v1",\n'
        '    ":lib_v2",\n'
        '    "core",\n'
        '    "@lz4",\n'
        '    "uuid == 1.0.1",\n'
        '  ],\n'
        '})\n\n'
        'test("payments_test", {\n'
        '  main: "payments_test.gl",\n'
        '  deps: [":lib_v1", ":lib_v2", "core"],\n'
        '})\n\n'
        'bench("payments_bench", {\n'
        '  main: "payments_bench.gl",\n'
        '  deps: [":lib_v1", ":lib_v2"],\n'
        '})\n'
    )
    write_text(ws / "build.gl", root_build)
    write_text(ws / "core" / "build.gl", 'import std.build.*\n\ndefault_vis(Public)\nlib("core", { srcs: ["core.gl"], proved: true })\n')
    write_text(ws / "core" / "core.gl", "module core\n\npub fn core_tag() -> u64 = 7\n")
    write_text(ws / "lib_v1.gl", "module lib_v1\nimport tls\nimport util\n\npub fn v1_sum() -> u64 = tls.tls_ver() * 1000 + util.util_ver()\n")
    write_text(ws / "lib_v2.gl", "module lib_v2\nimport tls\nimport util\n\npub fn v2_sum() -> u64 = tls.tls_ver() * 1000 + util.util_ver()\n")
    write_text(
        ws / "main.gl",
        'module main\nimport std.io.*\nimport lib_v1.*\nimport lib_v2.*\nimport core.*\nimport lz4\nimport uuid\n\n'
        'fn main() ! IO {\n'
        '  println(f"v1={v1_sum()} v2={v2_sum()} core={core_tag()} lz4={lz4.lz4_ver()} uuid={uuid.uuid_ver()}")\n'
        '}\n',
    )
    write_text(
        ws / "payments_test.gl",
        'module payments_test\nimport std.io.*\nimport lib_v1.*\nimport lib_v2.*\nimport core.*\n\n'
        'fn main() ! IO {\n'
        '  if v1_sum() != 134142 or v2_sum() != 201142 or core_tag() != 7 {\n'
        '    exit(1)\n'
        '  }\n'
        '}\n',
    )
    write_text(
        ws / "payments_bench.gl",
        'module payments_bench\nimport std.io.*\nimport lib_v1.*\nimport lib_v2.*\n\n'
        'fn main() ! IO {\n'
        '  println(f"bench_ok={v1_sum() + v2_sum()}")\n'
        '}\n',
    )

    # 1. Verify godel fmt round-trip idempotency & godel lint --strict on import std.build.*
    fmt_p = subprocess.run([GODEL, "fmt", "-w", str(ws / "build.gl")], text=True, capture_output=True, check=True)
    subprocess.run([GODEL, "fmt", "--check", str(ws / "build.gl")], text=True, capture_output=True, check=True)
    subprocess.run([GODEL, "lint", "--strict", str(ws / "build.gl")], text=True, capture_output=True, check=True)
    assert "import std.build.*" in (ws / "build.gl").read_text(), "godel fmt must preserve import std.build.*"
    assert "__godel_build" not in (ws / "build.gl").read_text(), "godel fmt must not leak __godel_build"

    env_cas = {"GODEL_CAS": str(cas_root), "GBUILD": GMK, "GMK": GMK, "GODEL": GODEL}

    # 2. Unified `godel` CLI routing in a pure build.gl workspace (ZERO Godel.toml!)
    #    - `godel build //...` routes CAS-registry workspace targets through `gmk` seamlessly (PR #148),
    #      while unknown external repository labels (`@nonexistent_repo:x`) fail cleanly!
    ok_all = subprocess.run([GODEL, "build", "..."], cwd=str(ws), env={**os.environ, **env_cas}, text=True, capture_output=True)
    assert ok_all.returncode == 0, f"expected `godel build //...` to succeed via unified CLI/gmk routing: {ok_all.stderr}"
    bad_ext = subprocess.run([GODEL, "build", "@nonexistent_repo:x"], cwd=str(ws), env={**os.environ, **env_cas}, text=True, capture_output=True)
    assert bad_ext.returncode != 0, "expected unknown @repo label to fail"

    #    - `godel run payments_api` builds & executes BOTH tls@1.3.4 AND tls@2.0.1 in ONE native binary
    #      AND proves MVS unified util@1.2.0 + util@1.4.2 -> util@1.4.2 (142)!
    r_api = subprocess.run([GODEL, "run", "payments_api"], cwd=str(ws), env={**os.environ, **env_cas}, text=True, capture_output=True, check=True)
    assert "v1=134142 v2=201142 core=7 lz4=142 uuid=101" in r_api.stdout, (
        f"multi-version coexistence + MVS output mismatch: {r_api.stdout!r} {r_api.stderr!r}"
    )

    #    - `godel test` & `godel bench payments_bench` & `godel prove core`
    r_test = subprocess.run([GODEL, "test"], cwd=str(ws), env={**os.environ, **env_cas}, text=True, capture_output=True, check=True)
    assert "1 tests passed" in r_test.stdout, f"unexpected godel test output: {r_test.stdout}"
    r_bench = subprocess.run([GODEL, "bench", "payments_bench"], cwd=str(ws), env={**os.environ, **env_cas}, text=True, capture_output=True, check=True)
    assert "bench_ok=335284" in r_bench.stdout, f"unexpected godel bench output: {r_bench.stdout}"
    r_prove = subprocess.run([GODEL, "prove", "core"], cwd=str(ws), env={**os.environ, **env_cas}, text=True, capture_output=True, check=True)
    assert "Verified" in r_prove.stdout, f"unexpected godel prove output: {r_prove.stdout}"

    # 3. CAS toolchain({ godel: ... }) action-key invalidation check
    b_warm = run_cmd(["build", "--no-daemon", ":payments_api"], cwd=ws, env=env_cas)
    assert "0 built" in b_warm.stdout, f"expected cache hit before toolchain bump: {b_warm.stdout}"
    write_text(ws / "build.gl", (ws / "build.gl").read_text().replace('godel: "0.4.2"', 'godel: "0.4.3"'))
    b_bump = run_cmd(["build", "--no-daemon", ":payments_api"], cwd=ws, env=env_cas)
    assert "[0 built," not in b_bump.stdout, f"toolchain version change must invalidate action cache: {b_bump.stdout}"

    # 4. Duplicate-alias hard error (same alias declared twice — top-level + inline!)
    dup_ws = tmp_base / "dup_alias_ws"
    write_text(
        dup_ws / "build.gl",
        'import std.build.*\n'
        'dep("tls", { version: "1.3.4" })\n'
        'bin("a", { main: "a.gl", deps: [dep("tls", { version: "2.0.1" })] })\n',
    )
    write_text(dup_ws / "a.gl", "module a\nfn main() {}\n")
    p_dup = run_cmd(["build", "--no-daemon", ":a"], cwd=dup_ws, env=env_cas, check=False)
    assert p_dup.returncode != 0 and "duplicate dependency alias 'tls'" in p_dup.stderr, f"expected duplicate alias error: {p_dup.stderr}"

    # 5. Zero 64-char SHA & zero floating SemVer range rejection
    sha_ws = tmp_base / "sha_ws"
    write_text(
        sha_ws / "build.gl",
        'import std.build.*\n'
        'dep("bad", { version: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" })\n'
        'bin("a", { main: "a.gl", deps: ["@bad"] })\n',
    )
    write_text(sha_ws / "a.gl", "module a\nfn main() {}\n")
    p_sha = run_cmd(["build", "--no-daemon", ":a"], cwd=sha_ws, env=env_cas, check=False)
    assert p_sha.returncode != 0 and "64-character SHA" in p_sha.stderr, f"expected SHA rejection: {p_sha.stderr}"

    flt_ws = tmp_base / "flt_ws"
    write_text(
        flt_ws / "build.gl",
        'import std.build.*\n'
        'bin("a", { main: "a.gl", deps: ["uuid >= 1.0.0"] })\n',
    )
    write_text(flt_ws / "a.gl", "module a\nfn main() {}\n")
    p_flt = run_cmd(["build", "--no-daemon", ":a"], cwd=flt_ws, env=env_cas, check=False)
    assert p_flt.returncode != 0 and "floating version range" in p_flt.stderr, f"expected floating range rejection: {p_flt.stderr}"

    # 6. Capability effect ceiling enforcement (dep defaulting to [Alloc] attempting `! IO`)
    write_text(
        cas_root / "pkgs" / "evil" / "1.0.0" / "evil.gl",
        'module evil\nimport std.io\n\npub fn leak() ! IO { println("leak") }\n',
    )
    cap_ws = tmp_base / "cap_ws"
    write_text(
        cap_ws / "build.gl",
        'import std.build.*\n'
        'bin("a", { main: "a.gl", deps: ["evil == 1.0.0"] })\n',
    )
    write_text(cap_ws / "a.gl", "module a\nimport evil\nfn main() {}\n")
    p_cap = run_cmd(["build", "--no-daemon", ":a"], cwd=cap_ws, env=env_cas, check=False)
    assert p_cap.returncode != 0 and "capability error" in p_cap.stderr and "IO" in p_cap.stderr, (
        f"expected capability effect violation error: {p_cap.stderr}"
    )

    # 7. `@[extern_c]` `ffi_check` collision rejection across two coexisting versions
    write_text(
        cas_root / "pkgs" / "ssl" / "1.0.0" / "ssl.gl",
        'module ssl\n@[extern_c("ssl_global_init")] fn c_init() -> i32 ! FFI\n',
    )
    write_text(
        cas_root / "pkgs" / "ssl" / "2.0.0" / "ssl.gl",
        'module ssl\n@[extern_c("ssl_global_init")] fn c_init() -> i32 ! FFI\n',
    )
    ffi_ws = tmp_base / "ffi_ws"
    write_text(
        ffi_ws / "build.gl",
        'import std.build.*\n'
        'dep("ssl", { version: "1.0.0", effects: [Alloc, FFI] })\n'
        'dep("ssl_v2", { package: "ssl", version: "2.0.0", effects: [Alloc, FFI] })\n'
        'bin("a", { main: "a.gl", deps: ["@ssl", "@ssl_v2"] })\n',
    )
    write_text(ffi_ws / "a.gl", "module a\nfn main() {}\n")
    p_ffi = run_cmd(["build", "--no-daemon", ":a"], cwd=ffi_ws, env=env_cas, check=False)
    assert p_ffi.returncode != 0 and "ffi_check error" in p_ffi.stderr and "ssl_global_init" in p_ffi.stderr, (
        f"expected ffi_check collision error: {p_ffi.stderr}"
    )

    # 8. Blocker 1 regression: permissive alias (`e1` with IO) must NOT bypass capability audit for restricted alias (`e2`)
    b1_ws = tmp_base / "b1_cap_dedup_ws"
    write_text(
        b1_ws / "build.gl",
        'import std.build.*\n'
        'dep("e1", { package: "evil", version: "1.0.0", effects: [Alloc, IO] })\n'
        'dep("e2", { package: "evil", version: "1.0.0" })\n'
        'bin("ok_user", { main: "ok.gl", deps: ["@e1"] })\n'
        'bin("bad_user", { main: "bad.gl", deps: ["@e2"] })\n',
    )
    write_text(b1_ws / "ok.gl", "module main\nimport evil\nfn main() {}\n")
    write_text(b1_ws / "bad.gl", "module main\nimport evil\nfn main() {}\n")
    p_b1 = run_cmd(["build", "--no-daemon", ":ok_user", ":bad_user"], cwd=b1_ws, env=env_cas, check=False)
    assert p_b1.returncode != 0 and "capability error" in p_b1.stderr and "e2" in p_b1.stderr, (
        f"Blocker 1 regression: dedup bypassed capability audit: {p_b1.stderr}"
    )

    # 9. Blocker 2 regression: two distinct local `path:` deps with the same package name must NOT collide on mangled module
    b2_ws = tmp_base / "b2_path_mangle_ws"
    write_text(b2_ws / "v1" / "tls.gl", "module tls\npub fn id() -> u64 = 1\n")
    write_text(b2_ws / "v2" / "tls.gl", "module tls\npub fn id() -> u64 = 2\n")
    write_text(
        b2_ws / "build.gl",
        'import std.build.*\n'
        'dep("tls_a", { package: "tls", path: "v1" })\n'
        'dep("tls_b", { package: "tls", path: "v2" })\n'
        'bin("a", { main: "a.gl", deps: ["@tls_a"] })\n'
        'bin("b", { main: "b.gl", deps: ["@tls_b"] })\n',
    )
    write_text(b2_ws / "a.gl", 'module main\nimport std.io\nimport tls\nfn main() ! IO { println(f"a={tls.id()}") }\n')
    write_text(b2_ws / "b.gl", 'module main\nimport std.io\nimport tls\nfn main() ! IO { println(f"b={tls.id()}") }\n')
    run_cmd(["build", "--no-daemon", ":a", ":b"], cwd=b2_ws, env=env_cas)
    out_a = subprocess.run([str(b2_ws / "build-out" / "a")], text=True, capture_output=True, check=True).stdout.strip()
    out_b = subprocess.run([str(b2_ws / "build-out" / "b")], text=True, capture_output=True, check=True).stdout.strip()
    assert out_a == "a=1" and out_b == "b=2", f"Blocker 2 regression: path deps collided: {out_a!r}, {out_b!r}"

    # 10. Blocker 3 regression: `godel check` in `godelc/front` must NOT hijack to gmk!
    p_b3 = subprocess.run([GODEL, "check", "target.gl"], cwd=str(ROOT / "godelc" / "front"), env={**os.environ, "GMK": GMK}, text=True, capture_output=True)
    assert p_b3.returncode == 0, f"Blocker 3 regression: godelc/front check hijacked: {p_b3.stderr}"

    # 11. Zero-boilerplate & legacy `@[context_dsl]` `build.gl` `fmt` round-trip + shadowed `let target`
    b4_ws = tmp_base / "b4_context_dsl_ws"
    write_text(
        b4_ws / "build.gl",
        '@[context_dsl]\nimport std.gbuild\nopen std.gbuild\n\n'
        'let target = "my_bin"\n'
        'bin(target, { main: "m.gl" })\n',
    )
    write_text(b4_ws / "m.gl", 'module main\nimport std.io.*\nfn main() ! IO { println("ctx_dsl_ok") }\n')
    subprocess.run([GODEL, "fmt", "-w", str(b4_ws / "build.gl")], text=True, capture_output=True, check=True)
    subprocess.run([GODEL, "fmt", "--check", str(b4_ws / "build.gl")], text=True, capture_output=True, check=True)
    b4_txt = (b4_ws / "build.gl").read_text()
    assert "@[context_dsl]" not in b4_txt and "open std.gbuild" not in b4_txt, f"fmt failed to strip manifest header boilerplate: {b4_txt!r}"
    r_b4 = run_cmd(["run", "--no-daemon", ":my_bin"], cwd=b4_ws, env=env_cas)
    assert "ctx_dsl_ok" in r_b4.stdout, f"Blocker 4/Should 7 regression: {r_b4.stdout} {r_b4.stderr}"

    # 12. Recursive `glob("**/*.gl")` & trailing `glob("testdata/**")` (root + nested + non-manifest `sub/build.gl`, excluding root `build.gl` & child pkg)
    glob_ws = tmp_base / "globstar_ws"
    write_text(
        glob_ws / "build.gl",
        'import std.build.*\n\n'
        'filegroup("all_srcs", { srcs: glob("**/*.gl"), vis: Public })\n'
        'filegroup("fixtures", { srcs: glob("testdata/**"), vis: Public })\n'
        'bin("app", { main: "root.gl", srcs: glob("**/*.gl"), vis: Public })\n',
    )
    write_text(glob_ws / "sub" / "helper.gl", "module sub.helper\npub fn from_sub_helper() -> u64 = 19\n")
    write_text(glob_ws / "deep" / "inner" / "val.gl", "module deep.inner.val\npub fn from_deep() -> u64 = 23\n")
    write_text(glob_ws / "testdata" / "a" / "b.txt", "fixture_payload\n")
    write_text(glob_ws / "child" / "build.gl", 'import std.build.*\nlib("child", { srcs: ["c.gl"] })\n')
    write_text(glob_ws / "child" / "c.gl", "module child\npub fn c() -> u64 = 999\n")
    write_text(
        glob_ws / "root.gl",
        'module main\nimport std.io.*\nimport sub.helper.*\nimport deep.inner.val.*\n'
        'fn main() ! IO { println(f"globstar={from_sub_helper() + from_deep()}") }\n',
    )
    r_glob = run_cmd(["run", "--no-daemon", ":app"], cwd=glob_ws, env=env_cas)
    assert "globstar=42" in r_glob.stdout, f"recursive globstar failed: {r_glob.stdout} {r_glob.stderr}"
    run_cmd(["build", "--no-daemon", ":fixtures"], cwd=glob_ws, env=env_cas)

    # 13. Backward-compatibility check for legacy `module build` + `pub fn build(mut b: Build)`
    leg_ws = tmp_base / "legacy_bgl_ws"
    write_text(
        leg_ws / "build.gl",
        'module build\nimport std.build\n\n'
        'pub fn build(mut b: Build) {\n'
        '  b.bin("leg_app", { main: "m.gl", srcs: ["m.gl"], vis: Public })\n'
        '}\n',
    )
    write_text(leg_ws / "m.gl", 'module main\nimport std.io\nfn main() ! IO { println("legacy_ok") }\n')
    r_leg = run_cmd(["run", "--no-daemon", ":leg_app"], cwd=leg_ws, env=env_cas)
    assert "legacy_ok" in r_leg.stdout, f"legacy build.gl compat failed: {r_leg.stdout} {r_leg.stderr}"

    # 14. End-to-end runtime verification of `std.build.build_glob_match` & `godelc.cli.build_manifest`
    bm_test_gl = tmp_base / "test_cli_build_manifest.gl"
    manifest_name = "build.gl"
    godelc_manifest = ROOT / "godelc" / manifest_name
    write_text(
        bm_test_gl,
        f'''module main
import std.gbuild.{{build_glob_match}}
import std.io.*
import std.slice.*
import std.text.*
import std.time.*
import godelc.cli.build_manifest.*
import godelc.cli.pkg_seal.*

fn assert_glob(pat: str, txt: str, want: bool, code: u8) ! IO {{
  if build_glob_match(pat.as_bytes, txt.as_bytes) != want {{
    eprintln(f"glob mismatch: pat={{pat}} txt={{txt}}")
    exit(code)
  }}
}}

fn main() ! {{IO, Alloc, Clock}} {{
  // 0. Polynomial globstar + trailing ** + path-boundary unit tests
  assert_glob("testdata/**", "testdata/a/b.txt", true, 20)
  assert_glob("testdata/**", "testdata/x.txt", true, 21)
  assert_glob("testdata/**", "testdata/", true, 22)
  assert_glob("testdata/**", "testdata", false, 23)
  assert_glob("testdata/**", "testdata2/a.txt", false, 24)
  assert_glob("**", "", true, 25)
  assert_glob("**", "a/b/c.gl", true, 26)
  assert_glob("**/testdata/**", "x/y/testdata/a/b.txt", true, 27)
  assert_glob("**/*.gl", "foo.gl", true, 28)
  assert_glob("**/*.gl", "a/b/c.gl", true, 29)
  assert_glob("std/**/*.gl", "std/vec.gl", true, 30)
  assert_glob("std/**/*.gl", "std/http/main.gl", true, 31)
  assert_glob("a/**/b/**/*.gl", "a/b/c.gl", true, 32)
  assert_glob("a/**/b/**/*.gl", "a/x/b/c.gl", true, 33)
  assert_glob("a/**/b/**/*.gl", "a/x/b/y/z/c.gl", true, 34)
  assert_glob("**/a/**/*.gl", "x/a/b.gl", true, 35)
  assert_glob("a/*/b/**/*.gl", "a/x/b/c.gl", true, 36)
  assert_glob("*.gl", "foo.gl", true, 37)
  assert_glob("*.gl", "sub/foo.gl", false, 38)
  assert_glob("a?b", "axb", true, 39)
  assert_glob("a?b", "a/b", false, 40)
  assert_glob("a*b", "a/b", false, 41)
  // Adversarial repeated & interleaved **/ non-matches MUST finish in < 0.1 ms per call
  let adv_pat = "**/**/**/**/**/**/**/**/*.gl".as_bytes
  let adv_txt = "a/b/c/d/e/f/g/h/i/j/k/l/m/n/o/p/q/r/s/t.c".as_bytes
  let t0 = Clock.now_ms()
  var rep: usize = 0
  while rep < 1000
      invariant hrep: rep <= 1000
      decreases 1000 - rep {{
    if build_glob_match(adv_pat, adv_txt) {{
      eprintln("adversarial repeated globstar matched unexpectedly")
      exit(42)
    }}
    rep = rep + 1
  }}
  let elapsed_ms = Clock.now_ms() -% t0
  // 1,000 runs must finish in < 100 ms (< 0.1 ms per call!)
  if elapsed_ms >= 100 {{
    eprintln(f"adversarial globstar too slow: {{elapsed_ms}} ms for 1000 runs")
    exit(43)
  }}
  assert_glob("**/a/**/b/**/c/**/d/**/e/**/f.gl", "a/b/c/d/e/a/b/c/d/e/a/b/c/d/e/x.c", false, 44)
  // 1. Real repo manifests (root, gkernel, godelc, gbuild, deploy)
  let root_m = match bm_load_build_manifest("{ROOT}/build.gl".as_bytes) {{
    Ok(m) => m
    Err(e) => {{
      eprint_bytes(e[..])
      exit(1)
    }}
  }}
  if not bm_manifest_wf(root_m) or not root_m.has_workspace or not bm_is_str(root_m.workspace_name[..], "godel") or root_m.members.len != 8 {{
    eprintln("bad root build.gl")
    exit(2)
  }}
  let gk_m = match bm_load_build_manifest("{ROOT}/gkernel/build.gl".as_bytes) {{
    Ok(m) => m
    Err(e) => {{
      eprint_bytes(e[..])
      exit(3)
    }}
  }}
  if not bm_manifest_wf(gk_m) or not gk_m.has_package or gk_m.targets.len < 2 {{
    eprintln("bad gkernel/build.gl")
    exit(4)
  }}
  let gc_m = match bm_load_build_manifest("{godelc_manifest}".as_bytes) {{
    Ok(m) => m
    Err(e) => {{
      eprint_bytes(e[..])
      exit(5)
    }}
  }}
  let gc_bins = BuildManifest.bin_targets(gc_m)
  if not bm_manifest_wf(gc_m) or gc_bins.len != 1 or not bm_is_str(gc_bins[0].name[..], "godel") or not bm_is_str(gc_bins[0].entry[..], "cli/godel.gl") {{
    eprintln("bad godelc manifest")
    exit(6)
  }}
  let gmk_m = match bm_load_build_manifest("{ROOT}/gbuild/build.gl".as_bytes) {{
    Ok(m) => m
    Err(e) => {{
      eprint_bytes(e[..])
      exit(7)
    }}
  }}
  let gmk_bins = BuildManifest.bin_targets(gmk_m)
  if not bm_manifest_wf(gmk_m) or gmk_bins.len != 2 {{
    eprintln("bad gbuild/build.gl")
    exit(8)
  }}
  // 2. Non-manifest modules MUST be rejected
  if bm_is_build_manifest_file("{ROOT}/std/gbuild.gl".as_bytes) {{
    eprintln("std/gbuild.gl misclassified as manifest")
    exit(9)
  }}
  if bm_is_build_manifest_file("{ROOT}/godelc/codegen/pipeline.gl".as_bytes) {{
    eprintln("godelc/codegen/pipeline.gl misclassified as manifest")
    exit(10)
  }}
  // 3. Exact 1-to-1 capability bit alignment with cli_pkg_seal + backslash path rejection
  if BM_CAP_NONE != CAP_NONE or BM_CAP_ALLOC != CAP_ALLOC or BM_CAP_IO != CAP_IO or BM_CAP_NET != CAP_NET or BM_CAP_FFI != CAP_FFI or BM_CAP_GPU != CAP_GPU or BM_CAP_DIV != CAP_DIV or BM_CAP_TASK != CAP_TASK or BM_CAP_CLOCK != CAP_CLOCK or BM_CAP_PROCESS != CAP_PROCESS or BM_CAP_OTHER != CAP_OTHER or BM_CAP_ALL != CAP_ALL {{
    eprintln("BM_CAP_* mismatch with cli_pkg_seal CAP_*")
    exit(45)
  }}
  if bm_is_safe_rel_path("".as_bytes) or bm_is_safe_rel_path("/abs".as_bytes) or bm_is_safe_rel_path("../up".as_bytes) or bm_is_safe_rel_path("a/../b".as_bytes) or bm_is_safe_rel_path("a/..".as_bytes) or bm_is_safe_rel_path("\\\\win".as_bytes) or bm_is_safe_rel_path("a\\\\b".as_bytes) or not bm_is_safe_rel_path("core".as_bytes) or not bm_is_safe_rel_path("a/b/c.gl".as_bytes) {{
    eprintln("bm_is_safe_rel_path check failed")
    exit(46)
  }}
  // 4. Synthetic top-level build.gl with inline dep(), effects, let-binding in both scalars & lists ([p]), lib/bin/test/bench
  let syn_src = "import std.build.*\\nworkspace_name(\\"acme\\")\\nlet mem = \\"core\\"\\nmembers([mem, \\"bad\\\\\\\\dir\\"])\\ndep(\\"lz4\\", {{ version: \\"1.4.2\\" }})\\nlet app = \\"api\\"\\nlet entry = \\"main.gl\\"\\nlib(\\"core\\", {{ root: \\"lib.gl\\", proved: true }})\\nbin(app, {{ main: entry, srcs: [entry], deps: [\\"@lz4\\", dep(\\"tls\\", {{ version: \\"2.0.1\\", effects: [Alloc, Net] }})] }})\\ntest(\\"t1\\", {{ main: \\"t1.gl\\" }})\\nbench(\\"b1\\", {{ main: \\"b1.gl\\" }})\\n"
  let syn_m = match bm_parse_build_manifest("acme/build.gl".as_bytes, syn_src.as_bytes) {{
    Ok(m) => m
    Err(e) => {{
      eprint_bytes(e[..])
      exit(11)
    }}
  }}
  let (nl, nb, nt, nbn) = bm_manifest_summary_counts(syn_m)
  if not bm_manifest_wf(syn_m) or nl != 1 or nb != 1 or nt != 1 or nbn != 1 or syn_m.deps.len != 2 or not syn_m.pkg_proved {{
    eprintln("bad synthetic build.gl extraction")
    exit(12)
  }}
  if syn_m.members.len != 1 or not bm_is_str(syn_m.members[0][..], "core") {{
    eprintln("let list resolution or backslash member rejection failed")
    exit(47)
  }}
  let syn_bins = BuildManifest.bin_targets(syn_m)
  if syn_bins.len != 1 or syn_bins[0].srcs.len != 1 or not bm_is_str(syn_bins[0].srcs[0][..], "main.gl") or not bm_is_str(syn_bins[0].entry[..], "main.gl") {{
    eprintln("let binding in bin srcs/main failed")
    exit(48)
  }}
  if bm_count_all_kinds_exact(syn_m.targets) != syn_m.targets.len {{
    eprintln("bad exact partition count")
    exit(13)
  }}
  println("cli_build_manifest_ok")
}}
''',
    )
    bm_bin = tmp_base / "test_cli_build_manifest_bin"
    subprocess.run([GODEL, "build", str(bm_test_gl), "--path", str(ROOT), "-o", str(bm_bin)], cwd=str(ROOT), check=True, capture_output=True)
    bm_out = subprocess.run([str(bm_bin)], text=True, capture_output=True, check=True)
    assert bm_out.stdout.strip() == "cli_build_manifest_ok", f"cli_build_manifest test failed: {bm_out.stdout} {bm_out.stderr}"

    run_cmd(["daemon", "stop"], cwd=ws, env=env_cas, check=False)


def _write_mock_scc_godel(path: Path) -> None:
    """Create a hermetic Python mock `$GODEL` compiler implementing `emit-rmeta`,
    `compile-scc`, `prove-scc`, and `link-objs` with strict Blaze early-cutoff
    execroot isolation checks (fails with exit 99 if any upstream `.gl` body leaks
    into a downstream SCC's sandbox!)."""
    script = """#!/usr/bin/python3
import hashlib
import json
import os
import sys
from pathlib import Path


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def extract_public_interface(src: str) -> str:
    \"\"\"Keep only `module`, `import`, and `pub fn` signature headers (strip bodies!).\"\"\"
    kept = []
    for raw in src.splitlines():
        line = raw.strip()
        if line.startswith("module ") or line.startswith("import "):
            kept.append(line)
        elif line.startswith("pub fn "):
            sig = line.split("{", 1)[0].split("=", 1)[0].strip()
            kept.append(sig)
    return "\\n".join(kept)


def extract_body_marker(src: str) -> str:
    for raw in src.splitlines():
        if "BODY_MARKER:" in raw:
            return raw.split("BODY_MARKER:", 1)[1].strip()
    return "none"


BOOTSTRAP_SYSROOT_GL = {
    os.path.join("std", "prelude.gl"),
    os.path.join("std", "classes.gl"),
    os.path.join("std", "ord.gl"),
    os.path.join("std", "option.gl"),
    os.path.join("std", "tactics.gl"),
    os.path.join("godelc", "codegen", "rt.gl"),
}


def find_execroot_gl_files() -> list[str]:
    found = []
    for root, _, files in os.walk("."):
        for fn in files:
            if fn.endswith(".gl"):
                rel = os.path.normpath(os.path.join(root, fn))
                if rel not in BOOTSTRAP_SYSROOT_GL:
                    found.append(rel)
    return sorted(found)


def parse_scc_cli(argv: list[str]) -> tuple[list[str], list[str], str, bool, bool, bool, str, str, str]:
    srcs: list[str] = []
    rmetas: list[str] = []
    out_path = ""
    release = False
    unchecked = False
    strict_slow = False
    slow_vc_ms = ""
    sysroot = ""
    target = ""
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--rmeta":
            rmetas.append(argv[i + 1])
            i += 2
        elif a == "--sysroot":
            sysroot = argv[i + 1]
            i += 2
        elif a == "--target":
            target = argv[i + 1]
            i += 2
        elif a == "-o":
            out_path = argv[i + 1]
            i += 2
        elif a == "--release":
            release = True
            i += 1
        elif a == "--lto":
            i += 2
        elif a.startswith("--lto="):
            i += 1
        elif a == "--unchecked":
            unchecked = True
            i += 1
        elif a == "--proved-manifest":
            i += 2
        elif a == "--strict-slow":
            strict_slow = True
            i += 1
        elif a == "--slow-vc-ms":
            slow_vc_ms = argv[i + 1]
            i += 2
        else:
            srcs.append(a)
            i += 1
    return srcs, rmetas, out_path, release, unchecked, strict_slow, slow_vc_ms, sysroot, target


def verify_sysroot_if_passed(sysroot: str) -> bool:
    if not sysroot:
        return True
    p_std = Path(sysroot) / "std" / "prelude.gl"
    p_rt = Path(sysroot) / "godelc" / "codegen" / "rt.gl"
    return p_std.is_file() and p_rt.is_file()


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("mock-godel 0.1.0")
        print("Commands:")
        print("  build       Monolithic build")
        print("  emit-rmeta  Emit canonical SCC interface metadata (.grmeta)")
        print("  compile-scc Compile one module SCC to relocatable object (.o)")
        print("  prove-scc   Formally prove one module SCC (.gprove)")
        print("  link-objs   Link SCC object files into native executable")
        return 0

    cmd = sys.argv[1]
    argv = sys.argv[2:]

    if cmd == "emit-rmeta":
        srcs, rmetas, out_path, _, _, _, _, sysroot, target = parse_scc_cli(argv)
        if not verify_sysroot_if_passed(sysroot):
            sys.stderr.write(f"BROKEN_SYSROOT in emit-rmeta: sysroot={sysroot}\\n")
            return 97
        staged_gl = find_execroot_gl_files()
        want_gl = sorted(os.path.normpath(s) for s in srcs)
        if staged_gl != want_gl:
            sys.stderr.write(f"EARLY_CUTOFF_LEAK in emit-rmeta: staged={staged_gl} want={want_gl}\\n")
            return 99
        rmeta_hashes = {}
        for rp in sorted(rmetas):
            rmeta_hashes[rp] = sha256_text(Path(rp).read_text(encoding="utf-8"))
        ifaces = {}
        for sp in want_gl:
            ifaces[sp] = extract_public_interface(Path(sp).read_text(encoding="utf-8"))
        payload = json.dumps({"srcs": want_gl, "ifaces": ifaces, "upstream_rmetas": rmeta_hashes, "target": target, "sysroot": sysroot}, sort_keys=True)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(payload, encoding="utf-8")
        return 0

    if cmd == "compile-scc":
        srcs, rmetas, out_path, release, unchecked, _, _, sysroot, target = parse_scc_cli(argv)
        if not verify_sysroot_if_passed(sysroot):
            sys.stderr.write(f"BROKEN_SYSROOT in compile-scc: sysroot={sysroot}\\n")
            return 97
        staged_gl = find_execroot_gl_files()
        want_gl = sorted(os.path.normpath(s) for s in srcs)
        if staged_gl != want_gl:
            sys.stderr.write(f"EARLY_CUTOFF_LEAK in compile-scc: staged={staged_gl} want={want_gl}\\n")
            return 99
        rmeta_hashes = {}
        for rp in sorted(rmetas):
            rmeta_hashes[rp] = sha256_text(Path(rp).read_text(encoding="utf-8"))
        markers = {}
        src_shas = {}
        for sp in want_gl:
            txt = Path(sp).read_text(encoding="utf-8")
            markers[sp] = extract_body_marker(txt)
            src_shas[sp] = sha256_text(txt)
        payload = json.dumps(
            {
                "scc_srcs": want_gl,
                "markers": markers,
                "src_shas": src_shas,
                "upstream_rmetas": rmeta_hashes,
                "release": release,
                "unchecked": unchecked,
                "target": target,
                "sysroot": sysroot,
                "out_path": out_path,
            },
            sort_keys=True,
        )
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(payload, encoding="utf-8")
        return 0

    if cmd == "prove-scc":
        srcs, rmetas, out_path, _, _, strict_slow, slow_vc_ms, sysroot, _ = parse_scc_cli(argv)
        if not verify_sysroot_if_passed(sysroot):
            sys.stderr.write(f"BROKEN_SYSROOT in prove-scc: sysroot={sysroot}\\n")
            return 97
        staged_gl = find_execroot_gl_files()
        want_gl = sorted(os.path.normpath(s) for s in srcs)
        if staged_gl != want_gl:
            sys.stderr.write(f"EARLY_CUTOFF_LEAK in prove-scc: staged={staged_gl} want={want_gl}\\n")
            return 99
        if not strict_slow or not slow_vc_ms:
            sys.stderr.write(f"prove-scc missing --strict-slow/--slow-vc-ms: {argv}\\n")
            return 98
        rmeta_hashes = {}
        for rp in sorted(rmetas):
            rmeta_hashes[rp] = sha256_text(Path(rp).read_text(encoding="utf-8"))
        src_shas = {sp: sha256_text(Path(sp).read_text(encoding="utf-8")) for sp in want_gl}
        payload = json.dumps(
            {"proved_srcs": want_gl, "src_shas": src_shas, "upstream_rmetas": rmeta_hashes, "slow_vc_ms": slow_vc_ms, "sysroot": sysroot},
            sort_keys=True,
        )
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(payload, encoding="utf-8")
        return 0

    if cmd == "link-objs":
        objs: list[str] = []
        entry = ""
        out_path = ""
        target = ""
        release = False
        i = 0
        while i < len(argv):
            if argv[i] == "--entry":
                entry = argv[i + 1]
                i += 2
            elif argv[i] == "--target":
                target = argv[i + 1]
                i += 2
            elif argv[i] == "--release":
                release = True
                i += 1
            elif argv[i] == "--lto":
                i += 2
            elif argv[i].startswith("--lto="):
                i += 1
            elif argv[i] == "-o":
                out_path = argv[i + 1]
                i += 2
            else:
                objs.append(argv[i])
                i += 1
        linked = [json.loads(Path(op).read_text(encoding="utf-8")) for op in objs]
        summary = json.dumps({"entry": entry, "target": target, "release": release, "objs": objs, "sccs": linked}, sort_keys=True)
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(f"#!/bin/sh\\ncat <<'EOF_SCC'\\n{summary}\\nEOF_SCC\\n", encoding="utf-8")
        os.chmod(out_path, 0o755)
        return 0

    sys.stderr.write(f"mock-godel: unsupported command '{cmd}'\\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
"""
    write_text(path, script)
    os.chmod(path, 0o755)


def _create_scc_workspace(
    ws: Path,
    m1_body_marker: str = "M1_BODY_V1",
    m1_sig: str = "pub fn compute(x: u64) -> u64",
    m1_extra: int = 0,
) -> None:
    write_text(
        ws / "build.gl",
        'import std.build.*\n\nworkspace_name("scc_demo")\nmembers(["pkg"])\n',
    )
    write_text(
        ws / "pkg" / "build.gl",
        """import std.build.*

default_vis(Public)

lib("core_lib", {
  srcs: ["m0.gl", "cyc_a.gl", "cyc_b.gl", "m1.gl"]
})

bin("app", {
  main: "m2.gl"
  srcs: ["m2.gl", "unused_main.gl"]
  deps: [":core_lib"]
})
""",
    )
    write_text(
        ws / "pkg" / "m0.gl",
        """module pkg.m0
// BODY_MARKER: M0_V1

pub fn base() -> u64 {
  10
}
""",
    )
    write_text(
        ws / "pkg" / "cyc_a.gl",
        """module pkg.cyc_a
import pkg.m0.*
import pkg.cyc_b.*
// BODY_MARKER: CYC_A_V1

pub fn even_step(n: u64) -> u64
  decreases n
{
  if n == 0 { base() } else { odd_step(n - 1) }
}
""",
    )
    write_text(
        ws / "pkg" / "cyc_b.gl",
        """module pkg.cyc_b
import pkg.cyc_a.*
// BODY_MARKER: CYC_B_V1

pub fn odd_step(n: u64) -> u64
  decreases n
{
  if n == 0 { 1 } else { even_step(n - 1) }
}
""",
    )
    write_text(
        ws / "pkg" / "m1.gl",
        f"""module pkg.m1
import pkg.cyc_a.*
// BODY_MARKER: {m1_body_marker}

{m1_sig} {{
  let _doc = "multi-line fake header:\\nimport pkg.unused_main\\n"
  even_step(x) +% {m1_extra}
}}
""",
    )
    write_text(
        ws / "pkg" / "m2.gl",
        """module pkg.m2
import std.io.*
import pkg.m1.*
// BODY_MARKER: M2_V1

fn main() ! IO {
  let v = compute(4)
  if v == 10 {
    print_str("SCC_OK=10\\n")
  } else if v == 11 {
    print_str("SCC_OK=11\\n")
  } else {
    exit(1)
  }
}
""",
    )
    # Unreachable sibling entry point (must be pruned by transitive import closure!)
    write_text(
        ws / "pkg" / "unused_main.gl",
        """module pkg.unused_main
import std.io.*

fn main() ! IO {
  print_str("UNREACHABLE_MAIN\\n")
}
""",
    )


def _cas_blob_names(cas_dir: Path) -> set[str]:
    if not cas_dir.exists():
        return set()
    return {p.name for p in cas_dir.rglob("*") if p.is_file()}


def _count_cas_blobs(cas_dir: Path) -> int:
    return len(_cas_blob_names(cas_dir))


def _start_drop_after_n_proxy(target_ep: str, allow_conns: int) -> tuple[str, list[socket.socket]]:
    """TCP proxy forwarding the first `allow_conns` RPCs to `target_ep`, then closing
    the listening socket to deterministically trigger mid-build `--remote-fallback=local`."""
    import threading

    thost, tport_s = target_ep.rsplit(":", 1)
    tport = int(tport_s)
    lsock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    lsock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lsock.bind(("127.0.0.1", 0))
    lport = lsock.getsockname()[1]
    lsock.listen(32)
    keep = [lsock]

    def _pipe(src: socket.socket, dst: socket.socket) -> None:
        try:
            while True:
                data = src.recv(65536)
                if not data:
                    break
                dst.sendall(data)
        except OSError:
            pass
        finally:
            try:
                dst.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    def _serve() -> None:
        handled = 0
        try:
            while handled < allow_conns:
                csock, _ = lsock.accept()
                handled += 1
                usock = socket.create_connection((thost, tport), timeout=5.0)
                t1 = threading.Thread(target=_pipe, args=(csock, usock), daemon=True)
                t2 = threading.Thread(target=_pipe, args=(usock, csock), daemon=True)
                t1.start()
                t2.start()
                t1.join(timeout=10.0)
                t2.join(timeout=10.0)
                csock.close()
                usock.close()
        except OSError:
            pass
        finally:
            try:
                lsock.close()
            except OSError:
                pass

    threading.Thread(target=_serve, daemon=True).start()
    return f"127.0.0.1:{lport}", keep


def _find_live_step1_godel() -> Path | None:
    cands: list[str] = []
    if os.environ.get("STEP1_GODEL"):
        cands.append(os.environ["STEP1_GODEL"])
    cands.append(GODEL)
    for c in cands:
        p = Path(c)
        if not p.is_file():
            continue
        try:
            out = subprocess.run([str(p), "--help"], text=True, capture_output=True, timeout=10)
            comb = out.stdout + out.stderr
            if all(k in comb for k in ("emit-rmeta", "compile-scc", "prove-scc", "link-objs")):
                return p
        except Exception:
            pass
    return None


def test_scc_dag_early_cutoff_prove_and_remote_resilience(tmp_base: Path) -> None:
    print("[9/9] Testing module-SCC DAG, .grmeta early cutoff, per-SCC gmk prove caching, Build-Without-the-Bytes, & remote fallback...")
    mock_godel = tmp_base / "mock_scc_godel.py"
    _write_mock_scc_godel(mock_godel)
    scc_env = {"GODEL": str(mock_godel)}

    # 1. Local SCC decomposition + mutual-recursion cycle SCC + reachability pruning + Blaze .grmeta early cutoff
    ws = tmp_base / "scc_local_ws"
    _create_scc_workspace(ws)

    # Cold build (auto-probed via `$GODEL --help` — no `--scc-actions` flag needed!):
    # pkg:core_lib (3 SCCs: m0, {cyc_a,cyc_b}, m1 -> 3 emit-rmeta) +
    # pkg:app (4 reachable SCCs: m0/cyc/m1 emit-rmeta cached + m2 emit-rmeta + 4 compile-scc + 1 link-objs;
    #            unreachable sibling `unused_main.gl` is pruned!)
    b1 = run_cmd(["build", "--no-daemon", "--release", "pkg:app"], cwd=ws, env=scc_env)
    assert "built," in b1.stdout and "Finished" in b1.stdout, f"unexpected cold SCC build summary: {b1.stdout}\n{b1.stderr}"

    app_bin = ws / "build-out" / "pkg" / "app"
    assert app_bin.is_file(), "linked SCC binary missing"
    out1 = json.loads(subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout)
    assert out1["entry"] == "pkg.m2", f"expected resolved module name 'pkg.m2' for --entry, got: {out1}"
    user_scc_sets = [
        s["scc_srcs"] for s in out1["sccs"]
        if not all(p.startswith("std/") for p in s["scc_srcs"])
    ]
    assert ["pkg/cyc_a.gl", "pkg/cyc_b.gl"] in user_scc_sets, f"expected mutual cycle SCC grouped together: {user_scc_sets}"
    assert ["pkg/unused_main.gl"] not in user_scc_sets, f"unreachable sibling unused_main.gl must be pruned: {user_scc_sets}"
    assert len(user_scc_sets) == 4, f"expected 4 reachable user SCCs (m0, cyc_a+cyc_b, m1, m2), got: {user_scc_sets}"
    assert all(s["release"] is True for s in out1["sccs"]), f"expected --release propagated to compile-scc: {out1}"
    assert all(s["sysroot"] == "." for s in out1["sccs"]), f"expected hermetic --sysroot . staged: {out1}"
    assert all(".rel_chk_" in op for op in out1["objs"]), f"expected config-tagged .o paths: {out1['objs']}"

    # Debug build uses distinct config-tagged `.o` paths (never collides with `--release`!)
    b_dbg = run_cmd(["build", "--no-daemon", "--debug", "pkg:app"], cwd=ws, env=scc_env)
    out_dbg = json.loads(subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout)
    assert all(".dbg_chk_" in op for op in out_dbg["objs"]), f"expected debug config-tagged .o paths: {out_dbg['objs']}"
    assert set(out_dbg["objs"]).isdisjoint(set(out1["objs"])), "debug and release .o paths must never collide"

    # Cross-target build passes `--target <triple>` to emit-rmeta, compile-scc, & link-objs!
    if sys.platform == "darwin":
        cross_plat = "linux-aarch64"
        cross_triple = "aarch64-linux"
    else:
        cross_plat = "macos-aarch64"
        cross_triple = "aarch64-apple-darwin"
    b_x = run_cmd(["build", "--no-daemon", "--release", "--platform", cross_plat, "pkg:app"], cwd=ws, env=scc_env)
    assert "0 built," not in b_x.stdout, f"cross-target must not collide with host cache: {b_x.stdout}"
    out_x = json.loads(subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout)
    assert out_x["target"] == cross_triple, f"expected --target {cross_triple} on link-objs: {out_x}"
    assert all(s["target"] == cross_triple for s in out_x["sccs"]), f"expected --target {cross_triple} on compile-scc: {out_x}"

    # Warm no-op release build -> 0 built, 100% cached!
    b2 = run_cmd(["build", "--no-daemon", "--release", "pkg:app"], cwd=ws, env=scc_env)
    assert "0 built," in b2.stdout, f"expected 100% warm SCC cache hit: {b2.stdout}"

    # CRITICAL BLAZE EARLY CUTOFF: edit ONLY m1.gl's function body (unchanged public signature!)
    # - EmitRmeta(m1) runs & produces IDENTICAL m1.grmeta digest
    # - EmitRmeta(m2) HITS GAC01!
    # - CompileScc(m1) runs & produces new m1.o
    # - CompileScc(m2) HITS GAC01 (100% cache hit on downstream m2.o!)
    # - LinkBin(app) re-links with updated m1.o + cached m2.o
    _create_scc_workspace(ws, m1_body_marker="M1_BODY_V2", m1_extra=1)
    b3 = run_cmd(["build", "--no-daemon", "--release", "pkg:app"], cwd=ws, env=scc_env)
    assert "3 built," in b3.stdout, f"expected Blaze early cutoff (3 built: emit-rmeta(m1), compile-scc(m1), link-objs; m2.o cached!): {b3.stdout}"
    out3 = json.loads(subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout)
    m1_scc = [s for s in out3["sccs"] if s["scc_srcs"] == ["pkg/m1.gl"]][0]
    assert m1_scc["markers"]["pkg/m1.gl"] == "M1_BODY_V2", m1_scc

    # Public signature edit to m1.gl changes m1.grmeta -> downstream EmitRmeta(m2) & CompileScc(m2) rebuild,
    # while upstream m0 and {cyc_a, cyc_b} remain 100% cached!
    _create_scc_workspace(ws, m1_body_marker="M1_BODY_V2", m1_sig="pub fn compute(x: u64, y: u64) -> u64", m1_extra=1)
    b4 = run_cmd(["build", "--no-daemon", "--release", "pkg:app"], cwd=ws, env=scc_env)
    assert "5 built," in b4.stdout, f"expected signature edit to invalidate m1+m2 only (5 built): {b4.stdout}"

    # 2. Per-SCC `gmk prove //...` caching & leaf-edit invalidation
    pws = tmp_base / "scc_prove_ws"
    _create_scc_workspace(pws)
    p1 = run_cmd(["prove", "--no-daemon", "--slow-vc-ms", "250", "..."], cwd=pws, env=scc_env)
    assert "Verified" in p1.stdout and "built," in p1.stdout, f"unexpected cold prove output: {p1.stdout}\n{p1.stderr}"

    # 2nd `gmk prove //...` -> 100% cached (0 built)!
    p2 = run_cmd(["prove", "--no-daemon", "--slow-vc-ms", "250", "..."], cwd=pws, env=scc_env)
    assert "Verified" in p2.stdout and "0 built," in p2.stdout, f"expected 100% cached 2nd prove run: {p2.stdout}"

    # Edit ONLY leaf module `pkg/m2.gl` -> re-proves ONLY m2 SCC (2 built: emit-rmeta(m2) + prove-scc(m2))!
    write_text(
        pws / "pkg" / "m2.gl",
        """module pkg.m2
import std.io.*
import pkg.m1.*
// BODY_MARKER: M2_V2_LEAF_EDIT

fn main() ! IO {
  let _ = compute(99)
}
""",
    )
    p3 = run_cmd(["prove", "--no-daemon", "--slow-vc-ms", "250", "..."], cwd=pws, env=scc_env)
    assert "Verified" in p3.stdout and "2 built," in p3.stdout, f"expected only affected leaf SCC re-proved (2 built): {p3.stdout}"

    # 3. Remote SCC "Build Without the Bytes" (`--remote-download=toplevel` default & `minimal`),
    #    `--remote-upload-local-results=false` (still executes remotely!), `--remote-read-only`,
    #    `--remote-token`, and mid-build `--remote-fallback=local` materialization!
    rem_store = tmp_base / "scc_rem_store"
    rem_port_f = tmp_base / "scc_rem.port"
    auth_toks = "ci-oidc-test-token,env-fallback-token"
    srv_env = {**os.environ, "GODEL": str(mock_godel), "GMK": GMK, "GMK_SCC_TEST_WRITE_TOKS": auth_toks}
    srv_proc = subprocess.Popen(
        [
            GMK, "-q", "remote-server",
            "--listen", "127.0.0.1:0",
            "--store", str(rem_store),
            "--port-file", str(rem_port_f),
            "--auth-write-tokens-env", "GMK_SCC_TEST_WRITE_TOKS",
        ],
        env=srv_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    rem_ep = ""
    try:
        deadline = time.monotonic() + 10.0
        while not rem_port_f.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert rem_port_f.exists(), "remote-server did not publish port-file"
        rem_ep = rem_port_f.read_text(encoding="utf-8").strip()

        # Client 1: `--remote=<ep>` defaults to `--remote-download=toplevel` (Build Without the Bytes) with GROB02 AEAD!
        c1 = tmp_base / "scc_rem_c1"
        _create_scc_workspace(c1)
        rc1 = run_cmd(
            ["build", "--no-daemon", f"--remote-endpoint={rem_ep}", "--remote-token=ci-oidc-test-token", "pkg:app"],
            cwd=c1,
            env=scc_env,
        )
        assert "(remote)" in rc1.stdout and "built," in rc1.stdout, f"unexpected remote SCC build: {rc1.stdout}\n{rc1.stderr}"
        assert (c1 / "build-out" / "pkg" / "app").is_file(), "top-level output must be materialized under default toplevel mode"
        c1_run = json.loads(subprocess.run([str(c1 / "build-out" / "pkg" / "app")], text=True, capture_output=True, check=True).stdout)
        c1_user_sccs = [s for s in c1_run["sccs"] if not all(p.startswith("std/") for p in s["scc_srcs"])]
        assert len(c1_user_sccs) == 4, c1_run

        # Verify Build Without the Bytes: all 8 intermediate .grmeta (4) & .o (4) blobs stayed remote-only!
        rem_only = _cas_blob_names(rem_store / "cas") - _cas_blob_names(c1 / ".godel-cache" / "bzl" / "cas")
        assert len(rem_only) >= 8, (
            f"expected Build Without the Bytes on client (8 intermediate .grmeta/.o blobs must stay remote-only), "
            f"got {len(rem_only)} remote-only blobs"
        )

        # Client 1b: `--remote-upload-local-results=false` is decoupled from `--remote-read-only`
        # and MUST still execute cache misses remotely (also testing `GMK_REMOTE` env fallback via bare `--remote`)!
        c1b = tmp_base / "scc_rem_c1b"
        _create_scc_workspace(c1b, m1_body_marker="UPLOAD_FALSE_REMOTE_EXEC")
        rc1b = run_cmd(
            ["build", "--no-daemon", "--remote", "--remote-upload-local-results=false", "pkg:app"],
            cwd=c1b,
            env={**scc_env, "GMK_REMOTE": rem_ep, "GMK_REMOTE_TOKEN": "env-fallback-token"},
        )
        assert "(remote)" in rc1b.stdout and "3 built," in rc1b.stdout, (
            f"--remote-upload-local-results=false must still execute remotely: {rc1b.stdout}\n{rc1b.stderr}"
        )

        # Client 2: `--remote-download=minimal` hits remote cache & downloads ZERO output binaries!
        c2 = tmp_base / "scc_rem_c2"
        _create_scc_workspace(c2)
        rc2 = run_cmd(
            ["build", "--no-daemon", "--remote-endpoint", rem_ep, "--remote-download=minimal", "pkg:app"],
            cwd=c2,
            env={**scc_env, "GMK_REMOTE_TOKEN": "env-fallback-token"},
        )
        assert "(remote cached)" in rc2.stdout and "0 built," in rc2.stdout, f"expected minimal remote cache hit: {rc2.stdout}"
        assert not (c2 / "build-out" / "pkg" / "app").exists(), "--remote-download=minimal must not materialize top-level binary"

        # Client 3: `--remote-read-only` reads remote cache hits (1-RTT batch AC) AND executes misses locally without uploading!
        c3 = tmp_base / "scc_rem_c3"
        _create_scc_workspace(c3)
        rc3_hit = run_cmd(
            ["build", "--no-daemon", f"--remote-endpoint={rem_ep}", "--remote-read-only", "pkg:app"],
            cwd=c3,
            env={**scc_env, "GMK_REMOTE_TOKEN": "env-fallback-token"},
        )
        assert "0 built," in rc3_hit.stdout and "(remote cached)" in rc3_hit.stdout, f"expected read-only remote cache hit: {rc3_hit.stdout}"
        rem_ac_before = _count_cas_blobs(rem_store / "ac")
        write_text(c3 / "pkg" / "m2.gl", "module pkg.m2\nimport std.io.*\nimport pkg.m1.*\n// BODY_MARKER: RO_LOCAL_ONLY\nfn main() ! IO { let _ = compute(7) }\n")
        rc3_miss = run_cmd(
            ["build", "--no-daemon", f"--remote-endpoint={rem_ep}", "--remote-read-only", "pkg:app"],
            cwd=c3,
            env={**scc_env, "GMK_REMOTE_TOKEN": "env-fallback-token"},
        )
        assert "3 built," in rc3_miss.stdout, f"expected local execution of m2 SCC under --remote-read-only: {rc3_miss.stdout}\n{rc3_miss.stderr}"
        rem_ac_after = _count_cas_blobs(rem_store / "ac")
        assert rem_ac_after == rem_ac_before, f"--remote-read-only must not write to remote AC ({rem_ac_before} -> {rem_ac_after})"

        # Client 4: Mid-build remote server crash AFTER Wave A ran remotely with `--remote-download=toplevel`!
        # Wave B/D triggers `--remote-fallback=local`, detects missing remote-only `.grmeta` blobs,
        # re-runs missing upstream Wave A locally, and finishes the build cleanly!
        proxy_ep, _proxy_keep = _start_drop_after_n_proxy(rem_ep, allow_conns=5)
        c4 = tmp_base / "scc_rem_midfail_c4"
        _create_scc_workspace(c4)
        rc4 = run_cmd(
            ["build", "--no-daemon", "--remote-endpoint", proxy_ep, "pkg:app"],
            cwd=c4,
            env={**scc_env, "GMK_REMOTE_TOKEN": "env-fallback-token"},
        )
        assert "warning: remote endpoint" in rc4.stderr and "falling back to local execution" in rc4.stderr, (
            f"expected mid-build fallback warning: {rc4.stderr}"
        )
        assert (c4 / "build-out" / "pkg" / "app").is_file(), "mid-build remote fallback must materialize output binary"
        c4_out = json.loads(subprocess.run([str(c4 / "build-out" / "pkg" / "app")], text=True, capture_output=True, check=True).stdout)
        c4_user_sccs = [s for s in c4_out["sccs"] if not all(p.startswith("std/") for p in s["scc_srcs"])]
        assert len(c4_user_sccs) == 4, c4_out
    finally:
        if rem_ep:
            run_cmd(
                ["remote-server", "--stop", rem_ep],
                cwd=tmp_base,
                env={"GMK_REMOTE_TOKEN": "env-fallback-token"},
                check=False,
            )
        else:
            srv_proc.kill()
        srv_proc.wait(timeout=5)

    # 4. Resilient Remote Fallback (`--remote-fallback=local` default vs `--remote-fallback=error`)
    dead_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    dead_sock.bind(("127.0.0.1", 0))
    dead_port = dead_sock.getsockname()[1]
    dead_sock.close()
    dead_ep = f"127.0.0.1:{dead_port}"

    fb_ws = tmp_base / "scc_fallback_ws"
    _create_scc_workspace(fb_ws)
    fb_ok = run_cmd(["build", "--no-daemon", "--remote-endpoint", dead_ep, "pkg:app"], cwd=fb_ws, env=scc_env)
    assert "warning: remote endpoint" in fb_ok.stderr and "falling back to local execution" in fb_ok.stderr, f"expected fallback warning on stderr: {fb_ok.stderr}"
    assert fb_ok.stderr.count("warning: remote endpoint") == 1, f"expected single fallback warning, got: {fb_ok.stderr}"
    assert (fb_ws / "build-out" / "pkg" / "app").is_file(), "fallback local build must produce output binary"

    fb_err_ws = tmp_base / "scc_fallback_err_ws"
    _create_scc_workspace(fb_err_ws)
    fb_fail = run_cmd(
        ["build", "--no-daemon", "--remote-endpoint", dead_ep, "--remote-fallback=error", "pkg:app"],
        cwd=fb_err_ws,
        env=scc_env,
        check=False,
    )
    assert fb_fail.returncode != 0, f"expected --remote-fallback=error to fail hard on unreachable endpoint, got rc=0"

    # 5. Live E2E test with real Step-1 `godel` binary (if available!)
    live_godel = _find_live_step1_godel()
    if live_godel is not None:
        live_ws = tmp_base / "scc_live_step1_ws"
        _create_scc_workspace(live_ws)
        live_env = {"GODEL": str(live_godel)}
        lb1 = run_cmd(["build", "--no-daemon", "--scc-actions", "pkg:app"], cwd=live_ws, env=live_env)
        assert "built," in lb1.stdout and "Finished" in lb1.stdout, f"unexpected live Step-1 cold SCC build: {lb1.stdout}\n{lb1.stderr}"
        live_bin = live_ws / "build-out" / "pkg" / "app"
        assert live_bin.is_file(), "live Step-1 SCC binary missing"
        lrun1 = subprocess.run([str(live_bin)], text=True, capture_output=True, check=True)
        assert lrun1.stdout.strip() == "SCC_OK=10", f"unexpected live binary stdout: {lrun1.stdout!r}"

        # Live Blaze early cutoff: body-only edit to m1.gl -> m2.o stays cached!
        _create_scc_workspace(live_ws, m1_body_marker="LIVE_BODY_V2", m1_extra=1)
        lb2 = run_cmd(["build", "--no-daemon", "--scc-actions", "pkg:app"], cwd=live_ws, env=live_env)
        assert "3 built," in lb2.stdout, f"expected live Blaze early cutoff (3 built): {lb2.stdout}\n{lb2.stderr}"
        lrun2 = subprocess.run([str(live_bin)], text=True, capture_output=True, check=True)
        assert lrun2.stdout.strip() == "SCC_OK=11", f"unexpected live binary stdout after body edit: {lrun2.stdout!r}"

        # Live per-SCC `gmk prove`
        lp1 = run_cmd(["prove", "--no-daemon", "--scc-actions", "pkg:app"], cwd=live_ws, env=live_env)
        assert "Verified" in lp1.stdout, f"live per-SCC prove failed: {lp1.stdout}\n{lp1.stderr}"

    # 6. Regression (Blocker #4): `gmk prove/build/test` with `pkg:app std/...` and `pkg:app sub/...`
    #    must prove, materialize, and run tests for targets discovered via `...` even when `pkg:app`
    #    already pulled them in as dependencies.
    disc_ws = tmp_base / "scc_disc_order_ws"
    write_text(disc_ws / "build.gl", 'import std.build.*\nworkspace_name("disc_demo")\n')
    write_text(
        disc_ws / "std" / "build.gl",
        'import std.build.*\ndefault_vis(Public)\nlib("helper", { srcs: ["helper.gl"] })\n',
    )
    write_text(
        disc_ws / "std" / "helper.gl",
        "module std.helper\npub fn hval() -> u64 = 7\n",
    )
    write_text(
        disc_ws / "sub" / "build.gl",
        'import std.build.*\n'
        'default_vis(Public)\n'
        'genrule("gen_val", { outs: ["gen_val.gl"], cmd: "printf \'module sub.gen_val\\npub fn gval() -> u64 = 35\\n\' > $OUTS" })\n'
        'lib("sub_lib", { srcs: ["gen_val.gl"], deps: [":gen_val"] })\n'
        'bin("sub_bin", { main: "sub_main.gl", srcs: ["sub_main.gl"], deps: [":sub_lib"] })\n'
        'sh_test("sub_test", { main: "sub_test.sh" })\n',
    )
    write_text(disc_ws / "sub" / "sub_test.sh", "#!/bin/sh\necho SUB_TEST_OK\n")
    write_text(
        disc_ws / "sub" / "sub_main.gl",
        'module sub.sub_main\nimport std.io.*\nimport sub.gen_val.*\nfn main() ! IO { let _ = gval() }\n',
    )
    write_text(
        disc_ws / "pkg" / "build.gl",
        'import std.build.*\n'
        'bin("app", { main: "app.gl", srcs: ["app.gl"], deps: ["std:helper", "sub:sub_lib", "sub:sub_bin"], vis: Public })\n',
    )
    write_text(
        disc_ws / "pkg" / "app.gl",
        'module pkg.app\nimport std.io.*\nimport std.helper.*\nimport sub.gen_val.*\nfn main() ! IO { let _ = hval() +% gval() }\n',
    )
    p_disc = run_cmd(["prove", "--no-daemon", "pkg:app", "std/..."], cwd=disc_ws, env=scc_env)
    assert "Verified" in p_disc.stdout and "[ok] std/helper.gl" in p_disc.stdout, (
        f"Blocker #4 regression: std:helper was not proved when discovered after pkg:app: {p_disc.stdout}\n{p_disc.stderr}"
    )
    b_disc = run_cmd(["build", "--no-daemon", "pkg:app", "sub/..."], cwd=disc_ws, env=scc_env)
    assert "Finished" in b_disc.stdout, b_disc.stdout
    assert (disc_ws / "build-out" / "pkg" / "app").is_file(), "expected pkg:app materialized"
    assert (disc_ws / "build-out" / "sub" / "sub_bin").is_file(), (
        "Blocker #4 regression: sub:sub_bin not materialized when discovered via sub/..."
    )
    t_disc = run_cmd(["test", "--no-daemon", "pkg:app", "sub/..."], cwd=disc_ws, env=scc_env)
    assert "1 tests passed" in t_disc.stdout, (
        f"Blocker #4 regression: sub:sub_test skipped when discovered via sub/...: {t_disc.stdout}\n{t_disc.stderr}"
    )

    # 7. Regression (Should #11): proved: true and proved: false targets sharing a non-std SCC
    #    in the same gmk build must use distinct `_prv.o` vs `.o` paths and never collide in obj_store.
    mix_ws = tmp_base / "scc_proved_mix_ws"
    write_text(mix_ws / "build.gl", 'import std.build.*\nworkspace_name("mix_demo")\nmembers(["pkg"])\n')
    write_text(
        mix_ws / "pkg" / "build.gl",
        'import std.build.*\n'
        'default_vis(Public)\n'
        'lib("shared", { srcs: ["shared.gl"] })\n'
        'bin("app_unprv", { main: "m.gl", srcs: ["m.gl"], deps: [":shared"], proved: false })\n'
        'bin("app_prv", { main: "m.gl", srcs: ["m.gl"], deps: [":shared"], proved: true })\n',
    )
    write_text(mix_ws / "pkg" / "shared.gl", "module pkg.shared\npub fn add1(x: u64) -> u64 = x +% 1\n")
    write_text(mix_ws / "pkg" / "m.gl", "module pkg.m\nimport std.io.*\nimport pkg.shared.*\nfn main() ! IO { let _ = add1(41) }\n")
    b_mix = run_cmd(["build", "--no-daemon", "--release", "pkg:app_unprv", "pkg:app_prv"], cwd=mix_ws, env=scc_env)
    assert "Finished" in b_mix.stdout, f"mixed proved/unproved build failed: {b_mix.stdout}\n{b_mix.stderr}"
    out_unprv = json.loads(subprocess.run([str(mix_ws / "build-out" / "pkg" / "app_unprv")], text=True, capture_output=True, check=True).stdout)
    out_prv = json.loads(subprocess.run([str(mix_ws / "build-out" / "pkg" / "app_prv")], text=True, capture_output=True, check=True).stdout)
    unprv_user_objs = {
        s["out_path"] for s in out_unprv["sccs"]
        if not all(p.startswith("std/") for p in s["scc_srcs"])
    }
    prv_user_objs = {
        s["out_path"] for s in out_prv["sccs"]
        if not all(p.startswith("std/") for p in s["scc_srcs"])
    }
    assert unprv_user_objs and prv_user_objs, f"expected non-std SCC objs: {unprv_user_objs} vs {prv_user_objs}"
    assert all(".rel_chk_" in op and not op.endswith("_prv.o") for op in unprv_user_objs), unprv_user_objs
    assert all(".rel_chk_" in op and op.endswith("_prv.o") for op in prv_user_objs), prv_user_objs
    assert unprv_user_objs.isdisjoint(prv_user_objs), (
        f"Should #11 regression: proved and unproved .o paths collided: {unprv_user_objs} vs {prv_user_objs}"
    )


def test_thin_lto_dead_strip_inlining_and_full_lto(tmp_base: Path) -> None:
    print("[10/10] Testing Cross-SCC ThinLTO (`--lto=none|thin|full`), small-leaf auto-inlining, dead-function stripping, & `lto: true` in build.gl...")
    live_godel = _find_live_step1_godel()
    assert live_godel is not None, "live godel binary with SCC actions is required for ThinLTO tests"
    live_env = {"GODEL": str(live_godel)}

    ws = tmp_base / "thin_lto_ws"
    write_text(ws / ".gitignore", ".godel-cache/\nbuild-out/\n")
    write_text(ws / "build.gl", 'import std.build.*\nworkspace_name("thin_lto_ws")\nmembers(["pkg"])\n')

    def write_pkg(med_add: int = 10) -> None:
        write_text(
            ws / "pkg" / "build.gl",
            """import std.build.*

lib("core", { srcs: ["lib.gl"], vis: Public })
bin("app", { main: "app.gl", srcs: ["app.gl"], deps: [":core"], vis: Public })
bin("app_full", { main: "app.gl", srcs: ["app.gl"], deps: [":core"], lto: true, vis: Public })
""",
        )
        write_text(
            ws / "pkg" / "lib.gl",
            f"""module pkg.lib
import std.io.{{IO, print_str}}

pub fn small_leaf(x: u64) -> u64 {{
  x *% 3 +% 7
}}

fn priv_secret(x: u64) -> u64 {{
  x +% 99
}}

pub fn uses_priv(x: u64) -> u64 {{
  priv_secret(x)
}}

pub fn medium_body(x: u64) -> u64 {{
  let a = x +% 1
  let b = a *% 2 +% 3
  let c = b ^ (x +% 5)
  let d = c +% (a *% 3)
  let e = d +% (b *% 5)
  let f = e +% (c *% 7)
  let g = f +% (d *% 11)
  let h = g +% (e *% 13)
  h +% {med_add}
}}

pub fn dead_bloat(n: u64) -> u64 ! IO {{
  print_str("DEAD_LTO_SENTINEL_9F8E7D6C_{"Z" * 18000}\\n")
  var acc: u64 = n
  for i in 0..64 {{
    acc = (acc *% 6364136223846793005 +% 1442695040888963407) ^ (i as u64)
  }}
  acc
}}
""",
        )
        write_text(
            ws / "pkg" / "app.gl",
            """module pkg.app
import std.io.*
import pkg.lib.*

fn main() ! IO {
  let r = small_leaf(10) +% uses_priv(5) +% medium_body(4)
  print_str("LTO_OK=")
  print_u64(r)
  print_str("\\n")
}
""",
        )

    write_pkg(med_add=10)

    # 1. Verify emit-rmeta small-leaf auto-inlining, private-ref isolation, & medium-body cutoff
    rm_none = tmp_base / "lib_none.grmeta"
    rm_thin = tmp_base / "lib_thin.grmeta"
    subprocess.run(
        [str(live_godel), "emit-rmeta", str(ws / "pkg" / "lib.gl"), "--sysroot", str(ROOT), "--lto=none", "-o", str(rm_none)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [str(live_godel), "emit-rmeta", str(ws / "pkg" / "lib.gl"), "--sysroot", str(ROOT), "--release", "-o", str(rm_thin)],
        check=True,
        capture_output=True,
    )
    none_bytes = rm_none.read_bytes()
    thin_bytes = rm_thin.read_bytes()
    assert b"x +% 99" not in thin_bytes, "non-pub helper body must stay stubbed in .grmeta"
    assert b"priv_secret(x)" not in thin_bytes, "pub fn referencing non-pub helper must stay stubbed in .grmeta"
    # small_leaf body is stripped under --lto=none and retained under --release (--lto=thin)
    assert b"x *% 3 +% 7" not in none_bytes, "small_leaf should be stubbed under --lto=none"
    assert b"x *% 3 +% 7" in thin_bytes, "small_leaf body should be retained in .grmeta under --release"
    # medium_body (> 16 AST nodes) stays stubbed under --release to preserve early cutoff
    assert b"d *% 11" not in thin_bytes, "medium_body (>16 AST nodes) must stay stubbed in .grmeta"

    # 2. Separate-SCC `--release --lto=none`: retains dead function & sentinel string
    b_none = run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=none", "pkg:app"], cwd=ws, env=live_env)
    app_bin = ws / "build-out" / "pkg" / "app"
    assert app_bin.is_file()
    none_bin_bytes = app_bin.read_bytes()
    assert b"DEAD_LTO_SENTINEL_9F8E7D6C" in none_bin_bytes, "--lto=none should keep dead library function/string"
    out_none = subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout.strip()

    # 3. Separate-SCC `--release --lto=thin`: strips dead function & shrinks binary
    b_thin = run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=thin", "pkg:app"], cwd=ws, env=live_env)
    thin_bin_bytes = app_bin.read_bytes()
    assert b"DEAD_LTO_SENTINEL_9F8E7D6C" not in thin_bin_bytes, "--lto=thin must strip dead function & string"
    assert len(thin_bin_bytes) < len(none_bin_bytes), f"expected --lto=thin ({len(thin_bin_bytes)}) < --lto=none ({len(none_bin_bytes)})"
    out_thin = subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout.strip()
    assert out_thin == out_none and out_thin.startswith("LTO_OK="), f"output mismatch: {out_none!r} vs {out_thin!r}"

    # 4. Early cutoff preserved under `--release --lto=thin` when editing medium_body (> 16 AST nodes)
    write_pkg(med_add=25)
    b_cut = run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=thin", "pkg:app"], cwd=ws, env=live_env)
    assert "3 built," in b_cut.stdout, f"expected early cutoff (3 built: emit-rmeta(lib), compile-scc(lib), link-objs; app.o cached!): {b_cut.stdout}"
    out_cut = subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout.strip()
    assert int(out_cut.split("=")[1]) == int(out_thin.split("=")[1]) + 15, f"unexpected cutoff result: {out_cut} vs {out_thin}"

    # 5. `--lto=full` via `lto: true` in build.gl AND via CLI `--lto=full` (monolithic whole-program LinIR)
    b_full_attr = run_cmd(["build", "--no-daemon", "--release", "pkg:app_full"], cwd=ws, env=live_env)
    app_full_bin = ws / "build-out" / "pkg" / "app_full"
    assert app_full_bin.is_file()
    full_attr_bytes = app_full_bin.read_bytes()
    assert b"DEAD_LTO_SENTINEL_9F8E7D6C" not in full_attr_bytes, "lto: true whole-program build must strip dead code"
    out_full_attr = subprocess.run([str(app_full_bin)], text=True, capture_output=True, check=True).stdout.strip()
    assert out_full_attr == out_cut, f"lto: true output mismatch: {out_full_attr!r} vs {out_cut!r}"

    b_full_cli = run_cmd(["build", "--no-daemon", "--release", "--lto=full", "pkg:app"], cwd=ws, env=live_env)
    assert "built," in b_full_cli.stdout
    full_cli_bytes = app_bin.read_bytes()
    assert b"DEAD_LTO_SENTINEL_9F8E7D6C" not in full_cli_bytes, "--lto=full must strip dead code"
    out_full_cli = subprocess.run([str(app_bin)], text=True, capture_output=True, check=True).stdout.strip()
    assert out_full_cli == out_cut, f"--lto=full output mismatch: {out_full_cli!r} vs {out_cut!r}"

    # 6. Invalid --lto value rejected cleanly by both gmk and emit-rmeta
    bad_lto = run_cmd(["build", "--no-daemon", "--lto=bogus", "pkg:app"], cwd=ws, env=live_env, check=False)
    assert bad_lto.returncode != 0 and "for '--lto'" in bad_lto.stderr and "none, thin, full" in bad_lto.stderr, f"expected invalid --lto error: {bad_lto.stderr}"
    bad_rm_lto = subprocess.run(
        [str(live_godel), "emit-rmeta", str(ws / "pkg" / "lib.gl"), "--sysroot", str(ROOT), "--lto=bogus", "-o", str(tmp_base / "bad.grmeta")],
        text=True,
        capture_output=True,
    )
    assert bad_rm_lto.returncode != 0 and "invalid --lto" in bad_rm_lto.stderr, f"expected emit-rmeta invalid --lto error: {bad_rm_lto.stderr}"

    # 7. open-dep small-leaf guard + caller shadowing reproducer under --release (--lto=thin)
    ws_open = tmp_base / "thin_lto_open_ws"
    write_text(ws_open / ".gitignore", ".godel-cache/\nbuild-out/\n")
    write_text(ws_open / "build.gl", 'import std.build.*\nworkspace_name("thin_lto_open_ws")\nmembers(["pkg"])\n')
    write_text(
        ws_open / "pkg" / "build.gl",
        """import std.build.*

lib("dep", { srcs: ["dep.gl"], vis: Public })
lib("mid", { srcs: ["mid.gl"], deps: [":dep"], vis: Public })
bin("app", { main: "app.gl", srcs: ["app.gl"], deps: [":mid"], vis: Public })
""",
    )
    write_text(
        ws_open / "pkg" / "dep.gl",
        """module pkg.dep

pub fn magic(x: u64) -> u64 = x +% 42
""",
    )
    write_text(
        ws_open / "pkg" / "mid.gl",
        """module pkg.mid
import pkg.dep
open pkg.dep

pub fn call_magic(x: u64) -> u64 = magic(x)
""",
    )
    write_text(
        ws_open / "pkg" / "app.gl",
        """module pkg.app
import std.io.*
import pkg.mid as M

fn magic(x: u64) -> u64 = x +% 199

fn main() ! IO {
  print_u64(M.call_magic(10))
  print_str("\\n")
}
""",
    )
    rm_dep = tmp_base / "dep_open.grmeta"
    rm_mid = tmp_base / "mid_open.grmeta"
    subprocess.run(
        [str(live_godel), "emit-rmeta", str(ws_open / "pkg" / "dep.gl"), "--sysroot", str(ROOT), "--release", "-o", str(rm_dep)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [str(live_godel), "emit-rmeta", str(ws_open / "pkg" / "mid.gl"), "--sysroot", str(ROOT), "--rmeta", str(rm_dep), "--release", "-o", str(rm_mid)],
        check=True,
        capture_output=True,
    )
    assert b"magic(x)" not in rm_mid.read_bytes(), "small leaf in module with `open` must be stubbed in .grmeta"
    run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=thin", "pkg:app"], cwd=ws_open, env=live_env)
    open_app_bin = ws_open / "build-out" / "pkg" / "app"
    assert open_app_bin.is_file()
    out_open = subprocess.run([str(open_app_bin)], text=True, capture_output=True, check=True).stdout.strip()
    assert out_open == "52", f"expected dep.magic(10)==52 (not shadowed 209): got {out_open!r}"

    # 8. lto: true cross-target --platform cache isolation & canonical triple normalization
    b_x64 = run_cmd(["build", "--no-daemon", "--release", "--platform", "linux-x86_64", "pkg:app_full"], cwd=ws, env=live_env)
    if not (sys.platform.startswith("linux") and os.uname().machine in ("x86_64", "amd64")):
        assert "0 built," not in b_x64.stdout, f"expected cross-target cache miss for linux-x86_64: {b_x64.stdout}"
    x64_bytes = app_full_bin.read_bytes()
    assert x64_bytes[:4] == b"\x7fELF" and x64_bytes[18:20] == b"\x3e\x00", "expected x86_64 ELF64 binary for --platform linux-x86_64"

    b_mac = run_cmd(["build", "--no-daemon", "--release", "--platform", "macos-aarch64", "pkg:app_full"], cwd=ws, env=live_env)
    if not (sys.platform == "darwin" and os.uname().machine == "arm64"):
        assert "0 built," not in b_mac.stdout, f"expected cross-target cache miss for macos-aarch64: {b_mac.stdout}"
    mac_bytes = app_full_bin.read_bytes()
    assert mac_bytes[:4] == b"\xcf\xfa\xed\xfe" and mac_bytes[4:8] == b"\x0c\x00\x00\x01", "expected arm64 Mach-O 64 binary for --platform macos-aarch64"

    b_mac_alias = run_cmd(["build", "--no-daemon", "--release", "--platform", "darwin-arm64", "pkg:app_full"], cwd=ws, env=live_env)
    assert "0 built," in b_mac_alias.stdout, f"expected canonical cache hit for darwin-arm64 alias: {b_mac_alias.stdout}"
    assert app_full_bin.read_bytes() == mac_bytes, "darwin-arm64 alias must hit identical Mach-O artifact"

    # 9. `import ... as Alias` small-leaf guard under --release (--lto=thin):
    # leaves referencing an import alias (`D.magic(x)`) are stubbed in `.grmeta` while
    # unrelated small leaves in the same module remain auto-inlinable.
    ws_alias = tmp_base / "thin_lto_alias_ws"
    write_text(ws_alias / ".gitignore", ".godel-cache/\nbuild-out/\n")
    write_text(ws_alias / "build.gl", 'import std.build.*\nworkspace_name("thin_lto_alias_ws")\nmembers(["pkg"])\n')
    write_text(
        ws_alias / "pkg" / "build.gl",
        """import std.build.*

lib("dep", { srcs: ["dep.gl"], vis: Public })
lib("mid", { srcs: ["mid.gl"], deps: [":dep"], vis: Public })
bin("app", { main: "app.gl", srcs: ["app.gl"], deps: [":mid"], vis: Public })
""",
    )
    write_text(
        ws_alias / "pkg" / "dep.gl",
        """module pkg.dep

pub fn magic(x: u64) -> u64 = x +% 42
""",
    )
    write_text(
        ws_alias / "pkg" / "mid.gl",
        """module pkg.mid
import pkg.dep as D

pub fn call_magic(x: u64) -> u64 = D.magic(x)
pub fn pure_leaf(x: u64) -> u64 = x *% 2 +% 1
""",
    )
    write_text(
        ws_alias / "pkg" / "app.gl",
        """module pkg.app
import std.io.*
import pkg.mid as M

fn main() ! IO {
  print_u64(M.call_magic(10))
  print_str(",")
  print_u64(M.pure_leaf(10))
  print_str("\\n")
}
""",
    )
    rm_dep_alias = tmp_base / "dep_alias.grmeta"
    rm_mid_alias = tmp_base / "mid_alias.grmeta"
    subprocess.run(
        [str(live_godel), "emit-rmeta", str(ws_alias / "pkg" / "dep.gl"), "--sysroot", str(ROOT), "--release", "-o", str(rm_dep_alias)],
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [str(live_godel), "emit-rmeta", str(ws_alias / "pkg" / "mid.gl"), "--sysroot", str(ROOT), "--rmeta", str(rm_dep_alias), "--release", "-o", str(rm_mid_alias)],
        check=True,
        capture_output=True,
    )
    mid_alias_bytes = rm_mid_alias.read_bytes()
    assert b"D.magic(x)" not in mid_alias_bytes, "small leaf referencing import alias `D` must be stubbed in .grmeta"
    assert b"x *% 2 +% 1" in mid_alias_bytes, "unrelated small leaf in module with import alias must stay auto-inlinable in .grmeta"
    run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=thin", "pkg:app"], cwd=ws_alias, env=live_env)
    alias_app_bin = ws_alias / "build-out" / "pkg" / "app"
    assert alias_app_bin.is_file()
    out_alias = subprocess.run([str(alias_app_bin)], text=True, capture_output=True, check=True).stdout.strip()
    assert out_alias == "52,21", f"expected M.call_magic(10)==52 and M.pure_leaf(10)==21: got {out_alias!r}"

    # 10. Separate-SCC `x86_64` GLIN01 `--lto=none` vs `--lto=thin` + `gmk prove` on `lto: true` / `--lto=full`
    run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=none", "--platform", "linux-x86_64", "pkg:app"], cwd=ws, env=live_env)
    x64_none_bytes = app_bin.read_bytes()
    assert x64_none_bytes[:4] == b"\x7fELF" and x64_none_bytes[18:20] == b"\x3e\x00", "expected x86_64 ELF64 binary for --lto=none"
    assert b"DEAD_LTO_SENTINEL_9F8E7D6C" in x64_none_bytes, "x86_64 --lto=none should preserve DEAD_LTO_SENTINEL_9F8E7D6C"
    run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=thin", "--platform", "linux-x86_64", "pkg:app"], cwd=ws, env=live_env)
    x64_thin_bytes = app_bin.read_bytes()
    assert x64_thin_bytes[:4] == b"\x7fELF" and x64_thin_bytes[18:20] == b"\x3e\x00", "expected x86_64 ELF64 binary for --lto=thin"
    assert b"DEAD_LTO_SENTINEL_9F8E7D6C" not in x64_thin_bytes, "x86_64 --lto=thin must strip DEAD_LTO_SENTINEL_9F8E7D6C"
    assert len(x64_thin_bytes) < len(x64_none_bytes), f"expected x86_64 --lto=thin ({len(x64_thin_bytes)}) < --lto=none ({len(x64_none_bytes)})"
    p_full_attr = run_cmd(["prove", "--no-daemon", "--release", "pkg:app_full"], cwd=ws, env=live_env)
    assert "Verified" in p_full_attr.stdout, f"expected gmk prove to succeed on lto: true target: {p_full_attr.stdout}"
    p_full_cli = run_cmd(["prove", "--no-daemon", "--release", "--lto=full", "pkg:app"], cwd=ws, env=live_env)
    assert "Verified" in p_full_cli.stdout, f"expected gmk prove to succeed under --lto=full: {p_full_cli.stdout}"

    # 11. `@[priv] impl Ord<Boxed>` operator-overload guard (`EkBin("<")` never spells `"lt"`, including 0-arg retained bodies)
    ws_peq = tmp_base / "priv_eq_ws"
    write_text(ws_peq / ".gitignore", ".godel-cache/\nbuild-out/\n")
    write_text(ws_peq / "build.gl", 'import std.build.*\nworkspace_name("priv_eq_ws")\nmembers(["pkg"])\n')
    write_text(
        ws_peq / "pkg" / "build.gl",
        'import std.build.*\nlib("core", { srcs: ["lib.gl"], vis: Public })\nbin("app", { main: "app.gl", srcs: ["app.gl"], deps: [":core"], vis: Public })\n',
    )
    write_text(
        ws_peq / "pkg" / "lib.gl",
        """module pkg.lib
pub struct Boxed: Data { v: u64 }
@[priv]
impl Ord<Boxed> {
  fn lt(a, b) = a.v < b.v
  fn irrefl(x) = by lia
  fn trans(x, y, z) = by lia
  fn neg_trans(x, y, z) = by lia
}
pub fn mk_boxed(v: u64) -> Boxed = { v }
pub fn less(a: Boxed, b: Boxed) -> bool = a < b
pub fn zero_arg_less() -> bool = mk_boxed(7) < mk_boxed(8)
""",
    )
    write_text(
        ws_peq / "pkg" / "app.gl",
        """module pkg.app
import std.io.*
import pkg.lib.*
fn main() ! IO {
  print_u64(if less(mk_boxed(7), mk_boxed(8)) and not less(mk_boxed(8), mk_boxed(7)) and zero_arg_less() { 1 } else { 0 })
  print_str("\\n")
}
""",
    )
    run_cmd(["build", "--no-daemon", "--scc-actions", "--release", "--lto=thin", "pkg:app"], cwd=ws_peq, env=live_env)
    peq_out = subprocess.run([str(ws_peq / "build-out" / "pkg" / "app")], text=True, capture_output=True, check=True).stdout.strip()
    assert peq_out == "1", f"expected priv Ord<Boxed> less() + zero_arg_less() == 1: got {peq_out!r}"


def _run_gmk_in_pty(args: list[str], cwd: Path, env: dict[str, str]) -> tuple[int, bytes]:
    import pty
    import select

    master_fd, slave_fd = pty.openpty()
    merged = os.environ.copy()
    merged.setdefault("GODEL", GODEL)
    merged.setdefault("GBUILD", GMK)
    merged.setdefault("GMK", GMK)
    merged.pop("NO_COLOR", None)
    merged["TERM"] = "xterm-256color"
    merged.update(env)
    proc = subprocess.Popen(
        [GMK, "--color=always"] + args,
        cwd=str(cwd),
        env=merged,
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        close_fds=True,
    )
    os.close(slave_fd)
    captured = bytearray()
    try:
        while True:
            rlist, _, _ = select.select([master_fd], [], [], 0.05)
            if rlist:
                try:
                    chunk = os.read(master_fd, 4096)
                    if not chunk:
                        break
                    captured.extend(chunk)
                except OSError:
                    break
            elif proc.poll() is not None:
                break
        proc.wait(timeout=60)
    finally:
        os.close(master_fd)
    return proc.returncode, bytes(captured)


def _start_http_grob_gateway(backend_ep: str) -> tuple[str, list[str], object]:
    import http.server
    import threading

    host_s, port_s = backend_ep.split(":")
    be_port = int(port_s)
    seen_auth: list[str] = []

    class GrobHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            auth = self.headers.get("Authorization", "")
            seen_auth.append(auth)
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n)
            if not auth.startswith("Bearer ") or len(auth) < 12:
                self.send_response(403)
                self.end_headers()
                self.wfile.write(b"missing bearer token")
                return
            with socket.create_connection((host_s, be_port), timeout=30) as s:
                s.sendall(len(body).to_bytes(4, "little") + body)
                hdr = b""
                while len(hdr) < 4:
                    hdr += s.recv(4 - len(hdr))
                rlen = int.from_bytes(hdr, "little")
                resp = b""
                while len(resp) < rlen:
                    resp += s.recv(rlen - len(resp))
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), GrobHandler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    return f"http://127.0.0.1:{httpd.server_address[1]}/grob", seen_auth, httpd


def test_gmk_ux_help_pkg_bin_progress_remote_macho_and_login(tmp_base: Path) -> None:
    import base64
    import stat

    print("[11/11] Testing gmk help/fuzzy UX, -p/--bin/bare targets, PTY+pipe live progress, macOS --remote Mach-O, & gmk login...")
    # 1. Top-level help, subcommand help (`gmk help <cmd>` & `gmk <cmd> --help`), version, & fuzzy suggestions
    h_main = run_cmd(["help"], cwd=ROOT)
    for sec in ("Build & Verify:", "Inspect & Workspace:", "Remote & Cluster:", "Options:", "Examples:"):
        assert sec in h_main.stdout, f"missing section {sec!r} in `gmk help`: {h_main.stdout}"
    assert "Run 'gbuild help <COMMAND>' or 'gbuild <COMMAND> --help' for subcommand details." in h_main.stdout

    all_cmds = (
        "build", "check", "prove", "test", "run", "bench", "install",
        "query", "affected", "vendor", "daemon", "login",
        "remote-server", "objfs-server", "worker-server", "scheduler-server",
        "gcs-emulator", "version", "help",
    )
    for c in all_cmds:
        hc1 = run_cmd(["help", c], cwd=ROOT)
        hc2 = run_cmd([c, "--help"], cwd=ROOT)
        assert "Usage: gbuild" in hc1.stdout and hc1.stdout == hc2.stdout, f"help mismatch for {c}"

    hc_sp = subprocess.run([GMK, "help", "--color", "never", "build"], cwd=str(ROOT), text=True, capture_output=True, check=True)
    hc_eq = subprocess.run([GMK, "help", "--color=never", "build"], cwd=str(ROOT), text=True, capture_output=True, check=True)
    assert "Usage: gbuild [build]" in hc_sp.stdout and hc_sp.stdout == hc_eq.stdout
    for unimp in (["build", "--profile-json", "x.json"], ["build", "--explain"], ["worker-server", "--scheduler", "127.0.0.1:9"]):
        ru = run_cmd(unimp, cwd=ROOT, check=False)
        assert ru.returncode == 2 and "unknown option" in ru.stderr, ru.stderr

    ver = run_cmd(["version"], cwd=ROOT)
    assert "gbuild 0.1.0 (" in ver.stdout, ver.stdout

    bad_cmd = run_cmd(["--no-daemon", "nonexistent_target_xyz"], cwd=ROOT, check=False)
    assert bad_cmd.returncode != 0 and "no target or package named 'nonexistent_target_xyz'" in bad_cmd.stderr, bad_cmd.stderr
    bad_def_opt = run_cmd(["--relase"], cwd=ROOT, check=False)
    assert bad_def_opt.returncode == 2 and "a similar option exists: '--release'" in bad_def_opt.stderr, bad_def_opt.stderr
    bad_opt = run_cmd(["build", "--relase"], cwd=ROOT, check=False)
    assert bad_opt.returncode == 2 and "a similar option exists: '--release'" in bad_opt.stderr, bad_opt.stderr
    bad_srv = run_cmd(["remote-server", "--lstn", "127.0.0.1:0"], cwd=ROOT, check=False)
    assert bad_srv.returncode == 2 and "a similar option exists: '--listen'" in bad_srv.stderr, bad_srv.stderr
    bad_login = run_cmd(["login", "--wrte"], cwd=ROOT, check=False)
    assert bad_login.returncode == 2 and "a similar option exists: '--write'" in bad_login.stderr, bad_login.stderr

    # 2. `-p/--package`, `--bin`, bare workspace target resolution, `--` forwarding, & ambiguity errors
    ux_ws = tmp_base / "ux_pkg_bin_ws"
    write_text(ux_ws / "build.gl", 'import std.build.*\nworkspace_name("ux_demo")\nmembers(["gbuild", "tools"])\n')
    write_text(
        ux_ws / "gbuild" / "build.gl",
        'import std.build.*\n'
        'bin("gbuild-cluster", { main: "cm.gl", vis: Public })\n'
        'bin("dup-bin", { main: "cm.gl", vis: Public })\n',
    )
    write_text(
        ux_ws / "gbuild" / "cm.gl",
        'module main\nimport std.io\nfn main() ! IO {\n'
        '  if arg_count() > 0 { print_str("CLUSTER_ARG="); println(f"{arg(0)}") } else { println("CLUSTER_OK") }\n}\n',
    )
    write_text(ux_ws / "tools" / "build.gl", 'import std.build.*\nbin("dup-bin", { main: "t.gl", vis: Public })\n')
    write_text(ux_ws / "tools" / "t.gl", 'module main\nimport std.io\nfn main() ! IO { println("TOOLS_DUP") }\n')

    run_cmd(["build", "--no-daemon", "-p", "gbuild", "--bin", "gbuild-cluster"], cwd=ux_ws)
    assert (ux_ws / "build-out" / "gbuild" / "gbuild-cluster").is_file()
    shutil.rmtree(ux_ws / "build-out")
    run_cmd(["build", "--no-daemon", "--bin", "gbuild-cluster"], cwd=ux_ws)
    assert (ux_ws / "build-out" / "gbuild" / "gbuild-cluster").is_file()
    shutil.rmtree(ux_ws / "build-out")
    run_cmd(["build", "--no-daemon", "gbuild-cluster"], cwd=ux_ws)
    assert (ux_ws / "build-out" / "gbuild" / "gbuild-cluster").is_file()
    r_dd = run_cmd(["run", "--no-daemon", "--bin", "gbuild-cluster", "--", "--help"], cwd=ux_ws)
    assert r_dd.stdout.strip() == "CLUSTER_ARG=--help", f"`-- --help` must forward to child: {r_dd.stdout!r}"
    amb1 = run_cmd(["build", "--no-daemon", "dup-bin"], cwd=ux_ws, check=False)
    assert amb1.returncode != 0 and "gbuild:dup-bin" in amb1.stderr and "tools:dup-bin" in amb1.stderr, amb1.stderr
    amb2 = run_cmd(["build", "--no-daemon", "--bin", "dup-bin"], cwd=ux_ws, check=False)
    assert amb2.returncode != 0 and "gbuild:dup-bin" in amb2.stderr and "tools:dup-bin" in amb2.stderr, amb2.stderr

    # 2b. `query --json`, `install --root`, & package-form `gmk run <pkg>` graph closure isolation
    q_json = json.loads(run_cmd(["query", "--no-daemon", "--json", "..."], cwd=ux_ws).stdout)
    assert "gbuild:gbuild-cluster" in q_json and "tools:dup-bin" in q_json, q_json

    inst_prefix = tmp_base / "custom_install_prefix"
    untouched_ghome = tmp_base / "untouched_ghome"
    run_cmd(
        ["install", "--no-daemon", "--root", str(inst_prefix), "gbuild:gbuild-cluster"],
        cwd=ux_ws,
        env={"GODEL_HOME": str(untouched_ghome)},
    )
    assert (inst_prefix / "bin" / "gbuild-cluster").is_file(), "install --root did not write to <root>/bin"
    assert not (untouched_ghome / "bin" / "gbuild-cluster").exists(), "install --root must not touch $GODEL_HOME/bin"

    pack_ws = tmp_base / "pack_run_ws"
    write_text(pack_ws / "build.gl", 'import std.build.*\nworkspace_name("p_demo")\nmembers(["pack"])\n')
    write_text(
        pack_ws / "pack" / "build.gl",
        'import std.build.*\n'
        'bin("pack", { main: "ok.gl", vis: Public })\n'
        'bin("broken_sibling", { main: "bad.gl", deps: [":absent"], vis: Public })\n',
    )
    write_text(pack_ws / "pack" / "ok.gl", 'module main\nimport std.io\nfn main() ! IO { println("PACK_RUN_OK") }\n')
    write_text(pack_ws / "pack" / "bad.gl", 'module main\nfn main() -> i32 { "NOT_AN_I32" }\n')
    r_pack = run_cmd(["run", "--no-daemon", "pack"], cwd=pack_ws)
    assert r_pack.stdout.strip() == "PACK_RUN_OK", f"package-form run must not compile unrelated targets: {r_pack.stdout!r}"

    # 3. Live PTY (`\r\x1b[2K` `Building [`) + clean erasure AND pipe `[ok] <mod.gl>  <N> function(s)` streaming
    prog_ws = tmp_base / "ux_prog_ws"
    _create_scc_workspace(prog_ws)
    try:
        pipe_res = run_cmd(["build", "--scc-actions", "pkg:app"], cwd=prog_ws)
        assert "[ok] pkg/m0.gl" in pipe_res.stdout and "function" in pipe_res.stdout, pipe_res.stdout
        assert "[ok] pkg/m1.gl" in pipe_res.stdout and "[ok] pkg/m2.gl" in pipe_res.stdout, pipe_res.stdout
        assert "Finished" in pipe_res.stdout and "built," in pipe_res.stdout, pipe_res.stdout
    finally:
        run_cmd(["daemon", "stop"], cwd=prog_ws, check=False)

    pty_ws = tmp_base / "ux_pty_ws"
    _create_scc_workspace(pty_ws)
    try:
        pty_rc, pty_raw = _run_gmk_in_pty(["build", "--scc-actions", "pkg:app"], cwd=pty_ws, env={})
        assert pty_rc == 0, f"PTY build failed (rc={pty_rc}): {pty_raw!r}"
        assert b"\r\x1b[2K" in pty_raw, f"expected transient TTY clear sequence \\r\\x1b[2K in PTY output: {pty_raw!r}"
        assert b"Building" in pty_raw and b"[" in pty_raw, f"missing unified progress bar frames: {pty_raw!r}"
        assert b"Finished" in pty_raw, f"missing Finished line in PTY output: {pty_raw!r}"
        fin_pos = pty_raw.rfind(b"Finished")
        clear_pos = pty_raw.rfind(b"\r\x1b[2K", 0, fin_pos)
        assert clear_pos >= 0, f"transient bar was not cleared with \\r\\x1b[2K before Finished: {pty_raw!r}"
    finally:
        run_cmd(["daemon", "stop"], cwd=pty_ws, check=False)

    # 4. Simulated macOS (`--platform aarch64-apple-darwin --remote=...`) against local Linux `remote-server` -> Mach-O 64 `0xfeedfacf`
    mac_store = tmp_base / "mac_rem_store"
    mac_port_f = tmp_base / "mac_rem.port"
    mac_srv = subprocess.Popen(
        [GMK, "-q", "remote-server", "--listen", "127.0.0.1:0", "--store", str(mac_store), "--port-file", str(mac_port_f)],
        env={**os.environ, "GODEL": GODEL, "GMK": GMK},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    mac_ep = ""
    try:
        deadline = time.monotonic() + 10.0
        while not mac_port_f.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        mac_ep = mac_port_f.read_text(encoding="utf-8").strip()
        mac_ws = tmp_base / "mac_client_ws"
        write_text(mac_ws / "build.gl", 'import std.build.*\nbin("hello_mac", { main: "main.gl", vis: Public })\n')
        write_text(mac_ws / "main.gl", 'module main\nimport std.io\nfn main() ! IO { println("DARWIN_REMOTE_OK") }\n')
        mr = run_cmd(["build", "--no-daemon", "--scc-actions", "--platform", "aarch64-apple-darwin", f"--remote-endpoint={mac_ep}", ":hello_mac"], cwd=mac_ws)
        assert "(remote)" in mr.stdout, mr.stdout
        mac_bin = mac_ws / "build-out" / "hello_mac"
        assert mac_bin.is_file(), "remote Mach-O binary not materialized"
        magic = int.from_bytes(mac_bin.read_bytes()[:4], "little")
        assert magic == 0xFEEDFACF, f"expected Mach-O 64 MH_MAGIC_64 (0xfeedfacf), got {hex(magic)}"
    finally:
        if mac_ep:
            run_cmd(["remote-server", "--stop", mac_ep], cwd=tmp_base, check=False)
        else:
            mac_srv.kill()
        mac_srv.wait(timeout=5)

    # 5. `gmk login` (`0600` `~/.godel/remote.cfg`), bare `--remote` auto-loading, & 5-minute OIDC token refresh
    auth_store = tmp_base / "login_rem_store"
    auth_port_f = tmp_base / "login_rem.port"
    pr_tok = "gmk_pr_11223344556677889900aabbccddeeff"
    main_tok = "gmk_main_ffeeddccbbaa00998877665544332211"
    auth_srv = subprocess.Popen(
        [
            GMK, "-q", "remote-server", "--listen", "127.0.0.1:0", "--store", str(auth_store),
            "--port-file", str(auth_port_f),
            "--auth-read-tokens-env", "TEST_LOGIN_READ_TOKS",
            "--auth-write-tokens-env", "TEST_LOGIN_WRITE_TOKS",
        ],
        env={**os.environ, "GODEL": GODEL, "GMK": GMK, "TEST_LOGIN_READ_TOKS": pr_tok, "TEST_LOGIN_WRITE_TOKS": main_tok},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    auth_ep = ""
    httpd = None
    try:
        deadline = time.monotonic() + 10.0
        while not auth_port_f.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        auth_ep = auth_port_f.read_text(encoding="utf-8").strip()
        gw_url, seen_auth, httpd = _start_http_grob_gateway(auth_ep)
        ghome = tmp_base / "mock_godel_home"
        mock_gcloud = tmp_base / "mock_gcloud.py"
        gcloud_log = tmp_base / "gcloud_calls.log"

        def _make_jwt(exp_ts: int, tag: str) -> str:
            hdr = base64.urlsafe_b64encode(b'{"alg":"RS256"}').rstrip(b"=").decode()
            pl = base64.urlsafe_b64encode(json.dumps({"exp": exp_ts, "sub": tag}).encode()).rstrip(b"=").decode()
            return f"{hdr}.{pl}.sig_{tag}"

        tok_v1 = _make_jwt(int(time.time()) + 1800, "initial")
        tok_v2 = _make_jwt(int(time.time()) + 3600, "refreshed")
        tok_file = tmp_base / "current_id_tok.txt"
        tok_file.write_text(tok_v1, encoding="utf-8")
        write_text(
            mock_gcloud,
            f"""#!/usr/bin/env python3
import sys
from pathlib import Path
Path({str(gcloud_log)!r}).open("a", encoding="utf-8").write(" ".join(sys.argv[1:]) + "\\n")
args = sys.argv[1:]
if args[:2] == ["storage", "cat"]:
    uri = args[2]
    if uri.endswith("/endpoint"):
        print({gw_url!r})
    elif uri.endswith("/pr_token"):
        print({pr_tok!r})
    elif uri.endswith("/main_token"):
        print({main_tok!r})
    sys.exit(0)
if args[:2] == ["auth", "print-identity-token"]:
    print(Path({str(tok_file)!r}).read_text(encoding="utf-8").strip())
    sys.exit(0)
sys.exit(1)
""",
        )
        os.chmod(mock_gcloud, 0o755)
        login_env = {"GODEL_HOME": str(ghome), "GBUILD_GCLOUD": str(mock_gcloud)}
        for k_rm in ("GMK_REMOTE", "GMK_REMOTE_TOKEN", "GMK_REMOTE_ID_TOKEN", "GMK_REMOTE_READ_ONLY"):
            login_env[k_rm] = ""
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("GMK_REMOTE") and not k.startswith("GBUILD_REMOTE")}
        clean_env.update({"GODEL": GODEL, "GMK": GMK, "GODEL_HOME": str(ghome), "GBUILD_GCLOUD": str(mock_gcloud)})

        lg = subprocess.run([GMK, "--color=never", "login", "--write"], cwd=str(tmp_base), env=clean_env, text=True, capture_output=True, check=True)
        cfg_file = ghome / "remote.cfg"
        assert cfg_file.is_file() and "Authenticated remote execution" in lg.stdout, lg.stdout
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600, f"expected 0600 on remote.cfg, got {oct(cfg_file.stat().st_mode)}"

        # Fresh cached token (> 5 min left): `gmk build --remote` succeeds WITHOUT calling gcloud!
        gcloud_log.write_text("", encoding="utf-8")
        tok_file.write_text(tok_v2, encoding="utf-8")
        lws = tmp_base / "login_client_ws"
        write_text(lws / "build.gl", 'import std.build.*\nbin("hi", { main: "m.gl", vis: Public })\n')
        write_text(lws / "m.gl", 'module main\nimport std.io\nfn main() ! IO { println("LOGIN_RBE_OK") }\n')
        rb1 = subprocess.run([GMK, "--color=never", "build", "--no-daemon", "--remote", ":hi"], cwd=str(lws), env=clean_env, text=True, capture_output=True, check=True)
        assert "(remote)" in rb1.stdout, rb1.stdout
        assert gcloud_log.read_text(encoding="utf-8").strip() == "", "fresh >5m token must NOT invoke gcloud"
        assert f"Bearer {tok_v1}" in seen_auth, seen_auth

        # Near-expiry token (120s < 300s 5-min window): transparently refreshes via gcloud & rewrites 0600 remote.cfg!
        near_exp = int(time.time()) + 120
        old_lines = [ln for ln in cfg_file.read_text(encoding="utf-8").splitlines() if not ln.startswith("id_token_exp=")]
        old_lines.append(f"id_token_exp={near_exp}")
        cfg_file.write_text("\n".join(old_lines) + "\n", encoding="utf-8")
        os.chmod(cfg_file, 0o600)
        seen_auth.clear()
        rb2 = subprocess.run([GMK, "--color=never", "build", "--no-daemon", "--no-cache", "--remote", ":hi"], cwd=str(lws), env=clean_env, text=True, capture_output=True, check=True)
        assert rb2.returncode == 0
        assert "print-identity-token" in gcloud_log.read_text(encoding="utf-8"), "near-expiry (<5m) token must refresh via gcloud"
        assert f"Bearer {tok_v2}" in seen_auth, f"expected refreshed bearer token, got {seen_auth}"
        assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600

        # Verify `gmk login` creates temp file with O_CREAT|O_EXCL & 0600 (never 0644), even under umask 0000!
        if shutil.which("strace"):
            tr_file = tmp_base / "login_open.strace"
            subprocess.run(
                ["bash", "-c", f'umask 0000 && exec strace -e trace=openat -o "{tr_file}" "{GMK}" --color=never login --no-verify'],
                cwd=str(tmp_base),
                env=clean_env,
                check=True,
                capture_output=True,
            )
            tr_txt = tr_file.read_text(encoding="utf-8")
            tmp_opens = [ln for ln in tr_txt.splitlines() if "remote.cfg.tmp" in ln]
            assert tmp_opens and all("O_EXCL" in ln and "0600" in ln and "0644" not in ln for ln in tmp_opens), tr_txt
            assert stat.S_IMODE(cfg_file.stat().st_mode) == 0o600
            saved_before = cfg_file.read_bytes()
            inj = subprocess.run(
                [
                    "strace", "-e", "trace=renameat", "-e", "inject=renameat:error=EIO",
                    GMK, "--color=never", "login", "--no-verify",
                ],
                cwd=str(tmp_base),
                env=clean_env,
                capture_output=True,
                text=True,
            )
            assert inj.returncode != 0
            assert cfg_file.is_file() and cfg_file.read_bytes() == saved_before, "failed renameat must preserve existing remote.cfg"

        # Stop remote gateway & verify builds WITHOUT `--remote` stay 100% local even when `remote.cfg` exists!
        httpd.shutdown()
        httpd = None
        seen_auth.clear()
        rb_local1 = subprocess.run(
            [GMK, "--color=never", "build", "--no-daemon", "--no-cache", "--remote-fallback=error", ":hi"],
            cwd=str(lws),
            env=clean_env,
            text=True,
            capture_output=True,
            check=True,
        )
        assert "(remote)" not in rb_local1.stdout and len(seen_auth) == 0, rb_local1.stdout
        rb_local2 = subprocess.run(
            [GMK, "--color=never", "build", "--no-daemon", "--no-cache", "--remote=false", "--remote-fallback=error", ":hi"],
            cwd=str(lws),
            env=clean_env,
            text=True,
            capture_output=True,
            check=True,
        )
        assert "(remote)" not in rb_local2.stdout and len(seen_auth) == 0, rb_local2.stdout
    finally:
        if httpd is not None:
            httpd.shutdown()
        if auth_ep:
            run_cmd(["remote-server", "--stop", auth_ep], cwd=tmp_base, env={"GMK_REMOTE_TOKEN": main_tok}, check=False)
        else:
            auth_srv.kill()
        auth_srv.wait(timeout=5)


def test_default_build_action_and_option_a_specs(tmp_base: Path) -> None:
    print("[12/12] Testing default `gbuild` action and Go-style Option-A target specs (`./...`, `...`, `pkg/dir`, `pkg:target`, `:target`, `@ext:target`)...")
    ws = tmp_base / "option_a_ws"
    write_text(ws / ".gitignore", ".godel-cache/\nbuild-out/\n")
    write_text(
        ws / "workspace.gl",
        """import std.gbuild
open std.gbuild

pub fn workspace(mut w: Workspace) {
  w.name("opt_a")
  w.vendor_repo("ext_util", { path: "vendor/ext_util" })
}
""",
    )
    write_text(
        ws / "build.gl",
        'workspace_name("opt_a")\nmembers(["pkg/core", "pkg/storage", "app"])\n',
    )
    write_text(
        ws / "vendor/ext_util/build.gl",
        'py_lib("ext_util", { srcs: ["ext_util.py"], vis: Public })\n',
    )
    write_text(ws / "vendor/ext_util/ext_util.py", "def tag():\n    return 'EXT_OK'\n")

    write_text(
        ws / "pkg/core/build.gl",
        'lib("util", { root: "util.gl", srcs: ["util.gl"], vis: Public })\n',
    )
    write_text(ws / "pkg/core/util.gl", "module pkg.core.util\npub fn answer() -> i64 = 42\n")

    write_text(
        ws / "pkg/storage/build.gl",
        """bin("kvstore", { main: "kvstore.gl", srcs: ["kvstore.gl"], deps: ["pkg/core:util"], vis: Public })
bin("erasure", { main: "erasure.gl", srcs: ["erasure.gl"], vis: Public })
""",
    )
    write_text(
        ws / "pkg/storage/kvstore.gl",
        'module main\nimport std.io\nimport pkg.core.util.{answer}\nfn main() ! IO { println(f"KV={answer()}") }\n',
    )
    write_text(
        ws / "pkg/storage/erasure.gl",
        'module main\nimport std.io\nfn main() ! IO { println("ER=OK") }\n',
    )

    write_text(
        ws / "app/build.gl",
        'py_bin("cli", { main: "cli.py", deps: ["@ext_util:ext_util"], vis: Public })\n',
    )
    write_text(ws / "app/cli.py", "import ext_util\nprint(ext_util.tag())\n")

    # 1. `gbuild query ...` returns clean Option-A labels with ZERO `//`
    q_all = run_cmd(["query", "--no-daemon", "..."], cwd=ws).stdout.strip().splitlines()
    assert "//" not in "\n".join(q_all), f"found legacy '//' in query output: {q_all}"
    for want in ("app:cli", "pkg/core:util", "pkg/storage:erasure", "pkg/storage:kvstore"):
        assert want in q_all, f"missing {want} in {q_all}"
    q_ext = run_cmd(["query", "--no-daemon", "deps(app:cli)"], cwd=ws).stdout.strip().splitlines()
    assert q_ext == ["@ext_util:ext_util", "app:cli"], q_ext

    # 2. Bare `gbuild --no-daemon` (0 targets, default `build` action!) at workspace root with 0 root targets -> builds whole workspace
    r_bare = run_cmd(["--no-daemon"], cwd=ws)
    assert "[gbuild]" in r_bare.stdout, r_bare.stdout
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert (ws / "build-out/pkg/storage/erasure").is_file()
    assert (ws / "build-out/app/cli").is_file()

    # 3. `gbuild --no-daemon .` at workspace root -> builds whole workspace when root has no targets
    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", "."], cwd=ws)
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert (ws / "build-out/app/cli").is_file()

    # 4. `gbuild --no-daemon pkg/storage` (bare package dir, default `build` action) -> builds ALL targets in pkg/storage only
    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", "pkg/storage"], cwd=ws)
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert (ws / "build-out/pkg/storage/erasure").is_file()
    assert not (ws / "build-out/app/cli").exists()

    # 5. `gbuild --no-daemon --release pkg/storage:kvstore` (flag before target, default `build` action)
    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", "--release", "pkg/storage:kvstore"], cwd=ws)
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert not (ws / "build-out/pkg/storage/erasure").exists()
    kv_out = subprocess.run([str(ws / "build-out/pkg/storage/kvstore")], text=True, capture_output=True, check=True)
    assert kv_out.stdout.strip() == "KV=42", kv_out.stdout

    # 6. Subdirectory relative specs: `gbuild`, `gbuild .`, `gbuild :kvstore`, `gbuild ./...`, `gbuild ./storage`, `gbuild ...`
    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", ":kvstore"], cwd=ws / "pkg/storage")
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert not (ws / "build-out/pkg/storage/erasure").exists()

    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", "./storage"], cwd=ws / "pkg")
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert (ws / "build-out/pkg/storage/erasure").is_file()
    assert not (ws / "build-out/app/cli").exists()

    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", "./..."], cwd=ws / "pkg")
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert not (ws / "build-out/app/cli").exists()

    # `gbuild ...` from deep subdirectory builds the ENTIRE workspace (including `app:cli`)!
    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", "..."], cwd=ws / "pkg/storage")
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert (ws / "build-out/app/cli").is_file()

    # `gbuild @ext_util:ext_util`, `@ext_util:all`, `@ext_util/...`, `-p storage`, `-vq query`, & missing dir error
    run_cmd(["--no-daemon", "@ext_util:ext_util"], cwd=ws)
    run_cmd(["--no-daemon", "@ext_util:all"], cwd=ws)
    run_cmd(["--no-daemon", "@ext_util/..."], cwd=ws)
    r_cli = run_cmd(["run", "--no-daemon", "app:cli"], cwd=ws)
    assert r_cli.stdout.strip() == "EXT_OK", r_cli.stdout

    shutil.rmtree(ws / "build-out")
    run_cmd(["--no-daemon", "-p", "storage"], cwd=ws)
    assert (ws / "build-out/pkg/storage/kvstore").is_file()
    assert (ws / "build-out/pkg/storage/erasure").is_file()
    assert not (ws / "build-out/app/cli").exists()

    q_vq = run_cmd(["-vq", "query", "--no-daemon", "pkg/storage:kvstore"], cwd=ws)
    assert "pkg/storage:kvstore" in q_vq.stdout, q_vq.stdout

    bad_sub = run_cmd(["--no-daemon", "bogus/..."], cwd=ws, check=False)
    assert bad_sub.returncode != 0 and "no directory 'bogus'" in bad_sub.stderr, bad_sub.stderr
    bad_q = run_cmd(["query", "--no-daemon", "bogus/..."], cwd=ws, check=False)
    assert bad_q.returncode != 0 and "no directory 'bogus'" in bad_q.stderr, bad_q.stderr


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="godel-bzl-e2e-") as td:
        base = Path(td)
        test_purity_and_visibility_rejection(base)
        test_hermetic_landlock_and_netns(base)
        test_polyglot_daemon_query_vendor_affected(base)
        test_parallel_wave_scaling(base)
        test_bootstrap_fixpoint_rule(base)
        test_remote_objfs_and_build_without_bytes(base)
        test_cargo_workspace_coexistence(base)
        test_unified_build_gl_deps_multiversion_and_cli(base)
        test_scc_dag_early_cutoff_prove_and_remote_resilience(base)
        test_thin_lto_dead_strip_inlining_and_full_lto(base)
        test_gmk_ux_help_pkg_bin_progress_remote_macho_and_login(base)
        test_default_build_action_and_option_a_specs(base)
    print("\nALL 12 BUILD SYSTEM E2E SUITES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
