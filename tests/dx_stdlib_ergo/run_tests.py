#!/usr/bin/env python3
"""DX_5 Stdlib Ergonomics verification & e2e test runner.

Verifies all mandatory gates:
  1. 0 `! Div` and 0 `axiom` in every modified/added std/ and test file.
  2. Stale pre-self-host header comments purged from std/prelude.gl and std/io.gl.
  3. `./bin/godel fmt --check` on every modified/added .gl file.
  4. `./bin/godel lint --strict` on every modified/added .gl file.
  5. 100% `./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500` on every
     modified/added .gl file (including std/prelude.gl!).
  6. `./bin/godel check --no-cache godelc/cli/godel.gl` passes with 0 errors.
  7. Native build & runtime execution of all end-to-end tests:
     - Zero-import prelude Vec/Slice test
     - `import std.vec` + `std.slice` test
     - `bstr`-grade `str` & `Slice<u8>` methods test
     - `std.path` + OS `std.env` test
     - `std/fs.gl` verbatim native filesystem e2e test
"""

import os
import re
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.path.join(ROOT, "bin", "godel")

MODIFIED_STD = [
    "std/prelude.gl",
    "std/io.gl",
    "std/text.gl",
    "std/path.gl",
    "std/fs.gl",
    "std/env.gl",
]

TEST_FILES = [
    "tests/dx_stdlib_ergo/test_prelude_zero_import.gl",
    "tests/dx_stdlib_ergo/test_prelude_with_vec.gl",
    "tests/dx_stdlib_ergo/test_bstr_text.gl",
    "tests/dx_stdlib_ergo/test_path_env.gl",
]

ALL_FILES = MODIFIED_STD + TEST_FILES


def run(cmd, cwd=ROOT, env=None):
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    out = []
    for line in text.splitlines():
        out.append(re.sub(r"//.*", "", line))
    return "\n".join(out)


def gate_no_div_no_axiom():
    bad = []
    for rel in ALL_FILES:
        raw = open(os.path.join(ROOT, rel), "r", encoding="utf-8").read()
        code = strip_comments(raw)
        for idx, line in enumerate(code.splitlines(), 1):
            if re.search(r"!\s*(\{[^}]*\bDiv\b|Div\b)", line):
                bad.append(f"{rel}:{idx}: unexpected ! Div")
            if re.match(r"^\s*axiom\b", line):
                bad.append(f"{rel}:{idx}: unexpected axiom")
    ok = len(bad) == 0
    print(f"[1/7] 0 ! Div & 0 axioms ({len(ALL_FILES)} files): {'PASS' if ok else 'FAIL'}")
    for b in bad:
        print(f"  {b}")
    return ok


def gate_no_stale_headers():
    stale_patterns = [
        ("std/prelude.gl", "library that has not been written"),
        ("std/prelude.gl", "stage-0 front end"),
        ("std/io.gl", "stage-0 program"),
        ("std/io.gl", "compiler/STAGE0.md"),
        ("std/io.gl", "def main (u : Unit)"),
    ]
    bad = []
    for rel, pat in stale_patterns:
        text = open(os.path.join(ROOT, rel), "r", encoding="utf-8").read()
        if pat in text:
            bad.append(f"{rel}: stale pattern {pat!r} still present")
    ok = len(bad) == 0
    print(f"[2/7] Stale pre-self-host headers purged: {'PASS' if ok else 'FAIL'}")
    for b in bad:
        print(f"  {b}")
    return ok


def gate_fmt():
    r = run([GODEL, "fmt", "--check"] + ALL_FILES)
    ok = r.returncode == 0
    print(f"[3/7] godel fmt --check ({len(ALL_FILES)} files): {'PASS' if ok else 'FAIL'}")
    if not ok:
        print((r.stdout + "\n" + r.stderr).strip()[:1200])
    return ok


def gate_lint():
    r = run([GODEL, "lint", "--strict"] + ALL_FILES)
    ok = r.returncode == 0
    print(f"[4/7] godel lint --strict ({len(ALL_FILES)} files): {'PASS' if ok else 'FAIL'}")
    if not ok:
        print((r.stdout + "\n" + r.stderr).strip()[:1200])
    return ok


def gate_prove():
    t0 = time.time()
    all_ok = True
    for rel in ALL_FILES:
        r = run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", rel])
        lines = [ln for ln in (r.stdout + "\n" + r.stderr).splitlines() if ln.strip()]
        summary = lines[-1] if lines else ""
        ok = r.returncode == 0 and "[ok]" in summary
        print(f"      prove {rel:52s}: {'PASS' if ok else 'FAIL'} — {summary}")
        if not ok:
            all_ok = False
            print((r.stdout + "\n" + r.stderr).strip()[:1200])
    dt = time.time() - t0
    print(f"[5/7] 100% godel prove --no-cache --strict-slow ({len(ALL_FILES)} files): {'PASS' if all_ok else 'FAIL'} ({dt:.1f}s)")
    return all_ok


def gate_godelc_check():
    t0 = time.time()
    r = run([GODEL, "check", "--no-cache", "godelc/cli/godel.gl"])
    dt = time.time() - t0
    ok = r.returncode == 0
    print(f"[6/7] godel check --no-cache godelc/cli/godel.gl: {'PASS' if ok else 'FAIL'} ({dt:.1f}s)")
    if not ok:
        print((r.stdout + "\n" + r.stderr).strip()[:1200])
    return ok


FS_HARNESS_FOOTER = """
fn fs_test_bytes_eq(a: Slice<u8>, b: Slice<u8>) -> bool {
  if a.len != b.len {
    return false
  }
  for i in 0..a.len {
    if a[i] != b[i] {
      return false
    }
  }
  true
}

fn run_fs_e2e(root: Slice<u8>) -> bool ! {IO, Alloc} {
  let nested = Path.join(root, b"sub1/sub2")
  match Fs.create_dir_all(nested[..]) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  match Fs.create_dir_all(nested[..]) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  if not Fs.path_exists(nested[..]) or not Fs.is_dir(nested[..]) or Fs.is_file(nested[..]) {
    return false
  }
  let hello_path = Path.join(nested[..], b"hello.txt")
  let utf8_msg = b"hello world\\nutf8: \\xc3\\xa9\\n"
  match Fs.write(hello_path[..], utf8_msg) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  if not Fs.path_exists(hello_path[..]) or not Fs.is_file(hello_path[..]) or Fs.is_dir(hello_path[..]) {
    return false
  }
  match Fs.read(hello_path[..]) {
    Ok(bs) => if not fs_test_bytes_eq(bs[..], utf8_msg) {
      return false
    }
    Err(_) => {
      return false
    }
  }
  match Fs.read_to_string(hello_path[..]) {
    Ok(bs) => if not fs_test_bytes_eq(bs[..], utf8_msg) {
      return false
    }
    Err(_) => {
      return false
    }
  }
  let bad_path = Path.join(nested[..], b"bad.bin")
  var bad_bytes: Vec<u8> = Vec.new()
  bad_bytes.push(0xFF)
  bad_bytes.push(0xFE)
  match Fs.write(bad_path[..], bad_bytes[..]) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  match Fs.read_to_string(bad_path[..]) {
    Err(FsInvalidUtf8) => ()
    _ => {
      return false
    }
  }
  let missing = Path.join(nested[..], b"does_not_exist.txt")
  if Fs.path_exists(missing[..]) {
    return false
  }
  match Fs.read(missing[..]) {
    Err(FsNotFound) => ()
    _ => {
      return false
    }
  }
  match Fs.read(b"") {
    Err(FsInvalidPath) => ()
    _ => {
      return false
    }
  }
  match Fs.read_dir(nested[..]) {
    Ok(entries) => {
      if entries.len != 2 {
        return false
      }
      if not fs_test_bytes_eq(entries[0][..], b"bad.bin") or not fs_test_bytes_eq(entries[1][..], b"hello.txt") {
        return false
      }
    }
    Err(_) => {
      return false
    }
  }
  match Fs.metadata(hello_path[..]) {
    Ok(m) => {
      if m.size != utf8_msg.len as u64 or not m.is_file or m.is_dir {
        return false
      }
    }
    Err(_) => {
      return false
    }
  }
  match Fs.metadata(nested[..]) {
    Ok(m) => {
      if not m.is_dir or m.is_file {
        return false
      }
    }
    Err(_) => {
      return false
    }
  }
  let moved_path = Path.join(nested[..], b"moved.txt")
  match Fs.rename(hello_path[..], moved_path[..]) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  if Fs.path_exists(hello_path[..]) or not Fs.path_exists(moved_path[..]) {
    return false
  }
  match Fs.read_bytes(moved_path[..]) {
    Ok(bs) => if not fs_test_bytes_eq(bs[..], utf8_msg) {
      return false
    }
    Err(_) => {
      return false
    }
  }
  match Fs.remove_file(moved_path[..]) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  if Fs.path_exists(moved_path[..]) {
    return false
  }
  match Fs.remove_file(moved_path[..]) {
    Err(FsNotFound) => ()
    _ => {
      return false
    }
  }
  match Fs.remove_file(bad_path[..]) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  match Fs.remove_dir(nested[..]) {
    Ok(()) => ()
    Err(_) => {
      return false
    }
  }
  if Fs.path_exists(nested[..]) {
    return false
  }
  true
}

fn main() ! {IO, Alloc} {
  let n = arg_count()
  if n < 1 { exit(2) }
  let root = arg(0)
  if not run_fs_e2e(root.as_bytes) { exit(3) }
  print_str("PASS: test_std_fs_verbatim\\n")
}
"""


def gate_native_e2e():
    t0 = time.time()
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="godel-dx5-") as tmp:
        for rel in TEST_FILES:
            stem = os.path.splitext(os.path.basename(rel))[0]
            out_bin = os.path.join(tmp, stem)
            rb = run([GODEL, "build", rel, "-o", out_bin])
            if rb.returncode != 0:
                print(f"      build {stem}: FAIL")
                print((rb.stdout + "\n" + rb.stderr).strip()[:1200])
                all_ok = False
                continue
            if stem == "test_path_env":
                env = os.environ.copy()
                env["GODEL_DX5_TEST_VAR"] = "burntsushi-grade"
                env["GODEL_DX5_EXPECTED_CWD"] = os.path.realpath(tmp)
                env["PWD"] = "/intentionally_wrong_pwd"
                env.pop("GODEL_DX5_DEFINITELY_UNSET_999", None)
                rr = run([out_bin, "sentinel-arg"], cwd=tmp, env=env)
            else:
                rr = run([out_bin], cwd=tmp)
            ok = rr.returncode == 0 and f"PASS: {stem}" in rr.stdout
            print(f"      run   {stem:30s}: {'PASS' if ok else 'FAIL'} — {rr.stdout.strip()}")
            if not ok:
                all_ok = False
                print(f"        rc={rr.returncode} stderr={rr.stderr.strip()[:400]}")

        # Build & run verbatim std/fs.gl native harness (directly exercises every Fs.* API on disk)
        fs_src = open(os.path.join(ROOT, "std", "fs.gl"), "r", encoding="utf-8").read()
        fs_harness = fs_src.replace("module std.fs\n", "module test_std_fs_verbatim\nimport std.text\n", 1) + "\n" + FS_HARNESS_FOOTER
        fs_gl = os.path.join(tmp, "test_std_fs_verbatim.gl")
        fs_bin = os.path.join(tmp, "test_std_fs_verbatim")
        with open(fs_gl, "w", encoding="utf-8") as fh:
            fh.write(fs_harness)
        rb = run([GODEL, "build", fs_gl, "-o", fs_bin])
        if rb.returncode != 0:
            print("      build test_std_fs_verbatim          : FAIL")
            print((rb.stdout + "\n" + rb.stderr).strip()[:1200])
            all_ok = False
        else:
            fs_root = os.path.join(tmp, "fs_root")
            os.makedirs(fs_root, exist_ok=True)
            rr = run([fs_bin, fs_root], cwd=tmp)
            ok = rr.returncode == 0 and "PASS: test_std_fs_verbatim" in rr.stdout
            print(f"      run   {'test_std_fs_verbatim':30s}: {'PASS' if ok else 'FAIL'} — {rr.stdout.strip()}")
            if not ok:
                all_ok = False
                print(f"        rc={rr.returncode} stderr={rr.stderr.strip()[:400]}")

    dt = time.time() - t0
    print(f"[7/7] Native e2e tests ({len(TEST_FILES) + 1} binaries): {'PASS' if all_ok else 'FAIL'} ({dt:.1f}s)")
    return all_ok


def main():
    print("=== DX_5 Stdlib Ergonomics Gate Suite ===")
    results = [
        gate_no_div_no_axiom(),
        gate_no_stale_headers(),
        gate_fmt(),
        gate_lint(),
        gate_prove(),
        gate_godelc_check(),
        gate_native_e2e(),
    ]
    if all(results):
        print("\nALL DX_5 STDLIB ERGONOMICS GATES PASSED!")
        return 0
    print("\nDX_5 STDLIB ERGONOMICS GATES FAILED!")
    return 1


if __name__ == "__main__":
    sys.exit(main())
