#!/usr/bin/env python3
"""Live GCP GKE Cluster + Real Google Cloud Storage (GCS) Durability Verification.

Tests the deployed GKE cluster (`godel-build` namespace) end-to-end:
  1. Polyglot remote build (`godel_lib` with `proved: true`, `godel_bin`, `godel_test`,
     `cc_lib`, `cc_test`, `py_test`, and `oci_image`) via `kubectl port-forward` to `godel-scheduler`.
  2. Verifies real BLAKE3 `cas/` blobs and `ac/*.gac` entries landed in `gs://<PROJECT>-godel-objfs`
     from the `FROM scratch` `godel-objfs` pods using pure-Godel TLS 1.3 + GKE Workload Identity.
  3. Verifies Client 2 (fresh checkout) gets 100% `(remote cached)` hits.
  4. Disaster recovery test on real GKE: scales `godel-objfs` to 0, deletes BOTH Hyperdisk PVCs,
     recreates brand-new empty SSD PVCs, and proves Client 3 cold-restores 100% of cached
     artifacts directly from `gs://<PROJECT>-godel-objfs`!
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GMK = str(REPO_ROOT / "bin" / "gmk")


def run(cmd, cwd=None, check=True, env=None):
    merged_env = os.environ.copy()
    merged_env["CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT"] = ""
    if env:
        merged_env.update(env)
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, env=merged_env)
    if check and p.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={p.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}"
        )
    return p


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def write(p: Path, content: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def make_polyglot_ws(ws: Path, port: int, nonce: int):
    write(ws / "workspace.gl", f"""module workspace
import std.build

pub fn workspace(mut w: Workspace) {{
  w.name("gke_live_demo")
  w.remote({{
    endpoint: "127.0.0.1:{port}"
    download_toplevel_only: true
  }})
}}
""")
    write(ws / "math" / "vec.gl", f"""module math.vec

pub fn weighted(a: i64, b: i64) -> i64
  requires bounded: 0 <= a and a <= 10000 and 0 <= b and b <= 10000
  ensures non_neg: result >= 0
{{
  // run_nonce={nonce}
  3 * a + 4 * b
}}
""")
    write(ws / "math" / "vec_test.gl", """module main
import std.io
import math.vec

fn main() ! IO {
  if weighted(5, 6) != 39 {
    eprintln("bad weighted")
    exit(1)
  }
  println("gke godel_test ok")
}
""")
    write(ws / "math" / "build.gl", """import std.build.*

godel_lib("vec", {
  srcs: ["vec.gl"]
  proved: true
  vis: Public
})

godel_test("vec_test", {
  srcs: ["vec_test.gl"]
  deps: [":vec"]
  proved: true
  vis: Public
})
""")
    write(ws / "native" / "crc.h", "int crc_mix(int a, int b);\n")
    write(ws / "native" / "crc.c", f'#include "crc.h"\n// run_nonce={nonce}\nint crc_mix(int a, int b) {{ return (a * 31) ^ (b + 17); }}\n')
    write(ws / "native" / "crc_test.c", """#include <stdio.h>
#include "crc.h"
int main(void) {
  int v = crc_mix(10, 5);
  if (v != ((10 * 31) ^ 22)) return 1;
  printf("gke cc_test ok (%d)\\n", v);
  return 0;
}
""")
    write(ws / "native" / "build.gl", """import std.build.*

cc_lib("crc", {
  srcs: ["crc.c"]
  hdrs: ["crc.h"]
  vis: Public
})

cc_test("crc_test", {
  srcs: ["crc_test.c"]
  deps: [":crc"]
  vis: Public
})
""")
    write(ws / "scripts" / "check_py.py", f"""import sys
# run_nonce={nonce}
assert sys.version_info >= (3, 9)
print("gke py_test ok")
""")
    write(ws / "scripts" / "build.gl", """import std.build.*

py_test("check_py", {
  main: "check_py.py"
  srcs: ["check_py.py"]
  vis: Public
})
""")
    write(ws / "app" / "main.gl", """module main
import std.io
import math.vec

fn main() ! IO {
  let v = weighted(10, 20)
  println(f"gke_app_result={v}")
}
""")
    write(ws / "app" / "build.gl", """import std.build.*

godel_bin("gke_app", {
  srcs: ["main.gl"]
  deps: ["//math:vec"]
  proved: true
  vis: Public
})
""")


def wait_port(port: int, timeout_s: float = 20.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"port-forward 127.0.0.1:{port} did not become ready")


def main():
    project_id = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GODEL_RBE_PROJECT", os.environ.get("PROJECT_ID", "my-rbe-project"))
    gcs_bucket = f"{project_id}-godel-objfs"
    pf_port = free_port()

    env = os.environ.copy()
    env["CLOUDSDK_AUTH_IMPERSONATE_SERVICE_ACCOUNT"] = ""
    env["CLOUDSDK_CORE_PROJECT"] = project_id
    env["CLOUDSDK_BILLING_QUOTA_PROJECT"] = project_id

    pf = subprocess.Popen(
        ["kubectl", "-n", "godel-build", "port-forward", "svc/godel-scheduler", f"{pf_port}:9090"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    tmp_root = Path(tempfile.mkdtemp(prefix="godel_gke_live_"))
    try:
        wait_port(pf_port)
        nonce = int(time.time())
        print(f"=== [1/4] Client 1: Cold polyglot build + gkernel prove + test on live GKE cluster ({project_id}, nonce={nonce}) ===")
        ws1 = tmp_root / "client1"
        make_polyglot_ws(ws1, pf_port, nonce)
        t0 = time.perf_counter()
        r1 = run([GMK, "test", "--no-daemon", "//..."], cwd=str(ws1))
        t1 = (time.perf_counter() - t0) * 1000.0
        print(r1.stdout.strip())
        assert "(remote)" in r1.stdout, f"expected remote execution on GKE:\n{r1.stdout}"
        assert "3 tests passed" in r1.stdout, f"expected 3 polyglot tests passed:\n{r1.stdout}"
        print(f"  [OK] Cold GKE polyglot build+prove+test (Godel + C + Python) finished in {t1:.0f} ms")

        print(f"=== [2/4] Verifying real GCS durability objects in gs://{gcs_bucket} ===")
        ls_out = run(["gcloud", "storage", "ls", "-r", f"gs://{gcs_bucket}", f"--project={project_id}"])
        cas_objs = [ln for ln in ls_out.stdout.splitlines() if "/cas/" in ln and not ln.endswith(":")]
        ac_objs = [ln for ln in ls_out.stdout.splitlines() if "/ac/" in ln and ln.endswith(".gac")]
        print(f"  [OK] Real GCS bucket contains {len(cas_objs)} CAS blobs and {len(ac_objs)} GAC01 action-cache records!")
        assert len(cas_objs) >= 5, f"expected >=5 CAS blobs in GCS, got:\n{ls_out.stdout}"
        assert len(ac_objs) >= 4, f"expected >=4 GAC01 entries in GCS, got:\n{ls_out.stdout}"

        print("=== [3/4] Client 2: Fresh checkout hitting warm GKE ObjFS SSD ring ===")
        ws2 = tmp_root / "client2"
        make_polyglot_ws(ws2, pf_port, nonce)
        t0 = time.perf_counter()
        r2 = run([GMK, "test", "--no-daemon", "//..."], cwd=str(ws2))
        t2 = (time.perf_counter() - t0) * 1000.0
        print(r2.stdout.strip())
        assert "0 built" in r2.stdout and "3 cached" in r2.stdout, f"expected 100% GKE remote cache hit:\n{r2.stdout}"
        print(f"  [OK] Fresh Client 2 got 100% GKE `(remote cached)` in {t2:.0f} ms!")

        print("=== [4/4] GKE Disaster Recovery: Wiping BOTH ObjFS Hyperdisk PVCs & cold-restoring from real GCS ===")
        run(["kubectl", "-n", "godel-build", "scale", "statefulset/godel-objfs", "--replicas=0"])
        run(["kubectl", "-n", "godel-build", "wait", "--for=delete", "pod/godel-objfs-0", "--timeout=120s"], check=False)
        run(["kubectl", "-n", "godel-build", "wait", "--for=delete", "pod/godel-objfs-1", "--timeout=120s"], check=False)
        run(["kubectl", "-n", "godel-build", "delete", "pvc", "ssd-cas-godel-objfs-0", "ssd-cas-godel-objfs-1"])
        run(["kubectl", "-n", "godel-build", "scale", "statefulset/godel-objfs", "--replicas=2"])
        run(["kubectl", "-n", "godel-build", "rollout", "status", "statefulset/godel-objfs", "--timeout=240s"])
        time.sleep(2.0)

        ws3 = tmp_root / "client3"
        make_polyglot_ws(ws3, pf_port, nonce)
        t0 = time.perf_counter()
        r3 = run([GMK, "test", "--no-daemon", "//..."], cwd=str(ws3))
        t3 = (time.perf_counter() - t0) * 1000.0
        print(r3.stdout.strip())
        assert "0 built" in r3.stdout and "(remote cached)" in r3.stdout, f"expected GCS cold restore:\n{r3.stdout}"
        r_run = run([GMK, "run", "--no-daemon", "//app:gke_app"], cwd=str(ws3))
        assert r_run.stdout.strip() == "gke_app_result=110", f"unexpected app output: {r_run.stdout}"
        print(f"  [OK] Cold GKE recovery from real GCS (`gs://{gcs_bucket}`) succeeded in {t3:.0f} ms (`gke_app_result=110`)!")
        print("\nALL 4/4 LIVE GKE + REAL GCS CLUSTER VERIFICATION SUITES PASSED!")
    finally:
        pf.terminate()
        try:
            pf.wait(timeout=5)
        except Exception:
            pf.kill()
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
