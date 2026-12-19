#!/usr/bin/env python3
"""End-to-End Parity Verification Suite for Task R4:
Target-Portable `std/sys.gl` (`aarch64-linux` + `x86_64-linux` Parity) &
Zero-Lint Hardening of Networking/Process/Signal/Sync/Crypto `std` Modules.
"""

import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
QEMU_X64 = "/usr/bin/qemu-x86_64"
TEST_GL = os.path.join(ROOT, "tests", "sys_portable", "test_sys_portable.gl")

OWNED_STD_GL = [
    "std/sys.gl",
    "std/acme.gl",
    "std/dns.gl",
    "std/https_client.gl",
    "std/net_fiber.gl",
    "std/process.gl",
    "std/signal.gl",
    "std/sync.gl",
    "std/x509.gl",
]

ALL_CHECKED_GL = OWNED_STD_GL + ["tests/sys_portable/test_sys_portable.gl"]


def run_cmd(cmd, env=None, timeout=180):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=timeout)


def step_1_fmt_and_lint():
    print("\n=== [1/5] Canonical Formatter & Strict Zero-Lint Gate ===")
    r_fmt = run_cmd([GODEL, "fmt", "--check"] + ALL_CHECKED_GL, timeout=60)
    print("  fmt: ", r_fmt.stdout.strip())
    if r_fmt.returncode != 0 or "0 would change" not in r_fmt.stdout:
        print(r_fmt.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel fmt --check failed")

    r_lint = run_cmd([GODEL, "lint", "--strict"] + ALL_CHECKED_GL, timeout=60)
    print("  lint:", r_lint.stdout.strip())
    if r_lint.returncode != 0 or r_lint.stdout != "" or r_lint.stderr != "":
        print(r_lint.stderr, file=sys.stderr)
        raise SystemExit("FAIL: godel lint --strict failed")


def step_2_build_targets(tmpdir):
    print("\n=== [2/5] Cross-Target Static ELF64 Builds (aarch64-linux + x86_64-linux) ===")
    bin_a64 = os.path.join(tmpdir, "test_sys_portable_a64")
    bin_x64 = os.path.join(tmpdir, "test_sys_portable_x64")

    r1 = run_cmd([GODEL, "build", "--target", "aarch64-linux", TEST_GL, "-o", bin_a64], timeout=180)
    if r1.returncode != 0:
        print(r1.stdout)
        print(r1.stderr, file=sys.stderr)
        raise SystemExit("FAIL: build --target aarch64-linux failed")
    print(f"  OK  aarch64-linux static ELF64: {os.path.getsize(bin_a64):,} bytes")

    r2 = run_cmd([GODEL, "build", "--target", "x86_64-linux", TEST_GL, "-o", bin_x64], timeout=180)
    if r2.returncode != 0:
        print(r2.stdout)
        print(r2.stderr, file=sys.stderr)
        raise SystemExit("FAIL: build --target x86_64-linux failed")
    print(f"  OK  x86_64-linux  static ELF64: {os.path.getsize(bin_x64):,} bytes")
    return bin_a64, bin_x64


def run_suite_for_target(label, cmd_prefix, expected_arch, expected_o_dir, expected_o_direct, tmpdir):
    print(f"\n=== Target Parity Suite: {label} ===")

    # 1. Arch detection, getpid, gettid, getrandom, clock_gettime, open flags
    r_arch = subprocess.run(cmd_prefix + ["arch"], capture_output=True, text=True, timeout=15)
    if r_arch.returncode != 0 or f"ARCH={expected_arch} " not in r_arch.stdout:
        raise SystemExit(f"FAIL [{label}] arch: rc={r_arch.returncode} out={r_arch.stdout!r} err={r_arch.stderr!r}")
    assert f"o_dir={expected_o_dir} " in r_arch.stdout, f"bad o_dir in {r_arch.stdout!r}"
    assert f"o_direct={expected_o_direct}" in r_arch.stdout, f"bad o_direct in {r_arch.stdout!r}"
    print(f"  PASS  std/sys arch+getpid+getrandom+clock_gettime -> {r_arch.stdout.strip()}")

    # 2. std/process: /bin/echo, piped /usr/bin/tr, exit 42 + stderr, ENOENT
    r_proc = subprocess.run(cmd_prefix + ["proc"], capture_output=True, text=True, timeout=30)
    if r_proc.returncode != 0 or "PROC_OK" not in r_proc.stdout:
        raise SystemExit(f"FAIL [{label}] proc: rc={r_proc.returncode} out={r_proc.stdout!r} err={r_proc.stderr!r}")
    print(f"  PASS  std/process (/bin/echo, piped /usr/bin/tr, exit 42, ENOENT) -> {r_proc.stdout.strip()}")

    # 3. std/signal: SIGPIPE -> EPIPE survival + sleep_ms
    r_sig = subprocess.run(cmd_prefix + ["signal"], capture_output=True, text=True, timeout=15)
    if r_sig.returncode != 0 or "SIGNAL_OK epipe=-32" not in r_sig.stdout:
        raise SystemExit(f"FAIL [{label}] signal: rc={r_sig.returncode} out={r_sig.stdout!r} err={r_sig.stderr!r}")
    print(f"  PASS  std/signal (SIGPIPE->SIG_IGN, closed pipe -> -EPIPE) -> {r_sig.stdout.strip()}")

    # 4. std/signal: live SIGTERM graceful ShutdownToken drain (W^X trampoline + SA_RESTORER on x86_64)
    p = subprocess.Popen(cmd_prefix + ["sigterm-drain"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready = p.stdout.readline().strip()
        m = re.match(r"^READY (\d+)$", ready)
        if not m:
            raise SystemExit(f"FAIL [{label}] sigterm-drain: expected READY <pid>, got {ready!r}")
        pid = int(m.group(1))
        t0 = time.monotonic()
        os.kill(pid, signal.SIGTERM)
        rest_out, err = p.communicate(timeout=5)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        if p.returncode != 0 or "DRAINED sig=15 count=1" not in rest_out:
            raise SystemExit(f"FAIL [{label}] sigterm-drain: rc={p.returncode} out={rest_out!r} err={err!r}")
        print(f"  PASS  std/signal (live SIGTERM W^X handler + drain in {elapsed_ms:.2f} ms) -> {rest_out.strip()}")
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()

    # 5. std/acme + std/x509 atomic file I/O (openat + write + fsync + close + renameat + read)
    atomic_path = os.path.join(tmpdir, f"atomic_{expected_arch}.pem")
    r_io = subprocess.run(cmd_prefix + ["acme-io", atomic_path], capture_output=True, text=True, timeout=15)
    if r_io.returncode != 0 or "ACME_IO_OK" not in r_io.stdout:
        raise SystemExit(f"FAIL [{label}] acme-io: rc={r_io.returncode} out={r_io.stdout!r} err={r_io.stderr!r}")
    print(f"  PASS  std/acme+x509 (openat/write/fsync/renameat/read) -> {r_io.stdout.strip()}")

    # 6. std/dns live UDP query against local mock DNS server
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    dns_port = sock.getsockname()[1]
    stop = threading.Event()

    def dns_worker():
        sock.settimeout(0.5)
        while not stop.is_set():
            try:
                data, addr = sock.recvfrom(1500)
            except socket.timeout:
                continue
            txid = data[0:2]
            qsec = data[12:]
            ans = b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x00\x3c\x00\x04" + bytes([10, 42, 0, 99])
            sock.sendto(txid + b"\x81\x80\x00\x01\x00\x01\x00\x00\x00\x00" + qsec + ans, addr)

    th = threading.Thread(target=dns_worker, daemon=True)
    th.start()
    try:
        r_dns = subprocess.run(cmd_prefix + ["dns-udp", str(dns_port), "svc.godel.local"], capture_output=True, text=True, timeout=15)
        expected_ip = (10 << 24) | (42 << 16) | 99
        if r_dns.returncode != 0 or f"DNS_OK ip={expected_ip}" not in r_dns.stdout:
            raise SystemExit(f"FAIL [{label}] dns-udp: rc={r_dns.returncode} out={r_dns.stdout!r} err={r_dns.stderr!r}")
        print(f"  PASS  std/dns (live UDP query -> 10.42.0.99) -> {r_dns.stdout.strip()}")
    finally:
        stop.set()
        th.join(timeout=2)
        sock.close()

    # 7. std/dns + std/https_client live public HTTPS (https://www.digicert.com/) with verified X.509 chain!
    r_https = subprocess.run(cmd_prefix + ["https-live"], capture_output=True, text=True, timeout=30)
    if r_https.returncode != 0 or "HTTPS_OK status=200" not in r_https.stdout:
        raise SystemExit(f"FAIL [{label}] https-live: rc={r_https.returncode} out={r_https.stdout!r} err={r_https.stderr!r}")
    print(f"  PASS  std/dns+https_client+x509 (live https://www.digicert.com/) -> {r_https.stdout.strip()}")


def main():
    if not os.path.exists(QEMU_X64):
        raise SystemExit(f"FAIL: {QEMU_X64} not found")
    step_1_fmt_and_lint()
    with tempfile.TemporaryDirectory(prefix="godel_r4_") as tmpdir:
        bin_a64, bin_x64 = step_2_build_targets(tmpdir)
        print("\n=== [3/5] Live Verification on Native aarch64-linux ===")
        run_suite_for_target("native aarch64-linux", [bin_a64], "aarch64", 0x4000, 0x10000, tmpdir)
        print("\n=== [4/5] Live Verification on Static x86_64-linux ELF64 under qemu-x86_64 ===")
        run_suite_for_target("qemu-x86_64 (x86_64-linux)", [QEMU_X64, bin_x64], "x86_64", 0x10000, 0x4000, tmpdir)
    print("\n=== [5/5] Summary ===")
    print("ALL R4 PORTABLE SYSCALL PARITY TESTS PASSED 100% ON BOTH aarch64-linux AND qemu-x86_64!")


if __name__ == "__main__":
    main()
