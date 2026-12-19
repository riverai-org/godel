#!/usr/bin/env python3
"""End-to-end verification suite for Task K2:
FoundationDB-Style Deterministic Concurrent, Network & Crash Chaos Simulator.

Verifies:
  1. `godel check` & `godel prove` (100% gkernel-verified VCs) on `std/chaos.gl`
     plus `godel check` on `godelc/cli/cli_test.gl` and `tests/chaos_sim/*.gl`.
  2. `godel fmt --check` canonical formatting across all owned `.gl` files.
  3. Native AArch64 execution of `tests/chaos_sim/replicated_wal.gl`:
     - Correct 3-node replicated WAL + idempotent RPC + skew-safe lease passes
       5,000 adversarial chaos universes at >50,000 schedules/sec (0 violations).
     - Three planted bugs (ACK-before-fsync, missing idempotency/sequence guard,
       split-brain lease under partition + clock skew) are each caught in <20 ms
       with exact deterministic seeds that replay identically 10/10 times and
       reproduce identically across separate process invocations.
     - Virtual 60-second clock timeout finishes in <50 ms real CPU wait; TCP
       half-write/half-read framing & adversarial scheduler starvation/priority-
       inversion checks pass.
  4. `godel test` integration for `@[chaos]` functions (`Bool` and
     `Result Str Unit`) + 100% backwards compatibility with existing `godel test`
     suites (`std/chaos.gl`, `std/rand.gl`, `std/chacha20.gl`,
     `tests/godel_test/units.gl`).
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL_BIN", str(Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))))))


def run_cmd(args, *, check=True, cwd=ROOT):
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check and proc.returncode != 0:
        sys.stderr.write(f"COMMAND FAILED ({proc.returncode}): {' '.join(args)}\n")
        if proc.stdout:
            sys.stderr.write(f"--- stdout ---\n{proc.stdout}\n")
        if proc.stderr:
            sys.stderr.write(f"--- stderr ---\n{proc.stderr}\n")
        sys.exit(1)
    return proc


def parse_metrics(stdout: str):
    metrics = {}
    for line in stdout.splitlines():
        if line.startswith("METRICS "):
            for tok in line[len("METRICS "):].split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    metrics[k] = v
    return metrics


def main():
    if not GODEL.exists():
        sys.stderr.write(f"error: godel binary not found at {GODEL}\n")
        sys.exit(2)

    owned_gdl = [
        "std/chaos.gl",
        "godelc/cli/cli_test.gl",
        "tests/chaos_sim/replicated_wal.gl",
        "tests/chaos_sim/chaos_attr_pass.gl",
        "tests/chaos_sim/chaos_attr_bug.gl",
    ]

    print("=== 1. Type/Ownership/Effect Check & Canonical Format ===")
    for f in owned_gdl:
        run_cmd([str(GODEL), "check", f])
    run_cmd([str(GODEL), "check", "godelc/cli/godel.gl"])
    run_cmd([str(GODEL), "fmt", "--check", *owned_gdl])
    print(f"ok    checked & fmt-verified {len(owned_gdl)} files (+ godelc/cli/godel.gl)")

    print("\n=== 2. Formal Proof Verification (`godel prove std/chaos.gl`) ===")
    prove_proc = run_cmd([str(GODEL), "prove", "std/chaos.gl"])
    m_prove = re.search(r"\[ok\] std/chaos\.gl\s+(\d+) verified", prove_proc.stdout)
    if not m_prove:
        sys.stderr.write(f"FAIL: std/chaos.gl did not prove 100%:\n{prove_proc.stdout}\n{prove_proc.stderr}\n")
        sys.exit(1)
    print(f"ok    std/chaos.gl: {m_prove.group(1)} verified")

    print("\n=== 3. Native AArch64 3-Node Replicated WAL + 3 Planted Bugs ===")
    with tempfile.TemporaryDirectory(prefix="godel-k2-chaos-") as tmpdir:
        wal_bin = Path(tmpdir) / "replicated_wal"
        run_cmd([str(GODEL), "build", "tests/chaos_sim/replicated_wal.gl", "-o", str(wal_bin)])
        r1 = run_cmd([str(wal_bin)])
        r2 = run_cmd([str(wal_bin)])

        m1 = parse_metrics(r1.stdout)
        m2 = parse_metrics(r2.stdout)

        correct_seeds = int(m1["correct_seeds"])
        elapsed_ms = int(m1["correct_elapsed_ms"])
        sched_per_sec = int(m1["schedules_per_sec"])

        assert correct_seeds == 5000, f"expected 5000 seeds, got {correct_seeds}"
        assert sched_per_sec >= 50000, (
            f"expected >= 50,000 schedules/sec on native AArch64, got {sched_per_sec} "
            f"(elapsed_ms={elapsed_ms})"
        )
        print(
            f"ok    correct 3-node WAL: {correct_seeds:,} chaos universes, 0 violations, "
            f"{elapsed_ms} ms ({sched_per_sec:,} schedules/sec)"
        )

        for bug_idx, desc in [
            ("bug1", "ACK-before-fsync crash data-loss"),
            ("bug2", "missing idempotency/sequence guard"),
            ("bug3", "split-brain lease under partition + clock skew"),
        ]:
            seed_a = m1[f"{bug_idx}_seed"]
            seed_b = m2[f"{bug_idx}_seed"]
            t_ms = int(m1[f"{bug_idx}_elapsed_ms"])
            assert seed_a == seed_b, f"{bug_idx} seed differed across runs: {seed_a} vs {seed_b}"
            assert seed_a != "", f"{bug_idx} missing seed"
            assert m1[f"{bug_idx}_replay_10x"] == "ok", f"{bug_idx} 10x replay failed"
            assert t_ms < 20, f"{bug_idx} detection took {t_ms} ms (expected < 20 ms)"
            print(
                f"ok    {bug_idx} ({desc}): caught on --seed {seed_a} in {t_ms} ms, "
                "10/10 deterministic replay verified"
            )

        assert "PASS  virtual 60s clock, TCP byte-splitting, and scheduler starvation/priority-inversion" in r1.stdout
        print("ok    virtual 60s clock (<50ms real CPU), TCP byte-splitting, scheduler starvation/prio-inversion")

        print("\n=== 4. `godel test` @[chaos] Integration & Backwards Compatibility ===")
        # Ensure we test the current godelc/cli/cli_test.gl code (rebuild into tmpdir if bin/godel predates cli_test.gl)
        test_godel = GODEL
        cli_test_mtime = (ROOT / "godelc" / "cli" / "cli_test.gl").stat().st_mtime
        if GODEL.stat().st_mtime < cli_test_mtime:
            built_godel = Path(tmpdir) / "godel-k2"
            run_cmd([str(GODEL), "build", "godelc/cli/godel.gl", "-o", str(built_godel)])
            os.chmod(built_godel, 0o755)
            test_godel = built_godel

        p_pass = run_cmd([str(test_godel), "test", "-v", "tests/chaos_sim/chaos_attr_pass.gl"])
        assert "[ok] chaos chaos_fsync_durability" in p_pass.stdout, p_pass.stdout
        assert "[ok] chaos chaos_clock_skew_bounds" in p_pass.stdout, p_pass.stdout
        assert "[ok] regular unit test coexists with @[chaos]" in p_pass.stdout, p_pass.stdout
        print("ok    `godel test tests/chaos_sim/chaos_attr_pass.gl` (2 @[chaos] + 1 unit test passed)")

        p_bug = run_cmd([str(test_godel), "test", "tests/chaos_sim/chaos_attr_bug.gl"], check=False)
        assert p_bug.returncode != 0, "expected chaos_attr_bug.gl to fail under `godel test`"
        assert "--seed " in p_bug.stderr, p_bug.stderr
        assert "replay: verified" in p_bug.stderr, p_bug.stderr
        print("ok    `godel test tests/chaos_sim/chaos_attr_bug.gl` caught planted bug with verified replay")

        # Verify 100% backwards compatibility with existing `godel test` targets
        for existing in [
            "std/chaos.gl",
            "std/rand.gl",
            "std/chacha20.gl",
            "tests/godel_test/units.gl",
        ]:
            run_cmd([str(test_godel), "test", existing])
            print(f"ok    backwards-compat `godel test {existing}`")

    print("\n=== ALL K2 CHAOS SIMULATOR TESTS PASSED ===")


if __name__ == "__main__":
    main()
