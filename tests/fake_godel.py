#!/usr/bin/env python3
"""A stand-in for the `godel` binary that runs a test's oracle instead of
compiling the test. It exists to test the runner and the suite's bookkeeping
without a compiler:

    tests/run_tests.py tests/fake_godel.py --backend interp

must report every test of tests/run, tests/trap and tests/reject as passed. It says nothing
about Godel.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main(argv):
    if len(argv) < 3 or argv[1] != "run":
        print("fake godel: only `run FILE [--backend B] [--unchecked] [-- ARGS]`", file=sys.stderr)
        return 2
    path, rest, args = argv[2], argv[3:], []
    if "--" in rest:
        args = rest[rest.index("--") + 1:]
    name = os.path.splitext(os.path.basename(path))[0]
    if os.path.basename(os.path.dirname(os.path.abspath(path))) == "reject":
        # A program that must be refused: say so, in the words of its class.
        sys.path.insert(0, HERE)
        import suite
        t = suite.load(os.path.abspath(path), "reject")
        print(f"{path}: error: {suite.reject_phrases(t.reject)[0]} (fake)", file=sys.stderr)
        return suite.REJECT_STATUS
    oracle = os.path.join(HERE, "oracle", name + ".py")
    if not os.path.exists(oracle):
        print(f"{path}: not supported in stage 0: no oracle for this file", file=sys.stderr)
        return 1
    p = subprocess.run([sys.executable, oracle] + args, stdin=sys.stdin.buffer, capture_output=True)
    sys.stdout.buffer.write(p.stdout)
    sys.stdout.buffer.flush()
    err = p.stderr.decode("utf-8", "replace")
    if p.returncode == 134:
        # Name the marked line, as a compiler's trap message would.
        line = 0
        for n, text in enumerate(open(path, encoding="utf-8").read().splitlines(), 1):
            if "-- TRAP" in text:
                line = n
        err = f"{err.strip()} at {path}:{line}\n"
    sys.stderr.write(err)
    return p.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv))
