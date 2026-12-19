#!/usr/bin/env python3
"""Planted tests of the proof cache's keys.

    python3 tests/prover/inc/run.py GODEL SCRATCH

A program is checked once (cold), then once per planted edit, each from the cold run's cache: an edit
must make the contracts that depend on what it changed proved again (not `cached`), leave the others
cached, and change no verdict. Dependency kinds: a spec a contract states, an inline body a contract's
proof unfolds, a callee whose contract a caller relies on, an unrelated function. Exit 1 on a failure.
"""
import os, re, shutil, subprocess, sys

BASE = '''module tests.prover.inc.prog

spec double (x : Nat) : Nat := x + x

def a (x : u32) : u64
    ensures r : result = double x :=
  (x as u64) + (x as u64)

inline def inl (x : u32) : u64 := (x as u64) + 1

def b (x : u32) : u64
    ensures r : result = (x as u64) + 1 :=
  inl x

def c (x : u32) : u64
    ensures r : result = double x :=
  a x

def z (x : u32) : u32
    ensures r : result = x :=
  x
'''

# (name, old, new, must be re-proved, must stay cached)
EDITS = [
    ("spec", "spec double (x : Nat) : Nat := x + x", "spec double (x : Nat) : Nat := 2 * x", {"a", "c"}, {"b", "z"}),
    ("inline body", "inline def inl (x : u32) : u64 := (x as u64) + 1", "inline def inl (x : u32) : u64 := 1 + (x as u64)", {"b"}, {"a", "c", "z"}),
    ("callee body", "  (x as u64) + (x as u64)\n", "  (x as u64) * 2\n", {"a"}, {"b", "c", "z"}),
    ("callee contract", "    ensures r : result = double x :=\n  (x as u64) + (x as u64)\n", "    ensures r : result = double x and result >= 0 :=\n  (x as u64) + (x as u64)\n", {"a", "c"}, {"b", "z"}),
    ("unrelated", "  x\n", "  x + 0\n", {"z"}, {"a", "b", "c"}),
]


def check(godel, src, lean_dir):
    env = dict(os.environ, GODEL_LEAN_DIR=lean_dir)
    env.pop("CHECK_OUT", None)
    env.pop("GODEL_NO_PROOF_CACHE", None)
    r = subprocess.run([godel, "check", src, "--lean"], capture_output=True, text=True, env=env)
    out = r.stdout + r.stderr
    cached = set(re.findall(r"^(\w+): proved \(cached", out, re.M))
    m = re.search(r"^godel check: (\d+) of (\d+) contracts proved", out, re.M)
    return cached, (m.group(1), m.group(2)) if m else None, out


def main():
    godel, scratch = sys.argv[1], sys.argv[2]
    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(scratch)
    fail = 0
    src = os.path.join(scratch, "prog.gdl")
    open(src, "w").write(BASE)
    cold_dir = os.path.join(scratch, "cold")
    _, v0, out = check(godel, src, cold_dir)
    if v0 is None or v0[0] != v0[1]:
        print("inc: the program does not prove:", v0, out[-500:])
        return 1
    for name, old, new, fresh, kept in EDITS:
        d = os.path.join(scratch, name.replace(" ", "_"))
        shutil.copytree(cold_dir, d)
        assert BASE.count(old) == 1, old
        open(src, "w").write(BASE.replace(old, new))
        cached, v, out = check(godel, src, d)
        bad = []
        if v != v0:
            bad.append(f"verdict {v} (was {v0})")
        if fresh & cached:
            bad.append(f"{sorted(fresh & cached)} cached though they depend on it")
        if kept - cached:
            bad.append(f"{sorted(kept - cached)} proved again though they do not depend on it")
        print(f"inc: {name}: " + ("ok" if not bad else "FAIL: " + "; ".join(bad)) + f" (cached: {sorted(cached)})")
        fail |= bool(bad)
    open(src, "w").write(BASE)
    return fail


if __name__ == "__main__":
    sys.exit(main())
