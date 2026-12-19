#!/usr/bin/env python3
"""Differential test and timing of gkernel/nat.gdl.

    python3 gkernel/tests/nat.py [--godel PATH] [--seed N] [--random N]
                                 [--interp N] [--backends interp,c,a64]
                                 [--no-rust] [--bench] [--unchecked] [-v]

The driver gkernel/tests/natmain.gdl reads lines `OP A [B]` in decimal and
prints one result per line. This script

 1. extracts every `natVal` literal of the web server's proof export and
    of Lean's `Init` (lines of the form {"ie":N,"natVal":"DIGITS"});
 2. builds cases: all edge values against each other under every
    operation, pairs of the literals, random numbers of 1 to 4,000 decimal
    digits (unequal lengths, equal operands, divisor larger than dividend,
    limbs of all ones and all zeros), and divisions built to need the
    correction steps of Knuth's algorithm D (counted with a model of the
    algorithm);
 3. compares the output of the driver on the interpreter (a sample), the C
    back end and the AArch64 back end with Python's integers, and, unless
    --no-rust, with num-bigint (the library of the Rust kernel) through a
    small program built in the scratch directory;
 4. prints one summary line.

--bench times 10,000 multiplications of two 1,000-digit numbers and 1,000
divisions of 2,000 by 1,000 digits on the C and AArch64 back ends, in
Python and in num-bigint.

Everything is written under /tmp/godel-test/gkernel/nat/run-PID
(GODEL_SCRATCH_NAT names another parent) and removed at the end.
Exit status 0 exactly when every case on every back end was equal.
"""
import argparse
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DRIVER = os.path.join(HERE, "natmain.gdl")
EXPORTS = [
    "/tmp/godel-test/kernel/work/prove-httpd5/kernel.ndjson",
    "/tmp/godel-test/kernel/work/Init.ndjson",
]
SCRATCH = os.environ.get("GODEL_SCRATCH_NAT", "/tmp/godel-test/gkernel/nat")

BINARY = ["add", "sub", "mul", "div", "mod", "divmod", "gcd", "land", "lor", "xor",
          "beq", "ble", "eq", "cmp"]
COUNTED = ["shl", "shr", "pow"]
UNARY = ["succ", "pred", "dec", "log2", "bitlen", "iszero", "tou64"]

B32 = 1 << 32
clamp = [0]     # how often the model of algorithm D starts from the largest limb (the estimate was 2^32 or more)


def expected(op, a, b):
    """What the driver must print, by Python's integers and Lean's conventions."""
    tf = lambda x: "true" if x else "false"
    if op == "add": return str(a + b)
    if op == "sub": return str(a - b if a > b else 0)
    if op == "mul": return str(a * b)
    if op == "div": return str(a // b if b else 0)
    if op == "mod": return str(a % b if b else a)
    if op == "divmod": return "%d %d" % ((a // b, a % b) if b else (0, a))
    if op == "gcd": return str(math.gcd(a, b))
    if op == "land": return str(a & b)
    if op == "lor": return str(a | b)
    if op == "xor": return str(a ^ b)
    if op == "beq" or op == "eq": return tf(a == b)
    if op == "ble": return tf(a <= b)
    if op == "cmp": return "lt" if a < b else ("eq" if a == b else "gt")
    if op == "shl": return str(a << b)
    if op == "shr": return str(a >> b)
    if op == "pow": return str(a ** b)
    if op == "succ": return str(a + 1)
    if op == "pred": return str(a - 1 if a else 0)
    if op == "dec": return str(a)
    if op == "log2": return str(a.bit_length() - 1 if a else 0)
    if op == "bitlen": return str(a.bit_length())
    if op == "iszero": return tf(a == 0)
    if op == "tou64": return str(a) if a < (1 << 64) else "none"
    raise ValueError(op)


def knuth_events(a, b):
    """Run algorithm D as gkernel/nat.gdl does (`Limbs.divmod_knuth`) and
    report which correction steps happen: (first decrement of qhat, second
    decrement, add-back). `clamp` counts the estimates cut to 2^32 - 1."""
    def limbs(x):
        r = []
        while x:
            r.append(x & (B32 - 1))
            x >>= 32
        return r
    xs, ys = limbs(a), limbs(b)
    n = len(ys)
    if n < 2 or a < b:
        return (0, 0, 0)
    m = len(xs) - n
    s = 32 - ys[-1].bit_length()
    v = limbs(b << s)
    u = limbs(a << s)
    u += [0] * (len(xs) + 1 - len(u))
    first = second = addback = 0
    for j in range(m, -1, -1):
        num = (u[j + n] << 32) | u[j + n - 1]
        u2 = u[j + n - 2]
        qhat, rhat = divmod(num, v[n - 1])
        if qhat > B32 - 1:
            qhat = B32 - 1
            rhat = num - qhat * v[n - 1]
            clamp[0] += 1
        if rhat < B32 and qhat * v[n - 2] > (rhat << 32) + u2:
            qhat -= 1
            rhat += v[n - 1]
            first += 1
            if rhat < B32 and qhat * v[n - 2] > (rhat << 32) + u2:
                qhat -= 1
                second += 1
        window = sum(u[j + i] << (32 * i) for i in range(n + 1))
        window -= qhat * (b << s)
        if window < 0:
            addback += 1
            window += b << s
        for i in range(n + 1):
            u[j + i] = (window >> (32 * i)) & (B32 - 1)
    return (first, second, addback)


def read_literals():
    """The distinct natVal literals of the two exports, as integers."""
    out = {}
    for path in EXPORTS:
        if not os.path.exists(path):
            print("nat.py: note: %s is missing; its literals are not used" % path, file=sys.stderr)
            out[path] = []
            continue
        p = subprocess.run(["grep", "-o", '"natVal":"[0-9]*"', path], capture_output=True, text=True, timeout=600)
        vals = sorted({int(m) for m in re.findall(r'"natVal":"([0-9]+)"', p.stdout)})
        out[path] = vals
    return out


def structured(rng, limbs):
    """A number of `limbs` 32-bit limbs chosen to stress carries and the
    quotient estimate: mostly extreme limbs."""
    special = [0, 0, 1, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF, 0xFFFFFFFF]
    x = 0
    for i in range(limbs):
        l = rng.choice(special) if rng.random() < 0.8 else rng.getrandbits(32)
        x |= l << (32 * i)
    return x


def digits(rng, n):
    """A random number of exactly `n` decimal digits."""
    if n == 1:
        return rng.randrange(10)
    return rng.randrange(10 ** (n - 1), 10 ** n)


def build_cases(rng, lits, nrandom):
    cases = []
    add = lambda op, a, b=0: cases.append((op, a, b))
    counts = {}

    def mark(name, before):
        counts[name] = len(cases) - before

    # 1. Edge values, all pairs, every operation.
    t = len(cases)
    edge = [0, 1, 2, 3, 9, 10, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 2**33,
            10**9 - 1, 10**9, 10**9 + 1, 10**18 - 1, 10**18, 2**63 - 1, 2**63, 2**64 - 1, 2**64, 2**64 + 1,
            2**95, 2**96 - 1, 2**96, 2**127, 2**128 - 1, 2**128, 2**128 + 1,
            (2**32 - 1) * 2**32, (2**64 - 1) * 2**64, 2**192 - 1, 10**27, 10**36 - 1]
    for a in edge:
        for b in edge:
            for op in BINARY:
                add(op, a, b)
        for op in UNARY:
            add(op, a)
        for k in [0, 1, 2, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 128, 1000]:
            add("shl", a, k)
            add("shr", a, k)
        for k in [0, 1, 2, 3, 7, 16, 33]:
            add("pow", a, k)
    mark("edge", t)

    # 2. The literals of the exports: each read and printed again, each
    #    under the unary operations, and pairs of them under every binary one.
    t = len(cases)
    all_lits = sorted({v for vs in lits.values() for v in vs})
    for v in all_lits:
        add("dec", v)
        add("succ", v)
        add("pred", v)
        add("log2", v)
        add("tou64", v)
    if all_lits:
        big = [v for v in all_lits if v >= 2**32] or all_lits
        for i in range(6000):
            a = rng.choice(all_lits if i % 3 else big)
            b = rng.choice(all_lits if i % 2 else big)
            add(BINARY[i % len(BINARY)], a, b)
        for i in range(600):
            a = rng.choice(big)
            add("shl", a, rng.choice(all_lits) % 300)
            add("shr", a, rng.choice(all_lits) % 100)
            add("pow", rng.choice(all_lits), rng.randrange(0, 12))
    mark("literals", t)

    # 3. Random numbers of 1 to 4,000 decimal digits.
    t = len(cases)
    for i in range(nrandom):
        op = BINARY[i % len(BINARY)]
        kind = i % 7
        la = rng.randrange(1, 4001) if i % 5 == 0 else rng.randrange(1, 400)
        lb = rng.randrange(1, 4001) if i % 11 == 0 else rng.randrange(1, 400)
        a = digits(rng, la)
        if kind == 0:
            b = a                                   # equal operands
        elif kind == 1:
            b = digits(rng, la)                     # equal length
        elif kind == 2:
            b = digits(rng, max(1, la // 2))        # the common case of division
        elif kind == 3:
            a, b = digits(rng, min(la, lb)), digits(rng, max(la, lb) + 1)   # divisor larger
        elif kind == 4:
            b = a + rng.choice([-1, 1]) if a else 1  # neighbours
        else:
            b = digits(rng, lb)
        add(op, a, b)
    for i in range(nrandom // 10):
        a = digits(rng, rng.randrange(1, 4001))
        add("dec", a)
        add("succ", a)
        add("pred", a)
        add("log2", a)
        add("bitlen", a)
        add("shl", a, rng.randrange(0, 5000))
        add("shr", a, rng.randrange(0, 14000))
        add("pow", digits(rng, rng.randrange(1, 60)), rng.randrange(0, 40))
        add("gcd", a * digits(rng, 30), digits(rng, rng.randrange(1, 300)) * digits(rng, 30))
    mark("random", t)

    # 4. Structured limbs: all ones, all zeros, top bits.
    t = len(cases)
    for i in range(nrandom):
        a = structured(rng, rng.randrange(1, 12))
        b = structured(rng, rng.randrange(1, 12))
        add(BINARY[i % len(BINARY)], a, b)
        if i % 9 == 0:
            add("shl", a, rng.randrange(0, 200))
            add("shr", a, rng.randrange(0, 200))
            add("dec", a)
            add("succ", a)
            add("pred", a)
            add("pow", a, rng.randrange(0, 6))
    mark("structured", t)

    # 5. Products above Karatsuba's threshold (nat.gdl `Limbs.kara_min`, 48 limbs): balanced and
    #    unbalanced, random and structured limbs, sizes across the recursion's branches.
    t = len(cases)
    for i in range(max(20, nrandom // 50)):
        la = rng.randrange(40, 700)
        lb = rng.choice([la, la - 1, la + 1, rng.randrange(40, 700), max(48, la // 2), max(48, la // 3), 48, 47])
        if i % 2:
            a, b = structured(rng, la), structured(rng, lb)
        else:
            a, b = rng.getrandbits(32 * la) | (1 << (32 * la - 1)), rng.getrandbits(32 * lb) | 1
        add("mul", a, b)
        if i % 5 == 0:
            add("pow", rng.getrandbits(32 * rng.randrange(20, 60)) | 1, rng.randrange(2, 9))
    mark("karatsuba", t)

    # 5. Division that needs the correction steps of algorithm D. The
    #    vectors of Hacker's Delight (divmnu64.c), then a search with the
    #    model above among structured operands.
    t = len(cases)
    def from_limbs(ls):
        return sum(l << (32 * i) for i, l in enumerate(ls))
    hd = [
        ([3, 0, 0x80000000], [1, 0, 0x20000000]),
        ([3, 0, 0x00008000], [1, 0, 0x00002000]),
        ([0, 0, 0x00008000, 0x00007FFF], [1, 0, 0x00008000]),
        ([0, 0x0000FFFE, 0, 0x00008000], [0x0000FFFF, 0, 0x00008000]),
        ([0, 0xFFFFFFFE, 0, 0x80000000], [0x0000FFFF, 0, 0x80000000]),
        ([0, 0xFFFFFFFE, 0, 0x80000000], [0xFFFFFFFF, 0, 0x80000000]),
        ([0, 0, 0x80000000, 0x7FFFFFFF], [1, 0, 0x80000000]),
        ([0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x7FFFFFFF], [0xFFFFFFFF, 0xFFFFFFFF, 0x80000000]),
    ]
    events = [0, 0, 0]
    knuth = []
    for us, vs in hd:
        knuth.append((from_limbs(us), from_limbs(vs)))
    tries = 0
    want_addback = max(200, nrandom // 10)
    found = 0
    while found < want_addback and tries < 400000:
        tries += 1
        b = structured(rng, rng.randrange(2, 6))
        if b < B32:
            continue
        # a dividend just below a multiple of b whose quotient has extreme limbs
        q = structured(rng, rng.randrange(1, 5))
        a = q * b + (rng.choice([0, 1, b - 1, b // 2]) if rng.random() < 0.7 else rng.randrange(b))
        a = max(0, a - rng.choice([0, 0, 1, b, b + 1]))
        ev = knuth_events(a, b)
        if ev[2]:
            knuth.append((a, b))
            found += 1
    clamp[0] = 0
    for a, b in knuth:
        ev = knuth_events(a, b)
        for i in range(3):
            events[i] += 1 if ev[i] else 0
        add("divmod", a, b)
        add("div", a, b)
        add("mod", a, b)
        add("gcd", a, b)
    # how often the steps happen in everything else
    other = [0, 0, 0]
    for op, a, b in cases[:t]:
        if op == "divmod":
            ev = knuth_events(a, b)
            for i in range(3):
                other[i] += 1 if ev[i] else 0
    mark("knuth", t)
    counts["knuth_events"] = (len(knuth), events, other, clamp[0])
    return cases, counts


RUST_MAIN = r'''
use num_bigint::BigUint;
use num_integer::Integer;
use num_traits::{One, ToPrimitive, Zero};
use std::io::{Read, Write};

fn tf(b: bool) -> String { if b { "true".into() } else { "false".into() } }

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut text = String::new();
    if args.len() >= 2 && args[1] != "-" {
        text = std::fs::read_to_string(&args[1]).unwrap();
    } else {
        std::io::stdin().read_to_string(&mut text).unwrap();
    }
    let repeat: u64 = if args.len() >= 3 { args[2].parse().unwrap() } else { 1 };
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::new(out.lock());
    for line in text.lines() {
        if line.is_empty() { continue; }
        let f: Vec<&str> = line.split(' ').collect();
        let op = f[0];
        let a: BigUint = f[1].parse().unwrap();
        let b: BigUint = if f.len() > 2 { f[2].parse().unwrap() } else { BigUint::zero() };
        let mut s = String::new();
        for _ in 0..repeat {
            s = match op {
                "add" => (&a + &b).to_string(),
                "sub" => if a > b { (&a - &b).to_string() } else { "0".into() },
                "mul" => (&a * &b).to_string(),
                "div" => if b.is_zero() { "0".into() } else { (&a / &b).to_string() },
                "mod" => if b.is_zero() { a.to_string() } else { (&a % &b).to_string() },
                "divmod" => if b.is_zero() { format!("0 {}", a) } else { let (q, r) = a.div_rem(&b); format!("{} {}", q, r) },
                "gcd" => a.gcd(&b).to_string(),
                "land" => (&a & &b).to_string(),
                "lor" => (&a | &b).to_string(),
                "xor" => (&a ^ &b).to_string(),
                "beq" | "eq" => tf(a == b),
                "ble" => tf(a <= b),
                "cmp" => if a < b { "lt".into() } else if a == b { "eq".into() } else { "gt".into() },
                "shl" => (&a << b.to_u64().unwrap()).to_string(),
                "shr" => (&a >> b.to_u64().unwrap()).to_string(),
                "pow" => a.pow(b.to_u32().unwrap()).to_string(),
                "succ" => (&a + BigUint::one()).to_string(),
                "pred" => if a.is_zero() { "0".into() } else { (&a - BigUint::one()).to_string() },
                "dec" => a.to_string(),
                "log2" => if a.is_zero() { "0".into() } else { (a.bits() - 1).to_string() },
                "bitlen" => a.bits().to_string(),
                "iszero" => tf(a.is_zero()),
                "tou64" => match a.to_u64() { Some(x) => x.to_string(), None => "none".into() },
                _ => "badop".into(),
            };
        }
        writeln!(out, "{}", s).unwrap();
    }
}
'''

# The same loop with the result kept as a number and printed once, as the
# Godel driver does it: for timing the arithmetic without the conversion.
RUST_BENCH = r'''
use num_bigint::BigUint;
use std::io::Write;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let text = std::fs::read_to_string(&args[1]).unwrap();
    let repeat: u64 = args[2].parse().unwrap();
    let out = std::io::stdout();
    let mut out = std::io::BufWriter::new(out.lock());
    for line in text.lines() {
        if line.is_empty() { continue; }
        let f: Vec<&str> = line.split(' ').collect();
        let a: BigUint = f[1].parse().unwrap();
        let b: BigUint = f[2].parse().unwrap();
        let mut r = BigUint::default();
        for _ in 0..repeat {
            r = match f[0] {
                "mul" => std::hint::black_box(&a) * std::hint::black_box(&b),
                "div" => std::hint::black_box(&a) / std::hint::black_box(&b),
                "mod" => std::hint::black_box(&a) % std::hint::black_box(&b),
                "add" => std::hint::black_box(&a) + std::hint::black_box(&b),
                _ => panic!("op"),
            };
        }
        writeln!(out, "{}", r).unwrap();
    }
}
'''

PY_BENCH = r'''
import sys
sys.set_int_max_str_digits(0)
repeat = int(sys.argv[2])
out = []
for line in open(sys.argv[1]):
    f = line.split()
    if not f:
        continue
    a = int(f[1]); b = int(f[2])
    op = f[0]
    if op == "mul":
        for _ in range(repeat): r = a * b
    elif op == "div":
        for _ in range(repeat): r = a // b
    elif op == "mod":
        for _ in range(repeat): r = a % b
    elif op == "add":
        for _ in range(repeat): r = a + b
    out.append(str(r))
print("\n".join(out))
'''


def run(cmd, timeout, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, **kw)


def build_rust(work, verbose):
    """The reference programs over num-bigint; None if they cannot be built."""
    src = os.path.join(SCRATCH, "natref")
    os.makedirs(os.path.join(src, "src", "bin"), exist_ok=True)
    with open(os.path.join(src, "Cargo.toml"), "w") as f:
        f.write('[package]\nname = "natref"\nversion = "0.1.0"\nedition = "2021"\n\n'
                '[dependencies]\nnum-bigint = "0.4"\nnum-integer = "0.1"\nnum-traits = "0.2"\n\n'
                '[profile.release]\nopt-level = 3\n\n[workspace]\n')
    def put(path, text):
        old = open(path).read() if os.path.exists(path) else None
        if old != text:
            with open(path, "w") as f:
                f.write(text)
    put(os.path.join(src, "src", "main.rs"), RUST_MAIN)
    put(os.path.join(src, "src", "bin", "natbench.rs"), RUST_BENCH)
    env = dict(os.environ, CARGO_TARGET_DIR=os.path.join(SCRATCH, "natref-target"))
    p = run(["cargo", "build", "--release", "--offline", "-j", "2"], 900, cwd=src, env=env)
    if p.returncode != 0:
        if verbose:
            print(p.stderr, file=sys.stderr)
        return None
    d = os.path.join(SCRATCH, "natref-target", "release")
    return os.path.join(d, "natref"), os.path.join(d, "natbench")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--godel", default="./bin/godel")
    ap.add_argument("--seed", type=int, default=20261122)
    ap.add_argument("--random", type=int, default=3000, help="random cases of each family")
    ap.add_argument("--interp", type=int, default=0,
                    help="run only a sample of this many cases on the interpreter, the long ones left out (0: all cases)")
    ap.add_argument("--backends", default="interp,c,a64")
    ap.add_argument("--no-rust", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--unchecked", action="store_true", help="build the C and AArch64 drivers with --unchecked")
    ap.add_argument("--contracts", type=int, default=0, metavar="N",
                    help="also run N cases under tools/gdrun/gdrun.py --contracts: every clause of nat.gdl "
                         "that can be evaluated is evaluated while the driver runs")
    ap.add_argument("-v", action="store_true")
    args = ap.parse_args()
    sys.set_int_max_str_digits(0)
    backends = [b for b in args.backends.split(",") if b]
    rng = random.Random(args.seed)
    work = os.path.join(SCRATCH, "run-%d" % os.getpid())
    os.makedirs(work)
    status = 1
    try:
        status = body(args, backends, rng, work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(status)


def build_exes(args, backends, work):
    exes = {}
    for be in backends:
        if be == "interp":
            continue
        exe = os.path.join(work, "natmain-" + be)
        cmd = [args.godel, "build", DRIVER, "-o", exe, "--backend", be]
        if args.unchecked:
            cmd.append("--unchecked")
        t0 = time.time()
        p = run(cmd, 600, cwd=ROOT)
        if p.returncode != 0:
            print("nat.py: build failed on %s:\n%s%s" % (be, p.stdout, p.stderr), file=sys.stderr)
            exes[be] = None
        else:
            exes[be] = exe
            if args.v:
                print("built %s in %.1f s" % (be, time.time() - t0), file=sys.stderr)
    return exes


def compare(name, out, want, cases, verbose, limit=5):
    got = out.split("\n")
    if got and got[-1] == "":
        got.pop()
    equal = 0
    shown = 0
    for i, w in enumerate(want):
        g = got[i] if i < len(got) else "<no output>"
        if g == w:
            equal += 1
        elif shown < limit:
            shown += 1
            op, a, b = cases[i]
            cut = lambda s: s if len(s) <= 200 else s[:90] + "...(%d digits)..." % len(s) + s[-90:]
            print("DIFFERENT on %s, case %d: %s %s %s\n  got  %s\n  want %s"
                  % (name, i, op, cut(str(a)), cut(str(b)), cut(g), cut(w)), file=sys.stderr)
    return equal


def body(args, backends, rng, work):
    t0 = time.time()
    lits = read_literals()
    cases, counts = build_cases(rng, lits, args.random)
    want = [expected(op, a, b) for op, a, b in cases]
    def line(c):
        op, a, b = c
        return "%s %d\n" % (op, a) if op in UNARY else "%s %d %d\n" % (op, a, b)
    path = os.path.join(work, "cases.txt")
    with open(path, "w") as f:
        f.write("".join(line(c) for c in cases))
    # the interpreter gets every case, or with --interp N every k-th of
    # the cases under 1,500 digits
    if args.interp > 0:
        idx = [i for i, c in enumerate(cases) if len(str(c[1])) + len(str(c[2])) < 1500]
        step = max(1, len(idx) // args.interp)
        sample = idx[::step][:args.interp]
    else:
        sample = list(range(len(cases)))
    spath = os.path.join(work, "sample.txt")
    with open(spath, "w") as f:
        f.write("".join(line(cases[i]) for i in sample))
    if args.v:
        nk, ev, other, cut = counts["knuth_events"]
        print("literals: %s" % ", ".join("%d from %s" % (len(v), os.path.basename(os.path.dirname(k)) + "/" + os.path.basename(k)) for k, v in lits.items()), file=sys.stderr)
        print("cases: %d (%s)" % (len(cases), ", ".join("%s %d" % (k, v) for k, v in counts.items() if k != "knuth_events")), file=sys.stderr)
        print("algorithm D, by the model: of %d built divisions %d decrement qhat once, %d twice, %d add back; "
              "among the other divmod cases %d, %d, %d; estimates cut to 2^32 - 1 (quotient limbs, all divmod cases): %d"
              % (nk, ev[0], ev[1], ev[2], other[0], other[1], other[2], cut), file=sys.stderr)

    exes = build_exes(args, backends, work)
    results = []
    ok = True
    for be in backends:
        t1 = time.time()
        if be == "interp":
            p = run([args.godel, "run", DRIVER, "--backend", "interp", "--", spath], 3600, cwd=ROOT)
            n = len(sample)
            eq = compare(be, p.stdout, [want[i] for i in sample], [cases[i] for i in sample], args.v)
        else:
            if exes.get(be) is None:
                results.append("%s: not built" % be)
                ok = False
                continue
            p = run([exes[be], path], 3600)
            n = len(cases)
            eq = compare(be, p.stdout, want, cases, args.v)
        if p.returncode != 0:
            print("nat.py: %s: exit status %d: %s" % (be, p.returncode, p.stderr.strip()[-500:]), file=sys.stderr)
            ok = False
        if eq != n:
            ok = False
        results.append("%s %d of %d equal (%.1f s)" % (be, eq, n, time.time() - t1))

    rust = None
    if not args.no_rust:
        rust = build_rust(work, args.v)
        if rust is None:
            results.append("num-bigint: not built")
        else:
            # num-bigint reads what the driver reads; `pow` with a count above u32 is not in the cases
            t1 = time.time()
            p = run([rust[0], path], 3600)
            eq = compare("num-bigint", p.stdout, want, cases, args.v)
            if eq != len(cases):
                ok = False
            results.append("num-bigint against Python %d of %d equal (%.1f s)" % (eq, len(cases), time.time() - t1))

    print("nat: %d cases (%s); %s; %s" % (
        len(cases),
        ", ".join("%s %d" % (k, v) for k, v in counts.items() if k != "knuth_events"),
        "; ".join(results),
        "ALL EQUAL" if ok else "DIFFERENCES"))

    if args.contracts:
        ok = contracts(args, work) and ok
    if args.bench:
        bench(args, backends, rng, work, exes, rust)
    return 0 if ok else 1


def contracts(args, work):
    """The contracts of gkernel/nat.gdl, evaluated by the second interpreter on a sample: numbers of
    up to 200 bits (a clause costs a recursion over the limbs each time it is evaluated). This is the
    only test of the contracts of the operations that allocate, which `godel prove` does not state."""
    rng = random.Random(args.seed + 1)
    ops = BINARY + UNARY + COUNTED
    vals = [0, 1, 2, 2**32 - 1, 2**32, 2**64 - 1, 2**64, 2**96 + 5, 10**30, (2**32 - 1) * 2**64, 3 * 2**70 + 1]
    lines, want = [], []
    for i in range(args.contracts):
        op = ops[i % len(ops)]
        a = rng.choice(vals) if i % 3 else rng.getrandbits(rng.randrange(1, 200))
        b = rng.choice(vals) if i % 4 else rng.getrandbits(rng.randrange(1, 160))
        if op in ("shl", "shr"):
            b = rng.randrange(0, 100)
        if op == "pow":
            b = rng.randrange(0, 6)
        lines.append("%s %d\n" % (op, a) if op in UNARY else "%s %d %d\n" % (op, a, b))
        want.append(expected(op, a, b))
    path = os.path.join(work, "contracts.txt")
    with open(path, "w") as f:
        f.write("".join(lines))
    t0 = time.time()
    p = run([sys.executable, os.path.join(ROOT, "tools", "gdrun", "gdrun.py"), DRIVER, "--contracts", "--", path], 3600, cwd=ROOT)
    got = p.stdout.split("\n")[:-1]
    equal = sum(1 for g, w in zip(got, want) if g == w)
    err = p.stderr.split("\n")
    summary = next((l for l in err if l.startswith("contracts:")), "no summary")
    false = sorted({l.split(": contract: ")[1].split(" is false")[0] for l in err if l.strip().startswith("false:") and ": contract: " in l})
    print("contracts (gdrun, %d cases, %.1f s): output %d of %d equal; %s" % (len(want), time.time() - t0, equal, len(want), summary[len("contracts: "):]))
    for f in false:
        print("contracts:   false: %s" % f[:160])
    # `hrow` of Limbs.mul_into is reported false by gdrun and is proved: gdrun reads the ghost copy
    # `row` as an alias of `out` (gkernel/tests/gaps/nat_ghost_alias.gdl).
    real = [f for f in false if "invariant hrow" not in f]
    return equal == len(want) and not real


def bench(args, backends, rng, work, exes, rust):
    """10,000 multiplications 1,000 x 1,000 digits; 1,000 divisions 2,000 / 1,000."""
    sets = {
        "mul 1000x1000 digits, 10000 times": ("mul", 1000, 1000, 100, 100),
        "div 2000/1000 digits, 10000 times (ten times the 1,000 asked for, for a stable time)": ("div", 2000, 1000, 100, 100),
    }
    pybench = os.path.join(work, "pybench.py")
    with open(pybench, "w") as f:
        f.write(PY_BENCH)
    for title, (op, la, lb, lines, repeat) in sets.items():
        path = os.path.join(work, "bench-%s.txt" % op)
        with open(path, "w") as f:
            for i in range(lines):
                f.write("%s %d %d\n" % (op, digits(rng, la), digits(rng, lb)))
        runners = []
        for be in backends:
            if be != "interp" and exes.get(be):
                runners.append((be + (" unchecked" if args.unchecked else ""), [exes[be], path]))
        runners.append(("python", [sys.executable, pybench, path]))
        if rust:
            runners.append(("num-bigint", [rust[1], path]))
        times = {}
        outs = {}
        for name, cmd in runners:
            # the time of `repeat` rounds less the time of one round: the
            # arithmetic alone, without reading and printing
            best = {}
            for rep in (1, repeat + 1):
                b = None
                for _ in range(5):
                    t0 = time.perf_counter()
                    p = run(cmd + [str(rep)], 3600)
                    dt = time.perf_counter() - t0
                    b = dt if b is None or dt < b else b
                best[rep] = b
                outs[name] = p.stdout
            times[name] = (best[repeat + 1] - best[1], best[1], best[repeat + 1])
        same = len(set(outs.values())) == 1
        ref_py = times["python"][0]
        ref_rs = times["num-bigint"][0] if "num-bigint" in times else None
        print("bench: %s (%d lines x %d); outputs %s" % (title, lines, repeat, "equal" if same else "DIFFERENT"))
        for name, (net, one, full) in times.items():
            per = net / (lines * repeat) * 1e6
            extra = "  %.2fx python" % (net / ref_py) if ref_py > 0 else ""
            if ref_rs:
                extra += "  %.2fx num-bigint" % (net / ref_rs)
            print("bench:   %-14s %8.3f s net (%.3f s with %d rounds, %.3f s with 1)  %8.2f us each%s"
                  % (name, net, full, repeat + 1, one, per, extra))


if __name__ == "__main__":
    main()
