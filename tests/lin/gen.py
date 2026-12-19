#!/usr/bin/env python3
"""Generate the families of Lin tests named g_*.lin, with their .expected.

    python3 tests/lin/gen.py            write the files
    python3 tests/lin/gen.py --check    exit 1 if a file on disk differs

The expected output is computed here, by a model of LIN.md section 8.4
written in Python and independent of the Rust interpreter: integers are
Python integers, floats go through ctypes. Each test is one operation at
one type (or one conversion between two types); a trap test ends in the
trap named by its `-- trap:` directive, after printing what precedes it.
"""
import ctypes
import math
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

INTS = {
    "u8": (False, 8), "u16": (False, 16), "u32": (False, 32), "u64": (False, 64), "usize": (False, 64),
    "i8": (True, 8), "i16": (True, 16), "i32": (True, 32), "i64": (True, 64), "isize": (True, 64),
}


def lo(t):
    signed, bits = INTS[t]
    return -(1 << (bits - 1)) if signed else 0


def hi(t):
    signed, bits = INTS[t]
    return (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1


def fits(t, v):
    return lo(t) <= v <= hi(t)


def wrap(t, v):
    signed, bits = INTS[t]
    v &= (1 << bits) - 1
    if signed and v > hi(t):
        v -= 1 << bits
    return v


def lit(t, v):
    return f"{v}{t}"


class Trap(Exception):
    pass


def exact(t, v):
    if not fits(t, v):
        raise Trap("arithmetic overflow")
    return v


def trunc_div(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def nonzero(b):
    if b == 0:
        raise Trap("division by zero")


def shift_count(t, k):
    if k >= INTS[t][1]:
        raise Trap("shift out of range")


def rot(t, a, k, left):
    bits = INTS[t][1]
    k %= bits
    if not left:
        k = (bits - k) % bits
    p = a & ((1 << bits) - 1)
    return wrap(t, ((p << k) | (p >> (bits - k))) if k else p)


def op_div(t, a, b):
    nonzero(b)
    return exact(t, trunc_div(a, b))


def op_rem(t, a, b):
    nonzero(b)
    return a - b * trunc_div(a, b)


def op_div_floor(t, a, b):
    nonzero(b)
    return exact(t, a // b)


def op_mod_floor(t, a, b):
    nonzero(b)
    return a - b * (a // b)


def op_shl(t, a, k):
    shift_count(t, k)
    return wrap(t, a << k)


def op_shr(t, a, k):
    shift_count(t, k)
    return a >> k


# name -> (function of (type, a, b), result is bool, second operand is a count)
BINARY = {
    "add": (lambda t, a, b: exact(t, a + b), False, False),
    "sub": (lambda t, a, b: exact(t, a - b), False, False),
    "mul": (lambda t, a, b: exact(t, a * b), False, False),
    "div": (op_div, False, False),
    "rem": (op_rem, False, False),
    "div_floor": (op_div_floor, False, False),
    "mod_floor": (op_mod_floor, False, False),
    "add_wrap": (lambda t, a, b: wrap(t, a + b), False, False),
    "sub_wrap": (lambda t, a, b: wrap(t, a - b), False, False),
    "mul_wrap": (lambda t, a, b: wrap(t, a * b), False, False),
    "and": (lambda t, a, b: wrap(t, a & b), False, False),
    "or": (lambda t, a, b: wrap(t, a | b), False, False),
    "xor": (lambda t, a, b: wrap(t, a ^ b), False, False),
    "shl": (op_shl, False, True),
    "shr": (op_shr, False, True),
    "rol": (lambda t, a, k: rot(t, a, k, True), False, True),
    "ror": (lambda t, a, k: rot(t, a, k, False), False, True),
    "eq": (lambda t, a, b: a == b, True, False),
    "ne": (lambda t, a, b: a != b, True, False),
    "lt": (lambda t, a, b: a < b, True, False),
    "le": (lambda t, a, b: a <= b, True, False),
    "gt": (lambda t, a, b: a > b, True, False),
    "ge": (lambda t, a, b: a >= b, True, False),
}

UNARY = {
    "neg": lambda t, a: exact(t, -a),
    "neg_wrap": lambda t, a: wrap(t, -a),
    "not": lambda t, a: wrap(t, ~a),
}

TRAP_CLASS = {
    "arithmetic overflow": "overflow",
    "division by zero": "division by zero",
    "shift out of range": "shift",
    "narrowing conversion out of range": "narrow",
}
TRAP_SUFFIX = {
    "arithmetic overflow": "overflow",
    "division by zero": "divzero",
    "shift out of range": "shift",
    "narrowing conversion out of range": "narrow",
}


def samples(t):
    """Values of type t: the ends of the range, small values, some others."""
    signed, bits = INTS[t]
    vals = [0, 1, 2, 3, 7, hi(t), hi(t) - 1, hi(t) // 2, hi(t) // 3 + 5]
    if signed:
        vals += [-1, -2, -7, lo(t), lo(t) + 1, lo(t) // 2, -(hi(t) // 3)]
    else:
        vals += [hi(t) // 2 + 1, 1 << (bits - 1), (1 << (bits // 2)) - 1, (1 << (bits // 2)) + 1]
    # A fixed pseudo-random pattern, different per width.
    x = 0x9E3779B97F4A7C15
    for i in range(3):
        x = (x * 6364136223846793005 + 1442695040888963407 + i) & ((1 << 64) - 1)
        vals.append(wrap(t, x >> (64 - bits)))
    out = []
    for v in vals:
        if fits(t, v) and v not in out:
            out.append(v)
    return out


def counts(t):
    bits = INTS[t][1]
    return [0, 1, 2, bits // 2, bits - 1, bits, bits + 1, 200]


def printer(t):
    return "print_bool" if t == "bool" else f"print_{t}"


def show(t, v):
    if t == "bool":
        return "true" if v else "false"
    return str(v)


HEADER = "-- generated by tests/lin/gen.py; do not edit\n"
NINE = re.compile(r"\b(ctz|simd_lookup|simd_test_mask|window_load|window_store|window_copy|le_load|from_le_bytes|to_le_bytes)\(")
KNOWN_A64 = ("-- known: on a64: a64, 2026-11-22 14:01 UTC: waits for the lowering of ctz, simd_lookup, "
             "simd_test_mask, window_*, le_load, from/to_le_bytes")
# Surface revision 4, decisions D6 and D7 (2026-11-22): three more operations.
THREE = re.compile(r"\b(vec_truncate|array_eq|array_ne)\(")
KNOWN_A64_THREE = "-- known: on a64: a64, 2026-11-22 15:45 UTC: waits for the lowering of vec_truncate, array_eq, array_ne"


def emit_binary(tests, op, t):
    fn, is_bool, is_count = BINARY[op]
    ct = "u32" if is_count else t
    rt = "bool" if is_bool else t
    if is_count:
        pairs = [(a, k) for a in samples(t)[:9] for k in counts(t)]
        # A count of another unsigned type is allowed too; one test uses u8, one u64.
    else:
        s = samples(t)
        pairs = [(a, b) for a in s for b in s]
    ok, traps = [], {}
    for a, b in pairs:
        try:
            ok.append((a, b, fn(t, a, b)))
        except Trap as e:
            traps.setdefault(str(e), []).append((a, b))
    name = f"g_int_{op}_{t}"

    def program(calls):
        lines = [HEADER.rstrip("\n")]
        lines.append(f'file 0 "tests/lin/{name}.lin"')
        lines.append(f"fn op(a: {t}, b: {ct}) -> {rt} {{")
        lines.append(f"  let r: {rt} = {op}(a, b) @POS;")
        lines.append("  ret r;")
        lines.append("}")
        lines.append(f"fn show(a: {t}, b: {ct}) -> unit {{")
        lines.append(f"  let r: {rt} = call op(a, b);")
        lines.append(f"  ext {printer(rt)}(r);")
        lines.append("  ext print_nl();")
        lines.append("  ret ();")
        lines.append("}")
        lines.append("fn main() -> unit {")
        for a, b in calls:
            lines.append(f"  call show({lit(t, a)}, {lit(ct, b)});")
        lines.append("  ret ();")
        lines.append("}")
        return lines

    if ok:
        src = "\n".join(program([(a, b) for a, b, _ in ok])) + "\n"
        exp = "".join(show(rt, r) + "\n" for _, _, r in ok)
        tests[name] = (src, exp)
    for msg, bad in traps.items():
        # Two results first, then the trap: output before a trap is kept.
        first = ok[:2]
        calls = [(a, b) for a, b, _ in first] + [bad[0]]
        lines = program(calls)
        lines.insert(1, f"-- trap: {TRAP_CLASS[msg]}")
        # The file directive moved down by one line; keep the position right.
        src = "\n".join(lines) + "\n"
        exp = "".join(show(rt, r) + "\n" for _, _, r in first)
        tests[f"{name}_{TRAP_SUFFIX[msg]}"] = (src, exp)
        if len(bad) > 1 and msg == "arithmetic overflow":
            calls = [bad[-1]]
            lines = program(calls)
            lines.insert(1, f"-- trap: {TRAP_CLASS[msg]}")
            tests[f"{name}_{TRAP_SUFFIX[msg]}2"] = ("\n".join(lines) + "\n", "")


EXACT = {"add": lambda a, b: a + b, "sub": lambda a, b: a - b, "mul": lambda a, b: a * b}


def emit_ov(tests, op, t):
    """`add_ov`, `sub_ov`, `mul_ov`: the wrapped result and whether the exact one was out of range."""
    s = samples(t)
    name = f"g_int_{op}_ov_{t}"
    lines = [HEADER.rstrip("\n")]
    lines.append(f"fn op(a: {t}, b: {t}) -> ({t}, bool) {{")
    lines.append(f"  let r: ({t}, bool) = {op}_ov(a, b);")
    lines.append("  ret r;")
    lines.append("}")
    lines.append(f"fn show(a: {t}, b: {t}) -> unit {{")
    lines.append(f"  let r: ({t}, bool) = call op(a, b);")
    lines.append(f"  let v: {t} = r.0;")
    lines.append("  let o: bool = r.1;")
    lines.append(f"  ext {printer(t)}(v);")
    lines.append("  ext print_byte(32u8);")
    lines.append("  ext print_bool(o);")
    lines.append("  ext print_nl();")
    lines.append("  ret ();")
    lines.append("}")
    lines.append("fn main() -> unit {")
    exp = []
    for a in s:
        for b in s:
            r = EXACT[op](a, b)
            lines.append(f"  call show({lit(t, a)}, {lit(t, b)});")
            exp.append(f"{wrap(t, r)} {show('bool', not fits(t, r))}\n")
    lines.append("  ret ();")
    lines.append("}")
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


def emit_sat(tests, op, t):
    """`add_sat`, `sub_sat`, `mul_sat`: the exact result clamped to the range of the type."""
    s = samples(t)
    name = f"g_int_{op}_sat_{t}"
    lines = [HEADER.rstrip("\n")]
    lines.append(f"fn op(a: {t}, b: {t}) -> {t} {{")
    lines.append(f"  let r: {t} = {op}_sat(a, b);")
    lines.append("  ret r;")
    lines.append("}")
    lines.append(f"fn show(a: {t}, b: {t}) -> unit {{")
    lines.append(f"  let r: {t} = call op(a, b);")
    lines.append(f"  ext {printer(t)}(r);")
    lines.append("  ext print_nl();")
    lines.append("  ret ();")
    lines.append("}")
    lines.append("fn main() -> unit {")
    exp = []
    for a in s:
        for b in s:
            r = EXACT[op](a, b)
            lines.append(f"  call show({lit(t, a)}, {lit(t, b)});")
            exp.append(f"{min(max(r, lo(t)), hi(t))}\n")
    lines.append("  ret ();")
    lines.append("}")
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


def emit_unary(tests, op, t):
    fn = UNARY[op]
    if op == "neg" and not INTS[t][0]:
        return
    ok, traps = [], []
    for a in samples(t):
        try:
            ok.append((a, fn(t, a)))
        except Trap as e:
            traps.append((a, str(e)))
    name = f"g_int_{op}_{t}"

    def program(vals):
        lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
        lines.append(f"fn op(a: {t}) -> {t} {{")
        lines.append(f"  let r: {t} = {op}(a) @POS;")
        lines.append("  ret r;")
        lines.append("}")
        lines.append("fn main() -> unit {")
        for i, a in enumerate(vals):
            lines.append(f"  let r{i}: {t} = call op({lit(t, a)});")
            lines.append(f"  ext {printer(t)}(r{i});")
            lines.append("  ext print_nl();")
        lines.append("  ret ();")
        lines.append("}")
        return lines

    tests[name] = ("\n".join(program([a for a, _ in ok])) + "\n", "".join(f"{r}\n" for _, r in ok))
    if traps:
        a, msg = traps[0]
        lines = program([ok[0][0], a])
        lines.insert(1, f"-- trap: {TRAP_CLASS[msg]}")
        tests[f"{name}_{TRAP_SUFFIX[msg]}"] = ("\n".join(lines) + "\n", f"{ok[0][1]}\n")


def emit_count_types(tests):
    """Shift and rotate counts of every unsigned type."""
    lines = [HEADER.rstrip("\n")]
    exp = []
    n = 0
    for ct in ["u8", "u16", "u32", "u64", "usize"]:
        for op, a, k in [("shl", 3, 4), ("shr", -64, 3), ("rol", 0x40000001, 1), ("ror", 3, 1)]:
            t = "i32"
            lines.append(f"fn `{op}_{ct}`(a: {t}, k: {ct}) -> {t} {{ let r: {t} = {op}(a, k); ret r; }}")
            r = BINARY[op][0](t, a, k)
            exp.append((f"{op}_{ct}", lit(t, a), lit(ct, k), r))
    lines.append("fn main() -> unit {")
    for fn, a, k, r in exp:
        lines.append(f"  let r{n}: i32 = call `{fn}`({a}, {k});")
        lines.append(f"  ext print_i32(r{n});")
        lines.append("  ext print_nl();")
        n += 1
    lines.append("  ret ();")
    lines.append("}")
    tests["g_int_count_types"] = ("\n".join(lines) + "\n", "".join(f"{r}\n" for _, _, _, r in exp))


def emit_conv(tests, s, t):
    """conv and trunc from s to t."""
    name = f"g_conv_{s}_{t}"
    vals = samples(s)
    ok = [v for v in vals if fits(t, v)]
    bad = [v for v in vals if not fits(t, v)]

    def program(convs, truncs):
        lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
        lines.append(f"fn c(a: {s}) -> {t} {{")
        lines.append(f"  let r: {t} = conv(a) @POS;")
        lines.append("  ret r;")
        lines.append("}")
        lines.append(f"fn t(a: {s}) -> {t} {{")
        lines.append(f"  let r: {t} = trunc(a);")
        lines.append("  ret r;")
        lines.append("}")
        lines.append("fn main() -> unit {")
        i = 0
        for fn, group in (("t", truncs), ("c", convs)):
            for v in group:
                lines.append(f"  let r{i}: {t} = call {fn}({lit(s, v)});")
                lines.append(f"  ext {printer(t)}(r{i});")
                lines.append("  ext print_nl();")
                i += 1
        lines.append("  ret ();")
        lines.append("}")
        return lines

    exp = "".join(f"{wrap(t, v)}\n" for v in vals) + "".join(f"{v}\n" for v in ok)
    tests[name] = ("\n".join(program(ok, vals)) + "\n", exp)
    if bad:
        for k, v in enumerate([bad[0], bad[-1]] if len(bad) > 1 else [bad[0]]):
            lines = program(ok[:1] + [v], [])
            lines.insert(1, "-- trap: narrow")
            src = "\n".join(lines) + "\n"
            tests[f"{name}_narrow{k + 1 if len(bad) > 1 else ''}"] = (src, "".join(f"{x}\n" for x in ok[:1]))


# ---------------------------------------------------------------------------
# Floats
# ---------------------------------------------------------------------------

def f32(x):
    """Round a Python float to binary32."""
    return ctypes.c_float(x).value


def bits32(x):
    if x != x:
        return 0x7FC00000
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits64(x):
    if x != x:
        return 0x7FF8000000000000
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def from_bits32(b):
    return struct.unpack("<f", struct.pack("<I", b))[0]


def from_bits64(b):
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def flit(t, x):
    """A float literal: decimal with enough digits to be exact."""
    if x != x:
        return f"nan_{t}"
    if math.isinf(x):
        return ("-" if x < 0 else "") + f"inf_{t}"
    if t == "f32":
        # 9 significant digits identify a binary32 value.
        s = f"{x:.9g}"
        assert f32(float(s)) == x, (s, x)
    else:
        s = repr(x)
    if s.startswith("-"):
        return f"{s}{t}"
    return f"{s}{t}"


def fdiv(a, b):
    if b == 0:
        if a != a or a == 0:
            return math.nan
        neg = (math.copysign(1, a) < 0) != (math.copysign(1, b) < 0)
        return -math.inf if neg else math.inf
    return a / b


def fsqrt(a):
    if a != a or a < 0:
        return math.nan
    if math.isinf(a):
        return a
    return math.sqrt(a)


def fmul(a, b):
    try:
        return a * b
    except OverflowError:
        return math.inf


FLOAT_BINARY = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": fmul,
    "div": fdiv,
}
FLOAT_COMPARE = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "ge": lambda a, b: a >= b,
}


def fsamples(t):
    if t == "f32":
        raw = [0.0, -0.0, 1.0, -1.5, 0.1, 3.0, 16777216.0, 16777217.0, 1e-45, 3.4028235e38, 1.17549435e-38,
               -2.5e-7, 123456.789, math.inf, -math.inf, math.nan]
        return [f32(x) for x in raw]
    return [0.0, -0.0, 1.0, -1.5, 0.1, 3.0, 9007199254740992.0, 9007199254740993.0, 5e-324,
            1.7976931348623157e308, 2.2250738585072014e-308, -2.5e-7, 123456.789, math.inf, -math.inf, math.nan]


def emit_float(tests, t):
    rnd = f32 if t == "f32" else (lambda x: x)
    bits = bits32 if t == "f32" else bits64
    width = 8 if t == "f32" else 16
    s = fsamples(t)
    for op, fn in FLOAT_BINARY.items():
        name = f"g_float_{op}_{t}"
        lines = [HEADER.rstrip("\n")]
        lines.append(f"fn op(a: {t}, b: {t}) -> unit {{")
        lines.append(f"  let r: {t} = {op}(a, b);")
        lines.append(f"  ext print_{t}_bits(r);")
        lines.append("  ext print_nl();")
        lines.append("  ret ();")
        lines.append("}")
        lines.append("fn main() -> unit {")
        exp = []
        for a in s:
            for b in s:
                lines.append(f"  call op({flit(t, a)}, {flit(t, b)});")
                exp.append(f"{bits(rnd(fn(a, b))):0{width}x}\n")
        lines.append("  ret ();")
        lines.append("}")
        tests[name] = ("\n".join(lines) + "\n", "".join(exp))
    for op, fn in FLOAT_COMPARE.items():
        name = f"g_float_{op}_{t}"
        lines = [HEADER.rstrip("\n")]
        lines.append(f"fn op(a: {t}, b: {t}) -> unit {{")
        lines.append(f"  let r: bool = {op}(a, b);")
        lines.append("  ext print_bool(r);")
        lines.append("  ext print_nl();")
        lines.append("  ret ();")
        lines.append("}")
        lines.append("fn main() -> unit {")
        exp = []
        for a in s:
            for b in s:
                lines.append(f"  call op({flit(t, a)}, {flit(t, b)});")
                exp.append("true\n" if fn(a, b) else "false\n")
        lines.append("  ret ();")
        lines.append("}")
        tests[name] = ("\n".join(lines) + "\n", "".join(exp))
    for op, fn in (("neg", lambda a: -a), ("sqrt", fsqrt)):
        name = f"g_float_{op}_{t}"
        lines = [HEADER.rstrip("\n")]
        lines.append(f"fn op(a: {t}) -> unit {{")
        lines.append(f"  let r: {t} = {op}(a);")
        lines.append(f"  ext print_{t}_bits(r);")
        lines.append("  ext print_nl();")
        lines.append("  ret ();")
        lines.append("}")
        lines.append("fn main() -> unit {")
        exp = []
        for a in s:
            lines.append(f"  call op({flit(t, a)});")
            exp.append(f"{bits(rnd(fn(a))):0{width}x}\n")
        lines.append("  ret ();")
        lines.append("}")
        tests[name] = ("\n".join(lines) + "\n", "".join(exp))
    # Bit patterns in both directions.
    it = "u32" if t == "f32" else "u64"
    name = f"g_float_bitcast_{t}"
    lines = [HEADER.rstrip("\n"), "fn main() -> unit {"]
    exp = []
    for i, a in enumerate(s):
        lines.append(f"  let a{i}: {t} = {flit(t, a)};")
        lines.append(f"  let b{i}: {it} = bitcast(a{i});")
        lines.append(f"  ext print_{it}(b{i});")
        lines.append("  ext print_nl();")
        lines.append(f"  let c{i}: {t} = bitcast(b{i});")
        lines.append(f"  ext print_{t}_bits(c{i});")
        lines.append("  ext print_nl();")
        exp.append(f"{bits(a)}\n{bits(a):0{width}x}\n")
    # A NaN with a payload is the same value as the canonical one.
    payload = 0x7FC12345 if t == "f32" else 0x7FF8000000012345
    lines.append(f"  let p: {t} = bitcast({payload}{it});")
    lines.append(f"  let q: {it} = bitcast(p);")
    lines.append(f"  ext print_{it}(q);")
    lines.append("  ext print_nl();")
    exp.append(f"{bits(math.nan)}\n")
    lines.append("  ret ();")
    lines.append("}")
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


def int_to_float(v, mant):
    """v rounded to a float with `mant` bits of mantissa, ties to even.
    The result is exact as a Python float for mant <= 53."""
    if v == 0:
        return 0.0
    neg = v < 0
    m = abs(v)
    n = m.bit_length()
    if n > mant:
        shift = n - mant
        q, r = m >> shift, m & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if r > half or (r == half and (q & 1)):
            q += 1
        m = q << shift
    x = float(m)
    return -x if neg else x


def emit_float_conv(tests):
    # Integer to float.
    for ft, mant, bits, width in (("f32", 24, bits32, 8), ("f64", 53, bits64, 16)):
        for it in INTS:
            name = f"g_conv_{it}_{ft}"
            vals = samples(it)
            lines = [HEADER.rstrip("\n")]
            lines.append(f"fn c(a: {it}) -> unit {{")
            lines.append(f"  let r: {ft} = conv(a);")
            lines.append(f"  ext print_{ft}_bits(r);")
            lines.append("  ext print_nl();")
            lines.append("  ret ();")
            lines.append("}")
            lines.append("fn main() -> unit {")
            exp = []
            for v in vals:
                lines.append(f"  call c({lit(it, v)});")
                exp.append(f"{bits(int_to_float(v, mant)):0{width}x}\n")
            lines.append("  ret ();")
            lines.append("}")
            tests[name] = ("\n".join(lines) + "\n", "".join(exp))
    # Float to integer.
    for ft in ("f32", "f64"):
        rnd = f32 if ft == "f32" else (lambda x: x)
        for it in INTS:
            name = f"g_conv_{ft}_{it}"
            cands = [0.0, -0.0, 0.5, -0.5, 0.99, -0.99, 1.0, 1.5, -1.5, 2.5, 100.75, -100.75,
                     float(hi(it)), float(lo(it)), float(hi(it)) / 2, float(hi(it)) * 2, float(lo(it)) * 2 - 2,
                     float(hi(it)) + 1.0, float(lo(it)) - 1.0, float(lo(it)) - 0.5, 1e30, -1e30,
                     math.inf, -math.inf, math.nan]
            cands = [rnd(x) for x in cands]
            ok, bad = [], []
            for x in cands:
                if x != x or math.isinf(x):
                    bad.append(x)
                    continue
                v = int(x)  # truncation toward zero
                (ok if fits(it, v) else bad).append(x)

            def program(vals):
                lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
                lines.append(f"fn c(a: {ft}) -> {it} {{")
                lines.append(f"  let r: {it} = conv(a) @POS;")
                lines.append("  ret r;")
                lines.append("}")
                lines.append("fn main() -> unit {")
                for i, x in enumerate(vals):
                    lines.append(f"  let r{i}: {it} = call c({flit(ft, x)});")
                    lines.append(f"  ext {printer(it)}(r{i});")
                    lines.append("  ext print_nl();")
                lines.append("  ret ();")
                lines.append("}")
                return lines

            tests[name] = ("\n".join(program(ok)) + "\n", "".join(f"{int(x)}\n" for x in ok))
            seen = []
            for x in bad:
                key = "nan" if x != x else ("pos" if x > 0 else "neg")
                if key in seen:
                    continue
                seen.append(key)
                lines = program([ok[0], x])
                lines.insert(1, "-- trap: narrow")
                src = "\n".join(lines) + "\n"
                tests[f"{name}_narrow_{key}"] = (src, f"{int(ok[0])}\n")
    # Between the float types.
    lines = [HEADER.rstrip("\n"), "fn main() -> unit {"]
    exp = []
    i = 0
    for x in fsamples("f32"):
        lines.append(f"  let a{i}: f32 = {flit('f32', x)};")
        lines.append(f"  let b{i}: f64 = conv(a{i});")
        lines.append(f"  ext print_f64_bits(b{i});")
        lines.append("  ext print_nl();")
        exp.append(f"{bits64(x):016x}\n")
        i += 1
    for x in fsamples("f64") + [1e39, -1e39, 3.4028235677973366e38, 1e-46, 16777217.0, 0.1]:
        lines.append(f"  let a{i}: f64 = {flit('f64', x)};")
        lines.append(f"  let b{i}: f32 = conv(a{i});")
        lines.append(f"  ext print_f32_bits(b{i});")
        lines.append("  ext print_nl();")
        exp.append(f"{bits32(f32(x)):08x}\n")
        i += 1
    lines.append("  ret ();")
    lines.append("}")
    tests["g_conv_float_float"] = ("\n".join(lines) + "\n", "".join(exp))


def emit_bool(tests):
    lines = [HEADER.rstrip("\n")]
    exp = []
    for op, fn in (("and", lambda a, b: a and b), ("or", lambda a, b: a or b), ("xor", lambda a, b: a != b),
                   ("eq", lambda a, b: a == b), ("ne", lambda a, b: a != b)):
        lines.append(f"fn `b_{op}`(a: bool, b: bool) -> unit {{")
        lines.append(f"  let r: bool = {op}(a, b);")
        lines.append("  ext print_bool(r);")
        lines.append("  ext print_nl();")
        lines.append("  ret ();")
        lines.append("}")
    lines.append("fn main() -> unit {")
    for op, fn in (("and", lambda a, b: a and b), ("or", lambda a, b: a or b), ("xor", lambda a, b: a != b),
                   ("eq", lambda a, b: a == b), ("ne", lambda a, b: a != b)):
        for a in (False, True):
            for b in (False, True):
                lines.append(f"  call `b_{op}`({show('bool', a)}, {show('bool', b)});")
                exp.append(show("bool", fn(a, b)) + "\n")
    lines.append("  let n0: bool = not(false);")
    lines.append("  ext print_bool(n0);")
    lines.append("  let n1: bool = not(true);")
    lines.append("  ext print_bool(n1);")
    lines.append("  ext print_nl();")
    exp.append("truefalse\n")
    for t in INTS:
        lines.append(f"  let `c0_{t}`: {t} = conv(false);")
        lines.append(f"  ext print_{t}(`c0_{t}`);")
        lines.append(f"  let `c1_{t}`: {t} = conv(true);")
        lines.append(f"  ext print_{t}(`c1_{t}`);")
        exp.append("01")
    lines.append("  ext print_nl();")
    exp.append("\n")
    lines.append("  ret ();")
    lines.append("}")
    tests["g_bool_ops"] = ("\n".join(lines) + "\n", "".join(exp))


# Operands the C compiler can compute. Finding 047 of thread `fuzz`
# (2026-11-22): GCC 13.3 at -O2 folded a checked multiplication wrongly when
# one operand was a constant and the other a narrower unsigned value,
# widened, whose bits it could see. These tests give every checked,
# overflow-reporting and saturating addition, subtraction and
# multiplication such an operand, at every type a narrower one widens to,
# with constants that put the exact result on both sides of each end of the
# range.

CC_SOURCES = ("u8", "u16", "u32", "i8", "i16", "i32")
CC_KINDS = ("array", "bytes", "folded")


def cc_value(s):
    """Every bit set for an unsigned type, the least value for a signed one."""
    return lo(s) if INTS[s][0] else hi(s)


def cc_widens(s, t):
    """Every value of s is a value of the wider t."""
    return INTS[s][1] < INTS[t][1] and (INTS[t][0] or not INTS[s][0])


def cc_source(s, kind):
    """Statements after which `x: s` holds cc_value(s), read from an array
    literal, from a string literal (a table of bytes in the emitted C), or
    computed from two literals."""
    v = cc_value(s)
    if kind == "array":
        other = -2 if INTS[s][0] else hi(s) - 1
        return [f"  let a: [{s}; 3] = [{lit(s, v)}, {lit(s, other)}, {lit(s, 7)}];", f"  let x: {s} = a[0usize];"]
    if kind == "bytes":
        assert s == "u8"
        return ['  let b: slice u8 = lit_bytes("\\xff\\x01\\x80");', "  let x: u8 = b[0usize];"]
    if INTS[s][0]:
        return [f"  let x: {s} = sub_wrap({lit(s, v + 1)}, {lit(s, 1)});"]
    return [f"  let x: {s} = add_wrap({lit(s, v - 1)}, {lit(s, 1)});"]


def cc_cases(t, v):
    """(operation, the constant is the left operand, the constant)."""
    mn, mx = lo(t), hi(t)
    out = []

    def push(op, left, c):
        if fits(t, c) and (op, left, c) not in out:
            out.append((op, left, c))

    for c in (mx, mx - v, mx - v + 1, mn, mn - v, mn - v - 1, 0, 1):
        push("add", True, c)
        push("add", False, c)
    for c in (mn, mn + v, mn + v - 1, mx, mx + v, mx + v + 1, 0):
        push("sub", True, c)
    for c in (mx, mn, v - mx, v - mx - 1, v - mn, v - mn + 1, 1):
        push("sub", False, c)
    q1, q2 = trunc_div(mx, v), trunc_div(mn, v)
    for c in (mx, mn, -1, 2, 3, q1, q1 + 1, q1 - 1, q2, q2 + 1, q2 - 1):
        push("mul", True, c)
        push("mul", False, c)
    return out


def emit_ccfold(tests, t, kind):
    """One line per case: the wrapped result, whether the exact one is out
    of range, the saturated result and, if it is in range, the checked one."""
    sources = [s for s in CC_SOURCES if cc_widens(s, t) and (kind != "bytes" or s == "u8")]
    if not sources:
        return
    lines = [HEADER.rstrip("\n")]
    exp = []
    for s in sources:
        v = cc_value(s)
        lines.append(f"fn `from_{s}`() -> unit {{")
        lines += cc_source(s, kind)
        lines.append(f"  let y: {t} = conv(x);")
        for i, (op, left, c) in enumerate(cc_cases(t, v)):
            a, b = (lit(t, c), "y") if left else ("y", lit(t, c))
            e = EXACT[op](c, v) if left else EXACT[op](v, c)
            lines.append(f"  let `p{i}`: ({t}, bool) = {op}_ov({a}, {b});")
            lines.append(f"  let `v{i}`: {t} = `p{i}`.0;")
            lines.append(f"  let `o{i}`: bool = `p{i}`.1;")
            lines.append(f"  ext {printer(t)}(`v{i}`);")
            lines.append("  ext print_byte(32u8);")
            lines.append(f"  ext print_bool(`o{i}`);")
            lines.append("  ext print_byte(32u8);")
            lines.append(f"  let `s{i}`: {t} = {op}_sat({a}, {b});")
            lines.append(f"  ext {printer(t)}(`s{i}`);")
            text = f"{wrap(t, e)} {show('bool', not fits(t, e))} {min(max(e, lo(t)), hi(t))}"
            if fits(t, e):
                lines.append(f"  let `c{i}`: {t} = {op}({a}, {b});")
                lines.append("  ext print_byte(32u8);")
                lines.append(f"  ext {printer(t)}(`c{i}`);")
                text += f" {e}"
            lines.append("  ext print_nl();")
            exp.append(text + "\n")
        lines.append("  ret ();")
        lines.append("}")
    lines.append("fn main() -> unit {")
    for s in sources:
        lines.append(f"  call `from_{s}`();")
    lines.append("  ret ();")
    lines.append("}")
    tests[f"g_ccfold_{t}_{kind}"] = ("\n".join(lines) + "\n", "".join(exp))


def emit_ccfold_trap(tests, t, op, s):
    """The checked operation one step outside the range: the trap."""
    v = cc_value(s)
    mn, mx = lo(t), hi(t)
    if op == "add":
        c = mx - v + 1 if v > 0 else mn - v - 1
    elif op == "sub":
        c = mn + v - 1 if v > 0 else mx + v + 1
    else:
        c = trunc_div(mx, v) + 1 if v > 0 else trunc_div(mn, v) + 1
    assert fits(t, c) and not fits(t, EXACT[op](c, v)), (t, op, s)
    name = f"g_ccfold_{op}_{t}_from_{s}_overflow"
    lines = [HEADER.rstrip("\n"), "-- trap: overflow", f'file 0 "tests/lin/{name}.lin"', "fn main() -> unit {"]
    lines += cc_source(s, "array")
    lines.append(f"  let y: {t} = conv(x);")
    lines.append(f"  let r: {t} = {op}({lit(t, c)}, y) @POS;")
    lines.append(f"  ext {printer(t)}(r);")
    lines.append("  ext print_nl();")
    lines.append("  ret ();")
    lines.append("}")
    tests[name] = ("\n".join(lines) + "\n", "")


def emit_ccfold_ctz(tests, t):
    """`ctz` of values the C compiler can see: read from an array literal
    of a narrower or equal unsigned type and converted up. The emitted C
    calls a builtin for it, and a builtin is what finding 047 was about."""
    bits = INTS[t][1]
    lines = [HEADER.rstrip("\n")]
    exp = []
    sources = [s for s in INTS if not INTS[s][0] and INTS[s][1] <= bits and s not in ("usize",) or s == t]
    for s in sources:
        sb = INTS[s][1]
        vals = [1 << (sb - 1), 0, hi(s), 1 << (sb // 2), 1, hi(s) - 1]
        lines.append(f"fn `from_{s}`() -> unit {{")
        lines.append(f"  let a: [{s}; {len(vals)}] = [{', '.join(lit(s, v) for v in vals)}];")
        for i, v in enumerate(vals):
            lines.append(f"  let `x{i}`: {s} = a[{i}usize];")
            if s == t:
                lines.append(f"  let `r{i}`: {t} = ctz(`x{i}`);")
            else:
                lines.append(f"  let `y{i}`: {t} = conv(`x{i}`);")
                lines.append(f"  let `r{i}`: {t} = ctz(`y{i}`);")
            lines.append(f"  ext {printer(t)}(`r{i}`);")
            lines.append("  ext print_nl();")
            exp.append(f"{op_ctz(t, v)}\n")
        lines.append("  ret ();")
        lines.append("}")
    lines.append("fn main() -> unit {")
    for s in sources:
        lines.append(f"  call `from_{s}`();")
    lines.append("  ret ();")
    lines.append("}")
    tests[f"g_ccfold_ctz_{t}"] = ("\n".join(lines) + "\n", "".join(exp))


# ---------------------------------------------------------------------
# Byte blocks, masks, static windows and little-endian words
# (LIN.md 10.1 and 10.2). The model is the list specification of each
# row: a vector is the list of its lanes, a view the list it denotes.

UNSIGNED = [t for t in INTS if not INTS[t][0]]


def op_ctz(t, a):
    """The count of trailing zero bits; the width for 0."""
    return INTS[t][1] if a == 0 else (a & -a).bit_length() - 1


def op_lookup(table, idx):
    return [table[i] if i < 16 else 0 for i in idx]


def op_test_mask(a, b):
    return sum(1 << k for k, (x, y) in enumerate(zip(a, b)) if x & y)


def le_word(bs):
    return sum(b << (8 * k) for k, b in enumerate(bs))


def window(xs, a, n):
    """The n elements at a, or the trap of a range: a + n <= len in
    natural numbers (the sum is a Python integer and does not wrap)."""
    if a + n > len(xs):
        raise Trap("range out of bounds")
    return xs[a:a + n]


def noise(seed, count, bits=8):
    """A fixed pseudo-random list, different per seed."""
    x = (0x9E3779B97F4A7C15 ^ (seed * 0xD1B54A32D192ED03)) & ((1 << 64) - 1)
    out = []
    for _ in range(count):
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        out.append(x >> (64 - bits))
    return out


def array_lit(t, xs):
    return "[" + ", ".join(lit(t, x) for x in xs) + "]"


def show_fn(t):
    """`show(s)`: the elements of a slice, each followed by a space."""
    return [
        f"fn show(s: slice {t}) -> unit {{",
        "  let n: usize = len(s);",
        "  loop l(i: usize = 0usize) {",
        "    let stop: bool = eq(i, n);",
        "    case stop {",
        "      true => { ext print_nl(); ret (); }",
        "      false => {",
        f"        let x: {t} = s[i];",
        f"        ext {printer(t)}(x); ext print_byte(32u8);",
        "        let i1: usize = add(i, 1usize);",
        "        continue l(i1);",
        "      }",
        "    }",
        "  }",
        "}",
    ]


def shown(xs):
    return "".join(f"{x} " for x in xs) + "\n"


def emit_ctz(tests, t):
    bits = INTS[t][1]
    vals = [0]
    for k in range(bits):
        vals += [1 << k, (1 << k) | (1 << (bits - 1)), hi(t) - ((1 << k) - 1)]
    vals += samples(t)
    seen = []
    for v in vals:
        if v not in seen:
            seen.append(v)
    name = f"g_int_ctz_{t}"
    lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
    lines += [f"fn op(a: {t}) -> {t} {{", f"  let r: {t} = ctz(a) @POS;", "  ret r;", "}", "fn main() -> unit {"]
    for i, a in enumerate(seen):
        lines += [f"  let r{i}: {t} = call op({lit(t, a)});", f"  ext {printer(t)}(r{i});", "  ext print_nl();"]
    lines += ["  ret ();", "}"]
    tests[name] = ("\n".join(lines) + "\n", "".join(f"{op_ctz(t, a)}\n" for a in seen))


def emit_lookup(tests, n):
    tables = [
        [0x10 + 13 * i for i in range(16)],
        [0xFF, 0x00, 0x80, 0x7F, 0x01, 0xFE, 0x55, 0xAA, 0x0F, 0xF0, 0x33, 0xCC, 0x11, 0xEE, 0x99, 0x66],
    ]
    indices = []
    # Each of the sixteen entries at each lane position.
    for r in range(16):
        indices.append([(k + r) % 16 for k in range(n)])
    # Indices that are not in the table: every lane, then mixed lanes.
    for v in (16, 17, 31, 32, 127, 128, 240, 255):
        indices.append([v] * n)
    indices.append([k % 16 if k % 2 == 0 else 255 - k for k in range(n)])
    indices.append([15 if k in (0, n - 1) else 16 for k in range(n)])
    for seed in range(3):
        indices.append(noise(100 + n + seed, n))
    name = f"g_simd_lookup_{n}"
    lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
    lines += [
        f"fn look(t: simd 16 u8, i: simd {n} u8) -> simd {n} u8 {{",
        f"  let r: simd {n} u8 = simd_lookup(t, i) @POS;",
        "  ret r;",
        "}",
    ]
    lines += show_fn("u8")
    lines.append("fn main() -> unit {")
    exp = []
    j = 0
    for ti, table in enumerate(tables):
        lines.append(f"  let ta{ti}: [u8; 16] = {array_lit('u8', table)};")
        lines.append(f"  let t{ti}: simd 16 u8 = simd_from_array(ta{ti});")
        for idx in indices:
            lines += [
                f"  let a{j}: [u8; {n}] = {array_lit('u8', idx)};",
                f"  let ix{j}: simd {n} u8 = simd_from_array(a{j});",
                f"  let r{j}: simd {n} u8 = call look(t{ti}, ix{j});",
                f"  let o{j}: [u8; {n}] = simd_to_array(r{j});",
                f"  let s{j}: slice u8 = o{j}[0usize..{n}usize];",
                f"  call show(s{j});",
            ]
            exp.append(shown(op_lookup(table, idx)))
            j += 1
    lines += ["  ret ();", "}"]
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


def emit_test_mask(tests, n):
    t = f"u{n}"
    pairs = [([0] * n, [0] * n), ([255] * n, [255] * n), ([0xF0] * n, [0x0F] * n), ([0] * n, [255] * n)]
    for k in range(n):
        # One lane with one bit, against all ones; all but one lane.
        pairs.append(([(1 << (k % 8)) if i == k else 0 for i in range(n)], [255] * n))
        pairs.append(([255] * n, [0 if i == k else 255 for i in range(n)]))
        # The same lane, bits that do not meet.
        if k % 4 == 0:
            pairs.append(([(1 << (k % 8)) if i == k else 0 for i in range(n)],
                          [(255 ^ (1 << (k % 8))) if i == k else 255 for i in range(n)]))
    for seed in range(4):
        pairs.append((noise(200 + n + seed, n), noise(300 + n + seed, n)))
    name = f"g_simd_test_mask_{n}"
    lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
    lines += [
        f"fn mask(a: simd {n} u8, b: simd {n} u8) -> {t} {{",
        f"  let r: {t} = simd_test_mask(a, b) @POS;",
        "  ret r;",
        "}",
        "fn main() -> unit {",
    ]
    exp = []
    for j, (a, b) in enumerate(pairs):
        lines += [
            f"  let x{j}: [u8; {n}] = {array_lit('u8', a)};",
            f"  let y{j}: [u8; {n}] = {array_lit('u8', b)};",
            f"  let a{j}: simd {n} u8 = simd_from_array(x{j});",
            f"  let b{j}: simd {n} u8 = simd_from_array(y{j});",
            f"  let r{j}: {t} = call mask(a{j}, b{j});",
            f"  ext {printer(t)}(r{j});",
            "  ext print_nl();",
        ]
        exp.append(f"{op_test_mask(a, b)}\n")
    lines += ["  ret ();", "}"]
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


TOP = (1 << 64) - 1


def window_offsets(length, n):
    """Offsets that are in bounds, then the ones that trap: one past the
    last, the length itself, and two whose sum with n does not fit."""
    last = length - n
    good = sorted({0, last // 2, last})
    bad = [last + 1, length, TOP, TOP - n + 1]
    return good, bad


def window_backing(t, n):
    """An array of n + 7 distinct elements and the view `b[2 .. n + 6]`
    of it: the view ends one element before the array does, so a load one
    past the view's end is inside the array and must still trap."""
    bits = INTS[t][1]
    total = n + 7
    xs = [wrap(t, (i + 1) * 0x0101010101010101 + (i << (bits - 4))) for i in range(total)]
    return xs, 2, total - 1


def emit_window_load(tests, t, n):
    xs, lo_, hi_ = window_backing(t, n)
    view = xs[lo_:hi_]
    good, bad = window_offsets(len(view), n)
    name = f"g_window_load_{t}_{n}"

    def program(offsets):
        lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
        lines += [
            f"fn win(s: slice {t}, a: usize) -> [{t}; {n}] {{",
            f"  let w: [{t}; {n}] = window_load(s, a) @POS;",
            "  ret w;",
            "}",
        ]
        lines += show_fn(t)
        lines += [
            "fn main() -> unit {",
            f"  let b: [{t}; {len(xs)}] = {array_lit(t, xs)};",
            f"  let s: slice {t} = b[{lo_}usize..{hi_}usize];",
        ]
        for j, a in enumerate(offsets):
            lines += [
                f"  let w{j}: [{t}; {n}] = call win(s, {a}usize);",
                f"  let v{j}: slice {t} = w{j}[0usize..{n}usize];",
                f"  call show(v{j});",
            ]
        lines += ["  ret ();", "}"]
        return lines

    tests[name] = ("\n".join(program(good)) + "\n", "".join(shown(window(view, a, n)) for a in good))
    for k, a in enumerate(bad):
        lines = program([good[0], a])
        lines.insert(1, "-- trap: bounds")
        tests[f"{name}_trap{k}"] = ("\n".join(lines) + "\n", shown(window(view, good[0], n)))


def emit_window_load_simd(tests, t, n):
    """`window_load` at a vector type: the same elements, as lanes."""
    xs, lo_, hi_ = window_backing(t, n)
    view = xs[lo_:hi_]
    good, bad = window_offsets(len(view), n)
    name = f"g_window_load_simd_{t}_{n}"

    def program(offsets):
        lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
        lines += [
            f"fn win(s: slice {t}, a: usize) -> simd {n} {t} {{",
            f"  let w: simd {n} {t} = window_load(s, a) @POS;",
            "  ret w;",
            "}",
        ]
        lines += show_fn(t)
        lines += [
            "fn main() -> unit {",
            f"  let b: [{t}; {len(xs)}] = {array_lit(t, xs)};",
            f"  let s: slice {t} = b[{lo_}usize..{hi_}usize];",
        ]
        for j, a in enumerate(offsets):
            lines += [
                f"  let w{j}: simd {n} {t} = call win(s, {a}usize);",
                f"  let x{j}: [{t}; {n}] = simd_to_array(w{j});",
                f"  let v{j}: slice {t} = x{j}[0usize..{n}usize];",
                f"  call show(v{j});",
            ]
        lines += ["  ret ();", "}"]
        return lines

    tests[name] = ("\n".join(program(good)) + "\n", "".join(shown(window(view, a, n)) for a in good))
    for k, a in enumerate(bad):
        lines = program([good[0], a])
        lines.insert(1, "-- trap: bounds")
        tests[f"{name}_trap{k}"] = ("\n".join(lines) + "\n", shown(window(view, good[0], n)))


def emit_window_store(tests, t, n):
    xs, lo_, hi_ = window_backing(t, n)
    good, bad = window_offsets(hi_ - lo_, n)
    piece = [wrap(t, 0xA0 + 3 * i) for i in range(n)]
    name = f"g_window_store_{t}_{n}"

    def program(offsets):
        lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
        lines += [
            f"fn put(mut d: slice {t}, a: usize, w: [{t}; {n}]) -> unit {{",
            "  window_store(mut d, a, w) @POS;",
            "  ret ();",
            "}",
        ]
        lines += show_fn(t)
        lines += ["fn main() -> unit {", f"  let w: [{t}; {n}] = {array_lit(t, piece)};"]
        for j, a in enumerate(offsets):
            lines += [
                f"  var b{j}: [{t}; {len(xs)}] = {array_lit(t, xs)};",
                f"  call put(mut b{j}[{lo_}usize..{hi_}usize], {a}usize, w);",
                f"  let v{j}: slice {t} = b{j}[0usize..{len(xs)}usize];",
                f"  call show(v{j});",
            ]
        lines += ["  ret ();", "}"]
        return lines

    def after(a):
        out = list(xs)
        window(out[lo_:hi_], a, n)
        out[lo_ + a:lo_ + a + n] = piece
        return out

    tests[name] = ("\n".join(program(good)) + "\n", "".join(shown(after(a)) for a in good))
    for k, a in enumerate(bad):
        lines = program([good[0], a])
        lines.insert(1, "-- trap: bounds")
        tests[f"{name}_trap{k}"] = ("\n".join(lines) + "\n", shown(after(good[0])))


def emit_window_copy(tests, t, n):
    xs, lo_, hi_ = window_backing(t, n)
    src = [wrap(t, 0x51 + 7 * i) for i in range(n + 4)]
    good, bad = window_offsets(hi_ - lo_, n)
    sgood, sbad = window_offsets(len(src), n)
    name = f"g_window_copy_{t}_{n}"

    def program(cases):
        lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
        lines += [
            f"fn copy(mut d: slice {t}, a: usize, s: slice {t}, b: usize) -> unit {{",
            f"  window_copy(mut d, a, s, b, {n}usize) @POS;",
            "  ret ();",
            "}",
        ]
        lines += show_fn(t)
        lines += [
            "fn main() -> unit {",
            f"  let sa: [{t}; {len(src)}] = {array_lit(t, src)};",
            f"  let s: slice {t} = sa[0usize..{len(src)}usize];",
        ]
        for j, (a, b) in enumerate(cases):
            lines += [
                f"  var b{j}: [{t}; {len(xs)}] = {array_lit(t, xs)};",
                f"  call copy(mut b{j}[{lo_}usize..{hi_}usize], {a}usize, s, {b}usize);",
                f"  let v{j}: slice {t} = b{j}[0usize..{len(xs)}usize];",
                f"  call show(v{j});",
            ]
        lines += ["  ret ();", "}"]
        return lines

    def after(a, b):
        out = list(xs)
        piece = window(src, b, n)
        window(out[lo_:hi_], a, n)
        out[lo_ + a:lo_ + a + n] = piece
        return out

    cases = [(a, b) for a in good for b in sgood]
    tests[name] = ("\n".join(program(cases)) + "\n", "".join(shown(after(a, b)) for a, b in cases))
    # A trap of the destination, of the source, and of both.
    traps = [(bad[0], sgood[0]), (good[0], sbad[0]), (bad[2], sbad[3]), (good[-1], sbad[1])]
    for k, (a, b) in enumerate(traps):
        lines = program([cases[0], (a, b)])
        lines.insert(1, "-- trap: bounds")
        tests[f"{name}_trap{k}"] = ("\n".join(lines) + "\n", shown(after(*cases[0])))


LE_BYTES = [0x01, 0x80, 0xFF, 0x00, 0x7F, 0xFE, 0x10, 0xEF, 0x55, 0xAA, 0x02, 0xC3, 0x3C, 0x99]


def emit_le_load(tests, t):
    k = INTS[t][1] // 8
    view = LE_BYTES[1:-1]
    good = list(range(len(view) - k + 1))
    bad = [len(view) - k + 1, len(view), TOP, TOP - k + 1]
    name = f"g_le_load_{t}"

    def program(offsets):
        lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
        lines += [
            f"fn word(s: slice u8, a: usize) -> {t} {{",
            f"  let r: {t} = le_load(s, a) @POS;",
            "  ret r;",
            "}",
            "fn main() -> unit {",
            f"  let b: [u8; {len(LE_BYTES)}] = {array_lit('u8', LE_BYTES)};",
            f"  let s: slice u8 = b[1usize..{len(LE_BYTES) - 1}usize];",
        ]
        for j, a in enumerate(offsets):
            lines += [f"  let r{j}: {t} = call word(s, {a}usize);", f"  ext {printer(t)}(r{j});", "  ext print_nl();"]
        lines += ["  ret ();", "}"]
        return lines

    tests[name] = ("\n".join(program(good)) + "\n", "".join(f"{le_word(window(view, a, k))}\n" for a in good))
    for j, a in enumerate(bad):
        lines = program([good[0], a])
        lines.insert(1, "-- trap: bounds")
        tests[f"{name}_trap{j}"] = ("\n".join(lines) + "\n", f"{le_word(window(view, good[0], k))}\n")


def emit_le_bytes(tests, t):
    k = INTS[t][1] // 8
    vals = samples(t) + [le_word(LE_BYTES[i:i + k]) for i in range(len(LE_BYTES) - k + 1)]
    vals += [0xFF << (8 * i) for i in range(k)] + [1 << (8 * i) for i in range(k)]
    seen = []
    for v in vals:
        if v not in seen:
            seen.append(v)
    name = f"g_le_bytes_{t}"
    lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
    lines += [
        f"fn to(x: {t}) -> [u8; {k}] {{",
        f"  let r: [u8; {k}] = to_le_bytes(x) @POS;",
        "  ret r;",
        "}",
        f"fn from(b: [u8; {k}]) -> {t} {{",
        f"  let r: {t} = from_le_bytes(b) @POS;",
        "  ret r;",
        "}",
    ]
    lines += show_fn("u8")
    lines.append("fn main() -> unit {")
    exp = []
    for j, x in enumerate(seen):
        bs = [(x >> (8 * i)) & 0xFF for i in range(k)]
        lines += [
            f"  let b{j}: [u8; {k}] = call to({lit(t, x)});",
            f"  let s{j}: slice u8 = b{j}[0usize..{k}usize];",
            f"  call show(s{j});",
            f"  let c{j}: [u8; {k}] = {array_lit('u8', bs)};",
            f"  let y{j}: {t} = call from(c{j});",
            f"  ext {printer(t)}(y{j});",
            "  ext print_nl();",
        ]
        exp.append(shown(bs) + f"{le_word(bs)}\n")
    lines += ["  ret ();", "}"]
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


def emit_blocks_and_windows(tests):
    for t in UNSIGNED:
        emit_ctz(tests, t)
    for n in (16, 32, 64):
        emit_lookup(tests, n)
        emit_test_mask(tests, n)
    for t, sizes in (("u8", (1, 2, 3, 4, 8, 16, 64)), ("u16", (1, 3, 8)), ("u32", (1, 3, 8)), ("u64", (1, 3, 8)),
                     ("i16", (2,)), ("bool", ())):
        for n in sizes:
            emit_window_load(tests, t, n)
            emit_window_store(tests, t, n)
            emit_window_copy(tests, t, n)
    for t, n in (("u8", 16), ("u8", 32), ("u8", 64), ("u32", 4), ("u64", 2), ("i16", 8)):
        emit_window_load_simd(tests, t, n)
    for t in ("u16", "u32", "u64"):
        emit_le_load(tests, t)
        emit_le_bytes(tests, t)


def array_eq_cases(t, n):
    """Pairs of arrays of `n` elements of type `t`: equal ones, and ones that
    differ in one element at the ends and in the middle, by the lowest and by
    the highest bit of the element."""
    if t == "bool":
        base = [(i * 7 + 3) % 3 == 0 for i in range(n)]
        flips = [lambda v: not v]
    else:
        signed, bits = INTS[t]
        vals = samples(t)
        base = [vals[(i * 5 + 1) % len(vals)] for i in range(n)]
        flips = [lambda v: wrap(t, v ^ 1), lambda v: wrap(t, v ^ (1 << (bits - 1)))]
    pairs = [(base, list(base))]
    for i in sorted({0, n // 2, n - 1}) if n else []:
        for flip in flips:
            other = list(base)
            other[i] = flip(other[i])
            pairs.append((base, other))
    if n > 1:
        # equal as sets of bytes, different in order
        other = list(base)
        other[0], other[n - 1] = other[n - 1], other[0]
        pairs.append((base, other))
    return pairs


def emit_array_eq(tests, t, n):
    """`array_eq` and `array_ne` (LIN.md 8.4). Each pair is compared twice:
    as two array literals in one function, which a C compiler can evaluate
    (the emitted C compares blocks of a known size, and this morning's
    finding 047 was such an evaluation done wrongly), and through a function
    whose second operand was built from a value known only when the program
    runs."""
    name = f"g_array_eq_{t}_{n}"
    lit_ = (lambda v: show("bool", v)) if t == "bool" else (lambda v: lit(t, v))
    alit = lambda xs: "[" + ", ".join(lit_(x) for x in xs) + "]"
    lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
    lines += [
        f"fn cmp(a: [{t}; {n}], b: [{t}; {n}]) -> unit {{",
        f"  let e: bool = array_eq(a, b) @POS;",
        f"  let d: bool = array_ne(a, b) @POS;",
        "  ext print_bool(e); ext print_byte(32u8); ext print_bool(d); ext print_nl();",
        "  ret ();",
        "}",
        "fn main() -> unit {",
        "  let k: usize = ext arg_count();",
    ]
    if t == "bool":
        lines.append("  let z: bool = ne(k, 0usize);")
    else:
        lines.append(f"  let z: {t} = conv(k);")
    exp = []
    for j, (xs, ys) in enumerate(array_eq_cases(t, n)):
        same = xs == ys
        line = f"{show('bool', same)} {show('bool', not same)}\n"
        lines += [
            f"  let a{j}: [{t}; {n}] = {alit(xs)};",
            f"  let b{j}: [{t}; {n}] = {alit(ys)};",
            f"  let e{j}: bool = array_eq(a{j}, b{j});",
            f"  let d{j}: bool = array_ne(a{j}, b{j});",
            f"  ext print_bool(e{j}); ext print_byte(32u8); ext print_bool(d{j}); ext print_nl();",
        ]
        exp.append(line)
        # the same pair, the second array made of values the compiler cannot know
        lines.append(f"  var c{j}: [{t}; {n}] = {alit(ys)};")
        for i in range(n):
            lines += [
                f"  let y{j}_{i}: {t} = c{j}[{i}usize];",
                f"  let x{j}_{i}: {t} = xor(y{j}_{i}, z);",
                f"  c{j}[{i}usize] := x{j}_{i};",
            ]
        lines += [f"  let h{j}: [{t}; {n}] = c{j};", f"  call cmp(a{j}, h{j});"]
        exp.append(line)
    lines += ["  ret ();", "}"]
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


def emit_vec_truncate(tests):
    """`vec_truncate` (LIN.md 8.5): copy elements, elements that own heap
    values, a vec in a field and behind a `mut` parameter, and the trap."""
    for t in ("u8", "u64", "i32"):
        vals = samples(t)[:6]
        name = f"g_vec_truncate_{t}"

        def program(cuts, vals=vals, t=t, name=name):
            lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
            lines += show_fn(t)
            lines += [
                f"fn cut(mut v: vec {t}, n: usize) -> unit {{",
                "  vec_truncate(mut v, n) @POS;",
                "  let m: usize = len(v);",
                f"  let s: slice {t} = v[0usize..m];",
                "  ext print_usize(m); ext print_byte(58u8);",
                "  call show(s);",
                "  ret ();",
                "}",
                "fn main() -> unit {",
                f"  var v: vec {t} = vec_new();",
            ]
            for x in vals:
                lines.append(f"  vec_push(mut v, {lit(t, x)});")
            for n in cuts:
                lines.append(f"  call cut(mut v, {n}usize);")
            lines += [f"  vec_push(mut v, {lit(t, vals[0])});", "  call cut(mut v, 1usize);", "  drop v;", "  ret ();", "}"]
            return lines

        def expected(cuts, vals=vals):
            out, cur = [], list(vals)
            for n in cuts:
                if n > len(cur):
                    return "".join(out)
                cur = cur[:n]
                out.append(f"{len(cur)}:" + shown(cur))
            cur = (cur + [vals[0]])[:1]
            out.append(f"{len(cur)}:" + shown(cur))
            return "".join(out)

        good = [6, 4, 4, 1, 0, 0]
        tests[name] = ("\n".join(program(good)) + "\n", expected(good))
        for k, bad in enumerate(([6, 7], [3, 4], [0, 1], [5, 18446744073709551615])):
            lines = program(bad)
            lines.insert(1, "-- trap: bounds")
            tests[f"{name}_trap{k}"] = ("\n".join(lines) + "\n", expected(bad))

    # Elements that own heap values: what is cut off is freed, what stays is
    # whole; the vec is used and dropped afterwards.
    name = "g_vec_truncate_owned"
    lines = [HEADER.rstrip("\n"), f'file 0 "tests/lin/{name}.lin"']
    lines += [
        "struct Row { cells: vec u8, mark: box u64, n: u32 }",
        "data Item { none, one(box u8), many(vec u16) }",
        "struct Tab { rows: vec Row, n: u32 }",
        "fn row(k: u8) -> Row {",
        "  var c: vec u8 = vec_new();",
        "  loop l(i: u8 = 0u8) {",
        "    let stop: bool = eq(i, k);",
        "    case stop {",
        "      true => {",
        "        let big: u64 = conv(k);",
        "        let m: box u64 = box_new(big);",
        "        let n: u32 = conv(k);",
        "        let r: Row = Row { cells: c, mark: m, n: n };",
        "        ret r;",
        "      }",
        "      false => {",
        "        vec_push(mut c, i);",
        "        let i1: u8 = add(i, 1u8);",
        "        continue l(i1);",
        "      }",
        "    }",
        "  }",
        "}",
        "fn lens(rows: vec Row) -> unit {",
        "  let n: usize = len(rows);",
        "  loop l(i: usize = 0usize) {",
        "    let stop: bool = eq(i, n);",
        "    case stop {",
        "      true => { ext print_nl(); ret (); }",
        "      false => {",
        "        let c: vec u8 = rows[i].cells;",
        "        let k: usize = len(c);",
        "        ext print_usize(k); ext print_byte(32u8);",
        "        let i1: usize = add(i, 1usize);",
        "        continue l(i1);",
        "      }",
        "    }",
        "  }",
        "}",
        "fn main() -> unit {",
        "  var t: Tab = Tab { rows: vec_new(), n: 0u32 };",
    ]
    lines = [l for l in lines if "Tab { rows: vec_new()" not in l]
    lines += ["  let r0: vec Row = vec_new();", "  var t: Tab = Tab { rows: r0, n: 0u32 };"]
    for k in (3, 0, 5, 1, 2, 4):
        lines += [f"  let w{k}: Row = call row({k}u8);", f"  vec_push(mut t.rows, w{k});"]
    exp = ["3 0 5 1 2 4 \n"]
    lines += ["  let a0: vec Row = t.rows;", "  call lens(a0);"]
    for j, (n, shown_) in enumerate(((6, "3 0 5 1 2 4 "), (3, "3 0 5 "), (1, "3 "), (0, ""))):
        lines += [f"  vec_truncate(mut t.rows, {n}usize);", f"  let a{j + 1}: vec Row = t.rows;", f"  call lens(a{j + 1});"]
        exp.append(shown_ + "\n")
    lines += ["  let w9: Row = call row(2u8);", "  vec_push(mut t.rows, w9);", "  let a9: vec Row = t.rows;", "  call lens(a9);"]
    exp.append("2 \n")
    # a vec of data values and a vec of vecs
    lines += [
        "  var items: vec Item = vec_new();",
        "  let b1: box u8 = box_new(7u8);",
        "  let i1: Item = Item::one(b1);",
        "  vec_push(mut items, i1);",
        "  var q: vec u16 = vec_new();",
        "  vec_push(mut q, 500u16);",
        "  let i2: Item = Item::many(q);",
        "  vec_push(mut items, i2);",
        "  let i3: Item = Item::none();",
        "  vec_push(mut items, i3);",
        "  let b4: box u8 = box_new(9u8);",
        "  let i4: Item = Item::one(b4);",
        "  vec_push(mut items, i4);",
        "  vec_truncate(mut items, 1usize);",
        "  let n1: usize = len(items);",
        "  ext print_usize(n1); ext print_nl();",
        "  var vv: vec vec u8 = vec_new();",
        "  var inner: vec u8 = vec_new();",
        "  vec_push(mut inner, 1u8);",
        "  vec_push(mut vv, inner);",
        "  let inner2: vec u8 = vec_new();",
        "  vec_push(mut vv, inner2);",
        "  vec_truncate(mut vv, 0usize);",
        "  let n2: usize = len(vv);",
        "  ext print_usize(n2); ext print_nl();",
        "  drop vv;",
        "  drop items;",
        "  drop t;",
        "  ret ();",
        "}",
    ]
    exp += ["1\n", "0\n"]
    tests[name] = ("\n".join(lines) + "\n", "".join(exp))


def generate():
    tests = {}
    for t in INTS:
        for kind in CC_KINDS:
            emit_ccfold(tests, t, kind)
        for s in CC_SOURCES:
            if cc_widens(s, t):
                for op in EXACT:
                    emit_ccfold_trap(tests, t, op, s)
    for t in INTS:
        for op in BINARY:
            emit_binary(tests, op, t)
        for op in UNARY:
            emit_unary(tests, op, t)
        for op in EXACT:
            emit_ov(tests, op, t)
            emit_sat(tests, op, t)
    emit_count_types(tests)
    for s in INTS:
        for t in INTS:
            emit_conv(tests, s, t)
    for t in ("f32", "f64"):
        emit_float(tests, t)
    emit_float_conv(tests)
    emit_bool(tests)
    emit_blocks_and_windows(tests)
    for t in INTS:
        if not INTS[t][0]:
            emit_ccfold_ctz(tests, t)
    for t, sizes in (("u8", (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64)), ("i8", (1, 8, 9)),
                     ("u16", (1, 3, 4, 8)), ("i16", (2, 5)), ("u32", (1, 2, 3, 8)), ("i32", (1, 4, 7)),
                     ("u64", (1, 2, 3, 8)), ("i64", (1, 3)), ("usize", (2,)), ("isize", (2,)),
                     ("bool", (1, 2, 7, 8, 9, 64))):
        for n in sizes:
            emit_array_eq(tests, t, n)
    emit_vec_truncate(tests)
    # Thread `tests`, 2026-11-22 14:07 UTC: a test that reaches the tree
    # before a back end has its feature says so in a `-- known:` line, for
    # that back end only. Set KNOWN_A64 to None when the a64 back end
    # lowers the nine operations (the runner prints KNOWN RED IS GREEN).
    if KNOWN_A64:
        for name, (src, exp) in list(tests.items()):
            if NINE.search(src):
                head, rest = src.split("\n", 1)
                tests[name] = (head + "\n" + KNOWN_A64 + "\n" + rest, exp)
    for name, (src, exp) in list(tests.items()):
        if THREE.search(src):
            head, rest = src.split("\n", 1)
            tests[name] = (head + "\n" + KNOWN_A64_THREE + "\n" + rest, exp)
    return tests


def finish(name, src):
    """Make the `file` line name the test itself and give the operation
    its real line number."""
    lines = src.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("file 0 "):
            lines[i] = f'file 0 "tests/lin/{name}.lin"'
        if "@POS" in line:
            lines[i] = line.replace("@POS", f"@{i + 1}:3")
    return "\n".join(lines)


def main():
    check = "--check" in sys.argv
    tests = {name: (finish(name, src), exp) for name, (src, exp) in generate().items()}
    stale = []
    for name, (src, exp) in sorted(tests.items()):
        for ext, text in ((".lin", src), (".expected", exp)):
            path = os.path.join(HERE, name + ext)
            old = open(path, encoding="utf-8").read() if os.path.exists(path) else None
            if old != text:
                stale.append(name + ext)
                if not check:
                    with open(path, "w", encoding="utf-8") as f:
                        f.write(text)
    # Files of tests that are no longer generated.
    for f in sorted(os.listdir(HERE)):
        base, ext = os.path.splitext(f)
        if f.startswith("g_") and ext in (".lin", ".expected") and base not in tests:
            stale.append(f + " (not generated any more)")
            if not check:
                os.remove(os.path.join(HERE, f))
    if check and stale:
        print(f"{len(stale)} generated files differ from gen.py:", *stale[:20], sep="\n  ")
        sys.exit(1)
    print(f"{len(tests)} generated tests" + ("" if check else f", {len(stale)} files written or removed"))


if __name__ == "__main__":
    main()
