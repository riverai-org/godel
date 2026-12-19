#!/usr/bin/env python3
"""Deterministic seeded random Godel program generator for differential fuzzing.

Generates valid, terminating, non-trapping `.gl` programs that stress:
  - Mixed integer widths (i8/u8/i16/u16/i32/u32/i64/u64), casts (as, as%),
    wrapping arithmetic (+%, -%, *%), checked arithmetic, bitwise ops,
    arithmetic/logical shifts (constant & dynamic), signed/unsigned div/rem
  - IEEE-754 f32/f64 arithmetic, comparisons (including NaN / -0.0 / Inf),
    conditional selects (if/else expressions), sqrt, bitcasts
  - Multi-field structs, byte arrays inside structs, tuples, enums & match,
    Result + `?` propagation, Option, mut-borrow mutations
  - High register pressure (many live GP + FP variables across calls & diamonds)
  - Loops (for / while with break / continue) + Vec/Slice reductions & mutations
  - Owned Vec/Box linear drops on early return / break / `?`
  - Closures capturing mixed-width variables (immutable & mutable)

Usage:
  python3 tests/diff_fuzz/gen_fuzz.py <seed> > prog.gl
"""

from __future__ import annotations

import random
import sys

INT_TYPES = [
    ("i8", True, 8, -128, 127),
    ("u8", False, 8, 0, 255),
    ("i16", True, 16, -32768, 32767),
    ("u16", False, 16, 0, 65535),
    ("i32", True, 32, -2147483648, 2147483647),
    ("u32", False, 32, 0, 4294967295),
    ("i64", True, 64, -(1 << 63), (1 << 63) - 1),
    ("u64", False, 64, 0, (1 << 64) - 1),
]

INT_META = {t[0]: t for t in INT_TYPES}

F64_POOL = [
    "0.0",
    "f64.of_bits(0x8000000000000000)",  # -0.0
    "1.0",
    "-1.0",
    "0.5",
    "-0.25",
    "2.5",
    "-3.75",
    "16.0",
    "f64.of_bits(0x7FF8000000000000)",  # canonical qNaN
    "f64.of_bits(0x7FF0000000000000)",  # +Inf
    "f64.of_bits(0xFFF0000000000000)",  # -Inf
    "f64.of_bits(1)",  # min subnormal
]

F32_POOL = [
    "(0.0: f32)",
    "f32.of_bits(0x80000000)",  # -0.0
    "(1.0: f32)",
    "(-1.0: f32)",
    "(0.5: f32)",
    "(-2.25: f32)",
    "(4.0: f32)",
    "f32.of_bits(0x7FC00000)",  # canonical qNaN
    "f32.of_bits(0x7F800000)",  # +Inf
    "f32.of_bits(0xFF800000)",  # -Inf
]


def rand_int_lit(rng: random.Random, ty: str) -> str:
    _, signed, bits, lo, hi = INT_META[ty]
    choice = rng.randrange(6)
    if choice == 0:
        v = 0
    elif choice == 1:
        v = 1
    elif choice == 2:
        v = -1 if signed else hi
    elif choice == 3:
        # Near boundary (avoid exact MIN literal formatting issues for i64)
        if ty == "i64":
            v = rng.choice([-9223372036854775807, 9223372036854775807, -129, 128])
        elif ty == "i32":
            v = rng.choice([-2147483647, 2147483647, -129, 128])
        elif signed:
            v = rng.choice([lo + 1, hi, -17, 17])
        else:
            v = rng.choice([hi, hi - 1, 1 << (bits - 1), (1 << (bits - 1)) - 1])
    else:
        if signed:
            span = min(hi, 100000)
            v = rng.randint(-span, span)
        else:
            span = min(hi, 200000)
            v = rng.randint(0, span)
    return f"({v}: {ty})"


def to_u64_expr(var_expr: str, ty: str) -> str:
    if ty == "u64":
        return var_expr
    _, signed, _, _, _ = INT_META[ty]
    if signed:
        return f"({var_expr} as% u64)"
    return f"({var_expr} as u64)"


def emit_int_expr(rng: random.Random, vars_by_ty: dict[str, list[str]], ty: str, depth: int) -> str:
    _, signed, bits, _, _ = INT_META[ty]
    if depth <= 0 or (rng.random() < 0.25 and vars_by_ty.get(ty)):
        if vars_by_ty.get(ty) and rng.random() < 0.75:
            return rng.choice(vars_by_ty[ty])
        return rand_int_lit(rng, ty)

    kind = rng.randrange(12)
    if kind in (0, 1, 2):
        op = rng.choice(["+%", "-%", "*%", "&", "|", "^"])
        a = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        b = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        return f"({a} {op} {b})"
    if kind == 3:
        # Constant or dynamic shift in [0, bits - 1]
        a = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        op = rng.choice(["<<", ">>"])
        if rng.random() < 0.5:
            k = rng.choice([0, 1, bits // 2, bits - 1, rng.randrange(bits)])
            return f"({a} {op} ({k}: u64))"
        # Dynamic shift count from an existing u64/u32/u8 variable masked to < bits
        src_ty = rng.choice([t for t in vars_by_ty if vars_by_ty[t]])
        sv = rng.choice(vars_by_ty[src_ty])
        return f"({a} {op} ({to_u64_expr(sv, src_ty)} & ({bits - 1}: u64)))"
    if kind == 4:
        # Safe signed or unsigned div / rem / div_floor / mod_floor: avoid 0 and avoid MIN / -1
        a = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        if signed:
            d = rng.choice([-13, -7, -5, -3, -2, 2, 3, 5, 7, 13])
            mode = rng.randrange(4)
            if mode == 0:
                return f"({a} / ({d}: {ty}))"
            if mode == 1:
                return f"({a} % ({d}: {ty}))"
            if mode == 2:
                return f"({a}.div_floor(({d}: {ty})))"
            return f"({a}.mod_floor(({d}: {ty})))"
        op = rng.choice(["/", "%"])
        d = rng.choice([1, 2, 3, 5, 7, 11, 13, 19])
        return f"({a} {op} ({d}: {ty}))"
    if kind == 5:
        # Cast chain from another width
        src_ty = rng.choice([t for t in vars_by_ty if vars_by_ty[t]])
        sv = emit_int_expr(rng, vars_by_ty, src_ty, depth - 1)
        _, s_signed, s_bits, _, _ = INT_META[src_ty]
        # Use `as` only when strictly widening without sign loss, else `as%`
        can_widen = (bits > s_bits and (signed or not s_signed)) or (src_ty == ty)
        cast_op = "as" if (can_widen and rng.random() < 0.6) else "as%"
        return f"({sv} {cast_op} {ty})"
    if kind == 6:
        # Conditional expression (triggers MiCsel!)
        cmp_ty = rng.choice([t for t in vars_by_ty if vars_by_ty[t]])
        c1 = emit_int_expr(rng, vars_by_ty, cmp_ty, depth - 1)
        c2 = emit_int_expr(rng, vars_by_ty, cmp_ty, depth - 1)
        cop = rng.choice(["==", "!=", "<", "<=", ">", ">="])
        t_br = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        f_br = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        return f"(if ({c1} {cop} {c2}) {{ {t_br} }} else {{ {f_br} }})"
    if kind == 7:
        # Checked add/sub/mul on small bounded values (exercises checked vs --unchecked)
        a_lit = rng.randint(-15, 15) if signed else rng.randint(0, 15)
        b_lit = rng.randint(-15, 15) if signed else rng.randint(0, 15)
        if not signed and b_lit > a_lit:
            a_lit, b_lit = b_lit, a_lit
        op = rng.choice(["+", "-", "*"])
        if not signed and op == "-" and b_lit > a_lit:
            op = "+"
        if ty == "i8" and op == "*":
            a_lit = max(-10, min(10, a_lit))
            b_lit = max(-10, min(10, b_lit))
        if ty == "u8" and op == "*":
            a_lit = min(15, a_lit)
            b_lit = min(15, b_lit)
        return f"(({a_lit}: {ty}) {op} ({b_lit}: {ty}))"
    if kind == 8:
        # Saturating arithmetic (sat_add / sat_sub / sat_mul)
        a = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        b = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        mop = rng.choice(["sat_add", "sat_sub", "sat_mul"])
        return f"({a}.{mop}({b}))"
    if kind == 9:
        # Overflowing arithmetic (+?, -?, *?) matched into a scalar
        a = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        b = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        op = rng.choice(["+?", "-?", "*?"])
        fb = rand_int_lit(rng, ty)
        return f"(match ({a} {op} {b}) {{ Some(ov_v) => ov_v\n    None => {fb} }})"
    if kind == 10 and not signed:
        # Bitwise rotate (rol / ror) with constant or dynamic count
        a = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
        mop = rng.choice(["rol", "ror"])
        if rng.random() < 0.5:
            k = rng.choice([0, 1, bits // 2, bits - 1, rng.randrange(bits)])
            return f"({a}.{mop}(({k}: u64)))"
        src_ty = rng.choice([t for t in vars_by_ty if vars_by_ty[t]])
        sv = rng.choice(vars_by_ty[src_ty])
        return f"({a}.{mop}(({to_u64_expr(sv, src_ty)} & ({bits - 1}: u64))))"
    # Unary wrapping negation via 0 -% x
    a = emit_int_expr(rng, vars_by_ty, ty, depth - 1)
    return f"((0: {ty}) -% {a})"


def generate_program(seed: int) -> str:
    rng = random.Random(seed * 2654435761 + 0x9E3779B9)
    lines: list[str] = []
    lines.append(f"module fuzz_seed_{seed:04d}")
    lines.append("import std.io")
    lines.append("import std.vec")
    lines.append("import std.slice")
    lines.append("import std.bits")
    lines.append("")

    # 1. Generate a randomized multi-field struct (4..9 fields) + byte array
    n_fields = rng.randint(4, 9)
    field_types: list[tuple[str, str]] = []
    for fi in range(n_fields):
        ft = rng.choice(["u64", "i64", "u32", "i32", "u16", "i16", "u8", "i8", "f64", "f32", "bool"])
        field_types.append((f"f{fi}", ft))
    arr_len = rng.choice([3, 5, 7, 13, 17])

    lines.append("struct FuzRec: Data {")
    for fn, ft in field_types:
        lines.append(f"  {fn}: {ft}")
    lines.append(f"  pad: [u8; {arr_len}]")
    lines.append("}")
    lines.append("")

    lines.append("enum FuzEnum: Data {")
    lines.append("  FNone")
    lines.append("  FScalar(v: i64, tag: u8)")
    lines.append("  FRec(r: FuzRec)")
    lines.append("}")
    lines.append("")

    # Helper: hash FuzRec
    lines.append("fn hash_rec(r: FuzRec) -> u64 {")
    lines.append("  var h: u64 = 0xCBF29CE484222325")
    for fn, ft in field_types:
        if ft == "f64":
            expr = f"r.{fn}.bits"
        elif ft == "f32":
            expr = f"(r.{fn}.bits as u64)"
        elif ft == "bool":
            expr = f"(if r.{fn} {{ (1: u64) }} else {{ (0: u64) }})"
        else:
            expr = to_u64_expr(f"r.{fn}", ft)
        lines.append(f"  h = (h ^ {expr}) *% 0x100000001B3")
    lines.append(f"  for i in 0..{arr_len} {{")
    lines.append("    h = (h ^ (r.pad[i] as u64)) *% 0x100000001B3")
    lines.append("  }")
    lines.append("  h")
    lines.append("}")
    lines.append("")

    # Helper: pass by value and return FuzRec + mut helper
    lines.append("fn step_rec(r: FuzRec, k: u64) -> FuzRec {")
    lines.append("  var out = r")
    for fn, ft in field_types:
        if ft == "f64":
            lines.append(f"  out.{fn} = out.{fn} + 0.5")
        elif ft == "f32":
            lines.append(f"  out.{fn} = out.{fn} - (0.25: f32)")
        elif ft == "bool":
            lines.append(f"  out.{fn} = not out.{fn}")
        else:
            lines.append(f"  out.{fn} = out.{fn} +% (k as% {ft})")
    lines.append(f"  for i in 0..{arr_len} {{")
    lines.append(f"    out.pad[i] = out.pad[(i + 1) % {arr_len}] ^ ((k +% (i as u64)) as% u8)")
    lines.append("  }")
    lines.append("  out")
    lines.append("}")
    lines.append("")

    lines.append("fn mut_rec(mut r: FuzRec, delta: i64) {")
    for fn, ft in field_types[:3]:
        if ft == "f64":
            lines.append(f"  r.{fn} = r.{fn} * 1.25")
        elif ft == "f32":
            lines.append(f"  r.{fn} = r.{fn} * (1.5: f32)")
        elif ft == "bool":
            lines.append(f"  r.{fn} = not r.{fn}")
        else:
            lines.append(f"  r.{fn} = r.{fn} ^ (delta as% {ft})")
    lines.append("  r.pad[0] = r.pad[0] +% (delta as% u8)")
    lines.append("}")
    lines.append("")

    # 2. High-register-pressure integer + float function with calls & diamond merges
    n_args = rng.randint(5, 10)
    arg_tys = [rng.choice(["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"]) for _ in range(n_args)]
    arg_sig = ", ".join(f"a{i}: {t}" for i, t in enumerate(arg_tys))
    lines.append(f"fn mix_leaf({arg_sig}) -> u64 {{")
    vars_by_ty: dict[str, list[str]] = {t[0]: [] for t in INT_TYPES}
    for i, t in enumerate(arg_tys):
        vars_by_ty[t].append(f"a{i}")

    n_locals = rng.randint(10, 18)
    for li in range(n_locals):
        lt = rng.choice(["i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"])
        expr = emit_int_expr(rng, vars_by_ty, lt, rng.randint(1, 3))
        lines.append(f"  var v{li}: {lt} = {expr}")
        vars_by_ty[lt].append(f"v{li}")

    # Add a branch diamond mutating half the locals
    cond_ty = rng.choice([t for t in vars_by_ty if vars_by_ty[t]])
    c_lhs = rng.choice(vars_by_ty[cond_ty])
    c_rhs = rand_int_lit(rng, cond_ty)
    cop = rng.choice(["<", "<=", ">", ">=", "==", "!="])
    lines.append(f"  if {c_lhs} {cop} {c_rhs} {{")
    for li in range(0, n_locals, 2):
        # find type of v{li}
        lt = next(t for t, vs in vars_by_ty.items() if f"v{li}" in vs)
        e = emit_int_expr(rng, vars_by_ty, lt, 1)
        lines.append(f"    v{li} = v{li} +% {e}")
    lines.append("  } else {")
    for li in range(1, n_locals, 2):
        lt = next(t for t, vs in vars_by_ty.items() if f"v{li}" in vs)
        e = emit_int_expr(rng, vars_by_ty, lt, 1)
        lines.append(f"    v{li} = v{li} ^ {e}")
    lines.append("  }")

    lines.append("  var acc: u64 = 0x123456789ABCDEF")
    for li in range(n_locals):
        lt = next(t for t, vs in vars_by_ty.items() if f"v{li}" in vs)
        lines.append(f"  acc = (acc *% 131) ^ {to_u64_expr(f'v{li}', lt)}")
    lines.append("  acc")
    lines.append("}")
    lines.append("")

    # 3. High-pressure caller keeping 20..28 GP + FP locals live across calls & loop
    n_live_gp = rng.randint(14, 22)
    n_live_fp = rng.randint(6, 12)
    lines.append("fn spill_kernel(seed: u64) -> (u64, u64, u32) {")
    for i in range(n_live_gp):
        c = rng.randint(1, 9999)
        lines.append(f"  var g{i}: u64 = (seed *% {2 * i + 3}) +% {c}")
    for i in range(n_live_fp):
        fval = rng.choice(["0.5", "-1.25", "2.0", "3.5", "-0.75", "1.5", "-4.0", "0.25"])
        lines.append(f"  var d{i}: f64 = {fval}")
    lines.append("  var f32_acc: f32 = 1.25")
    iters = rng.randint(3, 6)
    lines.append(f"  for it in 0..{iters} {{")
    call_args = []
    for i, t in enumerate(arg_tys):
        gi = i % n_live_gp
        call_args.append(f"(g{gi} as% {t})")
    lines.append(f"    let r = mix_leaf({', '.join(call_args)})")
    lines.append("    if ((it as u64) & 1) == 0 {")
    for i in range(0, n_live_gp, 3):
        lines.append(f"      g{i} = g{i} +% (r ^ g{(i + 1) % n_live_gp})")
    for i in range(0, n_live_fp, 2):
        lines.append(f"      d{i} = d{i} + d{(i + 1) % n_live_fp} * 0.25")
    lines.append("      f32_acc = f32_acc + (0.5: f32)")
    lines.append("    } else {")
    for i in range(1, n_live_gp, 3):
        lines.append(f"      g{i} = g{i} ^ (r -% g{(i + 2) % n_live_gp})")
    for i in range(1, n_live_fp, 2):
        lines.append(f"      d{i} = d{i} - d{(i + 1) % n_live_fp} * 0.125")
    lines.append("      f32_acc = f32_acc - (0.125: f32)")
    lines.append("    }")
    lines.append("  }")
    lines.append("  var gh: u64 = 0")
    for i in range(n_live_gp):
        lines.append(f"  gh = (gh *% 31) ^ g{i}")
    lines.append("  var ds: f64 = 0.0")
    for i in range(n_live_fp):
        lines.append(f"  ds = ds + d{i}")
    lines.append("  (gh, ds.bits, f32_acc.bits)")
    lines.append("}")
    lines.append("")

    # 4. Float IEEE-754 edge comparisons + spilled float csel + arithmetic
    lines.append("fn fp_clobber(x: u64) -> u64 = (x *% 31) ^ (x >> 7)")
    lines.append("")
    lines.append("fn float_fuzz(tag: u64) -> u64 {")
    n_f64 = 6
    n_f32 = 4
    for i in range(n_f64):
        lines.append(f"  let x{i}: f64 = {rng.choice(F64_POOL)}")
    for i in range(n_f32):
        lines.append(f"  let y{i}: f32 = {rng.choice(F32_POOL)}")
    # Force all floats across a call so they spill on x86_64!
    lines.append("  var h: u64 = fp_clobber(tag) ^ 0x55AA55AA")
    for k in range(8):
        a = f"x{rng.randrange(n_f64)}"
        b = f"x{rng.randrange(n_f64)}"
        cop = rng.choice(["==", "!=", "<", "<=", ">", ">="])
        bit = 1 << (k % 30)
        lines.append(f"  h = h ^ (if ({a} {cop} {b}) {{ ({bit}: u64) }} else {{ (0: u64) }})")
    # Float-valued conditional select across spilled floats (tests MiCsel FP path!)
    for k in range(4):
        a = f"x{rng.randrange(n_f64)}"
        b = f"x{rng.randrange(n_f64)}"
        t_v = f"x{rng.randrange(n_f64)}"
        f_v = f"x{rng.randrange(n_f64)}"
        cop = rng.choice(["==", "!=", "<", "<=", ">", ">="])
        lines.append(f"  let fcs{k}: f64 = if ({a} {cop} {b}) {{ {t_v} }} else {{ {f_v} }}")
        lines.append(f"  h = (h *% 131) ^ fcs{k}.bits")
    for k in range(6):
        a = f"y{rng.randrange(n_f32)}"
        b = f"y{rng.randrange(n_f32)}"
        cop = rng.choice(["==", "!=", "<", "<=", ">", ">="])
        bit = 1 << ((k + 12) % 30)
        lines.append(f"  h = h ^ (if ({a} {cop} {b}) {{ ({bit}: u64) }} else {{ (0: u64) }})")
    # Arithmetic including potential NaN/Inf/sqrt
    for k in range(4):
        a = f"x{rng.randrange(n_f64)}"
        b = f"x{rng.randrange(n_f64)}"
        fop = rng.choice(["+", "-", "*", "/"])
        lines.append(f"  let fr{k}: f64 = {a} {fop} {b}")
        lines.append(f"  h = (h *% 131) ^ fr{k}.bits")
    for k in range(2):
        a = f"y{rng.randrange(n_f32)}"
        b = f"y{rng.randrange(n_f32)}"
        fop = rng.choice(["+", "-", "*", "/"])
        lines.append(f"  let fs{k}: f32 = {a} {fop} {b}")
        lines.append(f"  h = (h *% 131) ^ (fs{k}.bits as u64)")
    lines.append(f"  let pnan_d: f64 = f64.of_bits(0xFFF8000000001234) + x{rng.randrange(n_f64)}")
    lines.append(f"  let pnan_f: f32 = f32.of_bits(0xFFC00123) + y{rng.randrange(n_f32)}")
    lines.append(f"  h = h ^ x{rng.randrange(n_f64)}.sqrt.bits ^ (y{rng.randrange(n_f32)}.sqrt.bits as u64) ^ pnan_d.bits ^ (pnan_f.bits as u64)")
    lines.append("  h")
    lines.append("}")
    lines.append("")

    # 5. Auto-vec style slice loop + Vec / Box early exit & `?` drop semantics
    vec_len = rng.choice([0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 23, 31, 32, 33])
    lines.append("fn vec_add(mut out: Slice<u64>, a: Slice<u64>, b: Slice<u64>) {")
    lines.append("  let n = out.len")
    lines.append("  for i in 0..n {")
    lines.append("    out[i] = a[i] +% b[i]")
    lines.append("  }")
    lines.append("}")
    lines.append("")

    lines.append("fn check_lim(x: u64, lim: u64) -> Result<u64, u32> {")
    lines.append("  if x > lim { Err((x - lim) as% u32) } else { Ok(x *% 3 +% 1) }")
    lines.append("}")
    lines.append("")

    lines.append("fn ctrl_drop_fuzz(n: usize, lim: u64) -> Result<u64, u32> ! Alloc {")
    lines.append("  var v_a: Vec<u64> = Vec.with_capacity(n)")
    lines.append("  var v_b: Vec<u64> = Vec.with_capacity(n)")
    lines.append("  var v_o: Vec<u64> = Vec.with_capacity(n)")
    lines.append("  var acc: u64 = 0")
    lines.append("  for i in 0..n {")
    lines.append(f"    let iu = (i as u64) *% {rng.randint(3, 97)} +% {rng.randint(1, 50)}")
    lines.append("    v_a.push(iu)")
    lines.append("    v_b.push(iu ^ 0x5A5A)")
    lines.append("    v_o.push(0)")
    lines.append("  }")
    lines.append("  vec_add(&v_o[..], v_a[..], v_b[..])")
    lines.append("  var idx: usize = 0")
    lines.append("  while idx < v_o.len")
    lines.append("      decreases v_o.len - idx {")
    lines.append("    var tmp_v: Vec<u64> = Vec.new()")
    lines.append("    tmp_v.push(v_o[idx])")
    lines.append("    let b_node: Box<u64> = Box.new(v_o[idx] +% 1)")
    lines.append("    if (idx % 5) == 2 {")
    lines.append("      idx = idx + 1")
    lines.append("      acc = acc +% (*b_node)")
    lines.append("      continue")
    lines.append("    }")
    lines.append("    let step = check_lim(tmp_v[0] & 0xFF, lim)?")
    lines.append("    acc = acc +% step +% (*b_node)")
    lines.append("    if (idx % 11) == 9 {")
    lines.append("      break")
    lines.append("    }")
    lines.append("    idx = idx + 1")
    lines.append("  }")
    lines.append("  Ok(acc +% (v_o.len as u64))")
    lines.append("}")
    lines.append("")

    # 6. Closure with mixed-width captures + mutable capture
    lines.append("fn fold_clo(n: usize, init: u64, f: usize -> u64 -> u64) -> u64 {")
    lines.append("  var acc = init")
    lines.append("  for i in 0..n { acc = f(i, acc) }")
    lines.append("  acc")
    lines.append("}")
    lines.append("")

    # 7. main() combining everything and printing deterministic digest
    lines.append("fn main() ! {IO, Alloc} {")
    seed_u64 = rng.randrange(1 << 63)
    lines.append(f"  let sp = spill_kernel({seed_u64})")
    lines.append("  print_str(\"sp=\")")
    lines.append("  print_u64(sp.0)")
    lines.append("  print_byte(b',')")
    lines.append("  print_u64(sp.1)")
    lines.append("  print_byte(b',')")
    lines.append("  print_u32(sp.2)")
    lines.append("  print_nl()")

    lines.append("  print_str(\"flt=\")")
    lines.append("  print_u64(float_fuzz(sp.0))")
    lines.append("  print_nl()")

    # Construct initial FuzRec
    rec_inits = []
    for fn, ft in field_types:
        if ft == "f64":
            rec_inits.append(f"{fn}: {rng.choice(['1.5', '-2.25', '0.5', '3.0'])}")
        elif ft == "f32":
            rec_inits.append(f"{fn}: {rng.choice(['(1.25: f32)', '(-0.5: f32)', '(2.5: f32)'])}")
        elif ft == "bool":
            rec_inits.append(f"{fn}: {rng.choice(['true', 'false'])}")
        else:
            rec_inits.append(f"{fn}: {rand_int_lit(rng, ft)}")
    pad_vals = ", ".join(str(rng.randrange(256)) for _ in range(arr_len))
    rec_inits.append(f"pad: [{pad_vals}]")
    lines.append(f"  var rec: FuzRec = {{ {', '.join(rec_inits)} }}")
    lines.append("  rec = step_rec(rec, sp.0)")
    lines.append("  mut_rec(&rec, sp.0 as% i64)")
    lines.append("  let e0: FuzEnum = FRec(rec)")
    lines.append("  let e1: FuzEnum = FScalar(sp.0 as% i64, sp.2 as% u8)")
    lines.append("  let eh: u64 = match e0 {")
    lines.append("    FNone => 1")
    lines.append("    FScalar(v, tg) => (v as% u64) ^ (tg as u64)")
    lines.append("    FRec(rr) => hash_rec(rr)")
    lines.append("  }")
    lines.append("  let eh2: u64 = match e1 {")
    lines.append("    FNone => 2")
    lines.append("    FScalar(v, tg) => (v as% u64) +% (tg as u64)")
    lines.append("    FRec(rr) => hash_rec(rr)")
    lines.append("  }")
    lines.append("  print_str(\"rec=\")")
    lines.append("  print_u64(eh ^ eh2)")
    lines.append("  print_nl()")

    lim1 = rng.choice([255, 180, 90, 40])
    lim2 = rng.choice([10, 50, 120])
    lines.append("  print_str(\"drop=\")")
    lines.append(f"  match ctrl_drop_fuzz({vec_len}, {lim1}) {{")
    lines.append("    Ok(v) => { print_str(\"O:\"); print_u64(v) }")
    lines.append("    Err(e) => { print_str(\"E:\"); print_u32(e) }")
    lines.append("  }")
    lines.append("  print_byte(b',')")
    lines.append(f"  match ctrl_drop_fuzz({vec_len}, {lim2}) {{")
    lines.append("    Ok(v) => { print_str(\"O:\"); print_u64(v) }")
    lines.append("    Err(e) => { print_str(\"E:\"); print_u32(e) }")
    lines.append("  }")
    lines.append("  print_nl()")

    # Closure test
    lines.append(f"  let c_u8: u8 = {rng.randrange(256)}")
    lines.append(f"  let c_i16: i16 = {rng.randint(-1000, 1000)}")
    lines.append(f"  let c_i64: i64 = {rng.randint(-1000000, 1000000)}")
    lines.append(f"  let c_f64: f64 = {rng.choice(['1.5', '-2.5', '0.25'])}")
    lines.append("  let c_sl: Slice<u8> = rec.pad[..]")
    lines.append("  var c_mut: u64 = 17")
    lines.append(f"  let cr = fold_clo({arr_len}, sp.0, (idx, acc) => {{")
    lines.append("    let b = c_sl[idx]")
    lines.append("    c_mut = c_mut +% (b as u64) +% (c_u8 as u64)")
    lines.append("    (acc *% 33) ^ ((c_i16 as i64) as% u64) ^ (c_i64 as% u64) ^ c_f64.bits ^ (b as u64)")
    lines.append("  })")
    lines.append("  print_str(\"clo=\")")
    lines.append("  print_u64(cr ^ c_mut)")
    lines.append("  print_nl()")
    lines.append("}")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    sys.stdout.write(generate_program(seed))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
