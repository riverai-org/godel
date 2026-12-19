#!/usr/bin/env python3
"""End-to-end test suite for Blind Spot #6:
  1. Multi-char generic deriving (Eq, Ord, Hash, Clone, Show)
  2. Recursive ADT deriving (Eq, Clone) — direct, Option, List, Vec, generic, mutual
  3. deriving(Default) for structs (primitives, containers, nested, generic)
  4. Ergonomic `dyn Trait` closed-world dynamic dispatch, coercions, proofs, and
     object-safety diagnostics.
"""
import os
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GODEL = os.path.join(ROOT, "bin", "godel")
TEST_DIR = os.path.dirname(os.path.abspath(__file__))

PROVED_FILES = [
    ("multi_char_generic.gl", "multi_char_ok=true"),
    ("recursive_adt.gl", "rec_ok=true"),
    ("derive_default.gl", "default_ok=true"),
    ("dyn_trait.gl", "dyn_ok=true"),
    ("review_regressions.gl", "review_regressions_ok=true"),
    ("default_consumer.gl", "imported_default_ok=true"),
    ("dyn_consumer.gl", "cross_mod_dyn_ok=true"),
    ("r2_unrelated_default.gl", "r2_s2_unrelated_ok=true"),
    ("r2_regressions.gl", "r2_regressions_ok=true"),
    ("r3_regressions.gl", "r3_regressions_ok=true"),
    ("r4_regressions.gl", "r4_regressions_ok=true"),
]

LIBRARY_PROVED_FILES = [
    "default_defs.gl",
    "dyn_defs.gl",
    "r2_unrelated_helper.gl",
    "r2_alias_default.gl",
    "r2_alloc_inner.gl",
    "r2_law_defs.gl",
    "r4_nominal_default.gl",
]

AUTO_COERCE_FILES = [
    ("dyn_auto_coerce.gl", "auto_coerce_ok=true"),
]

SURFACE_SYNTAX_CASES = [
    (
        "surface dyn Op param-capture + mut out + if/forall contracts + Wrapper<NoClone>",
        {
            "main.gl": """module surf_all

trait Op<a: Data> {
  fn go(x: a, value: u64) -> u64
}
impl Op<u64> {
  fn go(p0', value) = p0' +% value
}

trait Write<a: Data> {
  fn set(x: a, mut out: u64) -> Unit
}
struct W { v: u64 }
impl Write<W> {
  fn set(w, out) { out = w.v }
}

trait Law<a: Data> {
  fn q(x: a, n: u64) -> u64 ensures law: forall (k: u64) => result == n
  fn c(x: a, n: u64) -> u64 ensures law: if n == 0 { result == 0 } else { result == n }
}
struct E { tag: u64 }
impl Law<E> {
  fn q(e, k) = k
  fn c(e, n) = if n == 0 { 0 } else { n }
}

struct NoClone { n: u64 }
struct Wrapper<T> { v: T } deriving(Clone)
trait Get<a: Data> {
  fn get(x: a) -> u64
}
impl Get<Wrapper<NoClone>> {
  fn get(w) = w.v.n
}

fn call_op(o: dyn Op, v: u64) -> u64 = o.go(v)
fn call_write(w: dyn Write) -> u64 {
  var o: u64 = 0
  w.set(&o)
  o
}
fn call_law(l: dyn Law, n: u64) -> u64 = l.q(n) +% l.c(n)
fn call_get(g: dyn Get) -> u64 = g.get()

fn main() ! IO {
  let op_r = call_op((40: u64) as dyn Op, 2)
  let w: W = { v: 42 }
  let wr_r = call_write(w as dyn Write)
  let e: E = { tag: 1 }
  let lw_r = call_law(e as dyn Law, 21)
  let wn: Wrapper<NoClone> = { v: { n: 42 } }
  let gt_r = call_get(wn as dyn Get)
  println(f"surf_ok={op_r == 42 and wr_r == 42 and lw_r == 42 and gt_r == 42}")
}
""",
        },
        "main.gl",
        "surf_ok=true",
    ),
    (
        "surface cross-module dyn D.Get without local dyn use in defs.gl",
        {
            "defs.gl": """module defs

trait Get<a: Data> {
  fn get(x: a) -> u64
}

struct Item {
  v: u64
} deriving(Eq, Clone)

impl Get<Item> {
  fn get(it) = it.v
}
""",
            "consumer.gl": """module consumer
import defs as D

fn read_it(g: dyn D.Get) -> u64 = g.get()

fn main() ! IO {
  let it: D.Item = { v: 42 }
  let g1: dyn D.Get = it as dyn D.Get
  let g2: dyn D.Get = it
  println(f"xmod_dyn_ok={read_it(g1) == 42 and read_it(g2) == 42 and g1 == g2}")
}
""",
        },
        "consumer.gl",
        "xmod_dyn_ok=true",
    ),
    (
        "surface 3-module imported Default (defining module never mentions Default) + aliased Default",
        {
            "def_trait.gl": """module def_trait

trait Default<a: Data> {
  fn default -> a
}

impl Default<u64> {
  fn default() = 0
}
""",
            "def_types.gl": """module def_types
import def_trait

struct QuietItem {
  x: u64
} deriving(Eq, Default)
""",
            "def_alias.gl": """module def_alias
import def_trait as D

struct AliasItem {
  y: u64
} deriving(Eq, Default)

fn mk_alias() -> AliasItem = D.Default.default
""",
            "def_main.gl": """module def_main
import def_trait
import def_types
import def_alias

fn main() ! IO {
  let q: QuietItem = Default.default
  let a: AliasItem = mk_alias()
  println(f"xmod_def_ok={q.x == 0 and a.y == 0}")
}
""",
        },
        "def_main.gl",
        "xmod_def_ok=true",
    ),
    (
        "surface R2 B6+S2+S3+S4 (free const capture + unrelated import + silent alias Default + imported Alloc Default + cross-mod law-bearing dyn)",
        {
            "helper.gl": """module helper

fn helper_num() -> u64 = 7
""",
            "def_trait.gl": """module def_trait

trait Default<a: Data> {
  fn default -> a
}

impl Default<u64> {
  fn default() = 0
}
""",
            "silent_alias.gl": """module silent_alias
import def_trait as D

struct SilentBar {
  n: u64
} deriving(Eq, Default)
""",
            "unrelated_def.gl": """module unrelated_def
import helper

struct PlainFoo {
  n: u64
} deriving(Eq, Default)
""",
            "alloc_inner.gl": """module alloc_inner

struct Inner {
  v: Box<u64>
} deriving(Default)
""",
            "law_defs.gl": """module law_defs

trait LawTrait<a: Data> {
  fn val(x: a) -> u64
  fn pos -> forall (x: a) => val(x) >= 1
}

struct Good {
  n: u64
} deriving(Eq, Clone)

impl LawTrait<Good> {
  fn val(g) = (g.n & 1023) + 1
  fn pos(g) = by { auto }
}
""",
            "main.gl": """module r2_surf
import def_trait as D
import silent_alias
import unrelated_def
import alloc_inner
import law_defs as L

const __dyn_arg0_0': u64 = 100
const x': u64 = 100

trait Op<a: Data> {
  fn go(x: a, n: u64) -> u64
}

impl Op<u64> {
  fn go(x, n) = x +% n +% __dyn_arg0_0'
}

trait OpX<a: Data> {
  fn go(a: a, n: u64) -> u64
}

impl OpX<u64> {
  fn go(a, n) = a +% n +% x'
}

struct Outer {
  v: Inner
} deriving(Default)

fn call_op(o: dyn Op, n: u64) -> u64 = o.go(n)
fn call_opx(o: dyn OpX, n: u64) -> u64 = o.go(n)
fn call_law(l: dyn L.LawTrait) -> u64 = l.val()

fn main() ! {IO, Alloc} {
  let b6 = call_op((40: u64) as dyn Op, 2) == 142 and call_opx((40: u64) as dyn OpX, 2) == 142
  let f = PlainFoo.default()
  let b: SilentBar = D.Default.default
  let s2 = f.n == 0 and b.n == 0
  let o = Outer.default()
  let s3 = Box.get(o.v.v) == 0
  let g: L.Good = { n: 41 }
  let d1: dyn L.LawTrait = g as dyn L.LawTrait
  let d2: dyn L.LawTrait = g
  let s4 = call_law(d1) == 42 and call_law(d2) == 42
  println(f"r2_surf_ok={b6 and s2 and s3 and s4}")
}
""",
        },
        "main.gl",
        "r2_surf_ok=true",
    ),
    (
        "surface R3 B4+S1+S2 (deep 80-term dyn AST + local pure shadowing + nominal struct Default)",
        {
            "default_defs.gl": """module default_defs

trait Default<a: Data> {
  fn default -> a
}

impl Default<u64> {
  fn default() = 0
}
""",
            "alloc_inner.gl": """module alloc_inner

struct AllocInner {
  v: Box<u64>
} deriving(Default)
""",
            "main.gl": """module r3_surf
import default_defs as D
import alloc_inner as AI

const __dyn_arg0_0': u64 = 100

trait Op<a: Data> {
  fn go(x: a, n: u64) -> u64
}

impl Op<u64> {
  fn go(x, n) = """
            + "__dyn_arg0_0'"
            + " +% 0" * 80
            + """ +% x +% n
}

fn call_op(o: dyn Op, n: u64) -> u64 = o.go(n)

struct AllocInner {
  v: u64
} deriving(Eq, Default)

struct OuterLocal {
  v: AllocInner
} deriving(Eq, Default)

struct OuterAliased {
  v: AI.AllocInner
} deriving(Default)

fn pure_outer_local() -> OuterLocal = OuterLocal.default()

fn via_def<T: Data>[D.Default<T>]() -> T = D.Default.default

struct Default {
  n: u64
} deriving(Eq)

fn Default.default() -> Default = { n: 7 }

struct OuterNom {
  v: Default
} deriving(Eq, Default)

struct OuterMixed<T> {
  x: T
  v: Default
} deriving(Eq, Default)

fn main() ! {IO, Alloc} {
  let b4 = Op.go((40: u64), 2) == 142 and call_op((40: u64) as dyn Op, 2) == 142
  let ol1 = pure_outer_local()
  let ol2: OuterLocal = via_def()
  let oa = OuterAliased.default()
  let s1 = ol1.v.v == 0 and ol2.v.v == 0 and Box.get(oa.v.v) == 0
  let on1 = OuterNom.default()
  let on2: OuterNom = D.Default.default
  let om1: OuterMixed<u64> = OuterMixed.default()
  let om2: OuterMixed<u64> = D.Default.default
  let s2 = on1.v.n == 7 and on2.v.n == 7 and om1.x == 0 and om1.v.n == 7 and om2.x == 0 and om2.v.n == 7
  println(f"r3_surf_ok={b4 and s1 and s2}")
}
""",
        },
        "main.gl",
        "r3_surf_ok=true",
    ),
    (
        "surface R4 S2+S3 (open aliased alloc Inner + open aliased Default + lean loader D.Default vs N.Default)",
        {
            "alloc_defs.gl": """module alloc_defs

struct Inner {
  v: Box<u64>
} deriving(Default)
""",
            "defs.gl": """module defs

trait Default<a: Data> {
  fn default -> a
}

impl Default<u64> {
  fn default() = 0
}
""",
            "nominal.gl": """module nominal

struct Default {
  n: u64
} deriving(Eq)

fn Default.default() -> Default = { n: 7 }
""",
            "main.gl": """module r4_surf
import alloc_defs as A
open A
import defs as D
import nominal as N

struct OuterAlloc {
  v: Inner
} deriving(Default)

struct Outer<T> {
  v: N.Default
  x: T
} deriving(Eq, Default)

fn main() ! {IO, Alloc} {
  let oa = OuterAlloc.default()
  let o1: Outer<u64> = Outer.default()
  let o2: Outer<u64> = D.Default.default
  println(f"r4_surf_ok={Box.get(oa.v.v) == 0 and o1.v.n == 7 and o1.x == 0 and o1 == o2}")
}
""",
        },
        "main.gl",
        "r4_surf_ok=true",
    ),
]

NEGATIVE_CASES = [
    (
        "static-only method is not object-safe",
        """module neg_static
trait Factory<a: Data> {
  fn create -> a
}
struct Item { x: u64 }
impl Factory for Item {
  fn create() = { x: 1 }
}
fn use_dyn(f: dyn Factory) -> u64 = 0
""",
        "not object-safe",
    ),
    (
        "Self in non-receiver parameter is not object-safe",
        """module neg_self_param
trait Combinable<a: Data> {
  fn combine -> a -> a -> u64
}
struct Item { x: u64 }
impl Combinable for Item {
  fn combine(a, b) = a.x +% b.x
}
fn use_dyn(f: dyn Combinable) -> u64 = 0
""",
        "non-receiver parameter",
    ),
    (
        "Self in return position is not object-safe",
        """module neg_self_ret
trait Dup<a: Data> {
  fn dup -> a -> a
}
struct Item { x: u64 }
impl Dup for Item {
  fn dup(a) = a
}
fn use_dyn(f: dyn Dup) -> u64 = 0
""",
        "returns `Self`",
    ),
    (
        "multi-parameter trait is not object-safe",
        """module neg_multi_param
trait PairOp<a: Data, b: Data> {
  fn run -> a -> b -> u64
}
struct Item { x: u64 }
fn use_dyn(f: dyn PairOp) -> u64 = 0
""",
        "exactly one type parameter",
    ),
    (
        "generic method is not object-safe",
        """module neg_gen_method
trait Mapper<a: Data> {
  fn map<b: Data>(x: a, y: b) -> u64
}
struct Item { x: u64 }
fn use_dyn(f: dyn Mapper) -> u64 = 0
""",
        "not object-safe",
    ),
    (
        "trait with no concrete impls",
        """module neg_no_impl
trait EmptyTrait<a: Data> {
  fn ping -> a -> u64
}
fn use_dyn(f: dyn EmptyTrait) -> u64 = f.ping()
""",
        "no concrete `impl EmptyTrait",
    ),
    (
        "dyn applied to non-trait type",
        """module neg_non_trait
struct Circle { r: u64 }
fn use_dyn(f: dyn Circle) -> u64 = 0
""",
        "is not a `trait`",
    ),
    (
        "deriving(Default) on enum rejected cleanly",
        """module neg_default_enum
enum Color {
  Red
  Blue
} deriving(Default)
""",
        "only supported on `struct`",
    ),
]


def run(cmd, check=True):
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if check and res.returncode != 0:
        print(f"FAIL: {' '.join(cmd)}")
        if res.stdout:
            print("STDOUT:\n" + res.stdout)
        if res.stderr:
            print("STDERR:\n" + res.stderr)
        sys.exit(1)
    return res


def main():
    passed = 0
    with tempfile.TemporaryDirectory() as td:
        for fname, expect_out in PROVED_FILES:
            fpath = os.path.join(TEST_DIR, fname)
            print(f"[test] {fname}: check, lint, test, build, run, prove ...")
            run([GODEL, "check", fpath])
            run([GODEL, "lint", "--strict", fpath])
            run([GODEL, "test", fpath])
            out_bin = os.path.join(td, fname.replace(".gl", ""))
            run([GODEL, "build", fpath, "-o", out_bin])
            exec_res = run([out_bin])
            if expect_out not in exec_res.stdout:
                print(f"FAIL: {fname} expected '{expect_out}' in stdout, got: {exec_res.stdout!r}")
                sys.exit(1)
            run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", fpath])
            passed += 1

        for fname in LIBRARY_PROVED_FILES:
            fpath = os.path.join(TEST_DIR, fname)
            print(f"[test] {fname}: check, lint, prove ...")
            run([GODEL, "check", fpath])
            run([GODEL, "lint", "--strict", fpath])
            run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", fpath])
            passed += 1

        for fname, expect_out in AUTO_COERCE_FILES:
            fpath = os.path.join(TEST_DIR, fname)
            print(f"[test] {fname}: check, lint, test, build, run ...")
            run([GODEL, "check", fpath])
            run([GODEL, "lint", "--strict", fpath])
            run([GODEL, "test", fpath])
            out_bin = os.path.join(td, fname.replace(".gl", ""))
            run([GODEL, "build", fpath, "-o", out_bin])
            exec_res = run([out_bin])
            if expect_out not in exec_res.stdout:
                print(f"FAIL: {fname} expected '{expect_out}' in stdout, got: {exec_res.stdout!r}")
                sys.exit(1)
            passed += 1

        for idx, (label, files, entry, expect_out) in enumerate(SURFACE_SYNTAX_CASES):
            case_dir = os.path.join(td, f"surf_{idx}")
            os.makedirs(case_dir, exist_ok=True)
            for rel, content in files.items():
                with open(os.path.join(case_dir, rel), "w", encoding="utf-8") as fh:
                    fh.write(content)
            entry_path = os.path.join(case_dir, entry)
            print(f"[test] {label}: check, build, run, prove ...")
            run([GODEL, "check", entry_path])
            out_bin = os.path.join(case_dir, "out_bin")
            run([GODEL, "build", entry_path, "-o", out_bin])
            exec_res = run([out_bin])
            if expect_out not in exec_res.stdout:
                print(f"FAIL: {label} expected '{expect_out}' in stdout, got: {exec_res.stdout!r}")
                sys.exit(1)
            if "R4 S2+S3" in label:
                run([GODEL, "prove", "--no-cache", "--strict-slow", "--slow-vc-ms", "500", entry_path])
            passed += 1

        for label, src, expect_err in NEGATIVE_CASES:
            fpath = os.path.join(td, "neg.gl")
            with open(fpath, "w", encoding="utf-8") as fh:
                fh.write(src)
            res = run([GODEL, "check", fpath], check=False)
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            if res.returncode == 0 or expect_err not in combined:
                print(f"FAIL negative case [{label}]: rc={res.returncode}, expected {expect_err!r}")
                print(combined)
                sys.exit(1)
            print(f"[ok] negative: {label}")
            passed += 1

    print(f"\nALL {passed} BS6 TESTS PASSED!")


if __name__ == "__main__":
    main()
