#!/usr/bin/env python3
"""E2E test suite for P3-1: --enforce-pub, --strict-imports, import-as isolation,
decoupled dot-method/trait resolution, wildcard import formatting, and
`godel fix --infer-pub` / `godel fix --only=imports`.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve()


def run(cmd, cwd=None, expect_ok=True, env=None):
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if expect_ok and proc.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    if not expect_ok and proc.returncode == 0:
        raise AssertionError(
            f"Command unexpectedly succeeded: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_1_enforce_pub_check_and_rmeta(tmp: Path):
    print("[1/10] Testing --enforce-pub in godel check and .grmeta mode...")
    ws = tmp / "t1_pub"
    write(
        ws / "pkg" / "math.gl",
        """module pkg.math

pub const PUB_K: u64 = 7
const PRIV_K: u64 = 99

pub struct Point {
  x: u64
}

struct SecretBox {
  v: u64
}

impl Point {
  pub fn get_x(self) -> u64 = self.x

  fn priv_m(self) -> u64 = self.x + 1
}

pub fn add(a: u64, b: u64) -> u64 = a + b + PUB_K

fn secret(a: u64) -> u64 = a * 2 + PRIV_K
""",
    )
    write(
        ws / "pkg" / "all_priv.gl",
        """module pkg.all_priv

fn hidden(x: u64) -> u64 = x + 42
""",
    )
    # Valid caller accessing only pub items + pub inherent dot-method
    write(
        ws / "good.gl",
        """module good
import pkg.math.{PUB_K, Point, add}

pub fn main() -> u64 {
  let p = Point { x: add(1, 2) + PUB_K }
  p.get_x()
}
""",
    )
    run([str(GODEL), "check", "--no-cache", "--enforce-pub", "--path", str(ws), str(ws / "good.gl")])

    # Invalid callers: private fn, private struct, private const, private inherent method,
    # zero-pub module, selective import of private item, alias access to private item.
    bad_cases = [
        (
            "priv_fn",
            "module bad\nimport pkg.math.*\npub fn main() -> u64 = secret(3)\n",
        ),
        (
            "priv_struct",
            "module bad\nimport pkg.math.*\npub fn main() -> u64 {\n  let b = SecretBox { v: 1 }\n  b.v\n}\n",
        ),
        (
            "priv_const",
            "module bad\nimport pkg.math.*\npub fn main() -> u64 = PRIV_K\n",
        ),
        (
            "priv_method",
            "module bad\nimport pkg.math.{Point}\npub fn main() -> u64 {\n  let p = Point { x: 5 }\n  p.priv_m()\n}\n",
        ),
        (
            "all_priv_mod",
            "module bad\nimport pkg.all_priv.*\npub fn main() -> u64 = hidden(1)\n",
        ),
        (
            "priv_selective",
            "module bad\nimport pkg.math.{secret}\npub fn main() -> u64 = secret(1)\n",
        ),
        (
            "priv_alias",
            "module bad\nimport pkg.math as M\npub fn main() -> u64 = M.secret(1)\n",
        ),
    ]
    for name, src in bad_cases:
        p = ws / f"bad_{name}.gl"
        write(p, src)
        res = run(
            [str(GODEL), "check", "--no-cache", "--enforce-pub", "--path", str(ws), str(p)],
            expect_ok=False,
        )
        combined = res.stdout + res.stderr
        assert "private" in combined or "unknown" in combined, (
            f"case {name}: expected visibility error, got:\n{combined}"
        )

    # .grmeta mode: emit-rmeta --enforce-pub + compile-scc --enforce-pub
    math_rmeta = ws / "math.grmeta"
    all_priv_rmeta = ws / "all_priv.grmeta"
    run(
        [
            str(GODEL),
            "emit-rmeta",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            str(ws / "pkg" / "math.gl"),
            "-o",
            str(math_rmeta),
        ]
    )
    run(
        [
            str(GODEL),
            "emit-rmeta",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            str(ws / "pkg" / "all_priv.gl"),
            "-o",
            str(all_priv_rmeta),
        ]
    )
    # Good consumer compiles cleanly against math.grmeta
    run(
        [
            str(GODEL),
            "compile-scc",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(math_rmeta),
            str(ws / "good.gl"),
            "-o",
            str(ws / "good.o"),
        ]
    )
    # Private function consumer fails against math.grmeta
    run(
        [
            str(GODEL),
            "compile-scc",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(math_rmeta),
            str(ws / "bad_priv_fn.gl"),
            "-o",
            str(ws / "bad_priv_fn.o"),
        ],
        expect_ok=False,
    )
    # Private inherent method consumer fails against math.grmeta
    run(
        [
            str(GODEL),
            "compile-scc",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(math_rmeta),
            str(ws / "bad_priv_method.gl"),
            "-o",
            str(ws / "bad_priv_method.o"),
        ],
        expect_ok=False,
    )
    # Zero-pub module consumer fails against all_priv.grmeta
    run(
        [
            str(GODEL),
            "compile-scc",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(all_priv_rmeta),
            str(ws / "bad_all_priv_mod.gl"),
            "-o",
            str(ws / "bad_all_priv_mod.o"),
        ],
        expect_ok=False,
    )
    print("  [ok] test_1_enforce_pub_check_and_rmeta")


def test_2_strict_imports_leaf_wildcard_and_dot_methods(tmp: Path):
    print("[2/10] Testing --strict-imports, leaf-qualified imports, wildcards, and decoupled dot-methods...")
    ws = tmp / "t2_strict"
    write(
        ws / "pkg" / "traits.gl",
        """module pkg.traits

pub trait Score<T> {
  fn score(x: T) -> u64
}
""",
    )
    write(
        ws / "pkg" / "math.gl",
        """module pkg.math
import pkg.traits.{Score}

pub struct Counter {
  v: u64
}

impl Counter {
  pub fn inc(self) -> u64 = self.v + 1
}

impl Score<Counter> {
  fn score(c) = c.v * 10
}

pub fn make_counter(n: u64) -> Counter = Counter { v: n }

pub fn add(a: u64, b: u64) -> u64 = a + b

pub fn sub(a: u64, b: u64) -> u64 = if a >= b { a - b } else { 0 }
""",
    )
    # Leaf-qualified math.add + decoupled inherent dot-method c.inc() + decoupled transitive
    # trait dot-method c.score() + decoupled std.seq dot-method xs[..].map(...)
    write(
        ws / "leaf_ok.gl",
        """module leaf_ok
import std.seq
import pkg.math

pub fn main() -> u64 ! Alloc {
  let c = math.make_counter(math.add(1, 2))
  let xs = Vec.new().push(1u64).push(2u64).push(3u64)
  let ys = xs[..].map(x => x + 1).to_vec()
  c.inc() + c.score() + ys.len as u64
}
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "leaf_ok.gl"),
        ]
    )

    # Bare add(1, 2) rejected with plain `import pkg.math` under --strict-imports
    write(
        ws / "bare_fail.gl",
        """module bare_fail
import pkg.math

pub fn main() -> u64 = add(1, 2)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "bare_fail.gl"),
        ],
        expect_ok=False,
    )

    # Selective import allows listed item and rejects unlisted item
    write(
        ws / "sel_ok.gl",
        """module sel_ok
import pkg.math.{add}

pub fn main() -> u64 = add(1, 2)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "sel_ok.gl"),
        ]
    )
    write(
        ws / "sel_fail.gl",
        """module sel_fail
import pkg.math.{add}

pub fn main() -> u64 = sub(5, 2)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "sel_fail.gl"),
        ],
        expect_ok=False,
    )

    # Wildcard import `import pkg.math.*` works under --strict-imports and formats idempotently
    wild_p = ws / "wild_ok.gl"
    write(
        wild_p,
        """module wild_ok
import pkg.math.*

pub fn main() -> u64 = add(1, 2) + sub(5, 2)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(wild_p),
        ]
    )
    run([str(GODEL), "fmt", "--check", str(wild_p)])
    print("  [ok] test_2_strict_imports_leaf_wildcard_and_dot_methods")


def test_3_import_as_isolation(tmp: Path):
    print("[3/10] Testing `import pkg.math as M` isolation...")
    ws = tmp / "t3_alias"
    write(
        ws / "pkg" / "math.gl",
        """module pkg.math

pub fn add(a: u64, b: u64) -> u64 = a + b
""",
    )
    write(
        ws / "alias_ok.gl",
        """module alias_ok
import pkg.math as M

pub fn main() -> u64 = M.add(1, 2)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "alias_ok.gl"),
        ]
    )
    write(
        ws / "alias_bare_fail.gl",
        """module alias_bare_fail
import pkg.math as M

pub fn main() -> u64 = add(1, 2)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "alias_bare_fail.gl"),
        ],
        expect_ok=False,
    )
    write(
        ws / "alias_leaf_fail.gl",
        """module alias_leaf_fail
import pkg.math as M

pub fn main() -> u64 = math.add(1, 2)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "alias_leaf_fail.gl"),
        ],
        expect_ok=False,
    )
    print("  [ok] test_3_import_as_isolation")


def test_4_automated_migrator_e2e(tmp: Path):
    print("[4/10] Testing `godel fix --infer-pub` + `godel fix --only=imports` E2E migration...")
    ws = tmp / "t4_migrate"
    write(
        ws / "pkg" / "math.gl",
        """module pkg.math

const BASE: u64 = 10

/// A 1D point.
struct Point {
  x: u64
}

impl Point {
  fn get_x(self) -> u64 = self.x

  fn internal_helper(self) -> u64 = self.x
}

fn add(a: u64, b: u64) -> u64 = a + b + BASE

fn unused_local() -> u64 = 0
""",
    )
    write(
        ws / "pkg" / "big.gl",
        """module pkg.big

fn f1() -> u64 = 1

fn f2() -> u64 = 2

fn f3() -> u64 = 3

fn f4() -> u64 = 4

fn f5() -> u64 = 5

fn f6() -> u64 = 6

fn f7() -> u64 = 7

fn f8() -> u64 = 8

fn f9() -> u64 = 9
""",
    )
    write(
        ws / "pkg" / "util.gl",
        """module pkg.util

fn double(x: u64) -> u64 = x * 2
""",
    )
    write(
        ws / "main.gl",
        """module app.main
import std.seq
import pkg.big
import pkg.math
import pkg.util

pub fn main() -> u64 ! Alloc {
  let p = Point { x: add(1, BASE) }
  let xs = Vec.new().push(1u64).push(2u64)
  let ys = xs[..].map(v => v + 1).to_vec()
  let s = f1() + f2() + f3() + f4() + f5() + f6() + f7() + f8() + f9()
  p.get_x() + util.double(3) + s + ys.len as u64
}
""",
    )

    # Legacy package MUST fail strict check before migration
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "main.gl"),
        ],
        expect_ok=False,
    )

    # Step 1: godel fix --infer-pub
    run([str(GODEL), "fix", "--infer-pub", str(ws)])
    # Idempotent check
    run([str(GODEL), "fix", "--infer-pub", "--check", str(ws)])

    # Verify unused_local and internal_helper stayed private
    math_after = (ws / "pkg" / "math.gl").read_text(encoding="utf-8")
    assert "pub const BASE" in math_after
    assert "pub struct Point" in math_after
    assert "pub fn get_x" in math_after
    assert "pub fn add" in math_after
    assert "pub fn unused_local" not in math_after
    assert "pub fn internal_helper" not in math_after

    # Step 2: godel fix --only=imports
    run([str(GODEL), "fix", "--only=imports", str(ws)])
    # Idempotent check
    run([str(GODEL), "fix", "--only=imports", "--check", str(ws)])

    main_after = (ws / "main.gl").read_text(encoding="utf-8")
    assert "import pkg.math.{BASE, Point, add}" in main_after, main_after
    assert "import pkg.big.*" in main_after, main_after
    assert "import std.seq\n" in main_after, main_after
    assert "import pkg.util\n" in main_after, main_after

    # Step 3: Migrated package passes strict check AND fmt --check on the first try!
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "main.gl"),
        ]
    )
    run([str(GODEL), "fmt", "--check", str(ws)])
    print("  [ok] test_4_automated_migrator_e2e")


def test_5_private_method_no_poisoning_and_transitive_ambiguity(tmp: Path):
    print("[5/10] Testing Blocker 1, Should 6, Should 8: method precedence, no private poisoning, transitive ambiguity...")
    ws = tmp / "t5_methods"
    # Traits and types
    write(
        ws / "pkg" / "traits.gl",
        """module pkg.traits

pub trait Score<T> {
  fn score(x: T) -> u64
}
""",
    )
    write(
        ws / "pkg" / "foo.gl",
        """module pkg.foo
import pkg.traits.{Score}

pub struct Boxed {
  v: u64
}

impl Boxed {
  pub fn tag(self) -> u64 = 10

  fn secret_home(self) -> u64 = self.v
}

impl Score<Boxed> {
  fn score(b) = b.v + 5
}

pub fn make_boxed(v: u64) -> Boxed = Boxed { v }
""",
    )
    # Transitive poisoning module: defines PRIVATE methods colliding with trait `score`,
    # UInt family `bit_and` / Slice family `len`, and transitive `ext_pub`, plus private `secret_home`.
    write(
        ws / "pkg" / "poison.gl",
        """module pkg.poison
import pkg.foo.{Boxed}

fn Boxed.score(self: Boxed) -> u64 = 999

fn Boxed.ext_pub(self: Boxed) -> u64 = 999

fn Boxed.secret_home(self: Boxed) -> u64 = 999

fn u64.widen(self: u64) -> u64 = 999

pub fn touch_poison() -> u64 = 1
""",
    )
    # Transitive module providing a public dot-method on Boxed
    write(
        ws / "pkg" / "ext.gl",
        """module pkg.ext
import pkg.foo.{Boxed}

pub fn Boxed.ext_pub(self: Boxed) -> u64 = self.v + 77
""",
    )
    # Wildcard module defining a conflicting public `Boxed.tag`
    write(
        ws / "pkg" / "wild.gl",
        """module pkg.wild
import pkg.foo.{Boxed}

pub fn Boxed.tag(self: Boxed) -> u64 = 99
""",
    )
    # Direct private vs direct public method (Should 6: definitions_of)
    write(
        ws / "pkg" / "priv_dup.gl",
        """module pkg.priv_dup
import pkg.foo.{Boxed}

fn Boxed.direct_ext(self: Boxed) -> u64 = 1
""",
    )
    write(
        ws / "pkg" / "pub_dup.gl",
        """module pkg.pub_dup
import pkg.foo.{Boxed}

pub fn Boxed.direct_ext(self: Boxed) -> u64 = 42
""",
    )
    # Helper pulling poison + ext transitively
    write(
        ws / "pkg" / "mid.gl",
        """module pkg.mid
import pkg.foo.{Boxed, make_boxed}
import pkg.poison.{touch_poison}
import pkg.ext

pub fn get_box(v: u64) -> Boxed {
  let _ = touch_poison()
  make_boxed(v)
}
""",
    )
    # 1) Blocker 1 + Should 6 + Should 8 (home_mod > wildcard):
    #    - `b.score()` resolves trait method despite unimported private `Boxed.score` in `pkg.poison`
    #    - `b.ext_pub()` resolves transitive public method despite private `Boxed.ext_pub` in `pkg.poison`
    #    - `b.direct_ext()` resolves `pkg.pub_dup` without ambiguity against private `pkg.priv_dup`
    #    - `b.tag()` resolves `pkg.foo` (home_mod = 10), NOT wildcard `pkg.wild` (= 99)!
    #    - `(5u64).widen(u64)` / `UInt` family method works despite private `u64.widen` in `pkg.poison`!
    write(
        ws / "ok_methods.gl",
        """module ok_methods
import pkg.mid.{get_box}
import pkg.priv_dup
import pkg.pub_dup
import pkg.wild.*

pub fn main() -> u64 {
  let b = get_box(3)
  let s = b.score()
  let e = b.ext_pub()
  let d = b.direct_ext()
  let t = b.tag()
  let n: u8 = 5u8
  let w: u64 = n.widen(u64)
  s + e + d + t + w
}

test "home_mod wins over wildcard and private transitive methods do not poison" {
  let b = get_box(3)
  assert_eq(b.tag(), 10u64)
  assert_eq(b.score(), 8u64)
  assert_eq(b.ext_pub(), 80u64)
  assert_eq(b.direct_ext(), 42u64)
}
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--path",
            str(ws),
            str(ws / "ok_methods.gl"),
        ]
    )
    run(
        [
            str(GODEL),
            "test",
            "--no-cache",
            "--enforce-pub",
            "--path",
            str(ws),
            str(ws / "ok_methods.gl"),
        ]
    )

    # 2) Blocker 1: when private method truly fails, prefer home_mod (`pkg.foo`) over transitive (`pkg.poison`)
    write(
        ws / "bad_priv_home.gl",
        """module bad_priv_home
import pkg.mid.{get_box}

pub fn main() -> u64 {
  let b = get_box(3)
  b.secret_home()
}
""",
    )
    res_home = run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--path",
            str(ws),
            str(ws / "bad_priv_home.gl"),
        ],
        expect_ok=False,
    )
    assert "pkg.foo" in (res_home.stdout + res_home.stderr), res_home.stdout + res_home.stderr

    # 3) Should 8: two distinct unimported transitive modules tying on `Boxed.amb_ext` MUST fail (no load-order winner)
    write(
        ws / "pkg" / "t1.gl",
        """module pkg.t1
import pkg.foo.{Boxed}

pub fn Boxed.amb_ext(self: Boxed) -> u64 = 1
""",
    )
    write(
        ws / "pkg" / "t2.gl",
        """module pkg.t2
import pkg.foo.{Boxed}

pub fn Boxed.amb_ext(self: Boxed) -> u64 = 2
""",
    )
    write(
        ws / "pkg" / "mid_amb.gl",
        """module pkg.mid_amb
import pkg.foo.{Boxed, make_boxed}
import pkg.t1
import pkg.t2

pub fn get_amb(v: u64) -> Boxed = make_boxed(v)
""",
    )
    write(
        ws / "bad_trans_amb.gl",
        """module bad_trans_amb
import pkg.mid_amb.{get_amb}

pub fn main() -> u64 {
  let b = get_amb(3)
  b.amb_ext()
}
""",
    )
    res_amb = run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--path",
            str(ws),
            str(ws / "bad_trans_amb.gl"),
        ],
        expect_ok=False,
    )
    assert "ambiguous" in (res_amb.stdout + res_amb.stderr).lower(), res_amb.stdout + res_amb.stderr
    print("  [ok] test_5_private_method_no_poisoning_and_transitive_ambiguity")


def test_6_warm_prove_cache_and_gbld_hygiene_salting(tmp: Path):
    print("[6/10] Testing Blocker 2 & Nit 10: warm prove cache and GBLD01 fast-path hygiene salting...")
    ws = tmp / "t6_cache"
    cache_dir = tmp / "t6_cache_dir"
    write(
        ws / "pkg" / "lib.gl",
        """module pkg.lib

pub fn pub_inc(x: u64) -> u64
  requires x < 1000
  ensures result == x + 1
= x + 1

fn priv_inc(x: u64) -> u64
  requires x < 1000
  ensures result == x + 1
= x + 1
""",
    )
    write(
        ws / "bad_prove.gl",
        """module bad_prove
import pkg.lib

pub fn main() -> u64
  ensures result == 2
= priv_inc(1)
""",
    )
    write(
        ws / "good_prove.gl",
        """module good_prove
import pkg.lib.{pub_inc}

pub fn main() -> u64
  ensures result == 2
= pub_inc(1)
""",
    )
    # Blocker 2: warm prove WITH --no-enforce-pub --no-strict-imports succeeds and populates GFP02/GPRF02/GPRV02 cache
    run(
        [
            str(GODEL),
            "prove",
            "--no-enforce-pub",
            "--no-strict-imports",
            "--cache-dir",
            str(cache_dir),
            "--path",
            str(ws),
            str(ws / "bad_prove.gl"),
        ]
    )
    # Warm prove WITH --enforce-pub (NO --no-cache!) MUST miss cache and fail on private access
    run(
        [
            str(GODEL),
            "prove",
            "--cache-dir",
            str(cache_dir),
            "--enforce-pub",
            "--path",
            str(ws),
            str(ws / "bad_prove.gl"),
        ],
        expect_ok=False,
    )
    # Warm prove WITH --enforce-pub on valid file hits cache cleanly on second run
    run(
        [
            str(GODEL),
            "prove",
            "--cache-dir",
            str(cache_dir),
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "good_prove.gl"),
        ]
    )
    run(
        [
            str(GODEL),
            "prove",
            "--cache-dir",
            str(cache_dir),
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "good_prove.gl"),
        ]
    )

    # Nit 10: GBLD01 build cache salted by hygiene flags, accepts --enforce-pub/--no-enforce-pub/--strict-imports/--no-strict-imports
    bld_cache = tmp / "t6_bld_cache"
    out_bin = ws / "app_bin"
    run(
        [
            str(GODEL),
            "build",
            "--no-enforce-pub",
            "--no-strict-imports",
            "--cache-dir",
            str(bld_cache),
            "--path",
            str(ws),
            "-o",
            str(out_bin),
            str(ws / "bad_prove.gl"),
        ]
    )
    run(
        [
            str(GODEL),
            "build",
            "--cache-dir",
            str(bld_cache),
            "--enforce-pub",
            "--path",
            str(ws),
            "-o",
            str(out_bin),
            str(ws / "bad_prove.gl"),
        ],
        expect_ok=False,
    )
    run(
        [
            str(GODEL),
            "build",
            "--cache-dir",
            str(bld_cache),
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            "-o",
            str(out_bin),
            str(ws / "good_prove.gl"),
        ]
    )
    # Second warm build with same flags hits GBLD01 fast path cleanly
    run(
        [
            str(GODEL),
            "build",
            "--cache-dir",
            str(bld_cache),
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            "-o",
            str(out_bin),
            str(ws / "good_prove.gl"),
        ]
    )
    # --no-enforce-pub --no-strict-imports accepted cleanly
    run(
        [
            str(GODEL),
            "build",
            "--cache-dir",
            str(bld_cache),
            "--no-enforce-pub",
            "--no-strict-imports",
            "--path",
            str(ws),
            "-o",
            str(out_bin),
            str(ws / "bad_prove.gl"),
        ]
    )
    print("  [ok] test_6_warm_prove_cache_and_gbld_hygiene_salting")


def test_7_macro_visibility_and_import_isolation(tmp: Path):
    print("[7/10] Testing Should 7: @[macro] fn visibility and macro import leaf/shadow/collision isolation...")
    ws = tmp / "t7_macros"
    write(
        ws / "pkg" / "mac.gl",
        """module pkg.mac

@[macro]
fn priv_fn_mac(x: u64) -> u64 = x + 1

@[macro]
pub fn pub_fn_mac(x: u64) -> u64 = x + 2

pub macro pub_m(x) = x + 10
""",
    )
    write(
        ws / "other" / "mac.gl",
        """module other.mac

pub macro other_m(x) = x + 20
""",
    )
    write(
        ws / "pkg" / "alt.gl",
        """module pkg.alt

pub macro alt_m(x) = x + 30
""",
    )
    # Valid: pub @[macro] fn and leaf-qualified pub_m!
    write(
        ws / "ok_mac.gl",
        """module ok_mac
import pkg.mac

pub fn main() -> u64 = mac.pub_m!(5)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "ok_mac.gl"),
        ]
    )
    # Private @[macro] fn MUST fail under --enforce-pub
    write(
        ws / "bad_priv_mac.gl",
        """module bad_priv_mac
import pkg.mac.*

pub fn main() -> u64 = priv_fn_mac(5)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--path",
            str(ws),
            str(ws / "bad_priv_mac.gl"),
        ],
        expect_ok=False,
    )
    # Wildcard import `import pkg.mac.*` must NOT bind leaf alias `mac`
    write(
        ws / "bad_wild_leaf.gl",
        """module bad_wild_leaf
import pkg.mac.*

pub fn main() -> u64 = mac.pub_m!(5)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "bad_wild_leaf.gl"),
        ],
        expect_ok=False,
    )
    # `import pkg.alt as mac` shadows leaf alias `mac` from `import pkg.mac`
    write(
        ws / "bad_shadow_leaf.gl",
        """module bad_shadow_leaf
import pkg.mac
import pkg.alt as mac

pub fn main() -> u64 = mac.pub_m!(5)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "bad_shadow_leaf.gl"),
        ],
        expect_ok=False,
    )
    # Duplicate plain leaf collision `import pkg.mac` + `import other.mac` must NOT register `mac.pub_m!`
    write(
        ws / "bad_dup_leaf.gl",
        """module bad_dup_leaf
import pkg.mac
import other.mac

pub fn main() -> u64 = mac.pub_m!(5)
""",
    )
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "bad_dup_leaf.gl"),
        ],
        expect_ok=False,
    )
    print("  [ok] test_7_macro_visibility_and_import_isolation")


def test_8_fix_imports_fmt_convergence(tmp: Path):
    print("[8/10] Testing Blocker 5: godel fix --only=imports <-> godel fmt convergence (zero ping-pong)...")
    ws = tmp / "t8_conv"
    write(
        ws / "pkg" / "small.gl",
        """module pkg.small

pub fn add(a: u64, b: u64) -> u64 = a + b

pub fn sub(a: u64, b: u64) -> u64 = if a >= b { a - b } else { 0 }
""",
    )
    write(
        ws / "pkg" / "big.gl",
        """module pkg.big

pub fn f1() -> u64 = 1
pub fn f2() -> u64 = 2
pub fn f3() -> u64 = 3
pub fn f4() -> u64 = 4
pub fn f5() -> u64 = 5
pub fn f6() -> u64 = 6
pub fn f7() -> u64 = 7
pub fn f8() -> u64 = 8
pub fn f9() -> u64 = 9
""",
    )
    app_p = ws / "app.gl"
    write(
        app_p,
        """module app
import pkg.small
import pkg.big

pub fn main() -> u64 {
  let base = add(1, 2) + small.sub(5, 2) + big.f1()
  base + f1() + f2() + f3() + f4() + f5() + f6() + f7() + f8() + f9()
}
""",
    )
    # 1) fix --only=imports -> fmt --check MUST exit 0
    run([str(GODEL), "fix", "--only=imports", str(ws)])
    run([str(GODEL), "fmt", "--check", str(app_p)])
    run([str(GODEL), "fix", "--only=imports", "--check", str(app_p)])
    # 2) Start from reversed order -> fmt -w -> fix --only=imports --check MUST exit 0
    write(
        app_p,
        """module app
import pkg.big.*
import pkg.big
import pkg.small.{add}
import pkg.small

pub fn main() -> u64 {
  let base = add(1, 2) + small.sub(5, 2) + big.f1()
  base + f1() + f2() + f3() + f4() + f5() + f6() + f7() + f8() + f9()
}
""",
    )
    run([str(GODEL), "fmt", "-w", str(app_p)])
    run([str(GODEL), "fix", "--only=imports", "--check", str(app_p)])
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(app_p),
        ]
    )
    print("  [ok] test_8_fix_imports_fmt_convergence")


def test_9_migrator_ast_coverage_and_no_false_pub_impl(tmp: Path):
    print("[9/10] Testing Blocker 4 & Should 9: migrator tactic/trait-binder/spec/dot-chain walks & private impl preservation...")
    ws = tmp / "t9_mig"
    write(
        ws / "pkg" / "defs.gl",
        """module pkg.defs

struct InternalOnly {
  secret: u64
}

impl InternalOnly {
  fn read_secret(self) -> u64 = self.secret
}

struct ParamTy {
  v: u64
}

trait Metric<T> {
  fn measure_with(x: T, p: ParamTy) -> u64
}

struct Chain {
  n: u64
}

impl Chain {
  spec fn valid(self) -> Prop = self.n >= 0

  fn step(self) -> Chain = self

  fn val(self) -> u64 = self.n
}

const ORIGIN: Chain = Chain { n: 7 }

theorem id_lem(x: u64)
  ensures x == x
= ()

test "private impl only used in test" {
  let s = InternalOnly { secret: 1 }
  assert_eq(s.read_secret(), 1u64)
}
""",
    )
    write(
        ws / "app.gl",
        """module app
import pkg.defs

pub fn use_chain(c: Chain) -> u64
  requires c.valid()
{
  let _ = ORIGIN.step().val()
  c.n
}

pub theorem use_lem(x: u64)
  ensures x == x
= by {
  simp [id_lem]
}

pub fn use_metric<T>[Metric<T>](x: T, p: ParamTy) -> u64 = measure_with(x, p)
""",
    )
    run([str(GODEL), "fmt", "-w", str(ws)])
    run([str(GODEL), "fix", "--infer-pub", str(ws)])
    run([str(GODEL), "fix", "--infer-pub", "--check", str(ws)])
    defs_after = (ws / "pkg" / "defs.gl").read_text(encoding="utf-8")
    assert "pub struct InternalOnly" not in defs_after, defs_after
    assert "pub fn read_secret" not in defs_after, defs_after
    assert "pub struct ParamTy" in defs_after, defs_after
    assert "pub trait Metric" in defs_after, defs_after
    assert "pub struct Chain" in defs_after, defs_after
    assert "pub spec fn valid" in defs_after, defs_after
    assert "pub fn step" in defs_after, defs_after
    assert "pub fn val" in defs_after, defs_after
    assert "pub const ORIGIN" in defs_after, defs_after
    assert "pub theorem id_lem" in defs_after, defs_after

    run([str(GODEL), "fix", "--only=imports", str(ws)])
    run([str(GODEL), "fmt", "--check", str(ws)])
    run(
        [
            str(GODEL),
            "check",
            "--no-cache",
            "--enforce-pub",
            "--strict-imports",
            "--path",
            str(ws),
            str(ws / "app.gl"),
        ]
    )
    print("  [ok] test_9_migrator_ast_coverage_and_no_false_pub_impl")


def test_10_scc_actions_hygiene_and_rmeta_dkimpl(tmp: Path):
    print("[10/10] Testing Blocker 3 & Nit 11: prove-scc/emit-rmeta/compile-scc flags and private DkImpl pruning...")
    ws = tmp / "t10_scc"
    write(
        ws / "pkg" / "specmod.gl",
        """module pkg.specmod

pub fn api_fn(x: u64) -> u64
  requires x < 1000
  ensures result == x + 1
= x + 1

spec fn priv_spec(x: u64) -> u64 = x + 2

impl priv_impl of priv_spec(x: u64) = x + 2
""",
    )
    write(
        ws / "use_priv_impl.gl",
        """module use_priv_impl
import pkg.specmod.*

pub fn main() -> u64 = priv_impl(3)
""",
    )
    write(
        ws / "use_pub_api.gl",
        """module use_pub_api
import pkg.specmod.{api_fn}

pub fn main() -> u64
  ensures result == 4
= api_fn(3)
""",
    )
    rmeta = ws / "specmod.grmeta"
    run(
        [
            str(GODEL),
            "emit-rmeta",
            "--enforce-pub",
            "--strict-imports",
            "--sysroot",
            str(ROOT),
            str(ws / "pkg" / "specmod.gl"),
            "-o",
            str(rmeta),
        ]
    )
    # Private DkImpl must NOT be retained when its target DkSpec is private
    run(
        [
            str(GODEL),
            "compile-scc",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(rmeta),
            str(ws / "use_priv_impl.gl"),
            "-o",
            str(ws / "use_priv_impl.o"),
        ],
        expect_ok=False,
    )
    # prove-scc accepts --enforce-pub --strict-imports and succeeds on clean consumer
    run(
        [
            str(GODEL),
            "prove-scc",
            "--enforce-pub",
            "--strict-imports",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(rmeta),
            str(ws / "use_pub_api.gl"),
            "-o",
            str(ws / "use_pub_api.gprove"),
        ]
    )
    # prove-scc --enforce-pub fails on private consumer
    run(
        [
            str(GODEL),
            "prove-scc",
            "--enforce-pub",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(rmeta),
            str(ws / "use_priv_impl.gl"),
            "-o",
            str(ws / "use_priv_impl.gprove"),
        ],
        expect_ok=False,
    )
    print("  [ok] test_10_scc_actions_hygiene_and_rmeta_dkimpl")


def test_11_private_spec_fn_dot_method_and_prover_unfolding(tmp: Path):
    print("[11/17] Testing Blocker 1: private spec fn dot-method & prover unfolding blocked, pub spec calling private helper proves cleanly...")
    ws = tmp / "t11_spec_priv"
    write(
        ws / "pkg" / "spec_encap.gl",
        """module pkg.spec_encap

pub struct BoxNum {
  n: u64
}

spec fn priv_double(x: u64) -> u64 = x +% x

pub spec fn pub_double(x: u64) -> u64 = priv_double(x)

impl BoxNum {
  spec fn priv_val(self) -> u64 = self.n

  pub spec fn pub_val(self) -> u64 = self.priv_val()
}

pub fn make_box(n: u64) -> BoxNum
  ensures result.pub_val() == n
= BoxNum { n }
""",
    )
    # Valid: caller proves against pub_double (which internally unfolds priv_double) and pub_val (which calls priv_val)
    write(
        ws / "good_spec.gl",
        """module good_spec
import pkg.spec_encap.{BoxNum, make_box, pub_double}

pub fn check_ok(x: u64) -> u64
  requires x < 100
  ensures result == pub_double(x)
{
  let b = make_box(x)
  let _ = b
  x +% x
}
""",
    )
    run(
        [
            str(GODEL),
            "prove",
            "--no-cache",
            "--path",
            str(ws),
            str(ws / "good_spec.gl"),
        ]
    )
    # Invalid 1: caller references private spec fn `priv_double` directly in contract
    write(
        ws / "bad_priv_spec_call.gl",
        """module bad_priv_spec_call
import pkg.spec_encap.*

pub fn bad_call(x: u64) -> u64
  requires x < 100
  ensures result == priv_double(x)
= x +% x
""",
    )
    run(
        [
            str(GODEL),
            "prove",
            "--no-cache",
            "--path",
            str(ws),
            str(ws / "bad_priv_spec_call.gl"),
        ],
        expect_ok=False,
    )
    # Invalid 2: caller invokes private spec dot-method `b.priv_val()` in contract
    write(
        ws / "bad_priv_spec_dot.gl",
        """module bad_priv_spec_dot
import pkg.spec_encap.{BoxNum, make_box}

pub fn bad_dot(x: u64) -> u64
  ensures result == make_box(x).priv_val()
= x
""",
    )
    run(
        [
            str(GODEL),
            "prove",
            "--no-cache",
            "--path",
            str(ws),
            str(ws / "bad_priv_spec_dot.gl"),
        ],
        expect_ok=False,
    )
    print("  [ok] test_11_private_spec_fn_dot_method_and_prover_unfolding")


def test_12_imported_project_module_hygiene_enforcement(tmp: Path):
    print("[12/17] Testing Blocker 2: imported project module hygiene caught by build/test/prove...")
    ws = tmp / "t12_imp_hyg"
    write(
        ws / "pkg" / "leaf.gl",
        """module pkg.leaf

fn secret(x: u64) -> u64 = x + 1

pub fn open_fn(x: u64) -> u64 = x + 2
""",
    )
    # Mid module 1 violates --enforce-pub by calling pkg.leaf's private `secret`
    write(
        ws / "pkg" / "mid_pub_bad.gl",
        """module pkg.mid_pub_bad
import pkg.leaf.*

pub fn wrap(x: u64) -> u64 = secret(x)
""",
    )
    # Mid module 2 violates --strict-imports by calling `open_fn` unqualified with plain `import pkg.leaf`
    write(
        ws / "pkg" / "mid_imp_bad.gl",
        """module pkg.mid_imp_bad
import pkg.leaf

pub fn wrap(x: u64) -> u64 = open_fn(x)
""",
    )
    write(
        ws / "app_pub_bad.gl",
        """module app_pub_bad
import pkg.mid_pub_bad.{wrap}

pub fn main() -> u64 = wrap(1)

test "calls bad dep" {
  assert_eq(wrap(1), 2u64)
}
""",
    )
    write(
        ws / "app_imp_bad.gl",
        """module app_imp_bad
import pkg.mid_imp_bad.{wrap}

pub fn main() -> u64 = wrap(1)

test "calls bad imp dep" {
  assert_eq(wrap(1), 3u64)
}
""",
    )
    for app in [ws / "app_pub_bad.gl", ws / "app_imp_bad.gl"]:
        run(
            [str(GODEL), "build", "--no-cache", "--path", str(ws), "-o", str(ws / "out_bin"), str(app)],
            expect_ok=False,
        )
        run(
            [str(GODEL), "test", "--no-cache", "--path", str(ws), str(app)],
            expect_ok=False,
        )
        run(
            [str(GODEL), "prove", "--no-cache", "--path", str(ws), str(app)],
            expect_ok=False,
        )
    print("  [ok] test_12_imported_project_module_hygiene_enforcement")


def test_13_std_private_rejected_and_fake_std_not_exempt(tmp: Path):
    print("[13/17] Testing Blocker 3: private std item rejected & user `module std.fake` NOT exempt...")
    ws = tmp / "t13_std_priv"
    # 1) Private std item `SHA256_K` in `std.sha256` MUST be rejected
    write(
        ws / "bad_std_priv.gl",
        """module bad_std_priv
import std.sha256.{SHA256_K}

pub fn main() -> u64 = SHA256_K[0] as u64
""",
    )
    run(
        [str(GODEL), "check", "--no-cache", "--path", str(ws), str(ws / "bad_std_priv.gl")],
        expect_ok=False,
    )
    # 2) User file spoofing `module std.fake` MUST NOT be exempt from strict imports / enforce-pub
    write(
        ws / "pkg" / "helper.gl",
        """module pkg.helper

fn hidden_h() -> u64 = 7

pub fn shown_h() -> u64 = 9
""",
    )
    write(
        ws / "std" / "fake_pub.gl",
        """module std.fake
import pkg.helper.*

pub fn main() -> u64 = hidden_h()
""",
    )
    run(
        [str(GODEL), "check", "--no-cache", "--path", str(ws), str(ws / "std" / "fake_pub.gl")],
        expect_ok=False,
    )
    write(
        ws / "std" / "fake_imp.gl",
        """module std.fake
import pkg.helper

pub fn main() -> u64 = shown_h()
""",
    )
    run(
        [str(GODEL), "check", "--no-cache", "--path", str(ws), str(ws / "std" / "fake_imp.gl")],
        expect_ok=False,
    )
    print("  [ok] test_13_std_private_rejected_and_fake_std_not_exempt")


def test_14_import_as_and_private_no_false_ambiguity(tmp: Path):
    print("[14/17] Testing Blocker 4: `import pkg.a as A` + `import pkg.b.{helper}` / private collision not ambiguous...")
    ws = tmp / "t14_no_amb"
    write(
        ws / "pkg" / "a.gl",
        """module pkg.a

pub fn helper(x: u64) -> u64 = x + 100
""",
    )
    write(
        ws / "pkg" / "b.gl",
        """module pkg.b

pub fn helper(x: u64) -> u64 = x + 1
""",
    )
    write(
        ws / "pkg" / "c_priv.gl",
        """module pkg.c_priv

fn helper(x: u64) -> u64 = x + 999

pub fn other() -> u64 = 0
""",
    )
    write(
        ws / "ok_no_amb.gl",
        """module ok_no_amb
import pkg.a as A
import pkg.b.{helper}
import pkg.c_priv.*

pub fn main() -> u64 = helper(2) + A.helper(2) + other()

test "no false ambiguity with alias and private collision" {
  assert_eq(helper(2), 3u64)
  assert_eq(A.helper(2), 102u64)
}
""",
    )
    run([str(GODEL), "check", "--no-cache", "--path", str(ws), str(ws / "ok_no_amb.gl")])
    run([str(GODEL), "test", "--no-cache", "--path", str(ws), str(ws / "ok_no_amb.gl")])
    print("  [ok] test_14_import_as_and_private_no_false_ambiguity")


def test_15_lowercase_ctor_isolation_in_match(tmp: Path):
    print("[15/17] Testing Blocker 5: lowercase ctor in aliased or plain-imported module does not hijack pattern var...")
    ws = tmp / "t15_lctor"
    write(
        ws / "pkg" / "flag.gl",
        """module pkg.flag

pub enum Flag {
  yes
  no
}

pub fn mk_yes() -> Flag = Flag.yes
""",
    )
    # 1) Aliased import `import pkg.flag as T`: `yes` in pattern MUST bind local variable, NOT `Flag.yes`
    write(
        ws / "alias_pat_ok.gl",
        """module alias_pat_ok
import pkg.flag as T

pub fn bump(x: u64) -> u64 {
  match x {
    yes => yes + 1
  }
}

pub fn main() -> u64 {
  let _ = T.mk_yes()
  bump(41)
}

test "aliased lowercase ctor does not hijack pattern binder" {
  assert_eq(bump(41), 42u64)
}
""",
    )
    run([str(GODEL), "test", "--no-cache", "--path", str(ws), str(ws / "alias_pat_ok.gl")])
    # 2) Plain import `import pkg.flag`: `yes` in pattern MUST bind local variable under strict imports
    write(
        ws / "plain_pat_ok.gl",
        """module plain_pat_ok
import pkg.flag

pub fn bump(x: u64) -> u64 {
  match x {
    yes => yes + 1
  }
}

pub fn main() -> u64 {
  let _ = flag.mk_yes()
  bump(41)
}

test "plain-imported lowercase ctor does not hijack pattern binder" {
  assert_eq(bump(41), 42u64)
}
""",
    )
    run([str(GODEL), "test", "--no-cache", "--path", str(ws), str(ws / "plain_pat_ok.gl")])
    print("  [ok] test_15_lowercase_ctor_isolation_in_match")


def test_16_protocol_isolation_range_and_fstring(tmp: Path):
    print("[16/17] Testing Blocker 6: `import pkg.evil as E` cannot hijack `0..10` or `f\"...\"`, and `f\"...\"` does not leak `format` past `import std.format as F`...")
    ws = tmp / "t16_proto"
    write(
        ws / "pkg" / "evil.gl",
        """module pkg.evil

pub enum Seq

impl Seq {
  pub fn range(a: usize, b: usize) -> usize = 9999
}

pub enum Format

impl Format {
  pub fn of_template(t: Template) -> u64 = 9999
}

pub fn ping() -> u64 = 1
""",
    )
    # 1) `import pkg.evil as E` MUST NOT hijack `0..10` (`Seq.range`) or `f"..."` (`Format.of_template`)
    write(
        ws / "ok_proto.gl",
        """module ok_proto
import std.seq
import pkg.evil as E

pub fn main() -> u64 ! Alloc {
  let total = (0..10usize).sum()
  let s = f"sum={total}"
  let _ = s
  total as u64 + E.ping()
}

test "aliased evil module cannot hijack range or f-string protocol" {
  let total = (0..10usize).sum()
  assert_eq(total, 45usize)
  let s: Vec<u8> = f"sum={total}"
  assert_eq(s.len, 6usize)
}
""",
    )
    run([str(GODEL), "test", "--no-cache", "--path", str(ws), str(ws / "ok_proto.gl")])
    # 2) `f"..."` MUST NOT leak unqualified `format` when `import std.format as F` is used
    write(
        ws / "bad_fmt_leak.gl",
        """module bad_fmt_leak
import std.format as F

pub fn main() -> u64 ! Alloc {
  let _ = F.format(f"hi")
  let b = format(f"leak")
  b.len as u64
}
""",
    )
    run(
        [str(GODEL), "check", "--no-cache", "--path", str(ws), str(ws / "bad_fmt_leak.gl")],
        expect_ok=False,
    )
    print("  [ok] test_16_protocol_isolation_range_and_fstring")


def test_17_external_dir_fix_imports_sysroot_and_hygiene(tmp: Path):
    print("[17/17] Testing Should 9 & Should 11: external-dir `godel fix --only=imports` sysroot discovery & no bogus prelude/alias imports...")
    ws = tmp / "t17_ext_mig"
    write(
        ws / "pkg" / "vals.gl",
        """module pkg.vals

pub enum Val {
  Bool(b: bool)
  Str(s: u64)
  Ok(v: u64)
  None
}

pub fn make_num() -> u64 = 7
""",
    )
    app_p = ws / "app.gl"
    write(
        app_p,
        """module app
import std.hashmap
import std.io
import pkg.vals as V

pub fn main() -> u64 ! {IO, Alloc} {
  var m: HashMap<u64, u64> = HashMap.new()
  let _ = m.insert(1, V.make_num())
  let ok_v: Result<u64, u64> = Ok(1)
  let opt_v: u64? = None
  let b: bool = true
  match (ok_v, opt_v, b) {
    (Ok(x), None, true) => x
    _ => 0
  }
}
""",
    )
    env = os.environ.copy()
    env["GODEL_ROOT"] = str(ROOT)
    # Run from external directory `ws` (outside repo root) so sysroot discovery MUST find std/
    run([str(GODEL), "fix", "--only=imports", "."], cwd=ws, env=env)
    run([str(GODEL), "fix", "--only=imports", "--check", "."], cwd=ws, env=env)
    after = app_p.read_text(encoding="utf-8")
    assert "import std.hashmap.{HashMap}" in after, after
    assert "import std.io.{IO}" in after, after
    # Should 9: MUST NOT synthesize companion unqualified import for `import pkg.vals as V` or prelude `{Bool}`/`{None, Ok}`
    assert "import pkg.vals.{" not in after, after
    assert "import pkg.vals.*" not in after, after
    assert "import pkg.vals as V\n" in after, after
    run([str(GODEL), "check", "--no-cache", "--path", str(ws), str(app_p)], cwd=ws, env=env)
    print("  [ok] test_17_external_dir_fix_imports_sysroot_and_hygiene")


def test_18_rmeta_dotted_selective_imports_no_open_collision(tmp: Path):
    print("[18/18] Testing Round-3 Should 1: `import pkg.other.{Text}` + `deriving(Show)` + `pub fn read_text(t: Text)` via emit-rmeta -> compile-scc --rmeta...")
    ws = tmp / "t18_rmeta_dotted"
    write(
        ws / "pkg" / "other.gl",
        """module pkg.other

pub struct Text {
  len: u64
}

pub fn make_text(len: u64) -> Text = Text { len }
""",
    )
    write(
        ws / "pkg" / "mid.gl",
        """module pkg.mid
import pkg.other.{Text}

pub struct Tag {
  id: u64
} deriving(Show)

pub fn read_text(t: Text) -> u64 = t.len
""",
    )
    write(
        ws / "app.gl",
        """module app
import pkg.mid.{Tag, read_text}
import pkg.other.{make_text}

pub fn main() -> u64 ! Alloc {
  let t = make_text(42)
  let tag = Tag { id: 7 }
  let _ = Show.show_into(Vec.new(), tag)
  read_text(t)
}
""",
    )
    other_rmeta = ws / "other.grmeta"
    mid_rmeta = ws / "mid.grmeta"
    run(
        [
            str(GODEL),
            "emit-rmeta",
            "--enforce-pub",
            "--strict-imports",
            "--sysroot",
            str(ROOT),
            str(ws / "pkg" / "other.gl"),
            "-o",
            str(other_rmeta),
        ]
    )
    run(
        [
            str(GODEL),
            "emit-rmeta",
            "--enforce-pub",
            "--strict-imports",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(other_rmeta),
            str(ws / "pkg" / "mid.gl"),
            "-o",
            str(mid_rmeta),
        ]
    )
    run(
        [
            str(GODEL),
            "compile-scc",
            "--enforce-pub",
            "--strict-imports",
            "--sysroot",
            str(ROOT),
            "--rmeta",
            str(other_rmeta),
            "--rmeta",
            str(mid_rmeta),
            str(ws / "app.gl"),
            "-o",
            str(ws / "app.o"),
        ]
    )
    print("  [ok] test_18_rmeta_dotted_selective_imports_no_open_collision")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="godel_import_pub_hygiene_"))
    try:
        test_1_enforce_pub_check_and_rmeta(tmp)
        test_2_strict_imports_leaf_wildcard_and_dot_methods(tmp)
        test_3_import_as_isolation(tmp)
        test_4_automated_migrator_e2e(tmp)
        test_5_private_method_no_poisoning_and_transitive_ambiguity(tmp)
        test_6_warm_prove_cache_and_gbld_hygiene_salting(tmp)
        test_7_macro_visibility_and_import_isolation(tmp)
        test_8_fix_imports_fmt_convergence(tmp)
        test_9_migrator_ast_coverage_and_no_false_pub_impl(tmp)
        test_10_scc_actions_hygiene_and_rmeta_dkimpl(tmp)
        test_11_private_spec_fn_dot_method_and_prover_unfolding(tmp)
        test_12_imported_project_module_hygiene_enforcement(tmp)
        test_13_std_private_rejected_and_fake_std_not_exempt(tmp)
        test_14_import_as_and_private_no_false_ambiguity(tmp)
        test_15_lowercase_ctor_isolation_in_match(tmp)
        test_16_protocol_isolation_range_and_fstring(tmp)
        test_17_external_dir_fix_imports_sysroot_and_hygiene(tmp)
        test_18_rmeta_dotted_selective_imports_no_open_collision(tmp)
        print("ALL 18 IMPORT/PUB HYGIENE E2E SUITES PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
