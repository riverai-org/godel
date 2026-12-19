#!/usr/bin/env python3
r"""Verification, e2e correctness, stress, and performance benchmark suite for
`std/intern.gl` (`Interner` + `Symbol`/`SymId`) and dogfooded `godelc/cli/doc.gl`.

Verifies:
  1. Static gates: 0 `! Div`, 0 `axiom`, 0 `sorry` across `std/intern.gl` and
     `godelc/cli/doc.gl`.
  2. Canonical formatting: `godel fmt --check`.
  3. Zero-warning lint: `godel lint --strict`.
  4. 100% formal verification: `godel prove --no-cache --strict-slow --slow-vc-ms 500`.
  5. Backward compatibility of existing `std.intern` callers (`tests/stdlib/intern_model.gl`,
     `bench/lib/godel/intern.gl`, `godelc/lin/ir/lintext.gl`).
  6. Native e2e functional correctness, 100k-op stress, & microbenchmarks:
     - Full API (`Interner.new`, `with_capacity`, `SymId`, `intern`, `intern_str`,
       `insert`, `lookup`, `find`, `contains`, `resolve`, `text`, `len`, `is_empty`,
       `bytes_len`), 0..256-byte FxHash word/tail boundaries, injectivity
       (`id_a == id_b <==> resolve(id_a) == resolve(id_b)`), round-trip stability
       across repeated 2x rehashes, and randomized reference-model checking.
     - Native microbenchmarks proving `>= 10x` speedup over linear `Vec<Vec<u8>>`
       `bytes_eq` deduplication and $O(|A| \cdot |B|)$ name-collision scans.
"""

import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GODEL = os.environ.get("GODEL_BIN", os.path.join(ROOT, "bin", "godel"))
if not os.path.exists(GODEL) and os.path.exists("/tmp/godel_seed_ci"):
    GODEL = "/tmp/godel_seed_ci"

TARGET_FILES = [
    "std/intern.gl",
    "godelc/cli/doc.gl",
]


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return "\n".join(re.sub(r"//.*", "", line) for line in text.splitlines())


def gate_static() -> bool:
    bad = []
    for rel in TARGET_FILES:
        path = os.path.join(ROOT, rel)
        code = strip_comments(open(path, "r", encoding="utf-8").read())
        for idx, line in enumerate(code.splitlines(), 1):
            if re.search(r"!\s*(\{[^}]*\bDiv\b|Div\b)", line):
                bad.append(f"{rel}:{idx}: unexpected ! Div")
            if re.match(r"^\s*axiom\b", line):
                bad.append(f"{rel}:{idx}: unexpected axiom")
            if re.search(r"\bsorry\b", line):
                bad.append(f"{rel}:{idx}: unexpected sorry")
    if bad:
        print("[FAIL] static scan:")
        for b in bad:
            print(" ", b)
        return False
    print(f"[1/6] 0 ! Div, 0 axioms, 0 sorry in {', '.join(TARGET_FILES)}: PASS")

    r_fmt = run([GODEL, "fmt", "--check", *TARGET_FILES])
    if r_fmt.returncode != 0:
        print("[FAIL] godel fmt --check")
        print(r_fmt.stdout + r_fmt.stderr)
        return False
    print("[2/6] godel fmt --check: PASS")

    r_lint = run([GODEL, "lint", "--strict", *TARGET_FILES])
    if r_lint.returncode != 0:
        print("[FAIL] godel lint --strict")
        print(r_lint.stdout + r_lint.stderr)
        return False
    print("[3/6] godel lint --strict: PASS")

    r_prove = run(
        [
            GODEL,
            "prove",
            "--no-cache",
            "--strict-slow",
            "--slow-vc-ms",
            "500",
            *TARGET_FILES,
        ]
    )
    if r_prove.returncode != 0:
        print("[FAIL] godel prove --no-cache --strict-slow --slow-vc-ms 500")
        print(r_prove.stdout + r_prove.stderr)
        return False
    summary_lines = [ln for ln in r_prove.stdout.splitlines() if ln.strip()]
    summary = summary_lines[-1] if summary_lines else "ok"
    print(f"[4/6] godel prove (--no-cache --strict-slow --slow-vc-ms 500): PASS ({summary})")

    r_compat = run(
        [
            GODEL,
            "check",
            "tests/stdlib/intern_model.gl",
            "bench/lib/godel/intern.gl",
            "godelc/lin/ir/lintext.gl",
        ]
    )
    if r_compat.returncode != 0:
        print("[FAIL] existing std.intern caller compatibility check")
        print(r_compat.stdout + r_compat.stderr)
        return False
    r_model = run([GODEL, "test", "tests/stdlib/intern_model.gl"])
    if r_model.returncode != 0:
        print("[FAIL] tests/stdlib/intern_model.gl")
        print(r_model.stdout + r_model.stderr)
        return False
    print("[5/6] Existing std.intern callers & intern_model test: PASS")
    return True


E2E_AND_BENCH_SRC = r"""module test_std_intern
import std.io
import std.vec
import std.slice
import std.sync
import std.intern

fn check(cond: bool, msg: str) -> Unit ! IO {
  if not cond {
    print_str("FAIL: ")
    print_str(msg)
    print_nl()
    exit(1)
  }
}

fn print_kv(key: str, val: u64) -> Unit ! IO {
  print_str(key)
  print_str("=")
  print_u64(val)
  print_nl()
}

fn lcg(x: u64) -> u64 = x *% 6364136223846793005 +% 1442695040888963407

fn make_ident(mut buf: Vec<u8>, id: u64) ! Alloc {
  while buf.len > 0
      decreases buf.len {
    let _ = buf.pop
  }
  var x = id *% 0x9e3779b97f4a7c15 +% 0x517cc1b727220a95
  let len: usize = 6 + ((x >> 58) % 18) as usize
  for _ in 0..len {
    x = lcg(x)
    let c: u8 = 97 + (((x >> 33) % 26) as u8)
    buf.push(c)
  }
}

fn make_small_word(mut buf: Vec<u8>, id: u64) ! Alloc {
  while buf.len > 0
      decreases buf.len {
    let _ = buf.pop
  }
  var x = id *% 0x9e3779b97f4a7c15 +% 1
  let len: usize = ((x >> 59) % 24) as usize
  for _ in 0..len {
    x = lcg(x)
    let c: u8 = 97 + (((x >> 33) % 3) as u8)
    buf.push(c)
  }
}

fn test_intern_api_and_boundaries() -> Unit ! {IO, Alloc} {
  var it = Interner.new()
  check(it.is_empty and it.len == 0 and it.bytes_len == 0, "new empty")
  check(it.lookup(b"") == None and not it.contains(b""), "empty lookup")

  // Empty slice and exact FxHash 8-byte word/tail boundaries: 0, 1, 7, 8, 9, 15, 16, 17, 64, 256
  let s_empty: SymId = it.intern(b"")
  check(s_empty.raw == 0 and not it.is_empty and it.len == 1 and it.bytes_len == 0, "intern empty")
  check(Slice.eq(it.resolve(s_empty), b""), "resolve empty")
  check(it.lookup(b"") == Some(s_empty) and it.contains(b""), "lookup empty")
  check(not it.insert(b""), "insert duplicate empty returns false")

  let s_alpha: SymId = it.intern_str("alpha_ident")
  let s_beta: SymId = it.intern_str("beta_ident")
  let s_alpha2: SymId = it.intern(b"alpha_ident")
  check(s_alpha == s_alpha2 and s_alpha != s_beta, "injectivity basic")
  check(Slice.eq(it.resolve(s_alpha), b"alpha_ident"), "resolve alpha")
  check(Slice.eq(it.text(s_beta), b"beta_ident"), "text beta")

  // Test all lengths 1..=65 and 256 (covers every len % 8 residue)
  var ids: Vec<SymId> = Vec.new()
  var expected: Vec<Vec<u8>> = Vec.new()
  var buf: Vec<u8> = Vec.new()
  for l in 1..66 {
    while buf.len > 0
        decreases buf.len {
      let _ = buf.pop
    }
    for k in 0..l {
      buf.push((65 + ((l + k * 7) % 26)) as u8)
    }
    let sym = it.intern(buf[..])
    ids.push(sym)
    var cp: Vec<u8> = Vec.with_capacity(buf.len)
    for k in 0..buf.len { cp.push(buf[k]) }
    expected.push(cp)
  }
  // 256-byte string
  while buf.len > 0
      decreases buf.len {
    let _ = buf.pop
  }
  for k in 0..256 { buf.push((48 + (k % 75)) as u8) }
  let s256 = it.intern(buf[..])
  check(Slice.eq(it.resolve(s256), buf[..]), "resolve 256B")
  check(it.lookup(buf[..]) == Some(s256), "lookup 256B")

  // Re-verify all stored IDs across multiple 2x rehashes + full pairwise injectivity!
  for i in 0..ids.len {
    check(Slice.eq(it.resolve(ids[i]), expected[i][..]), "resolve stable after rehash")
    check(it.lookup(expected[i][..]) == Some(ids[i]), "lookup roundtrip after rehash")
    for j in 0..ids.len {
      let id_eq = ids[i] == ids[j]
      let bytes_eq = Slice.eq(it.resolve(ids[i]), it.resolve(ids[j]))
      check(id_eq == bytes_eq, "id_a == id_b <==> resolve(id_a) == resolve(id_b)")
    }
  }

  // Verify with_capacity(0), with_capacity(1), with_capacity(1024)
  var c0 = Interner.with_capacity(0)
  var c1 = Interner.with_capacity(1)
  var c1k = Interner.with_capacity(1024)
  check(c0.is_empty and c1.is_empty and c1k.is_empty, "with_capacity empty")
  check(c0.insert(b"hello") and not c0.insert(b"hello"), "c0 insert")
  check(c1.insert(b"world") and c1.contains(b"world"), "c1 insert")
  for k in 0..1024 {
    make_ident(&buf, k as u64)
    let sym = c1k.intern(buf[..])
    check((sym.raw as usize) == k, "c1k sequential id")
  }
  check(c1k.len == 1024, "c1k len == 1024")
  ()
}

fn linear_find(xs: Vec<Vec<u8>>, b: Slice<u8>) -> usize? {
  for i in 0..xs.len {
    if Slice.eq(xs[i][..], b) {
      return Some(i)
    }
  }
  None
}

fn test_intern_model_randomized() -> Unit ! {IO, Alloc} {
  var it = Interner.new()
  var model: Vec<Vec<u8>> = Vec.new()
  var buf: Vec<u8> = Vec.new()
  var rng: u64 = 0x123456789abcdef1
  var expected_bytes: usize = 0

  for _step in 0..4000 {
    rng = lcg(rng)
    let w = (rng >> 32) % 350
    make_small_word(&buf, w)
    let want = linear_find(model, buf[..])
    let op = (rng >> 20) % 4
    if op == 0 {
      match it.lookup(buf[..]) {
        Some(sym) => check(want == Some(sym.raw as usize), "model lookup hit")
        None => check(want == None, "model lookup miss")
      }
      check(it.contains(buf[..]) == (want != None), "model contains")
    } else if op == 1 {
      let is_new = it.insert(buf[..])
      match want {
        Some(_) => check(not is_new, "model insert duplicate")
        None => {
          check(is_new, "model insert fresh")
          var cp: Vec<u8> = Vec.with_capacity(buf.len)
          for k in 0..buf.len { cp.push(buf[k]) }
          expected_bytes += buf.len
          model.push(cp)
        }
      }
    } else {
      let sym = it.intern(buf[..])
      match want {
        Some(i) => check((sym.raw as usize) == i, "model intern hit")
        None => {
          check((sym.raw as usize) == model.len, "model intern fresh")
          var cp: Vec<u8> = Vec.with_capacity(buf.len)
          for k in 0..buf.len { cp.push(buf[k]) }
          expected_bytes += buf.len
          model.push(cp)
        }
      }
      check(Slice.eq(it.resolve(sym), buf[..]), "model resolve roundtrip")
    }
    check(it.len == model.len, "model len")
    check(it.is_empty == (model.len == 0), "model is_empty")
    check(it.bytes_len == expected_bytes, "model bytes_len")
  }
  ()
}

fn test_intern_100k_stress() -> Unit ! {IO, Alloc} {
  let vocab: usize = 25000
  let ops: usize = 100000
  var it = Interner.new()
  var buf: Vec<u8> = Vec.with_capacity(32)
  var rng: u64 = 0xfeedfacecafebeef

  let t0 = clock_ns()
  // First insert all 25,000 unique symbols (triggers 13 sequential 2x rehashes: 8 -> 65536)
  for i in 0..vocab {
    make_ident(&buf, i as u64)
    let sym = it.intern(buf[..])
    check((sym.raw as usize) == i, "100k stress sequential id")
  }
  // Then perform 75,000 hot lookups / duplicate interns
  var acc: u64 = 0
  for _ in 0..(ops - vocab) {
    rng = lcg(rng)
    let id = (rng >> 32) % (vocab as u64)
    make_ident(&buf, id)
    let sym = it.intern(buf[..])
    check((sym.raw as u64) == id, "100k stress hit id")
    acc = acc +% (sym.raw as u64)
  }
  let t1 = clock_ns()
  check(it.len == vocab, "100k stress final len")
  // Spot-check resolution after all 13 rehashes
  for k in 0..250 {
    let idx: usize = k * 100
    make_ident(&buf, idx as u64)
    let sym: SymId = { raw: idx as u32 }
    check(Slice.eq(it.resolve(sym), buf[..]), "100k stress resolve")
  }
  print_kv("stress_100k_us", (t1 -% t0) / 1000)
  print_kv("stress_100k_acc", acc)
  ()
}

fn bench_intern_vs_linear_dedup() -> Unit ! {IO, Alloc} {
  // Pre-build 40,000 identifier tokens drawn from 2,000 distinct names (20x reuse)
  let vocab: usize = 2000
  let n_tokens: usize = 40000
  var tokens: Vec<Vec<u8>> = Vec.with_capacity(n_tokens)
  var buf: Vec<u8> = Vec.with_capacity(32)
  var rng: u64 = 0xabcdef0123456789
  for _ in 0..n_tokens {
    rng = lcg(rng)
    let w = (rng >> 32) % (vocab as u64)
    make_ident(&buf, w)
    var cp: Vec<u8> = Vec.with_capacity(buf.len)
    for k in 0..buf.len { cp.push(buf[k]) }
    tokens.push(cp)
  }

  // 1. std.intern.Interner deduplication (contiguous arena + pow2 hash table, 0 per-symbol alloc)
  var it = Interner.with_capacity(vocab)
  var acc_intern: u64 = 0
  let t0 = clock_ns()
  for i in 0..n_tokens {
    let sym = it.intern(tokens[i][..])
    acc_intern = acc_intern +% (sym.raw as u64)
  }
  let t1 = clock_ns()
  let ns_intern = t1 -% t0

  // 2. Linear Vec<Vec<u8>> bytes_eq deduplication (the old godelc pattern!)
  var seen: Vec<Vec<u8>> = Vec.with_capacity(vocab)
  var acc_lin: u64 = 0
  let t2 = clock_ns()
  for i in 0..n_tokens {
    let tok = tokens[i][..]
    var found: usize = seen.len
    var j: usize = 0
    while j < seen.len
        decreases seen.len - j {
      if Slice.eq(seen[j][..], tok) {
        found = j
        j = seen.len
      } else {
        j += 1
      }
    }
    if found == seen.len {
      var cp: Vec<u8> = Vec.with_capacity(tok.len)
      for k in 0..tok.len { cp.push(tok[k]) }
      seen.push(cp)
    }
    acc_lin = acc_lin +% (found as u64)
  }
  let t3 = clock_ns()
  let ns_lin = t3 -% t2

  check(it.len == seen.len, "dedup bench unique count parity")
  check(acc_intern == acc_lin, "dedup bench symbol-id checksum parity")
  let speedup_x10 = if ns_intern > 0 { (ns_lin *% 10) / ns_intern } else { 9999 }
  print_kv("bench_dedup_intern_us", ns_intern / 1000)
  print_kv("bench_dedup_linear_us", ns_lin / 1000)
  print_kv("bench_dedup_speedup_x10", speedup_x10)
  check(ns_intern *% 10 < ns_lin, "Interner must be >10x faster than linear Vec<Vec<u8>> dedup")
  ()
}

fn bench_collision_intern_vs_nested() -> Unit ! {IO, Alloc} {
  // Mirrors `cli_doc.gl::has_any_name_collision`: check 2,000 decl names against 2,000 snippet names
  let n: usize = 2000
  var a: Vec<Vec<u8>> = Vec.with_capacity(n)
  var b: Vec<Vec<u8>> = Vec.with_capacity(n)
  var buf: Vec<u8> = Vec.with_capacity(32)
  for i in 0..n {
    make_ident(&buf, i as u64)
    var ca: Vec<u8> = Vec.with_capacity(buf.len)
    for k in 0..buf.len { ca.push(buf[k]) }
    a.push(ca)
    make_ident(&buf, (i + n) as u64)
    var cb: Vec<u8> = Vec.with_capacity(buf.len)
    for k in 0..buf.len { cb.push(buf[k]) }
    b.push(cb)
  }

  let rounds: usize = 5
  var hit_intern: u64 = 0
  let t0 = clock_ns()
  for _ in 0..rounds {
    var seen = Interner.with_capacity(a.len)
    for i in 0..a.len { let _ = seen.insert(a[i][..]) }
    var hit = false
    for j in 0..b.len {
      if not hit and seen.contains(b[j][..]) { hit = true }
    }
    if hit { hit_intern += 1 }
  }
  let t1 = clock_ns()
  let ns_intern = t1 -% t0

  var hit_nested: u64 = 0
  let t2 = clock_ns()
  for _ in 0..rounds {
    var hit = false
    for i in 0..a.len {
      if not hit {
        for j in 0..b.len {
          if not hit and Slice.eq(a[i][..], b[j][..]) { hit = true }
        }
      }
    }
    if hit { hit_nested += 1 }
  }
  let t3 = clock_ns()
  let ns_nested = t3 -% t2

  check(hit_intern == hit_nested and hit_intern == 0, "collision bench parity")
  let speedup_x10 = if ns_intern > 0 { (ns_nested *% 10) / ns_intern } else { 9999 }
  print_kv("bench_collision_intern_us", ns_intern / 1000)
  print_kv("bench_collision_nested_us", ns_nested / 1000)
  print_kv("bench_collision_speedup_x10", speedup_x10)
  check(ns_intern *% 10 < ns_nested, "Interner collision check must be >10x faster than nested scan")
  ()
}

fn main() -> Unit ! {IO, Alloc} {
  test_intern_api_and_boundaries()
  test_intern_model_randomized()
  test_intern_100k_stress()
  bench_intern_vs_linear_dedup()
  bench_collision_intern_vs_nested()
  print_str("ALL_STD_INTERN_TESTS_PASS\n")
}
"""


def gate_e2e_and_bench() -> bool:
    with tempfile.TemporaryDirectory() as td:
        src_path = os.path.join(td, "test_std_intern.gl")
        bin_path = os.path.join(td, "test_std_intern")
        with open(src_path, "w", encoding="utf-8") as f:
            f.write(E2E_AND_BENCH_SRC)
        r_build = run([GODEL, "build", "--no-cache", "-o", bin_path, src_path])
        if r_build.returncode != 0:
            print("[FAIL] failed to build native e2e/bench test:")
            print(r_build.stdout + r_build.stderr)
            return False
        r_run = run([bin_path])
        if r_run.returncode != 0 or "ALL_STD_INTERN_TESTS_PASS" not in r_run.stdout:
            print(f"[FAIL] native e2e/bench failed (rc={r_run.returncode}):")
            print(r_run.stdout + r_run.stderr)
            return False
        print("[6/6] Native e2e correctness, 100k-op stress, & microbenchmarks: PASS")
        for ln in r_run.stdout.strip().splitlines():
            if ln != "ALL_STD_INTERN_TESTS_PASS":
                print(f"      {ln}")
        return True


def main() -> int:
    print(f"Running std.intern + godelc/cli/doc.gl suite with {GODEL}")
    if not gate_static():
        return 1
    if not gate_e2e_and_bench():
        return 1
    print("\nALL GATES PASSED (std.intern + godelc/cli/doc.gl)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
