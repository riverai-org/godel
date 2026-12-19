// Flagship preset examples for the Godel Client-Side WebAssembly Playground (Precision Variant-1 `.gl`).

export const PRESETS = [
  {
    id: "bsearch",
    title: "1. Verified Binary Search (10/10 obligations in gkernel)",
    defaultMode: "prove",
    badge: "PROVED",
    description:
      "Bounds-checked, overflow-free, terminating binary search over a slice. Every loop invariant, decrease measure, midpoint overflow guard, slice access, and postcondition is proved and checked in-process by gkernel.",
    code: `module playground.bsearch
import std.slice

fn bsearch(xs: Slice<u32>, key: u32) -> usize
  requires bounded: xs.len <= 1000000
  ensures in_range: result <= xs.len
{
  var lo: usize = 0
  var hi: usize = xs.len
  while lo < hi
    invariant lo_le_hi: lo <= hi
    invariant hi_le_len: hi <= xs.len
    decreases hi - lo
  {
    let mid: usize = lo + (hi - lo) / 2
    let v: u32 = xs[mid]
    if v < key { lo = mid + 1 } else { hi = mid }
  }
  lo
}
`,
  },
  {
    id: "fast_sum",
    title: "2. Closed-Form Gauss Sum (Induction + Lemma)",
    defaultMode: "prove",
    badge: "PROVED",
    description:
      "Recursive mathematical specification `sum_to`, inductive lemma `sum_formula` using `reveal` and `assert`, and O(1) `fast_sum` calling `ghost sum_formula(n)` (erased at runtime!).",
    code: `module playground.fast_sum

spec fn sum_to(n: Nat) -> Nat
  decreases n
{
  if n == 0 { 0 } else { n + sum_to(n - 1) }
}

lemma sum_formula(n: Nat)
  ensures eq: 2 * sum_to(n) == n * (n + 1)
  decreases n
{
  reveal sum_to
  if n == 0 { () } else {
    sum_formula(n - 1)
    assert ring_step: (n - 1) * ((n - 1) + 1) + 2 * n == n * (n + 1)
  }
}

fn fast_sum(n: u64) -> u64
  requires small: n <= 1000000
  ensures exact: result == sum_to(n)
{
  ghost sum_formula(n)
  n * (n + 1) / 2
}

fn double_inc(x: u32) -> u32
  requires room: x <= 1000
  ensures out: result == 2 * x + 1
{
  2 * x + 1
}
`,
  },
  {
    id: "bug_postcond",
    title: "3. Broken Postcondition (Live Counterexample)",
    defaultMode: "prove",
    badge: "COUNTEREXAMPLE",
    description:
      "Deliberately buggy `clamp_max_bug`: returns `x` instead of `hi` when `x > hi`. Godel immediately refutes `ensures.le_hi` with concrete counterexample `{ x = 1, hi = 0 }`. Try swapping `{ x } else { hi }` to `{ hi } else { x }` and hit Prove!",
    code: `module playground.bug_postcond

// Bug: returns x instead of hi when x > hi!
// Fix: change \`if x > hi { x } else { hi }\` to \`if x > hi { hi } else { x }\`
fn clamp_max_bug(x: u32, hi: u32) -> u32
  ensures le_hi: result <= hi
{
  if x > hi { x } else { hi }
}
`,
  },
  {
    id: "ownership",
    title: "4. Linear Ownership & Use-After-Move Error",
    defaultMode: "check",
    badge: "OWNERSHIP",
    description:
      "Godel enforces linear ownership and move exclusivity without a garbage collector. Moving `s` twice produces a unified rustc-style multi-span diagnostic.",
    code: `module playground.ownership

struct Secret: Data {
  key: Vec<u8>
}

fn consume(own s: Secret) -> usize = s.key.len

fn bad_use_after_move(own s: Secret) -> usize {
  let a = consume(s)
  let b = consume(s)
  a + b
}
`,
  },
  {
    id: "swar_pack",
    title: "5. SWAR Bitvector & Karatsuba Proof (pack_u16_be)",
    defaultMode: "prove",
    badge: "BITVECTOR",
    description:
      "Bitvector shift/mask round-trip proofs (`pack_u16_be`, `unpack_hi_u8`, `unpack_lo_u8`), algebraic `calc` block for Karatsuba multiplication, and existential witness proof (`by exists n`).",
    code: `module playground.swar_pack

fn pack_u16_be(hi: u8, lo: u8) -> u16
  ensures exact: result == (hi as u16) * 256 + (lo as u16)
{
  ((hi as u16) << 8) | (lo as u16)
}

fn unpack_hi_u8(w: u16) -> u8
  ensures exact: result == w / 256
{
  (w >> 8).trunc(u8)
}

fn unpack_lo_u8(w: u16) -> u8
  ensures exact: result == w % 256
{
  (w & 255).trunc(u8)
}

lemma karatsuba_step(a: Int, b: Int, c: Int, d: Int, radix: Int, z0: Int, z1: Int, z2: Int)
  requires h0: z0 == b * d
  requires h2: z2 == a * c
  requires h1: z1 == (a + b) * (c + d)
  ensures eq: (a * radix + b) * (c * radix + d) == z2 * (radix * radix) + (z1 - z2 - z0) * radix + z0
{
  calc {
    (a * radix + b) * (c * radix + d) = (a * c) * (radix * radix) + (a * d + b * c) * radix + b * d by auto
    (a * c) * (radix * radix) + (a * d + b * c) * radix + b * d = z2 * (radix * radix) + (z1 - z2 - z0) * radix + z0 by auto
  }
}

lemma has_even_double(n: Nat)
  ensures ex: exists (k: Nat) => 2 * k == 2 * n
{
  by exists n
}
`,
  },
];
