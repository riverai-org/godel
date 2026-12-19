// ch07_generics_floats.typ — Chapter 7: Generics, Lawful Traits, Floating-Point Truth, and SIMD
#import "style.typ": *

#chapter-opener(
  num: 7,
  part: "Part III · Afternoon Introduction: Scaling Up",
  title: "Generics, Lawful Traits, Floating-Point Truth, and SIMD",
  subtitle: "Writing zero-overhead generic code, keeping NaN out of hash tables with proved trait laws, bounding floating-point error, and computing with hardware SIMD vectors.",
)

== 7.1 Clean Generics Checked Once at Definition

Generic data structures and functions in Gödel (`Vec<T>`, `BTreeMap<K, V>`, `fn count_equal[LawfulEq<a>][Copy<a>](...)`)
monomorphize at compile time into specialized machine code—zero heap boxing, zero virtual dispatch:

- *No `::<...>` turbofish noise & default `: Data`:* Because type names start with a capital letter, expression generics
  parse cleanly as `Vec<u8>.new()` and `BTreeMap<u64, str>.new()`. Generic parameters `<T>` default to `: Data`, and
  `impl Trait for Type { ... }` implements traits with full coherence checking.
- *Definition-site checking:* Generic bodies are typechecked once against their bracketed trait bounds (`[LawfulEq<a>]`)
  rather than deferring cryptic template errors to callers.
- *Property shrinking (`std.proptest`):* Alongside `godel prove`, `std.proptest` feeds structured random inputs to generic
  functions and shrinks any failure down to the smallest counterexample automatically.

== 7.2 Traits With Teeth—and Why `NaN` Cannot Poison Your Maps

In most languages, a trait or interface only checks method *types*: nothing stops a buggy `hash` implementation from
returning different hashes for two values that compare equal under `==`, causing hash maps to lose keys silently. Gödel's
`std.lawful` pairs operations with *machine-checked mathematical laws*:

#snippet(```godel
trait LawfulHash<T> {
  fn eq(x: T, y: T) -> bool
  fn hash(x: T) -> u64
  fn congr(x: T, y: T) -> Prop   // proved: eq(x, y) ==> hash(x) == hash(y)
}
```)

#why-box(title: "Why Raw 'f64' Is Refused as a Map or Sort Key")[
  Raw IEEE-754 floats violate container laws twice over: `NaN` looks in a mirror and testifies under oath that it has
  never met that value before (`NaN == NaN` is `false`, breaking reflexivity), while `-0.0` and `+0.0` insist they are
  equal (`-0.0 == +0.0`) despite having different bit patterns.

  Because no honest proof of `LawfulEq` or `LawfulOrd` exists for raw `f64`, trying to build a `HashMap<f64, V>` is caught
  at compile time. Instead, `std.float` provides zero-cost `FiniteF64` (statically ruling out `NaN` and `±Inf`) and
  `FiniteF64Key` (canonicalizing `-0.0` to `+0.0`), satisfying all container laws cleanly.
]

== 7.3 Three Layers of Numerical Confidence & Hardware `Simd`

Numerical, scientific, and ML workloads need full FPU throughput without silent `NaN` propagation or mysterious drift:

1. *Deterministic IEEE-754 & `<= 1 ULP` Math (`std.float`, `std.math`):* Cross-platform bit-exact `f32`/`f64` operations
   and pure-Gödel elementary functions (`exp`, `log`, `sin`, `cos`, `sqrt`) with zero C `libm` dependency—plus compensated
   summation (`kahan_sum_finite` in Listing 8) so adding 500 tiny `1e-16` increments to `1.0` does not vanish into rounding dust.
2. *Exact Dyadics & Rationals (`std.dyadic`, `std.rat`):* Every `FiniteF64` decodes losslessly into an exact binary
   fraction $m dot 2^e$, letting you verify properties like *Sterbenz's Theorem* (when $y\/2 <= x <= 2y$, floating-point
   subtraction `x - y` is 100% exact with zero rounding error).
3. *Outward-Rounded Intervals (`std.float_interval`):* `Interval { lo, hi }` rounds lower bounds toward $-infinity$ and
   upper bounds toward $+infinity$ at every operation, guaranteeing the true real-number result lies inside `[lo, hi]`.

When you want explicit data parallelism on the CPU, `std.simd` provides portable 128-bit hardware vectors (`Simd<4, f32>`,
`Simd<2, f64>`, `Simd<4, u32>`, `Simd<16, u8>`). In `dot_f32x4_aligned` below, `Simd.fmla_f32` compiles straight to
single-instruction hardware fused multiply-accumulate (`fmla.4s` on ARM64 / `vfmadd` on x86_64):

#code-listing(
  file: "examples/ch07_numerics_simd.gl",
  title: "LawfulEq generics, exact Dyadic Sterbenz check, Interval enclosures, SIMD fmla, and Kahan sum",
  status: "verified · canonical",
)
