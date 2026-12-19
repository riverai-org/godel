// ch03_data.typ — Chapter 3: Structs, Enums, Pattern Matching, and Error Handling
#import "style.typ": *

#chapter-opener(
  num: 3,
  part: "Part I · Afternoon Introduction: Foundations",
  title: "Structs, Enums, Pattern Matching, and Error Handling",
  subtitle: "Making illegal states unrepresentable, matching nested trees cleanly, propagating errors with ?, and letting deriving eliminate boilerplate.",
)

== 3.1 Modeling Domain Data With `struct` and `enum`

Returning `-1` on failure and trusting every caller until retirement to check `< 0` has kept incident-response teams
well caffeinated since 1972. Good domain types prevent invalid states from existing in the first place, using two core
building blocks:

- *`struct` (product types):* Groups named fields together, such as `PortRange { lo: u16, hi: u16 }` in Listing 3. Fields
  may declare defaults (`retries: u32 = 3u32`) and construct with `Opts { trace: true, .. }`, update selected fields via
  spread syntax `{ ...r, lo: 80 }`, and attach a checked data invariant right inside the declaration
  (`invariant ordered: lo <= hi`). Every site that constructs a `PortRange` must satisfy `lo <= hi`, while the struct's
  runtime memory footprint stays a plain 4-byte pair of `u16`s.
- *`enum` (tagged sum types):* Represents a value that takes *one of several shapes*, with capitalized (`PascalCase`)
  variants—such as `Lit(n: u32)`, `Var(slot: u8)`, `Add(lhs: Expr, rhs: Expr)`, and `Mul(lhs: Expr, rhs: Expr)`. Notice
  that recursive `enum` trees require no manual `Box<Expr>` noise: the compiler manages child storage automatically (and
  for large ASTs or IRs, Chapter 9 shows how `[pub] graph Name { ... }` flattens nodes into cache-friendly columnar arenas).

=== Attaching Methods & Traits With `impl` and Dot-Method Syntax

Any type defines inherent methods inside `impl Type { ... }` (`impl Expr { fn simplify_top(own self) -> Expr { ... } }`)
and implements traits via `impl Trait for Type { ... }`. Idiomatic Gödel 2.0 always calls methods with *dot-method syntax*
on the receiver (`x.clone()`, `m.get(k)`, `s.is_empty`, `e.simplify_top`) rather than static `Type.fn(x, ...)` calls,
reserving `Type.fn(...)` for constructors such as `Vec<u8>.new()`. Zero-argument methods omit empty `()`, so properties
like `slice.len`, `s.is_empty`, and `e.simplify_top` read without visual clutter.

== 3.2 Exhaustive `match`, `if let`, `while let`, and `is`

`match target { ... }` inspects an enum, integer, byte slice, or tuple from top to bottom and refuses to compile if any
possible case is missing. Four features keep real-world pattern matching compact:

1. *Deep destructuring:* Match nested trees in one step—look at `Add(Lit(0), rhs)` in Listing 3 simplifying $0 + e arrow.r e$
   directly without nested `if` chains.
2. *Or-patterns (`|`)*: Fold symmetric cases into a single arm (`Add(Lit(0), rhs) | Add(rhs, Lit(0)) => rhs` and
   `Mul(Lit(0), _) | Mul(_, Lit(0)) => Lit(0)`).
3. *Pure `if` guards:* Attach side conditions (`n if n > 1024 => ...`). Guards must be pure and read-only so evaluating a
   `false` guard can never mutate program state behind your back.
4. *Zero-copy string & slice patterns:* Match a `Slice<u8>` directly against `"GET" | "HEAD"` without allocating a string.

When you only care about one shape, skip a multi-arm `match` entirely with `if let`, `while let`, or the boolean pattern
predicate `is` (`if expr is Lit(_) { ... }`, `if let Some(n) = maybe_n { ... }`, `while let Some(item) = stack.pop { ... }`).

== 3.3 Optional Values (`T?`), `?.` / `?:`, `Result<T, E>`, and Postfix `?`

Gödel has neither `null` pointers nor hidden stack-unwinding exceptions. Any function that can come up empty or reject
malformed input says so in its return type:

- *Optional values (`T?`), chaining (`?.`), Elvis (`?:`), and `let ... else`:* `T?` is shorthand for `Option<T>` (`Some(v)`
  or `None`). Chain through nested optional fields with `?.`, supply a lazy fallback with `?:` (never `??`, which applies
  postfix `?` twice to `T??`), or unwrap with an early-exit `let ... else`:

#snippet(```godel
fn effective_port(cfg: ServerCfg?) -> u16 = cfg?.endpoint?.port ?: 8080u16

fn sum_pair(a: u32?, b: u32?) -> u32? {
  let Some(x) = a else { return None }
  let Some(y) = b else { return None }
  Some(x +% y)
}
```)

- *Structured errors (`Result<T, E>`):* Carries either `Ok(value)` or `Err(error)`.
- *Early propagation (`?`):* Appending `?` to a `T?` or `Result<T, E>` unwraps the success value—or returns `None` /
  `Err(e)` from the enclosing function on the spot. Pairing `.ok_or(...)` with checked arithmetic (`*?`, `+?`) and `?` in
  `parse_port` (Listing 3) validates digits, catches 32-bit overflow, and enforces `PortRange` bounds in ten clean lines.

== 3.4 Generating Tree & Container Boilerplate With `deriving(...)`

Adding `deriving(...)` to a `struct` or `enum` synthesizes verified trait implementations automatically:
- *`Copy`, `Eq`, `Ord`, `Hash`, `Clone`, `Default`, `Show`, `ShowTo`, `WireCodec`:* Bitwise copyability, structural
  equality, total ordering, hashing, deep cloning (with a built-in proof that `x.clone() == x`), zero-boilerplate defaults,
  `{val:?}` debug formatting, zero-alloc streaming display, and binary serialization (`Wire.to_bytes` / `Wire.from_bytes`).
- *`Traverse` on recursive `enum`s:* Synthesizes `fold_children` and `map_children`. In `simplify` (Listing 3),
  `e.map_children(child => simplify(child))` recursively simplifies every child subtree first—whether `e` is `Add`, `Mul`,
  or ten new operator variants you add next month—leaving `simplify_top` to focus solely on the algebraic rewrite rules.

#code-listing(
  file: "examples/ch03_data_deriving.gl",
  title: "Algebraic expression simplifier with deriving(Traverse), PortRange invariant, and ? propagation",
  status: "verified · canonical",
)
