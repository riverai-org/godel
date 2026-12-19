// ch01_philosophy.typ — Chapter 1: Hello, Gödel — Code You Can Both Run and Prove
#import "style.typ": *

#chapter-opener(
  num: 1,
  part: "Part I · Afternoon Introduction: Foundations",
  title: "Hello, Gödel — Code You Can Both Run and Prove",
  subtitle: "Writing your first functions, reading signatures, and watching the compiler catch a twenty-year-old bug before a single test runs.",
)

== 1.1 Four Lines, Zero Ceremony

Gödel source files end in `.gl`. Here is a complete, runnable program:

#snippet(```godel
fn main() ! IO {
  let target = "silicon"
  println(f"Hello, {target}!")
}
```)

Even in four lines, you can already see the personality of the language:

1. *Readable, semicolon-free blocks:* `let` binds an immutable value (`var` introduces a mutable variable), types are
   inferred whenever they are clear from context, and newlines separate statements cleanly without trailing punctuation.
2. *Built-in format strings:* `f"Hello, {target}!"` reads `target` directly from the surrounding scope—no positional
   `%s` placeholders to count on your fingers.
3. *Honest signatures (`! IO`):* Notice `! IO` after `fn main()`. In Gödel, a function *without* a `!` annotation is a
   pure, deterministic calculation: it cannot touch disk, open a network socket, allocate on the heap, or loop forever.
   Writing `! IO` states plainly on the front door that `main` talks to the outside world.

A single static binary—`godel`—compiles, tests, formats, lints, and verifies single files, while `gbuild` builds multi-package `build.gl` workspaces with Go-style target labels:

```cli
godel run   hello.gl               -- compile in memory and run immediately
godel test  hello.gl               -- run built-in test "..." { ... } blocks
godel prove hello.gl               -- mathematically verify contracts (or produce a counterexample)
godel build hello.gl -o app        -- emit a standalone native executable
gbuild      pkg/storage:kvstore    -- hermetic workspace build over build.gl manifests
```

== 1.2 Turning Wishful Comments Into Checked Contracts

Every codebase has comments like `// Caller MUST ensure lo <= hi` sitting peacefully above a function that three
callers violate in production. In Gödel, preconditions (`requires`) and postconditions (`ensures`) sit directly between
a function's return type and its opening `{`. Inside an `ensures` clause, `result` names the value being returned.

Suppose we need two small helpers on 32-bit unsigned integers (`u32`, which spans `0` through `4_294_967_295`):
- `clamp(x, lo, hi)` keeps `x` inside `[lo, hi]`.
- `midpoint(lo, hi)` computes the index halfway between `lo` and `hi`—the first line of every binary search.

Let's write a plausible first draft containing two classic mistakes—a copy-paste slip in `clamp`, and `(lo + hi) / 2` in
`midpoint`—and hand it to `godel prove`:

#compare-code(
  left-title: "A Plausible First Draft (draft.gl)",
  right-title: "Running 'godel prove draft.gl'",
  ```godel
  fn clamp(x: u32, lo: u32, hi: u32) -> u32
    requires lo <= hi
    ensures lo <= result and result <= hi
  {
    if x < lo { lo }
    else if x > hi { x }   // oops: meant hi
    else { x }
  }

  fn midpoint(lo: u32, hi: u32) -> u32
    requires lo <= hi
  {
    (lo + hi) / 2          // looks innocent...
  }
  ```,
  ```cli
  $ godel prove draft.gl
  [REFUTED] clamp (0 ms)
    counterexample for 'ensures':
      { x = 1, lo = 0, hi = 0 }

  [REFUTED] midpoint (0 ms)
    counterexample for 'range.add':
      { lo = 2147483648, hi = 2147483648 }
  ```,
)

Look closely at the second failure. We did not even write an `ensures` clause on `midpoint`, yet in under a millisecond
the compiler handed back `{ lo = 2_147_483_648, hi = 2_147_483_648 }`. Adding those two `u32` values produces
`4_294_967_296`—one past the 32-bit ceiling. That exact `(lo + hi) / 2` overflow lived undetected in standard-library
binary searches for nearly twenty years because nobody's unit test allocated a two-billion-element array.

Writing unit tests for code you just wrote is a lot like hiding Easter eggs for yourself in your own apartment: you are
remarkably good at finding the ones you placed on the kitchen counter, and deeply unlikely to check behind the water
heater. `godel prove` checks behind the water heater first—hunting for concrete counterexamples across all $2^(64)$ input
pairs, and when none exist, proving the implementation mathematically for *every* legal input.

== 1.3 Proving All Three Helpers—and Why Proofs Unlock Speed

Computing the span first via `lo + (hi - lo) / 2` fixes `midpoint`: since `lo <= hi`, `hi - lo` cannot underflow below
zero, and adding half that span back to `lo` can never exceed `hi`. Listing 1 pairs `clamp` and `midpoint` with a third
everyday systems helper—rounding a byte count up to a 4 KiB page boundary (`align_4k`):

#code-listing(
  file: "examples/ch01_clamp.gl",
  title: "Clamping, overflow-safe midpoints, and 4 KiB page alignment—tested and proved",
  status: "10/10 obligations proved",
  proved: true,
)

Three details in Listing 1 will serve you throughout the rest of the book:

- *Blocks are expressions:* In `clamp`, `if x < lo { lo } else ...` evaluates directly to the chosen branch. You only
  write `return` when exiting a function early.
- *Specifications use unbounded math:* Look at `2 * result <= lo + hi` on `midpoint` and `result < bytes + 4096` on
  `align_4k`. Even when `lo + hi` would overflow a 32-bit CPU register at runtime, arithmetic inside `requires` and
  `ensures` is evaluated over exact, unbounded mathematical integers—so your specification itself can never wrap around
  and lie to you.
- *Co-located `test` blocks:* `godel test` runs `test "..." { ... }` blocks natively using zero-import prelude assertions (`assert_eq`, `assert_ne`, `assert_ok`, `assert_err`), while `godel build` strips them out of production binaries automatically.

#why-box(title: "Why Proving Safety Also Makes Binaries Faster")[
  Unverified languages force an uncomfortable trade-off: C omits overflow and bounds checks at the cost of silent memory
  corruption, while safe languages emit extra conditional branches on hot paths. Gödel checks arithmetic and indexing by
  default—and once `godel prove` verifies that an operation *cannot* overflow or step out of bounds, `godel build --release --unchecked`
  elides those runtime trap branches with mathematical certainty. Across the 500-program *Suite500* CPU benchmark suite
  (`500/500` bit-exact checksum parity vs. Peak-LTO C17 Clang), `--release --unchecked` beats Clang on *both* **ARM64
  Neoverse-V2 (`1.0676×`)** and **`x86_64` AMD Zen 4 (`1.0759×`)** (Chapter 13).
]

#pitfall-box(title: "Three Quick Landmarks If You Come From Rust, C, or Python")[
  1. *Words for logic, symbols for bits:* Boolean logic uses `and`, `or`, `not` (short-circuiting), leaving `&`, `|`,
     `^`, `~`, `<<`, `>>` exclusively for bitwise operations—eliminating C's classic `&` vs. `&&` precedence traps.
  2. *Standard `==` and `=`:* `==` and `!=` compare values; `=` binds or assigns (`count = count + 1` or `count += 1`).
  3. *Semicolon-free lines:* Newlines end statements cleanly; multi-line chains continue naturally when the next line starts with `.`.
]
