// ch06_proofs.typ — Chapter 6: Specifications, proof { ... }, and Protocol Invariants
#import "style.typ": *

#chapter-opener(
  num: 6,
  part: "Part II · Afternoon Introduction: Memory, Effects & Proofs",
  title: "Specifications, proof { ... }, and Protocol Invariants",
  subtitle: "Proving everyday loops and byte writers automatically—and guiding the prover in plain Gödel syntax when your algorithm takes a mathematical shortcut.",
)

== 6.1 Everyday Proofs Need Zero `proof` Blocks

Newcomers often worry that formal verification means writing twenty lines of Greek symbols for every five lines of code.
In practice, the vast majority of systems obligations—bounds checks, integer ranges, loop invariants (often inferred
automatically by the compiler's Houdini engines), and packet-framing writes—are proved *100% automatically* from four
plain clauses (and during top-down prototyping, `sorry` lets `godel check`/`test` proceed while `godel prove` and
`godel lint --strict` reject any unfinished `sorry`):

- *`requires P`* — what callers must guarantee on entry.
- *`ensures Q`* — what the function guarantees on exit (`result` is the return value; `old(x)` is the entry snapshot of
  a `mut` parameter; `A ==> B` reads *"if `A`, then `B`"*).
- *`invariant I`* — what holds entering a `while`/`for` loop and at the end of every iteration.
- *`decreases M`* — a non-negative integer expression (such as `hi - lo`) that strictly shrinks on every iteration,
  proving the loop cannot spin forever.

Look at `binary_search` and `write_u16_be` in Listing 6. Without a single `proof { ... }` hint:
1. `binary_search` is proved across the *entire 64-bit `usize` address space*—guaranteeing `lo + (hi - lo) / 2` never
   overflows, `xs[mid]` never steps out of bounds, the loop always terminates, and whenever `Some(idx)` is returned,
   `xs[idx] == key` genuinely holds.
2. `write_u16_be` uses a quantified framing postcondition (`forall (j: usize) => ...`) to prove not only that bytes
   `off` and `off + 1` are written safely, but that *every other byte in the packet buffer is guaranteed untouched*.

#code-listing(
  file: "examples/ch06_bsearch_verified.gl",
  title: "64-bit exact binary search, quantified byte-slice framing, and bounded ring advance",
  status: "20/20 obligations proved",
  proved: true,
)

== 6.2 Ghost `spec fn` Definitions and Controlled `reveal`

What when an optimization relies on a genuine mathematical identity—such as replacing an $O(n)$ loop summing $0 + 1 + dots.c + n$
with the $O(1)$ Gauss formula `n * (n + 1) / 2`? First, write the obvious reference definition as a `spec fn`:

#snippet(```godel
spec fn sum_to(n: Nat) -> Nat {
  if n == 0 { 0 } else { n + sum_to(n - 1) }
}
```)

A `spec fn` operates on unbounded mathematical types like `Nat`, exists purely for verification, and compiles to *zero*
bytes in your executable.

#proof-box(title: "Why Recursive Specs Unfold One Step at a Time ('reveal')")[
  In traditional SMT-based tools, recursive specification definitions can trigger runaway quantifier-instantiation loops
  that make build times erratic. In Gödel, recursive `spec fn`s evaluate automatically on concrete constants (`sum_to(10)`),
  and unfold *exactly one step* on symbolic variables whenever you write `reveal sum_to`. Verification stays fast,
  local, and rock-steady.
]

== 6.3 The Two-Way `proof { ... }` Firewall and Inductive Protocols

When the prover needs a nudge—applying an inductive `theorem`, checking polynomial algebra (`calc { ... = by ring }`), or
reasoning about bit-twiddles (`by bits`)—you place those steps inside `proof { ... }`:

#book-table(
  columns: (auto, 1fr),
  headers: ("Construct Inside proof { ... }", "What It Does"),
  [`reveal f`], [Unfolds recursive `spec fn f` by one step in the current scope.],
  [`lemma_name(x, y)`], [Invokes an already-proved `theorem` or `lemma` just like an ordinary function call.],
  [`assert P by { ... }`], [Proves stepping-stone fact `P` locally inside `{ ... }`, then adds `P` to known facts.],
  [`if` / `match`], [Splits a proof by cases (e.g., `n == 0` base case vs. `n - 1` inductive step, or enum variants).],
  [`calc { a == b = by ring }`], [Discharges polynomial identities (`by ring`), bitwise identities (`by bits`), or equality chains.],
)

`proof { ... }` is a strict *two-way firewall*: proof blocks cannot mutate runtime variables or perform I/O (so erasing
every `proof` block leaves runtime behavior completely unchanged), and runtime code cannot call `spec fn`s or `theorem`s
by mistake. At the bottom of Listing 7, `inductive SealedStep` goes one step further—modeling multi-step state-machine
transitions in `Prop` and proving by pattern matching that an airlock controller can *never* reach `OuterOpen` from a
sealed cycle:

#code-listing(
  file: "examples/ch06_blackboard_proofs.gl",
  title: "Proving O(1) Gauss summation, polynomial calc, and inductive state-machine safety",
  status: "11/11 obligations proved",
  proved: true,
)
