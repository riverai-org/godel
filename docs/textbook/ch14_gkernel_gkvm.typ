// ch14_gkernel_gkvm.typ — Chapter 14: Inside gkernel, gkvm, and Zero-Axiom Native Reflection
#import "style.typ": *

#chapter-opener(
  num: 14,
  part: "Part VI · Under the Hood & Horizon",
  title: "Inside gkernel, gkvm, and Zero-Axiom Native Reflection",
  subtitle: "How Gödel verifies proofs in milliseconds without trusting its own solvers—using 32-bit hash-consed handles, lazy bytecode closures, and machine-decoded native reflection.",
)

== 14.1 Separating Proof Search From Proof Checking

A modern verification engine contains tens of thousands of lines of clever heuristics: linear-integer solvers, e-graphs,
bit-vector simplifiers, and loop-invariant synthesizers. If a subtle bug crept into one of those heuristics, could it
accidentally mark a buggy program `[PROVED]`?

No—because Gödel strictly separates *finding* a proof from *checking* it. Every solver in the compiler is treated as an
untrusted search engine that must emit an explicit proof certificate in the Calculus of Inductive Constructions (CIC).
That certificate is handed to *`gkernel`*, a tiny, self-contained referee with zero knowledge of compiler passes or SMT
heuristics. If a solver ever hallucinates a step, `gkernel` rejects the proof term at the gate.

== 14.2 32-Bit Asymmetric Handles, Hash-Consing, & `gkvm` Closures

Checking dependent types at bare-metal speed is fundamentally a data-layout problem. Pointer-heavy syntax trees scatter
nodes across cache lines and spend most of their time chasing pointers. `gkernel` replaces all heap pointers with a
single 4-byte `u32` handle indexing flat, deduplicated 12-byte `Rec3 { a: u32, b: u32, c: u32 }` tables:

#arch-figure(caption: "Asymmetric 32-bit term handle in gkernel: giving function application bit 30 == 1 packs 1.07 billion application nodes per arena tier into 4 bytes.")[
  #book-table(
    columns: (auto, auto, auto, 1fr, auto),
    headers: ("Handle Shape", "Bit 31", "Bit 30", "Low Bits Layout", "Capacity / Tier"),
    [*Wide (`App`)*], [`tier`], [`1`], [`bits 29..0`: application node index], [$2^(30)$ = 1.07B apps],
    [*Narrow (other 9 tags)*], [`tier`], [`0`], [`bits 29..26`: tag · `bits 25..0`: index], [$2^(26)$ = 67.1M / tag],
  )
]

Three layout tricks make this representation fly:
1. *1-Cycle Structural Equality:* Every formula is *hash-consed* on creation via 128-bit SIMD SwissTables—so two
   million-node expressions are structurally identical if and only if their 32-bit `u32` handles are equal (`h1 == h2`).
2. *$O(1)$ Closed-Subtree Skips & Arena Reset:* A parallel bitmask tracks whether each term contains any free variables
   or universe parameters, letting substitution skip closed subtrees in $O(1)$. Tier `0` holds persistent library
   declarations, while Tier `1` holds scratch terms for the current obligation and resets in $O(1)$ by rewinding a watermark.
3. *`gkvm` Call-by-Need Closures + Lazy DAG Read-Back:* Naive proof reduction rebuilds and re-hashes syntax trees on every
   function call. `gkvm` compiles proof functions to compact bytecode evaluated over linked closure environments (`env_lookup`
   in Listing 16), turning $beta$-reduction into an $O(1)$ integer push—while lazy read-back memoization preserves shared
   subgraphs, checking large proofs *`2.4×` faster than Lean's C++ kernel in one quarter of the RAM*.

== 14.3 Multicore Work-Stealing & Zero-Axiom Native Reflection

To keep `godel prove` interactive as projects grow to thousands of obligations, two engines work in tandem:
- *Cache-Local Multicore Proving:* Independent obligations are compacted into L1-cache-sized mini-arenas and distributed
  across worker threads via guided work-stealing, delivering near-linear multicore speedups with deterministic output order.
- *W^X Verified Native Reflection (`75×–19,000×` speedup, `0` axioms):* Exhaustively checking a hardware S-box, bit-twiddle,
  or finite domain over up to $2^(20)$ states inside an interpreter takes millions of steps. Other systems add an
  unverified `native_decide` axiom that blindly trusts the compiler—creating a soundness backdoor. `gkernel` closes that
  gap completely: it compiles the finite check to position-independent machine words alongside a simulation certificate,
  *decodes the raw `u32` machine instructions inside the kernel itself* to prove zero syscalls, zero memory stores,
  bounded loop fuel, and exact semantic equivalence, and executes the verified `W^X` page in `6.7 ns` with **zero axioms**:

#arch-figure(caption: "Verified Native Reflection inside gkernel: emitted machine instructions are decoded and proved equivalent before W^X execution—achieving native speed with zero added axioms.")[
  #diag-node(
    "1. Finite / Bitvector Checker IR (up to 2^20 states)",
    "Simple mathematical reference evaluator eval_rprog(prog, input) -> bool",
    fill-col: c-indigo-soft,
    border-col: c-indigo,
    title-col: c-indigo,
  )
  #diag-arrow([emits position-independent machine words + step-by-step simulation certificate])
  #diag-node(
    "2. In-Kernel Instruction Decoder & Certifier",
    "Decodes raw u32 words: proves 0 syscalls, 0 stores, bounded fuel, & exact semantic match",
    fill-col: c-plum-soft,
    border-col: c-plum,
    title-col: c-plum,
  )
  #diag-arrow([executes read/exec W^X page (6.7 ns call) -> up to 19,000x faster, 0 axioms])
  #diag-node(
    "3. Self-Proved Toolchain & External Kernel Cross-Check",
    "100% of godelc & gkernel proved Div-free and exported to independent CIC checkers",
    fill-col: c-teal-soft,
    border-col: c-teal,
    title-col: c-teal,
  )
]

Even better, the Gödel compiler and `gkernel` are written in Gödel and proved in Gödel—with *zero* `! Div` functions
anywhere in the compiler or kernel (guaranteeing compilation and proof checking always terminate), operational bisimulation
proofs across optimization and code generation, and `--export-cic` proof export so tiny third-party CIC checkers can
audit Gödel's theorems independently with zero circular trust.

#code-listing(
  file: "examples/ch14_gkernel_handles.gl",
  title: "Bitwise model of gkernel's 32-bit narrow/wide handles and gkvm closure lookup",
  status: "13/13 obligations proved",
  proved: true,
)
