// ch04_ownership.typ — Chapter 4: Memory Without Garbage Collection or Lifetimes
#import "style.typ": *

#chapter-opener(
  num: 4,
  part: "Part II · Afternoon Introduction: Memory, Effects & Proofs",
  title: "Memory Without Garbage Collection or Lifetimes",
  subtitle: "Deterministic memory reclamation with zero GC pauses and zero <'a> annotations—plus true linear types for protocols you cannot leave half-finished.",
)

== 4.1 Escaping the Choice Between GC Pauses and `<'a>` Soup

Every systems programmer eventually bumps into the same dilemma: *who frees heap memory, and when?*
- *Garbage-collected languages* (Go, Java, Python) free memory in the background, trading away predictable tail latency
  and low memory overhead.
- *First-class reference languages* (Rust) free memory deterministically, but the moment you put a borrowed reference
  inside a struct or return one from a helper, lifetime parameters (`struct Frame<'buf, 'hdr>`) propagate across every
  type and trait in sight.

Gödel reclaims heap memory deterministically at the exact instant its owner finishes using it—with *zero* garbage
collector and *zero* `<'a>` lifetime annotations anywhere in the language. The key insight is simple: *every heap value
has a single owner, and borrowed views flow inward into function calls rather than outward into long-lived structs.*
(When a struct needs to refer to part of a buffer or graph, you store a zero-cost `PSpan { start, end_pos }` offset pair
or a typed 32-bit `Id<T>` index—which never dangles even if the buffer reallocates.)

=== Three Parameter Modes: Read, `mut`, and `own`

Each function parameter states how it treats its argument:

#book-table(
  columns: (auto, auto, auto, 1fr),
  headers: ("Mode", "Parameter", "Call Site", "What Happens"),
  [*Read* *(default)*], [`frames: Vec<u32>`], [`sum_bytes(batch)`], [Borrows `batch` read-only for the call; caller still owns `batch` afterward.],
  [*Mutable loan*], [`mut frames: Vec<u32>`], [`pad_frames(&batch, 24)`], [Mutates `batch` in place; contracts can relate final state to `old(frames)`.],
  [*Move ownership*], [`own frames: Vec<u32>`], [`cap_jumbo_frames(batch, 1500)`], [Transfers ownership into the callee; `batch` cannot be used again by the caller.],
)

Notice why `&batch` at the call site is so pleasant to read in code review: because read borrows require no sigil at all
(`sum_bytes(batch)`—and `[T; N]` arrays, `Vec<T>`, and bracket literals auto-borrow directly as read-only `Slice<T>`
without `[..]`), seeing `&` *always* means *"this call mutates `batch` in place."*

== 4.2 Pure Functional Signatures That Mutate In Place

Look at `cap_jumbo_frames(own frames: Vec<u32>, mtu: u32) -> Vec<u32>` in Listing 4. To its caller—and to `godel prove`—it
behaves like a clean mathematical function from an input vector to a capped output vector. Under the hood, because
`frames` enters as a single-owner `own` value, `cur[i] = mtu` overwrites the existing heap allocation *directly in place*
with zero copies and zero `malloc`/`free` traffic. You get functional clarity and C-style in-place speed at the same time.

== 4.3 True `linear` Types: Obligations You Cannot Quietly Drop

Standard ownership in languages like Rust is *affine* ("use at most once"): if a function hits an early `return` or `Err?`,
local values are silently dropped. For a `Vec<u8>`, automatic cleanup is exactly what you want. For an in-flight OS
`io_uring` buffer, a multi-GPU stream launch, or a network card's receive-ring slot, silently walking away is fatal:
checking out of a hotel room while a DMA controller is still in the shower does not stop the front desk from handing that
memory address to the next packet.

Marking a type `linear struct` (or `linear enum`) upgrades ownership from *at most once* to *exactly once*:
- A `linear` value cannot be copied and *cannot go out of scope unconsumed* on any `if`/`else` branch, `match` arm, or
  early `?` return.
- Every path through the function must explicitly pass the linear token to a finishing operation (such as `deliver_valid`
  or `recycle_corrupt` on `DmaLease` in Listing 4) or return it to the caller.

Try deleting `ring.recycle_corrupt(lease)` in the `else` branch of `handle_packet` below: the compiler immediately flags
the leaked DMA slot by name before a binary can ever be built.

#code-listing(
  file: "examples/ch04_ownership_linear.gl",
  title: "Read/mut/own parameter modes, zero-copy in-place updates, and a linear NIC DmaLease",
  status: "verified · canonical",
)
