// ch09_stdlib_parse_search.typ — Chapter 9: Deep Dive I — Parsing, Search & Traffic Shaping With std.*
#import "style.typ": *

#chapter-opener(
  num: 9,
  part: "Part IV · Deep Dive: Solving Tough Problems With std.*",
  title: "Zero-Copy Parsing, SIMD Search, and Traffic Shaping",
  subtitle: "Putting the afternoon core to work: solving hostile-input parsing, multi-gigabyte log search, and nanosecond rate limiting with Gödel's standard library.",
)

Reference manuals usually present a standard library alphabetically, which is roughly as helpful for building real
systems as learning cabinetmaking by reading a screw catalog. Instead, Chapters 9 and 10 introduce Gödel's `std.*`
modules by solving *four concrete backend problems* where naive code allocates excessively, hangs on malformed inputs,
corrupts storage under power loss, or leaks timing side channels.

== 9.1 Organizing Memory Without Pointer Soup

Before tackling text and network streams, three foundational idioms in `std.*` shape almost every large Gödel codebase:

- *Declarative Columnar Graphs (`[pub] graph Name { ... }`, `std.graph`, `std.idx`):* Rather than weaving heap pointers
  across ASTs, IRs, or cyclic graphs, declare a `[pub] graph Name { ... }` block (with zero manual imports) or contiguous
  `IndexVec<Tag, T>` tables. Every node flattens to a 4-byte `Ref<T>` handle with $O(1)$ bulk drop and never dangles on
  growth; `@[unique]` hash-conses structurally equal nodes; `@[columnar]` stores fields in contiguous SoA SIMD slices
  (`g.col_Cand_weight().sum()`); `@[indexed(name)]` maintains an $O(1)$ secondary lookup; `Sym` interns strings (`g.sym("main")`);
  `Column<T, V>` / `BitColumn<T>` attach derived node attributes; and `g.checkpoint()` / `g.rollback(snap)` rewind all
  tables in $O(Delta)$:

#snippet(```godel
graph MiniIr {
  @[unique]        enum Ty { TyInt, TyArr(elem: Ty) }
  @[columnar]      struct Cand { weight: u64, vreg: u32 }
  @[indexed(name)] struct SymDef { name: Sym, ty: u32 }
}
```)

- *`std.seq` Pipelines, Zero-Alloc `Lookup<k, q>`, & Inline Containers (`std.smallstr`, `std.smallvec`):* Pure slice/vector
  transforms compose via `std.seq` (`xs.zip(ys).map(...).sum()`, `.filter`, `.fold2`, `.into_filter_map`) with zero `.iter()`
  noise and automatic SIMD fusion; `HashMap`/`IndexMap` query borrowed slices directly (`m.get("key")`) via `Lookup<k, q>`
  without temporary `String` clones; `SmallStr` packs 23 UTF-8 bytes in registers; and `SmallVec4`/`SmallVec8`/`Deque`
  support native `sv[i]` indexing and `for x in sv` loops.
- *Two-Stage SIMD JSON Tapes (`std.json`):* Alongside its streaming DOM parser (`Json.parse`) and serializer
  (`Json.stringify`), `std.json` scans 16 bytes per cycle with `Simd<16, u8>` (`Json.index_tape`) to build a flat
  `Vec<u64>` structural `JsonTape`—giving $O(1)$ field skipping and zero per-element heap allocations.

== 9.2 Problem 1: A Parser That Cannot Allocate and Cannot Hang

Suppose your ingestion service parses millions of untrusted telemetry lines per second (`id=101 env=prod msg=...`).
Hand-rolled index math breeds off-by-one bugs, while conventional parser-combinator libraries carry three nasty traps:
1. *Allocator churn:* Copying substrings for every field drowns CPU caches in `malloc`/`free` traffic.
2. *Infinite loops on bad input:* Wrapping a combinator that can match zero bytes inside a `many(...)` loop spins at the
   same byte offset forever.
3. *Useless error locations:* Naive backtracking discards progress after matching `id=`, reporting a mysterious failure
   at byte 0 instead of pointing at the malformed digit.

`std.parse` solves all three by returning zero-copy `PSpan { start, end_pos }` offsets into the input `Slice<u8>` (or `str` via `Scanner`):
- *Mathematically Impossible to Hang:* Every consuming combinator (`tag_nonempty`, `uint_dec`, `take1`) proves
  `Ok(out) ==> pos < out.next_pos and out.next_pos <= buf.len`. Because `buf.len - pos` strictly shrinks, repetition
  combinators (`skip_many1`, `sep_by`) are pure `! {}` functions—a `std.parse` parser *cannot* enter an infinite loop.
- *`SoftFail` vs. `CutFail` Commitment:* Failures before a keyword stay `SoftFail` so alternatives can be tried; once a
  rule commits, errors upgrade to `CutFail` so callers get pinpoint byte offsets.

== 9.3 Problem 2: Multi-Pattern Triage, Compressed Bitmaps, & Rate Limiting

Next, an on-call engineer runs a live query: *"Find all `prod` events containing `ERROR`, `FATAL`, or `TIMEOUT`, exclude
muted IDs, and rate-limit alert pages so an outage does not send 50,000 notifications per second."*

Running three separate substring scans—or a backtracking regular expression—wastes bandwidth and risks $O(2^N)$ regex
stalls, while intersecting `HashSet<u32>`s chases millions of pointer buckets. Gödel pairs three `std.*` tools instead:

1. *Single-Pass SIMD Multi-Pattern Search (`svc.aho_simd`, `10.2 GB/s`):* `AhoCorasick.compile_sep("ERROR|FATAL|TIMEOUT", b'|')`
   compiles every pattern into one flat deterministic state table (`std.regex` uses the same Thompson/DFA discipline for
   general regular expressions), scanning every message byte *at most once* via a `Simd<16, u8>` prefilter.
2. *Hybrid Compressed Inverted Indices (`std.roaring`, `71.3 GB/s` `AND`):* `RoaringBitmap` slices 32-bit document IDs by
   their top 16 bits and picks the tightest representation for each 65,536-ID chunk automatically:

#arch-figure(caption: "Adaptive 16-bit chunk containers inside std.roaring.RoaringBitmap: sparse, dense, and contiguous ID sets intersect in L1 cache without hash lookups.")[
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 8pt,
    rect(width: 100%, fill: c-indigo-soft, stroke: 0.55pt + c-indigo-border, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.6pt, weight: "bold", fill: c-indigo)[1. Sorted Array (`< 4,096` IDs)]
      #linebreak()
      #text(font: font-serif, size: 8.2pt)[Compact `Vec<u16>` intersected via exponential galloping binary search.]
    ],
    rect(width: 100%, fill: c-teal-soft, stroke: 0.55pt + c-teal-border, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.6pt, weight: "bold", fill: c-teal)[2. Bitset (`>= 4,096` IDs)]
      #linebreak()
      #text(font: font-serif, size: 8.2pt)[Fixed 8 KiB (`1,024 × u64`) bitmap intersecting 64 IDs per CPU `&` instruction.]
    ],
    rect(width: 100%, fill: c-plum-soft, stroke: 0.55pt + c-plum-border, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.6pt, weight: "bold", fill: c-plum)[3. Run-Length (`Run`)]
      #linebreak()
      #text(font: font-serif, size: 8.2pt)[Packed `(start, len)` intervals compressing bursts of consecutive IDs into bytes.]
    ],
  )
]

3. *Lock-Free Traffic Shaping & Latency Telemetry (`svc.rate_limit`):* `GcraLimiter` enforces nanosecond leaky-bucket
   rates with burst tolerance using pure saturating integer math (zero floats, zero locks, proved monotonic arrival times),
   alongside zero-allocation `HdrHistogram` (`1 ns .. 1 hr` `p99`/`p999` percentiles) and `JumpConsistentHash` shard routing.

Listing 10 combines all three into a complete zero-copy log indexer, boolean query engine, and alert rate-limiter:

#code-listing(
  file: "examples/ch09_stdlib_parse_search.gl",
  title: "Zero-copy log parser (std.parse) + SIMD Aho-Corasick + RoaringBitmap + GCRA rate limiter",
  status: "verified · canonical",
)
