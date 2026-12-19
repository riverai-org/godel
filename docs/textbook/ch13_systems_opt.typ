// ch13_systems_opt.typ — Chapter 13: How Proofs Make Code Faster — Inside the Super-Optimizer
#import "style.typ": *

#chapter-opener(
  num: 13,
  part: "Part VI · Under the Hood & Horizon",
  title: "How Proofs Make Code Faster — Inside the Super-Optimizer",
  subtitle: "Six concrete optimizations that unverified C, Rust, and CUDA compilers are forbidden to perform—and how they power complete production systems.",
)

== 13.1 Why Unverified Compilers Leave Performance on the Table

Engineers often assume that `clang -O3` or `rustc -O` already extracts every drop of speed from a CPU. In reality,
unverified compilers work with one hand tied behind their backs: whenever an optimization is only valid if an integer
stays within a domain bound, two slices cannot alias, or a helper function cannot loop forever or mutate hidden state, an
unverified compiler *must assume the worst* and emit defensive code.

Because Gödel carries proved `requires`/`ensures` facts, `! {}` purity, and single-owner `own` uniqueness directly into
its mid-end and machine-level super-optimizer, six optimizations fire automatically:

1. *Proof-Directed Check & Branch Elision (`2.56×` binary search):* Once `godel prove` verifies that an array index or
   arithmetic operation cannot fail, `--unchecked` deletes the trap branch cleanly—shrinking `binary_search` from 24
   instructions down to a 14-instruction inner loop, and collapsing tautological subslices and unreachable `match` arms.
2. *Total-Purity Call Hoisting (`78×` loop speedup):* In C or Rust, the compiler cannot hoist an opaque function call out
   of a loop unless it can inline the entire call tree to check for side effects or infinite loops. In Gödel, any `! {}`
   function is *statically proved* pure and terminating, so loop-invariant call trees hoist to the preheader in one step.
3. *`std.seq` Fusion, `become` Tail Jumps, & Scratch-`Vec` Deforestation (`0` heap allocations):* `PullSeq`/`PushSeq`
   pipelines fuse back-to-back producer/consumer passes into single register loops, `become f(args)` lowers mutual state
   transitions directly to zero-frame sibling jumps (`b` / `jmp rel32`), and temporary scratch `Vec` buffers allocated and
   consumed inside a function are deforested away completely—eliminating `malloc`/`free` round-trips without changing a line
   of your code.
4. *Single-Owner In-Place Reuse & Register Shattering:* Passing an `own` tree node or vector guarantees a reference count
   of `1` at compile time, turning functional updates into zero-allocation in-place writes (`1.77×` faster tree maps),
   while scalar replacement shatters nested structs and tuples across 27 integer and 30 SIMD/FP registers with zero stack traffic.
5. *Automatic Lookup Tables & Branchless `csel`:* Pure byte classifiers (`is_delimiter(b)`) and multi-branch conditionals
   automatically synthesize into 64-bit bitmask tests (`(MASK >> b) & 1`), read-only `.rodata` lookup tables, or
   branchless conditional-select (`csel`/`fcsel`) instructions—eliminating branch-misprediction penalties on random data.
6. *Auto-Vectorization & Hardware Intrinsics (`19.7×` dot products):* Non-aliasing `mut` loans and proved stride bounds
   let scalar loops promote automatically to unrolled 128-bit SIMD vectors, hardware `SDOT`/`SMMLA` int8 matrix dot
   products (`304 GOPS/s`), and `22 GB/s` hardware `CRC32CX` instructions.

#compare-code(
  left-title: "What You Write (Clear, High-Level Gödel)",
  right-title: "What the Proof-Directed Optimizer Emits",
  ```godel
  fn is_hex_sep(b: u8) -> bool {
    b == b':' or b == b'-' or b == b' ' or b == b'.'
  }

  fn count_seps(buf: Slice<u8>) -> usize {
    var n: usize = 0
    for i in 0..buf.len {
      if is_hex_sep(buf[i]) { n += 1 }
    }
    n
  }
  ```,
  ```cli
  1. Proves i < buf.len (elides bounds trap)
  2. Folds 4-way 'is_hex_sep' into one
     64-bit register bitmask shift
  3. Vectorizes loop to 128-bit SIMD
     equality + vector popcount
  4. Zero heap allocs, zero stack spills
  ```,
)

== 13.2 `Suite500` Dual-ISA Benchmarks & Full-Scale Production Systems

How well does this proof-directed optimizer hold up across hundreds of diverse, real-world workloads—not just cherry-picked
microbenchmarks? The public *Suite500* benchmark suite pairs **500 idiomatic Gödel 2.0 programs** (`b0001`..`b0500`,
spanning 20 engineering and scientific domains from storage engines, compression, cryptography, and parsers to compilers,
SAT solvers, linear algebra, DSP, physics, bioinformatics, ML kernels, allocators, and robotics) 1:1 against **Peak-LTO
C17** (`clang -O3 -mcpu/-march=native -flto -Wall -Wextra -Werror`) with strict `500/500` bit-exact `checksum=<u64>`
parity on both server architectures:

#book-table(
  columns: (1.25fr, auto, auto, auto, auto),
  headers: ("Suite500 (--release --unchecked vs. Peak-LTO Clang)", "Parity", "Geomean", "Wins (>= 1.0×)", "Within 10%"),
  [*ARM64 — Neoverse-V2* *(500 programs, 20 domains)*], [`500 / 500`], [*`1.0676×`*], [`318 / 500` (`63.6%`)], [`475 / 500` (`95.0%`)],
  [*`x86_64` — AMD Zen 4* *(500 programs, 20 domains)*], [`500 / 500`], [*`1.0759×`*], [`333 / 500` (`66.6%`)], [`463 / 500` (`92.6%`)],
)

Combining zero-copy ownership, `8.6 ns` fibers, assembly-audited cryptography, and proof-directed optimization (plus
optional `--bake` certified whole-loop superoptimization) yields both stronger safety *and* higher throughput across
complete production systems:

#book-table(
  columns: (auto, 1.15fr, 1.35fr),
  headers: ("System Domain", "Key Machine-Checked Guarantees", "Measured Silicon Result"),
  [*HTTPS / HTTP/2 / QUIC Server*], [Heartbleed-free packet framing, `(Epoch, Seq)` AEAD nonce uniqueness, RFC 9000 anti-amplification, `29/29` CT roots, `43 KB` max stack], [*`11.09M req/s`* (`2.16×` Rust `hyper`), live `curl` & `openssl` TLS 1.3 + HTTP/3 interop],
  [*Crash-Safe B+Tree + WAL Store*], [Slotted 4 KiB page non-overlap, quantified WAL prefix preservation, `CRC32C` framing, `17.9 KB` certified stack], [*`780k` writes/s & `2.34M` reads/s*, zero corruption across simulated mid-write power cuts],
  [*Encrypted VPN Tunnel & gRPC*], [4-DH Noise-IK mutual authentication, 64-packet anti-replay window, forged-tag zeroization, bit-exact Protobuf round-trips], [*`0` secret branches/loads/divs*, live Python `grpcio` interop at *`4.25M` streamed msgs/s*],
  [*CPU & Multi-GPU LLM Inference*], [Zero-`NaN` Softmax/RMSNorm, 4-D KV-cache causal disjointness, bank-free `Swizzle128B`, linear multi-GPU `StreamTicket`s], [*`0` bit drift* across 8 CPU cores; *`6.98 PFLOP/s`* concurrent `NVFP4` across 4× Blackwell GPUs],
  [*Self-Hosted Compiler & Proof Kernel*], [100% `! Div`-free `godelc` + `gkernel`, `0`-axiom W^X native reflection, certified translation validation], [Bit-identical *Stage-2 == Stage-3* fixed point; *`2.4×`* faster proof checking than Lean's C++ kernel],
)
