// ch15_next.typ — Chapter 15: What's Coming Next — Software and Silicon
#import "style.typ": *

#chapter-opener(
  num: 15,
  part: "Part VI · Under the Hood & Horizon",
  title: "What's Coming Next — Software and Silicon",
  subtitle: "Why Gödel's incompleteness theorem is a friend to engineers, why AI makes machine-checked proof essential, and five frontiers opening next.",
)

== 15.1 A Quick Word About Kurt Gödel—and the New Economics of Proof

Naming a verification language after Kurt Gödel practically guarantees someone at lunch will ask: *"Wait—didn't Gödel
prove you cannot prove everything?"*

He did, and what he actually proved is wonderfully specific: any consistent formal system rich enough to express
arithmetic cannot prove *its own consistency* from inside itself, and one can construct exotic self-referential arithmetic
statements that elude fixed axioms. Neither result puts the slightest dent in proving that an HTTP/3 parser never reads
past the end of a UDP datagram, that a GPU matrix transpose hits all 32 shared-memory banks without conflict, or that a
clocked ready/valid FIFO preserves every packet without overflow. Engineering deals in bounded resources,
finite state transitions, and explicit contracts—squarely inside the territory where mathematical proof is decisive.

For fifty years, the real obstacle to full-stack verification was never logic; it was *human labor*—and the belief that
safety meant surrendering peak silicon speed. Today, idiomatic Gödel 2.0 already surpasses Peak-LTO C17 Clang across the
500-program *Suite500* benchmark suite on *both* ARM64 Neoverse-V2 (`1.0676×`) and `x86_64` AMD Zen 4 (`1.0759×`) with
`500/500` bit-exact checksum parity (`--release --unchecked`). Pairing Gödel's sub-100 ms incremental checker, concrete
counterexample finder, and multicore `gkernel` verifier with modern AI coding systems flips the old trade-off upside
down—right when two forces make machine-checked proof indispensable:

1. *Moving At Full Velocity Without Subtle Regressions:* When humans and AI agents generate thousands of lines of
   concurrent, SIMD, GPU, or RTL code in minutes, human code review becomes the bottleneck. Contracts checked down to
   machine semantics let you accept aggressive refactors and hardware optimizations with mathematical confidence.
2. *Hardening Infrastructure Against Automated Discovery:* Offensive tools can probe protocol state machines, integer
   corner cases, and timing side channels faster than any human security team can triage them. Only zero-axiom proof—down
   to `@[constant_time]` machine instructions and verified hardware models—scales cleanly regardless of how clever the attacker gets.

== 15.2 Five Frontiers Ahead

=== 1. Unified CPU + GPU + Custom Silicon Theorems
Today, host services, GPU tensor kernels, and hardware RTL modules already live in the same `.gl` language. The next step
is *cross-domain system proofs*: proving end-to-end invariants from a custom NIC or PCIe `@[rtl_module]` packet engine,
across a zero-copy host DMA ring, straight into a multi-GPU Tensor-Core pipeline under one shared `@[repr(C)]` contract.

=== 2. Verified Multi-Node GPU & RDMA Collectives
Extending linear `StreamTicket`s, Tensor-Memory typestates, and `@[chaos]` fault simulation from single-node multi-GPU
servers to cluster-scale *NVLink and RDMA collectives* (AllReduce, ReduceScatter, and ragged Mixture-of-Experts routing)—proving
deadlock freedom, buffer-credit conservation, and bit-reproducible reductions across hundreds of accelerators.

=== 3. Proof-Carrying Hardware Toolchains & Physical Timing Closure
Connecting Gödel's in-tree synchronous hardware DSL (`std.{rtl,hw,dv,vcd}`, `Sync2FF`, linear `ValidFlit` protocols) to
external proof-carrying hardware synthesis and physical-design flows—incorporating wire-load congestion models, multi-corner
setup/hold timing analysis, and automatic power-saving clock-enable insertion with end-to-end equivalence guarantees.

=== 4. Verified Runtime Specialization (JIT Speed Without JIT Trust)
`comptime { ... }` specializes lookup tables known when you build your binary. *Late runtime specialization* extends the
exact same W^X machine-decoder architecture used inside `gkernel` to user programs: compiling a proved query plan, packet
filter, or tensor shape arriving *at runtime* into native machine code and certifying its instruction stream in
microseconds before jumping into it.

=== 5. Live Specification Auditing & Interactive Hardware Lenses
Once an implementation is proved against its contract, the remaining human question is: *"Did my `ensures` clause say
everything I meant?"* Upcoming `godel audit` mutation modes perturb implementations to highlight under-constrained
contracts automatically—alongside live LSP editor overlays displaying sub-millisecond counterexamples, 32-bank GPU SRAM
access maps, and verified gate-depth bounds right beside your cursor.
