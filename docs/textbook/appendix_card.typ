// appendix_card.typ — Appendix: The Gödel Quick Reference
#import "style.typ": *

#chapter-opener(
  num: 0,
  part: "Quick Reference",
  title: "Appendix: The Gödel Quick Reference",
  subtitle: "Core .gl syntax, ownership & concurrency rules, std.* / GPU / RTL idioms, proof constructs, and the single-binary CLI.",
  time-est: "Quick Reference",
)

== A.1 Everyday `.gl` Syntax at a Glance

#book-table(
  columns: (1.02fr, 1.98fr),
  headers: ("Task", "Idiomatic Gödel 2.0 (.gl)"),
  [Functions, `impl`, & traits], [`fn clamp(x: u32, lo: u32, hi: u32) -> u32 { ... }` · `impl Expr { ... }` · `impl Trait for T { ... }`],
  [Dot methods & bindings], [`x.clone()`, `m.get(k)`, `s.is_empty` · `let x = 10u64` *(immut)* · `var total = 0u64`],
  [Logic vs. bitwise], [`a and b`, `a or b`, `not c` *(logic)* · `x & y`, `x | y`, `x ^ y`, `~x`, `<<`, `>>`],
  [Arithmetic modes], [`+  -  *` *(exact)* · `+%  -%  *%` *(wrapping)* · `+?  -?  *?` *(checked, returns `T?`)*],
  [Structs, defaults, invariants], [`struct Opts { retries: u32 = 3 }` · `Opts { .. }` · `{ ...r, lo: 80 }` · `invariant ordered: lo <= hi`],
  [Enums & `deriving`], [`deriving(Copy, Eq, Ord, Hash, Clone, Default, Show, ShowTo, WireCodec, Traverse)`],
  [Options, `?.`, `?:`, & `?`], [`u32?` · `cfg?.endpoint?.port ?: 8080` *(lazy Elvis)* · `Result<T, E>` · postfix `?`],
  [Pattern flow & cleanup], [`if let Some(x) = o` · `let Some(x) = o else { return None }` · `while let` · `t is Lit(_)` · `0..=255u8` · `defer`],
  [Guaranteed tail calls], [`@[loop]` *(self-tail loop)* · `become next_state(a, b)` *(zero-frame mutual tail jump)*],
  [Columnar `graph` & `std.seq`], [`graph Ir { @[unique] enum Ty { ... } @[columnar] struct Cand { ... } }` · `xs.zip(ys).map(...).sum()`],
  [Generics & `comptime`], [`Vec<u8>.new()` *(no `::<...>`, `<T>` defaults to `Data`)* · `const TBL = comptime { ... }`],
  [Strings, `f"..."`, & tests], [`println(f"n={n:>4} c={c:#010x}")` *(0 alloc)* · `r"raw"` · `"""multi"""` · `assert_eq` / `assert_ne`],
)

== A.2 Memory, Concurrency, `std.*`, GPU & RTL Idioms

#book-table(
  columns: (auto, 1.05fr, 1.35fr),
  headers: ("Construct", "Core Guarantee", "Where to Reach for It"),
  [`x: T` / `mut x` / `own x`], [Read borrow / `&x` mutation / single-owner move], [Zero-GC, zero-`<'a>` memory & in-place buffer reuse],
  [`linear struct`], [Consumed *exactly* once on every branch], [`DmaLease` rings, GPU `StreamTicket`, `ValidFlit`],
  [`std.parse` + `std.json`], [Zero-copy `! {}` parsing + flat `u64` JSON tape], [Non-hanging parsers & high-speed JSON ingestion],
  [`aho_simd` + `roaring` + `rate_limit`], [`10 GB/s` multi-pattern + `71 GB/s` bitmaps + GCRA], [Log search, inverted indices, & nanosecond limits],
  [`@[repr(C)]` + `lz4` + `Secret`], [Zero implicit padding + safe codecs + `--verify-ct`], [B+Tree/WAL pages, `safetensors`, gRPC, & AEAD],
  [`Task.scope` + `InvMutex` + `@[chaos]`], [`8.6 ns` fibers, 0 `async`, deadlock & fault sim], [Work-stealing loops, servers, & consensus tests],
  [`@[gpu_kernel]` + `std.gpu`], [Uniform barriers, 0 bank conflicts, `0 B` spills], [PTX 8.8 & MI300X `HSACO`, `Swizzle128B`, `NVFP4`],
  [`@[rtl_comb]` + `std.{rtl,hw,dv,vcd}`], [0 latches/comb loops, `Sync2FF` CDC, `Logic<w>`, `SvaMonitor`], [In-tree RTL models, proved FIFOs, DV & `.vcd` in `./bin/godel`],
)

== A.3 Contracts, Proofs & Single-Binary CLI

#snippet(```godel
spec fn sum_to(n: Nat) -> Nat { if n == 0 { 0 } else { n + sum_to(n - 1) } }
theorem sum_eq(n: Nat) ensures 2 * sum_to(n) == n * (n + 1) decreases n { ... }

fn write_u16_be(mut buf: Slice<u8>, off: usize, hi: u8, lo: u8)
  requires off + 2 <= buf.len
  ensures buf[0..off] == old(buf)[0..off]
{
  proof { sum_eq(3); calc { (1 + 1) * 2 == 4 = by ring } }   // erased to 0 instructions
  buf[off] = hi
  buf[off + 1] = lo
}
```)

#book-table(
  columns: (1.30fr, 1.70fr),
  headers: ("Command", "What It Does"),
  [`godel run` / `check` / `fmt`], [Execute natively / verify types, ownership, `linear`, & `!` effects / AST-safe format.],
  [`godel prove app.gl`], [Find `<1 ms` counterexamples or prove contracts in multicore `gkernel` + native reflection.],
  [`godel test` / `fuzz` / `bench`], [Run unit tests, `@[chaos]` fault schedules, `proptest` / mutation fuzzer / `ns/op` benches.],
  [`godel build app.gl -o app`], [Emit `aarch64`/`x86_64`/`wasm32`/`amdgcn-gfx942`, `--debug`, `--bake`, or `--emit cdylib --python`.],
  [`gbuild ./...` / `gbuild test`], [Hermetic workspace builds, tests, and proofs over `build.gl` manifests (`pkg/storage:kvstore`).],
  [`godel profile` / `asm` / `audit`], [SVG Flamegraphs / inspect assembly & `--verify-ct` / trust scorecard (`bindgen`, `protoc`).],
)
