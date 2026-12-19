// ch05_effects.typ — Chapter 5: Effects, Capabilities, and Calling Outside Worlds
#import "style.typ": *

#chapter-opener(
  num: 5,
  part: "Part II · Afternoon Introduction: Memory, Effects & Proofs",
  title: "Effects, Capabilities, and Calling Outside Worlds",
  subtitle: "Knowing everything a function can do from its signature alone, replacing context plumbing with custom effects, and interoperating with C and Python.",
)

== 5.1 Pure by Default: Signatures You Can Actually Trust

In most languages, a harmless-looking signature like `uint16_t parse_port(slice_t s)` is an honor-system agreement. Deep
inside a transitive dependency, it is free to allocate megabytes on the heap, read environment variables, mutate a global
cache, or open a TCP connection to an unfamiliar subnet. Importing a four-line string-padding helper should not require
wondering whether it moonlights as a telemetry agent.

In Gödel, a function without `!` on its signature is *mathematically pure and guaranteed to terminate*:

#snippet(```godel
fn parse_port(s: Slice<u8>, allowed: PortRange) -> Result<u16, PortErr>
```)

From that single line—without reading the body—the compiler guarantees that `parse_port` allocates zero heap bytes,
touches zero files, sockets, or clocks, mutates zero global state, and finishes in finite time on every input. Any
capability beyond pure calculation must be declared after `!`:

- *`! Alloc`:* Allocates heap memory (`Vec.push`, recursive `enum` nodes, standalone `let s = f"..."`). Leaving `Alloc`
  off an audio callback, trading path, or packet loop is a compiler-verified zero-allocation guarantee.
- *`! IO`, `! Net`, `! Clock`:* Console/filesystem access, network sockets, or reading wall/monotonic clocks (`godel pkg`
  can even restrict third-party packages via `allow_effects` in `build.gl`).
- *`! Div`:* May diverge (an infinite server accept loop or unbounded recursion without a `decreases` measure).
- *`! Task`, `! FFI`:* Spawns concurrent fibers (Chapter 8) or crosses into external C / device-driver APIs. Repeated
  multi-effect rows factor cleanly into transparent effect aliases (`pub effect NetIO = {IO, Net, Alloc}`) while keeping
  `!` mandatory on every effectful signature.

== 5.2 Custom `effect`s: Dependency Injection Without Plumbing

Suppose six nested validation passes need to reserve chunks from a shared memory quota and report structured diagnostics
with source spans. In ordinary languages, you either reach for thread-local globals (breaking parallel testing) or thread
`(quota, diags)` through fourteen function signatures that do not care about them.

Gödel's algebraic `effect`s let you declare domain capabilities—like `Budget` and `Diag` in Listing 5—and interpret them
higher up the call stack with `handle expr { ... }`:
- Calling `reserve(sz)` inside `schedule_chunks` jumps to the enclosing `handle` arm; `resume true` hands `true` back to
  the call site and continues right where `schedule_chunks` left off. Because Gödel handlers resume at most once, they
  compile to fast stack/register state with *zero* heap coroutine allocations.
- Attaching an erased `model spent: u64` field lets contracts state `ensures spent >= old(spent)`, proving inside
  `run_with_budget` (`model spent = used`) that the quota tracker never runs backward.

== 5.3 C `bindgen`, Zero-Copy Python `DLPack`, Profiling, & Replay

Fast systems code still has to plug into existing ecosystems and be easy to debug when something traps:

- *C & Python Interop (`godel bindgen` & `--emit cdylib --python`):* `godel bindgen foo.h` turns C headers into typed
  `! FFI` bindings and `@[repr(C)]` structs, while `godel build --emit cdylib --python wrap.py` emits a standalone `.so`
  plus generated Python `ctypes` and zero-copy PyTorch/`numpy` **DLPack v1.0** tensor wrappers—letting Python scripts call
  proved Gödel kernels on live tensors without copying a byte.
- *DWARF Backtraces, Flamegraphs, & Effect Replay:* `--debug` embeds DWARF v5 line info for source-mapped backtraces;
  `godel profile app.gl -o flame.svg` renders hardware-sampled SVG Flamegraphs directly; and `godel record` / `godel replay`
  captures every `! IO`/`! Clock` boundary into a compact trace so production bugs replay deterministically on your laptop.

#code-listing(
  file: "examples/ch05_effects_models.gl",
  title: "Refined callback types, a Budget effect with proved monotonic model state, and Diag collection",
  status: "verified · canonical",
)
