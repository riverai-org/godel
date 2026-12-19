// ch12_rtl_deep_dive.typ — Chapter 12: Hardware RTL Concepts From Zero to Hero
#import "style.typ": *

#chapter-opener(
  num: 12,
  part: "Part V · Hardware Accelerators From Zero to Hero",
  title: "Hardware RTL Concepts From Zero to Hero",
  subtitle: "Designing digital circuits as pure Gödel functions, preventing five classic hardware bugs, and proving clock-domain crossings and pipeline invariants.",
)

Writing traditional HDLs often feels like designing a mechanical watch by shouting instructions across a crowded room
to a 1987 event simulator and hoping both of you pictured the same gears. Beneath that historical syntax, however,
synchronous digital hardware is one of the purest, most satisfying models in all of engineering—and Gödel's in-tree
`std.{rtl,hw,dv,vcd}` core synchronous hardware DSL modules let you model, prove, simulate, and dump waveforms directly
with `./bin/godel` (`godel check`, `godel prove`, `godel test`, `godel run`), with zero external EDA simulator required.

== 12.1 Step 0: Thinking in Space Instead of Time — The `std.{rtl,hw,dv,vcd}` Stack

On a CPU, a 20-line function executes one instruction *after* another in time. On an FPGA or custom ASIC, that function
becomes a physical network of logic gates stamped into silicon *all at once in space*. Every synchronous chip is built
from two ingredients (`std.rtl`), supported end to end by four in-tree standard-library modules:

#book-table(
  columns: (auto, 1.85fr),
  headers: ("In-Tree Module", "What Runs Out of the Box With ./bin/godel"),
  [`std.rtl`], [Core synchronous primitives: `@[rtl_comb]`, `@[rtl_module]`, `@[max_levels(N)]`, width-refined `Bits`, phantom clock domains (`ClkSys`, `ClkIo`, `Signal<D, T>`, `Sync2FF`), carry-save stages (`csa32_sum`/`csa32_carry`), linear `SramReadTicket`/`ValidFlit`, and `FpgaBram1R1W`.],
  [`std.hw`], [SystemVerilog-oriented structural RTL surface: compile-time width-checked `Logic<w>` (`1..=64` bits), `WideBits` (up to 1024 bits), `HwBuilder` (`Wire`, `AlwaysComb`, `CaseMux`, `AlwaysFf`), `$clog2`/`$countones`/`$onehot`, and phantom-direction `ReadyValidPort` / `AxiStreamPort` / `AxiLitePort` bundles.],
  [`std.dv`], [Separate-file design-verification (DV) testbenches: seeded constrained-random `DvRng`, `ReadyValidBackpressure` profiles, cycle-level temporal `SvaMonitor`, golden-model `Scoreboard<Tx>`, functional `CoverGroup` cross-coverage, and `DvRunner` failure traces.],
  [`std.vcd`], [IEEE-1364 `.vcd` waveform writer (`VcdWriter`, Surfer/GTKWave compatible), delta-compressed binary `GWAV` `Waveform` codec, structural `vcd_validate`, and terminal Unicode logic-analyzer rendering (`render_ascii`).],
)

#arch-figure(caption: "Anatomy of a synchronous digital circuit: state registers launch stable values on each rising clock edge; combinational logic computes next-state wires before the next edge arrives.")[
  #grid(
    columns: (1.05fr, 1.55fr, 1.05fr),
    column-gutter: 8pt,
    align: horizon,
    rect(width: 100%, fill: c-indigo-soft, stroke: 0.6pt + c-indigo, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-indigo)[1. Flip-Flop Registers (`Q`)]
      #linebreak()
      #text(font: font-serif, size: 8.1pt)[Sample their input wire `D` exclusively on `↑ clk` and hold `Q` steady for the entire cycle.]
    ],
    rect(width: 100%, fill: c-teal-soft, stroke: 0.6pt + c-teal, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-teal)[2. Combinational Cloud (`@[rtl_comb]`)]
      #linebreak()
      #text(font: font-serif, size: 8.1pt)[Pure wires, LUTs, & muxes (`0` memory). Longest gate chain sets critical delay $T_("crit")$ ($F_("max") = 1 \/ T_("crit")$).]
    ],
    rect(width: 100%, fill: c-plum-soft, stroke: 0.6pt + c-plum, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-plum)[3. Next-State Wires (`D`)]
      #linebreak()
      #text(font: font-serif, size: 8.1pt)[Must settle before the next `↑ clk` arrives—or flip-flops capture garbage (*timing violation*).]
    ],
  )
]

In Gödel, a combinational circuit (`@[rtl_comb]`) is simply a pure `! {}` function: `let` bindings name physical wires,
`if`/`match` expressions build multiplexer trees, and bitwise/wrapping operators build logic gates and adders. A clocked
module (`@[rtl_module]`) is a pure step function `(state: Regs, inp: In) -> (Regs, Out)` computing next-cycle register values.

== 12.2 Step 1: Eliminating Five Classic Hardware Bugs

Silicon respins cost millions of dollars because legacy HDLs let five structural bugs slip silently into netlists. Gödel's
type, totality, and linearity rules rule out all five at compile time:

#book-table(
  columns: (auto, 1.05fr, 1.35fr),
  headers: ("Hardware Bug", "How It Sneaks Into Legacy HDLs", "Why It Cannot Compile in Gödel"),
  [*Inferred Latches*], [Omitting an `else` or `case` branch holds old state in an unintended level-sensitive latch.], [Exhaustive `if`/`match` expressions guarantee every output wire is driven on every path.],
  [*Combinational Loops*], [Wire `a` depends on `b` while `b` depends on `a` with no flip-flop between them, oscillating.], [Forbidding `! Div` + topological DAG checking rejects any cyclic wire dependency.],
  [*Silent Bit Truncation*], [Assigning a 33-bit sum to a 32-bit `wire` quietly drops the carry bit with zero error.], [Exact arithmetic + width-refined `Bits` (`val <= bit_mask_u64(w)`) force explicit width casts.],
  [*Unsafe Clock Crossings*], [Sampling a `clk_io` wire directly inside `clk_sys` causes metastable flip-flop failures.], [Phantom-typed `Signal<ClkIo, T>` cannot mix with `Signal<ClkSys, T>` without `Sync2FF.step`.],
  [*Port & Packet Drops*], [Two logic blocks contend on one 1R1W SRAM port, or a stall cycle drops a valid bus beat.], [`linear struct SramReadTicket` & `ValidFlit` prove single-port access and exact flit conservation.],
)

Adding `@[max_levels(N)]` above any `@[rtl_comb]` function also enforces a compile-time gate-depth ceiling in under `10 ms`—catching
accidental slow ripple chains while you edit rather than hours later inside an EDA timing report.

== 12.3 Step 2: Combinational ALUs & Sequential Pipelines

Because `@[rtl_comb]` circuits are pure Gödel functions backed by `std.{rtl,hw,dv,vcd}`, you can model, execute, prove,
test, and capture `.vcd` waveforms for both combinational datapaths and multi-stage sequential pipelines directly with
`./bin/godel` (`godel check`, `godel prove`, `godel test`, and `godel run`). Look at `alu32` and `pipelined_mac32` in
Listing 14:

#code-listing(
  file: "examples/ch12_rtl_synth.gl",
  title: "8-op 32-bit RISC-V ALU and 2-stage sequential MAC pipeline modeled as pure Gödel functions",
  status: "pure @[rtl_comb] · zero latches",
)

Notice how cleanly both hardware structures map to ordinary Gödel expressions:

1. *Combinational Mux Trees (`alu32`):* Every operation (`+%`, `-%`, `&`, `|`, `^`, `<`, `<<`, `>>`) computes its result
   in parallel, and the nested `if` selectors form a balanced 8-to-1 multiplexer tree over `sel = op & 7`. Exhaustive
   branches guarantee every output bit is driven on every path, with no unintended latches or implicit width truncation.
2. *Explicit Pipeline Boundaries (`pipelined_mac32`):* Register boundaries are written explicitly via `dff32(p1, 0)` between
   Stage 0 (two 32-bit additions and a shifted XOR) and Stage 1 (shift-XOR post-processing). Separating combinational
   cones around explicit flip-flop boundaries makes critical-path depth and cycle-by-cycle behavior straightforward to
   reason about and test natively.

== 12.4 Step 3: Clock-Domain Crossings & Proved Ready/Valid Skid Buffers

Real chips run multiple asynchronous clocks—say, a `125 MHz` I/O pin clock (`ClkIo`) and a `1 GHz` core clock (`ClkSys`)—and
connect pipeline stages via Ready/Valid backpressure queues. Listing 15 puts both safety patterns together: `sample_io`
forces `Signal<ClkIo, u32>` through a 2-flip-flop synchronizer (`Sync2FF.step`) before touching `ClkSys` logic, and
`SkidFifo` uses `linear struct ValidFlit` to prove in `gkernel` that `pushed == popped + count` holds across every push
and pop without ever overflowing or dropping a packet:

#code-listing(
  file: "examples/ch12_rtl_hardware.gl",
  title: "4-level Carry-Save stage (@[max_levels(4)]), Sync2FF clock crossing, & proved linear SkidFifo",
  status: "12/12 obligations proved",
  proved: true,
)
