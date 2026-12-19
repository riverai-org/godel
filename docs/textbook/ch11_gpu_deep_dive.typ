// ch11_gpu_deep_dive.typ — Chapter 11: GPU Programming From Zero to Hero
#import "style.typ": *

#chapter-opener(
  num: 11,
  part: "Part V · Hardware Accelerators From Zero to Hero",
  title: "GPU Programming From Zero to Hero",
  subtitle: "From your first coalesced vector kernel to butterfly warp reductions, barrier-divergence safety, bank-conflict-free shared SRAM, and Tensor Cores.",
)

A CPU core is a Formula 1 car: huge branch predictors, out-of-order execution windows, and megabytes of cache dedicated
to making a single thread turn sharp corners fast. A GPU is four thousand bicycles welded to the same pedal shaft. As
long as every rider pedals straight ahead in unison, nothing on earth moves more arithmetic per watt—until one rider
decides to turn left at an `if` statement, or thirty-two riders try to squeeze through the same narrow SRAM doorway at once.

This chapter takes you from zero GPU experience to writing, proving, and compiling real high-throughput GPU kernels in
Gödel—without touching C++, `nvcc` wrappers, or opaque vendor blobs.

== 11.1 Step 0: Grids, Blocks, Lockstep Warps, and Coalesced Memory

When you launch a `@[gpu_kernel]` function, the hardware organizes thousands of lightweight threads into a two-level
hierarchy (`std.gpu`):

#arch-figure(caption: "The GPU execution and memory hierarchy: blocks share fast on-chip SRAM; 32-lane warps execute instructions in lockstep and coalesce adjacent 16-byte global HBM loads.")[
  #grid(
    columns: (1fr, 1fr, 1fr),
    column-gutter: 8pt,
    rect(width: 100%, fill: c-indigo-soft, stroke: 0.55pt + c-indigo-border, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-indigo)[1. Grid & Thread Blocks (CTAs)]
      #linebreak()
      #text(font: font-serif, size: 8.1pt)[A launch spawns `gridDim` blocks (`Gpu.block_x()`), each scheduled onto a Streaming Multiprocessor with up to 1,024 threads (`Gpu.thread_x()`).]
    ],
    rect(width: 100%, fill: c-teal-soft, stroke: 0.55pt + c-teal-border, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-teal)[2. 32-Lane SIMT Warps]
      #linebreak()
      #text(font: font-serif, size: 8.1pt)[Hardware groups every 32 consecutive threads into a *warp* (or 64-lane *wavefront* on AMD) executing one instruction together across 32 private register files.]
    ],
    rect(width: 100%, fill: c-plum-soft, stroke: 0.55pt + c-plum-border, radius: 2.5pt, inset: 7.5pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-plum)[3. HBM vs. `@[shared]` SRAM]
      #linebreak()
      #text(font: font-serif, size: 8.1pt)[Off-chip HBM holds gigabytes at multi-TB/s *if* lanes read adjacent 16-byte `Vec4F32` chunks; `@[shared]` is a 1-cycle on-chip block scratchpad.]
    ],
  )
]

Look at *Step 1 (`saxpy_v4`)* in Listing 12. Each thread computes its global index `gid = Gpu.global_id_x()`, checks
`gid < n_vec4`, and loads four `f32` values at once (`Vec4F32`) via `DevMem.ld_global_nc_v4_f32` (`ld.global.nc.v4.b32`
in PTX). Because 32 warp lanes read 32 consecutive 16-byte vectors, the memory controller fuses all 32 requests into
clean cache-line bursts. Notice also `@[max_regs(64)]` and `@[max_smem(0)]`: the compiler statically checks register
pressure and guarantees *zero `.local` stack spills*—if a kernel ever spilled registers to slow off-chip memory, compilation
would fail immediately rather than quietly running ten times slower.

== 11.2 Step 1: Warp Butterfly Reductions & Barrier-Divergence Safety

What if 256 threads in a block each compute a product `x[i] * y[i]` and need to add all 256 numbers into one total?
Having 256 threads atomically increment one memory address serializes the entire block. Instead, *Step 2 (`block_dot_256`)*
in Listing 12 uses the classic two-tier GPU reduction pattern:

1. *Within each 32-lane warp (zero shared memory, zero barriers):* `Warp.shfl_xor(0xffffffff, sum, offset)` exchanges
   register values directly between lanes `lane` and `lane ^ offset` in a single hardware instruction. Five butterfly
   steps (`offset = 16, 8, 4, 2, 1`) fold all 32 lanes into `lane == 0` in nanoseconds.
2. *Across the 8 warps in the block:* Lane `0` of each warp writes its 32-thread subtotal into `@[shared] var warp_totals: [f32; 8]`,
   the block executes `Block.sync()`, and thread `0` sums the 8 warp totals.

=== Catching CUDA's Nastiest Hardware Hang at Compile Time

On a real GPU, `Block.sync()` (`bar.sync 0`) waits until *every* warp in the block reaches the barrier. In CUDA or HIP,
accidentally placing `__syncthreads()` inside a thread-varying branch deadlocks the GPU forever:

#compare-code(
  left-title: "Deadlocking Kernel (Rejected at Compile Time)",
  right-title: "Uniform Synchronization (Accepted)",
  ```godel
  let tid = Gpu.thread_x()
  if tid < 16 {
    // Varying branch: lanes 16..255 never
    // enter here, hanging the SM forever.
    Block.sync()   // COMPILE ERROR
  }
  ```,
  ```godel
  let tid = Gpu.thread_x()
  if (tid & 31) == 0 {
    DevMem.st_shared_f32(tid >> 5, sum)
  }
  // Uniform: all 256 threads reach here.
  Block.sync()
  ```,
)

Gödel's GPU backend tracks *SIMT uniformity* across every variable, branch, and loop: `Gpu.thread_x()` is marked
*thread-varying*, `Gpu.block_x()` and scalar kernel parameters are *block-uniform*, and any `Block.sync()` reachable
under a thread-varying branch or loop condition is rejected at compile time.

#code-listing(
  file: "examples/ch11_gpu_kernels.gl",
  title: "Three progressive @[gpu_kernel]s: v4 SAXPY, warp-shuffle block dot, & swizzled 32x32 transpose",
  status: "PTX 8.8 · 0 spills · proved",
  proved: true,
)

== 11.3 Step 2: Shared-Memory Tiling, 32-Bank Conflicts, & `1.71×` Over `nvcc`

Suppose you want to transpose a matrix (`dst[x, y] = src[y, x]`) or multiply two matrices (`GEMM`). Reading rows from
HBM is coalesced, whereas writing columns directly to HBM scatters consecutive threads thousands of bytes apart. The cure
is staging a `32 × 32` tile in on-chip `@[shared]` SRAM (*Step 3: `transpose_tile_32x32`* in Listing 12)—but naive
`tile[ty * 32 + tx]` indexing walks straight into a *32-way shared-memory bank conflict*.

Here is why: shared SRAM is wired as *32 independent 4-byte banks* (`bank = word_addr % 32`). When a warp reads across
row `ty` (`ty * 32 + lane`), lanes `0..31` hit banks `0..31` simultaneously (**1 cycle**). When that warp later reads
down column `tx` (`lane * 32 + tx`), however, `(lane * 32 + tx) % 32 == tx` for *every single lane*—all 32 threads line
up single-file at bank `tx`, turning 1 cycle into 32.

*XOR swizzling* fixes column reads with three bitwise operations: replacing column `col` with `col ^ (row & 7)`:

#arch-figure(caption: "Why XOR swizzling eliminates 32-bank shared-memory column conflicts: XORing low row bits into the column permutes rows across distinct banks while keeping every row a bijection on 0..31.")[
  #grid(
    columns: (1fr, 1fr),
    column-gutter: 10pt,
    rect(width: 100%, fill: c-amber-soft, stroke: 0.55pt + c-amber-border, radius: 2.5pt, inset: 8pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-amber)[Un-Swizzled: `addr = row * 32 + col`]
      #linebreak()
      #v(2pt)
      #text(font: font-mono, size: 7.2pt)[Row 0, Col 0 → Bank 0\ Row 1, Col 0 → Bank 0\ Row 2, Col 0 → Bank 0  (32-cycle stall)]
    ],
    rect(width: 100%, fill: c-teal-soft, stroke: 0.55pt + c-teal-border, radius: 2.5pt, inset: 8pt)[
      #text(font: font-sans, size: 7.5pt, weight: "bold", fill: c-teal)[XOR Swizzled: `row * 32 + (col ^ (row & 7))`]
      #linebreak()
      #v(2pt)
      #text(font: font-mono, size: 7.2pt)[Row 0, Col 0 → Bank 0\ Row 1, Col 0 → Bank 1\ Row 2, Col 0 → Bank 2  (1-cycle parallel)]
    ],
  )
]

Even better, proving swizzle math inside Gödel unlocks a dramatic codegen win on tiled `8 × 8` matrix multiplication:
- In CUDA C++, writing `smem[base + swz(kk, col + k)]` obscures 16-byte alignment from `nvcc -O3`, which falls back to
  244 scalar `LDS` loads, 307 bit-twiddling instructions, and 255 registers per thread (halving SM occupancy).
- In Gödel (`swizzle_vec4_offset` in Listing 13), proving that 4-aligned columns `(col4 * 4 + k) ^ ((row & 7) * 4)` keep
  `k in 0..3` contiguous inside one 16-byte slot lets the PTX backend emit **64 vectorized 128-bit `LDS.128` loads in
  128 registers**—doubling SM occupancy and outrunning idiomatic `nvcc -O3` by **`1.71×`** on NVIDIA Blackwell hardware.

== 11.4 Step 3: Tensor Cores, `NVFP4`, Linear Streams, & Multi-Vendor Silicon

Modern AI kernels go beyond scalar `fma.rn.f32` to matrix engines, asynchronous DMA, and multiple GPUs (`std.gpu.tensor`):

1. *Warp & Asynchronous Tensor Cores (`BF16`, `FP8`, and 4-Bit `NVFP4`):* `Warp.mma_m16n8k16_bf16_f32` drives warp Tensor
   Cores from registers, while `NvFp4Block16` packs 16 four-bit `e2m1` weights + 1 `ue4m3` scale byte into 9 bytes (`4.5`
   bits/weight, Listing 13)—feeding Blackwell `tcgen05` Tensor Cores with `0` spills and automatic `@[gpu_fuse]` fusion.
2. *Linear Hardware Typestates (`0` Async Data Races):* Async tile copies (`Tma`) and Tensor-Memory ops return
   `linear struct InFlightTma` / `InFlightTcgen05` tokens that *must* be awaited before reading results; on the host,
   `GpuStream` launches return `linear struct StreamTicket` so no stream in a multi-GPU step can be left unsynchronized.
3. *NVIDIA PTX & Bare-Metal AMD MI300X:* Alongside PTX 8.4–8.8, `godel build --target amdgcn-gfx942` emits standalone
   AMD MI300X `HSACO` binaries—statically verifying `s_waitcnt` scoreboards before every `v_mfma` Matrix-Core op.

#code-listing(
  file: "examples/ch11_gpu_swizzle.gl",
  title: "Proved 32-bank XOR swizzle, 128-bit vec4 tile alignment, and NVFP4 micro-block sizing",
  status: "6/6 obligations proved",
  proved: true,
)
