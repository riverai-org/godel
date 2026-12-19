# Gödel

> *"Beware of bugs in the above code; I have only proved it correct, not tried it."*
> — Donald E. Knuth (1977)

**Gödel** is a self-hosted, proof-carrying systems and GPU programming language whose binaries **outperform highly optimized Clang (`-O3 -mcpu/-march=native -flto`) on both ARM64 and `x86_64`** — reaching **`1.0676×` on ARM Neoverse-V2** (`318 / 500` wins) and **`1.0759×` on AMD EPYC Zen 4** (`333 / 500` wins) across the 500-program **[`Suite500`](bench/suite500/BASELINE_REPORT.md)** benchmark suite (`--release --unchecked`, `500 / 500` bit-exact checksum parity) — while **cold-compiling its own `1.57M`-line compiler, theorem prover, and 7-target native/GPU backend from scratch in `17.2 s`** (`~91,000` LOC/s; `1.83 s` 1-file incremental rebuild, `33 ms` warm check). There is no LLVM, Z3, Lean, Rust, or C toolchain underneath: `godel` and the hermetic workspace builder `gbuild` ship as standalone native binaries with built-in ELF64, Mach-O 64, WebAssembly, NVIDIA PTX, and AMD CDNA3 code generation and linking.

Specifications, machine-checked proofs (`gkernel` emits `0` global axioms; `forall`-quantified theory hypotheses are discharged at bundle verification), constant-time machine audits (`@[constant_time]`), native code generation, and `godel lsp --stdio` live in one `.gl` toolchain — with zero `<'a>` borrow-checker lifetime annotations and zero `async`/`await` function coloring. Default shared-read borrowing (`MRead`), exclusive mutable borrows (`mut`), linear ownership (`own` / Perceus in-place reuse), `std.seq` fusion, and `[pub] graph` (`std.graph`) columnar arenas let the compiler turn verified contracts into bounds-trap-free SIMD and GPU code.

> **Read the Book — [*Programming in Gödel* (`docs/godel-textbook.pdf`)](docs/godel-textbook.pdf):** A complete 55-page textbook covering Gödel from fundamentals, Perceus ownership, algebraic effects, and `gkernel` formal proofs through `std.seq` / `std.graph`, structured concurrency, GPU kernels, synchronous hardware RTL, and systems optimization — paired with 16 verified, runnable chapter listings in [`docs/textbook/examples/`](docs/textbook/examples/).

---

## 30-Second Taste of Gödel

Save this file as `taste.gl` — note the planted bug in `clamp` (`else if x > hi { x }` instead of `hi`) alongside an idiomatic `std.seq` inner-product pipeline:

```gl
// taste.gl (contains a planted bug in `clamp`)
import std.seq

fn clamp(x: u32, lo: u32, hi: u32) -> u32
  requires lo <= hi
  ensures inside: lo <= result and result <= hi
{
  if x < lo { lo } else if x > hi { x } else { x }
}

fn dot_i8(xs: Slice<i8>, ys: Slice<i8>) -> i32 =
  xs.zip(ys).map((a, b) => (a as i32) *% (b as i32)).sum()
```

### 1. `godel prove` catches the bug with a concrete counterexample in milliseconds

```console
$ godel prove taste.gl
error[prove]: obligation `ensures.inside` refuted in `clamp`
 --> taste.gl:5:19
  |
5 |   ensures inside: lo <= result and result <= hi
  |                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^ postcondition does not hold for all inputs
  |
  = counterexample: x = 1, lo = 0, hi = 0
  = failing: x <= hi evaluates to false (1 of 2 conjuncts proved; failing conjunct 2 of 2: 'x <= hi')
  = help: check the function body against its `ensures` clause or tighten `requires`
[fail] taste.gl  2/3 verified, 1 refuted  (42 ms)
```

### 2. Fix `else if x > hi { hi }` — verified in-process by `gkernel` (`0` axioms)

```gl
// taste_fixed.gl
import std.seq

fn clamp(x: u32, lo: u32, hi: u32) -> u32
  requires lo <= hi
  ensures inside: lo <= result and result <= hi
{
  if x < lo { lo } else if x > hi { hi } else { x }
}

fn dot_i8(xs: Slice<i8>, ys: Slice<i8>) -> i32 =
  xs.zip(ys).map((a, b) => (a as i32) *% (b as i32)).sum()

test "clamp and dot_i8" {
  assert_eq(clamp(12, 1, 9), 9)
  let a: [i8; 4] = [2, -3, 4, 5]
  let b: [i8; 4] = [1, 2, -1, 3]
  assert_eq(dot_i8(a[..], b[..]), 7)
}
```

```console
$ godel prove taste_fixed.gl
[ok] taste_fixed.gl  3 verified  (41 ms)

$ godel test taste_fixed.gl
[ok] taste_fixed.gl  1 passed
```

### 3. Inspect the emitted machine code (`godel asm --fn dot_i8`)

`.zip(ys)` computes `min(xs.len, ys.len)` once in the preheader (`cmp` + `csel`) and lowers the `std.seq` pipeline directly to a zero-trap, 16-byte ARMv8.2-A NEON `SDOT` loop in Gödel's single unified mode (`0` inner-loop bounds traps, `max_stack=16 B`, `ct=safe`):

```console
$ godel asm --fn dot_i8 taste_fixed.gl
fn dot_i8:  131 insts (524 B) | frame=16 B | max_stack=16 B | ct=safe
  0004  eb03003f  cmp     x1, x3                     // min(xs.len, ys.len) computed once
  0008  9a839021  csel    x1, x1, x3, ls
  ...
  01d8  3ce96811  ldr     q17, [x0, x9]              // 16 x i8 vector load (0 bounds traps)
  01dc  3ce96852  ldr     q18, [x2, x9]              // 16 x i8 vector load (0 bounds traps)
  01e0  4e929630  sdot    v16.4s, v17.16b, v18.16b   // 16 widening i8*i8 -> i32 MACs
  01e4  aa0b03e7  mov     x7, x11
  01e8  aa0b03e9  mov     x9, x11
  01ec  9100416b  add     x11, x11, #16
  01f0  eb08017f  cmp     x11, x8
  01f4  54ffff29  b.ls    .L01d8
```

---

## 2-Minute Quickstart

### Install (`bootstrap-seed-v12`)

Install SHA-256-verified standalone `godel` and `gbuild` binaries into `~/.godel/bin` on `aarch64-linux`, `x86_64-linux`, or `aarch64-apple-darwin`:

```sh
curl -fsSL https://raw.githubusercontent.com/riverai-org/godel/main/scripts/install.sh | sh
export PATH="$HOME/.godel/bin:$PATH"
```

Or use a source checkout directly (`export PATH="$PWD/bin:$PATH"`), and rebuild from source with `bash scripts/bootstrap.sh` (verifies bit-identical fixed-point convergence `Stage-2 == Stage-3`).

### Create, Prove, Test, and Build

```sh
# 1. Scaffold and run a new package (works from any directory)
godel init hello
cd hello
godel run

# 2. Format, lint, test, prove, and build a standalone native binary
godel fmt -w src/main.gl
godel lint --strict --idiom src/main.gl
godel test
godel prove
godel build --release src/main.gl -o ./hello
./hello

# 3. Optional: proof-gated whole-loop superoptimization (AArch64)
godel build --bake src/main.gl -o ./hello_baked
./hello_baked
```

### Hermetic Workspace Builds with `gbuild`

Multi-package workspaces use `build.gl` manifests with Go-style target and dependency labels (`deps: ["std:core", ":local"]`) driven by `gbuild` (default action: `build`):

```sh
gbuild                                     # build current package (or full workspace at root)
gbuild ./...                               # build recursively from current directory
gbuild ...                                 # build entire workspace from any directory
gbuild pkg/storage:kvstore                 # build a specific package target
gbuild test ./... && gbuild prove std:core # run tests and prove targets in parallel
```

Inside the Gödel repository, `gbuild` and bare `godel build`/`check`/`prove`/`test` operate on the root workspace (`build.gl`: `std`, `gkernel`, `godelc`, `gbuild`, `deploy`, `pkg/ml`, `pkg/storage`, `pkg/svc`).

### Top-Down Proof Scaffolding (`sorry`) & Proof-Gated Superoptimization (`--bake`)

- **Top-down proof scaffolding (`sorry`):** While developing an API or complex inductive proof, state your `theorem`/`lemma` contracts first with `sorry` as a ghost proof placeholder. `godel check` and `godel test` pass immediately so downstream callers verify against your `ensures` contracts, while `godel lint --strict`, `godel prove`, and `godel audit` explicitly reject any remaining `sorry` (`0 ms`, never marked `gkernel`-verified).
- **Proof-gated whole-loop superoptimization (`godel build --bake` / `godel run --bake`):** Implies `--release` and runs the in-process AArch64 simulated annealer (`godelc/verify/mach_bake_anneal.gl`), exploring nested-diamond if-conversion, trap CSE/LICM, whole-loop unrolling, STOKE peepholes, regalloc perturbation, and fetch-phase alignment. **Every candidate transform is formally certified by `bake_anneal_cert` + `regalloc_cert` before execution or acceptance**, persisted as a deterministic `< 1 ms`-replayable `GBAKE02` lockfile under a distinct bake cache key.

### Editor & LSP Support (`godel lsp --stdio`)

Turnkey `.gl` + `build.gl` syntax grammars and `godel lsp --stdio` configs (live parse/type/ownership diagnostics on edit, in-process `gkernel` proofs & counterexamples on save, hover, go-to-definition, document symbols, completion, and `godel fmt`) live in [`editors/`](editors/):
- **VS Code:** [`editors/vscode/`](editors/vscode/) (`syntaxes/godel.tmLanguage.json`, `src/extension.js`)
- **Neovim:** [`editors/nvim/`](editors/nvim/) (`ftdetect/godel.lua`, `syntax/godel.vim`, `lua/godel/lsp.lua`)
- **Helix:** [`editors/helix/`](editors/helix/) (`languages.toml`)
- **Zed:** [`editors/zed/`](editors/zed/) (`extension.toml`, `languages/godel/config.toml`, `settings.json`)

---

## Targets & Capabilities

- **CPU & WebAssembly:** Direct static and dynamic ELF64 (`aarch64-linux`, `x86_64-linux`), Mach-O 64 with SHA-256 `LC_CODE_SIGNATURE` (`arm64-darwin`, `x86_64-darwin`), `wasm32-wasi` / `wasm32-freestanding`, C ABI `.o` / `.a` / `.so` libraries (`--emit obj|staticlib|cdylib`, `--python` DLPack wrapper, plus `godel bindgen` for C headers), and ELF `.symtab` + DWARF v5 `.debug_line` source-mapped backtraces (`--debug`, AArch64 Linux).
- **GPU Kernels (`@[gpu_kernel]`):** NVIDIA Hopper/Blackwell **PTX ISA 8.4+** (`godelc/codegen/ptx.gl`) and bare-metal AMD CDNA3 **`amdgcn-gfx942` ELF64 `HSACO`** (`godelc/codegen/amdgpu.gl`) with static SIMT barrier-convergence, `s_waitcnt` scoreboard hazard, bank-conflict-free swizzle, and zero-spill checks.
- **Machine-Level Security & Determinism:** Post-lowering Mach constant-time verification (`@[constant_time]`, `godel build --verify-ct`), exact post-regalloc worst-case stack bounds (`@[max_stack(N)]`, `--max-stack`, AArch64 Linux), guaranteed sibling/mutual tail calls (`become`) and self-tail loops (`@[loop]`), deterministic multi-node chaos simulation (`godel test --chaos`), effect trace recording/replay (`godel record` / `godel replay`), and proof-carrying `GPLUG01` native plugins (`godel audit`).

---

## Honest, Reproducible Performance Summary

Because correctness, bounds, and arithmetic safety are discharged statically by `godel prove` (`gkernel`), Gödel compiles directly to zero-trap native machine code (`godel build --release --unchecked`). All measurements below achieve **100% bit-exact output parity** against maximally optimized native baselines (`clang -O3 -mcpu/-march=native -mtune=native -flto -fomit-frame-pointer -fno-math-errno -fno-trapping-math -DNDEBUG -std=c17 -Wall -Wextra -Werror -lm`, `nvcc 13.1 -O3`, and installed `zlib 1.3` / `liblz4` / `libzstd 1.5.5` / `OpenSSL 3.0.13`). Ratios follow `Baseline / Gödel` (higher is better; `> 1.00×` means Gödel is faster).

### 1. `Suite500` (`bench/suite500/`): 500-Program Dual-ISA Benchmark (`--release --unchecked` vs Peak-LTO Clang)

`Suite500` pairs **500 idiomatic Gödel 2.0 programs** (`b0001`..`b0500`, `113,893` `.gl` LOC, `500 / 500` passing `godel fmt --check`, `godel lint --strict --idiom`, `0 ! Div`, `0 sorry`, `0 axiom`) 1-for-1 against **500 Peak-LTO C17 references** (`84,849` `.c` LOC, `-Wall -Wextra -Werror`, `0` warnings) across 20 real-world systems, scientific, ML, compiler, database, networking, and crypto domains. Measurements are core-pinned (`taskset`, `5` interleaved rotating runs + `1` warmup) on both **ARM Neoverse-V2** (`aarch64-linux`, vs Clang `18.1.3`) and **AMD EPYC Zen 4** (`x86_64-linux`, vs Clang `20.1.2`). Full documentation and raw report: [`bench/suite500/README.md`](bench/suite500/README.md), [`bench/suite500/BASELINE_REPORT.md`](bench/suite500/BASELINE_REPORT.md), and [`bench/suite500/baseline_summary.json`](bench/suite500/baseline_summary.json).

#### Dual-ISA Headline Scorecard (`godel build --release --unchecked` vs Peak-LTO Clang)

| Metric | ARM64 (`ARM Neoverse-V2`) | `x86_64` (`AMD EPYC Zen 4`) |
|---|---:|---:|
| **Geomean vs Peak-LTO Clang** | **`1.0676×`** | **`1.0759×`** |
| `P10` | `0.9328×` | `0.9309×` |
| `P25` | `0.9745×` | `0.9796×` |
| `P50` (Median) | `1.0237×` | `1.0391×` |
| `P75` | `1.1289×` | `1.1531×` |
| `P90` | `1.2913×` | `1.3457×` |
| `Max` | `3.2604×` | `3.5781×` |
| **Wins (`>= 1.00×`)** | **`318 / 500` (`63.6%`)** | **`333 / 500` (`66.6%`)** |
| **Bit-Exact Checksum Parity** | **`500 / 500` (`100.0%`)** | **`500 / 500` (`100.0%`)** |

#### 20-Domain `--release --unchecked` Breakdown (`d01`..`d20`)

| Domain | IDs | N | Parity | ARM64 Geomean | ARM64 Wins | `x86_64` Geomean | `x86_64` Wins |
|---|---|---:|---:|---:|---:|---:|---:|
| `d01_open_classics` | `b0001..b0025` | 25 | 25/25 | `1.231×` | `19 / 25` | `1.190×` | `19 / 25` |
| `d02_databases_storage` | `b0026..b0051` | 26 | 26/26 | `1.069×` | `15 / 26` | `1.008×` | `13 / 26` |
| `d03_compression_coding` | `b0052..b0075` | 24 | 24/24 | `1.087×` | `20 / 24` | `1.048×` | `17 / 24` |
| `d04_crypto_hashing_pqc` | `b0076..b0092` | 17 | 17/17 | `0.978×` | `5 / 17` | `1.177×` | `15 / 17` |
| `d05_parsers_web_text` | `b0093..b0123` | 31 | 31/31 | `1.150×` | `28 / 31` | `1.147×` | `28 / 31` |
| `d06_compilers_pl_vms` | `b0124..b0148` | 25 | 25/25 | `1.029×` | `16 / 25` | `1.030×` | `13 / 25` |
| `d07_graphs_routing` | `b0149..b0176` | 28 | 28/28 | `1.035×` | `17 / 28` | `1.006×` | `13 / 28` |
| `d08_sat_smt_discrete_opt` | `b0177..b0197` | 21 | 21/21 | `0.992×` | `11 / 21` | `1.044×` | `11 / 21` |
| `d09_scientific_linalg_pde` | `b0198..b0220` | 23 | 23/23 | `1.053×` | `11 / 23` | `1.070×` | `20 / 23` |
| `d10_dsp_audio_image_cv` | `b0221..b0243` | 23 | 23/23 | `1.191×` | `18 / 23` | `1.057×` | `17 / 23` |
| `d11_graphics_geometry_physics` | `b0244..b0274` | 31 | 31/31 | `1.117×` | `26 / 31` | `1.102×` | `23 / 31` |
| `d12_bioinformatics_chem` | `b0275..b0296` | 22 | 22/22 | `1.036×` | `15 / 22` | `1.055×` | `13 / 22` |
| `d13_classical_ml_stats_or` | `b0297..b0325` | 29 | 29/29 | `1.050×` | `19 / 29` | `1.187×` | `24 / 29` |
| `d14_open_tensor_nlp_kernels` | `b0326..b0349` | 24 | 24/24 | `1.064×` | `15 / 24` | `1.122×` | `18 / 24` |
| `d15_networking_dist_sys` | `b0350..b0373` | 24 | 24/24 | `1.023×` | `11 / 24` | `1.092×` | `13 / 24` |
| `d16_os_allocators_fs` | `b0374..b0400` | 27 | 27/27 | `1.034×` | `15 / 27` | `1.067×` | `12 / 27` |
| `d17_quant_finance_econ` | `b0401..b0426` | 26 | 26/26 | `1.047×` | `14 / 26` | `1.098×` | `16 / 26` |
| `d18_search_ir_nlp` | `b0427..b0450` | 24 | 24/24 | `1.025×` | `12 / 24` | `0.991×` | `12 / 24` |
| `d19_robotics_gis_control` | `b0451..b0476` | 26 | 26/26 | `1.052×` | `16 / 26` | `1.053×` | `20 / 26` |
| `d20_number_theory_sim_games` | `b0477..b0500` | 24 | 24/24 | `1.063×` | `15 / 24` | `0.995×` | `16 / 24` |
| **TOTAL / OVERALL** | **`b0001..b0500`** | **500** | **500/500** | **`1.0676×`** | **`318 / 500`** | **`1.0759×`** | **`333 / 500`** |

### 2. GPU Kernels (`NVIDIA GB300 sm_103a`, Cold `256 MiB` L2-Scrubbed)

Across 120 verified `.gl` GPU deliverables (`gb01..gb120`, compiled directly to `.target sm_103a` PTX 8.8 with `0 B` register spills across `120 / 120`), Gödel is benchmarked 1:1 with a `256 MiB` L2 scrub before every timed launch against upstream open-source CUDA / CuTe-DSL / Triton libraries ([`bench/gb300/README.md`](bench/gb300/README.md)):

| Suite | N | vs Upstream Open-Source SOTA | vs `torch.compile` / `Triton` | Wins | Upstream Baselines |
|---|---:|---:|---:|---:|---|
| **Open-Source Library Kernels** (`gb61..gb120`, Packs 5–8) | 60 | **`1.589×`** | **`2.370×`** (`torch.compile`) | `47 / 60` (+`4` ties) | `flash_attn` FA2/FA4, `FlashInfer`, `mamba_ssm`, `causal_conv1d`, `fla`, `quack`, `TransformerEngine`, PyTorch `ATen`, `cuFFT` |
| **Blackwell `tcgen05`, Non-LLM & Pipelines** (`gb01..gb60`, Packs 1–4) | 60 | **`1.108×`–`3.310×`** (`p2..p4`) | **`1.908×`** (`Triton 3.7`) | `0 B` spills | `cuBLASLt`, `CUTLASS`, `CUB`, `cuSPARSE`, `cuFFT`, `nvcc 13.1`, `Triton 3.7` |

### 3. Verified `std/*` vs Production C/C++ Libraries (`aarch64-linux`, MB/s, 29/29 Bit-Exact)

With `godel build --release`, the verified `std/*` suite achieves a **Base-24 geomean of `1.29×` Checked / `1.35×` Unchecked** on Neoverse-V2 (**`1.33×` / `1.41×`** on Neoverse-N2):

| Workload | Gödel Module | External Competitor | Gödel | External | Gödel / External |
|---|---|---|---:|---:|---:|
| Adler-32 checksum | `std.checksum` | `zlib 1.3 adler32()` | **24,542 MB/s** | 2,834 MB/s | **`8.66×`** |
| CRC32 IEEE (4-way HW) | `std.checksum` | `zlib 1.3 crc32()` | **20,716 MB/s** | 3,984 MB/s | **`5.20×`** |
| `u64` radix sort | `std.sort` (`Slice.sort_u64`) | Peak-LTO `clang++ std::sort` | **738.2 MB/s** | 188.7 MB/s | **`3.91×`** |
| BLAKE3 hash (8-chunk NEON) | `std.blake3` | Peak-LTO C BLAKE3 ref | **1,515 MB/s** | 533.0 MB/s | **`2.84×`** |
| JSON DOM parse | `std.json` | `libjson-c 0.17` | **226.2 MB/s** | 104.2 MB/s | **`2.17×`** |
| Gzip compress L1 / L6 | `std.gzip` | `zlib 1.3 deflate` | **507 / 106 MB/s** | 303 / 95.3 MB/s | **`1.67×` / `1.11×`** |
| LZ4 decompress / compress | `std.lz4` | `liblz4` | **6,810 / 1,216 MB/s** | 6,140 / 1,350 MB/s | **`1.11×` / `0.90×`** |
| Gzip decompress | `std.gzip` | `zlib 1.3 inflate` | **1,037 MB/s** | 1,030 MB/s | **`1.01×`** |
| SHA-256 (ARMv8 HW) | `std.sha256` | `OpenSSL 3 EVP_sha256` | **1,907 MB/s** | 1,905 MB/s | **`1.00×`** |
| Zstd decompress / compress | `std.zstd` | `libzstd 1.5.5` | **1,040 / 335 MB/s** | 1,980 / 490 MB/s | `0.53×` / `0.68×` |
| ChaCha20 stream XOR | `std.chacha20` | `OpenSSL 3 EVP_chacha20` | **1,395 MB/s** | 2,097 MB/s | `0.67×` |

Full methodology and all 29 workloads (including bidirectional `gzip`, `zstd`, and `lz4` CLI compatibility) are in [`bench/stdlib_vs_external/README.md`](bench/stdlib_vs_external/README.md).

### 4. Cold Compiler Self-Build & Incremental Speed (`1.57M` LOC Pure-Gödel Toolchain)

Because Gödel ships with no LLVM or external system linker in its hot path, `godel` compiles all **`1,569,989` lines of `.gl`** (`768` modules across `godelc/`, `std/`, and `gkernel/`: lexer/parser, 69-rule linter, type/ownership/effect checker, SMT/LIA/BV/e-graph prover, `gkernel` CIC kernel, ANF/Lin/Mach optimizers, and 7 CPU/Wasm/GPU backends) directly to a standalone `37 MB` native ELF64 binary ([`bench/build_speed/README.md`](bench/build_speed/README.md), ARM Neoverse-V2 Linux):

| Workflow (`godelc/cli/godel.gl`, `1.57M` LOC) | Command (Cold `GODEL_TARGET_DIR` Unless Noted) | Wall Time | Throughput / Notes |
|---|---|---:|---|
| **Cold full compiler self-build (dev)** | `godel build godelc/cli/godel.gl` | **`17.18 s`** | **`~91,400` LOC/s** end-to-end (`1.57 s` parse/lean-check, `10.30 s` elab, `2.22 s` native codegen + `223 ms` ELF64 link) |
| **Cold workspace dev build** | `godel build -p godelc` | **`19.75 s`** | Full package build from an empty cache |
| **Cold full `--release` self-build** | `godel build --release godelc/cli/godel.gl` | **`59.47 s`** | Full polyhedral fusion, VPlan/SLP SIMD, e-graph, SROA, Perceus, & MachIR regalloc (`723 ms` ELF64 link) |
| **1-file incremental compiler edit** | Mutate `godelc/cli/help.gl` → `godel build godelc/cli/godel.gl` | **`1.83 s`** | Incremental `.glin` splice + native relink (`181 ms` ELF64 link) |
| **Warm no-op check** | `godel build godelc/cli/godel.gl` (warm cache) | **`0.033 s`** | **`33 ms`** (`16.0 MiB` peak RSS) |

### Reproducing the Benchmarks

```sh
# Suite500: 500-program dual-ISA benchmark vs Peak-LTO C17 Clang
python3 bench/suite500/run_suite500.py

# Cold & incremental compiler self-build speed (1.57M LOC)
python3 bench/build_speed/bench_compiler_build.py --compiler ./bin/godel --profile

# GPU & CPU micro/protocol suites
python3 bench/gb300/run_gb300_suite.py --summary
python3 bench/benchmarks_game/run_clbg.py
python3 bench/techempower/run_tfb.py

# Standard library vs zlib, liblz4, libzstd, OpenSSL, libjson-c, clang++
python3 bench/stdlib_vs_external/run_stdlib_bench.py
```

---

## Repository & Learning Map

### Compiler & Runtime Layout

| Path | Role |
|---|---|
| `godelc/front/` | Lexer, `.gl` parser, AST (`syn.gl`), canonical formatter (`fmt.gl`), precedence linter (`prec_lint.gl`), scope resolution |
| `godelc/elab/` | Module loader (`load/eload.gl`), type/trait/effect-row/ownership elaboration (`check/*.gl`, `spec/*.gl`, `spec/ealias.gl`), incremental metadata (`load/gmeta.gl`) |
| `godelc/prove/` | Front-end obligation lowering (`front.gl`, `vc.gl`), e-graph/LIA/BV/seq prover (`auto.gl`), counterexample shrinker (`cex.gl`), `gkernel` bridge, W^X native reflection, `.lean4export` CIC exporter |
| `godelc/anf/` | Core ANF IR, linear/ownership/exclusivity/const/tail passes |
| `godelc/lin/` | `Lin` SSA IR, SOAC `std.seq` fusion (`vec/soac_seq_opt.gl`), Perceus in-place reuse, proof-directed BCE, SLP & loop auto-vectorization |
| `godelc/mach/` | Target-independent `Mach` IR, register allocation (`regalloc/regalloc.gl`), constant-time taint check, exact `max_stack` certification |
| `godelc/codegen/` | Native AArch64, x86-64, Mach-O 64, ELF64 (`.o`/`.a`/`.so`/static/dynamic), WebAssembly, NVIDIA PTX (`ptx.gl`), AMD CDNA3 `HSACO` (`amdgpu.gl`), and `rt.gl` |
| `godelc/verify/` | Translation-validation & pass certification checkers (`lin_tv_cert.gl`, `mach_tv_cert.gl`, `loop_simd_tv_cert.gl`, `a64_block_cert.gl`, `mach_bake_anneal.gl`, `bake_anneal_cert.gl`) |
| `godelc/cli/` | Unified `.gl` CLI driver (`godel.gl`), `lsp`, `test`, `audit`, `pkg`, `asm`, `bench`, `fuzz`, `doc`, `profile`, `bindgen`, `protoc`, `record`/`replay` |
| [`gbuild/`](gbuild/) | Hermetic content-addressed workspace build & remote execution engine (`build.gl` manifests, Go-style target labels, SCC-level caching) |
| [`gkernel/`](gkernel/) | Minimal Calculus of Inductive Constructions (`CIC`) proof kernel, `gkvm` bytecode reducer, and W^X native reflection engine (`0` axioms) |
| [`std/`](std/) | Verified batteries-included standard library: `seq`, `graph`, `swiss`, `par`, `gbuild`, collections, `json`/`toml`/`csv`/`regex`, `gzip`/`lz4`/`zstd`/`checksum`, `task`/`sync`/`chaos`, `uring`/`tls13`/`http2`/`quic`/`http3`/`web`, constant-time & PQC crypto, `simd`, `gpu` |
| [`demos/`](demos/) | End-to-end verified systems: `httpd` (HTTP/1.1+TLS 1.3+H2+H3), `kv_wal`, `aead_tunnel`, `llm_infer`, `gpu_gb300`, `grpc_service`, `playground` |
| [`editors/`](editors/) | Turnkey `.gl` + `build.gl` syntax grammars & `godel lsp --stdio` configs for VS Code, Neovim, Helix, and Zed |

### Textbook & Runnable Examples

1. **[`docs/godel-textbook.pdf`](docs/godel-textbook.pdf)** — *Programming in Gödel*: 55-page textbook covering the language, Perceus ownership, algebraic effects, `gkernel` formal verification, `std.seq` / `std.graph`, concurrency, GPU kernels, hardware RTL (`std.{rtl,hw,dv,vcd}`), and systems optimization.
2. **[`docs/textbook/`](docs/textbook/README.md)** — Typst textbook source and 16 verified, runnable chapter listings ([`docs/textbook/examples/`](docs/textbook/examples/)).
3. **[`demos/`](demos/)** & **[`examples/`](examples/)** — End-to-end verified systems showcases (`httpd`, `kv_wal`, `aead_tunnel`, `llm_infer`, `gpu_gb300`, `grpc_service`, `playground`).

---

## Building & Verifying Gödel Itself

```sh
bash scripts/bootstrap.sh                 # 3-stage bit-identical self-host check (Stage-2 == Stage-3)
python3 scripts/verify_godelc_100pct.py   # 100% formal verification gate across std/, gkernel/, and godelc/
```

---

## License

Gödel is licensed under the [Apache License, Version 2.0](LICENSE) (see also [`NOTICE`](NOTICE) and [`gkernel/kernel/THIRD_PARTY.md`](gkernel/kernel/THIRD_PARTY.md) for upstream kernel attributions). Gödel is currently in active development and is not yet accepting external pull requests; report security or soundness issues privately per [`SECURITY.md`](SECURITY.md).
