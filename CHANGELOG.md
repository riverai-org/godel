# Changelog

All notable changes to **Gödel** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.1.0] - 2026-12-18

Initial public release of the **Gödel** programming language, self-hosted compiler,
in-process proof kernel, standard library, and build system.

### Highlights

- **Self-Hosted Compiler (`godelc/`):** 100% pure-Gödel (`.gl`) compiler with zero
  LLVM, Rust, C, Lean, or Z3 dependencies, verified by bit-identical 3-stage
  fixed-point bootstrap (`Stage-2 == Stage-3`) via `scripts/bootstrap.sh`.
- **In-Process 0-Axiom CIC Proof Kernel (`gkernel/`):** Standalone Calculus of
  Inductive Constructions proof checker used directly by `godel prove` and
  `godel audit`, paired with automated Houdini invariant/summary inference and
  counterexample generation, proving contracts and safety obligations with zero
  global axioms and zero `sorry`.
- **Multi-Target Native CPU & GPU Codegen:**
  - **CPU backends:** Linux AArch64, Linux x86-64, macOS Apple Silicon (`arm64-darwin`),
    macOS x86-64 (`x86_64-darwin`), and WebAssembly (`wasm32-wasi`, `wasm32-freestanding`),
    supporting static executables, dynamic PIE binaries (`--dyn`), C ABI relocatable
    objects/staticlibs/cdylibs (`--emit obj|staticlib|cdylib`), and certified
    `@[constant_time]` / `--verify-ct` and `--max-stack` audits.
  - **GPU backends:** NVIDIA Blackwell PTX (`nvptx64-sm103a`, PTX ISA 8.8,
    auto-`.v4` vectorization, `@[gpu_fuse]` megakernel fusion, `mma.sync` / `tcgen05`
    Tensor Core & TMA lowering) and AMD CDNA3 (`amdgcn-gfx942`).
- **Benchmark Performance (`Suite500`):** Across 500 paired `.gl` vs `.c` workloads
  spanning 20 domains (`bench/suite500/`), Gödel achieves **`1.0676×`** geometric mean
  speedup on ARM64 and **`1.0759×`** on AMD Zen 4 against Peak-LTO Clang (`-O3 -flto`).
- **Verified Standard Library (`std/`):** Collections (`Vec`, `HashMap`, `IndexMap`,
  `BTreeMap`, `BitSet`, `SmallVec`, `Deque`), columnar arenas (`std.graph` / `graph`),
  inlined `std.seq` pipelines, `WireCodec`, JSON/TOML/Protobuf codecs, constant-time
  cryptography (ChaCha20-Poly1305, AES-GCM, SHA-256, BLAKE3, X25519, Ed25519),
  TLS 1.3, HTTP/1.1, HTTP/2, and QUIC v1 / HTTP/3.
- **Build System & Developer Tooling (`gbuild/`, `editors/`):** Content-addressed
  workspace build & remote-execution system (`gbuild`, `build.gl`), canonical
  formatter (`godel fmt`), strict idiom/hygiene/doc linter (`godel lint`), living
  documentation checker & HTML generator (`godel doc`), Language Server
  (`godel lsp --stdio`), and turnkey configs for VS Code, Neovim, Helix, and Zed.
