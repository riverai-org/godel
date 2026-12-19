# Programming in Gödel — Textbook Sources

This directory contains the Typst typesetting sources, syntax-highlighting rules, and 16 verified `.gl` example programs for **[Programming in Gödel](../godel-textbook.pdf)**.

## Structure

- **Afternoon Introduction (`ch01`–`ch08`):** From a 4-line `.gl` program through explicit overflow modes, inclusive `..=` ranges, `@[loop]` & guaranteed zero-frame `become` tail calls, `comptime`, zero-allocation `f"..."` strings, structs/enums, dot-method syntax, `impl`/`trait`, `?.`/`?:`, `if let`/`let..else`/`while let`/`is`/`defer`, `?` error handling, lifetime-free memory management, `linear` types, `!` effects, `proof { ... }` blocks, lawful generics, safe floats, SIMD, and zero-color fiber concurrency.
- **Deep Dive: Solving Tough Problems With `std.*` & `pkg/*` (`ch09`–`ch10`):** Declarative `[pub] graph Name { ... }` columnar arenas, `std.seq` pipelines, zero-copy `std.parse` + `std.json`, `svc.aho_simd` + `std.roaring` + `svc.rate_limit`, zero-padding `@[repr(C)]` storage framing + `deriving(WireCodec)`, `std.lz4`, and `@[constant_time]` `Secret` cryptography.
- **GPU Programming From Zero to Hero (`ch11`):** SIMT warps, coalesced `Vec4F32` loads, butterfly `Warp.shfl_xor` reductions, static barrier-divergence refusal, 32-bank XOR shared-memory swizzling (`ch11_gpu_kernels.gl` compiled directly to PTX 8.8), Tensor Cores (`NVFP4`), and bare-metal MI300X `HSACO`.
- **Hardware RTL Concepts (`ch12`):** Synchronous hardware mental model built on the in-tree `std.{rtl,hw,dv,vcd}` core DSL modules, preventing five classic hardware bugs, `Sync2FF` clock-domain crossings, and proved `SkidFifo` packet conservation—all runnable out of the box with `./bin/godel`.
- **Under the Hood & Horizon (`ch13`–`ch15` + `appendix_card`):** Proof-directed super-optimization and `Suite500` dual-ISA results (`1.0676×` ARM64 Neoverse-V2 / `1.0759×` `x86_64` AMD Zen 4 vs Peak-LTO Clang at `--release --unchecked`), `gkernel` 32-bit handles + `gkvm` + zero-axiom W^X native reflection, future directions, and a Quick Reference.

## Building & Verifying Every Listing

```sh
bash docs/textbook/build_pdf.sh
```

`build_pdf.sh` runs all seven automated gates (`[1/7]` `godel fmt --check` + `godel lint --strict --idiom` + all 46 `STRICT_RULES`, `[2/7]` `godel check --no-cache`, `[3/7]` `godel prove --no-cache` in `gkernel`, `[4/7]` `godel test` + native `godel run`, `[5/7]` PTX 8.8 `sm_103` GPU kernel compilation & zero-spill audit, `[6/7]` `--verify-ct` + `--print-stack` audit, and `[7/7]` Typst compilation to `docs/godel-textbook.pdf`; override destination with `OUT_PDF=...`).
