# Godel Client-Side WebAssembly Playground

Run the **actual self-hosted Godel compiler, linear ownership/effect checker, automated prover, counterexample synthesizer, canonical formatter, and `gkernel` CIC proof checker** 100% client-side in your browser — compiled directly to WebAssembly (`wasm32-wasi`) by Godel's own `godelc/codegen/wasm32.gl` backend (zero Rust, zero Lean, zero Clang, zero server).

## Quick Start

1. **Build `dist/godel_playground.wasm` purely with Godel:**
   ```bash
   bash demos/playground/build.sh
   ```
2. **Verify end-to-end in Node.js V8 WebAssembly:**
   ```bash
   node demos/playground/verify_playground.mjs
   ```
3. **Launch the static Web UI:**
   ```bash
   python3 -m http.server 8080 -d demos/playground
   ```
   Then open `http://localhost:8080/` (or `http://localhost:8080/web/`).

## Architecture

- [`playground_driver.gl`](playground_driver.gl) — Pure-Godel Wasm entry driver supporting `check`, `prove`, `fmt`, and `self-check` over `stdin`/`stdout` with `--json`, `--ansi`, and `--plain` output modes.
- [`embedded_std.gl`](embedded_std.gl) — Auto-generated in-memory bundle of `godelc/codegen/rt.gl` and core `std/*.gl` modules so the compiled `.wasm` needs **zero filesystem syscalls**.
- [`web/wasi_shim.js`](web/wasi_shim.js) — Zero-dependency browser & Node.js WASI Preview1 shim implementing the exact 6 imports emitted by `godelc/codegen/wasm32.gl` (`fd_write`, `fd_read`, `proc_exit`, `args_sizes_get`, `args_get`, `clock_time_get`).
- [`web/index.html`](web/index.html), [`web/app.js`](web/app.js), [`web/styles.css`](web/styles.css), [`web/presets.js`](web/presets.js) — Zero-dependency static IDE with dark/light themes, live syntax highlighting, `rustc`-style ANSI terminal renderer, interactive `gkernel` obligation/certificate inspector, and 5 flagship presets.
