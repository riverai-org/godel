#!/usr/bin/env node
// Node.js V8 WebAssembly + WASI validator and end-to-end execution harness.
// Usage:
//   node run_wasm.mjs FILE.wasm [--freestanding] [--call fnName arg1 arg2 ...] [--args a1 a2 ...]

import fs from "node:fs";
import { WASI } from "node:wasi";

const argv = process.argv.slice(2);
if (argv.length < 1) {
  console.error("usage: run_wasm.mjs FILE.wasm [--freestanding] [--call fn arg..] [--args a..]");
  process.exit(2);
}

const wasmPath = argv[0];
let freestanding = false;
let callFn = null;
let callArgs = [];
let progArgs = ["godel.wasm"];

for (let i = 1; i < argv.length; i++) {
  if (argv[i] === "--freestanding") {
    freestanding = true;
  } else if (argv[i] === "--call" && i + 1 < argv.length) {
    callFn = argv[++i];
    while (i + 1 < argv.length && !argv[i + 1].startsWith("--")) {
      callArgs.push(argv[++i]);
    }
  } else if (argv[i] === "--args") {
    while (i + 1 < argv.length) {
      progArgs.push(argv[++i]);
    }
  }
}

const bytes = fs.readFileSync(wasmPath);

// 1. Strict V8 bytecode validation
if (!WebAssembly.validate(bytes)) {
  console.error(`FAIL: WebAssembly.validate rejected ${wasmPath}`);
  process.exit(1);
}

const module = await WebAssembly.compile(bytes);
const imports = WebAssembly.Module.imports(module);

let instance;
let wasi = null;

if (freestanding || imports.length === 0) {
  instance = await WebAssembly.instantiate(module, {});
} else {
  wasi = new WASI({
    version: "preview1",
    args: progArgs,
    env: {},
    returnOnExit: true,
  });
  instance = await WebAssembly.instantiate(module, wasi.getImportObject());
}

if (callFn !== null) {
  const fn = instance.exports[callFn];
  if (typeof fn !== "function") {
    console.error(`FAIL: exported function '${callFn}' not found in ${wasmPath}. Exports: ${Object.keys(instance.exports).join(", ")}`);
    process.exit(1);
  }
  const parsed = callArgs.map((s) => {
    if (s.endsWith("n")) return BigInt(s.slice(0, -1));
    if (s.includes(".")) return Number(s);
    return BigInt(s);
  });
  const res = fn(...parsed);
  console.log(typeof res === "bigint" ? res.toString() : String(res));
  process.exit(0);
}

if (wasi !== null) {
  const code = wasi.start(instance);
  process.exit(code ?? 0);
} else if (typeof instance.exports._start === "function") {
  instance.exports._start();
  process.exit(0);
}
