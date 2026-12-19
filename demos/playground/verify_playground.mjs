#!/usr/bin/env node
// End-to-end Node.js V8 WebAssembly verification harness for the Godel Playground.
// Uses the exact same zero-dependency browser WASI shim (web/wasi_shim.js) and
// flagship presets (web/presets.js) that run in the static HTML UI.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { compileGodelWasm, runGodelWasm } from "./web/wasi_shim.js";
import { PRESETS } from "./web/presets.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(__dirname, "dist", "godel_playground.wasm");

function assert(cond, msg) {
  if (!cond) {
    console.error(`FAIL: ${msg}`);
    process.exit(1);
  }
}

function presetById(id) {
  const p = PRESETS.find((x) => x.id === id);
  assert(p, `Missing preset '${id}'`);
  return p;
}

if (!fs.existsSync(wasmPath)) {
  console.error(`Missing ${wasmPath}. Run: bash demos/playground/build.sh`);
  process.exit(1);
}

const bytes = fs.readFileSync(wasmPath);
const tCompile0 = performance.now();
const mod = await compileGodelWasm(bytes);
const compileMs = performance.now() - tCompile0;

const imports = WebAssembly.Module.imports(mod);
assert(imports.length === 6, `Expected exactly 6 WASI imports, got ${imports.length}`);
const expectedImps = [
  "fd_write",
  "fd_read",
  "proc_exit",
  "args_sizes_get",
  "args_get",
  "clock_time_get",
];
for (const name of expectedImps) {
  assert(
    imports.some((i) => i.module === "wasi_snapshot_preview1" && i.name === name),
    `Missing WASI import wasi_snapshot_preview1.${name}`
  );
}
console.log(
  `PASS [wasm] WebAssembly.validate + compile (${(bytes.length / 1048576).toFixed(2)} MiB, 6 WASI imports, ${compileMs.toFixed(1)} ms)`
);

// 1. Live gkernel CIC self-check inside WebAssembly
{
  const r = await runGodelWasm(mod, ["self-check", "--json"], "");
  assert(r.exitCode === 0 && r.json && r.json.ok === true, `self-check failed: ${r.stdout} ${r.stderr}`);
  assert(
    r.json.plain.includes("23 CIC prelude defs accepted, forged False proof rejected"),
    `Unexpected self-check output: ${r.json.plain}`
  );
  console.log(`PASS [self-check] gkernel CIC prelude + forged False rejection (${r.wallMs.toFixed(1)} ms)`);
}

// 2. Prove `bsearch` -> 11/11 VCs PROVED+GKERNEL
{
  const src = presetById("bsearch").code;
  // Warm up once for steady-state V8 TurboFan timing as well as checking cold correctness
  const r = await runGodelWasm(mod, ["prove", "--json"], src);
  assert(r.exitCode === 0 && r.json && r.json.ok === true, `bsearch prove failed: ${r.stdout} ${r.stderr}`);
  assert(r.json.total_proved === 11 && r.json.total_gkernel === 11, `bsearch VCs mismatch: ${JSON.stringify(r.json)}`);
  assert(r.json.plain.includes("[PROVED+GKERNEL] bsearch (11/11 VCs"), `Missing PROVED+GKERNEL banner: ${r.json.plain}`);
  const rWarm = await runGodelWasm(mod, ["prove", "--json"], src);
  assert(rWarm.exitCode === 0 && rWarm.json?.ok === true, "bsearch warm prove failed");
  const vcMs = rWarm.json.decls.reduce((a, d) => a + d.elapsed_ms, 0);
  console.log(
    `PASS [prove] bsearch -> PROVED+GKERNEL (${rWarm.json.total_gkernel}/${rWarm.json.total_proved} VCs, gkernel=${vcMs} ms, total=${rWarm.wallMs.toFixed(1)} ms)`
  );
}

// 3. Prove `fast_sum` (induction + lemma + ghost) -> 6/6 VCs PROVED+GKERNEL
{
  const src = presetById("fast_sum").code;
  const r = await runGodelWasm(mod, ["prove", "--json"], src);
  assert(r.exitCode === 0 && r.json && r.json.ok === true, `fast_sum prove failed: ${r.stdout} ${r.stderr}`);
  assert(r.json.total_proved >= 6 && r.json.total_gkernel === r.json.total_proved, `fast_sum VCs mismatch: ${JSON.stringify(r.json)}`);
  assert(r.json.plain.includes("[PROVED+GKERNEL] sum_formula ("), `Missing sum_formula banner`);
  assert(r.json.plain.includes("[PROVED+GKERNEL] fast_sum ("), `Missing fast_sum banner`);
  const vcMs = r.json.decls.reduce((a, d) => a + d.elapsed_ms, 0);
  console.log(
    `PASS [prove] fast_sum -> PROVED+GKERNEL (${r.json.total_gkernel}/${r.json.total_proved} VCs, gkernel=${vcMs} ms, total=${r.wallMs.toFixed(1)} ms)`
  );
}

// 4. Prove `swar_pack` (bitvector + Karatsuba calc + exists) -> PROVED+GKERNEL
{
  const src = presetById("swar_pack").code;
  const r = await runGodelWasm(mod, ["prove", "--json"], src);
  assert(r.exitCode === 0 && r.json && r.json.ok === true, `swar_pack prove failed: ${r.stdout} ${r.stderr}`);
  assert(r.json.total_proved >= 4 && r.json.total_gkernel === r.json.total_proved, `swar_pack VCs mismatch: ${JSON.stringify(r.json)}`);
  assert(r.json.plain.includes("[PROVED+GKERNEL] pack_u16_be ("), `Missing pack_u16_be banner`);
  assert(r.json.plain.includes("[PROVED+GKERNEL] karatsuba_step ("), `Missing karatsuba_step banner`);
  const vcMs = r.json.decls.reduce((a, d) => a + d.elapsed_ms, 0);
  console.log(
    `PASS [prove] swar_pack -> PROVED+GKERNEL (${r.json.total_gkernel}/${r.json.total_proved} VCs, gkernel=${vcMs} ms, total=${r.wallMs.toFixed(1)} ms)`
  );
}

// 5. Prove buggy `clamp_max_bug` -> REFUTED with concrete counterexample `{ x = 1, hi = 0 }`
{
  const buggySrc = presetById("bug_postcond").code;
  const r = await runGodelWasm(mod, ["prove", "--json"], buggySrc);
  assert(r.exitCode === 1 && r.json && r.json.ok === false, `bug_postcond should fail: ${r.stdout}`);
  assert(r.json.total_refuted === 1, `Expected 1 refuted VC, got ${r.json.total_refuted}`);
  assert(r.json.plain.includes("counterexample: x = 1, hi = 0"), `Missing counterexample in output: ${r.json.plain}`);
  assert(r.json.ansi.includes("\x1b["), "Expected ANSI color codes in ansi output");
  const vcMs = r.json.decls.reduce((a, d) => a + d.elapsed_ms, 0);
  console.log(
    `PASS [prove] clamp_max_bug -> REFUTED with counterexample { x = 1, hi = 0 } (prover=${vcMs} ms, total=${r.wallMs.toFixed(1)} ms)`
  );

  // Verify fixing the bug turns it PROVED+GKERNEL!
  const fixedSrc = buggySrc.replace("\n  if x > hi { x } else { hi }", "\n  if x > hi { hi } else { x }");
  const rf = await runGodelWasm(mod, ["prove", "--json"], fixedSrc);
  assert(rf.exitCode === 0 && rf.json && rf.json.ok === true, `fixed clamp_max should prove: ${rf.stdout}`);
  assert(rf.json.total_refuted === 0 && rf.json.total_gkernel >= 1, `fixed clamp_max VCs mismatch: ${JSON.stringify(rf.json)}`);
  console.log(
    `PASS [prove] fixed clamp_max -> PROVED+GKERNEL (${rf.json.total_gkernel}/${rf.json.total_proved} VCs, total=${rf.wallMs.toFixed(1)} ms)`
  );
}

// 6. Check linear ownership & use-after-move rejection with rustc-style multi-span diagnostic
{
  const ownSrc = presetById("ownership").code;
  const r = await runGodelWasm(mod, ["check", "--json"], ownSrc);
  assert(r.exitCode === 1 && r.json && r.json.ok === false, `ownership error should fail check: ${r.stdout}`);
  assert(
    r.json.plain.includes("is moved here after it was already moved"),
    `Missing ownership error message: ${r.json.plain}`
  );
  assert(
    r.json.plain.includes("first moved here"),
    `Missing secondary move-origin span label: ${r.json.plain}`
  );
  assert(r.json.diagnostics.length >= 1 && r.json.diagnostics[0].line > 0, `Missing diagnostic line info`);
  console.log(
    `PASS [check] use-after-move -> rejected with multi-span rustc diagnostic (${r.wallMs.toFixed(1)} ms)`
  );
}

// 7. Check valid module (`bsearch`) -> ok
{
  const r = await runGodelWasm(mod, ["check", "--json"], presetById("bsearch").code);
  assert(r.exitCode === 0 && r.json && r.json.ok === true, `check bsearch failed: ${r.stdout}`);
  assert(r.json.plain.includes("playground.gl: ok"), `Unexpected check output: ${r.json.plain}`);
  console.log(`PASS [check] bsearch -> ok (${r.wallMs.toFixed(1)} ms)`);
}

// 8. Canonical formatter (`fmt`) -> AST-verified & idempotent
{
  const messy = "module demo.fmt\nfn   add  (x:u32,  y:u32)->u32{\n    let z=x+y\n    z\n}\n";
  const expected = "module demo.fmt\n\nfn add(x: u32, y: u32) -> u32 {\n  let z = x + y\n  z\n}\n";
  const r = await runGodelWasm(mod, ["fmt", "--json"], messy);
  assert(r.exitCode === 0 && r.json && r.json.ok === true, `fmt failed: ${r.stdout} ${r.stderr}`);
  assert(
    r.json.formatted === expected,
    `Unexpected formatted output:\nGOT: ${JSON.stringify(r.json.formatted)}\nEXP: ${JSON.stringify(expected)}`
  );
  // Idempotence check + plain CLI mode
  const rPlain = await runGodelWasm(mod, ["fmt", "--plain"], r.json.formatted);
  assert(rPlain.exitCode === 0 && rPlain.stdout === expected, `fmt --plain mismatch: ${JSON.stringify(rPlain.stdout)}`);
  console.log(`PASS [fmt] canonical AST-verified & idempotent formatting (${r.wallMs.toFixed(1)} ms)`);
}

console.log("\n=== ALL GODEL WEBASSEMBLY PLAYGROUND VERIFICATION CHECKS PASSED ===");
