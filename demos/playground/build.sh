#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$ROOT"

DIST="$SCRIPT_DIR/dist"
mkdir -p "$DIST"

echo "=== [1/3] Embedding godelc/codegen/rt.gl + core std/*.gl modules ==="
python3 "$SCRIPT_DIR/gen_embedded_std.py"

echo "=== [2/3] Compiling demos/playground/playground_driver.gl -> wasm32-wasi ==="
GODEL="${GODEL:-$ROOT/bin/godel}"
WASM_OUT="$DIST/godel_playground.wasm"
"$GODEL" build demos/playground/playground_driver.gl --target wasm32-wasi --root "$ROOT" -o "$WASM_OUT"
ls -lh "$WASM_OUT"

echo "=== [3/3] Validating WebAssembly bytecode in Node.js V8 ==="
node --input-type=module -e '
import fs from "node:fs";
const p = process.argv[1];
const b = fs.readFileSync(p);
if (!WebAssembly.validate(b)) {
  console.error("FAIL: WebAssembly.validate rejected " + p);
  process.exit(1);
}
const m = await WebAssembly.compile(b);
const imps = WebAssembly.Module.imports(m).map(i => `${i.module}.${i.name}`);
console.log(`PASS: ${p} (${(b.length / 1048576).toFixed(2)} MiB), imports (${imps.length}): ${imps.join(", ")}`);
' "$WASM_OUT"

echo ""
echo "Built $WASM_OUT"
echo "Run end-to-end verification: node demos/playground/verify_playground.mjs"
echo "Serve web UI locally:        python3 -m http.server 8080 -d demos/playground"
