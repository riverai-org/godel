#!/usr/bin/env bash
set -euo pipefail

# Build "Programming in Gödel" PDF and verify every included .gl program listing.
DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$DIR/../.." && pwd)"
cd "$ROOT"

GODEL="${GODEL:-}"
GODEL_REPO_ROOT="$ROOT"
if [ -z "$GODEL" ]; then
  for cand in "$ROOT/bin/godel" "$(command -v godel 2>/dev/null || true)"; do
    if [ -x "$cand" ]; then
      GODEL="$cand"
      GODEL_REPO_ROOT="$(cd "$(dirname "$cand")/.." && pwd)"
      break
    fi
  done
fi

if [ -n "$GODEL" ] && [ -x "$GODEL" ]; then
  echo "[1/7] Checking canonical .gl formatting & strict idiom lint (incl. 46 STRICT_RULES) across all 16 textbook listings..."
  "$GODEL" fmt --check docs/textbook/examples/*.gl
  "$GODEL" lint --strict --idiom docs/textbook/examples/*.gl
  STRICT_RULES="prove.artificial-fuel,prove.div-effect,prove.literal-truncating-cast,prove.wrapping-index,prove.vacuous-requires,idiom.inline-proof-in-exec,idiom.redundant-full-slice,idiom.bool-simplifiable,idiom.match-simplifiable,idiom.static-method-call,idiom.dotted-method-fn,idiom.local-std-reimpl,idiom.manual-clone,idiom.strtab-legacy,idiom.raw-id-mask,idiom.reserved-manifest-filename,idiom.fragmented-impl,idiom.namespace-struct,idiom.range-for-each,idiom.len-zero,idiom.else-after-return,idiom.collapsible-if,idiom.let-else,idiom.c-index-loop,idiom.stringly-error,idiom.option-map,idiom.prefer-std-par,test.bare-assert,test.boolean-assert-eq,hygiene.unused-import,hygiene.unused-private,hygiene.wildcard-import,hygiene.stale-allow,hygiene.stage-dag,perf.large-implicit-copy,perf.str-lit-roundtrip,perf.unreserved-vec-push,perf.redundant-clone,perf.prefer-graph,perf.alloc-in-lookup,perf.prefer-smallstr,perf.prefer-smallvec,perf.prefer-swiss,doc.midfile-inner-doc,doc.meta-chatter,doc.tautological-doc"
  "$GODEL" lint --strict --only="$STRICT_RULES" docs/textbook/examples/*.gl

  echo "[2/7] Type-, ownership-, linearity-, Send/Share-, and effect-checking all 16 listings..."
  for f in docs/textbook/examples/*.gl; do
    "$GODEL" check --no-cache --root "$GODEL_REPO_ROOT" --path "$GODEL_REPO_ROOT/pkg" "$f"
  done

  echo "[3/7] Proving formal contracts, Blackboard theorems, GPU kernels, & RTL FIFOs in gkernel..."
  for pf in \
    docs/textbook/examples/ch01_clamp.gl \
    docs/textbook/examples/ch06_blackboard_proofs.gl \
    docs/textbook/examples/ch06_bsearch_verified.gl \
    docs/textbook/examples/ch10_stdlib_storage_wire.gl \
    docs/textbook/examples/ch11_gpu_kernels.gl \
    docs/textbook/examples/ch11_gpu_swizzle.gl \
    docs/textbook/examples/ch12_rtl_hardware.gl \
    docs/textbook/examples/ch14_gkernel_handles.gl; do
    "$GODEL" prove --no-cache --root "$GODEL_REPO_ROOT" "$pf"
  done

  echo "[4/7] Executing all 15 host-runnable listings natively & running Ch. 1 unit tests..."
  "$GODEL" test --root "$GODEL_REPO_ROOT" docs/textbook/examples/ch01_clamp.gl >/dev/null
  RUN_BACKEND_ARGS=()
  case "$(uname -m)" in
    aarch64|arm64) RUN_BACKEND_ARGS=(--backend a64) ;;
  esac
  for f in docs/textbook/examples/*.gl; do
    if [ "$f" != "docs/textbook/examples/ch11_gpu_kernels.gl" ]; then
      "$GODEL" run "${RUN_BACKEND_ARGS[@]}" --root "$GODEL_REPO_ROOT" --path "$GODEL_REPO_ROOT/pkg" "$f" >/dev/null
    fi
  done

  echo "[5/7] Compiling Ch. 11 @[gpu_kernel] suite to PTX ISA 8.8 (sm_103) & auditing 0 spills..."
  TMP_WORK="$(mktemp -d "${TMPDIR:-/tmp}/gl-book-verify.XXXXXX")"
  trap 'rm -rf "$TMP_WORK"' EXIT
  "$GODEL" build --root "$GODEL_REPO_ROOT" --target nvptx64-sm103 \
    docs/textbook/examples/ch11_gpu_kernels.gl -o "$TMP_WORK/ch11.ptx" >/dev/null
  grep -q "\.version 8\.8" "$TMP_WORK/ch11.ptx"
  grep -q "\.target sm_103" "$TMP_WORK/ch11.ptx"
  if grep -q "\.local" "$TMP_WORK/ch11.ptx"; then
    echo "ERROR: unexpected .local spill in ch11.ptx" >&2
    exit 1
  fi

  echo "[6/7] Auditing constant-time / stack usage (Ch. 10)..."
  "$GODEL" build --root "$GODEL_REPO_ROOT" docs/textbook/examples/ch10_stdlib_storage_wire.gl \
    --verify-ct --print-stack -o "$TMP_WORK/ch10_bin" >/dev/null
fi

OUT_PDF="${OUT_PDF:-docs/godel-textbook.pdf}"
echo "[7/7] Compiling Typst textbook to $OUT_PDF..."
uv run --with typst python3 -c "
import sys, typst
out = sys.argv[1]
typst.compile('docs/textbook/book.typ', output=out)
print(f'Built {out}')
" "$OUT_PDF"
