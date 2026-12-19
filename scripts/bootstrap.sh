#!/usr/bin/env bash
set -euo pipefail

# Pure-Godel self-hosting bootstrap script (ZERO Rust, ZERO C, ZERO as/ld, ZERO Lean).
#
# Auto-detects the host OS & CPU architecture (`aarch64-linux`, `x86_64-linux`,
# `aarch64-apple-darwin`, `x86_64-apple-darwin`, overrideable via `TARGET=...`),
# rebuilds a standalone native `godel` compiler binary from an existing seed
# binary (`$SEED_GODEL`), and verifies a bit-for-bit SHA-256 self-compilation
# fixed point (`Stage-N == Stage-(N+1)`).
#
# Usage:
#   bash scripts/bootstrap.sh [--stages 1|2|3] [--dev] [-j|--jobs N] [--stage1 BIN] [SEED_GODEL] [OUT]
#   bash scripts/bootstrap.sh --fetch-seed DEST_BIN [TARGET]
#   bash scripts/bootstrap.sh --fetch-gbuild DEST_BIN [TARGET]
#   TARGET=aarch64-apple-darwin SEED_GODEL=./bin/godel-mac bash scripts/bootstrap.sh

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SEED_REPO="riverai-org/godel"
SEED_TAG="bootstrap-seed-v12"
# Pinned SHA-256 digests for bootstrap-seed-v12 (Embedded GSYS01 Sysroot, Option-A syntax, godel + gbuild, Stage-2==Stage-3)
SEED_SHA256_aarch64_linux="0a508ecbb1a1e7f1cadfc9b20852f865aa5683572c931049466588f0c1de946b"
SEED_SHA256_x86_64_linux="a02c55b0e340c6005dcc0997dd6ae007b8d05a3f9f5020f0dde9f0922ba24142"
SEED_SHA256_aarch64_apple_darwin="06e516760fa724ccc9aa85dc9784c8e91068b773fb58ee617ca88236ab8f1a08"
SEED_SHA256_x86_64_apple_darwin="f12673f4e54abb55f734337b6b1a1e469d59afaf0ea0eb737144f50a89190d27"
SEED_GZ_SHA256_aarch64_linux="2f4ffc8ee182fc095212a9d1302608f2bd86b3b123e5d73b7c5d490a6d44fdbb"
SEED_GZ_SHA256_x86_64_linux="60f57a810868f6097a7042e8ec5ff822ea3d9217e5f51d0c744bb68a3dad0bcc"
SEED_GZ_SHA256_aarch64_apple_darwin="38c9b100cba4546e048dd16cea14beb3f5898d5a7d1a4dd299bcf092339f7201"
SEED_GZ_SHA256_x86_64_apple_darwin="00237aa22029c28ae526c362443d4db6061adf535c3dd4ffb4edd06c544fd8cd"
# Pinned SHA-256 digests for prebuilt standalone `gbuild` CI client binaries (in bootstrap-seed-v12)
GBUILD_SHA256_aarch64_linux="08bd6e38a6b1be7cb089dc06dc186653f612d948c84fcd8ace5d03ab7fc63f46"
GBUILD_SHA256_x86_64_linux="6f87eb0c4a0e14ec8a8d2d015ca03cb27174bfc79ce809e07b4520ddb6e34197"
GBUILD_SHA256_aarch64_apple_darwin="88c906b842efd869bad32c3625241299578bc33c95f5638341bdfd179429c526"
GBUILD_SHA256_x86_64_apple_darwin="89d7efb96159958b0d3707128dc6bb63d12e47445fcb570c237d0ff94dfb4b68"
GBUILD_GZ_SHA256_aarch64_linux="83318e6ba267597ab935811a182ce30333ebf36acddc450e7d6f696cb7c3b885"
GBUILD_GZ_SHA256_x86_64_linux="bff087aceed61faa739d0ea7f2ae93aa731c7f5a41deae98689cf7854e9e991b"
GBUILD_GZ_SHA256_aarch64_apple_darwin="5555916d66460d1ec0edcdb02c898e1472ba0ac4c10102484a823a711a36d895"
GBUILD_GZ_SHA256_x86_64_apple_darwin="658136e15d6be76b9ce93e372c6c2e0fff32aaaaa2eb52b9e5b364195161a264"

detect_host_target() {
  if [ -n "${TARGET:-${GODEL_BOOTSTRAP_TARGET:-}}" ]; then
    echo "${TARGET:-${GODEL_BOOTSTRAP_TARGET}}"
    return
  fi
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    Darwin:arm64|Darwin:aarch64)
      echo "aarch64-apple-darwin"
      ;;
    Darwin:x86_64)
      echo "x86_64-apple-darwin"
      ;;
    Linux:aarch64|Linux:arm64)
      echo "aarch64-linux"
      ;;
    Linux:x86_64|Linux:amd64)
      echo "x86_64-linux"
      ;;
    *)
      echo "error: unsupported host platform '${os}/${arch}'; set TARGET=<triple> explicitly." >&2
      exit 2
      ;;
  esac
}

detect_host_jobs() {
  if [ -n "${BOOTSTRAP_JOBS:-${GODEL_JOBS:-}}" ]; then
    echo "${BOOTSTRAP_JOBS:-${GODEL_JOBS}}"
    return
  fi
  local n=""
  if [ "$(uname -s)" = "Darwin" ] && command -v sysctl >/dev/null 2>&1; then
    n="$(sysctl -n hw.logicalcpu 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || true)"
  elif command -v nproc >/dev/null 2>&1; then
    n="$(nproc 2>/dev/null || true)"
  elif command -v getconf >/dev/null 2>&1; then
    n="$(getconf _NPROCESSORS_ONLN 2>/dev/null || true)"
  fi
  case "$n" in
    ''|*[!0-9]*|0) echo "8" ;;
    *) echo "$n" ;;
  esac
}

file_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    openssl dgst -sha256 "$1" | awk '{print $NF}'
  fi
}

download_release_asset() {
  local tag="$1"
  local asset="$2"
  local dest_dir="$3"
  local url="https://github.com/${SEED_REPO}/releases/download/${tag}/${asset}"
  local dest_file="${dest_dir}/${asset}"

  if command -v curl >/dev/null 2>&1; then
    if curl -fsSL --retry 3 --retry-delay 2 -o "$dest_file" "$url" 2>/dev/null && [ -s "$dest_file" ]; then
      return 0
    fi
    rm -f "$dest_file"
  fi
  if command -v gh >/dev/null 2>&1; then
    if gh release download "$tag" -R "$SEED_REPO" -p "$asset" -D "$dest_dir"; then
      return 0
    fi
  fi
  echo "error: failed to download ${url} (curl failed and gh release download unavailable or failed)" >&2
  return 1
}

fetch_pinned_seed() (
  local dest_bin="$1"
  local target="${2:-$(detect_host_target)}"
  local use_zstd=0 ext key_var expected_sha asset tmp_work="" actual_sha tmp_bin=""
  trap 'rm -rf "${tmp_work:-}" "${tmp_bin:-}"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  if command -v zstd >/dev/null 2>&1 && [ "${GODEL_SEED_FORCE_GZ:-0}" != "1" ]; then
    use_zstd=1
    ext="zst"
    key_var="SEED_SHA256_${target//-/_}"
  else
    ext="gz"
    key_var="SEED_GZ_SHA256_${target//-/_}"
  fi

  expected_sha="${!key_var:-}"
  if [ -z "$expected_sha" ]; then
    echo "error: no pinned SHA-256 entry (${key_var}) for target '${target}'" >&2
    exit 2
  fi

  asset="godel-${target}.${ext}"
  tmp_work="$(mktemp -d "${TMPDIR:-/tmp}/godel-seed.XXXXXX")"

  echo "Fetching pinned Stage-0 seed: ${SEED_REPO}@${SEED_TAG}/${asset}..." >&2
  if ! download_release_asset "$SEED_TAG" "$asset" "$tmp_work"; then
    exit 1
  fi

  actual_sha="$(file_sha256 "$tmp_work/$asset")"
  if [ "$actual_sha" != "$expected_sha" ]; then
    echo "error: SHA-256 mismatch for $asset!" >&2
    echo "  expected: $expected_sha" >&2
    echo "  actual:   $actual_sha" >&2
    exit 1
  fi

  mkdir -p "$(dirname "$dest_bin")"
  tmp_bin="$(mktemp "$(dirname "$dest_bin")/.godel-seed.XXXXXX")"
  if [ "$use_zstd" = "1" ]; then
    zstd -d -f -q "$tmp_work/$asset" -o "$tmp_bin"
  else
    gunzip -c "$tmp_work/$asset" > "$tmp_bin"
  fi
  chmod 0755 "$tmp_bin"

  if [ "$(uname -s)" = "Darwin" ]; then
    xattr -c "$tmp_bin" 2>/dev/null || true
    command -v codesign >/dev/null 2>&1 && codesign -s - -i godel -f "$tmp_bin" >/dev/null 2>&1 || true
  fi

  rm -f "$dest_bin"
  mv -f "$tmp_bin" "$dest_bin"
  tmp_bin=""

  if ! "$dest_bin" --version >&2; then
    echo "error: Stage-0 seed failed --version smoke check on $target" >&2
    exit 1
  fi
  echo "Verified Stage-0 seed installed -> $dest_bin (tag=${SEED_TAG}, sha256=$actual_sha)" >&2
)

fetch_pinned_gmk() (
  local dest_bin="$1"
  local raw_target="${2:-$(detect_host_target)}"
  local norm_target asset_triple use_zstd=0 ext key_var expected_sha asset tmp_work="" actual_sha tmp_bin=""
  trap 'rm -rf "${tmp_work:-}" "${tmp_bin:-}"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  case "$raw_target" in
    aarch64-linux|aarch64-unknown-linux-gnu|linux-arm64)
      norm_target="aarch64-linux"
      asset_triple="aarch64-unknown-linux-gnu"
      ;;
    x86_64-linux|x86_64-unknown-linux-gnu|linux-x86_64)
      norm_target="x86_64-linux"
      asset_triple="x86_64-unknown-linux-gnu"
      ;;
    aarch64-apple-darwin|arm64-apple-darwin|darwin-arm64|macos-arm64|Darwin:arm64|Darwin:aarch64)
      norm_target="aarch64-apple-darwin"
      asset_triple="aarch64-apple-darwin"
      ;;
    x86_64-apple-darwin|darwin-x86_64|macos-x86_64|Darwin:x86_64)
      norm_target="x86_64-apple-darwin"
      asset_triple="x86_64-apple-darwin"
      ;;
    *)
      echo "error: no prebuilt gbuild release binary pinned for target '${raw_target}'" >&2
      exit 2
      ;;
  esac

  if command -v zstd >/dev/null 2>&1 && [ "${GODEL_SEED_FORCE_GZ:-0}" != "1" ]; then
    use_zstd=1
    ext="zst"
    key_var="GBUILD_SHA256_${norm_target//-/_}"
  else
    ext="gz"
    key_var="GBUILD_GZ_SHA256_${norm_target//-/_}"
  fi

  expected_sha="${!key_var:-}"
  if [ -z "$expected_sha" ]; then
    echo "error: no pinned SHA-256 entry (${key_var}) for target '${raw_target}'" >&2
    exit 2
  fi

  asset="gbuild-${asset_triple}.${ext}"
  tmp_work="$(mktemp -d "${TMPDIR:-/tmp}/gbuild-client.XXXXXX")"

  echo "Fetching pinned gbuild CI client: ${SEED_REPO}@${SEED_TAG}/${asset}..." >&2
  if ! download_release_asset "$SEED_TAG" "$asset" "$tmp_work"; then
    exit 1
  fi

  actual_sha="$(file_sha256 "$tmp_work/$asset")"
  if [ "$actual_sha" != "$expected_sha" ]; then
    echo "error: SHA-256 mismatch for $asset!" >&2
    echo "  expected: $expected_sha" >&2
    echo "  actual:   $actual_sha" >&2
    exit 1
  fi

  mkdir -p "$(dirname "$dest_bin")"
  tmp_bin="$(mktemp "$(dirname "$dest_bin")/.gbuild-client.XXXXXX")"
  if [ "$use_zstd" = "1" ]; then
    zstd -d -f -q "$tmp_work/$asset" -o "$tmp_bin"
  else
    gunzip -c "$tmp_work/$asset" > "$tmp_bin"
  fi
  chmod 0755 "$tmp_bin"

  if [ "$(uname -s)" = "Darwin" ]; then
    xattr -c "$tmp_bin" 2>/dev/null || true
    command -v codesign >/dev/null 2>&1 && codesign -s - -i gbuild -f "$tmp_bin" >/dev/null 2>&1 || true
  fi

  rm -f "$dest_bin"
  mv -f "$tmp_bin" "$dest_bin"
  tmp_bin=""

  if ! "$dest_bin" --version >&2; then
    echo "error: prebuilt gbuild failed --version smoke check on $norm_target" >&2
    exit 1
  fi
  echo "Verified prebuilt gbuild installed -> $dest_bin (tag=${SEED_TAG}, sha256=$actual_sha)" >&2
)

STAGES="${BOOTSTRAP_STAGES:-3}"
DEV_MODE=0
WRITE_SYSROOT="${BOOTSTRAP_WRITE_SYSROOT:-0}"
CLI_JOBS=""
PREBUILT_STAGE1=""
FETCH_ONLY=0
FETCH_GMK_ONLY=0
POS_ARGS=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stages)
      if [ "$#" -lt 2 ]; then
        echo "error: --stages requires an argument (1, 2, or 3)" >&2
        exit 2
      fi
      STAGES="$2"
      shift 2
      ;;
    --stages=*)
      STAGES="${1#*=}"
      shift
      ;;
    --dev)
      DEV_MODE=1
      if [ -z "${BOOTSTRAP_STAGES:-}" ]; then
        STAGES="1"
      fi
      shift
      ;;
    -j|--jobs)
      if [ "$#" -lt 2 ]; then
        echo "error: $1 requires a positive worker count" >&2
        exit 2
      fi
      CLI_JOBS="$2"
      shift 2
      ;;
    --jobs=*|-j=*)
      CLI_JOBS="${1#*=}"
      shift
      ;;
    -j[0-9]*)
      CLI_JOBS="${1#-j}"
      shift
      ;;
    --stage1)
      if [ "$#" -lt 2 ]; then
        echo "error: --stage1 requires a path to a prebuilt Stage-1 binary" >&2
        exit 2
      fi
      PREBUILT_STAGE1="$2"
      shift 2
      ;;
    --stage1=*)
      PREBUILT_STAGE1="${1#*=}"
      shift
      ;;
    --write-sysroot)
      WRITE_SYSROOT=1
      shift
      ;;
    --fetch-seed)
      FETCH_ONLY=1
      shift
      ;;
    --fetch-gbuild|--fetch-gmk)
      FETCH_GMK_ONLY=1
      shift
      ;;
    -h|--help)
      echo "Usage: bash scripts/bootstrap.sh [--stages 1|2|3] [--dev] [--write-sysroot] [-j|--jobs N] [--stage1 BIN] [SEED_GODEL] [OUT]"
      echo "       bash scripts/bootstrap.sh --fetch-seed DEST_BIN [TARGET]"
      echo "       bash scripts/bootstrap.sh --fetch-gbuild DEST_BIN [TARGET]"
      exit 0
      ;;
    --)
      shift
      while [ "$#" -gt 0 ]; do
        POS_ARGS+=("$1")
        shift
      done
      ;;
    -*)
      echo "error: unknown option '$1'" >&2
      exit 2
      ;;
    *)
      POS_ARGS+=("$1")
      shift
      ;;
  esac
done

if [ "$FETCH_ONLY" = "1" ]; then
  fetch_pinned_seed "${POS_ARGS[0]:-$ROOT/bin/godel}" "${POS_ARGS[1]:-$(detect_host_target)}"
  exit 0
fi

if [ "$FETCH_GMK_ONLY" = "1" ]; then
  fetch_pinned_gmk "${POS_ARGS[0]:-$ROOT/bin/gbuild}" "${POS_ARGS[1]:-$(detect_host_target)}"
  exit 0
fi

case "$STAGES" in
  1|2|3) ;;
  *)
    echo "error: invalid --stages value '$STAGES' (expected 1, 2, or 3)" >&2
    exit 2
    ;;
esac

HOST_TARGET="$(detect_host_target)"
HOST_JOBS="${CLI_JOBS:-$(detect_host_jobs)}"
USER_SPECIFIED_SEED=0
if [ -n "${POS_ARGS[0]:-}" ] || [ -n "${SEED_GODEL:-}" ] || [ -n "${GODEL:-}" ]; then
  USER_SPECIFIED_SEED=1
fi
if [ -n "$PREBUILT_STAGE1" ]; then
  if [ "${#POS_ARGS[@]}" -ge 2 ]; then
    SEED_GODEL="${POS_ARGS[0]}"
    OUT="${POS_ARGS[1]}"
  elif [ "${#POS_ARGS[@]}" -eq 1 ]; then
    SEED_GODEL=""
    OUT="${POS_ARGS[0]}"
  else
    SEED_GODEL=""
    OUT="${OUT:-$ROOT/bin/godel}"
  fi
else
  SEED_GODEL="${POS_ARGS[0]:-${SEED_GODEL:-}}"
  OUT="${POS_ARGS[1]:-${OUT:-$ROOT/bin/godel}}"
fi
KEEP_STAGES="${KEEP_STAGES:-0}"

is_runnable_seed() {
  local bin="$1"
  [ -n "$bin" ] && [ -x "$bin" ] && "$bin" --version >/dev/null 2>&1
}

is_legacy_singlethread_darwin_seed() {
  local bin="$1"
  [ "$(uname -s)" = "Darwin" ] || return 1
  ! LC_ALL=C grep -qa '_pthread_create' "$bin" 2>/dev/null
}

if [ -n "$PREBUILT_STAGE1" ]; then
  if ! is_runnable_seed "$PREBUILT_STAGE1"; then
    echo "error: --stage1 binary is not runnable: $PREBUILT_STAGE1" >&2
    exit 2
  fi
else
  if [ -z "$SEED_GODEL" ]; then
    for cand in \
      "${GODEL:-}" \
      "$ROOT/bin/godel" \
      "$ROOT/bin/godel-mac" \
      "$(command -v godel 2>/dev/null || true)"; do
      case "$cand" in
        ""|*/compiler/target/*) continue ;;
      esac
      if is_runnable_seed "$cand"; then
        if [ "$USER_SPECIFIED_SEED" = "0" ] && [ "${FETCH_SEED:-1}" = "1" ] && (command -v curl >/dev/null 2>&1 || command -v gh >/dev/null 2>&1) && is_legacy_singlethread_darwin_seed "$cand"; then
          echo "  note: local seed '$cand' predates macOS pthread multithreading; upgrading to ${SEED_TAG}..." >&2
          continue
        fi
        SEED_GODEL="$cand"
        break
      fi
    done
  fi

  if [ -z "$SEED_GODEL" ] && [ "${FETCH_SEED:-1}" = "1" ]; then
    fetch_pinned_seed "$ROOT/bin/godel" "$HOST_TARGET"
    SEED_GODEL="$ROOT/bin/godel"
  fi

  if [ -z "$SEED_GODEL" ] || ! is_runnable_seed "$SEED_GODEL"; then
    echo "error: no runnable pure-Godel seed binary found for host (${HOST_TARGET})." >&2
    echo "Set SEED_GODEL=/path/to/godel (e.g. ./bin/godel-mac on macOS) or pass it as arg 1." >&2
    exit 2
  fi
  case "$SEED_GODEL" in
    /*) ;;
    *) SEED_GODEL="$(cd "$(dirname "$SEED_GODEL")" && pwd)/$(basename "$SEED_GODEL")" ;;
  esac
fi

WORK_DIR="${WORK_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/godel-bootstrap.XXXXXX")}"
mkdir -p "$WORK_DIR"
SYSROOT_BACKUP=""
bootstrap_cleanup() {
  if [ -n "${SYSROOT_BACKUP:-}" ] && [ -f "$SYSROOT_BACKUP" ]; then
    cp -f "$SYSROOT_BACKUP" "$ROOT/godelc/cli/embedded_sysroot.gl" || true
  fi
  if [ "$KEEP_STAGES" != "1" ]; then
    rm -rf "$WORK_DIR"
  fi
}
trap 'bootstrap_cleanup' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

now_ms() {
  if command -v python3 >/dev/null 2>&1; then
    python3 -c 'import time; print(int(time.time() * 1000))'
  else
    echo $(( $(date +%s) * 1000 ))
  fi
}

file_size_bytes() {
  if stat -c '%s' "$1" >/dev/null 2>&1; then
    stat -c '%s' "$1"
  elif stat -f '%z' "$1" >/dev/null 2>&1; then
    stat -f '%z' "$1"
  else
    wc -c < "$1" | tr -d '[:space:]'
  fi
}

run_stage() {
  local label="$1"
  local compiler="$2"
  local dest="$3"
  local t0 t1 dt sz sha
  local -a build_flags=(--no-cache --jobs "$HOST_JOBS" --target "$HOST_TARGET")
  if [ "$DEV_MODE" != "1" ]; then
    build_flags+=(--release)
  fi
  t0="$(now_ms)"
  if ! "$compiler" build "${build_flags[@]}" godelc/cli/godel.gl -o "$dest" >&2 || [ ! -s "$dest" ]; then
    echo "error: $label compilation failed" >&2
    exit 1
  fi
  chmod 0755 "$dest"
  if [ "$(uname -s)" = "Darwin" ]; then
    xattr -c "$dest" 2>/dev/null || true
    command -v codesign >/dev/null 2>&1 && codesign -s - -i godel -f "$dest" >/dev/null 2>&1 || true
  fi
  t1="$(now_ms)"
  dt=$((t1 - t0))
  sz="$(file_size_bytes "$dest")"
  sha="$(file_sha256 "$dest")"
  printf "  %-8s %6d ms  %10d bytes  sha256=%s\n" "$label" "$dt" "$sz" "$sha" >&2
  echo "$sha"
}

if [ -f "$ROOT/scripts/gen_embedded_sysroot.py" ] && [ -f "$ROOT/godelc/cli/embedded_sysroot.gl" ] && command -v python3 >/dev/null 2>&1; then
  if ! python3 "$ROOT/scripts/gen_embedded_sysroot.py" --check --root "$ROOT" >/dev/null 2>&1; then
    if [ "$WRITE_SYSROOT" != "1" ]; then
      SYSROOT_BACKUP="$WORK_DIR/embedded_sysroot.gl.orig"
      cp "$ROOT/godelc/cli/embedded_sysroot.gl" "$SYSROOT_BACKUP"
    fi
    python3 "$ROOT/scripts/gen_embedded_sysroot.py" --write --root "$ROOT"
  fi
fi

echo "=== Godel Pure Self-Host Bootstrap ==="
echo "  root:   $ROOT"
echo "  target: $HOST_TARGET"
echo "  jobs:   $HOST_JOBS"
echo "  stages: $STAGES$([ "$DEV_MODE" = "1" ] && printf ' (dev)' || true)"
if [ -n "$PREBUILT_STAGE1" ]; then
  echo "  stage1: $PREBUILT_STAGE1 (prebuilt)"
else
  echo "  seed:   $SEED_GODEL"
fi
echo "  out:    $OUT"

S1="$WORK_DIR/godel-stage1"
S2="$WORK_DIR/godel-stage2"
S3="$WORK_DIR/godel-stage3"
S4="$WORK_DIR/godel-stage4"

needs_flat_bridge() {
  local bin="$1"
  [ -f "$ROOT/godelc/codegen/rt.gl" ] || return 1
  local probe="$WORK_DIR/probe_seed.gl"
  printf 'module probe_seed_layout\nfn main() -> Unit = ()\n' > "$probe"
  ! "$bin" check --no-cache "$probe" >/dev/null 2>&1
}

needs_stage_bridge() {
  local bin="$1"
  [ -f "$ROOT/godelc/elab/load/eload.gl" ] || return 1
  local probe="$WORK_DIR/probe_subdir_seed.gl"
  printf 'module godelc.elab.load.eload\nimport std.sync.{raw_load_u64}\npub fn _probe(p: u64) -> u64 = raw_load_u64(p)\n' > "$probe"
  ! "$bin" check --no-cache "$probe" >/dev/null 2>&1
}

needs_prefix_bridge() {
  local bin="$1"
  [ -f "$ROOT/godelc/lin/scalar/opt.gl" ] || return 1
  local probe="$WORK_DIR/probe_prefix_seed.gl"
  printf 'module godelc.lin.scalar.opt\nimport std.sync.{raw_load_u64}\npub fn _probe(p: u64) -> u64 = raw_load_u64(p)\n' > "$probe"
  ! "$bin" check --no-cache "$probe" >/dev/null 2>&1
}

if [ -n "$PREBUILT_STAGE1" ]; then
  S1="$PREBUILT_STAGE1"
  SHA1="$(file_sha256 "$S1")"
  printf "  %-8s %6d ms  %10d bytes  sha256=%s (prebuilt)\n" "Stage-1" 0 "$(file_size_bytes "$S1")" "$SHA1" >&2
else
  if needs_flat_bridge "$SEED_GODEL"; then
    echo "  bridge: pre-reorg seed detected; compiling temporary Stage-0 bridge..." >&2
    BRIDGE_DIR="$WORK_DIR/bridge-root"
    S0_BRIDGE="$WORK_DIR/godel-stage0-bridge"
    BRIDGE_ENTRY="$(python3 "$ROOT/scripts/reorganize_godelc_stages.py" --make-bridge "$BRIDGE_DIR")"
    t0="$(now_ms)"
    if ! (cd "$BRIDGE_DIR" && "$SEED_GODEL" build --no-cache --jobs "$HOST_JOBS" --target "$HOST_TARGET" "$BRIDGE_ENTRY" -o "$S0_BRIDGE") >&2 || [ ! -s "$S0_BRIDGE" ]; then
      echo "error: Stage-0 bridge compilation failed" >&2
      exit 1
    fi
    chmod 0755 "$S0_BRIDGE"
    if [ "$(uname -s)" = "Darwin" ]; then
      xattr -c "$S0_BRIDGE" 2>/dev/null || true
      command -v codesign >/dev/null 2>&1 && codesign -s - -i godel -f "$S0_BRIDGE" >/dev/null 2>&1 || true
    fi
    dt=$(( $(now_ms) - t0 ))
    printf "  %-8s %6d ms  %10d bytes  sha256=%s\n" "Stage-0" "$dt" "$(file_size_bytes "$S0_BRIDGE")" "$(file_sha256 "$S0_BRIDGE")" >&2
    SEED_GODEL="$S0_BRIDGE"
  elif needs_stage_bridge "$SEED_GODEL"; then
    echo "  bridge: pre-subdir seed detected; compiling temporary Stage-0 bridge..." >&2
    BRIDGE_DIR="$WORK_DIR/bridge-stage-root"
    S0_BRIDGE="$WORK_DIR/godel-stage0-bridge"
    BRIDGE_ENTRY="$(python3 "$ROOT/scripts/reorganize_godelc_stages.py" --make-stage-bridge "$BRIDGE_DIR")"
    t0="$(now_ms)"
    if ! (cd "$BRIDGE_DIR" && "$SEED_GODEL" build --no-cache --jobs "$HOST_JOBS" --target "$HOST_TARGET" "$BRIDGE_ENTRY" -o "$S0_BRIDGE") >&2 || [ ! -s "$S0_BRIDGE" ]; then
      echo "error: Stage-0 subdir bridge compilation failed" >&2
      exit 1
    fi
    chmod 0755 "$S0_BRIDGE"
    if [ "$(uname -s)" = "Darwin" ]; then
      xattr -c "$S0_BRIDGE" 2>/dev/null || true
      command -v codesign >/dev/null 2>&1 && codesign -s - -i godel -f "$S0_BRIDGE" >/dev/null 2>&1 || true
    fi
    dt=$(( $(now_ms) - t0 ))
    printf "  %-8s %6d ms  %10d bytes  sha256=%s\n" "Stage-0" "$dt" "$(file_size_bytes "$S0_BRIDGE")" "$(file_sha256 "$S0_BRIDGE")" >&2
    SEED_GODEL="$S0_BRIDGE"
  elif needs_prefix_bridge "$SEED_GODEL"; then
    echo "  bridge: pre-prefix-strip seed detected; compiling temporary Stage-0 bridge..." >&2
    BRIDGE_DIR="$WORK_DIR/bridge-prefix-root"
    S0_BRIDGE="$WORK_DIR/godel-stage0-bridge"
    BRIDGE_ENTRY="$(python3 "$ROOT/scripts/reorganize_godelc_stages.py" --make-prefix-bridge "$BRIDGE_DIR")"
    t0="$(now_ms)"
    if ! (cd "$BRIDGE_DIR" && "$SEED_GODEL" build --no-cache --jobs "$HOST_JOBS" --target "$HOST_TARGET" "$BRIDGE_ENTRY" -o "$S0_BRIDGE") >&2 || [ ! -s "$S0_BRIDGE" ]; then
      echo "error: Stage-0 prefix bridge compilation failed" >&2
      exit 1
    fi
    chmod 0755 "$S0_BRIDGE"
    if [ "$(uname -s)" = "Darwin" ]; then
      xattr -c "$S0_BRIDGE" 2>/dev/null || true
      command -v codesign >/dev/null 2>&1 && codesign -s - -i godel -f "$S0_BRIDGE" >/dev/null 2>&1 || true
    fi
    dt=$(( $(now_ms) - t0 ))
    printf "  %-8s %6d ms  %10d bytes  sha256=%s\n" "Stage-0" "$dt" "$(file_size_bytes "$S0_BRIDGE")" "$(file_sha256 "$S0_BRIDGE")" >&2
    SEED_GODEL="$S0_BRIDGE"
  fi

  SHA1="$(run_stage "Stage-1" "$SEED_GODEL" "$S1")"
fi

FINAL_BIN=""
FINAL_SHA=""
if [ "$STAGES" = "1" ]; then
  echo "1-STAGE SELF-HOST BUILT ($HOST_TARGET): Stage-1 (sha256=$SHA1)"
  FINAL_BIN="$S1"
  FINAL_SHA="$SHA1"
elif [ "$STAGES" = "2" ]; then
  SHA2="$(run_stage "Stage-2" "$S1" "$S2")"
  echo "2-STAGE SELF-HOST VERIFIED ($HOST_TARGET): Stage-1 -> Stage-2 (sha256=$SHA2)"
  FINAL_BIN="$S2"
  FINAL_SHA="$SHA2"
else
  SHA2="$(run_stage "Stage-2" "$S1" "$S2")"
  SHA3="$(run_stage "Stage-3" "$S2" "$S3")"
  if [ "$SHA2" = "$SHA3" ]; then
    echo "FIXED POINT VERIFIED ($HOST_TARGET): Stage-2 == Stage-3 (sha256=$SHA3)"
    FINAL_BIN="$S3"
    FINAL_SHA="$SHA3"
  else
    echo "Stage-2 != Stage-3 (seed ABI/codegen changed); running Stage-4..."
    SHA4="$(run_stage "Stage-4" "$S3" "$S4")"
    if [ "$SHA3" = "$SHA4" ]; then
      echo "FIXED POINT VERIFIED ($HOST_TARGET): Stage-3 == Stage-4 (sha256=$SHA4)"
      FINAL_BIN="$S4"
      FINAL_SHA="$SHA4"
    else
      echo "ERROR: bootstrap did not converge to a fixed point!" >&2
      echo "  Stage-1: $SHA1" >&2
      echo "  Stage-2: $SHA2" >&2
      echo "  Stage-3: $SHA3" >&2
      echo "  Stage-4: $SHA4" >&2
      exit 1
    fi
  fi
fi

if [ -f "$ROOT/tests/ux_trycmd/run_ux_suite.py" ] && command -v python3 >/dev/null 2>&1; then
  echo "Running black-box UX, PTY, & negative-soundness regression gate (ux_trycmd)..." >&2
  if ! python3 "$ROOT/tests/ux_trycmd/run_ux_suite.py" --godel "$FINAL_BIN" --gate; then
    echo "ERROR: $FINAL_BIN failed black-box UX / soundness regression gate (tests/ux_trycmd); refusing to install!" >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "$OUT")"
TMP_OUT="${OUT}.tmp.$$"
cp "$FINAL_BIN" "$TMP_OUT"
chmod 0755 "$TMP_OUT"
if [ "$(uname -s)" = "Darwin" ]; then
  xattr -c "$TMP_OUT" 2>/dev/null || true
  command -v codesign >/dev/null 2>&1 && codesign -s - -i godel -f "$TMP_OUT" >/dev/null 2>&1 || true
fi
rm -f "$OUT"
mv -f "$TMP_OUT" "$OUT"

if [ "$STAGES" = "1" ]; then
  echo "Installed 1-stage self-hosted pure-Godel compiler ($HOST_TARGET) -> $OUT (sha256=$FINAL_SHA)"
elif [ "$STAGES" = "2" ]; then
  echo "Installed 2-stage self-hosted pure-Godel compiler ($HOST_TARGET) -> $OUT (sha256=$FINAL_SHA)"
else
  echo "Installed fixed-point pure-Godel compiler ($HOST_TARGET) -> $OUT (sha256=$FINAL_SHA)"
fi
