#!/bin/sh
set -eu

# Standalone installer for the Gödel compiler (`godel`) and build tool (`gbuild`).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/riverai-org/godel/main/scripts/install.sh | sh
#
# Optional environment variables:
#   GODEL_VERSION      Release tag to install (default: latest published release,
#                      falling back to bootstrap-seed-v12 if none has assets yet)
#   GODEL_REPO         GitHub repository (default: riverai-org/godel)
#   GODEL_INSTALL_DIR  Installation directory (default: $HOME/.godel/bin)
#   GODEL_FORCE_GZ     Set to 1 to force .gz downloads even if zstd is installed

GODEL_REPO="${GODEL_REPO:-riverai-org/godel}"
GODEL_FALLBACK_VERSION="bootstrap-seed-v12"
GODEL_VERSION_EXPLICIT="${GODEL_VERSION:-}"
GODEL_VERSION=""
GODEL_FORCE_GZ="${GODEL_FORCE_GZ:-0}"

die() {
  printf 'error: %s\n' "$1" >&2
  exit 1
}

if [ -n "${GODEL_INSTALL_DIR:-}" ]; then
  INSTALL_DIR="$GODEL_INSTALL_DIR"
elif [ -n "${HOME:-}" ]; then
  INSTALL_DIR="${HOME}/.godel/bin"
else
  die "HOME is unset; set GODEL_INSTALL_DIR explicitly"
fi

is_hex64() {
  [ "${#1}" -eq 64 ] || return 1
  case "$1" in
    *[!0-9a-fA-F]*) return 1 ;;
    *) return 0 ;;
  esac
}

detect_target() {
  os="$(uname -s)"
  arch="$(uname -m)"
  case "${os}:${arch}" in
    Linux:aarch64|Linux:arm64)   printf '%s\n' "aarch64-linux" ;;
    Linux:x86_64|Linux:amd64)    printf '%s\n' "x86_64-linux" ;;
    Darwin:arm64|Darwin:aarch64) printf '%s\n' "aarch64-apple-darwin" ;;
    Darwin:x86_64)               printf '%s\n' "x86_64-apple-darwin" ;;
    *)
      die "unsupported platform '${os}/${arch}' (supported: Linux/Darwin on aarch64/arm64 and x86_64)"
      ;;
  esac
}

file_sha256() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  elif command -v openssl >/dev/null 2>&1; then
    openssl dgst -sha256 "$1" | awk '{print $NF}'
  else
    die "no SHA-256 tool found (need sha256sum, shasum, or openssl)"
  fi
}

try_download_asset() {
  tag="$1"
  asset="$2"
  dest_dir="$3"
  url="https://github.com/${GODEL_REPO}/releases/download/${tag}/${asset}"
  dest_file="${dest_dir}/${asset}"

  if command -v curl >/dev/null 2>&1; then
    if curl -fsSL --retry 3 --retry-delay 2 -o "$dest_file" "$url" 2>/dev/null && [ -s "$dest_file" ]; then
      return 0
    fi
    rm -f "$dest_file"
  fi
  if command -v gh >/dev/null 2>&1; then
    if gh release download "$tag" -R "$GODEL_REPO" -p "$asset" -D "$dest_dir" >/dev/null 2>&1 && [ -s "$dest_file" ]; then
      return 0
    fi
    rm -f "$dest_file"
  fi
  return 1
}

download_asset() {
  asset="$1"
  dest_dir="$2"
  if try_download_asset "$GODEL_VERSION" "$asset" "$dest_dir"; then
    return 0
  fi
  die "failed to download https://github.com/${GODEL_REPO}/releases/download/${GODEL_VERSION}/${asset}"
}

resolve_latest_tag() {
  latest_url="https://github.com/${GODEL_REPO}/releases/latest"
  if command -v curl >/dev/null 2>&1; then
    eff_url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$latest_url" 2>/dev/null || true)"
    case "$eff_url" in
      */releases/tag/*)
        tag="${eff_url##*/releases/tag/}"
        tag="${tag%%[?#]*}"
        if [ -n "$tag" ]; then
          printf '%s\n' "$tag"
          return 0
        fi
        ;;
    esac
  fi
  if command -v gh >/dev/null 2>&1; then
    tag="$(gh release view -R "$GODEL_REPO" --json tagName -q .tagName 2>/dev/null || true)"
    if [ -n "$tag" ]; then
      printf '%s\n' "$tag"
      return 0
    fi
  fi
  return 1
}

expected_sha256() {
  sums_file="$1"
  asset="$2"
  awk -v f="$asset" '$2 == f || $2 == ("*" f) { print $1; exit }' "$sums_file"
}

resolve_release_and_sums() {
  target="$1"
  gbuild_target="$2"
  ext="$3"
  work_dir="$4"
  sums_file="${work_dir}/SHA256SUMS"
  godel_asset="godel-${target}.${ext}"
  gbuild_asset="gbuild-${gbuild_target}.${ext}"

  if [ -n "$GODEL_VERSION_EXPLICIT" ] && [ "$GODEL_VERSION_EXPLICIT" != "latest" ]; then
    GODEL_VERSION="$GODEL_VERSION_EXPLICIT"
    download_asset "SHA256SUMS" "$work_dir"
    return 0
  fi

  candidate="$(resolve_latest_tag || true)"
  if [ -n "$candidate" ]; then
    if try_download_asset "$candidate" "SHA256SUMS" "$work_dir"; then
      g_sha="$(expected_sha256 "$sums_file" "$godel_asset" | tr 'A-F' 'a-f')"
      b_sha="$(expected_sha256 "$sums_file" "$gbuild_asset" | tr 'A-F' 'a-f')"
      if is_hex64 "$g_sha" && is_hex64 "$b_sha"; then
        GODEL_VERSION="$candidate"
        return 0
      fi
      rm -f "$sums_file"
    fi
    printf 'note: latest release %s does not yet publish %s/%s; falling back to %s\n' \
      "$candidate" "$godel_asset" "$gbuild_asset" "$GODEL_FALLBACK_VERSION" >&2
  fi

  GODEL_VERSION="$GODEL_FALLBACK_VERSION"
  download_asset "SHA256SUMS" "$work_dir"
}

install_tool() {
  tool="$1"
  target="$2"
  ext="$3"
  use_zstd="$4"
  work_dir="$5"
  sums_file="$6"

  asset="${tool}-${target}.${ext}"
  printf 'Downloading %s (%s)...\n' "$tool" "$asset" >&2
  download_asset "$asset" "$work_dir"

  expected="$(expected_sha256 "$sums_file" "$asset" | tr 'A-F' 'a-f')"
  if ! is_hex64 "$expected"; then
    die "invalid or missing SHA256SUMS entry for ${asset}"
  fi

  actual="$(file_sha256 "${work_dir}/${asset}" | tr 'A-F' 'a-f')"
  if [ "$actual" != "$expected" ]; then
    printf 'error: SHA-256 mismatch for %s\n  expected: %s\n  actual:   %s\n' \
      "$asset" "$expected" "$actual" >&2
    exit 1
  fi

  unpacked="${work_dir}/${tool}"
  if [ "$use_zstd" = "1" ]; then
    zstd -d -f -q "${work_dir}/${asset}" -o "$unpacked"
  else
    gzip -dc "${work_dir}/${asset}" > "$unpacked"
  fi
  chmod 0755 "$unpacked"

  if [ "$(uname -s)" = "Darwin" ]; then
    xattr -c "$unpacked" 2>/dev/null || true
    if command -v codesign >/dev/null 2>&1; then
      codesign -s - -i "$tool" -f "$unpacked" >/dev/null 2>&1 || true
    fi
  fi

  tmp_bin="$(mktemp "${INSTALL_DIR}/.${tool}.tmp.XXXXXX")"
  if ! cp "$unpacked" "$tmp_bin"; then
    rm -f "$tmp_bin"
    die "failed to stage ${tool} into ${INSTALL_DIR}"
  fi
  chmod 0755 "$tmp_bin"
  rm -f "${INSTALL_DIR}/${tool}"
  if ! mv -f "$tmp_bin" "${INSTALL_DIR}/${tool}"; then
    rm -f "$tmp_bin"
    die "failed to install ${tool} into ${INSTALL_DIR}"
  fi
  printf 'Verified & installed %s -> %s/%s (sha256=%s)\n' \
    "$tool" "$INSTALL_DIR" "$tool" "$actual" >&2
}

main() {
  target="$(detect_target)"
  use_zstd="0"
  ext="gz"
  if command -v zstd >/dev/null 2>&1 && [ "$GODEL_FORCE_GZ" != "1" ]; then
    use_zstd="1"
    ext="zst"
  elif ! command -v gzip >/dev/null 2>&1; then
    die "neither zstd nor gzip is available to unpack release archives"
  fi

  work_dir="$(mktemp -d "${TMPDIR:-/tmp}/godel-install.XXXXXX")"
  trap 'rm -rf "$work_dir"' EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  mkdir -p "$INSTALL_DIR"

  gbuild_target="$target"
  case "$target" in
    aarch64-linux) gbuild_target="aarch64-unknown-linux-gnu" ;;
    x86_64-linux) gbuild_target="x86_64-unknown-linux-gnu" ;;
  esac

  resolve_release_and_sums "$target" "$gbuild_target" "$ext" "$work_dir"
  sums_file="${work_dir}/SHA256SUMS"

  printf 'Installing Gödel toolchain (%s, %s)...\n' "$GODEL_VERSION" "$target" >&2

  install_tool "godel" "$target" "$ext" "$use_zstd" "$work_dir" "$sums_file"
  install_tool "gbuild" "$gbuild_target" "$ext" "$use_zstd" "$work_dir" "$sums_file"

  if ! "${INSTALL_DIR}/godel" --version >&2; then
    die "installed godel binary failed --version smoke check"
  fi
  if ! "${INSTALL_DIR}/gbuild" --version >&2; then
    die "installed gbuild binary failed --version smoke check"
  fi

  case ":${PATH:-}:" in
    *":${INSTALL_DIR}:"*)
      printf '\nGödel is ready in %s\n' "$INSTALL_DIR"
      ;;
    *)
      printf '\nAdd Gödel to your PATH:\n'
      if [ -n "${HOME:-}" ] && [ "$INSTALL_DIR" = "${HOME}/.godel/bin" ]; then
        printf '  export PATH="$HOME/.godel/bin:$PATH"\n'
      else
        printf '  export PATH="%s:$PATH"\n' "$INSTALL_DIR"
      fi
      ;;
  esac
}

main "$@"
