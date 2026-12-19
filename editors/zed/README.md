# Gödel for Zed

Includes a Zed dev-extension manifest (`extension.toml`), language configuration (`languages/godel/config.toml`), and drop-in `settings.json` for `godel lsp --stdio` across `.gl` sources and `build.gl` workspace manifests.

## Quick Setup

1. Install `godel` and `gbuild` (`curl -fsSL https://raw.githubusercontent.com/riverai-org/godel/main/scripts/install.sh | sh` and `export PATH="$HOME/.godel/bin:$PATH"`), or set `"path"` in `settings.json` to `/path/to/godel/bin/godel`.
2. In Zed, run **Extensions: Install Dev Extension** and select `editors/zed/`.
3. Merge `editors/zed/settings.json` into `~/.config/zed/settings.json`.

## Features

- Filetype registration, comments, indentation, and bracket pairs for `.gl` and `build.gl` files.
- `godel lsp --stdio` integration: live diagnostics on edit, formal `gkernel` proof + counterexample diagnostics on save, hover signatures and `///` doc comments, go-to-definition, document symbols, completion, and format-on-save via `godel fmt`.
