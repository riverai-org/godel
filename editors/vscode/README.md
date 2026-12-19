# Gödel for VS Code

Syntax highlighting (`syntaxes/godel.tmLanguage.json`) and `godel lsp --stdio` integration for Gödel `.gl` sources and `build.gl` workspace manifests.

## Quick Setup

1. Install `godel` and `gbuild` (e.g. `curl -fsSL https://raw.githubusercontent.com/riverai-org/godel/main/scripts/install.sh | sh` and `export PATH="$HOME/.godel/bin:$PATH"`), or set `"godel.serverPath"` in VS Code settings.
   `godel lsp --stdio` automatically discovers `build.gl` workspaces and the `std/` sysroot via `$GODEL_ROOT`, the `godel` executable location, or `$PATH`.
2. Install dependencies and link into your VS Code extensions directory:
   ```sh
   cd editors/vscode
   npm install
   ln -s "$PWD" ~/.vscode/extensions/godel-lang
   ```
3. Reload VS Code and open any `.gl` or `build.gl` file.

## Features
- Syntax highlighting for Gödel `.gl` and `build.gl` manifests (`gbuild` rules, contracts, `theorem`/`by`, `zone`/`graph`, `deriving`, `let..else`/`while let`/`is`, ownership modifiers, attributes, `///`/`//!` doc comments, `f"..."` strings, and raw/triple-quoted strings).
- Live parse/type/ownership/effect diagnostics on edit (`didOpen`/`didChange`) and in-process `gkernel` proof & counterexample diagnostics on save (`didSave`, toggleable via `"godel.proveOnSave"`).
- Watches `**/build.gl` for workspace changes, plus hover signatures with `///` doc comments, go-to-definition across workspace and `std/`, document symbols (`Ctrl+Shift+O`), context-aware completion (`import std.*`, dot-methods, locals, keywords), and canonical formatting (`godel fmt`).
