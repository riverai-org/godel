# Gödel for Helix

Configures `.gl` and `build.gl` workspace support with `godel lsp --stdio` (live diagnostics, on-save `gkernel` proofs, hover, go-to-definition, completion, and `godel fmt` auto-formatting).

## Quick Setup

1. Install `godel` and `gbuild` (`curl -fsSL https://raw.githubusercontent.com/riverai-org/godel/main/scripts/install.sh | sh` and `export PATH="$HOME/.godel/bin:$PATH"`), or set `command` in `languages.toml` to the full path to `bin/godel`.
2. Append `editors/helix/languages.toml` to `~/.config/helix/languages.toml` (or copy it to `.helix/languages.toml` in your project root):
   ```sh
   mkdir -p ~/.config/helix
   cat editors/helix/languages.toml >> ~/.config/helix/languages.toml
   ```
3. Verify with `hx --health godel` and open any `.gl` or `build.gl` file.
