# Gödel for Neovim

Includes `.gl` and `build.gl` filetype detection (`ftdetect/godel.lua`), Gödel 2.0 + `gbuild` syntax highlighting (`syntax/godel.vim`), and turnkey `godel lsp --stdio` setup (`lua/godel/lsp.lua`).

## Prerequisites

Install `godel` and `gbuild` via `scripts/install.sh` (`~/.godel/bin` on `$PATH`), or pass `godel_bin` / `cmd` in `setup(...)`.

## Setup (`lazy.nvim`)

```lua
{
  dir = "/path/to/godel/editors/nvim",
  ft = { "godel" },
  config = function()
    require("godel.lsp").setup({
      -- Optional: prove_on_save = true,
    })
  end,
}
```

## Minimal `init.lua` (Zero External Plugins)

```lua
vim.opt.rtp:append("/path/to/godel/editors/nvim")
require("godel.lsp").setup({
  -- Optional: cmd = { "/path/to/godel/bin/godel", "lsp", "--stdio" },
})
```
