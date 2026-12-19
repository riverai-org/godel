-- Turnkey Neovim LSP integration for `godel lsp --stdio`
-- (supports Neovim 0.11+ vim.lsp.config, nvim-lspconfig, and zero-plugin vim.lsp.start).
local M = {}

function M.setup(opts)
  opts = opts or {}
  local godel_bin = opts.godel_bin or "godel"
  local cmd = opts.cmd
  if not cmd then
    cmd = { godel_bin, "lsp", "--stdio" }
    if opts.prove_on_save == false then
      table.insert(cmd, "--no-prove-on-save")
    end
    if opts.root then
      table.insert(cmd, "--root")
      table.insert(cmd, opts.root)
    end
  end

  -- Register `.gl` and `build.gl` filetypes
  vim.filetype.add({
    extension = {
      gl = "godel",
    },
    filename = {
      ["build.gl"] = "godel",
    },
  })

  local root_markers = { "build.gl", ".git" }

  -- Neovim 0.11+ native vim.lsp.config API
  if vim.lsp and vim.lsp.config then
    vim.lsp.config("godel", {
      cmd = cmd,
      filetypes = { "godel" },
      root_markers = root_markers,
      on_attach = opts.on_attach,
      capabilities = opts.capabilities,
    })
    vim.lsp.enable("godel")
    return
  end

  -- Fallback for nvim-lspconfig (Neovim 0.9 / 0.10)
  local ok, lspconfig = pcall(require, "lspconfig")
  if ok then
    local configs = require("lspconfig.configs")
    if not configs.godel then
      configs.godel = {
        default_config = {
          cmd = cmd,
          filetypes = { "godel" },
          root_dir = lspconfig.util.root_pattern("build.gl", ".git"),
          single_file_support = true,
        },
      }
    end
    lspconfig.godel.setup({
      cmd = cmd,
      on_attach = opts.on_attach,
      capabilities = opts.capabilities,
    })
    return
  end

  -- Zero-plugin fallback via built-in vim.lsp.start
  vim.api.nvim_create_autocmd("FileType", {
    pattern = "godel",
    callback = function(ev)
      local root_dir = vim.fs.root(ev.buf, root_markers) or vim.fn.getcwd()
      vim.lsp.start({
        name = "godel",
        cmd = cmd,
        root_dir = root_dir,
        on_attach = opts.on_attach,
        capabilities = opts.capabilities,
      })
    end,
  })
end

return M
