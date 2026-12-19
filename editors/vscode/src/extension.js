"use strict";

const vscode = require("vscode");
const { LanguageClient, TransportKind } = require("vscode-languageclient/node");

let client;

function activate(context) {
  const cfg = vscode.workspace.getConfiguration("godel");
  const serverPath = cfg.get("serverPath") || "godel";
  const rootOverride = (cfg.get("root") || "").trim();
  const proveOnSave = cfg.get("proveOnSave", true);

  const args = ["lsp", "--stdio"];
  if (!proveOnSave) {
    args.push("--no-prove-on-save");
  }
  if (rootOverride.length > 0) {
    args.push("--root", rootOverride);
  }

  const serverOptions = {
    command: serverPath,
    args,
    transport: TransportKind.stdio,
    options: {
      env: Object.assign({}, process.env, rootOverride ? { GODEL_ROOT: rootOverride } : {}),
    },
  };

  const clientOptions = {
    documentSelector: [{ scheme: "file", language: "godel" }],
    synchronize: {
      fileEvents: vscode.workspace.createFileSystemWatcher("**/build.gl"),
    },
  };

  client = new LanguageClient("godelLsp", "Godel Language Server", serverOptions, clientOptions);
  client.start();
  context.subscriptions.push({
    dispose: () => {
      if (client) {
        return client.stop();
      }
      return undefined;
    },
  });
}

function deactivate() {
  if (!client) {
    return undefined;
  }
  return client.stop();
}

module.exports = { activate, deactivate };
