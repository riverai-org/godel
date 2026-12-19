import { compileGodelWasm, runGodelWasm } from "./wasi_shim.js";
import { PRESETS } from "./presets.js";

const WASM_URL = "../dist/godel_playground.wasm";

const els = {
  presetSelect: document.getElementById("preset-select"),
  presetDesc: document.getElementById("preset-desc"),
  btnCheck: document.getElementById("btn-check"),
  btnProve: document.getElementById("btn-prove"),
  btnFmt: document.getElementById("btn-fmt"),
  btnSelfCheck: document.getElementById("btn-self-check"),
  btnTheme: document.getElementById("btn-theme"),
  btnCopy: document.getElementById("btn-copy"),
  statusBadge: document.getElementById("status-badge"),
  statusText: document.getElementById("status-text"),
  editor: document.getElementById("code-editor"),
  highlight: document.getElementById("code-highlight"),
  gutter: document.getElementById("line-gutter"),
  cursorPos: document.getElementById("cursor-pos"),
  ansiOut: document.getElementById("ansi-output"),
  vcPanel: document.getElementById("vc-panel"),
  vcCount: document.getElementById("vc-count"),
  diagCount: document.getElementById("diag-count"),
  wasmSize: document.getElementById("stat-wasm-size"),
  wasmCompile: document.getElementById("stat-wasm-compile"),
  lastWall: document.getElementById("stat-last-wall"),
  lastKernel: document.getElementById("stat-last-kernel"),
  fallbackBox: document.getElementById("wasm-fallback"),
  wasmFileInput: document.getElementById("wasm-file-input"),
  tabBtns: Array.from(document.querySelectorAll(".tab-btn")),
  tabPanels: Array.from(document.querySelectorAll(".tab-panel")),
};

let wasmModule = null;
let wasmBytesLen = 0;
let wasmCompileMs = 0;
let isRunning = false;
let errorLines = new Set();
let jumpHighlightLine = null;

// ---------------------------------------------------------------------------
// Theme
// ---------------------------------------------------------------------------
function initTheme() {
  const saved = localStorage.getItem("godel-pg-theme");
  const theme = saved === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = theme;
  els.btnTheme.textContent = theme === "dark" ? "☀ Light" : "☾ Dark";
}

els.btnTheme.addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("godel-pg-theme", next);
  els.btnTheme.textContent = next === "dark" ? "☀ Light" : "☾ Dark";
});

// ---------------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------------
function activateTab(tabId) {
  for (const b of els.tabBtns) b.classList.toggle("active", b.dataset.tab === tabId);
  for (const p of els.tabPanels) p.classList.toggle("active", p.id === tabId);
}

for (const btn of els.tabBtns) {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
}

// ---------------------------------------------------------------------------
// Syntax Highlighter (zero-dependency pure JS tokenizer for Godel)
// ---------------------------------------------------------------------------
const KW_CORE = new Set([
  "module", "import", "as", "def", "struct", "data", "where", "deriving",
  "class", "instance", "extends", "effect", "handle", "let", "var", "if",
  "then", "else", "match", "with", "while", "for", "in", "do", "return",
  "own", "mut", "inline", "static", "true", "false", "and", "or", "not",
  "bor", "band", "bxor", "xor", "trunc", "fun",
]);

const KW_SPEC = new Set([
  "spec", "lemma", "theorem", "requires", "ensures", "invariant",
  "decreases", "modifies", "ghost", "assert", "reveal", "proof",
  "calc", "by", "auto", "exists", "forall", "result",
]);

const KW_TYPES = new Set([
  "u8", "u16", "u32", "u64", "usize", "i8", "i16", "i32", "i64", "isize",
  "f32", "f64", "Bool", "Unit", "Never", "Nat", "Int", "Char", "Str",
  "Slice", "Vec", "Option", "Result", "Box", "List", "Fin", "Data", "Type", "Prop",
]);

function escHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function highlightGodel(src) {
  let out = "";
  let i = 0;
  const n = src.length;
  while (i < n) {
    const ch = src[i];
    // Line comment --
    if (ch === "-" && src[i + 1] === "-") {
      let j = i + 2;
      while (j < n && src[j] !== "\n") j++;
      out += `<span class="tok-comment">${escHtml(src.slice(i, j))}</span>`;
      i = j;
      continue;
    }
    // Block comment /- ... -/
    if (ch === "/" && src[i + 1] === "-") {
      let j = i + 2;
      let depth = 1;
      while (j < n && depth > 0) {
        if (src[j] === "/" && src[j + 1] === "-") {
          depth++;
          j += 2;
        } else if (src[j] === "-" && src[j + 1] === "/") {
          depth--;
          j += 2;
        } else {
          j++;
        }
      }
      out += `<span class="tok-comment">${escHtml(src.slice(i, j))}</span>`;
      i = j;
      continue;
    }
    // String or byte string
    if (ch === '"' || (ch === "b" && src[i + 1] === '"')) {
      let j = ch === "b" ? i + 2 : i + 1;
      while (j < n && src[j] !== "\n") {
        if (src[j] === "\\") j += 2;
        else if (src[j] === '"') {
          j++;
          break;
        } else j++;
      }
      out += `<span class="tok-str">${escHtml(src.slice(i, j))}</span>`;
      i = j;
      continue;
    }
    // Numbers
    if (ch >= "0" && ch <= "9") {
      let j = i + 1;
      while (j < n && /[0-9a-fA-FxXoObB._]/.test(src[j])) j++;
      out += `<span class="tok-num">${escHtml(src.slice(i, j))}</span>`;
      i = j;
      continue;
    }
    // Identifiers & keywords
    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_") {
      let j = i + 1;
      while (j < n && /[a-zA-Z0-9_]/.test(src[j])) j++;
      const word = src.slice(i, j);
      if (KW_SPEC.has(word)) out += `<span class="tok-spec">${word}</span>`;
      else if (KW_CORE.has(word)) out += `<span class="tok-kw">${word}</span>`;
      else if (KW_TYPES.has(word)) out += `<span class="tok-type">${word}</span>`;
      else out += word;
      i = j;
      continue;
    }
    // Operators
    if (":=<>!+-*/%&|^".includes(ch)) {
      let j = i + 1;
      while (j < n && ":=<>!+-*/%&|^".includes(src[j]) && !(src[j] === "-" && src[j + 1] === "-")) j++;
      out += `<span class="tok-op">${escHtml(src.slice(i, j))}</span>`;
      i = j;
      continue;
    }
    out += escHtml(ch);
    i++;
  }
  return out + "\n";
}

function syncEditor() {
  const val = els.editor.value;
  els.highlight.innerHTML = highlightGodel(val);
  const lineCount = val.split("\n").length;
  let gHtml = "";
  for (let ln = 1; ln <= lineCount; ln++) {
    const cls = ["gutter-line"];
    if (errorLines.has(ln)) cls.push("has-err");
    if (jumpHighlightLine === ln) cls.push("active-jump");
    gHtml += `<div class="${cls.join(" ")}">${ln}</div>`;
  }
  els.gutter.innerHTML = gHtml;
  syncScroll();
}

function syncScroll() {
  els.highlight.scrollTop = els.editor.scrollTop;
  els.highlight.scrollLeft = els.editor.scrollLeft;
  els.gutter.scrollTop = els.editor.scrollTop;
}

function updateCursorPos() {
  const pos = els.editor.selectionStart || 0;
  const before = els.editor.value.slice(0, pos);
  const lines = before.split("\n");
  els.cursorPos.textContent = `Ln ${lines.length}, Col ${lines[lines.length - 1].length + 1}`;
}

function jumpToLine(line, col = 1) {
  if (!line || line < 1) return;
  const lines = els.editor.value.split("\n");
  let offset = 0;
  for (let i = 0; i < Math.min(line - 1, lines.length); i++) {
    offset += lines[i].length + 1;
  }
  offset += Math.max(0, (col || 1) - 1);
  els.editor.focus();
  els.editor.setSelectionRange(offset, offset);
  const lineH = 13.5 * 1.55;
  els.editor.scrollTop = Math.max(0, (line - 4) * lineH);
  jumpHighlightLine = line;
  syncEditor();
  updateCursorPos();
}

els.editor.addEventListener("input", () => {
  jumpHighlightLine = null;
  syncEditor();
  updateCursorPos();
});
els.editor.addEventListener("scroll", syncScroll);
els.editor.addEventListener("click", updateCursorPos);
els.editor.addEventListener("keyup", updateCursorPos);
els.editor.addEventListener("keydown", (e) => {
  if (e.key === "Tab") {
    e.preventDefault();
    const start = els.editor.selectionStart;
    const end = els.editor.selectionEnd;
    els.editor.setRangeText("  ", start, end, "end");
    syncEditor();
    updateCursorPos();
  } else if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
    e.preventDefault();
    runAction("prove");
  } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "f") {
    e.preventDefault();
    runAction("fmt");
  }
});

// ---------------------------------------------------------------------------
// ANSI -> HTML renderer
// ---------------------------------------------------------------------------
function ansiToHtml(text) {
  const re = /\x1b\[([0-9;]*)m/g;
  let out = "";
  let last = 0;
  let classes = [];
  const flush = (chunk) => {
    if (!chunk) return;
    if (classes.length === 0) out += escHtml(chunk);
    else out += `<span class="${classes.join(" ")}">${escHtml(chunk)}</span>`;
  };
  let m;
  while ((m = re.exec(text)) !== null) {
    flush(text.slice(last, m.index));
    const codes = m[1].split(";").filter(Boolean);
    if (codes.length === 0 || codes.includes("0")) {
      classes = [];
    } else {
      for (const c of codes) {
        if (c === "1") classes.push("ansi-bold");
        else if (c === "2") classes.push("ansi-dim");
        else if (c === "31") classes.push("ansi-red");
        else if (c === "32") classes.push("ansi-green");
        else if (c === "33") classes.push("ansi-yellow");
        else if (c === "34") classes.push("ansi-blue");
        else if (c === "35") classes.push("ansi-magenta");
        else if (c === "36") classes.push("ansi-cyan");
      }
    }
    last = re.lastIndex;
  }
  flush(text.slice(last));
  return out;
}

// ---------------------------------------------------------------------------
// Render VC / gkernel panel
// ---------------------------------------------------------------------------
function renderVcPanel(res) {
  if (!res || !res.decls || res.decls.length === 0) {
    if (res && res.diagnostics && res.diagnostics.length > 0) {
      els.vcPanel.innerHTML = res.diagnostics
        .map(
          (d) => `
          <div class="decl-card">
            <div class="decl-head">
              <span class="decl-name">${escHtml(d.code ? `${d.severity}[${d.code}]` : d.severity)}</span>
              <span class="decl-meta">${escHtml(d.file)}:${d.line}:${d.col}</span>
            </div>
            <div class="vc-list">
              <div class="vc-row" data-line="${d.line}" data-col="${d.col}">
                <div class="vc-left">
                  <div class="vc-name-line">
                    <span class="vc-pill refuted">ERROR</span>
                    <span>${escHtml(d.message)}</span>
                  </div>
                  ${d.cex ? `<div class="vc-cex">counterexample: ${escHtml(d.cex)}</div>` : ""}
                  ${d.help ? `<div style="color:var(--green);font-size:12px;">help: ${escHtml(d.help)}</div>` : ""}
                </div>
                <span class="vc-loc">line ${d.line}:${d.col}</span>
              </div>
            </div>
          </div>`
        )
        .join("");
    } else {
      els.vcPanel.innerHTML =
        `<div class="empty-state">Run <strong>Prove (gkernel)</strong> to inspect per-declaration verification conditions, CIC kernel certificates, and counterexamples.</div>`;
    }
    bindVcClicks();
    return;
  }

  let html = "";
  for (const decl of res.decls) {
    const ok = decl.refuted === 0 && decl.unknown === 0 && decl.gkernel_ok === decl.proved;
    const pillCls = ok ? "proved" : decl.refuted > 0 ? "refuted" : "open";
    const pillTxt = ok ? "PROVED + GKERNEL" : decl.refuted > 0 ? "REFUTED" : "OPEN";
    html += `<div class="decl-card">
      <div class="decl-head">
        <span class="decl-name">${escHtml(decl.name)}</span>
        <span class="decl-meta">
          <span class="vc-pill ${pillCls}">${pillTxt}</span>
          <span>${decl.gkernel_ok}/${decl.proved} VCs</span>
          <span>${decl.elapsed_ms} ms</span>
        </span>
      </div>
      <div class="vc-list">`;
    for (const ob of decl.obligations) {
      const stCls = ob.status === "proved" ? "proved" : ob.status === "refuted" ? "refuted" : "open";
      const stLbl = ob.status === "proved" ? (ob.gk_ok ? "GKERNEL ✓" : "PROVED") : ob.status.toUpperCase();
      html += `<div class="vc-row" data-line="${ob.line}" data-col="${ob.col}">
        <div class="vc-left">
          <div class="vc-name-line">
            <span class="vc-pill ${stCls}">${stLbl}</span>
            <span>${escHtml(ob.name)}</span>
            ${ob.cert_steps > 0 ? `<span style="color:var(--text-dim);font-size:11px;">(${ob.cert_steps} CIC steps)</span>` : ""}
          </div>
          ${ob.cex ? `<div class="vc-cex">counterexample: ${escHtml(ob.cex)}</div>` : ""}
          ${ob.err ? `<div class="vc-cex">${escHtml(ob.err)}</div>` : ""}
        </div>
        <span class="vc-loc">L${ob.line}:${ob.col}</span>
      </div>`;
    }
    html += `</div></div>`;
  }
  els.vcPanel.innerHTML = html;
  bindVcClicks();
}

function bindVcClicks() {
  for (const row of els.vcPanel.querySelectorAll(".vc-row")) {
    row.addEventListener("click", () => {
      jumpToLine(Number(row.dataset.line), Number(row.dataset.col));
    });
  }
}

// ---------------------------------------------------------------------------
// Status & Wasm Execution
// ---------------------------------------------------------------------------
function setStatus(kind, text) {
  els.statusBadge.className = `status-badge ${kind}`;
  els.statusText.textContent = text;
}

function setButtonsEnabled(enabled) {
  els.btnCheck.disabled = !enabled;
  els.btnProve.disabled = !enabled;
  els.btnFmt.disabled = !enabled;
  els.btnSelfCheck.disabled = !enabled;
}

async function runAction(mode) {
  if (!wasmModule || isRunning) return;
  isRunning = true;
  setButtonsEnabled(false);
  setStatus("busy", mode === "prove" ? "Proving in gkernel (Wasm)..." : mode === "check" ? "Typechecking (Wasm)..." : mode === "fmt" ? "Formatting (Wasm)..." : "Self-checking gkernel...");

  // Yield one paint frame so the busy badge updates immediately
  await new Promise((r) => setTimeout(r, 12));

  try {
    const src = els.editor.value;
    const result = await runGodelWasm(wasmModule, [mode, "--json"], src);
    const data = result.json;

    if (!data) {
      setStatus("err", `Wasm exit ${result.exitCode} · ${result.wallMs.toFixed(1)} ms`);
      els.ansiOut.innerHTML = escHtml(result.stderr || result.stdout || "(no output)");
      return;
    }

    errorLines = new Set();
    for (const d of data.diagnostics || []) {
      if (d.line > 0) errorLines.add(d.line);
    }
    syncEditor();

    const msStr = `${result.wallMs.toFixed(1)} ms`;
    els.lastWall.textContent = msStr;

    if (mode === "fmt" && data.ok && data.formatted) {
      els.editor.value = data.formatted;
      syncEditor();
      updateCursorPos();
    }

    if (mode === "prove" && data.decls && data.decls.length > 0) {
      const vcMs = data.decls.reduce((s, d) => s + (d.elapsed_ms || 0), 0);
      els.lastKernel.textContent = `${vcMs} ms`;
    } else {
      els.lastKernel.textContent = `${data.elapsed_ms} ms`;
    }

    setStatus(data.ok ? "ok" : "err", `${data.summary} · ${msStr}`);
    els.ansiOut.innerHTML = ansiToHtml(data.ansi || data.plain || "");

    const totalVcs = (data.total_proved || 0) + (data.total_refuted || 0) + (data.total_unknown || 0);
    els.vcCount.textContent = String(totalVcs);
    els.diagCount.textContent = String((data.diagnostics || []).length);
    renderVcPanel(data);
  } catch (err) {
    setStatus("err", `Runtime error: ${err.message}`);
    els.ansiOut.textContent = String(err.stack || err);
  } finally {
    isRunning = false;
    setButtonsEnabled(true);
  }
}

// ---------------------------------------------------------------------------
// Load Wasm binary
// ---------------------------------------------------------------------------
async function loadWasmBytes(bytes) {
  setStatus("busy", "Validating & compiling WebAssembly module...");
  const t0 = performance.now();
  wasmModule = await compileGodelWasm(bytes);
  wasmCompileMs = performance.now() - t0;
  wasmBytesLen = bytes.byteLength;
  els.wasmSize.textContent = `${(wasmBytesLen / 1048576).toFixed(2)} MiB`;
  els.wasmCompile.textContent = `${wasmCompileMs.toFixed(1)} ms`;
  els.fallbackBox.classList.remove("visible");
  setButtonsEnabled(true);
  setStatus("ok", `Wasm ready · compiled in ${wasmCompileMs.toFixed(1)} ms`);
}

async function boot() {
  initTheme();

  // Populate presets
  for (const p of PRESETS) {
    const opt = document.createElement("option");
    opt.value = p.id;
    opt.textContent = p.title;
    els.presetSelect.appendChild(opt);
  }

  const selectPreset = (id, autoRun = false) => {
    const p = PRESETS.find((x) => x.id === id) || PRESETS[0];
    els.presetSelect.value = p.id;
    els.presetDesc.textContent = p.description;
    els.editor.value = p.code;
    errorLines = new Set();
    jumpHighlightLine = null;
    syncEditor();
    updateCursorPos();
    if (autoRun && wasmModule) runAction(p.defaultMode);
  };

  els.presetSelect.addEventListener("change", () => selectPreset(els.presetSelect.value, true));
  els.btnCheck.addEventListener("click", () => runAction("check"));
  els.btnProve.addEventListener("click", () => runAction("prove"));
  els.btnFmt.addEventListener("click", () => runAction("fmt"));
  els.btnSelfCheck.addEventListener("click", () => runAction("self-check"));
  els.btnCopy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(els.editor.value);
      const old = els.btnCopy.textContent;
      els.btnCopy.textContent = "Copied!";
      setTimeout(() => (els.btnCopy.textContent = old), 1200);
    } catch {
      /* ignore */
    }
  });

  els.wasmFileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const buf = await file.arrayBuffer();
      await loadWasmBytes(buf);
      runAction(PRESETS.find((x) => x.id === els.presetSelect.value)?.defaultMode || "prove");
    } catch (err) {
      setStatus("err", `Failed to load Wasm: ${err.message}`);
    }
  });

  selectPreset(PRESETS[0].id, false);
  setButtonsEnabled(false);

  try {
    setStatus("busy", "Loading godel_playground.wasm...");
    const resp = await fetch(WASM_URL);
    if (!resp.ok) throw new Error(`HTTP ${resp.status} fetching ${WASM_URL}`);
    const buf = await resp.arrayBuffer();
    await loadWasmBytes(buf);
    await runAction(PRESETS[0].defaultMode);
  } catch (err) {
    setStatus("err", "Wasm not loaded — serve via HTTP or select dist/godel_playground.wasm");
    els.fallbackBox.classList.add("visible");
    els.ansiOut.textContent =
      `Could not auto-fetch ${WASM_URL} (${err.message}).\n\n` +
      `To run locally:\n` +
      `  1. Build the Wasm engine:  bash demos/playground/build.sh\n` +
      `  2. Serve statically:       python3 -m http.server 8080 -d demos/playground\n` +
      `  3. Open:                   http://localhost:8080/web/\n\n` +
      `Or open the "Wasm Runtime" tab and select demos/playground/dist/godel_playground.wasm directly.`;
    activateTab("tab-info");
  }
}

boot();
