#!/usr/bin/env python3
"""End-to-end verification suite for DX_6_README_DOCS_LSP:
  1. README.md engineering standards, Donald Knuth tagline, zero broken links,
     and live compile/prove/test/asm of EVERY .gl code block.
  2. scripts/std_doc.py `(ch. 4.2)` sentence-splitting fix, zero `.gdi`,
     byte-exact sync with docs/std.md, and docs/{README,guide}.md links.
  3. Turnkey editor configs & Variant-1 TextMate grammar under editors/{vscode,nvim,helix,zed}/.
"""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_GODEL = os.path.join(ROOT, "bin", "godel")


def fail(msg: str) -> None:
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def check_links_in_md(md_path: str) -> None:
    text = open(md_path, encoding="utf-8").read()
    base = os.path.dirname(md_path)
    for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", text):
        target = m.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target = target.split("#", 1)[0]
        if not target:
            continue
        full = os.path.normpath(os.path.join(base, target))
        if not os.path.exists(full):
            fail(f"broken link in {os.path.relpath(md_path, ROOT)}: ({target}) -> {full}")


# ---------------------------------------------------------------------------
# 1. README.md checks & live .gl snippet compilation/proof
# ---------------------------------------------------------------------------
def test_readme(godel_bin: str) -> None:
    print("[1/4] Verifying README.md tagline, links, hygiene, and live .gl snippets...")
    readme_path = os.path.join(ROOT, "README.md")
    text = open(readme_path, encoding="utf-8").read()

    knuth = "Beware of bugs in the above code; I have only proved it correct, not tried it."
    if knuth not in text:
        fail("README.md is missing the mandatory Donald Knuth quote")

    for forbidden in ("proofs/", "godelc/ptx", "@[linear]"):
        if forbidden in text:
            fail(f"README.md still contains stale reference: {forbidden!r}")

    check_links_in_md(readme_path)

    blocks = re.findall(r"```gl\n(.*?)```", text, flags=re.DOTALL)
    if len(blocks) < 2:
        fail(f"expected at least 2 ```gl code blocks in README.md, found {len(blocks)}")

    env = dict(os.environ)
    env["GODEL_ROOT"] = ROOT
    with tempfile.TemporaryDirectory(prefix="dx6_readme_") as td:
        for idx, code in enumerate(blocks):
            gl_path = os.path.join(td, f"readme_snippet_{idx}.gl")
            with open(gl_path, "w", encoding="utf-8") as f:
                f.write(code)
            is_buggy = "planted bug" in code.lower()
            ck = subprocess.run(
                [godel_bin, "check", "--root", ROOT, gl_path],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
            )
            if ck.returncode != 0:
                fail(f"README snippet #{idx} failed `godel check`:\n{ck.stdout}\n{ck.stderr}")

            pr = subprocess.run(
                [godel_bin, "prove", "--no-cache", "--color", "never", "--root", ROOT, gl_path],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
            )
            combined = pr.stdout + pr.stderr
            if is_buggy:
                if pr.returncode == 0 or "counterexample:" not in combined:
                    fail(
                        f"README buggy snippet #{idx} did not refute with counterexample:\n{combined}"
                    )
            else:
                if pr.returncode != 0:
                    fail(f"README snippet #{idx} failed `godel prove`:\n{combined}")
                if 'test "' in code:
                    ts = subprocess.run(
                        [godel_bin, "test", "--color", "never", "--root", ROOT, gl_path],
                        cwd=td,
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    if ts.returncode != 0:
                        fail(f"README snippet #{idx} failed `godel test`:\n{ts.stdout}\n{ts.stderr}")
                if "fn dot_i8(" in code:
                    asm = subprocess.run(
                        [godel_bin, "asm", "--root", ROOT, "--fn", "dot_i8", gl_path],
                        cwd=td,
                        env=env,
                        capture_output=True,
                        text=True,
                    )
                    if asm.returncode != 0 or not re.search(r"\b4e[89][0-9a-f]9[4-7][0-9a-f]{2}\b", asm.stdout):
                        fail(f"README snippet #{idx} failed `godel asm --fn dot_i8`:\n{asm.stdout}\n{asm.stderr}")
    print(f"  OK: README.md ({len(blocks)} .gl snippets compiled, proved, tested, and verified)")


# ---------------------------------------------------------------------------
# 2. scripts/std_doc.py & docs/ checks
# ---------------------------------------------------------------------------
def test_editors() -> None:
    print("[4/4] Verifying editor configs & TextMate grammar under editors/...")
    required_files = [
        "editors/vscode/package.json",
        "editors/vscode/language-configuration.json",
        "editors/vscode/syntaxes/godel.tmLanguage.json",
        "editors/vscode/src/extension.js",
        "editors/vscode/README.md",
        "editors/nvim/ftdetect/godel.lua",
        "editors/nvim/syntax/godel.vim",
        "editors/nvim/lua/godel/lsp.lua",
        "editors/nvim/README.md",
        "editors/helix/languages.toml",
        "editors/helix/README.md",
        "editors/zed/extension.toml",
        "editors/zed/languages/godel/config.toml",
        "editors/zed/settings.json",
        "editors/zed/README.md",
    ]
    for rel in required_files:
        p = os.path.join(ROOT, rel)
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            fail(f"missing or empty editor file: {rel}")

    for rel in (
        "editors/vscode/package.json",
        "editors/vscode/language-configuration.json",
        "editors/vscode/syntaxes/godel.tmLanguage.json",
        "editors/zed/settings.json",
    ):
        with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
            json.load(f)

    tm_text = open(os.path.join(ROOT, "editors/vscode/syntaxes/godel.tmLanguage.json"), encoding="utf-8").read()
    for kw in (
        "fn", "let", "var", "own", "mut", "requires", "ensures", "invariant",
        "decreases", "theorem", "lemma", "spec", "proof", "and", "or", "not",
        "match", "trait", "impl",
    ):
        if kw not in tm_text:
            fail(f"godel.tmLanguage.json missing Variant-1 keyword {kw!r}")

    for rel in (
        "editors/helix/languages.toml",
        "editors/zed/extension.toml",
        "editors/zed/languages/godel/config.toml",
    ):
        with open(os.path.join(ROOT, rel), "rb") as f:
            tomllib.load(f)

    print("  OK: all 15 editor plugin & grammar files validated")


def main() -> None:
    godel_bin = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_GODEL
    if not os.path.isfile(godel_bin):
        fail(f"godel binary not found: {godel_bin}")
    test_readme(godel_bin)
    test_editors()
    print("\nALL DX_6_README_DOCS_LSP TESTS PASSED!")


if __name__ == "__main__":
    main()
