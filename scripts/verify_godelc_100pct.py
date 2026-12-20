#!/usr/bin/env python3
"""Official Anti-Gaming & 100% Verification Progress Gate for `godelc/` + `gkernel/`.

Modes:
  --audit-static   Fast (< 2 s) static anti-gaming audit across all `godelc/**/*.gl`
                   and transitively imported `gkernel/**/*.gl` (~191 files):
                     1. Zero occurrences of `axiom `, `assume `, `sorry`, `@[extern_c]`
                        in live code (comments/strings stripped lexically).
                     2. `godel fmt --check` == 0 diffs across all scanned files and
                        `godel lint --strict` == 0 warnings across `godelc/` (and
                        monotonically non-increasing / zero on `gkernel/` with
                        `--strict-gkernel-lint`).
                     3. Per-file `! Div` count ratchet preventing workers from adding
                        `! Div` to bypass termination checking.
                     4. SHA-256 + structural lock verification on `godelc/verify/verified_theorems.gl`.

  --subset FILE... Run static anti-gaming checks + cold strict proof verification
                   (`godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`)
                   on specified modules, with optional `--export-cic` dual-kernel audit.

  --census         Run cold strict proof verification across all `godelc/` + transitive
                   `gkernel/` modules and report proved/remaining counts & VC totals.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Locked Anti-Gaming Baselines & Theorem Contract Fingerprint
# ---------------------------------------------------------------------------

VERIFIED_THEOREMS_REL = "godelc/verify/verified_theorems.gl"
VERIFIED_THEOREMS_SHA256 = (
    "251af612d3bddcd8f6f7823c924b94e345e8b6e434802792de48c9547813891a"
)

VERIFIED_THEOREMS_REQUIRED_DECLS: Tuple[str, ...] = (
    "enum CertVerdict",
    "struct PipelineCertBundle",
    "spec fn anf_cert_ok(",
    "spec fn vc_bridge_ok(",
    "spec fn lin_cert_ok(",
    "spec fn mach_cert_ok(",
    "spec fn regalloc_cert_ok(",
    "spec fn decode_cert_ok(",
    "spec fn elf_wx_cert_ok(",
    "spec fn max_stack_ok(",
    "spec fn ct_cert_ok(",
    "spec fn pipeline_frontend_ok(",
    "spec fn pipeline_backend_ok(",
    "spec fn pipeline_binary_safety_ok(",
    "spec fn pipeline_cert_bundle_ok(",
    "fn check_pipeline_cert_bundle(",
    "theorem pipeline_compose_stages(",
    "theorem pipeline_decompose_stages(",
    "theorem pipeline_sound_no_axioms(",
    "theorem pipeline_sound_memory_and_wx(",
    "theorem pipeline_sound_codegen_exact(",
    "theorem pipeline_sound_stack_and_ct(",
    "theorem pipeline_rejects_axiom_or_ct_leak(",
)

# Per-file `! Div` upper-bound ratchet snapshot for `godelc/` + transitive `gkernel/`.
# Any file NOT listed here has a strict budget of `0`. Workers may reduce these
# counts (moving toward 0) but may NEVER increase any file's `! Div` count.
DIV_BASELINE: Dict[str, int] = {
    "godelc/anf/anflower.gl": 1,
    "godelc/mach/isel/back_ctx.gl": 1,
    "godelc/cli/godel.gl": 2,
    "godelc/cli/cli_test.gl": 2,
    "godelc/elab/load/eload.gl": 5,
    "godelc/lin/scalar/opt.gl": 24,
    "godelc/lin/mem/sroa.gl": 3,
    "godelc/lin/ir/linrun.gl": 1,
    "godelc/mach/ir/mach.gl": 3,
    "godelc/mach/opt/opt.gl": 1,
    "godelc/codegen/obj_cache.gl": 3,
    "godelc/elab/spec/core.gl": 4,
    "godelc/codegen/wasm32.gl": 1,
    "godelc/elab/check/term.gl": 1,
}

# Pre-existing transitive `gkernel/` precedence lint warning ceiling (ratchet).
# `godelc/` is strictly 0; transitive `gkernel/` cannot regress above this budget
# and reaches 0 once the gkernel lint task lands (use `--strict-gkernel-lint` to enforce 0).
GKERNEL_LINT_RATCHET = 201

IMPORT_RE = re.compile(r"^\s*import\s+([A-Za-z0-9_.]+)", re.M)

# Lexical patterns checked ONLY on comment/string-stripped Godel source code:
FORBIDDEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("axiom", re.compile(r"(?m)^\s*(?:pub\s+)?axiom\s+[A-Za-z_]")),
    ("assume", re.compile(r"(?<!\.)\bassume\s+[A-Za-z_(]|(?<!\.)\bassume\s*:")),
    ("sorry", re.compile(r"(?<!\.)\bsorry\b")),
    ("extern_c", re.compile(r"@\[\s*extern_c\b")),
)

# A `sorry` that is the *name* of a declared function (e.g. `fn sorry(span) -> PrecWarning`,
# the constructor `godelc/front/prec_lint.gl` uses to build its own `sorry`-placeholder lint
# finding) is not a proof placeholder. Only the identifier in declaration-name position is
# exempted: every use of `sorry` as an expression (`let _ = sorry`, `proof { sorry }`, ...) is
# still reported, as is `sorry` in any other position.
DECL_NAME_SORRY_RE = re.compile(r"(?:pub\s+|inline\s+)*fn\s+$")

DIV_RE = re.compile(r"!\s*[A-Za-z0-9_,\s]*\bDiv\b")

PROVED_SUMMARY_RE = re.compile(
    r"PROVED\s+\((\d+)/(\d+)\s+VCs\s+gkernel-checked,\s+(\d+)\s+cached"
)
FAILED_SUMMARY_RE = re.compile(
    r"FAILED\s+\(proved=(\d+)\s+gkernel=(\d+)\s+refuted=(\d+)\s+open=(\d+)(?:\s+budget=(\d+))?(?:\s+slow=(\d+))?"
)


# ---------------------------------------------------------------------------
# Lexical Scanner & Module Discovery
# ---------------------------------------------------------------------------

def strip_comments_and_strings(src: str) -> str:
    """Strip `//`, nestable `/* ... */`, string literals, and char literals while preserving newlines."""
    out: List[str] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and src[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if src[i] == "/" and i + 1 < n and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif src[i] == "*" and i + 1 < n and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        if c == '"' or (c == "b" and i + 1 < n and src[i + 1] == '"'):
            if c == "b":
                i += 1
            i += 1
            out.append('""')
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    if src[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                else:
                    if src[i] == "\n":
                        out.append("\n")
                    i += 1
            if i < n:
                i += 1
            continue
        if c == "'" or (c == "b" and i + 1 < n and src[i + 1] == "'"):
            if c == "b":
                i += 1
            i += 1
            out.append("''")
            while i < n and src[i] != "'":
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                else:
                    i += 1
            if i < n:
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def discover_scope(
    root: pathlib.Path, include_all_gkernel: bool = False
) -> Tuple[List[pathlib.Path], List[pathlib.Path]]:
    """Return `(godelc_files, gkernel_files)` sorted as paths relative to `root`."""
    godelc_dir = root / "godelc"
    godelc_files = sorted(
        p.relative_to(root) for p in godelc_dir.rglob("*.gl") if p.is_file() and p.name != "build.gl"
    )
    if include_all_gkernel:
        gkernel_dir = root / "gkernel"
        gkernel_files = (
            sorted(p.relative_to(root) for p in gkernel_dir.rglob("*.gl") if p.is_file())
            if gkernel_dir.is_dir()
            else []
        )
        return godelc_files, gkernel_files

    seen = set(godelc_files)
    queue = list(godelc_files)
    gkernel_trans: List[pathlib.Path] = []
    while queue:
        rel = queue.pop()
        text = (root / rel).read_text(encoding="utf-8")
        for m in IMPORT_RE.finditer(text):
            mod = m.group(1)
            cand_rel = pathlib.Path(*mod.split(".")).with_suffix(".gl")
            if cand_rel not in seen and (root / cand_rel).is_file():
                seen.add(cand_rel)
                if cand_rel.parts and cand_rel.parts[0] == "gkernel":
                    gkernel_trans.append(cand_rel)
                    queue.append(cand_rel)
    gkernel_trans.sort()
    return godelc_files, gkernel_trans


def resolve_godel_bin(root: pathlib.Path, explicit: Optional[str]) -> str:
    if explicit:
        return str(pathlib.Path(explicit).resolve())
    env_bin = os.environ.get("GODEL")
    if env_bin:
        return str(pathlib.Path(env_bin).resolve())
    local_bin = root / "bin" / "godel"
    if local_bin.is_file():
        return str(local_bin.resolve())
    found = shutil.which("godel")
    if found:
        return found
    raise FileNotFoundError(
        f"godel binary not found (tried --godel, $GODEL, {local_bin}, PATH)"
    )


def chunk_list(items: Sequence[str], chunks: int) -> List[List[str]]:
    if not items:
        return []
    k = max(1, min(chunks, len(items)))
    sz = (len(items) + k - 1) // k
    return [list(items[i : i + sz]) for i in range(0, len(items), sz)]


# ---------------------------------------------------------------------------
# Static Anti-Gaming Audit (`--audit-static`)
# ---------------------------------------------------------------------------

def scan_file_static(root: pathlib.Path, rel_str: str) -> Tuple[str, List[str], int]:
    """Return `(rel_str, forbidden_hits, div_count)` for one `.gl` file."""
    src = (root / rel_str).read_text(encoding="utf-8")
    code = strip_comments_and_strings(src)
    hits: List[str] = []
    for label, rx in FORBIDDEN_PATTERNS:
        for m in rx.finditer(code):
            lineno = code[: m.start()].count("\n") + 1
            line_start = code.rfind("\n", 0, m.start()) + 1
            if label == "sorry" and DECL_NAME_SORRY_RE.search(code[line_start : m.start()]):
                continue  # `fn sorry(...)`: a declaration named `sorry`, not a placeholder
            snippet = m.group(0).strip().replace("\n", " ")
            hits.append(f"{rel_str}:{lineno}: forbidden `{label}` construct ({snippet!r})")
    div_count = len(DIV_RE.findall(code))
    return rel_str, hits, div_count


def check_verified_theorems_lock(root: pathlib.Path) -> List[str]:
    """Verify SHA-256 and structural lock of `godelc/verify/verified_theorems.gl`."""
    errors: List[str] = []
    vt_path = root / VERIFIED_THEOREMS_REL
    if not vt_path.is_file():
        return [f"missing locked theorem contract file: {VERIFIED_THEOREMS_REL}"]
    raw = vt_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != VERIFIED_THEOREMS_SHA256:
        errors.append(
            f"{VERIFIED_THEOREMS_REL}: SHA-256 lock mismatch "
            f"(expected {VERIFIED_THEOREMS_SHA256}, got {actual_sha})"
        )
    code = strip_comments_and_strings(raw.decode("utf-8"))
    for decl in VERIFIED_THEOREMS_REQUIRED_DECLS:
        if decl not in code:
            errors.append(
                f"{VERIFIED_THEOREMS_REL}: missing locked contract symbol `{decl}`"
            )
    return errors


def run_static_audit(
    root: pathlib.Path,
    godel_bin: str,
    godelc_files: Sequence[pathlib.Path],
    gkernel_files: Sequence[pathlib.Path],
    strict_gkernel_lint: bool = False,
    check_lock: bool = True,
    jobs: int = 8,
) -> Tuple[bool, Dict[str, object]]:
    t0 = time.monotonic()
    gc_strs = [p.as_posix() for p in godelc_files]
    gk_strs = [p.as_posix() for p in gkernel_files]
    all_strs = gc_strs + gk_strs

    forbidden_hits: List[str] = []
    div_violations: List[str] = []
    div_counts: Dict[str, int] = {}
    fmt_errors: List[str] = []
    godelc_lint_errors: List[str] = []
    gkernel_lint_warns = 0
    gkernel_lint_output: List[str] = []
    lock_errors: List[str] = []

    with ThreadPoolExecutor(max_workers=max(8, jobs * 2)) as ex:
        # Submit native subprocesses FIRST so they run on other CPU cores
        # concurrently while Python performs the lexical scan on the main thread!
        fmt_futs = [
            ex.submit(
                subprocess.run,
                [godel_bin, "fmt", "--check", *ch],
                cwd=str(root),
                capture_output=True,
                text=True,
            )
            for ch in chunk_list(all_strs, jobs)
        ]
        lint_gc_futs = [
            ex.submit(
                subprocess.run,
                [godel_bin, "lint", "--strict", "--color", "never", *ch],
                cwd=str(root),
                capture_output=True,
                text=True,
            )
            for ch in chunk_list(gc_strs, jobs)
        ]
        lint_gk_futs = [
            ex.submit(
                subprocess.run,
                [godel_bin, "lint", "--color", "never", *ch],
                cwd=str(root),
                capture_output=True,
                text=True,
            )
            for ch in chunk_list(gk_strs, max(1, jobs // 2))
        ]

        # Run lexical anti-gaming + `! Div` scan + lock check while subprocesses run
        if check_lock:
            lock_errors = check_verified_theorems_lock(root)

        for s in all_strs:
            rel_str, hits, dc = scan_file_static(root, s)
            forbidden_hits.extend(hits)
            if dc > 0:
                div_counts[rel_str] = dc
            allowed = DIV_BASELINE.get(rel_str, 0)
            if dc > allowed:
                div_violations.append(
                    f"{rel_str}: `! Div` count increased from baseline {allowed} to {dc}"
                )

        for fut in fmt_futs:
            r = fut.result()
            if r.returncode != 0:
                msg = (r.stdout + "\n" + r.stderr).strip()
                fmt_errors.append(msg or "godel fmt --check failed")

        for fut in lint_gc_futs:
            r = fut.result()
            if r.returncode != 0:
                msg = (r.stdout + "\n" + r.stderr).strip()
                godelc_lint_errors.append(msg or "godel lint --strict failed")

        for fut in lint_gk_futs:
            r = fut.result()
            combined = r.stdout + "\n" + r.stderr
            warns = re.findall(r"^warning\[", combined, re.M)
            gkernel_lint_warns += len(warns)
            if warns:
                gkernel_lint_output.append(combined.strip())

    gkernel_lint_failed = (
        gkernel_lint_warns > 0
        if strict_gkernel_lint
        else gkernel_lint_warns > GKERNEL_LINT_RATCHET
    )

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    ok = (
        not forbidden_hits
        and not div_violations
        and not fmt_errors
        and not godelc_lint_errors
        and not gkernel_lint_failed
        and not lock_errors
    )

    report = {
        "ok": ok,
        "elapsed_ms": elapsed_ms,
        "scanned_files": len(all_strs),
        "godelc_files": len(gc_strs),
        "gkernel_files": len(gk_strs),
        "forbidden_hits": forbidden_hits,
        "div_total": sum(div_counts.values()),
        "div_baseline_total": sum(DIV_BASELINE.values()),
        "div_violations": div_violations,
        "fmt_errors": fmt_errors,
        "godelc_lint_errors": godelc_lint_errors,
        "gkernel_lint_warnings": gkernel_lint_warns,
        "gkernel_lint_budget": 0 if strict_gkernel_lint else GKERNEL_LINT_RATCHET,
        "gkernel_lint_failed": gkernel_lint_failed,
        "lock_errors": lock_errors,
    }
    return ok, report


# ---------------------------------------------------------------------------
# Prover & Optional External CIC Dual-Kernel Execution (`--subset`, `--census`)
# ---------------------------------------------------------------------------

def find_external_cic_checkers(root: pathlib.Path) -> Tuple[Optional[str], Optional[str]]:
    """Locate optional external `k1check` and `godel-kernel` binaries if present."""
    k1_candidates = [
        os.environ.get("K1CHECK"),
        os.environ.get("GKERNEL_BIN"),
        "/tmp/godel-scratch/k1check",
        "/tmp/godel-scratch/gkernel/work/kernel/bin/k1check",
    ]
    rk_candidates = [
        os.environ.get("RUST_KERNEL"),
        "/tmp/godel-scratch/target/release/godel-kernel",
        "/tmp/godel-scratch/godel-kernel",
    ]
    k1 = next((p for p in k1_candidates if p and os.access(p, os.X_OK)), None)
    rk = next((p for p in rk_candidates if p and os.access(p, os.X_OK)), None)
    return k1, rk


def audit_exported_cic(
    root: pathlib.Path,
    ndjson_path: pathlib.Path,
    require_external: bool = False,
) -> Tuple[bool, str]:
    """Audit a sealed `.lean4export` v3.1.0 CIC bundle (NDJSON + optional external kernels)."""
    if not ndjson_path.is_file() or ndjson_path.stat().st_size == 0:
        return False, "exported CIC bundle is missing or empty"

    # 1. Verify format header and zero user axioms in NDJSON stream
    axiom_lines = 0
    line_count = 0
    header_ok = False
    with ndjson_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line_count += 1
            if line_count == 1:
                try:
                    meta = json.loads(line)
                    header_ok = (
                        isinstance(meta, dict)
                        and meta.get("meta", {}).get("format", {}).get("version") == "3.1.0"
                    )
                except json.JSONDecodeError:
                    header_ok = False
            if '"axiom":' in line:
                axiom_lines += 1

    if not header_ok:
        return False, f"invalid .lean4export v3.1.0 header in {ndjson_path.name}"
    if axiom_lines > 0:
        return False, f"CIC bundle contains {axiom_lines} axiom declaration(s)!"

    # 2. Run external k1check / godel-kernel if present
    k1_bin, rk_bin = find_external_cic_checkers(root)
    notes: List[str] = [f"ndjson={line_count}L,0-axioms"]

    if rk_bin:
        r = subprocess.run([rk_bin, str(ndjson_path)], capture_output=True, text=True)
        out = r.stdout + "\n" + r.stderr
        if (
            r.returncode != 0
            or "0 rejected, 0 hit a limit, 0 not supported" not in out
            or not re.search(r"^axioms:\s*none\s*$", out, re.M)
        ):
            return False, f"godel-kernel rejected CIC bundle: {out.strip()[:300]}"
        notes.append("godel-kernel=OK")

    if k1_bin:
        run_sh = root / "gkernel" / "kernel" / "run.sh"
        env = dict(os.environ)
        env["GKERNEL_BIN"] = k1_bin
        if run_sh.is_file():
            cmd = ["sh", str(run_sh), "--sealed", str(ndjson_path)]
        else:
            cmd = [k1_bin, "--sealed", str(ndjson_path)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        out = r.stdout + "\n" + r.stderr
        if r.returncode != 0 or "declined 0 invalid 0 internal 0 native 0" not in out:
            return False, f"k1check --sealed rejected CIC bundle: {out.strip()[:300]}"
        notes.append("k1check=OK")

    if require_external and not k1_bin and not rk_bin:
        return False, "external CIC checker required (--require-cic-checker) but neither k1check nor godel-kernel found"
    if not k1_bin and not rk_bin:
        notes.append("external-checker=absent")

    return True, ", ".join(notes)


def prove_one_file(
    root: pathlib.Path,
    godel_bin: str,
    rel_str: str,
    slow_vc_ms: int,
    max_vc_ms: int,
    timeout_s: int,
    export_cic: bool = False,
    require_cic_checker: bool = False,
) -> Dict[str, object]:
    t0 = time.monotonic()
    cmd = [
        godel_bin,
        "prove",
        "--no-cache",
        "--strict-slow",
        "--slow-vc-ms",
        str(slow_vc_ms),
        "--max-vc-ms",
        str(max_vc_ms),
        "--json",
    ]
    tmp_dir: Optional[str] = None
    cic_path: Optional[pathlib.Path] = None
    if export_cic:
        tmp_dir = tempfile.mkdtemp(prefix="godel_cic_audit_")
        cic_path = pathlib.Path(tmp_dir) / (rel_str.replace("/", "_") + ".ndjson")
        cmd.extend(["--export-cic", str(cic_path)])
    cmd.append(rel_str)

    try:
        r = subprocess.run(
            cmd,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        parsed = None
        if r.stdout.strip().startswith("{"):
            try:
                parsed = json.loads(r.stdout)
            except json.JSONDecodeError:
                parsed = None
        if parsed is not None and isinstance(parsed.get("files"), list) and parsed["files"]:
            frec = parsed["files"][0]
            proved = int(frec.get("proved", 0))
            gk_checked = int(frec.get("gkernel", 0))
            refuted = int(frec.get("refuted", 0))
            open_vcs = int(frec.get("open", 0))
            budget = int(frec.get("budget", 0))
            slow = int(frec.get("slow", 0))
            ok = r.returncode == 0 and bool(frec.get("ok")) and gk_checked == proved
            cic_note = ""
            if ok and export_cic and cic_path is not None:
                cic_ok, cic_note = audit_exported_cic(
                    root, cic_path, require_external=require_cic_checker
                )
                if not cic_ok:
                    ok = False
            detail = ""
            if not ok:
                errs = frec.get("errors") or []
                if cic_note and not ok and r.returncode == 0:
                    detail = cic_note
                elif errs:
                    e0 = errs[0]
                    detail = e0.get("message") or f"{e0.get('kind', 'error')}: {e0.get('obligation', '')} in {e0.get('decl', '')}"
                else:
                    detail = f"exit {r.returncode}"
            return {
                "file": rel_str,
                "status": "PROVED" if ok else ("CIC_FAILED" if (r.returncode == 0 and cic_note) else "FAILED"),
                "ok": ok,
                "proved": proved,
                "gkernel": gk_checked,
                "refuted": refuted,
                "open": open_vcs,
                "budget": budget,
                "slow": slow,
                "elapsed_ms": elapsed_ms,
                "cic": cic_note,
                "detail": detail[:220],
            }

        combined = r.stdout + "\n" + r.stderr
        proved_m = PROVED_SUMMARY_RE.search(combined)
        failed_m = FAILED_SUMMARY_RE.search(combined)

        if r.returncode == 0 and proved_m:
            gk_checked = int(proved_m.group(1))
            total_vcs = int(proved_m.group(2))
            ok = gk_checked == total_vcs
            cic_note = ""
            if ok and export_cic and cic_path is not None:
                cic_ok, cic_note = audit_exported_cic(
                    root, cic_path, require_external=require_cic_checker
                )
                if not cic_ok:
                    ok = False
            return {
                "file": rel_str,
                "status": "PROVED" if ok else "CIC_FAILED",
                "ok": ok,
                "proved": total_vcs,
                "gkernel": gk_checked,
                "refuted": 0,
                "open": 0,
                "budget": 0,
                "slow": 0,
                "elapsed_ms": elapsed_ms,
                "cic": cic_note,
                "detail": "" if ok else cic_note,
            }

        proved = gkernel = refuted = open_vcs = budget = slow = 0
        if failed_m:
            proved = int(failed_m.group(1))
            gkernel = int(failed_m.group(2))
            refuted = int(failed_m.group(3))
            open_vcs = int(failed_m.group(4))
            budget = int(failed_m.group(5) or 0)
            slow = int(failed_m.group(6) or 0)
        first_err = next(
            (ln.strip() for ln in combined.splitlines() if ln.strip().startswith("error")),
            combined.strip().splitlines()[-1] if combined.strip() else f"exit {r.returncode}",
        )
        return {
            "file": rel_str,
            "status": "FAILED",
            "ok": False,
            "proved": proved,
            "gkernel": gkernel,
            "refuted": refuted,
            "open": open_vcs,
            "budget": budget,
            "slow": slow,
            "elapsed_ms": elapsed_ms,
            "cic": "",
            "detail": first_err[:220],
        }
    except subprocess.TimeoutExpired:
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        return {
            "file": rel_str,
            "status": "TIMEOUT",
            "ok": False,
            "proved": 0,
            "gkernel": 0,
            "refuted": 0,
            "open": 0,
            "budget": 0,
            "slow": 0,
            "elapsed_ms": elapsed_ms,
            "cic": "",
            "detail": f"timed out after {timeout_s}s",
        }
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def print_static_report(report: Dict[str, object]) -> None:
    status = "PASS" if report["ok"] else "FAIL"
    print(
        f"[audit-static] {status} ({report['elapsed_ms']} ms) — "
        f"scanned {report['scanned_files']} files "
        f"({report['godelc_files']} godelc + {report['gkernel_files']} transitive gkernel)"
    )
    print(
        f"  1. Forbidden tokens (axiom/assume/sorry/@[extern_c]): "
        f"{len(report['forbidden_hits'])} hit(s)"
    )
    for h in report["forbidden_hits"][:20]:
        print(f"     - {h}")
    print(
        f"  2. Format & strict lint: "
        f"fmt_errors={len(report['fmt_errors'])}, "
        f"godelc_lint_errors={len(report['godelc_lint_errors'])}, "
        f"gkernel_lint_warnings={report['gkernel_lint_warnings']}/{report['gkernel_lint_budget']}"
    )
    for e in report["fmt_errors"][:5]:
        print(f"     - fmt: {e.splitlines()[0]}")
    for e in report["godelc_lint_errors"][:5]:
        print(f"     - lint: {e.splitlines()[0]}")
    print(
        f"  3. `! Div` ratchet: {report['div_total']} <= {report['div_baseline_total']} "
        f"({len(report['div_violations'])} regression(s))"
    )
    for v in report["div_violations"]:
        print(f"     - {v}")
    print(
        f"  4. Locked `{VERIFIED_THEOREMS_REL}` contract: "
        f"{'OK' if not report['lock_errors'] else 'TAMPERED'}"
    )
    for e in report["lock_errors"]:
        print(f"     - {e}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Official Anti-Gaming & 100% Verification Gate for godelc/ + gkernel/"
    )
    ap.add_argument(
        "--root",
        default=str(pathlib.Path(__file__).resolve().parent.parent),
        help="Repository root directory",
    )
    ap.add_argument("--godel", default=None, help="Path to godel compiler binary")
    ap.add_argument(
        "--audit-static",
        action="store_true",
        help="Run fast (< 2 s) static anti-gaming audit across godelc/ + transitive gkernel/",
    )
    ap.add_argument(
        "--subset",
        nargs="+",
        default=None,
        help="Run static anti-gaming + cold strict proof verification on specified .gl files",
    )
    ap.add_argument(
        "--census",
        action="store_true",
        help="Run cold strict proof census across all godelc/ + transitive gkernel/ modules",
    )
    ap.add_argument(
        "--all-gkernel",
        action="store_true",
        help="Include all gkernel/**/*.gl files instead of only transitive imports of godelc/",
    )
    ap.add_argument(
        "--only-godelc",
        action="store_true",
        help="With --census, scan only godelc/**/*.gl modules",
    )
    ap.add_argument(
        "--strict-gkernel-lint",
        action="store_true",
        help="Require 0 lint warnings in gkernel/ (instead of the pre-existing ratchet)",
    )
    ap.add_argument(
        "--slow-vc-ms",
        type=int,
        default=500,
        help="Per-VC slow threshold in ms (default: 500)",
    )
    ap.add_argument(
        "--max-vc-ms",
        type=int,
        default=2000,
        help="Per-VC hard wall-clock budget in ms (default: 2000)",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Per-module prover timeout in seconds (default: 120)",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=min(8, max(1, os.cpu_count() or 4)),
        help="Parallel worker count (default: min(8, cpu_count))",
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="With --census, limit number of modules checked (0 = all)",
    )
    ap.add_argument(
        "--export-cic",
        action="store_true",
        help="Export sealed .lean4export v3.1.0 CIC proof bundle and audit with external checker if present",
    )
    ap.add_argument(
        "--require-cic-checker",
        action="store_true",
        help="Fail if --export-cic is set and neither k1check nor godel-kernel is present",
    )
    ap.add_argument("--json", action="store_true", help="Emit JSON summary to stdout")

    args = ap.parse_args(argv)
    if not (args.audit_static or args.subset or args.census):
        ap.error("must specify at least one of --audit-static, --subset, or --census")

    root = pathlib.Path(args.root).resolve()
    godel_bin = resolve_godel_bin(root, args.godel)
    godelc_files, gkernel_files = discover_scope(root, include_all_gkernel=args.all_gkernel)

    overall_ok = True
    json_out: Dict[str, object] = {}

    if args.audit_static:
        ok, rep = run_static_audit(
            root=root,
            godel_bin=godel_bin,
            godelc_files=godelc_files,
            gkernel_files=gkernel_files,
            strict_gkernel_lint=args.strict_gkernel_lint,
            check_lock=True,
            jobs=args.jobs,
        )
        json_out["audit_static"] = rep
        if not args.json:
            print_static_report(rep)
        if not ok:
            overall_ok = False

    if args.subset:
        subset_rels: List[pathlib.Path] = []
        for raw_f in args.subset:
            p = pathlib.Path(raw_f)
            if p.is_absolute():
                p = p.resolve().relative_to(root)
            subset_rels.append(p)

        # Static gate strictly enforced on every subset file (0 forbidden, 0 fmt, 0 lint, `! Div` ratchet)
        sub_ok, sub_static = run_static_audit(
            root=root,
            godel_bin=godel_bin,
            godelc_files=subset_rels,
            gkernel_files=[],
            strict_gkernel_lint=True,
            check_lock=False,
            jobs=min(args.jobs, len(subset_rels)),
        )
        if not sub_ok:
            overall_ok = False
            if not args.json:
                print("[subset] STATIC ANTI-GAMING GATE FAILED:")
                print_static_report(sub_static)

        results: List[Dict[str, object]] = []
        with ThreadPoolExecutor(max_workers=min(args.jobs, len(subset_rels))) as ex:
            futs = {
                ex.submit(
                    prove_one_file,
                    root,
                    godel_bin,
                    p.as_posix(),
                    args.slow_vc_ms,
                    args.max_vc_ms,
                    args.timeout,
                    args.export_cic,
                    args.require_cic_checker,
                ): p.as_posix()
                for p in subset_rels
            }
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: str(r["file"]))

        proved_cnt = sum(1 for r in results if r["ok"])
        total_vcs = sum(int(r["proved"]) for r in results)
        total_gk = sum(int(r["gkernel"]) for r in results)
        if proved_cnt != len(results):
            overall_ok = False

        json_out["subset"] = {
            "static": sub_static,
            "proved_modules": proved_cnt,
            "total_modules": len(results),
            "total_vcs": total_vcs,
            "gkernel_vcs": total_gk,
            "results": results,
        }
        if not args.json:
            print(
                f"[subset] {proved_cnt}/{len(results)} modules PROVED+GKERNEL "
                f"({total_gk}/{total_vcs} VCs, slow_vc_ms={args.slow_vc_ms}, max_vc_ms={args.max_vc_ms})"
            )
            for r in results:
                extra = f" [{r['cic']}]" if r["cic"] else ""
                if r["ok"]:
                    print(
                        f"  [PASS] {r['file']}: {r['gkernel']}/{r['proved']} VCs "
                        f"({r['elapsed_ms']} ms){extra}"
                    )
                else:
                    print(
                        f"  [FAIL] {r['file']}: status={r['status']} "
                        f"proved={r['proved']} gkernel={r['gkernel']} "
                        f"refuted={r['refuted']} open={r['open']} "
                        f"budget={r['budget']} slow={r['slow']} "
                        f"({r['elapsed_ms']} ms) — {r['detail']}"
                    )

    if args.census:
        targets = list(godelc_files) if args.only_godelc else list(godelc_files) + list(gkernel_files)
        if args.limit > 0:
            targets = targets[: args.limit]
        t0 = time.monotonic()
        results = []
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = [
                ex.submit(
                    prove_one_file,
                    root,
                    godel_bin,
                    p.as_posix(),
                    args.slow_vc_ms,
                    args.max_vc_ms,
                    args.timeout,
                    args.export_cic,
                    args.require_cic_checker,
                )
                for p in targets
            ]
            for fut in as_completed(futs):
                results.append(fut.result())
        results.sort(key=lambda r: str(r["file"]))
        elapsed_ms = int((time.monotonic() - t0) * 1000)

        proved_mods = [r for r in results if r["ok"]]
        rem_mods = [r for r in results if not r["ok"]]
        total_vcs = sum(int(r["proved"]) for r in results)
        total_gk = sum(int(r["gkernel"]) for r in results)

        json_out["census"] = {
            "elapsed_ms": elapsed_ms,
            "proved_modules": len(proved_mods),
            "remaining_modules": len(rem_mods),
            "total_modules": len(results),
            "total_proved_vcs": total_vcs,
            "total_gkernel_vcs": total_gk,
            "proved_list": [r["file"] for r in proved_mods],
            "results": results,
        }
        if not args.json:
            print(
                f"[census] {len(proved_mods)}/{len(results)} modules 100% PROVED+GKERNEL "
                f"({len(rem_mods)} remaining, {total_gk} gkernel VCs, {elapsed_ms} ms)"
            )
            for r in proved_mods:
                print(f"  [PROVED] {r['file']} ({r['gkernel']}/{r['proved']} VCs, {r['elapsed_ms']} ms)")
            for r in rem_mods[:30]:
                print(
                    f"  [TODO]   {r['file']} (proved={r['proved']} gk={r['gkernel']} "
                    f"ref={r['refuted']} open={r['open']} budget={r['budget']} slow={r['slow']})"
                )
            if len(rem_mods) > 30:
                print(f"  ... ({len(rem_mods) - 30} more remaining modules; use --json for full list)")

    if args.json:
        print(json.dumps(json_out, indent=2))

    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
