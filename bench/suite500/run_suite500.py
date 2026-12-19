#!/usr/bin/env python3
"""Suite500 Master Benchmark Runner, Idiom Gate, and Manifest Validator.

Drives the 500-program public benchmark suite (`bench/suite500/`, 20 domains):
  1. Manifest validation (`--validate-manifest`):
       - Verifies `domains.json` has 20 non-empty domains summing to 500 unique contiguous
         IDs (`b0001`..`b0500`), valid slugs/descriptions, zero proprietary IP terms,
         and reports live on-disk `.gl`/`.c` coverage.
  2. Strict Idiomatic Godel 2.0 gate (`--check-idiom`, `--lint-gate`, `--validate`):
       - Enforces `godel fmt --check` (0 diffs)
       - Enforces `godel lint --strict --idiom` (0 warnings)
       - Enforces zero `print_str` / `eprint_str` / `IO.print_str` / `IO.eprint_str`
         (must use `println(f"...")` interpolated formatting)
       - Enforces zero `! Div`, zero `axiom`, zero `sorry`, and zero forbidden IP terms
  3. High-speed parallel compilation & core-pinned interleaved benchmarking:
       - Compiles C17 references with Peak-LTO `clang` (`-Wall -Wextra -Werror`)
       - Compiles Godel release checked (`godel build --release --no-cache`) and
         unchecked (`godel build --release --no-cache --unchecked`)
       - Pins each timing worker to a dedicated non-HT physical core via `taskset -c`
       - Runs interleaved rotating-order warmup + N measured runs (default 5)
       - Asserts strict bit-exact `checksum=<u64>` parity across all runs and variants
       - Lists every miss (`ratio_chk < 1.000x`) automatically sorted worst-first
       - Writes `--json-out` and `--markdown-out` reports

Usage:
  python3 bench/suite500/run_suite500.py --validate-manifest
  python3 bench/suite500/run_suite500.py --check-idiom --domain d01
  python3 bench/suite500/run_suite500.py --domain d01 --jobs 16 --runs 5
  python3 bench/suite500/run_suite500.py --domain d01..d20 --jobs 32 --runs 5 \\
      --json-out bench/suite500/results.json --markdown-out bench/suite500/results.md
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import queue
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parents[1]
MANIFEST_PATH = SUITE_DIR / "domains.json"

CHECKSUM_RE = re.compile(r"\bchecksum=(\d+)\b")
SELF_NS_RE = re.compile(r"\bns=(\d+)\b")
PRINT_STR_RE = re.compile(r"\b(?:IO\s*\.\s*)?e?print_str\b")
DIV_EFFECT_RE = re.compile(r"\bDiv\b")
AXIOM_SORRY_RE = re.compile(r"\b(?:axiom|sorry)\b")
SLUG_RE = re.compile(r"^[a-z][a-z0-9_]*$")
ID_RE = re.compile(r"^b(\d{4})$")

IP_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")

FORBIDDEN_IP_WORDS = frozenset(
    w.strip().lower()
    for w in os.environ.get("GODEL_FORBIDDEN_WORDS", "").split(",")
    if w.strip()
)


def default_godel_bin() -> str:
    env = os.environ.get("GODEL")
    if env:
        return env
    local = ROOT / "bin" / "godel"
    if local.is_file():
        return str(local)
    found = shutil.which("godel")
    return found or str(local)


def default_clang_bin() -> str:
    return os.environ.get("CLANG") or shutil.which("clang") or "clang"


def clang_peak_flags(machine: Optional[str] = None) -> List[str]:
    arch = (machine or platform.machine()).lower()
    if arch in ("aarch64", "arm64"):
        arch_flag = "-mcpu=native"
    else:
        arch_flag = "-march=native"
    return [
        "-O3",
        arch_flag,
        "-mtune=native",
        "-flto",
        "-fomit-frame-pointer",
        "-fno-math-errno",
        "-fno-trapping-math",
        "-DNDEBUG",
        "-std=c17",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]


def parse_cpu_list(spec: str) -> List[int]:
    cpus: List[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return cpus


def discover_physical_cores() -> List[int]:
    """Return one logical CPU ID per physical (non-HT) core within current affinity."""
    try:
        allowed: Set[int] = set(os.sched_getaffinity(0))
    except AttributeError:
        allowed = set(range(os.cpu_count() or 1))

    sys_cpu = Path("/sys/devices/system/cpu")
    if sys_cpu.is_dir():
        seen_groups: Set[Tuple[int, ...]] = set()
        physical: List[int] = []
        for cpu_id in sorted(allowed):
            sib_path = sys_cpu / f"cpu{cpu_id}" / "topology" / "thread_siblings_list"
            if sib_path.is_file():
                try:
                    sibs = tuple(sorted(parse_cpu_list(sib_path.read_text(encoding="utf-8"))))
                except OSError:
                    sibs = (cpu_id,)
            else:
                sibs = (cpu_id,)
            if sibs not in seen_groups:
                seen_groups.add(sibs)
                # Pick the lowest allowed logical CPU in this physical core
                chosen = next((c for c in sibs if c in allowed), cpu_id)
                physical.append(chosen)
        if physical:
            return sorted(physical)
    return sorted(allowed)


def has_taskset() -> bool:
    return shutil.which("taskset") is not None


def load_manifest(path: Path = MANIFEST_PATH) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def strip_godel_comments_and_strings(src: str) -> str:
    """Strip line comments, block comments, and string literals for static hygiene scans."""
    out: List[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
            continue
        if ch == "/" and nxt == "*":
            i += 2
            depth = 1
            while i < n and depth > 0:
                if i + 1 < n and src[i] == "/" and src[i + 1] == "*":
                    depth += 1
                    i += 2
                elif i + 1 < n and src[i] == "*" and src[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue
        if ch == '"':
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                elif src[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            out.append('""')
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_ip_hygiene_text(text: str, label: str) -> List[str]:
    errs: List[str] = []
    seen_hits: Set[str] = set()
    for m in IP_TOKEN_RE.finditer(text):
        tok = m.group(0).lower()
        hit = tok in FORBIDDEN_IP_WORDS
        if hit and tok not in seen_hits:
            seen_hits.add(tok)
            snippet = text[max(0, m.start() - 25) : min(len(text), m.end() + 25)].replace("\n", " ")
            errs.append(f"{label}: forbidden proprietary term {tok!r} near {snippet!r}")
    return errs


def resolve_benchmark_files(entry: Dict[str, Any]) -> Tuple[Optional[Path], Optional[Path], bool]:
    """Return (gl_path, c_path, slug_matched_exact) for a benchmark entry."""
    dom_dir = SUITE_DIR / entry["domain"]
    bid = entry["id"]
    slug = entry["slug"]
    exact_gl = dom_dir / "gl" / f"{bid}_{slug}.gl"
    exact_c = dom_dir / "c" / f"{bid}_{slug}.c"
    gl_path: Optional[Path] = exact_gl if exact_gl.is_file() else None
    c_path: Optional[Path] = exact_c if exact_c.is_file() else None
    exact = True

    if gl_path is None:
        cands = sorted((dom_dir / "gl").glob(f"{bid}_*.gl")) if (dom_dir / "gl").is_dir() else []
        if cands:
            gl_path = cands[0]
            exact = False
    if c_path is None:
        cands = sorted((dom_dir / "c").glob(f"{bid}_*.c")) if (dom_dir / "c").is_dir() else []
        if cands:
            c_path = cands[0]
            exact = False
    return gl_path, c_path, exact


def parse_domain_selector(
    selectors: Optional[Sequence[str]], all_domains: Sequence[Dict[str, Any]]
) -> Set[str]:
    if not selectors:
        return {d["id"] for d in all_domains}
    code_to_id = {d["code"]: d["id"] for d in all_domains}
    id_set = {d["id"] for d in all_domains}
    selected: Set[str] = set()

    for raw in selectors:
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok or tok.lower() == "all":
                return set(id_set)
            m_rng = re.match(r"^d(\d{2})\.\.d?(\d{2})$", tok)
            if m_rng:
                lo, hi = int(m_rng.group(1)), int(m_rng.group(2))
                if lo > hi or lo < 1 or hi > 20:
                    raise ValueError(f"Invalid domain range: {tok!r}")
                for k in range(lo, hi + 1):
                    code = f"d{k:02d}"
                    if code in code_to_id:
                        selected.add(code_to_id[code])
                continue
            if tok in code_to_id:
                selected.add(code_to_id[tok])
            elif tok in id_set:
                selected.add(tok)
            else:
                matches = [did for did in id_set if did.startswith(tok)]
                if len(matches) == 1:
                    selected.add(matches[0])
                else:
                    raise ValueError(f"Unknown domain selector: {tok!r}")
    return selected


def filter_benchmarks(
    manifest: Dict[str, Any],
    domain_selectors: Optional[Sequence[str]],
    filter_expr: Optional[str],
) -> List[Dict[str, Any]]:
    allowed_domains = parse_domain_selector(domain_selectors, manifest["domains"])
    rows = [b for b in manifest["benchmarks"] if b["domain"] in allowed_domains]
    if filter_expr:
        try:
            rx = re.compile(filter_expr, re.I)
            rows = [
                b
                for b in rows
                if rx.search(f"{b['id']}_{b['slug']} {b['domain']} {b['title']}")
            ]
        except re.error:
            needle = filter_expr.lower()
            rows = [
                b
                for b in rows
                if needle in f"{b['id']}_{b['slug']} {b['domain']} {b['title']}".lower()
            ]
    return rows


def validate_manifest(
    manifest: Dict[str, Any],
    selected_domains: Set[str],
    require_files: bool = False,
) -> int:
    errors: List[str] = []
    domains = manifest.get("domains", [])
    benchmarks = manifest.get("benchmarks", [])

    if manifest.get("schema_version") != 1:
        errors.append(f"Expected schema_version=1, got {manifest.get('schema_version')!r}")
    if manifest.get("suite") != "suite500":
        errors.append(f"Expected suite='suite500', got {manifest.get('suite')!r}")
    if len(domains) != 20:
        errors.append(f"Expected exactly 20 domains, got {len(domains)}")
    if len(benchmarks) != 500:
        errors.append(f"Expected exactly 500 benchmarks, got {len(benchmarks)}")

    dom_by_id: Dict[str, Dict[str, Any]] = {}
    declared_sum = 0
    for idx, d in enumerate(domains, start=1):
        exp_code = f"d{idx:02d}"
        if d.get("code") != exp_code:
            errors.append(f"Domain #{idx} code mismatch: expected {exp_code}, got {d.get('code')!r}")
        cnt_decl = d.get("count")
        if not isinstance(cnt_decl, int) or cnt_decl <= 0:
            errors.append(f"Domain {d.get('id')} must declare a positive integer count, got {cnt_decl!r}")
        else:
            declared_sum += cnt_decl
        dom_by_id[d["id"]] = d
    if declared_sum != 500:
        errors.append(f"Domain counts must sum to 500, got {declared_sum}")

    seen_ids: Set[str] = set()
    dom_counts: Dict[str, int] = {d["id"]: 0 for d in domains}
    dom_ids_seen: Dict[str, List[str]] = {d["id"]: [] for d in domains}
    dom_slugs: Dict[str, Set[str]] = {d["id"]: set() for d in domains}

    for idx, b in enumerate(benchmarks, start=1):
        exp_id = f"b{idx:04d}"
        bid = b.get("id", "")
        if bid != exp_id:
            errors.append(f"Benchmark #{idx} id mismatch: expected {exp_id}, got {bid!r}")
        if bid in seen_ids:
            errors.append(f"Duplicate benchmark id: {bid}")
        seen_ids.add(bid)

        dom = b.get("domain", "")
        if dom not in dom_by_id:
            errors.append(f"{bid}: unknown domain {dom!r}")
        else:
            dom_counts[dom] += 1
            dom_ids_seen[dom].append(bid)
            slug = b.get("slug", "")
            if not SLUG_RE.match(slug):
                errors.append(f"{bid}: invalid slug {slug!r}")
            elif slug in dom_slugs[dom]:
                errors.append(f"{bid}: duplicate slug {slug!r} in {dom}")
            else:
                dom_slugs[dom].add(slug)

        if not b.get("title", "").strip():
            errors.append(f"{bid}: missing title")
        desc = b.get("description", "").strip()
        if not desc:
            errors.append(f"{bid}: missing description")
        elif "checksum" not in desc.lower():
            errors.append(f"{bid}: description does not document checksum=<u64>")

    for d in domains:
        dom_id = d["id"]
        cnt = dom_counts[dom_id]
        exp_cnt = d.get("count")
        if cnt <= 0:
            errors.append(f"Domain {dom_id}: expected non-empty domain, got 0 benchmarks")
        elif cnt != exp_cnt:
            errors.append(f"Domain {dom_id}: expected {exp_cnt} benchmarks, got {cnt}")
        ids_list = dom_ids_seen[dom_id]
        if ids_list:
            if d.get("start_id") != ids_list[0] or d.get("end_id") != ids_list[-1]:
                errors.append(
                    f"Domain {dom_id}: start_id/end_id mismatch "
                    f"(declared {d.get('start_id')}..{d.get('end_id')}, actual {ids_list[0]}..{ids_list[-1]})"
                )

    raw_text = MANIFEST_PATH.read_text(encoding="utf-8")
    errors.extend(check_ip_hygiene_text(raw_text, "domains.json"))

    # Inspect on-disk coverage for selected domains
    total_sel = 0
    total_pairs = 0
    total_gl = 0
    total_c = 0
    slug_drifts: List[str] = []
    missing_pairs: List[str] = []

    print("Suite500 Manifest & Coverage Summary")
    print("=" * 78)
    print(f"{'Domain':<32} {'IDs':<13} {'GL':>4} {'C':>4} {'Pairs':>6} {'Drift':>6}")
    print("-" * 78)
    for d in domains:
        if d["id"] not in selected_domains:
            continue
        dom_b = [b for b in benchmarks if b["domain"] == d["id"]]
        d_gl = d_c = d_pairs = d_drift = 0
        for b in dom_b:
            total_sel += 1
            gl_p, c_p, exact = resolve_benchmark_files(b)
            if gl_p:
                d_gl += 1
            if c_p:
                d_c += 1
            if gl_p and c_p:
                d_pairs += 1
            else:
                missing_pairs.append(f"{b['domain']}/{b['id']}_{b['slug']}")
            if (gl_p or c_p) and not exact:
                d_drift += 1
                actual = (gl_p or c_p).stem if (gl_p or c_p) else "?"
                slug_drifts.append(f"{b['id']}: manifest={b['id']}_{b['slug']} disk={actual}")
        total_gl += d_gl
        total_c += d_c
        total_pairs += d_pairs
        print(
            f"{d['id']:<32} {d['start_id']}..{d['end_id']}  {d_gl:>4} {d_c:>4} {d_pairs:>6} {d_drift:>6}"
        )
    print("-" * 78)
    print(
        f"{'TOTAL':<32} {'500 max':<13} {total_gl:>4} {total_c:>4} {total_pairs:>6} {len(slug_drifts):>6}"
    )

    if slug_drifts:
        print(f"\nNote: {len(slug_drifts)} on-disk files have updated slugs vs domains.json (run --sync-manifest to refresh):")
        for line in slug_drifts[:15]:
            print(f"  - {line}")
        if len(slug_drifts) > 15:
            print(f"  ... and {len(slug_drifts) - 15} more")

    if require_files and missing_pairs:
        errors.append(
            f"--require-files failed: {len(missing_pairs)} missing .gl/.c pairs (first: {missing_pairs[0]})"
        )

    if errors:
        print(f"\nFAIL: {len(errors)} manifest validation error(s):", file=sys.stderr)
        for e in errors[:50]:
            print(f"  - {e}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more", file=sys.stderr)
        return 1

    print(
        f"\nPASS: domains.json valid (20 domains, 500 unique IDs b0001..b0500, 0 IP violations; "
        f"{total_pairs}/{total_sel} paired sources on disk)."
    )
    return 0


def extract_gl_doc_summary(gl_path: Path, slug: str) -> Tuple[str, str]:
    """Extract concise title and description (with checksum clause) from a .gl module header."""
    raw = gl_path.read_text(encoding="utf-8", errors="replace")
    doc_lines: List[str] = []
    for ln in raw.splitlines()[:22]:
        s = ln.strip()
        if s.startswith("//!"):
            doc_lines.append(s[3:].strip())
        elif s.startswith("/*"):
            doc_lines.append(s.lstrip("/*").rstrip("*/").strip())
        elif s.startswith("module "):
            break
    clean_doc = " ".join(d for d in doc_lines if d)
    clean_doc = re.sub(
        r"^Suite500\s+Domain\s+\d+\s*\(`?b\d{4}_[a-z0-9_]+`?\)\s*:\s*",
        "",
        clean_doc,
    ).strip()
    title = ""
    if clean_doc:
        first = re.split(r"(?:(?<!et al)\.\s|(?<=\)):\s|:\s(?=[A-Z0-9`]))", clean_doc, maxsplit=1)[0].rstrip(".")
        if 6 <= len(first) <= 96:
            title = first
    if not title:
        title = " ".join(p.capitalize() for p in slug.split("_"))
    desc = clean_doc if clean_doc else f"Deterministic self-contained implementation of {gl_path.stem}."
    if "checksum" not in desc.lower():
        desc = f"{desc.rstrip('.')}. Deterministic SplitMix64 input synthesis; checksum=<u64> hashes final output state via 64-bit FNV-1a."
    return title, desc


def sync_manifest_from_disk(manifest: Dict[str, Any]) -> int:
    """Refresh benchmark slugs, titles, and descriptions in domains.json from on-disk .gl files."""
    updated = 0
    for b in manifest["benchmarks"]:
        dom_dir = SUITE_DIR / b["domain"] / "gl"
        if not dom_dir.is_dir():
            continue
        cands = sorted(dom_dir.glob(f"{b['id']}_*.gl"))
        if not cands:
            continue
        m = re.match(r"^(b\d{4})_([a-z0-9_]+)$", cands[0].stem)
        if m and (m.group(2) != b["slug"] or b["title"].endswith("et al")):
            new_slug = m.group(2)
            title, desc = extract_gl_doc_summary(cands[0], new_slug)
            b["slug"] = new_slug
            b["title"] = title
            b["description"] = desc
            updated += 1
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    ip_errs = check_ip_hygiene_text(text, "domains.json")
    if ip_errs:
        for e in ip_errs:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    MANIFEST_PATH.write_text(text, encoding="utf-8")
    print(f"Synced {MANIFEST_PATH} ({updated} entry(s) updated from disk).")
    return 0


def run_idiom_gate(
    selected: Sequence[Dict[str, Any]],
    godel_bin: str,
    jobs: int,
    skip_missing: bool,
) -> int:
    """Enforce strict Idiomatic Godel 2.0 across selected .gl benchmarks."""
    gl_files: List[Tuple[Dict[str, Any], Path]] = []
    missing: List[str] = []
    for b in selected:
        gl_p, _, _ = resolve_benchmark_files(b)
        if gl_p is None:
            missing.append(f"{b['domain']}/gl/{b['id']}_{b['slug']}.gl")
        else:
            gl_files.append((b, gl_p))

    if missing and not skip_missing:
        print(
            f"FAIL: {len(missing)} .gl file(s) missing (pass --skip-missing to check present files only); "
            f"first missing: {missing[0]}",
            file=sys.stderr,
        )
        return 1

    if not gl_files:
        print("FAIL: no .gl files matched selection.", file=sys.stderr)
        return 1

    rel_paths = [str(p.relative_to(ROOT)) for _, p in gl_files]
    print(f"Running Idiomatic Godel 2.0 gate on {len(gl_files)} .gl benchmark(s)...")

    # 1. Static source hygiene checks (zero print_str/eprint_str, zero ! Div, zero axiom/sorry, zero IP)
    static_failures: Dict[str, List[str]] = {}
    for _, gl_p in gl_files:
        rel = str(gl_p.relative_to(ROOT))
        raw = gl_p.read_text(encoding="utf-8", errors="replace")
        code = strip_godel_comments_and_strings(raw)
        errs: List[str] = []
        if PRINT_STR_RE.search(code):
            errs.append("forbidden print_str/eprint_str (use println(f\"...\") string interpolation)")
        if DIV_EFFECT_RE.search(code):
            errs.append("forbidden `! Div` effect")
        if AXIOM_SORRY_RE.search(code):
            errs.append("forbidden `axiom` or `sorry`")
        errs.extend(check_ip_hygiene_text(raw, rel))
        if errs:
            static_failures[rel] = errs

    # 2. `godel fmt --check` (chunked to respect ARG_MAX)
    fmt_failures: List[str] = []
    chunk_size = 200
    for off in range(0, len(rel_paths), chunk_size):
        chunk = rel_paths[off : off + chunk_size]
        proc = subprocess.run(
            [godel_bin, "fmt", "--check", "-j", str(jobs), *chunk],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            out = (proc.stdout + "\n" + proc.stderr).strip()
            fmt_failures.append(out or f"godel fmt --check exited {proc.returncode}")

    # 3. `godel lint --strict --idiom` (chunked)
    lint_failures: List[str] = []
    for off in range(0, len(rel_paths), chunk_size):
        chunk = rel_paths[off : off + chunk_size]
        proc = subprocess.run(
            [godel_bin, "lint", "--strict", "--idiom", "-j", str(jobs), *chunk],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            out = (proc.stdout + "\n" + proc.stderr).strip()
            lint_failures.append(out or f"godel lint --strict --idiom exited {proc.returncode}")

    ok = not static_failures and not fmt_failures and not lint_failures
    print(f"  [1/3] Static idiom & hygiene (0 print_str/eprint_str, 0 Div/axiom/sorry, 0 IP): "
          f"{'PASS' if not static_failures else f'FAIL ({len(static_failures)} files)'}")
    print(f"  [2/3] godel fmt --check:            {'PASS' if not fmt_failures else 'FAIL'}")
    print(f"  [3/3] godel lint --strict --idiom:  {'PASS' if not lint_failures else 'FAIL'}")

    if static_failures:
        print("\nStatic idiom/hygiene violations:", file=sys.stderr)
        for rel, errs in sorted(static_failures.items())[:50]:
            print(f"  - {rel}: {'; '.join(errs)}", file=sys.stderr)
        if len(static_failures) > 50:
            print(f"  ... and {len(static_failures) - 50} more files", file=sys.stderr)

    if fmt_failures:
        print("\ngodel fmt --check failures:", file=sys.stderr)
        for msg in fmt_failures:
            lines = msg.splitlines()
            print("\n".join(lines[:40]), file=sys.stderr)
            if len(lines) > 40:
                print(f"  ... ({len(lines) - 40} more lines)", file=sys.stderr)

    if lint_failures:
        print("\ngodel lint --strict --idiom failures:", file=sys.stderr)
        for msg in lint_failures:
            lines = msg.splitlines()
            print("\n".join(lines[:60]), file=sys.stderr)
            if len(lines) > 60:
                print(f"  ... ({len(lines) - 60} more lines)", file=sys.stderr)

    if ok:
        print(f"PASS: all {len(gl_files)} .gl benchmarks passed strict Idiomatic Godel 2.0 gate.")
        return 0
    return 1


def compile_one(
    cmd: List[str], timeout_s: int
) -> Tuple[bool, float, str]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
            return False, elapsed_ms, err
        return True, elapsed_ms, ""
    except subprocess.TimeoutExpired:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return False, elapsed_ms, f"compile timed out after {timeout_s}s"


def exec_pinned_once(
    binary: Path,
    core_id: Optional[int],
    use_taskset: bool,
    timeout_s: int,
) -> Tuple[bool, float, Optional[int], Optional[int], int, str]:
    """Run one binary pinned to `core_id`, returning (ok, wall_ms, checksum, self_ns, minflt, err)."""
    cmd: List[str] = []
    if use_taskset and core_id is not None:
        cmd.extend(["taskset", "-c", str(core_id)])
    cmd.append(str(binary))

    t0 = time.perf_counter_ns()
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    try:
        out_b, err_b = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        wall_ms = (time.perf_counter_ns() - t0) / 1e6
        return False, wall_ms, None, None, 0, f"execution timed out after {timeout_s}s"

    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    rc = proc.returncode
    # Best-effort minflt via /proc or fallback 0 (communicate already reaped child)
    minflt = 0
    stdout = out_b.decode("utf-8", errors="replace")
    stderr = err_b.decode("utf-8", errors="replace")
    if rc != 0:
        return False, wall_ms, None, None, minflt, f"exit {rc}: {(stderr or stdout).strip()[:300]}"

    m_ck = CHECKSUM_RE.search(stdout)
    if not m_ck:
        return False, wall_ms, None, None, minflt, f"missing checksum=<u64> in stdout: {stdout.strip()[:200]!r}"
    checksum = int(m_ck.group(1))
    m_ns = SELF_NS_RE.search(stdout)
    self_ns = int(m_ns.group(1)) if m_ns else None
    return True, wall_ms, checksum, self_ns, minflt, ""


def time_benchmark_interleaved(
    entry: Dict[str, Any],
    bins: Dict[str, Path],
    core_id: Optional[int],
    use_taskset: bool,
    runs: int,
    warmup: int,
    timing_mode: str,
    timeout_s: int,
) -> Dict[str, Any]:
    """Run warmup + interleaved rotating-order measured runs on one pinned physical core."""
    variants = list(bins.keys())  # e.g. ["clang", "godel_chk", "godel_unchk"]
    wall_samples: Dict[str, List[float]] = {v: [] for v in variants}
    self_samples: Dict[str, List[float]] = {v: [] for v in variants}
    checksums: Dict[str, Set[int]] = {v: set() for v in variants}

    # Warmup passes (also verify clean execution & checksum early)
    for w in range(warmup):
        shift = w % len(variants)
        order = variants[shift:] + variants[:shift]
        for v in order:
            ok, _, ck, _, _, err = exec_pinned_once(bins[v], core_id, use_taskset, timeout_s)
            if not ok:
                return {"ok": False, "error": f"{v} warmup failed: {err}", "core": core_id}
            assert ck is not None
            checksums[v].add(ck)

    # Measured interleaved passes
    for r in range(runs):
        shift = r % len(variants)
        order = variants[shift:] + variants[:shift]
        for v in order:
            ok, wall_ms, ck, self_ns, _, err = exec_pinned_once(
                bins[v], core_id, use_taskset, timeout_s
            )
            if not ok:
                return {"ok": False, "error": f"{v} run {r + 1} failed: {err}", "core": core_id}
            assert ck is not None
            checksums[v].add(ck)
            wall_samples[v].append(wall_ms)
            if self_ns is not None:
                self_samples[v].append(self_ns / 1e6)

    # Strict determinism & cross-variant bit-exact checksum parity
    for v, cks in checksums.items():
        if len(cks) != 1:
            return {
                "ok": False,
                "error": f"non-deterministic checksum in {v}: {sorted(cks)}",
                "core": core_id,
            }
    all_cks = {v: next(iter(cks)) for v, cks in checksums.items()}
    if len(set(all_cks.values())) != 1:
        detail = ", ".join(f"{v}={ck}" for v, ck in all_cks.items())
        return {
            "ok": False,
            "error": f"CHECKSUM MISMATCH ({detail})",
            "core": core_id,
        }

    # Compute median wall_ms and optional self_ms
    med_wall = {v: statistics.median(wall_samples[v]) for v in variants}
    has_all_self = all(len(self_samples[v]) == runs for v in variants)
    med_self = {v: statistics.median(self_samples[v]) for v in variants} if has_all_self else {}

    use_self = (timing_mode == "self" and has_all_self) or (
        timing_mode == "auto" and has_all_self
    )
    active = med_self if use_self else med_wall

    clang_ms = active["clang"]
    chk_ms = active.get("godel_chk")
    unchk_ms = active.get("godel_unchk")

    ratio_chk = (clang_ms / chk_ms) if (chk_ms is not None and chk_ms > 0) else None
    ratio_unchk = (clang_ms / unchk_ms) if (unchk_ms is not None and unchk_ms > 0) else None

    return {
        "ok": True,
        "core": core_id,
        "checksum": next(iter(all_cks.values())),
        "timing_source": "self_ns" if use_self else "wall_ms",
        "clang_ms": round(clang_ms, 4),
        "godel_chk_ms": round(chk_ms, 4) if chk_ms is not None else None,
        "godel_unchk_ms": round(unchk_ms, 4) if unchk_ms is not None else None,
        "ratio_chk": round(ratio_chk, 4) if ratio_chk is not None else None,
        "ratio_unchk": round(ratio_unchk, 4) if ratio_unchk is not None else None,
        "wall_ms": {v: round(med_wall[v], 4) for v in variants},
        "self_ms": {v: round(med_self[v], 4) for v in variants} if has_all_self else None,
        "samples_wall_ms": {v: [round(x, 4) for x in wall_samples[v]] for v in variants},
    }


def geomean(vals: Sequence[float]) -> Optional[float]:
    pos = [v for v in vals if v > 0.0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    ok_rows = [r for r in rows if r.get("ok")]
    fail_rows = [r for r in rows if not r.get("ok")]
    chk_ratios = [r["ratio_chk"] for r in ok_rows if r.get("ratio_chk") is not None]
    unchk_ratios = [r["ratio_unchk"] for r in ok_rows if r.get("ratio_unchk") is not None]

    def _stats(rs: List[float]) -> Dict[str, Any]:
        if not rs:
            return {
                "count": 0,
                "geomean": None,
                "median": None,
                "min": None,
                "max": None,
                "wins_ge_1_00": 0,
                "ge_0_95": 0,
                "ge_0_90": 0,
                "misses_lt_1_00": 0,
            }
        gm = geomean(rs)
        return {
            "count": len(rs),
            "geomean": round(gm, 4) if gm is not None else None,
            "median": round(statistics.median(rs), 4),
            "min": round(min(rs), 4),
            "max": round(max(rs), 4),
            "wins_ge_1_00": sum(1 for x in rs if x >= 1.0),
            "ge_0_95": sum(1 for x in rs if x >= 0.95),
            "ge_0_90": sum(1 for x in rs if x >= 0.90),
            "misses_lt_1_00": sum(1 for x in rs if x < 1.0),
        }

    return {
        "total": len(rows),
        "passed": len(ok_rows),
        "failed": len(fail_rows),
        "checked": _stats(chk_ratios),
        "unchecked": _stats(unchk_ratios),
    }


def collect_environment(
    godel_bin: str,
    clang_bin: str,
    physical_cores: Sequence[int],
    timing_jobs: int,
    compile_jobs: int,
    runs: int,
    warmup: int,
    mode: str,
    timing_mode: str,
) -> Dict[str, Any]:
    def _ver(cmd: List[str]) -> str:
        try:
            p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=10)
            out = (p.stdout or p.stderr).strip()
            return out.splitlines()[0] if out else "unknown"
        except Exception as exc:
            return f"unavailable ({exc})"

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": platform.platform(),
        "machine": platform.machine(),
        "logical_cpus": os.cpu_count(),
        "physical_cores_available": len(physical_cores),
        "taskset_pinned": has_taskset(),
        "compile_jobs": compile_jobs,
        "timing_jobs": timing_jobs,
        "runs": runs,
        "warmup": warmup,
        "mode": mode,
        "timing_mode": timing_mode,
        "godel_bin": godel_bin,
        "godel_version": _ver([godel_bin, "version"]),
        "godel_checked_flags": "build --release --no-cache",
        "godel_unchecked_flags": "build --release --no-cache --unchecked",
        "clang_bin": clang_bin,
        "clang_version": _ver([clang_bin, "--version"]),
        "clang_flags": " ".join(clang_peak_flags() + ["-lm"]),
    }


def format_ratio(val: Optional[float]) -> str:
    return f"{val:.3f}x" if val is not None else "n/a"


def format_ms(val: Optional[float]) -> str:
    return f"{val:.2f}" if val is not None else "n/a"


def render_markdown_report(report: Dict[str, Any]) -> str:
    env = report["environment"]
    overall = report["summary"]
    per_domain = report["per_domain"]
    misses = report["misses_worst_first"]
    failures = report["failures"]

    lines: List[str] = [
        "# Suite500 Benchmark Report",
        "",
        f"- **Timestamp (UTC):** `{env['timestamp_utc']}`",
        f"- **Host:** `{env['os']}` (`{env['machine']}`, {env['physical_cores_available']} physical cores, pinned=`{env['taskset_pinned']}`)",
        f"- **Godel:** `{env['godel_version']}` (`{env['godel_checked_flags']}` / `--unchecked`)",
        f"- **Clang:** `{env['clang_version']}` (`{env['clang_flags']}`)",
        f"- **Settings:** runs={env['runs']}, warmup={env['warmup']}, compile_jobs={env['compile_jobs']}, timing_jobs={env['timing_jobs']}, timing={env['timing_mode']}",
        "",
        "## Overall Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Benchmarks Passed / Total | {overall['passed']} / {overall['total']} |",
        f"| Failures | {overall['failed']} |",
        f"| Checked Geomean (`clang / godel_chk`) | {format_ratio(overall['checked']['geomean'])} |",
        f"| Checked Median | {format_ratio(overall['checked']['median'])} |",
        f"| Checked Wins (`>= 1.000x`) | {overall['checked']['wins_ge_1_00']} / {overall['checked']['count']} |",
        f"| Checked Misses (`< 1.000x`) | {overall['checked']['misses_lt_1_00']} |",
        f"| Unchecked Geomean (`clang / godel_unchk`) | {format_ratio(overall['unchecked']['geomean'])} |",
        f"| Unchecked Wins (`>= 1.000x`) | {overall['unchecked']['wins_ge_1_00']} / {overall['unchecked']['count']} |",
        "",
        "## Per-Domain Breakdown",
        "",
        "| Domain | Pass | Fail | Checked Geomean | Checked Wins | Misses (<1.0x) | Unchecked Geomean |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dom_id, ds in per_domain.items():
        chk = ds["checked"]
        unchk = ds["unchecked"]
        lines.append(
            f"| `{dom_id}` | {ds['passed']}/{ds['total']} | {ds['failed']} "
            f"| {format_ratio(chk['geomean'])} | {chk['wins_ge_1_00']}/{chk['count']} "
            f"| {chk['misses_lt_1_00']} | {format_ratio(unchk['geomean'])} |"
        )

    lines.extend(["", f"## Misses (`ratio_chk < 1.000x`, Sorted Worst-First — {len(misses)} total)", ""])
    if not misses:
        lines.append("Zero misses (`ratio_chk >= 1.000x` across all passed benchmarks).")
    else:
        lines.extend([
            "| Rank | ID | Domain | Slug | Clang (ms) | Godel Chk (ms) | `ratio_chk` | Godel Unchk (ms) | `ratio_unchk` |",
            "|---:|---|---|---|---:|---:|---:|---:|---:|",
        ])
        for rank, m in enumerate(misses, start=1):
            lines.append(
                f"| {rank} | `{m['id']}` | `{m['domain']}` | `{m['slug']}` "
                f"| {format_ms(m['clang_ms'])} | {format_ms(m['godel_chk_ms'])} | **{format_ratio(m['ratio_chk'])}** "
                f"| {format_ms(m['godel_unchk_ms'])} | {format_ratio(m['ratio_unchk'])} |"
            )

    if failures:
        lines.extend(["", f"## Failures ({len(failures)} total)", ""])
        for f in failures:
            lines.append(f"- `{f['id']}_{f['slug']}` (`{f['domain']}`): {f['error']}")

    lines.append("")
    return "\n".join(lines)


def print_console_report(report: Dict[str, Any]) -> None:
    overall = report["summary"]
    per_domain = report["per_domain"]
    misses = report["misses_worst_first"]
    failures = report["failures"]

    print("\n" + "=" * 96)
    print("SUITE500 PER-DOMAIN SUMMARY")
    print("=" * 96)
    print(
        f"{'Domain':<32} {'Pass':>7} {'Fail':>5} {'ChkGeo':>8} {'ChkMed':>8} "
        f"{'Wins':>8} {'Miss':>5} {'UnchkGeo':>9}"
    )
    print("-" * 96)
    for dom_id, ds in per_domain.items():
        c = ds["checked"]
        u = ds["unchecked"]
        print(
            f"{dom_id:<32} {ds['passed']:>3}/{ds['total']:<3} {ds['failed']:>5} "
            f"{format_ratio(c['geomean']):>8} {format_ratio(c['median']):>8} "
            f"{c['wins_ge_1_00']:>3}/{c['count']:<4} {c['misses_lt_1_00']:>5} "
            f"{format_ratio(u['geomean']):>9}"
        )
    print("-" * 96)
    c = overall["checked"]
    u = overall["unchecked"]
    print(
        f"{'OVERALL':<32} {overall['passed']:>3}/{overall['total']:<3} {overall['failed']:>5} "
        f"{format_ratio(c['geomean']):>8} {format_ratio(c['median']):>8} "
        f"{c['wins_ge_1_00']:>3}/{c['count']:<4} {c['misses_lt_1_00']:>5} "
        f"{format_ratio(u['geomean']):>9}"
    )
    print("=" * 96)

    if misses:
        print(f"\nMISSES (ratio_chk < 1.000x, sorted worst-first: {len(misses)} total):")
        print(
            f"{'#':>4} {'ID':<6} {'Domain':<30} {'Slug':<30} "
            f"{'Clang':>8} {'GChk':>8} {'RatioChk':>9} {'GUnchk':>8} {'RatioUnchk':>10}"
        )
        print("-" * 122)
        for idx, m in enumerate(misses, start=1):
            print(
                f"{idx:>4} {m['id']:<6} {m['domain']:<30} {m['slug']:<30} "
                f"{format_ms(m['clang_ms']):>8} {format_ms(m['godel_chk_ms']):>8} "
                f"{format_ratio(m['ratio_chk']):>9} {format_ms(m['godel_unchk_ms']):>8} "
                f"{format_ratio(m['ratio_unchk']):>10}"
            )
    else:
        print("\nMISSES (ratio_chk < 1.000x): 0 — 100% parity/wins across all passed benchmarks!")

    if failures:
        print(f"\nFAILURES ({len(failures)} total):", file=sys.stderr)
        for f in failures:
            print(f"  - {f['id']}_{f['slug']} ({f['domain']}): {f['error']}", file=sys.stderr)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Suite500 500-Program Public Benchmark Harness (Godel vs Peak-LTO Clang)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--domain",
        action="append",
        metavar="SPEC",
        help="Domain selector(s): d01..d20, comma list (d01,d04), full name, or 'all' (default: all).",
    )
    ap.add_argument(
        "--filter",
        metavar="SUBSTR",
        help="Case-insensitive substring or regex matching benchmark id, slug, domain, or title.",
    )
    ap.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=None,
        help="Parallel worker count for compilation & core-pinned timing (default: physical core count).",
    )
    ap.add_argument(
        "--timing-jobs",
        type=int,
        default=None,
        help="Override parallel worker count for core-pinned timing (capped at non-HT physical cores).",
    )
    ap.add_argument(
        "--runs",
        type=int,
        default=5,
        help="Number of measured interleaved runs per benchmark (default: 5).",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of warmup passes before timed runs (default: 1).",
    )
    ap.add_argument(
        "--mode",
        choices=("both", "checked", "unchecked"),
        default="both",
        help="Godel build variant(s) to benchmark vs Clang (default: both).",
    )
    ap.add_argument(
        "--timing",
        choices=("wall", "self", "auto"),
        default="wall",
        help="Primary timing metric: external wall-clock ('wall', default), printed ns= ('self'), or 'auto'.",
    )
    ap.add_argument(
        "--validate-manifest",
        action="store_true",
        help="Validate domains.json (500 unique IDs b0001..b0500, IP hygiene, on-disk coverage) and exit.",
    )
    ap.add_argument(
        "--require-files",
        action="store_true",
        help="With --validate-manifest, fail if any selected benchmark is missing its .gl or .c file.",
    )
    ap.add_argument(
        "--sync-manifest",
        action="store_true",
        help="Update domains.json slugs from existing on-disk .gl filenames and exit.",
    )
    ap.add_argument(
        "--check-idiom",
        "--lint-gate",
        "--validate",
        dest="check_idiom",
        action="store_true",
        help="Run strict Idiomatic Godel 2.0 gate (godel fmt --check, godel lint --strict --idiom, 0 print_str/Div/axiom/sorry) and exit.",
    )
    ap.add_argument(
        "--with-idiom-gate",
        action="store_true",
        help="Run the strict Idiomatic Godel 2.0 gate before compiling and benchmarking.",
    )
    ap.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip benchmarks whose .gl or .c source file does not yet exist on disk.",
    )
    ap.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write machine-readable JSON results (including worst-first misses) to PATH.",
    )
    ap.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Write Markdown benchmark scoreboard and worst-first misses table to PATH.",
    )
    ap.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Per-run execution timeout in seconds (default: 30).",
    )
    ap.add_argument(
        "--compile-timeout",
        type=int,
        default=120,
        help="Per-file compilation timeout in seconds (default: 120).",
    )
    ap.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Directory for compiled binaries (default: auto-cleaned temp dir).",
    )
    ap.add_argument(
        "--keep-bins",
        action="store_true",
        help="Preserve compiled binaries in --build-dir (or temp dir) after completion.",
    )
    ap.add_argument(
        "--godel",
        default=default_godel_bin(),
        help="Path to godel compiler binary (default: $GODEL or ./bin/godel).",
    )
    ap.add_argument(
        "--clang",
        default=default_clang_bin(),
        help="Path to clang compiler binary (default: $CLANG or clang on PATH).",
    )
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    manifest = load_manifest()
    physical_cores = discover_physical_cores()
    default_jobs = max(1, len(physical_cores))
    compile_jobs = max(1, args.jobs if args.jobs is not None else default_jobs)
    timing_jobs_req = args.timing_jobs if args.timing_jobs is not None else compile_jobs
    timing_jobs = max(1, min(timing_jobs_req, len(physical_cores)))

    try:
        selected_domains = parse_domain_selector(args.domain, manifest["domains"])
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.sync_manifest:
        return sync_manifest_from_disk(manifest)

    if args.validate_manifest:
        rc = validate_manifest(manifest, selected_domains, require_files=args.require_files)
        if not args.check_idiom:
            return rc
        if rc != 0:
            return rc

    selected = filter_benchmarks(manifest, args.domain, args.filter)
    if not selected:
        print("ERROR: no benchmarks matched the specified --domain / --filter.", file=sys.stderr)
        return 2

    if args.check_idiom:
        return run_idiom_gate(selected, args.godel, compile_jobs, args.skip_missing)

    if args.with_idiom_gate:
        rc = run_idiom_gate(selected, args.godel, compile_jobs, args.skip_missing)
        if rc != 0:
            return rc

    # Resolve source files on disk
    work_items: List[Tuple[Dict[str, Any], Path, Path]] = []
    missing_items: List[str] = []
    for b in selected:
        gl_p, c_p, _ = resolve_benchmark_files(b)
        if gl_p is None or c_p is None:
            missing_items.append(f"{b['domain']}/{b['id']}_{b['slug']}")
        else:
            work_items.append((b, gl_p, c_p))

    if missing_items and not args.skip_missing:
        print(
            f"ERROR: {len(missing_items)} selected benchmark(s) missing .gl or .c files "
            f"(pass --skip-missing to run available pairs). First missing: {missing_items[0]}",
            file=sys.stderr,
        )
        return 1

    if not work_items:
        print("ERROR: zero runnable benchmark pairs found.", file=sys.stderr)
        return 1

    # Prepare build directory
    tmp_ctx = None
    if args.build_dir is not None:
        build_dir = args.build_dir.resolve()
        build_dir.mkdir(parents=True, exist_ok=True)
    else:
        tmp_dir_str = tempfile.mkdtemp(prefix="suite500_bins_")
        build_dir = Path(tmp_dir_str)
        if not args.keep_bins:
            tmp_ctx = build_dir

    use_taskset = has_taskset()
    c_flags = clang_peak_flags()
    want_chk = args.mode in ("both", "checked")
    want_unchk = args.mode in ("both", "unchecked")

    print(
        f"Suite500: running {len(work_items)} benchmark(s) "
        f"(compile_jobs={compile_jobs}, timing_jobs={timing_jobs}/{len(physical_cores)} physical cores, "
        f"taskset={use_taskset}, runs={args.runs}, warmup={args.warmup}, mode={args.mode})"
    )

    try:
        # Phase 1: Parallel Compilation
        compile_tasks: List[Tuple[str, str, List[str], Path]] = []
        for b, gl_p, c_p in work_items:
            bid = b["id"]
            c_bin = build_dir / f"{bid}_c"
            compile_tasks.append((bid, "clang", [args.clang, *c_flags, str(c_p), "-o", str(c_bin), "-lm"], c_bin))
            if want_chk:
                chk_bin = build_dir / f"{bid}_gl_chk"
                compile_tasks.append(
                    (bid, "godel_chk", [args.godel, "build", "--release", "--no-cache", str(gl_p), "-o", str(chk_bin)], chk_bin)
                )
            if want_unchk:
                unchk_bin = build_dir / f"{bid}_gl_unchk"
                compile_tasks.append(
                    (bid, "godel_unchk", [args.godel, "build", "--release", "--no-cache", "--unchecked", str(gl_p), "-o", str(unchk_bin)], unchk_bin)
                )

        t_comp0 = time.perf_counter()
        comp_results: Dict[str, Dict[str, Any]] = {b["id"]: {"bins": {}, "compile_ms": {}, "errors": []} for b, _, _ in work_items}

        def _do_compile(task: Tuple[str, str, List[str], Path]) -> Tuple[str, str, bool, float, str, Path]:
            bid, tag, cmd, out_bin = task
            ok, ms, err = compile_one(cmd, args.compile_timeout)
            return bid, tag, ok, ms, err, out_bin

        with concurrent.futures.ThreadPoolExecutor(max_workers=compile_jobs) as ex:
            for bid, tag, ok, ms, err, out_bin in ex.map(_do_compile, compile_tasks):
                comp_results[bid]["compile_ms"][tag] = round(ms, 2)
                if ok:
                    comp_results[bid]["bins"][tag] = out_bin
                else:
                    comp_results[bid]["errors"].append(f"{tag} compile failed: {err[:300]}")

        comp_wall_s = time.perf_counter() - t_comp0
        compiled_ok = [item for item in work_items if not comp_results[item[0]["id"]]["errors"]]
        print(
            f"Compiled {len(compiled_ok)}/{len(work_items)} benchmark pair(s) cleanly in {comp_wall_s:.2f}s."
        )

        # Phase 2: Core-Pinned Parallel Interleaved Timing Pool
        core_pool: "queue.Queue[int]" = queue.Queue()
        for cid in physical_cores[:timing_jobs]:
            core_pool.put(cid)

        results_by_id: Dict[str, Dict[str, Any]] = {}
        for b, _, _ in work_items:
            bid = b["id"]
            if comp_results[bid]["errors"]:
                results_by_id[bid] = {
                    "id": bid,
                    "domain": b["domain"],
                    "slug": b["slug"],
                    "title": b["title"],
                    "ok": False,
                    "error": "; ".join(comp_results[bid]["errors"]),
                    "compile_ms": comp_results[bid]["compile_ms"],
                }

        def _do_time(item: Tuple[Dict[str, Any], Path, Path]) -> Dict[str, Any]:
            b, _, _ = item
            bid = b["id"]
            cid = core_pool.get()
            try:
                res = time_benchmark_interleaved(
                    b,
                    comp_results[bid]["bins"],
                    cid,
                    use_taskset,
                    args.runs,
                    args.warmup,
                    args.timing,
                    args.timeout,
                )
            finally:
                core_pool.put(cid)
            res.update({
                "id": bid,
                "domain": b["domain"],
                "slug": b["slug"],
                "title": b["title"],
                "compile_ms": comp_results[bid]["compile_ms"],
            })
            return res

        t_run0 = time.perf_counter()
        completed_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=timing_jobs) as ex:
            futures = [ex.submit(_do_time, item) for item in compiled_ok]
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                results_by_id[res["id"]] = res
                completed_count += 1
                if completed_count % 25 == 0 or completed_count == len(compiled_ok):
                    print(
                        f"  timed {completed_count}/{len(compiled_ok)} "
                        f"({time.perf_counter() - t_run0:.1f}s elapsed)...",
                        flush=True,
                    )

        ordered_rows = [results_by_id[b["id"]] for b, _, _ in work_items]
        overall_summary = summarize_rows(ordered_rows)

        per_domain: Dict[str, Dict[str, Any]] = {}
        for d in manifest["domains"]:
            dom_rows = [r for r in ordered_rows if r["domain"] == d["id"]]
            if dom_rows:
                per_domain[d["id"]] = summarize_rows(dom_rows)

        misses = sorted(
            [
                r
                for r in ordered_rows
                if r.get("ok") and r.get("ratio_chk") is not None and r["ratio_chk"] < 1.0
            ],
            key=lambda r: r["ratio_chk"],
        )
        failures = [r for r in ordered_rows if not r.get("ok")]

        report = {
            "schema_version": 1,
            "suite": "suite500",
            "environment": collect_environment(
                args.godel,
                args.clang,
                physical_cores,
                timing_jobs,
                compile_jobs,
                args.runs,
                args.warmup,
                args.mode,
                args.timing,
            ),
            "compile_wall_s": round(comp_wall_s, 3),
            "timing_wall_s": round(time.perf_counter() - t_run0, 3),
            "skipped_missing": len(missing_items),
            "summary": overall_summary,
            "per_domain": per_domain,
            "misses_worst_first": [
                {
                    "id": m["id"],
                    "domain": m["domain"],
                    "slug": m["slug"],
                    "clang_ms": m["clang_ms"],
                    "godel_chk_ms": m["godel_chk_ms"],
                    "ratio_chk": m["ratio_chk"],
                    "godel_unchk_ms": m["godel_unchk_ms"],
                    "ratio_unchk": m["ratio_unchk"],
                    "checksum": m["checksum"],
                }
                for m in misses
            ],
            "failures": [
                {
                    "id": f["id"],
                    "domain": f["domain"],
                    "slug": f["slug"],
                    "error": f["error"],
                }
                for f in failures
            ],
            "benchmarks": ordered_rows,
        }

        print_console_report(report)

        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"\nWrote JSON report: {args.json_out}")

        if args.markdown_out is not None:
            args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
            args.markdown_out.write_text(render_markdown_report(report), encoding="utf-8")
            print(f"Wrote Markdown report: {args.markdown_out}")

        return 0 if not failures else 1
    finally:
        if tmp_ctx is not None:
            shutil.rmtree(tmp_ctx, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
