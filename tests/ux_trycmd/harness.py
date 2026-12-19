"""Zero-dependency shared harness for Godel's Cargo `trycmd` + `rustc` `tests/ui` UX suite.

All modules in `tests/ux_trycmd/` import from here and remain 100% Python stdlib only.
"""
from __future__ import annotations

import concurrent.futures
import dataclasses
import difflib
import os
import pty
import re
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
TIMING_RE = re.compile(r"\(\d+ ms\)")
ELAPSED_RE = re.compile(r"in \d+\.\d+s")

DX_ORDER = ("DX_1", "DX_2", "DX_3", "DX_4", "DX_5", "DX_6")
DX_DESCRIPTIONS = {
    "DX_1": "Clean-room standalone $PATH, preformatted init, & subdir workspace discovery",
    "DX_2": "Real PTY & Unix stream discipline (zero ELF on TTY, Cargo green, NO_COLOR, JSON)",
    "DX_3": "lexopt flag grammar, exit-code matrix, & conflicting flag rejection",
    "DX_4": "Prover negative soundness (64-bit overflow/underflow, high cex) & UI diagnostics",
    "DX_5": "Stdlib ergonomics (std.seq pipelines & prelude printing)",
    "DX_6": "Living Markdown documentation gate (README.md)",
}


@dataclasses.dataclass
class CaseResult:
    suite: str
    name: str
    dx: str
    gate: bool
    ok: bool
    duration_ms: float
    detail: str = ""
    skipped: bool = False
    blessed: bool = False


@dataclasses.dataclass
class SuiteConfig:
    repo_root: Path
    godel_bin: Path
    mode: str  # "gate" or "full-dx"
    bless: bool = False
    jobs: int = 8
    filter_expr: Optional[str] = None
    verbose: bool = False


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def has_ansi(text: str) -> bool:
    return "\x1b[" in text


def has_ansi_bytes(data: bytes) -> bool:
    return b"\x1b[" in data


def clean_env(overrides: Optional[Dict[str, str]] = None, *, drop_no_color: bool = True) -> Dict[str, str]:
    env = os.environ.copy()
    if drop_no_color:
        env.pop("NO_COLOR", None)
    if overrides:
        for k, v in overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return env


def run_pipe(
    cmd: Sequence[str],
    *,
    cwd: Optional[os.PathLike[str] | str] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
) -> Tuple[int, bytes, bytes, float]:
    t0 = time.monotonic()
    proc = subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
    )
    dt_ms = (time.monotonic() - t0) * 1000.0
    return proc.returncode, proc.stdout, proc.stderr, dt_ms


def run_pty(
    cmd: Sequence[str],
    *,
    cwd: Optional[os.PathLike[str] | str] = None,
    env: Optional[Dict[str, str]] = None,
    timeout: float = 30.0,
) -> Tuple[int, bytes, float]:
    """Execute `cmd` attached to a real pseudo-terminal (`pty.openpty()`)."""
    t0 = time.monotonic()
    master, slave = pty.openpty()
    try:
        proc = subprocess.Popen(
            list(cmd),
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
        )
        os.close(slave)
        slave = -1
        chunks: List[bytes] = []
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                proc.kill()
                raise TimeoutError(f"PTY command timed out after {timeout}s: {cmd}")
            rlist, _, _ = select.select([master], [], [], min(rem, 0.25))
            if rlist:
                try:
                    data = os.read(master, 65536)
                except OSError:
                    break
                if not data:
                    break
                chunks.append(data)
            elif proc.poll() is not None:
                # Drain any remaining buffered bytes after process exit
                while True:
                    r2, _, _ = select.select([master], [], [], 0.02)
                    if not r2:
                        break
                    try:
                        data = os.read(master, 65536)
                    except OSError:
                        break
                    if not data:
                        break
                    chunks.append(data)
                break
        rc = proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        dt_ms = (time.monotonic() - t0) * 1000.0
        return rc, b"".join(chunks), dt_ms
    finally:
        if slave >= 0:
            os.close(slave)
        os.close(master)


def normalize_snapshot(text: str, repo_root: Path) -> str:
    """Normalize repo paths, CRLF, and timing jitter for deterministic UI snapshots."""
    out = text.replace("\r\n", "\n")
    root_str = str(repo_root.resolve())
    if root_str in out:
        out = out.replace(root_str + "/", "")
        out = out.replace(root_str, "$ROOT")
    out = TIMING_RE.sub("(<MS> ms)", out)
    out = ELAPSED_RE.sub("in <TIME>s", out)
    # Trim trailing spaces per line while preserving final newline discipline
    lines = [ln.rstrip() for ln in out.splitlines()]
    return ("\n".join(lines) + "\n") if lines else ""


def unified_diff(expected: str, actual: str, label: str) -> str:
    diff = difflib.unified_diff(
        expected.splitlines(keepends=True),
        actual.splitlines(keepends=True),
        fromfile=f"expected/{label}",
        tofile=f"actual/{label}",
    )
    return "".join(diff)


def parse_directives(path: Path) -> Dict[str, List[str]]:
    """Parse `//@ key: value` compiletest-style header directives from a `.gl` file."""
    directives: Dict[str, List[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("//@"):
            rest = s[3:].strip()
            if ":" in rest:
                k, v = rest.split(":", 1)
                directives.setdefault(k.strip().lower(), []).append(v.strip())
            elif rest:
                directives.setdefault(rest.lower(), []).append("true")
        elif s.startswith("//") or s.startswith("module ") or s.startswith("import "):
            continue
        else:
            break
    return directives


def make_cleanroom_env(godel_bin: Path, tmp_root: Path) -> Tuple[Path, Path, Path, Dict[str, str]]:
    """Create a fresh isolated installed layout (bin/, std/, godelc/codegen/rt.gl, home/, work/)."""
    repo_root = Path(__file__).resolve().parents[2]
    bindir = tmp_root / "bin"
    homedir = tmp_root / "home"
    workdir = tmp_root / "work"
    bindir.mkdir(parents=True, exist_ok=True)
    homedir.mkdir(parents=True, exist_ok=True)
    workdir.mkdir(parents=True, exist_ok=True)
    copied_bin = bindir / "godel"
    try:
        os.link(godel_bin, copied_bin)
    except OSError:
        subprocess.run(["cp", "-f", str(godel_bin), str(copied_bin)], check=True)
        os.chmod(copied_bin, 0o755)
    # Mirror the standalone `godel install` sysroot layout alongside `<tmp_root>/bin/godel`
    std_dst = tmp_root / "std"
    if not std_dst.exists():
        os.symlink(repo_root / "std", std_dst)
    rt_dst = tmp_root / "godelc" / "codegen" / "rt.gl"
    if not rt_dst.exists():
        rt_dst.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(repo_root / "godelc" / "codegen" / "rt.gl", rt_dst)
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(homedir),
        "TMPDIR": str(tmp_root),
        "TERM": "xterm-256color",
        "LANG": "C.UTF-8",
    }
    return copied_bin, homedir, workdir, env


def run_case(
    suite: str,
    name: str,
    dx: str,
    gate: bool,
    fn: Callable[[], Optional[str]],
    cfg: SuiteConfig,
) -> CaseResult:
    """Execute one test function with timing and structured failure capture."""
    if cfg.filter_expr and cfg.filter_expr not in f"{suite}::{name}" and cfg.filter_expr not in dx:
        return CaseResult(suite=suite, name=name, dx=dx, gate=gate, ok=True, duration_ms=0.0, skipped=True)
    if cfg.mode == "gate" and not gate:
        return CaseResult(
            suite=suite,
            name=name,
            dx=dx,
            gate=gate,
            ok=True,
            duration_ms=0.0,
            detail=f"deferred to --full-dx ({dx})",
            skipped=True,
        )
    t0 = time.monotonic()
    try:
        note = fn() or ""
        dt_ms = (time.monotonic() - t0) * 1000.0
        blessed = note.startswith("[blessed]")
        return CaseResult(
            suite=suite,
            name=name,
            dx=dx,
            gate=gate,
            ok=True,
            duration_ms=dt_ms,
            detail=note,
            blessed=blessed,
        )
    except Exception as exc:  # noqa: BLE001
        dt_ms = (time.monotonic() - t0) * 1000.0
        return CaseResult(
            suite=suite,
            name=name,
            dx=dx,
            gate=gate,
            ok=False,
            duration_ms=dt_ms,
            detail=str(exc),
        )


def run_tasks_parallel(
    tasks: Sequence[Callable[[], CaseResult]],
    jobs: int,
) -> List[CaseResult]:
    if jobs <= 1 or len(tasks) <= 1:
        return [t() for t in tasks]
    results: List[Optional[CaseResult]] = [None] * len(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(tasks))) as pool:
        fut_to_idx = {pool.submit(t): idx for idx, t in enumerate(tasks)}
        for fut in concurrent.futures.as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            results[idx] = fut.result()
    return [r for r in results if r is not None]
