#!/usr/bin/env python3
"""`godel emit-lin` for `@[gpu_kernel]`s: golden LinIR dumps and CLI behaviour.

    python3 tests/emit_lin_gpu/run_tests.py [--godel ./bin/godel] [--bless]

Checks, from the repository root:
  1. Goldens: `godel emit-lin K.gl` for each `K.gl` with a `K.lin` beside it, compared after
     `normalize`, which keeps the kernel's own text and positions exactly and replaces positions
     inside std modules with the module's name (so an unrelated edit to `std/` does not move
     the golden). `--bless` rewrites the goldens.
  2. Raw dump invariants: one `-- gpu_kernel NAME` header line per kernel and a `fn NAME` for
     each; every `@F:L:C` names a declared file; every position in the kernel's own file is a
     real line and column of the source; every `requires` clause survives as `trap "__req__"`.
  3. CLI: `-o FILE` writes the bytes stdout gets; `--gpu` dumps the kernels of a module that
     has a `main` (plain `emit-lin` still lowers its `main`); a module with neither keeps
     emit-lin's `main` error and `--gpu` on it reports `gpu-no-kernel`; a kernel the LinIR path
     does not lower, an `inline` one included, fails the dump (`gpu-kernel-not-lowered`)
     instead of vanishing from it; a
     `std.gpu` operation the path does not lower is named as such (#115); `--gpu` is not a
     `godel check` flag.
  4. Back ends: `backends.gl` (built here) runs `lin_ptx` (sm_90a, sm_80) and `lin_amdgpu` on a
     module. `Cluster.sync` becomes PTX's release/acquire cluster barrier, `@[cluster_ctas(C)]`
     the `.explicitcluster` / `.reqnctapercluster` directives, an error on sm_80, on AMDGPU and
     under a thread-varying branch; a kernel the path skips fails both back ends, naming it
     (#118).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REL = HERE.relative_to(ROOT)

FILE_RE = re.compile(r'^file (\d+) "([^"]*)"$')
POS_RE = re.compile(r"@(\d+):(\d+):(\d+)")
FN_COMMENT_RE = re.compile(r"^(-- .*)@(\d+)$")


def emit(godel: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [godel, "emit-lin", "--color=never", *args],
        cwd=ROOT,
        capture_output=True,
        timeout=300,
    )


def file_table(text: str) -> dict[int, str]:
    out = {}
    for line in text.splitlines():
        m = FILE_RE.match(line)
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


def normalize(text: str) -> str:
    """Drop the file table and name each position's file: `@<kernel.gl>:L:C` for the kernel's
    own file, `@<std/x.gl>` (no line) for a library module."""
    files = file_table(text)

    def pos(m: re.Match) -> str:
        path = files[int(m.group(1))]
        if path.startswith("std/") or path.startswith("<"):
            return f"@<{path}>"
        return f"@<{Path(path).name}>:{m.group(2)}:{m.group(3)}"

    def name(path: str) -> str:
        return path if path.startswith("std/") or path.startswith("<") else Path(path).name

    out = []
    for ln in text.splitlines():
        if FILE_RE.match(ln):
            continue
        m = FN_COMMENT_RE.match(ln)
        if m:  # `-- NAME@F`, the comment before each function
            ln = f"{m.group(1)}@<{name(files[int(m.group(2))])}>"
        out.append(POS_RE.sub(pos, ln))
    return "\n".join(out).strip("\n") + "\n"


def check_invariants(name: str, src: Path, text: str) -> list[str]:
    errs = []
    files = file_table(text)
    kernels = [ln[len("-- gpu_kernel ") :] for ln in text.splitlines() if ln.startswith("-- gpu_kernel ")]
    want = re.findall(r"@\[gpu_kernel[^\]]*\]\s*(?:@\[[^\]]*\]\s*)*(?:inline\s+)?fn\s+(\w+)", src.read_text())
    if kernels != want:
        errs.append(f"{name}: header lists {kernels}, source declares {want}")
    for k in kernels:
        if not re.search(rf"^fn {re.escape(k)}\(", text, re.M):
            errs.append(f"{name}: no `fn {k}` in the dump")
    own = [i for i, p in files.items() if p == str(REL / src.name)]
    if len(own) != 1:
        errs.append(f"{name}: the file table names {src.name} {len(own)} times")
    lines = src.read_text().splitlines()
    for m in POS_RE.finditer(text):
        f, ln, col = (int(g) for g in m.groups())
        if f not in files:
            errs.append(f"{name}: position {m.group(0)} names undeclared file {f}")
        elif own and f == own[0] and not (1 <= ln <= len(lines) and 1 <= col <= len(lines[ln - 1]) + 1):
            errs.append(f"{name}: position {m.group(0)} is outside {src.name}")
    n_req = sum(len(re.findall(r"\band\b", c)) + 1 for c in re.findall(r"^\s*requires (.*)$", src.read_text(), re.M))
    n_trap = text.count('trap "__req__"')
    if n_trap < n_req:
        errs.append(f"{name}: {n_req} requires conjuncts but {n_trap} __req__ traps")
    return errs


def unnamed_mapped_ops(message: str) -> list[str]:
    """The std.gpu operations `simt_gpu_effect_op` maps that the not-lowered message (#115) does
    not name, so the hand-written list cannot drift from the mapping (`Simt` is covered by "the
    Simt coordinates"; a `DevMem` op is named bare, the others `Effect.op`)."""
    src = (ROOT / "godelc/elab/check/call.gl").read_text()
    body = src[src.index("fn simt_gpu_effect_op("):]
    body = body[: body.index("\n}\n")]
    missing = []
    for eff, chunk in re.findall(r'xc_s_is\(ename, "(\w+)"\) \{(.*?)\n  \}', body, re.S):
        for op in re.findall(r'xc_s_is\(opname, "(\w+)"\)', chunk):
            want = "Simt coordinates" if eff == "Simt" else op if eff == "DevMem" else f"{eff}.{op}"
            if want not in message:
                missing.append(f"{eff}.{op}")
    return missing


def backend_sections(out: str) -> dict[str, tuple[list[str], str]]:
    """`backends`' output -> {target: (errors, module text)}."""
    secs: dict[str, tuple[list[str], str]] = {}
    for part in out.split("=== ")[1:]:
        head, _, rest = part.partition("\n")
        tag, _, n = head.rpartition(" errors=")
        lines = rest.split("\n")
        secs[tag] = (lines[: int(n)], "\n".join(lines[int(n) :]))
    return secs


BARRIER = "barrier.cluster.arrive.release.aligned;\n  barrier.cluster.wait.acquire.aligned;\n"


def _clean(secs, tag):
    errs, text = secs.get(tag, (["missing section"], ""))
    return None if not errs else f"{tag}: unexpected errors {errs}"


def _fails(secs, tag, *needles):
    errs, text = secs.get(tag, ([], ""))
    if not errs or text.strip():
        return f"{tag}: expected an error and no output, got errors {errs}"
    joined = "\n".join(errs)
    missing = [n for n in needles if n not in joined]
    return f"{tag}: errors {errs} lack {missing}" if missing else None


def check_cluster_sync(secs):
    return (_clean(secs, "ptx sm_90a")
            or (None if BARRIER in secs["ptx sm_90a"][1] and ".explicitcluster" not in secs["ptx sm_90a"][1] else "sm_90a: no cluster barrier, or a cluster directive without @[cluster_ctas]")
            or _fails(secs, "ptx sm_80", "gpu-cluster-target", "`p3`")
            or _fails(secs, "amdgpu gfx942", "`Cluster.sync`"))


def check_cluster_ctas(secs):
    return (_clean(secs, "ptx sm_90a")
            or (None if ".explicitcluster\n.reqnctapercluster 8, 1, 1\n{" in secs["ptx sm_90a"][1] and BARRIER in secs["ptx sm_90a"][1] else "sm_90a: no .explicitcluster / .reqnctapercluster 8, 1, 1 before the body")
            or _fails(secs, "ptx sm_80", "gpu-cluster-ctas", "`exchange`"))


def check_cluster_divergent(secs):
    return (_fails(secs, "ptx sm_90a", "simt-divergence", "simt_cluster_sync")
            or _fails(secs, "amdgpu gfx942", "simt-divergence", "simt_cluster_sync"))


def check_not_lowered(secs):
    return (_fails(secs, "ptx sm_90a", "gpu-kernel-not-lowered", "`tma_wait`")
            or _fails(secs, "amdgpu gfx942", "gpu-kernel-not-lowered", "`tma_wait`"))


def check_inline(secs):
    return (_fails(secs, "ptx sm_90a", "gpu-kernel-not-lowered", "`fillk`")
            or _fails(secs, "amdgpu gfx942", "gpu-kernel-not-lowered", "`fillk`"))


def check_plain(secs):
    return (_clean(secs, "ptx sm_90a") or _clean(secs, "ptx sm_80") or _clean(secs, "amdgpu gfx942")
            or (None if ".visible .entry saxpy(" in secs["ptx sm_90a"][1] and "barrier.cluster" not in secs["ptx sm_90a"][1] else "sm_90a: no saxpy entry, or a stray cluster barrier"))


BACKEND_CASES = [
    ("cluster_sync.gl", check_cluster_sync),
    ("cluster_ctas.gl", check_cluster_ctas),
    ("cluster_divergent.gl", check_cluster_divergent),
    ("not_lowered.gl", check_not_lowered),
    ("inline_kernel.gl", check_inline),
    ("saxpy.gl", check_plain),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--godel", default=os.environ.get("GODEL", str(ROOT / "bin" / "godel")))
    ap.add_argument("--bless", action="store_true", help="rewrite the .lin goldens")
    a = ap.parse_args()
    godel = str(Path(a.godel).resolve())
    errs: list[str] = []
    passed = 0

    for gold in sorted(HERE.glob("*.lin")):
        src = gold.with_suffix(".gl")
        p = emit(godel, str(REL / src.name))
        if p.returncode != 0:
            errs.append(f"{src.name}: emit-lin exited {p.returncode}: {p.stderr.decode()[:400]}")
            continue
        raw = p.stdout.decode()
        errs += check_invariants(src.name, src, raw)
        got = normalize(raw)
        if a.bless:
            gold.write_text(got)
        elif got != gold.read_text():
            errs.append(f"{src.name}: dump differs from {gold.name} (rerun with --bless after checking the diff)")
            continue
        passed += 1

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "k.lin"
        p1 = emit(godel, str(REL / "saxpy.gl"))
        p2 = emit(godel, str(REL / "saxpy.gl"), "-o", str(out))
        if p2.returncode != 0 or not out.exists() or out.read_bytes() != p1.stdout:
            errs.append("-o FILE: the file differs from stdout")
        else:
            passed += 1

    p = emit(godel, str(REL / "with_main.gl"))
    if p.returncode != 0 or b"gpu_kernel" in p.stdout or b"fn main" not in p.stdout:
        errs.append("with_main.gl: plain emit-lin must lower main, not the kernel")
    else:
        passed += 1
    p = emit(godel, "--gpu", str(REL / "with_main.gl"))
    if p.returncode != 0 or b"-- gpu_kernel scale\n" not in p.stdout or b"fn scale(" not in p.stdout:
        errs.append(f"with_main.gl: --gpu must dump the kernel ({p.returncode}: {p.stderr.decode()[:200]})")
    else:
        passed += 1
    p = emit(godel, str(REL / "no_kernel.gl"))
    if p.returncode == 0 or b"has no `def main" not in p.stderr:
        errs.append("no_kernel.gl: emit-lin must keep its main error")
    else:
        passed += 1
    p = emit(godel, "--gpu", str(REL / "no_kernel.gl"))
    if p.returncode == 0 or b"gpu-no-kernel" not in p.stderr:
        errs.append(f"no_kernel.gl: --gpu must report gpu-no-kernel ({p.stderr.decode()[:200]})")
    else:
        passed += 1
    p = emit(godel, str(REL / "not_lowered.gl"))
    if p.returncode == 0 or p.stdout or b"gpu-kernel-not-lowered" not in p.stderr or b"`tma_wait`" not in p.stderr:
        errs.append(f"not_lowered.gl: a kernel the path skips must fail emit-lin, naming it ({p.returncode}: {p.stderr.decode()[:200]})")
    else:
        passed += 1
    p = emit(godel, str(REL / "inline_kernel.gl"))
    if p.returncode == 0 or p.stdout or b"gpu-kernel-not-lowered" not in p.stderr or b"`fillk`" not in p.stderr:
        errs.append(f"inline_kernel.gl: an inline kernel the path unfolds must fail emit-lin, naming it ({p.returncode}: {p.stderr.decode()[:200]})")
    else:
        passed += 1
    p = emit(godel, str(REL / "unsupported_op.gl"))
    if p.returncode == 0 or b"does not lower `DevMem.rcp_f32`" not in p.stderr or b"no handler" in p.stderr:
        errs.append(f"unsupported_op.gl: an unmapped std.gpu op must be named as unsupported ({p.returncode}: {p.stderr.decode()[:300]})")
    else:
        passed += 1
    missing = unnamed_mapped_ops(p.stderr.decode())
    if missing:
        errs.append(f"unsupported_op.gl: the message does not name these mapped operations: {missing}")
    else:
        passed += 1
    p = subprocess.run([godel, "check", "--color=never", "--gpu", str(REL / "saxpy.gl")], cwd=ROOT, capture_output=True, timeout=300)
    if p.returncode != 2 or b"--gpu" not in p.stderr:
        errs.append("godel check --gpu must be an unknown option")
    else:
        passed += 1

    with tempfile.TemporaryDirectory() as tmp:
        drv = Path(tmp) / "backends"
        b = subprocess.run([godel, "build", "--no-cache", str(REL / "backends.gl"), "-o", str(drv)], cwd=ROOT, capture_output=True, timeout=1800)
        if b.returncode != 0 or not drv.exists():
            errs.append(f"backends.gl: build failed ({b.returncode}): {b.stderr.decode()[-600:]}")
        else:
            for name, check in BACKEND_CASES:
                r = subprocess.run([str(drv), str(ROOT), str(REL / name)], cwd=ROOT, capture_output=True, timeout=300)
                sections = backend_sections(r.stdout.decode())
                problem = check(sections) if r.returncode == 0 else f"exited {r.returncode}: {r.stderr.decode()[:300]}"
                if problem:
                    errs.append(f"backends {name}: {problem}")
                else:
                    passed += 1

    for e in errs:
        print(f"FAIL: {e}")
    print(f"emit_lin_gpu: {passed} passed, {len(errs)} failed")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
