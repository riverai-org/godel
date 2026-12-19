#!/usr/bin/env python3
"""Generate or verify the deterministic gzip+base64 embedded sysroot constants in
`godelc/cli/embedded_sysroot.gl` from `std/**/*.gl` + `godelc/codegen/rt.gl`.

Idempotent: under `--write`, leaves `godelc/cli/embedded_sysroot.gl` untouched
(preserving mtime) when the SHA-256 digest and encoded constants already match.

Usage:
  python3 scripts/gen_embedded_sysroot.py --check  # exit 0 if up to date, 1 if stale
  python3 scripts/gen_embedded_sysroot.py --write  # update in place if stale
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import os
import pathlib
import re
import struct
import sys

MAGIC = b"GSYS01"
TARGET_REL = pathlib.Path("godelc/cli/embedded_sysroot.gl")


def collect_sysroot_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    std_files = sorted(
        p.relative_to(repo_root)
        for p in (repo_root / "std").rglob("*.gl")
        if p.is_file()
    )
    rt_rel = pathlib.Path("godelc/codegen/rt.gl")
    if not (repo_root / rt_rel).is_file():
        raise SystemExit(f"error: missing {repo_root / rt_rel}")
    return std_files + [rt_rel]


def build_archive(repo_root: pathlib.Path) -> bytes:
    files = collect_sysroot_files(repo_root)
    out = bytearray()
    out += MAGIC
    out += struct.pack("<I", len(files))
    for rel in files:
        rel_bytes = rel.as_posix().encode("utf-8")
        data = (repo_root / rel).read_bytes()
        out += struct.pack("<I", len(rel_bytes))
        out += rel_bytes
        out += struct.pack("<I", len(data))
        out += data
    return bytes(out)


def replace_const_line(src: str, name: str, replacement: str) -> str:
    pattern = re.compile(rf"^const {re.escape(name)}:[^\n]*$", re.MULTILINE)
    new_src, n = pattern.subn(lambda _: replacement, src, count=1)
    if n != 1:
        raise SystemExit(f"error: expected 1 `const {name}: ...` line in {TARGET_REL}, found {n}")
    return new_src


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify embedded_sysroot.gl is up to date")
    mode.add_argument("--write", action="store_true", help="Update embedded_sysroot.gl in place if stale")
    ap.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[1],
        help="Repository root directory",
    )
    args = ap.parse_args()
    repo_root = args.root.resolve()
    target = repo_root / TARGET_REL
    if not target.is_file():
        raise SystemExit(f"error: missing {target}")

    raw = build_archive(repo_root)
    sha = hashlib.sha256(raw).hexdigest()
    gz = gzip.compress(raw, compresslevel=9, mtime=0)
    b64 = base64.b64encode(gz).decode("ascii")

    existing = target.read_text(encoding="utf-8")
    updated = existing
    updated = replace_const_line(updated, "SYSROOT_SHA256", f'const SYSROOT_SHA256: str = "{sha}"')
    updated = replace_const_line(updated, "SYSROOT_RAW_LEN", f"const SYSROOT_RAW_LEN: usize = {len(raw)}")
    updated = replace_const_line(updated, "SYSROOT_GZIP_B64", f'const SYSROOT_GZIP_B64: str = "{b64}"')

    if updated == existing:
        return 0

    if args.check:
        print(
            f"error: {TARGET_REL} is out of date (expected sha256={sha}); "
            "run `python3 scripts/gen_embedded_sysroot.py --write`",
            file=sys.stderr,
        )
        return 1

    tmp = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    tmp.write_text(updated, encoding="utf-8")
    os.replace(tmp, target)
    print(
        f"Updated {TARGET_REL} (sha256={sha[:12]}..., raw={len(raw):,} B, gz={len(gz):,} B)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
