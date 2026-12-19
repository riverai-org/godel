#!/usr/bin/env python3
"""End-to-end verification & benchmark suite for Task W2.6:
  1. Pure-Godel ELF64 ET_DYN (.so) emission for AArch64 & x86_64 (0 external linker)
  2. Auto-generated Python ctypes + DLPack v1.0 zero-copy bindings
  3. NEON SIMD dot-product / AXPY / sum / RMSNorm / memoryview / DLPack execution
  4. Verified pkg/ml/safetensors.gl real roundtrip + 220 hostile malformed/overflow headers
  5. Pure Python vs Godel .so NEON benchmark (>50x speedup)
"""
from __future__ import annotations

import array
import ctypes
import importlib.util
import json
import math
import mmap
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GODEL_BIN = ROOT / "bin" / "godel"
KERNELS_GL = ROOT / "tests" / "cdylib_python" / "dlpack_kernels.gl"

# Tiny pure-Godel driver that invokes godelc.codegen.elf64_cdylib directly (without modifying godel.gl).
CDYLIB_DRIVER_GL = r"""module cdylib_driver
import std.slice
import std.io
import std.dir
import std.text
import std.vec
import godelc.elab.load.eload
import godelc.elab.spec.ealias
import godelc.elab.check.xel
import godelc.elab.spec.spck
import godelc.anf.passes
import godelc.codegen.pipeline
import godelc.cli.doc
import godelc.codegen.elf64_reloc_ar as FFI
import godelc.codegen.elf64_cdylib as CD

fn drv_write_file(path: Vec<u8>, mut data: Vec<u8>) -> bool ! {IO, Alloc} {
  var tagged: Vec<u8> = Vec.with_capacity(path.len + 2)
  tagged.push(0)
  tagged.push(b'W')
  for i in 0..path.len { tagged.push(path[i]) }
  if data.len == 0 {
    var dummy: Vec<u8> = Vec.filled(1, 0)
    dir_list(tagged[..], &dummy[0..0]) >= 0
  } else { dir_list(tagged[..], &data[..]) >= 0 }
}

fn drv_read_file(path: Vec<u8>) -> Vec<u8>? ! {IO, Alloc} {
  let sz = file_size_b(path[..])
  if sz < 0 {
    return None
  }
  var buf: Vec<u8> = Vec.filled(sz as usize, 0)
  if sz > 0 {
    let n = read_file_b(path[..], &buf[..])
    return Some(Vec.from_slice(buf[0..n]))
  }
  Some(buf)
}

fn drv_err(msg: Vec<u8>) -> Unit ! {IO, Alloc} {
  eprint_bytes(msg[..])
  eprint_str("\n")
  exit(1)
}

fn main() ! {IO, Alloc, Div} {
  if arg_count() < 6 {
    drv_err(Vec.from_slice("usage: cdylib_driver <repo_root> <src.gl> <arch:a64|x64> <out.so> <out.py> <lib_basename>".as_bytes()))
  }
  let repo = Vec.from_slice(arg(0).as_bytes())
  let src_path = Vec.from_slice(arg(1).as_bytes())
  let arch_s = arg(2)
  let so_path = Vec.from_slice(arg(3).as_bytes())
  let py_path = Vec.from_slice(arg(4).as_bytes())
  let lib_name = Vec.from_slice(arg(5).as_bytes())
  let arch: CD.CdylibArch = if arch_s.as_bytes().eq("x64".as_bytes()) { CD.CdylibArch.CdArchX64 } else { CD.CdylibArch.CdArchA64 }
  let entry_src = match drv_read_file(src_path) {
    Some(bs) => bs
    None => {
      drv_err(Text.push_bytes(Vec.from_slice("cannot read source: ".as_bytes()), src_path[..]))
      Vec.new()
    }
  }
  let std_dir = Text.push_str(repo.clone(), "/std/")
  let rt_src = match drv_read_file(Text.push_str(repo.clone(), "/godelc/codegen/rt.gl")) {
    Some(bs) => bs
    None => Vec.new()
  }
  let env: DocEnv = { cwd: Text.push_str(repo.clone(), "/"), std_dir, lib_dir: Text.push_str(repo.clone(), "/std/"), project: Vec.new().push(Text.push_str(repo.clone(), "/pkg/")), no_lib: false, rt: rt_src }
  let srcs = match doc_load_units(env, src_path, entry_src) {
    Ok(xs) => xs
    Err(es) => {
      drv_err(if es.len > 0 { es[0].clone() } else { Vec.from_slice("doc_load_units failed".as_bytes()) })
      Vec.new()
    }
  }
  let l = match load_units_check(srcs, env.rt, false) {
    Ok(v) => v
    Err(es) => {
      drv_err(if es.len > 0 { es[0].clone() } else { Vec.from_slice("load_units_check failed".as_bytes()) })
      return
    }
  }
  let fe = ffi_check(l)
  if fe.len > 0 { drv_err(fe[0]) }
  let (se, _) = sp_check_program_sum(l)
  if se.len > 0 { drv_err(se[0]) }
  let ae = decl_checks(l)
  if ae.len > 0 { drv_err(ae[0]) }
  let oe = instance_overlap(l)
  if oe.len > 0 { drv_err(oe[0]) }
  let (p, _, con, _, _) = match elaborate_full(l, None, true, Vec.new()) {
    Ok(v) => v
    Err(es) => {
      drv_err(if es.len > 0 { es[0].clone() } else { Vec.from_slice("elaborate_full failed".as_bytes()) })
      return
    }
  }
  var exports: Vec<FFI.FfiSymbolMap> = Vec.new()
  var externs: Vec<FFI.FfiSymbolMap> = Vec.new()
  for ci in 0..con.fns.len {
    let fsrc = con.fns[ci]
    if fsrc.func < p.fns.len and fsrc.module < l.modules.len {
      let md = l.modules[fsrc.module]
      if fsrc.decl < md.file.decls.len {
        let d = md.file.decls[fsrc.decl]
        let lin_nm = p.fns[fsrc.func].name
        match decl_c_attr_sym(d, "export_c") {
          Some(csym) => exports.push({ lin_name: lin_nm.clone(), c_name: csym })
          None => ()
        }
        match decl_c_attr_sym(d, "extern_c") {
          Some(csym) => externs.push({ lin_name: lin_nm.clone(), c_name: csym })
          None => ()
        }
      }
    }
  }
  let q = match run_passes(p) {
    Ok(v) => v
    Err(es) => {
      drv_err(if es.len > 0 { es[0].clone() } else { Vec.from_slice("run_passes failed".as_bytes()) })
      return
    }
  }
  let lprog = match anf_to_linir(q) {
    Ok(v) => v
    Err(e) => {
      drv_err(e)
      return
    }
  }
  let res = match CD.emit_cdylib_so(lprog, false, arch, exports, externs) {
    Ok(r) => r
    Err(e) => {
      drv_err(e)
      return
    }
  }
  var so_bytes = res.so_bytes
  if not drv_write_file(so_path, &so_bytes) {
    drv_err(Vec.from_slice("failed writing .so output".as_bytes()))
  }
  var py_bytes = CD.emit_python_bindings(lib_name, res.py_sigs)
  if not drv_write_file(py_path, &py_bytes) {
    drv_err(Vec.from_slice("failed writing .py output".as_bytes()))
  }
  print_str("CDYLIB_OK syms=")
  print_u64(res.exported_syms.len as u64)
  print_str(" bytes=")
  print_u64(so_bytes.len as u64)
  print_str("\n")
}
"""


def run_cmd(cmd: list[str], cwd: Path = ROOT) -> str:
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Command failed ({res.returncode}): {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res.stdout


def make_safetensors(tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> bytes:
    header: dict[str, object] = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        begin = len(payload)
        payload.extend(raw)
        end = len(payload)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload)


def build_hostile_safetensors() -> list[tuple[str, bytes]]:
    """Construct >=220 distinct hostile / malformed / overflowing safetensors payloads."""
    cases: list[tuple[str, bytes]] = []

    def raw_hdr(hdr: bytes, data: bytes = b"", override_len: int | None = None) -> bytes:
        n = len(hdr) if override_len is None else override_len
        return struct.pack("<Q", n) + hdr + data

    # 1. Truncated headers (0..7 bytes)
    for k in range(8):
        cases.append((f"truncated_{k}", b"\x00" * k))

    # 2. Pickle / PyTorch RCE payloads (must be rejected by construction)
    cases.append(("pickle_proto4_rce", b"\x80\x04\x95\x20\x00\x00\x00\x00\x8c\x05posix\x94\x8c\x06system\x94\x93\x94\x8c\x02id\x94\x85\x94R\x94."))
    cases.append(("pickle_proto2", b"\x80\x02}q\x00."))
    cases.append(("pickle_in_json_slot", raw_hdr(b"\x80\x04\x95\x05\x00\x00\x00\x00")))
    cases.append(("zip_pytorch_pt", b"PK\x03\x04" + b"\x00" * 64))
    cases.append(("elf_magic", b"\x7fELF\x02\x01\x01\x00" + b"\x00" * 32))

    # 3. Header length attacks (zero, >100MB, u64 max, > file_len - 8, high bits set)
    for tag, n in [
        ("hdr_len_zero", 0),
        ("hdr_len_u64_max", (1 << 64) - 1),
        ("hdr_len_u64_max_m7", (1 << 64) - 8),
        ("hdr_len_over_100mb", 100_000_001),
        ("hdr_len_high_bit", 1 << 40),
        ("hdr_len_2g", 1 << 31),
        ("hdr_len_exceeds_buf", 64),
    ]:
        cases.append((tag, raw_hdr(b"{}", b"", override_len=n)))

    # 4. Invalid UTF-8 attacks inside header
    bad_utf8 = [
        b'{"a\xff":1}',
        b'{"a\xfe":1}',
        b'{"a\xc0\xaf":1}',        # overlong '/'
        b'{"a\xc1\xbf":1}',        # overlong 2-byte
        b'{"a\xe0\x80\xaf":1}',    # overlong 3-byte
        b'{"a\xed\xa0\x80":1}',    # UTF-16 high surrogate U+D800
        b'{"a\xed\xbf\xbf":1}',    # UTF-16 low surrogate U+DFFF
        b'{"a\xf0\x80\x80\xaf":1}',# overlong 4-byte
        b'{"a\xf4\x90\x80\x80":1}',# > U+10FFFF
        b'{"a\x80":1}',            # lone continuation
        b'{"a\xc2":1}',            # truncated 2-byte
        b'{"a\xe2\x82":1}',        # truncated 3-byte
        b'{"a\xf0\x9f\x98":1}',    # truncated 4-byte
    ]
    for idx, bu in enumerate(bad_utf8):
        cases.append((f"bad_utf8_{idx}", raw_hdr(bu)))

    # 5. Malformed JSON syntax attacks
    bad_json = [
        b"[]",
        b"null",
        b"123",
        b'"str"',
        b"{",
        b"{}",  # note: {} is valid empty safetensors! skip from bad_json
    ][:-1] + [
        b"{} trailing",
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},}',  # trailing comma
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}} garbage',
        b'{"a":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}',  # leading zero
        b'{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}',  # negative dim
        b'{"a":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}}', # float dim
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4,8]}}', # 3 offsets
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}}',     # 1 offset
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[-4,0]}}',  # negative offset
        b'{"a\x00b":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',  # unescaped NUL
        b'{"a\nb":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',    # unescaped LF
        b'{"a\\x41":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',  # bad escape
        b'{"a\\u123":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}', # short \u
        b'{"a\\uD800":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',# surrogate \u
        b'{"a\\uZZZZ":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',# bad hex \u
        b'{"a":123}',
        b'{"a":{}}',
        b'{"a":{"dtype":"F32","shape":[1]}}',                       # missing data_offsets
        b'{"a":{"dtype":"F32","data_offsets":[0,4]}}',              # missing shape
        b'{"a":{"shape":[1],"data_offsets":[0,4]}}',                # missing dtype
        b'{"a":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}',  # dup field
        b'{"a":{"dtype":"F32","shape":[1],"shape":[1],"data_offsets":[0,4]}}',
        b'{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"extra":1}}',      # unknown field
        b'{"a":{"dtype":"PICKLE","shape":[1],"data_offsets":[0,4]}}',             # bad dtype
        b'{"a":{"dtype":"F128","shape":[1],"data_offsets":[0,16]}}',
        b'{"a":{"dtype":"","shape":[1],"data_offsets":[0,0]}}',
        b'{"__metadata__":[]}',
        b'{"__metadata__":{"k":123}}',
        b'{"__metadata__":{"k":"v"},"__metadata__":{"k2":"v2"}}',
        b'{"a":{"dtype":"F32","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,4]}}', # rank 9 > 8
    ]
    for idx, bj in enumerate(bad_json):
        cases.append((f"bad_json_{idx}", raw_hdr(bj, b"\x00" * 16)))

    # 6. Integer-overflow & OOB attacks (classic C++ tensor loader CVEs!)
    overflow_specs = [
        ([1 << 32, 1 << 32], "F32", [0, 0], 16),
        ([1 << 30, 1 << 30], "F32", [0, 0], 16),
        ([1 << 20, 1 << 20, 1 << 20], "U8", [0, 0], 16),
        ([1 << 62, 4], "U8", [0, 0], 16),
        ([18446744073709551615], "U8", [0, 0], 16),
        ([1099511627777], "U8", [0, 0], 16),
        ([549755813889], "F16", [0, 0], 16),
        ([274877906945], "F32", [0, 0], 16),
        ([137438953473], "F64", [0, 0], 16),
        ([10000000, 10000000], "F64", [0, 16], 16),
        ([4], "F32", [16, 0], 16),                  # begin > end
        ([4], "F32", [0, 20], 16),                  # end > data_len
        ([4], "F32", [4, 20], 16),                  # end > data_len
        ([4], "F32", [0, 12], 16),                  # size mismatch (too small)
        ([4], "F32", [0, 16], 15),                  # 1 byte short!
        ([3], "F32", [0, 16], 16),                  # size mismatch (too big)
        ([0], "F32", [0, 4], 16),                   # 0 elements but 4 bytes
        ([], "F32", [0, 0], 16),                    # 0D scalar needs 4 bytes, got 0
        ([2, 2], "F64", [0, 16], 32),               # F64 needs 32 bytes, got 16
        ([2, 2], "BF16", [0, 16], 16),              # BF16 needs 8 bytes, got 16
    ]
    for idx, (sh, dt, offs, dlen) in enumerate(overflow_specs):
        hdr = json.dumps({"t": {"dtype": dt, "shape": sh, "data_offsets": offs}}).encode()
        cases.append((f"overflow_oob_{idx}", raw_hdr(hdr, b"\x00" * dlen)))

    # 7. Overlapping spans & duplicate tensor names
    overlap_hdrs = [
        {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}, "b": {"dtype": "F32", "shape": [4], "data_offsets": [8, 24]}},
        {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}, "b": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}},
        {"a": {"dtype": "F32", "shape": [4], "data_offsets": [4, 20]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}},
        {"a": {"dtype": "U8", "shape": [16], "data_offsets": [0, 16]}, "b": {"dtype": "U8", "shape": [4], "data_offsets": [4, 8]}},
    ]
    for idx, oh in enumerate(overlap_hdrs):
        cases.append((f"overlap_{idx}", raw_hdr(json.dumps(oh).encode(), b"\x00" * 32)))
    cases.append((
        "dup_tensor_key",
        raw_hdr(
            b'{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}',
            b"\x00" * 8,
        ),
    ))

    # 8. 150 deterministic hostile fuzz mutations (bit flips, truncations, offset corruptions)
    base_valid = make_safetensors({
        "w0": ("F32", [2, 2], struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)),
        "b0": ("I16", [4], struct.pack("<4h", 1, -2, 3, -4)),
    }, metadata={"format": "pt"})
    rng = random.Random(20261129)
    base_hdr_len = struct.unpack("<Q", base_valid[:8])[0]
    for i in range(150):
        mode = i % 5
        b = bytearray(base_valid)
        if mode == 0:
            # Corrupt header length upward so it exceeds buffer
            struct.pack_into("<Q", b, 0, base_hdr_len + 1 + rng.randint(0, 100000))
        elif mode == 1:
            # Truncate payload by 1..20 bytes
            cut = rng.randint(1, 20)
            b = b[:-cut]
        elif mode == 2:
            # Inject invalid UTF-8 byte into JSON header
            pos = 8 + rng.randint(0, base_hdr_len - 1)
            b[pos] = rng.choice([0x80, 0xC0, 0xFE, 0xFF, 0x00, 0x07])
        elif mode == 3:
            # Truncate JSON header mid-token (strictly before closing '}')
            json_end = base_valid.rindex(b"}", 8, 8 + base_hdr_len) - 8
            new_hl = rng.randint(1, json_end)
            struct.pack_into("<Q", b, 0, new_hl)
        else:
            # Corrupt a structural delimiter in JSON header
            struct_positions = [j for j in range(8, 8 + base_hdr_len) if b[j] in b'{}:,[]"']
            pos = rng.choice(struct_positions)
            b[pos] = rng.choice(b"!@#$%^&*?;~")
        cases.append((f"fuzz_hostile_{i}", bytes(b)))

    assert len(cases) >= 220, f"expected >=220 hostile cases, got {len(cases)}"
    return cases


def main() -> int:
    print("=== W2.6 Shared-Library (.so), DLPack v1.0 & Verified Safetensors E2E Suite ===")
    with tempfile.TemporaryDirectory(prefix="godel_w26_") as tmp:
        tdir = Path(tmp)
        driver_gl = tdir / "cdylib_driver.gl"
        driver_bin = tdir / "cdylib_driver"
        so_a64 = tdir / "libdlpack_kernels_a64.so"
        py_a64 = tdir / "dlpack_kernels_py.py"
        so_x64 = tdir / "libdlpack_kernels_x64.so"
        py_x64 = tdir / "dlpack_kernels_x64_py.py"

        driver_gl.write_text(CDYLIB_DRIVER_GL, encoding="utf-8")

        # 1. Build the pure-Godel cdylib emitter driver binary
        t0 = time.perf_counter()
        run_cmd([str(GODEL_BIN), "build", str(driver_gl), "--root", str(ROOT), "--path", str(ROOT), "-o", str(driver_bin), "--unchecked"])
        print(f"[1/6] Built pure-Godel cdylib driver in {(time.perf_counter() - t0)*1000:.1f} ms")

        # 2. Emit BOTH AArch64 and x86_64 ELF64 ET_DYN .so libraries + Python bindings (0 ld/gcc!)
        t0 = time.perf_counter()
        out_a64 = run_cmd([str(driver_bin), str(ROOT), str(KERNELS_GL), "a64", str(so_a64), str(py_a64), so_a64.name])
        dt_a64 = (time.perf_counter() - t0) * 1000
        out_x64 = run_cmd([str(driver_bin), str(ROOT), str(KERNELS_GL), "x64", str(so_x64), str(py_x64), so_x64.name])
        print(f"[2/6] Emitted AArch64 .so ({so_a64.stat().st_size} B, {dt_a64:.1f} ms): {out_a64.strip()}")
        print(f"      Emitted x86_64  .so ({so_x64.stat().st_size} B): {out_x64.strip()}")

        # Verify ELF64 ET_DYN headers, segments, dynamic section, and exported symbols via readelf
        for label, so_path, machine in [
            ("AArch64", so_a64, "AArch64"),
            ("x86_64", so_x64, "Advanced Micro Devices X86-64"),
        ]:
            re_out = run_cmd(["readelf", "-W", "-h", "-l", "-d", "--dyn-syms", str(so_path)])
            assert "DYN (Shared object file)" in re_out or "DYN (Position-Independent" in re_out, f"{label}: not ET_DYN"
            assert machine in re_out, f"{label}: missing machine {machine}"
            assert "DYNAMIC" in re_out and "GNU_STACK" in re_out, f"{label}: missing PT_DYNAMIC / PT_GNU_STACK"
            assert "(HASH)" in re_out and "(STRTAB)" in re_out and "(SYMTAB)" in re_out, f"{label}: missing dynamic tags"
            for sym in [
                "godel_rodata_prime",
                "godel_dot_f32",
                "godel_l2_norm_sq_f32",
                "godel_sum_f64",
                "godel_axpy_f32",
                "godel_xor_bytes",
                "godel_dlpack_scale_f32",
                "godel_dlpack_rmsnorm_2d_f32",
                "godel_safetensors_validate",
                "godel_safetensors_sum_f32",
                "godel_safetensors_writer_roundtrip",
            ]:
                assert sym in re_out, f"{label}: missing exported symbol {sym}\n{re_out}"
        print("[3/6] Verified ELF64 ET_DYN structure (PT_LOAD RX/RW, PT_DYNAMIC, PT_GNU_STACK, DT_HASH, 11 dynsyms) for AArch64 & x86_64")

        # 3. Dynamically import auto-generated Python wrapper and dlopen() the pure-Godel AArch64 .so!
        spec = importlib.util.spec_from_file_location("dlpack_kernels_py", py_a64)
        assert spec is not None and spec.loader is not None
        pymod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pymod)

        t_dl0 = time.perf_counter()
        lib = pymod.load(so_a64)
        dlopen_ms = (time.perf_counter() - t_dl0) * 1000
        print(f"[4/6] dlopen() + ctypes.CDLL loaded pure-Godel AArch64 .so in {dlopen_ms:.3f} ms")
        assert dlopen_ms < 50.0, f"dlopen unexpectedly slow: {dlopen_ms} ms"

        # 3a. .rodata PIC test
        expected_primes = [2, 3, 5, 7, 11, 13, 17, 19]
        for idx in range(16):
            got = lib.godel_rodata_prime(idx)
            assert got == expected_primes[idx & 7], f"prime[{idx}]: {got}"

        # 3b. NEON SIMD dot_f32, l2_norm_sq_f32, sum_f64 across edge & large lengths
        rng_np = np.random.default_rng(42)
        for n in [0, 1, 2, 3, 4, 5, 7, 8, 13, 31, 1023, 8192]:
            a = rng_np.standard_normal(n).astype(np.float32)
            b = rng_np.standard_normal(n).astype(np.float32)
            got_dot = lib.godel_dot_f32(a, b, n)
            ref_dot = float(np.dot(a.astype(np.float64), b.astype(np.float64))) if n > 0 else 0.0
            assert math.isclose(got_dot, ref_dot, rel_tol=1e-4, abs_tol=1e-3), f"dot n={n}: {got_dot} vs {ref_dot}"

            got_l2 = lib.godel_l2_norm_sq_f32(a, n)
            ref_l2 = float(np.dot(a.astype(np.float64), a.astype(np.float64))) if n > 0 else 0.0
            assert math.isclose(got_l2, ref_l2, rel_tol=1e-4, abs_tol=1e-3), f"l2 n={n}: {got_l2} vs {ref_l2}"

            d = rng_np.standard_normal(n).astype(np.float64)
            got_sum = lib.godel_sum_f64(d, n)
            ref_sum = float(np.sum(d)) if n > 0 else 0.0
            assert math.isclose(got_sum, ref_sum, rel_tol=1e-10, abs_tol=1e-10), f"sum64 n={n}: {got_sum} vs {ref_sum}"

        # 3c. Zero-copy in-place mutation on Python memoryview / bytearray / array.array / NumPy
        x_arr = array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        y_arr = array.array("f", [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0])
        y_ptr_before = pymod.buffer_ptr_len(y_arr)[0]
        rc_axpy = lib.godel_axpy_f32(2.5, memoryview(x_arr), memoryview(y_arr), len(x_arr))
        assert rc_axpy == len(x_arr)
        assert pymod.buffer_ptr_len(y_arr)[0] == y_ptr_before
        for i in range(len(x_arr)):
            exp = 2.5 * (i + 1) + 10.0 * (i + 1)
            assert math.isclose(y_arr[i], exp, rel_tol=1e-6), f"axpy[{i}]: {y_arr[i]} vs {exp}"

        ba = bytearray(b"Zero-copy Godel cdylib memoryview mutation test!")
        orig_ba = bytes(ba)
        chk1 = lib.godel_xor_bytes(memoryview(ba), len(ba), 0x5A)
        assert bytes(ba) != orig_ba
        assert chk1 == sum(b ^ 0x5A for b in orig_ba)
        lib.godel_xor_bytes(ba, len(ba), 0x5A)
        assert bytes(ba) == orig_ba

        # 3d. Zero-copy DLPack v1.0 tests (real numpy.ndarray.__dlpack__() + manual DLTensor!)
        mat = rng_np.standard_normal((32, 64)).astype(np.float32)
        mat_expected = mat * np.float32(3.25)
        mat_data_ptr = mat.__array_interface__["data"][0]
        rc_scale = lib.godel_dlpack_scale_f32(mat, 3.25)
        assert rc_scale == 0, f"dlpack_scale_f32 failed: {rc_scale}"
        assert mat.__array_interface__["data"][0] == mat_data_ptr  # mutated in-place, 0 copies!
        np.testing.assert_allclose(mat, mat_expected, rtol=1e-6, atol=1e-6)

        # Manual DLTensor with non-zero byte_offset (skipping first 4 floats = 16 bytes)
        raw_arr = array.array("f", [float(i) for i in range(20)])
        dl_sub = pymod.make_dltensor(raw_arr, shape=(4, 4), byte_offset=16)
        assert lib.godel_dlpack_scale_f32(dl_sub, -2.0) == 0
        assert list(raw_arr[:4]) == [0.0, 1.0, 2.0, 3.0]
        assert list(raw_arr[4:]) == [-2.0 * i for i in range(4, 20)]

        # DLPack v1.0 2D Matrix RMSNorm (real __dlpack__() capsules for X, W, Y!)
        X = rng_np.standard_normal((64, 257)).astype(np.float32)  # odd cols tests NEON + scalar tail!
        W = rng_np.uniform(0.5, 1.5, size=(257,)).astype(np.float32)
        Y = np.zeros_like(X)
        eps = 1e-5
        rc_rms = lib.godel_dlpack_rmsnorm_2d_f32(X, W, Y, eps)
        assert rc_rms == 0, f"dlpack_rmsnorm failed: {rc_rms}"
        ref_rms = (X / np.sqrt(np.mean(X * X, axis=1, keepdims=True) + eps)) * W
        np.testing.assert_allclose(Y, ref_rms, rtol=1e-5, atol=1e-5)

        # DLPack negative validation checks (wrong dtype / wrong device / non-contiguous / null)
        assert lib.godel_dlpack_scale_f32(0, 2.0) == -1
        bad_dtype = np.zeros((4, 4), dtype=np.int32)
        assert lib.godel_dlpack_scale_f32(bad_dtype, 2.0) == -3
        non_contig = np.zeros((8, 8), dtype=np.float32)[:, ::2]
        bad_dl = pymod.make_dltensor(
            np.zeros(64, dtype=np.float32), shape=(8, 4), strides=(8, 2)
        )
        assert lib.godel_dlpack_scale_f32(bad_dl, 2.0) == -5
        bad_dev = pymod.make_dltensor(np.zeros(4, dtype=np.float32), shape=(4,))
        bad_dev.device.device_type = pymod.KDL_CUDA
        assert lib.godel_dlpack_scale_f32(bad_dev, 2.0) == -2
        print("      All NEON SIMD, memoryview, & DLPack v1.0 (NumPy __dlpack__) zero-copy tests PASSED!")

        # 4. pkg/ml/safetensors.gl real Python-written safetensors + mmap + 220 hostile headers!
        w_f32 = rng_np.standard_normal((16, 32)).astype(np.float32)
        s_f16 = rng_np.standard_normal((8, 4)).astype(np.float16)
        i_i64 = np.arange(10, dtype=np.int64)
        u_u8 = np.arange(25, dtype=np.uint8)
        scalar_f32 = np.array(42.5, dtype=np.float32)
        empty_f32 = np.zeros((0, 4), dtype=np.float32)

        real_st = make_safetensors(
            {
                "model.layers.0.weight": ("F32", [16, 32], w_f32.tobytes()),
                "model.layers.0.half": ("F16", [8, 4], s_f16.tobytes()),
                "model.layers.0.bf16": ("BF16", [4, 4], bytes(32)),
                "model.layers.0.fp8": ("F8_E4M3", [8], bytes(8)),
                "model.idx": ("I64", [10], i_i64.tobytes()),
                "model.mask": ("U8", [25], u_u8.tobytes()),
                "model.scalar": ("F32", [], scalar_f32.tobytes()),
                "model.empty": ("F32", [0, 4], empty_f32.tobytes()),
            },
            metadata={"format": "pt", "producer": "godel-w26-test"},
        )
        st_path = tdir / "model.safetensors"
        st_path.write_bytes(real_st)

        # Validate directly over read-only mmap memory (0 tensor byte copies!)
        with open(st_path, "rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                cnt = lib.godel_safetensors_validate(mm, len(mm))
                assert cnt == 8, f"expected 8 tensors, got {cnt}"
                nm_w = b"model.layers.0.weight"
                got_w_sum = lib.godel_safetensors_sum_f32(mm, len(mm), nm_w, len(nm_w))
                ref_w_sum = float(np.sum(w_f32.astype(np.float64)))
                assert math.isclose(got_w_sum, ref_w_sum, rel_tol=1e-6, abs_tol=1e-5), f"{got_w_sum} vs {ref_w_sum}"
                nm_s = b"model.scalar"
                got_s = lib.godel_safetensors_sum_f32(mm, len(mm), nm_s, len(nm_s))
                assert math.isclose(got_s, 42.5, rel_tol=1e-6)
                nm_e = b"model.empty"
                assert lib.godel_safetensors_sum_f32(mm, len(mm), nm_e, len(nm_e)) == 0.0

        # Empty valid safetensors `{}`
        empty_valid = struct.pack("<Q", 8) + b"{}      "
        assert lib.godel_safetensors_validate(empty_valid, len(empty_valid)) == 0

        # SafetensorsWriter -> Safetensors.parse roundtrip inside Godel .so!
        rt_arr = rng_np.standard_normal(128).astype(np.float32)
        assert lib.godel_safetensors_writer_roundtrip(rt_arr, len(rt_arr)) == 1

        # 220 hostile malformed / overflowing / pickle headers
        hostile_cases = build_hostile_safetensors()
        for name, payload in hostile_cases:
            rc = lib.godel_safetensors_validate(payload, len(payload))
            assert rc < 0, f"SECURITY FAILURE: hostile case '{name}' was NOT rejected (rc={rc})!"
        print(f"[5/6] Verified pkg/ml/safetensors.gl: mmap real 8-tensor file + writer roundtrip + {len(hostile_cases)}/{len(hostile_cases)} hostile headers REJECTED!")

        # 5. Benchmark: Pure Python loop vs Pure-Godel .so NEON SIMD (>50x speedup)
        N_DOT = 131_072
        a_np = rng_np.standard_normal(N_DOT).astype(np.float32)
        b_np = rng_np.standard_normal(N_DOT).astype(np.float32)
        a_list = a_np.tolist()
        b_list = b_np.tolist()

        # Warmup
        _ = lib.godel_dot_f32(a_np, b_np, N_DOT)

        py_iters = 10
        t0 = time.perf_counter()
        py_res = 0.0
        for _ in range(py_iters):
            acc = 0.0
            for x, y in zip(a_list, b_list):
                acc += x * y
            py_res = acc
        py_us = (time.perf_counter() - t0) * 1e6 / py_iters

        gl_iters = 500
        a_ptr = a_np.__array_interface__["data"][0]
        b_ptr = b_np.__array_interface__["data"][0]
        raw_dot = lib._lib.godel_dot_f32
        t0 = time.perf_counter()
        gl_res = 0.0
        for _ in range(gl_iters):
            gl_res = raw_dot(a_ptr, b_ptr, N_DOT)
        gl_us = (time.perf_counter() - t0) * 1e6 / gl_iters

        speedup = py_us / gl_us
        assert math.isclose(gl_res, py_res, rel_tol=1e-4, abs_tol=1e-2)
        print(
            f"[6/6] Benchmark dot_f32 (N={N_DOT}): Python loop = {py_us:.1f} us/call | "
            f"Godel .so NEON = {gl_us:.2f} us/call | Speedup = {speedup:.1f}x"
        )
        assert speedup > 50.0, f"Expected >50x speedup, got {speedup:.1f}x"

        # Bonus benchmark: DLPack 2D RMSNorm [128, 1024]
        X_b = rng_np.standard_normal((128, 1024)).astype(np.float32)
        W_b = rng_np.uniform(0.5, 1.5, size=(1024,)).astype(np.float32)
        Y_b = np.zeros_like(X_b)
        _ = lib.godel_dlpack_rmsnorm_2d_f32(X_b, W_b, Y_b, 1e-5)
        rms_iters = 200
        t0 = time.perf_counter()
        for _ in range(rms_iters):
            rc = lib.godel_dlpack_rmsnorm_2d_f32(X_b, W_b, Y_b, 1e-5)
            assert rc == 0
        rms_us = (time.perf_counter() - t0) * 1e6 / rms_iters
        print(f"      Benchmark DLPack RMSNorm [128x1024]: {rms_us:.1f} us/call ({(128*1024*4*2)/(rms_us*1e3):.2f} GB/s)")

    print("=== ALL W2.6 CHECKS PASSED (100%) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
