#!/usr/bin/env python3
"""End-to-end macOS Mach-O 64, LC_DYLD_CHAINED_FIXUPS, & libSystem.B.dylib Gate.

Runs on BOTH Linux (full cross-compilation Mach-O binary, chained-fixups, exports-trie,
codesign SHA-256, .tbd/.dylib metadata reader, MH_OBJECT/BSD ar verification) and
native macOS (additionally runs `codesign --verify --strict`, `otool -L`, `dyld_info`,
executes binaries, tests `std.dynlib`, `pthread`, `--allocator=libc`, Python `ctypes`
8-thread `cdylib` stress test, and Apple `clang` linking `.o`/`.a` with 8 pthreads).
"""

import hashlib
import os
import platform
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GODEL = Path(os.environ.get("GODEL", str(ROOT / "bin" / "godel"))).resolve()
IS_DARWIN = sys.platform == "darwin"


def run(cmd, cwd=None, expect_ok=True, env=None):
    res = subprocess.run(
        [str(c) for c in cmd],
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if expect_ok and res.returncode != 0:
        raise AssertionError(
            f"Command failed ({res.returncode}): {' '.join(str(c) for c in cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return res


def read_uleb128(data, pos):
    val = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7


def decode_exports_trie(blob):
    out = {}

    def walk(off, prefix):
        term_sz, p = read_uleb128(blob, off)
        if term_sz > 0:
            flags, p2 = read_uleb128(blob, p)
            addr, _ = read_uleb128(blob, p2)
            out[prefix] = (flags, addr)
        cp = p + term_sz
        nch = blob[cp]
        cur = cp + 1
        for _ in range(nch):
            nul = blob.index(0, cur)
            edge = blob[cur:nul].decode("ascii")
            cur = nul + 1
            child_off, cur = read_uleb128(blob, cur)
            walk(child_off, prefix + edge)

    if len(blob) > 0:
        walk(0, "")
    return out


def parse_macho64(data):
    magic, cputype, cpusub, filetype, ncmds, sizeofcmds, flags, _ = struct.unpack_from("<8I", data, 0)
    assert magic == 0xFEEDFACF, f"bad Mach-O magic: {hex(magic)}"
    segs = []
    sects = []
    dylibs = []
    id_dylib = None
    rpaths = []
    fixups_cmd = None
    exports_cmd = None
    symtab_cmd = None
    dysymtab_cmd = None
    codesig_cmd = None
    main_cmd = None
    uuid = None

    off = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<2I", data, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            segname = data[off + 8 : off + 24].split(b"\0", 1)[0].decode("ascii")
            vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, sflags = struct.unpack_from(
                "<4Q4I", data, off + 24
            )
            segs.append(
                {
                    "name": segname,
                    "vmaddr": vmaddr,
                    "vmsize": vmsize,
                    "fileoff": fileoff,
                    "filesize": filesize,
                    "maxprot": maxprot,
                    "initprot": initprot,
                    "nsects": nsects,
                    "flags": sflags,
                }
            )
            soff = off + 72
            for _ in range(nsects):
                sname = data[soff : soff + 16].split(b"\0", 1)[0].decode("ascii")
                gname = data[soff + 16 : soff + 32].split(b"\0", 1)[0].decode("ascii")
                addr, size, foff, align, reloff, nreloc, fl, r1, r2, _ = struct.unpack_from(
                    "<2Q8I", data, soff + 32
                )
                sects.append(
                    {
                        "sectname": sname,
                        "segname": gname,
                        "addr": addr,
                        "size": size,
                        "offset": foff,
                        "align": align,
                        "reloff": reloff,
                        "nreloc": nreloc,
                        "flags": fl,
                        "res1": r1,
                        "res2": r2,
                    }
                )
                soff += 80
        elif cmd == 0x0C:  # LC_LOAD_DYLIB
            name_off = struct.unpack_from("<I", data, off + 8)[0]
            dylibs.append(data[off + name_off : off + cmdsize].split(b"\0", 1)[0].decode("ascii"))
        elif cmd == 0x0D:  # LC_ID_DYLIB
            name_off = struct.unpack_from("<I", data, off + 8)[0]
            id_dylib = data[off + name_off : off + cmdsize].split(b"\0", 1)[0].decode("ascii")
        elif cmd == 0x8000001C:  # LC_RPATH
            name_off = struct.unpack_from("<I", data, off + 8)[0]
            rpaths.append(data[off + name_off : off + cmdsize].split(b"\0", 1)[0].decode("ascii"))
        elif cmd == 0x80000034:  # LC_DYLD_CHAINED_FIXUPS
            fixups_cmd = struct.unpack_from("<2I", data, off + 8)
        elif cmd == 0x80000033:  # LC_DYLD_EXPORTS_TRIE
            exports_cmd = struct.unpack_from("<2I", data, off + 8)
        elif cmd == 0x02:  # LC_SYMTAB
            symtab_cmd = struct.unpack_from("<4I", data, off + 8)
        elif cmd == 0x0B:  # LC_DYSYMTAB
            dysymtab_cmd = struct.unpack_from("<18I", data, off + 8)
        elif cmd == 0x1D:  # LC_CODE_SIGNATURE
            codesig_cmd = struct.unpack_from("<2I", data, off + 8)
        elif cmd == 0x1B:  # LC_UUID
            uuid = data[off + 8 : off + 24]
        elif cmd == 0x80000028:  # LC_MAIN
            main_cmd = struct.unpack_from("<2Q", data, off + 8)
        off += cmdsize

    return {
        "cputype": cputype,
        "filetype": filetype,
        "flags": flags,
        "segs": segs,
        "sects": sects,
        "dylibs": dylibs,
        "id_dylib": id_dylib,
        "rpaths": rpaths,
        "fixups_cmd": fixups_cmd,
        "exports_cmd": exports_cmd,
        "symtab_cmd": symtab_cmd,
        "dysymtab_cmd": dysymtab_cmd,
        "codesig_cmd": codesig_cmd,
        "main_cmd": main_cmd,
        "uuid": uuid,
    }


def verify_codesig(data, mo, expected_execseg_flags, expected_page_shift):
    assert mo["codesig_cmd"] is not None, "missing LC_CODE_SIGNATURE"
    assert mo["uuid"] is not None and len(mo["uuid"]) == 16, "missing LC_UUID load command"
    cs_off, cs_sz = mo["codesig_cmd"]
    assert cs_off + cs_sz == len(data), f"codesig end mismatch: {cs_off + cs_sz} != {len(data)}"
    smagic, slen, scount = struct.unpack_from(">3I", data, cs_off)
    assert smagic == 0xFADE0CC0 and scount == 1, f"bad SuperBlob: {hex(smagic)} count={scount}"
    _, cd_rel = struct.unpack_from(">2I", data, cs_off + 12)
    cd_off = cs_off + cd_rel
    (
        cd_magic,
        cd_len,
        cd_ver,
        cd_flags,
        hash_off,
        ident_off,
        n_special,
        n_code_slots,
        code_limit,
    ) = struct.unpack_from(">9I", data, cd_off)
    hash_sz, hash_type, _, page_shift = struct.unpack_from(">4B", data, cd_off + 36)
    exec_base, exec_limit, exec_flags = struct.unpack_from(">3Q", data, cd_off + 64)
    assert cd_magic == 0xFADE0C02, f"bad CodeDirectory magic {hex(cd_magic)}"
    assert hash_sz == 32 and hash_type == 2, "expected SHA-256 CodeDirectory"
    assert page_shift == expected_page_shift, f"expected page_shift {expected_page_shift}, got {page_shift}"
    assert code_limit == cs_off, f"codeLimit mismatch {code_limit} != {cs_off}"
    assert exec_flags == expected_execseg_flags, f"execSegFlags mismatch {exec_flags} != {expected_execseg_flags}"
    page_sz = 1 << page_shift
    expected_slots = (code_limit + page_sz - 1) // page_sz
    assert n_code_slots == expected_slots, f"slot count mismatch {n_code_slots} != {expected_slots}"
    for i in range(n_code_slots):
        start = i * page_sz
        end = min(start + page_sz, code_limit)
        want = hashlib.sha256(data[start:end]).digest()
        got = data[cd_off + hash_off + i * 32 : cd_off + hash_off + (i + 1) * 32]
        assert got == want, f"SHA-256 page hash mismatch at page {i}"


def verify_chained_fixups(data, mo, expected_page_size, is_dylib):
    assert mo["fixups_cmd"] is not None, "missing LC_DYLD_CHAINED_FIXUPS"
    fx_off, fx_sz = mo["fixups_cmd"]
    ver, starts_off, imps_off, syms_off, imps_cnt, imps_fmt, syms_fmt = struct.unpack_from(
        "<7I", data, fx_off
    )
    assert ver == 0 and imps_fmt == 1 and syms_fmt == 0
    assert imps_cnt >= 17, f"expected >= 17 libSystem imports, got {imps_cnt}"
    seg_cnt = struct.unpack_from("<I", data, fx_off + starts_off)[0]
    expected_seg_cnt = 4 if is_dylib else 5
    assert seg_cnt == expected_seg_cnt, f"expected {expected_seg_cnt} segs in chained starts, got {seg_cnt}"
    got_seg_idx = 1 if is_dylib else 2
    seg_info_off = struct.unpack_from("<I", data, fx_off + starts_off + 4 + got_seg_idx * 4)[0]
    assert seg_info_off > 0, "missing __DATA_CONST chained starts entry"
    sbase = fx_off + starts_off + seg_info_off
    sz, psz, pfmt, seg_vm_off, max_ptr, pcnt = struct.unpack_from("<IHHQIH", data, sbase)
    assert psz == expected_page_size, f"bad fixup page_size {psz}"
    assert pfmt == 6, f"expected DYLD_CHAINED_PTR_64_OFFSET (6), got {pfmt}"
    assert pcnt >= 1

    # Decode imports
    imports = []
    for i in range(imps_cnt):
        w = struct.unpack_from("<I", data, fx_off + imps_off + i * 4)[0]
        lib_ord = w & 0xFF
        weak = (w >> 8) & 1
        name_off = w >> 9
        s0 = fx_off + syms_off + name_off
        nul = data.index(0, s0)
        nm = data[s0:nul].decode("ascii")
        imports.append((nm, lib_ord, weak))

    # Walk __DATA_CONST,__got chain and assert every ordinal 0..imps_cnt-1 is bound
    got_sect = [s for s in mo["sects"] if s["segname"] == "__DATA_CONST" and s["sectname"] == "__got"][0]
    dc_seg = [s for s in mo["segs"] if s["name"] == "__DATA_CONST"][0]
    assert (dc_seg["flags"] & 0x10) != 0, "__DATA_CONST must set SG_READ_ONLY (0x10)"
    assert got_sect["size"] == imps_cnt * 8
    bound_ordinals = []
    for pi in range(pcnt):
        pstart = struct.unpack_from("<H", data, sbase + 22 + pi * 2)[0]
        assert pstart != 0xFFFF
        cur_off = got_sect["offset"] + pi * expected_page_size + pstart
        while True:
            word = struct.unpack_from("<Q", data, cur_off)[0]
            assert (word >> 63) == 1, f"expected bind=1 in GOT slot at {hex(cur_off)}"
            ordinal = word & 0xFFFFFF
            next_stride = (word >> 51) & 0xFFF
            bound_ordinals.append(ordinal)
            if next_stride == 0:
                break
            cur_off += next_stride * 4
    assert bound_ordinals == list(range(imps_cnt)), f"GOT bind chain mismatch: {bound_ordinals[:10]}"
    return imports


def assert_zero_arm64_svc_and_tpidr(data, mo, forbid_tpidr=True):
    text_s = [s for s in mo["sects"] if s["sectname"] == "__text"][0]
    raw = data[text_s["offset"] : text_s["offset"] + text_s["size"]]
    assert len(raw) % 4 == 0
    for i in range(0, len(raw), 4):
        w = struct.unpack_from("<I", raw, i)[0]
        assert w != 0xD4001001, f"raw XNU `svc #0x80` found at __text+{hex(i)}!"
        if forbid_tpidr:
            assert (w & 0xFFFFFFE0) != 0xD53BD040, f"raw `mrs *, tpidr_el0` found at __text+{hex(i)}!"
            assert (w & 0xFFFFFFE0) != 0xD51BD040, f"raw `msr tpidr_el0, *` found at __text+{hex(i)}!"


def assert_zero_x64_syscall(data, mo):
    text_s = [s for s in mo["sects"] if s["sectname"] == "__text"][0]
    raw = data[text_s["offset"] : text_s["offset"] + text_s["size"]]
    # Check there is no `0F 05` inside the first 512 bytes (entry + godel_sys)
    head = raw[: min(len(raw), 512)]
    assert b"\x0f\x05" not in head, "raw x86_64 `syscall` (0F 05) found in Darwin runtime stub!"


def suite1_standard_macho_exec(tmp):
    print("[Suite 1] Zero-svc/Zero-syscall Mach-O 64 executables (arm64 & x86_64)...")
    src = tmp / "hello.gl"
    src.write_text(
        'module main\n'
        'import std.io.*\n'
        'fn main() ! {IO, Alloc} {\n'
        '  var xs: Vec<i64> = Vec.new()\n'
        '  for i in 0..10 { xs.push(i * i) }\n'
        '  print("MACHO_STD_OK ")\n'
        '  println(f"{xs.len}")\n'
        '}\n'
    )
    for target, cputype, psz, pshift in [
        ("arm64-apple-darwin", 0x0100000C, 16384, 14),
        ("x86_64-apple-darwin", 0x01000007, 4096, 12),
    ]:
        out = tmp / f"hello_{target}"
        run([GODEL, "build", "--no-cache", "--target", target, "-o", out, src])
        data = out.read_bytes()
        mo = parse_macho64(data)
        assert mo["cputype"] == cputype and mo["filetype"] == 2
        assert mo["dylibs"] == ["/usr/lib/libSystem.B.dylib"]
        imports = verify_chained_fixups(data, mo, psz, is_dylib=False)
        imp_map = {nm: ord_ for nm, ord_, _ in imports}
        for req in ["_exit", "_read", "_write", "_open", "_mmap", "_munmap", "___error"]:
            assert imp_map.get(req) == 1, f"missing or wrong ordinal for {req}: {imp_map.get(req)}"
        if cputype == 0x0100000C:
            for req_a64 in ["_pthread_create", "_pthread_join", "_sysconf"]:
                assert imp_map.get(req_a64) == 1, f"missing Darwin arm64 multithread/sysconf import {req_a64}: {imp_map.get(req_a64)}"
        exp_off, exp_sz = mo["exports_cmd"]
        exps = decode_exports_trie(data[exp_off : exp_off + exp_sz])
        assert "_main" in exps and "__mh_execute_header" in exps
        verify_codesig(data, mo, expected_execseg_flags=1, expected_page_shift=pshift)
        if cputype == 0x0100000C:
            assert_zero_arm64_svc_and_tpidr(data, mo)
        else:
            assert_zero_x64_syscall(data, mo)

        if IS_DARWIN and ((cputype == 0x0100000C and platform.machine() == "arm64") or (cputype == 0x01000007 and platform.machine() == "x86_64")):
            run(["codesign", "--verify", "--strict", out])
            ot = run(["otool", "-L", out]).stdout
            assert "/usr/lib/libSystem.B.dylib" in ot
            di = run(["dyld_info", "-fixups", "-exports", out]).stdout
            assert "_exit" in di and "_write" in di and "_main" in di
            ex = run([out]).stdout.strip()
            assert ex == "MACHO_STD_OK 10", f"unexpected output: {ex!r}"
    print("  [PASS] Suite 1")


def suite2_dyn_extern_tbd_framework_dynlib(tmp):
    print("[Suite 2] macOS --dyn, @[extern_c], .tbd/.dylib reader, -framework, std.dynlib, --allocator=libc, pthread...")
    # Synthetic Apple v4 .tbd stub
    tbd_dir = tmp / "tbd_libs"
    tbd_dir.mkdir()
    (tbd_dir / "libmycustom.tbd").write_text(
        "--- !tapi-tbd\n"
        "tbd-version: 4\n"
        "targets: [ arm64-macos, x86_64-macos ]\n"
        "install-name: '@rpath/libmycustom.1.dylib'\n"
        "exports:\n"
        "  - targets: [ arm64-macos, x86_64-macos ]\n"
        "    symbols: [ _custom_magic_fn, _custom_helper ]\n"
        "...\n"
    )
    tbd_src = tmp / "use_tbd.gl"
    tbd_src.write_text(
        'module main\n'
        'import std.io.*\n'
        '@[extern_c("custom_magic_fn")]\n'
        'fn custom_magic_fn(x: i64) -> i64 ! FFI\n'
        'fn main() ! {IO, FFI} {\n'
        '  println(f"{custom_magic_fn(41)}")\n'
        '}\n'
    )
    for target, psz, pshift in [
        ("arm64-apple-darwin", 16384, 14),
        ("x86_64-apple-darwin", 4096, 12),
    ]:
        out = tmp / f"use_tbd_{target}"
        run([
            GODEL, "build", "--target", target,
            "-L", tbd_dir, "-l", "mycustom",
            "-framework", "CoreFoundation",
            "--rpath", "@executable_path",
            "-o", out, tbd_src,
        ])
        data = out.read_bytes()
        mo = parse_macho64(data)
        assert mo["dylibs"][0] == "/usr/lib/libSystem.B.dylib"
        assert "@rpath/libmycustom.1.dylib" in mo["dylibs"], f"dylibs={mo['dylibs']}"
        assert "/System/Library/Frameworks/CoreFoundation.framework/Versions/A/CoreFoundation" in mo["dylibs"]
        assert mo["rpaths"] == ["@executable_path"]
        imports = verify_chained_fixups(data, mo, psz, is_dylib=False)
        imp_map = {nm: ord_ for nm, ord_, _ in imports}
        assert imp_map.get("_custom_magic_fn") == 2, f"expected 2-level ordinal 2 from .tbd, got {imp_map.get('_custom_magic_fn')}"
        assert imp_map.get("_pthread_self") == 1
        verify_codesig(data, mo, expected_execseg_flags=1, expected_page_shift=pshift)
        if psz == 16384:
            assert_zero_arm64_svc_and_tpidr(data, mo)

    # Auto-promotion + std.dynlib + libSystem sin + --allocator=libc + pthread
    live_src = tmp / "live_macos_ffi.gl"
    live_src.write_text(
        'module main\n'
        'import std.io.*\n'
        'import std.sync.*\n'
        'import std.dynlib.*\n'
        '@[extern_c("sin")]\n'
        'fn c_sin(x: f64) -> f64 ! FFI\n'
        '@[extern_c("puts")]\n'
        'fn c_puts(s: u64) -> i32 ! FFI\n'
        'fn worker(arg: u64) ! {Alloc, FFI} {\n'
        '  var acc: u64 = 0\n'
        '  for i in 0..64 {\n'
        '    var v: Vec<u64> = Vec.new()\n'
        '    v.push(i as u64)\n'
        '    acc = acc +% v[0]\n'
        '  }\n'
        '  let _ = atomic_swap_u64(arg, acc)\n'
        '}\n'
        'fn main() ! {IO, Alloc, FFI} {\n'
        '  let s1 = c_sin(1.5707963267948966)\n'
        '  var msg = b"MACHO_PUTS_FLUSHED\\0"\n'
        '  let _ = c_puts(dyn_bytes_ptr(msg[..]))\n'
        '  let lib_res = DynLib.open(b"/usr/lib/libSystem.B.dylib")\n'
        '  var d_ok: i64 = 0\n'
        '  match lib_res {\n'
        '    Some(lib) => {\n'
        '      var l = lib\n'
        '      match l.sym(b"cos") {\n'
        '        Some(sym) => {\n'
        '          let c0 = sym.call1_f64(0.0)\n'
        '          if c0 > 0.99 and c0 < 1.01 { d_ok = 1 }\n'
        '        }\n'
        '        None => ()\n'
        '      }\n'
        '      let _ = l.close\n'
        '    }\n'
        '    None => ()\n'
        '  }\n'
        '  var slots: Vec<u64> = Vec.filled(4, 0)\n'
        '  let sp = slice_mut_ptr(&slots[..])\n'
        '  var hs: Vec<u64> = Vec.filled(4, 0)\n'
        '  for t in 0..4 {\n'
        '    hs[t] = thread_spawn(worker, sp +% (t as u64) *% 8, 1048576)\n'
        '  }\n'
        '  for t in 0..4 {\n'
        '    if hs[t] != 0 { let _ = thread_join(hs[t]) }\n'
        '  }\n'
        '  let sum = slots[0] +% slots[1] +% slots[2] +% slots[3]\n'
        '  let sin_ok: i64 = if s1 > 0.99 and s1 < 1.01 { 1 } else { 0 }\n'
        '  println(f"MACHO_LIVE_OK sin={sin_ok} dyn={d_ok} mt={sum}")\n'
        '}\n'
    )
    for extra in [[], ["--allocator=libc"]]:
        tag = "libc_alloc" if extra else "slab_mt"
        for target, psz, pshift in [
            ("arm64-apple-darwin", 16384, 14),
            ("x86_64-apple-darwin", 4096, 12),
        ]:
            out = tmp / f"live_{tag}_{target}"
            run([GODEL, "build", "--target", target, *extra, "-o", out, live_src])
            data = out.read_bytes()
            mo = parse_macho64(data)
            imports = verify_chained_fixups(data, mo, psz, is_dylib=False)
            imp_map = {nm: ord_ for nm, ord_, _ in imports}
            for req in ["_sin", "_puts", "_dlopen", "_dlsym", "_pthread_create", "_pthread_join", "_pthread_self"]:
                assert imp_map.get(req) == 1, f"missing {req}"
            if extra:
                assert imp_map.get("_calloc") == 1 and imp_map.get("_free") == 1
            verify_codesig(data, mo, expected_execseg_flags=1, expected_page_shift=pshift)
            if psz == 16384:
                # Verify _pthread_create stub is called from __text (either via a direct wrapper
                # or via godel_sys's DARWIN_SYS_PTHREAD_CREATE handler) and reachable from callers.
                tsec = [s for s in mo["sects"] if s["sectname"] == "__text"][0]
                ssec = [s for s in mo["sects"] if s["sectname"] == "__stubs"][0]
                pc_idx = [idx for idx, (nm, _, _) in enumerate(imports) if nm == "_pthread_create"][0]
                pc_va = ssec["addr"] + pc_idx * 12
                raw = data[tsec["offset"] : tsec["offset"] + tsec["size"]]
                pc_call_vas = set()
                for off in range(0, len(raw), 4):
                    w = struct.unpack_from("<I", raw, off)[0]
                    if ((w >> 26) & 0x3F) in (0x05, 0x25):
                        imm = w & 0x03FFFFFF
                        if imm & 0x02000000:
                            imm -= 0x04000000
                        if tsec["addr"] + off + imm * 4 == pc_va:
                            pc_call_vas.add(tsec["addr"] + off)
                assert pc_call_vas, "no __text call/branch to _pthread_create stub"
                # Accept either a direct B/BL caller to the wrapper instruction, OR a B.cond/B/BL
                # branch landing at the start of the enclosing lbl_pcreate handler (<= 256 B before
                # the `bl _pthread_create` site inside `godel_sys`).
                callers = 0
                for off in range(0, len(raw), 4):
                    w = struct.unpack_from("<I", raw, off)[0]
                    tgt = None
                    if ((w >> 26) & 0x3F) in (0x05, 0x25):
                        imm = w & 0x03FFFFFF
                        if imm & 0x02000000:
                            imm -= 0x04000000
                        tgt = tsec["addr"] + off + imm * 4
                    elif (w & 0xFF000010) == 0x54000000:
                        imm = (w >> 5) & 0x7FFFF
                        if imm & 0x40000:
                            imm -= 0x80000
                        tgt = tsec["addr"] + off + imm * 4
                    if tgt is not None and any(0 <= (cv - tgt) <= 256 for cv in pc_call_vas):
                        callers += 1
                assert callers >= 1, "rt.thread_spawn does not reach _pthread_create handler!"
            if IS_DARWIN and ((psz == 16384 and platform.machine() == "arm64") or (psz == 4096 and platform.machine() == "x86_64")):
                run(["codesign", "--verify", "--strict", out])
                res = run([out]).stdout
                assert "MACHO_PUTS_FLUSHED" in res, f"C stdio not flushed on exit: {res!r}"
                assert "MACHO_LIVE_OK sin=1 dyn=1 mt=8064" in res, f"unexpected live output: {res!r}"

    # Negative gates: --static rejected on Darwin; external --linker=cc rejected when cross-compiling from Linux
    bad_static = run([GODEL, "build", "--static", "--target", "arm64-apple-darwin", "-o", tmp / "bad_s", tbd_src], expect_ok=False)
    assert bad_static.returncode != 0 and "--static" in bad_static.stderr
    if not IS_DARWIN:
        bad_cc = run([GODEL, "build", "--dyn", "--linker=cc", "--target", "arm64-apple-darwin", "-o", tmp / "bad_cc", tbd_src], expect_ok=False)
        assert bad_cc.returncode != 0 and "Darwin" in bad_cc.stderr
    print("  [PASS] Suite 2")


def suite3_cdylib_and_python_ctypes(tmp):
    print("[Suite 3] macOS --emit cdylib (MH_DYLIB .dylib) + .dylib reader + Python ctypes / C dlopen...")
    lib_src = tmp / "gmath.gl"
    lib_src.write_text(
        'module gmath\n'
        '@[extern_c("sin")]\n'
        'fn c_sin(x: f64) -> f64 ! FFI\n'
        '@[export_c("godel_add_alloc")]\n'
        'fn godel_add_alloc(a: i64, b: i64) -> i64 ! Alloc {\n'
        '  var xs: Vec<i64> = Vec.new()\n'
        '  for i in 0..32 { xs.push(a + b + i) }\n'
        '  xs[0] + (xs.len as i64) - 32\n'
        '}\n'
        '@[export_c("godel_sin_scaled")]\n'
        'fn godel_sin_scaled(x: f64) -> i64 ! FFI {\n'
        '  let v = c_sin(x)\n'
        '  if v > 0.99 and v < 1.01 { 1000 } else { 0 }\n'
        '}\n'
        '@[export_c("godel_narrow_u8")]\n'
        'fn godel_narrow_u8(x: u8) -> i64 = (x as i64) + 10\n'
    )
    for target, psz, pshift in [
        ("arm64-apple-darwin", 16384, 14),
        ("x86_64-apple-darwin", 4096, 12),
    ]:
        dylib_out = tmp / f"libgmath_{target}.dylib"
        py_out = tmp / f"gmath_{target}.py"
        soname = f"@rpath/libgmath_{target}.dylib"
        run([
            GODEL, "build", "--emit", "cdylib", "--target", target,
            "--soname", soname, "--rpath", "@loader_path",
            "--python", py_out, "-o", dylib_out, lib_src,
        ])
        data = dylib_out.read_bytes()
        mo = parse_macho64(data)
        assert mo["filetype"] == 6, f"expected MH_DYLIB (6), got {mo['filetype']}"
        assert all(s["name"] != "__PAGEZERO" for s in mo["segs"]), "MH_DYLIB must not have __PAGEZERO"
        assert mo["id_dylib"] == soname, f"LC_ID_DYLIB mismatch: {mo['id_dylib']}"
        assert mo["rpaths"] == ["@loader_path"]
        imports = verify_chained_fixups(data, mo, psz, is_dylib=True)
        imp_map = {nm: ord_ for nm, ord_, _ in imports}
        assert imp_map.get("_sin") == 1 and imp_map.get("_pthread_self") == 1
        exp_off, exp_sz = mo["exports_cmd"]
        exps = decode_exports_trie(data[exp_off : exp_off + exp_sz])
        for enm in ["_godel_add_alloc", "_godel_sin_scaled", "_godel_narrow_u8"]:
            assert enm in exps, f"missing export {enm} in LC_DYLD_EXPORTS_TRIE: {exps}"
        verify_codesig(data, mo, expected_execseg_flags=0, expected_page_shift=pshift)
        if psz == 16384:
            assert_zero_arm64_svc_and_tpidr(data, mo)
        assert py_out.exists() and "godel_add_alloc" in py_out.read_text()

        # Verify our pure-Gödel Mach-O `.dylib` metadata reader resolves this `.dylib`!
        caller_src = tmp / f"call_gmath_{target}.gl"
        caller_src.write_text(
            'module main\n'
            'import std.io.*\n'
            '@[extern_c("godel_add_alloc")]\n'
            'fn c_add_alloc(a: i64, b: i64) -> i64 ! FFI\n'
            'fn main() ! {IO, FFI} {\n'
            '  println(f"{c_add_alloc(20, 22)}")\n'
            '}\n'
        )
        caller_bin = tmp / f"call_gmath_{target}"
        run([
            GODEL, "build", "--target", target,
            "-L", tmp, "-l", f"gmath_{target}",
            "--rpath", str(tmp), "-o", caller_bin, caller_src,
        ])
        cdata = caller_bin.read_bytes()
        cmo = parse_macho64(cdata)
        assert soname in cmo["dylibs"], f"Mach-O .dylib reader missed LC_ID_DYLIB: {cmo['dylibs']}"
        cimps = verify_chained_fixups(cdata, cmo, psz, is_dylib=False)
        cimp_map = {nm: ord_ for nm, ord_, _ in cimps}
        assert cimp_map.get("_godel_add_alloc") == 2, f"expected 2-level ordinal 2 from .dylib reader, got {cimp_map.get('_godel_add_alloc')}"

        if IS_DARWIN and ((psz == 16384 and platform.machine() == "arm64") or (psz == 4096 and platform.machine() == "x86_64")):
            run(["codesign", "--verify", "--strict", dylib_out])
            run(["codesign", "--verify", "--strict", caller_bin])
            # 1) Execute Gödel binary dynamically linked against Gödel .dylib!
            cout = run([caller_bin]).stdout.strip()
            assert cout == "42", f"expected 42 from Gödel->.dylib call, got {cout!r}"
            # 2) Load .dylib from Python ctypes across 8 concurrent threads allocating!
            py_test = (
                f"import ctypes, concurrent.futures\n"
                f"lib = ctypes.CDLL({str(dylib_out)!r})\n"
                f"lib.godel_add_alloc.argtypes = [ctypes.c_int64, ctypes.c_int64]\n"
                f"lib.godel_add_alloc.restype = ctypes.c_int64\n"
                f"lib.godel_sin_scaled.argtypes = [ctypes.c_double]\n"
                f"lib.godel_sin_scaled.restype = ctypes.c_int64\n"
                f"lib.godel_narrow_u8.argtypes = [ctypes.c_uint64]\n"
                f"lib.godel_narrow_u8.restype = ctypes.c_int64\n"
                f"assert lib.godel_sin_scaled(1.5707963267948966) == 1000\n"
                f"assert lib.godel_narrow_u8(0xDEAD0005) == 15\n"
                f"def work(tid):\n"
                f"    for i in range(100):\n"
                f"        assert lib.godel_add_alloc(tid, i) == tid + i\n"
                f"    return 1\n"
                f"with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:\n"
                f"    assert sum(ex.map(work, range(8))) == 8\n"
                f"print('MACHO_PY_MT_OK')\n"
            )
            pres = run([sys.executable, "-c", py_test]).stdout.strip()
            assert pres == "MACHO_PY_MT_OK"
    print("  [PASS] Suite 3")


def suite4_mh_object_and_bsd_staticlib(tmp):
    print("[Suite 4] macOS --emit obj (MH_OBJECT .o) & --emit staticlib (BSD ar .a + __.SYMDEF SORTED)...")
    src = tmp / "objlib.gl"
    src.write_text(
        'module objlib\n'
        '@[export_c("godel_obj_sum")]\n'
        'fn godel_obj_sum(n: i64) -> i64 ! Alloc {\n'
        '  var xs: Vec<i64> = Vec.new()\n'
        '  var i: i64 = 0\n'
        '  while i < n decreases n - i {\n'
        '    xs.push(i + 1)\n'
        '    i = i + 1\n'
        '  }\n'
        '  var s: i64 = 0\n'
        '  for k in 0..xs.len { s = s + xs[k] }\n'
        '  s\n'
        '}\n'
    )
    for target, cputype in [
        ("arm64-apple-darwin", 0x0100000C),
        ("x86_64-apple-darwin", 0x01000007),
    ]:
        obj_out = tmp / f"objlib_{target}.o"
        ar_out = tmp / f"libobjlib_{target}.a"
        run([GODEL, "build", "--emit", "obj", "--target", target, "-o", obj_out, src])
        run([GODEL, "build", "--emit", "staticlib", "--target", target, "-o", ar_out, src])
        odata = obj_out.read_bytes()
        mo = parse_macho64(odata)
        assert mo["cputype"] == cputype and mo["filetype"] == 1, f"expected MH_OBJECT (1), got {mo['filetype']}"
        assert mo["symtab_cmd"] is not None
        symoff, nsyms, stroff, strsize = mo["symtab_cmd"]
        sym_names = []
        for si in range(nsyms):
            strx, n_type, n_sect, n_desc, n_val = struct.unpack_from("<IBBHQ", odata, symoff + si * 16)
            nul = odata.index(0, stroff + strx)
            sym_names.append((odata[stroff + strx : nul].decode("ascii"), n_type))
        assert ("_godel_obj_sum", 0x0F) in sym_names, f"missing _godel_obj_sum in {sym_names}"
        assert ("_pthread_self", 0x01) in sym_names, f"missing _pthread_self in {sym_names}"
        if cputype == 0x0100000C:
            assert_zero_arm64_svc_and_tpidr(odata, mo)

        # Verify BSD ar archive + __.SYMDEF SORTED
        adata = ar_out.read_bytes()
        assert adata[:8] == b"!<arch>\n"
        assert adata[8:13] == b"#1/16"
        assert adata[68:84] == b"__.SYMDEF SORTED"
        ranlib_sz = struct.unpack_from("<I", adata, 84)[0]
        assert ranlib_sz >= 8
        assert b"_godel_obj_sum\x00" in adata[84 : 84 + ranlib_sz + 128]

        if IS_DARWIN and ((cputype == 0x0100000C and platform.machine() == "arm64") or (cputype == 0x01000007 and platform.machine() == "x86_64")):
            c_host = tmp / "c_host.c"
            c_host.write_text(
                "#include <pthread.h>\n"
                "#include <stdint.h>\n"
                "#include <stdio.h>\n"
                "extern int64_t godel_obj_sum(int64_t n);\n"
                "static void* worker(void* p) {\n"
                "  int64_t n = (int64_t)(intptr_t)p;\n"
                "  for (int i = 0; i < 40; i++) {\n"
                "    if (godel_obj_sum(n) != n * (n + 1) / 2) return (void*)1;\n"
                "  }\n"
                "  return NULL;\n"
                "}\n"
                "int main(void) {\n"
                "  pthread_t ts[8];\n"
                "  for (int i = 0; i < 8; i++) pthread_create(&ts[i], NULL, worker, (void*)(intptr_t)(20 + i));\n"
                "  for (int i = 0; i < 8; i++) {\n"
                "    void* r = NULL; pthread_join(ts[i], &r);\n"
                "    if (r != NULL) return 1;\n"
                "  }\n"
                "  printf(\"MACHO_CLANG_MT_OK %lld\\n\", (long long)godel_obj_sum(100));\n"
                "  return 0;\n"
                "}\n"
            )
            bin_o = tmp / f"c_link_o_{target}"
            bin_a = tmp / f"c_link_a_{target}"
            run(["clang", c_host, obj_out, "-lpthread", "-o", bin_o])
            run(["clang", c_host, ar_out, "-lpthread", "-o", bin_a])
            assert run([bin_o]).stdout.strip() == "MACHO_CLANG_MT_OK 5050"
            assert run([bin_a]).stdout.strip() == "MACHO_CLANG_MT_OK 5050"
    print("  [PASS] Suite 4")


def suite5_review_regressions(tmp):
    print("[Suite 5] Review regressions (AtomicU64/tcb_self, unlisted libSystem, Region+libc, leading _, multi-rpath, arch .tbd, >240 libs)...")
    # 1. P1 #2 (unlisted libSystem `getuid` + -framework CoreFoundation) & P2 #5 (repeated --rpath)
    uid_src = tmp / "uid_fw.gl"
    uid_src.write_text(
        'module main\n'
        'import std.io.*\n'
        '@[extern_c("getuid")]\n'
        'fn c_getuid() -> u32 ! FFI\n'
        'fn main() ! {IO, FFI} {\n'
        '  println(f"UID_OK {c_getuid()}")\n'
        '}\n'
    )
    for target, psz, pshift in [
        ("arm64-apple-darwin", 16384, 14),
        ("x86_64-apple-darwin", 4096, 12),
    ]:
        out = tmp / f"uid_fw_{target}"
        run([
            GODEL, "build", "--target", target,
            "-framework", "CoreFoundation",
            "--rpath", "/opt/one", "--rpath", "/opt/two",
            "-o", out, uid_src,
        ])
        data = out.read_bytes()
        mo = parse_macho64(data)
        assert mo["rpaths"] == ["/opt/one", "/opt/two"], f"expected separate LC_RPATHs, got {mo['rpaths']}"
        imps = verify_chained_fixups(data, mo, psz, is_dylib=False)
        imp_map = {nm: ord_ for nm, ord_, _ in imps}
        assert imp_map.get("_getuid") in (1, 0xFE), f"_getuid must not bind to CoreFoundation (2), got {imp_map.get('_getuid')}"
        if imp_map.get("_getuid") == 0xFE:
            assert (mo["flags"] & 0x80) == 0, "MH_TWOLEVEL must be cleared when using flat lookup"
        verify_codesig(data, mo, expected_execseg_flags=1, expected_page_shift=pshift)
        if IS_DARWIN and ((psz == 16384 and platform.machine() == "arm64") or (psz == 4096 and platform.machine() == "x86_64")):
            run(["codesign", "--verify", "--strict", out])
            uout = run([out]).stdout.strip()
            assert uout.startswith("UID_OK "), f"unexpected getuid output: {uout!r}"

    # 2. P2 #4: leading underscores in raw C names (`_dep`, `_exit`, `_api`)
    us_src = tmp / "uscore.gl"
    us_src.write_text(
        'module uscore\n'
        '@[extern_c("_dep")]\n'
        'fn c_u_dep(x: i64) -> i64 ! FFI\n'
        '@[extern_c("_exit")]\n'
        'fn c_raw_exit(code: i32) ! FFI\n'
        '@[export_c("_api")]\n'
        'fn godel_u_api(x: i64) -> i64 ! FFI {\n'
        '  if x < 0 { c_raw_exit(1) }\n'
        '  c_u_dep(x) + 1\n'
        '}\n'
    )
    for target, psz in [("arm64-apple-darwin", 16384), ("x86_64-apple-darwin", 4096)]:
        dy_out = tmp / f"libuscore_{target}.dylib"
        obj_out = tmp / f"uscore_{target}.o"
        run([GODEL, "build", "--emit", "cdylib", "--target", target, "-o", dy_out, us_src])
        run([GODEL, "build", "--emit", "obj", "--target", target, "-o", obj_out, us_src])
        ddata = dy_out.read_bytes()
        dmo = parse_macho64(ddata)
        imps = verify_chained_fixups(ddata, dmo, psz, is_dylib=True)
        imp_names = [nm for nm, _, _ in imps]
        assert "__dep" in imp_names, f"expected __dep in {imp_names}"
        assert "__exit" in imp_names and "_exit" in imp_names, f"expected distinct _exit & __exit in {imp_names}"
        eoff, esz = dmo["exports_cmd"]
        exps = decode_exports_trie(ddata[eoff : eoff + esz])
        assert "__api" in exps, f"expected __api in exports trie {exps}"
        odata = obj_out.read_bytes()
        omo = parse_macho64(odata)
        symoff, nsyms, stroff, _ = omo["symtab_cmd"]
        onames = []
        for si in range(nsyms):
            strx, n_type, _, _, _ = struct.unpack_from("<IBBHQ", odata, symoff + si * 16)
            nul = odata.index(0, stroff + strx)
            onames.append((odata[stroff + strx : nul].decode("ascii"), n_type))
        assert ("__api", 0x0F) in onames and ("__dep", 0x01) in onames and ("__exit", 0x01) in onames

    # 3. P2 #6: arch-incompatible .tbd in first -L dir skipped in favor of matching arch in second -L dir
    xonly = tmp / "tbd_xonly"
    armdir = tmp / "tbd_arm"
    xonly.mkdir()
    armdir.mkdir()
    (xonly / "libarchtest.tbd").write_text(
        "--- !tapi-tbd\n"
        "tbd-version: 4\n"
        "targets: [ x86_64-macos ]\n"
        "install-name: '@rpath/libwrong_x64.dylib'\n"
        "exports:\n"
        "  - targets: [ x86_64-macos ]\n"
        "    symbols: [ _arch_fn ]\n"
        "...\n"
    )
    (armdir / "libarchtest.tbd").write_text(
        "--- !tapi-tbd\n"
        "tbd-version: 4\n"
        "targets: [ arm64-macos ]\n"
        "install-name: '@rpath/libright_arm64.dylib'\n"
        "exports:\n"
        "  - targets: [ arm64-macos ]\n"
        "    symbols: [ _arch_fn ]\n"
        "...\n"
    )
    arch_src = tmp / "arch_tbd.gl"
    arch_src.write_text(
        'module main\n'
        'import std.io.*\n'
        '@[extern_c("arch_fn")]\n'
        'fn arch_fn() -> i64 ! FFI\n'
        'fn main() ! {IO, FFI} { println(f"{arch_fn()}") }\n'
    )
    arch_bin = tmp / "arch_tbd_arm64"
    run([GODEL, "build", "--target", "arm64-apple-darwin", "-L", xonly, "-L", armdir, "-l", "archtest", "-o", arch_bin, arch_src])
    amo = parse_macho64(arch_bin.read_bytes())
    assert "@rpath/libright_arm64.dylib" in amo["dylibs"], f"wrong arch .tbd chosen: {amo['dylibs']}"
    assert "@rpath/libwrong_x64.dylib" not in amo["dylibs"]

    # 4. P2 #7: >240 LC_LOAD_DYLIB dependencies rejected fail-closed
    many_libs = []
    for k in range(241):
        many_libs.extend(["-l", f"fake_dep_{k}"])
    bad_241 = run([GODEL, "build", "--target", "arm64-apple-darwin", *many_libs, "-o", tmp / "bad_241", arch_src], expect_ok=False)
    assert bad_241.returncode != 0 and "240" in bad_241.stderr

    # 5. P1 #1 (AtomicU64.store_shared + tcb_self != 0) & P2 #3 (Region.checked + --allocator=libc)
    atom_reg_src = tmp / "atom_reg.gl"
    atom_reg_src.write_text(
        'module main\n'
        'import std.io.*\n'
        'import std.sync.*\n'
        'import std.region.*\n'
        '@[extern_c("getpid")]\n'
        'fn c_getpid() -> i32 ! FFI\n'
        'fn main() ! {IO, Alloc, FFI} {\n'
        '  let _ = c_getpid()\n'
        '  let a = AtomicU64.new(0)\n'
        '  a.store_shared(42)\n'
        '  let av = a.load()\n'
        '  var block: Vec<u8> = Vec.filled(65536, 0)\n'
        '  let base = slice_ptr(block[..])\n'
        '  let cb_sum = Region.checked(&block[..], () => {\n'
        '    let tmp: Vec<u8> = Vec.filled(2048, 7)\n'
        '    tmp[0] as u64 +% tmp.len as u64\n'
        '  })\n'
        '  var inside: i64 = 0\n'
        '  with Region.checked(&block[..]) {\n'
        '    var xs: Vec<u64> = Vec.with_capacity(16)\n'
        '    xs.push(99)\n'
        '    let p = slice_ptr(xs[..])\n'
        '    if p >= base and p < base +% 65536 { inside = 1 }\n'
        '  }\n'
        '  println(f"ATOM_REG_OK atom={av} reg={inside} cb={cb_sum}")\n'
        '}\n'
    )
    for extra, tag in [([], "slab"), (["--allocator=libc"], "libc")]:
        out = tmp / f"atom_reg_{tag}"
        run([GODEL, "build", "--target", "arm64-apple-darwin", *extra, "-o", out, atom_reg_src])
        data = out.read_bytes()
        mo = parse_macho64(data)
        verify_chained_fixups(data, mo, 16384, is_dylib=False)
        verify_codesig(data, mo, expected_execseg_flags=1, expected_page_shift=14)
        if IS_DARWIN and platform.machine() == "arm64":
            run(["codesign", "--verify", "--strict", out])
            res = run([out]).stdout.strip()
            assert res == "ATOM_REG_OK atom=42 reg=1 cb=2055", f"({tag}) unexpected output: {res!r}"
    print("  [PASS] Suite 5")


def verify_eh_frame(data, mo, is_x64, required_vas=None):
    eh_sects = [s for s in mo["sects"] if s["segname"] == "__TEXT" and s["sectname"] == "__eh_frame"]
    assert len(eh_sects) == 1, f"expected __TEXT,__eh_frame section, got {eh_sects}"
    eh_s = eh_sects[0]
    assert eh_s["align"] == 3, f"expected __eh_frame align=3 (8B), got {eh_s['align']}"
    assert eh_s["flags"] == 0x6800000B, f"expected __eh_frame flags 0x6800000B, got {hex(eh_s['flags'])}"
    assert eh_s["size"] >= 28, f"__eh_frame too small: {eh_s['size']}"
    text_s = [s for s in mo["sects"] if s["segname"] == "__TEXT" and s["sectname"] == "__text"][0]
    eh = data[eh_s["offset"] : eh_s["offset"] + eh_s["size"]]
    # Decode CIE at offset 0
    cie_len, cie_id = struct.unpack_from("<2I", eh, 0)
    assert cie_len >= 12 and (cie_len + 4) % 8 == 0, f"bad CIE length {cie_len}"
    assert cie_id == 0, f"expected CIE_id=0, got {cie_id}"
    assert eh[8] == 1, f"expected CIE version 1, got {eh[8]}"
    assert eh[9:12] == b"zR\x00", f"expected zR augmentation, got {eh[9:12]!r}"
    assert eh[12] == (1 if is_x64 else 4), f"bad code_align {eh[12]}"
    assert eh[13] == 0x78, f"bad data_align {hex(eh[13])}"
    assert eh[14] == (16 if is_x64 else 30), f"bad ret_reg {eh[14]}"
    assert eh[15] == 1 and eh[16] == 0x1B, f"expected zR FDE encoding 0x1b, got {eh[15:17]!r}"
    # Walk FDEs until 0 terminator
    pos = 4 + cie_len
    fdes = []
    while pos + 4 <= len(eh):
        fde_len = struct.unpack_from("<I", eh, pos)[0]
        if fde_len == 0:
            assert mo["filetype"] != 1, "MH_OBJECT __eh_frame must not contain trailing 0 terminator (ld64 rejects as empty CIE)"
            assert pos + 4 == len(eh), f"trailing bytes after eh_frame terminator at {pos + 4} != {len(eh)}"
            break
        assert (fde_len + 4) % 8 == 0, f"unaligned FDE length {fde_len} at {pos}"
        cie_ptr = struct.unpack_from("<I", eh, pos + 4)[0]
        assert cie_ptr == pos + 4, f"FDE cie_ptr {cie_ptr} != {pos + 4}"
        pc_rel = struct.unpack_from("<i", eh, pos + 8)[0]
        pc_range = struct.unpack_from("<I", eh, pos + 12)[0]
        fde_va = eh_s["addr"] + pos + 8 + pc_rel
        assert text_s["addr"] <= fde_va and fde_va + pc_range <= text_s["addr"] + text_s["size"], (
            f"FDE [{hex(fde_va)}..{hex(fde_va + pc_range)}) outside __text [{hex(text_s['addr'])}..{hex(text_s['addr'] + text_s['size'])})"
        )
        assert pc_range > 0
        fdes.append((fde_va, fde_va + pc_range))
        pos += 4 + fde_len
    assert len(fdes) >= 2, f"expected >= 2 FDEs in __TEXT,__eh_frame, got {len(fdes)}"
    if required_vas:
        for name, va in required_vas.items():
            covered = any(lo <= va < hi for lo, hi in fdes)
            assert covered, f"exported symbol {name} ({hex(va)}) not covered by any __eh_frame FDE"
    return fdes


def parse_macho_relocs(data, mo):
    text_s = [s for s in mo["sects"] if s["segname"] == "__TEXT" and s["sectname"] == "__text"][0]
    symoff, nsyms, stroff, _ = mo["symtab_cmd"]
    sym_names = []
    for si in range(nsyms):
        strx, n_type, n_sect, _, n_val = struct.unpack_from("<IBBHQ", data, symoff + si * 16)
        nul = data.index(0, stroff + strx)
        sym_names.append((data[stroff + strx : nul].decode("ascii"), n_type, n_sect, n_val))
    rels = []
    for ri in range(text_s["nreloc"]):
        r_addr, packed = struct.unpack_from("<2I", data, text_s["reloff"] + ri * 8)
        r_sym = packed & 0x00FFFFFF
        r_pcrel = (packed >> 24) & 1
        r_len = (packed >> 25) & 3
        r_extern = (packed >> 27) & 1
        r_type = (packed >> 28) & 0xF
        sname = sym_names[r_sym][0] if r_sym < len(sym_names) else f"#{r_sym}"
        rels.append((r_addr, sname, r_pcrel, r_len, r_extern, r_type))
    return sym_names, rels


def suite6_cabi_variadic_global_ehframe_umbrella_tbd(tmp):
    print("[Suite 6] C-ABI structs/HFAs/12-arg, Darwin variadics, @[extern_c_global] GOT, __eh_frame, & multi-doc .tbd v4...")
    # 1. Complete C-ABI dynamic executable (structs, HFAs, sret, 12-arg overflow, snprintf variadic, extern_c_global)
    cabi_exec_src = tmp / "cabi_mac_exec.gl"
    cabi_exec_src.write_text(
        'module main\n'
        'import std.io.*\n'
        'import std.sync.*\n'
        'import std.dynlib.*\n'
        '@[repr(C)]\n'
        'struct Pair: Data { a: i64, b: i64 }\n'
        '@[repr(C)]\n'
        'struct Vec4f: Data { x: f32, y: f32, z: f32, w: f32 }\n'
        '@[repr(C)]\n'
        'struct Vec4d: Data { x: f64, y: f64, z: f64, w: f64 }\n'
        '@[repr(C)]\n'
        'struct BigStruct: Data { f0: i64, f1: i64, f2: i64, f3: i64 }\n'
        '@[repr(C)]\n'
        'struct OctU64: Data { f0: u64, f1: u64, f2: u64, f3: u64, f4: u64, f5: u64, f6: u64, f7: u64 }\n'
        '@[extern_c("c_sum12")]\n'
        'fn c_sum12(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64, a10: i64, a11: i64) -> i64 ! FFI\n'
        '@[extern_c("c_pair_add")]\n'
        'fn c_pair_add(a: Pair, b: Pair) -> Pair ! FFI\n'
        '@[extern_c("c_vec4f_add")]\n'
        'fn c_vec4f_add(a: Vec4f, b: Vec4f) -> Vec4f ! FFI\n'
        '@[extern_c("c_vec4d_add")]\n'
        'fn c_vec4d_add(a: Vec4d, b: Vec4d) -> Vec4d ! FFI\n'
        '@[extern_c("c_big_add")]\n'
        'fn c_big_add(a: BigStruct, b: BigStruct) -> BigStruct ! FFI\n'
        '@[extern_c("c_ret_oct")]\n'
        'fn c_ret_oct(base: u64) -> OctU64 ! FFI\n'
        '@[extern_c_variadic("snprintf")]\n'
        'fn c_snprintf_sdf(buf: u64, n: usize, fmt: u64, s: u64, iv: i32, fv: f64) -> i32 ! FFI\n'
        '@[extern_c_global("c_shared_counter")]\n'
        'fn c_counter_addr() -> u64 ! FFI\n'
        'fn main() ! {IO, Alloc, FFI} {\n'
        '  let s12 = c_sum12(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)\n'
        '  let p = c_pair_add({ a: 10, b: 20 }, { a: 3, b: 4 })\n'
        '  let v4f = c_vec4f_add({ x: 1.0, y: 2.0, z: 3.0, w: 4.0 }, { x: 0.5, y: 0.5, z: 0.5, w: 0.5 })\n'
        '  let v4d = c_vec4d_add({ x: 1.5, y: 2.5, z: 3.5, w: 4.5 }, { x: 10.0, y: 20.0, z: 30.0, w: 40.0 })\n'
        '  let bg = c_big_add({ f0: 1, f1: 2, f2: 3, f3: 4 }, { f0: 10, f1: 20, f2: 30, f3: 40 })\n'
        '  let oct = c_ret_oct(100)\n'
        '  let cptr = c_counter_addr()\n'
        '  let old_c = ffi_read_u64(cptr)\n'
        '  ffi_write_u64(cptr, old_c +% 7)\n'
        '  let new_c = ffi_read_u64(cptr)\n'
        '  var buf: Vec<u8> = Vec.filled(64, 0)\n'
        '  let fmt = b"%s:%d:%.2f\\0"\n'
        '  let tag = b"macos\\0"\n'
        '  let n = c_snprintf_sdf(slice_mut_ptr(&buf[..]), 64, slice_ptr(fmt[..]), slice_ptr(tag[..]), 42, 3.25)\n'
        '  let v4f_ok: i64 = if v4f.x > 1.4 and v4f.w > 4.4 { 1 } else { 0 }\n'
        '  let v4d_ok: i64 = if v4d.x > 11.4 and v4d.w > 44.4 { 1 } else { 0 }\n'
        '  let oct_sum = oct.f0 +% oct.f7\n'
        '  print(f"CABI_MAC_OK s12={s12} p={p.a + p.b} v4f={v4f_ok} v4d={v4d_ok} bg={bg.f0 + bg.f3} oct={oct_sum} cnt={new_c} fmt=")\n'
        '  let lim: usize = if n > 0 and (n as usize) < buf.len { n as usize } else { 0 }\n'
        '  for i in 0..lim { print_byte(buf[i]) }\n'
        '  print_byte(10)\n'
        '}\n'
    )
    cabi_tbd_dir = tmp / "cabi_tbd"
    cabi_tbd_dir.mkdir()
    (cabi_tbd_dir / "libcabi_mac.tbd").write_text(
        "--- !tapi-tbd\n"
        "tbd-version: 4\n"
        "targets: [ arm64-macos, x86_64-macos ]\n"
        "install-name: '@rpath/libcabi_mac.dylib'\n"
        "exports:\n"
        "  - targets: [ arm64-macos, x86_64-macos ]\n"
        "    symbols: [ _c_sum12, _c_pair_add, _c_vec4f_add, _c_vec4d_add, _c_big_add, _c_ret_oct, _c_shared_counter ]\n"
        "...\n"
    )

    for target, is_x64, psz, pshift in [
        ("arm64-apple-darwin", False, 16384, 14),
        ("x86_64-apple-darwin", True, 4096, 12),
    ]:
        out = tmp / f"cabi_exec_{target}"
        run([
            GODEL, "build", "--target", target,
            "-L", cabi_tbd_dir, "-l", "cabi_mac",
            "--rpath", str(tmp), "-o", out, cabi_exec_src,
        ])
        data = out.read_bytes()
        mo = parse_macho64(data)
        imps = verify_chained_fixups(data, mo, psz, is_dylib=False)
        imp_map = {nm: ord_ for nm, ord_, _ in imps}
        assert imp_map.get("_snprintf") == 1, f"_snprintf ordinal={imp_map.get('_snprintf')}"
        assert imp_map.get("_c_shared_counter") == 2, f"_c_shared_counter ordinal={imp_map.get('_c_shared_counter')}"
        assert imp_map.get("_c_sum12") == 2 and imp_map.get("_c_big_add") == 2
        verify_codesig(data, mo, expected_execseg_flags=1, expected_page_shift=pshift)
        verify_eh_frame(data, mo, is_x64)

        text_s = [s for s in mo["sects"] if s["sectname"] == "__text"][0]
        stubs_s = [s for s in mo["sects"] if s["sectname"] == "__stubs"][0]
        got_s = [s for s in mo["sects"] if s["sectname"] == "__got"][0]
        raw = data[text_s["offset"] : text_s["offset"] + text_s["size"]]
        cnt_idx = [idx for idx, (nm, _, _) in enumerate(imps) if nm == "_c_shared_counter"][0]
        cnt_got_va = got_s["addr"] + cnt_idx * 8
        snp_idx = [idx for idx, (nm, _, _) in enumerate(imps) if nm == "_snprintf"][0]

        if not is_x64:
            assert_zero_arm64_svc_and_tpidr(data, mo)
            # Verify @[extern_c_global] stub: adrp x0, page; ldr x0, [x0, #lo12]; ret -> cnt_got_va
            found_got_load = False
            for off in range(0, len(raw) - 8, 4):
                w0, w1, w2 = struct.unpack_from("<3I", raw, off)
                if (w0 & 0x9F00001F) == 0x90000000 and (w1 & 0xFFC003FF) == 0xF9400000 and w2 == 0xD65F03C0:
                    immlo = (w0 >> 29) & 3
                    immhi = (w0 >> 5) & 0x7FFFF
                    dp = (immhi << 2) | immlo
                    if dp & (1 << 20):
                        dp -= 1 << 21
                    pc_va = text_s["addr"] + off
                    lo12 = ((w1 >> 10) & 0xFFF) << 3
                    tgt = ((pc_va & ~0xFFF) + (dp << 12)) + lo12
                    if tgt == cnt_got_va:
                        found_got_load = True
                        break
            assert found_got_load, f"ARM64 @[extern_c_global] GOT load to {hex(cnt_got_va)} not found in __text"

            # Verify Apple Silicon ARM64 variadic snprintf thunk stores 3 variadic args to [sp,#0], [sp,#8], [sp,#16]
            snp_stub_va = stubs_s["addr"] + snp_idx * 12
            found_var_thunk = False
            for off in range(0, len(raw), 4):
                w = struct.unpack_from("<I", raw, off)[0]
                if (w >> 26) == 0x25:  # BL imm26
                    imm = w & 0x03FFFFFF
                    if imm & 0x02000000:
                        imm -= 0x04000000
                    if text_s["addr"] + off + imm * 4 == snp_stub_va:
                        win_start = max(0, off - 400)
                        win_words = set(struct.unpack_from(f"<{(off - win_start) // 4}I", raw, win_start))
                        # str x9, [sp, #0] = 0xF90003E9; str x9, [sp, #8] = 0xF90007E9; str d16, [sp, #16] = 0xFD000BF0
                        if {0xF90003E9, 0xF90007E9, 0xFD000BF0}.issubset(win_words):
                            found_var_thunk = True
                            break
            assert found_var_thunk, "ARM64 Darwin variadic snprintf stack-slot stores ([sp,#0/#8/#16]) not found before bl _snprintf"
        else:
            assert_zero_x64_syscall(data, mo)
            # Verify x86_64 @[extern_c_global] stub: 48 8B 05 <disp32> C3 -> cnt_got_va
            found_got_load = False
            idx_pos = 0
            while True:
                p = raw.find(b"\x48\x8b\x05", idx_pos)
                if p < 0 or p + 8 > len(raw):
                    break
                if raw[p + 7] == 0xC3:
                    disp = struct.unpack_from("<i", raw, p + 3)[0]
                    next_va = text_s["addr"] + p + 7
                    if next_va + disp == cnt_got_va:
                        found_got_load = True
                        break
                idx_pos = p + 1
            assert found_got_load, f"x86_64 @[extern_c_global] mov rax,[rip+disp32] to {hex(cnt_got_va)} not found"

            # Verify x86_64 variadic snprintf sets eax=1 (B8 01 00 00 00) immediately before call _snprintf stub
            snp_stub_va = stubs_s["addr"] + snp_idx * 6
            found_al1 = False
            for off in range(5, len(raw) - 5):
                if raw[off] == 0xE8:
                    disp = struct.unpack_from("<i", raw, off + 1)[0]
                    if text_s["addr"] + off + 5 + disp == snp_stub_va:
                        if raw[off - 5 : off] == b"\xb8\x01\x00\x00\x00":
                            found_al1 = True
                            break
            assert found_al1, "x86_64 variadic snprintf missing `mov eax, 1` before call _snprintf"

    # 2. C-ABI exports + extern_c_global + __eh_frame in --emit cdylib, --emit obj, --emit staticlib
    cabi_lib_src = tmp / "cabi_mac_lib.gl"
    cabi_lib_src.write_text(
        'module cabi_mac_lib\n'
        'import std.dynlib.*\n'
        '@[repr(C)]\n'
        'struct Pair: Data { a: i64, b: i64 }\n'
        '@[repr(C)]\n'
        'struct Vec4f: Data { x: f32, y: f32, z: f32, w: f32 }\n'
        '@[repr(C)]\n'
        'struct BigStruct: Data { f0: i64, f1: i64, f2: i64, f3: i64 }\n'
        '@[extern_c_global("c_shared_counter")]\n'
        'fn c_counter_addr() -> u64 ! FFI\n'
        '@[extern_c("__godel_dyn_call1")]\n'
        'fn dyn_call1(fp: u64, x: i64) -> i64 ! FFI\n'
        '@[export_c("godel_sum12")]\n'
        'fn godel_sum12(a0: i64, a1: i64, a2: i64, a3: i64, a4: i64, a5: i64, a6: i64, a7: i64, a8: i64, a9: i64, a10: i64, a11: i64) -> i64 {\n'
        '  a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11\n'
        '}\n'
        '@[export_c("godel_pair_swap")]\n'
        'fn godel_pair_swap(p: Pair) -> Pair = { a: p.b + 1, b: p.a + 2 }\n'
        '@[export_c("godel_vec4f_scale")]\n'
        'fn godel_vec4f_scale(v: Vec4f, s: f32) -> Vec4f = { x: v.x * s, y: v.y * s, z: v.z * s, w: v.w * s }\n'
        '@[export_c("godel_big_inc")]\n'
        'fn godel_big_inc(b: BigStruct) -> BigStruct = { f0: b.f0 + 1, f1: b.f1 + 2, f2: b.f2 + 3, f3: b.f3 + 4 }\n'
        '@[export_c("godel_read_counter")]\n'
        'fn godel_read_counter() -> u64 ! FFI = ffi_read_u64(c_counter_addr())\n'
        '@[export_c("godel_call_cb")]\n'
        'fn godel_call_cb(fp: u64, x: i64) -> i64 ! FFI = dyn_call1(fp, x) + 1\n'
    )
    for target, is_x64, psz, pshift in [
        ("arm64-apple-darwin", False, 16384, 14),
        ("x86_64-apple-darwin", True, 4096, 12),
    ]:
        dy_out = tmp / f"libcabi_mac_lib_{target}.dylib"
        obj_out = tmp / f"cabi_mac_lib_{target}.o"
        ar_out = tmp / f"libcabi_mac_lib_{target}.a"
        run([GODEL, "build", "--emit", "cdylib", "--target", target, "-o", dy_out, cabi_lib_src])
        run([GODEL, "build", "--emit", "obj", "--target", target, "-o", obj_out, cabi_lib_src])
        run([GODEL, "build", "--emit", "staticlib", "--target", target, "-o", ar_out, cabi_lib_src])

        # Verify cdylib exports + __eh_frame + chained fixups
        dy_data = dy_out.read_bytes()
        dy_mo = parse_macho64(dy_data)
        verify_chained_fixups(dy_data, dy_mo, psz, is_dylib=True)
        verify_codesig(dy_data, dy_mo, expected_execseg_flags=0, expected_page_shift=pshift)
        eoff, esz = dy_mo["exports_cmd"]
        exps = decode_exports_trie(dy_data[eoff : eoff + esz])
        req_vas = {}
        for nm in ["_godel_sum12", "_godel_pair_swap", "_godel_vec4f_scale", "_godel_big_inc", "_godel_read_counter", "_godel_call_cb"]:
            assert nm in exps, f"missing export {nm} in cdylib"
            req_vas[nm] = exps[nm][1]
        verify_eh_frame(dy_data, dy_mo, is_x64, required_vas=req_vas)

        # Verify MH_OBJECT relocs (GOT_LOAD) + __eh_frame
        obj_data = obj_out.read_bytes()
        obj_mo = parse_macho64(obj_data)
        assert obj_mo["filetype"] == 1
        sym_names, rels = parse_macho_relocs(obj_data, obj_mo)
        obj_req_vas = {nm: val for nm, ntype, _, val in sym_names if nm in req_vas and ntype == 0x0F}
        assert len(obj_req_vas) == len(req_vas), f"missing exported symbols in .o: {obj_req_vas}"
        verify_eh_frame(obj_data, obj_mo, is_x64, required_vas=obj_req_vas)
        if not is_x64:
            got_p21 = [r for r in rels if r[1] == "_c_shared_counter" and r[5] == 5 and r[2] == 1]
            got_p12 = [r for r in rels if r[1] == "_c_shared_counter" and r[5] == 6 and r[2] == 0]
            assert got_p21 and got_p12, f"missing ARM64 GOT_LOAD relocs for _c_shared_counter: {rels}"
        else:
            got_ld = [r for r in rels if r[1] == "_c_shared_counter" and r[5] == 3 and r[2] == 1]
            assert got_ld, f"missing X86_64_RELOC_GOT_LOAD for _c_shared_counter: {rels}"

        # Verify BSD archive contains exported symbols
        ar_data = ar_out.read_bytes()
        assert ar_data[:8] == b"!<arch>\n" and b"_godel_big_inc\x00" in ar_data

    # 3. Multi-document Apple .tbd v4 umbrella sub-library resolution
    umb_dir = tmp / "sdk_umbrella"
    umb_dir.mkdir()
    (umb_dir / "libSystem.B.tbd").write_text(
        "--- !tapi-tbd\n"
        "tbd-version:     4\n"
        "targets:         [ x86_64-macos, arm64-macos, arm64e-macos ]\n"
        "install-name:    '/usr/lib/libSystem.B.dylib'\n"
        "reexported-libraries:\n"
        "  - targets:         [ x86_64-macos, arm64-macos, arm64e-macos ]\n"
        "    libraries:       [ '/usr/lib/system/libsystem_c.dylib', '/usr/lib/system/libsystem_m.dylib' ]\n"
        "exports:\n"
        "  - targets:         [ x86_64-macos, arm64-macos, arm64e-macos ]\n"
        "    symbols:         [ _libSystem_initializer ]\n"
        "--- !tapi-tbd\n"
        "tbd-version:     4\n"
        "targets:         [ x86_64-macos, arm64-macos, arm64e-macos ]\n"
        "install-name:    '/usr/lib/system/libsystem_c.dylib'\n"
        "exports:\n"
        "  - targets:         [ x86_64-macos, arm64-macos, arm64e-macos ]\n"
        "    symbols:         [ _getuid, _snprintf, _environ ]\n"
        "--- !tapi-tbd\n"
        "tbd-version:     4\n"
        "targets:         [ x86_64-macos ]\n"
        "install-name:    '/usr/lib/system/libsystem_x86_only.dylib'\n"
        "exports:\n"
        "  - targets:         [ x86_64-macos ]\n"
        "    symbols:         [ _x86_only_subsym ]\n"
        "--- !tapi-tbd\n"
        "tbd-version:     4\n"
        "targets:         [ x86_64-macos, arm64-macos ]\n"
        "install-name:    '/usr/lib/system/libsystem_m.dylib'\n"
        "exports:\n"
        "  - targets:         [ x86_64-macos, arm64-macos ]\n"
        "    symbols:         [ _hypot,\n"
        "                       _atan2 ]\n"
        "...\n"
    )
    (umb_dir / "libextra.tbd").write_text(
        "--- !tapi-tbd\n"
        "tbd-version: 4\n"
        "targets: [ arm64-macos, x86_64-macos ]\n"
        "install-name: '@rpath/libextra.1.dylib'\n"
        "exports:\n"
        "  - targets: [ arm64-macos, x86_64-macos ]\n"
        "    symbols: [ _extra_fn ]\n"
        "...\n"
    )
    umb_src = tmp / "use_umbrella.gl"
    umb_src.write_text(
        'module main\n'
        'import std.io.*\n'
        '@[extern_c("getuid")] fn c_getuid() -> u32 ! FFI\n'
        '@[extern_c("hypot")] fn c_hypot(x: f64, y: f64) -> f64 ! FFI\n'
        '@[extern_c_global("environ")] fn c_environ_addr() -> u64 ! FFI\n'
        '@[extern_c("extra_fn")] fn c_extra_fn(x: i64) -> i64 ! FFI\n'
        'fn main() ! {IO, FFI} {\n'
        '  let u = c_getuid()\n'
        '  let h = c_hypot(3.0, 4.0)\n'
        '  let e = c_environ_addr()\n'
        '  let x = c_extra_fn(u as i64)\n'
        '  println(f"{x} {h} {e}")\n'
        '}\n'
    )
    for target, psz in [("arm64-apple-darwin", 16384), ("x86_64-apple-darwin", 4096)]:
        u_bin = tmp / f"use_umb_{target}"
        run([GODEL, "build", "--target", target, "-L", umb_dir, "-l", "extra", "-o", u_bin, umb_src])
        udata = u_bin.read_bytes()
        umo = parse_macho64(udata)
        assert umo["dylibs"] == ["/usr/lib/libSystem.B.dylib", "@rpath/libextra.1.dylib"], f"unexpected dylibs: {umo['dylibs']}"
        uimps = verify_chained_fixups(udata, umo, psz, is_dylib=False)
        umap = {nm: ord_ for nm, ord_, _ in uimps}
        for sym in ["_getuid", "_hypot", "_environ"]:
            assert umap.get(sym) == 1, f"umbrella sub-doc symbol {sym} expected ordinal 1, got {umap.get(sym)}"
        assert umap.get("_extra_fn") == 2
        assert (umo["flags"] & 0x80) != 0, "MH_TWOLEVEL must stay set when all libSystem sub-doc symbols resolve!"

    # Verify per-sub-document arch filtering (_x86_only_subsym is ONLY in the x86_64-macos sub-document)
    xsub_src = tmp / "use_x86_sub.gl"
    xsub_src.write_text(
        'module main\n'
        'import std.io.*\n'
        '@[extern_c("x86_only_subsym")] fn c_xsub() -> i64 ! FFI\n'
        '@[extern_c("extra_fn")] fn c_extra_fn(x: i64) -> i64 ! FFI\n'
        'fn main() ! {IO, FFI} { println(f"{c_extra_fn(c_xsub())}") }\n'
    )
    xsub_x64 = tmp / "xsub_x64"
    xsub_a64 = tmp / "xsub_a64"
    run([GODEL, "build", "--target", "x86_64-apple-darwin", "-L", umb_dir, "-l", "extra", "-o", xsub_x64, xsub_src])
    run([GODEL, "build", "--target", "arm64-apple-darwin", "-L", umb_dir, "-l", "extra", "-o", xsub_a64, xsub_src])
    x64_mo = parse_macho64(xsub_x64.read_bytes())
    x64_map = {nm: ord_ for nm, ord_, _ in verify_chained_fixups(xsub_x64.read_bytes(), x64_mo, 4096, is_dylib=False)}
    assert x64_map.get("_x86_only_subsym") == 1 and (x64_mo["flags"] & 0x80) != 0
    a64_mo = parse_macho64(xsub_a64.read_bytes())
    a64_map = {nm: ord_ for nm, ord_, _ in verify_chained_fixups(xsub_a64.read_bytes(), a64_mo, 16384, is_dylib=False)}
    assert a64_map.get("_x86_only_subsym") == 0xFE and (a64_mo["flags"] & 0x80) == 0

    # 4. Native macOS execution checks (gated on IS_DARWIN)
    if IS_DARWIN:
        native_target = "arm64-apple-darwin" if platform.machine() == "arm64" else "x86_64-apple-darwin"
        c_helper = tmp / "cabi_mac_helper.c"
        c_helper.write_text(
            "#include <stdint.h>\n"
            "typedef struct { int64_t a, b; } Pair;\n"
            "typedef struct { float x, y, z, w; } Vec4f;\n"
            "typedef struct { double x, y, z, w; } Vec4d;\n"
            "typedef struct { int64_t f0, f1, f2, f3; } BigStruct;\n"
            "typedef struct { uint64_t f0, f1, f2, f3, f4, f5, f6, f7; } OctU64;\n"
            "int64_t c_shared_counter = 1234;\n"
            "int64_t c_sum12(int64_t a0, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a5,\n"
            "                int64_t a6, int64_t a7, int64_t a8, int64_t a9, int64_t a10, int64_t a11) {\n"
            "  return a0+a1+a2+a3+a4+a5+a6+a7+a8+a9+a10+a11;\n"
            "}\n"
            "Pair c_pair_add(Pair a, Pair b) { Pair r = { a.a + b.a, a.b + b.b }; return r; }\n"
            "Vec4f c_vec4f_add(Vec4f a, Vec4f b) { Vec4f r = { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; return r; }\n"
            "Vec4d c_vec4d_add(Vec4d a, Vec4d b) { Vec4d r = { a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w }; return r; }\n"
            "BigStruct c_big_add(BigStruct a, BigStruct b) {\n"
            "  BigStruct r = { a.f0+b.f0, a.f1+b.f1, a.f2+b.f2, a.f3+b.f3 }; return r;\n"
            "}\n"
            "OctU64 c_ret_oct(uint64_t base) {\n"
            "  OctU64 r = { base, base+1, base+2, base+3, base+4, base+5, base+6, base+7 }; return r;\n"
            "}\n"
        )
        c_dy = tmp / "libcabi_mac.dylib"
        run(["clang", "-shared", "-fPIC", "-install_name", "@rpath/libcabi_mac.dylib", c_helper, "-o", c_dy])
        native_bin = tmp / f"cabi_exec_{native_target}"
        run(["codesign", "--verify", "--strict", native_bin])
        nout = run([native_bin]).stdout.strip()
        assert nout == "CABI_MAC_OK s12=78 p=37 v4f=1 v4d=1 bg=55 oct=207 cnt=1241 fmt=macos:42:3.25", f"unexpected native C-ABI output: {nout!r}"

        # C++ host linking Gödel .o/.a: verify struct/HFA/12-arg exports + C++ exception unwinding across Gödel callback
        cpp_host = tmp / "cpp_unwind_host.cpp"
        cpp_host.write_text(
            "#include <cstdint>\n"
            "#include <cstdio>\n"
            "#include <cmath>\n"
            "struct Pair { int64_t a, b; };\n"
            "struct Vec4f { float x, y, z, w; };\n"
            "struct BigStruct { int64_t f0, f1, f2, f3; };\n"
            "extern \"C\" {\n"
            "  int64_t c_shared_counter = 555;\n"
            "  int64_t godel_sum12(int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t);\n"
            "  Pair godel_pair_swap(Pair);\n"
            "  Vec4f godel_vec4f_scale(Vec4f, float);\n"
            "  BigStruct godel_big_inc(BigStruct);\n"
            "  int64_t godel_read_counter();\n"
            "  int64_t godel_call_cb(int64_t (*cb)(int64_t), int64_t x);\n"
            "}\n"
            "static int64_t throw_cb(int64_t x) { throw (int)(x + 100); }\n"
            "int main() {\n"
            "  if (godel_sum12(1,2,3,4,5,6,7,8,9,10,11,12) != 78) return 1;\n"
            "  Pair p = godel_pair_swap({10, 20});\n"
            "  if (p.a != 21 || p.b != 12) return 2;\n"
            "  Vec4f v = godel_vec4f_scale({1.0f, 2.0f, 3.0f, 4.0f}, 2.5f);\n"
            "  if (fabsf(v.w - 10.0f) > 1e-4f) return 3;\n"
            "  BigStruct b = godel_big_inc({10, 20, 30, 40});\n"
            "  if (b.f0 != 11 || b.f3 != 44) return 4;\n"
            "  if (godel_read_counter() != 555) return 5;\n"
            "  int caught = 0;\n"
            "  try { godel_call_cb(throw_cb, 42); } catch (int e) { caught = e; }\n"
            "  if (caught != 142) return 6;\n"
            "  printf(\"MACHO_CPP_UNWIND_OK %d\\n\", caught);\n"
            "  return 0;\n"
            "}\n"
        )
        cpp_bin = tmp / "cpp_unwind_bin"
        run(["clang++", "-O2", cpp_host, tmp / f"cabi_mac_lib_{native_target}.o", "-o", cpp_bin])
        assert run([cpp_bin]).stdout.strip() == "MACHO_CPP_UNWIND_OK 142"
    print("  [PASS] Suite 6")


def suite7_darwin_dynlib_errno_rtld_weak(tmp):
    print("[Suite 7] Cross-OS std.dynlib (___error, RTLD_LOCAL=4/GLOBAL=8) & Mach-O weak imports...")
    src = tmp / "mac_dyn_weak.gl"
    src.write_text(
        'module main\n'
        'import std.io.*\n'
        'import std.dynlib.*\n'
        '@[extern_c_weak_addr("godel_absent_macos_weak_sym")]\n'
        'fn weak_absent_addr() -> u64 ! FFI\n'
        '@[extern_c_weak_addr("sin")]\n'
        'fn weak_sin_addr() -> u64 ! FFI\n'
        'fn main() ! {IO, FFI} {\n'
        '  set_c_errno(22)\n'
        '  let e = c_errno()\n'
        '  let rl = rtld_local()\n'
        '  let rg = rtld_global()\n'
        '  let wa = weak_absent_addr()\n'
        '  let ws = if weak_sin_addr() != 0 { 1 } else { 0 }\n'
        '  println(f"MAC_DYN_WEAK_OK errno={e} rl={rl} rg={rg} wa={wa} ws={ws}")\n'
        '}\n'
    )
    for target, psz, pshift in [
        ("arm64-apple-darwin", 16384, 14),
        ("x86_64-apple-darwin", 4096, 12),
    ]:
        out = tmp / f"mac_dyn_weak_{target}"
        run([GODEL, "build", "--target", target, "-o", out, src])
        data = out.read_bytes()
        mo = parse_macho64(data)
        imps = verify_chained_fixups(data, mo, psz, is_dylib=False)
        weak_map = {nm: wk for nm, _, wk in imps}
        assert "___error" in weak_map and "___errno_location" not in weak_map, f"expected ___error remap, got {list(weak_map)}"
        assert weak_map.get("_godel_absent_macos_weak_sym") == 1, f"expected weak_import=1 on absent weak sym: {weak_map}"
        assert weak_map.get("_sin") == 1, f"expected weak_import=1 on weak sin: {weak_map}"
        verify_codesig(data, mo, expected_execseg_flags=1, expected_page_shift=pshift)
        if IS_DARWIN and ((psz == 16384 and platform.machine() == "arm64") or (psz == 4096 and platform.machine() == "x86_64")):
            run(["codesign", "--verify", "--strict", out])
            res = run([out]).stdout.strip()
            assert res == "MAC_DYN_WEAK_OK errno=22 rl=4 rg=8 wa=0 ws=1", f"unexpected output: {res!r}"
    # Finding #4: custom variadic @[extern_c_variadic("custom_two", 2)] places arg1 in x1 and arg2 on [sp, #0]
    cv_src = tmp / "custom_var2.gl"
    cv_src.write_text(
        'module main\n'
        'import std.io.*\n'
        '@[extern_c_variadic("custom_two", 2)]\n'
        'fn c_custom_two(a: u64, b: u64, c: u64) -> u64 ! FFI\n'
        'fn main() ! {IO, FFI} { println(f"CV2={c_custom_two(11, 22, 33)}") }\n'
    )
    cv_tbd = tmp / "libcv2.tbd"
    cv_tbd.write_text(
        "--- !tapi-tbd\n"
        "tbd-version: 4\n"
        "targets: [ arm64-macos, x86_64-macos ]\n"
        "install-name: '@rpath/libcv2.dylib'\n"
        "exports:\n"
        "  - targets: [ arm64-macos, x86_64-macos ]\n"
        "    symbols: [ _custom_two ]\n"
        "...\n"
    )
    cv_a64 = tmp / "cv2_a64"
    run([GODEL, "build", "--target", "arm64-apple-darwin", "-L", tmp, "-l", "cv2", "--rpath", "@loader_path", "-o", cv_a64, cv_src])
    cv_data = cv_a64.read_bytes()
    cv_mo = parse_macho64(cv_data)
    t_sec = [s for s in cv_mo["sects"] if s["segname"] == "__TEXT" and s["sectname"] == "__text"][0]
    cv_words = struct.unpack_from(f"<{t_sec['size'] // 4}I", cv_data, t_sec["offset"])
    # Must store only arg2 (x2 -> str x2, [sp, #0] = 0xF90003E2), NOT arg1 (x1 -> str x1, [sp, #0] = 0xF90003E1)!
    has_str_x2_sp0 = any(w == 0xF90003E2 for w in cv_words)
    assert has_str_x2_sp0, "Finding #4: expected str x2, [sp, #0] for 3rd arg of @[extern_c_variadic(..., 2)]"
    if IS_DARWIN and platform.machine() == "arm64":
        cv_c = tmp / "cv2.c"
        cv_c.write_text(
            "#include <stdarg.h>\n"
            "#include <stdint.h>\n"
            "uint64_t custom_two(uint64_t a, uint64_t b, ...) {\n"
            "  va_list ap; va_start(ap, b);\n"
            "  uint64_t c = va_arg(ap, uint64_t);\n"
            "  va_end(ap);\n"
            "  return a * 10000 + b * 100 + c;\n"
            "}\n"
        )
        run(["clang", "-shared", "-fPIC", "-install_name", "@rpath/libcv2.dylib", cv_c, "-o", tmp / "libcv2.dylib"])
        run(["codesign", "--verify", "--strict", cv_a64])
        assert run([cv_a64]).stdout.strip() == "CV2=112233"

        # Finding #3: native macOS `godel run` and `godel test` on a [links] package via std.process Darwin libSystem backend
        mac_pkg = tmp / "mac_run_pkg"
        (mac_pkg / "src").mkdir(parents=True)
        (mac_pkg / "Godel.toml").write_text(
            '[package]\nname = "mac_run_pkg"\nversion = "0.1.0"\n\n'
            '[links.macos]\nlibs = ["cv2"]\nlib_dirs = [".."]\nrpaths = [".."]\n'
        )
        (mac_pkg / "src" / "main.gl").write_text(
            'module main\n'
            'import std.io.*\n'
            'import std.sync.*\n'
            '@[extern_c_variadic("custom_two",2)]\n'
            'fn c_custom_two(a: u64, b: u64, c: u64) -> u64 ! FFI\n'
            '@[extern_c("getenv")]\n'
            'fn c_getenv(name: u64) -> u64 ! FFI\n'
            '@[extern_c("strlen")]\n'
            'fn c_strlen(s: u64) -> usize ! FFI\n'
            'fn main() ! {IO, FFI} {\n'
            '  let k1 = "GODEL_MAC_ENV\\0"\n'
            '  let k2 = "GODEL_MAC_LONG\\0"\n'
            '  let p1 = c_getenv(slice_ptr(k1[..]))\n'
            '  let p2 = c_getenv(slice_ptr(k2[..]))\n'
            '  let l1: usize = if p1 != 0 { c_strlen(p1) } else { 0 }\n'
            '  let l2: usize = if p2 != 0 { c_strlen(p2) } else { 0 }\n'
            '  println(f"MAC_RUN_OK {c_custom_two(1, 2, 3)} l1={l1} l2={l2}")\n'
            '}\n'
            'test "mac native test" {\n'
            '  assert c_custom_two(4, 5, 6) == 40506\n'
            '}\n'
        )
        mac_env = {**os.environ, "GODEL_MAC_ENV": "darwin_ok", "GODEL_MAC_LONG": "x" * 5000}
        mrun = subprocess.run([str(GODEL), "run"], cwd=str(mac_pkg), env=mac_env, capture_output=True, text=True)
        assert mrun.returncode == 0 and "MAC_RUN_OK 10203 l1=9 l2=5000" in mrun.stdout, f"Finding #3/#8/R3#5 macOS godel run failed: rc={mrun.returncode} out={mrun.stdout!r} err={mrun.stderr!r}"
        mtest = run([GODEL, "test"], cwd=mac_pkg)
        assert "1 passed" in mtest.stdout, f"Finding #3 macOS godel test failed: {mtest.stdout!r}"
    print("  [PASS] Suite 7")


def main():
    with tempfile.TemporaryDirectory(prefix="godel_macos_link_") as td:
        tmp = Path(td)
        suite1_standard_macho_exec(tmp)
        suite2_dyn_extern_tbd_framework_dynlib(tmp)
        suite3_cdylib_and_python_ctypes(tmp)
        suite4_mh_object_and_bsd_staticlib(tmp)
        suite5_review_regressions(tmp)
        suite6_cabi_variadic_global_ehframe_umbrella_tbd(tmp)
        suite7_darwin_dynlib_errno_rtld_weak(tmp)
    mode = "NATIVE macOS + binary" if IS_DARWIN else "cross-compile binary"
    print(f"ALL 7 MACOS LINKING SUITES PASSED ({mode} verification)")


if __name__ == "__main__":
    main()
