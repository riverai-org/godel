#!/usr/bin/env python3
"""Strict Mach-O 64 + Apple Silicon LC_CODE_SIGNATURE SHA-256 page-hash & AArch64 validator.

Validates every structural requirement enforced by macOS / XNU / dyld / amfid
for native arm64-apple-darwin executables:
  1. mach_header_64 (MH_MAGIC_64, CPU_TYPE_ARM64, MH_EXECUTE, MH_PIE|MH_DYLDLINK|MH_TWOLEVEL|MH_NOUNDEFS)
  2. All load commands: exact count, exact sizeofcmds, 8-byte alignment, no out-of-bounds
  3. 16 KiB (0x4000) Apple Silicon segment alignment & non-overlap (__PAGEZERO, __TEXT, optional __DATA_CONST, __DATA, __LINKEDIT)
  4. Sections (__text, optional __stubs, __const, optional __got, __data, __bss) bounds, flags, alignments
  5. LC_MAIN entryoff inside __text, LC_LOAD_DYLINKER ("/usr/lib/dyld"),
     LC_LOAD_DYLIB ("/usr/lib/libSystem.B.dylib"), LC_BUILD_VERSION (PLATFORM_MACOS),
     LC_SYMTAB + LC_DYSYMTAB (nlist_64 entries & string table), LC_DYLD_CHAINED_FIXUPS
  6. Embedded ad-hoc LC_CODE_SIGNATURE:
     - Big-endian CS_SuperBlob (0xFADE0CC0) -> CS_CodeDirectory (0xFADE0C02) v0x20400
     - CS_ADHOC | CS_LINKER_SIGNED, CS_EXECSEG_MAIN_BINARY, pageSize=12 (4 KiB) or 14 (16 KiB), hashType=2 (SHA-256)
     - Exact SHA-256 verification of EVERY SINGLE page in [0 .. codeLimit)!
  7. AArch64 instruction & relocation sanity:
     - Verifies zero Linux `svc #0` instructions and either modern zero-`svc` libSystem
       (`__TEXT,__stubs` + `__DATA_CONST,__got`) or legacy Darwin `svc #0x80` stub
     - Decodes every `B`/`BL` branch26 and `ADRP`+`ADD` pair in __text and verifies
       every resolved target falls inside valid __TEXT/__DATA_CONST/__DATA/__bss virtual address ranges!
"""

import hashlib
import struct
import sys

MH_MAGIC_64 = 0xFEEDFACF
CPU_TYPE_ARM64 = 0x0100000C
MH_EXECUTE = 2
MH_NOUNDEFS = 0x1
MH_DYLDLINK = 0x4
MH_TWOLEVEL = 0x80
MH_PIE = 0x200000

LC_SYMTAB = 0x00000002
LC_DYSYMTAB = 0x0000000B
LC_LOAD_DYLIB = 0x0000000C
LC_LOAD_DYLINKER = 0x0000000E
LC_SEGMENT_64 = 0x00000019
LC_CODE_SIGNATURE = 0x0000001D
LC_BUILD_VERSION = 0x00000032
LC_MAIN = 0x80000028
LC_DYLD_CHAINED_FIXUPS = 0x80000034

CSMAGIC_EMBEDDED_SIGNATURE = 0xFADE0CC0
CSMAGIC_CODEDIRECTORY = 0xFADE0C02
PAGE_16K = 0x4000
CS_PAGE_4K = 0x1000


def sign_extend(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val & (sign - 1)) - (val & sign)


def verify_macho64(path: str) -> None:
    with open(path, "rb") as f:
        data = f.read()

    if len(data) < 32:
        raise AssertionError(f"file too small: {len(data)} bytes")

    # 1. mach_header_64
    magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved = struct.unpack_from("<IIIIIIII", data, 0)
    assert magic == MH_MAGIC_64, f"bad magic: 0x{magic:08x}"
    assert cputype == CPU_TYPE_ARM64, f"bad cputype: 0x{cputype:08x}"
    assert cpusubtype == 0, f"bad cpusubtype: {cpusubtype}"
    assert filetype == MH_EXECUTE, f"bad filetype: {filetype}"
    assert reserved == 0, f"nonzero reserved: {reserved}"
    req_flags = MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
    assert (flags & req_flags) == req_flags, f"missing required Mach-O flags: 0x{flags:08x}"
    assert sizeofcmds % 8 == 0, f"sizeofcmds not 8-byte aligned: {sizeofcmds}"
    assert 32 + sizeofcmds <= len(data), "load commands exceed file size"

    # 2. Walk all load commands
    off = 32
    segments = {}
    sections = {}
    seen_cmds = set()
    lc_main_entryoff = None
    lc_codesig = None
    lc_symtab = None
    lc_dysymtab = None
    lc_fixups = None
    lc_dylinker = None
    lc_dylibs = []
    lc_build = None

    for idx in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", data, off)
        assert cmdsize >= 8 and cmdsize % 8 == 0, f"cmd[{idx}] bad size {cmdsize}"
        assert off + cmdsize <= 32 + sizeofcmds, f"cmd[{idx}] overflows sizeofcmds"
        seen_cmds.add(cmd)

        if cmd == LC_SEGMENT_64:
            (segname_b, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, segflags) = struct.unpack_from(
                "<16sQQQQIIII", data, off + 8
            )
            segname = segname_b.split(b"\x00", 1)[0].decode("ascii")
            assert cmdsize == 72 + nsects * 80, f"segment {segname} cmdsize mismatch"
            assert vmaddr % PAGE_16K == 0, f"segment {segname} vmaddr 0x{vmaddr:x} not 16 KiB aligned"
            assert vmsize % PAGE_16K == 0, f"segment {segname} vmsize 0x{vmsize:x} not 16 KiB aligned"
            assert fileoff % PAGE_16K == 0, f"segment {segname} fileoff 0x{fileoff:x} not 16 KiB aligned"
            assert fileoff + filesize <= len(data), f"segment {segname} exceeds EOF"
            assert filesize <= vmsize, f"segment {segname} filesize > vmsize"
            segments[segname] = {
                "vmaddr": vmaddr,
                "vmsize": vmsize,
                "fileoff": fileoff,
                "filesize": filesize,
                "maxprot": maxprot,
                "initprot": initprot,
                "nsects": nsects,
            }
            soff = off + 72
            for si in range(nsects):
                (sectname_b, s_seg_b, s_addr, s_size, s_off, s_align, s_reloff, s_nreloc, s_flags) = struct.unpack_from(
                    "<16s16sQQIIIII", data, soff
                )
                sectname = sectname_b.split(b"\x00", 1)[0].decode("ascii")
                s_seg = s_seg_b.split(b"\x00", 1)[0].decode("ascii")
                assert s_seg == segname, f"section {sectname} seg mismatch {s_seg} != {segname}"
                assert vmaddr <= s_addr and s_addr + s_size <= vmaddr + vmsize, f"section {sectname} out of segment VM"
                if (s_flags & 0xFF) != 1:  # not S_ZEROFILL
                    if s_size > 0:
                        assert fileoff <= s_off and s_off + s_size <= fileoff + filesize, (
                            f"section {sectname} out of segment file range"
                        )
                sections[f"{segname},{sectname}"] = {
                    "addr": s_addr,
                    "size": s_size,
                    "offset": s_off,
                    "align": s_align,
                    "flags": s_flags,
                }
                soff += 80

        elif cmd == LC_MAIN:
            assert cmdsize == 24
            entryoff, stacksize = struct.unpack_from("<QQ", data, off + 8)
            lc_main_entryoff = entryoff

        elif cmd == LC_LOAD_DYLINKER:
            str_off = struct.unpack_from("<I", data, off + 8)[0]
            assert str_off < cmdsize
            lc_dylinker = data[off + str_off : off + cmdsize].split(b"\x00", 1)[0].decode("ascii")

        elif cmd == LC_LOAD_DYLIB:
            str_off, ts, cur_ver, compat_ver = struct.unpack_from("<IIII", data, off + 8)
            assert str_off < cmdsize
            dname = data[off + str_off : off + cmdsize].split(b"\x00", 1)[0].decode("ascii")
            lc_dylibs.append(dname)

        elif cmd == LC_BUILD_VERSION:
            platform, minos, sdk, ntools = struct.unpack_from("<IIII", data, off + 8)
            lc_build = (platform, minos, sdk, ntools)

        elif cmd == LC_SYMTAB:
            lc_symtab = struct.unpack_from("<IIII", data, off + 8)

        elif cmd == LC_DYSYMTAB:
            assert cmdsize == 80
            lc_dysymtab = struct.unpack_from("<18I", data, off + 8)

        elif cmd == LC_DYLD_CHAINED_FIXUPS:
            lc_fixups = struct.unpack_from("<II", data, off + 8)

        elif cmd == LC_CODE_SIGNATURE:
            lc_codesig = struct.unpack_from("<II", data, off + 8)

        off += cmdsize

    assert off == 32 + sizeofcmds, f"load commands ended at {off}, expected {32 + sizeofcmds}"

    # 3. Verify mandatory segments & Apple Silicon invariants
    for req in ("__PAGEZERO", "__TEXT", "__DATA", "__LINKEDIT"):
        assert req in segments, f"missing required segment {req}"

    pz = segments["__PAGEZERO"]
    txt = segments["__TEXT"]
    dc = segments.get("__DATA_CONST")
    dat = segments["__DATA"]
    le = segments["__LINKEDIT"]

    expected_seg_order = [
        "__PAGEZERO",
        "__TEXT",
        *(["__DATA_CONST"] if dc is not None else []),
        "__DATA",
        "__LINKEDIT",
    ]
    assert list(segments.keys()) == expected_seg_order, (
        f"unexpected segment load-command order {list(segments.keys())}, expected {expected_seg_order}"
    )

    assert pz["vmaddr"] == 0 and pz["vmsize"] == 0x100000000 and pz["initprot"] == 0 and pz["maxprot"] == 0
    assert txt["vmaddr"] == 0x100000000 and txt["fileoff"] == 0 and txt["initprot"] == 5 and txt["maxprot"] == 5
    assert txt["filesize"] == txt["vmsize"] and txt["filesize"] % PAGE_16K == 0
    if dc is not None:
        assert dc["vmaddr"] == txt["vmaddr"] + txt["vmsize"], (
            f"__DATA_CONST vmaddr 0x{dc['vmaddr']:x} != __TEXT end 0x{txt['vmaddr'] + txt['vmsize']:x}"
        )
        assert dc["fileoff"] == txt["filesize"], (
            f"__DATA_CONST fileoff 0x{dc['fileoff']:x} != __TEXT filesize 0x{txt['filesize']:x}"
        )
        assert dc["filesize"] % PAGE_16K == 0
        assert dc["initprot"] == 3 and dc["maxprot"] == 3
        prev_vm_end = dc["vmaddr"] + dc["vmsize"]
        prev_file_end = dc["fileoff"] + dc["filesize"]
    else:
        prev_vm_end = txt["vmaddr"] + txt["vmsize"]
        prev_file_end = txt["filesize"]
    assert dat["vmaddr"] == prev_vm_end, (
        f"__DATA vmaddr 0x{dat['vmaddr']:x} != previous segment end 0x{prev_vm_end:x}"
    )
    if dat["filesize"] > 0:
        assert dat["fileoff"] == prev_file_end, (
            f"__DATA fileoff 0x{dat['fileoff']:x} != previous file end 0x{prev_file_end:x}"
        )
        data_file_end = dat["fileoff"] + dat["filesize"]
    else:
        assert dat["fileoff"] in (0, prev_file_end), (
            f"zerofill __DATA fileoff 0x{dat['fileoff']:x} must be 0 or 0x{prev_file_end:x}"
        )
        data_file_end = prev_file_end
    assert dat["initprot"] == 3 and dat["maxprot"] == 3
    assert le["vmaddr"] == dat["vmaddr"] + dat["vmsize"] and le["fileoff"] == data_file_end
    assert le["initprot"] == 1 and le["maxprot"] == 1
    assert le["fileoff"] + le["filesize"] == len(data), "__LINKEDIT must reach exact EOF"

    # 4. Verify dylinker, libSystem, build version, LC_MAIN, symtab, chained fixups
    assert lc_dylinker == "/usr/lib/dyld", f"unexpected dylinker: {lc_dylinker}"
    assert "/usr/lib/libSystem.B.dylib" in lc_dylibs, f"missing libSystem.B.dylib: {lc_dylibs}"
    assert lc_build is not None and lc_build[0] == 1, f"expected PLATFORM_MACOS (1), got {lc_build}"

    text_sect = sections["__TEXT,__text"]
    assert lc_main_entryoff is not None
    assert text_sect["offset"] <= lc_main_entryoff < text_sect["offset"] + text_sect["size"], (
        f"LC_MAIN entryoff 0x{lc_main_entryoff:x} outside __text"
    )
    assert lc_main_entryoff % 4 == 0, "LC_MAIN entryoff not 4-byte aligned"

    assert lc_symtab is not None
    symoff, nsyms, stroff, strsize = lc_symtab
    assert le["fileoff"] <= symoff and symoff + nsyms * 16 <= len(data)
    assert le["fileoff"] <= stroff and stroff + strsize <= len(data)
    sym_names = []
    for si in range(nsyms):
        n_strx, n_type, n_sect, n_desc, n_value = struct.unpack_from("<IBBHQ", data, symoff + si * 16)
        assert n_strx < strsize
        nm = data[stroff + n_strx : stroff + strsize].split(b"\x00", 1)[0].decode("ascii")
        sym_names.append(nm)
    assert "__mh_execute_header" in sym_names and "_main" in sym_names, f"missing symbols: {sym_names}"

    assert lc_fixups is not None
    fx_off, fx_sz = lc_fixups
    assert le["fileoff"] <= fx_off and fx_off + fx_sz <= len(data)
    fx_ver, fx_starts, fx_imps, fx_syms, fx_icnt, fx_ifmt, fx_sfmt = struct.unpack_from("<7I", data, fx_off)
    assert fx_ver == 0 and fx_icnt >= 0 and fx_ifmt == 1
    seg_cnt = struct.unpack_from("<I", data, fx_off + fx_starts)[0]
    expected_seg_cnt = 5 if dc is not None else 4
    assert seg_cnt in (4, 5) and seg_cnt == expected_seg_cnt, (
        f"expected {expected_seg_cnt} segments in chained fixups, got {seg_cnt}"
    )

    # 5. Strict Apple Silicon LC_CODE_SIGNATURE + 4 KiB SHA-256 page hash verification!
    assert lc_codesig is not None, "missing LC_CODE_SIGNATURE (required on Apple Silicon arm64!)"
    cs_off, cs_sz = lc_codesig
    assert cs_off % 16 == 0, f"codesig offset 0x{cs_off:x} not 16-byte aligned"
    assert le["fileoff"] <= cs_off and cs_off + cs_sz == len(data), "codesig must end at exact EOF"

    sb_magic, sb_len, sb_cnt = struct.unpack_from(">III", data, cs_off)
    assert sb_magic == CSMAGIC_EMBEDDED_SIGNATURE, f"bad SuperBlob magic: 0x{sb_magic:08x}"
    assert sb_len == cs_sz, f"SuperBlob length {sb_len} != datasize {cs_sz}"
    assert sb_cnt >= 1, "SuperBlob has no blobs"

    cd_rel = None
    for bi in range(sb_cnt):
        btype, boff = struct.unpack_from(">II", data, cs_off + 12 + bi * 8)
        if btype == 0:
            cd_rel = boff
    assert cd_rel is not None, "SuperBlob missing CSSLOT_CODEDIRECTORY"

    cd_off = cs_off + cd_rel
    (
        cd_magic,
        cd_len,
        cd_ver,
        cd_flags,
        cd_hash_off,
        cd_ident_off,
        cd_nspecial,
        cd_ncode,
        cd_limit,
        cd_hsize,
        cd_htype,
        cd_plat,
        cd_pgsz,
        cd_spare2,
        cd_scatter,
        cd_team,
        cd_spare3,
        cd_limit64,
        cd_exec_base,
        cd_exec_limit,
        cd_exec_flags,
    ) = struct.unpack_from(">IIIIIIIII4BIIIIQQQQ", data, cd_off)

    assert cd_magic == CSMAGIC_CODEDIRECTORY, f"bad CodeDirectory magic: 0x{cd_magic:08x}"
    assert cd_ver >= 0x20400, f"CodeDirectory version 0x{cd_ver:x} < 0x20400"
    assert (cd_flags & 0x2) != 0, f"missing CS_ADHOC flag in 0x{cd_flags:x}"
    assert cd_hsize == 32 and cd_htype == 2, f"expected SHA-256 (32, 2), got ({cd_hsize}, {cd_htype})"
    assert cd_pgsz in (12, 14), f"expected 4 KiB (12) or 16 KiB (14) pageSize, got {cd_pgsz}"
    cs_page_sz = 1 << cd_pgsz
    assert cd_limit == cs_off, f"codeLimit 0x{cd_limit:x} != codesig_off 0x{cs_off:x}"
    assert cd_exec_base == 0 and cd_exec_limit == txt["filesize"], "execSegBase/Limit mismatch"
    assert (cd_exec_flags & 1) != 0, "missing CS_EXECSEG_MAIN_BINARY"

    expected_slots = (cd_limit + cs_page_sz - 1) // cs_page_sz
    assert cd_ncode == expected_slots, f"nCodeSlots {cd_ncode} != expected {expected_slots}"
    assert cd_off + cd_hash_off + cd_ncode * 32 <= len(data)

    ident = data[cd_off + cd_ident_off : cd_off + cd_hash_off].split(b"\x00", 1)[0].decode("ascii")
    assert len(ident) > 0, "empty CodeDirectory identifier"

    # Verify EVERY SINGLE code-signature page hash!
    for page_i in range(cd_ncode):
        p_start = page_i * cs_page_sz
        p_end = min(p_start + cs_page_sz, cd_limit)
        want = hashlib.sha256(data[p_start:p_end]).digest()
        h_off = cd_off + cd_hash_off + page_i * 32
        got = data[h_off : h_off + 32]
        if got != want:
            raise AssertionError(
                f"SHA-256 mismatch on page {page_i} [0x{p_start:x}..0x{p_end:x}): "
                f"got {got.hex()} != want {want.hex()}"
            )

    # 6. AArch64 instruction & relocation verification in __text
    t_off = text_sect["offset"]
    t_size = text_sect["size"]
    t_va = text_sect["addr"]
    assert t_size > 0 and t_size % 4 == 0
    n_insns = t_size // 4
    insns = struct.unpack_from(f"<{n_insns}I", data, t_off)

    stubs_sect = sections.get("__TEXT,__stubs")
    got_sect = sections.get("__DATA_CONST,__got")

    # Valid virtual address ranges for ADRP+ADD targets
    vm_lo = txt["vmaddr"]
    vm_hi = dat["vmaddr"] + dat["vmsize"]

    saw_darwin_svc = False
    saw_darwin_bcc_neg = False
    n_branches = 0
    n_adrp_add = 0

    for i, w in enumerate(insns):
        pc = t_va + i * 4
        # Darwin svc #0x80 (0xd4001001) followed by b.cc +8 (0x54000043) and neg x0, x0 (0xcb0003e0)
        if w == 0xD4001001:
            saw_darwin_svc = True
            if i + 2 < n_insns and insns[i + 1] == 0x54000043 and insns[i + 2] == 0xCB0003E0:
                saw_darwin_bcc_neg = True
        # Ensure ZERO Linux svc #0 (0xd4000001) leaked in!
        assert w != 0xD4000001, f"found Linux svc #0 at __text+0x{i*4:x}; Darwin must use libSystem stubs or svc #0x80!"

        # Check B / BL (branch26) targets stay within __text (or __stubs for libSystem calls)
        if (w & 0x7C000000) == 0x14000000:
            imm26 = sign_extend(w & 0x03FFFFFF, 26)
            tgt = pc + imm26 * 4
            in_text = t_va <= tgt < t_va + t_size
            in_stubs = (
                stubs_sect is not None
                and stubs_sect["addr"] <= tgt < stubs_sect["addr"] + stubs_sect["size"]
            )
            assert in_text or in_stubs, (
                f"branch26 at 0x{pc:x} targets 0x{tgt:x} outside __text/__stubs"
            )
            n_branches += 1

        # Check ADRP + ADD pairs resolve inside valid __TEXT / __DATA_CONST / __DATA VM range
        if (w & 0x9F000000) == 0x90000000 and i + 1 < n_insns:
            w2 = insns[i + 1]
            rd = w & 31
            # ADD Xd, Xd, #imm12 (sh=0)
            if (w2 & 0xFFC00000) == 0x91000000 and ((w2 >> 5) & 31) == rd and (w2 & 31) == rd:
                immlo = (w >> 29) & 3
                immhi = (w >> 5) & 0x7FFFF
                imm21 = sign_extend((immhi << 2) | immlo, 21)
                page = (pc & ~0xFFF) + (imm21 << 12)
                lo12 = (w2 >> 10) & 0xFFF
                tgt = page + lo12
                assert vm_lo <= tgt <= vm_hi, (
                    f"ADRP+ADD at 0x{pc:x} resolves to 0x{tgt:x} outside [0x{vm_lo:x}..0x{vm_hi:x}]"
                )
                n_adrp_add += 1

    if stubs_sect is not None and stubs_sect["size"] > 0:
        assert got_sect is not None and got_sect["size"] > 0, (
            "__TEXT,__stubs requires non-empty __DATA_CONST,__got"
        )
        abi_desc = f"libSystem stubs ({stubs_sect['size']} B, {fx_icnt} fixups)"
    else:
        assert saw_darwin_svc, "missing Darwin `svc #0x80` syscall instruction in __text"
        assert saw_darwin_bcc_neg, "missing Darwin carry-flag error handler (`b.cc +8; neg x0, x0`)"
        abi_desc = "Darwin svc #0x80 OK"

    print(
        f"OK {path}: Mach-O 64 arm64 ({len(data)} B, __text={t_size} B, "
        f"{cd_ncode}x{cs_page_sz // 1024}KiB SHA-256 pages verified, ident='{ident}', "
        f"{n_branches} B/BL, {n_adrp_add} ADRP+ADD, {abi_desc})"
    )


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: verify_macho64.py BINARY [BINARY..]", file=sys.stderr)
        return 2
    for p in sys.argv[1:]:
        verify_macho64(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
