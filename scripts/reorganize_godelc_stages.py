#!/usr/bin/env python3
"""Deterministic, idempotent migration & DAG enforcement tool for `godelc/`'s 9 stage directories
and architectural subsystems (`elab/*`, `lin/*`, `mach/*`).

Strict Acyclic 9-Stage Topological Order under `godelc/` (higher imports lower; 0 back-edges):
  1. `godelc/front/`    — Lexer, Parser, AST, Core Types (`ty`), Target, Float, Scope, Formatter, Lint
  2. `godelc/anf/`      — Core ANF, Scope Driver, Perceus Ownership, Tail-Call, AD, & `ANF -> Lin` Lowering
  3. `godelc/lin/`      — Structured `Lin` IR (`ir/`), Bounds/BCE (`bounds/`), Memory/Perceus/SROA (`mem/`),
                          AutoVec/SLP/Loop/SIMT (`vec/`), & Scalar/Driver Passes (`scalar/`)
  4. `godelc/elab/`     — Module Loader/Caches (`load/`), Spec/Type/Refinement (`spec/`), Context (`ctx/`),
                          Elaboration Checkers (`check/`), & Parallel/Program Driver (`driver/`)
  5. `godelc/prove/`    — SMT/LIA/BV Prover, Counterexamples, Cache, & `gkernel` Bridge
  6. `godelc/mach/`     — Virtual-Register `Mach` IR (`ir/`), Instruction Selection (`isel/`),
                          Mach Optimizers (`opt/`), & Register Allocation (`regalloc/`)
  7. `godelc/codegen/`  — Native ISA Encoders, Binary Linkers, Pipeline, Stack Bounds, Object Cache, & GPU Backends
  8. `godelc/verify/`   — Modular Translation Validators, Certified Bake/Anneal, & Backend Certifiers
  9. `godelc/cli/`      — Diagnostics, Package Manager, Entry Driver (`godel.gl`), & CLI Subcommands

Usage:
  python3 scripts/reorganize_godelc_stages.py                        # run migration (idempotent)
  python3 scripts/reorganize_godelc_stages.py --dry-run              # preview changes without writing
  python3 scripts/reorganize_godelc_stages.py --check                # exit 0 iff cleanly staged, 0 reserved modules, & 0 DAG back-edges
  python3 scripts/reorganize_godelc_stages.py --make-bridge D        # build temp flat Stage-0 bridge in D (pre-9-stage seeds)
  python3 scripts/reorganize_godelc_stages.py --make-stage-bridge D  # build temp 9-stage-flat Stage-0 bridge in D (pre-subdir seeds)
  python3 scripts/reorganize_godelc_stages.py --make-prefix-bridge D # build temp pre-prefix-strip Stage-0 bridge in D (v8 seeds)
"""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import re
import shutil
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent

STAGES: Tuple[str, ...] = (
    "front",
    "anf",
    "lin",
    "elab",
    "prove",
    "mach",
    "codegen",
    "verify",
    "cli",
)

STAGE_RANK: Dict[str, int] = {stage: idx for idx, stage in enumerate(STAGES)}
STAGE_SET = frozenset(STAGES)

# Canonical architectural subdirectories within the three largest compiler stages.
STAGE_SUBDIRS: Dict[str, Tuple[str, ...]] = {
    "elab": ("load", "spec", "ctx", "check", "driver"),
    "lin": ("ir", "bounds", "mem", "vec", "scalar"),
    "mach": ("ir", "isel", "opt", "regalloc"),
}
ALL_SUBDIRS = frozenset(sub for subs in STAGE_SUBDIRS.values() for sub in subs)

# Canonical leaf directories (stages without subdirs + stage/subdir pairs).
CANONICAL_LOCS = frozenset(
    [s for s in STAGES if s not in STAGE_SUBDIRS]
    + [f"{s}/{sub}" for s, subs in STAGE_SUBDIRS.items() for sub in subs]
)

# Redundant filename prefixes stripped from canonical stage/subdir directories.
REDUNDANT_PREFIXES: Dict[str, str] = {
    "lin/ir": "lin_",
    "lin/bounds": "lin_",
    "lin/mem": "lin_",
    "lin/vec": "lin_",
    "lin/scalar": "lin_",
    "mach/ir": "mach_",
    "mach/isel": "mach_",
    "mach/opt": "mach_",
    "mach/regalloc": "mach_",
    "elab/check": "xel_",
    "elab/driver": "xel_",
    "elab/ctx": "xcx_",
    "elab/spec": "spck_",
    "elab/load": "eload_",
    "prove": "prover_",
    "cli": "cli_",
}

# Reserved keywords / manifest filenames that a stripped stem may never become.
RESERVED_STEMS = frozenset(
    {
        "type", "match", "for", "if", "in", "fn", "module", "import", "open",
        "impl", "trait", "struct", "enum", "data", "const", "pub", "let", "var",
        "return", "where", "proof", "theorem", "lemma", "axiom", "spec", "ghost",
        "test", "true", "false", "mut", "own", "is", "as", "by",
        "and", "assert", "atomic", "break", "continue", "decreases", "else",
        "ensures", "exists", "forall", "handle", "have", "invariant", "modifies",
        "not", "or", "requires", "resume", "static", "while", "with",
        "build", "workspace",
    }
)

# Audited raw-memory modules whose names changed during prefix stripping (for Stage-0 bridge).
PREFIX_BRIDGE_AUDITED_MODS: Dict[str, Tuple[str, str]] = {
    "godelc/lin/scalar/opt.gl": ("godelc.lin.scalar.opt", "godelc.lin.scalar.lin_opt"),
    "godelc/elab/driver/par.gl": ("godelc.elab.driver.par", "godelc.elab.driver.xel_par"),
    "godelc/prove/par.gl": ("godelc.prove.par", "godelc.prove.prover_par"),
    "godelc/cli/profile.gl": ("godelc.cli.profile", "godelc.cli.cli_profile"),
}


def stage_of_loc(loc: str) -> str:
    """Return the top-level stage name from a canonical location (`<stage>` or `<stage>/<subdir>`)."""
    return loc.split("/", 1)[0]


def dot_of_loc(loc: str) -> str:
    """Convert a slash location (`elab/load`) to its dotted module prefix (`elab.load`)."""
    return loc.replace("/", ".")


# Canonical stage (or stage/subdir) assignment for every compiler module base name (without `.gl`).
EXACT_STAGE: Dict[str, str] = {
    # 1. front/ — Lexer, Parser, AST, Core Types, Target, Float, Scope, Formatter, Lint
    "chk": "front",
    "debugfmt": "front",
    "fmt": "front",
    "fmt_expr": "front",
    "intrinsic_spec": "front",
    "lex": "front",
    "lift": "front",
    "linfloat": "front",
    "oblig": "front",
    "op_table": "front",
    "parse": "front",
    "parse_decl": "front",
    "parse_derive": "front",
    "parse_expr": "front",
    "parse_pat": "front",
    "parse_tok": "front",
    "parse_ty": "front",
    "parse_web_html": "front",
    "prec_lint": "front",
    "scope": "front",
    "scope_case": "front",
    "scope_expr": "front",
    "scope_oblig": "front",
    "scope_ref": "front",
    "senv": "front",
    "smatch": "front",
    "span": "front",
    "sres": "front",
    "sty": "front",
    "syn": "front",
    "synat": "front",
    "synprint": "front",
    "target": "front",
    "ty": "front",
    "visit": "front",
    # 2. elab/ — Module Loader, Spec/Types, Context, Checkers, & Parallel/Program Driver
    # 2a. elab/load/
    "eload": "elab/load",
    "eload_build_cache": "elab/load",
    "eload_default": "elab/load",
    "eload_fp": "elab/load",
    "eload_gast": "elab/load",
    "eload_meta": "elab/load",
    "eload_mod": "elab/load",
    "eload_par_front": "elab/load",
    "eload_senv_codec": "elab/load",
    "eload_span_shift": "elab/load",
    "eload_src": "elab/load",
    "eload_wire_dec": "elab/load",
    "eload_wire_enc": "elab/load",
    "gmeta": "elab/load",
    "gmeta_ast": "elab/load",
    "gmeta_paths": "elab/load",
    "macro_expand": "elab/load",
    "swiss_idx": "elab/load",
    "xsha": "elab/load",
    # 2b. elab/spec/
    "ealias": "elab/spec",
    "eface": "elab/spec",
    "emetas": "elab/spec",
    "etypes": "elab/spec",
    "etypes_decl": "elab/spec",
    "etypes_layout": "elab/spec",
    "ref_lower": "elab/spec",
    "ref_lower_core": "elab/spec",
    "ref_lower_rec": "elab/spec",
    "ref_lower_scan": "elab/spec",
    "spck": "elab/spec",
    "spck_call": "elab/spec",
    "spck_core": "elab/spec",
    "spck_decl": "elab/spec",
    "spck_expr": "elab/spec",
    "spck_num": "elab/spec",
    "spck_sig": "elab/spec",
    "spck_stmt": "elab/spec",
    "spck_task": "elab/spec",
    "spck_task_core": "elab/spec",
    "spck_view": "elab/spec",
    # 2c. elab/ctx/
    "xcon": "elab/ctx",
    "xcx": "elab/ctx",
    "xcx_agg": "elab/ctx",
    "xcx_check": "elab/ctx",
    "xcx_diag": "elab/ctx",
    "xcx_flags": "elab/ctx",
    "xfree": "elab/ctx",
    "xgen": "elab/ctx",
    "xids": "elab/ctx",
    "xkey": "elab/ctx",
    "xnum": "elab/ctx",
    "xplaces": "elab/ctx",
    "xval": "elab/ctx",
    # 2d. elab/check/
    "xel": "elab/check",
    "xel_ad": "elab/check",
    "xel_app": "elab/check",
    "xel_app_closure": "elab/check",
    "xel_app_ctor": "elab/check",
    "xel_app_mono": "elab/check",
    "xel_call": "elab/check",
    "xel_call_bind": "elab/check",
    "xel_call_finish": "elab/check",
    "xel_call_inst": "elab/check",
    "xel_call_member": "elab/check",
    "xel_call_unfold": "elab/check",
    "xel_class": "elab/check",
    "xel_class_export": "elab/check",
    "xel_class_keyname": "elab/check",
    "xel_class_member": "elab/check",
    "xel_class_param": "elab/check",
    "xel_class_resolve": "elab/check",
    "xel_core": "elab/check",
    "xel_core_chk": "elab/check",
    "xel_core_lit": "elab/check",
    "xel_eq": "elab/check",
    "xel_expr": "elab/check",
    "xel_expr_comptime": "elab/check",
    "xel_expr_fmt": "elab/check",
    "xel_expr_num": "elab/check",
    "xel_expr_ops": "elab/check",
    "xel_expr_question": "elab/check",
    "xel_fx": "elab/check",
    "xel_fx_handle": "elab/check",
    "xel_fx_rows": "elab/check",
    "xel_heap": "elab/check",
    "xel_pat": "elab/check",
    "xel_pat_agg": "elab/check",
    "xel_pat_base": "elab/check",
    "xel_pat_match": "elab/check",
    "xel_pat_seq": "elab/check",
    "xel_pat_struct": "elab/check",
    "xel_rows": "elab/check",
    "xel_rows_cap": "elab/check",
    "xel_rows_fx": "elab/check",
    "xel_rows_ghost": "elab/check",
    "xel_rows_holds": "elab/check",
    "xel_rows_while": "elab/check",
    "xel_simd": "elab/check",
    "xel_stmt": "elab/check",
    "xel_stmt_fit": "elab/check",
    "xel_stmt_loop": "elab/check",
    "xel_stmt_pat": "elab/check",
    "xel_term": "elab/check",
    "xel_term_group": "elab/check",
    "xel_term_sct": "elab/check",
    "xel_term_walk": "elab/check",
    # 2e. elab/driver/
    "xel_par": "elab/driver",
    "xel_par_codec": "elab/driver",
    "xel_par_merge": "elab/driver",
    "xel_prog": "elab/driver",
    "xel_prog_diag": "elab/driver",
    "xel_prog_roots": "elab/driver",
    "xel_prog_static": "elab/driver",
    "xel_prog_table": "elab/driver",
    # 3. prove/ — SMT/LIA/BV Prover, Counterexamples, Cache, & gkernel Bridge
    "cic_export": "prove",
    "prover_auto": "prove",
    "prover_auto_bounds": "prove",
    "prover_auto_coi": "prove",
    "prover_auto_ematch": "prove",
    "prover_auto_leaf": "prove",
    "prover_auto_trail": "prove",
    "prover_biabduct": "prove",
    "prover_cache": "prove",
    "prover_case_houdini": "prove",
    "prover_cex": "prove",
    "prover_cex_core": "prove",
    "prover_cex_simd": "prove",
    "prover_egraph": "prove",
    "prover_egraph_sig": "prove",
    "prover_front": "prove",
    "prover_front_ctx": "prove",
    "prover_front_k4": "prove",
    "prover_front_lower": "prove",
    "prover_gkernel": "prove",
    "prover_gkernel_compile": "prove",
    "prover_gkernel_core": "prove",
    "prover_gkernel_encode": "prove",
    "prover_gkernel_fold": "prove",
    "prover_gkernel_ground": "prove",
    "prover_gkernel_k4": "prove",
    "prover_gkernel_lia": "prove",
    "prover_gkernel_plan": "prove",
    "prover_gkernel_refl": "prove",
    "prover_gkernel_zh": "prove",
    "prover_houdini": "prove",
    "prover_houdini_v2": "prove",
    "prover_houdini_v2_trace": "prove",
    "prover_ir": "prove",
    "prover_ir_pretty": "prove",
    "prover_ir_table": "prove",
    "prover_lia": "prove",
    "prover_lia_arith": "prove",
    "prover_lia_slab": "prove",
    "prover_par": "prove",
    "prover_par_codec": "prove",
    "prover_par_compact": "prove",
    "prover_reflect": "prove",
    "prover_reflect_bv": "prove",
    "prover_reflect_lower": "prove",
    "prover_reveal_houdini": "prove",
    "prover_seq_bv": "prove",
    "prover_seq_bv_algebra": "prove",
    "prover_seq_bv_bv": "prove",
    "prover_term_houdini": "prove",
    "prover_vc": "prove",
    "prover_vc_core": "prove",
    "prover_vc_enrich": "prove",
    "prover_vc_facts": "prove",
    "prover_vc_merge": "prove",
    "spec_challenge": "prove",
    "spec_challenge_mutate": "prove",
    # 4. anf/ — Core ANF, Perceus Ownership, Tail-Call, & ANF -> Lin Lowering
    "anf": "anf",
    "anflower": "anf",
    "anflower_analysis": "anf",
    "passes": "anf",
    "passes_codec": "anf",
    "passes_inline": "anf",
    "pconsts": "anf",
    "pexcl": "anf",
    "pforward": "anf",
    "plinear": "anf",
    "pown": "anf",
    "pown_dce": "anf",
    "pown_state": "anf",
    "pown_zc": "anf",
    "ptail": "anf",
    "ptypes": "anf",
    "scheck": "anf",
    # 5. lin/ — Structured Lin IR, Bounds, Memory, Vector/SIMT, & Scalar Optimizers
    # 5a. lin/ir/
    "construn": "lin/ir",
    "lin_builder": "lin/ir",
    "lin_util": "lin/ir",
    "lin_util_xform": "lin/ir",
    "linir": "lin/ir",
    "linir_ops": "lin/ir",
    "linrun": "lin/ir",
    "lintext": "lin/ir",
    "lintext_lex": "lin/ir",
    "lintext_print": "lin/ir",
    # 5b. lin/bounds/
    "lin_bounds_ipa": "lin/bounds",
    "lin_bounds_ipa_loopver": "lin/bounds",
    "lin_bounds_ipa_sum": "lin/bounds",
    "lin_proved_elide": "lin/bounds",
    "lin_proved_elide_env": "lin/bounds",
    "lin_proved_elide_facts": "lin/bounds",
    "lin_proved_elide_rewrite": "lin/bounds",
    "lin_proved_elide_summary": "lin/bounds",
    "lin_req_pow2_bce": "lin/bounds",
    "lin_req_pow2_bce_env": "lin/bounds",
    "lin_req_pow2_bce_facts": "lin/bounds",
    "lin_req_pow2_bce_sum": "lin/bounds",
    # 5c. lin/mem/
    "lin_enum_niche_opt": "lin/mem",
    "lin_escape_limb_tail": "lin/mem",
    "lin_idiom_mem": "lin/mem",
    "lin_idiom_mem_icmps": "lin/mem",
    "lin_idiom_mem_loops": "lin/mem",
    "lin_idiom_mem_range": "lin/mem",
    "lin_idiom_mem_util": "lin/mem",
    "lin_mut_inline_fmt": "lin/mem",
    "lin_mut_inline_fmt_rem": "lin/mem",
    "lin_perceus_recycle_narrow": "lin/mem",
    "lin_perceus_recycle_narrow_common": "lin/mem",
    "lin_perceus_recycle_narrow_nar_ana": "lin/mem",
    "lin_perceus_recycle_narrow_nar_dom": "lin/mem",
    "lin_perceus_recycle_narrow_rec_ana": "lin/mem",
    "lin_perceus_recycle_narrow_rec_caller": "lin/mem",
    "lin_perceus_recycle_narrow_rec_loop": "lin/mem",
    "lin_perceus_recycle_narrow_rec_synth": "lin/mem",
    "lin_sroa": "lin/mem",
    "lin_sroa_arr": "lin/mem",
    "lin_sroa_cf": "lin/mem",
    "lin_sroa_header": "lin/mem",
    "lin_sroa_win": "lin/mem",
    # 5d. lin/vec/
    "lin_host_device": "lin/vec",
    "lin_host_device_elem": "lin/vec",
    "lin_host_device_fuse": "lin/vec",
    "lin_host_device_spec": "lin/vec",
    "lin_loop_fusion": "lin/vec",
    "lin_loop_fusion_dep": "lin/vec",
    "lin_loop_fusion_match": "lin/vec",
    "lin_loop_unroll_tile": "lin/vec",
    "lin_loop_unroll_tile_core": "lin/vec",
    "lin_loop_unroll_tile_full": "lin/vec",
    "lin_loop_unroll_tile_jam": "lin/vec",
    "lin_loop_unroll_tile_simd": "lin/vec",
    "lin_sfor": "lin/vec",
    "lin_sfor_lift": "lin/vec",
    "lin_simt": "lin/vec",
    "lin_simt_pass": "lin/vec",
    "lin_slp_vec": "lin/vec",
    "lin_slp_vec_accum": "lin/vec",
    "lin_slp_vec_core": "lin/vec",
    "lin_slp_vec_fused": "lin/vec",
    "lin_slp_vec_tree": "lin/vec",
    "lin_vec_legalize": "lin/vec",
    "lin_vec_legalize_ops": "lin/vec",
    "lin_vplan": "lin/vec",
    # 5e. lin/scalar/
    "lin_block_opt": "lin/scalar",
    "lin_block_opt_env": "lin/scalar",
    "lin_block_opt_joins": "lin/scalar",
    "lin_block_opt_taut": "lin/scalar",
    "lin_intfmt_rev_tbl": "lin/scalar",
    "lin_ivsr_fastmod": "lin/scalar",
    "lin_ivsr_fastmod_ivsr": "lin/scalar",
    "lin_opt": "lin/scalar",
    "lin_opt_bce_po": "lin/scalar",
    "lin_opt_core": "lin/scalar",
    "lin_popcnt_exp_varint": "lin/scalar",
    "lin_range_fp_loop_opt": "lin/scalar",
    "lin_shard_codec": "lin/scalar",
    "lin_trigram_minhash_opt": "lin/scalar",
    # 6. mach/ — Virtual-Register Mach IR, ISel, Optimizers, & RegAlloc
    # 6a. mach/ir/
    "mach": "mach/ir",
    "max_stack_ct": "mach/ir",
    "rt_a64": "mach/ir",
    "rt_net": "mach/ir",
    # 6b. mach/isel/
    "back_ctx": "mach/isel",
    "back_lower": "mach/isel",
    "back_prim": "mach/isel",
    "back_prim_arith": "mach/isel",
    "back_prim_vec": "mach/isel",
    # 6c. mach/opt/
    "mach_f12_opt": "mach/opt",
    "mach_gvn_licm": "mach/opt",
    "mach_heavy_imm_fp": "mach/opt",
    "mach_heavy_imm_fp_core": "mach/opt",
    "mach_ifconv_sched": "mach/opt",
    "mach_ifconv_sched_cfg": "mach/opt",
    "mach_ifconv_sched_loads": "mach/opt",
    "mach_multi_slice_bce": "mach/opt",
    "mach_opt": "mach/opt",
    "mach_pow2_sdiv_2dbce": "mach/opt",
    "mach_pow2_sdiv_2dbce_cfg": "mach/opt",
    "mach_pow2_sdiv_2dbce_lat": "mach/opt",
    "mach_unroll_bce_peep": "mach/opt",
    # 6d. mach/regalloc/
    "regalloc": "mach/regalloc",
    "regalloc_ipa_abi": "mach/regalloc",
    "regalloc_ipa_abi_hoist": "mach/regalloc",
    "regalloc_ipa_abi_opt": "mach/regalloc",
    # 7. codegen/ — Native ISA Encoders, Binary Linkers, Object Cache, Runtime, & GPU Backends
    "a64_enc": "codegen",
    "amdgpu": "codegen",
    "amdgpu_enc": "codegen",
    "anf_gpu": "codegen",
    "c_abi": "codegen",
    "dwarf": "codegen",
    "elf64": "codegen",
    "elf64_cdylib": "codegen",
    "elf64_dyn_exec": "codegen",
    "elf64_reloc_ar": "codegen",
    "elf_import": "codegen",
    "lin_amdgpu": "codegen",
    "lin_ptx": "codegen",
    "macho64": "codegen",
    "max_stack": "codegen",
    "obj_cache": "codegen",
    "pipeline": "codegen",
    "ptx": "codegen",
    "ptx_opt": "codegen",
    "ptx_autolift": "codegen",
    "ptx_lop3": "codegen",
    "rt": "codegen",
    "rt_darwin_a64": "codegen",
    "wasm32": "codegen",
    "x86_64": "codegen",
    "x86_enc": "codegen",
    "x86_evex": "codegen",
    "x86_regalloc": "codegen",
    "x86_rt": "codegen",
    # 8. verify/ — Modular Translation Validators & Backend Certifiers
    "a64_block_cert": "verify",
    "a64_decode_cert": "verify",
    "ad_cert": "verify",
    "anf_cert": "verify",
    "anf_vc_bridge": "verify",
    "enc_verified": "verify",
    "gpu_roofline": "verify",
    "lin_cert": "verify",
    "lin_tv_cert": "verify",
    "loop_simd_tv_cert": "verify",
    "mach_bake_anneal": "verify",
    "mach_cert": "verify",
    "mach_tv_cert": "verify",
    "ptx_tv": "verify",
    "regalloc_cert": "verify",
    "rt_cert": "verify",
    "sim_anf_lin": "verify",
    "sim_lin_opt": "verify",
    "sim_mach_a64": "verify",
    "verified_gpu_rtl": "verify",
    "verified_pipeline": "verify",
    "verified_theorems": "verify",
    "x86_decode_cert": "verify",
    # 9. cli/ — Diagnostics, Package Manager, Entry Driver, & CLI Subcommands
    "cli_asm": "cli",
    "cli_audit": "cli",
    "cli_bench": "cli",
    "cli_bindgen": "cli",
    "cli_doc": "cli",
    "cli_fix": "cli",
    "cli_fix_prune": "cli",
    "cli_fmt": "cli",
    "cli_fuzz": "cli",
    "cli_help": "cli",
    "cli_pkg": "cli",
    "cli_pkg_seal": "cli",
    "cli_profile": "cli",
    "cli_protoc": "cli",
    "cli_replay": "cli",
    "cli_test": "cli",
    "cli_xray": "cli",
    "diag_render": "cli",
    "godel": "cli",
}

# Directories skipped when scanning the repository for path/import rewrites.
SKIP_DIRS = frozenset(
    {
        ".git",
        ".godel-cache",
        "__pycache__",
        "bin",
        "build",
        "build-out",
        "node_modules",
        "std",
        "target",
        "third_party",
    }
)

REWRITE_EXTS = frozenset(
    {
        ".gl",
        ".py",
        ".sh",
        ".html",
        ".md",
        ".txt",
        ".toml",
        ".json",
        ".js",
    }
)


def classify_module(stem: str) -> str:
    """Deterministically classify a `godelc` module stem into `<stage>` or `<stage>/<subdir>`.

    Uses exact classification first, then deterministic suffix/prefix fallback rules so
    any newly added `godelc` module is routed cleanly without manual edits.
    """
    if stem in EXACT_STAGE:
        return EXACT_STAGE[stem]

    # Verification certifiers / translation validators take precedence over stage prefixes
    if (
        stem.endswith("_cert")
        or stem.endswith("_tv")
        or stem.endswith("_vc_bridge")
        or stem.startswith("sim_")
        or stem.startswith("verified_")
        or stem.startswith("tv_")
    ):
        return "verify"

    # CLI & diagnostics
    if stem.startswith("cli_") or stem.startswith("diag_"):
        return "cli"

    # Prover
    if stem.startswith("prover_") or stem.startswith("cic_") or stem.startswith("oblig"):
        return "prove"

    # Frontend
    if (
        stem.startswith("parse_")
        or stem.startswith("scope_")
        or stem.startswith("syn")
        or stem.startswith("fmt_")
        or stem.startswith("lex_")
        or stem.startswith("span")
        or stem.startswith("senv_")
        or stem.endswith("_lint")
    ):
        return "front"

    # Elaborator (5 architectural subsystems)
    if (
        stem == "eload"
        or stem.startswith("eload_")
        or stem == "gmeta"
        or stem.startswith("gmeta_")
        or stem in ("macro_expand", "swiss_idx", "xsha")
    ):
        return "elab/load"
    if (
        stem == "spck"
        or stem.startswith("spck_")
        or stem == "ealias"
        or stem == "emetas"
        or stem == "eface"
        or stem.startswith("eface_")
        or stem == "etypes"
        or stem.startswith("etypes_")
        or stem == "ref_lower"
        or stem.startswith("ref_lower_")
    ):
        return "elab/spec"
    if stem == "xcx" or stem.startswith("xcx_") or stem in (
        "xcon",
        "xfree",
        "xgen",
        "xids",
        "xkey",
        "xnum",
        "xplaces",
        "xval",
    ):
        return "elab/ctx"
    if (
        stem == "xel_par"
        or stem.startswith("xel_par_")
        or stem == "xel_prog"
        or stem.startswith("xel_prog_")
    ):
        return "elab/driver"
    if stem == "xel" or stem.startswith("xel_") or stem.startswith("elab_"):
        return "elab/check"

    # Core ANF passes
    if stem.startswith("anf_") or stem.startswith("pass_") or stem.startswith("ad_"):
        return "anf"

    # Lin IR & mid-end optimizers (5 architectural subsystems)
    if (
        stem.startswith("linir")
        or stem.startswith("lintext")
        or stem in ("lin_builder", "linrun", "construn")
        or stem == "lin_util"
        or stem.startswith("lin_util_")
    ):
        return "lin/ir"
    if (
        stem.startswith("lin_bounds_ipa")
        or stem.startswith("lin_proved_elide")
        or stem.startswith("lin_req_pow2_bce")
    ):
        return "lin/bounds"
    if (
        stem.startswith("lin_perceus_recycle_narrow")
        or stem.startswith("lin_sroa")
        or stem.startswith("lin_idiom_mem")
        or stem in ("lin_enum_niche_opt", "lin_escape_limb_tail")
        or stem.startswith("lin_mut_inline_fmt")
    ):
        return "lin/mem"
    if (
        stem.startswith("lin_vplan")
        or stem.startswith("lin_slp_vec")
        or stem.startswith("lin_loop_fusion")
        or stem.startswith("lin_loop_unroll_tile")
        or stem.startswith("lin_vec_legalize")
        or stem.startswith("lin_sfor")
        or stem.startswith("lin_simt")
        or stem.startswith("lin_host_device")
    ):
        return "lin/vec"
    if stem.startswith("lin_") or stem.startswith("lin"):
        return "lin/scalar"

    # Mach-O container belongs to codegen, NOT mach/
    if stem.startswith("macho"):
        return "codegen"

    # Mach IR, ISel, Optimizers, & RegAlloc (4 architectural subsystems)
    if stem in ("mach", "max_stack_ct", "rt_a64", "rt_net"):
        return "mach/ir"
    if stem.startswith("back_"):
        return "mach/isel"
    if stem == "regalloc" or stem.startswith("regalloc_"):
        return "mach/regalloc"
    if stem.startswith("mach_"):
        return "mach/opt"

    # Codegen: ISA encoders, linkers, runtime, GPU, Wasm, DWARF
    if (
        stem.startswith("elf64")
        or stem.startswith("a64_")
        or stem.startswith("x86_")
        or stem.startswith("rt_")
        or stem.startswith("ptx_")
        or stem.startswith("nvptx")
        or stem.startswith("amdgpu")
        or stem.startswith("wasm")
        or stem.startswith("dwarf")
        or stem.startswith("obj_")
    ):
        return "codegen"

    raise ValueError(
        f"Unclassified godelc module '{stem}.gl'. "
        f"Add it to EXACT_STAGE or prefix rules in scripts/reorganize_godelc_stages.py."
    )


def discover_godelc_modules(
    root: pathlib.Path,
) -> Tuple[
    Dict[str, str],
    List[Tuple[pathlib.Path, pathlib.Path]],
    set[Tuple[str, str]],
    Dict[Tuple[str, str], str],
    Dict[str, Tuple[str, str]],
]:
    """Discover all `godelc` `.gl` files (flat, staged, and nested under stage subdirs).

    Returns:
      - `unique_mod_to_loc`: mapping `stem -> "<stage>"` or `"<stage>/<subdir>"` for unambiguous stems
      - `moves`: sorted list of `(src_rel, dst_rel)` moves needed (including redundant prefix strips)
      - `valid_modules`: set of canonical `(loc, stem)` pairs present in the repository
      - `loc_old_to_new`: mapping `(expected_loc, old_prefixed_stem) -> target_stem`
      - `unique_old_to_target`: mapping unambiguous `old_prefixed_stem -> (expected_loc, target_stem)`
    """
    godelc_dir = root / "godelc"
    if not godelc_dir.is_dir():
        raise FileNotFoundError(f"Missing godelc directory at {godelc_dir}")

    stem_locs: Dict[str, List[str]] = {}
    valid_modules: set[Tuple[str, str]] = set()
    moves: List[Tuple[pathlib.Path, pathlib.Path]] = []
    loc_old_to_new: Dict[Tuple[str, str], str] = {}
    old_stem_targets: Dict[str, List[Tuple[str, str]]] = {}

    for p in sorted(godelc_dir.rglob("*.gl")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        # Skip package build manifest `godelc/build.gl`
        if rel == pathlib.Path("godelc/build.gl"):
            continue
        if rel == pathlib.Path("godelc/boot/godel.gl"):
            stem_locs.setdefault("godel", []).append("cli")
            valid_modules.add(("cli", "godel"))
            moves.append((rel, pathlib.Path("godelc/cli/godel.gl")))
            continue
        stem = p.stem
        parts = rel.parts  # ("godelc", ..., "<stem>.gl")
        current_loc = "/".join(parts[1:-1]) if len(parts) > 2 else ""
        if current_loc in CANONICAL_LOCS:
            expected_loc = current_loc
            pref = REDUNDANT_PREFIXES.get(expected_loc)
            target_stem = stem
            if pref and stem.startswith(pref):
                cand = stem[len(pref) :]
                if cand and cand not in RESERVED_STEMS:
                    target_stem = cand
        else:
            expected_loc = classify_module(stem)
            pref = REDUNDANT_PREFIXES.get(expected_loc)
            target_stem = stem
            if pref and stem.startswith(pref):
                cand = stem[len(pref) :]
                if cand and cand not in RESERVED_STEMS:
                    target_stem = cand
        stem_locs.setdefault(target_stem, []).append(expected_loc)
        valid_modules.add((expected_loc, target_stem))
        if stem != target_stem:
            loc_old_to_new[(expected_loc, stem)] = target_stem
            old_stem_targets.setdefault(stem, []).append((expected_loc, target_stem))
        expected_rel = pathlib.Path("godelc") / pathlib.Path(expected_loc) / f"{target_stem}.gl"
        if rel != expected_rel:
            moves.append((rel, expected_rel))

    # Also record stale prefixed stems for already-stripped modules so `--check`
    # catches and `--apply` rewrites any lingering prefixed imports or paths.
    for expected_loc, target_stem in sorted(valid_modules):
        pref = REDUNDANT_PREFIXES.get(expected_loc)
        if pref and not target_stem.startswith(pref) and target_stem not in RESERVED_STEMS:
            old_stem = f"{pref}{target_stem}"
            if (expected_loc, old_stem) not in valid_modules:
                loc_old_to_new[(expected_loc, old_stem)] = target_stem
                targets = old_stem_targets.setdefault(old_stem, [])
                if (expected_loc, target_stem) not in targets:
                    targets.append((expected_loc, target_stem))

    unique_mod_to_loc = {
        stem: locs[0] for stem, locs in stem_locs.items() if len(set(locs)) == 1
    }
    unique_old_to_target = {
        old: tgts[0] for old, tgts in old_stem_targets.items() if len(set(tgts)) == 1
    }
    moves.sort()
    return unique_mod_to_loc, moves, valid_modules, loc_old_to_new, unique_old_to_target


def _py_loc_parts(loc: str, q: str, sep: str) -> str:
    """Format a location (`elab/load` or `front`) as quoted Python path segments."""
    return sep.join(f"{q}{part}{q}" for part in loc.split("/"))


def build_rewriters(
    mod_to_loc: Dict[str, str],
    valid_modules: set[Tuple[str, str]],
    loc_old_to_new: Dict[Tuple[str, str], str],
    unique_old_to_target: Dict[str, Tuple[str, str]],
):
    """Build compiled, 100%-idempotent regex rewriters for all path & module conventions."""
    stage_alt = "|".join(STAGES)
    subdir_alt = "|".join(sorted(ALL_SUBDIRS))

    # 1. Dotted module references (handles flat, 3-segment staged, and 4-segment nested,
    #    including stage/subdir/module name overlaps such as `mach.mach` and `mach.regalloc.regalloc`).
    dot_re = re.compile(
        r"(?<![A-Za-z0-9_])godelc\.([A-Za-z_][A-Za-z0-9_]*)(?:\.([A-Za-z_][A-Za-z0-9_]*))?(?:\.([A-Za-z_][A-Za-z0-9_]*))?(?![A-Za-z0-9_])"
    )

    def _rewrite_dotted(s1: str, s2: Optional[str], s3: Optional[str], dot: str, orig: str) -> str:
        if s1 == "boot" and s2 == "godel":
            tail = f"{dot}{s3}" if s3 is not None else ""
            return f"godelc{dot}cli{dot}godel{tail}"
        if s1 in STAGE_SET:
            # Already 4-segment nested (`godelc.<stage>.<subdir>.<mod>`)?
            if s2 is not None and s2 in STAGE_SUBDIRS.get(s1, ()) and s3 is not None:
                loc = f"{s1}/{s2}"
                if (loc, s3) in valid_modules:
                    return orig
                if (loc, s3) in loc_old_to_new:
                    return f"godelc{dot}{s1}{dot}{s2}{dot}{loc_old_to_new[(loc, s3)]}"
                if s3 in unique_old_to_target:
                    target_loc, new_stem = unique_old_to_target[s3]
                    target_dot = target_loc.replace("/", dot)
                    return f"godelc{dot}{target_dot}{dot}{new_stem}"
                if s3 in mod_to_loc:
                    target_dot = mod_to_loc[s3].replace("/", dot)
                    return f"godelc{dot}{target_dot}{dot}{s3}"
                return orig
            # Already 3-segment staged (`godelc.<stage>.<mod>` or `godelc.<stage>.<mod>.<Item>`)?
            if s2 is not None:
                if (s1, s2) in valid_modules:
                    return orig
                if (s1, s2) in loc_old_to_new:
                    tail = f"{dot}{s3}" if s3 is not None else ""
                    return f"godelc{dot}{s1}{dot}{loc_old_to_new[(s1, s2)]}{tail}"
                if s2 in unique_old_to_target:
                    target_loc, new_stem = unique_old_to_target[s2]
                    target_dot = target_loc.replace("/", dot)
                    tail = f"{dot}{s3}" if s3 is not None else ""
                    return f"godelc{dot}{target_dot}{dot}{new_stem}{tail}"
                if s2 in mod_to_loc:
                    target_dot = mod_to_loc[s2].replace("/", dot)
                    tail = f"{dot}{s3}" if s3 is not None else ""
                    return f"godelc{dot}{target_dot}{dot}{s2}{tail}"
                return orig
            # Bare module whose stem equals its own stage name (`godelc.anf`, `godelc.mach`)
            if s2 is None and s1 in mod_to_loc and stage_of_loc(mod_to_loc[s1]) == s1:
                target_dot = mod_to_loc[s1].replace("/", dot)
                return f"godelc{dot}{target_dot}{dot}{s1}"
            return orig
        if s1 in unique_old_to_target:
            target_loc, new_stem = unique_old_to_target[s1]
            target_dot = target_loc.replace("/", dot)
            tail = "".join(f"{dot}{x}" for x in (s2, s3) if x is not None)
            return f"godelc{dot}{target_dot}{dot}{new_stem}{tail}"
        if s1 in mod_to_loc and s1 not in ("godel", "rt"):
            target_dot = mod_to_loc[s1].replace("/", dot)
            tail = "".join(f"{dot}{x}" for x in (s2, s3) if x is not None)
            return f"godelc{dot}{target_dot}{dot}{s1}{tail}"
        return orig

    def repl_dot(m: re.Match[str]) -> str:
        return _rewrite_dotted(m.group(1), m.group(2), m.group(3), ".", m.group(0))

    # 1b. Regex-escaped dotted module paths (`godelc\.mod` in `.py`/`.sh` regexes):
    esc_dot_re = re.compile(
        r"(?<![A-Za-z0-9_])godelc\\\.([A-Za-z_][A-Za-z0-9_]*)(?:\\\.([A-Za-z_][A-Za-z0-9_]*))?(?:\\\.([A-Za-z_][A-Za-z0-9_]*))?(?![A-Za-z0-9_])"
    )

    def repl_esc_dot(m: re.Match[str]) -> str:
        return _rewrite_dotted(m.group(1), m.group(2), m.group(3), r"\.", m.group(0))

    # 2. Slash paths (including regex-escaped `\.gl` in `.py`/`.sh` scripts):
    boot_slash_re = re.compile(r"(?<![A-Za-z0-9_])godelc/boot/godel(\\?\.)gl(?![A-Za-z0-9_])")
    nested_slash_re = re.compile(
        rf"(?<![A-Za-z0-9_])godelc/({stage_alt})/({subdir_alt})/([A-Za-z_][A-Za-z0-9_]*)(\\?\.)gl(?![A-Za-z0-9_])"
    )
    staged_slash_re = re.compile(
        rf"(?<![A-Za-z0-9_])godelc/({stage_alt})/([A-Za-z_][A-Za-z0-9_]*)(\\?\.)gl(?![A-Za-z0-9_])"
    )
    flat_slash_re = re.compile(
        r"(?<![A-Za-z0-9_])godelc/([A-Za-z_][A-Za-z0-9_]*)(\\?\.)gl(?![A-Za-z0-9_])"
    )

    def repl_nested_slash(m: re.Match[str]) -> str:
        old_stage, old_sub, mod, dot = m.group(1), m.group(2), m.group(3), m.group(4)
        loc = f"{old_stage}/{old_sub}"
        if (loc, mod) in valid_modules:
            return m.group(0)
        if (loc, mod) in loc_old_to_new:
            return f"godelc/{loc}/{loc_old_to_new[(loc, mod)]}{dot}gl"
        if mod in unique_old_to_target:
            target_loc, new_stem = unique_old_to_target[mod]
            return f"godelc/{target_loc}/{new_stem}{dot}gl"
        target_loc = mod_to_loc.get(mod)
        if target_loc is not None and target_loc != loc:
            return f"godelc/{target_loc}/{mod}{dot}gl"
        return m.group(0)

    def repl_staged_slash(m: re.Match[str]) -> str:
        old_stage, mod, dot = m.group(1), m.group(2), m.group(3)
        if (old_stage, mod) in valid_modules:
            return m.group(0)
        if (old_stage, mod) in loc_old_to_new:
            return f"godelc/{old_stage}/{loc_old_to_new[(old_stage, mod)]}{dot}gl"
        if mod in unique_old_to_target:
            target_loc, new_stem = unique_old_to_target[mod]
            return f"godelc/{target_loc}/{new_stem}{dot}gl"
        target_loc = mod_to_loc.get(mod)
        if target_loc is not None and target_loc != old_stage:
            return f"godelc/{target_loc}/{mod}{dot}gl"
        return m.group(0)

    def repl_flat_slash(m: re.Match[str]) -> str:
        mod, dot = m.group(1), m.group(2)
        if mod in unique_old_to_target:
            target_loc, new_stem = unique_old_to_target[mod]
            return f"godelc/{target_loc}/{new_stem}{dot}gl"
        target_loc = mod_to_loc.get(mod)
        if target_loc is not None:
            return f"godelc/{target_loc}/{mod}{dot}gl"
        return m.group(0)

    # 3. Python Path `/` joins:
    py_path_boot_re = re.compile(
        r'(["\'])godelc\1(\s*/\s*)(["\'])boot\3(\s*/\s*)(["\'])godel\.gl\5'
    )
    py_path_nested_re = re.compile(
        rf'(["\'])godelc\1(\s*/\s*)(["\'])({stage_alt})\3(\s*/\s*)(["\'])({subdir_alt})\6(\s*/\s*)(["\'])([A-Za-z_][A-Za-z0-9_]*)\.gl\9'
    )
    py_path_staged_re = re.compile(
        rf'(["\'])godelc\1(\s*/\s*)(["\'])({stage_alt})\3(\s*/\s*)(["\'])([A-Za-z_][A-Za-z0-9_]*)\.gl\6'
    )
    py_path_flat_re = re.compile(
        r'(["\'])godelc\1(\s*/\s*)(["\'])([A-Za-z_][A-Za-z0-9_]*)\.gl\3'
    )

    def repl_py_path_nested(m: re.Match[str]) -> str:
        q1, sep1, q2, old_stage, _sep2, _q3, old_sub, _sep3, q4, mod = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
            m.group(6),
            m.group(7),
            m.group(8),
            m.group(9),
            m.group(10),
        )
        loc = f"{old_stage}/{old_sub}"
        if (loc, mod) in valid_modules:
            return m.group(0)
        if (loc, mod) in loc_old_to_new:
            parts = _py_loc_parts(loc, q2, sep1)
            return f"{q1}godelc{q1}{sep1}{parts}{sep1}{q4}{loc_old_to_new[(loc, mod)]}.gl{q4}"
        if mod in unique_old_to_target:
            target_loc, new_stem = unique_old_to_target[mod]
            parts = _py_loc_parts(target_loc, q2, sep1)
            return f"{q1}godelc{q1}{sep1}{parts}{sep1}{q4}{new_stem}.gl{q4}"
        target_loc = mod_to_loc.get(mod)
        if target_loc is not None and target_loc != loc:
            parts = _py_loc_parts(target_loc, q2, sep1)
            return f"{q1}godelc{q1}{sep1}{parts}{sep1}{q4}{mod}.gl{q4}"
        return m.group(0)

    def repl_py_path_staged(m: re.Match[str]) -> str:
        q1, sep1, q2, old_stage, _sep2, q3, mod = (
            m.group(1),
            m.group(2),
            m.group(3),
            m.group(4),
            m.group(5),
            m.group(6),
            m.group(7),
        )
        if (old_stage, mod) in valid_modules:
            return m.group(0)
        if (old_stage, mod) in loc_old_to_new:
            parts = _py_loc_parts(old_stage, q2, sep1)
            return f"{q1}godelc{q1}{sep1}{parts}{sep1}{q3}{loc_old_to_new[(old_stage, mod)]}.gl{q3}"
        if mod in unique_old_to_target:
            target_loc, new_stem = unique_old_to_target[mod]
            parts = _py_loc_parts(target_loc, q2, sep1)
            return f"{q1}godelc{q1}{sep1}{parts}{sep1}{q3}{new_stem}.gl{q3}"
        target_loc = mod_to_loc.get(mod)
        if target_loc is not None and target_loc != old_stage:
            parts = _py_loc_parts(target_loc, q2, sep1)
            return f"{q1}godelc{q1}{sep1}{parts}{sep1}{q3}{mod}.gl{q3}"
        return m.group(0)

    def repl_py_path_flat(m: re.Match[str]) -> str:
        q1, sep, q2, mod = m.group(1), m.group(2), m.group(3), m.group(4)
        if mod in unique_old_to_target:
            target_loc, new_stem = unique_old_to_target[mod]
            parts = _py_loc_parts(target_loc, q2, sep)
            return f"{q1}godelc{q1}{sep}{parts}{sep}{q2}{new_stem}.gl{q2}"
        target_loc = mod_to_loc.get(mod)
        if target_loc is not None:
            parts = _py_loc_parts(target_loc, q2, sep)
            return f"{q1}godelc{q1}{sep}{parts}{sep}{q2}{mod}.gl{q2}"
        return m.group(0)

    # 4. Python `os.path.join` comma joins:
    py_join_boot_re = re.compile(
        r'(["\'])godelc\1(\s*,\s*)(["\'])boot\3(\s*,\s*)(["\'])godel\.gl\5'
    )
    py_join_nested_re = re.compile(
        rf'(["\'])godelc\1(\s*,\s*)(["\'])({stage_alt})\3(\s*,\s*)(["\'])({subdir_alt})\6(\s*,\s*)(["\'])([A-Za-z_][A-Za-z0-9_]*)\.gl\9'
    )
    py_join_staged_re = re.compile(
        rf'(["\'])godelc\1(\s*,\s*)(["\'])({stage_alt})\3(\s*,\s*)(["\'])([A-Za-z_][A-Za-z0-9_]*)\.gl\6'
    )
    py_join_flat_re = re.compile(
        r'(["\'])godelc\1(\s*,\s*)(["\'])([A-Za-z_][A-Za-z0-9_]*)\.gl\3'
    )

    def rewrite_text(text: str, rel_posix: str) -> str:
        out = boot_slash_re.sub(r"godelc/cli/godel\1gl", text)
        out = nested_slash_re.sub(repl_nested_slash, out)
        out = staged_slash_re.sub(repl_staged_slash, out)
        out = flat_slash_re.sub(repl_flat_slash, out)
        out = dot_re.sub(repl_dot, out)
        if rel_posix.endswith((".py", ".sh")):
            out = esc_dot_re.sub(repl_esc_dot, out)
        if rel_posix.endswith(".py"):
            out = py_path_boot_re.sub(r"\1godelc\1\2\3cli\3\4\5godel.gl\5", out)
            out = py_path_nested_re.sub(repl_py_path_nested, out)
            out = py_path_staged_re.sub(repl_py_path_staged, out)
            out = py_path_flat_re.sub(repl_py_path_flat, out)
            out = py_join_boot_re.sub(r"\1godelc\1\2\3cli\3\4\5godel.gl\5", out)
            out = py_join_nested_re.sub(repl_py_path_nested, out)
            out = py_join_staged_re.sub(repl_py_path_staged, out)
            out = py_join_flat_re.sub(repl_py_path_flat, out)
        return out

    return rewrite_text


def apply_special_rewrites(rel_posix: str, text: str, verified_theorems_sha: Optional[str]) -> str:
    """Idempotent targeted updates for glob patterns, docs badges, and hash locks."""
    if rel_posix == "docs/compiler_journey.html":
        text = text.replace("godelc/*.gl", "godelc/**/*.gl")
        text = text.replace("godelc/parse_*.gl", "godelc/front/parse_*.gl")
        text = text.replace("godelc/xel_*.gl", "godelc/elab/check/xel_*.gl")
        text = text.replace("godelc/elab/xel_*.gl", "godelc/elab/check/xel_*.gl")
        text = text.replace("godelc/spck_*.gl", "godelc/elab/spec/spck_*.gl")
        text = text.replace("godelc/elab/spck_*.gl", "godelc/elab/spec/spck_*.gl")
    elif rel_posix == "godelc/build.gl":
        text = text.replace('b.glob("lin/*.gl")', 'b.glob("lin/**/*.gl")')
        text = text.replace('b.glob("elab/*.gl")', 'b.glob("elab/**/*.gl")')
        text = text.replace('b.glob("mach/*.gl")', 'b.glob("mach/**/*.gl")')
    elif rel_posix in ("godelc/cli/cli_help.gl", "godelc/cli/help.gl"):
        text = text.replace(
            '"godel fmt --check godelc/*.gl"',
            '"godel fmt --check godelc/"',
        )
    elif rel_posix == "scripts/check.d/selfhost.sh":
        text = text.replace(
            "for f in godelc/*.gl godelc/boot/*.gl; do",
            "for f in $(find godelc -mindepth 2 -name '*.gl' | sort); do",
        )
        text = text.replace(
            "for f in godelc/*/*.gl; do",
            "for f in $(find godelc -mindepth 2 -name '*.gl' | sort); do",
        )
    elif rel_posix == "scripts/ci_prove_workspace.py":
        text = text.replace(
            'if len(parts) == 3 and parts[0] == "godelc":',
            'if len(parts) >= 3 and parts[0] == "godelc":',
        )
        text = text.replace(
            '+ glob.glob("godelc/*/*.gl")',
            '+ glob.glob("godelc/**/*.gl", recursive=True)',
        )
    elif rel_posix == "scripts/check_inputs.txt":
        text = text.replace(
            "hook-backend godelc/ godelc/boot/",
            "hook-backend godelc/ godelc/cli/",
        )
    elif rel_posix == "scripts/verify_godelc_100pct.py" and verified_theorems_sha is not None:
        text = re.sub(
            r'(VERIFIED_THEOREMS_SHA256\s*=\s*\(\s*\n\s*")([0-9a-f]{64})("\s*\n\s*\))',
            rf"\g<1>{verified_theorems_sha}\g<3>",
            text,
        )
    return text


def iter_repo_text_files(root: pathlib.Path) -> List[pathlib.Path]:
    """Deterministically enumerate candidate text files across the repository."""
    self_rel = pathlib.Path("scripts/reorganize_godelc_stages.py")
    results: List[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        dp = pathlib.Path(dirpath)
        for fn in sorted(filenames):
            p = dp / fn
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(root)
            if rel == self_rel:
                continue
            if p.suffix in REWRITE_EXTS:
                results.append(rel)
    return results


def _bridge_rewrite_std_deps(root: pathlib.Path, dest: pathlib.Path, rewrite_fn) -> None:
    """Copy top-level `.gl` deps (`std`, `gkernel`) into a Stage-0 bridge with header rewrites."""
    for dep in ("std", "gkernel"):
        src_dep = root / dep
        if not src_dep.exists():
            continue
        dst_dep = dest / dep
        for p in sorted(src_dep.rglob("*.gl")):
            if not p.is_file():
                continue
            rel = p.relative_to(src_dep)
            out_p = dst_dep / rel
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(rewrite_fn(p.read_text(encoding="utf-8")), encoding="utf-8")


def _build_bridge_stem_map(root: pathlib.Path, mode: str) -> Dict[Tuple[str, str], str]:
    """Compute collision-free, seed-compatible bridge stems for `(loc, stem)` pairs.

    For `mode == "flat"` (all modules under `godelc/<stem>.gl`) and `mode == "stage"`
    (all modules under `godelc/<stage>/<stem>.gl`), restores a module's original
    redundant prefix from `REDUNDANT_PREFIXES` whenever its stripped stem collides
    in the target directory or is an audited raw-memory module (`PREFIX_BRIDGE_AUDITED_MODS`).
    """
    modules: List[Tuple[str, str]] = []
    for stage in STAGES:
        sdir = root / "godelc" / stage
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*.gl")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            if rel == pathlib.Path("godelc/build.gl"):
                continue
            loc = "/".join(rel.parts[1:-1])
            modules.append((loc, p.stem))

    bucket_counts: Dict[Tuple[str, str], int] = {}
    for loc, stem in modules:
        bucket = ("", stem) if mode == "flat" else (stage_of_loc(loc), stem)
        bucket_counts[bucket] = bucket_counts.get(bucket, 0) + 1

    stem_map: Dict[Tuple[str, str], str] = {}
    used_targets: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for loc, stem in modules:
        bucket = ("", stem) if mode == "flat" else (stage_of_loc(loc), stem)
        rel_posix = f"godelc/{loc}/{stem}.gl"
        needs_prefix = bucket_counts[bucket] > 1 or rel_posix in PREFIX_BRIDGE_AUDITED_MODS
        out_stem = stem
        if needs_prefix:
            pref = REDUNDANT_PREFIXES.get(loc)
            if pref and not stem.startswith(pref):
                out_stem = f"{pref}{stem}"
        target_key = ("" if mode == "flat" else stage_of_loc(loc), out_stem)
        if target_key in used_targets:
            prev_loc, prev_stem = used_targets[target_key]
            raise ValueError(
                f"{mode} bridge filename collision on '{out_stem}.gl': "
                f"godelc/{prev_loc}/{prev_stem}.gl vs godelc/{loc}/{stem}.gl"
            )
        used_targets[target_key] = (loc, stem)
        stem_map[(loc, stem)] = out_stem
    return stem_map


def make_flat_bridge(root: pathlib.Path, dest: pathlib.Path) -> None:
    """Create a temporary flat Stage-0 bootstrap bridge directory in `dest`.

    Used automatically by `scripts/bootstrap.sh` ONLY when the seed binary predates the
    9-stage reorganization (i.e. expects `godelc/rt.gl` and flat `godelc.<mod>` names in
    its compiled `is_audited_godelc_raw_module` check). Restores original prefixed names
    for colliding stripped stems and audited raw modules so no files overwrite each other.
    Never mutates `root`.
    """
    discover_godelc_modules(root)
    stem_map = _build_bridge_stem_map(root, "flat")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "godelc" / "boot").mkdir(parents=True, exist_ok=True)

    stage_alt = "|".join(STAGES)
    subdir_alt = "|".join(sorted(ALL_SUBDIRS))
    mod_header_re = re.compile(
        rf"^(\s*(?:pub\s+)?(?:module|import|open|from)\s+)godelc\.({stage_alt})(?:\.({subdir_alt}))?\.([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])(.*)$",
        re.M,
    )
    sel_imp_re = re.compile(
        r"^import\s+([A-Za-z_][A-Za-z0-9_.]*)\.\{([^}\n]*)\}[ \t]*$",
        re.M,
    )

    def relax_sel(m: re.Match[str]) -> str:
        mod, items = m.group(1), m.group(2)
        if re.search(r"\bas\b", items):
            return m.group(0)
        return f"import {mod}"

    def flatten_headers(src: str) -> str:
        def repl(m: re.Match[str]) -> str:
            kw_sp, stage, sub, mod, rest = (
                m.group(1),
                m.group(2),
                m.group(3),
                m.group(4),
                m.group(5),
            )
            if sub is not None and sub not in STAGE_SUBDIRS.get(stage, ()):
                return m.group(0)
            loc = f"{stage}/{sub}" if sub is not None else stage
            if loc == "cli" and mod == "godel":
                return f"{kw_sp}godelc.boot.godel{rest}"
            out_stem = stem_map.get((loc, mod), mod)
            rest_code = rest.split("//", 1)[0].strip()
            if "import" in kw_sp and rest_code == "" and out_stem != mod:
                return f"{kw_sp}godelc.{out_stem} as {mod}{rest}"
            return f"{kw_sp}godelc.{out_stem}{rest}"

        out = mod_header_re.sub(repl, src)
        return sel_imp_re.sub(relax_sel, out)

    _bridge_rewrite_std_deps(root, dest, flatten_headers)

    # Copy all staged/nested godelc modules into flat `dest/godelc/<out_stem>.gl` (and `boot/godel.gl`),
    # flattening ONLY `module`/`import`/`open`/`from` lines so the pre-reorg seed accepts them
    # while the compiled bridge binary natively uses `godelc/codegen/rt.gl` and canonical audited names!
    for stage in STAGES:
        sdir = root / "godelc" / stage
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*.gl")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            loc = "/".join(rel.parts[1:-1])
            out_stem = stem_map[(loc, p.stem)]
            raw = p.read_text(encoding="utf-8")
            flat_text = flatten_headers(raw)
            if stage == "cli" and p.name == "godel.gl":
                out_path = dest / "godelc" / "boot" / "godel.gl"
            else:
                out_path = dest / "godelc" / f"{out_stem}.gl"
            if out_path.exists():
                raise FileExistsError(f"Flat bridge overwrite detected for {out_path}")
            out_path.write_text(flat_text, encoding="utf-8")

    # Verify bridge entry and runtime exist.
    if not (dest / "godelc" / "boot" / "godel.gl").is_file():
        raise FileNotFoundError(f"Bridge missing godelc/boot/godel.gl in {dest}")
    if not (dest / "godelc" / "rt.gl").is_file():
        raise FileNotFoundError(f"Bridge missing godelc/rt.gl in {dest}")
    print("godelc/boot/godel.gl")


def make_stage_bridge(root: pathlib.Path, dest: pathlib.Path) -> None:
    """Create a temporary 9-stage-flat Stage-0 bootstrap bridge directory in `dest`.

    Used automatically when a 9-stage seed binary predates the `elab/*`, `lin/*`, `mach/*`
    subdirectory split (i.e. its compiled `is_audited_godelc_raw_module` expects 3-segment
    `godelc.elab.eload`, `godelc.elab.xel_par`, `godelc.lin.lin_opt`). Restores original
    prefixed names for colliding stripped stems (e.g. `elab/check/core.gl` vs
    `elab/spec/core.gl`) and audited raw modules so no files overwrite each other.
    Never mutates `root`.
    """
    discover_godelc_modules(root)
    stem_map = _build_bridge_stem_map(root, "stage")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for stage in STAGES:
        (dest / "godelc" / stage).mkdir(parents=True, exist_ok=True)

    stage_alt = "|".join(STAGES)
    subdir_alt = "|".join(sorted(ALL_SUBDIRS))
    mod_header_re = re.compile(
        rf"^(\s*(?:pub\s+)?(?:module|import|open|from)\s+)godelc\.({stage_alt})(?:\.({subdir_alt}))?\.([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_])(.*)$",
        re.M,
    )
    sel_imp_re = re.compile(
        r"^import\s+([A-Za-z_][A-Za-z0-9_.]*)\.\{([^}\n]*)\}[ \t]*$",
        re.M,
    )

    def relax_sel(m: re.Match[str]) -> str:
        mod, items = m.group(1), m.group(2)
        if re.search(r"\bas\b", items):
            return m.group(0)
        return f"import {mod}"

    def flatten_subdir_headers(src: str) -> str:
        def repl(m: re.Match[str]) -> str:
            kw_sp, stage, sub, mod, rest = (
                m.group(1),
                m.group(2),
                m.group(3),
                m.group(4),
                m.group(5),
            )
            if sub is not None and sub not in STAGE_SUBDIRS.get(stage, ()):
                return m.group(0)
            loc = f"{stage}/{sub}" if sub is not None else stage
            out_stem = stem_map.get((loc, mod), mod)
            rest_code = rest.split("//", 1)[0].strip()
            if "import" in kw_sp and rest_code == "" and out_stem != mod:
                return f"{kw_sp}godelc.{stage}.{out_stem} as {mod}{rest}"
            return f"{kw_sp}godelc.{stage}.{out_stem}{rest}"

        out = mod_header_re.sub(repl, src)
        return sel_imp_re.sub(relax_sel, out)

    _bridge_rewrite_std_deps(root, dest, flatten_subdir_headers)

    for stage in STAGES:
        sdir = root / "godelc" / stage
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*.gl")):
            if not p.is_file():
                continue
            rel = p.relative_to(root)
            loc = "/".join(rel.parts[1:-1])
            out_stem = stem_map[(loc, p.stem)]
            raw = p.read_text(encoding="utf-8")
            flat_text = flatten_subdir_headers(raw)
            out_path = dest / "godelc" / stage / f"{out_stem}.gl"
            if out_path.exists():
                raise FileExistsError(f"Stage bridge overwrite detected for {out_path}")
            out_path.write_text(flat_text, encoding="utf-8")

    if not (dest / "godelc" / "cli" / "godel.gl").is_file():
        raise FileNotFoundError(f"Stage bridge missing godelc/cli/godel.gl in {dest}")
    if not (dest / "godelc" / "codegen" / "rt.gl").is_file():
        raise FileNotFoundError(f"Stage bridge missing godelc/codegen/rt.gl in {dest}")
    print("godelc/cli/godel.gl")


def make_prefix_bridge(root: pathlib.Path, dest: pathlib.Path) -> None:
    """Create a temporary Stage-0 bridge directory in `dest` for pre-prefix-strip seeds.

    Used automatically by `scripts/bootstrap.sh` and CI when the seed binary predates
    the `godelc/` filename prefix strip (i.e. its compiled `is_audited_godelc_raw_module`
    expects `godelc.lin.scalar.lin_opt`, `godelc.elab.driver.xel_par`,
    `godelc.prove.prover_par`, `godelc.cli.cli_profile`). Reverts ONLY those 4 audited
    modules' filenames and `module`/`import`/`open`/`from` headers in `dest` while
    keeping `godelc/front/intrinsic_spec.gl`'s updated allowlist intact, so the compiled
    Stage-0 bridge binary natively accepts the stripped canonical module names!
    Never mutates `root`.
    """
    discover_godelc_modules(root)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)

    new_to_old = {new_mod: old_mod for new_mod, old_mod in PREFIX_BRIDGE_AUDITED_MODS.values()}
    mod_alt = "|".join(re.escape(k) for k in sorted(new_to_old.keys(), key=len, reverse=True))
    hdr_re = re.compile(
        rf"^(\s*(?:pub\s+)?(?:module|import|open|from)\s+)({mod_alt})(?![A-Za-z0-9_])(.*)$",
        re.M,
    )

    def rewrite_bridge_headers(src: str) -> str:
        def repl(m: re.Match[str]) -> str:
            kw_sp, mod, rest = m.group(1), m.group(2), m.group(3)
            old_mod = new_to_old[mod]
            rest_code = rest.split("//", 1)[0].strip()
            # Bare `import godelc.lin.scalar.opt` -> `import godelc.lin.scalar.lin_opt as opt`
            if "import" in kw_sp and rest_code == "":
                leaf = mod.split(".")[-1]
                return f"{kw_sp}{old_mod} as {leaf}{rest}"
            return f"{kw_sp}{old_mod}{rest}"

        return hdr_re.sub(repl, src)

    _bridge_rewrite_std_deps(root, dest, rewrite_bridge_headers)

    for stage in STAGES:
        sdir = root / "godelc" / stage
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*.gl")):
            if not p.is_file():
                continue
            rel_posix = p.relative_to(root).as_posix()
            raw = p.read_text(encoding="utf-8")
            rewritten = rewrite_bridge_headers(raw)
            if rel_posix in PREFIX_BRIDGE_AUDITED_MODS:
                old_mod = PREFIX_BRIDGE_AUDITED_MODS[rel_posix][1]
                out_path = dest / (old_mod.replace(".", "/") + ".gl")
            else:
                out_path = dest / rel_posix
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(rewritten, encoding="utf-8")

    if not (dest / "godelc" / "cli" / "godel.gl").is_file():
        raise FileNotFoundError(f"Prefix bridge missing godelc/cli/godel.gl in {dest}")
    if not (dest / "godelc" / "codegen" / "rt.gl").is_file():
        raise FileNotFoundError(f"Prefix bridge missing godelc/codegen/rt.gl in {dest}")
    print("godelc/cli/godel.gl")


def check_stage_dag(root: pathlib.Path) -> Tuple[List[str], List[str]]:
    """Verify strict 9-stage topological DAG (0 upward back-edges) and 0 reserved filenames."""
    imp_open_re = re.compile(
        r"^\s*(?:pub\s+)?(?:import|open)\s+godelc\.([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z0-9_.]+)",
        re.M,
    )
    from_imp_re = re.compile(
        r"^\s*(?:pub\s+)?from\s+godelc\.([A-Za-z_][A-Za-z0-9_]*)(?:\.([A-Za-z0-9_.]+))?\s+import\b",
        re.M,
    )
    back_edges: List[str] = []
    reserved_mods: List[str] = []
    godelc_dir = root / "godelc"
    for stage in STAGES:
        sdir = godelc_dir / stage
        if not sdir.is_dir():
            continue
        for p in sorted(sdir.rglob("*.gl")):
            if not p.is_file():
                continue
            rel_str = p.relative_to(root).as_posix()
            if p.name in ("build.gl", "workspace.gl"):
                reserved_mods.append(rel_str)
            txt = p.read_text(encoding="utf-8")
            for rx in (imp_open_re, from_imp_re):
                for m in rx.finditer(txt):
                    dst_stage = m.group(1)
                    dst_rest = m.group(2) or "*"
                    if dst_stage in STAGE_RANK and dst_stage != stage:
                        if STAGE_RANK[stage] < STAGE_RANK[dst_stage]:
                            back_edges.append(
                                f"{rel_str} -> godelc.{dst_stage}.{dst_rest} "
                                f"({stage}[{STAGE_RANK[stage]}] < {dst_stage}[{STAGE_RANK[dst_stage]}])"
                            )
    # Also forbid std/build.gl as a regular module (std/gbuild.gl owns `module std.gbuild`).
    std_build = root / "std" / "build.gl"
    if std_build.is_file():
        txt = std_build.read_text(encoding="utf-8")
        if re.search(r"^\s*module\s+std\.build\b", txt, re.M):
            reserved_mods.append("std/build.gl (regular module; must be std/gbuild.gl)")
    return back_edges, reserved_mods


def run_migration(root: pathlib.Path, dry_run: bool, check_only: bool) -> int:
    t0 = time.monotonic()
    mod_to_loc, moves, valid_modules, loc_old_to_new, unique_old_to_target = (
        discover_godelc_modules(root)
    )
    rewrite_text = build_rewriters(
        mod_to_loc, valid_modules, loc_old_to_new, unique_old_to_target
    )

    # 1. Execute (or preview) file moves
    if not dry_run and not check_only:
        for stage in STAGES:
            (root / "godelc" / stage).mkdir(parents=True, exist_ok=True)
            for sub in STAGE_SUBDIRS.get(stage, ()):
                (root / "godelc" / stage / sub).mkdir(parents=True, exist_ok=True)
        for src_rel, dst_rel in moves:
            src_abs = root / src_rel
            dst_abs = root / dst_rel
            dst_abs.parent.mkdir(parents=True, exist_ok=True)
            if dst_abs.exists():
                raise FileExistsError(f"Destination already exists: {dst_rel}")
            shutil.move(str(src_abs), str(dst_abs))
        boot_dir = root / "godelc" / "boot"
        if boot_dir.is_dir() and not any(boot_dir.iterdir()):
            boot_dir.rmdir()

    # 2. Determine expected post-rewrite SHA-256 of `godelc/verify/verified_theorems.gl`
    vt_src_path = (
        root / "godelc" / "verify" / "verified_theorems.gl"
        if (root / "godelc" / "verify" / "verified_theorems.gl").is_file()
        else root / "godelc" / "verified_theorems.gl"
    )
    vt_sha: Optional[str] = None
    if vt_src_path.is_file():
        vt_raw = vt_src_path.read_text(encoding="utf-8")
        vt_new = rewrite_text(vt_raw, "godelc/verify/verified_theorems.gl")
        vt_sha = hashlib.sha256(vt_new.encode("utf-8")).hexdigest()

    # 3. Rewrite references across the repository
    changed_files: List[str] = []
    special_files = frozenset(
        {
            "godelc/build.gl",
            "scripts/verify_godelc_100pct.py",
                            "docs/compiler_journey.html",
            "godelc/cli/cli_help.gl",
            "godelc/cli/help.gl",
                }
    )
    for rel in iter_repo_text_files(root):
        rel_posix = rel.as_posix()
        virtual_posix = rel_posix
        if rel_posix == "godelc/cli_help.gl":
            virtual_posix = "godelc/cli/cli_help.gl"
        p = root / rel
        try:
            orig = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if "godelc" not in orig and virtual_posix not in special_files:
            continue
        updated = rewrite_text(orig, virtual_posix)
        updated = apply_special_rewrites(virtual_posix, updated, vt_sha)
        if updated != orig:
            changed_files.append(rel_posix)
            if not dry_run and not check_only:
                p.write_text(updated, encoding="utf-8")

    # 4. Verify zero flat `godelc/*.gl` or un-nested `godelc/{elab,lin,mach}/*.gl` files remain
    flat_left = sorted(
        p.relative_to(root).as_posix() for p in (root / "godelc").glob("*.gl") if p.name != "build.gl"
    )
    for stage in STAGE_SUBDIRS:
        sdir = root / "godelc" / stage
        if sdir.is_dir():
            flat_left.extend(
                sorted(p.relative_to(root).as_posix() for p in sdir.glob("*.gl"))
            )
    boot_left = (root / "godelc" / "boot" / "godel.gl").is_file()

    dt_ms = (time.monotonic() - t0) * 1000.0
    stage_counts: Dict[str, int] = {s: 0 for s in STAGES}
    subdir_counts: Dict[str, int] = {}
    for loc, _stem in valid_modules:
        st = stage_of_loc(loc)
        stage_counts[st] = stage_counts.get(st, 0) + 1
        if "/" in loc:
            subdir_counts[loc] = subdir_counts.get(loc, 0) + 1

    back_edges, reserved_mods = check_stage_dag(root)

    mode_tag = "CHECK" if check_only else ("DRY-RUN" if dry_run else "DONE")
    print(
        f"[{mode_tag}] godelc 9-stage DAG: "
        f"{len(moves)} file(s) moved, {len(changed_files)} file(s) rewritten, "
        f"{len(back_edges)} cross-stage back-edge(s) "
        f"({len(valid_modules)} modules across {len(STAGES)} stages, {dt_ms:.0f} ms)"
    )
    summary = ", ".join(f"{s}={stage_counts[s]}" for s in STAGES)
    print(f"  stage order: {' < '.join(STAGES)}")
    print(f"  stage counts: {summary}")
    for st, subs in STAGE_SUBDIRS.items():
        sub_summary = ", ".join(f"{sub}={subdir_counts.get(f'{st}/{sub}', 0)}" for sub in subs)
        print(f"  {st}/ subdirs: {sub_summary}")

    if check_only:
        if moves or changed_files or flat_left or boot_left or back_edges or reserved_mods:
            if flat_left:
                print(f"  FAIL: flat/un-nested files remain in godelc/: {flat_left[:10]}", file=sys.stderr)
            if boot_left:
                print("  FAIL: godelc/boot/godel.gl still exists", file=sys.stderr)
            if reserved_mods:
                print(f"  FAIL: reserved manifest filenames used as regular modules: {reserved_mods}", file=sys.stderr)
            if back_edges:
                print(f"  FAIL: {len(back_edges)} cross-stage back-edge(s) violate strict DAG:", file=sys.stderr)
                for edge in back_edges[:20]:
                    print(f"    {edge}", file=sys.stderr)
            if changed_files:
                print(
                    f"  FAIL: {len(changed_files)} file(s) still need rewrites: {changed_files[:10]}",
                    file=sys.stderr,
                )
            return 1
        return 0

    if not dry_run and (flat_left or boot_left):
        print(f"ERROR: flat/un-nested files remain: {flat_left}, boot_left={boot_left}", file=sys.stderr)
        return 1

    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="Repository root directory")
    ap.add_argument("--apply", action="store_true", help="Apply migration rewrites in place (default)")
    ap.add_argument("--dry-run", action="store_true", help="Report planned moves/rewrites without modifying files")
    ap.add_argument("--check", action="store_true", help="Exit 0 iff repository is already cleanly migrated")
    ap.add_argument(
        "--make-bridge",
        type=pathlib.Path,
        default=None,
        help="Create temporary flat Stage-0 bootstrap bridge directory for pre-9-stage seed binaries",
    )
    ap.add_argument(
        "--make-stage-bridge",
        type=pathlib.Path,
        default=None,
        help="Create temporary 9-stage-flat Stage-0 bootstrap bridge directory for pre-subdir seed binaries",
    )
    ap.add_argument(
        "--make-prefix-bridge",
        type=pathlib.Path,
        default=None,
        help="Create temporary Stage-0 bootstrap bridge directory for pre-prefix-strip seed binaries",
    )
    args = ap.parse_args(argv)
    root = args.root.resolve()

    if args.make_bridge is not None:
        make_flat_bridge(root, args.make_bridge.resolve())
        return 0
    if args.make_stage_bridge is not None:
        make_stage_bridge(root, args.make_stage_bridge.resolve())
        return 0
    if args.make_prefix_bridge is not None:
        make_prefix_bridge(root, args.make_prefix_bridge.resolve())
        return 0

    return run_migration(root, dry_run=args.dry_run, check_only=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
