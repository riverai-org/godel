# Third-Party Origin of `gkernel/kernel`

The files of this directory are, except where a file's header states it was written for `gkernel`
(or "written for the port"), a **DERIVED WORK**: a translation into Gödel of Lean 4 sources
published under the Apache License, Version 2.0. The license text is [`LICENSE`](LICENSE) in this
directory (the upstream Apache-2.0 text, unchanged; both upstream repositories carry the same
license).

## The Two Upstream Works

| | `con-ron` | `con-leche` |
|---|---|---|
| What | An arena checker for Lean 4's type theory in Rust, with a Lean "twin" (`proof/ConRon/Arena`) proved to refine `con-leche` | A kernel for Lean 4's type theory written in Lean, with a soundness proof that accepted declarations have a model |
| Repository | https://github.com/leanprover/con-ron | https://github.com/leanprover/con-leche |
| Commit transliterated | `3f22699b8fd370f97fa9a784f7df7c5decf8e100` | `11d8ff13c86675e6ba4b6ca6cd1e4986154516d9` (the revision `con-ron`'s `proof/lakefile.toml` pins) |
| License | Apache License, Version 2.0 | Apache License, Version 2.0 |
| `NOTICE` file | None at this commit | None at this commit |
| Copyright line | None in the sources or license file at this commit; copyright belongs to the repository's authors | Same |

What was derived: the executable checker of `con-ron`'s Lean twin (`proof/ConRon/Arena/*.lean`
with its `Inductives/` and `Frontend/` subdirectories) and the parts of `con-leche` that the twin
calls into with no arena counterpart (universe-level algorithms, name display, and the export
format scanner). None of either upstream work's Lean proof scripts or unmodified Lean source
trees are vendored in this repository.

## What Was Changed (Apache-2.0 §4(b) Notice)

Every derived `.gl` file is a translation from Lean 4 into Gödel and has been modified for
in-process execution, formal verification under `godel prove`, and Gödel 2.0 idioms:

- Translations follow the upstream definitions while adapting data structures (`Vec`, `mut`
  state, columnar/arena handles) and naming conventions (snake_case) documented in
  [`CONVENTIONS.md`](CONVENTIONS.md).
- Any semantic or structural departure from the upstream Lean twin carries an explicit tag
  documented in [`DEPARTURES.md`](DEPARTURES.md).
- Each derived file's header names the upstream files it derives from and notes that it was
  modified, as required by Section 4(b) of the Apache License, Version 2.0.
- `data/pins.script` and `data/prelude.ndjson` are data derived from `con-leche`'s built-in
  `Nat` pin set and prelude (`pins/` of `con-leche`), formatted for the Gödel reader.
- `vm.gl` (closure-based WHNF reduction machine), `native_reflect.gl` (proof-carrying W^X
  AArch64 native reflection), `k1jobs.gl`, and the standalone harness/driver files were written
  from scratch for `gkernel`.

## File-by-File Attribution (`47` `.gl` files)

| File | Lines | Origin / Derived From |
|---|---:|---|
| `all_base.gl` | 26 | Written for `gkernel` |
| `basis.gl` | 920 | `con-ron` `proof/ConRon/Arena/Basis.lean`; `Canon.lean` |
| `block.gl` | 638 | `con-ron` `proof/ConRon/Arena/Inductives/BlockShape.lean` |
| `blockinstall.gl` | 484 | `con-ron` `proof/ConRon/Arena/Inductives/BlockInstall.lean` |
| `blocktail.gl` | 1,167 | `con-ron` `proof/ConRon/Arena/Inductives/BlockTail.lean`; `IotaRead.lean` |
| `butil.gl` | 99 | Written for `gkernel` |
| `checkdecl.gl` | 416 | `con-ron` `proof/ConRon/Arena/CheckDecl.lean`; `Core.lean`; `TrustAxioms.lean` |
| `checker.gl` | 201 | `con-ron` `proof/ConRon/Arena/Checker.lean`; `Justify.lean` |
| `checkerbase.gl` | 416 | `con-ron` `proof/ConRon/Arena/CheckerBase.lean` |
| `classread.gl` | 410 | `con-ron` `proof/ConRon/Arena/Inductives/ClassRead.lean` |
| `core.gl` | 8,920 | `con-ron` `proof/ConRon/Arena/Core.lean` |
| `declcheck.gl` | 1,398 | `con-ron` `proof/ConRon/Arena/DeclCheck.lean` |
| `digest.gl` | 282 | Written for `gkernel` |
| `display.gl` | 381 | `con-leche` `ConLeche/Kernel/Name.lean`; `ConLeche/Verify/Rules/Defs.lean` |
| `dump.gl` | 135 | `con-ron` `proof/ConRon/Arena/Frontend/ExportC.lean` |
| `env.gl` | 1,062 | `con-ron` `proof/ConRon/Arena/Env.lean` |
| `exprops.gl` | 701 | `con-ron` `proof/ConRon/Arena/ExprOps.lean` |
| `exprops2.gl` | 1,598 | `con-ron` `proof/ConRon/Arena/ExprOps.lean` |
| `frontend.gl` | 1,211 | `con-ron` `proof/ConRon/Arena/Frontend/ExportC.lean` |
| `genrec.gl` | 1,409 | `con-ron` `proof/ConRon/Arena/Inductives/GenRec.lean`; `BlockRec.lean` |
| `harness.gl` | 346 | Written for `gkernel` |
| `idx.gl` | 485 | `con-ron` `proof/ConRon/Arena/Handle.lean` |
| `idx_main.gl` | 30 | Written for `gkernel` |
| `install.gl` | 318 | `con-ron` `proof/ConRon/Arena/Install.lean` |
| `k1check.gl` | 141 | Written for `gkernel` (sequential CLI driver over `con-ron` arena checker) |
| `k1jobs.gl` | 222 | Written for `gkernel` |
| `k1pre.gl` | 129 | `con-ron` `proof/ConRon/Arena/Main.lean` |
| `level.gl` | 693 | `con-leche` `ConLeche/Kernel/Level.lean`; `PropWhen.lean`; `con-ron` `Denote.lean`; `Monad.lean` |
| `lit.gl` | 230 | Written for `gkernel` |
| `monad.gl` | 1,310 | `con-ron` `proof/ConRon/Arena/Monad.lean` |
| `native_reflect.gl` | 4,526 | Written for `gkernel` |
| `ops.gl` | 127 | Written for `gkernel` |
| `pindata.gl` | 730 | `con-ron` `proof/ConRon/Arena/{Pins,Basis,StdAxioms,TrustAxioms,Checker,Intern,NatOpPinSet}.lean` |
| `pins.gl` | 342 | `con-ron` `proof/ConRon/Arena/Pins.lean` |
| `positivity.gl` | 2,535 | `con-ron` `proof/ConRon/Arena/Inductives/Positivity.lean` |
| `prepare.gl` | 607 | `con-ron` `proof/ConRon/Arena/Frontend/{Prepare,NatOpGround}.lean`; `Env.lean` |
| `propread.gl` | 411 | `con-ron` `proof/ConRon/Arena/PropRead.lean` |
| `reader.gl` | 431 | `con-ron` `proof/ConRon/Arena/Frontend/ExportC.lean` |
| `reccheck.gl` | 1,581 | `con-ron` `proof/ConRon/Arena/Inductives/{RecCheck,StreamRecs}.lean` |
| `rollback.gl` | 28 | Written for `gkernel` |
| `scan.gl` | 2,809 | `con-leche` `ConLeche/Frontend/Scan/Naive.lean`; `con-ron` `Frontend/Types.lean` |
| `stdaxioms.gl` | 133 | `con-ron` `proof/ConRon/Arena/StdAxioms.lean`; `TrustAxioms.lean` |
| `store.gl` | 3,918 | `con-ron` `proof/ConRon/Arena/Store.lean` |
| `streamindex.gl` | 136 | `con-ron` `proof/ConRon/Arena/StreamIndex.lean` |
| `structparts.gl` | 275 | `con-ron` `proof/ConRon/Arena/Inductives/{StructParts,FieldTele,StructInstall}.lean` |
| `suminstall.gl` | 379 | `con-ron` `proof/ConRon/Arena/Inductives/{SumInstall,StructInstall}.lean` |
| `vm.gl` | 2,894 | Written for `gkernel` |

## Elsewhere in `gkernel/`

All `gkernel/*.gl` modules outside `gkernel/kernel/` (`bytes.gl`, `json.gl`, `name.gl`, `nat.gl`,
`seal.gl`, `store.gl`, etc.) are original to Gödel and do not derive from upstream works.
