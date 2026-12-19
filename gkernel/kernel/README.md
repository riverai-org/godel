# `gkernel/kernel`: Verified In-Process CIC Proof Kernel in Gödel

`gkernel/kernel` (`47` `.gl` files, `47,640` LOC; `53,357` LOC across all of `gkernel/`) is Gödel's
in-process **Calculus of Inductive Constructions (CIC)** proof kernel. It is the authoritative
verdict of `godel prove` — checking every discharged obligation in-process with **`0` global
axioms** and **`0` `sorry` placeholders**, and exporting standalone `.lean4export` v3.1.0 CIC
bundles (`godel prove --export-cic`) for independent external auditing.

It checks definitions, theorems, inductive types and their recursors, quotients, and literals.
Its core arena checker is derived from the Lean 4 "twin" of `con-ron` (an arena checker proved
to refine `con-leche`, a CIC kernel with a soundness proof; see [`THIRD_PARTY.md`](THIRD_PARTY.md)
and [`LICENSE`](LICENSE)), extended with a closure-based WHNF reduction machine (`vm.gl`),
per-job scratch-tier arena release (`checker.gl`, `streamindex.gl`), and proof-carrying W^X
native AArch64 reflection (`native_reflect.gl`).

## Current State

- **Authoritative in-process kernel for `godel prove`:** `godel prove` runs `gkernel` directly
  in-process inside the single self-hosted `bin/godel` binary (zero external Rust or Lean
  processes). Every workspace module in `std/`, `gkernel/`, `gmk/`, and `godelc/` is
  formally verified by `gkernel` in CI with `0` open obligations, `0` refuted obligations,
  `0` `sorry`, and `0` global axioms.
- **Verified `.gl` implementation:** All `47` files in `gkernel/kernel/` themselves pass
  `godel prove` and `godel lint --strict --doc` in CI.
- **External auditability (`.lean4export` v3.1.0):** `godel prove --export-cic <FILE>.ndjson`
  and `--export-cic-unsealed` emit standard `.lean4export` v3.1.0 NDJSON streams (optionally
  sealed via `gkernel/seal.gl`) that can be re-checked offline by standalone `k1check` / `k1jobs`
  or any external Lean 4 export checker.
- **Performance & memory:** `vm.gl` accelerates closed-term WHNF reduction without interning
  intermediate terms, `native_reflect.gl` compiles closed reflective checker IR to AArch64 with
  per-node simulation certificates (`SimCert`) verified before execution, and `checker.gl`
  releases per-job scratch-tier arena allocations (`job_mark` / `job_release`) so memory stays
  bounded across large exports.

## Files (`47` `.gl` files, `47,640` LOC)

| Part | Files | Lines |
|---|---|---:|
| Handles, store & monad | `idx`, `store`, `lit`, `monad` | 5,943 |
| Levels & expressions | `level`, `exprops`, `exprops2`, `display` | 3,373 |
| Environment & pinned data | `env`, `pins`, `pindata`, `stdaxioms`, `propread`, `basis` | 3,598 |
| Reduction, inference, conversion & WHNF VM | `core`, `vm` | 11,814 |
| Proof-carrying native reflection | `native_reflect` | 4,526 |
| Declaration checking & per-job scratch runner | `checkerbase`, `checker`, `declcheck`, `checkdecl`, `install` | 2,749 |
| Inductive types & recursors | `butil`, `block`, `blockinstall`, `blocktail`, `classread`, `genrec`, `positivity`, `reccheck`, `structparts`, `suminstall` | 8,975 |
| Export streaming & scanner | `scan`, `frontend`, `reader`, `prepare`, `streamindex` | 5,194 |
| Standalone drivers & harness | `k1check`, `k1jobs`, `k1pre`, `harness`, `rollback`, `all_base`, `idx_main`, `dump`, `ops`, `digest` | 1,468 |

Companion notes in this directory:
- [`THIRD_PARTY.md`](THIRD_PARTY.md) & [`LICENSE`](LICENSE): upstream Apache-2.0 attribution (`con-ron` and `con-leche`).
- [`DEPARTURES.md`](DEPARTURES.md): tagged departures from the upstream Lean 4 twin.
- [`CONVENTIONS.md`](CONVENTIONS.md): conventions used when translating Lean 4 definitions to Gödel.
- [`REFUSALS.md`](REFUSALS.md): refusal-corpus notes and explicit checker limits.
- `data/`: pinned built-in `Nat` operations and prelude data loaded at startup.

## Build and Run

In-process self-check and CIC export from the root compiler binary:

```sh
./bin/godel prove --self-check
./bin/godel prove --export-cic proofs.ndjson examples/fill.gl
```

Standalone export-checking CLI driver (requires a `.ndjson` export produced by `--export-cic` or `--export-cic-unsealed`):

```sh
./bin/godel build gkernel/kernel/k1check.gl -o ./bin/k1check
./bin/godel prove --export-cic proofs.ndjson examples/fill.gl
GKERNEL_BIN=./bin/k1check sh gkernel/kernel/run.sh --sealed proofs.ndjson
```

Output format: `H`, `R`, `P` (node counts after pins, read, and prelude), one line
`D <i> <kind> <name> <verdict> <counts>` per declaration (`0` accepted, `1` declined, `2` invalid,
`3` internal, `4` native) with `M <i> <message>` on non-zero verdicts, and `T accepted .. of ..`
(`X <class> <line> <text>` if the input file could not be read). Exit status is `0` if every
declaration is accepted, `1` invalid, `2` declined, or `3` other. `--sealed` requires a valid
end-of-stream seal record (`gkernel/seal.gl`).

## Verification & Tests

```sh
# Prove the entire gkernel package (0 open, 0 refuted, 0 sorry)
GODEL=./bin/godel ./bin/gmk prove --scc-actions //gkernel:gkernel

# Run standalone refusal-corpus and level-bound regression suite
sh gkernel/tests/kernel.sh all
```
