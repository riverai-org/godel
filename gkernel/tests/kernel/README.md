# gkernel/tests/kernel: what the standing test of the kernel compares with

Run by `sh gkernel/tests/kernel.sh` (its header says the modes; `all` is build, fixtures, built).

| Here | What |
|---|---|
| `ref/NAME.twin`, `NAME.status` | the REFERENCE's output and exit status on the fixture `compiler/crates/kernel/tests/lean/NAME.ndjson` (the bytes before its end record): con-ron's Lean twin, run by `lean/gkernel`'s `twincheck`. The kernel in Godel must print the same lines. Nine fixtures, three of them negative |
| `built/NAME.ndjson`, `.twin`, `.status` | 80 exports built to reach ONE refusal of the kernel each (an inductive block without a type, a recursor rule that is not closed, a field universe too large, ..), with the reference's output. Built from con-leche's fixtures (so the exports are derived from con-leche's, Apache-2.0: `gkernel/kernel/THIRD_PARTY.md`); what each reaches is `gkernel/kernel/REFUSALS.md`. Four more inputs are too large for the repository (terms and levels nested 200,000 to 2,000,000 deep, 16 to 166 MB); REFUSALS.md, section LIMITS, says how they are made |
| `reference.sh` | builds the reference from the repository's own `lean/gkernel` and `third_party` in a scratch directory, and makes every stored reference again to compare |
| `ledger.py`, `export_of.py` | the kernel in Godel beside the Rust kernel on a fresh export of `godel prove` (modes `fill` and `server`): the same declarations accepted, the same set resting on `sorryAx` or an axiom that is not allowed |
| `cmp.sh` | compares two outputs line class by line class and says how many lines it compared; refuses a missing file |

Not in the repository: con-leche's end-to-end corpus (654 exports, 49 MB: `sh third_party/fetch.sh
DIR`, then `DIR/con-leche/tests/e2e`), on which the kernel agrees with the reference on 609 of the
612 files it was run on (REFUSALS.md says what the three are); the exports of the server and of
Lean's `Init`.
