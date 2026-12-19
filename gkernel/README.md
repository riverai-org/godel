# gkernel: Godel's own proof kernel, written in Godel

A standalone pure-Godel CIC proof kernel used in-process by `godel prove` and `godel audit`.

| Here | What | Origin |
|---|---|---|
| `kernel/` | The CIC proof kernel modules (`kernel/README.md`) | derived work under Apache License 2.0 (`kernel/THIRD_PARTY.md`, `kernel/LICENSE`) |
| `bytes.gl`, `json.gl`, `nat.gl`, `seal.gl` | Byte strings and interning table; JSON cursor; arbitrary-precision naturals with contracts; export end-record sealing | ours |
| `export.gl`, `name.gl`, `level.gl`, `store.gl`, `env.gl` | Standalone export reader, names, levels, and term store utilities | ours |
| `prover/` | Linear-arithmetic certificate checker (`omega.gl`, `lin.gl`, `lincheck.gl`) | ours |
| `toy/` | Minimal verified rule-set kernel example | ours |
| `tests/` | `kernel.sh`: standing test of `kernel/`, `nat.py`: big-nat tests, `levelbound/`: resource-limit tests | ours; `tests/kernel/built/` is derived from con-leche's fixtures |
| `tests/gaps/` | Minimal regression tests for language and tool edge cases | ours |
