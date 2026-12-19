# Tests of the Godel proof kernel (`gkernel`)

| File / Dir | What it is |
|---|---|
| `kernel.sh` | Standing test of `gkernel/kernel/`: type-checks all modules, builds `k1check` and `k1jobs`, and verifies all 80 refusal exports in `kernel/built/` plus resource bounds in `levelbound/`. |
| `kernel/built/` | 80 exports crafted to exercise kernel refusal paths, with expected `.twin` and `.status` outputs (`cmp.sh` compares outputs class by class). |
| `levelbound/` | Resource-limit tests (`big_level.ndjson`: a universe level of 2^100 nodes). |
| `dump.gl`, `levels.gl`, `names.gl`, `sealmain.gl`, `treesize.gl` | Pure-Godel standalone kernel inspection and structural-hash drivers. |
| `nat.py`, `nat.sh`, `natmain.gl` | Arbitrary-precision natural number differential tests against Python integers. |
| `lin_inventory.py` | Lin IR construct inventory over `godel emit-lin`. |
| `gaps/` | Minimal regression tests for language and tool edge cases. |
