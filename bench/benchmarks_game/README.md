# Computer Language Benchmarks Game (`CLBG`) — Pure-Godel vs Clang `-O3` Scoreboard

All **10 canonical Computer Language Benchmarks Game (`benchmarksgame`)** CPU workloads implemented as standalone, formally verified Pure-Godel programs (`bench/benchmarks_game/clbg01..clbg10_*.gl`), paired 1-for-1 with bit-exact C11 reference implementations (`bench/benchmarks_game/c_ref/clbg01..clbg10_*.c`) compiled with `clang -O3 -mcpu=native -lm`.

- **Compiler:** `godel 0.1.0 (pure self-hosted AArch64 native compiler, zero-Rust/zero-C)` @ `636cac7cc`
- **CPU Host:** `Neoverse-V2` (`aarch64`, `72` cores) vs `Ubuntu clang version 18.1.3 (1ubuntu1) -O3 -mcpu=native -lm`
- **Harness:** [`run_clbg.py`](run_clbg.py) (uses the `RESULT <slug> checksum=<u64> ns=<u64>` convention)
- **Machine-Readable Results:** [`results_clbg.json`](results_clbg.json) (median of 5 sequential runs per binary)

---

## 1. Executive Scorecard (`10 / 10` Canonical CLBG Workloads)

| Metric | Result |
|---|---|
| Source Files (`.gl` + `c_ref/*.c`) | **10** `.gl` + **10** `.c` (`1:1` algorithmic parity) |
| Hygiene (`! Div` / `fmt --check` / `lint --strict`) | **0 `! Div`** · **10 / 10 canonical** · **0 warnings** |
| Formal Verification (`gkernel`, `--no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000`) | **10 / 10 `100% PROVED+GKERNEL`** (**952 / 952 obligations**, `0` open, `0` refuted, `0` slow) |
| Batch Proof Wall-Clock (`10` files, single command) | **0.384 s** (`3,977 ms` sum of per-file times) |
| Cold Build (`godel build --no-cache`, 10 bins) | **1.72 s** sequential (`172.3 ms`/bin) · **0.29 s** parallel (`10` workers, `5.86x`) |
| Warm Build (incremental cached, 10 bins) | **0.032 s** sequential (`3.21 ms`/bin, **53.7x** cache speedup) · **0.006 s** parallel (`10`w) |
| Reference Build (`--unchecked` / `clang -O3`, 10 bins seq) | `1.67 s` (`--unchecked`) · `1.00 s` (`clang -O3 -mcpu=native -lm`) |
| Bit-Exact Checksum Parity (`checked == unchecked == clang`) | **10 / 10 EXACT** (`100%`) |
| **Geomean Performance vs `clang -O3 -mcpu=native`** | Checked: **0.7310x** · Unchecked: **0.7756x** *(Median: **0.7742x** / **0.7819x**)* |
| **Geomean Checked-Safety Tax (`checked / unchecked`)** | **+6.10%** *(Median: **+2.67%**)* |
| **Outright Wins (`>= 1.00x` vs `clang -O3`)** | **2 / 10** unchecked (`clbg06_reverse_complement` **1.11x**, `clbg07_k_nucleotide` **1.00x**) |

*(Ratio convention: `Clang_time / Godel_time`, so **`> 1.00x` means Godel is faster** than `clang -O3 -mcpu=native -lm`.)*

---

## 2. Complete 10-Benchmark Results (Median of 5 Runs)

| # | Benchmark | Scale | Obligations | Prove (ms) | Cold (s) | Warm (s) | Clang Build (s) | Checked (ms) | Unchecked (ms) | Clang `-O3` (ms) | Chk / Clang | Unc / Clang | Tax | Checksum (`u64`) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | `clbg01_nbody` | `N = 500,000` steps (5 bodies) | 81 | 353 | 0.204 | 0.0035 | 0.143 | 32.18 | 32.01 | 23.25 | 0.72x | 0.73x | +0.5% | `100767671904379517` |
| 02 | `clbg02_spectral_norm` | `N = 500` (10 power iters) | 66 | 157 | 0.139 | 0.0033 | 0.074 | 23.10 | 23.10 | 10.01 | 0.43x | 0.43x | +0.0% | `1274224116` |
| 03 | `clbg03_fannkuch_redux` | `N = 10` (`3,628,800` perms) | 51 | 453 | 0.179 | 0.0032 | 0.056 | 162.31 | 152.19 | 139.70 | 0.86x | 0.92x | +6.7% | `73196038` |
| 04 | `clbg04_mandelbrot` | `1,600 x 1,600` (50 iters) | 25 | 51 | 0.179 | 0.0032 | 0.054 | 174.41 | 174.53 | 146.31 | 0.84x | 0.84x | -0.1% | `11929344843548116372` |
| 05 | `clbg05_fasta` | `N = 250,000` (`~2.54 MiB`) | 68 | 168 | 0.142 | 0.0031 | 0.073 | 32.94 | 32.33 | 23.59 | 0.72x | 0.73x | +1.9% | `15713965992811201269` |
| 06 | `clbg06_reverse_complement` | `~2.07 MiB x 15` passes | 99 | 372 | 0.149 | 0.0031 | 0.092 | 28.87 | 22.00 | 24.31 | 0.84x | **1.11x** | +31.2% | `18352350469249880722` |
| 07 | `clbg07_k_nucleotide` | `500,000` bases (`k=1..18`) | 81 | 416 | 0.203 | 0.0032 | 0.151 | 21.96 | 21.23 | 21.23 | 0.97x | **1.00x** | +3.5% | `5887271801625363757` |
| 08 | `clbg08_binary_trees` | `min=4, max=15, stretch=16` | 15 | 21 | 0.127 | 0.0031 | 0.062 | 119.00 | 117.86 | 98.31 | 0.83x | 0.83x | +1.0% | `14287851325676267731` |
| 09 | `clbg09_regex_redux` | `N = 100,000` (`~1.02 MiB`) | 266 | 1116 | 0.252 | 0.0032 | 0.132 | 59.92 | 53.97 | 38.06 | 0.64x | 0.71x | +11.0% | `6170991618324423269` |
| 10 | `clbg10_pidigits` | `N = 1,500` digits of `pi` | 200 | 870 | 0.151 | 0.0032 | 0.162 | 57.88 | 53.20 | 36.49 | 0.63x | 0.69x | +8.8% | `11907258220905491034` |
| **ALL** | **Geomean / Total (10)** | **All 10 CLBG Workloads** | **952** | **384** *(wall)* | **1.723** | **0.0321** | **0.998** | — | — | — | **0.731x** | **0.776x** | **+6.1%** | **10 / 10 EXACT** |

**Canonical Value Spot-Checks:**
- `clbg02_spectral_norm`: `1274224116` (`1.274224116` at `N = 500`, quantized to exact CLBG 9-decimal precision).
- `clbg03_fannkuch_redux`: `73196038` -> exact `checksum = 73196` and `max_flips = 38` for `N = 10` (`10! = 3,628,800` permutations).
- `clbg10_pidigits`: verifies `emitted == 1500` and exact leading 10 digits `3141592653` before returning FNV-1a over all 1,500 digits (`11907258220905491034`).

---

## 3. Reproducing Verification & Benchmarks

```bash
# Full hygiene + batch proof + build timing + 5-run benchmark & exact checksum parity gate
python3 bench/benchmarks_game/run_clbg.py --runs 5 --json bench/benchmarks_game/results_clbg.json

# Individual mandatory gates
./bin/godel fmt --check bench/benchmarks_game/*.gl
./bin/godel lint --strict bench/benchmarks_game/*.gl
./bin/godel prove --no-cache --strict-slow --slow-vc-ms 500 --max-vc-ms 2000 bench/benchmarks_game/*.gl
```
