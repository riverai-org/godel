# Suite500 Baseline Scorecard (`b0001`..`b0500`)

Full 500-benchmark certification and uniform dual-ISA 3-way baseline comparing **idiomatic Gödel 2.0** (checked release & `--unchecked` release) against **Peak-LTO C17 (`clang -O3 -mcpu/-march=native -mtune=native -flto -Wall -Wextra -Werror`)** across **ARM64 (Neoverse-V2)** and **x86_64 (Zen 4)**.

## Certification & Measurement Environment

- **Manifest & Pairing:** `500 / 500` contiguous IDs (`b0001`..`b0500`, `20` domains), `0` missing files, `0` slug drift, `0` proprietary IP terms.
- **Idiomatic Gödel 2.0 Gate (`--check-idiom`):** `500 / 500` pass `godel fmt --check`, `godel lint --strict --idiom`, `0` `print_str`/`eprint_str`, `0` `! Div`/`axiom`/`sorry`.
- **Bit-Exact Parity:** `500 / 500` (`100.0%`) identical `checksum=<u64>` across `clang`, `godel build --release --no-cache`, and `godel build --release --no-cache --unchecked` on both ARM64 and x86_64 (`0` failures).
- **Codebase Scale:** **113,893 `.gl` LOC** (mean `227.8`, median `214`) vs **84,849 `.c` LOC** (mean `169.7`, median `162`; `.gl`/`.c` ratio `1.34x`).
- **ARM64 Host:** `Linux-7.0.0-1017-gcp-aarch64-with-glibc2.39` (`aarch64`, `72` physical cores, `taskset` core-pinned, `12` timing workers, `5` interleaved rotating runs + `1` warmup; compile `13.72s`, timing `14.14s`).
- **x86_64 Host:** `Linux-5.15.0-185-generic-x86_64-with-glibc2.39` (`x86_64`, `88` physical cores, `taskset` core-pinned, `12` timing workers, `5` interleaved rotating runs + `1` warmup; compile `34.54s`, timing `18.67s`).
- **Compilers:** `godel 0.1.0 (aarch64-linux)` / `godel 0.1.0 (x86_64-linux)` vs `Ubuntu clang version 18.1.3 (1ubuntu1)` (`-O3 -mcpu=native -mtune=native -flto -fomit-frame-pointer -fno-math-errno -fno-trapping-math -DNDEBUG -std=c17 -Wall -Wextra -Werror -lm`).

## Overall 500-Benchmark Dual-ISA Scorecard

> **Ratio convention:** `speedup = clang_lto_ms / godel_ms` (higher is better; `>= 1.000x` = Gödel matches or beats Peak-LTO Clang).

| Metric | ARM64 Checked | ARM64 Unchecked | x86_64 Checked | x86_64 Unchecked |
|---|---:|---:|---:|---:|
| **Geomean vs Peak-LTO Clang** | **`1.0234x`** | **`1.0676x`** | **`1.0438x`** | **`1.0759x`** |
| P10 | `0.8769x` | `0.9328x` | `0.8636x` | `0.9309x` |
| P25 | `0.9366x` | `0.9745x` | `0.9443x` | `0.9796x` |
| P50 (Median) | `0.9996x` | `1.0237x` | `1.0162x` | `1.0391x` |
| P75 | `1.1019x` | `1.1289x` | `1.1420x` | `1.1531x` |
| P90 | `1.2424x` | `1.2913x` | `1.3444x` | `1.3457x` |
| Min / Max | `0.3727x` / `3.2495x` | `0.4930x` / `3.2604x` | `0.2108x` / `3.5807x` | `0.2105x` / `3.5781x` |
| Wins (`>= 1.000x`) | `249 / 500` (`49.8%`) | `318 / 500` (`63.6%`) | `274 / 500` (`54.8%`) | `333 / 500` (`66.6%`) |
| Within 5% (`>= 0.950x`) | `352 / 500` (`70.4%`) | `424 / 500` (`84.8%`) | `360 / 500` (`72.0%`) | `423 / 500` (`84.6%`) |
| Within 10% (`>= 0.900x`) | `431 / 500` (`86.2%`) | `475 / 500` (`95.0%`) | `423 / 500` (`84.6%`) | `463 / 500` (`92.6%`) |

- **Checked vs Unchecked BCE/Overflow Overhead:** ARM64 geomean `1.0433x` (median `1.0116x`); x86_64 geomean `1.0307x` (median `1.0122x`).

## Per-Domain Breakdown (`d01`..`d20`)

| Domain | IDs | N | Parity | `.gl` LOC | `.c` LOC | A64 Chk | A64 Unchk | x64 Chk | x64 Unchk |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `d01_open_classics` | `b0001..b0025` | 25 | 25/25 | 5,496 | 4,371 | `1.209x` | `1.231x` | `1.173x` | `1.190x` |
| `d02_databases_storage` | `b0026..b0051` | 26 | 26/26 | 5,250 | 4,016 | `1.041x` | `1.069x` | `0.980x` | `1.008x` |
| `d03_compression_coding` | `b0052..b0075` | 24 | 24/24 | 6,118 | 4,566 | `1.064x` | `1.087x` | `1.040x` | `1.048x` |
| `d04_crypto_hashing_pqc` | `b0076..b0092` | 17 | 17/17 | 3,044 | 2,115 | `0.962x` | `0.978x` | `1.166x` | `1.177x` |
| `d05_parsers_web_text` | `b0093..b0123` | 31 | 31/31 | 7,128 | 5,757 | `1.086x` | `1.150x` | `1.113x` | `1.147x` |
| `d06_compilers_pl_vms` | `b0124..b0148` | 25 | 25/25 | 6,326 | 3,863 | `0.981x` | `1.029x` | `1.000x` | `1.030x` |
| `d07_graphs_routing` | `b0149..b0176` | 28 | 28/28 | 7,442 | 5,004 | `0.959x` | `1.035x` | `0.930x` | `1.006x` |
| `d08_sat_smt_discrete_opt` | `b0177..b0197` | 21 | 21/21 | 6,148 | 4,777 | `0.907x` | `0.992x` | `0.932x` | `1.044x` |
| `d09_scientific_linalg_pde` | `b0198..b0220` | 23 | 23/23 | 5,111 | 3,611 | `1.042x` | `1.053x` | `1.065x` | `1.070x` |
| `d10_dsp_audio_image_cv` | `b0221..b0243` | 23 | 23/23 | 4,879 | 3,582 | `1.145x` | `1.191x` | `1.041x` | `1.057x` |
| `d11_graphics_geometry_physics` | `b0244..b0274` | 31 | 31/31 | 6,516 | 4,197 | `1.111x` | `1.117x` | `1.092x` | `1.102x` |
| `d12_bioinformatics_chem` | `b0275..b0296` | 22 | 22/22 | 4,669 | 3,607 | `0.868x` | `1.036x` | `0.938x` | `1.055x` |
| `d13_classical_ml_stats_or` | `b0297..b0325` | 29 | 29/29 | 6,141 | 4,528 | `1.034x` | `1.050x` | `1.171x` | `1.187x` |
| `d14_open_tensor_nlp_kernels` | `b0326..b0349` | 24 | 24/24 | 4,775 | 3,912 | `0.996x` | `1.064x` | `1.135x` | `1.122x` |
| `d15_networking_dist_sys` | `b0350..b0373` | 24 | 24/24 | 4,581 | 3,839 | `0.996x` | `1.023x` | `1.065x` | `1.092x` |
| `d16_os_allocators_fs` | `b0374..b0400` | 27 | 27/27 | 7,495 | 5,691 | `0.992x` | `1.034x` | `1.042x` | `1.067x` |
| `d17_quant_finance_econ` | `b0401..b0426` | 26 | 26/26 | 5,309 | 4,381 | `1.040x` | `1.047x` | `1.094x` | `1.098x` |
| `d18_search_ir_nlp` | `b0427..b0450` | 24 | 24/24 | 5,173 | 3,768 | `0.990x` | `1.025x` | `0.969x` | `0.991x` |
| `d19_robotics_gis_control` | `b0451..b0476` | 26 | 26/26 | 6,509 | 4,659 | `1.032x` | `1.052x` | `1.033x` | `1.053x` |
| `d20_number_theory_sim_games` | `b0477..b0500` | 24 | 24/24 | 5,783 | 4,605 | `0.987x` | `1.063x` | `0.932x` | `0.995x` |
| **TOTAL / OVERALL** | **`b0001..b0500`** | **500** | **500/500** | **113,893** | **84,849** | **`1.023x`** | **`1.068x`** | **`1.044x`** | **`1.076x`** |
